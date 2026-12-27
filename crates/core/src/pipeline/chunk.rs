// SPDX-License-Identifier: Apache-2.0
//! Per-chunk processing: score → select → layout → compose.

use std::sync::Arc;

use image::GrayImage;

use crate::error::Result;
use crate::types::{
    Aspect, CandidateFrame, GridDraft, GridPosition, KeyFrameMeta, LayoutKind, SceneDiff,
    ScoredFrame, TimeRange,
};
use crate::{compose, layout, score};

/// One chunk's finished render: the grid index, its JPEG bytes, and the
/// metadata draft awaiting an image payload at emission.
#[derive(Debug)]
pub struct GridResult {
    /// Chunk index, assigned at spawn; drives emission order and file names.
    pub ci: usize,
    /// Encoded grid image.
    pub jpeg: Vec<u8>,
    /// Metadata draft, completed by the output session at emission.
    pub draft: GridDraft,
}

/// Everything a chunk worker needs, copied per job: canvas geometry, source
/// aspect, scoring weights, and render knobs.
#[derive(Clone, Copy)]
pub struct ProcessChunkEnv {
    /// Canvas geometry for layout.
    pub spec: crate::types::CanvasSpec,
    /// Source frame aspect ratio.
    pub aspect: Aspect,
    /// Scoring dimension weights.
    pub weights: score::Weights,
    /// Floor under the span-derived minimum selection gap, in seconds.
    pub min_gap_floor: f32,
    /// JPEG output quality.
    pub jpeg_quality: u8,
    /// Hero frame border thickness in pixels.
    pub hero_border_px: u32,
    /// Minimum raw scene difference for a frame to qualify as a hero.
    pub hero_scene_diff: SceneDiff,
    /// Cap on hero frames per grid.
    pub max_heroes: usize,
}

/// Score, select, lay out, and compose one chunk into a grid.
///
/// `prev_tail` is the grayscale of the frame immediately before `chunk` (the
/// previous chunk's last frame), so a scene change landing exactly on the
/// chunk boundary still scores; `None` for the first chunk.
pub fn process_chunk(
    ci: usize,
    chunk: Vec<CandidateFrame>,
    prev_tail: Option<Arc<GrayImage>>,
    env: ProcessChunkEnv,
) -> Result<GridResult> {
    let mut chunk = score::score_frames(chunk, &env.weights, prev_tail.as_deref());

    // Derived here rather than stored in env, so it cannot drift from inputs.
    let capacity = layout::grid_capacity(&env.spec, env.aspect);
    let span = chunk_span(&chunk);
    let min_gap = (0.5 * span / capacity as f32).max(env.min_gap_floor);
    let slots = score::Slots::new(&chunk, capacity);
    let selected = score::select_top_k(&chunk, capacity, min_gap);
    let mut picked = extract_selected(&mut chunk, selected);

    // A hero occupies ~4 cells of area, so only capacity/4 heroes ever fit
    // regardless of the configured cap (which is 0 when heroes are disabled).
    let hero_budget = (capacity / 4).min(env.max_heroes);
    let mut heroes = score::pick_heroes(&picked, hero_budget, env.hero_scene_diff);
    let lay = evict_for_heroes(&mut picked, &mut heroes, &slots, env.aspect, &env.spec);

    let jpeg = compose::render(&picked, &lay, &heroes, env.jpeg_quality, env.hero_border_px)?;
    let draft = build_grid_draft(&picked, &heroes, lay.template);

    Ok(GridResult { ci, jpeg, draft })
}

/// Largest share of a grid's frames that enlarged heroes may displace, as a
/// divisor. Beyond it heroes stay as large as normal cells, with their border.
const MAX_DISPLACED: usize = 3;
/// Share of the readable floor that a grid with heroes has to reach. Whole rows
/// change cell sizes in coarse steps; without this slack a cell that is a few
/// pixels short costs a whole row of frames.
const FLOOR_SLACK: f32 = 0.95;

/// Evict the lowest-scored normal frames until hero enlargement no longer
/// squeezes cells below the readable floor, and return the final layout.
///
/// The floor is ground truth, not cell arithmetic: the justified layout adapts
/// row shapes to the frame mix, so the only reliable check is to compute the
/// layout and measure its smallest cell. The bar is what the same frames would
/// get with no heroes at all (capped at the spec's `min_cell_edge`): the layout
/// first gives up hero size to reach it, then heroes pay by displacing the
/// weakest frames, never by shrinking everyone below that baseline (within
/// [`FLOOR_SLACK`]). Hero indices are shifted to stay aligned with `picked`.
fn evict_for_heroes(
    picked: &mut Vec<ScoredFrame>,
    heroes: &mut [usize],
    slots: &score::Slots,
    aspect: Aspect,
    spec: &crate::types::CanvasSpec,
) -> layout::Layout {
    let uniform = layout::uniform(picked.len(), aspect, spec);
    if heroes.is_empty() {
        return uniform;
    }
    // Fixed bar from the pre-eviction frame set: evicting frames must not
    // raise the bar, or the loop would chase its own tail.
    let floor = FLOOR_SLACK * uniform.min_cell_edge.min(spec.min_cell_edge() as f32);

    // Layout reads scores only to choose the neighbours that share a hero's
    // row; a dark backdrop earns that cell no more than it earns a hero's.
    let scores: Vec<f32> = picked
        .iter()
        .map(|f| match score::has_dark_backdrop(&f.gray) {
            true => -1.0,
            false => f.score.get(),
        })
        .collect();

    let mut enlarge = true;
    let mut kept: Vec<usize> = (0..picked.len()).collect();
    loop {
        let scores: Vec<f32> = kept.iter().map(|&i| scores[i]).collect();
        let hero_cells: Vec<usize> = heroes
            .iter()
            .map(|h| kept.binary_search(h).expect("heroes are never evicted"))
            .collect();
        let lay = layout::with_heroes(&scores, &hero_cells, aspect, spec, floor, enlarge);
        let readable = lay.min_cell_edge >= floor;
        let victim = weakest(picked, &kept, heroes, slots);
        // Without a victim only heroes are left: nothing to trade away.
        let Some(victim) = victim.filter(|_| !readable) else {
            heroes.copy_from_slice(&hero_cells);
            let mut index = 0..;
            picked.retain(|_| index.next().is_some_and(|i| kept.binary_search(&i).is_ok()));
            return lay;
        };
        if enlarge && picked.len() - kept.len() == picked.len() / MAX_DISPLACED {
            enlarge = false;
            kept = (0..picked.len()).collect();
            continue;
        }
        kept.retain(|&i| i != victim);
    }
}

/// The normal frame among `kept` to evict next: the lowest-scored one, but a
/// frame that is alone in its time slot goes last, so heroes do not open the
/// holes that selection just closed.
fn weakest(
    picked: &[ScoredFrame],
    kept: &[usize],
    heroes: &[usize],
    slots: &score::Slots,
) -> Option<usize> {
    let slot = |i: usize| slots.of(&picked[i]);
    let alone = |i: usize| kept.iter().filter(|&&k| slot(k) == slot(i)).count() == 1;
    kept.iter()
        .copied()
        .filter(|i| !heroes.contains(i))
        .min_by(|&a, &b| {
            let score = |i: usize| picked[i].score.get();
            alone(a).cmp(&alone(b)).then(score(a).total_cmp(&score(b)))
        })
}

/// Extract frames at `indices` from `frames` without cloning.
pub fn extract_selected(
    frames: &mut Vec<ScoredFrame>,
    mut indices: Vec<usize>,
) -> Vec<ScoredFrame> {
    indices.sort_unstable_by(|a, b| b.cmp(a));
    let mut picked = Vec::with_capacity(indices.len());
    for i in indices {
        picked.push(frames.swap_remove(i));
    }
    picked.sort_by_key(|f| f.ts);
    picked
}

/// Freeze the picked frames into a metadata draft: time span, frame count,
/// hero key-frame entries, and the layout template label.
pub fn build_grid_draft(
    picked: &[ScoredFrame],
    heroes: &[usize],
    template: LayoutKind,
) -> GridDraft {
    let (first, last) = (
        picked.first().map(|f| f.ts.get()).unwrap_or(0.0),
        picked.last().map(|f| f.ts.get()).unwrap_or(0.0),
    );
    let key_frames = heroes
        .iter()
        .map(|&i| KeyFrameMeta {
            timestamp: crate::types::format_ts(picked[i].ts.get()),
            score: picked[i].score.get().round() as u32,
            grid_position: GridPosition::Hero,
        })
        .collect();
    GridDraft {
        time_range: TimeRange::new(first, last).expect("picked frames are ts-sorted ascending"),
        total_frames: picked.len(),
        key_frames,
        layout: template,
    }
}

fn chunk_span(chunk: &[ScoredFrame]) -> f32 {
    match (chunk.first(), chunk.last()) {
        (Some(a), Some(b)) => (b.ts.get() - a.ts.get()).max(0.0),
        _ => 0.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{GrayImage, RgbImage};
    use std::sync::Arc;

    fn frame(ts: f32) -> ScoredFrame {
        use crate::types::{SceneDiff, Score, Ts};
        ScoredFrame {
            ts: Ts::new(ts).expect("finite test ts"),
            gray: Arc::new(GrayImage::from_pixel(1, 1, image::Luma([128]))),
            rgb: Arc::new(RgbImage::new(1, 1)),
            score: Score::new(0.0).expect("zero score is valid"),
            scene_diff: SceneDiff::new(0.0).expect("zero diff is valid"),
        }
    }

    #[test]
    fn extracts_selected_frames_sorted_by_ascending_ts() {
        let mut frames = vec![frame(5.0), frame(1.0), frame(9.0)];

        let picked = extract_selected(&mut frames, vec![0, 2]);

        let picked_ts: Vec<f32> = picked.iter().map(|f| f.ts.get()).collect();
        assert_eq!(picked_ts, vec![5.0, 9.0], "chosen frames sorted by ts");
        let remaining_ts: Vec<f32> = frames.iter().map(|f| f.ts.get()).collect();
        assert_eq!(
            remaining_ts,
            vec![1.0],
            "source keeps only the unselected frame"
        );
    }

    fn scored(ts: f32, score: f32) -> ScoredFrame {
        let mut f = frame(ts);
        f.score = crate::types::Score::new(score).expect("test score in 0..=100");
        f
    }

    #[test]
    fn evicts_weakest_frames_until_cells_stay_readable() {
        // 16 frames tile a 2048/512 square canvas at exactly the readable
        // floor; a hero must displace weak frames, not shrink everyone.
        let spec = crate::types::CanvasSpec::new(2048, 512).expect("valid test spec");
        let mut picked: Vec<ScoredFrame> = (0..16).map(|i| scored(i as f32, i as f32)).collect();
        let mut heroes = vec![15];

        let slots = score::Slots::new(&picked, 16);
        let lay = evict_for_heroes(&mut picked, &mut heroes, &slots, Aspect::SQUARE, &spec);

        assert!(picked.len() < 16, "hero displaced some frames");
        assert!(
            lay.min_cell_edge >= 512.0,
            "no cell below the readable floor: {}",
            lay.min_cell_edge
        );
        let hero = heroes[0];
        assert!(hero < picked.len(), "hero index stays aligned");
        assert_eq!(picked[hero].ts.get(), 15.0, "hero frame survived eviction");
        let min_kept = picked
            .iter()
            .map(|f| f.score.get())
            .fold(f32::INFINITY, f32::min);
        assert!(min_kept > 0.0, "the weakest frames were the ones evicted");
    }

    #[test]
    fn evicts_from_crowded_slots_before_opening_a_hole() {
        // The opening scores lowest but is the only frame of its slot.
        let spec = crate::types::CanvasSpec::new(2048, 512).expect("valid test spec");
        let mut picked: Vec<ScoredFrame> = (0..16)
            .map(|i| scored(if i == 0 { 0.0 } else { 30.0 + i as f32 }, i as f32))
            .collect();
        let mut heroes = vec![15];
        let slots = score::Slots::new(&picked, 16);

        evict_for_heroes(&mut picked, &mut heroes, &slots, Aspect::SQUARE, &spec);

        assert!(picked.len() < 16, "hero displaced some frames");
        assert_eq!(picked[0].ts.get(), 0.0, "the opening stays on the grid");
    }

    #[test]
    fn hero_shares_its_row_with_the_lit_neighbour() {
        let spec = crate::types::CanvasSpec::new(8000, 512).expect("valid test spec");
        let aspect = Aspect::new(16.0 / 9.0).expect("valid aspect");
        for (dark, lit) in [(3, 5), (5, 3)] {
            let mut picked: Vec<ScoredFrame> = (0..12).map(|i| scored(i as f32, 50.0)).collect();
            // The dark frame scores higher than the lit one.
            picked[dark].score = crate::types::Score::new(90.0).expect("test score in 0..=100");
            picked[dark].gray = Arc::new(GrayImage::new(1, 1));
            let slots = score::Slots::new(&picked, 12);

            let lay = evict_for_heroes(&mut picked, &mut [4], &slots, aspect, &spec);

            assert_eq!(picked.len(), 12, "no frame evicted");
            let width = |i: usize| lay.rects[i].expect("placed").w();
            assert_eq!(width(lit), width(4), "frame {lit} joins the hero row");
            assert!(width(dark) < width(4), "dark frame {dark} stays small");
        }
    }

    #[test]
    fn keeps_all_frames_when_hero_fits_free() {
        // An under-full grid has slack: the hero enlarges into free space and
        // nothing needs to go.
        let spec = crate::types::CanvasSpec::new(1024, 512).expect("valid test spec");
        let mut picked: Vec<ScoredFrame> =
            (0..4).map(|i| scored(i as f32, 50.0 + i as f32)).collect();
        let mut heroes = vec![3];

        let slots = score::Slots::new(&picked, 4);
        let lay = evict_for_heroes(&mut picked, &mut heroes, &slots, Aspect::SQUARE, &spec);

        assert_eq!(picked.len(), 4, "no frame evicted");
        assert_eq!(heroes, vec![3]);
        assert!(lay.min_cell_edge >= 512.0);
    }
}
