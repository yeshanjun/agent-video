// SPDX-License-Identifier: Apache-2.0
//! Grid geometry. Pure calculation — no image operations.
//!
//! The layout is justified: frames are partitioned into rows, every row spans
//! the full canvas width, and each cell keeps the source aspect ratio exactly.
//! Cell counts may differ between rows (so cell sizes vary slightly row to
//! row), but rows always fill their width — the canvas is tiled completely,
//! with no filler cells, by construction.
//!
//! Cells run in time order, left to right and then top to bottom, for
//! landscape and portrait sources alike. A hero is enlarged inside a row at its
//! own place in time: that row holds fewer cells than the others, and the
//! hero's neighbours in time share it.
//! [`CanvasSpec::edge`] caps the longer canvas edge; row lengths are chosen so
//! the canvas stays roughly square, which maximizes the pixel budget a VLM
//! actually sees. The template ([`LayoutKind`]) simply labels the hero count
//! for metadata.

use crate::types::{Aspect, CanvasSpec, LayoutKind, Rect};

/// A computed grid: one rectangle per frame (in input order) plus canvas size
/// and the template name driven by hero count.
#[derive(Debug, Clone)]
pub struct Layout {
    /// Pixel cell per frame, indexed as the input frames were. `None` when
    /// rounding on an over-packed canvas left the frame no non-degenerate
    /// cell — composition skips it. Capacity-driven callers never see it in
    /// practice.
    pub rects: Vec<Option<Rect>>,
    /// Canvas width in pixels.
    pub canvas_w: u32,
    /// Canvas height in pixels.
    pub canvas_h: u32,
    /// Shorter edge of the smallest cell, before rounding to pixels.
    pub min_cell_edge: f32,
    /// Template for metadata, named by hero count.
    pub template: LayoutKind,
}

/// How much more a hero's size counts than a normal frame's: a hero is worth
/// ~4 normal cells of area (2× per edge).
const HERO_WEIGHT: usize = 4;
/// Beyond this many times the edge of the smallest cell, a larger cell counts
/// for nothing: it would crowd out the rest.
const MAX_ENLARGEMENT: f32 = 2.0;
/// Enlarged heroes give way to equal cells when these make them this much
/// larger per edge. It matters for a handful of frames, where the alternative
/// is one long row.
const EQUAL_CELLS_GAIN: f32 = 1.25;
/// Cost of a dark frame in a hero row, in units of the canvas width: about
/// what a row of four is taller than a row of five.
const DARK_PROMOTION_COST: f64 = 0.05;
/// Cost of the lowest-scored lit frame in a hero row. Small enough to decide
/// only between partitions of about the same height.
const LOW_SCORE_PROMOTION_COST: f64 = 0.001;

/// How many cells fit on the canvas at the minimum readable cell size.
///
/// An estimate: treats the canvas as square with edge [`CanvasSpec::edge`],
/// while the layout only keeps it roughly square. A cell's shorter edge is
/// `min_cell_edge`, so its area is `min_cell_edge² × max(aspect, 1/aspect)`.
/// Returns at least 1.
pub fn grid_capacity(spec: &CanvasSpec, aspect: Aspect) -> usize {
    let aspect = aspect.get();
    let edge = spec.edge() as f32;
    let long_ratio = aspect.max(1.0 / aspect);
    let cell_area = (spec.min_cell_edge() as f32).powi(2) * long_ratio;
    ((edge * edge) / cell_area).floor().max(1.0) as usize
}

fn template_kind(hero_count: usize) -> LayoutKind {
    match hero_count {
        0 => LayoutKind::Uniform,
        1 => LayoutKind::HeroLeft,
        2 => LayoutKind::DualHero,
        _ => LayoutKind::TopStrip,
    }
}

/// Lay out `n` frames, given in time order, in rows of about equal length.
/// `aspect` is the source frame `w/h` — finite and positive by [`Aspect`]'s
/// construction, so the geometry cannot round into a NaN canvas.
pub fn uniform(n: usize, aspect: Aspect, spec: &CanvasSpec) -> Layout {
    if n == 0 {
        return place(&[], 0, aspect, spec);
    }
    // Whole rows rarely make an exact square, and a row of portrait cells is a
    // coarse step in height: one row more or less can hold larger cells.
    let near_square = n.div_ceil(target_row_len(n, aspect));
    let best = (near_square.saturating_sub(1).max(1)..=(near_square + 1).min(n))
        .map(|row_count| {
            // Row lengths differ by at most one.
            let (base, extra) = (n / row_count, n % row_count);
            let rows = (0..row_count)
                .map(|i| base + usize::from(i < extra))
                .collect();
            Candidate::new(rows, &vec![false; n], aspect, spec, f32::INFINITY)
        })
        .reduce(|best, next| if next.beats(&best) { next } else { best })
        .expect("the range holds near_square");
    place(&best.rows, 0, aspect, spec)
}

/// Lay out the frames whose scores are given (one per frame, in time order)
/// and enlarge those that `heroes` lists by index.
///
/// Among the partitions into consecutive rows, one that keeps every cell's
/// shorter edge at `floor` pixels or above wins; then the one with the best
/// cell sizes, heroes counting [`HERO_WEIGHT`] times. A row without a hero
/// never has larger cells than a row with one. With `enlarge` its cells are
/// smaller, even below `floor`, unless equal cells make the heroes
/// [`EQUAL_CELLS_GAIN`] times larger.
///
/// Scores (`0..=100`, negative for a dark backdrop) only decide which of its
/// neighbours a hero takes into its row.
pub fn with_heroes(
    scores: &[f32],
    heroes: &[usize],
    aspect: Aspect,
    spec: &CanvasSpec,
    floor: f32,
    enlarge: bool,
) -> Layout {
    let n = scores.len();
    let mut is_hero = vec![false; n];
    for &h in heroes {
        if let Some(slot) = is_hero.get_mut(h) {
            *slot = true;
        }
    }
    let hero_count = is_hero.iter().filter(|&&h| h).count();
    if hero_count == 0 {
        return uniform(n, aspect, spec);
    }

    let target = target_row_len(n + (HERO_WEIGHT - 1) * hero_count, aspect);
    let mut larger: Option<Candidate> = None;
    // Equal cells allowed, not required.
    let mut equal: Option<Candidate> = None;
    for normal_max in target.saturating_sub(1).max(1)..=target + 2 {
        // Half as many cells already make a hero ~2× larger per edge.
        for hero_max in target.div_ceil(2)..=normal_max {
            for (best, normal_min) in [(&mut larger, hero_max + 1), (&mut equal, hero_max)] {
                let limits = RowLimits {
                    hero_max,
                    normal_min,
                    normal_max,
                };
                let Some(rows) = partition(scores, &is_hero, limits) else {
                    continue;
                };
                let candidate = Candidate::new(rows, &is_hero, aspect, spec, floor);
                if best.as_ref().is_none_or(|b| candidate.beats(b)) {
                    *best = Some(candidate);
                }
            }
        }
    }
    // The smallest `hero_max` always leaves a split: a hero takes a gap that is
    // too short for a row of its own, and `hero_max..=normal_max` adds up to
    // any longer gap.
    let equal = equal.expect("some row limits allow a split");
    let best = match larger {
        Some(larger) if enlarge && equal.hero_edge <= EQUAL_CELLS_GAIN * larger.hero_edge => larger,
        _ => equal,
    };
    place(&best.rows, hero_count, aspect, spec)
}

/// Cells per row for a roughly square canvas that holds `cells` equal cells.
fn target_row_len(cells: usize, aspect: Aspect) -> usize {
    ((cells as f32 / aspect.get()).sqrt().round() as usize).max(1)
}

/// Allowed row lengths, in cells.
#[derive(Clone, Copy)]
struct RowLimits {
    /// Longest row that holds a hero.
    hero_max: usize,
    /// Shortest row without a hero.
    normal_min: usize,
    /// Longest row without a hero; at least `hero_max`.
    normal_max: usize,
}

/// Split the frames into consecutive rows within `limits`, for the lowest
/// canvas at a given width. Returns the row lengths, or `None` when no split
/// fits the limits.
fn partition(scores: &[f32], is_hero: &[bool], limits: RowLimits) -> Option<Vec<usize>> {
    let n = scores.len();
    // best[end]: lowest cost of rows that cover frames `..end`, and the length
    // of the last one.
    let mut best: Vec<Option<(f64, usize)>> = vec![None; n + 1];
    best[0] = Some((0.0, 0));
    for end in 1..=n {
        let mut has_hero = false;
        let mut promotion = 0.0;
        for len in 1..=end.min(limits.normal_max) {
            let start = end - len;
            has_hero |= is_hero[start];
            promotion += match scores[start] {
                _ if is_hero[start] => 0.0,
                s if s < 0.0 => DARK_PROMOTION_COST,
                s => LOW_SCORE_PROMOTION_COST * f64::from(1.0 - s / 100.0),
            };
            if has_hero && len > limits.hero_max {
                break;
            }
            if !has_hero && len < limits.normal_min {
                continue;
            }
            let Some((before, _)) = best[start] else {
                continue;
            };
            let cost = before + 1.0 / len as f64 + if has_hero { promotion } else { 0.0 };
            // The margin absorbs rounding, so equal splits resolve the same way.
            if best[end].is_none_or(|(c, _)| cost < c - 1e-9) {
                best[end] = Some((cost, len));
            }
        }
    }
    let mut rows = Vec::new();
    let mut end = n;
    while end > 0 {
        let (_, len) = best[end]?;
        rows.push(len);
        end -= len;
    }
    rows.reverse();
    Some(rows)
}

/// A partition with the measures that rank it.
struct Candidate {
    rows: Vec<usize>,
    /// Shorter edge of the smallest cell, capped at the floor to reach.
    readable: f32,
    /// Weighted sum of the logarithms of the cell widths, each capped at
    /// [`MAX_ENLARGEMENT`] times the smallest.
    size: f32,
    /// Width of the smallest hero cell; infinite without heroes.
    hero_edge: f32,
}

impl Candidate {
    fn new(
        rows: Vec<usize>,
        is_hero: &[bool],
        aspect: Aspect,
        spec: &CanvasSpec,
        floor: f32,
    ) -> Self {
        let width = canvas_width(&rows, aspect, spec);
        let longest = rows.iter().copied().max().unwrap_or(1);
        let largest_counted = MAX_ENLARGEMENT * width / longest as f32;
        let (mut size, mut hero_edge) = (0.0, f32::INFINITY);
        let mut start = 0;
        for &len in &rows {
            let cell = width / len as f32;
            let heroes = is_hero[start..start + len].iter().filter(|&&h| h).count();
            size += (len + (HERO_WEIGHT - 1) * heroes) as f32 * cell.min(largest_counted).ln();
            if heroes > 0 {
                hero_edge = hero_edge.min(cell);
            }
            start += len;
        }
        Self {
            readable: min_cell_edge(&rows, width, aspect).min(floor),
            size,
            hero_edge,
            rows,
        }
    }

    fn beats(&self, other: &Self) -> bool {
        // Below a thousandth of a pixel the difference is rounding.
        if (self.readable - other.readable).abs() > 1e-3 {
            return self.readable > other.readable;
        }
        self.size > other.size
    }
}

/// Canvas width at which the longer canvas edge is `spec.edge()`.
fn canvas_width(rows: &[usize], aspect: Aspect, spec: &CanvasSpec) -> f32 {
    let height_ratio: f32 = rows
        .iter()
        .map(|&len| 1.0 / (len as f32 * aspect.get()))
        .sum();
    spec.edge() as f32 / height_ratio.max(1.0)
}

/// Shorter edge of the smallest cell on a canvas of the given width.
fn min_cell_edge(rows: &[usize], width: f32, aspect: Aspect) -> f32 {
    let longest = rows.iter().copied().max().unwrap_or(1);
    width / (longest as f32 * aspect.get().max(1.0))
}

/// Turn row lengths into pixel cells.
///
/// Every `as u32` below rounds a non-negative f32 bounded by `spec.edge()` (a
/// validated u32), so the casts cannot truncate a valid coordinate; float→int
/// `as` saturates rather than wrapping regardless.
fn place(rows: &[usize], hero_count: usize, aspect: Aspect, spec: &CanvasSpec) -> Layout {
    let width = if rows.is_empty() {
        0.0
    } else {
        canvas_width(rows, aspect, spec)
    };
    // Cell edges derive from shared rounded boundaries so rows tile without
    // gaps; a zero-extent boundary pair yields `None` (no degenerate Rect).
    let mut rects = Vec::with_capacity(rows.iter().sum());
    let mut y = 0.0_f32;
    for &len in rows {
        let k = len as f32;
        let row_h = width / (k * aspect.get());
        let y0 = y.round() as u32;
        let y1 = (y + row_h).round() as u32;
        for j in 0..len {
            let x0 = (j as f32 * width / k).round() as u32;
            let x1 = ((j + 1) as f32 * width / k).round() as u32;
            rects.push(Rect::new(x0, y0, x1 - x0, y1 - y0));
        }
        y += row_h;
    }

    Layout {
        rects,
        canvas_w: width.round() as u32,
        canvas_h: y.round() as u32,
        min_cell_edge: min_cell_edge(rows, width, aspect),
        template: template_kind(hero_count),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec() -> CanvasSpec {
        crate::types::CanvasSpec::new(8000, 512).expect("valid test spec")
    }

    fn asp(v: f32) -> Aspect {
        Aspect::new(v).expect("finite positive test aspect")
    }

    /// `n` frames of equal score with the given heroes, on the readable floor
    /// that the pipeline sets.
    fn layout(n: usize, heroes: &[usize], aspect: Aspect) -> Layout {
        let spec = spec();
        let floor = uniform(n, aspect, &spec).min_cell_edge.min(512.0);
        with_heroes(&vec![50.0; n], heroes, aspect, &spec, floor, true)
    }

    /// Rects are in bounds, non-overlapping, all placed, and tile the canvas
    /// completely — justified layout leaves no filler area by construction.
    fn assert_tiles(layout: &Layout) {
        let mut area = 0_u64;
        let rects: Vec<Rect> = layout
            .rects
            .iter()
            .map(|r| r.expect("every frame gets a cell"))
            .collect();
        for r in &rects {
            assert!(
                r.x() + r.w() <= layout.canvas_w && r.y() + r.h() <= layout.canvas_h,
                "rect {r:?} exceeds canvas {}x{}",
                layout.canvas_w,
                layout.canvas_h
            );
            area += u64::from(r.w()) * u64::from(r.h());
        }
        for i in 0..rects.len() {
            for j in (i + 1)..rects.len() {
                assert!(
                    !rects[i].overlaps(&rects[j]),
                    "overlap: {:?} vs {:?}",
                    rects[i],
                    rects[j]
                );
            }
        }
        assert_eq!(
            area,
            u64::from(layout.canvas_w) * u64::from(layout.canvas_h),
            "cells must tile the canvas with no holes"
        );
    }

    #[test]
    fn lays_out_uniform_landscape() {
        let l = uniform(12, asp(16.0 / 9.0), &spec());
        assert_eq!(l.template, LayoutKind::Uniform);
        assert_eq!(l.rects.len(), 12);
        assert_tiles(&l);
    }

    #[test]
    fn lays_out_uniform_portrait() {
        let l = uniform(12, asp(9.0 / 16.0), &spec());
        assert_tiles(&l);
        // Portrait cells are taller than wide.
        let r = l.rects[0].expect("cell placed");
        assert!(
            r.h() > r.w(),
            "portrait cell should be taller than wide: {r:?}"
        );
    }

    #[test]
    fn landscape_cell_is_wider_than_tall() {
        let l = uniform(12, asp(16.0 / 9.0), &spec());
        let r = l.rects[0].expect("cell placed");
        assert!(
            r.w() > r.h(),
            "landscape cell should be wider than tall: {r:?}"
        );
    }

    #[test]
    fn awkward_frame_count_still_tiles() {
        // 7 is prime: cannot tile a rectangle exactly.
        for n in [3, 5, 7, 11, 13] {
            let l = uniform(n, asp(16.0 / 9.0), &spec());
            assert_tiles(&l);
        }
    }

    #[test]
    fn cells_run_in_time_order_and_heroes_are_the_largest() {
        let aspects = [16.0 / 9.0, 4.0 / 3.0, 1.0, 3.0 / 4.0, 9.0 / 16.0, 2.4];
        for aspect in aspects.map(asp) {
            for n in (1..=16).chain([25, 36]) {
                let mut hero_sets: Vec<Vec<usize>> = vec![Vec::new()];
                for first in 0..n {
                    hero_sets.push(vec![first]);
                    for gap in [1, 2, 5].into_iter().filter(|gap| first + 2 * gap < n) {
                        hero_sets.push(vec![first + gap, first]);
                        hero_sets.push(vec![first + 2 * gap, first, first + gap]);
                    }
                }
                for heroes in hero_sets {
                    let case = format!("{n} frames, heroes {heroes:?}, aspect {aspect:?}");
                    let l = layout(n, &heroes, aspect);
                    assert_tiles(&l);
                    assert_eq!(l.canvas_w.max(l.canvas_h), 8000, "{case}");

                    let cells: Vec<Rect> = l.rects.iter().map(|r| r.expect("placed")).collect();
                    assert!(
                        cells.is_sorted_by_key(|r| (r.y(), r.x())),
                        "frame order is not reading order: {case}"
                    );
                    for r in &cells {
                        // Each edge is off by less than a pixel of rounding.
                        let a = aspect.get();
                        let error = (r.w() as f32 - r.h() as f32 * a).abs();
                        assert!(error <= 1.0 + a, "distorted: {case}");
                    }
                    let hero_rows: Vec<u32> = heroes.iter().map(|&h| cells[h].y()).collect();
                    let hero = heroes.iter().map(|&h| cells[h].w()).min();
                    let normal = cells.iter().filter(|r| !hero_rows.contains(&r.y()));
                    if let (Some(hero), Some(normal)) = (hero, normal.map(|r| r.w()).max()) {
                        // One pixel of rounding between equal cells.
                        assert!(normal <= hero + 1, "a hero is not the largest: {case}");
                    }
                }
            }
        }
    }

    #[test]
    fn hero_cell_is_larger_than_normal() {
        for aspect in [asp(16.0 / 9.0), asp(9.0 / 16.0)] {
            let l = layout(10, &[4], aspect);
            assert_eq!(l.template, LayoutKind::HeroLeft);
            let width = |i: usize| l.rects[i].expect("placed").w();
            assert!(width(4) > width(0) && width(4) > width(9), "{:?}", l.rects);
        }
    }

    #[test]
    fn deduplicates_repeated_hero_index() {
        // A repeated index must occupy one hero slot, not two. HERO_LEFT
        // (single hero) is the correct template.
        let l = layout(10, &[0, 0], asp(16.0 / 9.0));
        assert_eq!(l.template, LayoutKind::HeroLeft);
        assert_tiles(&l);
    }

    #[test]
    fn dual_hero_names_template() {
        let l = layout(10, &[0, 1], asp(16.0 / 9.0));
        assert_eq!(l.template, LayoutKind::DualHero);
        assert_tiles(&l);
    }

    #[test]
    fn three_heroes_make_top_strip() {
        let l = layout(12, &[0, 1, 2], asp(16.0 / 9.0));
        assert_eq!(l.template, LayoutKind::TopStrip);
        assert_tiles(&l);
    }

    #[test]
    fn hero_only_chunk_tiles_without_normals() {
        // Eviction can leave nothing but heroes; rows shrink to fit them.
        let l = layout(2, &[0, 1], asp(16.0 / 9.0));
        assert_eq!(l.template, LayoutKind::DualHero);
        assert_tiles(&l);
    }

    #[test]
    fn lower_quality_packs_more_frames_on_same_canvas() {
        // Quality trades per-cell size for capacity at a fixed canvas edge:
        // halving the cell floor quadruples how many frames fit.
        let hi = grid_capacity(
            &crate::types::CanvasSpec::new(8000, 512).expect("valid test spec"),
            Aspect::SQUARE,
        );
        let lo = grid_capacity(
            &crate::types::CanvasSpec::new(8000, 256).expect("valid test spec"),
            Aspect::SQUARE,
        );
        assert_eq!(lo, hi * 4);
    }

    #[test]
    fn extreme_aspect_keeps_capacity_positive() {
        // Aspect is finite and positive by construction; the arithmetic floor
        // must still never report zero capacity at the extremes.
        for aspect in [Aspect::from_dims(1, 4096), Aspect::from_dims(4096, 1)] {
            let aspect = aspect.expect("non-zero dims form an aspect");
            assert!(
                grid_capacity(&spec(), aspect) >= 1,
                "capacity stays positive for aspect {aspect:?}"
            );
        }
    }

    #[test]
    fn single_frame_fills_whole_canvas() {
        let l = uniform(1, Aspect::SQUARE, &spec());
        assert_eq!(l.rects.len(), 1);
        assert_tiles(&l);
        let r = l.rects[0].expect("cell placed");
        assert_eq!(r.w(), l.canvas_w);
        assert_eq!(r.h(), l.canvas_h);
    }
}
