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

/// A hero aims for twice the edge of a normal cell. Beyond that it would
/// crowd out the rest, so its extra size earns nothing.
const HERO_SCALE: usize = 2;
const HERO_WEIGHT: usize = HERO_SCALE * HERO_SCALE;
/// Enlarged heroes give way to equal cells when these make them this much
/// larger per edge. It matters for a handful of frames, where the alternative
/// is one long row.
const EQUAL_CELLS_GAIN: f32 = 1.25;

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
    let is_hero = vec![false; n];
    let best = (near_square.saturating_sub(1).max(1)..=(near_square + 1).min(n))
        .map(|row_count| {
            // Row lengths differ by at most one.
            let (base, extra) = (n / row_count, n % row_count);
            let rows = (0..row_count)
                .map(|i| base + usize::from(i < extra))
                .collect();
            Candidate::new(rows, &is_hero, aspect, spec, f32::INFINITY)
        })
        .reduce(|best, next| if next.beats(&best) { next } else { best })
        .expect("the range holds near_square");
    place(&best.rows, 0, aspect, spec)
}

/// Prefer shorter rows for heroes. When that costs frames, also return a
/// readable split allowing ties, if there is one, for the eviction limit.
pub fn with_heroes(
    scores: &[f32],
    heroes: &[usize],
    aspect: Aspect,
    spec: &CanvasSpec,
    floor: f32,
) -> (Layout, Option<Layout>) {
    let n = scores.len();
    let mut is_hero = vec![false; n];
    for &h in heroes {
        is_hero[h] = true;
    }
    let hero_count = is_hero.iter().filter(|&&h| h).count();
    let target = target_row_len(n + (HERO_WEIGHT - 1) * hero_count, aspect);
    let mut larger: Option<Candidate> = None;
    // Equal cells allowed, not required.
    let mut equal: Option<Candidate> = None;
    for normal_max in target.saturating_sub(1).max(1)..=target + 2 {
        for hero_max in target.div_ceil(HERO_SCALE)..=normal_max {
            for (best, min) in [(&mut larger, hero_max + 1), (&mut equal, hero_max)] {
                let Some(rows) = partition(scores, &is_hero, hero_max, min..=normal_max) else {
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
    let layout = |c: Candidate| place(&c.rows, hero_count, aspect, spec);
    if let Some(larger) = larger
        && equal.hero_edge <= EQUAL_CELLS_GAIN * larger.hero_edge
    {
        let fallback = (larger.readable < floor && equal.readable >= floor).then(|| layout(equal));
        return (layout(larger), fallback);
    }
    (layout(equal), None)
}

/// Cells per row for a roughly square canvas that holds `cells` equal cells.
fn target_row_len(cells: usize, aspect: Aspect) -> usize {
    ((cells as f32 / aspect.get()).sqrt().round() as usize).max(1)
}

/// Minimize height at a fixed width, charging a dark frame in a hero row
/// the difference between rows of four and five. Scores break ties.
fn partition(
    scores: &[f32],
    is_hero: &[bool],
    hero_max: usize,
    normal: std::ops::RangeInclusive<usize>,
) -> Option<Vec<usize>> {
    let n = scores.len();
    // Fixed-point height makes ties independent of the order of the rows.
    const WIDTH: u64 = 1_000_000_000;
    const DARK: u64 = WIDTH / 4 - WIDTH / 5;
    // best[end]: (height including dark frames, score deficit), last row length.
    let mut best = vec![None; n + 1];
    best[0] = Some(((0, 0.0), 0));
    for end in 1..=n {
        let mut has_hero = false;
        let (mut dark, mut deficit) = (0, 0.0);
        for len in 1..=end.min(*normal.end()) {
            let start = end - len;
            match scores[start] {
                _ if is_hero[start] => has_hero = true,
                s if s < 0.0 => dark += 1,
                s => deficit += 100.0 - s,
            }
            if has_hero && len > hero_max {
                break;
            }
            if !has_hero && len < *normal.start() {
                continue;
            }
            let Some(((height, score), _)) = best[start] else {
                continue;
            };
            let height = height + WIDTH / len as u64;
            let cost = if has_hero {
                (height + dark * DARK, score + deficit)
            } else {
                (height, score)
            };
            if best[end].is_none_or(|(c, _)| cost < c) {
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
    /// Shorter edge of the smallest cell, capped at the readable floor.
    readable: f32,
    /// Weighted sum of log widths, so doubling a cell offsets halving one.
    size: f32,
    /// Width of the smallest hero cell.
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
        let largest_counted = HERO_SCALE as f32 * width / longest as f32;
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

    fn layout(n: usize, heroes: &[usize], aspect: Aspect) -> Layout {
        let spec = spec();
        if heroes.is_empty() {
            return uniform(n, aspect, &spec);
        }
        with_heroes(&vec![50.0; n], heroes, aspect, &spec, 512.0).0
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
                    assert_eq!(l.rects.len(), n, "{case}");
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
    fn template_counts_distinct_heroes() {
        for (heroes, kind) in [
            (&[][..], LayoutKind::Uniform),
            (&[0, 0], LayoutKind::HeroLeft),
            (&[0, 1], LayoutKind::DualHero),
            (&[0, 1, 2], LayoutKind::TopStrip),
        ] {
            assert_eq!(layout(3, heroes, Aspect::SQUARE).template, kind);
        }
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
