// SPDX-License-Identifier: Apache-2.0
//! Keeps black frames out of the grids: fades between scenes, and lead-in or
//! tail black. A cut to black is the largest scene difference a video can have,
//! so scoring alone would hand these frames the hero cells.

use std::sync::Arc;

use image::GrayImage;

use crate::types::Ts;

use super::candidates::HashedFrame;

/// Luma up to which a pixel shows nothing, decode noise included.
const BLACK_LUMA: u8 = 8;
/// Share of black pixels in a frame that shows nothing.
const BLACK_SHARE: f32 = 0.995;
/// Luma up to which a pixel counts as dark backdrop.
const DARK_LUMA: u8 = 24;
/// Share of dark pixels from which a frame has a dark backdrop.
const DARK_SHARE: f32 = 0.8;
/// Sobel magnitude of an edge a viewer sees: a step of 32 luma levels.
const VISIBLE_EDGE: i32 = 128;
/// Weaker bound for the reference: a translucent overlay loses contrast over a
/// bright scene.
const REFERENCE_EDGE: i32 = 32;
/// Share of a frame's visible edges that must continue in the reference.
/// White text over a white scene has no edges there, so this stays far below
/// 1; unrelated text on black reaches a third of it by chance.
const CONTINUED_SHARE: f32 = 0.5;
/// Share of visible edges that may contradict the reference, as compression
/// noise does. A two-letter caption next to a watermark is already above it.
const CONTRADICTED_SHARE: f32 = 0.02;
/// How much darker the reference may be where an overlay is lit.
const OVERLAY_LUMA_SLACK: u8 = 48;

/// Drops frames that show nothing of the video, in timestamp order.
///
/// Two kinds qualify: a black frame, and a black frame under an overlay that
/// also covers the scene before it (watermark, channel logo). The overlay is
/// recognized by its edges: they sit at the same pixels in the last lit frame,
/// or on a spot too bright there to show them. Text on black that is new, such
/// as a title card or a terminal, contradicts the lit frame and stays.
///
/// A video with nothing but black frames still yields its first one: "it is
/// black" is an answer, an empty run is an error.
pub struct BlankFilter {
    /// Longest distance to the lit frame that can explain an overlay. Beyond
    /// it the darkness is part of the video, not a transition.
    max_reference_age: f32,
    lit: Option<(Ts, Arc<GrayImage>)>,
    only_black: Option<HashedFrame>,
    seen_visible: bool,
}

impl BlankFilter {
    /// `max_reference_age` is in seconds.
    pub fn new(max_reference_age: f32) -> Self {
        Self {
            max_reference_age,
            lit: None,
            only_black: None,
            seen_visible: false,
        }
    }

    /// Pass a frame through unless it is blank.
    pub fn admit(&mut self, sample: HashedFrame) -> Option<HashedFrame> {
        let gray = &sample.frame.gray;
        let ts = sample.frame.ts;
        let dark = share_up_to(gray, DARK_LUMA) >= DARK_SHARE;
        if dark {
            let reference = self
                .lit
                .as_ref()
                .filter(|(lit, _)| ts.get() - lit.get() <= self.max_reference_age);
            if is_blank(gray, reference.map(|(_, gray)| gray.as_ref())) {
                if !self.seen_visible && self.only_black.is_none() {
                    self.only_black = Some(sample);
                }
                return None;
            }
        } else {
            self.lit = Some((ts, gray.clone()));
        }
        self.seen_visible = true;
        self.only_black = None;
        Some(sample)
    }

    /// The first frame of a video that never showed anything else.
    pub fn finish(&mut self) -> Option<HashedFrame> {
        self.only_black.take()
    }
}

/// Whether a frame with a dark backdrop shows nothing beyond what an overlay
/// already put on `reference`.
fn is_blank(gray: &GrayImage, reference: Option<&GrayImage>) -> bool {
    let reference = reference.filter(|r| r.dimensions() == gray.dimensions());
    let (width, height) = gray.dimensions();
    let (mut visible, mut continued, mut contradicted) = (0u32, 0u32, 0u32);
    for y in 1..height.saturating_sub(1) {
        for x in 1..width.saturating_sub(1) {
            let edge = sobel(gray, x, y);
            if norm_sq(edge) < VISIBLE_EDGE * VISIBLE_EDGE {
                continue;
            }
            visible += 1;
            match reference {
                Some(r) if continues(edge, sobel(r, x, y)) => continued += 1,
                Some(r) if could_hide(gray, r, x, y) => {}
                _ => contradicted += 1,
            }
        }
    }
    if visible == 0 {
        return share_up_to(gray, BLACK_LUMA) >= BLACK_SHARE;
    }
    let visible = visible as f32;
    continued as f32 >= CONTINUED_SHARE * visible
        && contradicted as f32 <= CONTRADICTED_SHARE * visible
}

/// Whether `reference` has an edge that points the same way, within 30 degrees.
fn continues(edge: (i32, i32), reference: (i32, i32)) -> bool {
    let dot = i64::from(edge.0 * reference.0 + edge.1 * reference.1);
    let norms = i64::from(norm_sq(edge)) * i64::from(norm_sq(reference));
    norm_sq(reference) >= REFERENCE_EDGE * REFERENCE_EDGE && dot > 0 && 4 * dot * dot >= 3 * norms
}

/// Whether the lit side of an edge at `(x, y)` could also be lit in
/// `reference`, where a bright scene hides the edge.
fn could_hide(gray: &GrayImage, reference: &GrayImage, x: u32, y: u32) -> bool {
    let (x, y) = (y - 1..=y + 1)
        .flat_map(|y| (x - 1..=x + 1).map(move |x| (x, y)))
        .max_by_key(|&(x, y)| gray.get_pixel(x, y).0[0])
        .expect("a 3x3 neighborhood is not empty");
    let lit = gray.get_pixel(x, y).0[0];
    reference.get_pixel(x, y).0[0].saturating_add(OVERLAY_LUMA_SLACK) >= lit
}

fn norm_sq((x, y): (i32, i32)) -> i32 {
    x * x + y * y
}

/// Sobel gradient at an interior pixel.
fn sobel(gray: &GrayImage, x: u32, y: u32) -> (i32, i32) {
    let at = |dx: u32, dy: u32| i32::from(gray.get_pixel(x + dx - 1, y + dy - 1).0[0]);
    let gx = at(2, 0) + 2 * at(2, 1) + at(2, 2) - at(0, 0) - 2 * at(0, 1) - at(0, 2);
    let gy = at(0, 2) + 2 * at(1, 2) + at(2, 2) - at(0, 0) - 2 * at(1, 0) - at(2, 0);
    (gx, gy)
}

fn share_up_to(gray: &GrayImage, luma: u8) -> f32 {
    let pixels = gray.as_raw();
    let count = pixels.iter().filter(|&&p| p <= luma).count();
    count as f32 / pixels.len().max(1) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::CandidateFrame;
    use image::{Luma, RgbImage};
    use image_hasher::ImageHash;

    /// A frame of `luma` pixels at `ts`.
    fn frame(ts: f32, luma: impl Fn(u32, u32) -> u8) -> HashedFrame {
        HashedFrame {
            frame: CandidateFrame {
                ts: Ts::new(ts).expect("finite timestamp"),
                gray: Arc::new(GrayImage::from_fn(128, 72, |x, y| Luma([luma(x, y)]))),
                rgb: Arc::new(RgbImage::new(1, 1)),
            },
            hash: ImageHash::from_bytes(&[0; 8]).expect("64-bit hash"),
            mean_luma: 0.0,
        }
    }

    fn black(_: u32, _: u32) -> u8 {
        2
    }

    /// A busy lit scene: dark on the left, white on the right.
    fn scene(x: u32, y: u32) -> u8 {
        if x >= 80 {
            250
        } else {
            60 + (x * 7 + y * 13) as u8 % 64
        }
    }

    /// Bars of light text in the bottom rows, over `under`.
    fn watermarked(under: impl Fn(u32, u32) -> u8) -> impl Fn(u32, u32) -> u8 {
        move |x, y| {
            if (60..68).contains(&y) && (8..120).contains(&x) && (x / 3).is_multiple_of(2) {
                240
            } else {
                under(x, y)
            }
        }
    }

    fn caption(x: u32, y: u32) -> u8 {
        if (30..38).contains(&y) && (40..64).contains(&x) && (x / 3).is_multiple_of(2) {
            240
        } else {
            2
        }
    }

    /// Timestamps that come out of the filter for `frames`.
    fn kept(frames: Vec<HashedFrame>) -> Vec<f32> {
        let mut filter = BlankFilter::new(5.0);
        let mut out: Vec<HashedFrame> = Vec::new();
        for frame in frames {
            out.extend(filter.admit(frame));
        }
        out.extend(filter.finish());
        out.iter().map(|sample| sample.frame.ts.get()).collect()
    }

    #[test]
    fn drops_black_around_and_between_scenes() {
        let frames = vec![
            frame(0.0, black),
            frame(1.0, scene),
            frame(2.0, black),
            frame(3.0, scene),
            frame(60.0, black),
        ];
        assert_eq!(kept(frames), [1.0, 3.0]);
    }

    #[test]
    fn drops_black_under_a_watermark_the_scene_also_has() {
        let frames = vec![
            frame(1.0, watermarked(scene)),
            frame(2.0, watermarked(black)),
            frame(3.0, watermarked(scene)),
        ];
        assert_eq!(kept(frames), [1.0, 3.0]);
    }

    #[test]
    fn keeps_new_text_on_black() {
        let frames = vec![
            frame(0.0, caption),
            frame(1.0, watermarked(scene)),
            frame(2.0, caption),
            frame(3.0, watermarked(caption)),
        ];
        assert_eq!(kept(frames), [0.0, 1.0, 2.0, 3.0]);
    }

    #[test]
    fn keeps_watermarked_black_that_outlasts_a_transition() {
        let frames = vec![
            frame(1.0, watermarked(scene)),
            frame(4.0, watermarked(black)),
            frame(7.0, watermarked(black)),
        ];
        assert_eq!(kept(frames), [1.0, 7.0]);
    }

    #[test]
    fn keeps_dim_scenes_without_sharp_edges() {
        let dim = |x: u32, _: u32| (x / 6) as u8;
        assert_eq!(kept(vec![frame(1.0, scene), frame(2.0, dim)]), [1.0, 2.0]);
    }

    #[test]
    fn a_black_video_yields_one_frame() {
        assert_eq!(
            kept(vec![
                frame(0.0, black),
                frame(1.0, black),
                frame(2.0, black)
            ]),
            [0.0]
        );
    }
}
