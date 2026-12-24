// SPDX-License-Identifier: Apache-2.0
//! Keeps black frames out of the grids: fades between scenes, and lead-in or
//! tail black.

use super::candidates::HashedFrame;

/// Luma up to which a pixel shows nothing, decode noise included.
const BLACK_LUMA: u8 = 8;

/// Drops all-black frames, in timestamp order.
///
/// A dropped frame is gone from the answer, so only a frame without a single
/// visible pixel qualifies. Black under a watermark stays: telling it from a
/// title card or a dim scene is a guess, and the grid only denies such frames
/// the large cells (see [`crate::score::has_dark_backdrop`]).
///
/// A video with nothing but black frames still yields its first one: "it is
/// black" is an answer, an empty run is an error.
#[derive(Default)]
pub struct BlankFilter {
    only_black: Option<HashedFrame>,
    seen_visible: bool,
}

impl BlankFilter {
    /// Pass a frame through unless it is black.
    pub fn admit(&mut self, sample: HashedFrame) -> Option<HashedFrame> {
        if sample.frame.gray.as_raw().iter().all(|&p| p <= BLACK_LUMA) {
            if !self.seen_visible && self.only_black.is_none() {
                self.only_black = Some(sample);
            }
            return None;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{CandidateFrame, Ts};
    use image::{GrayImage, Luma, RgbImage};
    use image_hasher::ImageHash;
    use std::sync::Arc;

    /// A black frame at `ts` with one pixel of `luma`.
    fn frame(ts: f32, luma: u8) -> HashedFrame {
        let mut gray = GrayImage::from_pixel(128, 72, Luma([2]));
        gray.put_pixel(64, 36, Luma([luma]));
        HashedFrame {
            frame: CandidateFrame {
                ts: Ts::new(ts).expect("finite timestamp"),
                gray: Arc::new(gray),
                rgb: Arc::new(RgbImage::new(1, 1)),
            },
            hash: ImageHash::from_bytes(&[0; 8]).expect("64-bit hash"),
            mean_luma: 0.0,
        }
    }

    /// Timestamps that come out of the filter for `frames`.
    fn kept(frames: Vec<HashedFrame>) -> Vec<f32> {
        let mut filter = BlankFilter::default();
        let mut out: Vec<HashedFrame> = Vec::new();
        for frame in frames {
            out.extend(filter.admit(frame));
        }
        out.extend(filter.finish());
        out.iter().map(|sample| sample.frame.ts.get()).collect()
    }

    #[test]
    fn drops_only_frames_without_a_visible_pixel() {
        let frames = vec![
            frame(0.0, 2),
            frame(1.0, 200),
            frame(2.0, 8),
            frame(3.0, 24),
            frame(60.0, 2),
        ];
        assert_eq!(kept(frames), [1.0, 3.0]);
    }

    #[test]
    fn a_black_video_yields_one_frame() {
        assert_eq!(
            kept(vec![frame(0.0, 2), frame(1.0, 2), frame(2.0, 2)]),
            [0.0]
        );
    }
}
