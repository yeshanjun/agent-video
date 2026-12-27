// SPDX-License-Identifier: Apache-2.0
//! Scoring chunks over admitted frames: time buckets, sparse-bucket merging,
//! and boundary context. Under-full buckets merge until a grid can be filled.

use std::mem;
use std::sync::Arc;

use image::GrayImage;

use crate::types::CandidateFrame;

/// The time chunk that holds the instant `ts`: the grid is absolute, so a
/// window can start in the middle of a chunk. Pre-start frames (negative ts
/// from edit lists / decoder pre-roll) belong to the first chunk.
fn chunk_at(ts: f32, chunk_seconds: f32) -> usize {
    (ts / chunk_seconds).floor().max(0.0) as usize
}

/// How many time chunks `start..end` touches, which is the most grids a run
/// over it can give: sparse chunks merge.
pub fn chunk_count(start: f32, end: f32, chunk_seconds: f32) -> usize {
    let last = chunk_at(end.next_down().max(start), chunk_seconds);
    (last - chunk_at(start, chunk_seconds)).saturating_add(1)
}

/// One scoring batch and the grayscale immediately preceding its frames.
#[derive(Debug)]
pub(super) struct Chunk {
    /// Admitted frames in timestamp order.
    pub frames: Vec<CandidateFrame>,
    /// Boundary context from the previous scoring batch, if any.
    pub prev_tail: Option<Arc<GrayImage>>,
}

/// Groups admitted frames in timestamp order without retaining rejected samples.
pub(super) struct Chunker {
    chunk_seconds: f32,
    bucket: usize,
    frames: Vec<CandidateFrame>,
    prev_tail: Option<Arc<GrayImage>>,
}

impl Chunker {
    pub fn new(chunk_seconds: f32) -> Self {
        Self {
            chunk_seconds,
            bucket: 0,
            frames: Vec::new(),
            prev_tail: None,
        }
    }

    /// ProcessState checks timestamp order before filtering, so only the
    /// current bucket can still grow. Merge sparse buckets forward until a
    /// boundary where the accumulated frames can fill a grid.
    pub fn push(&mut self, frame: CandidateFrame, capacity: usize) -> Option<Chunk> {
        let bucket = chunk_at(frame.ts.get(), self.chunk_seconds);
        let sealed = if bucket > self.bucket && self.frames.len() >= capacity {
            self.finish()
        } else {
            None
        };
        self.bucket = bucket;
        self.frames.push(frame);
        sealed
    }

    /// Flush even an underfull tail. Retain its last grayscale for the
    /// scene difference at the start of the next batch.
    pub fn finish(&mut self) -> Option<Chunk> {
        let tail = self.frames.last()?.gray.clone();
        Some(Chunk {
            frames: mem::take(&mut self.frames),
            prev_tail: self.prev_tail.replace(tail),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Ts;
    use image::{GrayImage, RgbImage};
    use std::sync::Arc;

    /// A minimal candidate frame: the chunker reads only `ts` (placement) and
    /// `gray`/`rgb` handles (boundary context and scoring payload).
    fn frame(ts: f32) -> CandidateFrame {
        CandidateFrame {
            ts: Ts::new(ts).expect("finite test ts"),
            gray: Arc::new(GrayImage::new(1, 1)),
            rgb: Arc::new(RgbImage::new(1, 1)),
        }
    }

    /// Collect the timestamps of each emitted chunk.
    fn chunk_ts(events: &[Chunk]) -> Vec<Vec<f32>> {
        events
            .iter()
            .map(|chunk| chunk.frames.iter().map(|f| f.ts.get()).collect())
            .collect()
    }

    #[test]
    fn seals_a_chunk_once_the_next_time_chunk_opens() {
        let mut chunker = Chunker::new(60.0);

        let mut events = Vec::new();
        for ts in [0.0, 10.0, 20.0, 30.0] {
            events.extend(chunker.push(frame(ts), 4));
        }
        assert!(
            chunk_ts(&events).is_empty(),
            "the open chunk stays buffered until a later chunk starts"
        );

        events.extend(chunker.push(frame(65.0), 4));
        assert_eq!(
            chunk_ts(&events),
            vec![vec![0.0, 10.0, 20.0, 30.0]],
            "crossing the boundary seals the full previous chunk"
        );
    }

    #[test]
    fn places_pre_start_frames_in_the_first_chunk() {
        let mut chunker = Chunker::new(60.0);

        let mut events = Vec::new();
        for ts in [-0.5, 0.0, 10.0, 20.0] {
            events.extend(chunker.push(frame(ts), 4));
        }
        events.extend(chunker.push(frame(65.0), 4));

        assert_eq!(
            chunk_ts(&events),
            vec![vec![-0.5, 0.0, 10.0, 20.0]],
            "pre-roll frames join the first chunk, not a phantom bucket"
        );
    }

    #[test]
    fn merges_sparse_chunks_until_capacity() {
        let mut chunker = Chunker::new(60.0);

        // One frame per chunk at capacity 4: the throttle merges them forward.
        let mut events = Vec::new();
        for ts in [0.0, 65.0, 130.0, 195.0, 260.0] {
            events.extend(chunker.push(frame(ts), 4));
        }

        assert_eq!(
            chunk_ts(&events),
            vec![vec![0.0, 65.0, 130.0, 195.0]],
            "sparse chunks merge into one full grid"
        );
    }

    #[test]
    fn finish_flushes_the_underfull_tail_chunk() {
        let mut chunker = Chunker::new(60.0);

        for ts in [0.0, 10.0] {
            chunker.push(frame(ts), 4);
        }
        let events = chunker.finish();

        assert_eq!(chunk_ts(events.as_slice()), vec![vec![0.0, 10.0]]);
    }

    #[test]
    fn threads_boundary_context_between_chunks() {
        let mut chunker = Chunker::new(60.0);

        let mut events = Vec::new();
        for ts in [0.0, 10.0, 65.0, 70.0] {
            events.extend(chunker.push(frame(ts), 2));
        }
        events.extend(chunker.finish());

        let tails: Vec<bool> = events
            .iter()
            .map(|chunk| chunk.prev_tail.is_some())
            .collect();
        assert_eq!(
            tails,
            vec![false, true],
            "first chunk has no predecessor; the second scores against the first's tail"
        );
    }
}
