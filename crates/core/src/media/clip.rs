// SPDX-License-Identifier: Apache-2.0
//! One window of the original sound, re-encoded as AAC in an ADTS stream.
//!
//! Second 0 of a clip is the window's start on the video clock: a stretch
//! without samples becomes silence, never a jump, so a time heard in the clip
//! and a time read on a frame differ by exactly that start.

use std::num::NonZeroUsize;

use ffmpeg::util::channel_layout::ChannelLayout;
use ffmpeg::util::format::sample::{Sample, Type};
use ffmpeg::util::frame;
use ffmpeg_next as ffmpeg;

use super::audio::{AudioSamples, SamplePos, WHISPER_SAMPLE_RATE};
use super::{Recv, Stop, classify_receive};
use crate::error::{Error, ErrorCode, Result};
use crate::source::Source;

/// MIME type of [`AudioClip::adts`].
pub const CLIP_MIME: &str = "audio/aac";

/// Speech stays clear at this rate in 16 kHz mono; music is recognizable.
const BIT_RATE: usize = 32_000;

/// Samples in one AAC-LC access unit.
const FRAME_SAMPLES: usize = 1024;

const PULL_SAMPLES: NonZeroUsize = NonZeroUsize::new(16 * FRAME_SAMPLES).expect("nonzero");

/// What [`record_clip`] found in the window.
#[derive(Debug)]
pub enum Recording {
    /// The source has no audio track.
    NoTrack,
    /// The track has no samples inside the window. The neighbours say where it
    /// does: the end of the sound before the window, the start of the sound after.
    Empty {
        before: Option<SamplePos>,
        after: Option<SamplePos>,
    },
    /// The window's sound.
    Clip(AudioClip),
}

/// The encoded sound of one window.
#[derive(Debug)]
pub struct AudioClip {
    /// AAC-LC, 16 kHz mono, every frame behind its own ADTS header.
    pub adts: Vec<u8>,
    /// End of the last sample on the video clock; earlier than the window's
    /// end when the track stops first or the clip is cut.
    pub sound_end: SamplePos,
    /// The byte limit ended the clip: the window holds more sound after
    /// `sound_end`.
    pub cut: bool,
}

/// Record `[start, end)` seconds of the source's best audio track, or as much
/// of its beginning as fits in `max_bytes`. A clip always holds some sound, so a
/// caller that resumes from its end moves forward under any limit.
///
/// Decodes from the head of the file, as transcription does: a seek would need
/// a second rule for placing samples on the video clock.
pub fn record_clip(
    source: &Source,
    stop: &Stop,
    start: f64,
    end: f64,
    max_bytes: usize,
) -> Result<Recording> {
    let position =
        |seconds| SamplePos::from_seconds(seconds).map_err(|e| encode_error("placing window", e));
    let (first, end) = (position(start)?, position(end)?);
    let Some(mut track) = AudioSamples::open(source, stop)? else {
        return Ok(Recording::NoTrack);
    };
    let mut encoder: Option<AdtsEncoder> = None;
    let mut cursor = first;
    let (mut before, mut after) = (None, None);
    while cursor < end
        && let Some(chunk) = track.next_chunk(PULL_SAMPLES)?
    {
        if chunk.start >= end {
            after = Some(chunk.start);
            break;
        }
        if chunk.end() <= first {
            before = Some(chunk.end());
            continue;
        }
        let from = first.samples_since(chunk.start);
        let until = end.samples_since(chunk.start).min(chunk.samples.len());
        let encoder = match &mut encoder {
            Some(encoder) => encoder,
            none => none.insert(AdtsEncoder::open()?),
        };
        encoder.silence(chunk.start.advance(from).samples_since(cursor))?;
        encoder.push(&chunk.samples[from..until])?;
        cursor = chunk.start.advance(until);
        if encoder.units_within(max_bytes) < encoder.unit_ends.len() {
            break;
        }
    }
    let Some(mut encoder) = encoder else {
        return Ok(Recording::Empty { before, after });
    };
    encoder.finish()?;
    let units = encoder.units_within(max_bytes);
    let cut = units < encoder.unit_ends.len();
    if cut {
        encoder.adts.truncate(encoder.unit_ends[units - 1]);
        cursor = first.advance((units - 1) * FRAME_SAMPLES);
    }
    Ok(Recording::Clip(AudioClip {
        adts: encoder.adts,
        sound_end: cursor,
        cut,
    }))
}

/// FFmpeg's native AAC encoder plus ADTS framing.
///
/// The encoder puts one frame (64 ms) of priming ahead of the first sample, and
/// ADTS has no field to declare it. Grid timestamps are whole seconds, so the
/// offset stays below what a reader can compare.
struct AdtsEncoder {
    encoder: ffmpeg::encoder::Audio,
    pending: Vec<f32>,
    pts: i64,
    adts: Vec<u8>,
    /// Where each access unit ends in `adts`: the places the stream can be cut.
    unit_ends: Vec<usize>,
}

impl AdtsEncoder {
    fn open() -> Result<Self> {
        let codec = ffmpeg::encoder::find(ffmpeg::codec::Id::AAC)
            .ok_or_else(|| encode_error("opening AAC encoder", ffmpeg::Error::EncoderNotFound))?;
        let open = || {
            let mut encoder = ffmpeg::codec::context::Context::new_with_codec(codec)
                .encoder()
                .audio()?;
            encoder.set_rate(WHISPER_SAMPLE_RATE as i32);
            encoder.set_channel_layout(ChannelLayout::MONO);
            encoder.set_format(Sample::F32(Type::Planar));
            encoder.set_bit_rate(BIT_RATE);
            encoder.set_time_base((1, WHISPER_SAMPLE_RATE as i32));
            encoder.open_as(codec)
        };
        Ok(Self {
            encoder: open().map_err(|e| encode_error("opening AAC encoder", e))?,
            pending: Vec::with_capacity(FRAME_SAMPLES),
            pts: 0,
            adts: Vec::new(),
            unit_ends: Vec::new(),
        })
    }

    /// How many leading units fit in `max_bytes`. At least two: the first is
    /// priming, and a clip without sound would leave nothing to resume from.
    fn units_within(&self, max_bytes: usize) -> usize {
        self.unit_ends
            .partition_point(|&end| end <= max_bytes)
            .max(2)
    }

    fn silence(&mut self, mut samples: usize) -> Result<()> {
        while samples > 0 {
            let take = samples.min(FRAME_SAMPLES);
            self.push(&[0.0; FRAME_SAMPLES][..take])?;
            samples -= take;
        }
        Ok(())
    }

    fn push(&mut self, mut samples: &[f32]) -> Result<()> {
        while !samples.is_empty() {
            let take = samples.len().min(FRAME_SAMPLES - self.pending.len());
            self.pending.extend_from_slice(&samples[..take]);
            samples = &samples[take..];
            if self.pending.len() == FRAME_SAMPLES {
                self.encode_pending()?;
            }
        }
        Ok(())
    }

    fn finish(&mut self) -> Result<()> {
        if !self.pending.is_empty() {
            self.encode_pending()?;
        }
        self.encoder
            .send_eof()
            .map_err(|e| encode_error("flushing AAC encoder", e))?;
        self.drain()
    }

    fn encode_pending(&mut self) -> Result<()> {
        let mut frame = frame::Audio::new(
            Sample::F32(Type::Planar),
            self.pending.len(),
            ChannelLayout::MONO,
        );
        frame.set_rate(WHISPER_SAMPLE_RATE);
        frame.set_pts(Some(self.pts));
        frame.plane_mut::<f32>(0).copy_from_slice(&self.pending);
        self.pts += self.pending.len() as i64;
        self.pending.clear();
        self.encoder
            .send_frame(&frame)
            .map_err(|e| encode_error("encoding AAC", e))?;
        self.drain()
    }

    fn drain(&mut self) -> Result<()> {
        let mut packet = ffmpeg::Packet::empty();
        loop {
            match classify_receive(self.encoder.receive_packet(&mut packet)) {
                Recv::Frame => {
                    let unit = packet.data().unwrap_or_default();
                    self.adts.extend_from_slice(&adts_header(unit.len())?);
                    self.adts.extend_from_slice(unit);
                    self.unit_ends.push(self.adts.len());
                }
                Recv::Drained => return Ok(()),
                Recv::Broken(e) => return Err(encode_error("encoding AAC", e)),
            }
        }
    }
}

/// The seven-byte ADTS header (ISO/IEC 13818-7) for one access unit:
/// MPEG-4 AAC-LC, 16 kHz, mono, no CRC.
fn adts_header(unit: usize) -> Result<[u8; 7]> {
    const LC_PROFILE: u8 = 1;
    const RATE_16_KHZ: u8 = 8;
    const MONO: u8 = 1;
    let len = unit + 7;
    if len >= 1 << 13 {
        return Err(encode_error("framing AAC", ffmpeg::Error::InvalidData));
    }
    Ok([
        0xff,
        0xf1,
        LC_PROFILE << 6 | RATE_16_KHZ << 2,
        MONO << 6 | (len >> 11) as u8,
        (len >> 3) as u8,
        (len << 5) as u8 | 0x1f,
        0xfc,
    ])
}

fn encode_error(context: &str, e: ffmpeg::Error) -> Error {
    Error::new(ErrorCode::EncodeFailed, format!("{context}: {e}"))
}
