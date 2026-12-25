// SPDX-License-Identifier: Apache-2.0
//! The original sound of a window, for the listener rather than the
//! recognizer: a model that hears audio gets tone, music and effects that a
//! transcript drops.

use std::path::Path;

use agent_video_core::media::Stop;
use agent_video_core::media::clip::{AudioClip, Recording, record_clip};
use agent_video_core::source::Source;
use agent_video_core::types::format_ts;

use crate::fault::Fault;
use crate::time::Window;

/// A shorter silent end than this is the usual mismatch between an audio and a
/// video track, not something to report.
const TAIL_SLACK_SECONDS: f64 = 1.0;

/// One recorded window; second 0 of the clip is the window's start.
#[derive(Debug)]
pub struct Sound {
    clip: AudioClip,
    window: Window,
}

/// Record the window's sound from a local file, or as much of its beginning as
/// fits in `max_bytes`. A silent source is the caller's to route around, so it
/// is a [`Fault::bad_input`] that names where sound exists.
pub fn record(media: &Path, window: Window, max_bytes: usize) -> Result<Sound, Fault> {
    let instead = "look at the frames instead (want: \"grids\", or `agent-video watch`)";
    match record_clip(
        &Source::Local(media.to_path_buf()),
        &Stop::new(),
        window.start(),
        window.end(),
        max_bytes,
    )? {
        Recording::Clip(clip) => Ok(Sound { clip, window }),
        Recording::NoTrack => Err(Fault::bad_input(format!(
            "this source has no audio track, so there is no sound to return; {instead}"
        ))),
        Recording::Empty { before, after } => {
            let at = |seconds: f64| format_ts(seconds as f32);
            let nearest = match (before, after) {
                (Some(before), _) => format!(
                    "the sound before it ends at {}; ask for a window before that, or",
                    at(before.seconds())
                ),
                (None, Some(after)) => format!(
                    "the sound starts at {}; ask for a window after that, or",
                    at(after.seconds())
                ),
                (None, None) => "the audio track holds no samples at all;".to_string(),
            };
            Err(Fault::bad_input(format!(
                "there is no sound between {} and {}: {nearest} {instead}",
                at(window.start()),
                at(window.end())
            )))
        }
    }
}

impl Sound {
    /// The clip: AAC in an ADTS stream.
    pub fn adts(&self) -> &[u8] {
        &self.clip.adts
    }

    /// Where the rest of the window starts, when the byte limit cut the clip.
    pub fn resumes_at(&self) -> Option<f64> {
        self.clip.cut.then(|| self.clip.sound_end.seconds())
    }

    /// Where the clip sits on the video's clock, for the reader who has to line
    /// it up with frames.
    pub fn describe(&self, source: &str) -> String {
        let start = self.window.start();
        let sound_end = self.clip.sound_end.seconds();
        let end = self.resumes_at().unwrap_or(self.window.end());
        let mut text = format!(
            "{source}: original sound {}-{}, on the same clock as the grids.",
            format_ts(start as f32),
            format_ts(end as f32),
        );
        if start > 0.0 {
            text.push_str(&format!(
                " The clip starts at 0, so add {start} seconds to a time in the clip to get the \
                 time in the video."
            ));
        }
        if end - sound_end > TAIL_SLACK_SECONDS {
            text.push_str(&format!(
                " The last sound in this window ends at {}, and the clip ends there.",
                format_ts(sound_end as f32)
            ));
        }
        text
    }
}
