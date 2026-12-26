// SPDX-License-Identifier: Apache-2.0
//! [`splice`] on generated segment files. Each file shows white and sounds a tone
//! between its seconds 2 and 3, so the tests read from the decoded output where
//! picture and sound of a piece landed.

// The support module is shared between test binaries; each uses its own
// subset, so unused items are expected here.
#[allow(dead_code)]
mod support;

use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

use agent_video_core::config::Overrides;
use agent_video_core::error::{ErrorCode, Result};
use agent_video_core::event::Discard;
use agent_video_core::media::Stop;
use agent_video_core::media::audio::AudioSamples;
use agent_video_core::media::decode::{FrameSource, SampleSpec};
use agent_video_core::media::splice::{Piece, Spliced, Track, splice};
use agent_video_core::pipeline::{self, OutputSink, SubtitleSource};
use agent_video_core::source::Source;
use support::fixtures::live_piece;

/// Where MPEG timestamps start again at 0, in seconds.
const WRAP: f64 = (1u64 << 33) as f64 / 90_000.0;

/// Length of the silence that the AAC encoder puts before the first sample.
const PRIMING: f64 = 1024.0 / 48_000.0;

macro_rules! require_fixture {
    ($e:expr) => {
        match $e {
            Some(fx) => fx,
            None => {
                eprintln!("skipping: no ffmpeg CLI on PATH");
                return;
            }
        }
    };
}

fn piece(file: &Path, at: f64) -> Piece {
    Piece {
        file: file.to_path_buf(),
        at,
        first_pts: None,
    }
}

/// Splice into a fresh directory that is removed when the test ends.
fn spliced(tag: &str, tracks: &[Track]) -> (support::OutputDir, PathBuf, Result<Spliced>) {
    let dir = support::fresh_output_dir(tag);
    std::fs::create_dir_all(&*dir).expect("scratch dir");
    let out = dir.join("out.mp4");
    let result = splice(tracks, &out, &Stop::new());
    (dir, out, result)
}

fn assert_spans(actual: &[(f64, f64)], expected: &[(f64, f64)]) {
    let near = |a: f64, b: f64| (a - b).abs() < 0.08;
    assert!(
        actual.len() == expected.len()
            && actual
                .iter()
                .zip(expected)
                .all(|(a, e)| near(a.0, e.0) && near(a.1, e.1)),
        "{actual:?} is not {expected:?}"
    );
}

/// When each white stretch starts, and how many frames decode.
fn flashes(video: &Path) -> (Vec<f64>, usize) {
    let spec = SampleSpec::Fps {
        fps: 120.0,
        start: 0.0,
        end: None,
    };
    let source = Source::Local(video.to_path_buf());
    let mut frames = FrameSource::open(&source, spec, 64, None, &Discard).expect("video opens");
    let (mut starts, mut count, mut white) = (Vec::new(), 0, false);
    while let Some(frame) = frames.next_frame().expect("video decodes") {
        let now = frame.rgb.pixels().all(|p| p.0.iter().all(|&c| c > 220));
        if now && !white {
            starts.push(f64::from(frame.ts.get()));
        }
        white = now;
        count += 1;
    }
    (starts, count)
}

/// When each tone starts.
fn tones(video: &Path) -> Vec<f64> {
    let source = Source::Local(video.to_path_buf());
    let mut sound = AudioSamples::open(&source, &Stop::new())
        .expect("sound opens")
        .expect("has sound");
    let mut starts = Vec::new();
    let mut last = f64::NEG_INFINITY;
    let block = NonZeroUsize::new(16_000).expect("nonzero");
    while let Some(chunk) = sound.next_chunk(block).expect("sound decodes") {
        for (i, sample) in chunk.samples.iter().enumerate() {
            if sample.abs() > 0.25 {
                let at = chunk.start.advance(i).seconds();
                if at - last > 0.5 {
                    starts.push(at);
                }
                last = at;
            }
        }
    }
    starts
}

fn assert_times(what: &str, actual: &[f64], expected: &[f64]) {
    assert!(
        actual.len() == expected.len()
            && actual
                .iter()
                .zip(expected)
                .all(|(a, e)| (a - e).abs() < 0.05),
        "{what}: {actual:?} is not {expected:?}"
    );
}

#[test]
fn starts_a_muxed_piece_at_zero() {
    let fx = require_fixture!(live_piece("muxed.ts", 86_705.239, "640x360", &[]));
    let track = Track {
        pieces: vec![piece(&fx.media, 0.0)],
    };
    let (_dir, out, result) = spliced("splice-muxed", &[track]);
    let result = result.expect("splices");

    assert_spans(&result.picture, &[(0.0, 12.0)]);
    assert_spans(&result.sound.expect("has sound"), &[(0.0, 12.0)]);
    assert!((result.duration - 12.0).abs() < 0.08, "{}", result.duration);
    let (white, frames) = flashes(&out);
    assert_eq!(frames, 300, "no picture is lost");
    assert_times("picture", &white, &[2.0]);
    assert_times("sound", &tones(&out), &[2.0]);
}

#[test]
fn leaves_sound_that_starts_late_in_its_piece_there() {
    let late = ["-af", "asetpts=PTS+7/TB"];
    let fx = require_fixture!(live_piece("muxed.ts", 60.0, "640x360", &late));
    let track = Track {
        pieces: vec![piece(&fx.media, 0.0)],
    };
    let (_dir, out, result) = spliced("splice-late-sound", &[track]);

    let result = result.expect("splices");
    assert_spans(&result.sound.expect("has sound"), &[(7.0, 19.0)]);
    assert_times("sound", &tones(&out), &[9.0]);
}

/// The playlists put the sound 0.3 s from where its timestamps put it. The
/// timestamps count, also when one of the two has wrapped and the other has not.
#[test]
fn keeps_separate_sound_in_step_by_timestamps() {
    let sound = require_fixture!(live_piece("sound.aac", 0.0, "64x64", &["-vn"]));
    for (start, offset) in [(5_000.0, 1.5), (WRAP - 2.0, 1.5), (WRAP - 2.0, 3.0)] {
        let picture = require_fixture!(live_piece("picture.ts", start, "640x360", &["-an"]));
        let tracks = [
            Track {
                pieces: vec![piece(&picture.media, 0.0)],
            },
            Track {
                pieces: vec![Piece {
                    file: sound.media.clone(),
                    at: offset - 0.3,
                    first_pts: Some((start + offset - PRIMING) % WRAP),
                }],
            },
        ];
        let (_dir, out, result) = spliced("splice-separate", &tracks);
        let result = result.expect("splices");

        assert_spans(&result.picture, &[(0.0, 12.0)]);
        assert_spans(
            &result.sound.expect("has sound"),
            &[(offset, offset + 12.0)],
        );
        assert_times("picture", &flashes(&out).0, &[2.0]);
        assert_times("sound", &tones(&out), &[offset + 2.0]);
    }
}

#[test]
fn leaves_out_sound_before_the_first_picture() {
    let picture = require_fixture!(live_piece("picture.ts", 5_000.0, "640x360", &["-an"]));
    // Start at the tone and repeat the first four seconds (4 * 48000 samples).
    let audio = [
        "-vn",
        "-af",
        "atrim=2:10,asetpts=PTS-STARTPTS,aloop=1:192000",
    ];
    let sound = require_fixture!(live_piece("sound.ts", 4_998.0, "64x64", &audio));
    let tracks = [(&picture, 2.0), (&sound, 0.0)].map(|(fx, at)| Track {
        pieces: vec![piece(&fx.media, at)],
    });
    let (_dir, out, result) = spliced("splice-early-sound", &tracks);
    let result = result.expect("splices");

    assert_eq!(result.lead, 2.0);
    assert_spans(&result.picture, &[(0.0, 12.0)]);
    assert_spans(&result.sound.expect("has sound"), &[(0.0, 10.0)]);
    assert_times("picture", &flashes(&out).0, &[2.0]);
    assert_times("sound", &tones(&out), &[2.0]);
    let duration = agent_video_core::probe::probe_duration(&Source::Local(out), &Stop::new())
        .expect("container duration");
    assert_times("duration", &[f64::from(duration)], &[result.duration]);
}

/// At one picture a second the file has two seconds of sound in front of the first
/// picture, although they are heard after it.
#[test]
fn keeps_sound_that_is_only_stored_before_the_first_picture() {
    let slow = ["-r", "1", "-tune", "zerolatency"];
    let fx = require_fixture!(live_piece("muxed.ts", 60.0, "640x360", &slow));
    let track = Track {
        pieces: vec![piece(&fx.media, 0.0)],
    };
    let (_dir, out, result) = spliced("splice-slow-picture", &[track]);

    let result = result.expect("splices");
    assert_spans(&result.sound.expect("has sound"), &[(0.0, 12.0)]);
    assert_times("sound", &tones(&out), &[2.0]);
}

#[test]
fn falls_back_to_the_playlist_when_the_clocks_are_not_shared() {
    let picture = require_fixture!(live_piece("picture.ts", 5_000.0, "640x360", &["-an"]));
    let sound = require_fixture!(live_piece("sound.aac", 0.0, "64x64", &["-vn"]));
    let tracks = [&picture, &sound].map(|fx| Track {
        pieces: vec![piece(&fx.media, 0.0)],
    });
    let (_dir, out, result) = spliced("splice-unshared", &tracks);
    result.expect("splices");
    assert_times("sound", &tones(&out), &[2.0]);
}

/// A piece in the middle that is no media is a hole too.
#[test]
fn keeps_a_hole_and_the_time_after_it() {
    let first = require_fixture!(live_piece("muxed.ts", 86_705.239, "640x360", &[]));
    let second = require_fixture!(live_piece("muxed.ts", 20.0, "640x360", &[]));
    let junk = support::fresh_output_dir("splice-junk");
    std::fs::create_dir_all(&*junk).expect("scratch dir");
    let junk = junk.join("junk.ts");
    std::fs::write(&junk, "<html>not found</html>").expect("junk piece");
    let track = Track {
        pieces: vec![
            piece(&first.media, 0.0),
            piece(&junk, 12.0),
            piece(&second.media, 40.0),
        ],
    };
    let (dir, out, result) = spliced("splice-hole", &[track]);
    let result = result.expect("splices");

    assert_spans(&result.picture, &[(0.0, 12.0), (40.0, 52.0)]);
    assert_spans(
        &result.sound.expect("has sound"),
        &[(0.0, 12.0), (40.0, 52.0)],
    );
    assert_times("picture", &flashes(&out).0, &[2.0, 42.0]);
    assert_times("sound", &tones(&out), &[2.0, 42.0]);

    let grids = dir.join("grids");
    pipeline::process(
        &Source::Local(out),
        OutputSink::Files(&grids),
        &support::config(512, Overrides::default()),
        pipeline::ProcessOpts {
            threads: 0,
            max_in_flight: pipeline::DEFAULT_IN_FLIGHT,
            subs: SubtitleSource::Auto,
            window: None,
            stop: Stop::new(),
            events: &Discard,
        },
    )
    .expect("the pipeline reads the file");
    let meta = support::read_metadata(&grids);
    let end = meta.grids.last().expect("has grids").time_range.end();
    // Not always the last second: frames that look alike are left out.
    assert!((42.0..=52.0).contains(&end), "the last frame is at {end}");
}

/// Parameter sets are in the stream in TS, and in the header of each piece in mp4.
#[test]
fn decodes_pieces_of_different_sizes() {
    for name in ["muxed.ts", "muxed.mp4"] {
        let wide = require_fixture!(live_piece(name, 1_892.0, "640x360", &[]));
        let small = require_fixture!(live_piece(name, 50.0, "320x240", &[]));
        let track = Track {
            pieces: vec![piece(&wide.media, 0.0), piece(&small.media, 12.0)],
        };
        let (_dir, out, result) = spliced("splice-sizes", &[track]);

        assert_spans(&result.expect("splices").picture, &[(0.0, 24.0)]);
        let (white, frames) = flashes(&out);
        assert_eq!(frames, 600, "{name}: all pictures decode");
        assert_times(name, &white, &[2.0, 14.0]);
        assert_times(name, &tones(&out), &[2.0, 14.0]);
    }
}

/// Packets a day away, at the start and at the end of a piece.
#[test]
fn drops_packets_on_another_clock() {
    let good = require_fixture!(live_piece("muxed.ts", 86_705.239, "640x360", &[]));
    let stray = require_fixture!(support::fixtures::corrupt_pts("splice-stray", 0.2, "PTS"));
    let read = |path: &Path| std::fs::read(path).expect("reading a fixture");
    let bytes = [read(&stray.media), read(&good.media), read(&stray.media)].concat();
    let dir = support::fresh_output_dir("splice-corrupt");
    std::fs::create_dir_all(&*dir).expect("scratch dir");
    let file = dir.join("piece.ts");
    std::fs::write(&file, bytes).expect("corrupt piece");
    let track = Track {
        pieces: vec![piece(&file, 0.0)],
    };
    let (_dir, out, result) = spliced("splice-corrupt-out", &[track]);

    assert_spans(&result.expect("splices").picture, &[(0.0, 12.0)]);
    // Readers count from the first picture.
    assert_times("picture", &flashes(&out).0, &[2.0]);
}

#[test]
fn refuses_parameter_sets_that_make_the_output_too_large() {
    let fx = require_fixture!(live_piece("picture.mp4", 0.0, "64x64", &["-an", "-g", "1"]));
    let mut bytes = std::fs::read(&fx.media).expect("fixture");
    // Pad the one picture parameter set by 60 KiB. It goes into all 300 keyframes.
    const PAD: u16 = 60 * 1024;
    let mut at = 0;
    for name in [
        b"moov", b"trak", b"mdia", b"minf", b"stbl", b"stsd", b"avc1", b"avcC",
    ] {
        at += bytes[at..].windows(4).position(|w| w == name).expect("box");
        let size = &mut bytes[at - 4..at];
        let old = u32::from_be_bytes(size.try_into().expect("size"));
        size.copy_from_slice(&(old + u32::from(PAD)).to_be_bytes());
    }
    let length = |i| u16::from_be_bytes([bytes[i], bytes[i + 1]]);
    let sps = at + 10;
    let pps = sps + 2 + usize::from(length(sps)) + 1;
    let len = length(pps);
    let end = pps + 2 + usize::from(len);
    bytes[pps..pps + 2].copy_from_slice(&(len + PAD).to_be_bytes());
    bytes.splice(end..end, std::iter::repeat_n(0xff, usize::from(PAD)));

    let dir = support::fresh_output_dir("splice-padded");
    std::fs::create_dir_all(&*dir).expect("scratch dir");
    let file = dir.join("piece.mp4");
    std::fs::write(&file, bytes).expect("padded fixture");
    let track = Track {
        pieces: vec![piece(&file, 0.0)],
    };
    let out = dir.join("out.mp4");
    let err = splice(&[track], &out, &Stop::new()).expect_err("growth limit");
    assert_eq!(err.code, ErrorCode::InputCorrupt);
    assert!(err.reason.contains("grow"), "{err}");
    assert!(!out.exists());
}

#[test]
fn fails_without_a_picture_or_an_output() {
    let fx = require_fixture!(live_piece("muxed.ts", 20.0, "640x360", &[]));
    let sound = require_fixture!(live_piece("sound.aac", 0.0, "64x64", &["-vn"]));
    let track = |file: &Path| {
        [Track {
            pieces: vec![piece(file, 0.0)],
        }]
    };

    let (_dir, out, result) = spliced("splice-no-picture", &track(&sound.media));
    let err = result.expect_err("sound alone is no video");
    assert_eq!(err.code, ErrorCode::InputCorrupt);
    assert!(!out.exists());

    let nowhere = out.with_file_name("missing").join("out.mp4");
    let err = splice(&track(&fx.media), &nowhere, &Stop::new()).expect_err("no such directory");
    assert_eq!(err.code, ErrorCode::OutputWriteFailed);

    let stop = Stop::new();
    stop.trip();
    splice(&track(&fx.media), &out, &stop).expect_err("stopped");
    assert!(!out.exists());
}
