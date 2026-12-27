// SPDX-License-Identifier: Apache-2.0
//! Real-decode integration tests over synthesized media (see
//! [`support::fixtures`]). Assertions cover timing, coverage, and decoded
//! geometry; color checks allow codec rounding instead of requiring exact pixels.

// The support module is shared with timeline_segments.rs; each test
// binary uses its own subset, so unused items are expected here.
#[allow(dead_code)]
mod support;

use agent_video_core::config::Overrides;
use agent_video_core::error::{Error, ErrorCode};
use agent_video_core::event::{Discard, Event, EventSink};
use agent_video_core::media::Stop;
use agent_video_core::media::audio::{AudioChunk, AudioSamples, WHISPER_SAMPLE_RATE};
use agent_video_core::media::clip::{Recording, record_clip};
use agent_video_core::media::decode::{FrameSource, RgbFrame, SampleSpec};
use agent_video_core::pipeline::{self, OutputSink, SubtitleSource, Window};
use agent_video_core::probe;
use agent_video_core::source::Source;
use agent_video_core::types::{GridImage, TimeRange};
use agent_video_core::wire;
use std::num::NonZeroUsize;

use std::path::{Path, PathBuf};

/// Wire timestamps round to the nearest second, so every parsed value
/// carries up to ±0.5s of quantization.
const ROUNDING: f32 = 0.5;

/// Fixed-fps sampling at 1 fps leaves up to 1s between a frame and the
/// content it covers; combined with rounding on both endpoints, two grids
/// (or a grid and the file edge) may legitimately sit this far apart.
const COVERAGE_SLACK: f32 = 2.0;

fn audio_blocks(path: &Path, bound: usize) -> Vec<AudioChunk> {
    let mut stream = AudioSamples::open(&source_of(path), &Stop::new())
        .expect("audio opens")
        .expect("audio track");
    let mut blocks = Vec::new();
    while let Some(chunk) = stream
        .next_chunk(NonZeroUsize::new(bound).expect("positive bound"))
        .expect("audio decodes")
    {
        assert!(chunk.samples.len() <= bound);
        blocks.push(chunk);
    }
    assert!(
        stream
            .next_chunk(NonZeroUsize::new(bound).expect("positive bound"))
            .expect("exhaustion is final")
            .is_none()
    );
    blocks
}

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

fn source_of(media: &Path) -> Source {
    Source::classify(media.to_str().expect("fixture path is utf-8"))
}

/// Run `process` into a fresh file-mode output dir and parse its metadata.
fn run_process(
    media: &Path,
    tag: &str,
    overrides: Overrides,
    subs: SubtitleSource<'_>,
    window: Option<Window>,
    events: &dyn EventSink,
) -> wire::Metadata {
    let dir = support::fresh_output_dir(tag);
    let cfg = support::config(2048, overrides);
    pipeline::process(
        &source_of(media),
        OutputSink::Files(&dir),
        &cfg,
        pipeline::ProcessOpts {
            threads: 0,
            max_in_flight: pipeline::DEFAULT_IN_FLIGHT,
            subs,
            window,
            stop: Stop::new(),
            events,
        },
    )
    .expect("process succeeds on the synthesized fixture");
    support::read_metadata(&dir)
}

#[test]
fn covers_full_duration_without_overlap() {
    let fx = require_fixture!(support::fixtures::h264_talk(6.0));
    // A 512px canvas holds ~2 cells at the quality floor, and 2s chunks at
    // 1 fps feed it 2 frames each: several grids, so ordering and coverage
    // are asserted across real boundaries instead of a single trivial range.
    let dir = support::fresh_output_dir("covers-full");
    let cfg = support::config(
        512,
        Overrides {
            base_fps: Some(1.0),
            chunk_seconds: Some(2.0),
            ..Default::default()
        },
    );
    pipeline::process(
        &source_of(&fx.media),
        OutputSink::Files(&dir),
        &cfg,
        pipeline::ProcessOpts {
            threads: 0,
            max_in_flight: pipeline::DEFAULT_IN_FLIGHT,
            subs: SubtitleSource::Auto,
            window: None,
            stop: Stop::new(),
            events: &Discard,
        },
    )
    .expect("process succeeds on the synthesized fixture");
    let meta = support::read_metadata(&dir);

    assert!(!meta.grids.is_empty(), "at least one grid");
    let total = meta.total_duration().expect("process document");
    assert!(
        (total - fx.duration).abs() <= ROUNDING,
        "reported duration {} tracks the synthesized {}",
        total,
        fx.duration
    );

    let ranges: Vec<(f32, f32)> = meta
        .grids
        .iter()
        .map(|g| (g.time_range.start(), g.time_range.end()))
        .collect();
    for (start, end) in &ranges {
        assert!(start <= end, "range {start}-{end} is ordered");
    }
    for pair in ranges.windows(2) {
        assert!(
            pair[1].0 >= pair[0].1,
            "grids are monotonic and non-overlapping: {:?} then {:?}",
            pair[0],
            pair[1]
        );
        assert!(
            pair[1].0 - pair[0].1 <= COVERAGE_SLACK,
            "no coverage hole between {:?} and {:?}",
            pair[0],
            pair[1]
        );
    }
    let first = ranges.first().expect("non-empty");
    let last = ranges.last().expect("non-empty");
    assert!(
        first.0 <= COVERAGE_SLACK,
        "coverage starts at the file head"
    );
    assert!(
        last.1 >= total - COVERAGE_SLACK,
        "coverage reaches the file tail: last grid ends at {} of {}",
        last.1,
        total
    );
}

#[test]
fn bounds_every_key_frame_timestamp_by_the_duration() {
    let fx = require_fixture!(support::fixtures::h264_talk(6.0));
    let meta = run_process(
        &fx.media,
        "keyframe-bounds",
        Overrides::default(),
        SubtitleSource::Auto,
        None,
        &Discard,
    );
    for grid in &meta.grids {
        for kf in &grid.key_frames {
            let ts = support::parse_wire_ts(&kf.timestamp);
            assert!(
                (0.0..=fx.duration + ROUNDING).contains(&ts),
                "key frame at {ts}s lies within [0, {}]",
                fx.duration
            );
        }
    }
}

#[test]
fn window_bounds_every_timestamp() {
    let fx = require_fixture!(support::fixtures::h264_talk(6.0));
    let window = Window::from_args(Some(1.0), Some(4.0))
        .expect("valid window")
        .expect("both bounds given");
    let meta = run_process(
        &fx.media,
        "window-bounds",
        Overrides::default(),
        SubtitleSource::Auto,
        Some(window),
        &Discard,
    );
    assert!(!meta.grids.is_empty(), "windowed run still produces grids");
    let inside = |ts: f32| (1.0 - ROUNDING..=4.0 + ROUNDING).contains(&ts);
    for grid in &meta.grids {
        let (start, end) = (grid.time_range.start(), grid.time_range.end());
        assert!(
            inside(start) && inside(end),
            "grid range {}s-{}s falls inside the 1s-4s window",
            start,
            end
        );
        for kf in &grid.key_frames {
            let ts = support::parse_wire_ts(&kf.timestamp);
            assert!(inside(ts), "key frame at {ts}s falls inside the window");
        }
    }
}

/// Every frame of `media` from `start` to `end`, with its pixels.
fn frames_between(media: &Path, start: f32, end: f32, events: &dyn EventSink) -> Vec<RgbFrame> {
    let spec = SampleSpec::Fps {
        fps: 100.0,
        start,
        end: Some(end),
    };
    let mut stream =
        FrameSource::open(&source_of(media), spec, 64, None, events).expect("the window opens");
    let mut frames = Vec::new();
    while let Some(frame) = stream.next_frame().expect("the window decodes") {
        frames.push(frame);
    }
    frames
}

/// A TS seek lands on any packet, so its first decodable frame is often past
/// the window. The full read of the same file is the judge.
#[test]
fn a_window_holds_what_a_full_read_shows_there() {
    struct Quiet;
    impl EventSink for Quiet {
        fn event(&self, event: Event<'_>) {
            panic!("a clean file is read without a warning: {event:?}");
        }
    }
    let encodes: [&[&str]; 3] = [
        &["-bf", "0"],
        &["-bf", "3"],
        &["-bf", "3", "-x264-params", "open-gop=1:b-adapt=0"],
    ];
    for name in ["clock.ts", "clock.mp4", "clock.mkv"] {
        for offset in [0.0, 10.0] {
            for x264 in encodes {
                let fx =
                    require_fixture!(support::fixtures::offset_clock(name, offset, false, x264));
                let case = format!("{name}, offset {offset}, {x264:?}");
                let all = frames_between(&fx.media, 0.0, 100.0, &Quiet);
                assert_eq!(all.len(), 60, "{case}: the full read");
                for (start, end) in [
                    (0.25, 1.0),
                    (1.75, 2.5),
                    (1.95, 2.5),
                    (2.0, 2.5),
                    (2.5, 5.5),
                    (3.0, 4.0),
                    (5.75, 7.0),
                ] {
                    let window = frames_between(&fx.media, start, end, &Quiet);
                    let expected: Vec<_> = all
                        .iter()
                        .filter(|f| (start - 0.001..end).contains(&f.ts.get()))
                        .collect();
                    assert_eq!(
                        window.len(),
                        expected.len(),
                        "{case}: the times of {start}-{end}"
                    );
                    for (got, want) in window.iter().zip(expected) {
                        assert_eq!(got.ts, want.ts, "{case}: {start}-{end}");
                        assert!(
                            got.rgb == want.rgb,
                            "{case}: the picture at {} of {start}-{end}",
                            want.ts.get()
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn counts_the_duration_from_the_first_picture() {
    let probed = |media: &Path| {
        probe::probe_duration(&source_of(media), &Stop::new()).expect("the fixture has a duration")
    };
    for name in ["clock.mp4", "clock.ts", "clock.mkv", "clock.nut"] {
        for offset in [0.0, 0.9, 10.0] {
            for sound in [false, true] {
                let fx =
                    require_fixture!(support::fixtures::offset_clock(name, offset, sound, &[]));
                let duration = probed(&fx.media);
                assert!(
                    (duration - fx.duration).abs() < 0.3,
                    "{name}, offset {offset}, sound {sound}: {duration} of {}",
                    fx.duration
                );
            }
        }
    }

    let fx = require_fixture!(support::fixtures::reordered_end());
    assert_eq!(probed(&fx.media), fx.duration);

    // mkvmerge writes a length where FFmpeg writes the end time.
    let fx = require_fixture!(support::fixtures::offset_clock(
        "clock.mkv",
        10.0,
        false,
        &[]
    ));
    let mut bytes = std::fs::read(&fx.media).expect("read the mkv");
    let field = [&[0x44, 0x89, 0x88][..], &16_000_f64.to_be_bytes()].concat();
    let at = bytes
        .windows(field.len())
        .position(|w| w == field)
        .expect("a duration of 16000 ms");
    bytes[at + 3..at + field.len()].copy_from_slice(&6_000_f64.to_be_bytes());
    let dir = support::fresh_output_dir("mkvmerge-duration");
    std::fs::create_dir_all(&*dir).expect("create the directory");
    let media = dir.join("clock.mkv");
    std::fs::write(&media, bytes).expect("write the mkv");
    assert_eq!(probed(&media), 6.0);
}

#[test]
fn long_chunks_keep_seven_second_keyframes_without_fixed_fps_fallback() {
    #[derive(Default)]
    struct AdaptiveGap(std::sync::OnceLock<f32>);

    impl EventSink for AdaptiveGap {
        fn event(&self, event: Event<'_>) {
            match event {
                Event::AdaptiveMode { max_gap, .. } => {
                    self.0.get_or_init(|| max_gap);
                }
                Event::AdaptiveFallbackFixedFps { .. } => panic!("unexpected {event:?}"),
                _ => {}
            }
        }
    }

    let fx = require_fixture!(support::fixtures::fixed_gop(70.0, 1, 7));
    let events = AdaptiveGap::default();
    run_process(
        &fx.media,
        "long-chunk",
        Overrides {
            chunk_seconds: Some(686.0),
            ..Default::default()
        },
        SubtitleSource::Auto,
        None,
        &events,
    );
    assert_eq!(events.0.into_inner(), Some(7.0));
}

#[test]
fn fills_grid_from_keyframe_poor_source() {
    let fx = require_fixture!(support::fixtures::keyframe_poor(4.0));
    // Default (adaptive) strategy on a one-keyframe file: the sparse-
    // keyframe path must degrade to fixed-fps and still produce output.
    let meta = run_process(
        &fx.media,
        "keyframe-poor",
        Overrides::default(),
        SubtitleSource::Auto,
        None,
        &Discard,
    );
    assert!(
        !meta.grids.is_empty(),
        "a single-keyframe source still yields at least one grid"
    );
}

#[test]
fn carries_sidecar_subtitles_into_grids() {
    let fx = require_fixture!(support::fixtures::with_srt_sidecar(4.0));
    let sidecar = fx.sidecar.as_deref().expect("fixture carries a sidecar");
    let meta = run_process(
        &fx.media,
        "srt-sidecar",
        Overrides::default(),
        SubtitleSource::File(sidecar),
        None,
        &Discard,
    );
    assert!(
        meta.grids.iter().any(|g| g
            .subtitles
            .as_deref()
            .is_some_and(|s| s.contains("Synthesized cue"))),
        "at least one grid carries the sidecar's cue text"
    );
}

/// The fixture's metadata from `extract` and from `process`: frame filtering
/// has to agree between them.
fn both_pipelines(fx: &support::fixtures::Fixture, tag: &str) -> [wire::Metadata; 2] {
    let dir = support::fresh_output_dir(&format!("{tag}-extract"));
    pipeline::extract_range(
        &source_of(&fx.media),
        OutputSink::Files(&dir),
        &support::config(2048, Overrides::default()),
        TimeRange::new(0.0, fx.duration).expect("valid range"),
        SubtitleSource::Auto,
        &Stop::new(),
        &Discard,
    )
    .expect("extract succeeds on the synthesized fixture");
    let processed = run_process(
        &fx.media,
        &format!("{tag}-process"),
        Overrides::default(),
        SubtitleSource::Auto,
        None,
        &Discard,
    );
    [support::read_metadata(&dir), processed]
}

#[test]
fn black_lead_in_and_tail_take_no_cells() {
    let fx = require_fixture!(support::fixtures::framed_by_black());
    for meta in both_pipelines(&fx, "black") {
        for grid in &meta.grids {
            let (start, end) = (grid.time_range.start(), grid.time_range.end());
            assert!(
                start >= 3.0 && end <= 6.1,
                "{start}-{end} reaches into black"
            );
        }
    }
}

#[test]
fn a_dimmed_picture_under_a_bright_logo_stays() {
    let fx = require_fixture!(support::fixtures::dimmed_under_logo());
    for meta in both_pipelines(&fx, "dimmed") {
        let end = meta.grids.last().expect("a grid").time_range.end();
        assert!(
            end >= 4.5,
            "the dimmed part is on the grid, not cut at {end}"
        );
    }
}

#[test]
fn a_title_on_black_after_a_white_scene_stays() {
    let fx = require_fixture!(support::fixtures::title_after_white());
    for meta in both_pipelines(&fx, "title") {
        let grid = meta.grids.last().expect("a grid");
        assert!(grid.total_frames >= 2, "one frame for each of the pictures");
        assert!(grid.time_range.end() >= 2.0, "the title is on the grid");
    }
}

#[test]
fn extracts_single_valid_jpeg_grid() {
    let fx = require_fixture!(support::fixtures::h264_talk(6.0));
    let dir = support::fresh_output_dir("extract-jpeg");
    let cfg = support::config(2048, Overrides::default());
    let range = TimeRange::new(1.0, 3.0).expect("valid range");
    pipeline::extract_range(
        &source_of(&fx.media),
        OutputSink::Files(&dir),
        &cfg,
        range,
        SubtitleSource::Auto,
        &Stop::new(),
        &Discard,
    )
    .expect("extract succeeds on the synthesized fixture");

    let meta = support::read_metadata(&dir);
    assert_eq!(meta.grids.len(), 1, "extract emits exactly one grid");
    assert_eq!(
        meta.segment().map(|s| (s.start(), s.end())),
        Some((1.0, 3.0)),
        "the document records the harvested range"
    );
    let GridImage::File(name) = &meta.grids[0].image else {
        panic!("file-mode extract references a written file");
    };
    assert_eq!(name, "grid_extract.jpg");
    let bytes = std::fs::read(dir.join(name)).expect("grid image exists on disk");
    assert!(
        bytes.starts_with(&[0xff, 0xd8]),
        "grid image starts with the JPEG SOI marker"
    );
    assert!(
        bytes.ends_with(&[0xff, 0xd9]),
        "grid image ends with the JPEG EOI marker"
    );
}

fn extract_into(dir: &Path, media: &Path, subs: SubtitleSource<'_>) -> Result<(), Error> {
    pipeline::extract_range(
        &source_of(media),
        OutputSink::Files(dir),
        &support::config(1024, Overrides::default()),
        TimeRange::new(0.0, 3.0).expect("valid range"),
        subs,
        &Stop::new(),
        &Discard,
    )
}

/// `process` with several grids.
fn process_into(
    dir: &Path,
    media: &Path,
    subs: SubtitleSource<'_>,
    events: &dyn EventSink,
) -> Result<(), Error> {
    let overrides = Overrides {
        base_fps: Some(1.0),
        chunk_seconds: Some(2.0),
        ..Default::default()
    };
    pipeline::process(
        &source_of(media),
        OutputSink::Files(dir),
        &support::config(512, overrides),
        pipeline::ProcessOpts {
            threads: 0,
            max_in_flight: pipeline::DEFAULT_IN_FLIGHT,
            subs,
            window: None,
            stop: Stop::new(),
            events,
        },
    )
}

/// The visible files in an output directory, sorted.
fn listing(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .expect("output dir")
        .map(|e| e.expect("entry").file_name().into_string().expect("utf-8"))
        .filter(|name| !name.starts_with('.'))
        .collect();
    names.sort();
    names
}

/// The user's files under the tool's own names: each refuses the directory
/// and keeps its bytes. The subtitles one is an input of the run as well.
#[test]
fn refuses_a_directory_with_files_it_did_not_make() {
    let fx = require_fixture!(support::fixtures::with_srt_sidecar(6.0));
    let srt = std::fs::read(fx.sidecar.as_ref().expect("sidecar")).expect("read sidecar");
    for (name, bytes) in [
        ("subtitles.txt", srt.as_slice()),
        ("grid_007.jpg", b"holiday"),
        ("metadata.json", br#"{"title":"mine"}"#),
    ] {
        let dir = support::fresh_output_dir("refuses-foreign");
        std::fs::create_dir_all(&*dir).expect("create dir");
        let file = dir.join(name);
        std::fs::write(&file, bytes).expect("write the user's file");
        let subs = match name {
            "subtitles.txt" => SubtitleSource::File(&file),
            _ => SubtitleSource::Auto,
        };
        for result in [
            extract_into(&dir, &fx.media, subs),
            process_into(&dir, &fx.media, subs, &Discard),
        ] {
            let refused = result.expect_err("the user's file is in the way");
            assert_eq!(refused.code, ErrorCode::OutputDirRefused);
            assert!(refused.reason.contains(name), "{refused}");
        }
        assert_eq!(std::fs::read(&file).expect("still there"), bytes);
        assert_eq!(listing(&dir), [name]);
    }
}

/// Staging or its record is a link to another output directory, whose record
/// lists a name that belongs to the user here.
#[cfg(unix)]
#[test]
fn a_linked_staging_directory_or_record_is_refused_and_removes_nothing() {
    use std::os::unix::fs::symlink;

    let fx = require_fixture!(support::fixtures::h264_talk(6.0));
    let other = support::fresh_output_dir("linked-other");
    process_into(&other, &fx.media, SubtitleSource::Auto, &Discard).expect("the other run");
    // On record there, but no longer in place.
    std::fs::remove_file(other.join("grid_001.jpg")).expect("a grid of that run");
    let others = listing(&other);

    for linked in [".agent-video.staging", ".agent-video.staging/metadata.json"] {
        let dir = support::fresh_output_dir("linked");
        let link = dir.join(linked);
        std::fs::create_dir_all(link.parent().expect("a parent")).expect("create dir");
        let target = if linked.ends_with(".json") {
            other.join("metadata.json")
        } else {
            other.to_path_buf()
        };
        symlink(target, &link).expect("link");
        std::fs::write(dir.join("grid_001.jpg"), b"holiday").expect("write the user's file");

        let refused = extract_into(&dir, &fx.media, SubtitleSource::Auto)
            .expect_err("staging is not this tool's");
        assert_eq!(
            std::fs::read(dir.join("grid_001.jpg")).expect("still there"),
            b"holiday"
        );
        assert_eq!(refused.code, ErrorCode::OutputDirRefused);
        assert!(refused.reason.contains(linked), "{refused}");
        assert!(link.is_symlink());
        assert_eq!(listing(&other), others);
    }
}

#[test]
fn a_record_that_lists_subtitles_as_an_image_proves_nothing() {
    let fx = require_fixture!(support::fixtures::h264_talk(6.0));
    let dir = support::fresh_output_dir("crafted-record");
    extract_into(&dir, &fx.media, SubtitleSource::Auto).expect("first run");
    let record = dir.join("metadata.json");
    let crafted = std::fs::read_to_string(&record)
        .expect("record")
        .replace("grid_extract.jpg", "subtitles.txt");
    std::fs::write(&record, crafted).expect("craft the record");
    std::fs::remove_file(dir.join("grid_extract.jpg")).expect("the grid it no longer lists");
    std::fs::write(dir.join("subtitles.txt"), b"mine").expect("write the user's file");

    let refused = extract_into(&dir, &fx.media, SubtitleSource::Auto)
        .expect_err("no run of this tool wrote that record");
    assert_eq!(refused.code, ErrorCode::OutputDirRefused);
    assert_eq!(
        std::fs::read(dir.join("subtitles.txt")).expect("still there"),
        b"mine"
    );
}

/// A file that is not the run's gets into staging while it decodes.
#[test]
fn publishes_only_the_files_the_run_wrote() {
    struct Stray(PathBuf);
    impl EventSink for Stray {
        fn event(&self, _: Event<'_>) {
            if self.0.parent().is_some_and(Path::exists) {
                std::fs::write(&self.0, b"stray").expect("write into staging");
            }
        }
    }

    let fx = require_fixture!(support::fixtures::h264_talk(6.0));
    let dir = support::fresh_output_dir("stray");
    std::fs::create_dir_all(&*dir).expect("create dir");
    std::fs::write(dir.join("notes.txt"), b"mine").expect("write the user's file");
    let stray = dir.join(".agent-video.staging/notes.txt");

    process_into(&dir, &fx.media, SubtitleSource::Auto, &Stray(stray.clone()))
        .expect("the stray file does not harm the run");
    assert_eq!(
        std::fs::read(dir.join("notes.txt")).expect("still there"),
        b"mine"
    );
    assert_eq!(std::fs::read(&stray).expect("not removed"), b"stray");
    assert!(listing(&dir).contains(&"grid_001.jpg".to_string()));
}

/// The user moves the subtitles that a run has read to the place where that
/// run would publish its copy of them.
#[test]
fn a_file_moved_in_during_a_run_outlives_it_and_the_next_runs() {
    struct Mover<'a>(&'a Path, &'a Path);
    impl EventSink for Mover<'_> {
        fn event(&self, event: Event<'_>) {
            if matches!(event, Event::FixedFps { .. }) {
                std::fs::rename(self.0, self.1).expect("move the subtitles");
            }
        }
    }

    let fx = require_fixture!(support::fixtures::with_srt_sidecar(6.0));
    let srt = std::fs::read(fx.sidecar.as_ref().expect("sidecar")).expect("read sidecar");
    let dir = support::fresh_output_dir("moved-in");
    extract_into(&dir, &fx.media, SubtitleSource::Auto).expect("the earlier output");
    let users_dir = support::fresh_output_dir("moved-from");
    std::fs::create_dir_all(&*users_dir).expect("create dir");
    let original = users_dir.join("orig.srt");
    std::fs::write(&original, &srt).expect("write the user's subtitles");
    let moved = dir.join("subtitles.txt");

    let mover = Mover(&original, &moved);
    let mut refusals = vec![process_into(
        &dir,
        &fx.media,
        SubtitleSource::File(&original),
        &mover,
    )];
    refusals.extend((0..2).map(|_| extract_into(&dir, &fx.media, SubtitleSource::Auto)));
    let staging = dir.join(".agent-video.staging");
    for result in refusals {
        let refused = result.expect_err("the user's file is in the way");
        assert_eq!(refused.code, ErrorCode::OutputDirRefused);
        assert!(refused.reason.contains("subtitles.txt"), "{refused}");
        assert!(
            refused.reason.contains(&staging.display().to_string()),
            "{refused}"
        );
        assert_eq!(std::fs::read(&moved).expect("still there"), srt);
        assert_eq!(
            listing(&dir),
            ["grid_extract.jpg", "metadata.json", "subtitles.txt"]
        );
        assert!(!support::read_metadata(&staging).grids.is_empty());
    }

    std::fs::rename(&moved, &original).expect("the user moves the file away");
    extract_into(&dir, &fx.media, SubtitleSource::Auto).expect("nothing is in the way");
    assert_eq!(listing(&dir), ["grid_extract.jpg", "metadata.json"]);
    assert!(!staging.exists());
    assert_eq!(std::fs::read(&original).expect("still there"), srt);
}

#[test]
fn a_rerun_replaces_exactly_what_the_last_run_made() {
    let fx = require_fixture!(support::fixtures::with_srt_sidecar(6.0));
    let sidecar = SubtitleSource::File(fx.sidecar.as_ref().expect("sidecar"));
    let dir = support::fresh_output_dir("rerun");
    std::fs::create_dir_all(&*dir).expect("create dir");
    std::fs::write(dir.join("notes.txt"), b"mine").expect("write the user's file");

    process_into(&dir, &fx.media, sidecar, &Discard).expect("first run");
    let first = listing(&dir);
    assert!(first.contains(&"grid_002.jpg".to_string()), "{first:?}");
    assert!(first.contains(&"subtitles.txt".to_string()), "{first:?}");
    process_into(&dir, &fx.media, sidecar, &Discard).expect("same run again");
    assert_eq!(listing(&dir), first);

    // The tool made this file, but the user asks to read it.
    let own = dir.join("subtitles.txt");
    let refused = extract_into(&dir, &fx.media, SubtitleSource::File(&own))
        .expect_err("the run would remove its input");
    assert_eq!(refused.code, ErrorCode::OutputDirRefused);
    assert_eq!(listing(&dir), first);

    extract_into(&dir, &fx.media, SubtitleSource::Auto).expect("extract over process");
    assert_eq!(
        listing(&dir),
        ["grid_extract.jpg", "metadata.json", "notes.txt"]
    );
}

/// Starts a second run in the first one's directory, mid-run.
#[test]
fn a_second_run_in_a_busy_directory_fails_and_harms_nothing() {
    struct Intruder<'a>(&'a Path, &'a Path, std::sync::OnceLock<Error>);
    impl EventSink for Intruder<'_> {
        fn event(&self, event: Event<'_>) {
            if !matches!(event, Event::GridsWritten { .. }) {
                self.2.get_or_init(|| {
                    process_into(self.0, self.1, SubtitleSource::Auto, &Discard)
                        .expect_err("the directory is taken")
                });
            }
        }
    }

    let fx = require_fixture!(support::fixtures::h264_talk(6.0));
    let dir = support::fresh_output_dir("busy");
    let intruder = Intruder(&dir, &fx.media, Default::default());
    process_into(&dir, &fx.media, SubtitleSource::Auto, &intruder)
        .expect("the first run is undisturbed");

    let error = intruder.2.get().expect("a second run was tried");
    assert_eq!(error.code, ErrorCode::OutputDirRefused);
    assert!(error.reason.contains(&dir.display().to_string()), "{error}");
    for grid in support::read_metadata(&dir).grids {
        let GridImage::File(name) = grid.image else {
            panic!("file mode names a file");
        };
        assert!(dir.join(&name).exists(), "{name} was delivered");
    }
    process_into(&dir, &fx.media, SubtitleSource::Auto, &Discard)
        .expect("the lock ends with the run");
}

#[test]
fn probes_duration_within_half_second() {
    let fx = require_fixture!(support::fixtures::h264_talk(6.0));
    let duration = probe::probe_duration(&source_of(&fx.media), &Stop::new())
        .expect("probe succeeds on the fixture");
    assert!(
        (duration - fx.duration).abs() <= 0.5,
        "probed {duration}s is within 0.5s of the synthesized {}s",
        fx.duration
    );
}

#[test]
fn survives_mid_stream_audio_param_change_in_process() {
    let fx = require_fixture!(support::fixtures::audio_param_change(6.0));
    let meta = run_process(
        &fx.media,
        "audio-param-change",
        Overrides::default(),
        SubtitleSource::Auto,
        None,
        &Discard,
    );
    let total = meta.total_duration().expect("process document");
    assert!(
        total >= fx.duration - ROUNDING,
        "the concatenated stream demuxes to its full {}s, got {}",
        fx.duration,
        total
    );
    let last_end = meta
        .grids
        .iter()
        .map(|g| g.time_range.end())
        .fold(0.0_f32, f32::max);
    assert!(
        last_end >= fx.duration - COVERAGE_SLACK,
        "grids cover the splice and reach the tail: last end {last_end}s of {}s",
        fx.duration
    );
}

#[test]
fn reports_a_missing_audio_track_as_absence_not_failure() {
    // keyframe_poor synthesizes video only — no audio input at all. A
    // legitimate silent video (surveillance, screen capture) must decode
    // to "no audio here", never to a corrupt-input error.
    let fx = require_fixture!(support::fixtures::keyframe_poor(2.0));
    let decoded = AudioSamples::open(&source_of(&fx.media), &Stop::new())
        .expect("a video without an audio track is not a decode failure");
    assert!(decoded.is_none(), "absence is Ok(None), not an error");
}

/// Loudness of each half second of a clip, decoded back from its ADTS bytes.
fn clip_levels(adts: &[u8]) -> Vec<f32> {
    let path = std::env::temp_dir().join(format!("av-clip-{}.aac", std::process::id()));
    std::fs::write(&path, adts).expect("write clip");
    let mut track = AudioSamples::open(&source_of(&path), &Stop::new())
        .expect("a clip is a readable ADTS file")
        .expect("with an audio track");
    let mut samples = Vec::new();
    while let Some(chunk) = track
        .next_chunk(NonZeroUsize::new(4096).expect("nonzero"))
        .expect("every frame decodes")
    {
        samples.extend(chunk.samples);
    }
    std::fs::remove_file(&path).expect("remove clip");
    samples
        .chunks(WHISPER_SAMPLE_RATE as usize / 2)
        // The encoder's priming shifts each half by 64 ms: judge its middle.
        .filter_map(|half| half.get(2000..6000))
        .map(|mid| mid.iter().map(|s| s.abs()).sum::<f32>() / mid.len() as f32)
        .collect()
}

#[test]
fn clip_keeps_the_video_clock_across_gaps() {
    // Sound at 1..2 s and 3..5 s of a container that starts at 10.
    let fx = require_fixture!(support::fixtures::sparse_audio(44_100));
    let record = |from, until| {
        record_clip(&source_of(&fx.media), &Stop::new(), from, until, usize::MAX).expect("records")
    };
    let Recording::Clip(clip) = record(0.5, 4.5) else {
        panic!("the window holds sound");
    };
    let heard: Vec<bool> = clip_levels(&clip.adts).iter().map(|&l| l > 0.05).collect();
    assert_eq!(
        heard,
        [false, true, true, false, false, true, true, true],
        "half seconds from 0.5 to 4.5"
    );
    assert_eq!(clip.sound_end.seconds(), 4.5);

    let Recording::Clip(clip) = record(1.5, 2.8) else {
        panic!("the window holds sound");
    };
    assert_eq!(
        clip.sound_end.seconds(),
        2.0,
        "the clip ends with its sound"
    );

    let Recording::Empty { before, after } = record(2.2, 2.8) else {
        panic!("the window falls into the gap");
    };
    assert_eq!(before.map(|p| p.seconds()), Some(2.0));
    assert_eq!(after.map(|p| p.seconds()), Some(3.0));
}

#[test]
fn clip_of_a_silent_video_reports_a_missing_track() {
    let fx = require_fixture!(support::fixtures::keyframe_poor(2.0));
    assert!(matches!(
        record_clip(&source_of(&fx.media), &Stop::new(), 0.0, 2.0, usize::MAX),
        Ok(Recording::NoTrack)
    ));
}

#[test]
fn follows_mid_stream_sample_rate_change_in_audio_decode() {
    let fx = require_fixture!(support::fixtures::audio_param_change(6.0));
    // The 7f7191f regression path: a fixed swresample context answered the
    // 44100 -> 22050 Hz mid-stream change with AVERROR_INPUT_CHANGED and
    // discarded everything already decoded. Following the change means the
    // decode succeeds AND its output spans both segments, not just the first.
    let blocks = audio_blocks(&fx.media, 10_000);
    let samples: Vec<_> = blocks.iter().flat_map(|b| b.samples.iter()).collect();
    let expected = fx.duration * WHISPER_SAMPLE_RATE as f32;
    assert!(
        samples.len() as f32 >= 0.9 * expected,
        "decoded {} samples, expected ~{expected} — decode stopped early?",
        samples.len()
    );
    assert!(
        samples.len() as f32 <= 1.15 * expected,
        "decoded {} samples, expected ~{expected} — timeline duplicated?",
        samples.len()
    );
}

#[test]
fn bounds_audio_blocks_without_changing_samples_or_timing() {
    let fx = require_fixture!(support::fixtures::audio_param_change(6.0));
    let large = audio_blocks(&fx.media, 1_000_000);
    let small = audio_blocks(&fx.media, 511);
    let flatten = |blocks: Vec<AudioChunk>| -> Vec<_> {
        blocks
            .into_iter()
            .flat_map(|b| {
                b.samples
                    .into_iter()
                    .enumerate()
                    .map(move |(i, sample)| (b.start.advance(i), sample))
            })
            .collect()
    };
    assert_eq!(flatten(large), flatten(small));
}

#[test]
fn preserves_delayed_audio_and_gaps_on_the_video_clock() {
    for rate in [16_000, 44_100, 48_000] {
        let fx = require_fixture!(support::fixtures::sparse_audio(rate));
        let blocks = audio_blocks(&fx.media, 100_000);
        assert_eq!(
            blocks.len(),
            2,
            "only the actual audio runs are materialized"
        );
        assert_eq!(
            (blocks[0].start.seconds(), blocks[0].end().seconds()),
            (1.0, 2.0)
        );
        assert_eq!(
            (blocks[1].start.seconds(), blocks[1].end().seconds()),
            (3.0, 5.0)
        );
        assert!(blocks[0].samples.iter().all(|s| (*s - 0.25).abs() < 0.001));
        assert!(blocks[1].samples.iter().all(|s| (*s - 0.75).abs() < 0.001));
    }
}

#[test]
fn keeps_audio_and_video_on_continuous_clocks_across_a_ts_reset() {
    let fx = require_fixture!(support::fixtures::reset_av_clock(6.0));
    let blocks = audio_blocks(&fx.media, 100_000);
    let samples: usize = blocks.iter().map(|b| b.samples.len()).sum();
    assert!(
        (5.9..6.2).contains(&(samples as f64 / 16_000.0)),
        "all speech survives: {samples}"
    );
    let audio_end = blocks.last().expect("audio").end().seconds();
    let mut video = FrameSource::open(
        &source_of(&fx.media),
        SampleSpec::Fps {
            fps: 120.0,
            start: 0.0,
            end: None,
        },
        48,
        None,
        &Discard,
    )
    .expect("video");
    let mut video_end = 0.0;
    while let Some(frame) = video.next_frame().expect("video decodes") {
        video_end = f64::from(frame.ts.get()) + 1.0 / 30.0;
    }
    assert!(
        (audio_end - video_end).abs() < 0.08,
        "audio {audio_end}, video {video_end}"
    );
}

#[test]
fn confines_a_future_audio_timestamp_to_its_corrupt_frame() {
    for packet in [0, 1, 2, 30, 165] {
        let fx = require_fixture!(support::fixtures::corrupt_av_pts(
            "audio-clock-blip",
            4.0,
            "PTS",
            &format!("if(eq(N\\,{packet})\\,PTS+7776000000\\,PTS)")
        ));
        let blocks = audio_blocks(&fx.media, 100_000);
        let samples: usize = blocks.iter().map(|b| b.samples.len()).sum();
        assert!(
            samples > 3 * 16_000,
            "the legal audio tail survives: {samples}"
        );
        let end = blocks.last().expect("audio").end().seconds();
        assert!(
            (3.9..4.1).contains(&end),
            "the corrupt timestamp never poisons the end: {end}"
        );
    }
}

#[test]
fn recovers_the_video_origin_without_losing_delayed_audio() {
    for poisoned in [1, 2, 65] {
        let fx = require_fixture!(support::fixtures::corrupt_av_pts(
            "audio-poisoned-video-head",
            4.0,
            &format!("if(lt(N\\,{poisoned})\\,PTS+7776000000\\,PTS)"),
            "PTS"
        ));
        let blocks = audio_blocks(&fx.media, 100_000);
        let start = blocks
            .first()
            .expect("audio survives the poisoned origin")
            .start
            .seconds();
        let end = blocks.last().expect("audio").end().seconds();
        // Short poisoned heads are dropped; long ones occupy their original duration.
        assert!(
            (0.40..0.50).contains(&start),
            "the half-second delay survives: {start}"
        );
        assert!(
            (3.9..4.1).contains(&end),
            "the whole audio track survives: {end}"
        );
    }
}

#[test]
fn preserves_aac_and_opus_samples_and_marker_positions() {
    for codec in ["aac", "libopus"] {
        let fx = require_fixture!(support::fixtures::primed_audio(codec));
        let blocks = audio_blocks(&fx.media, 100_000);
        assert_eq!(
            blocks.len(),
            1,
            "{codec}: PTS quantization must not fragment the track"
        );
        let block = &blocks[0];
        // Let the codec/container declare its padding rather than assuming
        // that every encoder produces exactly three seconds of decoded PCM.
        // The CLI is an independent path through decode and resampling: our
        // clock/sink must neither trim those samples again nor append any.
        let reference = std::process::Command::new("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(&fx.media)
            .args([
                "-map", "0:a:0", "-ar", "16000", "-ac", "1", "-f", "f32le", "pipe:1",
            ])
            .output()
            .expect("decode reference PCM");
        assert!(
            reference.status.success(),
            "{codec}: reference decode failed: {}",
            String::from_utf8_lossy(&reference.stderr)
        );
        assert_eq!(reference.stdout.len() % size_of::<f32>(), 0);
        assert_eq!(
            block.samples.len(),
            reference.stdout.len() / size_of::<f32>(),
            "{codec}: preserve the reference decoder's sample count"
        );

        // Energy centroids locate actual sound, not just the chunk's label.
        // Smooth symmetric markers avoid a codec-dependent silence threshold.
        // 2ms allows container millisecond rounding and lossy encoding while
        // remaining smaller than an extra Opus pre-skip (~6.5ms) or AAC frame.
        for expected in [0.25, 2.75] {
            let mut energy = 0.0;
            let mut moment = 0.0;
            for (i, sample) in block.samples.iter().enumerate() {
                let at = block.start.advance(i).seconds();
                if (at - expected).abs() < 0.1 {
                    let weight = f64::from(*sample).powi(2);
                    energy += weight;
                    moment += at * weight;
                }
            }
            assert!(energy > 1.0, "{codec}: missing tone marker at {expected}s");
            let actual = moment / energy;
            assert!(
                (actual - expected).abs() <= 0.002,
                "{codec}: tone marker at {actual:.6}s, expected {expected}s"
            );
        }
    }
}

#[test]
fn displays_rotated_and_mirrored_corners_in_their_declared_positions() {
    let red = [255u8, 0, 0];
    let green = [0, 255, 0];
    let blue = [0, 0, 255];
    let white = [255, 255, 255];
    // Each row names the displayed top-left, top-right, bottom-left, bottom-right.
    let cases = [
        (0, false, false, (80, 48), [red, green, blue, white]),
        (90, false, false, (48, 80), [green, white, red, blue]),
        (-90, false, false, (48, 80), [blue, red, white, green]),
        (180, false, false, (80, 48), [white, blue, green, red]),
        (0, true, false, (80, 48), [green, red, white, blue]),
        (0, false, true, (80, 48), [blue, white, red, green]),
        (90, true, false, (48, 80), [white, green, blue, red]),
        (90, false, true, (48, 80), [red, blue, green, white]),
        (0, true, true, (80, 48), [white, blue, green, red]),
        (180, true, true, (80, 48), [red, green, blue, white]),
    ];
    for (rotation, hflip, vflip, dimensions, corners) in cases {
        let fx = require_fixture!(support::fixtures::display_oriented(rotation, hflip, vflip));
        let case = format!("rotation={rotation}, hflip={hflip}, vflip={vflip}");
        let mut input =
            agent_video_core::media::open_input(&source_of(&fx.media), &Stop::new(), &[])
                .expect("probe input");
        let summary = agent_video_core::media::summarize_input(&mut input, &source_of(&fx.media))
            .expect("probe orientation");
        assert_eq!(
            (summary.width, summary.height),
            (dimensions.0 * 2, dimensions.1 * 2),
            "{case}"
        );
        let mut frames = FrameSource::open(
            &source_of(&fx.media),
            SampleSpec::Keyframes,
            48,
            None,
            &Discard,
        )
        .expect("opens");
        let frame = frames.next_frame().expect("decodes").expect("has a frame");
        let (w, h) = frame.rgb.dimensions();

        assert_eq!((w, h), dimensions, "{case}");
        assert_eq!(frames.aspect(), Some(w as f32 / h as f32), "{case}");
        let positions = [
            (w / 4, h / 4),
            (3 * w / 4, h / 4),
            (w / 4, 3 * h / 4),
            (3 * w / 4, 3 * h / 4),
        ];
        for ((x, y), expected) in positions.into_iter().zip(corners) {
            let actual = frame.rgb.get_pixel(x, y).0;
            assert!(
                actual
                    .into_iter()
                    .zip(expected)
                    .all(|(a, e)| a.abs_diff(e) < 12),
                "{case}, pixel ({x}, {y}): expected {expected:?}, got {actual:?}"
            );
        }
    }
}

#[test]
fn rejects_unsupported_display_rotation_instead_of_returning_sideways_pixels() {
    let fx = require_fixture!(support::fixtures::display_oriented(45, false, false));
    let mut input = agent_video_core::media::open_input(&source_of(&fx.media), &Stop::new(), &[])
        .expect("probe input");
    let error = agent_video_core::media::summarize_input(&mut input, &source_of(&fx.media))
        .expect_err("probe rejects unsupported rotation");
    assert_eq!(error.code, agent_video_core::error::ErrorCode::DecodeFailed);
    let error = FrameSource::open(
        &source_of(&fx.media),
        SampleSpec::Keyframes,
        48,
        None,
        &Discard,
    )
    .err()
    .expect("a non-right-angle matrix cannot be represented");

    assert_eq!(error.code, agent_video_core::error::ErrorCode::DecodeFailed);
    assert_eq!(
        error.context().and_then(|c| c.input_path.as_deref()),
        Some(fx.media.as_path())
    );
}

#[test]
fn renders_the_held_scene_after_revisits_and_brightness_flashes() {
    use agent_video_core::types::LayoutKind;
    for (uniform_flashes, expected_start) in [(false, 3.0), (true, 19.0)] {
        let fx = require_fixture!(support::fixtures::revisited_static_scene(uniform_flashes));
        let dir = support::fresh_output_dir(if uniform_flashes {
            "flash-hold"
        } else {
            "revisit-hold"
        });
        let cfg = support::config(
            512,
            Overrides {
                base_fps: Some(1.0),
                ..Default::default()
            },
        );
        pipeline::process(
            &source_of(&fx.media),
            OutputSink::Files(&dir),
            &cfg,
            pipeline::ProcessOpts {
                threads: 1,
                max_in_flight: pipeline::DEFAULT_IN_FLIGHT,
                subs: SubtitleSource::Auto,
                window: None,
                stop: Stop::new(),
                events: &Discard,
            },
        )
        .expect("processes the 80-second fixture");
        let meta = support::read_metadata(&dir);
        let statics: Vec<_> = meta
            .grids
            .iter()
            .filter(|g| g.layout == LayoutKind::Static)
            .collect();
        assert_eq!(
            statics.len(),
            1,
            "short transitions must not emit static entries"
        );
        assert_eq!(
            (statics[0].time_range.start(), statics[0].time_range.end()),
            (expected_start, 79.0)
        );
        assert_eq!(meta.total_duration(), Some(80.0));
        let GridImage::File(name) = &statics[0].image else {
            panic!("file output expected")
        };
        let image = image::open(dir.join(name)).expect("static JPEG").to_rgb8();
        let (width, height) = image.dimensions();
        let left = image.get_pixel(width / 4, 3 * height / 4).0[0];
        let right = image.get_pixel(3 * width / 4, 3 * height / 4).0[0];
        assert!(left > 200, "B is bright on the left, got {left}");
        if uniform_flashes {
            assert!(right > 200, "held white frame, got {right}");
        } else {
            assert!(right < 60, "B is dark on the right, got {right}");
        }
    }
}
