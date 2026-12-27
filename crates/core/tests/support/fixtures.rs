// SPDX-License-Identifier: Apache-2.0
//! Synthesized media fixtures: ffmpeg's lavfi generators, cached per spec in
//! the temp dir so one encode serves every test in the run.
//!
//! Fixtures are code, not vendored assets: every byte of test media is
//! reproducible from the recipe in this file. Each recipe is hashed (args +
//! duration) into a cache directory under [`std::env::temp_dir`], synthesized
//! into a scratch directory, and atomically renamed into place — concurrent
//! test processes never observe a half-written file, and repeated runs reuse
//! the encode.

use std::collections::hash_map::DefaultHasher;
use std::fs;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, OnceLock};

/// Bump to invalidate every cached fixture when a recipe's meaning changes
/// without its argument list changing (e.g. the byte-concat step).
const RECIPE_VERSION: u32 = 1;

/// A synthesized video on disk, plus the duration it was synthesized with.
pub struct Fixture {
    /// The media file (mp4 or mpeg-ts, per recipe).
    pub media: PathBuf,
    /// A generated SRT sidecar, present only for [`with_srt_sidecar`].
    pub sidecar: Option<PathBuf>,
    /// The duration the recipe requested, in seconds.
    pub duration: f32,
}

/// testsrc2 video + sine audio, mp4 (libx264 + aac), keyframe every second.
/// The pattern rotates continuously (`rotate=t`): plain testsrc2 is
/// perceptual-hash-static at 1 fps and the whole file would dedup into a
/// single frame plus a static stretch.
///
/// `None` = no ffmpeg CLI on PATH and the caller skips — unless
/// `AV_REQUIRE_MEDIA_TESTS` is set, where absence panics: CI must never
/// silently degrade to skipping the only real-decode coverage this
/// workspace has.
pub fn h264_talk(duration: f32) -> Option<Fixture> {
    require_ffmpeg()?;
    let args = talk_args(duration);
    let dir = cached("h264-talk", &args, &["talk.mp4"], |scratch| {
        run_ffmpeg(scratch, &args);
    });
    Some(Fixture {
        media: dir.join("talk.mp4"),
        sidecar: None,
        duration,
    })
}

/// `-g 9999 -keyint_min 9999 -sc_threshold 0`: one keyframe in the whole
/// file, so keyframe-driven strategies have nothing to work with.
pub fn keyframe_poor(duration: f32) -> Option<Fixture> {
    fixed_gop(duration, 30, 9999)
}

/// Video only, with one keyframe every `gop` frames and no scene cuts.
pub fn fixed_gop(duration: f32, fps: u32, gop: u32) -> Option<Fixture> {
    require_ffmpeg()?;
    let args = strings(&[
        "-f",
        "lavfi",
        "-i",
        &format!("testsrc2=duration={duration}:size=640x360:rate={fps},rotate=t"),
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-g",
        &gop.to_string(),
        "-keyint_min",
        &gop.to_string(),
        "-sc_threshold",
        "0",
        "gop.mp4",
    ]);
    let dir = cached("fixed-gop", &args, &["gop.mp4"], |scratch| {
        run_ffmpeg(scratch, &args);
    });
    Some(Fixture {
        media: dir.join("gop.mp4"),
        sidecar: None,
        duration,
    })
}

/// Six seconds of a small moving pattern at 10 fps with a keyframe every two
/// seconds, on a container clock that starts `offset` seconds late. `sound`
/// adds a tone that plays for eight seconds. The extension of `name` picks the
/// container; `x264` has more encoder options, such as `&["-bf", "3"]`.
pub fn offset_clock(name: &str, offset: f64, sound: bool, x264: &[&str]) -> Option<Fixture> {
    require_ffmpeg()?;
    let mut args = strings(&["-f", "lavfi", "-i"]);
    args.push("testsrc2=duration=6:size=128x72:rate=10".into());
    if sound {
        args.extend(strings(&["-f", "lavfi", "-i", "sine=duration=8"]));
        args.extend(strings(&["-c:a", "aac"]));
    }
    args.extend(strings(&["-c:v", "libx264", "-g", "20"]));
    args.extend(strings(&["-sc_threshold", "0", "-pix_fmt", "yuv420p"]));
    args.extend(strings(x264));
    args.extend(strings(&["-output_ts_offset", &offset.to_string(), name]));
    let dir = cached("offset-clock", &args, &[name], |scratch| {
        run_ffmpeg(scratch, &args);
    });
    Some(Fixture {
        media: dir.join(name),
        sidecar: None,
        duration: if sound { 8.0 } else { 6.0 },
    })
}

/// Twelve seconds of MPEG-2 at 1 fps in a TS, one GOP with B-frames: the
/// packet that ends last is not among the last ones in the file.
pub fn reordered_end() -> Option<Fixture> {
    require_ffmpeg()?;
    let args = strings(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=128x72:duration=12:rate=1",
        "-c:v",
        "mpeg2video",
        "-threads",
        "1",
        "-g",
        "12",
        "-bf",
        "2",
        "-sc_threshold",
        "0",
        "-muxdelay",
        "0",
        "reordered.ts",
    ]);
    let dir = cached("reordered-end", &args, &["reordered.ts"], |scratch| {
        run_ffmpeg(scratch, &args)
    });
    Some(Fixture {
        media: dir.join("reordered.ts"),
        sidecar: None,
        duration: 12.0,
    })
}

/// Nine seconds that show something only between seconds 3 and 6; black before
/// and after.
pub fn framed_by_black() -> Option<Fixture> {
    require_ffmpeg()?;
    let args = strings(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=duration=9:size=640x360:rate=30,rotate=t",
        "-vf",
        "drawbox=c=black:t=fill:enable='lt(t,3)+gt(t,6)'",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "black.mp4",
    ]);
    let dir = cached("framed-by-black", &args, &["black.mp4"], |scratch| {
        run_ffmpeg(scratch, &args)
    });
    Some(Fixture {
        media: dir.join("black.mp4"),
        sidecar: None,
        duration: 9.0,
    })
}

/// `before` seconds of a pattern, `black` seconds of black, and `after` seconds
/// of the pattern.
pub fn black_between(before: f32, black: f32, after: f32) -> Option<Fixture> {
    let duration = before + black + after;
    let made = drawn(
        "black-between",
        &format!("testsrc2=duration={duration}:size=640x360:rate=30"),
        &format!(
            "drawbox=c=black:t=fill:enable='gte(t,{before})*lt(t,{})'",
            before + black
        ),
    )?;
    Some(Fixture { duration, ..made })
}

/// Six seconds of a moving pattern under a bright logo. From second 2 the
/// pattern is dimmed to a luma of about 30; the logo stays bright.
pub fn dimmed_under_logo() -> Option<Fixture> {
    drawn(
        "dimmed-under-logo",
        "testsrc2=duration=6:size=640x360:rate=30,rotate=t",
        "colorlevels=romax=0.12:gomax=0.12:bomax=0.12:enable='gte(t,2)',\
         drawbox=24:24:8:40:white:fill,drawbox=40:24:8:40:white:fill,\
         drawbox=56:24:8:40:white:fill,drawbox=72:24:8:40:white:fill",
    )
}

/// Two seconds of white, then a white title on black, with the same channel
/// strip at the bottom throughout.
pub fn title_after_white() -> Option<Fixture> {
    drawn(
        "title-after-white",
        "color=white:duration=6:size=640x360:rate=30",
        "drawbox=c=black:t=fill:enable='gte(t,2)',\
         drawbox=280:150:12:60:white:fill,drawbox=310:150:12:60:white:fill,\
         drawbox=340:150:12:60:white:fill,\
         drawbox=0:320:640:40:black:fill,drawbox=40:328:20:24:white:fill,\
         drawbox=80:328:20:24:white:fill,drawbox=120:328:20:24:white:fill,\
         drawbox=160:328:20:24:white:fill,drawbox=200:328:20:24:white:fill",
    )
}

/// Eighteen seconds of a still picture; a small mark appears at second 9.
pub fn small_late_change() -> Option<Fixture> {
    let still = drawn(
        "small-late-change",
        "smptebars=duration=18:size=640x360:rate=4",
        "drawbox=300:100:12:12:black:fill:enable='gte(t,9)'",
    )?;
    Some(Fixture {
        duration: 18.0,
        ..still
    })
}

/// A lavfi `source` of six seconds with `filters` drawn on it.
fn drawn(tag: &str, source: &str, filters: &str) -> Option<Fixture> {
    require_ffmpeg()?;
    let args = strings(&[
        "-f",
        "lavfi",
        "-i",
        source,
        "-vf",
        filters,
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "drawn.mp4",
    ]);
    let dir = cached(tag, &args, &["drawn.mp4"], |scratch| {
        run_ffmpeg(scratch, &args)
    });
    Some(Fixture {
        media: dir.join("drawn.mp4"),
        sidecar: None,
        duration: 6.0,
    })
}

/// Two exact PCM runs at video seconds 1..2 and 3..5; the container starts at 10.
pub fn sparse_audio(rate: u32) -> Option<Fixture> {
    require_ffmpeg()?;
    let args = strings(&[
        "-f",
        "lavfi",
        "-i",
        "color=c=blue:s=64x48:r=1:d=5",
        "-f",
        "lavfi",
        "-i",
        &format!("aevalsrc='if(lt(t,1),0.25,0.75)':s={rate}:d=3"),
        "-af",
        // Create the gap directly: aselect is a no-op in FFmpeg 8.0.1.
        &format!(
            "asetnsamples=n={}:p=0,asetpts='PTS+(1+gte(T,1))/TB'",
            rate / 100
        ),
        "-c:v",
        "ffv1",
        "-c:a",
        "pcm_f32le",
        "-output_ts_offset",
        "10",
        "audio.mkv",
    ]);
    let dir = cached("sparse-audio", &args, &["audio.mkv"], |scratch| {
        run_ffmpeg(scratch, &args)
    });
    Some(Fixture {
        media: dir.join("audio.mkv"),
        sidecar: None,
        duration: 5.0,
    })
}

/// Three seconds of lossy audio with smooth tone markers centered at 0.25s
/// and 2.75s, exercising decoder skip-samples and resampler delay.
pub fn primed_audio(codec: &str) -> Option<Fixture> {
    require_ffmpeg()?;
    let rate = if codec == "aac" { "44100" } else { "48000" };
    let filename = if codec == "aac" {
        "audio.mp4"
    } else {
        "audio.mkv"
    };
    let args = strings(&[
        "-f",
        "lavfi",
        "-i",
        // Supply enough video frames for probing to establish its own origin;
        // a three-frame video can inherit Opus's negative stream start time.
        "color=c=blue:s=64x48:r=30:d=3",
        "-f",
        "lavfi",
        "-i",
        &format!(
            "aevalsrc=0.5*sin(2*PI*1000*t)*(exp(-pow((t-0.25)/0.01\\,2))+exp(-pow((t-2.75)/0.01\\,2))):s={rate}:d=3"
        ),
        "-c:v",
        "libx264",
        "-c:a",
        codec,
        // Preserve the requested source clock, including encoder pre-roll.
        // Automatic muxer timestamp shifts are not what this fixture tests.
        "-avoid_negative_ts",
        "disabled",
        filename,
    ]);
    let dir = cached("primed-audio", &args, &[filename], |scratch| {
        run_ffmpeg(scratch, &args)
    });
    Some(Fixture {
        media: dir.join(filename),
        sidecar: None,
        duration: 3.0,
    })
}

/// A legal long-GOP recording with a sparse keyframe tail: keyframes
/// forced at 0,2,..,10 then 25 and `duration - 0.1`, everything else
/// suppressed (`-g 9999 -sc_threshold 0`) — the screen-capture/`-g 600`
/// cadence where minute-scale keyframe gaps are the file's legal pacing.
/// A keyframe-only decode must surface the tail keyframes: dropping them
/// loses the last `duration - 10` seconds of a healthy file.
pub fn sparse_tail_keyframes(duration: f32) -> Option<Fixture> {
    require_ffmpeg()?;
    let last = duration - 0.1;
    let args: Vec<String> = [
        "-f",
        "lavfi",
        "-i",
        &format!("testsrc2=duration={duration}:size=320x180:rate=30,rotate=t"),
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-force_key_frames",
        &format!("0,2,4,6,8,10,25,{last}"),
        "-g",
        "9999",
        "-keyint_min",
        "9999",
        "-sc_threshold",
        "0",
        "sparse.mp4",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    let dir = cached("sparse-tail-keyframes", &args, &["sparse.mp4"], |scratch| {
        run_ffmpeg(scratch, &args);
    });
    Some(Fixture {
        media: dir.join("sparse.mp4"),
        sidecar: None,
        duration,
    })
}

/// [`h264_talk`] plus a generated `.srt` sidecar with one cue per two
/// seconds. The sidecar's stem deliberately differs from the media's, so a
/// run with `SubtitleSource::Auto` on the shared media never discovers it.
pub fn with_srt_sidecar(duration: f32) -> Option<Fixture> {
    let base = h264_talk(duration)?;
    let srt = srt_text(duration);
    let dir = cached(
        "srt-sidecar",
        std::slice::from_ref(&srt),
        &["sidecar.srt"],
        |scratch| {
            fs::write(scratch.join("sidecar.srt"), &srt).expect("writing sidecar srt");
        },
    );
    Some(Fixture {
        media: base.media,
        sidecar: Some(dir.join("sidecar.srt")),
        duration,
    })
}

/// [`h264_talk`] re-cut with `-ss` before `-i` plus stream copy: the mp4
/// edit list makes presentation start at 0 (header `start_time = 0`) while
/// the copied packets from the preceding keyframe keep legitimate negative
/// pts (down to `cut`'s distance from that keyframe) — the legal shape the
/// segmenter must treat as one identity segment: pre-roll stays within the
/// allowance, so no seam, no drop, no re-anchor.
pub fn edit_list_cut(duration: f32, cut: f32) -> Option<Fixture> {
    let base = h264_talk(duration)?;
    let args: Vec<String> = [
        "-ss",
        &format!("{cut}"),
        "-i",
        base.media.to_str().expect("fixture path is utf-8"),
        "-c",
        "copy",
        "cut.mp4",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    let dir = cached("edit-list-cut", &args, &["cut.mp4"], |scratch| {
        run_ffmpeg(scratch, &args);
    });
    Some(Fixture {
        media: dir.join("cut.mp4"),
        sidecar: None,
        duration: duration - cut,
    })
}

/// Regression shape for 7f7191f: two sine segments concat'd with different
/// sample rates — audio decode must follow the mid-stream change.
///
/// Two MPEG-TS segments (aac at 44100 Hz, then 22050 Hz; the second offset
/// to continue the first's timeline) byte-concatenated, so the decoder sees
/// the audio parameters change mid-stream while the container demuxes as
/// one continuous file.
pub fn audio_param_change(duration: f32) -> Option<Fixture> {
    spliced_audio(duration, false)
}

/// Two MPEG-TS segments whose clocks restart at zero at the splice.
pub fn reset_av_clock(duration: f32) -> Option<Fixture> {
    spliced_audio(duration, true)
}

fn spliced_audio(duration: f32, reset: bool) -> Option<Fixture> {
    require_ffmpeg()?;
    let half = duration / 2.0;
    // Each lavfi segment restarts its clock at 0, so with identical filters
    // the second segment would replay the first's rotations frame for frame
    // and dedup would discard it wholesale; a distinct look (negated, other
    // rotation phase and speed) keeps both segments' frames alive.
    let seg = |rate: u32, offset: f32, look: &str, out: &str| -> Vec<String> {
        [
            "-f",
            "lavfi",
            "-i",
            &format!("testsrc2=duration={half}:size=640x360:rate=30,{look}"),
            "-f",
            "lavfi",
            "-i",
            &format!("sine=frequency=440:sample_rate={rate}:duration={half}"),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ar",
            &rate.to_string(),
            "-muxdelay",
            "0",
            "-muxpreload",
            "0",
            "-output_ts_offset",
            &format!("{offset}"),
            "-f",
            "mpegts",
            out,
        ]
        .iter()
        .map(|s| s.to_string())
        .collect()
    };
    let first = seg(44_100, 0.0, "rotate=t", "seg1.ts");
    let second = seg(
        if reset { 44_100 } else { 22_050 },
        if reset { 0.0 } else { half },
        "negate,rotate=0.7+1.3*t",
        "seg2.ts",
    );
    let key: Vec<String> = first.iter().chain(second.iter()).cloned().collect();
    let dir = cached("audio-param-change", &key, &["concat.ts"], |scratch| {
        run_ffmpeg(scratch, &first);
        run_ffmpeg(scratch, &second);
        let mut bytes = fs::read(scratch.join("seg1.ts")).expect("reading seg1.ts");
        bytes.extend(fs::read(scratch.join("seg2.ts")).expect("reading seg2.ts"));
        fs::write(scratch.join("concat.ts"), bytes).expect("writing concatenated ts");
    });
    Some(Fixture {
        media: dir.join("concat.ts"),
        sidecar: None,
        duration,
    })
}

/// A clean testsrc2 MPEG-TS remuxed with a `setts` bitstream filter
/// rewriting selected video packet timestamps: the raw material for the
/// decode pass's timeline-segmenter integration tests.
///
/// `expr` is an ffmpeg `setts` pts expression over `N` (packet index) and
/// `PTS` (90 kHz ticks); commas inside function calls must be escaped as
/// `\,` for the bsf option parser. B-frames are disabled so decode order
/// equals presentation order and packet index maps 1:1 onto the frames the
/// segmenter sees; MPEG-TS is used because its 33-bit pts field round-trips
/// far-future values that MP4's composition offsets cannot represent.
pub fn corrupt_pts(tag: &str, duration: f32, expr: &str) -> Option<Fixture> {
    corrupt_clock(tag, duration, expr, None)
}

/// Video and audio packet timestamp corruption, with audio starting 0.5s late.
pub fn corrupt_av_pts(tag: &str, duration: f32, video: &str, audio: &str) -> Option<Fixture> {
    corrupt_clock(tag, duration, video, Some(audio))
}

fn corrupt_clock(tag: &str, duration: f32, expr: &str, audio: Option<&str>) -> Option<Fixture> {
    require_ffmpeg()?;
    let mut clean: Vec<String> = [
        "-f",
        "lavfi",
        "-i",
        &format!("testsrc2=duration={duration}:size=320x180:rate=30,rotate=t"),
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-bf",
        "0",
        "-g",
        "30",
        "-muxdelay",
        "0",
        "-muxpreload",
        "0",
        "-f",
        "mpegts",
        "clean.ts",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    if audio.is_some() {
        clean.insert(0, "-copyts".into());
        clean.splice(
            5..5,
            [
                "-f",
                "lavfi",
                "-i",
                &format!(
                    "sine=frequency=440:sample_rate=48000:duration={},asetpts=PTS+0.5/TB",
                    duration - 0.5
                ),
            ]
            .map(String::from),
        );
        let end = clean.len() - 1;
        clean.splice(end..end, ["-c:a", "aac"].map(String::from));
    }
    let mut remux: Vec<String> = [
        "-i",
        "clean.ts",
        "-c",
        "copy",
        "-bsf:v",
        &format!("setts=pts={expr}"),
        "-copyts",
        "-muxdelay",
        "0",
        "-muxpreload",
        "0",
        "-f",
        "mpegts",
        "corrupt.ts",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    if let Some(expr) = audio {
        let end = remux.len() - 1;
        remux.splice(
            end..end,
            ["-bsf:a".to_string(), format!("setts=pts={expr}")],
        );
    }
    let key: Vec<String> = clean.iter().chain(remux.iter()).cloned().collect();
    let dir = cached(tag, &key, &["corrupt.ts"], |scratch| {
        run_ffmpeg(scratch, &clean);
        run_ffmpeg(scratch, &remux);
    });
    Some(Fixture {
        media: dir.join("corrupt.ts"),
        sidecar: None,
        duration,
    })
}

/// Red/green/blue/white quadrants, with counterclockwise display rotation
/// followed by optional flips. Identity has no display matrix.
pub fn display_oriented(rotation: i32, hflip: bool, vflip: bool) -> Option<Fixture> {
    require_ffmpeg()?;
    let encode = strings(&[
        "-f",
        "lavfi",
        "-i",
        "color=white:size=160x96:rate=1:duration=1,\
         drawbox=x=0:y=0:w=80:h=48:color=red:t=fill,\
         drawbox=x=80:y=0:w=80:h=48:color=lime:t=fill,\
         drawbox=x=0:y=48:w=80:h=48:color=blue:t=fill",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "0",
        "corners.mp4",
    ]);
    let base = cached(
        "orientation-corners",
        &encode,
        &["corners.mp4"],
        |scratch| {
            run_ffmpeg(scratch, &encode);
        },
    );
    let mut fixture = Fixture {
        media: base.join("corners.mp4"),
        sidecar: None,
        duration: 1.0,
    };
    if rotation == 0 && !hflip && !vflip {
        return Some(fixture);
    }
    let mut args = strings(&["-display_rotation", &rotation.to_string()]);
    if hflip {
        args.push("-display_hflip".into());
    }
    if vflip {
        args.push("-display_vflip".into());
    }
    args.extend(strings(&[
        "-i",
        fixture.media.to_str().expect("fixture path is utf-8"),
        "-c",
        "copy",
        "oriented.mp4",
    ]));
    let dir = cached("display-oriented", &args, &["oriented.mp4"], |scratch| {
        run_ffmpeg(scratch, &args);
    });
    fixture.media = dir.join("oriented.mp4");
    Some(fixture)
}

/// [`h264_talk`] with an embedded SubRip track of `cues` one-kilobyte
/// cues, one every 10ms: enough decoded subtitle data per pass that a
/// per-cue leak shows in process memory.
pub fn embedded_subtitle_track(duration: f32, cues: u32) -> Option<Fixture> {
    let base = h264_talk(duration)?;
    let text = "x".repeat(1000);
    let mut srt = String::new();
    for i in 0..cues {
        let (start, end) = (i * 10, i * 10 + 5);
        srt.push_str(&format!(
            "{}\n00:00:{:02},{:03} --> 00:00:{:02},{:03}\n{text}\n\n",
            i + 1,
            start / 1000,
            start % 1000,
            end / 1000,
            end % 1000,
        ));
    }
    let args = strings(&[
        "-i",
        base.media.to_str().expect("fixture path is utf-8"),
        "-i",
        "track.srt",
        "-map",
        "0",
        "-map",
        "1",
        "-c",
        "copy",
        "-c:s",
        "srt",
        "subs.mkv",
    ]);
    let key: Vec<String> = args.iter().cloned().chain([srt.clone()]).collect();
    let dir = cached("embedded-subtitle", &key, &["subs.mkv"], |scratch| {
        fs::write(scratch.join("track.srt"), &srt).expect("writing subtitle track");
        run_ffmpeg(scratch, &args);
    });
    Some(Fixture {
        media: dir.join("subs.mkv"),
        sidecar: None,
        duration,
    })
}

/// The [`h264_talk`] tracks under another file name, whose extension picks
/// the container. `tracks` says which to carry and how: `&["-c", "copy"]`
/// keeps both as they are, `&["-vn", "-c:a", "flac"]` makes a bare audio file.
pub fn repacked(duration: f32, name: &str, tracks: &[&str]) -> Option<Fixture> {
    let base = h264_talk(duration)?;
    let mut args = strings(&["-i", base.media.to_str().expect("fixture path is utf-8")]);
    args.extend(strings(tracks));
    args.push(name.to_string());
    let dir = cached("repacked", &args, &[name], |scratch| {
        run_ffmpeg(scratch, &args)
    });
    Some(Fixture {
        media: dir.join(name),
        sidecar: None,
        duration,
    })
}

/// Twelve seconds of a live stream as one segment file, whose first picture has the
/// timestamp `start`. Between seconds 2 and 3 the picture is white and a tone
/// sounds. Pieces with another `start` show other pictures, which the pipeline does
/// not take for repeats. The extension of `name` picks the container; `tracks` has
/// more output options, such as `&["-an"]`.
pub fn live_piece(name: &str, start: f64, size: &str, tracks: &[&str]) -> Option<Fixture> {
    require_ffmpeg()?;
    let mut args = strings(&[
        "-f",
        "lavfi",
        "-i",
        &format!(
            "testsrc2=duration=12:size={size}:rate=25,rotate=t+{start},\
             drawbox=c=white:t=fill:enable='gte(t,2)*lt(t,3)'"
        ),
        "-f",
        "lavfi",
        "-i",
        "aevalsrc='0.5*sin(2*PI*1000*t)*gte(t,2)*lt(t,3)':s=48000:d=12",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-g",
        "50",
        "-c:a",
        "aac",
        "-output_ts_offset",
        &start.to_string(),
        "-muxdelay",
        "0",
        "-muxpreload",
        "0",
    ]);
    if name.ends_with(".mp4") {
        args.extend(strings(&[
            "-movflags",
            "+frag_keyframe+empty_moov+default_base_moof+frag_discont",
        ]));
    }
    args.extend(strings(tracks));
    args.push(name.to_string());
    let dir = cached("live-piece", &args, &[name], |scratch| {
        run_ffmpeg(scratch, &args)
    });
    Some(Fixture {
        media: dir.join(name),
        sidecar: None,
        duration: 12.0,
    })
}

/// The [`h264_talk`] tracks as a DASH manifest, one segment file per track
/// beside it. `media` is the manifest.
pub fn dash_manifest(duration: f32) -> Option<Fixture> {
    let base = h264_talk(duration)?;
    let args = strings(&[
        "-i",
        base.media.to_str().expect("fixture path is utf-8"),
        "-c",
        "copy",
        "-f",
        "dash",
        "-single_file",
        "1",
        "manifest.mpd",
    ]);
    let artifacts = [
        "manifest.mpd",
        "manifest-stream0.mp4",
        "manifest-stream1.mp4",
    ];
    let dir = cached("dash-manifest", &args, &artifacts, |scratch| {
        run_ffmpeg(scratch, &args)
    });
    Some(Fixture {
        media: dir.join("manifest.mpd"),
        sidecar: None,
        duration,
    })
}

fn strings(args: &[&str]) -> Vec<String> {
    args.iter().map(|s| s.to_string()).collect()
}

/// `Some(())` when the ffmpeg CLI is on PATH (detected once per process).
/// Absent + `AV_REQUIRE_MEDIA_TESTS` set panics; absent otherwise returns
/// `None` so the caller can skip.
fn require_ffmpeg() -> Option<()> {
    static PRESENT: OnceLock<bool> = OnceLock::new();
    let present = *PRESENT.get_or_init(|| {
        Command::new("ffmpeg")
            .arg("-version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
    });
    if present {
        return Some(());
    }
    if std::env::var_os("AV_REQUIRE_MEDIA_TESTS").is_some() {
        panic!(
            "AV_REQUIRE_MEDIA_TESTS is set but no ffmpeg CLI is on PATH; \
             install ffmpeg — CI must not silently skip the real-decode tests"
        );
    }
    None
}

/// The [`h264_talk`] encode recipe, shared with [`with_srt_sidecar`] so both
/// resolve to the same cached media.
fn talk_args(duration: f32) -> Vec<String> {
    [
        "-f",
        "lavfi",
        "-i",
        &format!("testsrc2=duration={duration}:size=640x360:rate=30,rotate=t"),
        "-f",
        "lavfi",
        "-i",
        &format!("sine=frequency=440:sample_rate=44100:duration={duration}"),
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-g",
        "30",
        "-c:a",
        "aac",
        "-shortest",
        "talk.mp4",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect()
}

/// One SRT cue per two seconds, covering `[0, duration)`.
fn srt_text(duration: f32) -> String {
    let cues = ((duration / 2.0).ceil() as u32).max(1);
    let mut out = String::new();
    for i in 0..cues {
        let start = i * 2;
        out.push_str(&format!(
            "{}\n00:00:{:02},000 --> 00:00:{:02},500\nSynthesized cue number {}\n\n",
            i + 1,
            start,
            start + 1,
            i + 1
        ));
    }
    out
}

/// Resolve the recipe's cache directory, synthesizing it on a miss.
///
/// `build` runs in a scratch directory next to the final one (same
/// filesystem); afterwards each named artifact is renamed into place, so a
/// concurrent test process either sees the complete artifact or a cache
/// miss — never a half-written file. A process-local mutex additionally
/// keeps concurrent tests in this process from encoding the same recipe
/// twice.
fn cached(tag: &str, key: &[String], artifacts: &[&str], build: impl FnOnce(&Path)) -> PathBuf {
    let dir = fixture_dir(tag, key);
    let ready = |d: &Path| artifacts.iter().all(|a| d.join(a).exists());
    if ready(&dir) {
        return dir;
    }

    static SYNTH: Mutex<()> = Mutex::new(());
    let _guard = SYNTH.lock().expect("fixture synthesis lock");
    if ready(&dir) {
        return dir;
    }

    let scratch = dir.with_extension(format!("build-{}", std::process::id()));
    let _ = fs::remove_dir_all(&scratch);
    fs::create_dir_all(&scratch).expect("creating fixture scratch dir");
    build(&scratch);
    fs::create_dir_all(&dir).expect("creating fixture cache dir");
    for artifact in artifacts {
        // Same-filesystem rename: atomic promotion into the cache dir.
        fs::rename(scratch.join(artifact), dir.join(artifact))
            .unwrap_or_else(|e| panic!("promoting fixture artifact {artifact}: {e}"));
    }
    let _ = fs::remove_dir_all(&scratch);
    dir
}

/// `temp_dir()/agent-video-fixtures/<tag>-<hash of recipe version + key>`.
fn fixture_dir(tag: &str, key: &[String]) -> PathBuf {
    let mut hasher = DefaultHasher::new();
    RECIPE_VERSION.hash(&mut hasher);
    tag.hash(&mut hasher);
    key.hash(&mut hasher);
    std::env::temp_dir()
        .join("agent-video-fixtures")
        .join(format!("{tag}-{:016x}", hasher.finish()))
}

/// Run one ffmpeg invocation in `dir`, panicking with its stderr on failure.
fn run_ffmpeg(dir: &Path, args: &[String]) {
    let output = Command::new("ffmpeg")
        .current_dir(dir)
        .args(["-hide_banner", "-nostdin", "-y"])
        .args(args)
        .output()
        .expect("spawning ffmpeg (presence was checked at fixture request)");
    if !output.status.success() {
        panic!(
            "ffmpeg {args:?} failed ({}):\n{}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

/// Eighty seconds of A/B transitions followed by a held B. With uniform flashes,
/// the two scenes deliberately collide under a gradient-only image hash.
pub fn revisited_static_scene(uniform_flashes: bool) -> Option<Fixture> {
    require_ffmpeg()?;
    let luma = if uniform_flashes {
        "if(lt(N,20),if(mod(N,2),235,16),235)"
    } else {
        "if(eq(N,0)+eq(N,2),if(lt(X,W/2),32,224),if(lt(X,W/2),224,32))"
    };
    let args: Vec<String> = [
        "-f",
        "lavfi",
        "-i",
        &format!("nullsrc=size=128x96:rate=1:duration=80,geq=lum='{luma}':cb=128:cr=128"),
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "18",
        "-g",
        "1",
        "-pix_fmt",
        "yuv420p",
        "scene.mp4",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    let dir = cached("revisited-static", &args, &["scene.mp4"], |scratch| {
        run_ffmpeg(scratch, &args)
    });
    Some(Fixture {
        media: dir.join("scene.mp4"),
        sidecar: None,
        duration: 80.0,
    })
}
