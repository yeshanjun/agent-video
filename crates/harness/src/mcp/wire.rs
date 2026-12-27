// SPDX-License-Identifier: Apache-2.0
//! Wire shapes of one `video` call: argument coercion on the way in, result
//! rendering on the way out.
//!
//! The core JSON is read through [`agent_video_core::wire`] — the same types
//! the child process serialized, so producer and consumer cannot drift.

use std::time::Duration;

use rmcp::model::{CallToolResult, ContentBlock};

use super::download::Pace;
use crate::fault::Fault;
use crate::plan::{format_bytes, quiet_end};
use crate::schema::{Look, Strategy, TimeValue, VideoArgs, VideoBody, Want, wire_names};
use crate::sound::Sound;
use crate::time::{Window, parse_timestamp};
use agent_video_core::media::clip::CLIP_MIME;
use agent_video_core::types::{GridImage, LayoutKind, format_ts};
use agent_video_core::wire::{Coverage, Grid};

/// The document core's `--json` mode emits; one definition for both sides.
pub(super) use agent_video_core::wire::Metadata as CoreMetadata;

// ── argument coercion ──
// Clients do not reliably enforce additionalProperties; coerce defensively.

/// Reject any key the published schema does not advertise.
fn reject_unknown(raw: &serde_json::Map<String, serde_json::Value>) -> Result<(), Fault> {
    let schema = crate::schema::video_input_schema();
    let valid = schema["properties"]
        .as_object()
        .expect("the schema lists its properties");
    match raw.keys().find(|key| !valid.contains_key(*key)) {
        None => Ok(()),
        Some(key) => Err(Fault::bad_input(format!(
            "unknown argument \"{key}\"; valid: {}",
            valid.keys().cloned().collect::<Vec<_>>().join(", ")
        ))),
    }
}

pub(super) fn coerce_args(
    raw: &serde_json::Map<String, serde_json::Value>,
) -> Result<VideoArgs, Fault> {
    reject_unknown(raw)?;
    let source = match raw.get("source") {
        Some(serde_json::Value::String(s)) if !s.is_empty() => s.clone(),
        _ => {
            return Err(Fault::bad_input(
                r#"source must be a non-empty string, e.g. {"source": "/videos/talk.mp4"}"#,
            ));
        }
    };
    let time = |key: &str, example: &str| -> Result<Option<TimeValue>, Fault> {
        match raw.get(key) {
            None => Ok(None),
            Some(serde_json::Value::String(s)) => Ok(Some(TimeValue::Text(s.clone()))),
            Some(v) if v.is_number() => Ok(Some(TimeValue::Number(
                v.as_f64()
                    .expect("serde_json numbers are f64-representable"),
            ))),
            Some(_) => Err(Fault::bad_input(format!(
                "{key} must be seconds or a timestamp string, e.g. {example}"
            ))),
        }
    };
    let from = time("from", r#"{"from": "1:23"}"#)?;
    let until = time("until", r#"{"until": 300}"#)?;
    let look = match raw.get("look") {
        None => None,
        Some(v) => Some(serde_json::from_value::<Look>(v.clone()).map_err(|_| {
            Fault::bad_input(format!(
                r#"look must be one of {}, e.g. {{"look": "overview"}}"#,
                wire_names(&Look::ALL).join(", ")
            ))
        })?),
    };
    let strategy = match raw.get("strategy") {
        None => None,
        Some(v) => Some(serde_json::from_value::<Strategy>(v.clone()).map_err(|_| {
            Fault::bad_input(format!(
                r#"strategy must be one of {}, e.g. {{"strategy": "uniform"}}"#,
                wire_names(&Strategy::ALL).join(", ")
            ))
        })?),
    };
    let string = |key: &str, message: &str| -> Result<Option<String>, Fault> {
        match raw.get(key) {
            None => Ok(None),
            Some(serde_json::Value::String(s)) => Ok(Some(s.clone())),
            Some(_) => Err(Fault::bad_input(message)),
        }
    };
    let want = match raw.get("want") {
        None => None,
        Some(v) => Some(serde_json::from_value::<Want>(v.clone()).map_err(|_| {
            Fault::bad_input(format!(
                r#"want must be one of {}, e.g. {{"want": "transcript"}}"#,
                wire_names(&Want::ALL).join(", ")
            ))
        })?),
    };
    let quality = string(
        "quality",
        r#"quality must be a string, e.g. {"want": "file", "quality": "720p"}"#,
    )?;
    let allow_large = match raw.get("allow_large") {
        None => false,
        Some(serde_json::Value::Bool(b)) => *b,
        Some(_) => return Err(Fault::bad_input("allow_large must be true or false")),
    };
    let raw_arg = string(
        "raw",
        r#"raw must be a string of core CLI arguments, e.g. {"raw": "process --strategy keyframes"}"#,
    )?;
    Ok(VideoArgs {
        source,
        from,
        until,
        look,
        strategy,
        want,
        quality,
        allow_large,
        raw: raw_arg,
    })
}

pub(super) fn is_url(source: &str) -> bool {
    let lower = source.to_ascii_lowercase();
    lower.starts_with("http://") || lower.starts_with("https://")
}

/// The scheme of a source that names a protocol this layer does not
/// accept — it parses as a protocol URL by core's classifier (one
/// definition, not a third), but is not an http(s) URL this server can
/// fetch. `None` for http(s) URLs and local paths. Without this check an
/// `rtsp://cam/1` source would fall into the local flow and be diagnosed
/// as a missing file, which is a lie about what the caller sent.
pub(super) fn foreign_scheme(source: &str) -> Option<&str> {
    use agent_video_core::source::Source;
    if is_url(source) {
        return None;
    }
    match Source::classify(source) {
        // The comma matters only for `subfile,…`: the split names the
        // scheme, not the option blob after it.
        Source::Remote(_) => source.split([':', ',']).next(),
        Source::Local(_) => None,
    }
}

// ── result rendering ──

pub(super) fn failed(fault: &Fault) -> CallToolResult {
    let body = VideoBody::Failed {
        error: fault.message.clone(),
        kind: fault.kind,
    };
    let text = serde_json::to_string(&body).expect("VideoBody serializes");
    CallToolResult::error(vec![ContentBlock::text(text)])
}

pub(super) fn json_result(body: &VideoBody) -> CallToolResult {
    let text = serde_json::to_string_pretty(body).expect("VideoBody serializes");
    CallToolResult::success(vec![ContentBlock::text(text)])
}

/// One text block for all grids: ranges, key frames, subtitles, notices. The
/// grids that the response has no room for are in `rest`.
fn describe_grids(meta: &CoreMetadata, notices: &[String], rest: Option<&Rest>) -> String {
    let mut lines: Vec<String> = notices.iter().map(|n| format!("note: {n}")).collect();
    // The coverage view is the wire contract's discrimination rule made
    // type-level: an extract's `duration` is the segment's span, not the
    // video's total — present it as such.
    lines.push(match meta.coverage() {
        Coverage::Segment(seg) => format!(
            "{}: segment {}-{}, {} grid(s) below, read top-left to bottom-right.",
            meta.source,
            format_ts(seg.start()),
            format_ts(seg.end()),
            meta.grids.len()
        ),
        Coverage::Source(duration) => format!(
            "{}: {}, {} grid(s) below, read top-left to bottom-right.",
            meta.source,
            format_ts(duration),
            meta.grids.len()
        ),
    });
    for (i, grid) in meta.grids.iter().enumerate() {
        lines.push(String::new());
        lines.push(format!(
            "[grid {}/{}] {} · layout {} · {} frames",
            i + 1,
            meta.grids.len(),
            grid.time_range,
            grid.layout.as_str(),
            grid.total_frames
        ));
        if !grid.key_frames.is_empty() {
            let keys: Vec<String> = grid
                .key_frames
                .iter()
                .map(|k| format!("{} @{}", k.timestamp, k.grid_position.as_str()))
                .collect();
            lines.push(format!("  key frames (bordered): {}", keys.join(", ")));
        }
        if let Some(subs) = &grid.subtitles
            && !subs.is_empty()
        {
            lines.push("  subtitles:".to_string());
            for line in subs.split('\n') {
                lines.push(format!("    {line}"));
            }
        }
    }
    if let Some(rest) = rest.filter(|rest| !rest.lines.is_empty()) {
        lines.push(String::new());
        lines.push("[dropped grids] subtitles that a next page can miss:".to_string());
        lines.extend(rest.lines.iter().map(|line| format!("    {line}")));
    }
    lines.join("\n")
}

/// Budgeted renderer for media results.
///
/// [`Wire::ready`] is the only path that builds a grid answer: it drops
/// tail grids that would exceed the configured response ceiling and names
/// the `from` value that resumes the window. [`Wire::sound`] does the same for
/// a clip, which is recorded only as far as [`Wire::clip_room`] allows.
pub(super) struct Wire {
    max_bytes: usize,
}

/// Charged once per response for the JSON-RPC envelope and the result
/// wrapper around the content blocks. A fixed allowance, not a
/// measurement: the exact framing belongs to the transport, and the
/// ceiling is a backstop with headroom rather than a tight fit.
const RESPONSE_OVERHEAD: usize = 4 * 1024;

/// Charged per media block for its JSON keys and quoting around the
/// base64 payload.
const BLOCK_OVERHEAD: usize = 128;

impl Wire {
    pub(super) fn new(cfg: &crate::config::Config) -> Self {
        Wire {
            max_bytes: usize::try_from(cfg.budget.max_response_bytes.get()).unwrap_or(usize::MAX),
        }
    }

    /// Render the document of a run over `window` into a result that fits the
    /// ceiling.
    pub(super) fn ready(
        &self,
        mut meta: CoreMetadata,
        window: Window,
        mut notices: Vec<String>,
    ) -> CallToolResult {
        // The text block is charged first and never dropped: it carries
        // the ranges and subtitles that make any returned image legible,
        // and a transcript can make it large enough to matter.
        let spent = describe_grids(&meta, &notices, None).len() + RESPONSE_OVERHEAD;
        let total = meta.grids.len();
        let dropped = meta.grids.split_off(self.fits(&meta.grids, spent));
        let rest = (!dropped.is_empty()).then(|| Rest::of(&dropped, window.start()));
        if let Some(rest) = &rest {
            notices.push(format!(
                "response budget: {} of {total} grids did not fit the {} ceiling and were \
                 dropped.{} Or use the CLI (`agent-video watch -o dir/`), which writes grids as \
                 files and has no such ceiling.",
                dropped.len(),
                format_bytes(self.max_bytes as u64),
                rest.calls()
            ));
        }
        // With a next page, the end is on that one or a later one.
        if rest.as_ref().is_none_or(|rest| rest.from.is_none()) {
            notices.extend(quiet_end(window, &meta));
        }
        ready_result(meta, &notices, rest.as_ref())
    }

    /// Bytes a clip may hold before base64. The text's own prose fits in
    /// [`RESPONSE_OVERHEAD`]; what the caller put into it is charged here.
    pub(super) fn clip_room(&self, source: &str, notices: &[String]) -> usize {
        let text = source.len() + notices.iter().map(String::len).sum::<usize>();
        self.max_bytes
            .saturating_sub(text + RESPONSE_OVERHEAD + BLOCK_OVERHEAD)
            / 4
            * 3
    }

    /// Render a clip recorded within [`Wire::clip_room`]: the text that places
    /// it on the video clock, then the audio.
    pub(super) fn sound(&self, source: &str, clip: &Sound, notices: &[String]) -> CallToolResult {
        use base64::Engine as _;
        let mut lines: Vec<String> = notices.iter().map(|n| format!("note: {n}")).collect();
        if let Some(from) = clip.resumes_at() {
            lines.push(format!(
                "note: response budget: the clip stops at {} because the rest did not fit the {} \
                 ceiling. Call again with from: {from} for the rest, or use the CLI \
                 (`agent-video audio -o clip.aac`), which writes a file and has no such ceiling.",
                format_ts(from as f32),
                format_bytes(self.max_bytes as u64),
            ));
        }
        lines.push(clip.describe(source));
        let data = base64::engine::general_purpose::STANDARD.encode(clip.adts());
        CallToolResult::success(vec![
            ContentBlock::text(lines.join("\n")),
            ContentBlock::audio(data, CLIP_MIME),
        ])
    }

    /// How many leading grids fit the ceiling, given what the response
    /// already spends. At least one always does: a lone grid past the
    /// budget is still better answered than withheld, and truncating to
    /// nothing would leave the caller no way forward.
    fn fits(&self, grids: &[Grid], already_spent: usize) -> usize {
        let mut spent = already_spent;
        for (i, grid) in grids.iter().enumerate() {
            let cost = match &grid.image {
                GridImage::Base64(b64) => b64.len() + BLOCK_OVERHEAD,
                GridImage::File(_) => 0,
            };
            spent = spent.saturating_add(cost);
            if spent > self.max_bytes {
                return i.max(1);
            }
        }
        grids.len()
    }
}

/// What becomes of the grids that a response has no room for. Each picture is
/// on the next page or in reach of [`Rest::near`], each subtitle is on the
/// next page or in `lines`, and each still is in `stills`.
///
/// Core names every time by its nearest second, so what is shown at `t` can lie
/// half a second on either side. The second before `t` is a safe place to
/// resume; the second after the start of a still and the one before its end lie
/// inside it.
struct Rest {
    /// Where the next page starts, always after the start of this one; `None`
    /// when a next page has no more to show.
    from: Option<f64>,
    /// A window for the pictures that start too close to the start of this page
    /// for the next one to show them.
    near: Option<(f64, f64)>,
    /// The spans of the dropped STATIC grids. A later page can lack them: a run
    /// drops black frames beside other pictures, and what is left of a still can
    /// be too short for a grid of its own.
    stills: Vec<(f64, f64)>,
    /// The subtitles of the dropped grids that the next page can miss.
    lines: Vec<String>,
}

/// Longest window that shows a still. A run accepts 5 s between two frames of
/// one, so a shorter window can lie between two frames of a sparse video.
const STILL_SECONDS: f64 = 5.0;

impl Rest {
    fn of(dropped: &[Grid], start: f64) -> Self {
        let span = |grid: &Grid| {
            let range = grid.time_range;
            (f64::from(range.start()), f64::from(range.end()))
        };
        let (stills, moving): (Vec<&Grid>, Vec<&Grid>) = dropped
            .iter()
            .partition(|grid| grid.layout == LayoutKind::Static);
        let moving: Vec<_> = moving.into_iter().map(span).collect();
        let first = start.floor();
        let next = first + 1.0;
        let from = moving
            .iter()
            .filter(|(_, last)| *last > next)
            .map(|(first, _)| (first - 1.0).max(next))
            .reduce(f64::min);
        let near = moving
            .iter()
            .any(|(first, _)| first - 1.0 < next)
            .then_some((first, first + 2.0));
        let on_next_page = |line: &str| {
            let clock = line.split_once(' ').map_or(line, |(clock, _)| clock);
            let shown = parse_timestamp(&TimeValue::Text(clock.to_string()), "clock").ok();
            from.zip(shown).is_some_and(|(from, t)| t - 1.0 >= from)
        };
        let lines = dropped
            .iter()
            .filter_map(|grid| grid.subtitles.as_deref())
            .flat_map(|text| text.split('\n'))
            .filter(|line| !on_next_page(line))
            .map(String::from)
            .collect();
        Rest {
            from,
            near,
            stills: stills.into_iter().map(span).collect(),
            lines,
        }
    }

    /// The calls that show the dropped grids.
    fn calls(&self) -> String {
        let clock = |at: f64| format_ts(at as f32);
        let mut text = String::new();
        if let Some(from) = self.from {
            text += &format!(
                " Call again with from: {} for the rest; it can repeat a frame or a subtitle of \
                 this answer.",
                clock(from)
            );
        }
        if let Some((from, until)) = self.near {
            text += &format!(
                " A dropped picture from the start of this window can be on no later page: to see it, \
                 call with only from: {}, until: {}.",
                clock(from),
                clock(until)
            );
        }
        for &(start, end) in &self.stills {
            text += &format!(
                " The sampled frames looked alike from {} to {}",
                clock(start),
                clock(end)
            );
            let from = start + 1.0;
            let until = (end - 1.0).min(from + STILL_SECONDS);
            if from < until {
                text += &format!(
                    "; to see one, call with only from: {}, until: {}",
                    clock(from),
                    clock(until)
                );
            }
            text += ".";
        }
        text
    }
}

/// Plans and transcripts carry notices in prose instead of separate lines.
pub(super) fn guidance_notes(notices: &[String]) -> String {
    notices.iter().map(|n| format!("Note: {n}. ")).collect()
}

/// Render a parsed core document: one text block, then the grid images.
/// Takes the document by value so base64 payloads move instead of clone.
fn ready_result(meta: CoreMetadata, notices: &[String], rest: Option<&Rest>) -> CallToolResult {
    let mut content = vec![ContentBlock::text(describe_grids(&meta, notices, rest))];
    for grid in meta.grids {
        if let GridImage::Base64(b64) = grid.image {
            content.push(ContentBlock::image(b64, "image/jpeg"));
        }
    }
    CallToolResult::success(content)
}

pub(super) fn pending_result(pace: &Pace) -> CallToolResult {
    let mut head = format!("Download in progress: {}", format_bytes(pace.downloaded));
    if let Some(total) = pace.total.filter(|t| *t > 0) {
        let percent = pace.downloaded.min(total) * 100 / total;
        head += &format!(" / {} ({percent}%)", format_bytes(total));
    }
    if let Some(rate) = pace.rate {
        head += &format!(", ~{}/s", format_bytes(rate as u64));
        if let Some(left) = pace.eta() {
            head += &format!(", ~{} left", format_span(left));
        }
    }
    let waited = format_span(pace.waited);
    json_result(&VideoBody::Pending {
        message: format!(
            "{head}. This call already waited {waited} for it, and the transfer continues in \
             the background — nothing failed and nothing was lost. Repeat this same call: it \
             waits the same {waited} and gives the finished answer the moment it lands. No \
             argument you can pass makes it faster, so a poll buys \
             only a fresh byte count — if the numbers above say the wait is long, report the \
             progress to the user or do other work first, and poll after."
        ),
        call: None,
    })
}

/// How far a capture is: seconds of the stream.
pub(super) fn capture_message(captured: u64, total: Option<u64>) -> String {
    let total = total.map(|t| format!(" of {t}")).unwrap_or_default();
    format!("capturing: {captured}{total} s of the live stream")
}

/// A capture that outlasts its call; `call` gets it.
pub(super) fn pending_capture(pace: &Pace, call: &VideoArgs) -> CallToolResult {
    let waited = format_span(pace.waited);
    let answer = match call.want {
        Some(Want::File) => "answers `saved` with the path of the file",
        _ => "gives this answer",
    };
    json_result(&VideoBody::Pending {
        message: format!(
            "{}. This call already waited {waited}, and the capture goes on in the background. To \
             get it, make the call in `call` (copy it verbatim): it waits the same {waited} and \
             {answer} the moment the capture is done. The URL starts another capture of another \
             part.",
            capture_message(pace.downloaded, pace.total)
        ),
        call: Some(call.clone()),
    })
}

fn format_span(span: Duration) -> String {
    let secs = span.as_secs();
    match secs {
        0..60 => format!("{secs}s"),
        _ => format!("{}m{:02}s", secs / 60, secs % 60),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_video_core::types::{GridMeta, LayoutKind, TimeRange};

    fn grid(range: &str, bytes: usize) -> Grid {
        Grid {
            image: GridImage::Base64("x".repeat(bytes)),
            time_range: agent_video_core::pipeline::parse_range(range).expect("fixture range"),
            total_frames: 1,
            key_frames: Vec::new(),
            layout: LayoutKind::Uniform,
            subtitles: None,
        }
    }

    fn doc(grids: Vec<Grid>) -> CoreMetadata {
        let json = serde_json::json!({
            "source": "v.mp4",
            "duration": 600.0,
            "settings": { "max_edge": 2048, "quality": "low", "detail": "standard" },
            "grids": [],
        });
        let mut meta: CoreMetadata = serde_json::from_value(json).expect("document");
        meta.grids = grids;
        meta
    }

    /// The window of a video as long as the one of [`doc`].
    fn whole() -> Window {
        window(0.0, 600.0)
    }

    fn window(from: f64, until: f64) -> Window {
        let (from, until) = (TimeValue::Number(from), TimeValue::Number(until));
        let resolved = crate::time::resolve_window(Some(&from), Some(&until), 600.0);
        resolved.expect("a window of the video").0
    }

    fn images(result: &CallToolResult) -> usize {
        result
            .content
            .iter()
            .filter(|c| matches!(c, ContentBlock::Image(_)))
            .count()
    }

    fn text(result: &CallToolResult) -> String {
        result
            .content
            .iter()
            .filter_map(|c| match c {
                ContentBlock::Text(t) => Some(t.text.clone()),
                _ => None,
            })
            .collect()
    }

    fn wire_bytes(result: &CallToolResult) -> usize {
        serde_json::to_string(result)
            .expect("a result serializes")
            .len()
    }

    fn ceiling_for(n: usize) -> usize {
        RESPONSE_OVERHEAD + 4 * 1024 + n * (64 * 1024 + BLOCK_OVERHEAD)
    }

    #[test]
    fn passes_a_document_that_fits() {
        let wire = Wire {
            max_bytes: ceiling_for(2),
        };
        let r = wire.ready(
            doc(vec![
                grid("00:00-01:00", 64 * 1024),
                grid("01:00-02:00", 64 * 1024),
            ]),
            whole(),
            Vec::new(),
        );
        assert_eq!(images(&r), 2);
        assert!(!text(&r).contains("response budget"), "{}", text(&r));
    }

    #[test]
    fn drops_grids_past_the_ceiling_from_the_tail() {
        let wire = Wire {
            max_bytes: ceiling_for(2),
        };
        let r = wire.ready(
            doc(vec![
                grid("00:00-01:00", 64 * 1024),
                grid("01:00-02:00", 64 * 1024),
                grid("02:00-03:00", 64 * 1024),
            ]),
            whole(),
            Vec::new(),
        );
        assert_eq!(images(&r), 2, "the tail goes, the window's start stays");
    }

    #[test]
    fn keeps_the_whole_response_under_the_ceiling() {
        let wire = Wire {
            max_bytes: ceiling_for(2),
        };
        let r = wire.ready(
            doc(vec![
                grid("00:00-01:00", 64 * 1024),
                grid("01:00-02:00", 64 * 1024),
                grid("02:00-03:00", 64 * 1024),
            ]),
            whole(),
            Vec::new(),
        );
        assert!(
            wire_bytes(&r) <= ceiling_for(2),
            "the ceiling bounds the response, not just its images: {} > {}",
            wire_bytes(&r),
            ceiling_for(2)
        );
    }

    #[test]
    fn a_fat_text_block_is_charged_against_the_same_ceiling() {
        let wire = Wire {
            max_bytes: ceiling_for(2),
        };
        let mut grids = vec![
            grid("00:00-01:00", 64 * 1024),
            grid("01:00-02:00", 64 * 1024),
        ];
        grids[0].subtitles = Some("x".repeat(64 * 1024));
        let r = wire.ready(doc(grids), whole(), Vec::new());
        assert_eq!(
            images(&r),
            1,
            "subtitles spend the budget the second image wanted"
        );
    }

    #[test]
    fn names_a_call_that_resumes_before_the_first_dropped_grid() {
        let wire = Wire {
            max_bytes: ceiling_for(1),
        };
        let r = wire.ready(
            doc(vec![
                grid("00:00-01:00", 64 * 1024),
                grid("01:00-02:00", 64 * 1024),
            ]),
            whole(),
            Vec::new(),
        );
        let text = text(&r);
        assert!(text.contains("from: 00:59"), "{text}");
    }

    /// Pseudo-random numbers, the same in every run.
    struct Dice(u64);

    impl Dice {
        fn below(&mut self, limit: f64) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 53) as f64 * limit
        }

        fn pick<T: Copy>(&mut self, from: &[T]) -> T {
            from[self.below(from.len() as f64) as usize]
        }
    }

    /// A made-up video, and what a `process` run shows of it.
    struct Film {
        until: f64,
        chunk_seconds: f64,
        /// Frames that a grid holds.
        capacity: usize,
        /// Times of the visible frames that differ from the one before.
        frames: Vec<f64>,
        /// Stretches of black, each long enough for a STATIC grid.
        stills: Vec<(f64, f64)>,
        cues: usize,
        subtitles: agent_video_core::subtitle::Subtitles,
    }

    /// A picture and when it is in the video: a frame at one time, a still for
    /// longer.
    #[derive(Clone, Copy, Debug)]
    struct Picture {
        start: f64,
        end: f64,
        black: bool,
    }

    /// The grids of one run, and the pictures in each.
    type Run = Vec<(Grid, Vec<Picture>)>;

    impl Film {
        fn roll(dice: &mut Dice, dir: &std::path::Path) -> Film {
            use agent_video_core::subtitle::{SrtCue, SubtitleSource, Subtitles, serialize_srt};
            let until = dice.pick(&[1.0, 2.5, 20.0, 90.0, 400.0]) + dice.below(1.0);
            let chunk_seconds = dice.pick(&[0.3, 1.0, 5.0, 60.0]) * dice.pick(&[1.0, 1.7]);
            let count = 1.0 + dice.below(until.min(60.0));
            let mut frames: Vec<f64> = (0..count as usize).map(|_| dice.below(until)).collect();
            let mut stills = Vec::new();
            let mut at = dice.pick(&[0.0, 1.0]) * dice.below(until);
            while at + chunk_seconds < until {
                let end = (at + chunk_seconds + dice.below(until / 2.0)).min(until);
                stills.push((at, end));
                at = end + 0.01 + dice.pick(&[0.1, 10.0]) * dice.below(1.0);
            }
            frames.retain(|&at| !stills.iter().any(|&(from, to)| from <= at && at <= to));
            // The black ends because something else is there.
            let after = stills.iter().map(|(_, end)| end + 0.001);
            frames.extend(after.filter(|&at| at < until));
            frames.sort_by(f64::total_cmp);
            let cues: Vec<(u64, u64, String)> = (0..1 + dice.below(40.0) as usize)
                .map(|i| {
                    let start = dice.below(until);
                    let length = dice.pick(&[0.05, 0.4, 3.0, until]);
                    let ms = |at: f64| (at * 1000.0) as u64;
                    (ms(start), ms(start + length) + 1, format!("cue {i};"))
                })
                .collect();
            let srt = dir.join("cues.srt");
            let text = serialize_srt(cues.iter().map(|(start_ms, end_ms, text)| SrtCue {
                start_ms: *start_ms,
                end_ms: *end_ms,
                text,
            }));
            std::fs::write(&srt, text).expect("write cues");
            let subtitles = Subtitles::resolve(
                &agent_video_core::source::Source::Local("v.mp4".into()),
                SubtitleSource::File(&srt),
                &agent_video_core::media::Stop::new(),
                &agent_video_core::event::Discard,
            );
            Film {
                until,
                chunk_seconds,
                capacity: dice.pick(&[1, 4, 12]),
                frames,
                stills,
                cues: cues.len(),
                subtitles: subtitles.expect("cues parse").expect("a source"),
            }
        }

        /// The pictures of a run without its STATIC grids. Black frames are
        /// dropped, except the first when there is nothing else.
        fn pictures(&self, from: f64, until: f64) -> Vec<Picture> {
            let black = self.stills.iter().any(|s| s.0 <= from && from <= s.1);
            let frame = |at, black| Picture {
                start: at,
                end: at,
                black,
            };
            // The first frame of a run differs from none before it.
            let first = (!black).then_some(from);
            let later = self.frames.iter().copied();
            let later = later.filter(|&at| at > from && at < until);
            let visible: Vec<_> = first.into_iter().chain(later).collect();
            if visible.is_empty() {
                return vec![frame(from, true)];
            }
            visible.into_iter().map(|at| frame(at, false)).collect()
        }

        /// What core gives for `--from from`, also through its JSON.
        fn run(&self, from: f64) -> Run {
            let mut shown: Vec<(LayoutKind, TimeRange, Vec<Picture>)> = Vec::new();
            let mut entry = |layout, pictures: Vec<Picture>| {
                let (start, end) = (pictures[0].start, pictures[pictures.len() - 1].end);
                let range = TimeRange::new(start as f32, end as f32).expect("in order");
                shown.push((layout, range, pictures));
            };
            let mut carry: Vec<Picture> = Vec::new();
            let chunk = |at: f64| (at / self.chunk_seconds).floor();
            for picture in self.pictures(from, self.until) {
                if carry.len() >= self.capacity
                    && chunk(picture.start) > chunk(carry[carry.len() - 1].start)
                {
                    entry(LayoutKind::Uniform, std::mem::take(&mut carry));
                }
                carry.push(picture);
            }
            entry(LayoutKind::Uniform, carry);
            for &(start, end) in &self.stills {
                let start = start.max(from);
                if end - start >= self.chunk_seconds {
                    let black = true;
                    entry(LayoutKind::Static, vec![Picture { start, end, black }]);
                }
            }
            shown.sort_by(|a, b| a.1.start().total_cmp(&b.1.start()));

            let processed = TimeRange::new(from as f32, self.until as f32).expect("in order");
            let spans: Vec<TimeRange> = shown.iter().map(|(_, range, _)| *range).collect();
            let subtitles = self.subtitles.assign(processed, &spans);
            let grids = shown.into_iter().zip(subtitles);
            grids
                .map(|((layout, time_range, pictures), subtitles)| {
                    let meta = GridMeta {
                        image: GridImage::Base64(String::new()),
                        time_range,
                        total_frames: pictures.len(),
                        key_frames: Vec::new(),
                        layout,
                    };
                    let json = serde_json::to_string(&Grid::new(meta, subtitles)).expect("JSON");
                    let mut grid: Grid = serde_json::from_str(&json).expect("own output");
                    grid.image = GridImage::Base64("x".repeat(64 * 1024));
                    (grid, pictures)
                })
                .collect()
        }
    }

    /// The seconds behind each `key: ` in `text`.
    fn clocks(text: &str, key: &str) -> Vec<f64> {
        text.split(key)
            .skip(1)
            .map(|rest| {
                let clock = rest.split([' ', ',', '\n']).next().expect("a time");
                let clock = TimeValue::Text(clock.trim_end_matches('.').to_string());
                parse_timestamp(&clock, key).expect("a time that a call can take")
            })
            .collect()
    }

    #[test]
    fn the_pages_of_any_video_end_and_hold_every_cue_and_picture() {
        let dir = crate::tempdir::TempDir::new("av-pages");
        let mut dice = Dice(0x9e37_79b9_7f4a_7c15);
        let (mut paged, mut nearby, mut stills) = (0, 0, 0);
        for case in 0..1000 {
            let film = Film::roll(&mut dice, &dir);
            let wire = Wire {
                max_bytes: ceiling_for(dice.pick(&[0, 1, 2, 5])),
            };
            let start = dice.pick(&[0.0, 1.0]) * dice.below(film.until * 0.9);
            let whole_run = film.run(start);
            let mut said = String::new();
            let mut seen: Vec<Picture> = Vec::new();
            let (mut from, mut pages) = (start, 0);
            loop {
                let mut run = film.run(from);
                let grids = run.iter().map(|(grid, _)| grid.clone()).collect();
                let answer = wire.ready(doc(grids), window(from, film.until), Vec::new());
                let text = text(&answer);
                pages += 1;
                run.truncate(images(&answer));
                seen.extend(run.iter().flat_map(|(_, pictures)| pictures));
                // A window that the answer names shows what a call with it gives.
                for part in text.split_inclusive('.') {
                    let Some((why, window)) = part.split_once("call with only from: ") else {
                        continue;
                    };
                    let window = format!("from: {window}");
                    let (from, until) = (clocks(&window, "from: "), clocks(&window, "until: "));
                    let shown = film.pictures(from[0], until[0]);
                    if why.contains("looked alike") {
                        assert!(shown[0].black, "case {case}: {part} shows {shown:?}");
                        stills += 1;
                    } else {
                        nearby += 1;
                    }
                    seen.extend(shown);
                }
                let next = clocks(&text, "Call again with from: ");
                said += &text;
                let Some(&next) = next.first() else { break };
                assert!(next > from, "case {case}: {from} -> {next}");
                assert!(next < film.until, "case {case}: {next} is past the end");
                from = next;
            }
            paged += usize::from(pages > 1);
            let all = film.subtitles.assign(
                TimeRange::new(start as f32, film.until as f32).expect("in order"),
                &[TimeRange::new(0.0, 0.0).expect("in order")],
            );
            let agent_video_core::types::GridSubtitles::Text(all) = &all[0] else {
                continue;
            };
            for cue in (0..film.cues).map(|i| format!("cue {i};")) {
                assert!(
                    !all.contains(&cue) || said.contains(&cue),
                    "case {case}: {cue}"
                );
            }
            for lost in whole_run.iter().flat_map(|(_, pictures)| pictures) {
                let shown = seen.iter().any(|picture| {
                    picture.black == lost.black
                        && picture.start <= lost.end
                        && lost.start <= picture.end
                });
                // No window of whole seconds is sure to lie inside a short still.
                let clock = |at: f64| format_ts(at as f32);
                let span = format!("from {} to {}.", clock(lost.start), clock(lost.end));
                let named = lost.end - lost.start < 3.0 && said.contains(&span);
                assert!(shown || named, "case {case}: {lost:?} is on no page");
            }
            assert!(
                pages <= 2 * whole_run.len(),
                "case {case}: {pages} pages for {} grids",
                whole_run.len()
            );
        }
        assert!(
            paged > 200 && nearby > 100 && stills > 100,
            "{paged} paged, {nearby} nearby, {stills} stills"
        );
    }

    #[test]
    fn a_long_cue_and_a_still_do_not_hold_the_next_page_back() {
        let mut grids = vec![
            grid("00:00-05:00", 64 * 1024),
            grid("00:00-01:20", 64 * 1024),
            grid("05:02-09:00", 64 * 1024),
        ];
        grids[1].layout = LayoutKind::Static;
        grids[2].subtitles = Some("00:00 all along\n05:01 in the gap\n05:02 later".to_string());
        let wire = Wire {
            max_bytes: ceiling_for(1),
        };
        let text = text(&wire.ready(doc(grids), whole(), Vec::new()));
        assert!(text.contains("Call again with from: 05:01 "), "{text}");
        assert!(
            text.contains(
                "from 00:00 to 01:20; to see one, call with only from: 00:01, until: 00:06."
            ),
            "{text}"
        );
        assert!(
            text.ends_with("miss:\n    00:00 all along\n    05:01 in the gap"),
            "{text}"
        );
    }

    #[test]
    fn answers_one_oversized_grid_rather_than_withholding_everything() {
        let wire = Wire { max_bytes: 10 };
        let r = wire.ready(
            doc(vec![grid("00:00-01:00", 64 * 1024)]),
            whole(),
            Vec::new(),
        );
        assert_eq!(
            images(&r),
            1,
            "a lone grid past the budget beats an answer with no way forward"
        );
    }
}
