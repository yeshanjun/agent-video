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
use crate::time::Window;
use agent_video_core::media::clip::CLIP_MIME;
use agent_video_core::types::{GridImage, format_ts};
use agent_video_core::wire::Coverage;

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

/// One text block for all grids: ranges, key frames, subtitles, notices.
fn describe_grids(meta: &CoreMetadata, notices: &[String]) -> String {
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
        window: Option<Window>,
        mut notices: Vec<String>,
    ) -> CallToolResult {
        // The text block is charged first and never dropped: it carries
        // the ranges and subtitles that make any returned image legible,
        // and a transcript can make it large enough to matter.
        let spent = describe_grids(&meta, &notices).len() + RESPONSE_OVERHEAD;
        let kept = self.fits(&meta.grids, spent);
        if kept < meta.grids.len() {
            let start = window.map_or(0.0, |window| window.start());
            let resumes_at = format_ts(next_page(&meta.grids, kept, start) as f32);
            let dropped = meta.grids.len() - kept;
            let total = meta.grids.len();
            let ceiling = crate::plan::format_bytes(self.max_bytes as u64);
            notices.push(format!(
                "response budget: {dropped} of {total} grids did not fit the {ceiling} \
                 ceiling and were dropped. Call again with from: {resumes_at} for the rest; it \
                 can repeat a frame or a subtitle of this answer. Or use the CLI \
                 (`agent-video watch -o dir/`), which writes grids as files and has no such \
                 ceiling."
            ));
            meta.grids.truncate(kept);
        } else if let Some(window) = window {
            // Not when grids are dropped: the end is then on a later page.
            notices.extend(quiet_end(window, &meta));
        }
        ready_result(meta, &notices)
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
    fn fits(&self, grids: &[agent_video_core::wire::Grid], already_spent: usize) -> usize {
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

/// The second at which the next page starts when only the first `kept` of
/// `grids` fit a page that started at `start`.
///
/// Subtitles go to the nearest grid, so everything before the end of the kept
/// ones was given, and what lies between them and the next grid was not. The
/// document rounds its times to the nearest second; one second less is never
/// after the real end. A page too short for that goes on at the first dropped
/// grid, and always moves forward.
fn next_page(grids: &[agent_video_core::wire::Grid], kept: usize, start: f64) -> f64 {
    let ends = grids[..kept].iter().map(|grid| grid.time_range.end());
    let given = f64::from(ends.fold(0.0, f32::max)) - 1.0;
    let dropped = f64::from(grids[kept].time_range.start());
    [given, dropped]
        .into_iter()
        .find(|&at| at > start)
        .unwrap_or(start.floor() + 1.0)
}

/// Render a parsed core document: one text block, then the grid images.
/// Takes the document by value so base64 payloads move instead of clone.
fn ready_result(meta: CoreMetadata, notices: &[String]) -> CallToolResult {
    let mut content = vec![ContentBlock::text(describe_grids(&meta, notices))];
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
    use agent_video_core::types::LayoutKind;
    use agent_video_core::wire::Grid;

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
            None,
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
            None,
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
            None,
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
        let r = wire.ready(doc(grids), None, Vec::new());
        assert_eq!(
            images(&r),
            1,
            "subtitles spend the budget the second image wanted"
        );
    }

    #[test]
    fn names_a_call_that_resumes_before_the_end_of_the_last_kept_grid() {
        let wire = Wire {
            max_bytes: ceiling_for(1),
        };
        let r = wire.ready(
            doc(vec![
                grid("00:00-01:00", 64 * 1024),
                grid("01:00-02:00", 64 * 1024),
            ]),
            None,
            Vec::new(),
        );
        let text = text(&r);
        assert!(text.contains("from: 00:59"), "{text}");
    }

    #[test]
    fn the_next_page_moves_forward_past_grids_that_overlap() {
        let at = |ranges: &[&str], start| {
            let grids: Vec<Grid> = ranges.iter().map(|range| grid(range, 1)).collect();
            next_page(&grids, 1, start)
        };
        // The dropped entry is a static stretch inside the grid that was kept.
        assert_eq!(at(&["00:00-05:00", "00:10-01:20"], 0.0), 299.0);
        // The kept grid ends where the page began.
        assert_eq!(at(&["00:30-00:31", "01:00-02:00"], 30.0), 60.0);
        assert_eq!(at(&["00:30-00:31", "00:30-02:00"], 30.0), 31.0);
    }

    #[test]
    fn answers_one_oversized_grid_rather_than_withholding_everything() {
        let wire = Wire { max_bytes: 10 };
        let r = wire.ready(doc(vec![grid("00:00-01:00", 64 * 1024)]), None, Vec::new());
        assert_eq!(
            images(&r),
            1,
            "a lone grid past the budget beats an answer with no way forward"
        );
    }
}
