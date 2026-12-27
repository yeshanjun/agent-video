// SPDX-License-Identifier: Apache-2.0
//! The `video` call flow, from coerced arguments to a wire result.
//!
//! Resolves the media one call is about — a local path, what a URL's download
//! left, or a snapshot of a live stream — and gives the view the call asks for.
//! Everything here is synchronous; the rmcp server hosts it via
//! `spawn_blocking`.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use rmcp::model::CallToolResult;

use super::deps::{Notifier, ServerDeps};
use super::download::{Obtained, obtain, wait_out};
use super::invoke::{audio_flow, run_invocation, transcribe_flow};
use super::live::{self, Snapshot};
use super::probe_cache::{Media, probe_media};
use super::wire::{
    capture_message, coerce_args, failed, foreign_scheme, guidance_notes, is_url, json_result,
    pending_capture, pending_result,
};
use crate::fault::Fault;
use crate::fetch::live::{DEFAULT_SECONDS, LiveInfo};
use crate::fetch::{Dest, Probed};
use crate::plan::{decide, decide_raw, live_plan, plan_response, size_label, url_plan};
use crate::probe::coverage_shortfall;
use crate::schema::{
    FILE_IS_WHOLE, Intent, Plan, ProbeSummary, Quality, RecommendedCall, VideoArgs, VideoBody,
    Want, WindowSpec,
};
use crate::time::resolve_window;

/// Handle one `video` call end to end; never panics on model input, errors
/// become `Failed` bodies. `keep_dir` is the host's directory for this call's
/// file, as the request's `_meta` spelled it.
pub fn handle_video_call(
    raw: &serde_json::Map<String, serde_json::Value>,
    keep_dir: Option<&serde_json::Value>,
    deps: &Arc<ServerDeps>,
    notify: &Notifier,
) -> CallToolResult {
    answer(raw, keep_dir, deps, notify).unwrap_or_else(|fault| failed(&fault))
}

fn answer(
    raw: &serde_json::Map<String, serde_json::Value>,
    keep_dir: Option<&serde_json::Value>,
    deps: &Arc<ServerDeps>,
    notify: &Notifier,
) -> Result<CallToolResult, Fault> {
    let args = coerce_args(raw)?;

    // A protocol URL this layer does not fetch (rtsp, rtmp, …) is rejected
    // by name, before any flow can misread it as a local path and diagnose
    // a missing file.
    if let Some(scheme) = foreign_scheme(&args.source) {
        return Err(Fault::bad_input(format!(
            "\"{}\" is a {scheme}:// URL, and this tool cannot fetch {scheme} sources — only \
             http(s) URLs and local file paths are accepted",
            args.source
        )));
    }
    let intent = args.intent()?;
    if matches!(intent, Intent::Transcript(_)) && !deps.whisper.available(&deps.config) {
        return Err(Fault::environment(format!(
            "no transcription available — {}",
            crate::transcribe::unavailable_hint()
        )));
    }

    if !is_url(&args.source) {
        return local(&args, &intent, deps, notify);
    }
    match intent {
        Intent::Plan => {
            let probed = deps
                .fetcher
                .probe_url(&args.source, &deps.config, deps.relay()?)?;
            let (mut plan, note) = match probed {
                Probed::Recording(info) => (url_plan(&args.source, &info, &deps.config), info.note),
                Probed::Live(info) => {
                    let recipe = &info.analysis.recipe;
                    let kept = deps.fetcher.open_live(recipe, &deps.config)?.kept;
                    let info = info.sized(DEFAULT_SECONDS);
                    (live_plan(&args.source, &info, kept), info.note)
                }
            };
            plan.guidance
                .insert_str(0, &guidance_notes(note.as_slice()));
            Ok(json_result(&VideoBody::Plan(plan)))
        }
        Intent::File { quality, window } => {
            save_file(&args, quality, window, keep_dir, deps, notify)
        }
        _ => view_url(&args, &intent, deps, notify),
    }
}

/// Answer a call whose source is a path. A capture can still work on that
/// path, so the call waits for it first, as for a download.
fn local(
    args: &VideoArgs,
    intent: &Intent<'_>,
    deps: &Arc<ServerDeps>,
    notify: &Notifier,
) -> Result<CallToolResult, Fault> {
    let source = &args.source;
    if let Some(Obtained::Pending(pace)) =
        wait_out(&live::key(source), capture_message, deps, notify)?
    {
        return Ok(pending_capture(&pace, args));
    }
    let snapshot = live::known(source, deps)?;
    let notes = snapshot.as_ref().map_or_else(Vec::new, Snapshot::notices);
    // A failed view does not lose the capture: the past cannot be captured again.
    let keep = |mut fault: Fault| {
        for note in &notes {
            fault.message += &format!(". Note: {note}");
        }
        fault
    };
    let media = snapshot
        .as_ref()
        .map_or(Path::new(source), |snapshot| &snapshot.path);
    if let Intent::File { window, .. } = intent
        && let Some(snapshot) = snapshot.as_ref().filter(|snapshot| snapshot.saved)
    {
        if !window.is_bare() {
            return Err(Fault::bad_input(FILE_IS_WHOLE));
        }
        return saved(media, &snapshot.faults, Some(snapshot), deps).map_err(keep);
    }
    let cached = deps.cache.touch_download(media);
    let origin = |_: &ProbeSummary| notes.clone();
    match view(source, intent, media, origin, deps, notify) {
        Err(_) if cached && !media.exists() => Err(Fault::bad_input(format!(
            "{source} is gone: this snapshot was evicted from the cache, or its capture did not \
             finish. Call with the URL of the stream to capture a new part."
        ))),
        answer => answer.map_err(keep),
    }
}

/// Capture a part of a live stream, then answer as for a call with the path of
/// the snapshot.
fn view_live(
    args: &VideoArgs,
    file: Option<(Quality, PathBuf)>,
    info: LiveInfo,
    deps: &Arc<ServerDeps>,
    notify: &Notifier,
) -> Result<CallToolResult, Fault> {
    let call = live::start(args, file, info, deps)?;
    local(&call, &call.intent()?, deps, notify)
}

/// Give a view of a URL's analysis copy, downloading it first if need be.
fn view_url(
    args: &VideoArgs,
    intent: &Intent<'_>,
    deps: &Arc<ServerDeps>,
    notify: &Notifier,
) -> Result<CallToolResult, Fault> {
    for _ in 0..2 {
        let copy = match obtain(&args.source, Dest::Cache, args.allow_large, deps, notify)? {
            Obtained::Ready(copy) => copy,
            Obtained::Pending(pace) => return Ok(pending_result(&pace)),
            Obtained::Live(info) => return view_live(args, None, info, deps, notify),
        };
        let origin = |probe: &ProbeSummary| {
            let note = format!(
                "this comes from the analysis copy of this URL ({}x{}); for a file for the user, \
                 call with want: \"file\"",
                probe.width, probe.height
            );
            let faults = truncation(&copy.path).into_iter().chain(copy.warning);
            std::iter::once(note).chain(faults).collect()
        };
        match view(&args.source, intent, &copy.path, origin, deps, notify) {
            // Evicted between lookup and use, which is a cache miss.
            Err(_) if !copy.path.exists() => {}
            answer => return answer,
        }
    }
    Err(Fault::transient(
        "the analysis copy of this URL was evicted from the cache while it was in use — repeat \
         this call to download it again",
    ))
}

/// What a truncated download lacks, read from the file itself, so that every
/// call that gets the file says it.
fn truncation(file: &Path) -> Option<String> {
    let short = coverage_shortfall(file)?;
    Some(format!(
        "{short}: the source delivered a truncated stream; grids and transcription stop where the \
         tracks end"
    ))
}

/// Save a URL's video file for the user.
fn save_file(
    args: &VideoArgs,
    quality: Quality,
    window: WindowSpec<'_>,
    keep_dir: Option<&serde_json::Value>,
    deps: &Arc<ServerDeps>,
    notify: &Notifier,
) -> Result<CallToolResult, Fault> {
    let dir = match keep_dir {
        None => deps.config.paths.keep.clone(),
        Some(value) => value
            .as_str()
            .map(PathBuf::from)
            .filter(|dir| dir.is_absolute())
            .ok_or_else(|| {
                Fault::bad_input(format!(
                    "the host named {value} as the directory for this file; it must be an \
                     absolute path"
                ))
            })?,
    };
    let obtained = if window.is_bare() {
        let dest = Dest::File {
            quality,
            dir: dir.clone(),
        };
        obtain(&args.source, dest, args.allow_large, deps, notify)?
    } else {
        // What an earlier call saved of this URL is a whole recording.
        let relay = deps.relay()?;
        match deps.fetcher.probe_url(&args.source, &deps.config, relay)? {
            Probed::Recording(_) => return Err(Fault::bad_input(FILE_IS_WHOLE)),
            Probed::Live(info) => Obtained::Live(info),
        }
    };
    match obtained {
        Obtained::Ready(file) => {
            let faults: Vec<_> = truncation(&file.path)
                .into_iter()
                .chain(file.warning)
                .collect();
            saved(&file.path, &faults, None, deps)
        }
        Obtained::Pending(pace) => Ok(pending_result(&pace)),
        Obtained::Live(info) => view_live(args, Some((quality, dir)), info, deps, notify),
    }
}

/// Hand over a file that belongs to the user, with the times of its `snapshot`
/// if it is a part of a live stream.
fn saved(
    file: &Path,
    faults: &[String],
    snapshot: Option<&Snapshot>,
    deps: &ServerDeps,
) -> Result<CallToolResult, Fault> {
    let probe = probe_media(file, deps)?.probe;
    let estimate = snapshot.and_then(Snapshot::estimate);
    let estimate = estimate.map_or_else(String::new, |note| format!(" Note: {note}."));
    Ok(json_result(&VideoBody::Saved {
        path: file.to_string_lossy().into_owned(),
        guidance: format!(
            "The video is saved ({}). The file belongs to the user: hand over the path.{estimate}",
            size_label(probe.size_bytes)
        ),
        probe,
        started_at: snapshot.map(Snapshot::started_at),
        ended_at: snapshot.map(Snapshot::ended_at),
        warning: (!faults.is_empty()).then(|| faults.join("; ")),
    }))
}

/// Give the view of `media` that the call asks for. `origin` tells what the
/// caller must know about where the file comes from.
fn view(
    source: &str,
    intent: &Intent<'_>,
    media: &Path,
    origin: impl FnOnce(&ProbeSummary) -> Vec<String>,
    deps: &ServerDeps,
    notify: &Notifier,
) -> Result<CallToolResult, Fault> {
    let Media {
        probe,
        content,
        transcript,
    } = probe_media(media, deps)?;
    let mut notices = origin(&probe);
    if let (Err(fault), Intent::Plan | Intent::Grid(_) | Intent::Raw(_)) = (&transcript, intent) {
        notices.push(fault.message.clone());
    }
    let lacks_transcript = probe.subtitles.is_empty() && matches!(transcript, Ok(None));
    let run = match intent {
        Intent::File { .. } => {
            return Err(Fault::bad_input(format!(
                "{source} is already a file; want: \"file\" saves the video of a URL"
            )));
        }
        Intent::Plan => {
            let mut plan = plan_response(source, &probe, &deps.config);
            plan.guidance.insert_str(0, &guidance_notes(&notices));
            if lacks_transcript {
                offer_transcription(source, &mut plan, deps);
            }
            return Ok(json_result(&VideoBody::Plan(plan)));
        }
        Intent::Audio(spec) | Intent::Transcript(spec) => {
            let (window, more) = resolve_window(spec.from, spec.until, probe.duration)?;
            notices.extend(more);
            if matches!(intent, Intent::Audio(_)) {
                return audio_flow(source, media, window, &notices, deps);
            }
            return transcribe_flow(
                source, media, &probe, &content, transcript, window, &notices, deps, notify,
            );
        }
        Intent::Grid(grid) => decide(grid, &probe, &deps.config)?,
        Intent::Raw(raw) => decide_raw(raw.clone(), &probe, &deps.config)?,
    };
    if deps.whisper.available(&deps.config) && lacks_transcript {
        notices.push(format!(
            "no subtitles found for this source — call again with {} to generate a whisper \
             transcript; it then rides along with every grid",
            serde_json::to_string(&transcript_call(source)).expect("VideoArgs serializes")
        ));
    }
    run_invocation(media, &content, transcript, &run, notices, deps)
}

/// The transcription hint of a plan whose source has no subtitles. The
/// remedy for a missing engine comes from `transcribe`, which knows which
/// tiers this build carries.
fn offer_transcription(source: &str, plan: &mut Plan, deps: &ServerDeps) {
    if deps.whisper.available(&deps.config) {
        plan.recommended_calls.push(RecommendedCall {
            call: transcript_call(source),
            note: "no subtitles found — generate a whisper transcript; it then rides \
                   along with every grid"
                .to_string(),
        });
    } else {
        plan.guidance.push_str(&format!(
            " No subtitles found and no transcription available — {}.",
            crate::transcribe::unavailable_hint()
        ));
    }
}

/// The call that transcribes `source`; both hint deliveries quote it.
fn transcript_call(source: &str) -> VideoArgs {
    VideoArgs {
        want: Some(Want::Transcript),
        ..VideoArgs::bare(source)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::source::SourceId;
    use crate::mcp::download::DOWNLOAD_ABANDON_LIMIT;
    use crate::mcp::testutil::*;
    use crate::mcp::tracker::DownloadKey;
    use rmcp::model::ContentBlock;
    use serde_json::json;
    use std::sync::Mutex;
    use std::sync::mpsc::{Receiver, Sender};
    use std::time::Duration;

    #[test]
    fn rejects_unknown_argument() {
        let env = env(probe(90.0, vec![]), false);
        let r = call(&env, serde_json::json!({"source": "/v.mp4", "zoom": 1}));
        assert_eq!(r.is_error, Some(true));
        let body = body_of(&r);
        assert!(
            body["error"]
                .as_str()
                .expect("error text")
                .contains("unknown argument \"zoom\""),
            "{body}"
        );
    }

    #[test]
    fn rejects_missing_source() {
        let env = env(probe(90.0, vec![]), false);
        let r = call(&env, serde_json::json!({}));
        assert!(text_of(&r).contains("source must be a non-empty string"));
    }

    #[test]
    fn missing_file_fails_cleanly() {
        let env = env(probe(90.0, vec![]), false);
        let r = call(&env, serde_json::json!({"source": "/no/such/file.mp4"}));
        let body = body_of(&r);
        assert!(
            body["error"]
                .as_str()
                .expect("error text")
                .contains("file not found"),
            "{body}"
        );
        // The failure class rides the wire: the model can tell "fix the
        // argument" from "this build lacks a capability" without parsing prose.
        assert_eq!(body["kind"], "bad_input", "{body}");
    }

    #[test]
    fn an_evicted_copy_is_downloaded_again_in_the_same_call() {
        let env = env(probe(90.0, vec![]), false);
        assert_grids(&call(&env, json!({"source": URL})));
        evict_downloads(&env);
        assert_grids(&call(&env, json!({"source": URL})));
        assert_eq!(*env.fetcher.downloads.lock().expect("downloads"), 2);
    }

    #[test]
    fn rtsp_source_is_diagnosed_as_unsupported_scheme() {
        let env = env(probe(90.0, vec![]), false);
        let r = call(&env, serde_json::json!({"source": "rtsp://cam/1"}));
        let body = body_of(&r);
        assert_eq!(body["kind"], "bad_input", "{body}");
        let error = body["error"].as_str().expect("error text");
        assert!(
            error.contains("rtsp") && error.contains("http"),
            "the diagnosis names the scheme and what is accepted: {error}"
        );
        assert!(
            !error.contains("file not found"),
            "a protocol URL must not be misdiagnosed as a missing file: {error}"
        );
    }

    #[test]
    fn short_video_runs_and_renders_grids() {
        let env = env(probe(90.0, vec![]), false);
        let file = media_file(&env, "v.mp4");
        let r = call(&env, serde_json::json!({"source": file}));
        assert_ne!(r.is_error, Some(true), "{}", text_of(&r));
        let text = text_of(&r);
        assert!(text.contains("[grid 1/1]"), "{text}");
        assert!(
            text.contains("key frames (bordered): 00:10 @hero"),
            "{text}"
        );
        let images = r
            .content
            .iter()
            .filter(|c| matches!(c, ContentBlock::Image(_)))
            .count();
        assert_eq!(images, 1, "one base64 grid becomes one image block");
    }

    #[test]
    fn bare_local_source_renders_instead_of_answering_with_a_menu() {
        let env = env(probe(3600.0, vec![]), true);
        let file = media_file(&env, "long.mp4");
        let r = call(&env, serde_json::json!({"source": file}));
        assert!(
            r.content
                .iter()
                .any(|c| matches!(c, ContentBlock::Image(_))),
            "a file already on disk is decoded, not planned around: {:?}",
            r.content
        );
    }

    #[test]
    fn subtitleless_render_hints_a_call_the_server_accepts() {
        let env = env(probe(3600.0, vec![]), true);
        let file = media_file(&env, "long.mp4");
        let text = text_of(&call(&env, serde_json::json!({"source": file})));
        let (_, quoted) = text
            .split_once("call again with ")
            .unwrap_or_else(|| panic!("the hint rides with the frames: {text}"));
        let hinted: serde_json::Value = serde_json::Deserializer::from_str(quoted)
            .into_iter()
            .next()
            .expect("the hint quotes a call")
            .expect("the quoted call is JSON");

        let followed = body_of(&call(&env, hinted));

        assert_eq!(followed["status"], "transcript", "{followed}");
    }

    #[test]
    fn subtitleless_plan_without_whisper_hints_install() {
        let env = env(probe(3600.0, vec![]), false);
        let file = media_file(&env, "long.mp4");
        let plan = text_of(&call(&env, json!({"source": file, "want": "plan"})));
        // The remedy is whatever this build can honour, quoted from the
        // one place that knows.
        assert!(
            plan.contains(crate::transcribe::unavailable_hint()),
            "{plan}"
        );
    }

    #[test]
    fn transcribe_arg_runs_whisper_and_rides_along() {
        let env = env(probe(3600.0, vec![]), true);
        let file = media_file(&env, "talk.mp4");
        let source = file.to_string_lossy().into_owned();

        let after = body_of(&call(
            &env,
            serde_json::json!({"source": source, "want": "transcript"}),
        ));
        assert_eq!(after["status"], "transcript", "{after}");
        assert_eq!(
            after["transcript"], "00:00 hi",
            "the reply carries the transcript text itself: {after}"
        );
        assert!(
            after["guidance"]
                .as_str()
                .expect("guidance")
                .contains("Transcript cached"),
            "{after}"
        );

        // The transcript now rides along with core runs.
        let r = call(
            &env,
            serde_json::json!({"source": source, "from": 0, "until": 90}),
        );
        assert_ne!(r.is_error, Some(true), "{}", text_of(&r));
        let calls = env.core.calls.lock().expect("calls");
        let last = calls.last().expect("core ran");
        assert!(
            last.iter().any(|a| a == "--subtitle"),
            "transcript must ride along: {last:?}"
        );
    }

    #[test]
    fn repeated_transcribe_reuses_cached_transcript() {
        let env = env(probe(3600.0, vec![]), true);
        let file = media_file(&env, "talk.mp4");
        let source = file.to_string_lossy().into_owned();

        let first = body_of(&call(
            &env,
            serde_json::json!({"source": source, "want": "transcript"}),
        ));
        assert_eq!(first["status"], "transcript", "{first}");
        let again = body_of(&call(
            &env,
            serde_json::json!({"source": source, "want": "transcript"}),
        ));
        assert_eq!(again["status"], "transcript", "{again}");
        assert_eq!(
            again["transcript"], first["transcript"],
            "the cache hit answers with the same text"
        );
        assert_eq!(
            *env.whisper.calls.lock().expect("calls"),
            1,
            "second transcribe must hit the transcript cache"
        );
    }

    #[test]
    fn reports_the_decoded_audio_endpoint_in_transcribe_guidance() {
        let env = env(probe(437.0, vec![]), true);
        *env.whisper
            .decoded_end_seconds
            .lock()
            .expect("decoded_end_seconds") = 49.0;
        let file = media_file(&env, "trunc.mp4");
        let body = body_of(&call(
            &env,
            serde_json::json!({"source": file, "want": "transcript"}),
        ));
        assert_eq!(body["status"], "transcript", "{body}");
        let guidance = body["guidance"].as_str().expect("guidance");
        assert!(
            guidance.starts_with("Note: decoded audio ends at 00:49"),
            "truncation leads the guidance: {guidance}"
        );
        assert!(guidance.contains("Transcript cached"), "{guidance}");
    }

    #[test]
    fn transcribe_without_whisper_reports_environment() {
        let env = env(probe(90.0, vec![]), false);
        let file = media_file(&env, "v.mp4");
        let r = call(
            &env,
            serde_json::json!({"source": file, "want": "transcript"}),
        );
        let body = body_of(&r);
        assert_eq!(body["kind"], "environment", "{body}");
        assert!(
            body["error"]
                .as_str()
                .expect("error")
                .contains(crate::transcribe::unavailable_hint()),
            "{body}"
        );
    }

    const URL: &str = "https://example.com/v.mp4";

    fn assert_grids(r: &CallToolResult) {
        assert!(text_of(r).contains("[grid 1/1]"), "{}", text_of(r));
    }

    fn assert_refused(r: &CallToolResult, part: &str) {
        let body = body_of(r);
        assert_eq!(body["kind"], "bad_input", "{body}");
        let error = body["error"].as_str().expect("error text");
        assert!(error.contains(part), "{part:?} in {error}");
    }

    /// Repeat `args` until it stops answering `pending`.
    fn settle(env: &TestEnv, args: &serde_json::Value) -> CallToolResult {
        for _ in 0..10 {
            let r = call(env, args.clone());
            if !text_of(&r).contains(r#""status": "pending""#) {
                return r;
            }
        }
        panic!("the download never settled");
    }

    #[test]
    fn a_first_url_call_answers_with_the_view_of_its_own_arguments() {
        let env = env(probe(3600.0, vec![]), true);
        let r = call(&env, json!({"source": URL, "from": 60, "until": 90}));
        assert_grids(&r);
        assert!(text_of(&r).contains("1920x1080"), "{}", text_of(&r));
        let calls = env.core.calls.lock().expect("calls").clone();
        let run = calls.last().expect("core ran");
        assert!(run.contains(&"60-90".to_string()), "{run:?}");

        let body = body_of(&call(&env, json!({"source": URL, "want": "transcript"})));
        assert_eq!(body["transcript"], "00:00 hi", "{body}");
        let guidance = body["guidance"].as_str().expect("guidance");
        assert!(guidance.contains("1920x1080"), "{guidance}");
        assert_eq!(*env.fetcher.downloads.lock().expect("downloads"), 1);
    }

    #[test]
    fn what_needs_no_video_is_refused_before_a_download() {
        let env = env(probe(90.0, vec![]), false);
        for args in [
            json!({"source": URL, "raw": "process --json"}),
            json!({"source": URL, "from": "half past"}),
            json!({"source": URL, "want": "file", "from": 5}),
            json!({"source": URL, "want": "transcript"}),
        ] {
            assert_eq!(call(&env, args.clone()).is_error, Some(true), "{args}");
        }
        assert_eq!(*env.fetcher.downloads.lock().expect("downloads"), 0);
    }

    #[test]
    fn a_plan_of_a_url_downloads_nothing() {
        let env = env(probe(90.0, vec![]), false);
        let body = body_of(&call(&env, json!({"source": URL, "want": "plan"})));
        assert_eq!(body["status"], "plan", "{body}");
        assert!(body.get("probe").is_none(), "{body}");
        let calls = body["recommended_calls"].as_array().expect("calls");
        assert_eq!(calls.len(), 3, "the view and two files: {body}");
        assert_eq!(*env.fetcher.downloads.lock().expect("downloads"), 0);
    }

    #[test]
    fn a_download_over_the_limit_starts_only_with_allow_large() {
        let mut env = env(probe(90.0, vec![]), false);
        config(&mut env).download.max_bytes = std::num::NonZeroU64::new(1000).expect("non-zero");
        for args in [
            json!({"source": URL}),
            json!({"source": URL, "want": "file"}),
        ] {
            assert_refused(&call(&env, args), "allow_large: true");
        }
        assert_eq!(*env.fetcher.downloads.lock().expect("downloads"), 0);
        assert_grids(&call(&env, json!({"source": URL, "allow_large": true})));
    }

    fn live_env() -> TestEnv {
        env_with_fetcher(probe(30.0, vec![]), true, live_fetcher())
    }

    /// The snapshot path that an answer names.
    fn snapshot_of(text: &str) -> String {
        let (_, note) = text.split_once("live snapshot ").expect("a note");
        note.split_once(": ")
            .expect("the times follow")
            .0
            .to_string()
    }

    #[test]
    fn a_live_call_that_cannot_be_kept_is_refused_and_leaves_nothing() {
        let mut env = live_env();
        for (args, part) in [
            (json!({"source": URL, "allow_large": true}), "allow_large"),
            (json!({"source": URL, "from": 0}), "needs an until"),
            (
                json!({"source": URL, "from": 1, "until": 60}),
                "from cannot be more than 0",
            ),
            (
                json!({"source": URL, "until": -10}),
                "negative until needs a from",
            ),
            (
                json!({"source": URL, "from": 0, "until": -10}),
                "must be after from",
            ),
            (
                json!({"source": URL, "from": -1000, "until": 900}),
                "at most 30:00",
            ),
            (json!({"source": URL, "from": "-5:00"}), "the last 40 s"),
        ] {
            assert_refused(&call(&env, args), part);
        }
        config(&mut env).download.max_bytes = std::num::NonZeroU64::new(1 << 20).expect("nonzero");
        let file = json!({"source": URL, "want": "file", "until": 60});
        assert_refused(&call(&env, file), "480p (7 MiB)");
        assert_eq!(*env.fetcher.downloads.lock().expect("downloads"), 0);
        assert!(!env.deps.config.paths.cache.exists(), "no cache entry");
    }

    #[test]
    fn each_call_on_a_live_url_captures_anew_and_the_path_does_not() {
        let env = live_env();
        let args = json!({"source": URL});
        let first = call(&env, args.clone());
        assert_grids(&first);
        let path = snapshot_of(&text_of(&first));
        let times = format!("{path}: 2026-12-26T11:59:30Z to 2026-12-26T12:00:00Z");
        assert!(text_of(&first).contains(&times));
        assert_ne!(path, snapshot_of(&text_of(&call(&env, args))));
        assert_eq!(*env.whisper.calls.lock().expect("calls"), 0);

        let again = call(&env, json!({"source": path, "from": 5, "until": -3}));
        assert_grids(&again);
        let text = text_of(&again);
        assert!(text.contains(&times) && !text.contains(URL), "{text}");
        let calls = env.core.calls.lock().expect("calls").clone();
        let run = calls.last().expect("core ran");
        assert!(run.contains(&"5-27".to_string()), "{run:?}");
        assert_eq!(*env.fetcher.downloads.lock().expect("downloads"), 2);
        assert_refused(
            &call(&env, json!({"source": path, "want": "file"})),
            "already a file",
        );
        evict_downloads(&env);
        assert_refused(&call(&env, json!({"source": path})), "evicted");
    }

    #[test]
    fn a_failed_view_still_names_the_snapshot_and_its_times() {
        let env = live_env();
        let body = body_of(&call(&env, json!({"source": URL, "want": "audio"})));
        assert_eq!(body["status"], "failed", "{body}");
        let error = body["error"].as_str().expect("error text");
        assert!(error.contains("no audio track"), "{error}");
        let path = snapshot_of(error);
        let times = format!("{path}: 2026-12-26T11:59:30Z to 2026-12-26T12:00:00Z");
        assert!(error.contains(&times), "{error}");
        assert_grids(&call(&env, json!({"source": path})));
    }

    #[test]
    fn a_live_transcript_knows_the_title_and_names_the_snapshot() {
        let env = live_env();
        let body = body_of(&call(&env, json!({"source": URL, "want": "transcript"})));
        assert_eq!(body["transcript"], "00:00 hi", "{body}");
        let path = snapshot_of(body["guidance"].as_str().expect("guidance"));
        assert_eq!(body["recommended_calls"][0]["call"]["source"], json!(path));
        let prompts = env.whisper.prompts.lock().expect("prompts");
        assert_eq!(*prompts, ["Harbour: cam/1."]);
    }

    #[test]
    fn a_plan_of_a_live_url_captures_nothing() {
        let env = live_env();
        let body = body_of(&call(&env, json!({"source": URL, "want": "plan"})));
        let guidance = body["guidance"].as_str().expect("guidance");
        assert!(guidance.contains("the last 40 s"), "{guidance}");
        let calls = &body["recommended_calls"];
        assert_eq!(calls[0]["call"], json!({"source": URL}));
        for (index, quality) in [(1, "1080p"), (2, "480p")] {
            assert_eq!(
                calls[index]["call"],
                json!({"source": URL, "want": "file", "quality": quality})
            );
        }
        assert_eq!(*env.fetcher.downloads.lock().expect("downloads"), 0);
    }

    #[test]
    fn a_window_saves_a_part_of_a_live_stream_and_none_of_a_recording() {
        let window = json!({"source": URL, "want": "file", "from": -20, "until": 10});
        let recording = env(probe(30.0, vec![]), false);
        let whole = body_of(&call(&recording, json!({"source": URL, "want": "file"})));
        assert_eq!(whole["status"], "saved");
        assert_refused(&call(&recording, window.clone()), "saves the whole video");

        let env = live_env();
        let body = body_of(&call(&env, window));
        assert_eq!(body["status"], "saved", "{body}");
        assert_eq!(body["started_at"], "2026-12-26T11:59:40Z");
        assert_eq!(body["ended_at"], "2026-12-26T12:00:10Z");
        let keep = &env.deps.config.paths.keep;
        assert_eq!(
            body["path"],
            json!(keep.join("Harbour cam1 20261226T115940Z.mp4"))
        );
    }

    #[test]
    fn a_pending_capture_is_had_by_the_call_that_it_names() {
        let (env, release) = gated_env_of(live_fetcher());
        let pending = |args| {
            let body = body_of(&call(&env, args));
            assert_eq!(body["status"], "pending", "{body}");
            let message = body["message"].as_str().expect("message");
            assert!(message.contains("URL starts another capture"), "{message}");
            let next = &body["call"];
            assert_ne!(next["source"], URL);
            if next["want"] == "file" {
                assert!(
                    message.contains("4 of 20 s") && message.contains("saved"),
                    "{message}"
                );
                assert_eq!(*next, json!({"source": next["source"], "want": "file"}));
            }
            next.clone()
        };
        let grids = pending(json!({
            "source": URL, "from": -40, "until": -20,
            "want": "grids", "look": "detailed", "strategy": "uniform"
        }));
        assert_eq!(
            grids,
            json!({
                "source": grids["source"], "want": "grids", "look": "detailed", "strategy": "uniform"
            })
        );
        let raw = pending(json!({"source": URL, "raw": "extract --range 10-20"}));
        assert_eq!(raw["raw"], "extract --range 10-20");
        assert_ne!(raw["source"], grids["source"]);
        // Same title and UTC second: the first name is already claimed.
        let file = json!({"source": URL, "want": "file", "quality": "480p", "from": -20});
        let first = pending(file.clone());
        let second = pending(file);
        assert_ne!(first["source"], second["source"]);

        for _ in 0..4 {
            release.send(()).expect("release");
        }
        for next in [grids, raw] {
            let done = settle(&env, &next);
            assert_grids(&done);
            assert_eq!(snapshot_of(&text_of(&done)), next["source"]);
        }
        for next in [first, second] {
            let body = body_of(&settle(&env, &next));
            assert_eq!(body["status"], "saved");
            assert_eq!(body["path"], next["source"]);
            assert_eq!(body_of(&call(&env, next)), body);
        }
        assert_eq!(*env.fetcher.downloads.lock().expect("downloads"), 4);
    }

    #[test]
    fn a_failed_capture_tells_its_reason_once_and_then_that_it_is_gone() {
        let (env, release) = gated_env_of(live_fetcher());
        let pending = body_of(&call(&env, json!({"source": URL})));
        let waiting = body_of(&call(&env, pending["call"].clone()));
        assert_eq!(waiting["status"], "pending");
        assert_eq!(waiting["call"], pending["call"]);
        drop(release);
        let failed = body_of(&settle(&env, &pending["call"]));
        assert_eq!(failed["kind"], "transient", "{failed}");
        assert_refused(&call(&env, pending["call"].clone()), "did not finish");
    }

    #[test]
    fn a_saved_file_is_reused_until_removed_or_replaced() {
        let env = env(probe(90.0, vec![]), false);
        let args = json!({"source": URL, "want": "file"});
        let saved = body_of(&call(&env, args.clone()));
        assert_eq!(saved["status"], "saved", "{saved}");
        let path = PathBuf::from(saved["path"].as_str().expect("path"));
        assert_eq!(path, env.deps.config.paths.keep.join("v.mp4"));

        assert_eq!(body_of(&call(&env, args.clone())), saved);
        assert_eq!(*env.fetcher.downloads.lock().expect("downloads"), 1);

        std::fs::remove_file(&path).expect("the user moved it");
        assert_eq!(body_of(&call(&env, args.clone())), saved);
        assert_eq!(*env.fetcher.downloads.lock().expect("downloads"), 2);

        let replacement = vec![0; env.fetcher.media.len()];
        std::fs::write(&path, &replacement).expect("another file of the same size");
        let fresh = body_of(&call(&env, args));
        assert_eq!(fresh["path"], json!(path.with_file_name("v (1).mp4")));
        assert_eq!(std::fs::read(path).expect("untouched"), replacement);
    }

    /// Wait until the job that a call left behind has recorded what it made.
    fn wait_for(done: impl Fn() -> bool) {
        for _ in 0..500 {
            if done() {
                return;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        panic!("the job never finished");
    }

    #[test]
    fn a_file_replaced_before_the_pending_call_is_repeated_is_not_handed_over() {
        let (env, release) = gated_env();
        let args = json!({"source": URL, "want": "file"});
        assert_eq!(body_of(&call(&env, args.clone()))["status"], "pending");
        release.send(()).expect("release download");
        wait_for(|| !env.deps.saved.lock().expect("saved").is_empty());
        let path = env.deps.config.paths.keep.join("v.mp4");
        std::fs::write(&path, b"another file").expect("the user replaced it");

        release.send(()).expect("release the second download");
        let first = body_of(&settle(&env, &args));
        assert_eq!(first["path"], json!(path.with_file_name("v (1).mp4")));
        assert_eq!(body_of(&call(&env, args)), first);
        assert_eq!(*env.fetcher.downloads.lock().expect("downloads"), 2);
        assert_eq!(std::fs::read(path).expect("untouched"), b"another file");
    }

    #[test]
    fn a_replaced_snapshot_is_refused_for_every_view_before_any_work() {
        for args in [
            json!({"source": URL}),
            json!({"source": URL, "want": "file"}),
        ] {
            let (env, release) = gated_env_of(live_fetcher());
            let next = body_of(&call(&env, args))["call"].clone();
            release.send(()).expect("release capture");
            wait_for(|| !env.deps.snapshots.lock().expect("snapshots").is_empty());
            let path = next["source"].as_str().expect("path");
            std::fs::write(path, b"another file").expect("somebody replaced it");

            // The first call still has the job of the capture to wait for.
            for _ in 0..2 {
                assert_refused(&settle(&env, &next), "another file has taken its place");
            }
            let refuse_all = |part: &str| {
                for want in crate::schema::Want::ALL {
                    let refused = call(&env, json!({"source": path, "want": want}));
                    assert_refused(&refused, part);
                }
                assert_refused(&call(&env, json!({"source": path, "raw": "process"})), part);
            };
            refuse_all("another file has taken its place");
            std::fs::remove_file(path).expect("and removed it");
            refuse_all("moved or deleted");
            assert_eq!(*env.whisper.calls.lock().expect("calls"), 0);
            assert!(env.core.calls.lock().expect("calls").is_empty());
            assert_eq!(*env.fetcher.downloads.lock().expect("downloads"), 1);
        }
    }

    /// Serve pages and media from localhost. Returns the address, and what was
    /// asked for.
    fn serve(files: Vec<(&'static str, String)>) -> (String, Arc<Mutex<Vec<String>>>) {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let base = format!("http://{}", listener.local_addr().expect("addr"));
        let (asked, root) = (Arc::new(Mutex::new(Vec::new())), base.clone());
        let log = Arc::clone(&asked);
        std::thread::spawn(move || {
            for mut socket in listener.incoming().flatten() {
                let mut request = [0; 4096];
                let n = socket.read(&mut request).unwrap_or(0);
                let request = String::from_utf8_lossy(&request[..n]);
                let path = request.split(' ').nth(1).unwrap_or_default();
                log.lock().expect("log").push(path.to_string());
                let body = files.iter().find(|(name, _)| *name == path);
                let (status, body) = match body {
                    Some((_, body)) => ("200 OK", body.replace("ROOT", &root)),
                    None => ("404 Not Found", String::new()),
                };
                let _ = write!(
                    socket,
                    "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
            }
        });
        (base, asked)
    }

    #[test]
    fn every_answer_about_a_page_with_several_videos_says_that_this_is_the_first() {
        let yt_dlp = std::process::Command::new("yt-dlp")
            .arg("--version")
            .output();
        if yt_dlp.is_err() {
            eprintln!("skipped: no yt-dlp on PATH");
            return;
        }
        let video = |name: &str| {
            format!(
                r#"<video src="{name}.mp4"><track kind="subtitles" srclang="en" src="{name}.vtt"></video>"#
            )
        };
        let page = |videos: String| format!("<html><title>Page</title>{videos}</html>");
        let media = String::from_utf8(crate::fetch::tests::VIDEO.to_vec()).expect("text");
        let cue = "WEBVTT\n\n00:00.000 --> 00:01.000\nfirst cue\n";
        let (base, asked) = serve(vec![
            ("/two", page(video("1") + &video("2"))),
            ("/one", page(video("1"))),
            (
                "/wrapped",
                r#"<?xml version="1.0"?><rss version="2.0"><channel><title>Feed</title><item>
                   <title>A</title><link>ROOT/one</link></item></channel></rss>"#
                    .to_string(),
            ),
            ("/1.mp4", media.clone()),
            ("/2.mp4", media),
            ("/1.vtt", cue.to_string()),
        ]);
        let mut env = env(probe(90.0, vec![]), true);
        config(&mut env).network.allow_private_hosts = true;
        let restart = |env: &mut TestEnv| {
            let mut deps = ServerDeps::production(env.deps.config.clone());
            deps.core = Box::new(Arc::clone(&env.core));
            deps.whisper = Box::new(Arc::clone(&env.whisper));
            env.deps = Arc::new(deps);
        };
        restart(&mut env);

        let said = "the page has 2 videos, and this is the first one (\"Page (1)\")";
        let two = format!("{base}/two");
        let tells = |env: &TestEnv, want: &str| {
            let text = text_of(&call(env, json!({"source": two, "want": want})));
            let text = text.replace("\\\"", "\"");
            assert!(text.contains(said), "{want}: {text}");
        };
        for want in ["plan", "grids", "transcript", "file", "file"] {
            tells(&env, want);
        }
        restart(&mut env);
        tells(&env, "grids");
        let dir = env.deps.config.paths.cache.join("downloads");
        let sidecar = std::fs::read_dir(&dir)
            .expect("downloads")
            .flatten()
            .find(|e| e.path().extension().is_some_and(|ext| ext == "srt"))
            .expect("the subtitles of the first video");
        let sidecar = std::fs::read_to_string(sidecar.path()).expect("srt");
        assert!(sidecar.contains("first cue"), "{sidecar}");
        let asked = std::mem::take(&mut *asked.lock().expect("log"));
        assert!(!asked.contains(&"/2.mp4".to_string()), "{asked:?}");
        // One analysis copy for both processes, and one file.
        let gets = asked.iter().filter(|path| *path == "/1.mp4").count();
        assert_eq!(gets, 2, "{asked:?}");

        let wrapped = json!({"source": format!("{base}/wrapped"), "want": "file"});
        let body = body_of(&call(&env, wrapped));
        assert_eq!(body["status"], "saved", "{body}");
        assert!(body.get("warning").is_none(), "{body}");
    }

    #[test]
    fn a_quality_and_a_keep_dir_make_a_file_of_their_own() {
        let env = env(probe(90.0, vec![]), false);
        let chat = env.dir.join("chat");
        let args = json!({"source": URL, "want": "file"});
        let lower = json!({"source": URL, "want": "file", "quality": "720p"});
        let paths = [
            call(&env, args.clone()),
            call(&env, lower),
            call_with_keep_dir(&env, args.clone(), json!(chat)),
        ]
        .map(|r| PathBuf::from(body_of(&r)["path"].as_str().expect("saved")));
        assert_eq!(*env.fetcher.downloads.lock().expect("downloads"), 3);
        let keep = &env.deps.config.paths.keep;
        assert_eq!(
            paths,
            [
                keep.join("v.mp4"),
                keep.join("v (1).mp4"),
                chat.join("v.mp4")
            ]
        );
        assert_refused(
            &call_with_keep_dir(&env, args, json!("chat")),
            "absolute path",
        );
    }

    #[test]
    fn a_local_file_cannot_be_saved() {
        let env = env(probe(90.0, vec![]), false);
        let file = media_file(&env, "v.mp4");
        assert_refused(
            &call(&env, json!({"source": file, "want": "file"})),
            "already a file",
        );
    }

    #[test]
    fn a_short_rip_costs_the_caller_no_call() {
        let fetcher = FakeFetcher {
            short_attempts: Mutex::new(2),
            ..FakeFetcher::default()
        };
        let env = env_with_fetcher(probe(90.0, vec![]), false, fetcher);
        assert_grids(&call(&env, json!({"source": URL})));
        assert_eq!(
            *env.fetcher.downloads.lock().expect("downloads"),
            3,
            "the re-extractions happen behind the one call"
        );
    }

    #[test]
    fn a_truncated_track_is_reported_again_when_the_download_is_reused() {
        let dir = crate::tempdir::TempDir::new("av-short-track");
        let path = dir.join("short.mp4");
        let status = std::process::Command::new("ffmpeg")
            .args(["-v", "error", "-f", "lavfi", "-i", "color=s=16x16:r=1:d=20"])
            .args(["-f", "lavfi", "-i", "anullsrc=d=1", "-c:v", "mpeg4"])
            .arg(&path)
            .status();
        if let Err(e) = &status
            && e.kind() == std::io::ErrorKind::NotFound
            && std::env::var_os("AV_REQUIRE_MEDIA_TESTS").is_none()
        {
            return;
        }
        assert!(status.expect("ffmpeg").success());
        let fetcher = FakeFetcher {
            media: std::fs::read(path).expect("short audio track"),
            ..FakeFetcher::default()
        };
        let env = env_with_fetcher(probe(20.0, vec![]), false, fetcher);
        for want in ["grids", "file"] {
            for _ in 0..2 {
                let text = text_of(&call(&env, json!({"source": URL, "want": want})));
                assert!(text.contains("audio track covers only"), "{text}");
            }
        }
        assert_eq!(*env.fetcher.downloads.lock().expect("downloads"), 2);
    }

    #[test]
    fn a_cached_note_reaches_every_view() {
        let env = env(probe(90.0, vec![]), false);
        let key = crate::fetch::rip_key(URL, &env.deps.config);
        let dir = env.deps.cache.ensure_downloads_dir().expect("cache");
        std::fs::write(dir.join(format!("{key}.mp4")), &env.fetcher.media).expect("media");
        let fault = "subtitles unavailable: invalid cue";
        std::fs::write(dir.join(crate::cache::note_name(&key)), fault).expect("note");

        for _ in 0..2 {
            let result = call(&env, json!({"source": URL}));
            assert_grids(&result);
            let text = text_of(&result);
            assert!(text.contains(fault), "{text}");
        }
        assert_eq!(*env.fetcher.downloads.lock().expect("downloads"), 0);
    }

    #[test]
    fn a_download_warning_reaches_every_kind_of_answer() {
        for args in [
            json!({"source": URL}),
            json!({"source": URL, "want": "transcript"}),
            json!({"source": URL, "want": "file"}),
        ] {
            let fetcher = FakeFetcher {
                warning: Some("subtitles could not be fetched".to_string()),
                ..FakeFetcher::default()
            };
            let env = env_with_fetcher(probe(90.0, vec![]), true, fetcher);
            let text = text_of(&call(&env, args));
            assert!(text.contains("subtitles could not be fetched"), "{text}");
        }
    }

    /// Downloads wait for the sender, and calls wait one second for them.
    fn gated_env() -> (TestEnv, Sender<()>) {
        gated_env_of(FakeFetcher::default())
    }

    fn gated_env_of(fetcher: FakeFetcher) -> (TestEnv, Sender<()>) {
        let (release, gate): (Sender<()>, Receiver<()>) = std::sync::mpsc::channel();
        let fetcher = FakeFetcher {
            gate: Some(Mutex::new(gate)),
            ..fetcher
        };
        let mut env = env_with_fetcher(probe(3600.0, vec![]), true, fetcher);
        config(&mut env).download.sync_wait_seconds =
            std::num::NonZeroU32::new(1).expect("non-zero");
        (env, release)
    }

    #[test]
    fn a_pending_call_repeated_gives_its_view() {
        let (env, release) = gated_env();
        let args = json!({"source": URL, "from": 60, "until": 90});
        let pending = body_of(&call(&env, args.clone()));
        assert_eq!(pending["status"], "pending", "{pending}");
        release.send(()).expect("release download");
        assert_grids(&settle(&env, &args));
        let calls = env.core.calls.lock().expect("calls");
        assert!(calls[0].contains(&"60-90".to_string()), "{calls:?}");
        assert_eq!(*env.fetcher.downloads.lock().expect("downloads"), 1);
    }

    #[test]
    fn two_callers_waiting_on_one_job_both_get_their_view() {
        let (env, release) = gated_env();
        let grids = json!({"source": URL});
        let transcript = json!({"source": URL, "want": "transcript"});
        let pending = body_of(&call(&env, grids.clone()));
        assert_eq!(pending["status"], "pending", "{pending}");
        std::thread::scope(|s| {
            let one = s.spawn(|| settle(&env, &grids));
            let other = s.spawn(|| settle(&env, &transcript));
            release.send(()).expect("release download");
            assert_grids(&one.join().expect("grids"));
            let body = body_of(&other.join().expect("transcript"));
            assert_eq!(body["transcript"], "00:00 hi", "{body}");
        });
        assert_eq!(*env.fetcher.downloads.lock().expect("downloads"), 1);
    }

    #[test]
    fn an_abandoned_download_is_cancelled_and_can_start_over() {
        let (env, release) = gated_env();
        let args = json!({"source": URL});
        let pending = body_of(&call(&env, args.clone()));
        assert_eq!(pending["status"], "pending", "{pending}");
        let cancel = env.fetcher.last_cancel.lock().expect("last_cancel").clone();
        let cancel = cancel.expect("download started");
        assert!(!cancel.is_cancelled(), "a live job is not cancelled");

        // Rewind the job's progress clock past the abandonment limit — the
        // downloader-side watchdogs have failed and the thread is wedged.
        let key = DownloadKey {
            source: SourceId::from_spelling(URL),
            dest: Dest::Cache,
        };
        let silent = DOWNLOAD_ABANDON_LIMIT + Duration::from_secs(60);
        env.deps.downloads.age(&key, silent);

        let r = call(&env, args.clone());
        assert!(text_of(&r).contains("abandoned"), "{}", text_of(&r));
        assert!(cancel.is_cancelled(), "the fetch must hear of it");

        let again = body_of(&call(&env, args));
        assert_eq!(again["status"], "pending", "a new job runs: {again}");
        assert_eq!(*env.fetcher.downloads.lock().expect("downloads"), 2);
        drop(release);
    }

    /// A counting notifier plus its call count, for pinning who may send
    /// progress notifications.
    fn counting_notifier() -> (Notifier, Arc<std::sync::atomic::AtomicU32>) {
        let count = Arc::new(std::sync::atomic::AtomicU32::new(0));
        let seen = Arc::clone(&count);
        let notifier: Notifier = Arc::new(move |_, _, _| {
            seen.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        });
        (notifier, count)
    }

    #[test]
    fn each_call_reports_progress_through_its_own_notifier_only() {
        let (env, release) = gated_env();
        let args = json!({"source": URL});
        // The fake reports 1024/4096 and blocks: one sample per call.
        let (first, first_count) = counting_notifier();
        let (second, second_count) = counting_notifier();
        for (notifier, count) in [(&first, &first_count), (&second, &second_count)] {
            let body = body_of(&call_with_notify(&env, args.clone(), notifier));
            assert_eq!(body["status"], "pending", "{body}");
            assert_eq!(count.load(std::sync::atomic::Ordering::SeqCst), 1);
        }
        release.send(()).expect("release download");
        assert_grids(&settle(&env, &args));
        assert_eq!(
            first_count.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "a completed request's progress token must never be used again"
        );
    }
}
