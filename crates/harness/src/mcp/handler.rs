// SPDX-License-Identifier: Apache-2.0
//! The `video` call flow, from coerced arguments to a wire result.
//!
//! Resolves the media one call is about — a local path, or what a URL's
//! download left — and gives the view the call asks for. Everything here is synchronous; the rmcp server hosts it via
//! `spawn_blocking`.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use rmcp::model::CallToolResult;

use super::deps::{Notifier, ServerDeps};
use super::download::{Obtained, obtain};
use super::invoke::{audio_flow, run_invocation, transcribe_flow};
use super::probe_cache::probe_media;
use super::wire::{coerce_args, failed, foreign_scheme, is_url, json_result, pending_result};
use crate::fault::Fault;
use crate::fetch::Dest;
use crate::plan::{decide, decide_raw, plan_response, size_label, url_plan};
use crate::probe::coverage_shortfall;
use crate::schema::{
    Intent, Plan, ProbeSummary, Quality, RecommendedCall, VideoArgs, VideoBody, Want,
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
        let media = Path::new(&args.source);
        return view(&args.source, &intent, media, |_| Vec::new(), deps, notify);
    }
    match intent {
        Intent::Plan => {
            let info = deps
                .fetcher
                .probe_url(&args.source, &deps.config, deps.relay()?)?;
            let plan = url_plan(&args.source, &info, &deps.config);
            Ok(json_result(&VideoBody::Plan(plan)))
        }
        Intent::File(quality) => save_file(&args, quality, keep_dir, deps, notify),
        _ => view_url(&args, &intent, deps, notify),
    }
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
    let dest = Dest::File { quality, dir };
    let file = match obtain(&args.source, dest, args.allow_large, deps, notify)? {
        Obtained::Ready(file) => file,
        Obtained::Pending(pace) => return Ok(pending_result(&pace)),
    };
    let (probe, _) = probe_media(&file.path, deps)?;
    let warnings: Vec<String> = truncation(&file.path)
        .into_iter()
        .chain(file.warning)
        .collect();
    let warning = (!warnings.is_empty()).then(|| warnings.join("; "));
    Ok(json_result(&VideoBody::Saved {
        path: file.path.to_string_lossy().into_owned(),
        guidance: format!(
            "The video is saved ({}). The file belongs to the user: hand over the path.",
            size_label(probe.size_bytes)
        ),
        probe,
        warning,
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
    let (probe, content) = probe_media(media, deps)?;
    let mut notices = origin(&probe);
    let run = match intent {
        Intent::File(_) => {
            return Err(Fault::bad_input(format!(
                "{source} is already a file; want: \"file\" saves the video of a URL"
            )));
        }
        Intent::Plan => {
            let mut plan = plan_response(source, &probe, &deps.config);
            if probe.subtitles.is_empty() {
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
                source, media, &probe, &content, window, &notices, deps, notify,
            );
        }
        Intent::Grid(grid) => decide(grid, &probe, &deps.config)?,
        Intent::Raw(raw) => decide_raw(raw.clone(), &probe, &deps.config)?,
    };
    if probe.subtitles.is_empty() && deps.whisper.available(&deps.config) {
        notices.push(format!(
            "no subtitles found for this source — call again with {} to generate a whisper \
             transcript; it then rides along with every grid",
            serde_json::to_string(&transcript_call(source)).expect("VideoArgs serializes")
        ));
    }
    run_invocation(media, &content, &run, notices, deps)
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

    #[test]
    fn a_live_stream_is_refused_and_leaves_nothing() {
        let fetcher = FakeFetcher {
            info: None,
            ..FakeFetcher::default()
        };
        let env = env_with_fetcher(probe(90.0, vec![]), false, fetcher);
        for want in ["grids", "file"] {
            let r = call(
                &env,
                json!({"source": URL, "want": want, "allow_large": true}),
            );
            assert_refused(&r, "live stream");
        }
        assert_eq!(*env.fetcher.downloads.lock().expect("downloads"), 0);
        assert!(!env.deps.config.paths.cache.exists(), "no cache entry");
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
    fn a_cached_subtitle_fault_reaches_every_view() {
        let env = env(probe(90.0, vec![]), false);
        let key = crate::fetch::rip_key(URL, &env.deps.config);
        let dir = env.deps.cache.ensure_downloads_dir().expect("cache");
        std::fs::write(dir.join(format!("{key}.mp4")), &env.fetcher.media).expect("media");
        let fault = "subtitles unavailable: invalid cue";
        std::fs::write(dir.join(crate::cache::subtitle_note_name(&key)), fault).expect("note");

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
        let (release, gate): (Sender<()>, Receiver<()>) = std::sync::mpsc::channel();
        let fetcher = FakeFetcher {
            gate: Some(Mutex::new(gate)),
            ..FakeFetcher::default()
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
