// SPDX-License-Identifier: Apache-2.0
//! Core invocation and transcription execution: build the core child's
//! argument vector, run it (JSON captured, exit class recovered from the
//! published exit-code contract), and the `want: "transcript"` flow that
//! reuses or runs whisper (single-flight per transcript key), and answers
//! with the transcript itself. Every flow is handed the media's path.

use std::path::Path;

use rmcp::model::CallToolResult;

use super::deps::{Notifier, ServerDeps};
use super::probe_cache::{effective_prompt_for, transcript_id_for};
use super::wire::{Wire, json_result};
use crate::core_run::run_core;
use crate::fault::Fault;
use crate::identity::ContentId;
use crate::plan::{Run, Sink, plan_response};
use crate::schema::{ProbeSummary, VideoBody};
use crate::sound;
use crate::time::Window;
use crate::transcribe::{self, render_transcript};
use agent_video_core::types::format_ts;

// ── core invocation ──

pub(super) fn run_invocation(
    media: &Path,
    content: &ContentId,
    run: &Run,
    mut notices: Vec<String>,
    deps: &ServerDeps,
) -> Result<CallToolResult, Fault> {
    notices.extend(run.notices.iter().cloned());
    // Explicit pick, else the cached whisper transcript — looked up through
    // the transcription gate, so a grid landing while whisper still runs
    // waits for the transcript instead of silently rendering without it.
    // The wait is this waiter's own bound; a render that outlasts it
    // proceeds and says so in a notice rather than staying silent. The
    // hold is dropped before core runs: the gate guards the rendezvous,
    // not the render.
    //
    // This is the concurrency the server owns, which is why it lives here
    // and not in `core_run`: a one-shot caller has no rival to wait for.
    let mut transcript_in_flight = false;
    let subtitle = run.invocation.subtitle.clone().or_else(|| {
        let transcript_id = transcript_id_for(content, deps);
        let key = (content.clone(), transcript_id.clone());
        match deps.transcriptions.admit_within(key, deps.transcribe_wait) {
            Some(_hold) => deps.cache.find_transcript(content, &transcript_id),
            None => {
                transcript_in_flight = true;
                None
            }
        }
    });
    if transcript_in_flight {
        notices.push(
            "a transcription of this content is still in flight; this render carries no \
             subtitles — repeat the call once it lands to re-render with them"
                .to_string(),
        );
    }
    let meta = run_core(
        deps.core.as_ref(),
        media,
        &run.invocation,
        subtitle.as_deref(),
        &Sink::Json,
    )?;
    Ok(Wire::new(&deps.config).ready(meta, &notices))
}

// ── original sound ──

/// The `want: "audio"` flow: one text block that places the clip on the video
/// clock, then the clip.
pub(super) fn audio_flow(
    source: &str,
    media: &Path,
    window: Window,
    notices: &[String],
    deps: &ServerDeps,
) -> Result<CallToolResult, Fault> {
    let wire = Wire::new(&deps.config);
    let clip = sound::record(media, window, wire.clip_room(source, notices))?;
    Ok(wire.sound(source, &clip, notices))
}

// ── transcription execution ──

/// The `want: "transcript"` flow: reuse a cached transcript, else run
/// whisper; answer with the transcript text. The body has no notices, so its
/// guidance carries `notices`.
#[allow(clippy::too_many_arguments)]
pub(super) fn transcribe_flow(
    source: &str,
    media: &Path,
    probe: &ProbeSummary,
    content: &ContentId,
    window: Window,
    notices: &[String],
    deps: &ServerDeps,
    notify: &Notifier,
) -> Result<CallToolResult, Fault> {
    // The conditioning is content-determined (operator knobs × recorded
    // title), so the transcript identity — and with it the single-flight
    // key and the cache path — is the same for every caller of this
    // content.
    let prompt = effective_prompt_for(content, deps);
    let transcript_id = transcribe::transcript_id(&deps.config, &prompt);
    let mut decoded_end_seconds: Option<f64> = None;
    {
        // Single-flight per transcript (content × recipe): the cache check
        // and the whisper run share one keyed critical section, so a
        // concurrent transcribe for the same content blocks here and then
        // takes the cache hit instead of running the model — and paying
        // the GPU load or the API bill — a second time. Blocking is this
        // flow's own shape: the winner's caller waits out the whole
        // inference anyway. The wait is per-waiter bounded, though: the
        // winner's legitimate wall clock compounds per chunk (hours for a
        // long track), and every waiter pins a `spawn_blocking` thread, so
        // a rival that outwaits its own bound answers "in flight" instead
        // of inheriting the winner's whole account.
        let Some(_admitted) = deps.transcriptions.admit_within(
            (content.clone(), transcript_id.clone()),
            deps.transcribe_wait,
        ) else {
            return Err(Fault::transient(
                "a transcription of this content is already in flight; it lands in the shared \
                 cache when it finishes — repeat this call to adopt it (or to wait again)",
            ));
        };
        if deps
            .cache
            .find_transcript(content, &transcript_id)
            .is_none()
        {
            let out = deps.cache.transcript_path(content, &transcript_id);
            let mut step = 0.0f64;
            let outcome =
                deps.whisper
                    .transcribe(&deps.config, media, &out, &prompt, &mut |message| {
                        step += 1.0;
                        notify(step, None, message.to_string());
                    })?;
            decoded_end_seconds = Some(outcome.decoded_end_seconds);
        }
    }
    // The transcript is this call's product, not a side effect: read it
    // back and answer with the text itself. With age-sweep removals vetoed
    // by a concurrent touch ([`crate::cache::Cache::evict`]), the only
    // remaining way for it to be absent here is the narrow
    // recheck-to-unlink window of a rival process's sweep — a benign race
    // at the age boundary, not a bug: a retry regenerates it.
    let srt_path = deps
        .cache
        .find_transcript(content, &transcript_id)
        .ok_or_else(transcript_swept)?;
    let srt = std::fs::read_to_string(&srt_path).map_err(|e| match e.kind() {
        std::io::ErrorKind::NotFound => transcript_swept(),
        _ => Fault::internal(format!(
            "cannot read the cached transcript {}: {e}",
            srt_path.display()
        )),
    })?;
    let transcript = render_transcript(&srt, window);
    // Coverage is measured before VAD; sparse speech is not truncated audio.
    let truncation_note = decoded_end_seconds
        .filter(|&a| crate::probe::materially_truncated(a, probe.duration))
        .map(|a| {
            format!(
                "Note: decoded audio ends at {} in a {} video. ",
                format_ts(a as f32),
                format_ts(probe.duration as f32)
            )
        })
        .unwrap_or_default();
    let notes: String = notices.iter().map(|n| format!("Note: {n}. ")).collect();
    let next = plan_response(source, probe, &deps.config);
    Ok(json_result(&VideoBody::Transcript {
        transcript,
        guidance: format!(
            "{truncation_note}{notes}Transcript cached — it rides along with every grid \
             from now on. {}",
            next.guidance
        ),
        recommended_calls: next.recommended_calls,
    }))
}

/// A transcript removed by a concurrent cache sweep between its creation
/// (or adoption) and its readback: transient, not an agent-video bug.
fn transcript_swept() -> Fault {
    Fault::transient(
        "the transcript was evicted by a concurrent cache sweep just as it was being read \
         back — repeat this call to regenerate it",
    )
}

#[cfg(test)]
mod tests {
    use crate::fetch::Probed;
    use crate::mcp::testutil::{
        FakeFetcher, TestEnv, body_of, call, config, env, env_with_fetcher, evict_downloads,
        media_file, probe, text_of,
    };
    use rmcp::model::{CallToolResult, ContentBlock};

    /// White noise is the least compressible sound, so its clip is the largest
    /// one a window of this length can produce.
    fn noise(env: &TestEnv, seconds: usize) -> std::path::PathBuf {
        let mut state = 1u32;
        let samples: Vec<f32> = (0..seconds * 16_000)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                state as f32 / u32::MAX as f32 * 1.8 - 0.9
            })
            .collect();
        let path = env.dir.join("noise.wav");
        std::fs::write(&path, crate::transcribe::wav::encode(&samples, 16_000)).expect("write wav");
        path
    }

    fn audio_of(result: &CallToolResult) -> Vec<(&str, &str)> {
        let blocks = result.content.iter();
        blocks
            .filter_map(|c| match c {
                ContentBlock::Audio(a) => Some((a.mime_type.as_str(), a.data.as_str())),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn audio_answers_with_the_clip_and_its_place_on_the_video_clock() {
        let env = env(probe(6.0, vec![]), false);
        let file = noise(&env, 6);
        let r = call(
            &env,
            serde_json::json!({"source": file, "want": "audio", "from": 1.5, "until": 4}),
        );
        assert_ne!(r.is_error, Some(true), "{}", text_of(&r));
        let clips = audio_of(&r);
        assert_eq!(clips.len(), 1);
        assert_eq!(clips[0].0, "audio/aac");
        assert!(
            text_of(&r).contains("add 1.5 seconds"),
            "the text places the clip: {}",
            text_of(&r)
        );
    }

    /// The `from` a cut clip names for the rest of its window.
    fn resumes_at(result: &CallToolResult) -> Option<f64> {
        let text = text_of(result);
        let (_, tail) = text.split_once("Call again with from: ")?;
        let (seconds, _) = tail.split_once(' ').expect("prose follows the number");
        Some(seconds.parse().expect("seconds"))
    }

    fn set_ceiling(env: &mut TestEnv, bytes: u64) {
        config(env).budget.max_response_bytes = std::num::NonZeroU64::new(bytes).expect("nonzero");
    }

    #[test]
    fn audio_past_the_response_ceiling_continues_call_by_call() {
        const CEILING: usize = 100 * 1024;
        // The sound stops before the window does: no call may point past it.
        let mut env = env(probe(180.0, vec![]), false);
        set_ceiling(&mut env, CEILING as u64);
        let file = noise(&env, 50);
        let mut from = 0.0;
        let mut calls = 0;
        loop {
            let r = call(
                &env,
                serde_json::json!({"source": file, "want": "audio", "from": from}),
            );
            assert_eq!(audio_of(&r).len(), 1, "{}", text_of(&r));
            let bytes = serde_json::to_string(&r).expect("serializes").len();
            assert!(bytes <= CEILING, "{bytes} bytes");
            calls += 1;
            let Some(next) = resumes_at(&r) else { break };
            assert!(bytes > CEILING * 9 / 10, "a cut clip fills the ceiling");
            assert!(next > from && next < 50.0, "{from} -> {next}");
            from = next;
        }
        assert!(calls > 1, "50 s of noise is past the ceiling");
    }

    #[test]
    fn audio_moves_forward_under_the_smallest_ceiling() {
        let mut env = env(probe(2.0, vec![]), false);
        set_ceiling(&mut env, 1);
        let file = noise(&env, 2);
        let r = call(&env, serde_json::json!({"source": file, "want": "audio"}));
        assert_eq!(audio_of(&r).len(), 1, "{}", text_of(&r));
        assert!(resumes_at(&r) > Some(0.0), "{}", text_of(&r));
    }

    #[test]
    fn ignores_transcripts_from_other_recipes_without_redownloading_media() {
        let env = env(probe(90.0, vec![]), true);
        let url = "https://example.com/video.mp4";
        call(&env, serde_json::json!({"source": url}));
        let key = crate::fetch::rip_key(url, &env.deps.config);
        let media = env.deps.cache.find_download(&key).expect("downloaded");
        let fp = crate::identity::fingerprint_file(&media)
            .expect("fingerprint")
            .id;
        let stale = env.deps.cache.transcript_path(
            &fp,
            &crate::transcribe::TranscriptId::fixture("different-recipe"),
        );
        std::fs::create_dir_all(stale.parent().expect("parent")).expect("cache directory");
        std::fs::write(&stale, "1\n00:00:00,000 --> 00:00:01,000\nstale timing\n")
            .expect("different cached transcript");
        for _ in 0..2 {
            let body = body_of(&call(
                &env,
                serde_json::json!({"source": url, "want": "transcript"}),
            ));
            assert_eq!(body["transcript"], "00:00 hi");
        }
        assert_eq!(*env.whisper.calls.lock().expect("calls"), 1);
        assert_eq!(*env.fetcher.downloads.lock().expect("downloads"), 1);
    }

    fn transcribe(env: &TestEnv, url: &str) {
        let body = body_of(&call(
            env,
            serde_json::json!({"source": url, "want": "transcript"}),
        ));
        assert_eq!(body["status"], "transcript", "{body}");
    }

    fn titled_env() -> TestEnv {
        let mut fetcher = FakeFetcher::default();
        let Probed::Recording(info) = &mut fetcher.probed else {
            panic!("not live");
        };
        info.title = Some("Rust Ownership Explained".to_string());
        env_with_fetcher(probe(3600.0, vec![]), true, fetcher)
    }

    #[test]
    fn a_copy_evicted_underfoot_heals_in_the_same_call() {
        // The copy vanishes while whisper holds the flow open. Whisper then
        // fails for want of its file; the call downloads again and answers.
        use std::sync::mpsc;
        let env = titled_env();
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        *env.whisper.gate.lock().expect("whisper gate") = Some((entered_tx, release_rx));
        std::thread::scope(|s| {
            let transcriber = s.spawn(|| transcribe(&env, "https://example.com/v.mp4"));
            entered_rx.recv().expect("reached whisper");
            evict_downloads(&env);
            release_tx.send(()).expect("release the failing run");
            release_tx.send(()).expect("release the second run");
            transcriber.join().expect("the call answers");
        });
        assert_eq!(*env.fetcher.downloads.lock().expect("downloads"), 2);
    }

    #[test]
    fn derived_title_prompt_conditions_url_transcription() {
        let env = titled_env();
        transcribe(&env, "https://example.com/v.mp4");
        assert_eq!(
            *env.whisper.prompts.lock().expect("prompts"),
            ["Rust Ownership Explained."],
            "the recorded title, shaped as continuation text, primes whisper"
        );
    }

    #[test]
    fn operator_prompt_wins_over_the_derived_title() {
        let mut env = titled_env();
        config(&mut env).whisper.prompt = Some("Kubernetes, etcd, kubelet.".to_string());
        transcribe(&env, "https://example.com/v.mp4");
        assert_eq!(
            *env.whisper.prompts.lock().expect("prompts"),
            ["Kubernetes, etcd, kubelet."],
            "whisper.prompt overrides the derived default"
        );
    }

    #[test]
    fn local_media_transcribes_without_a_derived_prompt() {
        let env = env(probe(3600.0, vec![]), true);
        let file = media_file(&env, "talk.mp4");
        let after = body_of(&call(
            &env,
            serde_json::json!({"source": file.to_string_lossy(), "want": "transcript"}),
        ));
        assert_eq!(after["status"], "transcript", "{after}");
        assert_eq!(
            *env.whisper.prompts.lock().expect("prompts"),
            [""],
            "a filename is noise, not vocabulary — no conditioning for local files"
        );
    }

    #[test]
    fn concurrent_transcribes_run_whisper_once() {
        use std::sync::mpsc;
        let env = env(probe(3600.0, vec![]), true);
        let file = media_file(&env, "talk.mp4");
        let request = serde_json::json!({
            "source": file.to_string_lossy(),
            "want": "transcript",
        });
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        *env.whisper.gate.lock().expect("whisper gate") = Some((entered_tx, release_rx));

        let (winner, rival) = std::thread::scope(|s| {
            let winner = s.spawn(|| call(&env, request.clone()));
            entered_rx
                .recv()
                .expect("the first request reached whisper");
            let rival = s.spawn(|| call(&env, request.clone()));
            // Two releases on purpose: if single-flight were broken, the
            // second whisper run unblocks too and the test fails on the
            // call count instead of deadlocking.
            release_tx.send(()).expect("release the winner");
            let _ = release_tx.send(());
            (
                winner.join().expect("winner completes"),
                rival.join().expect("rival completes"),
            )
        });

        assert_eq!(
            *env.whisper.calls.lock().expect("calls"),
            1,
            "one content key, one whisper run — the rival adopts the cached transcript"
        );
        for (name, result) in [("winner", &winner), ("rival", &rival)] {
            let body = body_of(result);
            assert_eq!(body["status"], "transcript", "{name}: {body}");
            assert_eq!(
                body["transcript"], "00:00 hi",
                "{name}: both callers answer with the cached transcript text"
            );
        }
    }

    #[test]
    fn rival_outwaiting_the_bound_reports_in_flight() {
        use std::sync::mpsc;
        let mut env = env(probe(3600.0, vec![]), true);
        std::sync::Arc::get_mut(&mut env.deps)
            .expect("sole owner before threads spawn")
            .transcribe_wait = std::time::Duration::from_millis(50);
        let file = media_file(&env, "talk.mp4");
        let request = serde_json::json!({
            "source": file.to_string_lossy(),
            "want": "transcript",
        });
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        *env.whisper.gate.lock().expect("whisper gate") = Some((entered_tx, release_rx));

        std::thread::scope(|s| {
            let winner = s.spawn(|| call(&env, request.clone()));
            entered_rx
                .recv()
                .expect("the first request reached whisper");
            // The winner is wedged inside whisper; the rival must give up
            // at its own bound instead of riding out the winner's wall
            // clock on a pinned thread.
            let rival = body_of(&call(&env, request.clone()));
            assert_eq!(rival["kind"], "transient", "{rival}");
            assert!(
                rival["error"]
                    .as_str()
                    .expect("error text")
                    .contains("in flight"),
                "{rival}"
            );
            release_tx.send(()).expect("release the winner");
            let winner = body_of(&winner.join().expect("winner completes"));
            assert_eq!(winner["status"], "transcript", "the winner is unaffected");
        });
        assert_eq!(
            *env.whisper.calls.lock().expect("calls"),
            1,
            "the refused rival never started a second whisper run"
        );
    }

    #[test]
    fn grid_render_waits_for_an_in_flight_transcription() {
        use std::sync::mpsc;
        let env = env(probe(90.0, vec![]), true);
        let file = media_file(&env, "v.mp4");
        let source = file.to_string_lossy().into_owned();
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        *env.whisper.gate.lock().expect("whisper gate") = Some((entered_tx, release_rx));

        std::thread::scope(|s| {
            let transcriber = s.spawn(|| {
                call(
                    &env,
                    serde_json::json!({"source": source.clone(), "want": "transcript"}),
                )
            });
            entered_rx
                .recv()
                .expect("the transcription reached whisper");
            // The grid call lands mid-transcription: it must rendezvous on
            // the transcript gate and attach the fresh transcript, never
            // render silently without it.
            let grid = s.spawn(|| call(&env, serde_json::json!({"source": source.clone()})));
            release_tx.send(()).expect("release whisper");
            let grid = grid.join().expect("grid completes");
            assert_ne!(grid.is_error, Some(true), "{}", text_of(&grid));
            transcriber.join().expect("transcribe completes");
        });

        let calls = env.core.calls.lock().expect("calls");
        let last = calls.last().expect("core ran");
        assert!(
            last.iter().any(|a| a == "--subtitle"),
            "the mid-flight transcript must ride along: {last:?}"
        );
    }

    #[test]
    fn grid_render_notes_a_transcription_it_outwaited() {
        use std::sync::mpsc;
        let mut env = env(probe(90.0, vec![]), true);
        std::sync::Arc::get_mut(&mut env.deps)
            .expect("sole owner before threads spawn")
            .transcribe_wait = std::time::Duration::from_millis(50);
        let file = media_file(&env, "v.mp4");
        let source = file.to_string_lossy().into_owned();
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        *env.whisper.gate.lock().expect("whisper gate") = Some((entered_tx, release_rx));

        std::thread::scope(|s| {
            let transcriber = s.spawn(|| {
                call(
                    &env,
                    serde_json::json!({"source": source.clone(), "want": "transcript"}),
                )
            });
            entered_rx
                .recv()
                .expect("the transcription reached whisper");
            // The waiter outlasts its own bound: the render proceeds, but
            // the silent-degradation state is gone — the response says the
            // transcript is still in flight.
            let grid = call(&env, serde_json::json!({"source": source.clone()}));
            assert_ne!(grid.is_error, Some(true), "{}", text_of(&grid));
            assert!(
                text_of(&grid).contains("still in flight"),
                "the render must disclose the missing transcript: {}",
                text_of(&grid)
            );
            release_tx.send(()).expect("release whisper");
            transcriber.join().expect("transcribe completes");
        });

        let calls = env.core.calls.lock().expect("calls");
        let grid_run = calls
            .iter()
            .find(|args| args.iter().any(|a| a == "process"))
            .expect("core ran the grid");
        assert!(
            !grid_run.iter().any(|a| a == "--subtitle"),
            "an outwaited transcript cannot half-attach: {grid_run:?}"
        );
    }

    #[test]
    fn a_too_long_process_run_names_the_window_without_cli_flags() {
        use crate::core_run::CoreExit;
        use agent_video_core::error::ErrorCode;
        let env = env(probe(7200.0, vec![]), false);
        let file = media_file(&env, "v.mp4");
        {
            let mut result = env.core.result.lock().expect("core result");
            let code = i32::from(ErrorCode::InputTooLong.exit_code());
            result.exit = CoreExit::Failure(code.try_into().expect("nonzero exit code"));
            result.stderr = "use --force or --max-duration".into();
        }
        let body = body_of(&call(&env, serde_json::json!({"source": file})));
        assert_eq!(body["kind"], "bad_input", "{body}");
        let error = body["error"].as_str().expect("error text");
        assert!(error.contains("1:00:00"), "{error}");
        assert!(!error.contains("--"), "{error}");
    }

    #[test]
    fn truncated_core_stdout_rejects_as_bad_input() {
        let env = env(probe(90.0, vec![]), false);
        let file = media_file(&env, "v.mp4");
        env.core.result.lock().expect("result").stdout_truncated = true;
        let r = call(&env, serde_json::json!({"source": file}));
        let body = body_of(&r);
        // Clipped output is the caller's request being too big, not a wire
        // bug: the model must be told to narrow, not to report an agent bug.
        assert_eq!(body["kind"], "bad_input", "{body}");
        assert!(
            body["error"]
                .as_str()
                .expect("error text")
                .contains("narrow"),
            "{body}"
        );
    }
}
