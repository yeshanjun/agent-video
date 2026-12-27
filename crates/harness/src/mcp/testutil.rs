// SPDX-License-Identifier: Apache-2.0
//! Shared test scaffolding for the `mcp` handler modules: hand-written
//! fakes for the injected capabilities (prober, core, fetcher, whisper), a
//! `TestEnv` that wires them into `ServerDeps` over a temp dir, and small
//! helpers to drive `handle_video_call` and read its wire result.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::mpsc::{Receiver, Sender};

use rmcp::model::{CallToolResult, ContentBlock};

use super::deps::{FileProber, ServerDeps, UrlFetcher, Whisper, null_notifier};
use super::handler::handle_video_call;
use super::tracker::Tracker;
use crate::config::{Config, default_config, test_dirs};
use crate::core_run::{CoreExit, CoreRun, CoreRunner};
use crate::fault::Fault;
use crate::fetch::{
    Attempt, CancelSignal, DownloadIo, DownloadPlan, Downloaded, Probed, ProgressFn, Recipe,
    Rendition, Shortfall, SourceInfo, direct::DirectRecipe, live, move_to_free_name,
};
use crate::relay::PolicyRelay;
use crate::schema::ProbeSummary;

// ── fakes ──

struct FakeProber(ProbeSummary);

impl FileProber for FakeProber {
    fn probe(&self, _file: &Path) -> Result<ProbeSummary, Fault> {
        Ok(self.0.clone())
    }
}

pub(crate) struct FakeCore {
    pub(crate) result: Mutex<CoreRun>,
    pub(crate) calls: Mutex<Vec<Vec<String>>>,
}

impl CoreRunner for FakeCore {
    fn run(&self, args: &[String]) -> std::io::Result<CoreRun> {
        self.calls.lock().expect("calls").push(args.to_vec());
        Ok(self.result.lock().expect("core result").clone())
    }
}

/// Shared handles let tests inspect fakes after `ServerDeps` boxes them.
impl<T: CoreRunner> CoreRunner for Arc<T> {
    fn run(&self, args: &[String]) -> std::io::Result<CoreRun> {
        (**self).run(args)
    }
}

impl<T: UrlFetcher> UrlFetcher for Arc<T> {
    fn probe_url(&self, url: &str, cfg: &Config, relay: &PolicyRelay) -> Result<Probed, Fault> {
        (**self).probe_url(url, cfg, relay)
    }

    fn open_live(&self, recipe: &live::LiveRecipe, cfg: &Config) -> Result<live::Edge, Fault> {
        (**self).open_live(recipe, cfg)
    }

    fn capture(
        &self,
        part: live::Part,
        staging: &Path,
        dest: &Path,
        cfg: &Config,
        cancel: &CancelSignal,
        progress: ProgressFn<'_>,
    ) -> Result<live::Captured, Fault> {
        (**self).capture(part, staging, dest, cfg, cancel, progress)
    }

    fn download(
        &self,
        plan: &DownloadPlan,
        io: DownloadIo<'_>,
        cfg: &Config,
        relay: &PolicyRelay,
        cancel: &CancelSignal,
        progress: ProgressFn<'_>,
    ) -> Result<Attempt, Fault> {
        (**self).download(plan, io, cfg, relay, cancel, progress)
    }
}

impl<T: Whisper> Whisper for Arc<T> {
    fn available(&self, cfg: &Config) -> bool {
        (**self).available(cfg)
    }

    fn transcribe(
        &self,
        cfg: &Config,
        file: &Path,
        out_srt: &Path,
        prompt: &str,
        on_step: &mut dyn FnMut(&str),
    ) -> Result<crate::transcribe::Transcribed, Fault> {
        (**self).transcribe(cfg, file, out_srt, prompt, on_step)
    }
}

pub(crate) struct FakeWhisper {
    available: bool,
    pub(crate) calls: Mutex<u32>,
    /// The effective conditioning text of every `transcribe` call, in
    /// order, so tests can pin what whisper was primed with.
    pub(crate) prompts: Mutex<Vec<String>>,
    /// Decoded-audio seconds the fake reports; `INFINITY` = "covers
    /// everything", so only truncation tests set a finite value.
    pub(crate) decoded_end_seconds: Mutex<f64>,
    /// When present, `transcribe` announces itself on the sender and then
    /// blocks on the receiver until released, so tests can hold one whisper
    /// run open while a concurrent request arrives.
    pub(crate) gate: Mutex<Option<(Sender<()>, Receiver<()>)>>,
}

impl Whisper for FakeWhisper {
    fn available(&self, _cfg: &Config) -> bool {
        self.available
    }

    fn transcribe(
        &self,
        _cfg: &Config,
        file: &Path,
        out_srt: &Path,
        prompt: &str,
        on_step: &mut dyn FnMut(&str),
    ) -> Result<crate::transcribe::Transcribed, Fault> {
        *self.calls.lock().expect("calls") += 1;
        self.prompts
            .lock()
            .expect("prompts")
            .push(prompt.to_string());
        if let Some((entered, release)) = &*self.gate.lock().expect("whisper gate") {
            let _ = entered.send(());
            let _ = release.recv();
        }
        if !file.exists() {
            return Err(Fault::internal("the media is gone"));
        }
        on_step("transcribing");
        std::fs::create_dir_all(out_srt.parent().expect("parent")).expect("transcripts dir");
        std::fs::write(out_srt, "1\n00:00:00,000 --> 00:00:01,000\nhi\n\n").expect("write srt");
        Ok(crate::transcribe::Transcribed {
            decoded_end_seconds: *self
                .decoded_end_seconds
                .lock()
                .expect("decoded_end_seconds"),
        })
    }
}

/// Downloads block on `gate` when present, making slow downloads
/// deterministic in tests. Records each job's cancel signal so tests can
/// observe that abandonment reaches the fetch, and counts finished
/// fetches so tests can sequence against a download thread they cannot
/// join.
pub(crate) struct FakeFetcher {
    pub(crate) probed: Probed,
    pub(crate) media: Vec<u8>,
    pub(crate) gate: Option<Mutex<Receiver<()>>>,
    pub(crate) warning: Option<String>,
    pub(crate) downloads: Mutex<u32>,
    /// Fetches that ran to completion (the file is on disk when this
    /// ticks); the surrounding settle may still be in flight.
    pub(crate) finished: Mutex<u32>,
    pub(crate) last_cancel: Mutex<Option<CancelSignal>>,
    /// Leading attempts that report a short rip, as a flaky CDN backend
    /// does; each fetch consumes one.
    pub(crate) short_attempts: Mutex<u32>,
}

impl Default for FakeFetcher {
    fn default() -> Self {
        FakeFetcher {
            probed: Probed::Recording(SourceInfo {
                headline: "A video".to_string(),
                title: None,
                note: None,
                analysis: rendition(480, 1024),
                files: vec![rendition(1080, 4096), rendition(720, 2048)],
            }),
            media: crate::fetch::tests::VIDEO.to_vec(),
            gate: None,
            warning: None,
            downloads: Mutex::new(0),
            finished: Mutex::new(0),
            last_cancel: Mutex::new(None),
            short_attempts: Mutex::new(0),
        }
    }
}

impl FakeFetcher {
    fn begin(&self, cancel: &CancelSignal, report: impl FnOnce()) -> Result<(), Fault> {
        *self.downloads.lock().expect("downloads") += 1;
        *self.last_cancel.lock().expect("last_cancel") = Some(cancel.clone());
        if let Some(gate) = &self.gate {
            report();
            gate.lock()
                .expect("gate")
                .recv()
                .map_err(|_| Fault::transient("gate closed"))?;
        }
        Ok(())
    }
}

impl UrlFetcher for FakeFetcher {
    fn probe_url(&self, _url: &str, _cfg: &Config, _relay: &PolicyRelay) -> Result<Probed, Fault> {
        Ok(self.probed.clone())
    }

    /// The stream keeps 40 s.
    fn open_live(&self, _recipe: &live::LiveRecipe, _cfg: &Config) -> Result<live::Edge, Fault> {
        Ok(live::tests::edge(20))
    }

    fn capture(
        &self,
        part: live::Part,
        staging: &Path,
        dest: &Path,
        _cfg: &Config,
        cancel: &CancelSignal,
        progress: ProgressFn<'_>,
    ) -> Result<live::Captured, Fault> {
        let duration = part.seconds();
        self.begin(cancel, || progress(4, Some(duration as u64)))?;
        let staged = staging.join(format!("{:?}.part", std::thread::current().id()));
        std::fs::write(&staged, &self.media).expect("write");
        let spans = vec![(0.0, duration)];
        Ok(live::Captured {
            path: move_to_free_name(&staged, dest)?,
            spliced: agent_video_core::media::splice::Spliced {
                lead: 0.0,
                duration,
                picture: spans.clone(),
                sound: Some(spans),
            },
            cut: None,
            ads: false,
        })
    }

    fn download(
        &self,
        _plan: &DownloadPlan,
        io: DownloadIo<'_>,
        _cfg: &Config,
        _relay: &PolicyRelay,
        cancel: &CancelSignal,
        progress: ProgressFn<'_>,
    ) -> Result<Attempt, Fault> {
        self.begin(cancel, || progress(1024, Some(4096)))?;
        let dest = match io {
            DownloadIo::Cache { dir, key } => dir.join(format!("{key}.mp4")),
            DownloadIo::File { dir, .. } => dir.join("v.mp4"),
        };
        let short = {
            let mut left = self.short_attempts.lock().expect("short_attempts");
            let short = *left > 0;
            *left = left.saturating_sub(1);
            short
        };
        if short {
            *self.finished.lock().expect("finished") += 1;
            return Ok(Attempt::Short {
                evidence: Shortfall::Transfer {
                    got: 8,
                    expected: 16,
                },
                landed: None,
            });
        }
        let staged = dest.with_extension(format!("{:?}.part", std::thread::current().id()));
        std::fs::write(&staged, &self.media).expect("write");
        let dest = match io {
            DownloadIo::Cache { .. } => std::fs::rename(&staged, &dest).map(|()| dest),
            DownloadIo::File { .. } => Ok(move_to_free_name(&staged, &dest)?),
        }
        .expect("publish");
        let size = self.media.len() as u64;
        progress(size, Some(size));
        *self.finished.lock().expect("finished") += 1;
        Ok(Attempt::Complete(Downloaded {
            path: dest,
            warning: self.warning.clone(),
        }))
    }
}

// ── scaffolding ──

pub(crate) fn probe(duration: f64, subtitles: Vec<String>) -> ProbeSummary {
    ProbeSummary {
        duration,
        width: 1920,
        height: 1080,
        size_bytes: Some(10 * 1024 * 1024),
        container: Some("mp4".to_string()),
        subtitles,
    }
}

/// Built by serializing the real wire types: the fake core's stdout is
/// in-contract by construction, not by hand-maintained JSON.
pub(crate) fn core_json() -> String {
    use agent_video_core::types::{
        Detail, GridImage, GridPosition, KeyFrameMeta, LayoutKind, Quality, Settings,
    };
    use agent_video_core::wire::{Grid, Metadata};
    serde_json::to_string(&Metadata::process(
        "v.mp4".to_string(),
        90.0,
        Settings {
            max_edge: 2048,
            quality: Quality::Low,
            detail: Detail::Standard,
        },
        vec![Grid {
            image: GridImage::Base64("QUJD".to_string()),
            time_range: agent_video_core::types::TimeRange::new(0.0, 90.0).expect("fixture range"),
            total_frames: 12,
            key_frames: vec![KeyFrameMeta {
                timestamp: "00:10".to_string(),
                score: 5,
                grid_position: GridPosition::Hero,
            }],
            layout: LayoutKind::Uniform,
            subtitles: Some("00:01 hi".to_string()),
        }],
    ))
    .expect("wire metadata serializes")
}

pub(crate) struct TestEnv {
    pub(crate) deps: Arc<ServerDeps>,
    pub(crate) core: Arc<FakeCore>,
    pub(crate) fetcher: Arc<FakeFetcher>,
    pub(crate) whisper: Arc<FakeWhisper>,
    // Last field: dropped after everything above so its files outlive
    // any path-holding dependency during teardown.
    pub(crate) dir: crate::tempdir::TempDir,
}

pub(crate) fn env(probe_summary: ProbeSummary, whisper_available: bool) -> TestEnv {
    env_with_fetcher(probe_summary, whisper_available, FakeFetcher::default())
}

pub(crate) fn env_with_fetcher(
    probe_summary: ProbeSummary,
    whisper_available: bool,
    fetcher: FakeFetcher,
) -> TestEnv {
    let dir = crate::tempdir::TempDir::new("av-server");
    let mut config = default_config(&test_dirs(&dir));
    config.paths.cache = dir.join("cache");
    config.paths.keep = dir.join("keep");
    let cache = crate::cache::Cache::new(&config.paths.cache, config.cache.max_bytes);
    let core = Arc::new(FakeCore {
        result: Mutex::new(CoreRun {
            exit: CoreExit::Success,
            stdout: core_json(),
            stdout_truncated: false,
            stderr: String::new(),
        }),
        calls: Mutex::new(Vec::new()),
    });
    let fetcher = Arc::new(fetcher);
    let whisper = Arc::new(FakeWhisper {
        available: whisper_available,
        calls: Mutex::new(0),
        prompts: Mutex::new(Vec::new()),
        decoded_end_seconds: Mutex::new(f64::INFINITY),
        gate: Mutex::new(None),
    });
    let deps = Arc::new(ServerDeps {
        cache,
        downloads: Tracker::default(),
        saved: Mutex::default(),
        snapshots: Mutex::default(),
        transcriptions: crate::gate::KeyedGate::default(),
        // Generous enough that only tests which shrink it observe the
        // bound; real waits in tests are released in milliseconds.
        transcribe_wait: std::time::Duration::from_secs(60),
        prober: Box::new(FakeProber(probe_summary)),
        fetcher: Box::new(Arc::clone(&fetcher)),
        whisper: Box::new(Arc::clone(&whisper)),
        core: Box::new(Arc::clone(&core)),
        relay: crate::mcp::deps::RelaySlot::new(),
        config,
    });
    TestEnv {
        deps,
        core,
        fetcher,
        whisper,
        dir,
    }
}

pub(crate) fn rendition(height: u32, bytes: u64) -> Rendition {
    Rendition {
        height: Some(height),
        bytes: Some(bytes),
        recipe: Recipe::Direct(DirectRecipe {
            ext: "mp4".to_string(),
            filename: "v.mp4".to_string(),
        }),
    }
}

/// A fetcher whose URL is a live stream of about 1 Mbit/s.
pub(crate) fn live_fetcher() -> FakeFetcher {
    let rendition = |height| Rendition {
        height: Some(height),
        bytes: None,
        recipe: live::LiveRecipe {
            rate: Some(125_000.0),
            sound: true,
            feeds: Vec::new(),
        },
    };
    FakeFetcher {
        probed: Probed::Live(live::LiveInfo {
            title: "Harbour: cam/1".to_string(),
            note: None,
            analysis: rendition(480),
            files: vec![rendition(1080), rendition(480)],
        }),
        ..FakeFetcher::default()
    }
}

/// The test's config, to change before any thread shares it.
pub(crate) fn config(env: &mut TestEnv) -> &mut Config {
    &mut Arc::get_mut(&mut env.deps)
        .expect("sole owner before threads spawn")
        .config
}

pub(crate) fn media_file(env: &TestEnv, name: &str) -> PathBuf {
    let p = env.dir.join(name);
    std::fs::write(&p, b"pretend this is a video").expect("write media");
    p
}

pub(crate) fn call(env: &TestEnv, args: serde_json::Value) -> CallToolResult {
    call_with_notify(env, args, &null_notifier())
}

/// A call whose host names the directory of its file.
pub(crate) fn call_with_keep_dir(
    env: &TestEnv,
    args: serde_json::Value,
    keep_dir: serde_json::Value,
) -> CallToolResult {
    let args = args.as_object().expect("args are an object");
    handle_video_call(args, Some(&keep_dir), &env.deps, &null_notifier())
}

/// Drive one call with a caller-owned notifier, for tests pinning who may
/// send progress notifications (and when).
pub(crate) fn call_with_notify(
    env: &TestEnv,
    args: serde_json::Value,
    notify: &super::deps::Notifier,
) -> CallToolResult {
    let args = args.as_object().expect("args are an object");
    handle_video_call(args, None, &env.deps, notify)
}

pub(crate) fn text_of(result: &CallToolResult) -> String {
    result
        .content
        .iter()
        .filter_map(|c| match c {
            ContentBlock::Text(t) => Some(t.text.clone()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

pub(crate) fn body_of(result: &CallToolResult) -> serde_json::Value {
    serde_json::from_str(&text_of(result)).expect("body is JSON")
}

pub(crate) fn evict_downloads(env: &TestEnv) {
    let downloads = env.deps.config.paths.cache.join("downloads");
    std::fs::remove_dir_all(downloads).expect("evict the copy");
}
