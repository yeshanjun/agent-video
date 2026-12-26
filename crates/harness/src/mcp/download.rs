// SPDX-License-Identifier: Apache-2.0
//! Download execution: find what is already there, else fetch it on a thread
//! of its own and wait out a sync grace window. The tracker is the one
//! channel between the download thread and the protocol; the waiter that
//! started a job is just its slot's first poller.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use super::deps::{Notifier, ServerDeps};
use super::tracker::{DownloadKey, Poll};
use crate::cache::source::SourceId;
use crate::fault::Fault;
use crate::fetch::{
    Attempt, CancelSignal, Dest, DownloadIo, DownloadPlan, Downloaded, ProgressFn, Shortfall,
    rip_key,
};
use crate::plan::{format_bytes, plan_download};

/// A job with no progress for this long is presumed wedged and abandoned on
/// the next poll — and abandonment has teeth: dropping the slot trips the
/// job's cancel signal, which the direct client observes between reads and
/// on every stall-guard tick. Longer than every downloader-side stall bound
/// (the yt-dlp watchdog, the direct client's idle limit — both pinned by
/// the assertions below), so it only fires when those failed to.
pub(super) const DOWNLOAD_ABANDON_LIMIT: Duration = Duration::from_secs(10 * 60);

/// Sampling tick of the sync grace window's poll loop.
const SYNC_POLL_TICK: Duration = Duration::from_millis(200);

/// How a job spends its retries. The ladder's length *is* the retry count:
/// there is no way to schedule an attempt without naming the wait before
/// it, so a tight loop against a bursty backend cannot be written here.
#[derive(Debug, Clone, Copy)]
struct Retries {
    /// Wait before each retry, in order.
    ladder: &'static [Duration],
    /// Wall clock since the job began past which no further attempt
    /// starts, whatever the ladder still offers.
    budget: Duration,
}

/// Production policy. The bursts this exists for outlast a tight loop —
/// observed as minutes of a CDN backend serving a truncated part — so the
/// waits are tens of seconds, not milliseconds. The budget keeps a job
/// that already burned its time on a stalled attempt (the yt-dlp watchdog
/// gives up after `NO_PROGRESS_LIMIT`) from starting a second one it
/// cannot finish.
const RETRIES: Retries = Retries {
    // In-crate tests drive the ladder's shape, never its clock: a test
    // that waited out a real burst would put every download test in this
    // crate on a two-minute leash.
    ladder: if cfg!(test) {
        &[Duration::ZERO, Duration::ZERO]
    } else {
        &[Duration::from_secs(30), Duration::from_secs(90)]
    },
    budget: Duration::from_secs(5 * 60),
};

/// Longest a backoff may leave the tracker without a word. Abandonment is
/// judged on silence, so a wait longer than this is split into ticks that
/// re-report the last byte count.
const HEARTBEAT_TICK: Duration = Duration::from_secs(60);

const _: () = assert!(HEARTBEAT_TICK.as_secs() < DOWNLOAD_ABANDON_LIMIT.as_secs());

// Each downloader's stall bound must sit inside the tracker's abandon
// limit, so a network-stalled download always dies (yt-dlp: the watchdog
// kills the child; direct: the stall guard unblocks the read) before its
// slot is given up.
const _: () =
    assert!(crate::fetch::ytdlp::NO_PROGRESS_LIMIT.as_secs() <= DOWNLOAD_ABANDON_LIMIT.as_secs());
const _: () =
    assert!(crate::fetch::direct::IDLE_LIMIT.as_secs() <= DOWNLOAD_ABANDON_LIMIT.as_secs());

/// Progress line for MCP notifications and pending bodies.
pub(super) fn progress_message(downloaded: u64, total: Option<u64>) -> String {
    let total_text = total
        .map(|t| format!(" / {}", format_bytes(t)))
        .unwrap_or_default();
    format!("downloading: {}{total_text}", format_bytes(downloaded))
}

/// Snapshot of a live download: how far, how fast, how long watched.
pub(super) struct Pace {
    pub downloaded: u64,
    pub total: Option<u64>,
    pub rate: Option<f64>,
    pub waited: Duration,
}

impl Pace {
    pub fn eta(&self) -> Option<Duration> {
        let left = self.total?.checked_sub(self.downloaded)?;
        let rate = self.rate?;
        Duration::try_from_secs_f64(left as f64 / rate).ok()
    }
}

/// What a call gets for its download.
pub(super) enum Obtained {
    Ready(Downloaded),
    Pending(Pace),
}

/// Get `source` to `dest`: join the job that is running, else take what an
/// earlier one left, else probe the URL and start one.
pub(super) fn obtain(
    source: &str,
    dest: Dest,
    allow_large: bool,
    deps: &Arc<ServerDeps>,
    notify: &Notifier,
) -> Result<Obtained, Fault> {
    let key = DownloadKey {
        source: SourceId::from_spelling(source),
        dest,
    };
    if let Some(found) = wait_out(source, &key, deps, notify)? {
        return Ok(found);
    }
    let info = deps
        .fetcher
        .probe_url(source, &deps.config, deps.relay()?)?;
    let plan = plan_download(source, &key.dest, allow_large, info, &deps.config)?;
    if let Some(reporter) = deps.downloads.admit(&key, DOWNLOAD_ABANDON_LIMIT) {
        let (key, deps) = (key.clone(), Arc::clone(deps));
        std::thread::spawn(move || {
            let cancel = reporter.cancel_signal();
            let mut progress = |bytes: u64, total: Option<u64>| reporter.progress(bytes, total);
            let result = perform_download(&plan, &key, &deps, &cancel, &mut progress);
            reporter.settle(result);
        });
    }
    wait_out(source, &key, deps, notify)?.ok_or_else(|| {
        Fault::transient("this download failed, and another call took the reason — call again")
    })
}

/// What an earlier job left at `key`, if it is still there.
fn landed(source: &str, key: &DownloadKey, deps: &ServerDeps) -> Option<PathBuf> {
    match key.dest {
        Dest::Cache => deps.cache.find_download(&rip_key(source, &deps.config)),
        Dest::File { .. } => {
            let saved = deps.saved.lock().expect("saved files poisoned");
            saved.get(key).filter(|path| path.is_file()).cloned()
        }
    }
}

/// Wait out the grace window on `key`, forwarding progress, then look for
/// what the job left: with two waiters, only one is handed the result.
/// `None` = nothing runs and nothing is there.
fn wait_out(
    source: &str,
    key: &DownloadKey,
    deps: &ServerDeps,
    notify: &Notifier,
) -> Result<Option<Obtained>, Fault> {
    let window = Duration::from_secs(u64::from(deps.config.download.sync_wait_seconds.get()));
    let started = Instant::now();
    let deadline = started + window;
    let mut last_sent: u64 = 0;
    let mut first: Option<(Instant, u64)> = None;
    loop {
        match deps.downloads.poll(key, DOWNLOAD_ABANDON_LIMIT) {
            Poll::Vacant => {
                return Ok(landed(source, key, deps).map(|path| {
                    Obtained::Ready(Downloaded {
                        path,
                        warning: None,
                    })
                }));
            }
            Poll::Settled(result) => return result.map(|done| Some(Obtained::Ready(done))),
            Poll::Abandoned => {
                return Err(Fault::transient(
                    "the background download stopped reporting progress and was abandoned — \
                     call again to start over",
                ));
            }
            Poll::Running { downloaded, total } => {
                // MCP progress must not go backwards; a coverage retry
                // rewinds the byte count, so only growth is reported.
                if downloaded > last_sent {
                    last_sent = downloaded;
                    notify(
                        downloaded as f64,
                        total.map(|t| t as f64),
                        progress_message(downloaded, total),
                    );
                }
                let (since, base) = *first.get_or_insert((Instant::now(), downloaded));
                let now = Instant::now();
                if now >= deadline {
                    return Ok(Some(Obtained::Pending(Pace {
                        downloaded,
                        total,
                        rate: rate_of(downloaded.saturating_sub(base), now - since),
                        waited: now - started,
                    })));
                }
            }
        }
        std::thread::sleep(SYNC_POLL_TICK);
    }
}

fn rate_of(bytes: u64, span: Duration) -> Option<f64> {
    (bytes > 0 && span >= Duration::from_secs(1)).then_some(bytes as f64 / span.as_secs_f64())
}

/// The blocking download flow of a job's thread: fetch, sweep, record.
fn perform_download(
    plan: &DownloadPlan,
    key: &DownloadKey,
    deps: &ServerDeps,
    cancel: &CancelSignal,
    progress: ProgressFn<'_>,
) -> Result<Downloaded, Fault> {
    // Another call's job may have come and gone while this one probed.
    if let Some(path) = landed(&plan.url, key, deps) {
        return Ok(Downloaded {
            path,
            warning: None,
        });
    }
    let relay = deps.relay()?;
    let rip = rip_key(&plan.url, &deps.config);
    let staging = deps
        .cache
        .ensure_downloads_dir()
        .map_err(|e| Fault::environment(format!("cannot create the downloads directory: {e}")))?;
    let io = match &key.dest {
        Dest::Cache => DownloadIo::Cache {
            dir: staging,
            key: &rip,
        },
        Dest::File { dir, .. } => {
            std::fs::create_dir_all(dir)
                .map_err(|e| Fault::environment(format!("cannot create {}: {e}", dir.display())))?;
            DownloadIo::File { staging, dir }
        }
    };
    let mut fetch = |progress: ProgressFn<'_>| {
        deps.fetcher
            .download(plan, io, &deps.config, relay, cancel, progress)
    };
    let mut beat = Beat::new(progress);
    let done = fetch_complete(&key.dest, cancel, &mut beat, &mut fetch, RETRIES)?;
    // The rip that just landed survives via the eviction grace window.
    let _ = deps.cache.evict(SystemTime::now());
    // Record the probe's title against the landed bytes: transcription
    // derives its whisper prompt (and thus the transcript's cache key) from
    // content identity alone, with no URL in hand. Best-effort, but the loss
    // must be observable: an untitled rip derives a different transcript id
    // than titled rips of the same content on other machines, splitting the
    // shared transcript cache.
    if let Some(title) = &plan.title
        && let Ok(fp) = crate::identity::fingerprint_file(&done.path)
        && fp.stable
        && let Err(e) = deps.cache.put_title(&fp.id, title)
    {
        tracing::warn!(
            error = %e,
            "title sidecar publication failed; transcripts of this content derive an \
             untitled prompt on this machine, splitting the shared transcript cache"
        );
    }
    if matches!(key.dest, Dest::File { .. }) {
        let mut saved = deps.saved.lock().expect("saved files poisoned");
        saved.insert(key.clone(), done.path.clone());
    }
    Ok(done)
}

/// The job's voice to the tracker, and its memory of what it last said.
/// Every byte count the downloaders report passes through here, so a
/// backoff can repeat the last one instead of inventing a number or
/// falling silent.
struct Beat<'a> {
    inner: ProgressFn<'a>,
    seen: (u64, Option<u64>),
}

impl<'a> Beat<'a> {
    fn new(inner: ProgressFn<'a>) -> Self {
        Beat {
            inner,
            seen: (0, None),
        }
    }

    fn report(&mut self, downloaded: u64, total: Option<u64>) {
        self.seen = (downloaded, total);
        (self.inner)(downloaded, total);
    }

    /// Wait `delay`, telling the tracker the job is alive. Abandonment is
    /// judged on silence ([`super::tracker::JobSlot`]'s `last_progress`),
    /// and a sleeping thread is indistinguishable from a wedged one, so
    /// the wait is split into [`HEARTBEAT_TICK`] pieces that re-report the
    /// last byte count — never backwards from the caller's view, since the
    /// sync waiter forwards growth only.
    ///
    /// Returns false once the job was given up.
    fn wait(&mut self, delay: Duration, cancel: &CancelSignal) -> bool {
        let deadline = Instant::now() + delay;
        loop {
            if cancel.is_cancelled() {
                return false;
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return true;
            }
            std::thread::sleep(left.min(HEARTBEAT_TICK));
            let (downloaded, total) = self.seen;
            (self.inner)(downloaded, total);
        }
    }
}

/// Why an attempt did not settle the job.
enum Setback {
    /// The source served short; a fresh extraction may land elsewhere.
    Short(Shortfall),
    /// The attempt failed outright, transiently.
    Failed(Fault),
}

/// Fetch until the rip is complete, the budget runs out, or the failure is
/// one no fresh extraction can heal.
///
/// The loop sits above both downloaders because only a new invocation
/// re-extracts, and only re-extraction changes the signed URL a flaky CDN
/// backend pinned the rip to.
///
/// A short rip that nonetheless landed is kept as the fallback: retries
/// adopt over the same cache names, so a failed retry still leaves the
/// first copy.
fn fetch_complete(
    dest: &Dest,
    cancel: &CancelSignal,
    beat: &mut Beat<'_>,
    fetch: &mut dyn for<'p> FnMut(ProgressFn<'p>) -> Result<Attempt, Fault>,
    retries: Retries,
) -> Result<Downloaded, Fault> {
    let started = Instant::now();
    let mut fallback: Option<Downloaded> = None;
    let mut attempts: u32 = 0;
    let mut waits = retries.ladder.iter();
    loop {
        attempts += 1;
        let setback = {
            let mut report = |downloaded, total| beat.report(downloaded, total);
            match fetch(&mut report) {
                Ok(Attempt::Complete(done)) => return Ok(done),
                Ok(Attempt::Short { evidence, landed }) => {
                    // A file for the user is reported as it is: another
                    // attempt would put a second one beside it.
                    if landed.is_some() && matches!(dest, Dest::File { .. }) {
                        return Ok(short_landing(landed, evidence, attempts)
                            .expect("a landed rip yields a landing"));
                    }
                    fallback = fallback.or(landed);
                    Setback::Short(evidence)
                }
                // Only a transient fault is worth a second attempt; a
                // missing binary or a rejected URL fails the same way
                // forever, and repeating it just burns the caller's clock.
                Err(fault) if !fault.kind.retriable() => return Err(fault),
                Err(fault) => Setback::Failed(fault),
            }
        };
        let Some(&delay) = waits.next() else {
            return verdict(setback, fallback, attempts, started.elapsed());
        };
        if started.elapsed() + delay >= retries.budget || !beat.wait(delay, cancel) {
            return verdict(setback, fallback, attempts, started.elapsed());
        }
    }
}

/// Settle a job whose attempts are spent: serve the incomplete rip if one
/// landed, otherwise report the last setback with the shape of the
/// failure — how many attempts, over how long — because a caller who
/// retries immediately, three times, loses to a burst that outlasts all
/// three.
fn verdict(
    last: Setback,
    fallback: Option<Downloaded>,
    attempts: u32,
    span: Duration,
) -> Result<Downloaded, Fault> {
    match last {
        Setback::Short(evidence) => {
            if let Some(landed) = short_landing(fallback, evidence.clone(), attempts) {
                return Ok(landed);
            }
            Err(Fault::transient(format!(
                "the source served an incomplete rip on every attempt ({}, {}): {}. \
                 {RETRY_HINT}, or pick a different format so the download resolves to a \
                 different stored object",
                attempt_count(attempts),
                span_label(span),
                evidence.describe()
            )))
        }
        Setback::Failed(fault) => match fallback {
            Some(landed) => Ok(Downloaded {
                warning: join_warning(
                    landed.warning,
                    format!(
                        "the rip is incomplete and a fresh attempt failed ({}: {}) — keeping \
                         this copy; grids and transcription stop where the tracks end",
                        fault.kind, fault.message
                    ),
                ),
                ..landed
            }),
            None if attempts > 1 => Err(Fault::new(
                fault.kind,
                format!(
                    "{} ({}, {}). {RETRY_HINT}",
                    fault.message,
                    attempt_count(attempts),
                    span_label(span)
                ),
            )),
            None => Err(fault),
        },
    }
}

/// What a caller can actually do about an exhausted ladder. Named once:
/// the wait is the whole advice, and it is the part every immediate retry
/// in the wild got wrong.
const RETRY_HINT: &str = "the attempts above were already spread over that window, so this \
     fault outlasts an immediate retry — wait a few minutes before calling again";

/// Serve an incomplete rip that landed anyway, with the evidence attached:
/// the file is real and usable up to where its tracks end, and saying so
/// beats failing a download the caller can still work with.
fn short_landing(
    landed: Option<Downloaded>,
    evidence: Shortfall,
    attempts: u32,
) -> Option<Downloaded> {
    let landed = landed?;
    let note = format!(
        "{} after {} — the source itself serves a truncated stream; grids and transcription \
         stop where the tracks end",
        evidence.describe(),
        attempt_count(attempts)
    );
    Some(Downloaded {
        warning: join_warning(landed.warning, note),
        ..landed
    })
}

fn attempt_count(attempts: u32) -> String {
    match attempts {
        1 => "1 attempt".to_string(),
        n => format!("{n} attempts"),
    }
}

fn span_label(span: Duration) -> String {
    let secs = span.as_secs();
    match secs {
        0..60 => format!("over {secs}s"),
        _ => format!("over {}m{:02}s", secs / 60, secs % 60),
    }
}

/// Append a degradation note to an optional existing warning.
fn join_warning(existing: Option<String>, note: String) -> Option<String> {
    Some(match existing {
        Some(w) => format!("{w}; {note}"),
        None => note,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn landed(name: &str) -> Downloaded {
        Downloaded {
            path: PathBuf::from(name),
            warning: None,
        }
    }

    fn short(landed: Option<Downloaded>) -> Result<Attempt, Fault> {
        Ok(Attempt::Short {
            evidence: Shortfall::Transfer {
                got: 75_497_472,
                expected: 103_894_225,
            },
            landed,
        })
    }

    /// Drive `fetch_complete` over a scripted sequence of attempts;
    /// returns its verdict and how many attempts it spent.
    fn run(dest: &Dest, script: Vec<Result<Attempt, Fault>>) -> (Result<Downloaded, Fault>, usize) {
        let mut script = script.into_iter();
        let mut spent = 0;
        let mut sink = |_, _| {};
        let mut beat = Beat::new(&mut sink);
        let mut fetch = |_: ProgressFn<'_>| {
            spent += 1;
            script.next().expect("the script covers every attempt")
        };
        let result = fetch_complete(dest, &CancelSignal::new(), &mut beat, &mut fetch, RETRIES);
        (result, spent)
    }

    fn file() -> Dest {
        Dest::File {
            quality: crate::schema::Quality::Best,
            dir: "/keep".into(),
        }
    }

    #[test]
    fn retries_a_short_rip_without_the_caller() {
        let (result, attempts) = run(
            &Dest::Cache,
            vec![
                short(None),
                short(None),
                Ok(Attempt::Complete(landed("v.mp4"))),
            ],
        );

        assert_eq!(
            attempts, 3,
            "the burst must be outlasted here, not by the model"
        );
        assert_eq!(
            result.expect("the third attempt landed").path,
            PathBuf::from("v.mp4")
        );
    }

    #[test]
    fn reports_an_exhausted_burst_with_its_shape() {
        let (result, attempts) = run(&Dest::Cache, vec![short(None), short(None), short(None)]);

        assert_eq!(attempts, 3, "the ladder bounds the attempts");
        let fault = result.expect_err("nothing landed");
        assert_eq!(fault.kind, crate::fault::FaultKind::Transient);
        assert!(fault.message.contains("3 attempts"), "{fault}");
        assert!(
            fault.message.contains("72 MiB of the 99 MiB"),
            "the evidence rides along: {fault}"
        );
        assert!(
            fault.message.contains("wait a few minutes"),
            "a burst outlasts an immediate retry, and the caller must hear it: {fault}"
        );
    }

    #[test]
    fn serves_a_short_rip_that_landed_when_retries_run_out() {
        let (result, _) = run(
            &Dest::Cache,
            vec![short(Some(landed("first.mp4"))), short(None), short(None)],
        );

        let served = result.expect("an incomplete file still beats no file");
        assert_eq!(
            served.path,
            PathBuf::from("first.mp4"),
            "retries adopt over the same names, so the first copy survives"
        );
        let warning = served.warning.expect("the shortfall must be disclosed");
        assert!(warning.contains("truncated"), "{warning}");
    }

    #[test]
    fn a_short_file_for_the_user_is_not_fetched_twice() {
        let (result, attempts) = run(&file(), vec![short(Some(landed("user.mp4")))]);

        assert_eq!(attempts, 1);
        let served = result.expect("the file landed");
        assert!(served.warning.expect("disclosed").contains("truncated"));
    }

    #[test]
    fn retries_a_file_that_landed_nothing() {
        let (result, attempts) = run(
            &file(),
            vec![short(None), Ok(Attempt::Complete(landed("user.mp4")))],
        );

        assert_eq!(
            attempts, 2,
            "nothing landed, so there is nothing to second-guess"
        );
        assert!(result.is_ok());
    }

    #[test]
    fn refuses_to_retry_a_fault_no_re_extraction_can_heal() {
        let (result, attempts) = run(
            &Dest::Cache,
            vec![Err(Fault::environment("yt-dlp is not installed"))],
        );

        assert_eq!(attempts, 1, "a missing binary fails the same way forever");
        assert_eq!(
            result.expect_err("fatal").kind,
            crate::fault::FaultKind::Environment
        );
    }

    #[test]
    fn stops_retrying_once_the_job_is_given_up() {
        let cancel = CancelSignal::new();
        let mut sink = |_, _| {};
        let mut beat = Beat::new(&mut sink);
        let mut spent = 0;
        let mut fetch = |_: ProgressFn<'_>| {
            spent += 1;
            cancel.cancel();
            short(None)
        };

        let result = fetch_complete(&Dest::Cache, &cancel, &mut beat, &mut fetch, RETRIES);

        assert_eq!(spent, 1, "a job that lost its slot must not keep working");
        assert!(result.is_err());
    }

    #[test]
    fn backoff_heartbeats_keep_the_slot_alive() {
        let mut reported: Vec<(u64, Option<u64>)> = Vec::new();
        {
            let mut sink = |downloaded, total| reported.push((downloaded, total));
            let mut beat = Beat::new(&mut sink);
            beat.report(1024, Some(4096));
            let alive = beat.wait(Duration::from_millis(1), &CancelSignal::new());
            assert!(alive);
        }

        assert_eq!(
            reported,
            vec![(1024, Some(4096)), (1024, Some(4096))],
            "a silent backoff is indistinguishable from a wedged thread, so the wait \
             re-reports the last count instead of inventing one"
        );
    }

    #[test]
    fn a_spent_ladder_reports_the_cause_that_ended_it() {
        let (result, _) = run(
            &Dest::Cache,
            vec![
                Err(Fault::transient("connection reset by peer")),
                Err(Fault::transient("connection reset by peer")),
                Err(Fault::transient("connection reset by peer")),
            ],
        );
        let fault = result.expect_err("nothing landed");
        assert!(
            fault.message.contains("connection reset by peer"),
            "{fault}"
        );
        assert!(fault.message.contains("3 attempts"), "{fault}");
    }
}
