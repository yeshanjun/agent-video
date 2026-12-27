// SPDX-License-Identifier: Apache-2.0
//! Own a yt-dlp child until it exits or a deadline or cancellation kills it.

use std::process::{Child, ExitStatus};
use std::sync::mpsc;
use std::time::{Duration, Instant};

/// No output on either pipe for this long means the download hung; the
/// watchdog kills it. Progress lines arrive at least once a second while
/// bytes flow, so this is generous even across silent phase transitions.
pub(super) const STALL_LIMIT: Duration = Duration::from_secs(300);

/// No *byte progress* for this long means the download is wedged even if
/// it keeps logging (a fragment-retry loop chatters forever without moving
/// bytes). Long enough to cover the chatter-only pre-download phase
/// (extractor negotiation) and post-download remuxing, and strictly inside
/// the tracker's abandon limit — see the compile-time assertion in
/// `mcp::download` — so an abandoned slot can never leave a live child
/// behind.
pub(crate) const NO_PROGRESS_LIMIT: Duration = Duration::from_secs(480);

/// One liveness signal from the pipe readers. The two variants feed two
/// clocks: `Chatter` proves the child is talking, `Bytes` proves it is
/// working. Only the stdout progress parse — the same parse that feeds
/// the tracker — may claim `Bytes`, so the watchdog and the tracker's
/// abandon clock share one definition of progress and cannot disagree.
#[derive(Debug, Clone, Copy)]
pub(super) enum Pulse {
    /// A parsed progress line: bytes moved. Resets both clocks.
    Bytes,
    /// Any other output line. Resets only the silence clock.
    Chatter,
    /// Kill the child now: the size limit is passed, or the downloader is
    /// unwinding ([`WatchdogGuard`]).
    Abort,
}

/// Absolute wall-clock ceiling on a yt-dlp child's lifetime, progress or
/// not: a server drip-feeding one progress tick every few minutes resets
/// both stall clocks forever, so the stall machinery alone never ends it.
/// Matches the direct path's `BODY_CEILING`.
pub(super) const LIFETIME_CEILING: Duration = Duration::from_secs(4 * 60 * 60);

/// The watchdog's deadlines, injectable so tests run in milliseconds.
#[derive(Debug, Clone, Copy)]
struct StallLimits {
    /// Kill after this long with no output at all.
    silence: Duration,
    /// Kill after this long with no byte progress, chatter or not.
    no_progress: Duration,
    /// Kill after this long since spawn, whatever the progress.
    lifetime: Duration,
}

const STALL_LIMITS: StallLimits = StallLimits {
    silence: STALL_LIMIT,
    no_progress: NO_PROGRESS_LIMIT,
    lifetime: LIFETIME_CEILING,
};

/// How long a child may linger after closing its output before being killed.
const REAP_GRACE: Duration = Duration::from_secs(30);

/// Grace between SIGINT and SIGKILL when aborting a stalled child: enough
/// for yt-dlp's KeyboardInterrupt path to save rotated cookies into the
/// staged jar, far below every caller-facing wait bound.
const INT_GRACE: Duration = Duration::from_secs(10);

/// Terminal state of the yt-dlp child, decided by the watchdog thread that
/// owns it.
#[derive(Debug)]
pub(super) enum ChildOutcome {
    /// Exited on its own after closing both pipes.
    Exited(ExitStatus),
    /// Silent past [`StallLimits::silence`]; killed mid-download.
    Stalled,
    /// Kept chattering but moved no bytes for [`StallLimits::no_progress`];
    /// killed mid-download.
    NoProgress,
    /// Alive past [`StallLimits::lifetime`], progress or not; killed.
    Expired,
    /// Closed both pipes but did not exit within [`REAP_GRACE`]; killed.
    Unreaped,
    /// Killed on [`Pulse::Abort`].
    Aborted,
}

/// Own the child until it terminates. Liveness is typed: a [`Pulse::Bytes`]
/// resets both clocks, a [`Pulse::Chatter`] only the silence clock, so a
/// child that logs forever without moving bytes still dies. All senders
/// dropping (both pipes at EOF) means the work is done and the child only
/// needs reaping. Sole owner of the child, so the kill paths cannot race a
/// wait.
fn watch_child(
    mut child: Child,
    pulses: mpsc::Receiver<Pulse>,
    limits: StallLimits,
) -> ChildOutcome {
    let start = Instant::now();
    let mut last_any = start;
    let mut last_bytes = start;
    loop {
        let deadline = (last_any + limits.silence)
            .min(last_bytes + limits.no_progress)
            .min(start + limits.lifetime);
        let wait = deadline.saturating_duration_since(Instant::now());
        match pulses.recv_timeout(wait) {
            Ok(Pulse::Bytes) => {
                let now = Instant::now();
                last_any = now;
                last_bytes = now;
            }
            Ok(Pulse::Chatter) => last_any = Instant::now(),
            Ok(Pulse::Abort) => {
                // Gently, as on a stall: the INT path saves rotated cookies.
                crate::proc::kill_tree_graceful(&mut child, INT_GRACE);
                return ChildOutcome::Aborted;
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                return match crate::proc::wait_with_deadline(&mut child, REAP_GRACE) {
                    Some(status) => ChildOutcome::Exited(status),
                    None => ChildOutcome::Unreaped,
                };
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                // Gently first: a SIGKILLed yt-dlp never saves rotated
                // cookies to its jar, so a stall would burn the login
                // session on top of the download. The whole group either
                // way: a stalled yt-dlp may have live ffmpeg children
                // holding the pipes, and the pipe readers only unblock
                // once every write end is gone.
                crate::proc::kill_tree_graceful(&mut child, INT_GRACE);
                return if start.elapsed() >= limits.lifetime {
                    ChildOutcome::Expired
                } else if last_any.elapsed() >= limits.silence {
                    ChildOutcome::Stalled
                } else {
                    ChildOutcome::NoProgress
                };
            }
        }
    }
}

/// Pins the child's lifetime to the download call. The tracker
/// (`crate::mcp::tracker`) re-admits a URL's slot the moment this thread's
/// reporter drops, so a child that outlives its call would run beside the
/// retry, writing into a staging directory that is already gone.
/// A normal path takes the watchdog's verdict through [`Self::join`]; an
/// unwind (a panicking progress callback) reaches `Drop`, which orders the
/// kill and waits for it before the unwinding continues.
pub(super) struct WatchdogGuard {
    abort: mpsc::Sender<Pulse>,
    handle: Option<std::thread::JoinHandle<ChildOutcome>>,
}

impl WatchdogGuard {
    /// Spawn the watchdog thread owning `child`; `abort` must be a sender
    /// into the same channel `pulses` reads.
    pub(super) fn spawn(
        child: Child,
        pulses: mpsc::Receiver<Pulse>,
        abort: mpsc::Sender<Pulse>,
    ) -> Self {
        WatchdogGuard {
            abort,
            handle: Some(std::thread::spawn(move || {
                watch_child(child, pulses, STALL_LIMITS)
            })),
        }
    }

    /// Wait for the watchdog's verdict. The abort sender is released before
    /// the join: the watchdog's normal exit condition is the pulse
    /// channel's disconnect, which a sender parked here would veto.
    pub(super) fn join(mut self) -> ChildOutcome {
        let handle = self.handle.take().expect("join consumes the only handle");
        drop(self); // no handle left: Drop only releases the abort sender
        handle.join().expect("watchdog thread does not panic")
    }
}

impl Drop for WatchdogGuard {
    fn drop(&mut self) {
        let Some(handle) = self.handle.take() else {
            return;
        };
        // Unwinding: order the kill and wait for the reap, so the child is
        // provably dead before the tracker can hand its key to a retry. A
        // failed send means the watchdog already returned; join either way.
        let _ = self.abort.send(Pulse::Abort);
        let _ = handle.join();
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::process::{Command, Stdio};

    /// A long-sleeping child in its own process group, as production spawns
    /// them, so the watchdog's group kill cannot reach the test process.
    fn sleeping_child() -> Child {
        crate::proc::isolate_group(&mut Command::new("sleep"))
            .arg("60")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn sleep")
    }

    const TEST_LIMITS: StallLimits = StallLimits {
        silence: Duration::from_millis(100),
        no_progress: Duration::from_millis(250),
        lifetime: Duration::from_secs(60),
    };

    #[test]
    fn guard_drop_kills_the_child_before_unwinding_continues() {
        // The Fold::Dead race: a panicking download thread drops its
        // reporter, the tracker re-admits the URL at once, and a surviving
        // yt-dlp would share the keep path with the retry. The guard's
        // Drop must therefore not return until the child is dead.
        let child = sleeping_child();
        let pid = child.id() as i32;
        let (tx, rx) = mpsc::channel::<Pulse>();
        let guard = WatchdogGuard::spawn(child, rx, tx);
        drop(guard);
        // SAFETY: signal 0 probes existence only; the pid was just reaped
        // by the guard's kill path, so ESRCH is the expected verdict.
        let alive = unsafe { libc::kill(pid, 0) } == 0;
        assert!(!alive, "the child must be dead when Drop returns");
    }

    #[test]
    fn silent_child_is_killed_as_stalled() {
        let child = sleeping_child();
        let (_tx, rx) = mpsc::channel::<Pulse>();
        let outcome = watch_child(child, rx, TEST_LIMITS);
        assert!(matches!(outcome, ChildOutcome::Stalled), "{outcome:?}");
    }

    #[test]
    fn chatter_without_bytes_is_killed_as_no_progress() {
        // Chatter faster than the silence limit, never a byte: the old
        // single-clock watchdog lived forever here while the tracker
        // abandoned the slot — the orphan-process bug.
        //
        // Load-tolerant limits: the verdict still requires chatter to have
        // reset the silence clock (silence < no_progress), but the nominal
        // 50ms chatter gap sits 40× under the silence limit, so a scheduling
        // stall on a contended machine cannot misread chatter as Stalled.
        let child = sleeping_child();
        let limits = StallLimits {
            silence: Duration::from_secs(2),
            no_progress: Duration::from_secs(5),
            lifetime: Duration::from_secs(60),
        };
        let (tx, rx) = mpsc::channel::<Pulse>();
        let chatterer = std::thread::spawn(move || {
            // Chatter until the watchdog hangs up (its verdict drops the
            // receiver) — no fixed count that could fall short under load.
            while tx.send(Pulse::Chatter).is_ok() {
                std::thread::sleep(Duration::from_millis(50));
            }
        });
        let outcome = watch_child(child, rx, limits);
        chatterer.join().expect("chatterer");
        assert!(matches!(outcome, ChildOutcome::NoProgress), "{outcome:?}");
    }

    #[test]
    fn byte_pulses_reset_both_clocks() {
        // Bytes arriving slower than the silence limit but faster than the
        // no-progress limit must keep the child alive: a slow but moving
        // download is progress, not a stall.
        let child = crate::proc::isolate_group(&mut Command::new("true"))
            .stdin(Stdio::null())
            .spawn()
            .expect("spawn true");
        let limits = StallLimits {
            silence: Duration::from_millis(150),
            no_progress: Duration::from_millis(300),
            lifetime: Duration::from_secs(60),
        };
        let (tx, rx) = mpsc::channel::<Pulse>();
        let pulser = std::thread::spawn(move || {
            // 8 × 50ms = 400ms of liveness, past both raw limits.
            for _ in 0..8 {
                if tx.send(Pulse::Bytes).is_err() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            // Sender drops: EOF, the exited child is reaped as Exited.
        });
        let outcome = watch_child(child, rx, limits);
        pulser.join().expect("pulser");
        assert!(matches!(outcome, ChildOutcome::Exited(_)), "{outcome:?}");
    }

    #[test]
    fn aborts_a_child_past_the_lifetime_ceiling() {
        // Byte pulses faster than both stall clocks — a drip-feeding
        // server resets them forever; only the lifetime ceiling may end
        // the child.
        let child = sleeping_child();
        let limits = StallLimits {
            silence: Duration::from_millis(200),
            no_progress: Duration::from_millis(400),
            lifetime: Duration::from_millis(300),
        };
        let (tx, rx) = mpsc::channel::<Pulse>();
        let pulser = std::thread::spawn(move || {
            for _ in 0..20 {
                if tx.send(Pulse::Bytes).is_err() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
        });
        let outcome = watch_child(child, rx, limits);
        pulser.join().expect("pulser");
        assert!(matches!(outcome, ChildOutcome::Expired), "{outcome:?}");
    }
}
