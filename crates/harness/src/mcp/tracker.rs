// SPDX-License-Identifier: Apache-2.0
//! Background download tracker.
//!
//! Per-process registry of in-flight downloads. The download thread owns a
//! [`JobReporter`] and sends events; the tracker owns the receiving half plus
//! a folded snapshot, so no state is ever mutated from two sides. A settled
//! job hands its result out exactly once.
//!
//! The slot owns the job's [`CancelSignal`] and trips it on drop, so a thread
//! whose slot was given up observes that instead of working on.

use std::collections::HashMap;
use std::sync::{Mutex, mpsc};
use std::time::{Duration, Instant};

use crate::cache::source::SourceId;
use crate::fault::Fault;
use crate::fetch::{CancelSignal, Dest, Downloaded};

/// One download job: canonical source and destination, independent of disk recipe keys.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct DownloadKey {
    pub source: SourceId,
    pub dest: Dest,
}

/// How a job ended. Each caller renders its own view of it.
pub type Settled = Result<Downloaded, Fault>;

/// What the download thread reports; the thread shares no state.
enum JobEvent {
    Progress { downloaded: u64, total: Option<u64> },
    Settled(Settled),
}

/// Write half of one job, owned by its download thread. Dropping it without
/// settling (a panic unwound the thread) is visible to the next poll as an
/// abandoned job.
#[derive(Debug)]
pub struct JobReporter {
    events: mpsc::Sender<JobEvent>,
    cancel: CancelSignal,
}

impl JobReporter {
    /// Report live progress; never blocks.
    pub fn progress(&self, downloaded: u64, total: Option<u64>) {
        let _ = self.events.send(JobEvent::Progress { downloaded, total });
    }

    /// The job's cancel signal, tripped by the tracker when the slot is
    /// given up. The download threads it into work that can observe it.
    pub fn cancel_signal(&self) -> CancelSignal {
        self.cancel.clone()
    }

    /// Deliver the result; dropped when the slot was given up.
    pub fn settle(self, result: Settled) {
        let _ = self.events.send(JobEvent::Settled(result));
    }
}

/// Read half plus folded snapshot of one job; owned by the tracker.
struct JobSlot {
    events: mpsc::Receiver<JobEvent>,
    /// Tripped on drop: no removal path can leave the thread unaware that
    /// its slot is gone. After a settled handout the thread is already done
    /// and the trip is a no-op.
    cancel: CancelSignal,
    downloaded: u64,
    total: Option<u64>,
    /// The result, stashed by [`JobSlot::fold`], so that it always beats the
    /// disconnect that follows a settle.
    done: Option<Settled>,
    /// Stamped by the reader on every folded progress event (job start until
    /// the first report). The poll path abandons jobs whose thread stopped
    /// reporting — the guarantee that a wedged download can never pin its
    /// URL on Pending forever.
    last_progress: Instant,
}

impl JobSlot {
    fn new(events: mpsc::Receiver<JobEvent>, cancel: CancelSignal) -> Self {
        JobSlot {
            events,
            cancel,
            downloaded: 0,
            total: None,
            done: None,
            last_progress: Instant::now(),
        }
    }

    /// Drain pending events into the snapshot. Returns whether the job is
    /// over without a result: its thread died, or reported nothing for
    /// `stall_limit`.
    fn fold(&mut self, stall_limit: Duration) -> bool {
        let connected = loop {
            match self.events.try_recv() {
                Ok(JobEvent::Progress { downloaded, total }) => {
                    self.downloaded = downloaded;
                    self.total = total.or(self.total);
                    self.last_progress = Instant::now();
                }
                Ok(JobEvent::Settled(result)) => self.done = Some(result),
                Err(mpsc::TryRecvError::Empty) => break true,
                Err(mpsc::TryRecvError::Disconnected) => break false,
            }
        };
        self.done.is_none() && (!connected || self.last_progress.elapsed() > stall_limit)
    }
}

impl Drop for JobSlot {
    fn drop(&mut self) {
        self.cancel.cancel();
    }
}

/// What one poll of a download slot resolved to, decided under one lock.
#[derive(Debug)]
pub enum Poll {
    /// No job registered for this key.
    Vacant,
    /// The result, handed out exactly once; the slot is cleared.
    Settled(Settled),
    /// Still reporting progress; a snapshot for rendering.
    Running { downloaded: u64, total: Option<u64> },
    /// The job's thread died or stopped reporting past the stall limit; the
    /// slot is cleared — tripping the job's cancel signal — so the caller
    /// can start over without a zombie working underneath it.
    Abandoned,
}

/// In-flight downloads for one MCP session.
#[derive(Default)]
pub struct Tracker {
    /// The only lock; flat, values are plain owned data.
    jobs: Mutex<HashMap<DownloadKey, JobSlot>>,
}

impl Tracker {
    /// Claim the slot for `key`. `None` = a live or a settled job holds it,
    /// for [`Tracker::poll`] to resolve; a dead or stalled one is displaced.
    /// The check and the insertion share one critical section, so two
    /// concurrent calls admit exactly one writer.
    pub fn admit(&self, key: &DownloadKey, stall_limit: Duration) -> Option<JobReporter> {
        let mut jobs = self.lock();
        if let Some(slot) = jobs.get_mut(key)
            && !slot.fold(stall_limit)
        {
            return None;
        }
        let (events, rx) = mpsc::channel();
        let cancel = CancelSignal::new();
        jobs.insert(key.clone(), JobSlot::new(rx, cancel.clone()));
        Some(JobReporter { events, cancel })
    }

    /// Resolve one poll: settled beats dead beats stalled beats running.
    pub fn poll(&self, key: &DownloadKey, stall_limit: Duration) -> Poll {
        let mut jobs = self.lock();
        let Some(slot) = jobs.get_mut(key) else {
            return Poll::Vacant;
        };
        let over = slot.fold(stall_limit);
        if let Some(result) = slot.done.take() {
            jobs.remove(key);
            return Poll::Settled(result);
        }
        if over {
            jobs.remove(key);
            return Poll::Abandoned;
        }
        Poll::Running {
            downloaded: slot.downloaded,
            total: slot.total,
        }
    }

    /// Rewind a job's progress clock by `by`, as if it had been silent that
    /// long. Test-only: real staleness comes from the wall clock.
    #[cfg(test)]
    pub fn age(&self, key: &DownloadKey, by: Duration) {
        if let Some(slot) = self.lock().get_mut(key) {
            slot.last_progress = Instant::now().checked_sub(by).expect("clock has history");
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<DownloadKey, JobSlot>> {
        self.jobs.lock().expect("tracker poisoned")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    /// Generous limit: these tests never exercise abandonment unless they
    /// rewind the clock explicitly.
    const LIMIT: Duration = Duration::from_secs(3600);

    fn key(source: &str) -> DownloadKey {
        DownloadKey {
            source: SourceId::from_spelling(source),
            dest: Dest::Cache,
        }
    }

    fn done() -> Settled {
        Ok(Downloaded {
            path: "/v.mp4".into(),
            warning: None,
        })
    }

    /// Claim a vacant slot; the tests below own the invariant that it is.
    fn start(tracker: &Tracker, key: &DownloadKey) -> JobReporter {
        tracker.admit(key, LIMIT).expect("slot must be vacant")
    }

    #[test]
    fn polls_vacant_without_a_job() {
        let tracker = Tracker::default();
        assert!(matches!(tracker.poll(&key("k"), LIMIT), Poll::Vacant));
    }

    #[test]
    fn deduplicates_source_aliases_but_separates_destinations() {
        let tracker = Tracker::default();
        let _analysis = start(&tracker, &key("https://example.com/v.mp4"));
        let mut alias = key("HTTPS://Example.COM/v.mp4");
        assert!(tracker.admit(&alias, LIMIT).is_none());
        alias.dest = Dest::File {
            quality: crate::schema::Quality::Best,
            dir: "/keep".into(),
        };
        assert!(tracker.admit(&alias, LIMIT).is_some());
    }

    #[test]
    fn polls_running_with_live_progress() {
        let tracker = Tracker::default();
        let reporter = start(&tracker, &key("k"));
        reporter.progress(512, Some(1024));
        let Poll::Running { downloaded, total } = tracker.poll(&key("k"), LIMIT) else {
            panic!("job is live");
        };
        assert_eq!((downloaded, total), (512, Some(1024)));
    }

    #[test]
    fn keeps_known_total_when_a_report_omits_it() {
        let tracker = Tracker::default();
        let reporter = start(&tracker, &key("k"));
        reporter.progress(512, Some(1024));
        reporter.progress(600, None);
        let Poll::Running { downloaded, total } = tracker.poll(&key("k"), LIMIT) else {
            panic!("job is live");
        };
        assert_eq!((downloaded, total), (600, Some(1024)));
    }

    #[test]
    fn hands_out_a_result_exactly_once() {
        let tracker = Tracker::default();
        let reporter = start(&tracker, &key("k"));
        reporter.settle(done());
        assert!(matches!(tracker.poll(&key("k"), LIMIT), Poll::Settled(_)));
        assert!(
            matches!(tracker.poll(&key("k"), LIMIT), Poll::Vacant),
            "cleared after handout"
        );
    }

    #[test]
    fn abandons_stalled_jobs_and_clears_the_slot() {
        let tracker = Tracker::default();
        let _reporter = start(&tracker, &key("k"));
        tracker.age(&key("k"), Duration::from_secs(120));
        assert!(matches!(
            tracker.poll(&key("k"), Duration::from_secs(60)),
            Poll::Abandoned
        ));
        assert!(
            matches!(tracker.poll(&key("k"), LIMIT), Poll::Vacant),
            "slot is free for a retry"
        );
    }

    #[test]
    fn abandons_a_job_whose_reporter_died_unsettled() {
        let tracker = Tracker::default();
        let reporter = start(&tracker, &key("k"));
        drop(reporter); // the download thread panicked
        assert!(matches!(tracker.poll(&key("k"), LIMIT), Poll::Abandoned));
        assert!(
            matches!(tracker.poll(&key("k"), LIMIT), Poll::Vacant),
            "slot is free for a retry"
        );
    }

    #[test]
    fn settled_beats_abandoned() {
        // Settled result queued against a stalled clock: the finished
        // download wins, clock staleness is irrelevant.
        let tracker = Tracker::default();
        let reporter = start(&tracker, &key("k"));
        tracker.age(&key("k"), Duration::from_secs(120));
        reporter.settle(done());
        assert!(matches!(
            tracker.poll(&key("k"), Duration::from_secs(60)),
            Poll::Settled(_)
        ));
    }

    #[test]
    fn abandonment_trips_the_jobs_cancel_signal() {
        let tracker = Tracker::default();
        let reporter = start(&tracker, &key("k"));
        let cancel = reporter.cancel_signal();
        tracker.age(&key("k"), Duration::from_secs(120));
        assert!(!cancel.is_cancelled(), "live job is not cancelled");
        assert!(matches!(
            tracker.poll(&key("k"), Duration::from_secs(60)),
            Poll::Abandoned
        ));
        assert!(
            cancel.is_cancelled(),
            "giving up the slot must tell the thread"
        );
    }

    #[test]
    fn displacing_admission_trips_the_old_jobs_cancel_signal() {
        let tracker = Tracker::default();
        let stalled = start(&tracker, &key("k"));
        let cancel = stalled.cancel_signal();
        tracker.age(&key("k"), Duration::from_secs(120));
        assert!(
            tracker.admit(&key("k"), Duration::from_secs(60)).is_some(),
            "a wedged job must not block retries"
        );
        assert!(cancel.is_cancelled(), "the displaced job must hear of it");
    }

    #[test]
    fn admits_exactly_one_writer_under_contention() {
        use std::sync::Barrier;
        let tracker = Arc::new(Tracker::default());
        let barrier = Arc::new(Barrier::new(2));
        let admissions: Vec<Option<JobReporter>> = [(); 2]
            .map(|()| {
                let tracker = Arc::clone(&tracker);
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    barrier.wait();
                    tracker.admit(&key("k"), LIMIT)
                })
            })
            .into_iter()
            .map(|t| t.join().expect("admit does not panic"))
            .collect();
        let started = admissions.iter().filter(|a| a.is_some()).count();
        assert_eq!(started, 1, "one writer wins the slot");
    }

    #[test]
    fn a_settled_job_waits_for_a_poll_and_blocks_no_other_call() {
        let tracker = Tracker::default();
        start(&tracker, &key("k")).settle(done());
        assert!(tracker.admit(&key("k"), LIMIT).is_none());
        assert!(matches!(
            tracker.poll(&key("k"), LIMIT),
            Poll::Settled(Ok(_))
        ));
        assert!(tracker.admit(&key("k"), LIMIT).is_some());
    }

    #[test]
    fn admission_displaces_a_dead_job() {
        let tracker = Tracker::default();
        drop(start(&tracker, &key("k"))); // the download thread panicked
        assert!(
            tracker.admit(&key("k"), LIMIT).is_some(),
            "a dead job must not block retries"
        );
    }
}
