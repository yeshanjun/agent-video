// SPDX-License-Identifier: Apache-2.0
//! Bounded fan-out to a rayon pool with results delivered in spawn order.

use std::collections::VecDeque;
use std::num::NonZeroUsize;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::thread;

/// The dispatcher must run outside the pool: waiting on a job from the
/// pool's only thread would deadlock. Each job owns its sole sender, so a
/// vanished job disconnects its receiver instead of leaving us waiting.
pub struct OrderedJobs<T> {
    limit: usize,
    next_spawn: usize,
    /// Both running jobs and results waiting their turn count towards the cap.
    pending: VecDeque<Receiver<thread::Result<T>>>,
}

impl<T: Send + 'static> OrderedJobs<T> {
    pub fn new(limit: NonZeroUsize) -> Self {
        Self {
            limit: limit.get(),
            next_spawn: 0,
            pending: VecDeque::new(),
        }
    }

    /// Make room for one job, returning the ready prefix in spawn order.
    pub fn spawn(
        &mut self,
        pool: &rayon::ThreadPool,
        job: impl FnOnce(usize) -> T + Send + 'static,
    ) -> Vec<thread::Result<T>> {
        let done = self.receive(self.limit - 1);
        let seq = self.next_spawn;
        self.next_spawn += 1;
        let (tx, rx) = mpsc::channel();
        self.pending.push_back(rx);
        pool.spawn_fifo(move || {
            // In unwind builds, relay the original panic in order, just like
            // a result. The caller may already have stopped on an earlier error.
            let _ = tx.send(catch_unwind(AssertUnwindSafe(|| job(seq))));
        });
        done
    }

    /// Wait for every remaining job.
    pub fn finish(&mut self) -> Vec<thread::Result<T>> {
        self.receive(0)
    }

    fn receive(&mut self, keep: usize) -> Vec<thread::Result<T>> {
        let mut done = Vec::new();
        while let Some(front) = self.pending.front() {
            let result = match front.try_recv() {
                Ok(result) => result,
                Err(TryRecvError::Empty) if self.pending.len() <= keep => break,
                Err(_) => front.recv().expect("job disconnected without an outcome"),
            };
            done.push(result);
            self.pending.pop_front();
        }
        done
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn pool(threads: usize) -> rayon::ThreadPool {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("test pool builds")
    }

    #[test]
    fn holds_later_results_until_the_first_job_finishes() {
        let pool = pool(2);
        let mut jobs = OrderedJobs::new(NonZeroUsize::new(3).unwrap());
        // Job 0 cannot finish before job 2 starts. Until then the queue
        // must neither block the caller nor deliver job 1 ahead of job 0.
        let (release, wait) = mpsc::channel();
        assert!(
            jobs.spawn(&pool, move |seq| {
                wait.recv_timeout(Duration::from_secs(10)).unwrap();
                seq
            })
            .is_empty()
        );
        assert!(jobs.spawn(&pool, |seq| seq).is_empty());
        assert!(
            jobs.spawn(&pool, move |seq| {
                release.send(()).unwrap();
                seq
            })
            .is_empty()
        );
        let delivered: Vec<_> = jobs.finish().into_iter().map(Result::unwrap).collect();
        assert_eq!(delivered, [0, 1, 2]);
    }

    #[test]
    fn each_spawn_at_capacity_one_delivers_the_previous_job() {
        let pool = pool(1);
        let mut jobs = OrderedJobs::new(NonZeroUsize::MIN);
        assert!(jobs.spawn(&pool, |seq| seq).is_empty());
        for prev in 0..7 {
            let done = jobs.spawn(&pool, |seq| seq);
            assert!(matches!(done.as_slice(), [Ok(n)] if *n == prev));
        }
        assert!(matches!(jobs.finish().as_slice(), [Ok(7)]));
    }

    #[test]
    fn a_panic_frees_the_slot_and_keeps_its_payload() {
        let pool = pool(1);
        let mut jobs = OrderedJobs::new(NonZeroUsize::MIN);
        jobs.spawn(&pool, |_| std::panic::panic_any(42_u32));
        let mut done = jobs.spawn(&pool, |seq| seq);
        let payload = done.pop().unwrap().unwrap_err();
        assert_eq!(payload.downcast_ref::<u32>(), Some(&42));
        assert!(matches!(jobs.finish().as_slice(), [Ok(1)]));
    }

    #[test]
    fn drops_the_result_if_the_dispatcher_has_stopped() {
        struct DoneOnDrop(mpsc::Sender<()>);
        impl Drop for DoneOnDrop {
            fn drop(&mut self) {
                let _ = self.0.send(());
            }
        }

        let pool = pool(1);
        let (release, wait) = mpsc::channel();
        let (done, dropped) = mpsc::channel();
        let mut jobs = OrderedJobs::new(NonZeroUsize::MIN);
        jobs.spawn(&pool, move |_| {
            wait.recv().unwrap();
            DoneOnDrop(done)
        });
        drop(jobs);
        release.send(()).unwrap();
        dropped
            .recv_timeout(Duration::from_secs(10))
            .expect("the discarded result is dropped");
    }
}
