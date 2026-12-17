//! A pool of sessions for one model version, each owned by its own OS thread (PLAN §5.2).
//!
//! In ort 2.0.0-rc.15, `Session::run` takes `&mut self` and blocks: a session can't run concurrently with itself, and a
//! run must never happen on an async worker thread. So each session lives on a dedicated thread, calls wait in a
//! bounded queue, and replies come back through a oneshot channel:
//!
//! ```text
//! caller ──► bounded queue ── full? ──► Error::Overloaded
//!                │
//!       ┌────────┴────────┐
//!       ▼                 ▼
//!   worker 1   …      worker N      one session each
//!       └──► oneshot reply ◄── timeout ──► Error::TimedOut
//! ```
//!
//! Dropping the pool closes the queue: workers finish what is queued, then exit and free their sessions. That is what
//! lets a new version replace an old one without dropping calls in flight.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::mpsc::{self, Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use ort::session::Session;
use tokio::sync::oneshot;

use super::model::Plan;
use crate::{Error, Input, Output, Result};

struct Job {
    inputs: Vec<Input>,
    /// The outputs to fetch, for `raw` models; `None` fetches every output.
    selected: Option<Vec<String>>,
    enqueued: Instant,
    deadline: Instant,
    reply: oneshot::Sender<Result<Ran>>,
}

/// A finished call.
#[derive(Debug)]
pub(crate) struct Ran {
    pub(crate) outputs: Vec<Output>,
    /// Time in the queue.
    pub(crate) queued: Duration,
    /// Time running.
    pub(crate) duration: Duration,
}

/// The sessions of one model version and the queue in front of them.
#[derive(Debug)]
pub(crate) struct Pool {
    label: String,
    sender: SyncSender<Job>,
}

impl Pool {
    /// Starts one worker thread per session. `depth` calls can wait when every session is busy.
    pub(crate) fn start(label: String, plan: Arc<Plan>, sessions: Vec<Session>, depth: usize) -> Result<Self> {
        let (sender, receiver) = mpsc::sync_channel::<Job>(depth);
        let receiver = Arc::new(Mutex::new(receiver));
        for (index, session) in sessions.into_iter().enumerate() {
            let (plan, receiver) = (Arc::clone(&plan), Arc::clone(&receiver));
            std::thread::Builder::new()
                .name(format!("onyx-{label}-{index}"))
                .spawn(move || work(&plan, session, &receiver))
                .map_err(|error| Error::Runtime(format!("couldn't start a worker thread for {label}: {error}")))?;
        }
        Ok(Self { label, sender })
    }

    /// A pool with no workers, and its queue's receiving end, so tests can fill the queue.
    #[cfg(test)]
    fn idle(label: &str, depth: usize) -> (Self, Receiver<Job>) {
        let (sender, receiver) = mpsc::sync_channel::<Job>(depth);
        (
            Self {
                label: label.to_owned(),
                sender,
            },
            receiver,
        )
    }

    /// Runs `inputs` as one batch on the next free session.
    #[cfg(test)]
    pub(crate) async fn run(&self, inputs: Vec<Input>, timeout: Duration) -> Result<Ran> {
        self.run_selected(inputs, None, timeout).await
    }

    /// Runs `inputs` as one batch on the next free session, fetching only the `selected` outputs when given.
    pub(crate) async fn run_selected(
        &self,
        inputs: Vec<Input>,
        selected: Option<Vec<String>>,
        timeout: Duration,
    ) -> Result<Ran> {
        let (reply, response) = oneshot::channel();
        let now = Instant::now();
        let job = Job {
            inputs,
            selected,
            enqueued: now,
            deadline: now + timeout,
            reply,
        };
        match self.sender.try_send(job) {
            Ok(()) => {}
            Err(TrySendError::Full(_)) => return Err(Error::Overloaded(self.label.clone())),
            Err(TrySendError::Disconnected(_)) => {
                return Err(Error::Runtime(format!(
                    "{}: every worker thread has stopped",
                    self.label
                )));
            }
        }
        match tokio::time::timeout(timeout, response).await {
            Ok(Ok(result)) => result,
            Ok(Err(_)) => Err(Error::Runtime(format!("{}: the worker stopped mid-call", self.label))),
            Err(_) => Err(Error::TimedOut(self.label.clone())),
        }
    }
}

fn work(plan: &Plan, mut session: Session, receiver: &Mutex<Receiver<Job>>) {
    loop {
        // Hold the lock only while waiting, so the other workers can take the next job as soon as this one has one.
        let job = {
            let receiver = receiver.lock().unwrap_or_else(PoisonError::into_inner);
            receiver.recv()
        };
        let Ok(job) = job else {
            return; // The pool was dropped and the queue is empty.
        };
        let started = Instant::now();
        // The caller gave up (timed out or was cancelled): don't spend a run on it.
        if started >= job.deadline || job.reply.is_closed() {
            continue;
        }
        let result = catch_unwind(AssertUnwindSafe(|| {
            plan.run_selected(&mut session, &job.inputs, job.selected.as_deref())
        }))
        .unwrap_or_else(|_| Err(Error::Runtime("the model run panicked".into())))
        .map(|outputs| Ran {
            outputs,
            queued: started - job.enqueued,
            duration: started.elapsed(),
        });
        let _ = job.reply.send(result);
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::runtime::SessionSettings;
    use crate::runtime::model::{model_path, open_session};
    use crate::store::{Import, Store};
    use crate::{ModelName, Task, Version};

    fn fixture(name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(name)
    }

    /// A pool over the tabular fixture with `workers` sessions.
    fn pool(workers: usize, depth: usize) -> (tempfile::TempDir, Pool) {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::new(dir.path());
        let manifest = store
            .import(
                Import::new(ModelName::new("t").unwrap(), Version::new("1").unwrap(), Task::Tabular)
                    .model(fixture("tabular.onnx")),
            )
            .unwrap();
        let version_dir = store.version_dir(&manifest.name, &manifest.version);
        let sessions: Vec<Session> = (0..workers.max(1))
            .map(|_| open_session(&model_path(&version_dir), &SessionSettings::default()).unwrap())
            .collect();
        let plan = Arc::new(Plan::new(&manifest, &version_dir, &sessions[0]).unwrap());
        let sessions = sessions.into_iter().take(workers).collect();
        (dir, Pool::start("t@1".into(), plan, sessions, depth).unwrap())
    }

    #[tokio::test]
    async fn runs_calls_concurrently_on_its_sessions() {
        let (_dir, pool) = pool(2, 16);
        let pool = Arc::new(pool);
        let calls: Vec<_> = (0..20)
            .map(|i| {
                let pool = Arc::clone(&pool);
                tokio::spawn(async move {
                    let row = Input::values([i as f32, 0.0, 0.0, 0.0]);
                    pool.run(vec![row], Duration::from_secs(5)).await
                })
            })
            .collect();
        let mut overloaded = 0;
        for (i, call) in calls.into_iter().enumerate() {
            match call.await.unwrap() {
                Ok(ran) => assert_eq!(ran.outputs, [Output::Values(vec![i as f32, 0.0, 0.5])]),
                Err(Error::Overloaded(_)) => overloaded += 1,
                Err(error) => panic!("{error}"),
            }
        }
        assert!(overloaded < 20, "at least some calls ran");
    }

    #[tokio::test]
    async fn a_full_queue_is_overloaded_and_waiting_calls_time_out() {
        let (pool, _receiver) = Pool::idle("t@1", 1);
        let pool = Arc::new(pool);
        let waiting = {
            let pool = Arc::clone(&pool);
            tokio::spawn(async move {
                pool.run(vec![Input::values([0.0; 4])], Duration::from_millis(100))
                    .await
            })
        };
        tokio::time::sleep(Duration::from_millis(20)).await;
        let rejected = pool
            .run(vec![Input::values([0.0; 4])], Duration::from_millis(100))
            .await;
        assert!(matches!(rejected, Err(Error::Overloaded(_))), "{rejected:?}");
        let waited = waiting.await.unwrap();
        assert!(matches!(waited, Err(Error::TimedOut(_))), "{waited:?}");
    }

    #[tokio::test]
    async fn a_pool_without_workers_fails_fast() {
        let (_dir, pool) = pool(0, 4);
        let result = pool.run(vec![Input::values([0.0; 4])], Duration::from_secs(5)).await;
        assert!(matches!(result, Err(Error::Runtime(_))), "{result:?}");
    }

    #[tokio::test]
    async fn bad_input_fails_the_call_not_the_worker() {
        let (_dir, pool) = pool(1, 4);
        let bad = pool.run(vec![Input::values([1.0])], Duration::from_secs(5)).await;
        assert!(matches!(bad, Err(Error::InvalidInput(_))), "{bad:?}");
        let good = pool.run(vec![Input::values([0.0; 4])], Duration::from_secs(5)).await;
        assert!(good.is_ok(), "{good:?}");
    }
}
