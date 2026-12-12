//! `load_async` / `run_async`: a worker thread per call, drained once a frame.
//!
//! godot-rust refuses engine access off the main thread, so a worker never
//! touches a Godot value. It calls the facade's blocking `load` or `run_*`,
//! then sends one outcome over a oneshot channel. [`drain`], called from the
//! extension's per-frame hook on the main thread, turns finished outcomes into
//! Godot values and emits `XybridTask.completed`.
//!
//! For text generation the worker consumes a stream so the SDK can check for
//! cancellation at every token. A batch text run only checks before it starts.
//! GDScript receives one result either way.
//!
//! The registry of pending tasks lives in a main-thread `thread_local!`:
//! `Gd` is not `Send`, so it cannot sit behind a `Mutex` in a `static`.

use std::cell::Cell;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use godot::builtin::VarDictionary;
use godot::classes::RefCounted;
use godot::prelude::*;
use tokio::sync::oneshot;
use tokio::sync::oneshot::error::TryRecvError;
use xybrid_ffi_facade as facade;

use crate::{
    failure_to_dictionary, model_to_gd, ok_variant, refused, result_to_dictionary, Failure,
    RunRequest,
};

type Dictionary = VarDictionary;

/// How long quitting waits for cancelled workers to stop, so they do not
/// outlive the library. A load cannot be cancelled and may still be running.
const SHUTDOWN_WAIT: Duration = Duration::from_secs(2);

/// How often the shutdown wait checks the workers.
const SHUTDOWN_POLL: Duration = Duration::from_millis(10);

/// One `load_async` or `run_async` call.
///
/// Emits `completed` exactly once, on the main thread, during the frame after
/// the work finishes. The result has the shape the blocking call returns.
/// Await `completed` in the statement that starts the task, or check
/// `is_done()` and read `result()`: a signal emitted before an `await` begins
/// is not replayed.
#[derive(GodotClass)]
#[class(no_init, base=RefCounted)]
pub struct XybridTask {
    base: Base<RefCounted>,
    result: Option<Dictionary>,
    cancel: Option<Arc<facade::CancellationToken>>,
}

#[godot_api]
impl XybridTask {
    #[signal]
    fn completed(result: Dictionary);

    /// Whether `completed` has been emitted.
    #[func]
    pub fn is_done(&self) -> bool {
        self.result.is_some()
    }

    /// The completed result, or an empty Dictionary until `is_done()`.
    #[func]
    pub fn result(&self) -> Dictionary {
        self.result.clone().unwrap_or_default()
    }

    /// Ask a run to stop. A backend that cannot stop mid-run finishes its
    /// work before the task reports cancellation. Loads cannot be cancelled.
    #[func]
    pub fn cancel(&self) {
        if let Some(token) = &self.cancel {
            token.cancel();
        }
    }
}

/// What a worker hands back.
enum Outcome {
    Loaded(Arc<facade::XybridModel>),
    Ran(Box<facade::InferenceResult>),
}

/// A task waiting for its worker.
struct Pending {
    task: Gd<XybridTask>,
    worker: Worker<Outcome>,
    cancel: Option<Arc<facade::CancellationToken>>,
}

thread_local! {
    // Read and written with `Cell::take` / `set`: never borrowed across a
    // call that could re-enter.
    static PENDING: Cell<Vec<Pending>> = const { Cell::new(Vec::new()) };
}

/// Run `with` on the pending list. It must not call into Godot: a script
/// handler could start a task and find the list taken.
fn with_pending<R>(with: impl FnOnce(&mut Vec<Pending>) -> R) -> R {
    PENDING.with(|cell| {
        let mut pending = cell.take();
        let value = with(&mut pending);
        cell.set(pending);
        value
    })
}

/// Start a load on a worker thread.
pub(crate) fn start_load(loader: Arc<facade::ModelLoader>) -> Gd<XybridTask> {
    let worker = spawn_worker("xybrid-godot-load", move || {
        loader.load().map(Outcome::Loaded).map_err(Failure::from)
    });
    register(worker, None)
}

/// Start a run on a worker thread. A request that failed conversion completes
/// with its error on the next frame, like any other.
pub(crate) fn start_run(
    model: Arc<facade::XybridModel>,
    request: Result<RunRequest, Failure>,
) -> Gd<XybridTask> {
    let cancel = facade::CancellationToken::new();
    let worker = match request {
        Ok(request) => {
            let token = Arc::clone(&cancel);
            spawn_worker("xybrid-godot-run", move || {
                run_cancellable(request, &model, token).map(|result| Outcome::Ran(Box::new(result)))
            })
        }
        Err(failure) => Worker::ready(Err(failure)),
    };
    register(worker, Some(cancel))
}

/// Run `request` so that `cancel` can stop it while it generates.
fn run_cancellable(
    request: RunRequest,
    model: &facade::XybridModel,
    cancel: Arc<facade::CancellationToken>,
) -> Result<facade::InferenceResult, Failure> {
    // Decision models and decision envelopes have no stream; their batch run
    // reads the token itself.
    let decision = model.output_type() == facade::OutputType::Decisions
        || matches!(
            request.envelope.kind,
            facade::EnvelopeKind::DecisionRequest { .. } | facade::EnvelopeKind::Decisions { .. }
        );
    if decision || !model.supports_token_streaming() {
        return request.execute(model, Some(cancel));
    }
    let RunRequest {
        envelope,
        options,
        context,
    } = request;
    let session = match context {
        Some(context) => model.run_stream_with_context(envelope, context, options, Some(cancel)),
        None => model.run_stream(envelope, options, Some(cancel)),
    }?;
    finish_stream(|| session.next())
}

/// Read a stream to its terminal event, skipping the tokens.
fn finish_stream(
    mut next: impl FnMut() -> Option<facade::StreamEvent>,
) -> Result<facade::InferenceResult, Failure> {
    while let Some(event) = next() {
        match event {
            facade::StreamEvent::Token(_) | facade::StreamEvent::Audio(_) => {}
            facade::StreamEvent::Complete(result) => return Ok(result),
            facade::StreamEvent::Error(error) => return Err(error.into()),
        }
    }
    Err(refused("the xybrid stream ended without a result"))
}

fn register(
    worker: Worker<Outcome>,
    cancel: Option<Arc<facade::CancellationToken>>,
) -> Gd<XybridTask> {
    let task = Gd::from_init_fn(|base| XybridTask {
        base,
        result: None,
        cancel: cancel.clone(),
    });
    // The registry holds a strong reference, so a task the script dropped
    // still completes and is then freed.
    let entry = Pending {
        task: task.clone(),
        worker,
        cancel,
    };
    with_pending(|pending| pending.push(entry));
    task
}

/// A backend may finish a batch without checking its token again. Suppress
/// that result if the caller cancelled before delivery. Keep SDK errors intact.
fn check_cancelled(
    outcome: Result<Outcome, Failure>,
    cancel: Option<&facade::CancellationToken>,
) -> Result<Outcome, Failure> {
    match outcome {
        Ok(Outcome::Ran(_)) if cancel.is_some_and(facade::CancellationToken::is_cancelled) => {
            Err(facade::Error::Cancelled {
                message: "run cancelled".into(),
            }
            .into())
        }
        other => other,
    }
}

/// Complete every task whose worker finished. Called once per frame.
pub(crate) fn drain() {
    let finished = with_pending(|pending| {
        if pending.is_empty() {
            return Vec::new();
        }
        let mut finished = Vec::new();
        let mut running = Vec::with_capacity(pending.len());
        for mut entry in pending.drain(..) {
            match entry.worker.poll() {
                Some(outcome) => finished.push((entry.task, entry.cancel, outcome)),
                None => running.push(entry),
            }
        }
        *pending = running;
        finished
    });

    // The pending list is back in place, so a handler may start a new task.
    for (mut task, cancel, outcome) in finished {
        let result = outcome_to_dictionary(check_cancelled(outcome, cancel.as_deref()));
        // A short borrow: no guard may be held while handlers run.
        {
            let mut state = task.bind_mut();
            state.cancel = None;
            state.result = Some(result.clone());
        }
        task.signals().completed().emit(&result);
    }
}

/// Cancel every run and drop every task while the engine is still alive, then
/// give the workers a bounded time to stop. Called when the main loop ends.
pub(crate) fn shutdown() {
    let pending = PENDING.with(Cell::take);
    for token in pending.iter().filter_map(|entry| entry.cancel.as_ref()) {
        token.cancel();
    }
    let workers: Vec<Worker<Outcome>> = pending.into_iter().map(|entry| entry.worker).collect();
    let deadline = Instant::now() + SHUTDOWN_WAIT;
    while workers.iter().any(|worker| !worker.is_finished()) && Instant::now() < deadline {
        std::thread::sleep(SHUTDOWN_POLL);
    }
    // A worker still running here (a load) is left detached.
}

fn outcome_to_dictionary(outcome: Result<Outcome, Failure>) -> Dictionary {
    match outcome {
        Ok(Outcome::Loaded(model)) => ok_variant(model_to_gd(model).to_variant()),
        Ok(Outcome::Ran(result)) => ok_variant(result_to_dictionary(*result).to_variant()),
        Err(failure) => failure_to_dictionary(failure),
    }
}

/// One worker thread and its single reply. Holds no Godot value, so plain
/// `cargo test` covers it.
struct Worker<T> {
    receiver: oneshot::Receiver<Result<T, Failure>>,
    handle: Option<JoinHandle<()>>,
}

/// Run `work` on the calling thread, turning a panic into an error outcome.
///
/// An ONNX model on Linux or Windows without a loadable ONNX Runtime, for
/// one, panics inside the SDK; the script gets `ok == false` instead.
pub(crate) fn guarded<T>(work: impl FnOnce() -> Result<T, Failure>) -> Result<T, Failure> {
    catch_unwind(AssertUnwindSafe(work)).unwrap_or_else(|payload| {
        Err(refused(format!(
            "xybrid panicked: {}",
            panic_message(&*payload)
        )))
    })
}

/// Run `work` on a named thread. A panic becomes an error outcome instead of
/// a silent end, as Flutter's `spawn_reporting_panics` does.
fn spawn_worker<T, W>(name: &str, work: W) -> Worker<T>
where
    T: Send + 'static,
    W: FnOnce() -> Result<T, Failure> + Send + 'static,
{
    let (sender, receiver) = oneshot::channel();
    let spawned = std::thread::Builder::new()
        .name(name.to_string())
        .spawn(move || {
            let outcome = guarded(work);
            // Fails only when the task was dropped at shutdown.
            let _ = sender.send(outcome);
        });
    match spawned {
        Ok(handle) => Worker {
            receiver,
            handle: Some(handle),
        },
        Err(error) => Worker::ready(Err(refused(format!(
            "could not start a worker thread: {error}"
        )))),
    }
}

impl<T> Worker<T> {
    /// A worker that already has its outcome and runs no thread.
    fn ready(outcome: Result<T, Failure>) -> Self {
        let (sender, receiver) = oneshot::channel();
        // The receiver is alive, so this cannot fail.
        let _ = sender.send(outcome);
        Self {
            receiver,
            handle: None,
        }
    }

    /// The outcome once the worker has sent it, `None` while it runs. A worker
    /// that ended without sending one reports an error.
    fn poll(&mut self) -> Option<Result<T, Failure>> {
        match self.receiver.try_recv() {
            Ok(outcome) => Some(outcome),
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Closed) => Some(Err(refused(
                "the xybrid worker thread ended without a result",
            ))),
        }
    }

    fn is_finished(&self) -> bool {
        self.handle.as_ref().is_none_or(JoinHandle::is_finished)
    }
}

/// The message a panic was raised with, when it carried one.
fn panic_message(payload: &(dyn std::any::Any + Send)) -> &str {
    if let Some(message) = payload.downcast_ref::<&str>() {
        message
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message
    } else {
        "unknown cause"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Poll until the worker reports, failing after a few seconds.
    fn wait<T>(worker: &mut Worker<T>) -> Result<T, Failure> {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            if let Some(outcome) = worker.poll() {
                return outcome;
            }
            assert!(Instant::now() < deadline, "the worker never reported");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn refusal<T: std::fmt::Debug>(outcome: Result<T, Failure>) -> String {
        match outcome {
            Err(Failure::Refused(message)) => message,
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    #[test]
    fn a_worker_reports_its_one_outcome() {
        let mut worker = spawn_worker("test-worker", || Ok(7_u32));
        assert_eq!(wait(&mut worker).unwrap(), 7);
        let deadline = Instant::now() + Duration::from_secs(5);
        while !worker.is_finished() {
            assert!(Instant::now() < deadline, "the worker thread never ended");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn a_worker_panic_becomes_an_error() {
        let mut worker: Worker<u32> = spawn_worker("test-panic", || panic!("tokenizer exploded"));
        assert_eq!(
            refusal(wait(&mut worker)),
            "xybrid panicked: tokenizer exploded"
        );
    }

    #[test]
    fn a_panic_on_the_calling_thread_becomes_an_error() {
        let outcome: Result<u32, Failure> = guarded(|| panic!("ONNX Runtime missing"));
        assert_eq!(refusal(outcome), "xybrid panicked: ONNX Runtime missing");
        assert_eq!(guarded(|| Ok(3_u32)).unwrap(), 3);
    }

    #[test]
    fn an_sdk_error_keeps_its_code() {
        let mut worker: Worker<u32> =
            spawn_worker("test-error", || Err(facade::Error::NotLoaded.into()));
        match wait(&mut worker) {
            Err(Failure::Sdk(error)) => assert_eq!(error.code(), 9),
            other => panic!("expected an SDK error, got {other:?}"),
        }
    }

    #[test]
    fn a_worker_that_never_sends_is_detected() {
        let (sender, receiver) = oneshot::channel::<Result<u32, Failure>>();
        drop(sender);
        let mut worker = Worker {
            receiver,
            handle: None,
        };
        assert_eq!(
            refusal(worker.poll().expect("a closed channel reports at once")),
            "the xybrid worker thread ended without a result"
        );
    }

    fn stream_result(text: &str) -> facade::InferenceResult {
        facade::InferenceResult {
            envelope: facade::Envelope::text(text.to_string()),
            output_type: facade::OutputType::Text,
            model_id: "test".to_string(),
            latency_ms: 0,
            execution_target: facade::ExecutionTarget::Local,
            metrics: facade::InferenceMetrics::default(),
            tool_calls: Vec::new(),
            observation: None,
        }
    }

    fn token(text: &str) -> facade::StreamEvent {
        facade::StreamEvent::Token(facade::StreamToken {
            token: text.to_string(),
            token_id: None,
            index: 0,
            cumulative_text: text.to_string(),
            finish_reason: None,
            tool_calls: Vec::new(),
            raw_text: None,
        })
    }

    #[test]
    fn cancellation_before_delivery_discards_success_but_keeps_sdk_errors() {
        let cancel = facade::CancellationToken::new();
        let result = || Ok(Outcome::Ran(Box::new(stream_result("answer"))));
        assert!(check_cancelled(result(), Some(&cancel)).is_ok());
        cancel.cancel();
        assert!(matches!(
            check_cancelled(result(), Some(&cancel)),
            Err(Failure::Sdk(facade::Error::Cancelled { .. }))
        ));
        assert!(matches!(
            check_cancelled(Err(facade::Error::NotLoaded.into()), Some(&cancel)),
            Err(Failure::Sdk(facade::Error::NotLoaded))
        ));
    }

    #[test]
    fn a_stream_finishes_with_its_complete_result() {
        let mut events = vec![
            token("Pa"),
            token("ris"),
            facade::StreamEvent::Complete(stream_result("Paris")),
        ]
        .into_iter();
        let result = finish_stream(|| events.next()).expect("the stream completed");
        assert_eq!(result.text(), Some("Paris"));
    }

    #[test]
    fn a_stream_error_keeps_its_code() {
        let mut events = vec![
            token("Pa"),
            facade::StreamEvent::Error(facade::Error::InferenceError {
                message: "Execution aborted: user_cancelled".to_string(),
            }),
        ]
        .into_iter();
        match finish_stream(|| events.next()) {
            Err(Failure::Sdk(error)) => assert_eq!(error.code(), 6),
            other => panic!("expected an SDK error, got {other:?}"),
        }
    }

    #[test]
    fn a_stream_without_a_terminal_event_is_an_error() {
        let mut events = vec![token("Pa")].into_iter();
        assert_eq!(
            refusal(finish_stream(|| events.next())),
            "the xybrid stream ended without a result"
        );
    }

    #[test]
    fn a_ready_worker_reports_at_once() {
        let mut worker: Worker<u32> = Worker::ready(Err(refused("bad envelope")));
        assert!(worker.is_finished());
        assert_eq!(
            refusal(worker.poll().expect("a ready worker reports at once")),
            "bad envelope"
        );
    }
}
