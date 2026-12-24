//! Runs the engine on several threads.
//!
//! The *pump* gives the mixer its chunks at an even pace. Each stream has an
//! *opener*: a thread that opens it, watches it, and closes it. Opening an output
//! can take most of a second on Bluetooth, closing one can as well, and either can
//! hang inside Windows. No other device, and no later attempt, may wait for that.
//! A new thread for each attempt also has a COM apartment of its own, so an error
//! that belongs to one thread cannot come back.

use super::engine::{LoopbackEngine, LoopbackEvent, Notice};
use super::lane::{Role, StreamId};
use super::recovery::{OpenError, Phase};
use crate::system_audio_backend::AudioSink;
use crossbeam_channel::{bounded, unbounded, Receiver, RecvTimeoutError, Sender};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

const PUMP_TICK: Duration = Duration::from_millis(20);

/// How often a stream is compared with the device that it should follow. Windows
/// says nothing to a stream when another device becomes the default.
const ROUTE_CHECK: Duration = Duration::from_millis(250);

/// So many threads can hang inside Windows. Then no more are started.
const MOST_OPENERS: usize = 16;

/// Opens one loopback stream. The tests use a source with no audio hardware.
pub(crate) trait LoopbackSource: Send + 'static {
    /// Dropping it ends the capture.
    type Stream;

    /// Open the output to follow, and send its audio and errors to `events`.
    /// Returns the stream and the name of the device. `failures` counts the attempts
    /// that failed just before this one.
    fn open(
        &mut self,
        stream: StreamId,
        failures: u32,
        events: Sender<LoopbackEvent>,
    ) -> Result<(Self::Stream, String), OpenError>;

    /// Whether `stream` still captures the output to follow.
    fn is_current(&mut self, stream: &mut Self::Stream) -> bool;
}

/// What to do when a capture starts and no output device can be recorded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MissingDevice {
    /// The start of a recording: fail with the reason.
    Refuse,
    /// During a recording: send silence, and keep trying.
    WaitForOne,
}

/// A running capture. Drop it to stop.
#[derive(Debug)]
pub(crate) struct LoopbackCapture {
    shared: Arc<Shared>,
    pump: Option<JoinHandle<()>>,
}

#[derive(Debug, Default)]
struct Shared {
    stop: AtomicBool,
    device: Mutex<Option<String>>,
}

impl LoopbackCapture {
    /// The first chunk begins at `origin`, and the time to open the device becomes
    /// silence. With `Refuse`, this returns when the first stream is open, or when
    /// none will be. With `WaitForOne`, it returns at once.
    pub(crate) fn start<S: LoopbackSource>(
        source: impl Fn(Role) -> S + Send + 'static,
        sink: AudioSink,
        origin: Instant,
        missing: MissingDevice,
        report: impl Fn(&Notice) + Send + 'static,
    ) -> Result<Self, OpenError> {
        let engine = LoopbackEngine::new(origin, sink);
        let (new_events, events) = unbounded();
        let (started, startup) = bounded(1);
        let shared = Arc::new(Shared::default());

        let pump = Pump {
            engine,
            events,
            new_events,
            source,
            default: None,
            communications: None,
            threads: Arc::new(()),
            starting: true,
            shared: Arc::clone(&shared),
        };
        let pump = spawn("minutes-loopback-pump", move || {
            pump.run(missing, &started, &report);
        })?;

        let capture = Self {
            shared,
            pump: Some(pump),
        };
        match startup.recv() {
            Ok(Ok(())) => Ok(capture),
            Ok(Err(error)) => Err(error),
            Err(_) => Err(OpenError::Failed("the capture thread stopped".into())),
        }
    }

    /// Whether the capture died, so that only a new capture can help.
    /// A device that cannot be recorded does not count, because it is tried again.
    pub(crate) fn is_lost(&self) -> bool {
        self.pump.as_ref().is_none_or(JoinHandle::is_finished)
    }

    /// The output device in use now, or `None` while Windows has none.
    pub(crate) fn device(&self) -> Option<String> {
        self.shared.device().clone()
    }
}

/// Drop invariant: no chunk is sent after this returns, and it returns at once.
/// The pump never blocks. An opener can be inside Windows, so it is left to close
/// its stream by itself.
impl Drop for LoopbackCapture {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        if self.pump.take().is_some_and(|pump| pump.join().is_err()) {
            tracing::error!("the WASAPI loopback pump panicked");
        }
    }
}

impl Shared {
    fn device(&self) -> std::sync::MutexGuard<'_, Option<String>> {
        self.device.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

struct Pump<F> {
    engine: LoopbackEngine,
    events: Receiver<LoopbackEvent>,
    new_events: Sender<LoopbackEvent>,
    source: F,
    default: Option<Opener>,
    communications: Option<Opener>,
    /// Each opener thread has a copy, so this counts them.
    threads: Arc<()>,
    starting: bool,
    shared: Arc<Shared>,
}

impl<S: LoopbackSource, F: Fn(Role) -> S> Pump<F> {
    fn run(
        mut self,
        missing: MissingDevice,
        started: &Sender<Result<(), OpenError>>,
        report: &dyn Fn(&Notice),
    ) {
        self.starting = missing == MissingDevice::Refuse;
        let mut starting = true;
        while !self.shared.stop.load(Ordering::Acquire) {
            self.step();
            if starting {
                let Some(outcome) = self.startup_outcome(missing) else {
                    continue;
                };
                starting = false;
                self.starting = false;
                let refused = outcome.is_err();
                if started.send(outcome).is_err() || refused {
                    return;
                }
            }
            self.engine.take_notices().iter().for_each(report);
        }
        self.engine.finish();
        self.engine.take_notices().iter().for_each(report);
    }

    fn step(&mut self) {
        // Read the clock first. Audio that arrives during this step is then newer
        // than the time that `tick` fills with silence.
        let now = Instant::now();
        if let Ok(event) = self.events.recv_timeout(PUMP_TICK) {
            self.engine.handle(event, Instant::now());
        }
        while let Ok(event) = self.events.try_recv() {
            self.engine.handle(event, Instant::now());
        }
        for stream in self.engine.tick(now) {
            self.open(stream);
        }
        for opener in [&self.default, &self.communications].into_iter().flatten() {
            if opener.thread.is_finished() && self.engine.is_running(opener.stream) {
                let stream = opener.stream;
                let reason = "the capture thread stopped".into();
                let event = LoopbackEvent::StreamFailed { stream, reason };
                self.engine.handle(event, Instant::now());
            }
        }
        *self.shared.device() = self.engine.device();
    }

    /// Replaces the opener of this role. The old one closes its stream then.
    fn open(&mut self, stream: StreamId) {
        let opener = if Arc::strong_count(&self.threads) > MOST_OPENERS {
            Err(OpenError::Failed("Windows does not answer".into()))
        } else {
            // A start that is refused must say why, so no other device stands in.
            let failures = self.engine.failures(stream.role);
            let failures = if self.starting { 0 } else { failures };
            let source = (self.source)(stream.role);
            let thread = Arc::clone(&self.threads);
            Opener::start(source, stream, failures, self.new_events.clone(), thread)
        };
        match opener {
            Ok(opener) => match stream.role {
                Role::Default => self.default = Some(opener),
                Role::Communications => self.communications = Some(opener),
            },
            Err(error) => {
                let event = LoopbackEvent::OpenFailed { stream, error };
                self.engine.handle(event, Instant::now());
            }
        }
    }

    fn startup_outcome(&self, missing: MissingDevice) -> Option<Result<(), OpenError>> {
        if missing == MissingDevice::WaitForOne {
            return Some(Ok(()));
        }
        match self.engine.phase() {
            Phase::Running { .. } => Some(Ok(())),
            Phase::WithoutDevice { .. } => Some(Err(OpenError::NoOutputDevice)),
            _ if self.engine.has_given_up() => {
                Some(Err(OpenError::Failed(self.engine.last_failure().into())))
            }
            _ => None,
        }
    }
}

/// The thread of one stream. Drop it to close the stream.
struct Opener {
    stream: StreamId,
    thread: JoinHandle<()>,
    _in_use: Sender<()>,
}

impl Opener {
    fn start<S: LoopbackSource>(
        mut source: S,
        stream: StreamId,
        failures: u32,
        events: Sender<LoopbackEvent>,
        counted: Arc<()>,
    ) -> Result<Self, OpenError> {
        let (in_use, closing) = bounded(0);
        let thread = spawn("minutes-loopback-open", move || {
            let _counted = counted;
            let mut capture = match source.open(stream, failures, events.clone()) {
                Ok((capture, device)) => {
                    let _ = events.send(LoopbackEvent::Opened { stream, device });
                    capture
                }
                Err(error) => {
                    if error != OpenError::NoOutputDevice {
                        tracing::debug!(?stream, failures, ?error, "no loopback stream");
                    }
                    let _ = events.send(LoopbackEvent::OpenFailed { stream, error });
                    return;
                }
            };
            while closing.recv_timeout(ROUTE_CHECK) == Err(RecvTimeoutError::Timeout) {
                if !source.is_current(&mut capture) {
                    let reason = "the output device changed".into();
                    let _ = events.send(LoopbackEvent::StreamFailed { stream, reason });
                }
            }
        })?;
        Ok(Self {
            stream,
            thread,
            _in_use: in_use,
        })
    }
}

fn spawn(name: &str, body: impl FnOnce() + Send + 'static) -> Result<JoinHandle<()>, OpenError> {
    std::thread::Builder::new()
        .name(name.into())
        .spawn(body)
        .map_err(|error| OpenError::Failed(format!("could not start a thread: {error}")))
}

#[cfg(test)]
#[path = "worker_tests.rs"]
mod tests;
