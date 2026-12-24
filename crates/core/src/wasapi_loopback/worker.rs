//! Runs the engine on three threads.
//!
//! The *pump* gives the mixer its chunks at an even pace. An *opener* per role
//! makes and drops streams. They are separate because opening an output can take
//! most of a second on Bluetooth, dropping one can as well, and cpal can wait for
//! Windows with no time limit. No other device may stall for any of that.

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

/// cpal reports a new default output at once, but it says nothing about the
/// communications device. This check finds that, and any change that fell between
/// two streams.
const ROUTE_CHECK: Duration = Duration::from_millis(500);

/// Opens the loopback streams of one role. The tests use a source with no audio hardware.
pub(crate) trait LoopbackSource: Send + 'static {
    /// Dropping it ends the capture.
    type Stream;

    /// Open the output to follow, and send its audio and errors to `events`.
    /// Returns the stream and the name of the device.
    fn open(
        &mut self,
        stream: StreamId,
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
    lost: AtomicBool,
    device: Mutex<Option<String>>,
}

impl LoopbackCapture {
    /// The first chunk begins at `origin`, and the time to open the device becomes
    /// silence. With `Refuse`, this returns when the first stream is open, or when
    /// none will be. With `WaitForOne`, it returns at once.
    pub(crate) fn start<S: LoopbackSource>(
        source: impl Fn(Role) -> S,
        sink: AudioSink,
        origin: Instant,
        missing: MissingDevice,
        report: impl Fn(&Notice) + Send + 'static,
    ) -> Result<Self, OpenError> {
        let engine = LoopbackEngine::new(origin, sink);
        let (events_tx, events) = unbounded();
        let (started, startup) = bounded(1);
        let shared = Arc::new(Shared::default());

        let default = Opener::start(source(Role::Default), events_tx.clone())?;
        let communications = Opener::start(source(Role::Communications), events_tx)?;
        let pump = Pump {
            engine,
            events,
            default,
            communications,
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

    /// Whether a thread of the capture died, so that only a new capture can help.
    /// A device that cannot be recorded does not count, because it is tried again.
    pub(crate) fn is_lost(&self) -> bool {
        self.shared.lost.load(Ordering::Acquire)
            || self.pump.as_ref().is_none_or(JoinHandle::is_finished)
    }

    /// The output device in use now, or `None` while Windows has none.
    pub(crate) fn device(&self) -> Option<String> {
        self.shared.device().clone()
    }
}

/// Drop invariant: no chunk is sent after this returns, and it returns at once.
/// The pump never blocks. The opener can be inside Windows, so it is left to
/// close its stream by itself.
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

struct Pump {
    engine: LoopbackEngine,
    events: Receiver<LoopbackEvent>,
    default: Opener,
    communications: Opener,
    shared: Arc<Shared>,
}

impl Pump {
    fn run(
        mut self,
        missing: MissingDevice,
        started: &Sender<Result<(), OpenError>>,
        report: &dyn Fn(&Notice),
    ) {
        let mut starting = true;
        while !self.shared.stop.load(Ordering::Acquire) {
            self.step();
            if starting {
                let Some(outcome) = self.startup_outcome(missing) else {
                    continue;
                };
                starting = false;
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
            let opener = match stream.role {
                Role::Default => &self.default,
                Role::Communications => &self.communications,
            };
            let _ = opener.streams.send(stream);
        }
        *self.shared.device() = self.engine.device();
        // With no opener, nothing can follow the next device change.
        if self.default.thread.is_finished() || self.communications.thread.is_finished() {
            self.shared.lost.store(true, Ordering::Release);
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

/// The thread that opens and closes the streams of one role.
struct Opener {
    streams: Sender<StreamId>,
    thread: JoinHandle<()>,
}

impl Opener {
    fn start<S: LoopbackSource>(
        source: S,
        events: Sender<LoopbackEvent>,
    ) -> Result<Self, OpenError> {
        let (streams, wanted) = unbounded();
        let thread = spawn("minutes-loopback-open", move || {
            Self::run(source, &wanted, &events);
        })?;
        Ok(Self { streams, thread })
    }

    /// Ends when the pump is gone, and closes the current stream then.
    fn run<S: LoopbackSource>(
        mut source: S,
        wanted: &Receiver<StreamId>,
        events: &Sender<LoopbackEvent>,
    ) {
        let mut current: Option<(StreamId, S::Stream)> = None;
        loop {
            match wanted.recv_timeout(ROUTE_CHECK) {
                Ok(stream) => {
                    let stream = wanted.try_iter().last().unwrap_or(stream);
                    let (capture, event) = match source.open(stream, events.clone()) {
                        Ok((capture, device)) => (
                            Some((stream, capture)),
                            LoopbackEvent::Opened { stream, device },
                        ),
                        Err(error) => (None, LoopbackEvent::OpenFailed { stream, error }),
                    };
                    let _ = events.send(event);
                    // Closing the old stream can be slow, so it comes last.
                    drop(std::mem::replace(&mut current, capture));
                }
                Err(RecvTimeoutError::Timeout) => {
                    let Some((stream, capture)) = &mut current else {
                        continue;
                    };
                    if !source.is_current(capture) {
                        let _ = events.send(LoopbackEvent::StreamFailed {
                            stream: *stream,
                            reason: "the output device changed".into(),
                        });
                    }
                }
                Err(RecvTimeoutError::Disconnected) => return,
            }
        }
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
