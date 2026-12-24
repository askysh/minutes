//! Keeps the microphone of a call recording alive while devices come and go.
//!
//! A Bluetooth headset that is switched off takes its microphone with it, and it
//! can come back a second later or never. The call side keeps recording all that
//! time, so nothing here waits: each attempt to open a microphone runs on a new
//! thread, and there is no limit on how often.

use crate::error::CaptureError;
use chrono::{DateTime, Local};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Pause between two attempts while no microphone works.
const RETRY: Duration = Duration::from_millis(250);

/// Pause between two attempts to move away from a microphone that works.
const MOVE_RETRY: Duration = Duration::from_secs(2);

/// How often the microphone in use is compared with the one that Windows prefers.
const ROUTE_CHECK: Duration = Duration::from_millis(500);

/// An attempt that takes longer hangs inside Windows, and the next one starts.
const HANGS: Duration = Duration::from_secs(5);

/// A microphone always sends packets, also while nobody speaks.
const NO_AUDIO: Duration = Duration::from_secs(2);

/// The first packet of a Bluetooth headset can take several seconds.
const NO_FIRST_AUDIO: Duration = Duration::from_secs(10);

/// The other device to open in this attempt, as an index that wraps around, or
/// `None` for the wanted device. The wanted one can need a moment to settle, so it
/// gets the first `patience` attempts, and then every second one.
pub(crate) fn stand_in(attempt: u32, patience: u32) -> Option<usize> {
    let late = attempt.checked_sub(patience)?;
    (late % 2 == 0).then_some(late as usize / 2)
}

/// Writes down that one side of a recording has no audio between two times. An app
/// can read these entries from the log file, and compare them with its start time.
pub(crate) fn log_lost_part(side: &str, from: DateTime<Local>) {
    let to = Local::now();
    let seconds = (to - from).num_milliseconds() as f64 / 1000.0;
    if seconds < 0.1 {
        return; // less than one chunk
    }
    crate::logging::append_log(&serde_json::json!({
        "ts": to.to_rfc3339(),
        "level": "warn",
        "step": "recording_part_lost",
        "side": side,
        "from": from.to_rfc3339(),
        "to": to.to_rfc3339(),
        "seconds": seconds,
        "message": format!("The {side} side of the recording is silent for {seconds:.1} seconds."),
    }))
    .ok();
}

/// A microphone that is recorded.
pub(crate) trait Microphone: Send + 'static {
    fn has_error(&self) -> bool;
    /// The packets that arrived until now.
    fn packets(&self) -> u64;
    fn id(&self) -> Option<&cpal::DeviceId>;
    fn name(&self) -> &str;
}

/// Where microphones come from. The tests use a source with no audio hardware.
pub(crate) trait MicrophoneSource: Send + Sync + 'static {
    type Microphone: Microphone;

    /// The device that the recording should use now, if there is one.
    fn preferred(&self) -> Option<cpal::DeviceId>;

    /// Opens a microphone and waits for its first audio. The audio is cut into
    /// chunks that begin at `origin` plus whole chunks.
    fn open(&self, attempt: u32, origin: Instant) -> Result<Self::Microphone, CaptureError>;
}

pub(crate) struct MicrophoneRecovery<S: MicrophoneSource> {
    source: Arc<S>,
    opening: BackgroundOpen<S::Microphone>,
    /// The packets of the microphone in use, and when their number last changed.
    heard: (u64, Instant),
    polled: Instant,
    route_checked: Instant,
    elsewhere: bool,
    lost_since: Option<DateTime<Local>>,
    last_error: String,
}

impl<S: MicrophoneSource> MicrophoneRecovery<S> {
    pub(crate) fn new(source: S, now: Instant) -> Self {
        Self {
            source: Arc::new(source),
            opening: BackgroundOpen::new(),
            heard: (0, now),
            polled: now,
            route_checked: now,
            elsewhere: false,
            lost_since: None,
            last_error: String::new(),
        }
    }

    /// Takes a dead microphone out of `current`, or puts a better one in. Returns
    /// the one it had before when it changed. Call this many times per second.
    pub(crate) fn poll(
        &mut self,
        current: &mut Option<S::Microphone>,
        origin: Instant,
        now: Instant,
    ) -> Option<Option<S::Microphone>> {
        if let Some(microphone) = current {
            if self.is_dead(microphone, now) {
                self.report("microphone_lost", &format!(
                    "The microphone \"{}\" stopped. Your side is silent until a microphone works again.",
                    microphone.name()
                ));
                self.lost_since = Some(Local::now());
                self.elsewhere = false;
                self.opening.start_over();
                return Some(current.take());
            }
            if now.saturating_duration_since(self.route_checked) >= ROUTE_CHECK {
                self.route_checked = now;
                let preferred = self.source.preferred();
                self.elsewhere =
                    preferred.is_some_and(|preferred| microphone.id() != Some(&preferred));
            }
        }

        // While a microphone works, only a better one is of interest.
        let (wanted, retry) = match current {
            Some(_) => (self.elsewhere, MOVE_RETRY),
            None => (true, RETRY),
        };
        let stay = current.is_some();
        let source = Arc::clone(&self.source);
        let result = self
            .opening
            .poll(now, wanted.then_some(retry), |failures| {
                let attempt = if stay { 0 } else { failures };
                move || source.open(attempt, origin)
            })?;
        match result {
            Ok(microphone) if wanted => {
                self.report(
                    "microphone_opened",
                    &format!("Your side is now recorded from \"{}\".", microphone.name()),
                );
                self.heard = (0, now);
                self.route_checked = now;
                self.elsewhere = false;
                self.end_lost_part();
                self.last_error.clear();
                Some(current.replace(microphone))
            }
            Ok(unwanted) => {
                drop_in_background(unwanted);
                None
            }
            Err(error) => {
                // The same error can come back four times per second.
                let error = error.to_string();
                tracing::debug!(%error, "no microphone");
                if error != self.last_error {
                    tracing::warn!(%error, "the microphone is not available yet");
                    self.last_error = error;
                }
                None
            }
        }
    }

    fn is_dead(&mut self, microphone: &S::Microphone, now: Instant) -> bool {
        let packets = microphone.packets();
        // Nothing arrives while the computer sleeps, and that is no fault.
        let slept = now.saturating_duration_since(self.polled) >= NO_AUDIO;
        self.polled = now;
        if slept || packets != self.heard.0 {
            self.heard = (packets, now);
        }
        let limit = if packets == 0 {
            NO_FIRST_AUDIO
        } else {
            NO_AUDIO
        };
        microphone.has_error() || now.saturating_duration_since(self.heard.1) >= limit
    }

    fn report(&self, step: &str, message: &str) {
        crate::capture::report_call_capture(step, message);
    }

    fn end_lost_part(&mut self) {
        if let Some(from) = self.lost_since.take() {
            log_lost_part("microphone", from);
        }
    }
}

/// The recording can end while no microphone works.
impl<S: MicrophoneSource> Drop for MicrophoneRecovery<S> {
    fn drop(&mut self) {
        self.end_lost_part();
    }
}

/// Closing a Bluetooth microphone can take half a second, and nothing may wait.
pub(crate) fn drop_in_background<T: Send + 'static>(resource: T) {
    std::thread::spawn(move || drop(resource));
}

/// Runs one attempt at a time, each on a new thread.
struct BackgroundOpen<T> {
    worker: Option<(JoinHandle<Result<T, CaptureError>>, Instant)>,
    ended: Option<Instant>,
    failures: u32,
}

impl<T: Send + 'static> BackgroundOpen<T> {
    fn new() -> Self {
        Self {
            worker: None,
            ended: None,
            failures: 0,
        }
    }

    /// The next attempt is due now, and it counts as the first one.
    fn start_over(&mut self) {
        self.ended = None;
        self.failures = 0;
    }

    /// Returns the result of a finished attempt. Starts the next one when `retry` is
    /// set and has passed. `open` gets the number of failures before this attempt.
    fn poll<F>(
        &mut self,
        now: Instant,
        retry: Option<Duration>,
        open: impl FnOnce(u32) -> F,
    ) -> Option<Result<T, CaptureError>>
    where
        F: FnOnce() -> Result<T, CaptureError> + Send + 'static,
    {
        if let Some((worker, _)) = self.worker.take_if(|(worker, _)| worker.is_finished()) {
            let result = worker.join().unwrap_or_else(|_| {
                Err(CaptureError::Io(std::io::Error::other(
                    "opening the microphone failed unexpectedly",
                )))
            });
            return Some(self.finish(result, now));
        }
        let hangs = |since: Instant| now.saturating_duration_since(since) >= HANGS;
        if self.worker.take_if(|(_, since)| hangs(*since)).is_some() {
            // The thread closes what it opens, if it ever returns.
            let error = std::io::Error::other("Windows does not answer");
            return Some(self.finish(Err(CaptureError::Io(error)), now));
        }
        let due = |retry| {
            self.ended
                .is_none_or(|ended| now.saturating_duration_since(ended) >= retry)
        };
        if self.worker.is_none() && retry.is_some_and(due) {
            let spawned = std::thread::Builder::new()
                .name("minutes-microphone-open".into())
                .spawn(open(self.failures));
            match spawned {
                Ok(worker) => self.worker = Some((worker, now)),
                Err(error) => return Some(self.finish(Err(CaptureError::Io(error)), now)),
            }
        }
        None
    }

    fn finish(&mut self, result: Result<T, CaptureError>, now: Instant) -> Result<T, CaptureError> {
        self.ended = Some(now);
        self.failures = if result.is_ok() { 0 } else { self.failures + 1 };
        result
    }
}

#[cfg(test)]
#[path = "microphone_recovery_tests.rs"]
mod tests;
