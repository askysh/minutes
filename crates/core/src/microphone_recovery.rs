//! Keeps one side of a recording alive while devices come and go.
//!
//! A Bluetooth headset that is switched off takes its microphone with it, and it
//! can come back a second later or never. The rest of the recording goes on all that
//! time, so nothing here waits: each question to the system runs on another thread.
//!
//! A microphone that opens does not work for that reason alone. It can fall silent or
//! die at once, again and again. So it must prove itself: failures are forgotten only
//! after some seconds of audio, and a microphone that works is given up for a better
//! one only when that one has sent audio for a moment.
//!
//! The call side of a macOS call uses the same code. It is a "microphone" here.

pub(crate) use crate::background_open::stand_in;
use crate::background_open::BackgroundOpen;
#[cfg(test)]
use crate::background_open::HANGS;
use crate::error::CaptureError;
use chrono::{DateTime, Local};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Pause between two attempts while no microphone works.
const RETRY: Duration = Duration::from_millis(250);

/// Pause between two attempts to move away from a microphone that works. It doubles
/// each time that the better one does not last, because each attempt switches a
/// Bluetooth headset to its low sound quality and back.
const MOVE_RETRY: Duration = Duration::from_secs(2);
const SLOWEST_MOVE_RETRY: Duration = Duration::from_secs(16);

/// How often the microphone in use is compared with the one that the system prefers. Each
/// question needs a thread. The old one still works, so there is no hurry.
const ROUTE_CHECK: Duration = Duration::from_secs(2);

/// The same for the output of macOS. The tap of the old output can go on with zeros, so
/// each moment until the change is lost audio.
const OUTPUT_CHECK: Duration = Duration::from_millis(500);

/// A microphone always sends packets, also while nobody speaks.
const NO_AUDIO: Duration = Duration::from_secs(2);

/// No device buffer holds this much, so a longer break is lost audio, and the files get
/// silence for it. A shorter one is jitter.
pub(crate) const BREAK: Duration = Duration::from_millis(400);

/// The first packet of a Bluetooth headset can take several seconds.
pub(crate) const NO_FIRST_AUDIO: Duration = Duration::from_secs(10);

/// A microphone that has sent audio for this long works.
const PROVEN: Duration = Duration::from_secs(5);

/// A better microphone sends audio for this long before it replaces one that works.
const TRIAL: Duration = Duration::from_millis(700);

/// The wanted microphone gets this many attempts before another one stands in.
pub(crate) const PATIENCE: u32 = 2;

/// The part of a recording that a source gives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(feature = "streaming"), allow(dead_code))]
pub(crate) enum Side {
    /// Your side of a call.
    Microphone,
    /// All of a recording that has no call side.
    OnlyMicrophone,
    Call,
}

impl Side {
    fn tag(self) -> &'static str {
        match self {
            Self::Microphone | Self::OnlyMicrophone => "microphone",
            Self::Call => "call",
        }
    }

    fn report_lost(self, name: &str, failed: bool) {
        let (step, message) = match self {
            Self::Microphone => ("microphone_lost", format!("The microphone \"{name}\" stopped. Your side is silent until a microphone works again.")),
            Self::OnlyMicrophone => ("microphone_lost", format!("The microphone \"{name}\" stopped. The recording continues, and it is silent until a microphone works again.")),
            Self::Call => {
                let reason = if failed { "the device failed" } else { "no audio arrives" };
                ("system_audio_interrupted", format!("System audio capture was interrupted ({reason}). Reconnecting. The recording continues."))
            }
        };
        crate::capture::report_capture("warn", step, &message);
    }

    fn report_opened(self, name: &str) {
        let (step, message) = match self {
            Self::Microphone => (
                "microphone_opened",
                format!("Your side is now recorded from \"{name}\"."),
            ),
            Self::OnlyMicrophone => (
                "microphone_opened",
                format!("The recording now uses \"{name}\"."),
            ),
            Self::Call => (
                "system_audio_route_changed",
                format!("System audio capture now follows \"{name}\"."),
            ),
        };
        crate::capture::report_capture("info", step, &message);
    }
}

/// Writes down that one side of a recording is missing between two times. An app can
/// read these entries from the log file, and compare them with its start time.
///
/// `stand_in` names a device that was recorded for a part of that time, although the
/// call may have played on another one. Then the side is not always silent.
pub(crate) fn log_lost_part(
    side: Side,
    from: DateTime<Local>,
    to: DateTime<Local>,
    stand_in: Option<&str>,
) {
    let seconds = (to - from).num_milliseconds() as f64 / 1000.0;
    if seconds < 0.1 {
        return; // less than one chunk
    }
    let tag = side.tag();
    let part = match side {
        Side::OnlyMicrophone => "recording".into(),
        _ => format!("{tag} side of the recording"),
    };
    let message = match stand_in {
        None => format!("The {part} is silent for {seconds:.1} seconds."),
        Some(device) => format!(
            "The {part} may be missing for {seconds:.1} seconds. \"{device}\" was recorded in place of the default device."
        ),
    };
    crate::logging::append_log(&serde_json::json!({
        "ts": Local::now().to_rfc3339(),
        "level": "warn",
        "step": "recording_part_lost",
        "side": tag,
        "from": from.to_rfc3339(),
        "to": to.to_rfc3339(),
        "seconds": seconds,
        "stand_in": stand_in,
        "message": message,
    }))
    .ok();
}

/// Silence that a file has in place of lost audio: when it begins, and its length.
pub(crate) type Silence = (Instant, Duration);

/// The time of day at `at`, which is not later than `now`.
fn time_of_day(at: Instant, now: Instant) -> DateTime<Local> {
    Local::now() - now.saturating_duration_since(at)
}

/// A microphone that is recorded.
pub(crate) trait Microphone: Send + 'static {
    fn has_error(&self) -> bool;
    /// The packets that arrived until now.
    fn packets(&self) -> u64;
    fn id(&self) -> Option<&cpal::DeviceId>;
    fn name(&self) -> &str;
    /// It sends nothing now, and that is no fault.
    fn rests(&self) -> bool {
        false
    }
    /// When the first audio was captured, if the microphone knows it.
    fn first_audio(&self) -> Option<Instant> {
        None
    }
}

/// Where microphones come from. The tests use a source with no audio hardware.
pub(crate) trait MicrophoneSource: Send + Sync + 'static {
    type Microphone: Microphone;

    /// The device that the recording should use now, if there is one.
    fn preferred(&self) -> Option<cpal::DeviceId>;

    fn side(&self) -> Side;

    /// Opens a microphone and waits for its first audio. The audio is cut into
    /// chunks that begin at `origin` plus whole chunks.
    fn open(&self, attempt: u32, origin: Instant) -> Result<Self::Microphone, CaptureError>;
}

/// A better microphone that must show that it works.
struct Candidate<M> {
    microphone: M,
    since: Instant,
    packets: u64,
    opened_for: Instant,
}

pub(crate) struct MicrophoneRecovery<S: MicrophoneSource> {
    source: Arc<S>,
    /// Opens microphones, each with the origin that it was opened for.
    opening: BackgroundOpen<(S::Microphone, Instant)>,
    candidate: Option<Candidate<S::Microphone>>,
    move_retry: Duration,
    /// Asks for the device that the system prefers.
    asking: BackgroundOpen<Option<cpal::DeviceId>>,
    preferred: Option<cpal::DeviceId>,
    /// The packets of the microphone in use, and when their number last changed.
    heard: (u64, Instant),
    /// When the device in use last sent nothing without a fault.
    rested: Option<Instant>,
    opened: Instant,
    proven: bool,
    /// The device in use took the place of another one, or of none.
    changed: bool,
    came_back: bool,
    /// The origin at the last poll.
    origin: Option<Instant>,
    polled: Instant,
    /// The time of day at the last poll. Not every clock counts the sleep of the computer.
    awake_at: DateTime<Local>,
    lost_since: Option<DateTime<Local>>,
    last_error: String,
}

impl<S: MicrophoneSource> MicrophoneRecovery<S> {
    pub(crate) fn new(source: S, now: Instant) -> Self {
        Self {
            source: Arc::new(source),
            opening: BackgroundOpen::new(),
            candidate: None,
            move_retry: MOVE_RETRY,
            asking: BackgroundOpen::new(),
            preferred: None,
            heard: (0, now),
            rested: None,
            opened: now,
            proven: false,
            changed: false,
            came_back: false,
            origin: None,
            polled: now,
            awake_at: Local::now(),
            lost_since: None,
            last_error: String::new(),
        }
    }

    /// Takes a dead microphone out of `current`, or puts a better one in. Returns
    /// the one it had before when it changed. Call this many times per second.
    ///
    /// `origin` is the time of the first sample of the other side. It stays the same for
    /// the whole recording, except that it moves forward by the time that the computer
    /// slept. A microphone that was opened for another origin is not used.
    pub(crate) fn poll(
        &mut self,
        current: &mut Option<S::Microphone>,
        origin: Instant,
        now: Instant,
    ) -> Option<Option<S::Microphone>> {
        self.ask_for_the_preferred_device(now);
        self.leave_out_the_sleep();
        // The origin moves when the computer slept. Audio from before has no place then.
        let stale = |candidate: &mut Candidate<_>| candidate.opened_for != origin;
        if let Some(candidate) = self.candidate.take_if(stale) {
            self.close(candidate.microphone);
            self.opening.start_over();
        }
        let slept = self
            .origin
            .replace(origin)
            .is_some_and(|last| last != origin);
        if slept && current.is_some() {
            self.opening.start_over();
            self.asking.start_over();
            self.lost_since = Some(Local::now());
            return Some(current.take());
        }
        if let Some(microphone) = current {
            if self.is_dead(microphone, now) {
                self.count_the_loss(microphone, now);
                // A better one can be there already.
                if let Some(next) = self.candidate.take() {
                    if !next.microphone.has_error() {
                        return self.adopt(next.microphone, current, now);
                    }
                    self.close(next.microphone);
                }
                return Some(current.take());
            }
            if !self.proven && now.saturating_duration_since(self.opened) >= PROVEN {
                self.proven = true;
                self.came_back = self.changed;
                // This says nothing about the wanted one, if another stands in for it.
                if self.is_wanted(microphone) {
                    self.opening.start_over();
                    self.move_retry = MOVE_RETRY;
                }
            }
        }

        // While a microphone works, only a better one is of interest.
        let better = current.as_ref().map(|microphone| {
            let preferred = self.preferred.as_ref();
            preferred.is_some_and(|preferred| microphone.id() != Some(preferred))
        });
        if let Some(candidate) = self.candidate.take() {
            return self.judge(candidate, better == Some(true), current, now);
        }
        let retry = match better {
            Some(better) => better.then_some(self.move_retry),
            None => Some(RETRY),
        };
        let source = Arc::clone(&self.source);
        let result = self.opening.poll(now, retry, |failures| {
            let attempt = if better.is_some() { 0 } else { failures };
            move || Ok((source.open(attempt, origin)?, origin))
        })?;
        match result {
            Ok((microphone, opened_for)) if opened_for != origin => {
                self.close(microphone);
                self.opening.start_over();
                None
            }
            Ok((microphone, _)) => match (better, current.as_ref()) {
                (None, _) => self.adopt(microphone, current, now),
                (Some(true), Some(old)) if old.id() != microphone.id() => {
                    self.candidate = Some(Candidate {
                        packets: microphone.packets(),
                        microphone,
                        since: now,
                        opened_for: origin,
                    });
                    None
                }
                _ => {
                    self.close(microphone);
                    None
                }
            },
            Err(error) => {
                // The same error can come back four times per second.
                let error = error.to_string();
                tracing::debug!(%error, "no audio device");
                if error != self.last_error {
                    let side = self.source.side().tag();
                    tracing::warn!(%error, side, "the audio device is not available yet");
                    self.last_error = error;
                }
                None
            }
        }
    }

    /// Whether a new device has proven since the last call that it works. One that only
    /// opens can fail again and again.
    pub(crate) fn has_come_back(&mut self) -> bool {
        std::mem::take(&mut self.came_back)
    }

    /// Whether the last device is new and did not have the time yet to prove that it works.
    pub(crate) fn is_on_trial(&self) -> bool {
        self.changed && !self.proven
    }

    /// Closes a device that is not in use any more. That can take half a second with a
    /// Bluetooth microphone, and it can hang, so nothing waits for it.
    pub(crate) fn close<T: Send + 'static>(&self, device: T) {
        self.opening.close(device);
    }

    fn ask_for_the_preferred_device(&mut self, now: Instant) {
        let source = Arc::clone(&self.source);
        let pause = match source.side() {
            Side::Call => OUTPUT_CHECK,
            Side::Microphone | Side::OnlyMicrophone => ROUTE_CHECK,
        };
        let answer = self
            .asking
            .poll(now, Some(pause), |_| move || Ok(source.preferred()));
        let Some(Ok(preferred)) = answer else {
            return;
        };
        if preferred != self.preferred {
            // What was learned about the old device says nothing about this one.
            self.preferred = preferred;
            self.move_retry = MOVE_RETRY;
            self.opening.start_over();
        }
    }

    /// Whether a better microphone may replace the one in use.
    fn judge(
        &mut self,
        candidate: Candidate<S::Microphone>,
        wanted: bool,
        current: &mut Option<S::Microphone>,
        now: Instant,
    ) -> Option<Option<S::Microphone>> {
        let microphone = &candidate.microphone;
        let failed = microphone.has_error();
        let sends = microphone.packets() > candidate.packets || microphone.rests();
        if wanted && !failed && now.saturating_duration_since(candidate.since) < TRIAL {
            self.candidate = Some(candidate);
            return None;
        }
        if wanted && !failed && sends {
            return self.adopt(candidate.microphone, current, now);
        }
        self.close(candidate.microphone);
        if wanted {
            self.move_later(now);
        }
        None
    }

    fn move_later(&mut self, now: Instant) {
        self.move_retry = (self.move_retry * 2).min(SLOWEST_MOVE_RETRY);
        self.opening.failed_with(self.opening.failures(), now);
    }

    fn adopt(
        &mut self,
        microphone: S::Microphone,
        current: &mut Option<S::Microphone>,
        now: Instant,
    ) -> Option<Option<S::Microphone>> {
        self.source.side().report_opened(microphone.name());
        // The one before can stop at the moment when a better one appears.
        let last_audio = self.heard.1;
        if current.is_some() && now.saturating_duration_since(last_audio) >= BREAK {
            self.lost_since
                .get_or_insert_with(|| time_of_day(last_audio, now));
        }
        self.heard = (0, now);
        self.opened = now;
        self.proven = false;
        self.changed = true;
        self.last_error.clear();
        self.end_lost_part(microphone.first_audio().unwrap_or(now), now);
        Some(current.replace(microphone))
    }

    fn is_dead(&mut self, microphone: &S::Microphone, now: Instant) -> bool {
        let packets = microphone.packets();
        // Nothing arrives while the computer sleeps, and that is no fault.
        let slept = now.saturating_duration_since(self.polled) >= NO_AUDIO;
        let rests = packets == self.heard.0 && microphone.rests();
        if rests {
            self.rested = Some(now);
        }
        self.polled = now;
        if slept || rests || packets != self.heard.0 {
            self.heard = (packets, now);
        }
        let limit = if packets == 0 {
            NO_FIRST_AUDIO
        } else {
            NO_AUDIO
        };
        microphone.has_error() || now.saturating_duration_since(self.heard.1) >= limit
    }

    fn count_the_loss(&mut self, microphone: &S::Microphone, now: Instant) {
        let failed = microphone.has_error();
        self.source.side().report_lost(microphone.name(), failed);
        let last_audio = self.heard.1;
        self.lost_since = Some(time_of_day(last_audio, now));
        if self.proven {
            self.opening.start_over();
        } else {
            self.move_later(now);
            let wanted = self.is_wanted(microphone);
            // Silence takes two seconds to notice, so there is no second attempt for it.
            let mut failures = self.opening.failures() + 1;
            let other = wanted && (!failed || failures >= PATIENCE);
            // The wanted one and the others take turns.
            while stand_in(failures, PATIENCE).is_some() != other && (other || !wanted) {
                failures += 1;
            }
            self.opening.failed_with(failures, now);
        }
        // The system may prefer another device now.
        self.asking.start_over();
    }

    /// The recording does not have the time that the computer slept, so a lost part that
    /// goes on over it is two parts.
    fn leave_out_the_sleep(&mut self) {
        let now = Local::now();
        let before = std::mem::replace(&mut self.awake_at, now);
        let slept = (now - before).to_std().is_ok_and(|time| time >= NO_AUDIO);
        if let Some(from) = self.lost_since.take_if(|_| slept) {
            log_lost_part(self.source.side(), from, before, None);
            self.lost_since = Some(now);
        }
    }

    /// Writes down that a pause of the device in use has lost audio. Only what fills the
    /// files knows this, because audio that is late is not lost.
    pub(crate) fn log_silence(&self, (from, length): Silence) {
        let (now, end) = (Instant::now(), from + length);
        // Nothing was lost before the end of a rest, and less than this is its jitter.
        let rested = self.rested.filter(|rested| *rested > from);
        let from = rested.unwrap_or(from);
        let length = end.saturating_duration_since(from);
        if rested.is_none() || length >= BREAK {
            let from = time_of_day(from, now);
            log_lost_part(self.source.side(), from, from + length, None);
        }
    }

    fn is_wanted(&self, microphone: &S::Microphone) -> bool {
        self.preferred.is_none() || microphone.id() == self.preferred.as_ref()
    }

    fn end_lost_part(&mut self, at: Instant, now: Instant) {
        if let Some(from) = self.lost_since.take() {
            log_lost_part(self.source.side(), from, time_of_day(at, now), None);
        }
    }
}

/// The recording can end while no microphone works.
impl<S: MicrophoneSource> Drop for MicrophoneRecovery<S> {
    fn drop(&mut self) {
        if let Some(candidate) = self.candidate.take() {
            self.close(candidate.microphone);
        }
        if let Some(from) = self.lost_since.take() {
            log_lost_part(self.source.side(), from, Local::now(), None);
        }
    }
}

#[cfg(test)]
#[path = "microphone_recovery_tests.rs"]
mod tests;
