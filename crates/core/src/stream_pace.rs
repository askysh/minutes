//! Finds out how much audio a stream lost when it paused.
//!
//! After a pause, the audio can be lost, or it is only late and arrives all at once. The
//! first packet does not say which. So the audio after a pause waits for half a second.
//! The packet that is the least late says how much is lost, and only for that much does
//! silence go into the recording. Nothing is written twice, at any length of the pause.
//!
//! All times are seconds on the clock of the recording.

use crate::microphone_recovery::BREAK;

const SETTLE: f64 = 0.5;

pub(crate) struct Pace {
    /// The clock minus the count at the least late packet of this second, and of the one
    /// before. The clock of a device is not exact, so older packets say nothing.
    offsets: [f64; 2],
    turned: f64,
    /// When the last packet came.
    heard: Option<f64>,
    waiting: Option<Waiting>,
}

/// A stream after a pause, or a new one.
struct Waiting {
    offset: f64,
    since: f64,
    /// The offset at `since`. Late audio can arrive in many small steps.
    offset_then: f64,
    /// When the last audio before the pause came.
    after: Option<f64>,
}

impl Default for Pace {
    fn default() -> Self {
        Self {
            offsets: [f64::INFINITY; 2],
            turned: 0.0,
            heard: None,
            waiting: None,
        }
    }
}

impl Pace {
    #[cfg(feature = "streaming")]
    pub(crate) fn heard(&self) -> Option<f64> {
        self.heard
    }

    /// The clock minus the count, while nothing is lost.
    pub(crate) fn offset(&self) -> Option<f64> {
        let offset = self.offsets[0].min(self.offsets[1]);
        offset.is_finite().then_some(offset)
    }

    /// The count goes on from a known place at `at`.
    pub(crate) fn go_on(&mut self, offset: f64, at: f64) {
        self.offsets = [offset, f64::INFINITY];
        self.turned = at;
    }

    /// Whether the audio of `length` that came at `at` is the first one after a pause.
    pub(crate) fn paused(&self, at: f64, length: f64) -> bool {
        self.heard
            .is_some_and(|heard| at - heard - length >= BREAK.as_secs_f64())
    }

    /// The audio from now on waits.
    pub(crate) fn wait(&mut self, at: f64) {
        self.waiting = Some(Waiting {
            offset: f64::INFINITY,
            since: at,
            offset_then: f64::INFINITY,
            after: self.heard,
        });
    }

    pub(crate) fn is_waiting(&self) -> bool {
        self.waiting.is_some()
    }

    /// Audio came at `at`. `count` is the length of the stream up to its end.
    pub(crate) fn hear(&mut self, at: f64, count: f64) {
        let offset = at - count;
        self.heard = Some(self.heard.map_or(at, |heard| heard.max(at)));
        if let Some(waiting) = &mut self.waiting {
            // Late audio still arrives.
            if offset < waiting.offset_then - 0.05 {
                waiting.since = at;
                waiting.offset_then = offset;
            }
            waiting.offset = waiting.offset.min(offset);
            return;
        }
        if at - self.turned >= 1.0 {
            self.offsets = [f64::INFINITY, self.offsets[0]];
            self.turned = at;
        }
        self.offsets[0] = self.offsets[0].min(offset);
    }

    /// Whether the audio has waited long enough.
    pub(crate) fn is_settled(&self, now: f64) -> bool {
        let waiting = self.waiting.as_ref();
        waiting.is_some_and(|waiting| now - waiting.since >= SETTLE)
    }

    /// Ends the wait. Returns the clock minus the count after the pause, and when the
    /// pause began.
    pub(crate) fn settle(&mut self) -> Option<(f64, Option<f64>)> {
        let Waiting { offset, after, .. } = self.waiting.take()?;
        offset.is_finite().then_some((offset, after))
    }
}
