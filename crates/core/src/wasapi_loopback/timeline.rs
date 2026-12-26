//! Places loopback packets on the clock of the recording.
//!
//! The mixer in `capture.rs` places a chunk by its index, so every source must
//! hand over 100 ms of samples per 100 ms of time. A loopback stream does not do
//! that. A Bluetooth output sends no packets while nothing plays, a glitch can
//! lose several packets, and a change of output device leaves a hole. Counted
//! samples would then pull all later audio forward and away from the microphone.
//!
//! This type reads the capture time of each packet and writes silence for the
//! time in which no audio arrived. It has no Windows types, so its tests run on
//! every platform.

use crate::resample::BandLimitedResampler;
use std::time::{Duration, Instant};

const OUTPUT_RATE: i128 = 16_000;
const NANOS_PER_SECOND: i128 = 1_000_000_000;
const NANOS_PER_SAMPLE: u64 = 62_500;

/// A hole this long is lost or idle time. A shorter one is timestamp jitter:
/// filling at 2 ms made a steady stream worse in measurements. Packets are
/// normally 10 ms long.
const REAL_GAP: Duration = Duration::from_millis(40);

/// How long to wait for late packets before silence takes their place.
const SETTLE: Duration = Duration::from_millis(250);

/// Audio older than this can arrive after silence took its place. So it must be
/// shorter than `SETTLE`.
const OLDEST_CAPTURE: Duration = Duration::from_millis(200);

/// A device whose packets are too old for this long is always that late, and its
/// timestamps are corrected by that delay. A single late burst is not a delay.
const STEADY_DELAY: Duration = Duration::from_millis(200);

/// A capture time outside these limits is not believed at all. Windows can flag a
/// timestamp as wrong, but cpal does not pass the flag on. A Bluetooth headset
/// gives times up to 180 ms ahead for the first seconds after it wakes up.
const NEWEST_CAPTURE: Duration = Duration::from_millis(250);
const NONSENSE_AGE: Duration = Duration::from_secs(2);

/// The clock runs on while the computer sleeps, but nothing is recorded then.
/// The caller reports the time many times per second, so a longer silence from
/// the caller means sleep.
const ASLEEP: Duration = Duration::from_secs(10);

/// Mono audio from one capture callback.
pub(crate) struct LoopbackPacket {
    /// When the device played the first sample.
    pub captured_at: Instant,
    /// When the callback ran.
    pub received_at: Instant,
    pub sample_rate: u32,
    pub samples: Vec<f32>,
}

impl LoopbackPacket {
    fn length(&self) -> Duration {
        Duration::from_secs_f64(self.samples.len() as f64 / f64::from(self.sample_rate))
    }
}

/// Turns packets and the passing of time into an even 16 kHz mono signal.
pub(crate) struct LoopbackTimeline {
    origin: Instant,
    last_seen: Instant,
    /// Samples handed out since `origin`.
    written: i128,
    /// End of the audio or silence written last, in capture time.
    covered_until: Instant,
    /// Put the next packet exactly where its timestamp says.
    realign: bool,
    /// How much later than it says the current stream delivers its audio.
    delay: Duration,
    /// When the packets began to be too old.
    late_since: Option<Instant>,
    resampler: Option<(u32, BandLimitedResampler)>,
}

impl LoopbackTimeline {
    pub(crate) fn new(origin: Instant) -> Self {
        Self {
            origin,
            last_seen: origin,
            written: 0,
            covered_until: origin,
            realign: true,
            delay: Duration::ZERO,
            late_since: None,
            resampler: None,
        }
    }

    /// The time of the first sample. It moves forward by the time that the computer
    /// slept, because nothing is recorded then.
    pub(crate) fn origin(&self) -> Instant {
        self.origin
    }

    /// A second timeline on the same clock, for another device. It continues after
    /// `written` samples, so both can be summed sample by sample.
    pub(crate) fn fork_at(&self, written: u64) -> Self {
        let length = Duration::from_nanos(written * NANOS_PER_SAMPLE);
        Self {
            origin: self.origin,
            last_seen: self.last_seen,
            written: i128::from(written),
            covered_until: self.origin + length,
            realign: true,
            delay: Duration::ZERO,
            late_since: None,
            resampler: None,
        }
    }

    /// Append one packet to `out`, after silence for any time it skipped. Returns
    /// true for a gap in the middle of the sound, which is lost audio and no pause.
    pub(crate) fn push(&mut self, packet: &LoopbackPacket, out: &mut Vec<f32>) -> bool {
        if packet.sample_rate == 0 || packet.samples.is_empty() {
            return false;
        }
        self.follow_clock(packet.received_at);
        let captured_at = self.capture_time(packet);
        let jump = signed_nanos(captured_at, self.covered_until).unsigned_abs();
        let gap = !self.realign
            && signed_nanos(captured_at, self.covered_until) >= REAL_GAP.as_nanos() as i128;
        let mut samples = &packet.samples[..];
        // Compare with the packet before, not with the total. The device clock
        // and the computer clock drift apart, and that is not lost audio.
        if self.realign || jump >= REAL_GAP.as_nanos() {
            let missing = self.position(captured_at) - self.written;
            if missing > 0 {
                self.write_silence(missing, out);
            } else {
                // Only an overlap is written already. The rest is drift of the clocks,
                // and a later pause takes it up.
                let overlap = self.position(self.covered_until) - self.position(captured_at);
                samples = skip_written(samples, overlap.clamp(0, -missing), packet.sample_rate);
            }
            self.resampler = None;
            // Until a packet lands, the next one must be placed by time as well.
            self.realign = samples.is_empty();
        }
        self.write_audio(samples, packet.sample_rate, out);
        self.covered_until = self.covered_until.max(captured_at + packet.length());
        gap
    }

    /// Append silence for time that has passed with no packet.
    ///
    /// Give all packets that arrived before `now` to `push` first.
    pub(crate) fn advance(&mut self, now: Instant, out: &mut Vec<f32>) {
        self.follow_clock(now);
        let Some(settled) = now.checked_sub(SETTLE) else {
            return;
        };
        if settled <= self.covered_until {
            return;
        }
        self.write_silence(self.position(settled) - self.written, out);
        self.covered_until = settled;
        self.realign = true;
    }

    /// A new stream starts: place its first packet by time, however short the gap.
    pub(crate) fn realign(&mut self) {
        self.realign = true;
        self.delay = Duration::ZERO;
        self.late_since = None;
    }

    /// The capture time of a packet, corrected if the device is always late.
    fn capture_time(&mut self, packet: &LoopbackPacket) -> Instant {
        let now = packet.received_at;
        let age = now.checked_duration_since(packet.captured_at);
        let early = packet.captured_at.saturating_duration_since(now);
        if early > NEWEST_CAPTURE || age.is_some_and(|age| age > NONSENSE_AGE) {
            return now.checked_sub(packet.length()).unwrap_or(now);
        }
        let age = age.unwrap_or_default();
        if age + NEWEST_CAPTURE < self.delay {
            // The packets are on time again.
            self.realign();
        }
        if age.saturating_sub(self.delay) <= OLDEST_CAPTURE {
            self.late_since = None;
        } else if now.saturating_duration_since(*self.late_since.get_or_insert(now)) >= STEADY_DELAY
        {
            self.realign();
            self.delay = age.saturating_sub(packet.length());
        }
        packet.captured_at + self.delay
    }

    fn follow_clock(&mut self, now: Instant) {
        let unseen = now.saturating_duration_since(self.last_seen);
        if unseen >= ASLEEP {
            self.origin += unseen;
            self.covered_until += unseen;
        }
        self.last_seen = self.last_seen.max(now);
    }

    fn position(&self, at: Instant) -> i128 {
        (signed_nanos(at, self.origin) * OUTPUT_RATE).div_euclid(NANOS_PER_SECOND)
    }

    fn write_silence(&mut self, samples: i128, out: &mut Vec<f32>) {
        let samples = samples.max(0);
        out.resize(out.len() + samples as usize, 0.0);
        self.written += samples;
    }

    fn write_audio(&mut self, samples: &[f32], rate: u32, out: &mut Vec<f32>) {
        if !matches!(&self.resampler, Some((current, _)) if *current == rate) {
            self.resampler = Some((rate, BandLimitedResampler::new(rate)));
        }
        let Some((_, resampler)) = &mut self.resampler else {
            return;
        };
        let before = out.len();
        resampler.process(samples.iter().copied(), &mut [0.0; 1024], &mut |batch| {
            out.extend_from_slice(batch)
        });
        self.written += (out.len() - before) as i128;
    }
}

/// Average the channels of interleaved frames.
///
/// Call apps play in stereo. On a surround output only two channels carry the
/// call, so an average over all of them would make the other side too quiet.
pub(crate) fn mono_mix(mut samples: impl Iterator<Item = f32>, channels: usize) -> Vec<f32> {
    let loud_channels = channels.clamp(1, 2) as f32;
    let mut mono = Vec::with_capacity(samples.size_hint().0 / channels.max(1));
    while let Some(first) = samples.next() {
        let rest: f32 = samples.by_ref().take(channels.saturating_sub(1)).sum();
        mono.push((first + rest) / loud_channels);
    }
    mono
}

/// Drop the start of a packet whose place on the timeline is already written.
fn skip_written(samples: &[f32], overlap: i128, rate: u32) -> &[f32] {
    let overlap = overlap * i128::from(rate) / OUTPUT_RATE;
    &samples[(overlap as usize).min(samples.len())..]
}

fn signed_nanos(later: Instant, earlier: Instant) -> i128 {
    match later.checked_duration_since(earlier) {
        Some(forward) => forward.as_nanos() as i128,
        None => -(earlier.duration_since(later).as_nanos() as i128),
    }
}

#[cfg(test)]
#[path = "timeline_tests.rs"]
mod tests;
