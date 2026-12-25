//! Whether a part of the microphone track holds only the sound of the call.
//!
//! On loudspeakers the microphone hears the other person, and their words
//! come out under the user's name as well. The words alone do not prove that:
//! the user can say the same thing. The sound does. An echo is a copy of the
//! system track, late by the way through the air and the audio buffers, and
//! that delay does not change inside one line. So each part of the line that
//! can be heard must match the system track at one delay. A word of the user
//! has no match, and then the line stays.
//!
//! In a real call that was partly on loudspeakers, the weakest quarter of a
//! second of each echo line matched with 0.29 or more. Each other line had a
//! part that matched with 0.12 or less.
//!
//! The sound also proves the opposite. When most of the line has no match, it
//! is the user, who says the same words as the other person.

use crate::audio_budget::{
    AudioWorkBudget, StreamingMonoResampler, CANONICAL_SAMPLE_RATE, MAX_CANONICAL_SAMPLES,
};
use crate::error::TranscribeError;
use std::path::Path;

const RATE: usize = CANONICAL_SAMPLE_RATE as usize;

/// Each part of the line that is compared: 250 ms. A short word of the user
/// fills most of it.
const PART: usize = RATE / 4;

/// The longest delay of an echo: 500 ms. It must not be negative. When the
/// microphone is first, the other side sends the user's voice back, and the
/// microphone has the original.
const MAX_DELAY: usize = RATE / 2;

/// How far the delay can move from one part to the next: 1 ms. The clocks of
/// two devices are not equally fast.
const DELAY_STEP: usize = RATE / 1000;

/// The least match of a part, as a correlation from 0 to 1.
const MIN_MATCH: f32 = 0.25;

/// Parts more than this below the loudest part of the line are room noise.
const QUIET_DB: f32 = 20.0;

/// A line needs this many parts that can be heard: one second of sound.
const MIN_PARTS: usize = 4;

/// The longest line that is compared. Whisper writes lines of 30 s at most. A
/// longer one has an end that was taken from the next line, and that can be
/// an hour later.
const MAX_LINE_SECS: f64 = 120.0;

/// What the microphone holds in one line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Heard {
    /// Only the sound of the system track.
    Echo,
    /// Mostly sound that is not in the system track.
    User,
    /// The sound proves neither.
    Unsure,
}

/// The microphone samples of one line, and the system samples from
/// [`MAX_DELAY`] before it to its end.
pub(crate) struct LineSound {
    microphone: Vec<f32>,
    system: Vec<f32>,
}

impl LineSound {
    /// Read `start..end` seconds of both tracks. Only this part is read, so
    /// a long meeting does not need both tracks in memory. A line longer than
    /// [`MAX_LINE_SECS`] is not read, and proves nothing.
    pub(crate) fn read(
        voice: &Path,
        system: &Path,
        start: f64,
        end: f64,
    ) -> Result<Self, TranscribeError> {
        if end - start > MAX_LINE_SECS {
            return Ok(Self {
                microphone: Vec::new(),
                system: Vec::new(),
            });
        }
        let lead = MAX_DELAY as f64 / RATE as f64;
        let microphone = read_span(voice, start, end)?;
        let mut before = read_span(system, (start - lead).max(0.0), end)?;
        // At the start of a recording there is less system sound before the
        // line than the longest delay.
        let missing = (lead - start).max(0.0) * RATE as f64;
        before.splice(0..0, std::iter::repeat_n(0.0, missing.round() as usize));
        Ok(Self {
            microphone,
            system: before,
        })
    }

    /// Whose sound the microphone holds.
    pub(crate) fn heard(&self) -> Heard {
        let parts = self.audible_parts();
        if parts.len() < MIN_PARTS {
            return Heard::Unsure;
        }
        // The loudest parts give the delay. When one of them is the user, the
        // line is no echo, but a noise must not hide the delay of the rest.
        let mut loudest = parts.clone();
        loudest.sort_by(|a, b| self.level(*b).total_cmp(&self.level(*a)));
        let mut most = 0;
        for &part in loudest.iter().take(3) {
            most = most.max(self.matching_parts(&parts, self.delay_of(part)));
            if most == parts.len() {
                return Heard::Echo;
            }
        }
        if most * 2 < parts.len() {
            Heard::User
        } else {
            Heard::Unsure
        }
    }

    /// The start of each part that can be heard.
    fn audible_parts(&self) -> Vec<usize> {
        let starts = (0..self.microphone.len() / PART).map(|part| part * PART);
        let starts: Vec<usize> = starts.collect();
        let loudest = starts.iter().map(|&at| self.level(at)).fold(0.0, f32::max);
        let floor = loudest * 10f32.powf(-QUIET_DB / 20.0);
        starts
            .into_iter()
            .filter(|&at| self.level(at) > floor)
            .collect()
    }

    fn level(&self, at: usize) -> f32 {
        let part = &self.microphone[at..at + PART];
        dot(part, part).sqrt()
    }

    /// The delay at which the part at `at` matches the system sound best.
    fn delay_of(&self, at: usize) -> usize {
        let match_at = |delay: usize| self.match_at(at, delay);
        (0..=MAX_DELAY)
            .map(|delay| (delay, match_at(delay)))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map_or(0, |(delay, _)| delay)
    }

    /// How many parts are a copy of the system sound at about `delay`.
    fn matching_parts(&self, parts: &[usize], delay: usize) -> usize {
        // From the part that gave the delay the clocks drift both ways, so
        // the search starts at the first part with a wider look.
        let mut delay = delay;
        let mut reach = 4 * DELAY_STEP;
        let mut matching = 0;
        for &at in parts {
            let near = delay.saturating_sub(reach)..=(delay + reach).min(MAX_DELAY);
            let best = near
                .map(|delay| (delay, self.match_at(at, delay)))
                .max_by(|a, b| a.1.total_cmp(&b.1));
            if let Some((found, _)) = best.filter(|(_, matched)| *matched >= MIN_MATCH) {
                delay = found;
                reach = DELAY_STEP;
                matching += 1;
            }
        }
        matching
    }

    /// How much the part at `at` is a copy of the system sound `delay`
    /// samples before it, from 0 to 1. The sign does not count, because a
    /// loudspeaker can turn it.
    fn match_at(&self, at: usize, delay: usize) -> f32 {
        let from = at + MAX_DELAY - delay;
        let Some(system) = self.system.get(from..from + PART) else {
            return 0.0;
        };
        let microphone = &self.microphone[at..at + PART];
        let power = dot(microphone, microphone) * dot(system, system);
        if power <= f32::MIN_POSITIVE {
            return 0.0;
        }
        dot(microphone, system).abs() / power.sqrt()
    }
}

/// The sum of the products, in lanes that the compiler can put in vectors.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [0.0f32; 16];
    let (a, b) = (a.chunks_exact(16), b.chunks_exact(16));
    for (a, b) in a.zip(b) {
        for lane in 0..16 {
            lanes[lane] += a[lane] * b[lane];
        }
    }
    lanes.iter().sum()
}

/// `start..end` seconds of a WAV file as 16 kHz mono samples.
fn read_span(path: &Path, start: f64, end: f64) -> Result<Vec<f32>, TranscribeError> {
    let unreadable = |error: hound::Error| {
        TranscribeError::Io(std::io::Error::other(format!("track read failed: {error}")))
    };
    let mut reader = hound::WavReader::open(path).map_err(unreadable)?;
    let spec = reader.spec();
    let budget = AudioWorkBudget::new();
    budget.validate_stream(spec.sample_rate, spec.channels as usize)?;
    let frame = |secs: f64| (secs.max(0.0) * f64::from(spec.sample_rate)).round() as u32;
    let first = frame(start).min(reader.duration());
    let frames = frame(end).min(reader.duration()) - first;
    if frames == 0 {
        return Ok(Vec::new());
    }
    reader
        .seek(first)
        .map_err(|error| TranscribeError::Io(std::io::Error::other(error)))?;
    let channels = usize::from(spec.channels);
    let count = frames as usize * channels;
    let samples: Result<Vec<f32>, _> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().take(count).collect(),
        hound::SampleFormat::Int => {
            let scale = 1.0 / (1i64 << (spec.bits_per_sample - 1)) as f32;
            let samples = reader.samples::<i32>().take(count);
            samples
                .map(|sample| sample.map(|sample| sample as f32 * scale))
                .collect()
        }
    };
    let samples = samples.map_err(unreadable)?;
    let mut mono = StreamingMonoResampler::new(
        spec.sample_rate,
        CANONICAL_SAMPLE_RATE,
        budget,
        MAX_CANONICAL_SAMPLES,
    )?;
    for frame in samples.chunks_exact(channels) {
        mono.push_mono_sample(frame.iter().sum::<f32>() / channels as f32)?;
    }
    Ok(mono.finish()?)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Something like speech: noise that comes and goes in syllables.
    fn talk(seed: u32, secs: f64) -> Vec<f32> {
        let mut state = seed.wrapping_mul(2_654_435_761) | 1;
        let mut low = 0.0f32;
        (0..(secs * RATE as f64) as usize)
            .map(|n| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                low = 0.7 * low + 0.3 * (state as f32 / u32::MAX as f32 - 0.5);
                let syllable = (n as f32 / RATE as f32 * 9.0 + seed as f32).sin();
                low * (0.35 + 0.3 * syllable)
            })
            .collect()
    }

    fn add(to: &mut [f32], what: &[f32], at: usize, gain: f32) {
        for (to, what) in to[at..].iter_mut().zip(what) {
            *to += what * gain;
        }
    }

    /// The system track from `MAX_DELAY` before the line, and a microphone
    /// that hears it `delay` later, with room noise.
    fn echo(delay: usize) -> LineSound {
        let system = talk(3, 5.5);
        let mut microphone = vec![0.0; system.len() - MAX_DELAY];
        add(&mut microphone, &system[MAX_DELAY - delay..], 0, 0.2);
        // A second way through the room.
        add(&mut microphone, &system[MAX_DELAY - delay - 90..], 0, 0.08);
        add(&mut microphone, &talk(77, 5.0), 0, 0.05);
        LineSound { microphone, system }
    }

    #[test]
    fn a_copy_of_the_system_sound_is_an_echo() {
        for delay in [0, 240, 3_200] {
            assert_eq!(echo(delay).heard(), Heard::Echo, "{delay}");
        }
    }

    #[test]
    fn sound_of_the_user_is_no_echo() {
        // The user speaks while the other person speaks.
        let mut line = echo(240);
        line.microphone = talk(9, 5.0);
        assert_eq!(line.heard(), Heard::User);
        // The user adds one short word to an echo, as loud as the echo.
        let mut line = echo(240);
        let quiet_part = 3 * RATE;
        line.microphone[quiet_part..quiet_part + RATE / 2].fill(0.0);
        line.system[MAX_DELAY + quiet_part - 240..][..RATE / 2].fill(0.0);
        assert_eq!(line.heard(), Heard::Echo);
        add(&mut line.microphone, &talk(9, 0.4), quiet_part, 0.2);
        assert_ne!(line.heard(), Heard::Echo);
        // The user speaks over the end of an echo, four times as loud.
        let mut line = echo(240);
        add(&mut line.microphone, &talk(9, 1.0), 4 * RATE, 0.8);
        assert_ne!(line.heard(), Heard::Echo);
    }

    #[test]
    fn the_user_coming_back_from_the_other_side_is_no_echo() {
        let microphone = talk(5, 5.0);
        let mut system = vec![0.0; microphone.len() + MAX_DELAY];
        add(&mut system, &microphone, MAX_DELAY + 1_800, 0.5);
        assert_eq!(LineSound { microphone, system }.heard(), Heard::User);
    }

    #[test]
    fn too_little_sound_proves_nothing() {
        let mut line = echo(240);
        line.microphone[RATE / 2..].fill(0.0);
        assert_eq!(line.heard(), Heard::Unsure);
        line.microphone.fill(0.0);
        assert_eq!(line.heard(), Heard::Unsure);
        line.microphone.clear();
        assert_eq!(line.heard(), Heard::Unsure);
    }

    #[test]
    fn a_span_is_read_from_tracks_with_other_formats() {
        let dir = tempfile::tempdir().unwrap();
        let write = |name: &str, rate: u32, channels: u16, delay_secs: f64| {
            let path = dir.path().join(name);
            let spec = hound::WavSpec {
                channels,
                sample_rate: rate,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            };
            let sound = talk(3, 8.0);
            let mut out = hound::WavWriter::create(&path, spec).unwrap();
            for n in 0..8 * rate as usize {
                let at = (n as f64 / f64::from(rate) - delay_secs) * RATE as f64;
                let sample = if at < 0.0 { 0.0 } else { sound[at as usize] };
                for _ in 0..channels {
                    out.write_sample((sample * 20_000.0) as i16).unwrap();
                }
            }
            out.finalize().unwrap();
            path
        };
        let voice = write("voice.wav", 16_000, 1, 0.03);
        let system = write("system.wav", 48_000, 2, 0.0);
        for (start, end) in [(0.0, 3.0), (0.2, 3.0), (4.0, 7.5), (5.0, 20.0)] {
            let line = LineSound::read(&voice, &system, start, end).unwrap();
            assert_eq!(line.heard(), Heard::Echo, "{start}..{end}");
        }
        // After the end of both tracks, and a line with an end that is an
        // hour away: the second one must not read an hour of sound.
        for (start, end) in [(9.0, 12.0), (0.0, 3_600.0)] {
            let line = LineSound::read(&voice, &system, start, end).unwrap();
            assert!(line.microphone.is_empty() && line.system.is_empty());
            assert_eq!(line.heard(), Heard::Unsure);
        }
        let gone = dir.path().join("gone.wav");
        assert!(LineSound::read(&voice, &gone, 0.0, 3.0).is_err());
    }
}
