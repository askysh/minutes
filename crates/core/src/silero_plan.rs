//! Plans the decode groups of a meeting from Silero speech, for a whole source and for
//! one that still grows.
//!
//! Silero remembers what it heard. Run over a part of a recording, it gives other speech
//! ranges than over the whole of it, and then a span that a host transcribed while
//! recording does not have the groups of the final pass. So here the detector starts again
//! at fixed places, and each run depends only on the audio after its start:
//!
//! - After each group that is finished. This is the cut of that group, and a span may
//!   start or end there.
//! - After a chunk that ends 20 s or more after the start of the run. The open group goes
//!   on. Each look at a run hears it from its start again, so short runs keep the work low.
//! - After 20 s with no speech.
//!
//! A run is read only as far as later audio cannot change it. So the plan for the audio
//! until now is the beginning of the plan for the whole source, whatever the size of the
//! pieces in which the audio arrives. A span from one cut to another gets the same groups
//! when it is planned alone. The tests check both.
//!
//! What a recording knows until a restart is final. [`KeptPlan`] holds it, and the final
//! pass goes on from there when the audio before that place is the same.
//!
//! The chunks follow the rules that the whole-source pass had before: speech gets 200 ms on
//! each side, a pause under 800 ms does not end a chunk of up to 30 s, and speech with no
//! pause is split at 45 s.

use crate::decode_groups::{DecodeGroup, DecodePlan, KnownGroups, WHISPER_GROUP_TARGET_SAMPLES};
use crate::transcribe::{VAD_CLOSE_PAUSE_SAMPLES, VAD_MAX_CHUNK_SAMPLES};
use crate::transcript_checkpoint::{Hearing, KeptPlan, PcmDigest, PlannedSpan};

const RATE: usize = 16_000;

/// Audio kept on each side of a speech range, so soft onsets and trailing consonants are
/// not clipped.
const PAD: usize = RATE / 5;

/// Chunks are merged over short pauses up to this length, so that a natural pause ends a
/// chunk before the split at 45 s does.
const MERGE_MAX: usize = WHISPER_GROUP_TARGET_SAMPLES;

/// Where the next run starts after a chunk that ends with a pause. It is before the end of
/// the shortest pause that closes a chunk, so the padding of the next chunk fits.
const RESTART_AFTER: usize = VAD_CLOSE_PAUSE_SAMPLES - PAD;

/// A run ends at the first place for a restart after this time.
const LONG_RUN: usize = 20 * RATE;

/// The next run hears this much of the silence before it.
const LEAD_IN: usize = RATE;

/// Later audio changes nothing that is this far from the end of a run. Silero hides speech
/// of less than 250 ms, ends speech after 100 ms of silence and joins pauses under 200 ms.
const SETTLE: usize = RATE;

/// Speech that still goes on can end this much before the end that it has now.
const OPEN_END: usize = 3 * RATE / 10;

/// Each look at a run hears it from its start again. So a look that finds nothing new is
/// followed by the next one after this much more audio, or later when a group cannot be
/// full before.
const LOOK_EVERY: usize = 5 * RATE;

/// Finds speech in audio, from a fresh state on each call.
pub(crate) trait SpeechDetector {
    /// Speech ranges in samples, in order and not overlapping.
    fn speech(&mut self, samples: &[f32]) -> Result<Vec<(usize, usize)>, String>;
}

impl<F> SpeechDetector for F
where
    F: FnMut(&[f32]) -> Result<Vec<(usize, usize)>, String>,
{
    fn speech(&mut self, samples: &[f32]) -> Result<Vec<(usize, usize)>, String> {
        self(samples)
    }
}

/// A chunk whose end is known, and where a new run may start after it.
#[derive(Debug, PartialEq)]
struct Closed {
    chunk: (usize, usize),
    restart: usize,
}

/// What a run says about the audio that it heard. All positions are on the source clock.
#[derive(Debug, Default, PartialEq)]
struct Run {
    closed: Vec<Closed>,
    /// Speech that goes on, with the least length that it can have in the end.
    open: Option<(usize, usize)>,
    /// Nobody speaks for [`LONG_RUN`] after the last chunk.
    silent: bool,
}

/// How far a run can be read.
#[derive(Clone, Copy)]
struct Heard {
    start: usize,
    end: usize,
    /// The source ends at `end`.
    complete: bool,
}

impl Heard {
    fn is_settled(self, at: usize) -> bool {
        self.complete || at + SETTLE <= self.end
    }
}

fn read_run(heard: Heard, ranges: &[(usize, usize)]) -> Run {
    let mut run = Run::default();
    let mut current: Option<(usize, usize)> = None;
    // The place after the last chunk that is closed.
    let mut floor = heard.start;
    for &(start, end) in ranges {
        if !heard.is_settled(start) {
            break;
        }
        let settled = heard.is_settled(end);
        let least_end = if settled {
            end
        } else {
            end - OPEN_END.min(end)
        };
        if let Some((chunk_start, chunk_end)) = current {
            let pause = start - chunk_end;
            let restart = if pause >= VAD_CLOSE_PAUSE_SAMPLES {
                chunk_end + RESTART_AFTER
            } else if least_end + PAD > chunk_start + MERGE_MAX {
                chunk_end + pause / 2
            } else if settled {
                current = Some((chunk_start, end));
                continue;
            } else {
                run.open = current;
                return run;
            };
            run.closed.push(Closed {
                chunk: (chunk_start, (chunk_end + PAD).min(restart)),
                restart,
            });
            floor = restart;
        }
        if start >= floor + LONG_RUN {
            run.silent = true;
            return run;
        }
        let mut chunk_start = floor.max(start.saturating_sub(PAD));
        while (least_end + PAD).min(heard.end) > chunk_start + VAD_MAX_CHUNK_SAMPLES {
            let split = chunk_start + VAD_MAX_CHUNK_SAMPLES;
            run.closed.push(Closed {
                chunk: (chunk_start, split),
                restart: split,
            });
            chunk_start = split;
            floor = split;
        }
        if !settled {
            run.open = Some((chunk_start, least_end.max(chunk_start)));
            return run;
        }
        current = Some((chunk_start, end.max(chunk_start)));
    }
    match current {
        Some((chunk_start, chunk_end)) if heard.complete => {
            let end = (chunk_end + PAD).min(heard.end);
            if end > chunk_start {
                run.closed.push(Closed {
                    chunk: (chunk_start, end),
                    restart: heard.end,
                });
            }
        }
        Some((_, chunk_end)) if !heard.is_settled(chunk_end + VAD_CLOSE_PAUSE_SAMPLES) => {
            run.open = current;
        }
        Some((chunk_start, chunk_end)) => {
            let restart = chunk_end + RESTART_AFTER;
            run.closed.push(Closed {
                chunk: (chunk_start, chunk_end + PAD),
                restart,
            });
            run.silent = heard.is_settled(restart + LONG_RUN);
        }
        None => run.silent = !heard.complete && heard.is_settled(floor + LONG_RUN),
    }
    run
}

/// The groups that are known until now. The next run starts at `known.at`.
#[derive(Debug, Default)]
struct Progress {
    known: KnownGroups,
    /// The next look at the present run finds nothing new before it has this length.
    look_at: usize,
}

impl Progress {
    /// Starts the next run at `at`.
    fn restart(&mut self, at: usize, open_group: Option<DecodeGroup>, target: usize) {
        let size = open_group.as_ref().map_or(0, DecodeGroup::audio_samples);
        self.known.at = at;
        self.look_at = target.saturating_sub(size).max(LOOK_EVERY);
        self.known.open_group = open_group;
    }

    /// Takes what a run says, up to the place where the next run starts. When there is no
    /// such place yet, the run must hear more audio first.
    fn take(&mut self, run: Run, heard: Heard, target: usize) {
        let mut group = self.known.open_group.clone();
        let mut chunks = self.known.chunks;
        let mut cut = heard.start;
        let open = run.open.map(|chunk| Closed { chunk, restart: 0 });
        let closed = run.closed.len();
        for (index, next) in run.closed.into_iter().chain(open).enumerate() {
            let is_open = index == closed;
            if let Some(full) = group.take_if(|group| group.audio_samples_with(next.chunk) > target)
            {
                self.known.groups.push(full);
                self.known.cuts.push(cut);
                self.known.chunks = chunks;
                self.restart(cut, None, target);
                return;
            }
            if is_open {
                let size = match &group {
                    Some(group) => group.audio_samples_with(next.chunk),
                    None => next.chunk.1 - next.chunk.0,
                };
                self.wait_for(target.saturating_sub(size), heard);
                return;
            }
            group
                .get_or_insert_with(|| DecodeGroup { chunks: Vec::new() })
                .chunks
                .push(next.chunk);
            chunks += 1;
            cut = next.restart;
            if cut >= heard.start + LONG_RUN && cut < heard.end {
                self.known.chunks = chunks;
                self.restart(cut, group, target);
                return;
            }
        }
        if run.silent {
            let rest = cut + LONG_RUN - LEAD_IN;
            if group.is_none() {
                self.known.rests.push(rest);
            }
            self.known.chunks = chunks;
            self.restart(rest, group, target);
            return;
        }
        if heard.complete {
            if let Some(group) = group {
                self.known.groups.push(group);
                self.known.cuts.push(heard.end);
            }
            self.known.chunks = chunks;
            self.restart(heard.end, None, target);
            return;
        }
        let size = group.map_or(0, |group| group.audio_samples());
        self.wait_for(target.saturating_sub(size), heard);
    }

    /// A run that is read to its end without a cut hears at least `missing` more. The
    /// group needs so much to be full.
    fn wait_for(&mut self, missing: usize, heard: Heard) {
        self.look_at = heard.end - heard.start + missing.max(LOOK_EVERY);
    }

    /// Goes on with `audio`, which starts at `self.at`, until more audio is needed.
    fn advance(
        &mut self,
        detector: &mut impl SpeechDetector,
        audio: &[f32],
        complete: bool,
        target: usize,
    ) -> Result<(), String> {
        let first = self.known.at;
        let end = first + audio.len();
        while self.known.at < end {
            let rest = &audio[self.known.at - first..];
            if rest.len() < self.look_at && !complete {
                break;
            }
            let window = self.look_at.max(LONG_RUN) + LOOK_EVERY;
            let part = &rest[..rest.len().min(window)];
            let heard = Heard {
                start: self.known.at,
                end: self.known.at + part.len(),
                complete: complete && part.len() == rest.len(),
            };
            let ranges: Vec<_> = detector
                .speech(part)?
                .into_iter()
                .map(|(from, to)| (heard.start + from, heard.start + to))
                .collect();
            self.take(read_run(heard, &ranges), heard, target);
        }
        Ok(())
    }
}

/// The plan for complete audio: a whole source, or one span of it.
pub(crate) fn plan_complete(
    detector: &mut impl SpeechDetector,
    samples: &[f32],
    target: usize,
) -> Result<DecodePlan, String> {
    plan_from(KnownGroups::default(), detector, samples, target)
}

/// The plan for complete audio whose first groups are known.
pub(crate) fn plan_from(
    known: KnownGroups,
    detector: &mut impl SpeechDetector,
    samples: &[f32],
    target: usize,
) -> Result<DecodePlan, String> {
    let rest = &samples[known.at..];
    let mut progress = Progress { known, look_at: 0 };
    progress.advance(detector, rest, true, target)?;
    Ok(DecodePlan::from_planned(progress.known, samples.len()))
}

/// Plans a source that still grows. It keeps only the audio of the present run.
pub(crate) struct GrowingPlan<D> {
    detector: D,
    target: usize,
    progress: Progress,
    /// The audio from `progress.known.at`.
    audio: Vec<f32>,
    /// All audio before `audio`.
    planned: PcmDigest,
    /// The end of the last span, and how many cuts and rests are before it.
    given: usize,
    given_cuts: usize,
    given_rests: usize,
}

impl<D: SpeechDetector> GrowingPlan<D> {
    pub(crate) fn new(detector: D, target: usize) -> Self {
        Self {
            detector,
            target,
            progress: Progress::default(),
            audio: Vec::new(),
            planned: PcmDigest::default(),
            given: 0,
            given_cuts: 0,
            given_rests: 0,
        }
    }

    pub(crate) fn push(&mut self, samples: &[f32]) -> Result<Vec<PlannedSpan>, String> {
        self.audio.extend_from_slice(samples);
        let at = self.progress.known.at;
        self.progress
            .advance(&mut self.detector, &self.audio, false, self.target)?;
        let KnownGroups {
            at: next,
            cuts,
            rests,
            ..
        } = &self.progress.known;
        self.planned.update(&self.audio[..next - at]);
        self.audio.drain(..next - at);

        // One group ends at each cut, and a rest has silence before it.
        let new_cuts = cuts[self.given_cuts..].iter().map(|&cut| (cut, true));
        let new_rests = rests[self.given_rests..].iter().map(|&rest| (rest, false));
        let mut ends: Vec<_> = new_cuts.chain(new_rests).collect();
        (self.given_cuts, self.given_rests) = (cuts.len(), rests.len());
        ends.sort_unstable();
        let mut spans = Vec::new();
        for (end, has_speech) in ends {
            if end > self.given {
                spans.push(PlannedSpan {
                    range: self.given as u64..end as u64,
                    has_speech,
                });
                self.given = end;
            }
        }
        Ok(spans)
    }

    fn chunks(&self) -> usize {
        self.progress.known.chunks
    }
}

/// Plans a source that still grows in each way in which the final pass can still hear it.
///
/// Only the end of a recording says whether it is quiet, and whether Silero hears speech in
/// it at all ([`Hearing`]). So a plan for each possible answer grows, until the audio says
/// that the final pass will not need it.
pub(crate) struct GrowingSource<D> {
    plans: Vec<(Hearing, GrowingPlan<D>)>,
    peak: f32,
}

impl<D: SpeechDetector> GrowingSource<D> {
    /// `detector` gives a detector that hears in this way.
    pub(crate) fn new(
        mut detector: impl FnMut(Hearing) -> Result<D, String>,
        target: usize,
    ) -> Result<Self, String> {
        let plan = |hearing| Ok((hearing, GrowingPlan::new(detector(hearing)?, target)));
        Ok(Self {
            plans: Hearing::ALL
                .into_iter()
                .map(plan)
                .collect::<Result<_, String>>()?,
            peak: 0.0,
        })
    }

    /// The spans are those of [`Hearing::Normal`]. In a quiet source, or with speech that
    /// only the second try hears, the final pass takes none.
    pub(crate) fn push(&mut self, samples: &[f32]) -> Result<Vec<PlannedSpan>, String> {
        self.peak = peak(samples).max(self.peak);
        let quiet = is_quiet(self.peak);
        let mut enough_speech = Vec::new();
        let mut spans = Ok(Vec::new());
        self.plans.retain_mut(|(hearing, plan)| {
            if (hearing.is_quiet() && !quiet) || enough_speech.contains(hearing) {
                return false;
            }
            let new = plan.push(samples);
            if plan.chunks() >= ENOUGH_CHUNKS {
                enough_speech.extend(hearing.second_try());
            }
            match (hearing, new) {
                (Hearing::Normal, new) => {
                    spans = new;
                    true
                }
                (_, new) => new.is_ok(),
            }
        });
        spans
    }

    /// What is known now, for the final pass.
    pub(crate) fn kept(&self) -> impl Iterator<Item = (Hearing, KnownGroups, String)> + '_ {
        self.plans.iter().map(|(hearing, plan)| {
            let known = plan.progress.known.clone();
            (*hearing, known, plan.planned.clone().finish())
        })
    }
}

/// The plan of a whole source. `samples` are as recorded, before a quiet source is made
/// louder. `kept` are the plans of its recording, made by this planner.
pub(crate) fn plan_source<D: SpeechDetector>(
    mut detector: impl FnMut(Hearing) -> Result<D, String>,
    samples: &[f32],
    kept: &[&KeptPlan],
    target: usize,
) -> Result<DecodePlan, String> {
    let first = if is_quiet(peak(samples)) {
        Hearing::Quiet
    } else {
        Hearing::Normal
    };
    let mut plan_with = |hearing| {
        let mut detector = detector(hearing)?;
        let known = kept
            .iter()
            .find_map(|plan| plan.known_groups(hearing, samples));
        tracing::info!(
            ?hearing,
            known_secs = known.map_or(0, |known| known.at / RATE),
            secs = samples.len() / RATE,
            "planning a source with Silero"
        );
        let Some(known) = known else {
            return plan_complete(&mut detector, samples, target);
        };
        let plan = plan_from(known.clone(), &mut detector, samples, target)?;
        // A wrong plan would lose words with no error, so the tests and each developer
        // build check it.
        #[cfg(debug_assertions)]
        assert_eq!(plan, plan_complete(&mut detector, samples, target)?);
        Ok::<_, String>(plan)
    };
    let plan = plan_with(first)?;
    if plan.chunk_count() >= ENOUGH_CHUNKS {
        return Ok(plan);
    }
    let second = first
        .second_try()
        .map_or(Ok(None), |hearing| plan_with(hearing).map(Some))?;
    Ok(second
        .filter(|second| second.chunk_count() > plan.chunk_count())
        .unwrap_or(plan))
}

/// With fewer chunks, the source is heard again with the low threshold.
const ENOUGH_CHUNKS: usize = 1;

fn peak(samples: &[f32]) -> f32 {
    samples.iter().map(|s| s.abs()).fold(0.0, f32::max)
}

/// Whether the loader makes a source with this peak louder.
fn is_quiet(peak: f32) -> bool {
    peak < crate::audio_budget::QUIET_THRESHOLD
}

#[cfg(test)]
#[path = "silero_plan_tests.rs"]
pub(crate) mod tests;
