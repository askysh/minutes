//! Final ASR for independently captured sources. Conservatively suppress long,
//! near-verbatim microphone echoes contained in contemporaneous system speech.
//! When the times of two lines do not agree, the [sound](crate::echo_sound)
//! must prove the echo. When the sound is the user's own, the line stays, also
//! when words and times agree. Short or uncertain matches stay. Source
//! provenance is not a person's identity.

use crate::diarize::{CaptureSource, DiarizationResult, SpeakerSegment};
use crate::echo_sound::Heard;
use crate::transcribe::{FilterStats, TranscribeResult};
use crate::word_match::normalized_words;

#[derive(Debug, Clone)]
struct SourceLine {
    source: CaptureSource,
    timestamp: Option<String>,
    start: f64,
    end: f64,
    text: String,
}

#[derive(Debug, Clone)]
pub(crate) struct SourceTranscript {
    lines: Vec<SourceLine>,
}

fn source_label(source: CaptureSource) -> &'static str {
    match source {
        CaptureSource::Voice => "MICROPHONE",
        CaptureSource::System => "SYSTEM",
        _ => unreachable!("independent ASR accepts microphone and system only"),
    }
}

fn timestamp_seconds(timestamp: &str) -> Option<f64> {
    let mut total = 0.0;
    let mut count = 0;
    for component in timestamp.split(':') {
        let value = component.parse::<f64>().ok()?;
        if !value.is_finite() || value < 0.0 {
            return None;
        }
        total = total * 60.0 + value;
        count += 1;
    }
    (count == 2 || count == 3).then_some(total)
}

fn source_lines(source: CaptureSource, result: &TranscribeResult) -> Vec<SourceLine> {
    let mut last_start = 0.0_f64;
    let mut lines: Vec<_> = result
        .text
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            let timed = line.strip_prefix('[').and_then(|rest| rest.split_once(']'));
            let parsed = timed.and_then(|(ts, text)| {
                timestamp_seconds(ts).map(|start| (ts.to_string(), start, text.trim().to_string()))
            });
            let (timestamp, start, text) = match parsed {
                Some((ts, start, text)) => (Some(ts), start, text),
                None => (None, last_start, line.to_string()),
            };
            last_start = start;
            SourceLine {
                source,
                timestamp,
                start,
                end: start,
                text,
            }
        })
        .collect();
    // Some engines/chunked paths expose only timestamped text. Infer an end
    // from the next line in this source, never the competing source's onset.
    for index in 0..lines.len() {
        let next = lines
            .get(index + 1)
            .map(|line| line.start)
            .unwrap_or(result.stats.audio_duration_secs);
        lines[index].end = next.max(lines[index].start);
    }
    // Retain precise timings when the engine supplied the same cleaned text.
    // Match occurrences in order so repeated utterances are not conflated. A
    // line without a segment, such as a cleanup annotation, does not use one
    // up, so the lines after it keep their precise timings.
    let mut next = 0usize;
    for line in &mut lines {
        let Some(found) = result.segments[next..].iter().position(|segment| {
            segment.text.trim() == line.text
                && segment.start.is_finite()
                && segment.end.is_finite()
                && segment.start >= 0.0
                && segment.end >= segment.start
                && (segment.start - line.start).abs() < 1.0
        }) else {
            continue;
        };
        let segment = &result.segments[next + found];
        line.start = segment.start;
        line.end = segment.end;
        next += found + 1;
    }
    lines
}

#[derive(Clone, Copy, Default)]
struct EchoMatch {
    words: usize,
    first_window_index: usize,
    last_window_index: usize,
    start: f64,
    end: f64,
}

/// Word LCS with the span of the system lines that actually contributed words.
/// Keep only two rows: long utterances must not allocate a quadratic matrix.
fn echo_match(microphone: &[String], system: &[(&str, &SourceLine)]) -> EchoMatch {
    let mut previous = vec![EchoMatch::default(); system.len() + 1];
    let mut current = previous.clone();
    for word in microphone {
        for (index, (system_word, line)) in system.iter().enumerate() {
            current[index + 1] = if word == system_word {
                let diagonal = previous[index];
                EchoMatch {
                    words: diagonal.words + 1,
                    first_window_index: if diagonal.words == 0 {
                        index
                    } else {
                        diagonal.first_window_index
                    },
                    last_window_index: index,
                    start: if diagonal.words == 0 {
                        line.start
                    } else {
                        diagonal.start.min(line.start)
                    },
                    end: diagonal.end.max(line.end),
                }
            } else if previous[index + 1].words >= current[index].words {
                previous[index + 1]
            } else {
                current[index]
            };
        }
        std::mem::swap(&mut previous, &mut current);
    }
    previous[system.len()]
}

/// Whose sound the microphone holds from `start` to `end` seconds.
pub(crate) type Listen<'a> = &'a mut dyn FnMut(f64, f64) -> Heard;

/// Whether nearly all words of the microphone line are in the system speech.
fn near_verbatim(matched: &EchoMatch, microphone_words: usize) -> bool {
    matched.words as f64 / microphone_words as f64 >= 0.85 && microphone_words - matched.words <= 2
}

fn suppress_cross_source_echo(lines: &mut Vec<SourceLine>, listen: Listen) -> usize {
    const SLACK_SECS: f64 = 1.5;
    // The input is time-sorted. Untimed/invalid spans cannot establish echo.
    let system: Vec<_> = lines
        .iter()
        .filter(|line| {
            line.source == CaptureSource::System
                && line.timestamp.is_some()
                && line.start.is_finite()
                && line.end.is_finite()
                && line.end > line.start
        })
        .map(|line| (line, normalized_words(&line.text)))
        .collect();
    let mut remove = vec![false; lines.len()];
    for (index, line) in lines.iter().enumerate() {
        if line.source != CaptureSource::Voice
            || line.timestamp.is_none()
            || !line.start.is_finite()
            || !line.end.is_finite()
            || line.end <= line.start
        {
            continue;
        }
        let microphone = normalized_words(&line.text);
        if microphone.len() < 4 {
            continue;
        }
        let first = system.partition_point(|(system, _)| system.start < line.start - SLACK_SECS);
        let window: Vec<_> = system[first..]
            .iter()
            .take_while(|(system, _)| system.start <= line.end + SLACK_SECS)
            .flat_map(|(system, words)| words.iter().map(|word| (word.as_str(), *system)))
            .collect();
        let matched = echo_match(&microphone, &window);
        let matched_window_words = matched.last_window_index - matched.first_window_index + 1;
        // Use only matched lines for containment; unrelated nearby system
        // speech must not extend the span to swallow a later read-back.
        let in_time = near_verbatim(&matched, microphone.len())
            // An LCS scattered through a longer sentence is not near-verbatim
            // echo. The matched system span can be at most two words longer
            // than the microphone line.
            && matched_window_words <= microphone.len() + 2
            && line.start >= matched.start - SLACK_SECS
            && line.end <= matched.end + SLACK_SECS;
        if in_time {
            // The user can say the same words at once, such as a number that
            // is read back. Only the sound can tell that.
            remove[index] = listen(line.start, line.end) != Heard::User;
            continue;
        }
        // The start of a line can be seconds off, and one side can have words
        // that the other side does not. Then the words must be in any system
        // line that touches this one, and the sound must prove the echo.
        let window: Vec<_> = system
            .iter()
            .filter(|(system, _)| {
                system.end >= line.start - SLACK_SECS && system.start <= line.end + SLACK_SECS
            })
            .flat_map(|(system, words)| words.iter().map(|word| (word.as_str(), *system)))
            .collect();
        remove[index] = near_verbatim(&echo_match(&microphone, &window), microphone.len())
            && listen(line.start, line.end) == Heard::Echo;
    }
    let suppressed = remove.iter().filter(|&&remove| remove).count();
    let mut remove = remove.into_iter();
    lines.retain(|_| !remove.next().unwrap());
    suppressed
}

pub(crate) fn merge_sources(
    voice: TranscribeResult,
    system: TranscribeResult,
    cross_source_echo_suppression: bool,
    listen: Listen,
) -> (TranscribeResult, SourceTranscript) {
    let mut lines = source_lines(CaptureSource::Voice, &voice);
    lines.extend(source_lines(CaptureSource::System, &system));
    // Stable sort retains both utterances at equal starts, and subsecond
    // timings where available. Never flatten overlapping source utterances.
    lines.sort_by(|a, b| a.start.total_cmp(&b.start));
    let cross_source_echo_suppressed = if cross_source_echo_suppression {
        suppress_cross_source_echo(&mut lines, listen)
    } else {
        0
    };
    let final_words = if cross_source_echo_suppressed == 0 {
        voice.stats.final_words + system.stats.final_words
    } else {
        lines
            .iter()
            .map(|line| line.text.split_whitespace().count())
            .sum()
    };
    let sources = SourceTranscript { lines };
    let text = sources.render();
    let a = voice.stats;
    let b = system.stats;
    let stats = FilterStats {
        audio_duration_secs: a.audio_duration_secs.max(b.audio_duration_secs),
        samples_after_silence_strip: a.samples_after_silence_strip + b.samples_after_silence_strip,
        raw_segments: a.raw_segments + b.raw_segments,
        skipped_no_speech: a.skipped_no_speech + b.skipped_no_speech,
        after_no_speech_filter: a.after_no_speech_filter + b.after_no_speech_filter,
        after_dedup: a.after_dedup + b.after_dedup,
        after_interleaved: a.after_interleaved + b.after_interleaved,
        after_script_filter: a.after_script_filter + b.after_script_filter,
        after_noise_markers: a.after_noise_markers + b.after_noise_markers,
        after_trailing_trim: a.after_trailing_trim + b.after_trailing_trim,
        rescued_no_speech: a.rescued_no_speech + b.rescued_no_speech,
        final_words,
        cross_source_echo_suppressed,
        sherpa_fell_back_to_whisper: a.sherpa_fell_back_to_whisper || b.sherpa_fell_back_to_whisper,
        silero_found_no_speech: a.silero_found_no_speech && b.silero_found_no_speech,
        prompt_echo_dropped: a.prompt_echo_dropped + b.prompt_echo_dropped,
    };
    let detected_language = match (voice.detected_language, system.detected_language) {
        (Some(a), Some(b)) if a == b => Some(a),
        (Some(language), None) | (None, Some(language)) => Some(language),
        _ => None,
    };
    (
        TranscribeResult {
            text,
            stats,
            segments: vec![],
            acoustic_confidence: Vec::new(),
            detected_language,
        },
        sources,
    )
}

/// The voice of a line covers at least this share of it.
const MIN_LINE_COVERAGE: f64 = 0.5;
/// The voice of a line speaks at least this many times as long in it as the
/// next one. Two voices that are about equal leave the line without a voice.
const MIN_LEAD_OVER_NEXT_VOICE: f64 = 2.0;

/// The speaker label with the largest overlap with `line`, when it is clear.
///
/// The times of a line and the turns of the diarizer never agree exactly: the
/// diarizer leaves out breaths and short pauses, and the louder source takes
/// whole seconds. So a gap or a short piece of another voice is normal, and
/// only the shares count. Time marked UNKNOWN (two people at once, or a voice
/// that could not be told) counts as time of another voice.
///
/// With `voices_told_apart`, `SPEAKER_1` is system audio in which the diarizer
/// heard no voice. It is no person then, and it is no evidence.
fn voice_of_line<'a>(
    line: &SourceLine,
    segments: &'a [SpeakerSegment],
    voices_told_apart: bool,
) -> Option<&'a str> {
    let mut seconds: std::collections::BTreeMap<&str, f64> = std::collections::BTreeMap::new();
    for segment in segments {
        if !segment.start.is_finite() || !segment.end.is_finite() {
            continue;
        }
        let overlap = segment.end.min(line.end) - segment.start.max(line.start);
        if overlap > 0.0 {
            *seconds.entry(segment.speaker.as_str()).or_default() += overlap;
        }
    }
    let unknown = seconds.remove("UNKNOWN").unwrap_or_default();
    let (mut best, mut next) = (None, 0.0_f64);
    for (speaker, overlap) in seconds {
        let can_be_heard_here = match line.source {
            CaptureSource::Voice => speaker == "SPEAKER_0",
            CaptureSource::System => {
                speaker != "SPEAKER_0" && !(voices_told_apart && speaker == "SPEAKER_1")
            }
            _ => false,
        };
        if !can_be_heard_here {
            continue;
        }
        match best {
            Some((_, most)) if overlap <= most => next = next.max(overlap),
            _ => {
                next = best
                    .replace((speaker, overlap))
                    .map_or(0.0, |(_, most)| most)
            }
        }
    }
    let (speaker, overlap) = best?;
    (overlap >= MIN_LINE_COVERAGE * (line.end - line.start)
        && overlap >= MIN_LEAD_OVER_NEXT_VOICE * next.max(unknown))
    .then_some(speaker)
}

/// A joined line has at most this many words.
const MAX_JOINED_WORDS: usize = 30;
/// A joined line lasts at most this long, so its timestamp stays near each word.
const MAX_JOINED_SECS: f64 = 20.0;
/// A longer pause ends the line, also in the middle of a sentence. The next
/// person often starts after one, and the diarizer can miss that.
const MAX_JOINED_PAUSE_SECS: f64 = 0.3;

/// A line of the transcript with its final label.
struct LabelledLine {
    /// The person, when one was told. Only their lines are joined.
    speaker: Option<String>,
    source: CaptureSource,
    timestamp: Option<String>,
    start: f64,
    end: f64,
    /// The text, or the whole rendered line when there is no person.
    text: String,
}

impl LabelledLine {
    fn takes(&self, next: &LabelledLine) -> bool {
        let words = |line: &LabelledLine| line.text.split_whitespace().count();
        self.speaker.is_some()
            && self.speaker == next.speaker
            && self.source == next.source
            && !crate::diarize::closes_a_sentence(&self.text)
            && !crate::diarize::is_non_lexical_event_text(&self.text)
            && !crate::diarize::is_non_lexical_event_text(&next.text)
            && next.start - self.end <= MAX_JOINED_PAUSE_SECS
            && next.end - self.start <= MAX_JOINED_SECS
            && words(self) + words(next) <= MAX_JOINED_WORDS
    }

    fn render(&self) -> String {
        match (&self.speaker, &self.timestamp) {
            (Some(speaker), Some(ts)) => {
                format!(
                    "[{speaker} {ts}] [{}] {}\n",
                    source_label(self.source),
                    self.text
                )
            }
            _ => format!("{}\n", self.text),
        }
    }
}

/// Joins the lines of one person until a sentence ends. Whisper can cut a
/// sentence into lines of a few words. A line of the other source in between,
/// another label, or a line without a person ends the joined line.
fn join_open_sentences(lines: impl Iterator<Item = LabelledLine>) -> Vec<LabelledLine> {
    let mut joined: Vec<LabelledLine> = Vec::new();
    for line in lines {
        match joined.last_mut() {
            Some(last) if last.takes(&line) => {
                last.text.push(' ');
                last.text.push_str(&line.text);
                last.end = last.end.max(line.end);
            }
            _ => joined.push(line),
        }
    }
    joined
}

impl SourceTranscript {
    fn render(&self) -> String {
        self.lines
            .iter()
            .map(|line| {
                let label = source_label(line.source);
                match &line.timestamp {
                    Some(ts) => format!("[{label} {ts}] {}\n", line.text),
                    None => format!("[{label}] {}\n", line.text),
                }
            })
            .collect()
    }

    /// Only source-aware diarization has the reserved local SPEAKER_0 vs
    /// system-label contract. An ordinary mixed-audio cluster number cannot
    /// establish source membership. A line without one clear voice (see
    /// [`voice_of_line`]) keeps the capture-source label.
    pub(crate) fn apply_speakers(&self, transcript: &str, result: &DiarizationResult) -> String {
        let rendered: Vec<_> = transcript.lines().collect();
        if rendered.len() != self.lines.len() || !result.source_aware {
            return transcript.to_string();
        }
        let voices_told_apart = result.segments.iter().any(|segment| {
            !matches!(
                segment.speaker.as_str(),
                "SPEAKER_0" | "SPEAKER_1" | "UNKNOWN"
            )
        });
        let labelled = self.lines.iter().zip(rendered).map(|(line, rendered)| {
            let voice = line
                .timestamp
                .as_ref()
                .and_then(|_| voice_of_line(line, &result.segments, voices_told_apart));
            let spoken = rendered.split_once(']').map(|(_, text)| text.trim());
            let (speaker, text) = match (voice, spoken) {
                (Some(speaker), Some(text)) => (Some(speaker.to_string()), text),
                _ => (None, rendered),
            };
            LabelledLine {
                speaker,
                source: line.source,
                timestamp: line.timestamp.clone(),
                start: line.start,
                end: line.end,
                text: text.to_string(),
            }
        });
        join_open_sentences(labelled)
            .iter()
            .map(LabelledLine::render)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transcribe::TranscriptSegment;

    // Exercise the compiled default while leaving the original merge regressions
    // (including the simultaneous short "yes" case) unchanged.
    fn merge_sources(
        voice: TranscribeResult,
        system: TranscribeResult,
    ) -> (TranscribeResult, SourceTranscript) {
        super::merge_sources(
            voice,
            system,
            crate::config::TranscriptionConfig::default().cross_source_echo_suppression,
            &mut |_, _| Heard::Unsure,
        )
    }

    fn result(text: &str, duration: f64) -> TranscribeResult {
        TranscribeResult {
            text: text.into(),
            stats: FilterStats {
                audio_duration_secs: duration,
                final_words: text.split_whitespace().count(),
                ..Default::default()
            },
            segments: vec![],
            acoustic_confidence: Vec::new(),
            detected_language: None,
        }
    }

    #[test]
    fn keeps_overlapping_words_and_repeated_responses_from_both_sources() {
        let (merged, _) = merge_sources(
            result("[0:02] keep annual billing\n[0:04] yes\n", 8.0),
            result(
                "[0:01] proposal\n[0:02] send it Tuesday\n[0:04] yes\n",
                10.0,
            ),
        );
        assert_eq!(merged.text, "[SYSTEM 0:01] proposal\n[MICROPHONE 0:02] keep annual billing\n[SYSTEM 0:02] send it Tuesday\n[MICROPHONE 0:04] yes\n[SYSTEM 0:04] yes\n");
        assert_eq!(
            merged.stats.audio_duration_secs, 10.0,
            "wall time is not the sum of the tracks"
        );
    }

    #[test]
    fn orders_subsecond_segments_without_requiring_structured_timing_from_every_engine() {
        let mut voice = result("[0:02] local\n", 4.0);
        voice.segments.push(TranscriptSegment {
            start: 2.8,
            end: 3.0,
            text: "local".into(),
            words: Vec::new(),
        });
        let mut system = result("[0:02] remote\n", 4.0);
        system.segments.push(TranscriptSegment {
            start: 2.1,
            end: 2.5,
            text: "remote".into(),
            words: Vec::new(),
        });
        let (merged, _) = merge_sources(voice, system);
        assert_eq!(
            merged.text,
            "[SYSTEM 0:02] remote\n[MICROPHONE 0:02] local\n"
        );
    }

    #[test]
    fn a_cleanup_annotation_does_not_take_the_precise_times_of_later_lines() {
        // Cleanup added an annotation line to the microphone source. It has
        // no segment. "local" starts after "remote" in the same second, and
        // only its precise time says so.
        let mut voice = result(
            "[0:01] hello\n[...] [repeated audio removed - 2 identical segments collapsed]\n[0:10] local\n",
            12.0,
        );
        voice.segments = vec![
            TranscriptSegment {
                start: 1.0,
                end: 1.6,
                text: "hello".into(),
                words: Vec::new(),
            },
            TranscriptSegment {
                start: 10.9,
                end: 11.4,
                text: "local".into(),
                words: Vec::new(),
            },
        ];
        let mut system = result("[0:10] remote\n", 12.0);
        system.segments.push(TranscriptSegment {
            start: 10.2,
            end: 10.6,
            text: "remote".into(),
            words: Vec::new(),
        });
        let (merged, _) = merge_sources(voice, system);
        assert_eq!(
            merged.text,
            "[MICROPHONE 0:01] hello\n\
             [MICROPHONE] [...] [repeated audio removed - 2 identical segments collapsed]\n\
             [SYSTEM 0:10] remote\n\
             [MICROPHONE 0:10] local\n"
        );
    }

    #[test]
    fn preserves_long_timestamps_untimed_text_and_one_empty_source() {
        let (merged, _) = merge_sources(
            result("", 5.0),
            result("[1:02:03.5] later\nuntimed suffix\n", 4000.0),
        );
        assert!(merged.text.contains("[SYSTEM 1:02:03.5] later\n"));
        assert!(merged.text.contains("[SYSTEM] untimed suffix\n"));
        assert!(!merged.text.contains("MICROPHONE"));
    }

    fn source_diarization() -> DiarizationResult {
        DiarizationResult {
            source_aware: true,
            segments: vec![
                SpeakerSegment {
                    speaker: "SPEAKER_0".into(),
                    start: 0.0,
                    end: 5.0,
                },
                SpeakerSegment {
                    speaker: "SPEAKER_2".into(),
                    start: 0.0,
                    end: 5.0,
                },
            ],
            ..Default::default()
        }
    }

    #[test]
    fn attributes_simultaneous_source_utterances_without_collapsing_them() {
        let (merged, sources) = merge_sources(
            result("[0:01] my words\n", 4.0),
            result("[0:01] their words\n", 4.0),
        );
        let text = sources.apply_speakers(&merged.text, &source_diarization());
        assert_eq!(
            text,
            "[SPEAKER_0 0:01] [MICROPHONE] my words\n[SPEAKER_2 0:01] [SYSTEM] their words\n"
        );
    }

    #[test]
    fn never_assigns_a_source_from_an_ordinary_cluster_number() {
        let (merged, sources) = merge_sources(
            result("[0:01] local\n", 4.0),
            result("[0:01] remote\n", 4.0),
        );
        let mut diarization = source_diarization();
        diarization.source_aware = false;
        assert_eq!(
            sources.apply_speakers(&merged.text, &diarization),
            merged.text
        );
    }

    #[test]
    fn abstains_when_two_system_speakers_share_an_utterance_about_equally() {
        let (merged, sources) =
            merge_sources(result("", 4.0), result("[0:01] several people\n", 4.0));
        let mut diarization = source_diarization();
        diarization.segments.push(SpeakerSegment {
            speaker: "SPEAKER_3".into(),
            start: 2.0,
            end: 4.0,
        });
        assert_eq!(
            sources.apply_speakers(&merged.text, &diarization),
            merged.text
        );
        diarization
            .segments
            .retain(|segment| segment.speaker == "SPEAKER_0");
        assert_eq!(
            sources.apply_speakers(&merged.text, &diarization),
            merged.text,
            "system audio is never assigned to the microphone speaker"
        );
    }

    /// The lines of a call after the labels, for lines of (source, start, end,
    /// text). Both sides have one voice, unless `turns` says more.
    fn labelled_call(
        voice: &[(f64, f64, &str)],
        system: &[(f64, f64, &str)],
        turns: &[(&str, f64, f64)],
    ) -> Vec<String> {
        let (merged, sources) = merge_sources(timed(voice), timed(system));
        let mut diarization = source_diarization();
        diarization.segments = turns
            .iter()
            .map(|(speaker, start, end)| SpeakerSegment {
                speaker: (*speaker).into(),
                start: *start,
                end: *end,
            })
            .collect();
        let text = sources.apply_speakers(&merged.text, &diarization);
        text.lines().map(str::to_string).collect()
    }

    #[test]
    fn the_lines_of_one_sentence_become_one_line() {
        let lines = labelled_call(
            &[],
            &[
                (10.0, 12.0, "The garden opens"),
                (12.2, 14.0, "in the spring, when"),
                (14.1, 16.0, "the snow is gone."),
                (16.2, 18.0, "Then we plant."),
            ],
            &[("SPEAKER_2", 9.0, 20.0)],
        );
        assert_eq!(
            lines,
            [
                "[SPEAKER_2 0:10.0] [SYSTEM] The garden opens in the spring, when the snow is gone.",
                "[SPEAKER_2 0:16.2] [SYSTEM] Then we plant."
            ]
        );
    }

    #[test]
    fn lines_are_not_joined_over_another_person_a_pause_or_a_limit() {
        let count = |system: &[(f64, f64, &str)], turns: &[(&str, f64, f64)]| {
            labelled_call(&[], system, turns).len()
        };
        let one = [("SPEAKER_2", 0.0, 90.0)];
        // Another voice.
        assert_eq!(
            count(
                &[
                    (10.0, 12.0, "The garden opens"),
                    (12.1, 14.0, "in the spring.")
                ],
                &[("SPEAKER_2", 9.0, 12.0), ("SPEAKER_3", 12.1, 15.0)]
            ),
            2
        );
        // No voice for one of them.
        assert_eq!(
            count(
                &[
                    (10.0, 12.0, "The garden opens"),
                    (12.1, 14.0, "in the spring.")
                ],
                &[("SPEAKER_2", 9.0, 12.0)]
            ),
            2
        );
        // No voice for both of them, on a side with two people.
        assert_eq!(
            count(
                &[
                    (10.0, 12.0, "The garden opens"),
                    (12.1, 14.0, "in the spring.")
                ],
                &[("SPEAKER_2", 1.0, 5.0), ("SPEAKER_3", 20.0, 25.0)]
            ),
            2
        );
        // A pause.
        assert_eq!(
            count(
                &[
                    (10.0, 12.0, "The garden opens"),
                    (12.5, 14.0, "in the spring.")
                ],
                &one
            ),
            2
        );
        // More than 30 words, and more than 20 s.
        let ten = "one two three four five six seven eight nine ten";
        let lines: Vec<_> = (0..4)
            .map(|n| (n as f64 * 3.0, n as f64 * 3.0 + 3.0, ten))
            .collect();
        assert_eq!(count(&lines, &one), 2);
        let lines: Vec<_> = (0..4)
            .map(|n| (n as f64 * 8.0, n as f64 * 8.0 + 8.0, "slow words"))
            .collect();
        assert_eq!(count(&lines, &one), 2);
        // The other side speaks in between.
        let lines = labelled_call(
            &[(12.0, 12.4, "Yes.")],
            &[
                (10.0, 11.9, "The garden opens"),
                (12.5, 14.0, "in the spring."),
            ],
            &[
                ("SPEAKER_2", 9.0, 11.95),
                ("SPEAKER_0", 11.95, 12.45),
                ("SPEAKER_2", 12.45, 15.0),
            ],
        );
        assert_eq!(lines.len(), 3);
    }

    /// One person on the other side, whose lines have breaths and pauses.
    #[test]
    fn one_caller_never_gets_a_second_label() {
        let lines: Vec<(f64, f64, &str)> = (0..32)
            .map(|n| (n as f64 * 5.0, n as f64 * 5.0 + 4.0, "The garden opens."))
            .collect();
        let (merged, sources) = merge_sources(timed(&[]), timed(&lines));
        let mut turns = Vec::new();
        for (n, (start, _, _)) in lines.iter().enumerate() {
            // A pause of 0.7 s in each line, and SPEAKER_1 where the diarizer
            // heard no voice. In the last line it heard nothing.
            let pieces: &[(&str, f64, f64)] = if n == 31 {
                &[("SPEAKER_1", 0.0, 5.0)]
            } else {
                &[
                    ("SPEAKER_1", 0.0, 0.6),
                    ("SPEAKER_2", 0.6, 1.8),
                    ("SPEAKER_1", 1.8, 2.5),
                    ("SPEAKER_2", 2.5, 3.9),
                    ("SPEAKER_1", 3.9, 5.0),
                ]
            };
            turns.extend(pieces.iter().map(|(speaker, from, to)| SpeakerSegment {
                speaker: (*speaker).into(),
                start: start + from,
                end: start + to,
            }));
        }
        let mut diarization = source_diarization();
        diarization.segments = turns;
        let labelled = sources.apply_speakers(&merged.text, &diarization);
        let labels: Vec<_> = labelled
            .lines()
            .map(|line| line[1..].split(' ').next().unwrap())
            .collect();
        assert_eq!(labels.len(), 32);
        assert!(labels[..31].iter().all(|label| *label == "SPEAKER_2"));
        assert_eq!(labels[31], "SYSTEM");
    }

    /// One system line from 10 s to 14 s, and the label it gets from `turns`.
    fn label_of_system_line(turns: &[(&str, f64, f64)]) -> String {
        let (merged, sources) = merge_sources(
            timed(&[]),
            timed(&[(10.0, 14.0, "the garden opens in the spring")]),
        );
        let mut diarization = source_diarization();
        diarization.segments = turns
            .iter()
            .map(|(speaker, start, end)| SpeakerSegment {
                speaker: (*speaker).into(),
                start: *start,
                end: *end,
            })
            .collect();
        let text = sources.apply_speakers(&merged.text, &diarization);
        text[1..text.find(' ').unwrap()].to_string()
    }

    #[test]
    fn a_pause_inside_a_line_does_not_take_its_voice() {
        // The seconds in which the diarizer hears no voice are SPEAKER_1.
        let turns = [
            ("SPEAKER_2", 9.0, 11.4),
            ("SPEAKER_1", 11.4, 12.1),
            ("SPEAKER_2", 12.1, 15.0),
            ("SPEAKER_3", 20.0, 24.0),
        ];
        assert_eq!(label_of_system_line(&turns), "SPEAKER_2");
        // The same pause without any label, and a second in which the
        // microphone was louder.
        let turns = [
            ("SPEAKER_2", 9.0, 11.0),
            ("SPEAKER_0", 11.0, 12.0),
            ("SPEAKER_2", 12.7, 15.0),
        ];
        assert_eq!(label_of_system_line(&turns), "SPEAKER_2");
    }

    #[test]
    fn the_end_of_another_turn_does_not_take_the_voice_of_a_line() {
        let turns = [("SPEAKER_3", 8.0, 10.6), ("SPEAKER_2", 10.6, 15.0)];
        assert_eq!(label_of_system_line(&turns), "SPEAKER_2");
    }

    #[test]
    fn a_line_without_one_clear_voice_keeps_the_source_label() {
        // Two people, about the same time each.
        let turns = [("SPEAKER_2", 9.0, 11.8), ("SPEAKER_3", 11.8, 15.0)];
        assert_eq!(label_of_system_line(&turns), "SYSTEM");
        // A voice in less than half of the line.
        let turns = [("SPEAKER_2", 10.0, 11.5), ("SPEAKER_1", 11.5, 15.0)];
        assert_eq!(label_of_system_line(&turns), "SYSTEM");
        // Only audio in which the diarizer heard no voice, in a call where it
        // told people apart.
        let turns = [("SPEAKER_1", 9.0, 15.0), ("SPEAKER_2", 20.0, 24.0)];
        assert_eq!(label_of_system_line(&turns), "SYSTEM");
        // The microphone speaker is never the voice of system audio.
        assert_eq!(label_of_system_line(&[("SPEAKER_0", 9.0, 15.0)]), "SYSTEM");
    }

    #[test]
    fn unknown_time_counts_against_a_voice_by_its_length() {
        let turns = [("UNKNOWN", 10.0, 10.8), ("SPEAKER_2", 10.8, 15.0)];
        assert_eq!(label_of_system_line(&turns), "SPEAKER_2");
        // Two people at once for most of the line.
        let turns = [("SPEAKER_2", 9.0, 14.0), ("UNKNOWN", 9.5, 14.5)];
        assert_eq!(label_of_system_line(&turns), "SYSTEM");
        let turns = [("SPEAKER_2", 9.0, 11.9), ("UNKNOWN", 11.9, 15.0)];
        assert_eq!(label_of_system_line(&turns), "SYSTEM");
    }

    #[test]
    fn one_system_voice_keeps_its_label_when_nobody_was_told_apart() {
        let turns = [("SPEAKER_1", 9.0, 12.0), ("SPEAKER_1", 12.4, 15.0)];
        assert_eq!(label_of_system_line(&turns), "SPEAKER_1");
    }

    #[test]
    fn retains_normalized_text_when_source_attribution_is_added() {
        let (merged, sources) = merge_sources(result("[0:01] matt\n", 4.0), result("", 4.0));
        let normalized = merged.text.replace("matt", "Mat");
        assert!(sources
            .apply_speakers(&normalized, &source_diarization())
            .contains("Mat"));
    }

    #[test]
    fn conflicting_detected_languages_do_not_establish_one_meeting_language() {
        let mut voice = result("[0:00] hello", 4.0);
        voice.detected_language = Some("en".into());
        let mut system = result("[0:00] bonjour", 4.0);
        system.detected_language = Some("fr".into());
        assert_eq!(merge_sources(voice, system).0.detected_language, None);
    }

    fn timed(utterances: &[(f64, f64, &str)]) -> TranscribeResult {
        let text: String = utterances
            .iter()
            .map(|(start, _, text)| format!("[0:{start:04.1}] {text}\n"))
            .collect();
        let mut result = result(
            &text,
            utterances
                .iter()
                .map(|(_, end, _)| *end)
                .fold(0.0, f64::max),
        );
        result.stats.final_words = utterances
            .iter()
            .map(|(_, _, text)| text.split_whitespace().count())
            .sum();
        result.segments = utterances
            .iter()
            .map(|(start, end, text)| TranscriptSegment {
                start: *start,
                end: *end,
                text: (*text).into(),
                words: Vec::new(),
            })
            .collect();
        result
    }

    #[test]
    fn drops_exact_microphone_echo_and_reports_removal() {
        let (merged, sources) = merge_sources(
            timed(&[(1.5, 4.0, "please send the revised proposal")]),
            timed(&[(1.0, 4.0, "please send the revised proposal")]),
        );
        assert_eq!(
            merged.text,
            "[SYSTEM 0:01.0] please send the revised proposal\n"
        );
        assert_eq!(sources.lines.len(), 1);
        assert_eq!(merged.stats.cross_source_echo_suppressed, 1);
        assert_eq!(merged.stats.final_words, 5);
        assert!(merged
            .stats
            .diagnosis()
            .contains("cross_source_echo_suppressed: 1"));
    }

    #[test]
    fn keeps_short_identical_replies() {
        for reply in ["yes", "yes please", "yes please do"] {
            let (merged, _) =
                merge_sources(timed(&[(1.0, 2.0, reply)]), timed(&[(1.0, 2.0, reply)]));
            assert_eq!(merged.stats.cross_source_echo_suppressed, 0);
            assert_eq!(merged.text.lines().count(), 2);
        }
    }

    #[test]
    fn keeps_read_back_five_seconds_later() {
        let (merged, _) = merge_sources(
            timed(&[(6.0, 8.0, "please send the revised proposal")]),
            timed(&[(1.0, 3.0, "please send the revised proposal")]),
        );
        assert_eq!(merged.stats.cross_source_echo_suppressed, 0);
        assert_eq!(merged.text.lines().count(), 2);
    }

    #[test]
    fn keeps_talk_over_with_three_extra_words_even_above_ratio_threshold() {
        let remote = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty";
        let local = format!("{remote} but I disagree");
        let (merged, _) = merge_sources(timed(&[(1.0, 4.0, &local)]), timed(&[(1.0, 4.0, remote)]));
        assert_eq!(merged.stats.cross_source_echo_suppressed, 0);
        assert!(merged.text.contains(&local));
    }

    #[test]
    fn matches_split_system_lines_case_and_surrounding_punctuation() {
        let (merged, _) = merge_sources(
            timed(&[(1.0, 5.0, "Please, SEND the revised proposal!")]),
            timed(&[
                (1.0, 3.0, "please send"),
                (3.0, 5.0, "the revised proposal."),
            ]),
        );
        assert_eq!(merged.stats.cross_source_echo_suppressed, 1);
        assert_eq!(merged.text.lines().count(), 2);
        assert!(merged.text.lines().all(|line| line.starts_with("[SYSTEM ")));
    }

    #[test]
    fn never_drops_system_lines_even_when_microphone_is_the_longer_source() {
        let system = timed(&[(1.0, 3.0, "please send the revised proposal")]);
        let expected = source_lines(CaptureSource::System, &system);
        let (merged, sources) = merge_sources(
            timed(&[(1.0, 8.0, "please send the revised proposal")]),
            system,
        );
        let retained: Vec<_> = sources
            .lines
            .iter()
            .filter(|line| line.source == CaptureSource::System)
            .collect();
        assert_eq!(retained.len(), expected.len());
        assert_eq!(retained[0].text, expected[0].text);
        assert_eq!(retained[0].end, expected[0].end);
        assert_eq!(merged.stats.cross_source_echo_suppressed, 0);
    }

    #[test]
    fn speaker_alignment_survives_microphone_echo_removal() {
        let (merged, sources) = merge_sources(
            timed(&[
                (1.0, 2.0, "please send the revised proposal"),
                (3.0, 4.0, "my distinct answer"),
            ]),
            timed(&[(1.0, 2.0, "please send the revised proposal")]),
        );
        assert_eq!(merged.stats.cross_source_echo_suppressed, 1);
        assert_eq!(sources.apply_speakers(&merged.text, &source_diarization()),
            "[SPEAKER_2 0:01.0] [SYSTEM] please send the revised proposal\n[SPEAKER_0 0:03.0] [MICROPHONE] my distinct answer\n");
    }

    #[test]
    fn switch_off_retains_identical_source_output() {
        let (merged, sources) = super::merge_sources(
            timed(&[(1.0, 3.0, "please send the revised proposal")]),
            timed(&[(1.0, 3.0, "please send the revised proposal")]),
            false,
            &mut |_, _| Heard::Echo,
        );
        assert_eq!(merged.text,
            "[MICROPHONE 0:01.0] please send the revised proposal\n[SYSTEM 0:01.0] please send the revised proposal\n");
        assert_eq!(sources.lines.len(), 2);
        assert_eq!(merged.stats.cross_source_echo_suppressed, 0);
        assert_eq!(merged.stats.final_words, 10);
    }

    #[test]
    fn tolerates_one_asr_word_difference_but_keeps_three() {
        let remote = "please send the revised proposal to me";
        for (local, suppressed) in [
            ("please send a revised proposal to me", 1),
            ("please send a different document to me", 0),
        ] {
            let (merged, _) =
                merge_sources(timed(&[(1.0, 3.0, local)]), timed(&[(1.0, 3.0, remote)]));
            assert_eq!(
                merged.stats.cross_source_echo_suppressed, suppressed,
                "{local}"
            );
        }
    }

    #[test]
    fn keeps_talk_over_when_matching_system_words_are_scattered() {
        let (merged, _) = merge_sources(
            timed(&[(1.0, 3.0, "I think we should")]),
            timed(&[(1.0, 3.0, "I think that maybe we really should wait")]),
        );
        assert_eq!(merged.stats.cross_source_echo_suppressed, 0);
        assert_eq!(merged.text.lines().count(), 2);
        assert!(merged
            .text
            .contains("[MICROPHONE 0:01.0] I think we should\n"));
    }

    #[test]
    fn drops_echo_with_one_inserted_system_asr_filler_word() {
        let (merged, _) = merge_sources(
            timed(&[(1.0, 3.0, "please send the revised proposal")]),
            timed(&[(1.0, 3.0, "please send um the revised proposal")]),
        );
        assert_eq!(merged.stats.cross_source_echo_suppressed, 1);
        assert_eq!(
            merged.text,
            "[SYSTEM 0:01.0] please send um the revised proposal\n"
        );
    }

    #[test]
    fn keeps_read_back_when_only_unrelated_system_speech_extends_the_window() {
        let (merged, _) = merge_sources(
            timed(&[(2.5, 5.0, "please send the revised proposal")]),
            timed(&[
                (1.0, 2.0, "please send the revised proposal"),
                (4.0, 10.0, "an unrelated follow up"),
            ]),
        );
        assert_eq!(merged.stats.cross_source_echo_suppressed, 0);
    }

    #[test]
    fn an_echo_with_other_times_goes_only_when_the_sound_proves_it() {
        // The first system line starts four seconds before the microphone
        // line, and the system has words that the microphone does not have.
        let voice = [
            (2.0, 5.0, "I will bring the ladder and the paint"),
            (12.0, 20.0, "so the fence is done and nobody has to know it"),
            (24.0, 26.0, "that is good news"),
        ];
        let system = [
            (
                8.0,
                13.0,
                "so the fence is a lot of work so the fence is done",
            ),
            (13.0, 20.0, "and nobody has to know it"),
        ];
        for (heard, kept) in [(Heard::Echo, 2), (Heard::Unsure, 3), (Heard::User, 3)] {
            let mut asked = Vec::new();
            let (merged, sources) =
                super::merge_sources(timed(&voice), timed(&system), true, &mut |start, end| {
                    asked.push((start, end));
                    heard
                });
            // The sound is read only for a line that has the words.
            assert_eq!(asked, [(12.0, 20.0)]);
            assert_eq!(merged.stats.cross_source_echo_suppressed, 3 - kept);
            let of_user = |line: &&SourceLine| line.source == CaptureSource::Voice;
            assert_eq!(sources.lines.iter().filter(of_user).count(), kept);
        }
    }

    #[test]
    fn requires_timing_and_respects_start_slack_and_lcs_ratio() {
        for (system_start, suppressed) in [(8.5, 1), (8.49, 0)] {
            let (merged, _) = merge_sources(
                timed(&[(10.0, 12.0, "please send the revised proposal")]),
                timed(&[(system_start, 12.0, "please send the revised proposal")]),
            );
            assert_eq!(merged.stats.cross_source_echo_suppressed, suppressed);
        }
        let (merged, _) = merge_sources(
            result("please send the revised proposal", 3.0),
            timed(&[(0.0, 3.0, "please send the revised proposal")]),
        );
        assert_eq!(merged.stats.cross_source_echo_suppressed, 0);
        for (local, suppressed) in [
            (
                "one two three four five six seven eight nine ten eleven twelve extra words",
                1,
            ),
            (
                "one two three four five six seven eight nine ten eleven extra words",
                0,
            ),
        ] {
            let (merged, _) = merge_sources(
                timed(&[(1.0, 3.0, local)]),
                timed(&[(
                    1.0,
                    3.0,
                    "one two three four five six seven eight nine ten eleven twelve",
                )]),
            );
            assert_eq!(
                merged.stats.cross_source_echo_suppressed, suppressed,
                "{local}"
            );
        }
    }

    #[test]
    fn suppresses_cjk_and_mixed_script_echo_while_keeping_distinct_or_short_turns() {
        assert_eq!(
            normalized_words("今天下午，我們用Zoom討論Q3計畫。"),
            vec![
                "今", "天", "下", "午", "我", "們", "用", "zoom", "討", "論", "q3", "計", "畫"
            ]
        );

        // Near-verbatim Mandarin echo with no whitespace should be suppressed (#1496).
        let (merged, _) = merge_sources(
            timed(&[(1.0, 4.0, "我們今天下午兩點半開會討論第三季的計畫")]),
            timed(&[(1.0, 4.0, "我們今天下午兩點半開會討論第三季計畫。")]),
        );
        assert_eq!(merged.stats.cross_source_echo_suppressed, 1);

        // Mixed CJK + English echo should be suppressed.
        let (merged, _) = merge_sources(
            timed(&[(2.0, 5.0, "請在Zoom裡面分享Q3的OKR")]),
            timed(&[(2.0, 5.0, "請在 Zoom 裡面分享 Q3 的 OKR")]),
        );
        assert_eq!(merged.stats.cross_source_echo_suppressed, 1);

        // Short 3-character CJK backchannel stays below the 4-token guard.
        let (merged, _) = merge_sources(
            timed(&[(1.0, 2.0, "沒問題")]),
            timed(&[(1.0, 2.0, "沒問題")]),
        );
        assert_eq!(merged.stats.cross_source_echo_suppressed, 0);

        // Distinct overlapping Mandarin turn is never suppressed.
        let (merged, _) = merge_sources(
            timed(&[(1.0, 4.0, "我這邊確認一下明天的議程")]),
            timed(&[(1.0, 4.0, "我們今天下午兩點半開會討論第三季計畫")]),
        );
        assert_eq!(merged.stats.cross_source_echo_suppressed, 0);
    }
}
