//! Decode groups: how meeting audio is cut into decoder calls.
//!
//! Whisper encodes a full 30 s window for every call and pads shorter audio to
//! 30 s. With one call per VAD chunk, most of that work is padding, because
//! most meeting chunks are short (issue #1340). The Whisper meeting path packs
//! adjacent VAD chunks into groups and decodes each group in one call.
//!
//! The decoder gets the chunks of a group with the pauses between them. A
//! pause of up to [`GROUP_PAUSE_SAMPLES`] is kept whole. A longer pause is cut
//! to that length: half of it stays after the chunk before, half before the
//! chunk after. Whisper needs the pauses to keep short answers apart and to
//! time them. Without them it joins the end of one chunk to the start of the
//! next. The kept pauses count toward the group target. The decoder audio is
//! made of [runs](Run) of source audio, and each output time is mapped back to
//! the source clock through the run that holds it, sample for sample.
//!
//! One plan serves all three paths: the whole-file pass, the checkpoint spans
//! that a host transcribes while recording, and the gaps between accepted
//! spans. Groups are packed greedily from the start of each source. Each
//! finished group has a [cut](DecodePlan::cuts): the point after it where the
//! VAD chunker resets. A span that starts at one cut and ends at another gets
//! the same chunks and the same groups as the whole-source plan. The
//! recording-time producer cuts spans only there. While a source is still
//! recording, a group whose end is not known yet has no cut, and is left to
//! the final pass. The final pass accepts a span only when its own plan is
//! exactly the whole-source plan for that audio ([`DecodePlan::matches_span`]).
//! With Silero, `silero_plan` makes the chunks and the cuts, and a host gets
//! the cuts of either plan from [`crate::transcript_checkpoint::SpanPlanner`].
//!
//! The loop guard: when a line of a group with more than one chunk is a
//! repetition loop ([`whisper_guard::find_repetition_loop`]), the group is
//! decoded again once, one call per chunk. The per-chunk output is kept even
//! if it loops too. That is what the per-chunk pass produced before grouping,
//! and it bounds the extra work to one call per chunk of a flagged group.
//!
//! The lost-speech guard: in a group, Whisper can drop a short reply ("Okay.",
//! "Love it.") that it keeps when the chunk is decoded alone. Each line of a
//! group starts in a [stretch of speech](speech_stretches) or in a pause.
//! When a stretch of a chunk has no line that starts in it, that chunk is
//! decoded again on its own, once, and its lines replace the lines that the
//! group gave for it. The other chunks keep the group lines. This is the
//! per-chunk output for that chunk, so the extra work is at most one call per
//! chunk, as for the loop guard.
//!
//! One line of a group can hold the speech of more than one chunk. Beside the
//! retry of one of them, the same words would come twice. So the retry takes
//! [whole lines](Repair) away: when a line repeats what a retried chunk says,
//! the line goes, and each other chunk that it held the speech of is decoded
//! alone too, if the retry does not have its words. A person who says a
//! sentence twice keeps both, because each chunk is heard on its own.
//!
//! The skipped-speech guard: Whisper can write the first words of a window and
//! then give that line the time to the end of the window. The next window
//! starts there, and all other speech between is lost. This also happens when
//! a chunk is alone, and a chunk can be 45 s long. So a part of a call that
//! has much speech and [too few words](DecodedCall::sparse_parts) is decoded
//! once more in two halves, cut at a pause. That try gives only words that
//! Whisper is sure of, and the halves replace the part only when they have
//! clearly more words. In a group with more than one chunk, the
//! chunk is decoded alone first. The extra work is at most two calls for each
//! such part.
//!
//! Other engines keep one call per chunk: their plan has one chunk per group.

use crate::error::TranscribeError;
use crate::transcribe::{ChunkLines, FilterStats, TranscriptSegment};
use crate::word_match::{
    has_few_different_words, is_bracketed_only, longest_run, normalized_words, words_in_order,
};
use crate::word_timing::WordTiming;
use std::collections::{BTreeMap, BTreeSet};
use whisper_guard::segments::{find_repetition_loop, LOOP_MIN_REPEATS, LOOP_MIN_WORDS};

const RATE: usize = 16_000;

/// The packing target for one Whisper call: the audio the decoder gets for a
/// group, which is its chunks and the kept pauses between them. It is a
/// target, not a maximum. A VAD chunk longer than the target (the chunker
/// splits speech only at 45 s) is a group of its own.
pub const WHISPER_GROUP_TARGET_SAMPLES: usize = 30 * RATE;

/// The longest pause that the decoder gets between two chunks of a group.
/// The chunker closes a chunk after 0.8 s of silence, so most pauses inside a
/// conversation are kept whole. A stem of a call is quiet while the other
/// side speaks. Those long pauses are cut to this length, so that they do not
/// use up the 30 s window.
pub const GROUP_PAUSE_SAMPLES: usize = RATE;

/// Change when grouping, the line timing or a retry changes in a way that the
/// values in [`strategy_id`] do not show. Checkpoint spans made with another
/// strategy are then rejected and decoded again.
const GROUPED_STRATEGY_VERSION: u32 = 6;

/// The pause that a group keeps between two chunks that are `gap` samples
/// apart.
fn kept_pause(gap: usize) -> usize {
    gap.min(GROUP_PAUSE_SAMPLES)
}

/// The group target that the Whisper meeting path uses.
pub(crate) fn whisper_group_target_samples() -> usize {
    WHISPER_GROUP_TARGET_SAMPLES
}

/// The decode strategy for a group target, as recorded in the checkpoint
/// settings fingerprint. A target of 0 means one call per chunk. The speech
/// stretch values set both the line times and the lost-speech retry, so they
/// are part of it.
pub(crate) fn strategy_id(group_target: usize) -> String {
    if group_target == 0 {
        return "per-chunk".into();
    }
    format!(
        "groups-v{GROUPED_STRATEGY_VERSION};target={group_target};\
         pause={GROUP_PAUSE_SAMPLES};loop={LOOP_MIN_REPEATS}x{LOOP_MIN_WORDS}w;\
         retry=per-chunk-once;lost-speech=whole-lines-once,repeat{REPEAT_MIN_WORDS}w;\
         skipped-speech=halves-once,from{SPARSE_MIN_SPEECH_SAMPLES};\
         speech=window{window},loud-p{SPEECH_LOUD_PERCENTILE},floor-div{SPEECH_FLOOR_DIVISOR},\
         gap{gap},start{SPEECH_START_MIN_SAMPLES}",
        window = crate::transcribe::VAD_WINDOW_SAMPLES,
        gap = crate::transcribe::VAD_HANGOVER_SAMPLES,
    )
}

/// Adjacent VAD chunks that are decoded in one call.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct DecodeGroup {
    /// VAD chunks `[start, end)`, in samples of the planned audio, in order.
    pub chunks: Vec<(usize, usize)>,
}

impl DecodeGroup {
    pub fn start(&self) -> usize {
        self.chunks[0].0
    }

    pub fn end(&self) -> usize {
        self.chunks[self.chunks.len() - 1].1
    }

    /// The samples the decoder gets for this group: its chunks and the kept
    /// pauses between them.
    pub fn audio_samples(&self) -> usize {
        let chunks: usize = self.chunks.iter().map(|&(start, end)| end - start).sum();
        let pauses: usize = self
            .chunks
            .windows(2)
            .map(|pair| kept_pause(pair[1].0 - pair[0].1))
            .sum();
        chunks + pauses
    }

    /// [`audio_samples`](Self::audio_samples) of this group with `chunk`
    /// added after its last chunk.
    pub(crate) fn audio_samples_with(&self, (start, end): (usize, usize)) -> usize {
        self.audio_samples() + kept_pause(start - self.end()) + (end - start)
    }

    fn offset(&self, by: usize) -> Self {
        Self {
            chunks: self
                .chunks
                .iter()
                .map(|&(start, end)| (start + by, end + by))
                .collect(),
        }
    }
}

/// The groups of a source that no later audio can change, and how to go on from there.
/// All positions are samples of the source.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) struct KnownGroups {
    /// The next chunk is found from here on.
    pub(crate) at: usize,
    /// A group that can still get more chunks.
    pub(crate) open_group: Option<DecodeGroup>,
    pub(crate) groups: Vec<DecodeGroup>,
    /// One for each group.
    pub(crate) cuts: Vec<usize>,
    /// Places in silence, with no open group, where a span may start.
    pub(crate) rests: Vec<usize>,
    /// The chunks in `groups` and in `open_group`.
    pub(crate) chunks: usize,
}

#[cfg(any(feature = "whisper", test))]
impl KnownGroups {
    /// Whether these can be the groups of the first `len` samples of a source. They can
    /// come from a file.
    pub(crate) fn fit(&self, len: usize) -> bool {
        let groups = || self.groups.iter().chain(&self.open_group);
        let mut end = 0;
        let chunks_follow = groups().flat_map(|group| &group.chunks).all(|&(from, to)| {
            let follows = end <= from && from < to;
            end = to;
            follows
        });
        let mut places = self.cuts.iter().chain(&self.rests);
        self.at <= len
            && end <= self.at
            && chunks_follow
            && groups().all(|group| !group.chunks.is_empty())
            && groups().map(|group| group.chunks.len()).sum::<usize>() == self.chunks
            && self.cuts.len() == self.groups.len()
            && self.cuts.is_sorted()
            && places.all(|&place| place <= self.at)
    }
}

/// Pack chunks greedily, in order. A chunk joins the open group while the
/// group's audio, with the kept pause before this chunk and this chunk, is at
/// most `target` samples. Otherwise it starts a new group. So a chunk longer
/// than `target` is a group of its own, and a target of 0 gives one group per
/// chunk.
pub fn pack_groups(chunks: &[(usize, usize)], target: usize) -> Vec<DecodeGroup> {
    let mut groups: Vec<DecodeGroup> = Vec::new();
    for &chunk in chunks {
        match groups.last_mut() {
            Some(group) if group.audio_samples_with(chunk) <= target => group.chunks.push(chunk),
            _ => groups.push(DecodeGroup {
                chunks: vec![chunk],
            }),
        }
    }
    groups
}

/// The decode groups of one source, or of a span of it, and the points where
/// a span may start or end.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodePlan {
    chunk_count: usize,
    groups: Vec<DecodeGroup>,
    /// Groups whose end is known. All of them for complete audio.
    finished: usize,
    /// `cuts[k]` is where a span that ends with group `k` ends.
    cuts: Vec<usize>,
    /// Places in a long silence where a span may start as well.
    rests: Vec<usize>,
}

impl DecodePlan {
    /// The plan for complete audio: a whole source in the final pass, or one
    /// checkpoint span. Its last group ends at the end of `samples`.
    pub fn for_source(samples: &[f32], group_target: usize) -> Self {
        let chunks = crate::transcribe::detect_meeting_vad_chunks(samples);
        Self::from_chunks(&chunks, samples.len(), group_target, true)
    }

    /// The plan for complete audio using pre-computed non-overlapping speech
    /// chunks.
    pub fn from_complete_chunks(
        chunks: &[(usize, usize)],
        len: usize,
        group_target: usize,
    ) -> Self {
        Self::from_chunks(chunks, len, group_target, true)
    }

    /// The plan for the audio received so far of a source that is still
    /// recording. `samples` must start at the source start or at a cut of an
    /// earlier plan. Only groups whose end is known get a cut.
    pub fn for_growing_source(samples: &[f32], group_target: usize) -> Self {
        let chunks = crate::transcribe::detect_meeting_vad_chunks(samples);
        Self::from_chunks(&chunks, samples.len(), group_target, false)
    }

    fn from_chunks(chunks: &[(usize, usize)], len: usize, target: usize, complete: bool) -> Self {
        let groups = pack_groups(chunks, target);
        let mut cuts = Vec::with_capacity(groups.len());
        if complete && groups.is_empty() {
            cuts.push(len);
        }
        for (index, group) in groups.iter().enumerate() {
            let Some(next) = groups.get(index + 1) else {
                if complete {
                    cuts.push(len);
                }
                break;
            };
            // Only the last chunk of growing audio can still change, and it
            // only grows. Its group is the last one. The group before it is
            // finished when even its current length does not fit.
            let next_is_open = !complete && index + 2 == groups.len() && next.chunks.len() == 1;
            if next_is_open && group.audio_samples_with(next.chunks[0]) <= target {
                break;
            }
            // Keep every cut strictly <= next.start() so external VAD planners
            // (e.g. Silero with pauses < 800ms) never land a cut inside the next group.
            let raw_cut = chunker_reset_after(group.chunks[group.chunks.len() - 1]);
            cuts.push(raw_cut.min(next.start()));
        }
        Self {
            chunk_count: chunks.len(),
            finished: cuts.len().min(groups.len()),
            groups,
            cuts,
            rests: Vec::new(),
        }
    }

    /// The plan for complete audio with groups and cuts that a planner made
    /// itself. There is one cut for each group.
    #[cfg(any(feature = "whisper", test))]
    pub(crate) fn from_planned(known: KnownGroups, len: usize) -> Self {
        let KnownGroups {
            groups,
            mut cuts,
            mut rests,
            chunks,
            ..
        } = known;
        // No span starts in the silence at the end.
        let last = groups.last().map_or(0, DecodeGroup::start);
        rests.retain(|&rest| rest <= last);
        debug_assert_eq!(groups.len(), cuts.len());
        if groups.is_empty() {
            cuts.push(len);
        }
        Self {
            chunk_count: chunks,
            finished: groups.len(),
            groups,
            cuts,
            rests,
        }
    }

    /// Places in a long silence, with no open group, where a span may start.
    #[cfg(test)]
    pub(crate) fn rests(&self) -> &[usize] {
        &self.rests
    }

    /// Whether `[start, end)` begins and ends where this plan starts afresh, with
    /// at least one group between. A planner that starts afresh there gives such a
    /// span the groups of this plan when it plans the span alone.
    pub(crate) fn has_span(&self, start: usize, end: usize) -> bool {
        let starts_afresh = start == 0 || self.cuts.contains(&start) || self.rests.contains(&start);
        starts_afresh
            && self.cuts.contains(&end)
            && self
                .groups
                .iter()
                .any(|group| group.start() >= start && group.end() <= end)
    }

    /// VAD chunks in the planned audio.
    pub fn chunk_count(&self) -> usize {
        self.chunk_count
    }

    /// All groups, in order. For growing audio, the groups after
    /// [`finished_groups`](Self::finished_groups) can still change.
    pub fn groups(&self) -> &[DecodeGroup] {
        &self.groups
    }

    /// The groups whose end is known.
    pub fn finished_groups(&self) -> &[DecodeGroup] {
        &self.groups[..self.finished]
    }

    /// Where a span may end, one point after each finished group, in order.
    /// It is the point where the VAD chunker resets after that group, so the
    /// next span starts in the state that the whole-source pass has there.
    /// For complete audio, the last cut is the end of the audio.
    pub fn cuts(&self) -> &[usize] {
        &self.cuts
    }

    /// Whether `span_samples`, taken from `start` of the audio this plan
    /// covers, have exactly this plan's groups. Then decoding the span gives
    /// the lines that the whole-source pass gives for that audio. A group
    /// that crosses either edge of the span fails the check.
    pub fn matches_span(&self, span_samples: &[f32], start: usize, group_target: usize) -> bool {
        let span = Self::for_source(span_samples, group_target);
        self.matches_span_plan(start, start + span_samples.len(), &span)
    }

    /// True when the groups of `self` intersecting `[start, end)` match `span`
    /// shifted by `start`. Used so both energy and Silero meeting planners validate
    /// checkpoint span edges with the same planner that produced them.
    pub fn matches_span_plan(&self, start: usize, end: usize, span: &DecodePlan) -> bool {
        let inside: Vec<&DecodeGroup> = self
            .groups
            .iter()
            .filter(|group| group.end() > start && group.start() < end)
            .collect();
        span.groups.len() == inside.len()
            && span
                .groups
                .iter()
                .zip(inside)
                .all(|(own, whole)| own.offset(start) == *whole)
    }
}

/// The sample where the VAD chunker is back in its start state after it
/// closes `chunk`. It closes a chunk at a pause after 800 ms of silence, or
/// splits speech without a pause at 45 s.
fn chunker_reset_after((start, end): (usize, usize)) -> usize {
    if end - start >= crate::transcribe::VAD_MAX_CHUNK_SAMPLES {
        end
    } else {
        end + crate::transcribe::VAD_CLOSE_PAUSE_SAMPLES
    }
}

/// One line of decoder output. Times are seconds from the start of the audio
/// that the decoder got.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct TimedText {
    pub(crate) start: f64,
    pub(crate) end: f64,
    pub(crate) text: String,
    pub(crate) words: Vec<WordTiming>,
}

/// What a decoder returned for one call.
pub(crate) struct DecodedAudio {
    pub(crate) segments: Vec<TimedText>,
    pub(crate) stats: FilterStats,
}

/// One decoder call on 16 kHz mono audio. `Ok(None)` when the audio has no
/// speech.
pub(crate) trait AudioDecoder {
    fn decode(&mut self, audio: &[f32]) -> Result<Option<DecodedAudio>, TranscribeError>;

    /// Decode one chunk again on its own, after its group's call lost its
    /// speech or looped. A lone short chunk is where Whisper most often reads
    /// its decode-hint prompt back as speech (#1430), so a decoder that sends
    /// a prompt leaves it out here.
    fn decode_retry(&mut self, audio: &[f32]) -> Result<Option<DecodedAudio>, TranscribeError> {
        self.decode(audio)
    }

    /// A second try on audio that gave too few words. Its words replace a
    /// line, so it must leave out words that the decoder does not trust. It
    /// must also be quick, because music and noise come here too.
    fn decode_again(&mut self, audio: &[f32]) -> Result<Option<DecodedAudio>, TranscribeError> {
        self.decode(audio)
    }
}

impl<F> AudioDecoder for F
where
    F: FnMut(&[f32]) -> Result<Option<DecodedAudio>, TranscribeError>,
{
    fn decode(&mut self, audio: &[f32]) -> Result<Option<DecodedAudio>, TranscribeError> {
        self(audio)
    }
}

/// What the retries of one decode did, for the log.
#[derive(Debug, Default)]
struct Tally {
    calls: usize,
    loop_retried: usize,
    still_looping: usize,
    lost_speech_groups: usize,
    lost_speech_chunks: usize,
    skipped_parts: usize,
    skipped_parts_found: usize,
}

/// [`decode_groups_reporting`] without the report.
#[cfg(test)]
pub(crate) fn decode_groups(
    decoder: &mut impl AudioDecoder,
    samples: &[f32],
    groups: &[DecodeGroup],
    clock_offset: usize,
) -> Result<ChunkLines, TranscribeError> {
    decode_groups_reporting(decoder, samples, groups, clock_offset, &mut |_, _| {})
}

/// Decode `groups` of `samples`, one call per group, with the loop guard and
/// the lost-speech guard. Lines are `[m:ss] text` on the source clock:
/// `clock_offset` is the source sample at which `samples` starts. Lines are
/// not cleaned up here. Cleanup runs once over the whole assembled source.
///
/// After each group, before the next group starts, `finished(index, lines)`
/// gets that group's lines, after any retry. `index` is the group's place in
/// `groups`. The final pass uses this to save finished work while a source
/// still decodes.
#[cfg_attr(not(feature = "whisper"), allow(dead_code))]
pub(crate) fn decode_groups_reporting(
    decoder: &mut impl AudioDecoder,
    samples: &[f32],
    groups: &[DecodeGroup],
    clock_offset: usize,
    finished: &mut dyn FnMut(usize, &ChunkLines),
) -> Result<ChunkLines, TranscribeError> {
    let mut out = ChunkLines {
        lines: Vec::new(),
        segments: Vec::new(),
        stats: FilterStats::default(),
    };
    let mut tally = Tally::default();
    for (index, group) in groups.iter().enumerate() {
        let lines = decode_group(decoder, samples, group, clock_offset, &mut tally)?;
        finished(index, &lines);
        out.add_stats(&lines.stats);
        out.lines.extend(lines.lines);
        out.segments.extend(lines.segments);
    }
    tracing::info!(
        groups = groups.len(),
        calls = tally.calls,
        retried = tally.loop_retried,
        still_looping = tally.still_looping,
        lost_speech_groups = tally.lost_speech_groups,
        lost_speech_chunks = tally.lost_speech_chunks,
        skipped_parts = tally.skipped_parts,
        skipped_parts_found = tally.skipped_parts_found,
        "decoded meeting audio in groups"
    );
    if tally.loop_retried > 0 {
        crate::logging::log_step(
            "decode_group_loop_retry",
            "",
            0,
            serde_json::json!({
                "groups": groups.len(), "calls": tally.calls,
                "retried": tally.loop_retried, "still_looping": tally.still_looping,
            }),
        );
    }
    if tally.lost_speech_chunks > 0 {
        crate::logging::log_step(
            "decode_group_lost_speech_retry",
            "",
            0,
            serde_json::json!({
                "groups": groups.len(), "calls": tally.calls,
                "groups_retried": tally.lost_speech_groups,
                "chunks_retried": tally.lost_speech_chunks,
            }),
        );
    }
    if tally.skipped_parts > 0 {
        crate::logging::log_step(
            "decode_skipped_speech_retry",
            "",
            0,
            serde_json::json!({
                "groups": groups.len(), "calls": tally.calls,
                "parts_retried": tally.skipped_parts,
                "parts_found": tally.skipped_parts_found,
            }),
        );
    }
    Ok(out)
}

/// One group: one call, then at most one call per chunk from a retry, and two
/// for each part of a chunk with skipped speech.
fn decode_group(
    decoder: &mut impl AudioDecoder,
    samples: &[f32],
    group: &DecodeGroup,
    clock_offset: usize,
    tally: &mut Tally,
) -> Result<ChunkLines, TranscribeError> {
    if let [chunk] = group.chunks[..] {
        return Ok(decode_alone(decoder, samples, chunk, false, tally)?.into_lines(clock_offset));
    }
    tally.calls += 1;
    let call = decode_chunks(decoder, samples, &group.chunks, false)?;

    let looping = call
        .lines
        .iter()
        .find_map(|line| find_repetition_loop(&line.label(clock_offset)));
    if let Some(found) = looping {
        tally.loop_retried += 1;
        tracing::warn!(
            start_sample = clock_offset + group.start(),
            end_sample = clock_offset + group.end(),
            chunks = group.chunks.len(),
            phrase_words = found.phrase_words,
            repeats = found.repeats,
            "repetition loop in a decode group; decoding its chunks one by one"
        );
        let mut lines = ChunkLines {
            lines: Vec::new(),
            segments: Vec::new(),
            stats: FilterStats::default(),
        };
        for &chunk in &group.chunks {
            let one = decode_alone(decoder, samples, chunk, true, tally)?;
            let one = one.into_lines(clock_offset);
            lines.add_stats(&one.stats);
            lines.lines.extend(one.lines);
            lines.segments.extend(one.segments);
        }
        if lines
            .lines
            .iter()
            .any(|line| find_repetition_loop(line).is_some())
        {
            tally.still_looping += 1;
        }
        return Ok(lines);
    }

    let mut repair = Repair::new(call);
    let mut out = ChunkLines {
        lines: Vec::new(),
        segments: Vec::new(),
        stats: repair.call.stats.clone(),
    };
    while let Some(chunk) = repair.next_chunk() {
        let one = decode_alone(decoder, samples, group.chunks[chunk], true, tally)?;
        out.add_stats(&one.stats);
        repair.retried(chunk, one.lines);
    }
    if !repair.alone.is_empty() {
        tally.lost_speech_groups += 1;
        tally.lost_speech_chunks += repair.alone.len();
        tracing::info!(
            start_sample = clock_offset + group.start(),
            end_sample = clock_offset + group.end(),
            chunks = group.chunks.len(),
            retried_chunks = repair.alone.len(),
            "speech without a line in a decode group; decoded those chunks alone"
        );
    }
    for line in repair.into_lines() {
        out.lines.push(line.label(clock_offset));
        out.segments.push(line.to_segment(clock_offset));
    }
    Ok(out)
}

/// One call on one chunk, and two more for each part of it where Whisper
/// skipped speech. See [`DecodedCall::sparse_parts`]. `retry` says that a call
/// on the whole group came before ([`AudioDecoder::decode_retry`]).
fn decode_alone(
    decoder: &mut impl AudioDecoder,
    samples: &[f32],
    chunk: (usize, usize),
    retry: bool,
    tally: &mut Tally,
) -> Result<DecodedCall, TranscribeError> {
    tally.calls += 1;
    let mut call = decode_chunks(decoder, samples, &[chunk], retry)?;
    // From the last part to the first, so that the places of the lines before
    // it do not change.
    for part in call.sparse_parts().into_iter().rev() {
        tally.skipped_parts += 1;
        let (from, to) = (chunk.0 + part.from, chunk.0 + part.to);
        let cut = quiet_cut(samples, &call.stretches, from, to);
        let mut lines: Vec<PlacedLine> = Vec::new();
        let mut first_half_is_empty = false;
        for half in [(from, cut), (cut, to)] {
            tally.calls += 1;
            let mut again = |audio: &[f32]| decoder.decode_again(audio);
            let one = decode_chunks(&mut again, samples, &[half], false)?;
            call.stats.add_call(&one.stats);
            // Whisper writes "..." or "[laughs]" for what is not speech.
            let has_words = |line: &PlacedLine| {
                !normalized_words(&line.text).is_empty() && !is_bracketed_only(&line.text)
            };
            lines.extend(one.lines.into_iter().filter(has_words));
            first_half_is_empty |= half.0 == from && lines.is_empty();
        }
        let text = joined_text(&lines);
        let was = joined_text(&call.lines[part.lines.clone()]);
        let looping = lines.iter().any(|line| {
            find_repetition_loop(&line.text).is_some() || has_few_different_words(&line.text)
        });
        // Noise gives the same line in both halves: "Thanks for watching."
        let different: BTreeSet<Vec<String>> = lines
            .iter()
            .map(|line| normalized_words(&line.text))
            .collect();
        let found: usize = different
            .iter()
            .map(|words| spoken_words(&words.join(" ")))
            .sum();
        if looping || found < part.words_needed(spoken_words(&was)) {
            continue;
        }
        tally.skipped_parts_found += 1;
        // The words of the old line were said in the first half. When that
        // half gives none now, the old line is all there is of it.
        let keep_old = first_half_is_empty && !shares_words(&was, &text);
        let at = if keep_old {
            part.lines.end..part.lines.end
        } else {
            part.lines
        };
        call.lines.splice(at, lines);
    }
    Ok(call)
}

/// Where to cut `from..to` in two: in the middle of its longest pause, or at
/// its quietest window when nobody pauses. Only the middle half counts, so
/// that each half is clearly shorter than the whole.
fn quiet_cut(samples: &[f32], speech: &[Stretch], from: usize, to: usize) -> usize {
    let margin = (to - from) / 4;
    let (first, last) = (from + margin, to - margin);
    let pause = speech
        .windows(2)
        .map(|pair| (pair[0].end.max(first), pair[1].start.min(last)))
        .filter(|(start, end)| start < end)
        .max_by_key(|(start, end)| end - start);
    if let Some((start, end)) = pause {
        return start + (end - start) / 2;
    }
    let window = crate::transcribe::VAD_WINDOW_SAMPLES;
    let energy = |at: usize| -> f32 { samples[at..at + window].iter().map(|s| s * s).sum() };
    (first..last.saturating_sub(window))
        .step_by(window)
        .min_by(|&a, &b| energy(a).total_cmp(&energy(b)))
        .map_or(from + (to - from) / 2, |at| at + window / 2)
}

/// A part of a call needs this much speech before its words are counted. In
/// less, a laugh, a cough or a slow "well" is as likely as skipped speech.
const SPARSE_MIN_SPEECH_SAMPLES: usize = 6 * RATE;

/// A part of a decoder call with much speech and few words.
#[derive(Debug, Clone, PartialEq)]
struct SparsePart {
    /// Where the part starts and ends in the audio of the call.
    from: usize,
    to: usize,
    /// The lines of the call that are in the part: one, or none.
    lines: std::ops::Range<usize>,
    /// The speech in the part, in samples.
    speech: usize,
}

impl SparsePart {
    /// How many words a second try must have, when the first had `was`:
    /// enough for the speech and three more, or one more for every two
    /// seconds of speech. A noise gives "you" or "Thank you.", which is less.
    fn words_needed(&self, was: usize) -> usize {
        let enough = self.speech.div_ceil(RATE).max(was + 3);
        enough.min(was + self.speech.div_ceil(2 * RATE))
    }
}

/// How many words `text` has, for a comparison with the time it took to say
/// them. Chinese, Japanese, Thai and their neighbours do not put a space
/// between words. There, three letters count as one word.
fn spoken_words(text: &str) -> usize {
    let without_spaces = |c: &char| {
        matches!(u32::from(*c),
            0x0E00..=0x0EFF | 0x1000..=0x109F | 0x1780..=0x17FF | 0x2E80..=0x9FFF
            | 0xF900..=0xFAFF | 0x20000..=0x3FFFF)
    };
    let mut words = 0;
    // `normalized_words` gives one word for each Chinese character.
    let mut letters = 0usize;
    for word in normalized_words(text) {
        let found = word.chars().filter(without_spaces).count();
        if found == word.chars().count() {
            letters += found;
            continue;
        }
        words += std::mem::take(&mut letters).div_ceil(3) + found.div_ceil(3).max(1);
    }
    words + letters.div_ceil(3)
}

/// A line repeats a retried chunk when both have this many words in a row, or
/// this many in order that are most of the words of one of them. Two words
/// are enough when one of them has no more.
const REPEAT_MIN_WORDS: usize = 3;

/// The lost-speech guard for one group: which lines of the group call stay,
/// and the lines of the chunks that were decoded alone.
///
/// Each chunk is decoded alone at most once, in order. The result depends
/// only on the audio of the group, so a checkpoint span and the whole-source
/// pass get the same lines.
struct Repair {
    call: DecodedCall,
    /// For each line of the call, whether it stays.
    kept: Vec<bool>,
    /// Chunks that lost a line, or a part of one, and must be decoded alone.
    wanted: BTreeSet<usize>,
    /// Chunks where the group has too few words for the speech. They are
    /// decoded alone too, but only more words replace what the group heard.
    sparse: BTreeSet<usize>,
    /// The lines of each chunk that was decoded alone.
    alone: BTreeMap<usize, Vec<PlacedLine>>,
}

impl Repair {
    fn new(call: DecodedCall) -> Self {
        Self {
            kept: vec![true; call.lines.len()],
            wanted: BTreeSet::new(),
            sparse: call.sparse_chunks(),
            alone: BTreeMap::new(),
            call,
        }
    }

    /// The next chunk to decode alone: it has a stretch of speech with no
    /// line that starts in it, or it is wanted, or it has too few words.
    fn next_chunk(&self) -> Option<usize> {
        self.lost_chunks()
            .chain(self.sparse.iter().copied())
            .filter(|chunk| !self.alone.contains_key(chunk))
            .min()
    }

    /// The chunks that lost speech or a line.
    fn lost_chunks(&self) -> impl Iterator<Item = usize> + '_ {
        let has_line = move |index: usize| {
            let mut lines = self.call.lines.iter().zip(&self.kept);
            lines.any(|(line, kept)| {
                *kept && line.stretch == Some(index) && line_has_spoken_words(&line.text)
            })
        };
        let stretches = self.call.stretches.iter().enumerate();
        stretches
            .filter(move |&(index, _)| !has_line(index))
            .map(|(_, stretch)| stretch.chunk)
            .chain(self.wanted.iter().copied())
    }

    /// Put in the lines that `chunk` has when it is decoded alone. The lines
    /// that the group gave for it go, and so does each line that repeats
    /// them. A retry that found no words takes nothing away.
    fn retried(&mut self, chunk: usize, mut lines: Vec<PlacedLine>) {
        for line in &mut lines {
            line.chunk = chunk;
        }
        let text = joined_text(&lines);
        if !self.lost_chunks().any(|lost| lost == chunk) {
            let of_chunk = self.call.lines.iter().filter(|line| line.chunk == chunk);
            let had: usize = of_chunk.map(|line| spoken_words(&line.text)).sum();
            if spoken_words(&text) <= had {
                lines.clear();
                self.alone.insert(chunk, lines);
                return;
            }
        }
        self.alone.insert(chunk, lines);
        if normalized_words(&text).is_empty() {
            return;
        }
        for (line, kept) in self.call.lines.iter().zip(&mut self.kept) {
            // A line with no other words, that only touches this chunk, is
            // from the chunk that it starts in: "Purple", and "Purple" again.
            let all_words = has_all_words_of(&text, &line.text);
            let holds = if all_words { &line.fills } else { &line.holds };
            let goes =
                line.chunk == chunk || (holds.contains(&chunk) && may_repeat(&line.text, &text));
            if *kept && goes {
                *kept = false;
                // One missing word can be the reply in the next chunk. A word
                // that was only heard in another way costs a decoder call.
                if !all_words {
                    self.wanted.extend(&line.holds);
                }
            }
        }
    }

    /// The lines of the group, in order.
    fn into_lines(mut self) -> Vec<PlacedLine> {
        // A line went, and one of its chunks gave no words alone. The words
        // of the line that no retry has come back at the place of that chunk. When the
        // words of the line are then still not there, the whole line comes
        // back in place of the retried lines that repeat it. Retried lines in
        // another script stay beside it, because nothing shows that they
        // repeat it.
        let mut back = Vec::new();
        for (line, kept) in self.call.lines.iter().zip(&mut self.kept) {
            if *kept {
                continue;
            }
            let mut texts: BTreeMap<usize, String> = line
                .holds
                .iter()
                .filter_map(|chunk| Some((*chunk, joined_text(self.alone.get(chunk)?))))
                .collect();
            let empty = |text: &String| normalized_words(text).is_empty();
            if !texts.values().any(empty) {
                continue;
            }
            let unheard = self.call.unheard_words(line, &texts);
            for words in &unheard {
                texts.insert(words.chunk, words.text.clone());
            }
            let texts: Vec<String> = texts.into_values().collect();
            if stands_for(&texts.join(" "), &line.text) {
                back.extend(unheard);
            } else {
                *kept = true;
                for chunk in &line.holds {
                    if let Some(lines) = self.alone.get_mut(chunk) {
                        lines.retain(|one| {
                            is_latin(&line.text) != is_latin(&one.text)
                                || !shares_words(&line.text, &one.text)
                                || !has_words_of(&line.text, &one.text)
                        });
                    }
                }
            }
        }
        let kept = self.call.lines.into_iter().zip(self.kept);
        let mut lines: Vec<PlacedLine> = kept
            .filter_map(|(line, kept)| kept.then_some(line))
            .chain(self.alone.into_values().flatten())
            .chain(back)
            .collect();
        // Stable: lines of one chunk that start together keep their order.
        lines.sort_by(|a, b| a.chunk.cmp(&b.chunk).then(a.at.total_cmp(&b.at)));
        lines
    }
}

fn joined_text(lines: &[PlacedLine]) -> String {
    let texts: Vec<&str> = lines.iter().map(|line| line.text.as_str()).collect();
    texts.join(" ")
}

/// Whether a line of the group can have the same speech as a retry: they share
/// enough words. Whisper detects the language of each call, so a chunk alone
/// can come out in another script than its group. Words cannot be compared
/// then, and the retry must have enough of them: "you" is what a small model
/// writes for a noise. A wrong yes costs a decoder call, because the other
/// chunks of the line are heard again too. So one word is enough where the
/// line runs from one chunk into the other, as in "Is it green? Yes." One word
/// that is the whole line proves nothing: people say "purple" twice.
fn may_repeat(line: &str, retry: &str) -> bool {
    let (a, b) = (normalized_words(line), normalized_words(retry));
    if is_latin(line) != is_latin(retry) {
        return b.len() >= REPEAT_MIN_WORDS && b.len() * 4 >= a.len();
    }
    let runs_into = |a: &[String], b: &[String]| {
        (1..=a.len().min(b.len())).any(|words| a[a.len() - words..] == b[..words])
    };
    shares_words(line, retry) || a.len() > 1 && (runs_into(&a, &b) || runs_into(&b, &a))
}

/// Whether two texts in one script share so many words that one repeats the
/// other. See [`REPEAT_MIN_WORDS`].
fn shares_words(a: &str, b: &str) -> bool {
    let (a, b) = (normalized_words(a), normalized_words(b));
    let shorter = a.len().min(b.len());
    let run = longest_run(&a, &b);
    let in_order = words_in_order(&a, &b);
    run >= REPEAT_MIN_WORDS
        || (run >= 2 && run == shorter)
        || (in_order >= REPEAT_MIN_WORDS && in_order * 4 >= shorter * 3)
}

/// Whether `text` has at least three quarters of the words of `line`, in
/// order. The same speech is seldom written the same way twice.
fn has_words_of(text: &str, line: &str) -> bool {
    let (text, line) = (normalized_words(text), normalized_words(line));
    words_in_order(&line, &text) * 4 >= line.len() * 3
}

/// Whether `text` has every word of `line`, in order.
fn has_all_words_of(text: &str, line: &str) -> bool {
    let (text, line) = (normalized_words(text), normalized_words(line));
    words_in_order(&line, &text) == line.len()
}

/// Whether the retries can stand for a line that went. Words in another
/// script cannot be compared, so then a quarter as many words is enough: the
/// decoder did hear the speech.
fn stands_for(retries: &str, line: &str) -> bool {
    let count = |text: &str| normalized_words(text).len();
    if count(retries) > 0 && is_latin(retries) != is_latin(line) {
        return count(retries) * 4 >= count(line);
    }
    has_words_of(retries, line)
}

/// Whether most letters of `text` are Latin.
fn is_latin(text: &str) -> bool {
    let letters = text.chars().filter(|c| c.is_alphabetic());
    let (latin, all) = letters.fold((0usize, 0usize), |(latin, all), c| {
        (latin + usize::from(c < '\u{250}'), all + 1)
    });
    latin * 2 >= all
}

/// A run of source audio in the audio of one decoder call: `len` samples
/// from `source` of the planned audio are at `joined` of the decoder audio.
/// The decoder clock and the source clock run together inside a run. Between
/// two runs, a part of a pause is left out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Run {
    joined: usize,
    source: usize,
    len: usize,
}

/// The runs of one decoder call on `chunks`: the chunks and the kept pauses
/// between them. Two chunks with a pause of at most [`GROUP_PAUSE_SAMPLES`]
/// between them are in one run.
fn group_runs(chunks: &[(usize, usize)]) -> Vec<Run> {
    let keep = GROUP_PAUSE_SAMPLES;
    let mut runs: Vec<Run> = Vec::new();
    for &(start, end) in chunks {
        let Some(run) = runs.last_mut() else {
            runs.push(Run {
                joined: 0,
                source: start,
                len: end - start,
            });
            continue;
        };
        let gap = start - (run.source + run.len);
        if gap <= keep {
            run.len += gap + (end - start);
            continue;
        }
        let after = keep / 2;
        let before = keep - after;
        run.len += after;
        let joined = run.joined + run.len;
        runs.push(Run {
            joined,
            source: start - before,
            len: before + (end - start),
        });
    }
    runs
}

/// One line of a decoder call, placed in the planned audio.
#[derive(Debug, Clone)]
struct PlacedLine {
    /// Where the line starts, in samples of the planned audio.
    at: f64,
    /// Where the line ends, in seconds of the planned audio.
    end_secs: f64,
    /// The index of the chunk of the call that the line belongs to.
    chunk: usize,
    /// The index of the speech stretch of the call that the line starts in.
    stretch: Option<usize>,
    /// The chunks of the call that the line has speech of, in order. A touch
    /// is enough.
    holds: Vec<usize>,
    /// The chunks of `holds` that the line has more than a touch of.
    fills: Vec<usize>,
    /// Where Whisper says that the line starts and ends, in samples of the
    /// audio of the call.
    said: (usize, usize),
    text: String,
    /// Word timings in seconds of the planned audio (before adding `clock_offset`).
    words: Vec<WordTiming>,
}

impl PlacedLine {
    /// The `[m:ss] text` line on the source clock.
    fn label(&self, clock_offset: usize) -> String {
        let secs = (clock_offset as f64 + self.at) / RATE as f64;
        let secs = secs.max(0.0).floor() as u64;
        format!("[{}:{:02}] {}", secs / 60, secs % 60, self.text)
    }

    /// The timed segment on the source clock, matching [`label`](Self::label).
    fn to_segment(&self, clock_offset: usize) -> TranscriptSegment {
        let clock_secs = clock_offset as f64 / RATE as f64;
        let start = ((clock_offset as f64 + self.at) / RATE as f64).max(0.0);
        let end = (clock_secs + self.end_secs).max(start);
        let words = self
            .words
            .iter()
            .map(|word| {
                let w_start = (clock_secs + word.start).clamp(start, end);
                let w_end = (clock_secs + word.end).clamp(w_start, end);
                WordTiming {
                    start: w_start,
                    end: w_end,
                    text: word.text.clone(),
                }
            })
            .collect();
        TranscriptSegment {
            start,
            end,
            text: self.text.clone(),
            words,
        }
    }
}

/// The result of one decoder call on some chunks.
struct DecodedCall {
    lines: Vec<PlacedLine>,
    stretches: Vec<Stretch>,
    runs: Vec<Run>,
    stats: FilterStats,
}

impl DecodedCall {
    /// The parts of the call with at least [`SPARSE_MIN_SPEECH_SAMPLES`] of
    /// speech and fewer words than seconds of speech, in order. A part is a
    /// line with the short hole before it, or a long hole between lines. People
    /// say two or three words in a second of speech, in English and in Hindi.
    /// The lines of a slow speaker have more than one, because the pauses do
    /// not count.
    fn sparse_parts(&self) -> Vec<SparsePart> {
        let len = self.runs.last().map_or(0, |run| run.joined + run.len);
        let sparse = |from: usize, to: usize, lines: std::ops::Range<usize>| {
            let speech = self.speech_between(from, to, None);
            let words = spoken_words(&joined_text(&self.lines[lines.clone()]));
            (speech >= SPARSE_MIN_SPEECH_SAMPLES && words * RATE < speech).then_some(SparsePart {
                from,
                to,
                lines,
                speech,
            })
        };
        let mut parts = Vec::new();
        let mut end = 0;
        for (index, line) in self.lines.iter().enumerate() {
            let start = line.said.0.clamp(end, len);
            let stop = line.said.1.clamp(start, len);
            let hole = sparse(end, start, index..index);
            let from = if hole.is_some() { start } else { end };
            parts.extend(hole);
            parts.extend(sparse(from, stop, index..index + 1));
            end = stop;
        }
        parts.extend(sparse(end, len, self.lines.len()..self.lines.len()));
        parts
    }

    /// The chunks that have enough speech in one sparse part of the call.
    fn sparse_chunks(&self) -> BTreeSet<usize> {
        let parts = self.sparse_parts();
        let chunks = self.stretches.iter().map(|stretch| stretch.chunk);
        chunks
            .filter(|&chunk| {
                parts.iter().any(|part| {
                    self.speech_between(part.from, part.to, Some(chunk))
                        >= SPARSE_MIN_SPEECH_SAMPLES
                })
            })
            .collect()
    }

    /// The speech in `from..to` of the audio of the call, in samples: all of
    /// it, or that of one chunk.
    fn speech_between(&self, from: usize, to: usize, chunk: Option<usize>) -> usize {
        self.stretches
            .iter()
            .filter(|stretch| chunk.is_none_or(|chunk| stretch.chunk == chunk))
            .map(|stretch| {
                let start = joined_position(&self.runs, stretch.start);
                let end = start + stretch.end - stretch.start;
                end.min(to).saturating_sub(start.max(from))
            })
            .sum()
    }

    /// The words of `line` that no retry has, at the place of a chunk where
    /// the retry found no words: there the group heard more. `retries` has the
    /// text of each retried chunk of the line. When the retry beside that
    /// chunk has as many other words there, it heard the same speech in
    /// another way. Nothing when the retries share no word with the line.
    fn unheard_words(
        &self,
        line: &PlacedLine,
        retries: &BTreeMap<usize, String>,
    ) -> Vec<PlacedLine> {
        let (words, keys): (Vec<&str>, Vec<Vec<String>>) = line
            .text
            .split_whitespace()
            .map(|word| (word, normalized_words(word)))
            .filter(|(_, keys)| !keys.is_empty())
            .unzip();
        // In a text without spaces, the place of one word is not known.
        if keys.iter().any(|keys| keys.len() > 1) {
            return Vec::new();
        }
        let keys = keys.concat();
        let texts: Vec<(usize, Vec<String>)> = retries
            .iter()
            .map(|(chunk, text)| (*chunk, normalized_words(text)))
            .collect();
        let heard = |texts: &[(usize, Vec<String>)]| -> Vec<String> {
            texts.iter().flat_map(|(_, text)| text.clone()).collect()
        };
        let mut out = Vec::new();
        for (index, (chunk, text)) in texts.iter().enumerate() {
            // Chunks without words side by side count as one.
            if !text.is_empty() || index > 0 && texts[index - 1].1.is_empty() {
                continue;
            }
            let (left, right) = (heard(&texts[..index]), heard(&texts[index..]));
            // The words before `from` are in the retries before the chunk, and
            // the words from `to` are in the retries after it.
            let before: Vec<usize> = (0..=keys.len())
                .map(|at| words_in_order(&keys[..at], &left))
                .collect();
            let after: Vec<usize> = (0..=keys.len())
                .map(|at| words_in_order(&keys[at..], &right))
                .collect();
            let places =
                (0..=keys.len()).flat_map(|from| (from..=keys.len()).map(move |to| (from, to)));
            let Some((from, to)) =
                places.max_by_key(|&(from, to)| (before[from] + after[to], to - from))
            else {
                continue;
            };
            if before[from] + after[to] == 0 {
                continue;
            }
            let other_left = (0..=left.len())
                .rev()
                .find(|n| words_in_order(&keys[..from], &left[..left.len() - n]) == before[from])
                .filter(|_| before[from] > 0);
            let other_right = (0..=right.len())
                .rev()
                .find(|&n| words_in_order(&keys[to..], &right[n..]) == after[to])
                .filter(|_| after[to] > 0);
            if to - from <= other_left.unwrap_or(0) + other_right.unwrap_or(0) {
                continue;
            }
            let stretch = self.stretches.iter().position(|one| one.chunk == *chunk);
            out.push(PlacedLine {
                at: stretch.map_or(line.at, |index| self.stretches[index].start as f64),
                chunk: *chunk,
                stretch,
                holds: vec![*chunk],
                fills: vec![*chunk],
                end_secs: stretch.map_or(line.end_secs, |index| {
                    self.stretches[index].end as f64 / RATE as f64
                }),
                said: (0, 0),
                text: words[from..to].join(" "),
                // The times of the group call are those of the line, not of
                // this chunk.
                words: Vec::new(),
            });
        }
        out
    }

    fn into_lines(self, clock_offset: usize) -> ChunkLines {
        let lines = self
            .lines
            .iter()
            .map(|line| line.label(clock_offset))
            .collect();
        let segments = self
            .lines
            .iter()
            .map(|line| line.to_segment(clock_offset))
            .collect();
        ChunkLines {
            lines,
            segments,
            stats: self.stats,
        }
    }
}

/// True when `text` contains at least one alphanumeric character outside
/// matched `[...]` or `(...)` non-speech sound tags (e.g. `[Laughter]`,
/// `[Multiple voices]`, `[inaudible]`, `(music)`). Unclosed delimiters are
/// treated as literal text so real speech is never discarded.
fn line_has_spoken_words(text: &str) -> bool {
    let bytes = text.as_bytes();
    let mut idx = 0;
    while idx < bytes.len() {
        let b = bytes[idx];
        if b == b'[' || b == b'(' {
            let close = if b == b'[' { b']' } else { b')' };
            if let Some(rel_end) = bytes[idx + 1..].iter().position(|&c| c == close) {
                idx += 1 + rel_end + 1;
                continue;
            }
        }
        let ch = text[idx..].chars().next().unwrap();
        if ch.is_alphanumeric() {
            return true;
        }
        idx += ch.len_utf8();
    }
    false
}

/// One decoder call on `chunks` with the kept pauses between them. `retry`
/// is a chunk decoded again on its own ([`AudioDecoder::decode_retry`]).
fn decode_chunks(
    decoder: &mut impl AudioDecoder,
    samples: &[f32],
    chunks: &[(usize, usize)],
    retry: bool,
) -> Result<DecodedCall, TranscribeError> {
    let runs = group_runs(chunks);
    let mut out = DecodedCall {
        lines: Vec::new(),
        stretches: speech_stretches(samples, chunks),
        runs: runs.clone(),
        stats: FilterStats::default(),
    };
    let audio: Vec<f32> = runs
        .iter()
        .flat_map(|run| samples[run.source..run.source + run.len].iter().copied())
        .collect();
    if audio.is_empty() {
        return Ok(out);
    }
    let decoded = if retry {
        decoder.decode_retry(&audio)?
    } else {
        decoder.decode(&audio)?
    };
    let Some(decoded) = decoded else {
        return Ok(out);
    };
    out.stats = decoded.stats;
    out.lines = decoded
        .segments
        .into_iter()
        .map(|mut segment| {
            let (at, stretch) = place_segment(&out.stretches, &runs, &segment);
            let chunk = match stretch {
                Some(index) => out.stretches[index].chunk,
                None => chunks
                    .iter()
                    .rposition(|&(start, _)| start as f64 <= at)
                    .unwrap_or(0),
            };
            let start_secs = at / RATE as f64;
            let end_secs = joined_end_secs_to_planned_secs(&runs, segment.end.max(segment.start))
                .max(start_secs);
            let words = std::mem::take(&mut segment.words)
                .into_iter()
                .map(|word| {
                    let w_start = joined_start_secs_to_planned_secs(&runs, word.start)
                        .clamp(start_secs, end_secs);
                    let w_end =
                        joined_end_secs_to_planned_secs(&runs, word.end).clamp(w_start, end_secs);
                    WordTiming {
                        start: w_start,
                        end: w_end,
                        text: word.text,
                    }
                })
                .collect();
            let chunks_with = |enough: usize| {
                let has = |stretch: &&Stretch| {
                    let enough = enough.min((stretch.end - stretch.start) / 2);
                    held_samples(stretch, &runs, &segment) >= enough as f64
                };
                let held = out.stretches.iter().filter(has);
                let mut chunks: Vec<usize> =
                    held.map(|stretch| stretch.chunk).chain([chunk]).collect();
                chunks.sort_unstable();
                chunks.dedup();
                chunks
            };
            // A line that ends with "yes" has little of the next stretch. The
            // stretch is known to one window.
            let holds = chunks_with(crate::transcribe::VAD_WINDOW_SAMPLES);
            let fills = chunks_with(SPEECH_START_MIN_SAMPLES);
            PlacedLine {
                at,
                end_secs,
                chunk,
                stretch,
                holds,
                fills,
                said: (
                    (segment.start.max(0.0) * RATE as f64) as usize,
                    (segment.end.max(0.0) * RATE as f64) as usize,
                ),
                text: segment.text,
                words,
            }
        })
        .collect();
    Ok(out)
}

/// A segment must have this much of a stretch of speech to start in it. The
/// end of the segment before it is where Whisper starts a segment, and that
/// time can be a little before the speech really ends.
const SPEECH_START_MIN_SAMPLES: usize = 3 * RATE / 10;

/// The loud level of a chunk is this percentile of its window levels.
const SPEECH_LOUD_PERCENTILE: usize = 95;

/// A window is speech when its level is above the loud level divided by this
/// (20 dB below it).
const SPEECH_FLOOR_DIVISOR: usize = 10;

/// Where a segment from a call on audio `runs` starts in the planned audio,
/// and the index of the stretch of `speech` it starts in, if any.
///
/// Whisper starts a segment where the segment before it ended. So a start is
/// often early: in the quiet end of the speech before, or anywhere in a
/// pause. The end of a segment is close to the end of its speech. So the
/// segment starts in the first stretch of speech that it holds at least
/// [`SPEECH_START_MIN_SAMPLES`] of, or else in the stretch it holds most of.
/// A segment that starts before that stretch gets the start of the stretch.
/// For the first speech of a chunk, that is the time the per-chunk pass gave
/// it. A segment that starts inside the stretch keeps its exact time.
fn place_segment(speech: &[Stretch], runs: &[Run], segment: &TimedText) -> (f64, Option<usize>) {
    let start = segment.start * RATE as f64;
    let mut most: Option<(f64, usize, usize)> = None; // (held, joined start, stretch)
    for (index, stretch) in speech.iter().enumerate() {
        let joined = joined_position(runs, stretch.start);
        let held = held_samples(stretch, runs, segment);
        if held >= SPEECH_START_MIN_SAMPLES as f64 {
            most = Some((held, joined, index));
            break;
        }
        if held > 0.0 && most.is_none_or(|(most, _, _)| held > most) {
            most = Some((held, joined, index));
        }
    }
    match most {
        // The start of a stretch is known to one window. A segment that
        // starts less than that before it keeps its exact time.
        Some((_, joined, index)) => {
            let before = joined as f64 - start;
            let window = crate::transcribe::VAD_WINDOW_SAMPLES as f64;
            let early = if before < window { before } else { 0.0 };
            (speech[index].start as f64 - early, Some(index))
        }
        // No speech at all: the segment is in a pause or after the audio. It
        // keeps the exact source time of its start using the same rounded,
        // right-biased integer sample tick lookup as word starts so fractional
        // centiseconds like `4.02 * 16000` never fall before an omitted pause.
        None => {
            let sample = (segment.start * RATE as f64).round().max(0.0) as usize;
            let run = runs
                .iter()
                .rev()
                .find(|run| run.joined <= sample)
                .unwrap_or(&runs[0]);
            let offset_in_run = sample.saturating_sub(run.joined).min(run.len);
            ((run.source + offset_in_run) as f64, None)
        }
    }
}

/// Map an inclusive start timestamp in seconds on the joined decoder audio back
/// to planned-audio seconds (right-biased at splice boundaries, using rounded
/// integer sample ticks so fractional centiseconds like `4.03 * 16000` never
/// drift across a splice boundary).
fn joined_start_secs_to_planned_secs(runs: &[Run], joined_secs: f64) -> f64 {
    let sample = (joined_secs * RATE as f64).round().max(0.0) as usize;
    let run = runs
        .iter()
        .rev()
        .find(|run| run.joined <= sample)
        .unwrap_or(&runs[0]);
    let offset_in_run = sample.saturating_sub(run.joined).min(run.len);
    (run.source + offset_in_run) as f64 / RATE as f64
}

/// Map an exclusive end timestamp in seconds on the joined decoder audio back to
/// planned-audio seconds (left-biased at splice boundaries using rounded integer
/// sample ticks so a word or segment ending right at a splice stays at the end
/// of the preceding run instead of jumping across omitted silence).
fn joined_end_secs_to_planned_secs(runs: &[Run], joined_secs: f64) -> f64 {
    let sample = (joined_secs * RATE as f64).round().max(0.0) as usize;
    let run = runs
        .iter()
        .rev()
        .find(|run| run.joined < sample)
        .unwrap_or(&runs[0]);
    let offset_in_run = sample.saturating_sub(run.joined).min(run.len);
    (run.source + offset_in_run) as f64 / RATE as f64
}

/// How much of `stretch` is inside `segment`, in samples. Negative when the
/// segment does not reach it.
fn held_samples(stretch: &Stretch, runs: &[Run], segment: &TimedText) -> f64 {
    let start = segment.start * RATE as f64;
    let end = segment.end.max(segment.start) * RATE as f64;
    let joined = joined_position(runs, stretch.start);
    let to = (joined + stretch.end - stretch.start) as f64;
    end.min(to) - start.max(joined as f64)
}

/// Where the source sample `source` is in the decoder audio. `source` must be
/// inside a run.
fn joined_position(runs: &[Run], source: usize) -> usize {
    let run = runs
        .iter()
        .rev()
        .find(|run| run.source <= source)
        .unwrap_or(&runs[0]);
    run.joined + (source - run.source)
}

/// A stretch of speech `[start, end)` in samples of the planned audio, inside
/// the chunk with index `chunk` of a call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Stretch {
    start: usize,
    end: usize,
    chunk: usize,
}

/// The stretches of speech inside `chunks`, in order.
///
/// A VAD chunk is not one stretch of speech. It ends with the quiet hangover
/// of the chunker. And the chunker does not close a chunk shorter than 1 s,
/// so a one-word answer and the sentence after a long silence can be one
/// chunk. The loud level of a chunk is a high percentile of its 100 ms window
/// levels. A window is speech when its level is within 20 dB of the loudest
/// chunk of the call. So a chunk that holds only faint talk or room noise
/// has no stretch, and a line does not start in it. Speech windows less than
/// the chunker hangover apart are one stretch. The result depends only on the
/// audio of the chunks of one call, which is the same in a checkpoint span
/// and in the whole-source pass. Change [`GROUPED_STRATEGY_VERSION`] when
/// this changes in a way that [`strategy_id`] does not show.
fn speech_stretches(samples: &[f32], chunks: &[(usize, usize)]) -> Vec<Stretch> {
    let window = crate::transcribe::VAD_WINDOW_SAMPLES;
    let hangover = crate::transcribe::VAD_HANGOVER_SAMPLES;
    let levels: Vec<Vec<f32>> = chunks
        .iter()
        .map(|&(start, end)| {
            samples[start..end]
                .chunks(window)
                .map(|w| (w.iter().map(|s| s * s).sum::<f32>() / w.len() as f32).sqrt())
                .collect()
        })
        .collect();
    let loud = levels
        .iter()
        .map(|levels| {
            let mut sorted = levels.clone();
            sorted.sort_by(f32::total_cmp);
            sorted
                .get((sorted.len() * SPEECH_LOUD_PERCENTILE / 100).min(sorted.len().max(1) - 1))
                .copied()
                .unwrap_or(0.0)
        })
        .fold(0.0f32, f32::max);
    let mut stretches: Vec<Stretch> = Vec::new();
    for (chunk, (&(chunk_start, chunk_end), levels)) in chunks.iter().zip(&levels).enumerate() {
        let first = stretches.len();
        for (index, level) in levels.iter().enumerate() {
            if *level <= loud / SPEECH_FLOOR_DIVISOR as f32 {
                continue;
            }
            let from = chunk_start + index * window;
            let to = (from + window).min(chunk_end);
            let in_this_chunk = stretches.len() > first;
            match stretches.last_mut() {
                Some(open) if in_this_chunk && from - open.end < hangover => open.end = to,
                _ => stretches.push(Stretch {
                    start: from,
                    end: to,
                    chunk,
                }),
            }
        }
    }
    stretches
}

/// A deterministic stand-in for Whisper, for tests that must not need a model.
#[cfg(test)]
pub(crate) mod fake {
    use super::*;

    /// The constant level of the speech burst `id`.
    pub(crate) fn level(id: u32) -> f32 {
        0.1 + id as f32 * 0.001
    }

    /// Silence with constant-level bursts `(start secs, length secs, id)`.
    pub(crate) fn burst_audio(total_secs: f64, bursts: &[(f64, f64, u32)]) -> Vec<f32> {
        let mut samples = vec![0.0; (total_secs * RATE as f64) as usize];
        for &(start, len, id) in bursts {
            let from = (start * RATE as f64) as usize;
            let to = ((start + len) * RATE as f64) as usize;
            samples[from..to].fill(level(id));
        }
        samples
    }

    /// The words of the burst `id`, `secs` long: `w<id>` at the end, and before
    /// it one word for each second when the burst is long. A line with one
    /// word for much speech is what the skipped-speech guard looks for.
    pub(crate) fn words(id: u32, secs: f64) -> String {
        let long = if secs < 5.0 { 0 } else { secs.ceil() as usize };
        let mut words: Vec<String> = (0..long).map(|n| format!("w{id}s{n}")).collect();
        words.push(format!("w{id}"));
        words.join(" ")
    }

    /// The burst of a line of [`words`].
    fn id_of(text: &str) -> u32 {
        text.rsplit('w').next().unwrap().parse().unwrap()
    }

    /// Decode a burst fixture: one segment with the [`words`] of each burst in
    /// `audio`. A call that holds three or more bursts and a burst in
    /// `loop_ids` returns a looping segment for it. In the test fixtures a
    /// chunk holds at most two bursts, so only a group call loops. With
    /// `loop_always`, a call with fewer bursts loops too. Counts calls.
    ///
    /// A burst in `drop_ids` has no segment in a call that holds three or
    /// more bursts, as Whisper drops a short reply in a group.
    pub(crate) struct FakeWhisper {
        pub(crate) calls: usize,
        pub(crate) loop_ids: Vec<u32>,
        pub(crate) loop_always: bool,
        pub(crate) drop_ids: Vec<u32>,
    }

    impl FakeWhisper {
        pub(crate) fn new() -> Self {
            Self {
                calls: 0,
                loop_ids: Vec::new(),
                loop_always: false,
                drop_ids: Vec::new(),
            }
        }

        pub(crate) fn dropping(ids: &[u32]) -> Self {
            Self {
                drop_ids: ids.to_vec(),
                ..Self::new()
            }
        }

        pub(crate) fn looping(ids: &[u32]) -> Self {
            Self {
                loop_ids: ids.to_vec(),
                ..Self::new()
            }
        }
    }

    pub(crate) const LOOP_TEXT: &str = "we will send the deck by friday";

    impl AudioDecoder for FakeWhisper {
        fn decode(&mut self, audio: &[f32]) -> Result<Option<DecodedAudio>, TranscribeError> {
            self.calls += 1;
            let mut segments = Vec::new();
            for (index, &value) in audio.iter().enumerate() {
                let previous = if index == 0 { 0.0 } else { audio[index - 1] };
                if value == 0.0 || value == previous {
                    continue;
                }
                let end = audio[index..]
                    .iter()
                    .position(|&v| v != value)
                    .map_or(audio.len(), |n| index + n);
                let id = ((value - 0.1) / 0.001).round() as u32;
                segments.push(TimedText {
                    start: index as f64 / RATE as f64,
                    end: end as f64 / RATE as f64,
                    text: words(id, (end - index) as f64 / RATE as f64),
                    words: Vec::new(),
                });
            }
            if segments.is_empty() {
                return Ok(None);
            }
            let several = segments.len() > 2;
            if several {
                segments.retain(|segment| !self.drop_ids.contains(&id_of(&segment.text)));
            }
            for segment in &mut segments {
                let id = id_of(&segment.text);
                if self.loop_ids.contains(&id) && (several || self.loop_always) {
                    segment.text = format!("{} {}", segment.text, [LOOP_TEXT; 7].join(" "));
                }
            }
            Ok(Some(DecodedAudio {
                segments,
                stats: FilterStats::default(),
            }))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::fake::*;
    use super::*;

    const S: usize = RATE;

    fn chunks_of(lens_secs: &[(f64, f64)]) -> Vec<(usize, usize)> {
        lens_secs
            .iter()
            .map(|&(start, end)| ((start * S as f64) as usize, (end * S as f64) as usize))
            .collect()
    }

    fn group_spans(groups: &[DecodeGroup]) -> Vec<Vec<(usize, usize)>> {
        groups.iter().map(|group| group.chunks.clone()).collect()
    }

    #[test]
    fn packing_counts_chunk_audio_and_kept_pauses() {
        // 10 s of speech, a 60 s pause, 10 s, a 60 s pause, 9 s. A long
        // pause counts as the 1 s that the decoder gets of it: 31 s is too
        // much for one call, 21 s is not.
        let chunks = chunks_of(&[(0.0, 10.0), (70.0, 80.0), (140.0, 149.0)]);
        let groups = pack_groups(&chunks, 30 * S);
        assert_eq!(
            group_spans(&groups),
            vec![chunks[..2].to_vec(), chunks[2..].to_vec()]
        );
        assert_eq!(groups[0].audio_samples(), 21 * S);
        assert_eq!((groups[0].start(), groups[0].end()), (0, 80 * S));
        // With 8 s at the end, the three chunks and two pauses are 30 s.
        let chunks = chunks_of(&[(0.0, 10.0), (70.0, 80.0), (140.0, 148.0)]);
        let groups = pack_groups(&chunks, 30 * S);
        assert_eq!(group_spans(&groups), vec![chunks.clone()]);
        assert_eq!(groups[0].audio_samples(), 30 * S);
        // A pause shorter than 1 s counts with its own length.
        let chunks = chunks_of(&[(0.0, 10.0), (10.9, 20.0)]);
        assert_eq!(pack_groups(&chunks, 30 * S)[0].audio_samples(), 20 * S);
    }

    #[test]
    fn the_decoder_gets_short_pauses_whole_and_long_pauses_cut() {
        // Chunks at 2 s, 5.9 s and 70 s: a 0.9 s pause, then a 60 s pause.
        let chunks = chunks_of(&[(2.0, 5.0), (5.9, 10.0), (70.0, 74.0)]);
        let runs = group_runs(&chunks);
        assert_eq!(
            runs,
            vec![
                // The first two chunks, the pause between them, and the
                // first 0.5 s of the long pause.
                Run {
                    joined: 0,
                    source: 2 * S,
                    len: 8 * S + S / 2
                },
                // The last 0.5 s of the long pause, and the third chunk.
                Run {
                    joined: 8 * S + S / 2,
                    source: 70 * S - S / 2,
                    len: 4 * S + S / 2
                },
            ]
        );
        let audio: usize = runs.iter().map(|run| run.len).sum();
        assert_eq!(audio, pack_groups(&chunks, 30 * S)[0].audio_samples());
        // The decoder audio is those runs of the source, sample for sample.
        let samples: Vec<f32> = (0..75 * S).map(|n| n as f32).collect();
        let mut heard = Vec::new();
        let mut decoder = |audio: &[f32]| -> Result<Option<DecodedAudio>, TranscribeError> {
            // The first call is the group. The calls after it are the
            // lost-speech retry, because this decoder finds no speech.
            if heard.is_empty() {
                heard = audio.to_vec();
            }
            Ok(None)
        };
        decode_groups(&mut decoder, &samples, &pack_groups(&chunks, 30 * S), 0).unwrap();
        assert_eq!(heard.len(), audio);
        assert_eq!(heard[0], (2 * S) as f32);
        assert_eq!(heard[8 * S + S / 2 - 1], (10 * S + S / 2 - 1) as f32);
        assert_eq!(heard[8 * S + S / 2], (70 * S - S / 2) as f32);
        assert_eq!(heard[audio - 1], (74 * S - 1) as f32);
    }

    #[test]
    fn a_group_that_reaches_the_target_exactly_is_full() {
        let exact = chunks_of(&[(0.0, 20.0), (21.0, 30.0), (31.0, 31.5)]);
        let groups = pack_groups(&exact, 30 * S);
        assert_eq!(
            group_spans(&groups),
            vec![exact[..2].to_vec(), exact[2..].to_vec()]
        );
        // One sample over the target starts a new group.
        let over = vec![(0, 20 * S), (21 * S, 30 * S + 1)];
        assert_eq!(pack_groups(&over, 30 * S).len(), 2);
    }

    #[test]
    fn a_chunk_longer_than_the_target_is_a_group_of_its_own() {
        // The chunker splits speech without a pause at 45 s.
        let chunks = chunks_of(&[(0.0, 5.0), (6.0, 51.0), (52.0, 55.0), (56.0, 58.0)]);
        let groups = pack_groups(&chunks, 30 * S);
        assert_eq!(
            group_spans(&groups),
            vec![vec![chunks[0]], vec![chunks[1]], vec![chunks[2], chunks[3]]]
        );
        assert!(groups[1].audio_samples() > 30 * S);
    }

    #[test]
    fn target_zero_is_one_call_per_chunk() {
        let chunks = chunks_of(&[(0.0, 2.0), (3.0, 4.0), (5.0, 9.0)]);
        let groups = pack_groups(&chunks, 0);
        assert_eq!(groups.len(), 3);
        assert_eq!(strategy_id(0), "per-chunk");
        assert_ne!(strategy_id(30 * S), strategy_id(25 * S));
        assert_ne!(strategy_id(30 * S), strategy_id(0));
    }

    #[test]
    fn groups_cover_every_chunk_once_in_order() {
        let mut chunks = Vec::new();
        let mut t = 0usize;
        for n in 0..200usize {
            let len = [S / 2, 3 * S, 11 * S, 29 * S, 30 * S, 31 * S, 45 * S][n % 7] + n;
            chunks.push((t, t + len));
            t += len + S + n % 5 * S;
        }
        for target in [0, 25 * S, 30 * S] {
            let groups = pack_groups(&chunks, target);
            let flat: Vec<_> = groups.iter().flat_map(|g| g.chunks.clone()).collect();
            assert_eq!(flat, chunks);
            for group in &groups {
                assert!(group.chunks.len() == 1 || group.audio_samples() <= target);
            }
        }
    }

    fn fixture() -> (Vec<f32>, Vec<(f64, f64, u32)>) {
        // Bursts of 1.2 to 9 s with pauses of 0.4 to 7 s, one 50 s monologue
        // that the chunker splits at 45 s, and a short tail at the end.
        let mut bursts = Vec::new();
        let mut t = 0.7;
        for id in 0..60u32 {
            let len = [1.2, 4.0, 9.0, 2.5, 6.3][id as usize % 5];
            let len = if id == 23 { 50.0 } else { len };
            bursts.push((t, len, id));
            t += len + [0.4, 1.5, 7.0, 0.9, 2.2, 3.1][id as usize % 6];
        }
        (burst_audio(t + 0.5, &bursts), bursts)
    }

    fn expected_lines(bursts: &[(f64, f64, u32)]) -> Vec<String> {
        bursts
            .iter()
            .map(|&(start, len, id)| {
                let secs = start.floor() as u64;
                format!("[{}:{:02}] {}", secs / 60, secs % 60, words(id, len))
            })
            .collect()
    }

    #[test]
    fn grouped_lines_keep_source_timestamps_across_pauses() {
        let (samples, bursts) = fixture();
        let plan = DecodePlan::for_source(&samples, 30 * S);
        let mut fake = FakeWhisper::new();
        let out = decode_groups(&mut fake, &samples, plan.groups(), 0).unwrap();
        assert_eq!(fake.calls, plan.groups().len());
        assert!(plan.groups().len() < plan.chunk_count() / 2, "{plan:?}");
        // The 50 s burst is decoded in two calls: one per 45 s chunk side.
        let mut expected = expected_lines(&bursts);
        let split = expected.iter().position(|l| l.ends_with(" w23")).unwrap();
        let sides = out.lines[split..split + 2].to_vec();
        assert!(sides[1].ends_with(" w23"), "{sides:?}");
        expected.splice(split..=split, sides);
        assert_eq!(out.lines, expected);
        // The per-chunk plan gives the same lines with more calls.
        let per_chunk = DecodePlan::for_source(&samples, 0);
        let mut fake = FakeWhisper::new();
        let lines = decode_groups(&mut fake, &samples, per_chunk.groups(), 0).unwrap();
        assert_eq!(lines.lines, out.lines);
        assert_eq!(fake.calls, plan.chunk_count());
    }

    #[test]
    fn clock_offset_moves_lines_to_the_source_clock() {
        let (samples, bursts) = fixture();
        let plan = DecodePlan::for_source(&samples, 30 * S);
        let out = decode_groups(
            &mut FakeWhisper::new(),
            &samples,
            &plan.groups()[..1],
            3_600 * S,
        )
        .unwrap();
        // The first burst starts at 0.7 s, so at 3600.7 s on the source clock.
        assert_eq!(bursts[0].0, 0.7);
        assert_eq!(out.lines[0], "[60:00] w0");
    }

    /// The source time of a segment `start..end` of a call on `chunks`,
    /// where each chunk is speech up to the 0.5 s hangover at its end.
    fn secs_of(chunks: &[(usize, usize)], start: f64, end: f64) -> f64 {
        let speech: Vec<(usize, usize)> = chunks.iter().map(|c| (c.0, c.1 - S / 2)).collect();
        secs_with_speech(chunks, &speech, start, end)
    }

    fn secs_with_speech(
        chunks: &[(usize, usize)],
        speech: &[(usize, usize)],
        start: f64,
        end: f64,
    ) -> f64 {
        let segment = TimedText {
            start,
            end,
            text: "x".into(),
            words: Vec::new(),
        };
        let speech: Vec<Stretch> = speech
            .iter()
            .map(|&(start, end)| Stretch {
                start,
                end,
                chunk: chunks.iter().rposition(|c| c.0 <= start).unwrap_or(0),
            })
            .collect();
        place_segment(&speech, &group_runs(chunks), &segment).0 / S as f64
    }

    #[test]
    fn a_segment_that_starts_early_keeps_its_own_speech_time() {
        // Chunks at 100 s and 160 s. The decoder gets 10 s, 0.5 s of the
        // pause, 0.5 s of the pause, 5 s: the second chunk is at 11 s.
        let chunks = [(100 * S, 110 * S), (160 * S, 165 * S)];
        // Whisper starts the second segment where the first ended: in the
        // quiet end of the first chunk, 9.6 s.
        assert_eq!(secs_of(&chunks, 9.6, 15.4), 160.0);
        // Or in the kept pause.
        assert_eq!(secs_of(&chunks, 10.2, 15.4), 160.0);
        // A segment that starts inside speech keeps its exact time.
        assert_eq!(secs_of(&chunks, 2.5, 4.0), 102.5);
        assert_eq!(secs_of(&chunks, 12.0, 15.0), 161.0);
        // Also a segment that goes on over the pause into the next chunk.
        assert_eq!(secs_of(&chunks, 8.0, 15.0), 108.0);
        // Without speech, a time is mapped through its run.
        assert_eq!(secs_of(&chunks, 2.5, 2.5), 102.5);
        assert_eq!(secs_of(&chunks, 10.2, 10.4), 110.2);
        assert_eq!(secs_of(&chunks, 10.6, 10.8), 159.6);
        assert_eq!(secs_of(&chunks, 20.0, 20.0), 165.0);
    }

    #[test]
    fn a_short_answer_is_not_given_to_the_speech_before_it() {
        // "Okay, then we ship on Friday." and, 1.2 s later, "Agreed.", as
        // the VAD chunker cuts them. Whisper ended the first segment 0.27 s
        // before the speech of the first chunk ends, and started "Agreed."
        // there. That is less than a segment needs to start in a stretch.
        let chunks = chunks_of(&[(112.4, 115.1), (116.3, 117.4)]);
        let first_speech_ends = 2.7 - 0.5;
        let agreed_at = 2.7 + 1.0;
        assert_eq!(
            secs_of(&chunks, first_speech_ends - 0.27, agreed_at + 0.6).floor(),
            116.0
        );
        // The same after a loop, with one call per chunk.
        let own = [chunks[1]];
        assert_eq!(secs_of(&own, 0.0, 0.6).floor(), 116.0);
    }

    #[test]
    fn a_sentence_after_a_one_word_answer_in_the_same_chunk_gets_its_own_time() {
        // "Right." is shorter than 1 s, so the chunker cannot close its
        // chunk. The chunk goes on over 13 s of silence into the next
        // sentence. Whisper starts that sentence where "Right." ended.
        let chunk = chunks_of(&[(520.6, 539.9)]);
        let speech = chunks_of(&[(520.6, 521.0), (534.4, 539.4)]);
        assert_eq!(secs_with_speech(&chunk, &speech, 0.0, 0.5), 520.6);
        let sentence = secs_with_speech(&chunk, &speech, 0.5, 18.7);
        assert!((sentence - 534.4).abs() < 0.001, "{sentence}");
    }

    #[test]
    fn speech_stretches_leave_out_the_quiet_parts_of_a_chunk() {
        // One chunk: 0.4 s of speech, 13 s of room noise, 5 s of speech,
        // 0.5 s of room noise. A second chunk of one level.
        let mut samples = vec![0.001f32; 30 * S];
        samples[S..S + 4 * S / 10].fill(0.2);
        samples[14 * S..19 * S].fill(0.3);
        // A dip of 0.3 s inside the speech does not split it.
        samples[16 * S..16 * S + 3 * S / 10].fill(0.001);
        samples[25 * S..28 * S].fill(0.2);
        let chunks = [(S, 19 * S + S / 2), (25 * S, 28 * S)];
        let found: Vec<(usize, usize, usize)> = speech_stretches(&samples, &chunks)
            .iter()
            .map(|s| (s.start, s.end, s.chunk))
            .collect();
        assert_eq!(
            found,
            vec![
                (S, S + 4 * S / 10, 0),
                (14 * S, 19 * S, 0),
                (25 * S, 28 * S, 1)
            ]
        );
        // A chunk of faint talk, 30 dB below the loudest chunk of the call,
        // has no stretch. Alone, it is its own loudest chunk.
        let mut faint = samples.clone();
        faint[25 * S..28 * S].fill(0.0095);
        let found = speech_stretches(&faint, &chunks);
        assert!(found.iter().all(|s| s.chunk == 0), "{found:?}");
        assert_eq!(speech_stretches(&faint, &chunks[1..]).len(), 1);
        // A louder or quieter recording has the same stretches.
        let quiet: Vec<f32> = samples.iter().map(|s| s / 50.0).collect();
        assert_eq!(
            speech_stretches(&quiet, &chunks),
            speech_stretches(&samples, &chunks)
        );
    }

    #[test]
    fn a_looping_group_is_decoded_again_chunk_by_chunk() {
        let (samples, bursts) = fixture();
        let plan = DecodePlan::for_source(&samples, 30 * S);
        let looped = plan
            .groups()
            .iter()
            .position(|group| group.chunks.len() > 2)
            .expect("a group with several chunks");
        let group = &plan.groups()[looped];
        let id = bursts
            .iter()
            .find(|b| (b.0 * S as f64) as usize >= group.start())
            .unwrap()
            .2;
        let mut fake = FakeWhisper::looping(&[id]);
        let out = decode_groups(&mut fake, &samples, plan.groups(), 0).unwrap();
        assert_eq!(fake.calls, plan.groups().len() + group.chunks.len());
        // The result is the per-chunk result: no loop, and the same lines.
        let mut clean = FakeWhisper::new();
        let expected = decode_groups(&mut clean, &samples, plan.groups(), 0).unwrap();
        assert_eq!(out.lines, expected.lines);
        assert!(out.lines.iter().all(|l| find_repetition_loop(l).is_none()));
    }

    #[test]
    fn each_group_is_reported_once_in_order_with_its_final_lines() {
        let (samples, bursts) = fixture();
        let plan = DecodePlan::for_source(&samples, 30 * S);
        let looped = plan
            .groups()
            .iter()
            .find(|group| group.chunks.len() > 2)
            .unwrap();
        let id = bursts
            .iter()
            .find(|b| (b.0 * S as f64) as usize >= looped.start())
            .unwrap()
            .2;
        let mut fake = FakeWhisper::looping(&[id]);
        let mut reported = Vec::new();
        let out = decode_groups_reporting(&mut fake, &samples, plan.groups(), 0, &mut |i, l| {
            reported.push((i, l.lines.clone()))
        })
        .unwrap();
        let order: Vec<usize> = reported.iter().map(|(i, _)| *i).collect();
        assert_eq!(order, (0..plan.groups().len()).collect::<Vec<_>>());
        // The report holds the retried lines, not the looping first call.
        let joined: Vec<String> = reported.into_iter().flat_map(|(_, l)| l).collect();
        assert_eq!(joined, out.lines);
        assert!(joined.iter().all(|l| find_repetition_loop(l).is_none()));

        // The same for a lost-speech retry: the report holds the reply.
        let (lost, _, _) = lone_burst_in_a_group(&plan, &bursts);
        let mut fake = FakeWhisper::dropping(&[lost]);
        let mut reported = Vec::new();
        let out = decode_groups_reporting(&mut fake, &samples, plan.groups(), 0, &mut |_, l| {
            reported.extend(l.lines.clone())
        })
        .unwrap();
        assert_eq!(reported, out.lines);
        assert!(reported.iter().any(|l| l.ends_with(&format!(" w{lost}"))));
    }

    #[test]
    fn a_retry_that_loops_again_is_kept_and_not_retried_further() {
        let (samples, bursts) = fixture();
        let plan = DecodePlan::for_source(&samples, 30 * S);
        let group = plan
            .groups()
            .iter()
            .find(|group| group.chunks.len() > 2)
            .unwrap();
        let id = bursts
            .iter()
            .find(|b| (b.0 * S as f64) as usize >= group.start())
            .unwrap()
            .2;
        let mut fake = FakeWhisper::looping(&[id]);
        fake.loop_always = true;
        let out = decode_groups(&mut fake, &samples, plan.groups(), 0).unwrap();
        assert_eq!(fake.calls, plan.groups().len() + group.chunks.len());
        let looping: Vec<_> = out
            .lines
            .iter()
            .filter(|l| find_repetition_loop(l).is_some())
            .collect();
        assert_eq!(looping.len(), 1, "{looping:?}");
        assert!(looping[0].contains(&format!("w{id} ")));
    }

    #[test]
    fn legitimate_repetition_and_changed_numbers_are_not_retried() {
        let chunks = [(0, 2 * S), (3 * S, 5 * S)];
        let samples = vec![0.2; 6 * S];
        let texts = [
            "No, no, no, no. That is not what I meant.",
            "We sold 5 units. We sold 6 units. We sold 7 units. We sold 8 units.",
            "It works now. It doesn't work now. It works now. It does not work now.",
        ];
        let mut calls = 0;
        let mut decoder = |_: &[f32]| -> Result<Option<DecodedAudio>, TranscribeError> {
            calls += 1;
            Ok(Some(DecodedAudio {
                // Two lines in the first chunk, one in the second.
                segments: texts
                    .iter()
                    .zip([0.0, 1.0, 3.0])
                    .map(|(text, start)| TimedText {
                        start,
                        end: start + 1.0,
                        text: text.to_string(),
                        words: Vec::new(),
                    })
                    .collect(),
                stats: FilterStats::default(),
            }))
        };
        let groups = pack_groups(&chunks, 30 * S);
        let out = decode_groups(&mut decoder, &samples, &groups, 0).unwrap();
        assert_eq!(calls, 1);
        let text: Vec<_> = out.lines.iter().map(|l| l[7..].to_string()).collect();
        assert_eq!(text, texts);
    }

    /// A burst that is the only speech of its chunk, in a group with other
    /// chunks: the burst, its chunk and the index of its group.
    fn lone_burst_in_a_group(
        plan: &DecodePlan,
        bursts: &[(f64, f64, u32)],
    ) -> (u32, (usize, usize), usize) {
        for (index, group) in plan.groups().iter().enumerate() {
            if group.chunks.len() < 3 {
                continue;
            }
            for &chunk in &group.chunks {
                let inside: Vec<_> = bursts
                    .iter()
                    .filter(|b| {
                        let at = (b.0 * S as f64) as usize;
                        at >= chunk.0 && at < chunk.1
                    })
                    .collect();
                if inside.len() == 1 {
                    return (inside[0].2, chunk, index);
                }
            }
        }
        panic!("no lone burst in a group");
    }

    #[test]
    fn a_reply_lost_in_a_group_is_found_by_decoding_its_chunk_alone() {
        let (samples, bursts) = fixture();
        let plan = DecodePlan::for_source(&samples, 30 * S);
        let (id, _, _) = lone_burst_in_a_group(&plan, &bursts);
        let mut fake = FakeWhisper::dropping(&[id]);
        let out = decode_groups(&mut fake, &samples, plan.groups(), 0).unwrap();
        // One more call, for that chunk only.
        assert_eq!(fake.calls, plan.groups().len() + 1);
        // The lines are those of a group decode that keeps the reply.
        let mut clean = FakeWhisper::new();
        let expected = decode_groups(&mut clean, &samples, plan.groups(), 0).unwrap();
        assert_eq!(clean.calls, plan.groups().len());
        assert_eq!(out.lines, expected.lines);
        assert!(out.lines.iter().any(|l| l.ends_with(&format!(" w{id}"))));
    }

    #[test]
    fn a_retried_chunk_replaces_only_its_own_lines() {
        // A group of three chunks. The decoder of the group gives the first
        // and last chunk, and drops the reply of the middle one. Alone, it
        // gives each chunk a line marked as its own call.
        let samples = burst_audio(20.0, &[(1.0, 3.0, 1), (6.0, 0.6, 2), (9.0, 4.0, 3)]);
        let plan = DecodePlan::for_source(&samples, 30 * S);
        assert_eq!(plan.groups().len(), 1);
        assert_eq!(plan.groups()[0].chunks.len(), 3);
        let mut calls = 0;
        let mut decoder = |audio: &[f32]| -> Result<Option<DecodedAudio>, TranscribeError> {
            calls += 1;
            let line = |start: f64, text: &str| TimedText {
                start,
                end: start + 0.5,
                text: text.into(),
                words: Vec::new(),
            };
            Ok(Some(DecodedAudio {
                segments: if audio.len() > 6 * S {
                    vec![line(0.0, "first"), line(6.6, "last")]
                } else {
                    vec![line(0.0, "alone")]
                },
                stats: FilterStats::default(),
            }))
        };
        let out = decode_groups(&mut decoder, &samples, plan.groups(), 0).unwrap();
        assert_eq!(calls, 2);
        assert_eq!(
            out.lines,
            vec!["[0:01] first", "[0:06] alone", "[0:09] last"]
        );
    }

    /// Decode one group of bursts. The group call gives `group`. A call on
    /// the chunk of burst `n` alone gives `alone[n]`, one line from its start.
    /// Gives the lines and the number of calls.
    fn decode_scripted(
        bursts: &[(f64, f64)],
        group: &[(f64, f64, &str)],
        alone: &[&str],
    ) -> (Vec<String>, usize) {
        let ids: Vec<(f64, f64, u32)> = bursts
            .iter()
            .enumerate()
            .map(|(id, &(start, len))| (start, len, id as u32))
            .collect();
        let samples = burst_audio(bursts[bursts.len() - 1].0 + 6.0, &ids);
        let plan = DecodePlan::for_source(&samples, 30 * S);
        assert_eq!(plan.groups().len(), 1);
        assert_eq!(plan.groups()[0].chunks.len(), bursts.len());
        let mut calls = 0;
        let mut decoder = |audio: &[f32]| -> Result<Option<DecodedAudio>, TranscribeError> {
            calls += 1;
            let line = |start: f64, end: f64, text: &str| TimedText {
                start,
                end,
                text: text.into(),
                words: Vec::new(),
            };
            let heard: Vec<usize> = (0..bursts.len())
                .filter(|&id| audio.contains(&level(id as u32)))
                .collect();
            let segments: Vec<TimedText> = if let [id] = heard[..] {
                Some(line(0.0, bursts[id].1, alone[id]))
                    .into_iter()
                    .filter(|line| !line.text.is_empty())
                    .collect()
            } else {
                group.iter().map(|&(a, b, text)| line(a, b, text)).collect()
            };
            Ok((!segments.is_empty()).then(|| DecodedAudio {
                segments,
                stats: FilterStats::default(),
            }))
        };
        let out = decode_groups(&mut decoder, &samples, plan.groups(), 0).unwrap();
        (out.lines, calls)
    }

    #[test]
    fn a_line_over_two_chunks_is_not_kept_beside_the_retry_of_one() {
        // Chunks at 1 s, 6 s and 12 s: 0 s, 4 s and 8 s of the decoder audio.
        let bursts = [(1.0, 3.0), (6.0, 2.0), (12.0, 3.0)];
        let last = (7.2, 11.0, "Then we order the paint.");
        // One line has the words of both chunks. No line starts in the second.
        let (lines, calls) = decode_scripted(
            &bursts,
            &[
                (
                    0.0,
                    6.0,
                    "The fence needs a new gate. Ravi has the drawing.",
                ),
                last,
            ],
            &["The fence needs a new gate.", "Ravi has the drawing.", ""],
        );
        assert_eq!(
            lines,
            vec![
                "[0:01] The fence needs a new gate.",
                "[0:06] Ravi has the drawing.",
                "[0:12] Then we order the paint.",
            ]
        );
        assert_eq!(calls, 3);
        // The line starts in the first chunk and has only the words of the
        // second. The words of the first chunk are found as well.
        let (lines, _) = decode_scripted(
            &bursts,
            &[(0.0, 6.0, "Ravi has got the drawing."), last],
            &["The fence needs a new gate.", "Ravi has the drawing.", ""],
        );
        assert_eq!(
            lines[..2],
            [
                "[0:01] The fence needs a new gate.",
                "[0:06] Ravi has the drawing."
            ]
        );
        // The retry writes the same words in another script.
        let (lines, _) = decode_scripted(
            &bursts,
            &[(0.0, 6.0, "The fence is good. The gate is new."), last],
            &["The fence is good.", "गेट नया है।", ""],
        );
        assert_eq!(
            lines[..2],
            ["[0:01] The fence is good.", "[0:06] गेट नया है।"]
        );
    }

    #[test]
    fn a_sentence_that_is_really_said_twice_is_kept_twice() {
        let bursts = [(1.0, 3.0), (6.0, 2.0), (12.0, 3.0)];
        let last = (7.2, 11.0, "Then we order the paint.");
        // Whisper wrote it once, over both chunks. Each chunk has it.
        let (lines, _) = decode_scripted(
            &bursts,
            &[(0.0, 6.0, "I will call the shop."), last],
            &["I will call the shop.", "I will call the shop.", ""],
        );
        assert_eq!(
            lines[..2],
            [
                "[0:01] I will call the shop.",
                "[0:06] I will call the shop."
            ]
        );
        // The first line ends with its own speech, so the retry adds a
        // second one. The first chunk is not decoded again.
        let (lines, calls) = decode_scripted(
            &bursts,
            &[(0.0, 3.1, "I will call the shop."), last],
            &["", "I will call the shop.", ""],
        );
        assert_eq!(
            lines[..2],
            [
                "[0:01] I will call the shop.",
                "[0:06] I will call the shop."
            ]
        );
        assert_eq!(calls, 2);
    }

    #[test]
    fn a_long_line_stays_when_the_retry_finds_other_words() {
        // The line runs on over the second chunk, but its words are only
        // those of the first. The reply was lost.
        let (lines, calls) = decode_scripted(
            &[(1.0, 3.0), (6.0, 2.0), (12.0, 3.0)],
            &[
                (0.0, 6.0, "The fence needs a new gate."),
                (7.2, 11.0, "Then we order the paint."),
            ],
            &["", "Not before summer.", ""],
        );
        assert_eq!(
            lines[..2],
            [
                "[0:01] The fence needs a new gate.",
                "[0:06] Not before summer."
            ]
        );
        assert_eq!(calls, 2);
    }

    #[test]
    fn a_retry_does_not_take_the_words_of_the_next_chunk_away() {
        // The second line starts in the first chunk and has the words of the
        // second. Its own chunk is decoded alone, because a stretch of it
        // (at 6 s) has no line. The words of the second chunk must stay.
        let mut samples = burst_audio(24.0, &[(1.0, 0.4, 0), (6.0, 2.0, 1), (12.0, 3.0, 2)]);
        samples[16 * S..17 * S].fill(level(3));
        let group = DecodeGroup {
            chunks: vec![(S, 8 * S + S / 2), (12 * S, 15 * S), (16 * S, 17 * S)],
        };
        let mut decoder = |audio: &[f32]| -> Result<Option<DecodedAudio>, TranscribeError> {
            let line = |start: f64, end: f64, text: &str| TimedText {
                start,
                end,
                text: text.into(),
                words: Vec::new(),
            };
            let segments = match audio.len() / S {
                7 => vec![line(0.0, 7.0, "Good morning, the gate is here.")],
                3 => vec![
                    line(0.0, 2.0, "Two people can lift it."),
                    line(2.0, 3.0, "Or one."),
                ],
                _ => vec![
                    line(0.1, 10.5, "Two people can lift it."),
                    line(10.5, 11.5, "Or one."),
                    line(12.5, 13.5, "Good."),
                ],
            };
            Ok(Some(DecodedAudio {
                segments,
                stats: FilterStats::default(),
            }))
        };
        let out = decode_groups(&mut decoder, &samples, &[group], 0).unwrap();
        assert_eq!(
            out.lines,
            vec![
                "[0:01] Good morning, the gate is here.",
                "[0:12] Two people can lift it.",
                "[0:14] Or one.",
                "[0:16] Good.",
            ]
        );
    }

    #[test]
    fn a_retry_without_words_takes_no_words_away() {
        let bursts = [(1.0, 3.0), (6.0, 2.0), (12.0, 3.0)];
        let both = "The fence needs a new gate. Ravi has the drawing.";
        let group = [(0.0, 6.0, both), (7.2, 11.0, "Then we order the paint.")];
        let (lines, _) = decode_scripted(&bursts, &group, &["", "", ""]);
        assert_eq!(
            lines,
            vec![
                format!("[0:01] {both}"),
                "[0:12] Then we order the paint.".into()
            ]
        );
        // The words that the retry has go to their own time. The others stay.
        let (lines, _) = decode_scripted(&bursts, &group, &["", "Ravi has the drawing.", ""]);
        assert_eq!(
            lines,
            vec![
                "[0:01] The fence needs a new gate.",
                "[0:06] Ravi has the drawing.",
                "[0:12] Then we order the paint.",
            ]
        );
    }

    #[test]
    fn a_line_in_another_script_does_not_push_out_the_words_of_the_retries() {
        // A small model writes invented Hindi over three chunks. The first
        // chunk has no words alone, and the other two have the real ones.
        let bursts = [(1.0, 1.0), (4.0, 2.0), (9.0, 2.0), (14.0, 2.0)];
        let invented = "बगीचे में पीले फूल खिले हैं और नीला फाटक बंद है";
        let group = [(0.0, 8.4, invented), (8.8, 11.0, "Good.")];
        let (lines, _) = decode_scripted(
            &bursts,
            &group,
            &["", "How much paint do we need?", "Two cans.", ""],
        );
        assert_eq!(
            lines,
            vec![
                "[0:04] How much paint do we need?",
                "[0:09] Two cans.",
                "[0:14] Good.",
            ]
        );
        // The retries have next to nothing, so the line stays as well.
        let (lines, _) = decode_scripted(&bursts, &group, &["", "", "You.", ""]);
        assert_eq!(
            lines,
            vec![
                format!("[0:01] {invented}"),
                "[0:09] You.".into(),
                "[0:14] Good.".into(),
            ]
        );
    }

    #[test]
    fn one_word_in_another_script_does_not_take_a_line_away() {
        let bursts = [(1.0, 3.0), (6.0, 2.0), (12.0, 3.0)];
        let group = [(0.0, 6.0, "गेट नया है और रंग हरा है"), (7.2, 11.0, "Good.")];
        let (lines, calls) = decode_scripted(&bursts, &group, &["You.", "You.", ""]);
        assert_eq!(
            lines,
            vec!["[0:01] गेट नया है और रंग हरा है", "[0:06] You.", "[0:12] Good."]
        );
        assert_eq!(calls, 2);
    }

    /// Random groups with known words. Each word has its own time, and the
    /// lines of the group call cut the words anywhere and can leave some out.
    /// A call on one chunk hears all of it.
    #[test]
    fn no_word_is_lost_or_doubled_or_moved_in_random_groups() {
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut random = move |below: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 33) as usize % below
        };
        for case in 0..300 {
            // In the second half, one chunk gives no words when it is alone.
            let deaf = (case >= 150).then(|| random(3));
            // Chunks of one or two stretches, with a pause after each.
            let mut chunks = Vec::new();
            let mut words: Vec<(usize, usize, usize, String)> = Vec::new(); // chunk, from, to
            let mut at = S / 2;
            for chunk in 0..2 + random(3) {
                let start = at;
                for stretch in 0..1 + random(2) {
                    at += stretch * (S + random(S));
                    for _ in 0..3 + random(8) {
                        let to = at + 3 * S / 10;
                        words.push((chunk, at, to, format!("w{}", words.len())));
                        at = to;
                    }
                }
                chunks.push((start, at));
                at += S / 2 + random(3 * S);
            }
            let mut samples = vec![0.0; at + S];
            for (chunk, from, to, _) in &words {
                samples[*from..*to].fill(level(*chunk as u32));
            }
            let runs = group_runs(&chunks);
            let secs = |source: usize| joined_position(&runs, source) as f64 / S as f64;
            let mut group_lines = Vec::new();
            let mut next = 0;
            while next < words.len() {
                let end = (next + 1 + random(14)).min(words.len());
                let line = &words[next..end];
                // One line in six is missing, and one in six lost its end.
                let kept = match random(6) {
                    0 => 0,
                    1 => line.len().div_ceil(2),
                    _ => line.len(),
                };
                if kept > 0 {
                    let text: Vec<&str> = line[..kept].iter().map(|w| w.3.as_str()).collect();
                    group_lines.push(TimedText {
                        start: secs(line[0].1),
                        end: secs(line[line.len() - 1].2 - 1),
                        text: text.join(" "),
                        words: Vec::new(),
                    });
                }
                next = end;
            }
            let shown: Vec<String> = group_lines
                .iter()
                .map(|line| format!("{:.1}-{:.1} {}", line.start, line.end, line.text))
                .collect();
            let mut group_lines = Some(group_lines);
            let mut heard = Vec::new();
            let mut decoder = |audio: &[f32]| -> Result<Option<DecodedAudio>, TranscribeError> {
                let segments = group_lines.take().unwrap_or_else(|| {
                    let chunk = (0..chunks.len())
                        .find(|&chunk| audio.contains(&level(chunk as u32)))
                        .unwrap();
                    heard.push(chunk);
                    if deaf == Some(chunk) {
                        return Vec::new();
                    }
                    let own = words.iter().filter(|word| word.0 == chunk);
                    let text: Vec<&str> = own.map(|word| word.3.as_str()).collect();
                    vec![TimedText {
                        start: 0.0,
                        end: audio.len() as f64 / S as f64,
                        text: text.join(" "),
                        words: Vec::new(),
                    }]
                });
                Ok(Some(DecodedAudio {
                    segments,
                    stats: FilterStats::default(),
                }))
            };
            let group = DecodeGroup {
                chunks: chunks.clone(),
            };
            let out = decode_groups(&mut decoder, &samples, &[group], 0).unwrap();
            let got: Vec<&str> = out
                .lines
                .iter()
                .flat_map(|line| line.split_once("] ").unwrap().1.split(' '))
                .collect();
            // A word that no line has and that starts no stretch of its own
            // cannot be known as lost.
            let known = |word: &str| {
                shown
                    .iter()
                    .any(|line| line.split(' ').any(|one| one == word))
                    || words.iter().any(|(chunk, _, _, one)| {
                        one == word && heard.contains(chunk) && deaf != Some(*chunk)
                    })
            };
            let want: Vec<&str> = words
                .iter()
                .map(|word| word.3.as_str())
                .filter(|word| known(word))
                .collect();
            if deaf.is_some() {
                // A word can then stand twice, but it must stand.
                let lost: Vec<&&str> = want.iter().filter(|word| !got.contains(word)).collect();
                assert!(
                    lost.is_empty(),
                    "case {case}: {lost:?} of {shown:?}, {out:?}",
                    out = out.lines
                );
                continue;
            }
            assert_eq!(
                got, want,
                "case {case}: {shown:?}, heard alone {heard:?}, words {words:?}"
            );
        }
    }

    #[test]
    fn a_short_reply_at_the_end_of_a_long_line_is_not_lost() {
        // The first chunk has a stretch at 1 s and one at 6 s. No line starts
        // in the second one, so the chunk is decoded alone and its long line
        // goes. That line also has the reply that starts the next chunk.
        let mut samples = burst_audio(20.0, &[(1.0, 2.0, 0), (6.0, 2.0, 0), (12.0, 3.0, 1)]);
        samples[17 * S..18 * S].fill(level(2));
        let group = DecodeGroup {
            chunks: vec![(S, 8 * S), (12 * S, 15 * S), (17 * S, 18 * S)],
        };
        let long = "We will paint the whole long fence here on Monday.";
        let mut decoder = |audio: &[f32]| -> Result<Option<DecodedAudio>, TranscribeError> {
            let line = |start: f64, end: f64, text: &str| TimedText {
                start,
                end,
                text: text.into(),
                words: Vec::new(),
            };
            let segments = match audio.len() / S {
                7 => vec![line(0.0, 7.0, long)],
                3 => vec![
                    line(0.0, 1.2, "Not green."),
                    line(1.2, 3.0, "Blue is better."),
                ],
                _ => vec![
                    line(0.0, 9.2, &format!("{long} Not green.")),
                    line(9.2, 11.0, "Blue is better."),
                    line(12.0, 13.0, "Good."),
                ],
            };
            Ok(Some(DecodedAudio {
                segments,
                stats: FilterStats::default(),
            }))
        };
        let out = decode_groups(&mut decoder, &samples, &[group], 0).unwrap();
        assert_eq!(
            out.lines,
            vec![
                format!("[0:01] {long}"),
                "[0:12] Not green.".into(),
                "[0:13] Blue is better.".into(),
                "[0:17] Good.".into(),
            ]
        );
    }

    #[test]
    fn a_reply_that_only_the_group_heard_is_not_lost() {
        // The line over three chunks goes when the second one is decoded
        // alone. The third one gives nothing alone.
        let long = "We will paint the whole long fence here on Monday.";
        let (lines, _) = decode_scripted(
            &[(1.0, 3.0), (6.0, 3.0), (11.0, 1.2), (15.0, 3.0)],
            &[
                (
                    0.0,
                    10.2,
                    &format!("{long} The gate stays as it is. Not green."),
                ),
                (11.7, 14.5, "Then we order the paint."),
            ],
            &[long, "The gate stays as it is.", "", ""],
        );
        assert_eq!(
            lines,
            vec![
                format!("[0:01] {long}"),
                "[0:06] The gate stays as it is.".into(),
                "[0:11] Not green.".into(),
                "[0:15] Then we order the paint.".into(),
            ]
        );
    }

    #[test]
    fn a_word_that_is_said_again_in_the_next_chunk_stays() {
        // The first chunk is one stretch with two lines. The second line ends
        // just inside the next chunk, which has the same word and no line.
        for word in ["Purple.", "Not yet."] {
            let (lines, calls) = decode_scripted(
                &[(1.0, 4.0), (7.0, 2.0), (12.0, 3.0)],
                &[
                    (0.0, 3.0, "Is the gate open now?"),
                    (3.0, 5.1, word),
                    (8.0, 11.0, "Then we order the paint."),
                ],
                &["", word, ""],
            );
            assert_eq!(
                lines,
                vec![
                    "[0:01] Is the gate open now?".to_string(),
                    format!("[0:04] {word}"),
                    format!("[0:07] {word}"),
                    "[0:12] Then we order the paint.".into(),
                ]
            );
            // The first chunk is not decoded again.
            assert_eq!(calls, 2);
        }
    }

    #[test]
    fn a_reply_of_one_word_does_not_stand_twice() {
        for (both, first, reply) in [
            (
                "Shall we paint the gate? Yes.",
                "Shall we paint the gate?",
                "Yes.",
            ),
            ("क्या गेट हरा है? हाँ।", "क्या गेट हरा है?", "हाँ।"),
        ] {
            let (lines, _) = decode_scripted(
                &[(1.0, 3.0), (6.0, 2.0), (12.0, 3.0)],
                &[(0.0, 6.0, both), (7.2, 11.0, "Then we order the paint.")],
                &[first, reply, ""],
            );
            assert_eq!(
                lines[..2],
                [format!("[0:01] {first}"), format!("[0:06] {reply}")]
            );
        }
    }

    /// Decode 45 s of speech with a pause at 14 s as one group. Whisper gives
    /// `whole` for all of it, and `halves` for the parts before and after the
    /// pause. Gives the lines and the number of calls.
    fn decode_long_chunk(whole: &[(f64, f64, &str)], halves: [&str; 2]) -> (Vec<String>, usize) {
        let samples = burst_audio(45.0, &[(0.0, 14.0, 1), (14.6, 30.4, 2)]);
        let plan = DecodePlan::for_source(&samples, 30 * S);
        assert_eq!(plan.groups().len(), 1);
        assert_eq!(plan.groups()[0].chunks.len(), 1);
        let mut calls = 0;
        let mut decoder = |audio: &[f32]| -> Result<Option<DecodedAudio>, TranscribeError> {
            calls += 1;
            let len = audio.len() as f64 / S as f64;
            let lines = if len > 40.0 {
                whole.to_vec()
            } else {
                vec![(0.0, len, halves[usize::from(audio[S] == level(2))])]
            };
            let segments = lines
                .into_iter()
                .filter(|(.., text)| !text.is_empty())
                .map(|(start, end, text)| TimedText {
                    start,
                    end,
                    text: text.into(),
                    words: Vec::new(),
                })
                .collect();
            Ok(Some(DecodedAudio {
                segments,
                stats: FilterStats::default(),
            }))
        };
        let out = decode_groups(&mut decoder, &samples, plan.groups(), 0).unwrap();
        (out.lines, calls)
    }

    const GARDEN: &str = "we can plant the roses beside the wall when the ground is warm";
    const POND: &str = "then I will dig the small pond near the gate and fill it with rain";
    const LATER: &str = "after that we should paint the bench and the old door too, before the children come home from school";

    #[test]
    fn speech_that_a_line_jumps_over_is_decoded_again_in_halves() {
        // The first line has two words and the time of the whole window.
        let (lines, calls) = decode_long_chunk(
            &[(0.3, 29.7, "Hello, Sam."), (30.0, 45.0, LATER)],
            [GARDEN, POND],
        );
        assert_eq!(calls, 3);
        assert_eq!(
            lines,
            [
                format!("[0:00] {GARDEN}"),
                format!("[0:14] {POND}"),
                format!("[0:30] {LATER}")
            ]
        );
    }

    #[test]
    fn speech_with_no_line_in_a_long_chunk_is_decoded_again_in_halves() {
        // The first window gave nothing at all.
        let (lines, calls) = decode_long_chunk(&[(30.0, 45.0, LATER)], [GARDEN, POND]);
        assert_eq!(calls, 3);
        assert_eq!(lines.len(), 3, "{lines:?}");
        assert_eq!(lines[2], format!("[0:30] {LATER}"));
    }

    #[test]
    fn few_words_stay_when_the_second_try_has_no_more() {
        let slow = "Well, let me see, now.";
        let looping = ["it is so"; 12].join(" ");
        let short_loop = ["gate"; 11].join(" ");
        let thanks = "Thank you for watching this video, and see you next time, bye.";
        let noises = "[music playing in the room next door to the long hall, and a dog]";
        for halves in [
            ["", "..."],
            ["you", "Thank you."],
            [&looping, POND],
            [POND, &short_loop],
            [noises, noises],
            [thanks, thanks],
        ] {
            let (lines, calls) =
                decode_long_chunk(&[(0.0, 29.7, slow), (30.0, 45.0, LATER)], halves);
            assert_eq!(calls, 3);
            assert_eq!(lines, [format!("[0:00] {slow}"), format!("[0:30] {LATER}")]);
        }
    }

    #[test]
    fn the_old_line_stays_when_the_second_try_hears_nothing_at_its_place() {
        let found = [GARDEN, "and plant the tulips in the big pots"].join(" ");
        let (lines, _) = decode_long_chunk(
            &[(0.3, 29.7, "Hello, Sam."), (30.0, 45.0, LATER)],
            ["", &found],
        );
        assert_eq!(lines[0], "[0:00] Hello, Sam.");
        assert_eq!(lines[1], format!("[0:14] {found}"));
        assert_eq!(lines.len(), 3);
    }

    #[test]
    fn one_lost_sentence_is_enough_for_the_second_try_to_win() {
        // The line has nearly enough words, but not the first sentence.
        let after = [POND, "and then we rest for an hour"].join(" ");
        let first = "The bulbs come on Monday in a big box.";
        let (lines, calls) =
            decode_long_chunk(&[(0.0, 29.7, &after), (30.0, 45.0, LATER)], [first, &after]);
        assert_eq!(calls, 3);
        assert_eq!(lines[0], format!("[0:00] {first}"));
        assert_eq!(lines[1], format!("[0:14] {after}"));
    }

    #[test]
    fn enough_words_for_the_speech_cost_no_second_try() {
        let slow = ["Well,", "I", "think", "we", "wait."].repeat(6).join(" ");
        // The same in scripts without spaces between words.
        let chinese = "\u{6211}\u{4eec}\u{53ef}\u{4ee5}\u{79cd}\u{82b1}".repeat(20);
        let hindi = "\u{939}\u{92e} \u{92b}\u{942}\u{932} \u{932}\u{917}\u{93e}\u{90f}\u{901}\u{917}\u{947} ".repeat(12);
        for text in [slow.as_str(), chinese.as_str(), hindi.trim()] {
            let (lines, calls) =
                decode_long_chunk(&[(0.0, 29.7, text), (30.0, 45.0, LATER)], ["", ""]);
            assert_eq!(calls, 1, "{text}");
            assert_eq!(lines.len(), 2);
        }
    }

    #[test]
    fn a_long_chunk_of_a_group_with_too_few_words_is_decoded_alone() {
        // The long chunk has a line that starts in it, so no speech counts as
        // lost, but the line has only its first two words.
        let bursts = [(1.0, 15.0), (18.0, 2.0)];
        let group = [(0.0, 15.0, "Hello, Sam."), (16.5, 18.5, "Good morning.")];
        let (lines, calls) = decode_scripted(&bursts, &group, &[GARDEN_LONG, "Good morning."]);
        assert_eq!(calls, 2);
        assert_eq!(
            lines,
            [
                format!("[0:01] {GARDEN_LONG}"),
                "[0:18] Good morning.".into()
            ]
        );
        // Alone it has no more words, also not in halves. The line stays.
        let (lines, calls) = decode_scripted(&bursts, &group, &["you", "Good morning."]);
        assert_eq!(calls, 4);
        assert_eq!(lines, ["[0:01] Hello, Sam.", "[0:18] Good morning."]);
    }

    const GARDEN_LONG: &str = "Hello, Sam. We can plant the roses beside the wall when the \
                               ground is warm, and the tulips in the big pots";

    #[test]
    fn a_long_part_without_a_pause_is_cut_at_its_quietest_window() {
        let mut samples = vec![0.2; 20 * S];
        samples[12 * S..12 * S + S / 10].fill(0.05);
        let speech = [Stretch {
            start: 0,
            end: 20 * S,
            chunk: 0,
        }];
        let cut = quiet_cut(&samples, &speech, 0, 20 * S);
        assert!((12 * S..12 * S + S / 10).contains(&cut), "{cut}");
        // A real pause wins, but only one in the middle half.
        let stretch = |start: usize, end: usize| Stretch {
            start: start * S,
            end: end * S,
            chunk: 0,
        };
        let speech = [stretch(0, 2), stretch(4, 8), stretch(9, 20)];
        assert_eq!(quiet_cut(&samples, &speech, 0, 20 * S), 17 * S / 2);
    }

    #[test]
    fn a_reply_after_faint_talk_is_timed_at_the_reply_and_not_decoded_again() {
        // Speech, then 10 s of faint talk from across the room, then a short
        // reply. Whisper writes nothing for the faint talk and starts the
        // reply where the speech before it ended.
        let mut samples = vec![0.0f32; 20 * S];
        samples[..3 * S].fill(0.2);
        samples[5 * S..15 * S].fill(0.005);
        samples[17 * S..17 * S + 6 * S / 10].fill(0.2);
        let group = DecodeGroup {
            chunks: vec![(0, 3 * S + S / 2), (5 * S, 15 * S), (17 * S, 18 * S)],
        };
        let mut calls = 0;
        let mut decoder = |_: &[f32]| -> Result<Option<DecodedAudio>, TranscribeError> {
            calls += 1;
            let line = |start: f64, end: f64, text: &str| TimedText {
                start,
                end,
                text: text.into(),
                words: Vec::new(),
            };
            Ok(Some(DecodedAudio {
                segments: vec![
                    line(0.0, 2.9, "We ship on Friday."),
                    line(2.9, 16.1, "Okay."),
                ],
                stats: FilterStats::default(),
            }))
        };
        let out = decode_groups(&mut decoder, &samples, &[group], 0).unwrap();
        assert_eq!(out.lines, vec!["[0:00] We ship on Friday.", "[0:17] Okay."]);
        assert_eq!(calls, 1);
    }

    #[test]
    fn chunks_decoded_again_alone_go_through_decode_retry() {
        // #1430: the retries are the calls that must not carry the prompt.
        struct Counting {
            first: usize,
            retries: usize,
        }
        impl AudioDecoder for Counting {
            fn decode(&mut self, _: &[f32]) -> Result<Option<DecodedAudio>, TranscribeError> {
                self.first += 1;
                Ok(None)
            }
            fn decode_retry(&mut self, _: &[f32]) -> Result<Option<DecodedAudio>, TranscribeError> {
                self.retries += 1;
                Ok(None)
            }
            fn decode_again(&mut self, _: &[f32]) -> Result<Option<DecodedAudio>, TranscribeError> {
                Ok(None) // the halves of a part with too few words
            }
        }
        let (samples, _) = fixture();
        let plan = DecodePlan::for_source(&samples, 30 * S);
        let mut counting = Counting {
            first: 0,
            retries: 0,
        };
        decode_groups(&mut counting, &samples, plan.groups(), 0).unwrap();
        let chunks: usize = plan.groups().iter().map(|g| g.chunks.len()).sum();
        let lone = plan.groups().iter().filter(|g| g.chunks.len() == 1).count();
        assert_eq!(counting.first, plan.groups().len());
        assert!(chunks > lone);
        assert_eq!(counting.retries, chunks - lone);
    }

    #[test]
    fn a_group_without_lost_speech_is_not_decoded_again() {
        let (samples, _) = fixture();
        let plan = DecodePlan::for_source(&samples, 30 * S);
        let mut fake = FakeWhisper::new();
        decode_groups(&mut fake, &samples, plan.groups(), 0).unwrap();
        assert_eq!(fake.calls, plan.groups().len());
        // A group that the decoder finds no speech in is decoded chunk by
        // chunk, once, and a chunk with much speech once more in two halves.
        let mut nothing_in_groups = 0;
        let mut decoder = |audio: &[f32]| -> Result<Option<DecodedAudio>, TranscribeError> {
            nothing_in_groups += 1;
            let _ = audio;
            Ok(None)
        };
        decode_groups(&mut decoder, &samples, plan.groups(), 0).unwrap();
        let chunks: usize = plan.groups().iter().map(|g| g.chunks.len()).sum();
        let lone = plan.groups().iter().filter(|g| g.chunks.len() == 1).count();
        let speaks_long = |chunk: &&(usize, usize)| {
            let speech = speech_stretches(&samples, std::slice::from_ref(*chunk));
            speech.iter().map(|one| one.end - one.start).sum::<usize>() >= SPARSE_MIN_SPEECH_SAMPLES
        };
        let all = plan.groups().iter().flat_map(|group| &group.chunks);
        let halves = 2 * all.filter(speaks_long).count();
        assert!(halves > 0);
        assert_eq!(
            nothing_in_groups,
            plan.groups().len() + chunks - lone + halves
        );
    }

    #[test]
    fn growing_audio_leaves_a_group_without_a_known_end_to_the_final_pass() {
        // 10 s, pause, 5 s, pause, then speech still going at the end. All
        // three fit in one group so far.
        let samples = burst_audio(30.0, &[(0.0, 10.0, 1), (12.0, 5.0, 2), (20.0, 10.0, 3)]);
        let growing = DecodePlan::for_growing_source(&samples, 30 * S);
        // The open chunk may still grow past the target: no cut yet.
        assert_eq!(growing.groups().len(), 1);
        assert!(growing.finished_groups().is_empty());
        assert!(growing.cuts().is_empty());
        // Once the open chunk is too long to fit, the group before it ends.
        let samples = burst_audio(50.0, &[(0.0, 10.0, 1), (12.0, 5.0, 2), (20.0, 30.0, 3)]);
        let growing = DecodePlan::for_growing_source(&samples, 30 * S);
        assert_eq!(growing.finished_groups().len(), 1);
        let closed = growing.groups()[0].end();
        assert_eq!(
            growing.cuts(),
            &[closed + crate::transcribe::VAD_CLOSE_PAUSE_SAMPLES]
        );
        // The complete plan of the same audio has a cut at its end.
        let complete = DecodePlan::for_source(&samples, 30 * S);
        assert_eq!(complete.cuts().last(), Some(&samples.len()));
        assert_eq!(complete.finished_groups().len(), complete.groups().len());
    }

    #[test]
    fn a_span_between_cuts_matches_the_whole_source_plan() {
        let (samples, _) = fixture();
        let plan = DecodePlan::for_source(&samples, 30 * S);
        let cuts: Vec<usize> = std::iter::once(0)
            .chain(plan.cuts().iter().copied())
            .collect();
        assert!(cuts.len() > 4);
        for pair in cuts.windows(2) {
            assert!(
                plan.matches_span(&samples[pair[0]..pair[1]], pair[0], 30 * S),
                "span {pair:?}"
            );
        }
        // A span over several groups matches as well.
        assert!(plan.matches_span(&samples[cuts[1]..cuts[4]], cuts[1], 30 * S));
        // Edges inside a group do not.
        let g = (1..plan.groups().len())
            .find(|&g| plan.groups()[g].chunks.len() > 1)
            .unwrap();
        let inside = plan.groups()[g].chunks[0].1 + S / 10;
        assert!(!plan.matches_span(&samples[cuts[g]..inside], cuts[g], 30 * S));
        assert!(!plan.matches_span(&samples[inside..cuts[g + 1]], inside, 30 * S));
        // Another target gives other groups.
        assert!(!plan.matches_span(&samples[cuts[0]..cuts[4]], 0, 25 * S));
    }

    #[test]
    fn silence_has_no_groups_and_matches_any_silent_span() {
        let samples = vec![0.0; 90 * S];
        let plan = DecodePlan::for_source(&samples, 30 * S);
        assert!(plan.groups().is_empty());
        assert_eq!(plan.cuts(), &[samples.len()]);
        assert!(plan.matches_span(&samples[S..40 * S], S, 30 * S));
    }

    #[test]
    fn decode_groups_preserve_word_timings_across_omitted_pauses_and_clock_offset() {
        use crate::diarize::{apply_speakers_with_segments, DiarizationResult, SpeakerSegment};
        use crate::transcribe::finish_chunk_lines;

        // Two chunks separated by a 60s pause: group_runs cuts the pause down to
        // 1s (0.5s after chunk 1 + 0.5s before chunk 2), so chunk 2 starts at
        // joined time 4.0s while sitting at planned time 70.0s.
        let samples = burst_audio(76.0, &[(2.0, 3.0, 1), (70.0, 4.0, 2)]);
        let chunks = chunks_of(&[(2.0, 5.0), (70.0, 74.0)]);
        let groups = pack_groups(&chunks, 30 * S);
        assert_eq!(groups.len(), 1);
        let clock_offset = 100 * S;

        let mut decoder = |_audio: &[f32]| -> Result<Option<DecodedAudio>, TranscribeError> {
            Ok(Some(DecodedAudio {
                segments: vec![
                    TimedText {
                        start: 0.2,
                        end: 2.2,
                        text: "First chunk".to_string(),
                        words: vec![
                            WordTiming {
                                start: 0.2,
                                end: 1.0,
                                text: "First".to_string(),
                            },
                            WordTiming {
                                start: 1.2,
                                end: 2.2,
                                text: "chunk".to_string(),
                            },
                        ],
                    },
                    // Joined time 4.2..7.4 maps across the omitted pause to
                    // planned time 70.2..73.4 (+100s clock_offset => 170.2..173.4).
                    TimedText {
                        start: 4.2,
                        end: 7.4,
                        text: "Alice asks Bob answers".to_string(),
                        words: vec![
                            WordTiming {
                                start: 4.2,
                                end: 4.8,
                                text: "Alice".to_string(),
                            },
                            WordTiming {
                                start: 4.9,
                                end: 5.5,
                                text: "asks".to_string(),
                            },
                            WordTiming {
                                start: 6.1,
                                end: 6.7,
                                text: "Bob".to_string(),
                            },
                            WordTiming {
                                start: 6.8,
                                end: 7.4,
                                text: "answers".to_string(),
                            },
                        ],
                    },
                ],
                stats: FilterStats::default(),
            }))
        };

        let chunk_lines = decode_groups(&mut decoder, &samples, &groups, clock_offset).unwrap();
        assert_eq!(chunk_lines.lines.len(), 2);
        assert_eq!(chunk_lines.segments.len(), 2);
        assert!((chunk_lines.segments[0].start - 102.2).abs() < 0.05);
        assert!((chunk_lines.segments[1].start - 170.2).abs() < 0.05);
        assert!((chunk_lines.segments[1].end - 173.4).abs() < 0.05);
        assert!((chunk_lines.segments[1].words[2].start - 172.1).abs() < 0.05);

        let result = finish_chunk_lines(chunk_lines).expect("decoded lines");
        let diarization = DiarizationResult {
            segments: vec![
                SpeakerSegment {
                    speaker: "SPEAKER_1".to_string(),
                    start: 100.0,
                    end: 171.8,
                },
                SpeakerSegment {
                    speaker: "SPEAKER_2".to_string(),
                    start: 171.8,
                    end: 176.0,
                },
            ],
            num_speakers: 2,
            ..Default::default()
        };

        let labeled = apply_speakers_with_segments(&result.text, &result.segments, &diarization);
        assert_eq!(
            labeled,
            "[SPEAKER_1 1:42] First chunk\n[SPEAKER_1 2:50] Alice asks\n[SPEAKER_2 2:52] Bob answers\n"
        );
    }

    #[test]
    fn word_and_segment_end_at_joined_splice_stays_in_preceding_run() {
        // Two runs separated by 65s of omitted silence:
        // Run 0: source 0..5s -> joined 0..5s
        // Run 1: source 70..75s -> joined 5..10s
        let runs = vec![
            Run {
                source: 0,
                joined: 0,
                len: 5 * S,
            },
            Run {
                source: 70 * S,
                joined: 5 * S,
                len: 5 * S,
            },
        ];

        // A word ending right at joined 5.0s belongs to the end of Run 0 (5.0s),
        // NOT the start of Run 1 (70.0s).
        assert_eq!(joined_end_secs_to_planned_secs(&runs, 5.0), 5.0);
        // A word starting right at joined 5.0s belongs to the start of Run 1 (70.0s).
        assert_eq!(joined_start_secs_to_planned_secs(&runs, 5.0), 70.0);
        // Interior times map identically.
        assert_eq!(joined_start_secs_to_planned_secs(&runs, 2.5), 2.5);
        assert_eq!(joined_end_secs_to_planned_secs(&runs, 2.5), 2.5);
        assert_eq!(joined_end_secs_to_planned_secs(&runs, 0.0), 0.0);

        // Fractional centisecond boundary where `4.03 * 16000.0 = 64480.00000000001`:
        // integer sample rounding must keep end at 4.03s instead of jumping to 70.0s!
        let frac_runs = vec![
            Run {
                source: 0,
                joined: 0,
                len: 64_480,
            },
            Run {
                source: 70 * S,
                joined: 64_480,
                len: 5 * S,
            },
        ];
        assert!((joined_end_secs_to_planned_secs(&frac_runs, 4.03) - 4.03).abs() < 1e-6);
        assert_eq!(joined_start_secs_to_planned_secs(&frac_runs, 4.03), 70.0);

        // `place_segment` fallback (no overlapping speech stretch) at 4.02s
        // where `4.02 * 16000.0 = 64319.99999999999`: must round to sample 64320
        // and select Run 1 (70.0s) instead of falling before the omitted pause.
        let fallback_runs = vec![
            Run {
                source: 0,
                joined: 0,
                len: 64_320,
            },
            Run {
                source: 70 * S,
                joined: 64_320,
                len: 5 * S,
            },
        ];
        let seg = TimedText {
            start: 4.02,
            end: 4.50,
            text: "Hello".into(),
            words: Vec::new(),
        };
        let (at, stretch) = place_segment(&[], &fallback_runs, &seg);
        assert!(stretch.is_none());
        assert_eq!(at, (70 * S) as f64);
    }

    #[test]
    fn a_segment_spanning_multiple_stretches_or_chunks_is_not_duplicated() {
        // Two chunks in one group separated by a 3 s pause (cut to 1 s in the
        // joined decoder audio), where Whisper emits one continuous sentence
        // spanning both chunks. The time of the line does not prove that the
        // words of chunk 1 are in it, so the chunks are decoded alone. Each word
        // must come once.
        let samples = burst_audio(14.0, &[(1.0, 3.0, 1), (7.0, 3.0, 2)]);
        let plan = DecodePlan::for_source(&samples, 30 * S);
        assert_eq!(plan.groups().len(), 1);
        assert_eq!(plan.groups()[0].chunks.len(), 2);

        let mut calls = 0;
        let mut decoder = |audio: &[f32]| -> Result<Option<DecodedAudio>, TranscribeError> {
            calls += 1;
            let dur = audio.len() as f64 / S as f64;
            let text = match calls {
                1 => "Single sentence across both chunks.",
                2 => "across both chunks.",
                _ => "Single sentence",
            };
            Ok(Some(DecodedAudio {
                segments: vec![TimedText {
                    start: 0.0,
                    end: dur,
                    text: text.into(),
                    words: Vec::new(),
                }],
                stats: FilterStats::default(),
            }))
        };
        let out = decode_groups(&mut decoder, &samples, plan.groups(), 0).unwrap();
        assert_eq!(calls, 3, "one try for each chunk of the group at most");
        assert_eq!(
            out.lines,
            ["[0:01] Single sentence", "[0:07] across both chunks."]
        );
    }

    #[test]
    fn a_tiny_boundary_bleed_into_next_chunk_still_retries_lost_chunk() {
        // Two chunks in one group where Whisper's segment for chunk 0 ends only
        // 50 ms past the start of chunk 1 (< SPEECH_START_MIN_SAMPLES). Chunk 1
        // is still genuinely uncovered and must be retried alone.
        let samples = burst_audio(14.0, &[(1.0, 3.0, 1), (7.0, 3.0, 2)]);
        let plan = DecodePlan::for_source(&samples, 30 * S);
        assert_eq!(plan.groups().len(), 1);
        assert_eq!(plan.groups()[0].chunks.len(), 2);
        let runs = group_runs(&plan.groups()[0].chunks);
        let chunk1_joined_start =
            joined_position(&runs, plan.groups()[0].chunks[1].0) as f64 / S as f64;

        let mut calls = 0;
        let mut decoder = |audio: &[f32]| -> Result<Option<DecodedAudio>, TranscribeError> {
            calls += 1;
            if audio.len() > 5 * S {
                Ok(Some(DecodedAudio {
                    segments: vec![TimedText {
                        start: 0.0,
                        end: chunk1_joined_start + 0.05,
                        text: "First chunk only.".into(),
                        words: Vec::new(),
                    }],
                    stats: FilterStats::default(),
                }))
            } else {
                Ok(Some(DecodedAudio {
                    segments: vec![TimedText {
                        start: 0.0,
                        end: 2.8,
                        text: "Recovered second chunk.".into(),
                        words: Vec::new(),
                    }],
                    stats: FilterStats::default(),
                }))
            }
        };
        let out = decode_groups(&mut decoder, &samples, plan.groups(), 0).unwrap();
        assert_eq!(
            calls, 2,
            "tiny 50ms bleed must not suppress lost-speech retry"
        );
        assert_eq!(
            out.lines,
            vec!["[0:01] First chunk only.", "[0:07] Recovered second chunk."]
        );
    }

    #[test]
    fn non_speech_sound_tag_helper_distinguishes_tags_from_spoken_words() {
        assert!(!line_has_spoken_words(""));
        assert!(!line_has_spoken_words("   ...  "));
        assert!(!line_has_spoken_words("[Laughter]"));
        assert!(!line_has_spoken_words("[Multiple voices]"));
        assert!(!line_has_spoken_words("[inaudible]"));
        assert!(!line_has_spoken_words("[Sounds of a computer room]"));
        assert!(!line_has_spoken_words("(music) [laughter] ..."));
        assert!(!line_has_spoken_words("♪ ♪"));

        assert!(line_has_spoken_words(
            "[Laughter] I can't remember what I'm supposed to do."
        ));
        assert!(line_has_spoken_words("Hello (inaudible) world"));
        assert!(line_has_spoken_words("[unclosed real speech"));
        assert!(line_has_spoken_words("小林さんこんにちは"));
    }

    #[test]
    fn a_sound_tag_spanning_a_group_does_not_suppress_lost_speech_retry() {
        // Reproduces Discussion #1375 (@RazorII): Whisper emits a single
        // `[Laughter]` line spanning a multi-chunk group. Because the line has
        // no spoken words, neither chunk is covered and both must retry alone
        // to recover the real speech.
        let samples = burst_audio(14.0, &[(1.0, 3.0, 1), (7.0, 3.0, 2)]);
        let plan = DecodePlan::for_source(&samples, 30 * S);
        assert_eq!(plan.groups().len(), 1);
        assert_eq!(plan.groups()[0].chunks.len(), 2);

        let mut calls = 0;
        let mut decoder = |audio: &[f32]| -> Result<Option<DecodedAudio>, TranscribeError> {
            calls += 1;
            let dur = audio.len() as f64 / S as f64;
            if calls == 1 {
                Ok(Some(DecodedAudio {
                    segments: vec![TimedText {
                        start: 0.0,
                        end: dur,
                        text: "[Laughter]".into(),
                        words: Vec::new(),
                    }],
                    stats: FilterStats::default(),
                }))
            } else {
                let text = if calls == 2 {
                    "First chunk recovered."
                } else {
                    "Second chunk recovered."
                };
                Ok(Some(DecodedAudio {
                    segments: vec![TimedText {
                        start: 0.0,
                        end: dur.min(2.8),
                        text: text.into(),
                        words: Vec::new(),
                    }],
                    stats: FilterStats::default(),
                }))
            }
        };

        let out = decode_groups(&mut decoder, &samples, plan.groups(), 0).unwrap();
        assert_eq!(
            calls, 3,
            "a tag-only [Laughter] line spanning the group must retry both uncovered chunks"
        );
        assert_eq!(
            out.lines,
            vec![
                "[0:01] First chunk recovered.",
                "[0:07] Second chunk recovered."
            ]
        );
    }
}
