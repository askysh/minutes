use super::*;

const TARGET: usize = WHISPER_GROUP_TARGET_SAMPLES;
const WINDOW: usize = 512;
const LOUD: f32 = 0.2;
/// Heard as speech only after loud speech in the same run.
const SOFT: f32 = 0.02;

/// A detector with the rules of whisper.cpp for Silero: windows of 512 samples from the
/// start of the audio, 250 ms of speech or more, speech ends after 100 ms of silence,
/// pauses under 200 ms are joined, 30 ms of padding. Like Silero, it remembers: it hears
/// [`SOFT`] speech only for 20 s after loud speech. So it hears other speech in a part of
/// a recording than in the whole of it.
pub(crate) fn fake_silero(samples: &[f32]) -> Result<Vec<(usize, usize)>, String> {
    let mut raw: Vec<(usize, usize)> = Vec::new();
    let mut start = None;
    let mut quiet_from = None;
    let mut loud_at: Option<usize> = None;
    let mut close = |from: usize, to: usize| {
        if to - from > RATE / 4 {
            raw.push((from, to));
        }
    };
    for (index, window) in samples.chunks(WINDOW).enumerate() {
        let at = index * WINDOW;
        // The tests use parts of one level, so a few samples are enough.
        let level = window[0]
            .max(window[window.len() / 2])
            .max(window[window.len() - 1]);
        if level > LOUD / 2.0 {
            loud_at = Some(at);
        }
        let remembers = loud_at.is_some_and(|loud| at < loud + 20 * RATE);
        if level > LOUD / 2.0 || (level > SOFT / 2.0 && remembers) {
            start.get_or_insert(at);
            quiet_from = None;
        } else if let Some(from) = start {
            let quiet = *quiet_from.get_or_insert(at);
            if at + WINDOW - quiet >= RATE / 10 {
                close(from, quiet);
                start = None;
                quiet_from = None;
            }
        }
    }
    if let Some(from) = start {
        close(from, samples.len());
    }
    let mut joined: Vec<(usize, usize)> = Vec::new();
    for (from, to) in raw {
        match joined.last_mut() {
            Some(last) if from - last.1 < RATE / 5 => last.1 = to,
            _ => joined.push((from, to)),
        }
    }
    let pad = 3 * RATE / 100;
    Ok(joined
        .into_iter()
        .map(|(from, to)| (from.saturating_sub(pad), (to + pad).min(samples.len())))
        .collect())
}

struct Random(u64);

impl Random {
    fn next(&mut self, below: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % below as u64) as usize
    }
}

/// Audio from `(level, samples)` parts.
fn audio(parts: &[(f32, usize)]) -> Vec<f32> {
    let mut samples = Vec::new();
    for &(level, len) in parts {
        samples.resize(samples.len() + len, level);
    }
    samples
}

fn seconds(parts: &[(f32, f32)]) -> Vec<f32> {
    let parts: Vec<_> = parts
        .iter()
        .map(|&(level, seconds)| (level, (seconds * RATE as f32) as usize))
        .collect();
    audio(&parts)
}

/// Speech and pauses of all lengths that matter to a rule: short sounds, gaps between
/// words, pauses near 0.8 s, monologues over 45 s and silences of minutes.
fn conversation(random: &mut Random, len: usize) -> Vec<f32> {
    let mut parts = Vec::new();
    let mut total = 0;
    while total < len {
        let speech = match random.next(20) {
            0 => 45 * RATE + random.next(60 * RATE),
            1..=4 => random.next(RATE / 2),
            _ => random.next(12 * RATE),
        };
        let pause = match random.next(20) {
            0 => 30 * RATE + random.next(120 * RATE),
            1..=6 => random.next(RATE / 3),
            7..=13 => RATE / 2 + random.next(RATE / 2),
            _ => random.next(5 * RATE),
        };
        let level = if random.next(5) == 0 { SOFT } else { LOUD };
        parts.extend([(level, speech), (0.0, pause)]);
        total += speech + pause;
    }
    let mut samples = audio(&parts);
    samples.truncate(len);
    samples
}

fn plan(samples: &[f32]) -> DecodePlan {
    plan_complete(&mut fake_silero, samples, TARGET).unwrap()
}

fn spans_while_recording(samples: &[f32], mut poll: impl FnMut() -> usize) -> Vec<PlannedSpan> {
    let mut growing = GrowingPlan::new(fake_silero, TARGET);
    let mut spans = Vec::new();
    let mut rest = samples;
    while !rest.is_empty() {
        let (next, after) = rest.split_at(poll().clamp(1, rest.len()));
        spans.extend(growing.push(next).unwrap());
        rest = after;
    }
    spans
}

/// Checks the spans that a host gets while recording against the plan of the final pass.
/// Returns how much of the audio they cover.
fn check_spans(samples: &[f32], spans: &[PlannedSpan]) -> usize {
    let whole = plan(samples);
    let mut covered = 0;
    for span in spans {
        let (start, end) = (span.range.start as usize, span.range.end as usize);
        assert_eq!(start, covered, "spans follow each other");
        covered = end;
        let alone = plan(&samples[start..end]);
        assert_eq!(!alone.groups().is_empty(), span.has_speech, "{span:?}");
        assert_eq!(whole.has_span(start, end), span.has_speech, "{span:?}");
        assert!(whole.matches_span_plan(start, end, &alone), "{span:?}");
    }
    covered
}

#[test]
fn spans_of_a_recording_have_the_groups_of_the_final_pass() {
    for seed in 1..40 {
        let mut random = Random(seed * 7919);
        let len = 300 * RATE + random.next(600 * RATE);
        let samples = conversation(&mut random, len);
        let spans = spans_while_recording(&samples, || random.next(9 * RATE));
        assert!(!spans.is_empty(), "seed {seed}");
        check_spans(&samples, &spans);
    }
}

#[test]
fn the_plan_does_not_depend_on_how_the_audio_arrives() {
    for seed in 1..15 {
        let mut random = Random(seed * 104_729);
        let samples = conversation(&mut random, 500 * RATE);
        let small = spans_while_recording(&samples, || RATE / 10);
        let large = spans_while_recording(&samples, || 47 * RATE);
        let shared = small.len().min(large.len());
        assert!(shared > 0, "seed {seed}");
        assert_eq!(small[..shared], large[..shared], "seed {seed}");
    }
}

#[test]
fn any_span_between_two_cuts_is_planned_alone_like_in_the_whole_source() {
    for seed in 1..15 {
        let mut random = Random(seed * 1_299_709);
        let samples = conversation(&mut random, 700 * RATE);
        let whole = plan(&samples);
        let mut starts = vec![0];
        starts.extend(whole.cuts());
        starts.extend(whole.rests());
        for &start in &starts {
            for &end in whole.cuts().iter().filter(|&&end| end > start) {
                let alone = plan(&samples[start..end]);
                assert!(
                    whole.matches_span_plan(start, end, &alone),
                    "seed {seed}, {start}..{end}"
                );
            }
        }
    }
}

#[test]
fn a_stop_at_any_moment_keeps_the_spans() {
    let mut random = Random(42);
    let samples = conversation(&mut random, 260 * RATE);
    let spans = spans_while_recording(&samples, || RATE / 2);
    for stop in (0..samples.len()).step_by(RATE * 7 / 10) {
        let until_stop: Vec<_> = spans_while_recording(&samples[..stop], || RATE / 2);
        assert_eq!(until_stop, spans[..until_stop.len()]);
        check_spans(&samples[..stop], &until_stop);
    }
}

#[test]
fn a_long_speech_without_a_pause_is_split_at_45_s() {
    let samples = seconds(&[(LOUD, 200.0)]);
    let whole = plan(&samples);
    assert_eq!(whole.cuts()[..4], [45, 90, 135, 180].map(|s| s * RATE));
    let spans = spans_while_recording(&samples, || RATE);
    // The rest cannot join the 45 s before it, so only the rest is open.
    assert_eq!(check_spans(&samples, &spans), 180 * RATE);
}

#[test]
fn a_pause_ends_a_chunk_before_the_split_does() {
    // 0.3 s is a gap in a chunk of up to 30 s. After that it is where the chunk ends.
    let samples = seconds(&[
        (LOUD, 11.0),
        (0.0, 0.3),
        (LOUD, 11.0),
        (0.0, 0.3),
        (LOUD, 13.0),
        (0.0, 2.0),
    ]);
    let whole = plan(&samples);
    let ends: Vec<_> = whole.groups().iter().map(DecodeGroup::end).collect();
    assert_eq!(ends.len(), 2);
    let pause = (223 * RATE / 10, 226 * RATE / 10);
    assert!((pause.0..=pause.1).contains(&ends[0]), "{ends:?}");
    assert_eq!(
        whole.groups()[1].start(),
        ends[0],
        "no audio is lost or heard twice"
    );
}

#[test]
fn speech_keeps_200_ms_on_each_side() {
    let samples = seconds(&[(0.0, 5.0), (LOUD, 4.0), (0.0, 5.0)]);
    let whole = plan(&samples);
    let (start, end) = whole.groups()[0].chunks[0];
    let near = |at: usize, wanted: usize| at.abs_diff(wanted) <= 3 * RATE / 100 + 2 * WINDOW;
    assert!(near(start, 5 * RATE - PAD), "{start}");
    assert!(near(end, 9 * RATE + PAD), "{end}");
}

#[test]
fn minutes_of_silence_are_given_back_without_speech() {
    let samples = seconds(&[
        (0.0, 400.0),
        (LOUD, 20.0),
        (0.0, 1.0),
        (LOUD, 20.0),
        (0.0, 9.0),
    ]);
    let spans = spans_while_recording(&samples, || RATE);
    let silent = spans.iter().take_while(|span| !span.has_speech).count();
    assert!(silent > 0);
    assert_eq!(spans.len(), silent + 1, "{spans:?}");
    let spoken = spans[silent].range.start as usize;
    assert!((370 * RATE..400 * RATE).contains(&spoken), "{spoken}");
    check_spans(&samples, &spans);
}

#[test]
fn a_stem_with_a_word_each_minute_and_a_half_keeps_little_audio() {
    let parts: Vec<_> = (0..20).flat_map(|_| [(LOUD, 1.0), (0.0, 89.0)]).collect();
    let samples = seconds(&parts);
    let mut growing = GrowingPlan::new(fake_silero, TARGET);
    let mut spans = Vec::new();
    for part in samples.chunks(RATE) {
        spans.extend(growing.push(part).unwrap());
        assert!(growing.audio.len() < 60 * RATE, "{}", growing.audio.len());
    }
    // About 12 words with their kept pauses fill one decoder call.
    assert_eq!(spans.len(), 1, "{spans:?}");
    check_spans(&samples, &spans);
}

/// Counts how often the detector hears each sample.
#[test]
fn the_detector_does_not_hear_the_same_audio_many_times() {
    for seed in 1..10 {
        let mut random = Random(seed * 15_485_863);
        let samples = conversation(&mut random, 900 * RATE);
        let mut heard = 0;
        let mut counting = |part: &[f32]| {
            heard += part.len();
            fake_silero(part)
        };
        plan_complete(&mut counting, &samples, TARGET).unwrap();
        let after_stop = heard as f64 / samples.len() as f64;
        let mut heard = 0;
        let mut growing = GrowingPlan::new(
            |part: &[f32]| {
                heard += part.len();
                fake_silero(part)
            },
            TARGET,
        );
        for part in samples.chunks(RATE / 10) {
            growing.push(part).unwrap();
        }
        drop(growing);
        let recording = heard as f64 / samples.len() as f64;
        println!("RESULT after Stop {after_stop:.2}, while recording {recording:.2}");
        assert!(after_stop < 4.0, "{after_stop}");
        assert!(recording < 4.0, "{recording}");
    }
}

#[test]
fn silence_has_no_groups() {
    let samples = vec![0.0; 200 * RATE];
    let whole = plan(&samples);
    assert!(whole.groups().is_empty());
    assert_eq!(whole.cuts(), &[samples.len()]);
    assert!(plan(&[]).groups().is_empty());
}

#[test]
fn an_edge_that_is_not_a_cut_is_no_span() {
    let mut random = Random(3);
    let samples = conversation(&mut random, 400 * RATE);
    let whole = plan(&samples);
    let cuts = whole.cuts();
    assert!(whole.has_span(cuts[0], cuts[2]));
    assert!(!whole.has_span(cuts[0] + 1, cuts[2]));
    assert!(!whole.has_span(cuts[0], cuts[2] - 1));
}

#[test]
fn a_detector_that_fails_gives_no_plan() {
    let mut broken = |_: &[f32]| Err("no model".to_string());
    assert!(plan_complete(&mut broken, &[0.0; RATE], TARGET).is_err());
}

/// The same checks with the real model:
/// MINUTES_VAD_MODEL=/path/ggml-silero-v6.2.0.bin MINUTES_REAL_STEM=/path/voice.wav
/// cargo test real_silero -- --ignored --nocapture
#[cfg(feature = "whisper")]
#[test]
#[ignore]
fn real_silero_spans_have_the_groups_of_the_final_pass() {
    let model = std::env::var("MINUTES_VAD_MODEL").expect("MINUTES_VAD_MODEL");
    let stem = std::env::var("MINUTES_REAL_STEM").expect("MINUTES_REAL_STEM");
    let samples = crate::transcribe::load_audio_samples_with_format(
        std::path::Path::new(&stem),
        Some("wav"),
        &crate::config::Config::default(),
    )
    .unwrap();
    let load = || crate::transcribe::Silero::load(std::path::Path::new(&model)).unwrap();
    let mut silero = load();
    let secs = |samples: usize| samples as f64 / RATE as f64;

    let heard = std::cell::Cell::new(0);
    let started = std::time::Instant::now();
    let one_pass = silero.speech(&samples).unwrap();
    let one_pass_time = started.elapsed().as_secs_f64();
    let mut counting = |part: &[f32]| {
        heard.set(heard.get() + part.len());
        silero.speech(part)
    };
    let whole = plan_complete(&mut counting, &samples, TARGET).unwrap();
    let after_stop = heard.get();
    let mut growing = GrowingPlan::new(&mut counting, TARGET);
    let mut spans = Vec::new();
    for part in samples.chunks(RATE / 10) {
        spans.extend(growing.push(part).unwrap());
    }
    let recording = heard.get() - after_stop;

    // Speech that one pass over the whole source hears and the plan leaves out.
    let mut left_out = vec![false; samples.len()];
    one_pass
        .iter()
        .for_each(|&(a, b)| left_out[a..b].fill(true));
    let chunks = whole.groups().iter().flat_map(|group| &group.chunks);
    chunks.for_each(|&(a, b)| left_out[a..b].fill(false));
    let left_out = left_out.iter().filter(|&&out| out).count();
    let mut accepted = 0;
    for span in &spans {
        let (start, end) = (span.range.start as usize, span.range.end as usize);
        let alone = plan_complete(&mut silero, &samples[start..end], TARGET).unwrap();
        assert!(whole.matches_span_plan(start, end, &alone), "{span:?}");
        assert_eq!(whole.has_span(start, end), span.has_speech, "{span:?}");
        accepted += end - start;
    }
    println!(
        "RESULT audio {:.0} s, one pass {one_pass_time:.2} s; heard {:.2} times after Stop, \
         {:.2} times while recording; {} chunks in {} groups; {:.1} s of the one-pass speech \
         left out; {} spans cover {:.0} s",
        secs(samples.len()),
        after_stop as f64 / samples.len() as f64,
        recording as f64 / samples.len() as f64,
        whole.chunk_count(),
        whole.groups().len(),
        secs(left_out),
        spans.len(),
        secs(accepted),
    );
}
