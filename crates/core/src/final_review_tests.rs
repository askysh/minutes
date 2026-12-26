//! Last review of the recovery of lost audio: normal recordings against v0.34.2.
//!
//! Random stalls, jitter and bursts go through the mixer of a call and through the queue
//! of an in-person recording, on a fake clock. `final_review_reference` is the old mixer.

// The two sides are numbered, and most arrays here have an entry for each.
#![allow(clippy::needless_range_loop)]

use super::*;
use crate::streaming::{ChunkAccumulator, SourceRole};
use std::time::Duration;

#[path = "final_review_reference.rs"]
mod reference;

#[derive(Clone, Copy)]
struct Random(u64);

impl Random {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    fn below(&mut self, limit: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) % limit.max(1)
    }
}

/// How the packets of a device arrive. Nothing is ever lost.
#[derive(Clone, Copy, Debug)]
struct Weather {
    /// A stall is up to so many ms long.
    stall_ms: u64,
    jitter_us: u64,
    /// The time between two packets of the audio that was late.
    burst_us: u64,
    /// Both sides stall at the same moment.
    together: bool,
    /// Mean time between two stalls.
    every_ms: u64,
    /// How wrong the clock of a device can be, in parts per million.
    ppm: u64,
}

/// When each packet of 10 ms arrives, in microseconds, and always in order.
fn arrivals(
    random: &mut Random,
    stalls: &[(u64, u64)],
    weather: Weather,
    length_ms: u64,
) -> Vec<u64> {
    let ppm = random.below(2 * weather.ppm + 1) as i64 - weather.ppm as i64;
    let mut last = 0;
    let mut stall = stalls.iter().peekable();
    (0..length_ms / 10)
        .map(|packet| {
            let captured = (packet + 1) * 10_000;
            let captured = captured.saturating_add_signed(captured as i64 * ppm / 1_000_000);
            while stall.next_if(|(at, long)| at + long <= captured).is_some() {}
            let until = stall.peek().filter(|(at, _)| *at <= captured);
            let due = until.map_or(captured, |(at, long)| at + long);
            let due = due + random.below(weather.jitter_us + 1);
            last = due.max(last + weather.burst_us.min(9_900));
            last
        })
        .collect()
}

fn stalls(random: &mut Random, weather: Weather, length_ms: u64) -> Vec<(u64, u64)> {
    let mut at = 2_500 + random.below(weather.every_ms);
    let mut all = Vec::new();
    while at + weather.stall_ms + 2_000 < length_ms {
        let long = random.below(weather.stall_ms + 1);
        all.push((at * 1_000, long * 1_000));
        at += long + weather.every_ms / 2 + random.below(weather.every_ms);
    }
    all
}

type Slot = [Option<Vec<f32>>; 2];

struct Outcome {
    /// Chunks that the old file has and the new one does not, per side.
    lost: [usize; 2],
    /// Slots of silence that only the new file has.
    longer: i64,
    same: bool,
    /// The most slots that waited at one time.
    held: usize,
    /// The longest time in ms in which nothing was written.
    quiet_ms: u64,
}

/// Runs both mixers with the same chunks. `write` gets the slots of the old one, and then
/// of the new one.
fn call(
    seed: u64,
    weather: Weather,
    length_ms: u64,
    mut write: impl FnMut(usize, &Slot),
) -> Outcome {
    let mut random = Random::new(seed);
    let shared = stalls(&mut random, weather, length_ms);
    let sides = [0, 1].map(|_| {
        let own = stalls(&mut random, weather, length_ms);
        let stalls = if weather.together { &shared } else { &own };
        arrivals(&mut random, stalls, weather, length_ms)
    });
    let origin = Instant::now();
    let at = |us: u64| origin + Duration::from_micros(us);
    let mut new = DualSourceSlots {
        by_time: Some(origin),
        ..Default::default()
    };
    let mut old = reference::DualSourceSlots::default();
    let mut parts = [ChunkAccumulator::new(), ChunkAccumulator::new()];
    let mut next = [0_usize; 2];
    let mut sent = [0_usize; 2];
    let mut kept = [0_usize; 2];
    let (mut hashes, mut counts) = ([0_u64; 2], [0_u64; 2]);
    let (mut held, mut quiet_ms, mut wrote) = (0, 0, 0);
    let mut put = |which: usize, slot: &Slot| {
        for side in slot {
            let mark = side
                .as_ref()
                .map_or(0, |chunk| 1 + chunk[0] as u64 * 16 + chunk[1599] as u64);
            hashes[which] = (hashes[which] ^ mark)
                .wrapping_mul(0x100_0000_01B3)
                .rotate_left(17);
        }
        counts[which] += 1;
        write(which, slot);
    };
    let mut now = 0;
    let end = sides
        .iter()
        .filter_map(|side| side.last())
        .max()
        .copied()
        .unwrap()
        + 700_000;
    while now < end {
        now += 5_000 + random.below(20_000);
        for side in 0..2 {
            while sides[side].get(next[side]).is_some_and(|due| *due <= now) {
                let (packet, due) = (next[side], sides[side][next[side]]);
                next[side] += 1;
                parts[side].push(&[1.0 + packet as f32; 160], |index, samples| {
                    sent[side] += 1;
                    let chunk = AudioChunk {
                        samples,
                        rms: 0.0,
                        timestamp: at(due),
                        index,
                        source: SourceRole::Default,
                    };
                    match side {
                        0 => {
                            old.queue_voice(chunk.clone(), false);
                            new.queue_voice(chunk, false);
                        }
                        _ => {
                            old.queue_system(chunk.clone());
                            new.queue_system(chunk);
                        }
                    }
                });
            }
        }
        let safe = old.safe_slot();
        while let Some(slot) = old.next_slot.filter(|slot| Some(*slot) <= safe) {
            old.next_slot = Some(slot + 1);
            put(
                0,
                &[
                    old.voice.samples.remove(&slot),
                    old.system.samples.remove(&slot),
                ],
            );
        }
        let complete = new.complete_slot(at(now), false);
        while let Some(slot) = new.take_slot(complete) {
            (0..2).for_each(|side| kept[side] += usize::from(slot[side].is_some()));
            put(1, &slot);
            wrote = now;
        }
        quiet_ms = quiet_ms.max((now - wrote) / 1_000);
        let waits = |side: &PendingSourceSlots| side.samples.len() + side.waiting.len();
        held = held.max(waits(&new.voice) + waits(&new.system));
    }
    let safe = old.last_slot();
    while let Some(slot) = old.next_slot.filter(|slot| Some(*slot) <= safe) {
        old.next_slot = Some(slot + 1);
        put(
            0,
            &[
                old.voice.samples.remove(&slot),
                old.system.samples.remove(&slot),
            ],
        );
    }
    let complete = new.complete_slot(at(now), true);
    while let Some(slot) = new.take_slot(complete) {
        (0..2).for_each(|side| kept[side] += usize::from(slot[side].is_some()));
        put(1, &slot);
    }
    Outcome {
        lost: [sent[0] - kept[0], sent[1] - kept[1]],
        longer: counts[1] as i64 - counts[0] as i64,
        same: hashes[0] == hashes[1] && counts[0] == counts[1],
        held,
        quiet_ms,
    }
}

/// Runs the queue of an in-person recording. Returns the samples that are silence, the
/// packets that are missing or in the wrong order, and the longest wait in ms.
fn in_person(seed: u64, weather: Weather, length_ms: u64) -> (u64, u64, u64) {
    let mut random = Random::new(seed);
    let stalls = stalls(&mut random, weather, length_ms);
    let arrivals = arrivals(&mut random, &stalls, weather, length_ms);
    let queue = Arc::new(CaptureWriteQueue::new(CAPTURE_WRITE_QUEUE_SAMPLES));
    let mut reader = CaptureReader::new(Arc::clone(&queue));
    let start = queue.started;
    let (mut silence, mut wrong, mut expected, mut quiet) = (0, 0, 0_u64, 0);
    let mut wrote = 0;
    let mut batch = [0.0; 1_600];
    let mut read = |reader: &mut CaptureReader| {
        let mut any = false;
        loop {
            let count = reader.take(&mut batch);
            if count == 0 {
                return any;
            }
            any = true;
            for sample in &batch[..count] {
                if *sample == 0.0 {
                    silence += 1;
                } else {
                    wrong += u64::from(*sample != (1 + expected / 160) as f32);
                    expected += 1;
                }
            }
        }
    };
    for (packet, due) in arrivals.iter().enumerate() {
        queue.push_packet(
            &[1.0 + packet as f32; 160],
            false,
            start + Duration::from_micros(*due),
        );
        if read(&mut reader) {
            wrote = *due;
        }
        quiet = quiet.max((due - wrote) / 1_000);
    }
    queue.finish();
    read(&mut reader);
    wrong += arrivals.len() as u64 * 160 - expected;
    assert!(!queue.overrun.load(Ordering::Relaxed));
    (silence, wrong, quiet)
}

fn weather(stall_ms: u64, jitter_ms: u64, burst_us: u64, together: bool) -> Weather {
    Weather {
        stall_ms,
        jitter_us: jitter_ms * 1_000,
        burst_us,
        together,
        every_ms: 4_000,
        ppm: 100,
    }
}

/// How the new code differs from v0.34.2 for each kind of stall. This only prints.
#[test]
#[ignore = "a table of measurements, for a release build"]
fn stalls_against_v0_34_2_measured() {
    std::thread::scope(|scope| {
        for stalls in [[390, 1_000], [1_400, 1_600], [2_000, 3_000]] {
            scope.spawn(move || {
                for stall in stalls {
                    for jitter in [0, 30, 60] {
                        for burst in [0, 3_000] {
                            measure(weather(stall, jitter, burst, false));
                            measure(weather(stall, jitter, burst, true));
                        }
                    }
                }
            });
        }
    });
}

fn measure(weather: Weather) {
    let (mut other, mut lost, mut longer, mut held, mut quiet) = (0, 0, 0, 0, 0);
    let (mut in_person_other, mut silent, mut wrong) = (0, 0, 0);
    for seed in 1..=200 {
        let outcome = call(seed, weather, 60_000, |_, _| {});
        other += u32::from(!outcome.same);
        lost += outcome.lost[0] + outcome.lost[1];
        longer += outcome.longer.unsigned_abs();
        held = held.max(outcome.held);
        quiet = quiet.max(outcome.quiet_ms);
        let (silence, bad, _) = in_person(seed, weather, 60_000);
        in_person_other += u32::from(silence + bad > 0);
        silent += silence / 16;
        wrong += bad;
    }
    let Weather {
        stall_ms,
        jitter_us,
        burst_us,
        together,
        ..
    } = weather;
    println!("stall<={stall_ms} jitter {} burst {burst_us}us together {together}: CALL {other}/200 differ, {lost} chunks lost, {longer} slots longer, held {held}, quiet {quiet} ms; IN PERSON {in_person_other}/200 differ, {silent} ms silence, {wrong} wrong", jitter_us / 1_000);
}

/// The three files of a call, byte for byte, for 200 random recordings on time.
#[test]
fn a_call_on_time_gives_the_files_of_v0_34_2() {
    let folder = tempfile::tempdir().unwrap();
    for seed in 1..=200 {
        let weather = weather(
            [0, 390, 1_300, 2_000][seed as usize % 4],
            seed % 21,
            0,
            seed % 3 == 0,
        );
        let path = |which: usize| folder.path().join(format!("{seed}-{which}.wav"));
        let mut writers = [0, 1].map(|which| Some(DualCaptureWriters::new(&path(which)).unwrap()));
        let outcome = call(seed, weather, 20_000, |which, [voice, system]| {
            // The packets have a level of up to 0.1, so that no two are the same.
            let level = |side: &Option<Vec<f32>>| {
                side.as_ref()
                    .map(|chunk| chunk.iter().map(|s| s / 20_000.0).collect())
            };
            let writers = writers[which].as_mut().unwrap();
            writers
                .write_slot(
                    &padded_slot(level(voice)),
                    &padded_slot(level(system)),
                    &None,
                )
                .unwrap();
        });
        for writers in &mut writers {
            writers.take().unwrap().finalize().unwrap();
        }
        let files = [0, 1].map(|which| {
            let stems = stem_paths_for(&path(which)).unwrap();
            [path(which), stems.voice, stems.system].map(|path| {
                let bytes = std::fs::read(&path).unwrap();
                std::fs::remove_file(path).unwrap();
                bytes
            })
        });
        assert!(files[0][0].len() > 500_000);
        assert!(
            files[0] == files[1] && outcome.same,
            "seed {seed}, {weather:?}: {:?}",
            outcome.lost
        );
    }
}

/// The late audio of one side still arrives while the other side pauses as well. To end
/// both waits after a fixed time would put silence into the files.
#[test]
fn a_call_with_late_audio_that_arrives_slowly_gives_the_audio_of_v0_34_2() {
    for seed in 1..=20 {
        let outcome = call(seed, weather(2_000, 0, 5_000, false), 60_000, |_, _| {});
        assert!(outcome.same, "seed {seed}: {:?}", outcome.lost);
    }
}

#[test]
fn an_in_person_recording_on_time_gives_the_audio_of_v0_34_2() {
    for seed in 1..=200 {
        let weather = weather(
            [0, 390, 1_000, 3_000][seed as usize % 4],
            seed % 21,
            0,
            false,
        );
        let (silence, wrong, _) = in_person(seed, weather, 20_000);
        assert_eq!((silence, wrong), (0, 0), "seed {seed}, {weather:?}");
    }
}

#[test]
#[ignore = "needs a release build"]
fn ninety_minutes_on_time_give_the_audio_of_v0_34_2() {
    const LENGTH: u64 = 90 * 60_000;
    std::thread::scope(|scope| {
        for seed in 1..=4 {
            scope.spawn(move || {
                let weather = weather(2_000, 20, 0, seed % 2 == 0);
                let outcome = call(seed, weather, LENGTH, |_, _| {});
                println!(
                    "call {seed}: same {}, lost {:?}, held {}",
                    outcome.same, outcome.lost, outcome.held
                );
                assert!(outcome.same, "seed {seed}");
                let stall_ms = 3_000;
                let (silence, wrong, _) = in_person(
                    seed,
                    Weather {
                        stall_ms,
                        ..weather
                    },
                    LENGTH,
                );
                assert_eq!((silence, wrong), (0, 0), "seed {seed}");
            });
        }
    });
}

/// The clocks of two devices drift apart, and then a shorter stall loses late audio.
#[test]
#[ignore = "a table of measurements, for a release build"]
fn stalls_with_drift_measured() {
    std::thread::scope(|scope| {
        for ppms in [[0, 100], [20, 50]] {
            scope.spawn(move || {
                for (ppm, stall_ms) in ppms.into_iter().flat_map(|ppm| [1_000, 2_000].map(|stall| (ppm, stall))) {
                    let (mut other, mut lost) = (0, 0);
                    for seed in 1..=10 {
                        let weather = Weather { ppm, ..weather(stall_ms, 10, 0, false) };
                        let outcome = call(seed, weather, 90 * 60_000, |_, _| {});
                        other += u32::from(!outcome.same);
                        lost += outcome.lost[0] + outcome.lost[1];
                    }
                    println!("90 minutes, up to {ppm} ppm, stall<={stall_ms}: {other}/10 differ, {lost} chunks lost");
                }
            });
        }
    });
}

/// Sides that send `on_ms` of audio and then lose `off_ms`, again and again.
/// Returns the most slots held, the longest time without a write, the chunks lost and
/// how far the two files are from the clock at the end, in slots.
fn blinking(sides: [(u64, u64, u64); 2], length_ms: u64) -> (usize, u64, usize, i64) {
    let origin = Instant::now();
    let at = |ms: u64| origin + Duration::from_millis(ms);
    let mut slots = DualSourceSlots {
        by_time: Some(origin),
        ..Default::default()
    };
    let mut index = [0; 2];
    let (mut sent, mut kept, mut held, mut wrote, mut quiet, mut count) = (0, 0, 0, 0, 0, 0_u64);
    let mut take = |slots: &mut DualSourceSlots, complete| {
        let mut any = false;
        while let Some([voice, call]) = slots.take_slot(complete) {
            kept += usize::from(voice.is_some()) + usize::from(call.is_some());
            count += 1;
            any = true;
        }
        any
    };
    for ms in (10..length_ms).step_by(10) {
        for side in 0..2 {
            let (from, on, off) = sides[side];
            let into = (ms + from) % (on + off);
            if ms % 100 != from % 100 || into >= on {
                continue;
            }
            let chunk = AudioChunk {
                samples: vec![1.0; 1_600],
                rms: 0.0,
                timestamp: at(ms),
                index: index[side],
                source: SourceRole::Default,
            };
            index[side] += 1;
            sent += 1;
            if side == 0 {
                slots.queue_voice(chunk, false)
            } else {
                slots.queue_system(chunk)
            }
        }
        let complete = slots.complete_slot(at(ms), false);
        if take(&mut slots, complete) {
            wrote = ms;
        }
        quiet = quiet.max(ms - wrote);
        let waits = |side: &PendingSourceSlots| side.samples.len() + side.waiting.len();
        held = held.max(waits(&slots.voice) + waits(&slots.system));
    }
    let complete = slots.complete_slot(at(length_ms), true);
    take(&mut slots, complete);
    (
        held,
        quiet,
        sent - kept,
        count as i64 - length_ms as i64 / 100,
    )
}

/// How much waits while both sides pause again and again for ten minutes.
#[test]
fn both_sides_pause_again_and_again() {
    let mut worst = (0, 0, 0, 0, String::new());
    for on in [100, 200, 300, 500, 1_000] {
        for off in [400, 500, 600, 900, 1_500] {
            for from in [0, 50, 300, 550] {
                let sides = [(0, on, off), (from, on, off)];
                let (held, quiet, lost, longer) = blinking(sides, 600_000);
                if quiet > 3_000 || lost > 0 || longer.abs() > 6 {
                    println!("on {on} off {off} from {from}: held {held}, quiet {quiet} ms, lost {lost}, {longer} slots from the clock");
                }
                if quiet > worst.1 {
                    worst = (held, quiet, lost, longer, format!("{sides:?}"));
                }
            }
        }
    }
    println!("the longest time without a write: {worst:?}");
    let one = blinking([(0, 100, 500), (0, 100_000, 0)], 600_000);
    println!("one side sends 100 ms and pauses 500 ms: {one:?}");
}

/// The recording can stop at any moment, and all that was heard is in the files.
#[test]
fn a_stop_during_a_wait_keeps_all_audio_of_a_call() {
    for stop in (3_000..7_000).step_by(30) {
        for side in 0..2 {
            let origin = Instant::now();
            let mut slots = DualSourceSlots {
                by_time: Some(origin),
                ..Default::default()
            };
            let (mut sent, mut kept) = ([0; 2], [0; 2]);
            for ms in (100..stop).step_by(100) {
                for who in 0..2 {
                    if who == side && (3_500..4_700).contains(&ms) {
                        continue;
                    }
                    let chunk = AudioChunk {
                        samples: vec![1.0; 1_600],
                        rms: 0.0,
                        timestamp: origin + Duration::from_millis(ms),
                        index: sent[who],
                        source: SourceRole::Default,
                    };
                    sent[who] += 1;
                    if who == 0 {
                        slots.queue_voice(chunk, false)
                    } else {
                        slots.queue_system(chunk)
                    }
                }
                let complete = slots.complete_slot(origin + Duration::from_millis(ms), false);
                while let Some(slot) = slots.take_slot(complete) {
                    (0..2).for_each(|who| kept[who] += u64::from(slot[who].is_some()));
                }
            }
            let complete = slots.complete_slot(origin + Duration::from_millis(stop), true);
            while let Some(slot) = slots.take_slot(complete) {
                (0..2).for_each(|who| kept[who] += u64::from(slot[who].is_some()));
            }
            assert_eq!(sent, kept, "stop at {stop} ms, side {side}");
        }
    }
}

#[test]
fn a_stop_during_a_wait_keeps_all_audio_in_person() {
    for stop in (3_000..5_500).step_by(10) {
        let queue = Arc::new(CaptureWriteQueue::new(CAPTURE_WRITE_QUEUE_SAMPLES));
        let mut reader = CaptureReader::new(Arc::clone(&queue));
        let (mut sent, mut heard, mut silent) = (0, 0, 0);
        let mut batch = [0.0; 1_600];
        let mut read = |reader: &mut CaptureReader| loop {
            let count = reader.take(&mut batch);
            if count == 0 {
                break;
            }
            let zeros = batch[..count].iter().filter(|s| **s == 0.0).count();
            silent += zeros;
            heard += count - zeros;
        };
        for ms in (10..=stop)
            .step_by(10)
            .filter(|ms| !(3_000..4_200).contains(ms))
        {
            queue.push_packet(
                &[0.5; 160],
                false,
                queue.started + Duration::from_millis(ms),
            );
            sent += 160;
            read(&mut reader);
        }
        queue.finish();
        read(&mut reader);
        assert_eq!(sent, heard, "stop at {stop} ms");
        let lost = if stop < 4_200 { 0 } else { 1_200 };
        assert!(
            (silent as i64 / 16 - lost).abs() <= 10,
            "stop at {stop}: {} ms",
            silent / 16
        );
    }
}

/// The microphone of a headset is late in a call: how far it is from the call side.
#[test]
fn a_late_microphone_is_in_its_place() {
    for late in [1_000, 1_430, 2_000, 2_770, 3_000, 9_990, 12_000] {
        let origin = Instant::now();
        let mut slots = DualSourceSlots {
            by_time: Some(origin),
            ..Default::default()
        };
        let mut parts = [ChunkAccumulator::new(), ChunkAccumulator::new()];
        let (mut apart, mut kept, mut sent) = (0.0_f32, 0, 0);
        let mut take = |slots: &mut DualSourceSlots, complete| {
            while let Some([voice, call]) = slots.take_slot(complete) {
                let call = call.expect("the call side has no gap");
                if let Some(voice) = voice {
                    kept += 1;
                    apart = apart.max((voice[0] - call[0]).abs());
                }
            }
        };
        for ms in (10..=20_000_u64).step_by(10) {
            for side in 0..2 {
                if side == 0 && ms <= late {
                    continue;
                }
                // Each sample is the time in ms of its packet.
                parts[side].push(&[ms as f32; 160], |index, samples| {
                    sent += usize::from(side == 0);
                    let timestamp = origin + Duration::from_millis(ms);
                    let chunk = AudioChunk {
                        samples,
                        rms: 0.0,
                        timestamp,
                        index,
                        source: SourceRole::Default,
                    };
                    if side == 0 {
                        slots.queue_voice(chunk, false)
                    } else {
                        slots.queue_system(chunk)
                    }
                });
            }
            let complete = slots.complete_slot(origin + Duration::from_millis(ms), false);
            take(&mut slots, complete);
        }
        let complete = slots.complete_slot(origin + Duration::from_millis(20_000), true);
        take(&mut slots, complete);
        println!(
            "late by {late} ms: {apart} ms apart, {} chunks lost",
            sent - kept
        );
        assert!(
            apart <= 50.0 && sent == kept,
            "{late}: {apart} ms, {sent} {kept}"
        );
    }
}

fn silent_guard(intent: Option<RecordingIntent>) -> RecordingSafetyGuard {
    let mut config = Config::default();
    config.recording.silence_reminder_secs = 0;
    config.recording.silence_auto_stop_secs = 600;
    config.recording.max_duration_secs = 0;
    config.recording.min_disk_space_mb = 0;
    let guard = RecordingSafetyGuard::new(&config.recording, Path::new("review.wav"));
    match intent {
        Some(intent) => guard.with_intent(intent),
        None => guard,
    }
}

/// When a silent recording stops by itself, in seconds, and how many questions it asked.
/// `answer` is the answer of the search for a call app at a time, or `None` if it hangs.
fn stops_at(
    intent: Option<RecordingIntent>,
    answer: fn(u64) -> Option<bool>,
) -> (Option<u64>, u32) {
    let mut guard = silent_guard(intent);
    let mut watch = CallAppWatch::new();
    let (start, mut asked) = (Instant::now(), 0);
    for second in 0..2 * 3_600 {
        let now = start + Duration::from_secs(second);
        let before = asked;
        let active = watch.is_active_at(&guard, now, || {
            asked += 1;
            let answer = answer(second);
            move || {
                answer.unwrap_or_else(|| {
                    std::thread::sleep(Duration::from_secs(20));
                    false
                })
            }
        });
        if asked != before && answer(second).is_some() {
            std::thread::sleep(Duration::from_millis(2));
        }
        if matches!(guard.check_at(0, active, now), SafetyAction::Stop(..)) {
            return (Some(second), asked);
        }
    }
    (None, asked)
}

#[test]
fn a_silent_recording_stops_by_itself() {
    let in_person = stops_at(None, |_| Some(false));
    let no_app = stops_at(Some(RecordingIntent::Call), |_| Some(false));
    let app = stops_at(Some(RecordingIntent::Call), |_| Some(true));
    let app_ends = stops_at(Some(RecordingIntent::Call), |second| Some(second < 3_000));
    let hangs = stops_at(Some(RecordingIntent::Call), |_| None);
    println!("in person {in_person:?}, no app {no_app:?}, app {app:?}, app ends at 3000 s {app_ends:?}, hangs {hangs:?}");
    assert_eq!(in_person, (Some(660), 0));
    assert!(
        no_app.0.is_some_and(|at| (1_260..1_270).contains(&at)),
        "{no_app:?}"
    );
    assert_eq!(app.0, None);
    assert!(
        app_ends.0.is_some_and(|at| (3_060..3_090).contains(&at)),
        "{app_ends:?}"
    );
}

/// When a silent recording stops that is checked at these seconds.
fn stops_when_checked(at: impl Iterator<Item = u64>) -> Option<u64> {
    let mut guard = silent_guard(None);
    let start = Instant::now();
    let mut stops = at.filter(|second| {
        let now = start + Duration::from_secs(*second);
        matches!(guard.check_at(0, false, now), SafetyAction::Stop(..))
    });
    stops.next()
}

/// The clock of Windows goes on while the computer sleeps. Nobody was silent then.
#[test]
fn sleep_is_no_silence() {
    for asleep_at in [100, 300, 630] {
        let awake = asleep_at + 7_200;
        let stops = stops_when_checked((0..asleep_at).chain(awake..20_000));
        let stops = stops.expect("the recording stops");
        let expected = 7_200 + 660;
        assert!(
            (expected - 10..=expected).contains(&stops),
            "{asleep_at}: {stops}"
        );
    }
}

/// The time between two checks can be long, also when the computer is only busy.
#[test]
fn a_slow_recording_also_stops_by_itself() {
    assert_eq!(stops_when_checked((0..2_000).step_by(10)), Some(660));
    for (pause, latest) in [(11, 750), (20, 1_340), (60, 4_020)] {
        let stops = stops_when_checked((0..9_000).step_by(pause));
        assert!(stops.is_some_and(|at| at <= latest), "{pause}: {stops:?}");
    }
}

/// No device ever opens.
struct Nothing<M>(std::marker::PhantomData<fn() -> M>);

impl<M: Microphone> MicrophoneSource for Nothing<M> {
    type Microphone = M;

    fn preferred(&self) -> Option<cpal::DeviceId> {
        None
    }

    fn side(&self) -> Side {
        Side::Microphone
    }

    fn open(&self, _attempt: u32, _origin: Instant) -> Result<M, CaptureError> {
        Err(CaptureError::DeviceNotFound)
    }
}

/// The user ends the call, switches the headset off, and forgets the recording. No device
/// opens after that, on either side.
#[test]
fn a_recording_with_no_device_stops_by_itself() {
    let start = Instant::now();
    let mut voice = MicrophoneRecovery::new(Nothing(Default::default()), start);
    let mut call = MicrophoneRecovery::new(Nothing(Default::default()), start);
    let mut in_person = MicrophoneRecovery::new(Nothing(Default::default()), start);
    let mut slots = DualSourceSlots::default();
    let queue = CaptureWriteQueue::new(CAPTURE_WRITE_QUEUE_SAMPLES);
    let mut stops = [None; 3];
    let mut guards = [(); 3].map(|()| silent_guard(None));
    for second in 0..900 {
        let now = start + Duration::from_secs(second);
        for (stop, guard) in stops.iter_mut().zip(&mut guards) {
            if matches!(guard.check_at(0, false, now), SafetyAction::Stop(..)) {
                stop.get_or_insert(second);
            }
        }
        let [one, two, three] = &mut guards;
        keep_microphone(&mut voice, &mut None, &mut slots, one, start, now);
        keep_call_side(&mut call, &mut None, &mut slots, two, start, now);
        follow_microphones(&mut in_person, &mut None, &queue, three, now);
    }
    assert_eq!(stops, [Some(660); 3]);
}

/// When a call with no microphone stops by itself, in seconds. `level` is the level of the
/// call side.
fn stops_with_only_the_call(level: f32) -> Option<u64> {
    let start = Instant::now();
    let mut voice = MicrophoneRecovery::new(Nothing(Default::default()), start);
    let mut slots = DualSourceSlots::default();
    slots.change_microphone(None, None, || false);
    let mut guard = silent_guard(None);
    for second in 0..900 {
        let now = start + Duration::from_secs(second);
        // See `update_audio_level_from_samples`.
        let heard = (level * 2_000.0) as u32;
        if matches!(guard.check_at(heard, false, now), SafetyAction::Stop(..)) {
            return Some(second);
        }
        keep_microphone(&mut voice, &mut None, &mut slots, &mut guard, start, now);
        for index in second * 10..second * 10 + 10 {
            slots.queue_system(AudioChunk {
                samples: vec![level; 1_600],
                rms: level,
                timestamp: now,
                index,
                source: SourceRole::Default,
            });
        }
        let complete = slots.complete_slot(now, false);
        while slots.take_slot(complete).is_some() {}
    }
    None
}

/// The headset is off, and the volume of the computer is very low. Some drivers apply it
/// before the recording, so the guard hears silence. But somebody speaks. On other systems
/// so faint a sound is only noise.
#[test]
fn a_faint_call_with_no_microphone_goes_on() {
    let faint = if cfg!(target_os = "windows") {
        None
    } else {
        Some(660)
    };
    assert_eq!(stops_with_only_the_call(0.001), faint);
    assert_eq!(stops_with_only_the_call(0.1), None);
    // Nothing of this is in the file.
    assert_eq!(stops_with_only_the_call(0.000_01), Some(660));
    assert_eq!(stops_with_only_the_call(0.0), Some(660));
}

/// Call sides that can be opened from `from` on, and that die after `life`.
struct CallSides {
    clock: Arc<std::sync::Mutex<Instant>>,
    from: Instant,
    life: Duration,
}

struct Tap {
    clock: Arc<std::sync::Mutex<Instant>>,
    dies: Instant,
}

impl crate::system_audio_backend::SystemAudioStreamHandle for Tap {
    fn has_error(&self) -> bool {
        *self.clock.lock().unwrap() >= self.dies
    }

    fn route(&self) -> crate::system_audio_backend::RouteDescription {
        crate::system_audio_backend::RouteDescription {
            capture_backend: "test".into(),
            device_name: None,
        }
    }
}

impl MicrophoneSource for CallSides {
    type Microphone = CallSide;

    fn preferred(&self) -> Option<cpal::DeviceId> {
        None
    }

    fn side(&self) -> Side {
        Side::Call
    }

    fn open(&self, _attempt: u32, _origin: Instant) -> Result<CallSide, CaptureError> {
        let now = *self.clock.lock().unwrap();
        if now < self.from {
            return Err(CaptureError::DeviceNotFound);
        }
        let tap = Tap {
            clock: Arc::clone(&self.clock),
            dies: now + self.life,
        };
        Ok(CallSide {
            stream: crate::system_audio_backend::StreamHandle::new(tap),
            chunks: crossbeam_channel::never(),
            name: "tap".into(),
            output: None,
            plays: None,
            quiet: std::cell::RefCell::new(Quiet::new()),
            first_audio: None,
        })
    }
}

/// When a silent call stops by itself, in seconds. The call side is away until `from`.
fn stops_with_call_sides(from: u64, life: Duration) -> Option<u64> {
    let _home = crate::test_support::TempHome::new();
    let start = Instant::now();
    let clock = Arc::new(std::sync::Mutex::new(start));
    let sides = CallSides {
        clock: Arc::clone(&clock),
        from: start + Duration::from_secs(from),
        life,
    };
    let mut recovery = MicrophoneRecovery::new(sides, start);
    let (mut side, mut slots) = (None, DualSourceSlots::default());
    let mut guard = silent_guard(None);
    for step in 0..900 * 5 {
        let now = start + Duration::from_millis(step * 200);
        *clock.lock().unwrap() = now;
        if matches!(guard.check_at(0, false, now), SafetyAction::Stop(..)) {
            return Some(step / 5);
        }
        keep_call_side(&mut recovery, &mut side, &mut slots, &mut guard, start, now);
        if side.is_none() {
            // The attempts run on threads of their own.
            std::thread::sleep(Duration::from_micros(300));
        }
    }
    None
}

#[test]
fn a_device_that_fails_again_and_again_does_not_hide_the_silence() {
    for life in [2, 4] {
        let stops = stops_with_call_sides(0, Duration::from_secs(life));
        // The last one gets the time to show that it works.
        assert!(
            stops.is_some_and(|at| (660..=670).contains(&at)),
            "{stops:?}"
        );
    }
}

/// The call side comes back in the last minute before the stop, and it works.
#[test]
fn a_device_that_comes_back_keeps_the_recording() {
    for from in [630, 656, 658] {
        let stops = stops_with_call_sides(from, Duration::from_secs(3_600));
        assert_eq!(stops, None, "back at {from}");
    }
}

/// The tap breaks while nothing plays, and then somebody speaks. Until the next question,
/// that looks like a pause.
#[test]
fn a_tap_that_broke_in_a_pause_is_noticed_soon() {
    static PLAYS: AtomicBool = AtomicBool::new(false);
    let mut quiet = Quiet::new();
    let mut time_until = |rests: bool| {
        let since = Instant::now();
        while quiet.rests(1, || PLAYS.load(Ordering::Relaxed)) != rests {
            std::thread::sleep(Duration::from_millis(5));
        }
        since.elapsed()
    };
    time_until(true);
    PLAYS.store(true, Ordering::Relaxed);
    let noticed = time_until(false);
    assert!(noticed < Duration::from_millis(1_200), "{noticed:?}");
}

/// The four tests below fail on d4648a72.
const AUDIO_THAT_IS_LATE: &str = "16000 1 16000 1 0 1000 0";

/// All packets arrive, some of them a second late. The files are whole, and the log must
/// not say that a part of them is silent.
#[test]
fn defect_late_audio_is_not_lost_in_the_log() {
    for kind in ["in-person", "call"] {
        let report = recovery_review_tests::run_reporting(&format!("{kind} {AUDIO_THAT_IS_LATE}"));
        let folder = report.folder.path();
        let file = recovery_review_tests::wav(&folder.join("test.wav"));
        let zeros = file.split(|sample| *sample != 0).map(<[i16]>::len).max();
        assert!(zeros < Some(160), "{kind}: the file has no silent part");
        let log =
            std::fs::read_to_string(folder.join("logs").join("minutes.log")).unwrap_or_default();
        let lost: Vec<_> = log
            .lines()
            .filter(|line| line.contains("recording_part_lost"))
            .collect();
        assert!(lost.is_empty(), "{kind}: {lost:#?}");
    }
}

/// v0.34.2 keeps all of it.
#[test]
fn defect_a_call_keeps_audio_that_is_1900_ms_late() {
    let lost: usize = (1..=20)
        .map(|seed| call(seed, weather(1_900, 0, 0, false), 60_000, |_, _| {}).lost)
        .map(|[voice, call]| voice + call)
        .sum();
    assert_eq!(lost, 0, "chunks of 100 ms in 20 minutes");
}

/// Late audio that needs longer than `SETTLE` to arrive.
#[test]
fn defect_late_audio_that_arrives_slowly_gets_no_silence() {
    let silence: u64 = (1..=20)
        .map(|seed| in_person(seed, weather(1_900, 0, 5_000, false), 60_000).0)
        .sum();
    assert_eq!(silence / 16, 0, "ms of false silence in 20 minutes");
}

#[test]
fn defect_two_sides_that_pause_in_turn_are_written_during_the_call() {
    let (held, quiet_ms, ..) = blinking([(0, 200, 500), (300, 200, 500)], 600_000);
    assert!(
        quiet_ms < 5_000,
        "nothing was written for {quiet_ms} ms, {held} chunks wait"
    );
}
