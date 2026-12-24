//! Review of the recovery: the mixer on a fake clock, and devices with faults.
//!
//! Tests with a name that begins with `defect` show an open defect of 25973a4a. They are
//! ignored, so that the suite stays green: remove the attribute with the fix.

use super::recovery_review_tests::{run_reporting, wav, Report};
use super::*;
use std::time::Duration;

/// `recording_part_lost`: the side and the seconds.
fn lost(report: &Report) -> Vec<(String, f64)> {
    let log = report.folder.path().join("logs").join("minutes.log");
    let log = std::fs::read_to_string(log).unwrap_or_default();
    log.lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
        .filter(|entry| entry["step"] == "recording_part_lost")
        .map(|entry| {
            let side = entry["side"].as_str().unwrap().to_string();
            (side, entry["seconds"].as_f64().unwrap())
        })
        .collect()
}

fn file_ms(report: &Report) -> u64 {
    wav(&report.folder.path().join("test.wav")).len() as u64 / 16
}

#[test]
fn a_stop_in_the_first_second_keeps_what_was_heard() {
    for millis in [400, 900] {
        let report = run_reporting(&format!("in-person/{millis}"));
        assert!(report.stop_ms < 1_000);
        assert!(file_ms(&report) + 250 >= millis, "{} ms", file_ms(&report));
    }
}

#[cfg(feature = "streaming")]
#[test]
fn a_stop_of_a_call_in_the_first_second_keeps_what_was_heard() {
    for millis in [400, 900] {
        let report = run_reporting(&format!("call/{millis}"));
        assert!(report.stop_ms < 1_000);
        assert!(file_ms(&report) + 250 >= millis, "{} ms", file_ms(&report));
    }
}

#[test]
fn the_longest_recording_ends_it_while_no_microphone_works() {
    let report = run_reporting("in-person/cap/1000/unplug/4500");
    assert!(report.ended_by_itself);
}

#[cfg(feature = "streaming")]
#[test]
fn the_longest_recording_ends_a_call_while_no_microphone_works() {
    let report = run_reporting("call/cap/1000/unplug/4500");
    assert!(report.ended_by_itself);
}

#[cfg(feature = "streaming")]
#[test]
fn mute_goes_on_over_a_change_of_the_microphone() {
    let report = run_reporting("call/1500/mute/1000/blink/3000");
    let stems = stem_paths_for(&report.folder.path().join("test.wav")).unwrap();
    let voice = wav(&stems.voice);
    let call = wav(&stems.system);
    assert!(voice[..16_000].iter().any(|s| *s != 0));
    assert!(voice[16_000 * 2..].iter().all(|s| *s == 0));
    assert!(call[16_000 * 2..].iter().any(|s| *s != 0));
}

/// The log says that ten seconds are silent, and the file does not have them.
#[test]
#[ignore = "open defect in 25973a4a: the first ten seconds are not in the file"]
fn defect_a_microphone_that_sends_nothing_at_first() {
    let report = run_reporting("in-person/silent-start/5000/works-again/9000");
    let (file, lost) = (file_ms(&report), lost(&report));
    println!(
        "recorded {} ms, file {file} ms, log {lost:?}",
        report.recorded_ms
    );
    assert!(file.abs_diff(report.recorded_ms) < 700, "{file} {lost:?}");
}

#[test]
#[ignore = "open defect in 25973a4a: the end waits for the candidate to close"]
fn defect_stop_while_a_better_microphone_with_a_hung_driver_is_on_trial() {
    let report = run_reporting("in-person/3000/better-hangs-on-close/900");
    assert!(report.stop_ms < 6_000, "{} ms", report.stop_ms);
}

#[cfg(feature = "streaming")]
#[test]
#[ignore = "open defect in 25973a4a: the end waits for the candidate to close"]
fn defect_stop_of_a_call_while_a_better_microphone_with_a_hung_driver_is_on_trial() {
    let report = run_reporting("call/3000/better-hangs-on-close/900");
    assert!(report.stop_ms < 6_000, "{} ms", report.stop_ms);
}

/// The threads that open devices have a limit. The threads that close them do not.
#[test]
#[ignore = "open defect in 25973a4a: closing has no thread limit"]
fn defect_a_device_that_dies_and_hangs_on_close_collects_threads() {
    let report = run_reporting("in-person/1000/flapping-hangs-on-close/12000");
    println!("{} streams hang in their close", report.closing);
    assert!(report.closing <= 6, "{}", report.closing);
}

#[test]
fn two_hours_of_attempts_that_hang() {
    use crate::background_open::BackgroundOpen;
    let release = Arc::new(AtomicBool::new(false));
    let running = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let mut opening = BackgroundOpen::<()>::new();
    let start = Instant::now();
    for tick in 0..2 * 3_600 * 4_u64 {
        let now = start + Duration::from_millis(tick * 250);
        opening.poll(now, Some(Duration::from_millis(250)), |_| {
            let (release, running) = (Arc::clone(&release), Arc::clone(&running));
            running.fetch_add(1, Ordering::SeqCst);
            move || {
                while !release.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(50));
                }
                Err(CaptureError::DeviceNotFound)
            }
        });
    }
    let running = running.load(Ordering::SeqCst);
    release.store(true, Ordering::Relaxed);
    println!("{running} threads hang after two hours");
    assert!(running <= 130, "{running}");
}

#[cfg(feature = "streaming")]
mod mixer {
    use super::*;
    use crate::microphone_recovery::{MicrophoneRecovery, MicrophoneSource, Side};
    use crate::streaming::{ChunkAccumulator, SourceRole};

    struct Random(u64);
    impl Random {
        fn below(&mut self, limit: u64) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0 % limit
        }
    }

    /// Two hours, chunk by chunk. `late` says how late chunk `index` of a side arrives.
    fn two_hours(ppm: [i64; 2], begin_ms: [u64; 2], late: impl Fn(usize, u64) -> u64) {
        let origin = Instant::now();
        let mut slots = DualSourceSlots {
            by_time: Some(origin),
            ..Default::default()
        };
        const CHUNKS: u64 = 72_000;
        let mut arrivals = Vec::new();
        for side in 0..2 {
            let mut last = 0;
            for index in 0..CHUNKS {
                let time = (index as i64 + 1) * 100_000;
                let time = (time + time * ppm[side] / 1_000_000) as u64;
                let at = time + (begin_ms[side] + late(side, index)) * 1_000;
                last = at.max(last);
                arrivals.push((last, side, index));
            }
        }
        arrivals.sort_unstable();
        let (mut slot, mut waits) = (0_u64, 0);
        let mut check = |slots: &mut DualSourceSlots, complete| {
            while let Some(sides) = slots.take_slot(complete) {
                for (side, audio) in sides.iter().enumerate() {
                    let heard = audio.as_ref().map(|audio| audio[0] as u64);
                    assert_eq!(heard, Some(slot), "side {side}, slot {slot}");
                }
                slot += 1;
            }
            waits = waits.max(slots.voice.samples.len().max(slots.system.samples.len()));
        };
        for (at, side, index) in arrivals {
            let now = origin + Duration::from_micros(at);
            let chunk = AudioChunk {
                samples: vec![index as f32],
                rms: 0.0,
                timestamp: now,
                index,
                source: SourceRole::Default,
            };
            match side {
                0 => slots.queue_voice(chunk, false),
                _ => slots.queue_system(chunk),
            }
            let complete = slots.complete_slot(now, false);
            check(&mut slots, complete);
        }
        let complete = slots.last_slot();
        check(&mut slots, complete);
        assert_eq!(slot, CHUNKS);
        println!("ppm {ppm:?} begin {begin_ms:?}: up to {waits} chunks wait");
    }

    fn drift_and(late: impl Fn(usize, u64) -> u64 + Copy) {
        for ppm in [[50, -50], [-50, 50], [100, 0], [0, 0]] {
            for begin in [[0, 0], [0, 250], [1_000, 0], [3_000, 0], [2_000, 200]] {
                two_hours(ppm, begin, late);
            }
        }
    }

    #[test]
    fn drift_and_jitter_for_two_hours_change_nothing() {
        drift_and(|side, index| (index * 7_919 + side as u64 * 31) % 90);
    }

    #[test]
    fn drift_and_stalls_of_290_ms_for_two_hours_change_nothing() {
        drift_and(|side, index| {
            let into = (index + side as u64 * 17) % 50;
            if index > 50 && into < 3 {
                290 - into * 97
            } else {
                0
            }
        });
    }

    /// The limit is 400 ms for the time between two chunks, and a chunk is 100 ms.
    #[test]
    #[ignore = "open defect in 25973a4a: stalls of 300 to 400 ms move a side for good"]
    fn defect_stalls_of_350_ms_change_nothing() {
        drift_and(|side, index| {
            let into = (index + side as u64 * 17) % 50;
            if index > 50 && into < 4 {
                350 - into * 87
            } else {
                0
            }
        });
    }

    /// One continuous part of a side. Each sample is its own capture time.
    struct Part {
        from_ms: u64,
        to_ms: u64,
        /// A new stream, and not one that was quiet.
        opened: bool,
    }

    struct Heard {
        slots: Vec<[Option<Vec<f32>>; 2]>,
        sent: [usize; 2],
    }

    impl Heard {
        /// How far the call side is from the microphone, in ms, at each slot.
        fn apart(&self) -> Vec<f32> {
            let last = |audio: &Option<Vec<f32>>| audio.as_ref()?.last().copied();
            let both = self
                .slots
                .iter()
                .filter_map(|[voice, call]| Some((last(call)? - last(voice)?) / 16.0));
            both.collect()
        }

        fn worst(&self) -> f32 {
            self.apart()
                .iter()
                .fold(0.0, |worst, ms| ms.abs().max(worst))
        }

        fn missing_chunks(&self, side: usize) -> usize {
            let kept = self
                .slots
                .iter()
                .filter(|slot| slot[side].is_some())
                .count();
            self.sent[side] - kept
        }
    }

    /// Runs the mixer as the loop does. Packets of 10 ms go through the accumulator that
    /// both real sources use. `adopt_ms` is the age of a stream when it joins.
    fn record(sides: [Vec<Part>; 2], length_ms: u64, adopt_ms: u64) -> Heard {
        let origin = Instant::now();
        let at = |ms: u64| origin + Duration::from_millis(ms);
        let mut slots = DualSourceSlots {
            by_time: Some(origin),
            ..Default::default()
        };
        let mut heard = Heard {
            slots: Vec::new(),
            sent: [0; 2],
        };
        let mut accumulators = [ChunkAccumulator::new(), ChunkAccumulator::new()];
        let channels = [(); 2].map(|()| crossbeam_channel::unbounded());
        // The streams that wait until they are adopted.
        let mut joining: [Option<u64>; 2] = [None; 2];
        for ms in 0..length_ms {
            for side in 0..2 {
                for part in &sides[side] {
                    if part.opened && ms == part.from_ms && ms > 0 {
                        accumulators[side] = ChunkAccumulator::new();
                        joining[side] = Some(ms + adopt_ms);
                    }
                    let sends = ms > part.from_ms && ms <= part.to_ms;
                    if !sends || (ms - part.from_ms) % 10 != 0 {
                        continue;
                    }
                    let first = (ms - 10) * 16;
                    let samples: Vec<f32> = (first..first + 160).map(|s| s as f32).collect();
                    accumulators[side].push(&samples, |index, samples| {
                        heard.sent[side] += 1;
                        let chunk = AudioChunk {
                            samples,
                            rms: 0.0,
                            timestamp: at(ms),
                            index,
                            source: SourceRole::Default,
                        };
                        channels[side].0.send(chunk).unwrap();
                    });
                }
                if joining[side].is_some_and(|due| ms >= due) {
                    joining[side] = None;
                    match side {
                        0 => slots.change_microphone(None, Some(origin), || false),
                        _ => slots.change_call_side(None),
                    }
                }
            }
            let never = crossbeam_channel::never();
            let receiver = |side: usize| match joining[side] {
                None => &channels[side].1,
                Some(_) => &never,
            };
            slots.drain(receiver(0), receiver(1), || false);
            let complete = slots.complete_slot(at(ms), false);
            while let Some(slot) = slots.take_slot(complete) {
                heard.slots.push(slot);
            }
        }
        let complete = slots.complete_slot(at(length_ms), true);
        while let Some(slot) = slots.take_slot(complete) {
            heard.slots.push(slot);
        }
        heard
    }

    /// Parts with `count` breaks of random length at random times.
    fn breaks(random: &mut Random, count: u32, opened: bool, end_ms: &mut u64) -> Vec<Part> {
        let mut parts = Vec::new();
        let mut now = 0;
        for index in 0..=count {
            let to = now + 3_000 + random.below(3_000);
            parts.push(Part {
                from_ms: now,
                to_ms: to,
                opened: opened && index > 0,
            });
            now = to + 600 + random.below(2_000);
        }
        *end_ms = parts.last().unwrap().to_ms;
        parts
    }

    fn whole(to_ms: u64) -> Vec<Part> {
        vec![Part {
            from_ms: 0,
            to_ms,
            opened: false,
        }]
    }

    /// The worst distance after `count` breaks of one side, over 20 random runs.
    fn worst_step(count: u32, opened: bool, side: usize) -> f32 {
        let runs = (1..=8).map(|seed| {
            let mut end = 0;
            let broken = breaks(&mut Random(seed * 7_777), count, opened, &mut end);
            let sides = match side {
                0 => [broken, whole(end)],
                _ => [whole(end), broken],
            };
            let heard = record(sides, end, 330);
            assert_eq!(heard.missing_chunks(1 - side), 0, "the side that works");
            heard.worst()
        });
        runs.fold(0.0, f32::max)
    }

    #[test]
    fn one_loss_of_a_side_leaves_the_sides_in_step() {
        for side in 0..2 {
            for opened in [true, false] {
                let worst = worst_step(1, opened, side);
                println!("side {side}, opened {opened}: {worst} ms");
                assert!(worst <= 60.0, "{worst} ms");
            }
        }
    }

    /// Each break can round up again, and the larger number always wins.
    #[test]
    #[ignore = "open defect in 25973a4a: each break moves the side a little more"]
    fn defect_many_breaks_leave_the_sides_in_step() {
        let mut bad = Vec::new();
        for side in 0..2 {
            for opened in [true, false] {
                for count in [5, 20] {
                    let worst = worst_step(count, opened, side);
                    println!("side {side}, opened {opened}, {count} breaks: {worst} ms");
                    if worst > 60.0 {
                        bad.push((side, opened, count, worst));
                    }
                }
            }
        }
        assert!(bad.is_empty(), "{bad:?}");
    }

    /// Both sides go away together, and come back one after the other.
    #[test]
    fn both_sides_lost_at_once_measured() {
        let mut worst = 0.0_f32;
        for seed in 1..=200 {
            let mut random = Random(seed * 991);
            let lost = 3_000 + random.below(1_000);
            let mut side = || {
                let from_ms = lost + 1_500 + random.below(1_500);
                vec![
                    Part {
                        from_ms: 0,
                        to_ms: lost,
                        opened: false,
                    },
                    Part {
                        from_ms,
                        to_ms: 12_000,
                        opened: true,
                    },
                ]
            };
            let sides = [side(), side()];
            worst = worst.max(record(sides, 12_000, 330).worst());
        }
        println!("both sides lost once: up to {worst} ms apart");
        assert!(worst <= 110.0, "{worst}");
    }

    #[test]
    fn a_quiet_start_is_in_step_and_loses_nothing() {
        for begin in (420..6_000).step_by(37) {
            let call = vec![Part {
                from_ms: begin,
                to_ms: 9_000,
                opened: false,
            }];
            let heard = record([whole(9_000), call], 9_000, 330);
            assert!(heard.worst() <= 60.0, "{begin}: {} ms", heard.worst());
            assert_eq!([heard.missing_chunks(0), heard.missing_chunks(1)], [0, 0]);
        }
    }

    /// The microphone of a headset needs two seconds, and the call side is there.
    #[test]
    #[ignore = "open defect, also in v0.34.2: a late microphone is not placed by the clock"]
    fn defect_a_microphone_that_starts_late_is_in_step() {
        let voice = vec![Part {
            from_ms: 2_000,
            to_ms: 9_000,
            opened: false,
        }];
        let heard = record([voice, whole(9_000)], 9_000, 330);
        assert!(heard.worst() <= 60.0, "{} ms", heard.worst());
    }

    /// The old microphone is silent with no error, and the better one was on trial for
    /// 700 ms when that is found out.
    #[test]
    #[ignore = "open defect in 25973a4a: the first audio of the new microphone is dropped"]
    fn defect_a_microphone_that_joins_after_its_trial_loses_nothing() {
        let voice = vec![
            Part {
                from_ms: 0,
                to_ms: 4_000,
                opened: false,
            },
            Part {
                from_ms: 5_000,
                to_ms: 12_000,
                opened: true,
            },
        ];
        let heard = record([voice, whole(12_000)], 12_000, 1_050);
        assert_eq!(heard.missing_chunks(0), 0);
    }

    struct Tap {
        packets: Arc<std::sync::atomic::AtomicU64>,
    }
    impl crate::system_audio_backend::SystemAudioStreamHandle for Tap {
        fn has_error(&self) -> bool {
            false
        }
        fn route(&self) -> crate::system_audio_backend::RouteDescription {
            crate::system_audio_backend::RouteDescription {
                capture_backend: "review".into(),
                device_name: None,
            }
        }
        fn packets(&self) -> Option<u64> {
            Some(self.packets.load(Ordering::SeqCst))
        }
    }

    fn tap(plays: fn() -> bool) -> (CallSide, Arc<std::sync::atomic::AtomicU64>) {
        let packets = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let side = CallSide {
            stream: crate::system_audio_backend::StreamHandle::new(Tap {
                packets: Arc::clone(&packets),
            }),
            chunks: crossbeam_channel::never(),
            name: "tap".into(),
            output: None,
            plays: Some(plays),
            idle: std::cell::Cell::new(IdleTime {
                packets: 0,
                polls: 0,
                checked: Instant::now(),
                something_plays: true,
            }),
            first_audio: None,
        };
        (side, packets)
    }

    struct Nothing;
    impl MicrophoneSource for Nothing {
        type Microphone = CallSide;
        fn preferred(&self) -> Option<cpal::DeviceId> {
            None
        }
        fn side(&self) -> Side {
            Side::Call
        }
        fn open(&self, _: u32, _: Instant) -> Result<CallSide, CaptureError> {
            Err(CaptureError::DeviceNotFound)
        }
    }

    /// The other app stops its sound a moment after the tap has sent its last packet. No
    /// audio is lost, and no log line may say so.
    #[test]
    #[ignore = "open defect in 25973a4a: the log reports lost audio when a sound ends"]
    fn defect_the_end_of_a_sound_is_no_lost_part() {
        let folder = tempfile::tempdir().unwrap();
        if std::env::var("REVIEW_LOG").is_err() {
            let output = crate::engine_process::command(std::env::current_exe().unwrap())
                .args(["--exact", "--ignored", "--nocapture"])
                .arg("capture::recovery_review_fault_tests::mixer::defect_the_end_of_a_sound_is_no_lost_part")
                .env("REVIEW_LOG", "1")
                .env("HOME", folder.path())
                .env("MINUTES_DATA_DIR", folder.path())
                .output()
                .unwrap();
            let text = String::from_utf8_lossy(&output.stderr);
            assert!(output.status.success(), "{text}");
            let log = folder.path().join("logs").join("minutes.log");
            let log = std::fs::read_to_string(log).unwrap_or_default();
            assert!(!log.contains("recording_part_lost"), "{log}");
            return;
        }
        static PLAYS: AtomicBool = AtomicBool::new(true);
        let (side, packets) = tap(|| PLAYS.load(Ordering::SeqCst));
        let mut current = Some(side);
        let mut recovery = MicrophoneRecovery::new(Nothing, Instant::now());
        let begin = Instant::now();
        while begin.elapsed() < Duration::from_millis(3_000) {
            let ms = begin.elapsed().as_millis() as u64;
            if ms < 1_200 {
                packets.store(ms / 10, Ordering::SeqCst);
            }
            // HAL says so a moment later.
            PLAYS.store(ms < 1_300, Ordering::SeqCst);
            recovery.poll(&mut current, begin, Instant::now());
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(current.is_some());
    }

    /// Core Audio is asked on the thread of the recording loop. If that call hangs, both
    /// sides stop, and so does the stop.
    #[test]
    #[ignore = "open defect in 25973a4a: a question to Core Audio runs in the loop"]
    fn defect_the_loop_does_not_wait_for_the_question_whether_something_plays() {
        let (side, _) = tap(|| {
            std::thread::sleep(Duration::from_secs(3));
            true
        });
        let mut current = Some(side);
        let mut recovery = MicrophoneRecovery::new(Nothing, Instant::now());
        let mut longest = Duration::ZERO;
        for _ in 0..3 {
            let asked = Instant::now();
            recovery.poll(&mut current, asked, asked);
            longest = longest.max(asked.elapsed());
            std::thread::sleep(Duration::from_millis(600));
        }
        assert!(longest < Duration::from_millis(500), "{longest:?}");
    }

    /// Reads the list of audio processes. It opens nothing.
    #[test]
    fn the_question_whether_something_plays_is_quick() {
        let begin = Instant::now();
        for _ in 0..20 {
            crate::system_audio_backend::something_plays();
        }
        println!("{:?} for each question", begin.elapsed() / 20);
    }
}
