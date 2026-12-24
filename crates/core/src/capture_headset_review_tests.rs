//! Review of the headset recovery: a whole call on a fake clock.
//!
//! Real parts: the loopback engine, the microphone clock, the chunk accumulator, the
//! mixer slots and the WAV writers. Only the devices and the time are made up. Both
//! sides hear the same bursts, so a burst must begin at the same sample in both stems.

use super::*;
use crate::microphone_clock::MicrophoneClock;
use crate::resample::BandLimitedResampler;
use crate::streaming::{ChunkAccumulator, SourceRole};
use crate::wasapi_loopback::{LoopbackEngine, LoopbackEvent, LoopbackPacket, Role, StreamId};
use std::time::Duration;

const PACKET_MS: u64 = 10;
const LOOP_MS: u64 = 50;
/// A burst of 300 ms begins 2 s into each period.
const PERIOD_MS: u64 = 5_000;
const BURST_MS: u64 = 2_000;

fn level(at_ms: u64) -> f32 {
    let into = at_ms % PERIOD_MS;
    if (BURST_MS..BURST_MS + 300).contains(&into) {
        0.5
    } else {
        0.003
    }
}

struct FakeMicrophone {
    clock: MicrophoneClock,
    chunks: ChunkAccumulator,
    resampler: BandLimitedResampler,
    rate: u32,
    queue: Vec<AudioChunk>,
    /// Audio of this long after the first packet arrives in one burst at the end.
    stall_ms: u64,
    /// The stalled audio never arrives.
    stall_loses: bool,
    began_ms: u64,
    held: Vec<f32>,
}

impl FakeMicrophone {
    fn new(rate: u32, now_ms: u64, grid: Option<Instant>) -> Self {
        Self {
            clock: MicrophoneClock::new(grid),
            chunks: ChunkAccumulator::new(),
            resampler: BandLimitedResampler::new(rate),
            rate,
            queue: Vec::new(),
            stall_ms: 0,
            stall_loses: false,
            began_ms: now_ms,
            held: Vec::new(),
        }
    }

    /// The packet with the audio of the last 10 ms arrives. As in `AudioStream::open`.
    fn packet(&mut self, now_ms: u64, now: Instant) {
        let level = level(now_ms - PACKET_MS);
        let age = now_ms - self.began_ms;
        let samples = vec![level; self.rate as usize * PACKET_MS as usize / 1_000];
        if age > PACKET_MS && age <= PACKET_MS + self.stall_ms {
            if !self.stall_loses {
                self.held.extend(samples);
            }
            return;
        }
        let mut samples_now = std::mem::take(&mut self.held);
        samples_now.extend(samples);
        let Self {
            clock,
            chunks,
            queue,
            resampler,
            ..
        } = self;
        let mut write = |resampled: &[f32]| {
            let mut emit = |index, samples: Vec<f32>| {
                queue.push(AudioChunk {
                    rms: 0.0,
                    samples,
                    timestamp: now,
                    index,
                    source: SourceRole::Default,
                });
            };
            let missing = clock.missing_before(resampled, now);
            chunks.push(&vec![0.0; missing], &mut emit);
            chunks.push(resampled, &mut emit);
        };
        resampler.process(samples_now.into_iter(), &mut [0.0; 1024], &mut write);
    }
}

struct Call {
    start: Instant,
    now_ms: u64,
    slept_ms: u64,
    origin: Instant,
    origin_ms: u64,
    slots: DualSourceSlots,
    stats: DualSlotStats,
    writers: Option<DualCaptureWriters>,
    dir: tempfile::TempDir,
    engine: LoopbackEngine,
    system_rx: Receiver<AudioChunk>,
    stream: Option<StreamId>,
    output_works: bool,
    /// A Bluetooth output sends no packets while nothing plays.
    idle_output: bool,
    microphone: Option<FakeMicrophone>,
    opening: Option<FakeMicrophone>,
    /// Bursts that both sides can hear: when, and the sleep before them.
    bursts: Vec<(u64, u64)>,
    heard_since_ms: Option<u64>,
}

impl Call {
    fn start() -> Self {
        let start = Instant::now();
        // The first chunk of the microphone sets the origin, as in the recorder.
        let mut microphone = FakeMicrophone::new(48_000, 0, None);
        let mut now_ms = 0;
        while microphone.queue.is_empty() {
            now_ms += PACKET_MS;
            microphone.packet(now_ms, start + Duration::from_millis(now_ms));
        }
        let origin = microphone.queue[0].timestamp - CHUNK_AGE;
        let (sink, system_rx) = crossbeam_channel::bounded(DUAL_SYSTEM_QUEUE_CAPACITY);
        let dir = tempfile::tempdir().unwrap();
        let writers = DualCaptureWriters::new(&dir.path().join("call.wav")).unwrap();
        Self {
            start,
            now_ms,
            slept_ms: 0,
            origin,
            origin_ms: 0,
            slots: DualSourceSlots {
                clock_origin: Some(origin),
                ..Default::default()
            },
            stats: DualSlotStats::default(),
            writers: Some(writers),
            dir,
            engine: LoopbackEngine::new(origin, sink),
            system_rx,
            stream: None,
            output_works: true,
            idle_output: false,
            microphone: Some(microphone),
            opening: None,
            bursts: Vec::new(),
            heard_since_ms: None,
        }
    }

    fn at(&self, ms: u64) -> Instant {
        self.start + Duration::from_millis(ms)
    }

    fn lose_microphone(&mut self) {
        self.drain();
        self.microphone = None;
        self.slots.change_microphone(None, None, || false);
    }

    fn return_microphone(&mut self, rate: u32) -> &mut FakeMicrophone {
        self.opening = Some(FakeMicrophone::new(rate, self.now_ms, Some(self.origin)));
        self.opening.as_mut().unwrap()
    }

    fn lose_output(&mut self) {
        self.output_works = false;
        if let Some(stream) = self.stream.take() {
            let reason = "gone".into();
            let event = LoopbackEvent::StreamFailed { stream, reason };
            self.engine.handle(event, self.at(self.now_ms));
        }
    }

    fn sleep(&mut self, ms: u64) {
        assert_eq!(ms % PERIOD_MS, 0);
        self.now_ms += ms;
        self.slept_ms += ms;
        self.heard_since_ms = None;
    }

    fn drain(&mut self) {
        if let Some(microphone) = &mut self.microphone {
            for chunk in microphone.queue.drain(..) {
                self.slots.queue_voice(chunk, false);
            }
        }
        for chunk in self.system_rx.try_iter() {
            self.slots.queue_system(chunk);
        }
    }

    fn step(&mut self) {
        self.now_ms += PACKET_MS;
        let (now_ms, now) = (self.now_ms, self.at(self.now_ms));
        for microphone in [&mut self.microphone, &mut self.opening]
            .into_iter()
            .flatten()
        {
            microphone.packet(now_ms, now);
        }
        for stream in self.engine.tick(now) {
            let event = if self.output_works && stream.role == Role::Default {
                self.stream = Some(stream);
                let device = "Speakers".into();
                LoopbackEvent::Opened { stream, device }
            } else {
                let error = crate::wasapi_loopback::OpenError::NoOutputDevice;
                LoopbackEvent::OpenFailed { stream, error }
            };
            self.engine.handle(event, now);
        }
        let played = level(now_ms - PACKET_MS);
        if let Some(stream) = self.stream.filter(|_| played > 0.1 || !self.idle_output) {
            let packet = LoopbackPacket {
                captured_at: self.at(now_ms - PACKET_MS),
                received_at: now,
                sample_rate: 16_000,
                samples: vec![played; 160],
            };
            self.engine
                .handle(LoopbackEvent::Packet { stream, packet }, now);
        }
        if now_ms % LOOP_MS == 0 {
            // `MicrophoneRecovery::poll` returns a microphone that has sent a chunk.
            if self.opening.as_ref().is_some_and(|m| !m.queue.is_empty()) {
                self.microphone = self.opening.take();
                self.slots
                    .change_microphone(None, Some(self.origin), || false);
            }
            self.drain();
            let safe = self.slots.safe_slot();
            let writers = self.writers.as_mut().unwrap();
            self.slots
                .flush_through(safe, writers, &None, &mut self.stats)
                .unwrap();
        }
        self.note_burst();
    }

    fn note_burst(&mut self) {
        if self.microphone.is_none() || self.stream.is_none() {
            self.heard_since_ms = None;
            return;
        }
        let since = *self.heard_since_ms.get_or_insert(self.now_ms);
        let into = self.now_ms % PERIOD_MS;
        if into == BURST_MS + 1_000 && self.now_ms - since >= 2_000 {
            self.bursts.push((self.now_ms - 1_000, self.slept_ms));
        }
    }

    fn run(&mut self, ms: u64) {
        for _ in 0..ms / PACKET_MS {
            self.step();
        }
    }

    /// Stops, and returns the largest distances in ms: between the two stems, and of
    /// either stem from the clock.
    fn stop(mut self, bursts: usize) -> [i64; 2] {
        self.drain();
        let mut writers = self.writers.take().unwrap();
        let last = self.slots.last_slot();
        self.slots
            .flush_through(last, &mut writers, &None, &mut self.stats)
            .unwrap();
        writers.finalize().unwrap();
        let paths = stem_paths_for(&self.dir.path().join("call.wav")).unwrap();
        let stems = [paths.voice, paths.system].map(|path| {
            let samples = hound::WavReader::open(path).unwrap().into_samples::<i16>();
            samples.map(Result::unwrap).collect::<Vec<i16>>()
        });
        assert_eq!(stems[0].len(), stems[1].len(), "the stems have one length");
        let length = stems[0].len() as i64 / 16;
        let expected = (self.now_ms - self.slept_ms - self.origin_ms) as i64;
        assert!((expected - length).abs() <= 500, "{length} for {expected}");

        assert!(self.bursts.len() >= bursts, "{:?}", self.bursts);
        let mut worst = [0, 0];
        for &(at_ms, slept_ms) in &self.bursts {
            let expected = (at_ms - slept_ms - self.origin_ms) as usize;
            let [voice, system] = [&stems[0], &stems[1]].map(|stem| {
                let from = (expected - 1_500) * 16;
                let found = stem[from..]
                    .iter()
                    .take(4_000 * 16)
                    .position(|s| *s > 9_000);
                let found = found.unwrap_or_else(|| panic!("no burst at {expected} ms"));
                (from + found) as i64 / 16 - expected as i64
            });
            eprintln!("burst at {expected} ms: voice {voice:+} ms, call {system:+} ms");
            worst[0] = worst[0].max((voice - system).abs());
            worst[1] = worst[1].max(voice.abs()).max(system.abs());
        }
        worst
    }
}

fn assert_in_step(call: Call, bursts: usize) {
    let [apart, off] = call.stop(bursts);
    assert!(apart <= 30 && off <= 40, "apart {apart} ms, off {off} ms");
}

#[test]
fn a_microphone_that_returns_after_any_time_is_in_step() {
    for (idle_output, away_ms) in [
        (false, 50),
        (true, 50),
        (false, 3_000),
        (true, 3_000),
        (false, 96_000),
        (true, 96_000),
        (true, 2_400_000),
    ] {
        eprintln!("away for {away_ms} ms, idle output: {idle_output}");
        let mut call = Call::start();
        call.idle_output = idle_output;
        call.run(11_330);
        call.lose_microphone();
        call.run(away_ms);
        call.return_microphone(48_000);
        call.run(20_000);
        assert_in_step(call, 5);
    }
}

#[test]
fn three_losses_in_a_row_with_other_sample_rates_stay_in_step() {
    let mut call = Call::start();
    call.run(6_210);
    for (away_ms, rate, stays_ms) in [
        (740, 16_000, 9_370),
        (1_460, 44_100, 12_190),
        (3_330, 8_000, 21_010),
    ] {
        call.lose_microphone();
        call.run(away_ms);
        call.return_microphone(rate);
        call.run(stays_ms);
    }
    assert_in_step(call, 7);
}

/// Every time at which a microphone can join, within the 100 ms of a chunk.
#[test]
fn the_moment_of_the_return_does_not_matter() {
    for late_ms in (0..100).step_by(10) {
        let mut call = Call::start();
        call.run(5_000);
        call.lose_microphone();
        call.run(1_000 + late_ms);
        call.return_microphone(44_100);
        call.run(12_000);
        assert_in_step(call, 3);
    }
}

#[test]
fn both_sides_lost_at_once_come_back_in_step_in_either_order() {
    for microphone_first in [true, false] {
        let mut call = Call::start();
        call.run(8_000);
        call.lose_microphone();
        call.lose_output();
        call.run(7_770);
        if microphone_first {
            call.return_microphone(16_000);
            call.run(4_440);
            call.output_works = true;
        } else {
            call.output_works = true;
            call.run(4_440);
            call.return_microphone(16_000);
        }
        call.run(20_000);
        assert_in_step(call, 4);
    }
}

#[test]
fn a_microphone_that_is_replaced_while_it_works_stays_in_step() {
    let mut call = Call::start();
    for rate in [16_000, 44_100, 48_000] {
        call.run(9_430);
        call.return_microphone(rate);
    }
    call.run(15_000);
    assert_in_step(call, 5);
}

#[test]
fn a_loss_in_the_first_and_in_the_last_second_stays_in_step() {
    let mut call = Call::start();
    call.run(400);
    call.lose_microphone();
    call.run(1_270);
    call.return_microphone(16_000);
    call.run(20_000);
    call.lose_microphone();
    call.run(600);
    assert_in_step(call, 3);
}

#[test]
fn a_stop_while_both_sides_are_away_keeps_one_length() {
    let mut call = Call::start();
    call.run(12_000);
    call.lose_microphone();
    call.lose_output();
    call.run(2_340);
    call.return_microphone(16_000);
    call.run(40);
    assert_in_step(call, 2);
}

/// Finding: `join_slot` takes the last chunk of the call side for the present.
#[test]
#[ignore = "shows a finding: the microphone is early after the computer slept"]
fn a_microphone_that_returns_after_sleep_is_in_step() {
    let mut worst = Vec::new();
    for idle_output in [false, true] {
        for late_ms in [0, 30, 70] {
            eprintln!("idle output: {idle_output}, {late_ms} ms later");
            let mut call = Call::start();
            call.idle_output = idle_output;
            call.run(11_000);
            call.sleep(3_600_000);
            call.run(100);
            call.lose_microphone();
            call.run(2_300 + late_ms);
            call.return_microphone(16_000);
            call.run(20_000);
            worst.push((idle_output, late_ms, call.stop(4)[0]));
        }
    }
    assert!(worst.iter().all(|(_, _, apart)| *apart <= 40), "{worst:?}");
}

/// Finding: the slot comes from the time at which the first chunk was complete, and not
/// from the time of its first sample. A stall inside that chunk is counted as delay.
#[test]
#[ignore = "shows a finding: a stall in the first chunk moves the microphone for good"]
fn a_stall_in_the_first_chunk_does_not_move_the_microphone() {
    let mut worst = Vec::new();
    for (stall_ms, loses) in [(150, false), (300, false), (150, true), (600, true)] {
        eprintln!("stall {stall_ms} ms, lost: {loses}");
        let mut call = Call::start();
        call.run(7_000);
        call.lose_microphone();
        call.run(3_000);
        let microphone = call.return_microphone(16_000);
        microphone.stall_ms = stall_ms;
        microphone.stall_loses = loses;
        call.run(20_000);
        worst.push((stall_ms, loses, call.stop(4)[0]));
    }
    assert!(worst.iter().all(|(_, _, apart)| *apart <= 40), "{worst:?}");
}
