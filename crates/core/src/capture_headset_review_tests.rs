//! A whole Windows call on a fake clock.
//!
//! Real parts: the loopback engine, the way of the microphone's audio, the mixer slots
//! and the WAV writers. Only the devices and the time are made up. Both sides hear the
//! same bursts, so a burst must begin at the same sample in both stems.

use super::*;
use crate::resample::BandLimitedResampler;
use crate::streaming::ClockedInput;
use crate::wasapi_loopback::{LoopbackEngine, LoopbackEvent, LoopbackPacket, Role, StreamId};
use std::collections::VecDeque;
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
    input: ClockedInput,
    receiver: Receiver<AudioChunk>,
    resampler: BandLimitedResampler,
    rate: u32,
    /// The audio that arrives in this time comes in one burst after it.
    stall: std::ops::Range<u64>,
    /// The stalled audio never arrives.
    stall_loses: bool,
    /// Nothing is captured before this time.
    awake_ms: u64,
    held: Vec<f32>,
    out_of_step: bool,
}

impl FakeMicrophone {
    fn new(rate: u32, grid: Option<Instant>) -> Self {
        let (tx, receiver) = crossbeam_channel::bounded(64);
        Self {
            input: ClockedInput::new(tx, grid),
            receiver,
            resampler: BandLimitedResampler::new(rate),
            rate,
            stall: 0..0,
            stall_loses: false,
            awake_ms: 0,
            held: Vec::new(),
            out_of_step: false,
        }
    }

    /// The packet with the audio of the last 10 ms arrives. As in
    /// `AudioStream::start_on_clock`.
    fn packet(&mut self, now_ms: u64, now: Instant) {
        if now_ms < self.awake_ms {
            return;
        }
        let level = level(now_ms - PACKET_MS);
        let samples = vec![level; self.rate as usize * PACKET_MS as usize / 1_000];
        if self.stall.contains(&now_ms) {
            if !self.stall_loses {
                self.held.extend(samples);
            }
            return;
        }
        let mut samples_now = std::mem::take(&mut self.held);
        samples_now.extend(samples);
        let Self {
            input,
            resampler,
            out_of_step,
            ..
        } = self;
        let mut write = |resampled: &[f32]| *out_of_step |= !input.push(resampled, now);
        resampler.process(samples_now.into_iter(), &mut [0.0; 1024], &mut write);
    }
}

struct Call {
    start: Instant,
    now_ms: u64,
    slept_ms: u64,
    origin: Instant,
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
    /// The packets of this time arrive so many ms late.
    late_output: (std::ops::Range<u64>, u64),
    /// Packets on their way: when they arrive, and when they were captured.
    in_flight: VecDeque<(u64, u64)>,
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
        let mut microphone = FakeMicrophone::new(48_000, None);
        let mut now_ms = 0;
        while microphone.input.first_sample.is_none() {
            now_ms += PACKET_MS;
            microphone.packet(now_ms, start + Duration::from_millis(now_ms));
        }
        let origin = microphone.input.first_sample.unwrap();
        Self::with(start, now_ms, origin, microphone)
    }

    /// The first microphone needs so long that the call side is recorded without it.
    fn start_with_a_slow_microphone(late_ms: u64) -> Self {
        let start = Instant::now();
        let mut microphone = FakeMicrophone::new(48_000, Some(start));
        microphone.awake_ms = late_ms;
        Self::with(start, 0, start, microphone)
    }

    fn with(start: Instant, now_ms: u64, origin: Instant, microphone: FakeMicrophone) -> Self {
        let (sink, system_rx) = crossbeam_channel::bounded(DUAL_SYSTEM_QUEUE_CAPACITY);
        let dir = tempfile::tempdir().unwrap();
        let writers = DualCaptureWriters::new(&dir.path().join("call.wav")).unwrap();
        Self {
            start,
            now_ms,
            slept_ms: 0,
            origin,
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
            late_output: (0..0, 0),
            in_flight: VecDeque::new(),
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
        self.end_microphone();
        self.microphone = None;
        self.slots.change_microphone(None, None, || false);
    }

    fn return_microphone(&mut self, rate: u32) -> &mut FakeMicrophone {
        self.opening = Some(FakeMicrophone::new(rate, Some(self.origin)));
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

    /// As `DualSourceSlots::end_microphone`.
    fn end_microphone(&mut self) {
        let now = self.at(self.now_ms);
        if let Some(microphone) = &mut self.microphone {
            microphone.input.finish(now);
        }
        self.drain();
    }

    fn drain(&mut self) {
        if let Some(microphone) = &mut self.microphone {
            for chunk in microphone.receiver.try_iter() {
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
        self.play(now_ms - PACKET_MS);
        if now_ms % LOOP_MS == 0 {
            // The recorder asks the call side for this as well.
            let before = std::mem::replace(&mut self.origin, self.engine.origin());
            // `MicrophoneRecovery::poll` opens the microphone again after a sleep.
            let out_of_step = |m: &FakeMicrophone| m.out_of_step || before != self.origin;
            if self.microphone.as_ref().is_some_and(out_of_step) {
                self.lose_microphone();
                self.return_microphone(16_000).awake_ms = now_ms + 300;
            }
            // It returns a microphone that has sent a chunk.
            if self
                .opening
                .as_ref()
                .is_some_and(|m| !m.receiver.is_empty())
            {
                self.end_microphone();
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
            if self.microphone.is_none() {
                let written_ms = self.slots.next_slot.unwrap_or_default() * 100;
                let waits_ms = now_ms - self.slept_ms - written_ms;
                assert!(waits_ms <= 900, "the call side waited for {waits_ms} ms");
            }
        }
        self.note_burst();
    }

    /// The output plays the audio of 10 ms, and all packets that are due arrive.
    fn play(&mut self, captured_ms: u64) {
        let Some(stream) = self.stream else {
            return self.in_flight.clear();
        };
        if level(captured_ms) > 0.1 || !self.idle_output {
            let (spell, late_ms) = &self.late_output;
            let late_ms = if spell.contains(&captured_ms) {
                *late_ms
            } else {
                0
            };
            let last = self.in_flight.back().map_or(0, |(arrives, _)| *arrives);
            let arrives = last.max(self.now_ms + late_ms);
            self.in_flight.push_back((arrives, captured_ms));
        }
        let now = self.at(self.now_ms);
        while let Some(&(_, captured_ms)) = self.in_flight.front().filter(|p| p.0 <= self.now_ms) {
            self.in_flight.pop_front();
            let packet = LoopbackPacket {
                captured_at: self.at(captured_ms),
                received_at: now,
                sample_rate: 16_000,
                samples: vec![level(captured_ms); 160],
            };
            self.engine
                .handle(LoopbackEvent::Packet { stream, packet }, now);
        }
    }

    fn note_burst(&mut self) {
        let voice = self.microphone.as_ref();
        let voice = voice.filter(|m| !(m.stall_loses && m.stall.contains(&self.now_ms)));
        let voice = voice.filter(|m| m.awake_ms <= self.now_ms);
        if voice.is_none() || self.stream.is_none() {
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
        self.end_microphone();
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
        let expected = (self.now_ms - self.slept_ms) as i64;
        assert!((expected - length).abs() <= 500, "{length} for {expected}");

        assert!(self.bursts.len() >= bursts, "{:?}", self.bursts);
        let mut worst = [0, 0];
        for &(at_ms, slept_ms) in &self.bursts {
            let expected = (at_ms - slept_ms) as usize;
            let [voice, system] = [&stems[0], &stems[1]].map(|stem| {
                let from = (expected - 1_500) * 16;
                let found = stem[from..]
                    .iter()
                    .take(4_000 * 16)
                    .position(|s| *s > 9_000);
                let found = found.unwrap_or_else(|| panic!("no burst at {expected} ms"));
                (from + found) as i64 / 16 - expected as i64
            });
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

#[test]
fn a_microphone_that_returns_after_sleep_is_in_step() {
    let mut worst = Vec::new();
    for idle_output in [false, true] {
        for late_ms in [0, 30, 70] {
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

/// The slot comes from the time of the first sample. A stall inside the first chunk
/// makes that chunk late, and it is no delay of the microphone.
#[test]
fn a_stall_in_the_first_chunk_does_not_move_the_microphone() {
    let mut worst = Vec::new();
    for (stall_ms, loses) in [(150, false), (300, false), (150, true), (600, true)] {
        let mut call = Call::start();
        call.run(7_000);
        call.lose_microphone();
        call.run(3_000);
        // The first packet arrives, and then nothing.
        let began_ms = call.now_ms + 2 * PACKET_MS;
        let microphone = call.return_microphone(16_000);
        microphone.stall = began_ms..began_ms + stall_ms;
        microphone.stall_loses = loses;
        call.run(20_000);
        worst.push((stall_ms, loses, call.stop(4)[0]));
    }
    assert!(worst.iter().all(|(_, _, apart)| *apart <= 40), "{worst:?}");
}

/// Audio that is only late is written once, and lost audio becomes silence.
#[test]
fn a_microphone_that_stalls_during_a_call_stays_in_step() {
    for (stall_ms, loses) in [(260, false), (420, false), (1_900, false), (1_900, true)] {
        let mut call = Call::start();
        for _ in 0..4 {
            call.run(7_000);
            let now_ms = call.now_ms;
            let microphone = call.microphone.as_mut().unwrap();
            microphone.stall = now_ms..now_ms + stall_ms;
            microphone.stall_loses = loses;
        }
        call.run(12_000);
        assert_in_step(call, 6);
    }
}

/// The audio of the stall arrives, and then the recording stops at once.
#[test]
fn a_stop_after_a_stall_keeps_what_was_said() {
    for stop_after_ms in [10, 100, 200, 300] {
        let mut call = Call::start();
        call.run(11_490);
        // The burst that begins at 12 s is in the audio that comes late.
        call.microphone.as_mut().unwrap().stall = 11_600..13_500;
        call.run(13_500 - call.now_ms + stop_after_ms);
        call.bursts.push((12_000, 0));
        assert_in_step(call, 3);
    }
}

/// The microphone fails just after a stall, and what it still held is kept.
#[test]
fn a_microphone_that_fails_after_a_stall_keeps_what_was_said() {
    let mut call = Call::start();
    call.run(11_490);
    call.microphone.as_mut().unwrap().stall = 11_600..13_500;
    call.run(13_600 - call.now_ms);
    call.bursts.push((12_000, 0));
    call.lose_microphone();
    call.run(2_000);
    call.return_microphone(48_000);
    call.run(12_000);
    assert_in_step(call, 4);
}

/// A Bluetooth output sends nothing while nobody speaks, and then it is replaced.
#[test]
fn an_output_that_pauses_and_changes_stays_in_step() {
    let mut call = Call::start();
    call.idle_output = true;
    call.run(26_000);
    call.lose_output();
    call.output_works = true;
    call.run(15_000);
    assert_in_step(call, 7);
}

/// A Bluetooth output that wakes up can be late for a moment. It is on time after that.
#[test]
fn an_output_whose_late_spell_ends_stays_in_step() {
    for late_ms in [205, 230, 250, 270] {
        let mut call = Call::start();
        call.run(9_000);
        call.late_output = (call.now_ms..call.now_ms + 250, late_ms);
        call.run(30_000);
        assert_in_step(call, 7);
    }
}

/// The microphone survives the sleep, but it needs longer to wake up than the call side.
#[test]
fn a_microphone_that_wakes_up_late_is_in_step() {
    for wakes_ms in [0, 200, 500, 1_000, 1_500] {
        let mut call = Call::start();
        call.run(11_000);
        call.sleep(3_600_000);
        call.microphone.as_mut().unwrap().awake_ms = call.now_ms + wakes_ms;
        call.run(20_000);
        assert_in_step(call, 5);
    }
}

/// Every time at which a slow first microphone can start, within the 100 ms of a chunk.
#[test]
fn a_first_microphone_that_is_slow_joins_in_step() {
    let mut worst = Vec::new();
    for late_ms in (4_010..4_110).step_by(10) {
        let mut call = Call::start_with_a_slow_microphone(late_ms);
        call.run(25_000);
        worst.push((late_ms, call.stop(3)));
    }
    let in_step = |[apart, off]: [i64; 2]| apart <= 30 && off <= 40;
    assert!(worst.iter().all(|(_, worst)| in_step(*worst)), "{worst:?}");
}

/// One hour with devices whose clocks differ, on the Windows path. Each packet of 10 ms
/// has its own number, so audio that is lost, moved or written twice is seen.
mod an_hour {
    use super::*;
    use crate::microphone_clock::{chunk_time, MicrophoneClock};
    use crate::streaming::{ChunkAccumulator, SourceRole};

    const PACKETS: u64 = 360_000;
    const STALLS_MS: [u64; 8] = [100, 240, 260, 300, 380, 420, 600, 1_900];

    /// Two seconds of speech and half a second of room noise, with the packet number in it.
    fn sample(packet: u64) -> f32 {
        if packet % 250 < 200 {
            0.1 + packet as f32 * 1e-7
        } else {
            0.0005 + packet as f32 * 1e-9
        }
    }

    fn packet_of(sample: f32) -> u64 {
        let number = if sample > 0.05 {
            (f64::from(sample) - 0.1) / 1e-7
        } else {
            (f64::from(sample) - 0.0005) / 1e-9
        };
        number.round() as u64
    }

    /// When a packet was captured completely, in microseconds. A device with more `ppm`
    /// is faster.
    fn captured(packet: u64, ppm: i64) -> u64 {
        let time = (packet as i64 + 1) * 10_000;
        (time - time * ppm / 1_000_000) as u64
    }

    /// When the packet arrives. Every seven seconds the audio stalls, and then all of it
    /// arrives at once.
    fn arrives(packet: u64, ppm: i64, stalls: bool) -> u64 {
        let at = captured(packet, ppm);
        let (round, into) = (at / 7_000_000, at % 7_000_000);
        let stall = STALLS_MS[(round % 8) as usize] * 1_000;
        let jitter = packet * 7_919 % 9_000;
        if stalls && round > 0 && into < stall {
            at - into + stall
        } else {
            at + jitter
        }
    }

    /// What one side has in the file.
    #[derive(Default)]
    struct Stem {
        samples: u64,
        silence: u64,
        /// The packet that is written now, and its samples until now.
        packet: Option<(u64, u64)>,
    }

    impl Stem {
        fn write(&mut self, audio: &[f32]) {
            for sample in audio {
                self.samples += 1;
                if *sample == 0.0 {
                    self.silence += 1;
                    continue;
                }
                let number = packet_of(*sample);
                self.packet = Some(match self.packet {
                    Some((packet, count)) if packet == number => (packet, count + 1),
                    None => (number, 1),
                    Some((packet, count)) => {
                        assert_eq!(count, 160, "packet {packet} is there once");
                        assert_eq!(number, packet + 1, "the packets are in order");
                        (number, 1)
                    }
                });
            }
        }
    }

    /// Returns the silence in the microphone stem, and the largest distance of the two
    /// sides, both in ms.
    fn call(ppm: i64, stalls: bool) -> (u64, f64) {
        let start = Instant::now();
        let at = |micros| start + Duration::from_micros(micros);
        let mut clock = MicrophoneClock::new(None);
        let mut chunks = ChunkAccumulator::new();
        let (sink, system_rx) = crossbeam_channel::bounded(DUAL_SYSTEM_QUEUE_CAPACITY);
        let mut engine = LoopbackEngine::new(start, sink);
        let mut slots = DualSourceSlots {
            clock_origin: Some(start),
            ..Default::default()
        };
        let mut stems = [Stem::default(), Stem::default()];
        let (mut stream, mut next, mut arrived, mut worst) = (None, 0, 0, 0.0_f64);
        for step in 1..=PACKETS {
            let now = step * 10_000;
            while arrived <= now {
                if next > 0 {
                    clock.push(&[sample(next - 1); 160], at(arrived), |audio, origin| {
                        chunks.push(audio, |index, samples| {
                            let chunk = AudioChunk {
                                rms: 0.0,
                                samples,
                                timestamp: chunk_time(origin, index),
                                index,
                                source: SourceRole::Default,
                            };
                            slots.queue_voice(chunk, false);
                        });
                    });
                }
                arrived = arrives(next, ppm, stalls).max(arrived);
                next += 1;
            }
            for wanted in engine.tick(at(now)) {
                let event = if wanted.role == Role::Default {
                    stream = Some(wanted);
                    let device = "Speakers".into();
                    LoopbackEvent::Opened {
                        stream: wanted,
                        device,
                    }
                } else {
                    let error = crate::wasapi_loopback::OpenError::NoOutputDevice;
                    LoopbackEvent::OpenFailed {
                        stream: wanted,
                        error,
                    }
                };
                engine.handle(event, at(now));
            }
            let packet = LoopbackPacket {
                captured_at: at(now - 10_000),
                received_at: at(now),
                sample_rate: 16_000,
                samples: vec![sample(step - 1); 160],
            };
            let stream = stream.unwrap();
            engine.handle(LoopbackEvent::Packet { stream, packet }, at(now));
            for chunk in system_rx.try_iter() {
                slots.queue_system(chunk);
            }
            let complete = slots.complete_slot(at(now), false);
            while let Some(sides) = slots.take_slot(complete) {
                for (stem, audio) in stems.iter_mut().zip(sides) {
                    stem.write(&audio.expect("both sides have each slot"));
                }
                let times = [ppm, 0].into_iter().zip(&stems).map(|(ppm, stem)| {
                    let (packet, count) = stem.packet.unwrap();
                    captured(packet, ppm) as f64 / 1_000.0 + count as f64 / 16.0
                });
                let [voice, system]: [f64; 2] = times.collect::<Vec<_>>().try_into().unwrap();
                worst = worst.max((voice - system).abs());
            }
        }
        assert_eq!(stems[1].silence, 0, "the call side never paused");
        assert!(stems[0].samples > (PACKETS - 300) * 160);
        assert_eq!(stems[0].samples, stems[1].samples);
        println!(
            "{ppm} ppm, stalls {stalls}: {} ms of silence, {worst:.1} ms apart",
            stems[0].silence / 16
        );
        (stems[0].silence / 16, worst)
    }

    #[test]
    fn a_call_is_exact_for_an_hour() {
        let (silence, apart) = call(0, false);
        assert!(silence == 0 && apart <= 12.0, "{silence} {apart}");
    }

    #[test]
    fn a_call_with_a_microphone_that_stalls_is_exact_for_an_hour() {
        let (silence, apart) = call(0, true);
        assert!(silence == 0 && apart <= 12.0, "{silence} {apart}");
    }

    /// The clock follows a slow microphone with silence in the pauses. In an hour this
    /// one is 360 ms behind.
    #[test]
    fn a_call_with_a_slow_microphone_stays_in_step_for_an_hour() {
        for stalls in [false, true] {
            let (silence, apart) = call(-100, stalls);
            assert!((300..=400).contains(&silence), "{silence}");
            assert!(apart <= 80.0, "{apart}");
        }
    }

    /// Audio is never left out, so a fast microphone gets ahead by what its clock says.
    #[test]
    fn a_call_with_a_fast_microphone_loses_nothing_in_an_hour() {
        for stalls in [false, true] {
            let (silence, apart) = call(100, stalls);
            assert_eq!(silence, 0);
            assert!(apart <= 375.0, "{apart}");
        }
    }

    /// An in-person recording has each sample of its microphone, and nothing else.
    #[test]
    fn an_in_person_recording_is_exact_for_an_hour() {
        for ppm in [0, -100, 100] {
            for stalls in [false, true] {
                let queue = Arc::new(CaptureWriteQueue::new(CAPTURE_WRITE_QUEUE_SAMPLES));
                let mut reader = CaptureReader::new(Arc::clone(&queue));
                let mut stem = Stem::default();
                let mut batch = [0.0; 1_600];
                let mut arrived = 0;
                for packet in 0..=PACKETS {
                    if packet == PACKETS {
                        queue.finish();
                    } else {
                        arrived = arrives(packet, ppm, stalls).max(arrived);
                        let now = queue.started + Duration::from_micros(arrived);
                        queue.push_packet(&[sample(packet); 160], false, now);
                    }
                    loop {
                        let count = reader.take(&mut batch);
                        stem.write(&batch[..count]);
                        if count == 0 {
                            break;
                        }
                    }
                }
                assert_eq!(
                    (stem.samples, stem.silence),
                    (PACKETS * 160, 0),
                    "{ppm} ppm, stalls {stalls}"
                );
            }
        }
    }
}

/// Each order in which chunks, writes and the loss of the microphone can come. A chunk
/// carries the slot in which it was captured, and it must be written in that slot.
#[test]
fn a_microphone_that_goes_away_and_returns_is_exhaustively_proved() {
    use crate::verify::{explore_bfs, ExploreConfig, InvariantFailure, Model};

    const CALL_CHUNKS: u64 = 7;
    const LOSSES: u8 = 2;

    /// Slot, and the slot in which its audio was captured.
    type Pending = Vec<(u64, u64)>;

    #[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
    struct State {
        /// Chunks of the call side so far. This is the clock.
        now: u64,
        /// The capture slot of the first chunk of the microphone, and its next index.
        microphone: Option<(u64, u64)>,
        losses: u8,
        /// The capture slots of all microphone chunks, one bit each.
        heard: u64,
        written: u64,
        next_slot: Option<u64>,
        flushed_any: bool,
        voice: (Option<u64>, Pending),
        system: (Option<u64>, Pending),
        joins: bool,
        voice_delay: u64,
        ended: bool,
        fault: Option<String>,
    }

    #[derive(Debug, Clone, Copy)]
    enum Action {
        Call,
        Microphone,
        Write,
        Lose,
        /// The first chunk is a little older than the call side.
        Return {
            age: u64,
        },
        End,
    }

    struct Calls {
        origin: Instant,
    }

    impl Calls {
        fn chunk(&self, index: u64, captured: u64) -> AudioChunk {
            AudioChunk {
                samples: vec![captured as f32],
                rms: 0.0,
                timestamp: crate::microphone_clock::chunk_time(self.origin, captured),
                index,
                source: crate::streaming::SourceRole::Default,
            }
        }

        fn slots(&self, state: &State) -> DualSourceSlots {
            let side = |(last, pending): &(Option<u64>, Pending)| PendingSourceSlots {
                last: *last,
                samples: pending
                    .iter()
                    .map(|&(slot, captured)| (slot, vec![captured as f32]))
                    .collect(),
                ..PendingSourceSlots::default()
            };
            DualSourceSlots {
                next_slot: state.next_slot,
                flushed_any: state.flushed_any,
                voice: side(&state.voice),
                system: side(&state.system),
                voice_missing: state.microphone.is_none(),
                clock_origin: state.joins.then_some(self.origin),
                voice_delay: state.voice_delay,
                ..DualSourceSlots::default()
            }
        }
    }

    fn write(slots: &mut DualSourceSlots, last_slot: Option<u64>, state: &mut State) {
        let mut stats = DualSlotStats::default();
        let is_right = |side: Option<Vec<f32>>, slot: u64, expected: bool| match side {
            Some(samples) => expected && samples == [slot as f32],
            None => !expected,
        };
        slots
            .flush_slots_with::<()>(last_slot, &mut stats, |slot, voice, system| {
                let heard = state.heard >> slot & 1 == 1;
                if slot != state.written
                    || !is_right(voice, slot, heard)
                    || !is_right(system, slot, slot < state.now)
                {
                    state.fault = Some(format!("slot {slot} is wrong"));
                }
                state.written += 1;
                Ok(())
            })
            .unwrap();
    }

    impl Model for Calls {
        type State = State;
        type Action = Action;

        fn init(&self) -> Vec<State> {
            let microphone = Some((0, 0));
            vec![State {
                microphone,
                ..State::default()
            }]
        }

        fn actions(&self, state: &State, out: &mut Vec<Action>) {
            if state.ended || state.fault.is_some() {
                return;
            }
            out.extend([Action::Write, Action::End]);
            if state.now < CALL_CHUNKS {
                out.push(Action::Call);
            }
            match state.microphone {
                Some((first, index)) => {
                    // It can be one chunk ahead of the call side, or far behind.
                    if first + index <= state.now {
                        out.push(Action::Microphone);
                    }
                    if state.losses < LOSSES {
                        out.push(Action::Lose);
                    }
                }
                None => {
                    let heard = u64::from(u64::BITS - state.heard.leading_zeros());
                    let ages = (0..=2).filter(|age| state.now >= heard + age);
                    out.extend(ages.map(|age| Action::Return { age }));
                }
            }
        }

        fn step(&self, state: &State, action: &Action) -> Option<State> {
            let mut next = state.clone();
            let mut slots = self.slots(state);
            match *action {
                Action::Call => {
                    slots.queue_system(self.chunk(state.now, state.now));
                    next.now += 1;
                }
                Action::Microphone => {
                    let (first, index) = state.microphone?;
                    if first + index < state.written {
                        next.fault = Some(format!("slot {} came too late", first + index));
                    }
                    slots.queue_voice(self.chunk(index, first + index), false);
                    next.microphone = Some((first, index + 1));
                    next.heard |= 1 << (first + index);
                }
                Action::Write => {
                    let last_slot = slots.safe_slot();
                    write(&mut slots, last_slot, &mut next);
                }
                Action::Lose => {
                    slots.change_microphone(None, None, || false);
                    next.microphone = None;
                    next.losses += 1;
                }
                Action::Return { age } => {
                    slots.change_microphone(None, Some(self.origin), || false);
                    next.microphone = Some((state.now - age, 0));
                }
                Action::End => {
                    let last_slot = slots.last_slot();
                    write(&mut slots, last_slot, &mut next);
                    next.ended = true;
                }
            }
            let side = |side: &PendingSourceSlots| {
                let pending = side.samples.iter();
                let pending = pending.map(|(&slot, samples)| (slot, samples[0] as u64));
                (side.last, pending.collect())
            };
            next.next_slot = slots.next_slot;
            next.flushed_any = slots.flushed_any;
            next.voice = side(&slots.voice);
            next.system = side(&slots.system);
            next.joins = slots.clock_origin.is_some();
            next.voice_delay = slots.voice_delay;
            Some(next)
        }

        fn check(&self, state: &State, broken: &mut Vec<InvariantFailure>) {
            if let Some(fault) = &state.fault {
                broken.push(InvariantFailure::new("audio_in_its_slot", fault.clone()));
            }
            // What was queued but not written must still be there, on both sides.
            let waits = |captured: u64, pending: &Pending| {
                captured < state.written || pending.contains(&(captured, captured))
            };
            let voice = (0..u64::from(u64::BITS)).filter(|slot| state.heard >> slot & 1 == 1);
            let voice_waits = voice.into_iter().all(|slot| waits(slot, &state.voice.1));
            if !voice_waits || !(0..state.now).all(|slot| waits(slot, &state.system.1)) {
                let detail = format!("after {} slots", state.written);
                broken.push(InvariantFailure::new("no_audio_is_lost", detail));
            }
            if state.ended && !(state.voice.1.is_empty() && state.system.1.is_empty()) {
                broken.push(InvariantFailure::new("nothing_is_left_at_the_end", ""));
            }
        }
    }

    let model = Calls {
        origin: Instant::now(),
    };
    let limits = ExploreConfig {
        max_states: 500_000,
        max_depth: 60,
    };
    explore_bfs(&model, limits).assert_proved("a_microphone_that_goes_away_and_returns");
}
