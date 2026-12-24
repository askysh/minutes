//! A check of the device recovery with real devices, for a person with a headset.
//!
//! It runs the streams, the recovery and the mixer of a recording. All audio is
//! dropped as soon as its level is known, and nothing of it goes to a file. The
//! example `device_recovery_check` is the way to start it.

use super::*;
use std::sync::mpsc;
use std::time::Duration;

/// One line of the check: 100 ms of a side.
const SLOT: Duration = Duration::from_millis(100);
const ROUNDS: [&str; 3] = [
    "Put the headset into its case and close the case. Wait 10 seconds. Take it out again and put it on.",
    "QUICK: put the headset into its case, and take it out again at once. Put it on.",
    "Put the headset into its case and close the case. Wait 10 seconds. Take it out again and put it on.",
];

/// What came from one side of the recording.
#[derive(Default)]
struct Tally {
    slots: u64,
    gap: u64,
    longest_gap: u64,
    /// The loudest sample since the last line, and of all.
    peak: f32,
    loudest: f32,
}

impl Tally {
    fn add(&mut self, audio: Option<&[f32]>) {
        self.slots += 1;
        self.gap = if audio.is_some() { 0 } else { self.gap + 1 };
        self.longest_gap = self.longest_gap.max(self.gap);
        let samples = audio.unwrap_or_default().iter();
        self.peak = samples.fold(self.peak, |peak, sample| peak.max(sample.abs()));
        self.loudest = self.loudest.max(self.peak);
    }

    fn line(&mut self, name: Option<&str>) -> String {
        let peak = std::mem::take(&mut self.peak);
        let state = match name {
            None => "no device works".into(),
            Some(name) if self.gap > 2 => format!("{name}: nothing arrives"),
            Some(name) if peak == 0.0 => format!("{name}: only zeros"),
            Some(name) => format!("{name}: {:.0} dB", 20.0 * peak.log10()),
        };
        format!(
            "{state} (longest gap {:.1} s)",
            self.longest_gap as f64 / 10.0
        )
    }
}

/// The recording that is checked. The second side is empty when there is no call.
trait Rig {
    fn step(&mut self, sides: &mut [Tally; 2]);
    /// The devices in use, or `None` for a side that has none.
    fn devices(&self) -> Vec<Option<String>>;
    fn microphone(&self) -> Option<cpal::DeviceId>;
    /// More to print each second.
    fn note(&mut self) -> String {
        String::new()
    }
}

struct InPerson {
    input: Option<CaptureInput>,
    recovery: MicrophoneRecovery<OnlyMicrophones>,
    queue: Arc<CaptureWriteQueue>,
    /// The packets of the microphone in use at the last slot.
    packets: u64,
}

impl InPerson {
    fn start(wanted: Option<String>, stop: &Arc<AtomicBool>) -> Result<Self, CaptureError> {
        let microphones = Microphones { wanted };
        let queue = Arc::new(CaptureWriteQueue::new(CAPTURE_WRITE_QUEUE_SAMPLES));
        let input = build_capture_stream(&microphones.select(0)?, &queue, stop, true)?;
        let source = OnlyMicrophones {
            microphones,
            queue: Arc::clone(&queue),
            stop: Arc::clone(stop),
        };
        Ok(Self {
            input: Some(input),
            recovery: MicrophoneRecovery::new(source, Instant::now()),
            queue,
            packets: 0,
        })
    }
}

impl Rig for InPerson {
    fn step(&mut self, sides: &mut [Tally; 2]) {
        follow_microphones(&mut self.recovery, &mut self.input, &self.queue);
        const SLOT_SAMPLES: usize = 1_600;
        while self.queue.samples.len() >= SLOT_SAMPLES {
            let slot: Vec<f32> = (0..SLOT_SAMPLES)
                .filter_map(|_| self.queue.samples.pop())
                .collect();
            // A microphone that is muted sends zeros, and that is no gap.
            let packets = self.input.as_ref().map_or(0, |input| input.packets());
            let arrives = packets != 0 && packets != self.packets;
            self.packets = packets;
            sides[0].add(arrives.then_some(&slot));
        }
    }

    fn devices(&self) -> Vec<Option<String>> {
        vec![self.input.as_ref().map(|input| input.name.clone())]
    }

    fn microphone(&self) -> Option<cpal::DeviceId> {
        self.input.as_ref()?.id.clone()
    }
}

/// A tap that is never opened again. It shows what macOS does to a tap when the output
/// changes.
struct UntouchedTap {
    side: CallSide,
    tally: Tally,
    chunks: u64,
}

struct Call {
    voice: Option<AudioStream>,
    call: Option<CallSide>,
    microphone: MicrophoneRecovery<CallMicrophones>,
    call_recovery: MicrophoneRecovery<CallSource>,
    slots: DualSourceSlots,
    origin: Instant,
    untouched: UntouchedTap,
}

impl Call {
    /// `play` starts the sound that stands for the other person.
    fn start(stop: &Arc<AtomicBool>, play: impl FnOnce()) -> Result<Self, CaptureError> {
        let mut config = Config::default();
        config.recording.sources = Some(crate::config::SourcesConfig {
            voice: Some("default".into()),
            call: Some("auto".into()),
        });
        let CapturePlan::Dual(plan) = resolve_capture_plan(&config)? else {
            return Err(CaptureError::DeviceNotFound);
        };
        if !plan.follows_output() {
            let message = "this check of a call is for the Core Audio tap of macOS";
            return Err(CaptureError::Io(std::io::Error::other(message)));
        }
        let origin = Instant::now();
        let voice = AudioStream::start(None)?;
        let limit = Duration::from_secs(20);
        first_sample_time(&voice.receiver, limit, || voice.has_error());
        println!(
            "The microphone sent its first audio after {} ms.",
            origin.elapsed().as_millis()
        );
        let start = |first: bool| -> Result<CallSide, CaptureError> {
            let output = plan.output();
            let mut backend = crate::system_audio_backend::system_audio_backend_for_config(
                &config,
                plan.call_override.clone(),
            )?;
            let (sink, chunks) = crossbeam_channel::bounded(DUAL_SYSTEM_QUEUE_CAPACITY);
            let stream = if first {
                backend.start(sink)?
            } else {
                backend.start_at(sink, origin)?
            };
            Ok(CallSide::new(stream, chunks, &plan, output))
        };
        let (opening, call) = (Instant::now(), start(true)?);
        let quiet = Duration::from_secs(4);
        let early = first_sample_time(&call.chunks, quiet, || call.has_error());
        play();
        first_sample_time(&call.chunks, limit, || call.has_error());
        println!(
            "The call side sent its first audio after {} ms{}.",
            opening.elapsed().as_millis(),
            if early.is_some() {
                ""
            } else {
                ". It waited until something played"
            }
        );
        let untouched = start(false)?;
        let microphones = CallMicrophones {
            microphones: Microphones { wanted: None },
            on_clock: false,
            stop: Arc::clone(stop),
        };
        let source = CallSource {
            config: config.clone(),
            plan: plan.clone(),
            stop: Arc::clone(stop),
        };
        // The check begins now, and not with the audio that waited for the tap.
        let _ = voice.receiver.try_iter().count();
        Ok(Self {
            voice: Some(voice),
            call: Some(call),
            microphone: MicrophoneRecovery::new(microphones, Instant::now()),
            call_recovery: MicrophoneRecovery::new(source, Instant::now()),
            slots: DualSourceSlots {
                by_time: Some(Instant::now()),
                ..Default::default()
            },
            origin,
            untouched: UntouchedTap {
                side: untouched,
                tally: Tally::default(),
                chunks: 0,
            },
        })
    }
}

impl Rig for Call {
    fn step(&mut self, sides: &mut [Tally; 2]) {
        let now = Instant::now();
        if let Some(retired) = self.microphone.poll(&mut self.voice, self.origin, now) {
            self.slots
                .change_microphone(retired.as_ref(), None, || false);
            self.microphone.close(retired);
        }
        if let Some(retired) = self.call_recovery.poll(&mut self.call, self.origin, now) {
            self.slots.change_call_side(retired.as_ref());
            self.call_recovery.close(retired);
        }
        let (no_voice, no_call) = (crossbeam_channel::never(), crossbeam_channel::never());
        let voice = self
            .voice
            .as_ref()
            .map_or(&no_voice, |voice| &voice.receiver);
        let call = self.call.as_ref().map_or(&no_call, |call| &call.chunks);
        self.slots.drain(voice, call, || false);
        let complete = self.slots.complete_slot(now, false);
        while let Some(slot) = self.slots.take_slot(complete) {
            for (side, audio) in sides.iter_mut().zip(slot) {
                side.add(audio.as_deref());
            }
        }
        for chunk in self.untouched.side.chunks.try_iter() {
            self.untouched.chunks += 1;
            self.untouched.tally.add(Some(&chunk.samples));
        }
    }

    fn devices(&self) -> Vec<Option<String>> {
        let voice = self.voice.as_ref().map(|voice| voice.device_name.clone());
        vec![voice, self.call.as_ref().map(|call| call.name.clone())]
    }

    fn microphone(&self) -> Option<cpal::DeviceId> {
        self.voice.as_ref()?.id().cloned()
    }

    fn note(&mut self) -> String {
        let chunks = std::mem::take(&mut self.untouched.chunks);
        let peak = std::mem::take(&mut self.untouched.tally.peak);
        let state = match (chunks, peak) {
            (0, _) => "sends NOTHING",
            (_, 0.0) => "sends ONLY ZEROS",
            _ => "goes on",
        };
        format!(" | a tap that is never opened again {state}")
    }
}

/// Plays a file from another process, because a tap hears what other apps play.
pub fn play(path: &Path) -> std::io::Result<std::process::Child> {
    crate::engine_process::command("/usr/bin/afplay")
        .arg(path)
        .spawn()
}

/// Three rounds with a headset. `play` starts the sound of a call. `confirmed` gets a
/// message each time that the person has finished a round. Returns whether all of it was
/// right.
pub fn with_a_headset(
    call: bool,
    play: impl FnOnce(),
    confirmed: &mpsc::Receiver<()>,
) -> Result<bool, CaptureError> {
    let stop = Arc::new(AtomicBool::new(false));
    let rig: Box<dyn Rig> = if call {
        Box::new(Call::start(&stop, play)?)
    } else {
        Box::new(InPerson::start(None, &stop)?)
    };
    let mut check = Check::new(rig, call);
    check.run_for(Duration::from_secs(5));
    let mut good = true;
    let sides = if call {
        &check.sides[..]
    } else {
        &check.sides[..1]
    };
    if sides.iter().any(|side| side.loudest == 0.0) {
        println!("FAIL. One side has only zeros. macOS sends zeros when the permission is missing, see the text above. The microphone of a MacBook sends zeros while the lid is closed.");
        return Ok(false);
    }
    if check.microphone.as_ref().is_some_and(is_built_in) {
        println!("FAIL. The Mac uses its own microphone. Connect the headset, choose it as input and output in the sound settings, and start again.");
        return Ok(false);
    }
    let _ = confirmed.try_iter().count();
    for (index, todo) in ROUNDS.iter().enumerate() {
        println!("\nROUND {}: {todo}\nThen press Return.\n", index + 1);
        let seen = check.changes;
        while confirmed.try_recv().is_err() {
            check.run_for(Duration::from_millis(100));
        }
        let settled = check.settles_within(Duration::from_secs(15));
        let changed = check.changes != seen;
        println!(
            "ROUND {}: {}",
            index + 1,
            match (settled, changed) {
                (false, _) => "FAIL, not all sides work on the right device after 15 seconds",
                (true, true) => "good",
                (true, false) => "good, but the microphone in use never changed",
            }
        );
        good &= settled;
    }
    check.run_for(Duration::from_secs(3));
    Ok(check.verdict(good, Duration::from_secs(6)))
}

struct Check {
    rig: Box<dyn Rig>,
    sides: [Tally; 2],
    call: bool,
    started: Instant,
    printed: Instant,
    microphone: Option<cpal::DeviceId>,
    /// How often another microphone was in use.
    changes: u32,
}

impl Check {
    fn new(rig: Box<dyn Rig>, call: bool) -> Self {
        let now = Instant::now();
        let microphone = rig.microphone();
        Self {
            rig,
            sides: Default::default(),
            call,
            started: now,
            printed: now,
            microphone,
            changes: 0,
        }
    }

    fn run_for(&mut self, time: Duration) {
        let end = Instant::now() + time;
        while Instant::now() < end {
            self.step();
        }
    }

    fn step(&mut self) {
        self.rig.step(&mut self.sides);
        let microphone = self.rig.microphone();
        self.changes += u32::from(microphone != self.microphone);
        self.microphone = microphone;
        if self.printed.elapsed() >= Duration::from_secs(1) {
            self.printed += Duration::from_secs(1);
            let devices = self.rig.devices();
            let sides = self.sides.iter_mut().zip(["microphone", "call"]);
            let sides = sides.zip(&devices);
            let text: Vec<String> = sides
                .map(|((side, tag), name)| format!("{tag}: {}", side.line(name.as_deref())))
                .collect();
            println!(
                "{:4} s | {} | recorded {:.1} s{}",
                self.started.elapsed().as_secs(),
                text.join(" | "),
                self.recorded().as_secs_f64(),
                self.rig.note()
            );
        }
        std::thread::sleep(Duration::from_millis(20));
    }

    fn recorded(&self) -> Duration {
        SLOT * self.sides[0].slots as u32
    }

    /// Whether each side has audio, from the device that the system prefers.
    fn settles_within(&mut self, limit: Duration) -> bool {
        let end = Instant::now() + limit;
        let mut since = Instant::now();
        while Instant::now() < end {
            self.step();
            let preferred = Microphones { wanted: None }.preferred();
            let works = self.sides.iter().all(|side| side.gap == 0)
                && self.rig.devices().iter().all(Option::is_some)
                && self.rig.microphone() == preferred;
            if !works {
                since = Instant::now();
            } else if since.elapsed() >= Duration::from_secs(4) {
                return true;
            }
        }
        false
    }

    fn verdict(&mut self, rounds: bool, longest: Duration) -> bool {
        let error = self.started.elapsed().abs_diff(self.recorded());
        // The mixer holds back a few slots.
        let on_time = error < Duration::from_millis(700);
        let gaps = self.sides.iter().map(|side| SLOT * side.longest_gap as u32);
        let short = gaps.max().unwrap_or_default() <= longest;
        println!("\nAll rounds good: {rounds}");
        println!("The recording is as long as the time that passed: {on_time} ({error:.1?} of difference)");
        println!("No gap is longer than {longest:?}: {short}");
        for (side, tag) in self
            .sides
            .iter()
            .zip(["microphone", "call"])
            .take(1 + usize::from(self.call))
        {
            println!(
                "  {tag}: longest gap {:.1} s",
                side.longest_gap as f64 / 10.0
            );
        }
        let good = rounds && on_time && short;
        println!("{}", if good { "PASS" } else { "FAIL" });
        good
    }
}

/// Plays the part of the headset: a device of this process only, on top of the
/// microphone of the Mac. No other app sees it.
#[cfg(target_os = "macos")]
struct TestHeadset {
    _device: cidre::core_audio::AggregateDevice,
}

#[cfg(target_os = "macos")]
impl TestHeadset {
    const NAME: &'static str = "Minutes Test Headset";

    fn plug_in() -> Result<Self, CaptureError> {
        use cidre::{cf, core_audio as ca};
        let error = |text: String| CaptureError::Io(std::io::Error::other(text));
        let built_in = ca::System::devices()
            .unwrap_or_default()
            .into_iter()
            .find(|device| {
                let streams = device.streams().unwrap_or_default();
                device.transport_type() == Ok(ca::DeviceTransportType::BUILT_IN)
                    && streams.iter().any(|stream| stream.direction() == Ok(1))
            })
            .ok_or(CaptureError::DeviceNotFound)?;
        let uid = built_in.uid().map_err(|e| error(e.to_string()))?;
        let microphone =
            cf::DictionaryOf::with_keys_values(&[ca::sub_device_keys::uid()], &[uid.as_type_ref()]);
        let about = cf::DictionaryOf::with_keys_values(
            &[
                ca::aggregate_device_keys::is_private(),
                ca::aggregate_device_keys::name(),
                ca::aggregate_device_keys::uid(),
                ca::aggregate_device_keys::sub_device_list(),
            ],
            &[
                cf::Boolean::value_true().as_type_ref(),
                &cf::String::from_str(Self::NAME),
                &cf::String::from_str("minutes-test-headset"),
                &cf::ArrayOf::from_slice(&[microphone.as_ref()]),
            ],
        );
        let device = ca::AggregateDevice::with_desc(&about).map_err(|e| error(e.to_string()))?;
        Ok(Self { _device: device })
    }
}

/// The same recovery with a headset that this process makes itself. It is a pinned
/// microphone, so the devices of the system stay as they are. The headset goes away and
/// comes back three times. The recording must go on with the microphone of the Mac.
#[cfg(target_os = "macos")]
pub fn with_a_test_headset() -> Result<bool, CaptureError> {
    let stop = Arc::new(AtomicBool::new(false));
    let mut headset = Some(TestHeadset::plug_in()?);
    let wanted = Some(TestHeadset::NAME.to_string());
    let rig = InPerson::start(wanted, &stop)?;
    let mut check = Check::new(Box::new(rig), false);
    check.run_for(Duration::from_secs(3));
    if check.sides[0].loudest == 0.0 {
        println!("The microphone sends only zeros. The lid is closed, or the permission is missing. The check counts packets, so it goes on.");
    }
    let mut good = true;
    for (round, away) in [5_000, 300, 5_000].into_iter().enumerate() {
        println!("The test headset goes away for {away} ms.");
        drop(headset.take());
        check.run_for(Duration::from_millis(away));
        let stand_in = check.rig.devices().remove(0);
        headset = Some(TestHeadset::plug_in()?);
        check.run_for(Duration::from_secs(5));
        let back = check.rig.devices().remove(0);
        println!("Round {}: {stand_in:?}, and then {back:?}", round + 1);
        good &= back.as_deref() == Some(TestHeadset::NAME) && check.sides[0].gap == 0;
        good &= away < 1_000 || (stand_in.is_some() && stand_in != back);
    }
    Ok(check.verdict(good, Duration::from_secs(4)))
}
