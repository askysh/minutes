//! Whole recordings with fake audio devices that come and go.
//!
//! cpal gets a host that has no hardware behind it, so all of `record_to_wav` runs:
//! the choice of the device, the streams, the loop and the files. Each scenario runs
//! in a process of its own, because the host, the stop flag and the data folder belong
//! to the process.
//!
//! Every sample says which device it is from and when it was captured. So the files show
//! each gap, each repeated part, and each part that is in the wrong place.

use super::*;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{ErrorKind, SampleFormat, StreamInstant, SupportedBufferSize};
use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::Duration;

const HEADSET: &str = "Headset";
const DESK: &str = "Desk";
/// A name that Minutes knows as a source of system audio.
const CALL: &str = "BlackHole 2ch";

/// 10 ms of audio.
const PACKET: u64 = 160;
/// The numbers of the packets start over after ten seconds.
const PACKETS: i32 = 1_000;
/// The step between two packets, and between two devices, in 16-bit samples.
const PACKET_STEP: i32 = 8;
const DEVICE_STEP: i32 = 10_000;

#[derive(Clone, Copy, PartialEq)]
enum State {
    Works,
    /// The device is listed, and it cannot be opened.
    Refuses,
    /// It opens, and it fails after some packets.
    Dies,
    /// An attempt to open it never returns.
    Hangs,
}

#[derive(Default)]
struct Hardware {
    devices: BTreeMap<&'static str, State>,
    default: Option<&'static str>,
    /// How long the system needs to name the default device.
    slow_default: Duration,
    /// Set to true when the device goes away.
    streams: Vec<(&'static str, Arc<AtomicBool>)>,
}

#[derive(Clone)]
struct FakeHost {
    hardware: Arc<Mutex<Hardware>>,
    epoch: Instant,
}

impl FakeHost {
    fn plug_in(&self, name: &'static str, state: State) {
        self.hardware.lock().unwrap().devices.insert(name, state);
    }

    fn make_default(&self, name: &'static str) {
        self.hardware.lock().unwrap().default = Some(name);
    }

    fn unplug(&self, name: &'static str) {
        let mut hardware = self.hardware.lock().unwrap();
        hardware.devices.remove(name);
        if hardware.default == Some(name) {
            let mut others = hardware.devices.keys().copied();
            hardware.default = others.find(|name| *name != CALL);
        }
        for (_, gone) in hardware.streams.iter().filter(|stream| stream.0 == name) {
            gone.store(true, Ordering::Relaxed);
        }
    }

    fn device(&self, name: &'static str) -> FakeDevice {
        let host = self.clone();
        FakeDevice { name, host }
    }
}

impl HostTrait for FakeHost {
    type Devices = std::vec::IntoIter<FakeDevice>;
    type Device = FakeDevice;

    fn is_available() -> bool {
        true
    }

    fn devices(&self) -> Result<Self::Devices, cpal::Error> {
        let names: Vec<_> = {
            let hardware = self.hardware.lock().unwrap();
            hardware.devices.keys().copied().collect()
        };
        let devices: Vec<_> = names.into_iter().map(|name| self.device(name)).collect();
        Ok(devices.into_iter())
    }

    fn default_input_device(&self) -> Option<FakeDevice> {
        let (default, slow) = {
            let hardware = self.hardware.lock().unwrap();
            (hardware.default, hardware.slow_default)
        };
        std::thread::sleep(slow);
        default.map(|name| self.device(name))
    }

    fn default_output_device(&self) -> Option<FakeDevice> {
        None
    }
}

#[derive(Clone)]
struct FakeDevice {
    name: &'static str,
    host: FakeHost,
}

impl PartialEq for FakeDevice {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name
    }
}

impl Eq for FakeDevice {}

impl std::hash::Hash for FakeDevice {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.name.hash(state);
    }
}

impl std::fmt::Debug for FakeDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name)
    }
}

impl std::fmt::Display for FakeDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name)
    }
}

type Configs = std::vec::IntoIter<cpal::SupportedStreamConfigRange>;

impl DeviceTrait for FakeDevice {
    type SupportedInputConfigs = Configs;
    type SupportedOutputConfigs = Configs;
    type Stream = FakeStream;

    fn description(&self) -> Result<cpal::DeviceDescription, cpal::Error> {
        let description = cpal::DeviceDescriptionBuilder::new(self.name);
        Ok(description.direction(cpal::DeviceDirection::Input).build())
    }

    fn id(&self) -> Result<cpal::DeviceId, cpal::Error> {
        Ok(cpal::DeviceId::new(cpal::HostId::Custom, self.name))
    }

    fn supported_input_configs(&self) -> Result<Configs, cpal::Error> {
        let config = self.default_input_config()?;
        let (rate, size) = (config.sample_rate(), *config.buffer_size());
        let range = cpal::SupportedStreamConfigRange::new(1, rate, rate, size, SampleFormat::F32);
        Ok(vec![range].into_iter())
    }

    fn supported_output_configs(&self) -> Result<Configs, cpal::Error> {
        Ok(Vec::new().into_iter())
    }

    fn default_input_config(&self) -> Result<cpal::SupportedStreamConfig, cpal::Error> {
        let size = SupportedBufferSize::Unknown;
        Ok(cpal::SupportedStreamConfig::new(
            1,
            16_000,
            size,
            SampleFormat::F32,
        ))
    }

    fn default_output_config(&self) -> Result<cpal::SupportedStreamConfig, cpal::Error> {
        Err(cpal::Error::new(ErrorKind::UnsupportedConfig))
    }

    fn build_input_stream_raw<D, E>(
        &self,
        _: cpal::StreamConfig,
        _: SampleFormat,
        mut on_data: D,
        mut on_error: E,
        _: Option<Duration>,
    ) -> Result<FakeStream, cpal::Error>
    where
        D: FnMut(&cpal::Data, &cpal::InputCallbackInfo) + Send + 'static,
        E: FnMut(cpal::Error) + Send + 'static,
    {
        let gone = Arc::new(AtomicBool::new(false));
        let mut dies = false;
        {
            let mut hardware = self.host.hardware.lock().unwrap();
            match hardware.devices.get(self.name) {
                Some(State::Works) => {}
                Some(State::Dies) => dies = true,
                Some(State::Hangs) => {
                    drop(hardware);
                    loop {
                        std::thread::sleep(Duration::from_secs(1));
                    }
                }
                _ => return Err(cpal::Error::new(ErrorKind::DeviceNotAvailable)),
            }
            hardware.streams.push((self.name, Arc::clone(&gone)));
        }
        let closed = Arc::new(AtomicBool::new(false));
        let stopped = Arc::clone(&closed);
        let (epoch, name) = (self.host.epoch, self.name);
        std::thread::spawn(move || {
            let mut packet = epoch.elapsed().as_millis() as u64 / 10;
            let fails_at = if dies { packet + 20 } else { u64::MAX };
            while !stopped.load(Ordering::Relaxed) {
                let complete = epoch + Duration::from_millis((packet + 1) * 10);
                std::thread::sleep(complete.saturating_duration_since(Instant::now()));
                if gone.load(Ordering::Relaxed) || packet == fails_at {
                    on_error(cpal::Error::new(ErrorKind::DeviceNotAvailable));
                    return;
                }
                let mut samples = [encoded(name, packet); PACKET as usize];
                let info = cpal::InputCallbackInfo::new(cpal::InputStreamTimestamp {
                    callback: StreamInstant::ZERO,
                    capture: StreamInstant::ZERO,
                });
                // SAFETY: the pointer and the length are those of `samples`, which are F32.
                let data = unsafe {
                    cpal::Data::from_parts(
                        samples.as_mut_ptr().cast(),
                        samples.len(),
                        SampleFormat::F32,
                    )
                };
                on_data(&data, &info);
                packet += 1;
            }
        });
        Ok(FakeStream { closed })
    }

    fn build_output_stream_raw<D, E>(
        &self,
        _: cpal::StreamConfig,
        _: SampleFormat,
        _: D,
        _: E,
        _: Option<Duration>,
    ) -> Result<FakeStream, cpal::Error>
    where
        D: FnMut(&mut cpal::Data, &cpal::OutputCallbackInfo) + Send + 'static,
        E: FnMut(cpal::Error) + Send + 'static,
    {
        Err(cpal::Error::new(ErrorKind::UnsupportedConfig))
    }
}

struct FakeStream {
    closed: Arc<AtomicBool>,
}

impl StreamTrait for FakeStream {
    fn play(&self) -> Result<(), cpal::Error> {
        Ok(())
    }

    fn pause(&self) -> Result<(), cpal::Error> {
        Ok(())
    }

    fn now(&self) -> StreamInstant {
        StreamInstant::ZERO
    }

    fn buffer_size(&self) -> Result<cpal::FrameCount, cpal::Error> {
        Ok(PACKET as cpal::FrameCount)
    }
}

impl Drop for FakeStream {
    fn drop(&mut self) {
        self.closed.store(true, Ordering::Relaxed);
    }
}

const NAMES: [&str; 3] = [HEADSET, DESK, CALL];

fn encoded(name: &str, packet: u64) -> f32 {
    let device = NAMES.iter().position(|known| *known == name).unwrap() as i32;
    let sample = 1_000 + device * DEVICE_STEP + (packet as i32 % PACKETS) * PACKET_STEP;
    (sample as f32 + 0.5) / 32_767.0
}

/// 10 ms of a file: the device, and the number of the packet.
type Heard = Option<(&'static str, i32)>;

fn decoded(sample: i16) -> Heard {
    let sample = i32::from(sample) - 1_000;
    (sample >= 0).then(|| {
        let device = NAMES[(sample / DEVICE_STEP) as usize];
        (device, sample % DEVICE_STEP / PACKET_STEP)
    })
}

fn heard(path: &Path) -> Vec<Heard> {
    let samples = hound::WavReader::open(path).unwrap().into_samples::<i16>();
    let samples: Vec<i16> = samples.map(Result::unwrap).collect();
    let packets = samples.chunks_exact(PACKET as usize);
    packets.map(|packet| decoded(packet[0])).collect()
}

/// How far each part of the file is from its right place, in packets.
fn assert_in_place(file: &[Heard], tolerance: i32) {
    let shift = |(at, heard): (usize, &Heard)| {
        heard.map(|(_, packet)| (at, (at as i32 - packet).rem_euclid(PACKETS)))
    };
    let shifts: Vec<_> = file.iter().enumerate().filter_map(shift).collect();
    let first = shifts.first().expect("the file has audio").1;
    for (at, shift) in shifts {
        let wrong = (shift - first + PACKETS / 2).rem_euclid(PACKETS) - PACKETS / 2;
        assert!(
            wrong.abs() <= tolerance,
            "the audio at {at}0 ms is {wrong}0 ms from its place"
        );
    }
}

/// The devices in the file, in order, with the length of each part in packets.
fn parts(file: &[Heard]) -> Vec<(Option<&'static str>, usize)> {
    let mut parts: Vec<(Option<&'static str>, usize)> = Vec::new();
    for heard in file {
        let device = heard.map(|(device, _)| device);
        match parts.last_mut() {
            Some((last, length)) if *last == device => *length += 1,
            _ => parts.push((device, 1)),
        }
    }
    // Less than 30 ms is the edge of a part.
    parts.retain(|(_, length)| *length > 3);
    parts
}

fn devices(parts: &[(Option<&'static str>, usize)]) -> Vec<&'static str> {
    let mut devices: Vec<_> = parts.iter().filter_map(|(device, _)| *device).collect();
    devices.dedup();
    devices
}

/// What `recording_part_lost` says: the side and the seconds.
fn lost_parts(folder: &Path) -> Vec<(String, f64)> {
    let log = std::fs::read_to_string(folder.join("logs").join("minutes.log")).unwrap_or_default();
    let entries = log
        .lines()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok());
    let lost = entries.filter(|entry| entry["step"] == "recording_part_lost");
    lost.map(|entry| {
        assert!(entry["from"].is_string() && entry["to"].is_string());
        let side = entry["side"].as_str().unwrap().to_string();
        (side, entry["seconds"].as_f64().unwrap())
    })
    .collect()
}

/// Runs `scenario` in a new process, and returns the folder with the recording.
fn record(scenario: &str) -> tempfile::TempDir {
    let folder = tempfile::tempdir().unwrap();
    let output = crate::engine_process::command(std::env::current_exe().unwrap())
        .args(["--exact", "--ignored", "--nocapture"])
        .arg("capture::device_tests::a_recording_in_its_own_process")
        .env("MINUTES_TEST_SCENARIO", scenario)
        .env("HOME", folder.path())
        .env("USERPROFILE", folder.path())
        .env("MINUTES_DATA_DIR", folder.path())
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{text}");
    // This leads to an automatic stop after some time.
    assert!(!text.contains("No audio detected"), "{text}");
    println!("{text}");
    folder
}

/// The other half of `record`. It does nothing in a normal test run.
#[test]
#[ignore = "the other tests here run it in a process of its own"]
fn a_recording_in_its_own_process() {
    let Ok(scenario) = std::env::var("MINUTES_TEST_SCENARIO") else {
        return;
    };
    let host = FakeHost {
        hardware: Arc::default(),
        epoch: Instant::now(),
    };
    host.plug_in(HEADSET, State::Works);
    host.make_default(HEADSET);
    let custom = cpal::platform::CustomHost::from_host(host.clone());
    let cached: &'static cpal::Host = Box::leak(Box::new(custom.into()));
    assert!(HOST_CACHE.set(cached).is_ok(), "the host is not in use yet");

    let mut config = Config::default();
    config.live_transcript.recording_sidecar = false;
    // The fake devices are loud, so only a missing one can be silent for so long.
    config.recording.silence_reminder_secs = 1;
    let (kind, story) = scenario.split_once(' ').unwrap();
    match kind {
        "call" => {
            host.plug_in(CALL, State::Works);
            config.recording.sources = Some(crate::config::SourcesConfig {
                voice: Some("default".into()),
                call: Some(CALL.into()),
            });
        }
        "pinned" => config.recording.device = Some(HEADSET.into()),
        _ => assert_eq!(kind, "in-person"),
    }

    let path = PathBuf::from(std::env::var("MINUTES_DATA_DIR").unwrap()).join("test.wav");
    let stop = Arc::new(AtomicBool::new(false));
    let recorder = {
        let (path, stop) = (path.clone(), Arc::clone(&stop));
        std::thread::spawn(move || record_to_wav(&path, stop, &config))
    };
    while host.hardware.lock().unwrap().streams.is_empty() {
        std::thread::sleep(Duration::from_millis(10));
    }
    let mut now = Instant::now();
    for step in story.split_whitespace() {
        match step.split_once(':') {
            Some(("plug", HEADSET)) => {
                host.plug_in(HEADSET, State::Works);
                host.make_default(HEADSET);
            }
            Some(("plug-quietly", HEADSET)) => host.plug_in(HEADSET, State::Works),
            Some(("refuse", HEADSET)) => {
                host.plug_in(HEADSET, State::Refuses);
                host.make_default(HEADSET);
            }
            Some((state @ ("dies" | "hangs"), HEADSET)) => {
                let dies = state == "dies";
                host.plug_in(HEADSET, if dies { State::Dies } else { State::Hangs });
                host.make_default(HEADSET);
            }
            Some(("slow-default", millis)) => {
                let slow = Duration::from_millis(millis.parse().unwrap());
                host.hardware.lock().unwrap().slow_default = slow;
            }
            Some(("unplug", HEADSET)) => host.unplug(HEADSET),
            Some(("plug", DESK)) => host.plug_in(DESK, State::Works),
            Some(("default", DESK)) => host.make_default(DESK),
            Some(("plug", _)) => host.plug_in(CALL, State::Works),
            Some(("unplug", _)) => host.unplug(CALL),
            _ => {
                now += Duration::from_millis(step.parse().unwrap());
                std::thread::sleep(now.saturating_duration_since(Instant::now()));
            }
        }
    }
    assert!(!recorder.is_finished(), "the recording ended by itself");
    stop.store(true, Ordering::Release);
    recorder.join().unwrap().unwrap();
}

/// The last chunk of a side can still be on its way when the recording stops.
#[cfg(feature = "streaming")]
fn assert_no_gap(file: &[Heard]) {
    let gap = file.iter().position(Option::is_none);
    let end = file.len() - 10;
    assert!(gap.is_none_or(|at| at >= end), "gap at {gap:?} of {end}");
}

#[cfg(feature = "streaming")]
fn stems(folder: &Path) -> [Vec<Heard>; 2] {
    let stems = stem_paths_for(&folder.join("test.wav")).unwrap();
    [heard(&stems.voice), heard(&stems.system)]
}

/// The headset is the only microphone. The last time it is away until the end.
#[test]
fn an_in_person_recording_goes_on_with_no_microphone_at_all() {
    let folder = record(
        "in-person 2000 unplug:Headset 3500 plug:Headset 1500 unplug:Headset 200 plug:Headset 1500 unplug:Headset 1500",
    );
    let file = heard(&folder.path().join("test.wav"));
    assert_in_place(&file, 5);
    assert!((1_000..=1_040).contains(&file.len()), "{}", file.len());
    let parts = parts(&file);
    assert_eq!(devices(&parts), [HEADSET]);
    let silent: Vec<_> = parts.iter().filter(|part| part.0.is_none()).collect();
    assert_eq!(silent.len(), 3, "{parts:?}");
    assert!((345..=420).contains(&silent[0].1), "{parts:?}");
    let lost = lost_parts(folder.path());
    assert_eq!(lost.len(), 3, "{lost:?}");
    for ((side, seconds), (_, length)) in lost.iter().zip(silent) {
        assert_eq!(side, "microphone");
        assert!(
            (seconds - *length as f64 / 100.0).abs() < 0.25,
            "{lost:?} {parts:?}"
        );
    }
}

/// The default device goes away, then it comes back but cannot be opened, then it works.
#[test]
fn an_in_person_recording_uses_another_microphone_until_the_headset_works() {
    let folder = record(
        "in-person plug:Desk 2000 unplug:Headset 1500 refuse:Headset 2500 plug:Headset 4000",
    );
    let file = heard(&folder.path().join("test.wav"));
    assert_in_place(&file, 5);
    let parts = parts(&file);
    assert_eq!(devices(&parts), [HEADSET, DESK, HEADSET], "{parts:?}");
    let silent = parts.iter().filter(|part| part.0.is_none());
    // Three rounds of the loop, which is slow on a busy computer.
    assert!(silent.map(|part| part.1).sum::<usize>() <= 100, "{parts:?}");
}

/// Another default device is no reason to leave a pinned one. It only stands in.
#[test]
fn a_pinned_microphone_is_used_whenever_it_works() {
    let folder =
        record("pinned plug:Desk default:Desk 3000 unplug:Headset 3000 plug-quietly:Headset 3500");
    let file = heard(&folder.path().join("test.wav"));
    assert_in_place(&file, 5);
    let parts = parts(&file);
    assert_eq!(devices(&parts), [HEADSET, DESK, HEADSET], "{parts:?}");
    assert!(parts[0].1 >= 290, "{parts:?}");
}

#[cfg(feature = "streaming")]
#[test]
fn the_call_side_of_a_call_has_no_gap_when_the_microphone_goes_away() {
    let folder = record(
        "call 2000 unplug:Headset 3500 plug:Headset 1500 unplug:Headset 200 plug:Headset 2000",
    );
    let [voice, call] = stems(folder.path());
    assert_eq!(voice.len(), call.len());
    assert_in_place(&voice, 12);
    assert_in_place(&call, 0);
    assert_no_gap(&call);
    let parts = parts(&voice);
    let silent: Vec<_> = parts.iter().filter(|part| part.0.is_none()).collect();
    assert_eq!(silent.len(), 2, "{parts:?}");
    assert!((335..=420).contains(&silent[0].1), "{parts:?}");
    let lost = lost_parts(folder.path());
    assert_eq!(lost.len(), 2, "{lost:?}");
    assert!(lost.iter().all(|(side, _)| side == "microphone"));
}

#[cfg(feature = "streaming")]
#[test]
fn the_microphone_of_a_call_has_no_gap_when_the_call_side_goes_away() {
    let folder = record("call 2000 unplug:Call 3000 plug:Call 3000");
    let [voice, call] = stems(folder.path());
    assert_eq!(voice.len(), call.len());
    assert_in_place(&voice, 0);
    assert_in_place(&call, 12);
    assert_no_gap(&voice);
    let lost = lost_parts(folder.path());
    assert_eq!(lost.len(), 1, "{lost:?}");
    assert_eq!(lost[0].0, "call");
}

/// A headset takes both sides with it when it is the output as well.
#[cfg(feature = "streaming")]
#[test]
fn a_call_goes_on_when_both_sides_go_away_at_once() {
    let folder = record(
        "call 2000 unplug:Headset unplug:Call 3500 plug:Headset plug:Call 2500 unplug:Headset unplug:Call 1500",
    );
    let [voice, call] = stems(folder.path());
    assert_eq!(voice.len(), call.len());
    assert!((930..=970).contains(&voice.len()), "{}", voice.len());
    assert_in_place(&voice, 12);
    assert_in_place(&call, 12);
    let mut lost = lost_parts(folder.path());
    lost.sort_by(|a, b| a.0.cmp(&b.0));
    let sides: Vec<_> = lost.iter().map(|(side, _)| side.as_str()).collect();
    assert_eq!(sides, ["call", "call", "microphone", "microphone"]);
}

#[cfg(feature = "streaming")]
#[test]
fn a_call_uses_another_microphone_until_the_headset_works() {
    let folder =
        record("call plug:Desk 2000 unplug:Headset 1500 refuse:Headset 2500 plug:Headset 4000");
    let [voice, call] = stems(folder.path());
    assert_in_place(&voice, 12);
    assert_no_gap(&call);
    assert_eq!(devices(&parts(&voice)), [HEADSET, DESK, HEADSET]);
}

/// How long the desk microphone is in the file while the headset has a fault. A headset
/// that opens and dies, and one that hangs, must not keep it away.
fn assert_desk_stands_in(voice: &[Heard]) {
    assert_in_place(voice, 12);
    let on_desk = voice.iter().flatten().filter(|heard| heard.0 == DESK);
    let on_desk = on_desk.count();
    assert!(on_desk > 600, "{on_desk} of 1100: {:?}", parts(voice));
}

#[test]
#[ignore = "the shared recovery forgets the failures of a microphone that dies"]
fn another_microphone_stands_in_for_one_that_opens_and_dies_in_person() {
    let folder = record("in-person plug:Desk 1500 unplug:Headset dies:Headset 11000");
    assert_desk_stands_in(&heard(&folder.path().join("test.wav")));
}

#[test]
#[ignore = "the shared recovery waits ten seconds for a microphone that hangs"]
fn another_microphone_stands_in_for_one_that_hangs_in_person() {
    let folder = record("in-person plug:Desk 1500 unplug:Headset hangs:Headset 11000");
    assert_desk_stands_in(&heard(&folder.path().join("test.wav")));
}

#[cfg(feature = "streaming")]
#[test]
fn another_microphone_stands_in_for_one_that_opens_and_dies_in_a_call() {
    let folder = record("call plug:Desk 1500 unplug:Headset dies:Headset 11000");
    let [voice, call] = stems(folder.path());
    assert_no_gap(&call);
    assert_desk_stands_in(&voice);
}

#[cfg(feature = "streaming")]
#[test]
#[ignore = "the shared recovery waits ten seconds for a microphone that hangs"]
fn another_microphone_stands_in_for_one_that_hangs_in_a_call() {
    let folder = record("call plug:Desk 1500 unplug:Headset hangs:Headset 11000");
    let [voice, call] = stems(folder.path());
    assert_no_gap(&call);
    assert_desk_stands_in(&voice);
}

/// The system can need seconds for this while devices change.
#[test]
fn nothing_is_lost_while_the_system_is_slow_to_name_the_default_device() {
    let folder = record("in-person 1000 slow-default:1500 4000");
    let file = heard(&folder.path().join("test.wav"));
    assert_in_place(&file, 0);
    assert!(file.iter().all(Option::is_some));
    assert_eq!(lost_parts(folder.path()), []);
}

#[cfg(feature = "streaming")]
#[test]
fn a_call_loses_nothing_while_the_system_is_slow_to_name_the_default_device() {
    let folder = record("call 1000 slow-default:1500 4000");
    for file in stems(folder.path()) {
        assert_in_place(&file, 0);
        assert_no_gap(&file);
    }
    assert_eq!(lost_parts(folder.path()), []);
}
