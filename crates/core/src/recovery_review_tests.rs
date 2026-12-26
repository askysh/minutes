//! Review of the recovery of Mac calls and in-person recordings.
//!
//! The tests here run whole recordings with fake devices of any sample rate, and they
//! also compile and pass on v0.34.2, but for a microphone that starts late: `expected` is
//! what that version writes. Tests with a name that begins with `defect` show a defect of
//! 25973a4a that is fixed now.

use super::*;
use crate::resample::BandLimitedResampler;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{ErrorKind, SampleFormat, StreamInstant, SupportedBufferSize};
use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::Duration;

const MIC: &str = "Review Mic";
const CALL: &str = "BlackHole 2ch";

#[derive(Clone, Copy)]
struct Spec {
    rate: u32,
    channels: u16,
    start_ms: u64,
    /// Once per period (ms), packets of so many ms arrive late and all at once.
    stall: (u64, u64),
    jitter_ms: u64,
    works: bool,
    /// It opens and sends nothing.
    silent: bool,
    dies_after_ms: u64,
    /// Closing its stream never ends.
    close_hangs: bool,
}

impl Spec {
    fn new(rate: u32, channels: u16) -> Self {
        Self {
            rate,
            channels,
            start_ms: 0,
            stall: (0, 0),
            jitter_ms: 0,
            works: true,
            silent: false,
            dies_after_ms: u64::MAX,
            close_hangs: false,
        }
    }

    fn late_ms(&self, packet: u64) -> u64 {
        let at = packet * 10;
        let (period, stall) = self.stall;
        let into = if period > 0 && at >= period {
            at % period
        } else {
            u64::MAX
        };
        let stalled = stall.saturating_sub(into);
        let jitter = packet * 7_919 % 101 * self.jitter_ms / 100;
        stalled.max(jitter)
    }
}

/// Sample `index` of a device: loud noise that never repeats.
fn sample(name: &str, index: u64) -> f32 {
    let mut x = index.wrapping_add(name.len() as u64 * 1_000_003);
    x = x.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 29;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 32;
    ((x % 40_001) as f32 - 20_000.0) / 40_000.0
}

#[derive(Default)]
struct Hardware {
    devices: BTreeMap<&'static str, Spec>,
    default: Option<&'static str>,
    opened: usize,
    closing: usize,
    gone: Vec<(&'static str, Arc<AtomicBool>)>,
}

#[derive(Clone, Default)]
struct Host(Arc<Mutex<Hardware>>);

#[derive(Clone)]
struct Device {
    name: &'static str,
    host: Host,
}

impl PartialEq for Device {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name
    }
}
impl Eq for Device {}
impl std::hash::Hash for Device {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.name.hash(state);
    }
}
impl std::fmt::Debug for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name)
    }
}
impl std::fmt::Display for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name)
    }
}

impl HostTrait for Host {
    type Devices = std::vec::IntoIter<Device>;
    type Device = Device;
    fn is_available() -> bool {
        true
    }
    fn devices(&self) -> Result<Self::Devices, cpal::Error> {
        let names: Vec<_> = self.0.lock().unwrap().devices.keys().copied().collect();
        let device = |name| Device {
            name,
            host: self.clone(),
        };
        Ok(names
            .into_iter()
            .map(device)
            .collect::<Vec<_>>()
            .into_iter())
    }
    fn default_input_device(&self) -> Option<Device> {
        let name = self.0.lock().unwrap().default?;
        Some(Device {
            name,
            host: self.clone(),
        })
    }
    fn default_output_device(&self) -> Option<Device> {
        None
    }
}

struct Stream {
    closed: Arc<AtomicBool>,
    hangs: Option<Host>,
}

impl StreamTrait for Stream {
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
        Ok(160)
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        self.closed.store(true, Ordering::Relaxed);
        if let Some(host) = &self.hangs {
            host.0.lock().unwrap().closing += 1;
            std::thread::sleep(Duration::from_secs(600));
        }
    }
}

type Configs = std::vec::IntoIter<cpal::SupportedStreamConfigRange>;

impl DeviceTrait for Device {
    type SupportedInputConfigs = Configs;
    type SupportedOutputConfigs = Configs;
    type Stream = Stream;

    fn description(&self) -> Result<cpal::DeviceDescription, cpal::Error> {
        let description = cpal::DeviceDescriptionBuilder::new(self.name);
        Ok(description.direction(cpal::DeviceDirection::Input).build())
    }
    fn id(&self) -> Result<cpal::DeviceId, cpal::Error> {
        Ok(cpal::DeviceId::new(cpal::HostId::Custom, self.name))
    }
    fn supported_input_configs(&self) -> Result<Configs, cpal::Error> {
        let c = self.default_input_config()?;
        let (rate, size) = (c.sample_rate(), *c.buffer_size());
        let range = cpal::SupportedStreamConfigRange::new(
            c.channels(),
            rate,
            rate,
            size,
            SampleFormat::F32,
        );
        Ok(vec![range].into_iter())
    }
    fn supported_output_configs(&self) -> Result<Configs, cpal::Error> {
        Ok(Vec::new().into_iter())
    }
    fn default_input_config(&self) -> Result<cpal::SupportedStreamConfig, cpal::Error> {
        let hardware = self.host.0.lock().unwrap();
        let spec = hardware.devices.get(self.name);
        let spec = spec.ok_or(cpal::Error::new(ErrorKind::DeviceNotAvailable))?;
        Ok(cpal::SupportedStreamConfig::new(
            spec.channels,
            spec.rate,
            SupportedBufferSize::Unknown,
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
    ) -> Result<Stream, cpal::Error>
    where
        D: FnMut(&cpal::Data, &cpal::InputCallbackInfo) + Send + 'static,
        E: FnMut(cpal::Error) + Send + 'static,
    {
        let gone = Arc::new(AtomicBool::new(false));
        let spec = {
            let mut hardware = self.host.0.lock().unwrap();
            let spec = hardware.devices.get(self.name).copied();
            let spec = spec.filter(|spec| spec.works);
            let spec = spec.ok_or(cpal::Error::new(ErrorKind::DeviceNotAvailable))?;
            hardware.opened += 1;
            hardware.gone.push((self.name, Arc::clone(&gone)));
            spec
        };
        let closed = Arc::new(AtomicBool::new(false));
        let stopped = Arc::clone(&closed);
        let name = self.name;
        std::thread::spawn(move || {
            let begin = Instant::now() + Duration::from_millis(spec.start_ms);
            let frames = u64::from(spec.rate) / 100;
            for packet in 0.. {
                let due = begin + Duration::from_millis((packet + 1) * 10 + spec.late_ms(packet));
                std::thread::sleep(due.saturating_duration_since(Instant::now()));
                if stopped.load(Ordering::Relaxed) {
                    return;
                }
                if gone.load(Ordering::Relaxed) || packet * 10 >= spec.dies_after_ms {
                    on_error(cpal::Error::new(ErrorKind::DeviceNotAvailable));
                    return;
                }
                if spec.silent {
                    continue;
                }
                let mut data = Vec::new();
                for frame in packet * frames..(packet + 1) * frames {
                    for channel in 0..spec.channels {
                        let level = if channel == 0 { 1.0 } else { 0.5 };
                        data.push(sample(name, frame) * level);
                    }
                }
                let info = cpal::InputCallbackInfo::new(cpal::InputStreamTimestamp {
                    callback: StreamInstant::ZERO,
                    capture: StreamInstant::ZERO,
                });
                // SAFETY: the pointer and the length are those of `data`, which is F32.
                let packet = unsafe {
                    cpal::Data::from_parts(data.as_mut_ptr().cast(), data.len(), SampleFormat::F32)
                };
                on_data(&packet, &info);
            }
        });
        Ok(Stream {
            closed,
            hangs: spec.close_hangs.then(|| self.host.clone()),
        })
    }
    fn build_output_stream_raw<D, E>(
        &self,
        _: cpal::StreamConfig,
        _: SampleFormat,
        _: D,
        _: E,
        _: Option<Duration>,
    ) -> Result<Stream, cpal::Error>
    where
        D: FnMut(&mut cpal::Data, &cpal::OutputCallbackInfo) + Send + 'static,
        E: FnMut(cpal::Error) + Send + 'static,
    {
        Err(cpal::Error::new(ErrorKind::UnsupportedConfig))
    }
}

/// What v0.34.2 writes for a device that loses nothing: all of its samples, in order.
fn expected(name: &str, spec: Spec, length: usize) -> Vec<i16> {
    let mut resampler = BandLimitedResampler::new(spec.rate);
    let channels = spec.channels as usize;
    let mix = move |frame| {
        let left = sample(name, frame);
        let sum: f32 = (0..channels)
            .map(|channel| left * if channel == 0 { 1.0 } else { 0.5 })
            .sum();
        sum / channels as f32
    };
    let frames = length as u64 * u64::from(spec.rate) / 16_000 + 200;
    let mut out = Vec::new();
    let mut batch = [0.0; 1024];
    resampler.process((0..frames).map(mix), &mut batch, &mut |samples| {
        out.extend(
            samples
                .iter()
                .map(|s| (s * 32767.0).clamp(-32768.0, 32767.0) as i16),
        );
    });
    out.truncate(length);
    out
}

pub(super) fn wav(path: &Path) -> Vec<i16> {
    let samples = hound::WavReader::open(path).unwrap().into_samples::<i16>();
    samples.map(Result::unwrap).collect()
}

/// The first samples must be exactly those of the device. The last 400 ms can be on
/// their way when the recording stops. Before a microphone that starts late there is
/// silence of the right length, and that is the only difference from v0.34.2.
fn assert_exact(path: &Path, name: &str, spec: Spec, least_ms: u64) {
    let file = wav(path);
    let silent = file.iter().take_while(|sample| **sample == 0).count();
    let late_ms = if spec.start_ms > 400 {
        spec.start_ms
    } else {
        0
    };
    // The mixer of a call has slots of 100 ms, and the device needs a moment to open.
    let wrong = (silent as u64 / 16).abs_diff(late_ms);
    assert!(wrong <= if late_ms > 0 { 100 } else { 0 }, "{silent} zeros");
    let file = &file[if late_ms > 0 { silent } else { 0 }..];
    let sure = file
        .len()
        .saturating_sub((400 + spec.stall.1) as usize * 16);
    assert!(sure as u64 >= least_ms * 16, "only {} ms", file.len() / 16);
    let expected = expected(name, spec, sure);
    if let Some(at) = (0..sure).find(|&at| file[at] != expected[at]) {
        let next = &file[at..(at + 32_000).min(file.len())];
        let zeros = next.iter().take_while(|sample| **sample == 0).count();
        panic!(
            "{name}: differs from {} ms on, {} ms of zeros",
            at / 16,
            zeros / 16
        );
    }
}

/// What `one_recording` printed about itself.
#[allow(dead_code)]
pub(super) struct Report {
    pub(super) folder: tempfile::TempDir,
    pub(super) recorded_ms: u64,
    pub(super) stop_ms: u64,
    pub(super) closing: u64,
    pub(super) ended_by_itself: bool,
}

#[allow(dead_code)]
pub(super) fn run_reporting(scenario: &str) -> Report {
    let (folder, text) = run(scenario);
    let word = |key: &str| {
        let mut words = text.split_whitespace().skip_while(|word| *word != key);
        words.nth(1).expect(key).to_string()
    };
    let number = |key: &str| word(key).parse().unwrap();
    Report {
        recorded_ms: number("RECORDED"),
        stop_ms: number("STOP"),
        closing: number("CLOSING"),
        ended_by_itself: word("ENDED_BY_ITSELF") == "true",
        folder,
    }
}

fn run(scenario: &str) -> (tempfile::TempDir, String) {
    let folder = tempfile::tempdir().unwrap();
    let output = crate::engine_process::command(std::env::current_exe().unwrap())
        .args(["--exact", "--ignored", "--nocapture"])
        .arg("capture::recovery_review_tests::one_recording")
        .env("REVIEW_SCENARIO", scenario)
        .env("HOME", folder.path())
        .env("USERPROFILE", folder.path())
        .env("MINUTES_DATA_DIR", folder.path())
        .env("XDG_CONFIG_HOME", folder.path())
        // Without this, `ps` runs many times per second in each recording.
        .env(if cfg!(unix) { "PATH" } else { "NO_PATH" }, folder.path())
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&output.stderr);
    let told = String::from_utf8_lossy(&output.stdout).into_owned();
    println!("{told}\n{text}");
    assert!(output.status.success(), "{scenario}: {told}\n{text}");
    (folder, told)
}

/// `kind mic-rate mic-channels call-rate call-channels start stall jitter`
fn specs(scenario: &str) -> (Spec, Spec) {
    let n: Vec<u64> = scenario
        .split(' ')
        .skip(1)
        .map(|n| n.parse().unwrap())
        .collect();
    let mut mic = Spec::new(n[0] as u32, n[1] as u16);
    let mut call = Spec::new(n[2] as u32, n[3] as u16);
    mic.start_ms = n[4];
    mic.stall = (2_000, n[5]);
    call.stall = (2_700, n[5]);
    mic.jitter_ms = n[6];
    call.jitter_ms = n[6];
    (mic, call)
}

#[test]
#[ignore = "the other tests here run it in a process of its own"]
fn one_recording() {
    let Ok(scenario) = std::env::var("REVIEW_SCENARIO") else {
        return;
    };
    let host = Host::default();
    let custom = cpal::platform::CustomHost::from_host(host.clone());
    let cached: &'static cpal::Host = Box::leak(Box::new(custom.into()));
    assert!(HOST_CACHE.set(cached).is_ok());
    let mut config = Config::default();
    config.live_transcript.recording_sidecar = false;
    config.recording.auto_call_intent = false;
    let is_call = scenario.starts_with("call");
    if is_call {
        config.recording.sources = Some(crate::config::SourcesConfig {
            voice: Some("default".into()),
            call: Some(CALL.into()),
        });
    }
    let path = PathBuf::from(std::env::var("MINUTES_DATA_DIR").unwrap()).join("test.wav");
    let stop = Arc::new(AtomicBool::new(false));
    let story = scenario.split_once('/').map(|(_, story)| story.to_string());
    {
        let mut hardware = host.0.lock().unwrap();
        hardware.default = Some(MIC);
        let (mic, call) = if story.is_some() {
            (Spec::new(16_000, 1), Spec::new(16_000, 1))
        } else {
            specs(&scenario)
        };
        hardware.devices.insert(MIC, mic);
        if is_call {
            hardware.devices.insert(CALL, call);
        }
    }
    if story.as_deref().is_some_and(|story| story.contains("cap")) {
        config.recording.max_duration_secs = 3;
    }
    if story
        .as_deref()
        .is_some_and(|story| story.starts_with("silent-start"))
    {
        let mut silent = Spec::new(16_000, 1);
        silent.silent = true;
        host.0.lock().unwrap().devices.insert(MIC, silent);
    }
    let recorder = {
        let (path, stop) = (path.clone(), Arc::clone(&stop));
        std::thread::spawn(move || record_to_wav(&path, stop, &config))
    };
    // The first question to the audio system can take seconds in a new process.
    while host.0.lock().unwrap().opened < 1 + usize::from(is_call) {
        assert!(!recorder.is_finished(), "the recording did not start");
        std::thread::sleep(Duration::from_millis(5));
    }
    let began = Instant::now();
    match story {
        None => std::thread::sleep(Duration::from_secs(10)),
        Some(story) => {
            for step in story.split('/') {
                let mut hardware = host.0.lock().unwrap();
                let better = |close_hangs| {
                    let mut spec = Spec::new(16_000, 1);
                    spec.close_hangs = close_hangs;
                    spec
                };
                match step {
                    "silent-start" | "cap" => {}
                    "works-again" => {
                        hardware.devices.insert(MIC, better(false));
                    }
                    "better-hangs-on-close" => {
                        hardware.devices.insert("Better", better(true));
                        hardware.default = Some("Better");
                    }
                    "flapping-hangs-on-close" => {
                        let mut spec = better(true);
                        spec.dies_after_ms = 300;
                        hardware.devices.insert(MIC, spec);
                        for (_, gone) in &hardware.gone {
                            gone.store(true, Ordering::Relaxed);
                        }
                    }
                    "unplug" | "blink" => {
                        if step == "unplug" {
                            hardware.devices.get_mut(MIC).unwrap().works = false;
                        }
                        for (name, gone) in &hardware.gone {
                            if *name == MIC {
                                gone.store(true, Ordering::Relaxed);
                            }
                        }
                    }
                    "mute" => {
                        #[cfg(feature = "streaming")]
                        crate::streaming::set_mic_muted_with_sentinel(true);
                    }
                    millis => {
                        drop(hardware);
                        std::thread::sleep(Duration::from_millis(millis.parse().unwrap()));
                    }
                }
            }
        }
    }
    println!("RECORDED {}", began.elapsed().as_millis());
    println!("ENDED_BY_ITSELF {}", recorder.is_finished());
    stop.store(true, Ordering::Release);
    let stopped = Instant::now();
    while !recorder.is_finished() && stopped.elapsed() < Duration::from_secs(9) {
        std::thread::sleep(Duration::from_millis(5));
    }
    println!("STOP {}", stopped.elapsed().as_millis());
    {
        let hardware = host.0.lock().unwrap();
        println!("OPENED {} CLOSING {}", hardware.opened, hardware.closing);
    }
    assert!(
        recorder.is_finished(),
        "the stop does not end after 9 seconds"
    );
    recorder.join().unwrap().unwrap();
}

fn check_normal(scenario: &str) {
    let (folder, _) = run(scenario);
    let (mic, call) = specs(scenario);
    let path = folder.path().join("test.wav");
    let least = 8_000 - mic.start_ms;
    if scenario.starts_with("call") {
        let stems = stem_paths_for(&path).unwrap();
        assert_exact(&stems.voice, MIC, mic, least);
        assert_exact(&stems.system, CALL, call, least);
        assert_eq!(wav(&path).len(), wav(&stems.voice).len());
    } else {
        assert_exact(&path, MIC, mic, least);
    }
}

macro_rules! normal {
    ($($name:ident: $scenario:expr;)*) => {$(
        #[test]
        fn $name() {
            check_normal($scenario);
        }
    )*};
}

normal! {
    normal_in_person_16k: "in-person 16000 1 16000 1 0 0 0";
    normal_in_person_24k: "in-person 24000 1 16000 1 0 0 60";
    normal_in_person_44k_stereo: "in-person 44100 2 16000 1 0 200 60";
    normal_in_person_48k_stereo_stalls_390: "in-person 48000 2 16000 1 0 380 0";
    normal_in_person_stalls_100: "in-person 44100 1 16000 1 0 100 30";
    normal_in_person_stalls_280: "in-person 16000 1 16000 1 0 280 30";
    normal_in_person_stalls_600: "in-person 48000 1 16000 1 0 600 30";
    normal_in_person_slow_start: "in-person 24000 1 16000 1 3000 0 0";
}

#[cfg(feature = "streaming")]
normal! {
    normal_call_16k_and_48k_stereo: "call 16000 1 48000 2 0 0 0";
    normal_call_44k_and_24k: "call 44100 1 24000 2 0 0 80";
    normal_call_48k_stereo_and_44k: "call 48000 2 44100 1 0 200 60";
    normal_call_stalls_100: "call 16000 1 44100 2 0 100 60";
    normal_call_stalls_600: "call 48000 1 44100 2 0 600 0";
    normal_call_stalls_600_and_jitter: "call 24000 1 48000 2 0 600 60";
    normal_call_stalls_280: "call 48000 1 48000 2 0 280 0";
    normal_call_mic_starts_after_1s: "call 24000 1 48000 2 1000 0 0";
    normal_call_mic_starts_after_3s: "call 24000 1 48000 2 3000 0 0";
}

/// Late packets that lose nothing. v0.34.2 keeps this exact.
#[cfg(feature = "streaming")]
#[test]
fn defect_normal_call_stalls_380() {
    check_normal("call 48000 1 48000 2 0 380 0");
}
