use super::*;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};

const STEP: Duration = Duration::from_millis(50);

/// What the fake Windows does when a device is opened.
#[derive(Clone, Copy, PartialEq)]
enum Device {
    Works,
    /// RPC_E_CHANGED_MODE.
    Refuses,
    Hangs,
    /// Opens, and then sends nothing.
    Silent,
}

#[derive(Default)]
struct Windows {
    devices: BTreeMap<&'static str, Device>,
    default: &'static str,
    /// Set to false when the device goes away.
    streams: Vec<(&'static str, Arc<AtomicBool>)>,
}

#[derive(Clone, Default)]
struct FakeSource(Arc<Mutex<Windows>>);

struct FakeMicrophone {
    name: &'static str,
    id: cpal::DeviceId,
    alive: Arc<AtomicBool>,
    packets: AtomicU64,
    silent: bool,
}

fn id(name: &str) -> cpal::DeviceId {
    cpal::DeviceId::new(crate::capture::cached_default_host().id(), name)
}

impl Microphone for FakeMicrophone {
    fn has_error(&self) -> bool {
        !self.alive.load(Ordering::Relaxed)
    }

    fn packets(&self) -> u64 {
        self.packets
            .fetch_add(u64::from(!self.silent), Ordering::Relaxed)
    }

    fn id(&self) -> Option<&cpal::DeviceId> {
        Some(&self.id)
    }

    fn name(&self) -> &str {
        self.name
    }
}

impl FakeSource {
    fn windows(&self) -> MutexGuard<'_, Windows> {
        self.0.lock().unwrap()
    }

    fn plug_in(&self, name: &'static str, device: Device) {
        let mut windows = self.windows();
        windows.devices.insert(name, device);
        windows.default = name;
    }

    fn unplug(&self, name: &'static str) {
        let mut windows = self.windows();
        windows.devices.remove(name);
        windows.default = windows.devices.keys().next().copied().unwrap_or_default();
        for (_, alive) in windows.streams.iter().filter(|stream| stream.0 == name) {
            alive.store(false, Ordering::Relaxed);
        }
    }
}

impl MicrophoneSource for FakeSource {
    type Microphone = FakeMicrophone;

    fn preferred(&self) -> Option<cpal::DeviceId> {
        let windows = self.windows();
        (!windows.default.is_empty()).then(|| id(windows.default))
    }

    fn side(&self) -> Side {
        Side::Microphone
    }

    fn open(&self, attempt: u32, _origin: Instant) -> Result<FakeMicrophone, CaptureError> {
        let mut windows = self.windows();
        let default = windows.default;
        let others: Vec<_> = windows
            .devices
            .keys()
            .filter(|name| **name != default)
            .collect();
        let other = stand_in(attempt, 2).map(|index| index % others.len().max(1));
        let name = other.and_then(|index| others.get(index).map(|name| **name));
        let name = name.unwrap_or(default);
        match windows.devices.get(name).copied() {
            None => Err(CaptureError::DeviceNotFound),
            Some(Device::Refuses) => Err(CaptureError::Io(std::io::Error::other(
                "Cannot change thread mode after it is set. (os error -2147417850)",
            ))),
            Some(Device::Hangs) => {
                drop(windows);
                loop {
                    std::thread::park();
                }
            }
            Some(device) => {
                let alive = Arc::new(AtomicBool::new(true));
                windows.streams.push((name, Arc::clone(&alive)));
                Ok(FakeMicrophone {
                    name,
                    id: id(name),
                    alive,
                    packets: AtomicU64::new(1),
                    silent: device == Device::Silent,
                })
            }
        }
    }
}

/// A recording on a fake clock.
struct Recording {
    windows: FakeSource,
    recovery: MicrophoneRecovery<FakeSource>,
    microphone: Option<FakeMicrophone>,
    now: Instant,
}

impl Recording {
    fn with(name: &'static str) -> Self {
        let windows = FakeSource::default();
        windows.plug_in(name, Device::Works);
        let now = Instant::now();
        let mut recording = Self {
            recovery: MicrophoneRecovery::new(windows.clone(), now),
            windows,
            microphone: None,
            now,
        };
        recording.run(1_000);
        assert_eq!(recording.name(), Some(name));
        recording
    }

    fn name(&self) -> Option<&'static str> {
        self.microphone.as_ref().map(|microphone| microphone.name)
    }

    fn step(&mut self) {
        let started = Instant::now();
        self.recovery.poll(&mut self.microphone, self.now, self.now);
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "poll must not wait"
        );
        self.now += STEP;
        // Give an attempt the real time that it needs to end.
        for _ in 0..50 {
            match &self.recovery.opening.worker {
                Some((worker, _)) if !worker.is_finished() => {
                    std::thread::sleep(Duration::from_micros(200));
                }
                _ => break,
            }
        }
    }

    fn run(&mut self, millis: u64) {
        for _ in 0..millis / STEP.as_millis() as u64 {
            self.step();
        }
    }

    /// The time until `name` is recorded, in milliseconds.
    fn time_until(&mut self, name: &str) -> u128 {
        let start = self.now;
        while self.name() != Some(name) {
            self.step();
            let waited = self.now - start;
            assert!(waited < Duration::from_secs(30), "{name} never came");
        }
        (self.now - start).as_millis()
    }
}

#[test]
fn a_headset_that_goes_off_and_on_again_and_again_always_comes_back() {
    let mut recording = Recording::with("Headset");
    // The last ones are shorter than one attempt and one check.
    for off_ms in [24_000, 9_000, 3_000, 700, 60_000, 250, 100, 50] {
        recording.windows.unplug("Headset");
        recording.run(off_ms);
        assert_eq!(recording.name(), None);
        recording.windows.plug_in("Headset", Device::Works);
        let waited = recording.time_until("Headset");
        assert!(waited <= 3_000, "{waited} ms after {off_ms} ms");
    }
}

#[test]
fn the_other_microphone_takes_over_and_the_headset_takes_it_back() {
    let mut recording = Recording::with("Headset");
    recording
        .windows
        .windows()
        .devices
        .insert("Desk", Device::Works);
    for on_ms in [10_000, 400, 0, 5_000] {
        recording.windows.unplug("Headset");
        assert!(recording.time_until("Desk") <= 3_000);
        recording.run(on_ms);
        recording.windows.plug_in("Headset", Device::Works);
        assert!(recording.time_until("Headset") <= 3_000);
        recording.run(on_ms);
    }
}

#[test]
fn a_device_that_refuses_for_a_while_is_opened_when_it_stops() {
    let mut recording = Recording::with("Headset");
    for refuses_ms in [1_000, 33_000, 600_000] {
        recording.windows.unplug("Headset");
        recording.run(500);
        recording.windows.plug_in("Headset", Device::Refuses);
        recording.run(refuses_ms);
        assert_eq!(recording.name(), None);
        recording.windows.plug_in("Headset", Device::Works);
        assert!(recording.time_until("Headset") <= 3_000);
    }
}

#[test]
fn another_microphone_stands_in_for_one_that_always_refuses() {
    let mut recording = Recording::with("Headset");
    recording
        .windows
        .windows()
        .devices
        .insert("Desk", Device::Works);
    recording.windows.unplug("Headset");
    recording.windows.plug_in("Headset", Device::Refuses);
    assert!(recording.time_until("Desk") <= 3_000);
    recording.run(60_000);
    assert_eq!(recording.name(), Some("Desk"), "it is kept while it works");
    recording.windows.plug_in("Headset", Device::Works);
    assert!(recording.time_until("Headset") <= 3_000);
}

#[test]
fn an_attempt_that_hangs_does_not_stop_the_next_one() {
    let mut recording = Recording::with("Headset");
    recording.windows.unplug("Headset");
    recording.windows.plug_in("Headset", Device::Hangs);
    recording.run(1_000);
    recording.windows.plug_in("Headset", Device::Works);
    assert!(recording.time_until("Headset") <= 6_000);
}

#[test]
fn a_microphone_that_sends_nothing_is_replaced() {
    let mut recording = Recording::with("Headset");
    recording
        .windows
        .windows()
        .devices
        .insert("Desk", Device::Works);
    recording.windows.unplug("Headset");
    recording.windows.plug_in("Headset", Device::Silent);
    recording.time_until("Headset");
    recording.windows.plug_in("Desk", Device::Works);
    assert!(recording.time_until("Desk") <= 3_000);

    // It also works when Windows reports no error for a device that is gone.
    recording.microphone.as_mut().unwrap().silent = true;
    recording.run(2_500);
    assert!(recording.name() == Some("Desk") && !recording.microphone.as_ref().unwrap().silent);
}

#[test]
fn sleep_is_not_the_end_of_a_microphone() {
    let mut recording = Recording::with("Headset");
    recording.microphone.as_mut().unwrap().silent = true;
    recording.now += Duration::from_secs(3_600);
    recording.step();
    let microphone = recording.microphone.as_mut().unwrap();
    microphone.silent = false;
    recording.run(5_000);
    assert_eq!(recording.windows.windows().streams.len(), 1);
}
