use crate::config::Config;
use crate::error::CaptureError;
use crate::macos_permissions::{microphone_status, screen_recording_status, MacPermissionStatus};
use crate::pid::CaptureMode;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;
use std::time::Instant;

use crate::background_open::BackgroundOpen;
#[cfg(feature = "streaming")]
use crate::microphone_clock::CHUNK_AGE;
use crate::microphone_recovery::{
    stand_in, Microphone, MicrophoneRecovery, MicrophoneSource, Side, Silence, BREAK,
    NO_FIRST_AUDIO, PATIENCE,
};
use crate::stream_pace::Pace;
#[cfg(feature = "streaming")]
use crate::streaming::{AudioChunk, AudioStream};
#[cfg(feature = "streaming")]
use crossbeam_channel::{Receiver, Sender};
#[cfg(feature = "streaming")]
use std::collections::BTreeMap;

/// Shared audio level (0–100 scale) for UI visualization.
/// Updated ~10x per second from the cpal callback.
static AUDIO_LEVEL: AtomicU32 = AtomicU32::new(0);

/// Count of audio chunks dropped by the live sidecar channel (buffer full).
static SIDECAR_DROPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Get the current audio input level (0–100).
pub fn audio_level() -> u32 {
    AUDIO_LEVEL.load(Ordering::Relaxed)
}

// ──────────────────────────────────────────────────────────────
// Recording Safety Guard — protects against forgotten recordings
// ──────────────────────────────────────────────────────────────

/// Why the guard wants to stop the recording.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    Silence,
    TimeCapReached,
    DiskSpaceLow,
    StemSizeLimit,
}

/// Largest file a RIFF/WAVE header can describe: chunk sizes are u32.
pub const WAV_STEM_BYTE_LIMIT: u64 = u32::MAX as u64;

/// Headroom kept below [`WAV_STEM_BYTE_LIMIT`] when stopping, so stop
/// latency and the helper's final flush cannot cross it. 64 MiB is about
/// 2.9 minutes of the fastest stem format we write (96 kHz mono f32).
const STEM_STOP_HEADROOM_BYTES: u64 = 64 * 1024 * 1024;

/// Stops native call capture before a stem outgrows its WAV header (#1219).
///
/// Native stems are mono f32 at the device rate, so a time cap cannot stand
/// in for a size cap: at 48 kHz the 4 GB limit arrives after ~6.2 h (below
/// the 8 h default `max_duration_secs`), at 96 kHz after ~3.1 h. Past it the
/// capture needs a manual `minutes recover-stem`. Warns at 90%, stops at the
/// limit minus headroom, and lets normal finalization process the capture.
#[derive(Debug, Default)]
pub struct StemSizeGuard {
    warned: bool,
}

impl StemSizeGuard {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn check(&mut self, largest_stem_bytes: u64) -> SafetyAction {
        let stop_at = WAV_STEM_BYTE_LIMIT - STEM_STOP_HEADROOM_BYTES;
        if largest_stem_bytes >= stop_at {
            return SafetyAction::Stop(
                StopReason::StemSizeLimit,
                "Call audio reached the 4 GB WAV file limit. Auto-stopped and processing.".into(),
            );
        }
        if !self.warned && largest_stem_bytes >= stop_at / 10 * 9 {
            self.warned = true;
            return SafetyAction::Warning(
                "Call audio is nearing the 4 GB WAV file limit; the recording will auto-stop soon."
                    .into(),
            );
        }
        SafetyAction::None
    }
}

/// Action the caller should take after a safety check.
#[derive(Debug)]
pub enum SafetyAction {
    /// No action needed.
    None,
    /// Show a non-urgent notification (silence nudge).
    Nudge(String),
    /// Show an urgent warning (auto-stop approaching).
    Warning(String),
    /// Stop the recording immediately.
    Stop(StopReason, String),
}

/// Reusable guard that monitors recording health and signals when to nudge,
/// warn, or auto-stop. Used by `record_to_wav`, native call capture, and
/// live transcript (time cap + disk only).
pub struct RecordingSafetyGuard {
    silence_reminder_secs: u64,
    silence_auto_stop_secs: u64,
    silence_threshold: u32,
    max_duration_secs: u64,
    min_disk_space_mb: u64,
    output_path: std::path::PathBuf,

    recording_start: Instant,
    silence_start: Option<Instant>,
    nudge_count: u32,
    grace_start: Option<Instant>,
    last_silence_check: Instant,
    /// When a device was last seen that is new and must still show that it works.
    on_trial: Option<Instant>,
    last_disk_check: Instant,
    last_available_mb: Option<u64>,
    time_cap_warned: bool,
    intent: Option<RecordingIntent>,
    extended: bool,
}

/// Nudge schedule: 5 min, 15 min, 30 min, then every 30 min.
fn nudge_threshold_secs(base: u64, count: u32) -> u64 {
    match count {
        0 => base,
        1 => base * 3,
        _ => base * 6,
    }
}

/// Grace period before auto-stop: if audio resumes, defer.
const GRACE_PERIOD_SECS: u64 = 60;

/// How much longer the auto-stop waits for a device that has just come back. It needs five
/// seconds to show that it works. The limit is for devices that fail again and again.
const TRIAL_SECS: u64 = 10;

impl RecordingSafetyGuard {
    pub fn new(config: &crate::config::RecordingConfig, output_path: &Path) -> Self {
        let now = Instant::now();
        Self {
            silence_reminder_secs: config.silence_reminder_secs,
            silence_auto_stop_secs: config.silence_auto_stop_secs,
            silence_threshold: config.silence_threshold,
            max_duration_secs: config.max_duration_secs,
            min_disk_space_mb: config.min_disk_space_mb,
            output_path: output_path.to_path_buf(),
            recording_start: now,
            silence_start: None,
            nudge_count: 0,
            grace_start: None,
            last_silence_check: now,
            on_trial: None,
            last_disk_check: now,
            last_available_mb: None,
            time_cap_warned: false,
            intent: None,
            extended: false,
        }
    }

    pub fn with_intent(mut self, intent: RecordingIntent) -> Self {
        self.intent = Some(intent);
        self
    }

    /// Listens to the recovery of a device. A new device that works begins the time of
    /// silence again, and the auto-stop waits for one that is still on trial.
    fn follow<S: MicrophoneSource>(
        &mut self,
        recovery: &mut MicrophoneRecovery<S>,
        device: &Option<S::Microphone>,
        now: Instant,
    ) {
        if recovery.has_come_back() {
            self.extend();
        }
        if device.is_some() && recovery.is_on_trial() {
            self.on_trial = Some(now);
        }
    }

    /// Reset the silence timer (called when user clicks "Keep Recording").
    pub fn extend(&mut self) {
        self.silence_start = None;
        self.nudge_count = 0;
        self.grace_start = None;
        self.extended = true;
    }

    /// Check all safety tiers. Call this every ~100ms from the capture loop.
    pub fn check(&mut self, current_audio_level: u32, call_app_active: bool) -> SafetyAction {
        self.check_at(current_audio_level, call_app_active, Instant::now())
    }

    fn check_at(
        &mut self,
        current_audio_level: u32,
        call_app_active: bool,
        now: Instant,
    ) -> SafetyAction {
        // Tier 4: Disk space guard (checked first, most urgent)
        // Tier 3: Hard time cap
        let action = self.check_time_and_disk_at(now);
        if !matches!(action, SafetyAction::None) {
            return action;
        }

        // Tier 1+2: Silence detection (nudge + auto-stop)
        self.check_silence_at(current_audio_level, call_app_active, now)
    }

    /// Whether `check` can soon ask if a call app is active. Only a silent recording of
    /// a call does that, when it is near a nudge or the auto-stop.
    fn needs_call_app(&self, now: Instant) -> bool {
        /// The answer must be there in time.
        const EARLY_SECS: u64 = 20;
        let Some(silent) = self.silence_start else {
            return false;
        };
        if self.intent != Some(RecordingIntent::Call) {
            return false;
        }
        let reminder = self.silence_reminder_secs;
        let next = [
            (reminder > 0).then(|| nudge_threshold_secs(reminder, self.nudge_count)),
            // `check_silence_at` waits two times as long without a call app.
            (self.silence_auto_stop_secs > 0).then_some(self.silence_auto_stop_secs * 2),
        ];
        let silent_secs = now.saturating_duration_since(silent).as_secs();
        let mut next = next.into_iter().flatten();
        next.any(|at| silent_secs + EARLY_SECS >= at)
    }

    /// Check only time cap and disk space (native call capture and live transcript).
    pub fn check_time_and_disk(&mut self) -> SafetyAction {
        self.check_time_and_disk_at(Instant::now())
    }

    fn check_time_and_disk_at(&mut self, now: Instant) -> SafetyAction {
        if let Some(action) = self.check_disk_space_at(now) {
            return action;
        }
        if let Some(action) = self.check_time_cap_elapsed(
            now.saturating_duration_since(self.recording_start)
                .as_secs(),
        ) {
            return action;
        }
        SafetyAction::None
    }

    fn check_disk_space_at(&mut self, now: Instant) -> Option<SafetyAction> {
        if self.min_disk_space_mb == 0 {
            return None;
        }

        let check_interval = match self.last_available_mb {
            Some(mb) if mb < 500 => std::time::Duration::from_secs(2),
            Some(mb) if mb < 1000 => std::time::Duration::from_secs(10),
            _ => std::time::Duration::from_secs(60),
        };

        if now.saturating_duration_since(self.last_disk_check) < check_interval {
            return None;
        }
        self.last_disk_check = now;

        match available_disk_space_mb(&self.output_path) {
            Some(available_mb) => {
                self.last_available_mb = Some(available_mb);
                if available_mb < self.min_disk_space_mb {
                    Some(SafetyAction::Stop(
                        StopReason::DiskSpaceLow,
                        format!(
                            "Disk space critically low ({}MB remaining). Recording auto-stopped to prevent data loss.",
                            available_mb
                        ),
                    ))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn check_time_cap_elapsed(&mut self, elapsed: u64) -> Option<SafetyAction> {
        if self.max_duration_secs == 0 {
            return None;
        }

        if elapsed >= self.max_duration_secs {
            let hours = self.max_duration_secs / 3600;
            return Some(SafetyAction::Stop(
                StopReason::TimeCapReached,
                format!(
                    "Recording reached the {}-hour time limit. Auto-stopped and processing.",
                    hours
                ),
            ));
        }

        // Warn at 90% of cap
        let warn_at = self.max_duration_secs - self.max_duration_secs.div_ceil(10);
        if elapsed >= warn_at && !self.time_cap_warned {
            self.time_cap_warned = true;
            let remaining_min = (self.max_duration_secs - elapsed) / 60;
            return Some(SafetyAction::Warning(format!(
                "Recording will auto-stop in {} minutes (time limit).",
                remaining_min.max(1)
            )));
        }

        None
    }

    /// The clock of Windows goes on while the computer sleeps, and that is no silence. A
    /// check comes many times per second, so a long time without one means sleep.
    ///
    /// The first seconds still count. So a recording that is only slow also stops.
    fn leave_out_the_sleep(&mut self, now: Instant) {
        const ASLEEP: std::time::Duration = std::time::Duration::from_secs(10);
        let unseen = now.saturating_duration_since(self.last_silence_check);
        self.last_silence_check = now;
        let slept = unseen.saturating_sub(ASLEEP);
        for start in [&mut self.silence_start, &mut self.grace_start] {
            *start = start.map(|start| start + slept);
        }
    }

    fn check_silence_at(
        &mut self,
        current_audio_level: u32,
        call_app_active: bool,
        now: Instant,
    ) -> SafetyAction {
        if self.silence_reminder_secs == 0 && self.silence_auto_stop_secs == 0 {
            return SafetyAction::None;
        }
        self.leave_out_the_sleep(now);

        if current_audio_level > self.silence_threshold {
            // Audio resumed
            if self.silence_start.is_some() {
                self.silence_start = None;
                self.nudge_count = 0;
                self.grace_start = None;
                self.extended = false;
            }
            return SafetyAction::None;
        }

        // Audio is silent
        let start = *self.silence_start.get_or_insert(now);
        let silent_secs = now.saturating_duration_since(start).as_secs();

        // Suppress silence actions for active calls (user is likely muted/listening)
        let is_active_call = self.intent == Some(RecordingIntent::Call) && call_app_active;

        // Tier 2: Auto-stop on prolonged silence
        if self.silence_auto_stop_secs > 0 && !is_active_call {
            let effective_limit = if self.intent == Some(RecordingIntent::Call) {
                // Call intent but no active call app: use 2x threshold
                self.silence_auto_stop_secs * 2
            } else {
                self.silence_auto_stop_secs
            };

            if silent_secs >= effective_limit {
                // Grace period: check if audio just resumed
                if let Some(grace) = self.grace_start {
                    let waited = now.saturating_duration_since(grace).as_secs();
                    let on_trial = self.on_trial.is_some_and(|seen| {
                        now.saturating_duration_since(seen) <= std::time::Duration::from_secs(2)
                    });
                    let limit = if on_trial { TRIAL_SECS } else { 0 };
                    if waited >= GRACE_PERIOD_SECS + limit {
                        // Grace period expired, still silent: stop
                        let minutes = silent_secs / 60;
                        return SafetyAction::Stop(
                            StopReason::Silence,
                            format!(
                                "No audio for {} minutes. Recording auto-stopped and processing.",
                                minutes
                            ),
                        );
                    }
                    // Still in grace period, wait
                    return SafetyAction::None;
                }
                // Enter grace period
                self.grace_start = Some(now);
                let minutes = silent_secs / 60;
                return SafetyAction::Warning(format!(
                    "No audio for {} minutes. Auto-stopping in 1 minute unless audio resumes.",
                    minutes
                ));
            }
        }

        // Tier 1: Silence nudges (escalating)
        if self.silence_reminder_secs > 0 && !is_active_call {
            let next_nudge_at = nudge_threshold_secs(self.silence_reminder_secs, self.nudge_count);
            if silent_secs >= next_nudge_at {
                self.nudge_count += 1;
                let minutes = silent_secs / 60;
                let msg = if minutes >= 2 {
                    format!(
                        "No audio detected for {} minutes. Still recording.",
                        minutes
                    )
                } else {
                    format!(
                        "No audio detected for {} seconds. Still recording.",
                        silent_secs
                    )
                };
                return SafetyAction::Nudge(msg);
            }
        }

        SafetyAction::None
    }

    /// Whether silence was detected long enough to trigger a device reconnect check.
    pub fn silence_duration_secs(&self) -> Option<u64> {
        self.silence_start.map(|start| start.elapsed().as_secs())
    }
}

/// Knows whether a call app is active, for the guard of a recording. To find out starts a
/// process, so this asks only when the answer matters, and the recording does not wait.
struct CallAppWatch {
    asking: BackgroundOpen<bool>,
    active: Option<bool>,
}

impl CallAppWatch {
    const PAUSE: std::time::Duration = std::time::Duration::from_secs(15);

    fn new() -> Self {
        Self {
            asking: BackgroundOpen::new(),
            active: None,
        }
    }

    fn is_active(&mut self, guard: &RecordingSafetyGuard, config: &Config) -> bool {
        self.is_active_at(guard, Instant::now(), || {
            let detection = config.call_detection.clone();
            move || detect_call_app_from_processes(&running_process_names(), &detection).is_some()
        })
    }

    /// `question` gives the call that finds it out on another thread.
    fn is_active_at<F>(
        &mut self,
        guard: &RecordingSafetyGuard,
        now: Instant,
        question: impl FnOnce() -> F,
    ) -> bool
    where
        F: FnOnce() -> bool + Send + 'static,
    {
        let needed = guard.needs_call_app(now);
        let answer = self.asking.poll(now, needed.then_some(Self::PAUSE), |_| {
            let question = question();
            move || Ok(question())
        });
        if let Some(Ok(active)) = answer {
            self.active = Some(active);
        }
        if !needed {
            self.active = None;
        }
        // The guard does nothing while a call goes on, so that is right until the answer.
        self.active.unwrap_or(true)
    }
}

/// Get available disk space in MB for the filesystem containing the given path.
#[allow(clippy::unnecessary_cast)] // statvfs field types vary across platforms
pub fn available_disk_space_mb(path: &Path) -> Option<u64> {
    let check_path = if path.is_dir() {
        path.to_path_buf()
    } else {
        path.parent().unwrap_or(Path::new("/")).to_path_buf()
    };

    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let mut c_path = check_path.as_os_str().as_bytes().to_vec();
        c_path.push(0);
        unsafe {
            let mut stat: libc::statvfs = std::mem::zeroed();
            if libc::statvfs(c_path.as_ptr() as *const libc::c_char, &mut stat) == 0 {
                let available_bytes = (stat.f_bavail as u64) * (stat.f_frsize as u64);
                return Some(available_bytes / (1024 * 1024));
            }
        }
        None
    }

    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        let wide: Vec<u16> = check_path
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let mut free_bytes: u64 = 0;
        let ok = unsafe {
            windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW(
                wide.as_ptr(),
                &mut free_bytes as *mut u64,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        };
        if ok != 0 {
            return Some(free_bytes / (1024 * 1024));
        }
        None
    }

    #[cfg(not(any(unix, windows)))]
    {
        let _ = check_path;
        None
    }
}

/// Check for an extend sentinel (used by CLI `minutes extend`).
pub fn check_and_clear_extend_sentinel() -> bool {
    let sentinel = crate::config::Config::minutes_dir().join("extend.sentinel");
    if sentinel.exists() {
        std::fs::remove_file(&sentinel).ok();
        true
    } else {
        false
    }
}

/// Write the extend sentinel (used by CLI `minutes extend` command).
pub fn write_extend_sentinel() -> std::io::Result<()> {
    let sentinel = crate::config::Config::minutes_dir().join("extend.sentinel");
    std::fs::write(&sentinel, b"extend")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RecordingIntent {
    Memo,
    Room,
    Call,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CapturePreflightBlockKind {
    CallRoute,
    Permission,
}

#[derive(Debug, Clone)]
pub struct RecordingStartedContext {
    pub session_id: Option<String>,
    pub source: String,
    pub capabilities: Vec<String>,
}

impl RecordingIntent {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Memo => "memo",
            Self::Room => "room",
            Self::Call => "call",
        }
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CapturePreflight {
    pub intent: RecordingIntent,
    pub inferred_call_app: Option<String>,
    pub input_device: String,
    pub system_audio_ready: bool,
    pub allow_degraded: bool,
    #[serde(default)]
    pub microphone_permission: MacPermissionStatus,
    #[serde(default)]
    pub screen_recording_permission: MacPermissionStatus,
    pub blocking_reason: Option<String>,
    #[serde(default)]
    pub blocking_kind: Option<CapturePreflightBlockKind>,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PermissionPreflight {
    pub blocking_reason: Option<String>,
    pub blocking_kind: Option<CapturePreflightBlockKind>,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone)]
struct SingleCapturePlan {
    device_override: Option<String>,
    device_name: String,
}

#[cfg(feature = "streaming")]
#[derive(Debug, Clone)]
struct DualCapturePlan {
    voice_override: Option<String>,
    voice_device_name: String,
    call_override: String,
    call_device_name: String,
    call_capture_backend: crate::system_audio_backend::CaptureBackendKind,
}

#[derive(Debug, Clone)]
enum CapturePlan {
    Single(SingleCapturePlan),
    #[cfg(feature = "streaming")]
    Dual(DualCapturePlan),
}

impl CapturePlan {
    fn input_summary(&self) -> String {
        match self {
            Self::Single(plan) => plan.device_name.clone(),
            #[cfg(feature = "streaming")]
            Self::Dual(plan) => format!("{} + {}", plan.voice_device_name, plan.call_device_name),
        }
    }

    /// `is_system_audio_device_name` only recognizes name patterns (BlackHole,
    /// `.monitor`, etc). On PipeWire, a real speaker/headphone sink (including
    /// Bluetooth A2DP sinks) is also a valid system-audio route — it has no
    /// special name, but `categorize_device` already knows how to spot it via
    /// the Duplex (supports_input && supports_output) shape. Without this,
    /// `detect_loopback_device()` picks a PipeWire sink as the call route but
    /// this check then rejects it, blocking every PipeWire call recording
    /// that isn't routed through a virtual/monitor device.
    fn system_audio_ready(&self, host: &cpal::Host) -> bool {
        match self {
            Self::Single(plan) => is_system_audio_route(host, &plan.device_name),
            #[cfg(feature = "streaming")]
            Self::Dual(plan) => match plan.call_capture_backend {
                crate::system_audio_backend::CaptureBackendKind::Cpal => {
                    is_system_audio_route(host, &plan.call_device_name)
                }
                crate::system_audio_backend::CaptureBackendKind::CoreAudioTap
                | crate::system_audio_backend::CaptureBackendKind::PocketStation => true,
                crate::system_audio_backend::CaptureBackendKind::WasapiLoopback => {
                    windows_plays_to_an_output()
                }
            },
        }
    }
}

fn is_system_audio_route(host: &cpal::Host, name: &str) -> bool {
    use cpal::traits::DeviceTrait;

    if is_system_audio_device_name(name) {
        return true;
    }
    if !is_pipewire_host(host.id()) {
        return false;
    }
    let Some(device) = find_device_on_host(host, name) else {
        return false;
    };
    device.supports_output()
}

/// Whether WASAPI loopback has a device to record.
#[cfg(all(target_os = "windows", feature = "streaming"))]
fn windows_plays_to_an_output() -> bool {
    crate::wasapi_loopback::followed_output_name().is_some()
}

#[cfg(not(all(target_os = "windows", feature = "streaming")))]
fn windows_plays_to_an_output() -> bool {
    false
}

const MISSING_DUAL_SOURCE_LOOPBACK_MESSAGE: &str =
    "no loopback/system-audio device detected for dual-source capture";

pub fn stem_paths_for(audio_path: &Path) -> Option<crate::diarize::StemPaths> {
    let stem = audio_path.file_stem()?.to_str()?;
    let dir = audio_path.parent()?;
    Some(crate::diarize::StemPaths {
        voice: dir.join(format!("{}.voice.wav", stem)),
        system: dir.join(format!("{}.system.wav", stem)),
    })
}

pub fn meeting_audio_artifact_paths(markdown_path: &Path) -> Vec<PathBuf> {
    let mut paths = Vec::new();

    // Most library recordings preserve a mixed WAV beside the markdown, while
    // native call captures preserve the MOV anchor/container so future
    // reprocessing can rediscover sibling voice/system stems.
    for ext in ["wav", "mov"] {
        let audio_path = markdown_path.with_extension(ext);
        push_unique_path(&mut paths, audio_path.clone());

        if let Some(stems) = stem_paths_for(&audio_path) {
            push_unique_path(&mut paths, stems.voice);
            push_unique_path(&mut paths, stems.system);
        }
    }

    push_unique_path(
        &mut paths,
        crate::voice::meeting_embeddings_sidecar_path(markdown_path),
    );
    paths
}

fn push_unique_path(paths: &mut Vec<PathBuf>, path: PathBuf) {
    if !paths.iter().any(|existing| existing == &path) {
        paths.push(path);
    }
}

fn normalize_source_name(value: Option<&str>) -> Option<String> {
    match value.map(str::trim) {
        Some("") | None => None,
        Some(value) if value.eq_ignore_ascii_case("default") => None,
        Some(value) => Some(value.to_string()),
    }
}

fn select_device_with_override(
    host: &cpal::Host,
    device_override: Option<&str>,
) -> Result<(cpal::Device, String), CaptureError> {
    use cpal::traits::DeviceTrait;

    let device = select_input_device(host, device_override)?;
    let name = device
        .description()
        .map_or_else(|_| "unknown".to_string(), |d| d.name().to_string());
    Ok((device, name))
}

fn resolve_capture_plan(config: &Config) -> Result<CapturePlan, CaptureError> {
    let host = cached_default_host();
    resolve_capture_plan_with_host(host, config)
}

pub fn resolve_system_audio_probe_device(config: &Config) -> Result<Option<String>, String> {
    // A backend that this system does not have is an error with no call source as well.
    crate::system_audio_backend::capture_backend_for_source(config, "")?;
    crate::system_audio_backend::configured_capture_backend(config)?;
    let Some(call_override) = config
        .recording
        .sources
        .as_ref()
        .and_then(|sources| sources.call.as_deref())
        .map(str::trim)
        .filter(|value| !value.is_empty())
    else {
        return Ok(None);
    };
    let capture_backend =
        crate::system_audio_backend::capture_backend_for_source(config, call_override)?;

    if capture_backend == crate::system_audio_backend::CaptureBackendKind::CoreAudioTap {
        if crate::system_audio_backend::core_audio_tap_source_is_supported(call_override) {
            return Ok(Some(
                crate::system_audio_backend::CORE_AUDIO_TAP_CAPTURE_BACKEND.to_string(),
            ));
        }
        return Err(format!(
            "recording.capture_backend = '{}' captures the default system output; set [recording.sources] call = \"auto\" instead of '{}'",
            crate::system_audio_backend::CORE_AUDIO_TAP_CAPTURE_BACKEND,
            call_override
        ));
    }

    if capture_backend == crate::system_audio_backend::CaptureBackendKind::PocketStation {
        if call_override.eq_ignore_ascii_case("auto") {
            return Err(
                "recording.capture_backend = 'pocketstation' requires an application name, application ID, or pid:<process id> in [recording.sources] call"
                    .to_string(),
            );
        }
        return Ok(Some(call_override.to_string()));
    }

    if capture_backend == crate::system_audio_backend::CaptureBackendKind::WasapiLoopback {
        if crate::system_audio_backend::wasapi_loopback_source_is_supported(call_override) {
            return Ok(Some(
                crate::system_audio_backend::WASAPI_LOOPBACK_CAPTURE_BACKEND.to_string(),
            ));
        }
        return Err(crate::system_audio_backend::wasapi_loopback_source_error(
            call_override,
        ));
    }

    if call_override.eq_ignore_ascii_case("auto") {
        detect_loopback_device()
            .map(Some)
            .ok_or_else(|| MISSING_DUAL_SOURCE_LOOPBACK_MESSAGE.to_string())
    } else {
        Ok(Some(call_override.to_string()))
    }
}

fn resolve_capture_plan_with_host(
    host: &cpal::Host,
    config: &Config,
) -> Result<CapturePlan, CaptureError> {
    let voice_override = normalize_source_name(
        config
            .recording
            .sources
            .as_ref()
            .and_then(|sources| sources.voice.as_deref()),
    );
    let call_override = config
        .recording
        .sources
        .as_ref()
        .and_then(|sources| sources.call.as_deref())
        .map(str::trim)
        .filter(|value| !value.is_empty());

    #[cfg(not(feature = "streaming"))]
    if call_override.is_some() {
        return Err(CaptureError::Io(std::io::Error::other(
            "dual-source capture requires the streaming feature",
        )));
    }

    #[cfg(feature = "streaming")]
    if let Some(call_override) = call_override {
        let (_, voice_name) = select_device_with_override(host, voice_override.as_deref())?;
        let capture_backend =
            crate::system_audio_backend::capture_backend_for_source(config, call_override)
                .map_err(|error| CaptureError::Io(std::io::Error::other(error)))?;
        if capture_backend == crate::system_audio_backend::CaptureBackendKind::CoreAudioTap {
            if !crate::system_audio_backend::core_audio_tap_source_is_supported(call_override) {
                return Err(CaptureError::Io(std::io::Error::other(format!(
                    "recording.capture_backend = '{}' captures the default system output; set [recording.sources] call = \"auto\" instead of '{}'",
                    crate::system_audio_backend::CORE_AUDIO_TAP_CAPTURE_BACKEND,
                    call_override
                ))));
            }
            return Ok(CapturePlan::Dual(DualCapturePlan {
                voice_override,
                voice_device_name: voice_name,
                call_override: crate::system_audio_backend::CORE_AUDIO_TAP_CAPTURE_BACKEND.into(),
                call_device_name: crate::system_audio_backend::CORE_AUDIO_TAP_ROUTE_NAME.into(),
                call_capture_backend: capture_backend,
            }));
        }
        if capture_backend == crate::system_audio_backend::CaptureBackendKind::PocketStation {
            if call_override.eq_ignore_ascii_case("auto") {
                return Err(CaptureError::Io(std::io::Error::other(
                    "recording.capture_backend = 'pocketstation' requires an application name, application ID, or pid:<process id> in [recording.sources] call",
                )));
            }
            return Ok(CapturePlan::Dual(DualCapturePlan {
                voice_override,
                voice_device_name: voice_name,
                call_override: call_override.to_string(),
                call_device_name: format!("PocketStation application: {call_override}"),
                call_capture_backend: capture_backend,
            }));
        }
        if capture_backend == crate::system_audio_backend::CaptureBackendKind::WasapiLoopback {
            if !crate::system_audio_backend::wasapi_loopback_source_is_supported(call_override) {
                return Err(CaptureError::Io(std::io::Error::other(
                    crate::system_audio_backend::wasapi_loopback_source_error(call_override),
                )));
            }
            return Ok(CapturePlan::Dual(DualCapturePlan {
                voice_override,
                voice_device_name: voice_name,
                call_override: crate::system_audio_backend::WASAPI_LOOPBACK_CAPTURE_BACKEND.into(),
                call_device_name: crate::system_audio_backend::WASAPI_LOOPBACK_ROUTE_NAME.into(),
                call_capture_backend: capture_backend,
            }));
        }
        let resolved_call = if call_override.eq_ignore_ascii_case("auto") {
            detect_loopback_device().ok_or_else(|| {
                CaptureError::Io(std::io::Error::other(MISSING_DUAL_SOURCE_LOOPBACK_MESSAGE))
            })?
        } else {
            call_override.to_string()
        };
        let (_, call_name) = select_device_with_override(host, Some(&resolved_call))?;
        if voice_name == call_name {
            return Err(CaptureError::Io(std::io::Error::other(
                "voice and call sources resolved to the same device",
            )));
        }
        return Ok(CapturePlan::Dual(DualCapturePlan {
            voice_override,
            voice_device_name: voice_name,
            call_override: resolved_call,
            call_device_name: call_name,
            call_capture_backend: capture_backend,
        }));
    }

    let single_override = voice_override.or_else(|| config.recording.device.clone());
    let (_, device_name) = select_device_with_override(host, single_override.as_deref())?;
    Ok(CapturePlan::Single(SingleCapturePlan {
        device_override: single_override,
        device_name,
    }))
}

fn resolve_native_call_preflight_capture_plan_with_host(
    host: &cpal::Host,
    config: &Config,
) -> Result<CapturePlan, CaptureError> {
    let voice_override = normalize_source_name(
        config
            .recording
            .sources
            .as_ref()
            .and_then(|sources| sources.voice.as_deref()),
    );
    let single_override = voice_override.or_else(|| config.recording.device.clone());
    let (_, device_name) = select_device_with_override(host, single_override.as_deref())?;
    Ok(CapturePlan::Single(SingleCapturePlan {
        device_override: single_override,
        device_name,
    }))
}

fn configured_call_source_is_auto(config: &Config) -> bool {
    config
        .recording
        .sources
        .as_ref()
        .and_then(|sources| sources.call.as_deref())
        .map(str::trim)
        .is_some_and(|value| value.eq_ignore_ascii_case("auto"))
}

fn should_bypass_loopback_preflight_for_native_call_capture(
    intent: RecordingIntent,
    native_call_capture_available: bool,
    config: &Config,
    error: &CaptureError,
) -> bool {
    if intent != RecordingIntent::Call
        || !native_call_capture_available
        || !configured_call_source_is_auto(config)
    {
        return false;
    }

    matches!(error, CaptureError::Io(io_error) if io_error.to_string() == MISSING_DUAL_SOURCE_LOOPBACK_MESSAGE)
}

const MIC_PERMISSION_BLOCKING_MESSAGE: &str = "Minutes does not have microphone permission, so this recording would capture silence. Grant Microphone access in System Settings > Privacy & Security > Microphone, then start the recording again.";
const MIC_PERMISSION_DEGRADED_CALL_WARNING: &str = "Minutes does not have microphone permission, so this call recording will miss your side. The other side is still captured.";
const MIC_PERMISSION_UNCONFIRMED_WARNING: &str = "macOS has not yet confirmed microphone access for Minutes (this happens after an app update or re-sign). If the first few seconds capture silence, approve the macOS prompt or grant Microphone access in System Settings > Privacy & Security > Microphone.";
const SCREEN_PERMISSION_DENIED_WARNING: &str = "Heads up: Minutes does not have Screen Recording permission, so native call capture may not include system audio. Grant Screen Recording access in System Settings > Privacy & Security > Screen Recording, then start the recording again.";
const SCREEN_PERMISSION_UNCONFIRMED_WARNING: &str = "macOS has not yet confirmed Screen Recording access for Minutes. Native call capture may need Screen Recording permission; if system audio is missing, approve the macOS prompt or grant Screen Recording access in System Settings > Privacy & Security > Screen Recording.";

pub(crate) fn evaluate_microphone_only_permission_preflight(
    mic: MacPermissionStatus,
) -> PermissionPreflight {
    let mut warnings = Vec::new();
    let mut blocking_reason = None;
    let mut blocking_kind = None;

    match mic {
        MacPermissionStatus::Denied => {
            blocking_reason = Some(MIC_PERMISSION_BLOCKING_MESSAGE.into());
            blocking_kind = Some(CapturePreflightBlockKind::Permission);
        }
        MacPermissionStatus::NotDetermined | MacPermissionStatus::StaleOrRestartNeeded => {
            warnings.push(MIC_PERMISSION_UNCONFIRMED_WARNING.into());
        }
        MacPermissionStatus::Granted
        | MacPermissionStatus::NotNeeded
        | MacPermissionStatus::Unsupported
        | MacPermissionStatus::Unknown => {}
    }

    PermissionPreflight {
        blocking_reason,
        blocking_kind,
        warnings,
    }
}

pub fn preflight_microphone_only() -> PermissionPreflight {
    evaluate_microphone_only_permission_preflight(microphone_status())
}

pub(crate) fn evaluate_permission_preflight(
    intent: RecordingIntent,
    mic: MacPermissionStatus,
    screen: MacPermissionStatus,
    system_audio_ready: bool,
) -> PermissionPreflight {
    let mut warnings = Vec::new();
    let mut blocking_reason = None;
    let mut blocking_kind = None;
    let call_has_recoverable_remote_audio = intent == RecordingIntent::Call && system_audio_ready;

    match mic {
        MacPermissionStatus::Denied if call_has_recoverable_remote_audio => {
            warnings.push(MIC_PERMISSION_DEGRADED_CALL_WARNING.into());
        }
        MacPermissionStatus::Denied => {
            blocking_reason = Some(MIC_PERMISSION_BLOCKING_MESSAGE.into());
            blocking_kind = Some(CapturePreflightBlockKind::Permission);
        }
        MacPermissionStatus::NotDetermined | MacPermissionStatus::StaleOrRestartNeeded => {
            warnings.push(MIC_PERMISSION_UNCONFIRMED_WARNING.into());
        }
        MacPermissionStatus::Granted
        | MacPermissionStatus::NotNeeded
        | MacPermissionStatus::Unsupported
        | MacPermissionStatus::Unknown => {}
    }

    if intent == RecordingIntent::Call && system_audio_ready {
        match screen {
            MacPermissionStatus::Denied => {
                warnings.push(SCREEN_PERMISSION_DENIED_WARNING.into());
            }
            MacPermissionStatus::NotDetermined | MacPermissionStatus::StaleOrRestartNeeded => {
                warnings.push(SCREEN_PERMISSION_UNCONFIRMED_WARNING.into());
            }
            MacPermissionStatus::Granted
            | MacPermissionStatus::NotNeeded
            | MacPermissionStatus::Unsupported
            | MacPermissionStatus::Unknown => {}
        }
    }

    PermissionPreflight {
        blocking_reason,
        blocking_kind,
        warnings,
    }
}

pub fn should_bypass_preflight_block_for_native_call_capture(
    preflight: &CapturePreflight,
    native_call_capture_available: bool,
) -> bool {
    preflight.intent == RecordingIntent::Call
        && native_call_capture_available
        && preflight.blocking_kind == Some(CapturePreflightBlockKind::CallRoute)
}

// ──────────────────────────────────────────────────────────────
// Audio capture using cpal (cross-platform audio I/O).
//
// Two modes:
//   1. Default input device (built-in mic) — works out of the box
//      Good for: voice memos, in-person meetings
//   2. BlackHole virtual audio device — captures system audio
//      Good for: Zoom/Meet/Teams calls
//      Requires: brew install blackhole-2ch + Multi-Output Device setup
//
// The recording runs as a foreground process. On SIGTERM/SIGINT:
//   stop capture → flush WAV → run pipeline → clean up → exit
// ──────────────────────────────────────────────────────────────

/// Ten seconds of mono 16 kHz samples, allocated once before capture begins.
/// A stalled disk may consume this headroom but can never block the realtime
/// callback or grow memory without a bound. Exhaustion stops capture visibly.
const CAPTURE_WRITE_QUEUE_SAMPLES: usize = 160_000;

/// Less than this is the jitter of a stream, and not lost audio.
const LOST: f64 = 0.05;

/// The silences between two reads of the writer, with much to spare.
const CAPTURE_WRITE_QUEUE_SILENCES: usize = 256;

struct CaptureWriteQueue {
    samples: crossbeam_queue::ArrayQueue<f32>,
    /// Each silence: how many samples go before it, and its length.
    silences: crossbeam_queue::ArrayQueue<(u64, u64)>,
    /// The silences for audio that pauses have lost. The callback writes no log.
    lost: crossbeam_queue::ArrayQueue<Silence>,
    /// The samples from this number on wait, see `stream_pace`.
    wait_from: std::sync::atomic::AtomicU64,
    finished: AtomicBool,
    overrun: AtomicBool,
    started: Instant,
    count: std::sync::Mutex<CaptureCount>,
}

/// What went into the queue until now. The clock says where a stream goes on after a
/// pause.
#[derive(Default)]
struct CaptureCount {
    samples: u64,
    silence: u64,
    pace: Pace,
    /// The next audio is from a new stream, or it comes after a silence.
    joins: bool,
    checked: f64,
    slept: f64,
}

impl CaptureCount {
    /// Seconds since `started`, without the time that the computer slept.
    fn time(&mut self, started: Instant, now: Instant) -> f64 {
        const ASLEEP: f64 = 9.0;
        let time = now.saturating_duration_since(started).as_secs_f64() - self.slept;
        let passed = time - self.checked;
        if passed >= ASLEEP {
            self.slept += passed;
            return self.checked;
        }
        self.checked = self.checked.max(time);
        time
    }

    fn length(&self) -> f64 {
        (self.samples + self.silence) as f64 / 16_000.0
    }
}

impl CaptureWriteQueue {
    fn new(capacity: usize) -> Self {
        Self {
            samples: crossbeam_queue::ArrayQueue::new(capacity),
            silences: crossbeam_queue::ArrayQueue::new(CAPTURE_WRITE_QUEUE_SILENCES),
            lost: crossbeam_queue::ArrayQueue::new(CAPTURE_WRITE_QUEUE_SILENCES),
            wait_from: std::sync::atomic::AtomicU64::new(u64::MAX),
            finished: AtomicBool::new(false),
            overrun: AtomicBool::new(false),
            started: Instant::now(),
            count: std::sync::Mutex::default(),
        }
    }

    /// Records audio that arrived now. Silence takes the place of the time that is lost
    /// when a microphone `joins`, or when it had stopped for a while.
    fn push_packet(&self, samples: &[f32], joins: bool, now: Instant) {
        // The gates let one stream in at a time, so this lock is free. The callback of a
        // device must not wait in any case.
        let Ok(mut count) = self.count.try_lock() else {
            return;
        };
        let now = count.time(self.started, now);
        let paused = count.pace.paused(now, samples.len() as f64 / 16_000.0);
        count.joins |= joins;
        if paused || (count.joins && !count.pace.is_waiting()) {
            self.end_wait(&mut count, now);
            count.joins |= joins;
            count.pace.wait(now);
            self.wait_from.store(count.samples, Ordering::Release);
        }
        self.push_samples(samples);
        count.samples += samples.len() as u64;
        let length = count.length();
        count.pace.hear(now, length);
        if count.pace.is_settled(now) {
            self.end_wait(&mut count, now);
        }
    }

    /// Puts the silence in its place before the audio that waited for it.
    fn end_wait(&self, count: &mut CaptureCount, now: f64) {
        let Some((offset, after)) = count.pace.settle() else {
            return;
        };
        let lost = offset - count.pace.offset().unwrap_or(offset);
        let joins = std::mem::take(&mut count.joins);
        let lost = match joins {
            true => lost.max(0.0),
            false if lost >= LOST => lost,
            false => 0.0,
        };
        if lost > 0.0 {
            self.push_silence(count, self.wait_from.load(Ordering::Relaxed), lost);
            // The recovery writes down what is lost before another microphone joins.
            if let Some(after) = after.filter(|_| !joins) {
                let after = std::time::Duration::from_secs_f64(count.slept + after);
                let lost = std::time::Duration::from_secs_f64(lost);
                let _ = self.lost.push((self.started + after, lost));
            }
        }
        count.pace.go_on(offset - lost, now);
        self.wait_from.store(u64::MAX, Ordering::Release);
    }

    /// Records silence up to `until`, while no microphone sends audio. `began` is the
    /// time of the first sample, if there was no audio at all until now.
    fn fill_until(&self, began: Instant, until: Instant) {
        let mut count = self.count.lock().unwrap_or_else(|lock| lock.into_inner());
        let now = count.time(self.started, until);
        self.end_wait(&mut count, now);
        if count.pace.offset().is_none() {
            let began = began.saturating_duration_since(self.started).as_secs_f64();
            count.pace.go_on(began, now);
        }
        let silent = now - count.pace.offset().unwrap_or(now) - count.length();
        if silent > 0.0 {
            let place = count.samples;
            self.push_silence(&mut count, place, silent);
        }
        count.joins = true;
    }

    fn push_silence(&self, count: &mut CaptureCount, place: u64, seconds: f64) {
        let length = (seconds * 16_000.0) as u64;
        count.silence += length;
        if self.silences.push((place, length)).is_err() {
            self.overrun.store(true, Ordering::Release);
        }
    }

    /// Whether a microphone sent any audio.
    fn has_audio(&self) -> bool {
        let count = self.count.lock().unwrap_or_else(|lock| lock.into_inner());
        count.samples > 0
    }

    fn finish(&self) {
        let mut count = self.count.lock().unwrap_or_else(|lock| lock.into_inner());
        let now = count.checked;
        self.end_wait(&mut count, now);
        self.finished.store(true, Ordering::Release);
    }

    fn push_samples(&self, samples: &[f32]) {
        if self.finished.load(Ordering::Acquire) || self.overrun.load(Ordering::Acquire) {
            return;
        }
        for &sample in samples {
            if self.samples.push(sample).is_err() {
                self.overrun.store(true, Ordering::Release);
                return;
            }
        }
    }
}

/// Takes the audio out of the queue, with each silence in its place.
struct CaptureReader {
    queue: Arc<CaptureWriteQueue>,
    /// The samples that were taken until now.
    taken: u64,
    silence: Option<(u64, u64)>,
}

impl CaptureReader {
    fn new(queue: Arc<CaptureWriteQueue>) -> Self {
        Self {
            queue,
            taken: 0,
            silence: None,
        }
    }

    /// Fills the start of `batch`, and returns how much of it.
    fn take(&mut self, batch: &mut [f32]) -> usize {
        // The order matters: what is in the queue now was there before a later wait.
        let end = self.taken + self.queue.samples.len() as u64;
        let end = match self.queue.finished.load(Ordering::Acquire) {
            true => end,
            false => end.min(self.queue.wait_from.load(Ordering::Acquire)),
        };
        let mut count = 0;
        while count < batch.len() {
            self.silence = self.silence.or_else(|| self.queue.silences.pop());
            if let Some((place, length)) = self.silence.filter(|(place, _)| *place <= self.taken) {
                let part = length.min((batch.len() - count) as u64);
                batch[count..count + part as usize].fill(0.0);
                count += part as usize;
                self.silence = Some((place, length - part)).filter(|(_, left)| *left > 0);
                continue;
            }
            if self.taken >= end {
                break;
            }
            let Some(sample) = self.queue.samples.pop() else {
                break;
            };
            batch[count] = sample;
            count += 1;
            self.taken += 1;
        }
        count
    }
}

// Driver teardown can block, on macOS inside AudioOutputUnitStop. Keep the
// exact stream on a retiring worker and block another in-process capture until
// it retires, instead of holding WAV finalization hostage to OS teardown.
static INPUT_SHUTDOWNS: std::sync::LazyLock<Arc<std::sync::atomic::AtomicUsize>> =
    std::sync::LazyLock::new(|| Arc::new(std::sync::atomic::AtomicUsize::new(0)));

fn retire_resource_with_timeout<T: Send + 'static>(
    resource: T,
    pending: Arc<std::sync::atomic::AtomicUsize>,
    timeout: std::time::Duration,
) -> bool {
    struct RetirementGuard(Arc<std::sync::atomic::AtomicUsize>);
    impl Drop for RetirementGuard {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::AcqRel);
        }
    }
    pending.fetch_add(1, Ordering::AcqRel);
    let retiring = RetirementGuard(pending);
    // Without a thread the device stays open. To close it here could hang.
    let resource = std::mem::ManuallyDrop::new(resource);
    let worker = std::thread::Builder::new().spawn(move || {
        let _retiring = retiring;
        drop(std::mem::ManuallyDrop::into_inner(resource));
    });
    let Ok(worker) = worker else {
        return false;
    };
    let deadline = Instant::now() + timeout;
    while !worker.is_finished() {
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    worker.join().is_ok()
}

fn retire_capture_resource<T: Send + 'static>(resource: T) {
    if !retire_resource_with_timeout(
        resource,
        Arc::clone(&INPUT_SHUTDOWNS),
        std::time::Duration::from_secs(2),
    ) {
        let message = "Audio capture has stopped, but the input device is still shutting down. Another recording in this process must wait for the device to finish.";
        eprintln!("[minutes] {message}");
        tracing::warn!("{message}");
        crate::logging::append_log(&serde_json::json!({
            "ts": chrono::Local::now().to_rfc3339(), "level": "warn",
            "step": "audio_input_shutdown_pending", "message": message,
        }))
        .ok();
    }
}

struct CaptureWriterPump {
    queue: Arc<CaptureWriteQueue>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl CaptureWriterPump {
    fn start<W: std::io::Write + std::io::Seek + Send + 'static>(
        mut writer: hound::WavWriter<W>,
        sample_count: Arc<std::sync::atomic::AtomicU64>,
        storage_failed: Arc<AtomicBool>,
        live_tx: Option<crate::live_audio_coverage::LiveAudioSender>,
    ) -> Self {
        let queue = Arc::new(CaptureWriteQueue::new(CAPTURE_WRITE_QUEUE_SAMPLES));
        let worker_queue = Arc::clone(&queue);
        let mut reader = CaptureReader::new(Arc::clone(&queue));
        let thread = std::thread::spawn(move || {
            let mut batch = [0.0_f32; 1600];
            loop {
                let finished = worker_queue.finished.load(Ordering::Acquire);
                let count = reader.take(&mut batch);
                if count > 0 {
                    write_capture_samples(
                        &mut writer,
                        &batch[..count],
                        &sample_count,
                        &storage_failed,
                    );
                    if storage_failed.load(Ordering::Acquire) {
                        break;
                    }
                    // Optional consumer allocation and channel operations also
                    // run off the realtime callback, after the WAV writer.
                    if let Some(tx) = &live_tx {
                        if tx.try_send(batch[..count].to_vec()).is_err() {
                            SIDECAR_DROPS.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                } else if finished {
                    break;
                } else {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
            }
            // Finalization can flush a partial BufWriter block to a stalled
            // filesystem. Keep it inside the same deadline-supervised worker,
            // rather than reintroducing an unbounded disk write on stop.
            if let Err(error) = writer.finalize() {
                storage_failed.store(true, Ordering::Release);
                tracing::error!(%error, "recording WAV finalization failed");
            }
        });
        Self {
            queue,
            thread: Some(thread),
        }
    }

    fn finish(&mut self) -> Result<(), CaptureError> {
        self.finish_with_timeout(std::time::Duration::from_secs(2))
    }

    fn finish_with_timeout(&mut self, timeout: std::time::Duration) -> Result<(), CaptureError> {
        self.queue.finish();
        if let Some(thread) = self.thread.take() {
            let deadline = Instant::now() + timeout;
            while !thread.is_finished() {
                if Instant::now() >= deadline {
                    // A kernel disk write cannot be cancelled safely. Leave its
                    // exact file handle with the retiring worker; never block
                    // stop indefinitely or unlink the preserved recording.
                    return Err(CaptureError::StorageRetiring);
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            thread.join().map_err(|_| {
                CaptureError::Io(std::io::Error::other(
                    "recording writer stopped unexpectedly; partial audio preserved",
                ))
            })?;
        }
        Ok(())
    }
}

impl Drop for CaptureWriterPump {
    fn drop(&mut self) {
        let _ = self.finish();
    }
}

/// Lets the audio of one stream at a time into the recording.
struct Gate {
    open: AtomicBool,
    passing: AtomicBool,
}

impl Gate {
    fn pass(&self, audio: impl FnOnce()) {
        self.passing.store(true, Ordering::SeqCst);
        if self.open.load(Ordering::SeqCst) {
            audio();
        }
        self.passing.store(false, Ordering::SeqCst);
    }

    /// After this returns, no audio of the stream gets in.
    fn close(&self) {
        self.open.store(false, Ordering::SeqCst);
        // A packet takes far less than a millisecond. The limit is for a thread that died.
        let deadline = Instant::now() + std::time::Duration::from_millis(100);
        while self.passing.load(Ordering::SeqCst) && Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_micros(200));
        }
    }
}

/// The open microphone of a recording that has no call side.
struct CaptureInput {
    _stream: cpal::Stream,
    diagnostics: Arc<crate::resample::InputStreamDiagnostics>,
    failed: Arc<AtomicBool>,
    packets: Arc<std::sync::atomic::AtomicU64>,
    gate: Arc<Gate>,
    opened: Instant,
    id: Option<cpal::DeviceId>,
    name: String,
}

impl Microphone for CaptureInput {
    fn has_error(&self) -> bool {
        self.diagnostics.report_pending();
        self.failed.load(Ordering::Relaxed)
    }

    fn packets(&self) -> u64 {
        self.packets.load(Ordering::Relaxed)
    }

    fn id(&self) -> Option<&cpal::DeviceId> {
        self.id.as_ref()
    }

    fn name(&self) -> &str {
        &self.name
    }
}

/// Build a cpal input stream that enqueues resampled 16kHz mono without disk I/O.
/// While `gate_open` is false, its audio goes nowhere until the gate is opened.
///
/// Delegates mono-downmix and band-limited resampling to the shared stream
/// builder, updates the meter, then queues samples for the recording worker.
fn build_capture_stream(
    device: &cpal::Device,
    queue: &Arc<CaptureWriteQueue>,
    stop_flag: &Arc<AtomicBool>,
    gate_open: bool,
) -> Result<CaptureInput, CaptureError> {
    let queue = Arc::clone(queue);
    let failed = Arc::new(AtomicBool::new(false));
    let packets = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let packet_count = Arc::clone(&packets);
    let gate = Arc::new(Gate {
        open: AtomicBool::new(gate_open),
        passing: AtomicBool::new(false),
    });
    let stream_gate = Arc::clone(&gate);
    let mut joins = !gate_open;

    // Level meter state — updated from the resampled samples (~10x/sec)
    let mut level_accum: f64 = 0.0;
    let mut level_count: u32 = 0;

    // We'll set the level_interval once we know the native sample rate.
    // For now, use a placeholder; it gets set after build_resampled_input_stream returns the config.
    // Actually, the callback receives resampled 16kHz samples, so the interval should be
    // based on 16kHz: ~1600 samples for 10 updates/sec.
    let level_interval: u32 = 1600; // 16000 / 10

    let mut record = move |resampled: &[f32]| {
        // Update audio level meter from resampled mono f32 samples
        for &sample in resampled {
            level_accum += (sample as f64) * (sample as f64);
            level_count += 1;
            if level_count >= level_interval {
                let rms = (level_accum / level_count as f64).sqrt();
                let level = (rms * 2000.0).min(100.0) as u32;
                AUDIO_LEVEL.store(level, Ordering::Relaxed);
                level_accum = 0.0;
                level_count = 0;
            }
        }

        queue.push_packet(resampled, joins, Instant::now());
        joins = false;
    };
    let (stream, name, stream_config) = crate::resample::build_resampled_input_stream(
        device,
        stop_flag,
        &failed,
        move |resampled: &[f32]| {
            packet_count.fetch_add(1, Ordering::Relaxed);
            stream_gate.pass(|| record(resampled));
        },
    )?;

    Ok(CaptureInput {
        _stream: stream,
        diagnostics: stream_config.diagnostics,
        failed,
        packets,
        gate,
        opened: Instant::now(),
        id: cpal::traits::DeviceTrait::id(device).ok(),
        name,
    })
}

/// Latch a recording storage error, even if a later write could succeed.
/// Count only accepted samples and leave finalization to the capture owner.
fn write_capture_samples<W: std::io::Write + std::io::Seek>(
    writer: &mut hound::WavWriter<W>,
    samples: &[f32],
    sample_count: &std::sync::atomic::AtomicU64,
    storage_failed: &AtomicBool,
) {
    if storage_failed.load(Ordering::Acquire) {
        return;
    }
    let mut written = 0;
    for &sample in samples {
        let sample = (sample * 32767.0).clamp(-32768.0, 32767.0) as i16;
        if writer.write_sample(sample).is_err() {
            storage_failed.store(true, Ordering::Release);
            break;
        }
        written += 1;
    }
    sample_count.fetch_add(written, Ordering::Relaxed);
}

/// The microphones of a recording that has no call side.
struct OnlyMicrophones {
    microphones: Microphones,
    queue: Arc<CaptureWriteQueue>,
    stop: Arc<AtomicBool>,
}

impl MicrophoneSource for OnlyMicrophones {
    type Microphone = CaptureInput;

    fn preferred(&self) -> Option<cpal::DeviceId> {
        self.microphones.preferred()
    }

    fn side(&self) -> Side {
        Side::OnlyMicrophone
    }

    fn open(&self, attempt: u32, _origin: Instant) -> Result<CaptureInput, CaptureError> {
        let device = self.microphones.select(attempt)?;
        let input = build_capture_stream(&device, &self.queue, &self.stop, false)?;
        let opened = Instant::now();
        while input.packets() == 0 {
            let stopped = self.stop.load(Ordering::Relaxed) || input.has_error();
            if stopped || opened.elapsed() >= NO_FIRST_AUDIO {
                return Err(sent_no_audio(&input.name));
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        Ok(input)
    }
}

/// Records from the microphone that works, and silence while none does. Returns whether
/// another one is in use now.
///
/// The time of silence goes on while there is none. The user can end the meeting and
/// switch the headset off, and only the silence stops the recording then.
fn follow_microphones<S: MicrophoneSource<Microphone = CaptureInput>>(
    recovery: &mut MicrophoneRecovery<S>,
    input: &mut Option<CaptureInput>,
    queue: &CaptureWriteQueue,
    safety_guard: &mut RecordingSafetyGuard,
    now: Instant,
) -> bool {
    let changed = recovery.poll(input, queue.started, now);
    safety_guard.follow(recovery, input, now);
    if let Some(retired) = changed {
        if let Some(retired) = &retired {
            retired.gate.close();
        }
        recovery.close(retired);
        if let Some(input) = input {
            input.gate.open.store(true, Ordering::SeqCst);
            return true;
        }
        // Start the first attempt now, and not in the next round of the loop.
        recovery.poll(input, queue.started, now);
    }
    log_lost_audio(recovery, queue);
    // The first packet of the next microphone is a little older than now.
    let recent = now.checked_sub(std::time::Duration::from_millis(200));
    let recent = recent.unwrap_or(queue.started);
    match input {
        None => {
            AUDIO_LEVEL.store(0, Ordering::Relaxed);
            queue.fill_until(queue.started, recent);
        }
        // The first packet is late. A Bluetooth headset can need seconds for it.
        Some(input) if input.packets() == 0 && input.opened + BREAK < recent => {
            input.gate.close();
            queue.fill_until(input.opened, recent);
            input.gate.open.store(true, Ordering::SeqCst);
        }
        Some(_) => {}
    }
    false
}

fn log_lost_audio<S: MicrophoneSource>(
    recovery: &MicrophoneRecovery<S>,
    queue: &CaptureWriteQueue,
) {
    std::iter::from_fn(|| queue.lost.pop()).for_each(|lost| recovery.log_silence(lost));
}

fn sent_no_audio(device: &str) -> CaptureError {
    let message = format!("\"{device}\" sent no audio");
    CaptureError::Io(std::io::Error::other(message))
}

/// One mixer slot is one `AudioChunk` from each source. Kept equal to
/// `streaming::CHUNK_SAMPLES` by construction: `padded_slot` pads every slot
/// to this length, so a producer emitting a different chunk size writes a
/// zero-stuffed stem (#792).
#[cfg(feature = "streaming")]
const DUAL_SOURCE_SLOT_SAMPLES: usize = crate::streaming::CHUNK_SAMPLES;

#[cfg(feature = "streaming")]
const DUAL_SYSTEM_QUEUE_CAPACITY: usize = 64;

#[cfg(feature = "streaming")]
struct DualCaptureWriters {
    mixed: hound::WavWriter<std::io::BufWriter<std::fs::File>>,
    voice: hound::WavWriter<std::io::BufWriter<std::fs::File>>,
    system: hound::WavWriter<std::io::BufWriter<std::fs::File>>,
    mixed_sample_count: u64,
    source_levels: DualSourceLevels,
    voice_content: StemContent,
    system_content: StemContent,
}

fn wav_spec_16k_mono() -> hound::WavSpec {
    hound::WavSpec {
        channels: 1,
        sample_rate: 16000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    }
}

/// Size of the canonical 16-bit PCM WAV header that `hound` writes on creation.
const WAV_HEADER_LEN: u64 = 44;

/// True for a leftover from a capture that never recorded a sample. It holds
/// no audio, so reusing it cannot destroy a recording.
fn is_header_only_wav(file: &std::fs::File) -> bool {
    use std::io::{Seek, SeekFrom};
    let is_header_sized = file
        .metadata()
        .map(|m| m.len() == WAV_HEADER_LEN)
        .unwrap_or(false);
    if !is_header_sized || (&*file).seek(SeekFrom::Start(0)).is_err() {
        return false;
    }
    let is_empty = hound::WavReader::new(std::io::BufReader::new(file))
        .map(|reader| reader.len() == 0)
        .unwrap_or(false);
    is_empty && (&*file).seek(SeekFrom::Start(0)).is_ok()
}

/// True when `path` holds a capture that recording startup must not reuse:
/// anything but a missing, empty or header-only WAV. A link or other
/// non-regular entry counts, since capture refuses those as well.
pub(crate) fn wav_holds_audio(path: &Path) -> bool {
    let Ok(metadata) = std::fs::symlink_metadata(path) else {
        return false;
    };
    if !metadata.is_file() {
        return true;
    }
    if metadata.len() == 0 {
        return false;
    }
    std::fs::File::open(path)
        .map(|file| !is_header_only_wav(&file))
        .unwrap_or(true)
}

fn create_wav_writer(
    output_path: &Path,
) -> Result<hound::WavWriter<std::io::BufWriter<std::fs::File>>, CaptureError> {
    let parent = output_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)?;
    let parent = std::fs::canonicalize(parent)?;
    let directory = crate::policy_fs::BoundRecoveryDirectory::bind_existing(&parent)?;
    let name = output_path.file_name().ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, "WAV path has no filename")
    })?;
    #[cfg(windows)]
    let created = crate::overlays::create_owner_only_staged_file(&parent.join(name));
    #[cfg(not(windows))]
    let created = directory.create_new_exact_file(name);
    let file = match created {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
            // Accept only a private empty reservation. Tightening a public
            // reservation now would not revoke readers that opened it earlier.
            // Never truncate an earlier capture or follow a planted link.
            let existing = directory.bind_exact_file(name)?;
            let file = existing.try_clone_exact_file()?;
            if file.metadata()?.len() != 0 && !is_header_only_wav(&file) {
                return Err(CaptureError::Io(std::io::Error::new(
                    std::io::ErrorKind::AlreadyExists,
                    format!(
                        "refusing to overwrite an existing recording at {}",
                        output_path.display()
                    ),
                )));
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                let metadata = file.metadata()?;
                if metadata.uid() != unsafe { libc::geteuid() } || metadata.mode() & 0o777 != 0o600
                {
                    return Err(CaptureError::Io(std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        "recording reservation is not private to the current user",
                    )));
                }
            }
            file
        }
        Err(error) => return Err(error.into()),
    };
    fs2::FileExt::try_lock_exclusive(&file)?;
    if file.metadata()?.len() != 0 && !is_header_only_wav(&file) {
        return Err(CaptureError::Io(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "recording reservation is no longer empty",
        )));
    }
    #[cfg(not(windows))]
    crate::overlays::secure_private_file_handle(&file)?;
    // Existing bound recovery handles intentionally lack WRITE_DAC and
    // WRITE_OWNER. Verify their existing DACL instead of widening that shared
    // capability just to support a recording reservation.
    #[cfg(windows)]
    crate::overlays::attest_owner_only_file_handle(&file)?;
    directory.attest_for_source_cleanup()?;
    let confirmed = directory.bind_exact_file(name)?;
    if !crate::policy_fs::open_file_identity_matches(&file, &confirmed.try_clone_exact_file()?) {
        return Err(CaptureError::Io(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "recording destination changed during creation",
        )));
    }
    // Reusing an empty header is a write too. Establish permissions and exact
    // identity before truncating, including the Windows owner-only DACL check.
    if is_header_only_wav(&file) {
        file.set_len(0)?;
    }
    if file.metadata()?.len() != 0 {
        return Err(CaptureError::Io(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "recording reservation is no longer empty",
        )));
    }
    // Retain the exact file; no pathname reopen occurs during capture.
    hound::WavWriter::new(std::io::BufWriter::new(file), wav_spec_16k_mono())
        .map_err(|e| CaptureError::Io(std::io::Error::other(format!("WAV create: {}", e))))
}

#[cfg(feature = "streaming")]
impl DualCaptureWriters {
    fn new(output_path: &Path) -> Result<Self, CaptureError> {
        let stems = stem_paths_for(output_path).ok_or_else(|| {
            CaptureError::Io(std::io::Error::other(
                "could not derive per-source stem paths for dual-source capture",
            ))
        })?;

        Ok(Self {
            mixed: create_wav_writer(output_path)?,
            voice: create_wav_writer(&stems.voice)?,
            system: create_wav_writer(&stems.system)?,
            mixed_sample_count: 0,
            source_levels: DualSourceLevels::default(),
            voice_content: StemContent::default(),
            system_content: StemContent::default(),
        })
    }

    fn write_slot(
        &mut self,
        voice_samples: &[f32],
        system_samples: &[f32],
        live_tx: &Option<crate::live_audio_coverage::LiveAudioSender>,
    ) -> Result<(), CaptureError> {
        write_samples_to_wav(&mut self.voice, voice_samples, &mut self.voice_content)?;
        write_samples_to_wav(&mut self.system, system_samples, &mut self.system_content)?;

        let mixed = mix_dual_source_slot(voice_samples, system_samples);
        AUDIO_LEVEL.store(audio_level_from_samples(&mixed), Ordering::Relaxed);
        self.source_levels = DualSourceLevels {
            voice: audio_level_from_samples(voice_samples),
            system: audio_level_from_samples(system_samples),
        };
        let mut mixed_content = StemContent::default();
        write_samples_to_wav(&mut self.mixed, &mixed, &mut mixed_content)?;
        self.mixed_sample_count += mixed.len() as u64;

        if let Some(ref tx) = live_tx {
            if tx.try_send(mixed).is_err() {
                SIDECAR_DROPS.fetch_add(1, Ordering::Relaxed);
            }
        }

        Ok(())
    }

    fn finalize(self) -> Result<(u64, StemContentReport), CaptureError> {
        let contents = [
            ("voice", self.voice_content),
            ("system", self.system_content),
        ];
        finalize_wav_writer(self.voice)?;
        finalize_wav_writer(self.system)?;
        let mixed_sample_count = self.mixed_sample_count;
        finalize_wav_writer(self.mixed)?;
        Ok((mixed_sample_count, contents))
    }
}

#[cfg(feature = "streaming")]
fn audio_level_from_samples(samples: &[f32]) -> u32 {
    if samples.is_empty() {
        return 0;
    }

    let rms = (samples
        .iter()
        .map(|sample| (*sample as f64) * (*sample as f64))
        .sum::<f64>()
        / samples.len() as f64)
        .sqrt();
    (rms * 2000.0).min(100.0) as u32
}

/// Levels of the most recent slot, one per source and measured before mixing.
///
/// The shared [`audio_level`] is the mix, so remote call audio keeps it up even
/// when the microphone delivers nothing. Microphone health needs its own number.
#[cfg(feature = "streaming")]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct DualSourceLevels {
    voice: u32,
    system: u32,
}

#[cfg(feature = "streaming")]
impl DualSourceLevels {
    fn mic_sample(self, mic_muted: bool) -> crate::mic_silence::MicLevelSample {
        crate::mic_silence::MicLevelSample {
            mic_level: self.voice,
            mic_muted,
            // Same threshold the native call path uses for live remote audio.
            remote_audio_active: self.system >= 2,
        }
    }
}

/// Running tally of how much of a stem is actually audio.
///
/// Counted while the samples are already in hand. Reading the finished file
/// back to measure this would be a second pass over hundreds of megabytes, and
/// would happen after the point where the answer is useful.
#[cfg(feature = "streaming")]
#[derive(Default, Clone, Copy)]
struct StemContent {
    written: u64,
    nonzero: u64,
}

/// Below this fraction of nonzero samples, a stem that contains *some* audio is
/// treated as corrupted rather than quiet.
///
/// The zero-stuffing in #792 produced 7.9% to 10.7% nonzero. Real speech with
/// long pauses sits far above this: the microphone stems in the same recordings
/// measured 97% to 99.7%, because a live input delivers dither and noise rather
/// than exact zeros even when nobody is talking.
#[cfg(feature = "streaming")]
const STEM_CORRUPTION_NONZERO_RATIO: f64 = 0.25;

/// Per-source content tallies returned alongside the finalized sample
/// count: the source name, and what was actually written to its stem.
#[cfg(feature = "streaming")]
type StemContentReport = [(&'static str, StemContent); 2];

/// Whether exact zeros in this stem mean that the capture was corrupted.
#[cfg(feature = "streaming")]
fn zeros_mean_corruption(
    source: &str,
    call_backend: crate::system_audio_backend::CaptureBackendKind,
) -> bool {
    // Loopback has no input noise: Windows plays exact zeros between speakers.
    source != "system"
        || call_backend != crate::system_audio_backend::CaptureBackendKind::WasapiLoopback
}

#[cfg(feature = "streaming")]
impl StemContent {
    fn record_sample(&mut self, sample: i16) {
        self.written += 1;
        self.nonzero += u64::from(sample != 0);
    }

    #[cfg(test)]
    fn record(&mut self, samples: &[i16]) {
        for &sample in samples {
            self.record_sample(sample);
        }
    }

    fn nonzero_ratio(&self) -> Option<f64> {
        if self.written == 0 {
            return None;
        }
        Some(self.nonzero as f64 / self.written as f64)
    }

    /// Whether this stem looks like the #792 failure: real audio present, but
    /// most of the samples are exact zeros.
    ///
    /// Deliberately excludes the all-zero case. A stem with no nonzero samples
    /// at all is a source that never delivered, which is a different fault with
    /// a different message, already reported by the slot gap counters.
    fn looks_zero_stuffed(&self) -> bool {
        match self.nonzero_ratio() {
            Some(ratio) => self.nonzero > 0 && ratio < STEM_CORRUPTION_NONZERO_RATIO,
            None => false,
        }
    }
}

#[cfg(feature = "streaming")]
fn write_samples_to_wav(
    writer: &mut hound::WavWriter<std::io::BufWriter<std::fs::File>>,
    samples: &[f32],
    content: &mut StemContent,
) -> Result<(), CaptureError> {
    for &sample in samples {
        let s16 = (sample * 32767.0).clamp(-32768.0, 32767.0) as i16;
        writer
            .write_sample(s16)
            .map_err(|e| CaptureError::Io(std::io::Error::other(format!("WAV write: {}", e))))?;
        content.record_sample(s16);
    }
    Ok(())
}

#[cfg(feature = "streaming")]
fn finalize_wav_writer(
    writer: hound::WavWriter<std::io::BufWriter<std::fs::File>>,
) -> Result<(), CaptureError> {
    writer
        .finalize()
        .map_err(|e| CaptureError::Io(std::io::Error::other(format!("WAV finalize: {}", e))))
}

#[cfg(feature = "streaming")]
fn mix_dual_source_slot(voice_samples: &[f32], system_samples: &[f32]) -> Vec<f32> {
    let slot_len = voice_samples
        .len()
        .max(system_samples.len())
        .max(DUAL_SOURCE_SLOT_SAMPLES);
    let mut mixed = vec![0.0f32; slot_len];

    for (index, sample) in voice_samples.iter().enumerate() {
        mixed[index] += *sample;
    }
    for (index, sample) in system_samples.iter().enumerate() {
        mixed[index] += *sample;
    }

    for sample in &mut mixed {
        *sample = sample.clamp(-1.0, 1.0);
    }

    mixed
}

#[cfg(feature = "streaming")]
fn padded_slot(samples: Option<Vec<f32>>) -> Vec<f32> {
    let mut padded = vec![0.0f32; DUAL_SOURCE_SLOT_SAMPLES];
    if let Some(samples) = samples {
        for (index, sample) in samples
            .into_iter()
            .enumerate()
            .take(DUAL_SOURCE_SLOT_SAMPLES)
        {
            padded[index] = sample;
        }
    }
    padded
}

#[cfg(feature = "streaming")]
fn dual_source_slot_for_chunk(base_slot: u64, chunk: &AudioChunk) -> u64 {
    base_slot + chunk.index
}

/// Consecutive slots a source may be absent for before we call it a fault
/// rather than jitter. 300 slots is 30 seconds.
///
/// A source that stops delivering is not the same as a source that is quiet.
/// A quiet microphone still delivers chunks, they just contain low-amplitude
/// samples, so these counters move only when a source produces nothing at all.
#[cfg(feature = "streaming")]
const SOURCE_GAP_FAULT_SLOTS: u64 = 300;

#[cfg(feature = "streaming")]
#[derive(Default)]
struct DualSlotStats {
    both: u64,
    voice_only: u64,
    system_only: u64,
    voice_gap: u64,
    voice_gap_longest: u64,
    system_gap: u64,
    system_gap_longest: u64,
}

#[cfg(feature = "streaming")]
impl DualSlotStats {
    /// Record one slot and track how long each source has been absent.
    ///
    /// The totals alone cannot see the failure in issue #792 bug 6, where the
    /// microphone delivered normally for minutes and then stopped for good
    /// after a device change. Cumulative counts stay healthy in that case
    /// because most of the recording was fine. What is diagnostic is the
    /// longest unbroken run with nothing from a source.
    fn record(&mut self, has_voice: bool, has_system: bool) {
        match (has_voice, has_system) {
            (true, true) => self.both += 1,
            (true, false) => self.voice_only += 1,
            (false, true) => self.system_only += 1,
            (false, false) => {}
        }

        if has_voice {
            self.voice_gap = 0;
        } else {
            self.voice_gap += 1;
            self.voice_gap_longest = self.voice_gap_longest.max(self.voice_gap);
        }

        if has_system {
            self.system_gap = 0;
        } else {
            self.system_gap += 1;
            self.system_gap_longest = self.system_gap_longest.max(self.system_gap);
        }
    }

    /// Sources that went absent for long enough to call it a fault, with the
    /// duration of the longest gap.
    fn faults(&self) -> Vec<(&'static str, f64)> {
        let mut faults = Vec::new();
        for (name, longest) in [
            ("voice", self.voice_gap_longest),
            ("system", self.system_gap_longest),
        ] {
            if longest >= SOURCE_GAP_FAULT_SLOTS {
                faults.push((name, longest as f64 / 10.0));
            }
        }
        faults
    }
}

#[cfg(feature = "streaming")]
#[derive(Default)]
struct PendingSourceSlots {
    last: Option<u64>,
    samples: BTreeMap<u64, Vec<f32>>,
    /// The fields below are for `DualSourceSlots::by_time`.
    pace: Pace,
    /// Slots between the number of a chunk and its place.
    shift: u64,
    /// The next chunk is the first one of a stream that was opened again.
    joins: bool,
    /// These chunks came after a pause, see `stream_pace`.
    waiting: Vec<AudioChunk>,
    /// The audio goes into whole slots, so it is this much later than its place, in
    /// seconds. The next side to join must not add its own part to that.
    error: f64,
    /// The silences for audio that pauses have lost, for the log.
    lost: Vec<Silence>,
}

/// Seconds of one mixer slot.
#[cfg(feature = "streaming")]
const SLOT: f64 = 0.1;

#[cfg(feature = "streaming")]
impl PendingSourceSlots {
    fn insert(&mut self, slot: u64, samples: Vec<f32>) {
        self.last = self.last.max(Some(slot));
        self.samples.insert(slot, samples);
    }

    fn is_live(&self, now: f64) -> bool {
        self.pace.heard().is_some_and(|heard| now - heard < 1.0)
    }

    /// Whether audio that is only late can still arrive. A closed stream sends no more.
    fn can_be_late(&self, now: f64) -> bool {
        let heard = self.pace.heard();
        let late = !self.joins && heard.is_some_and(|heard| now - heard < LATE_AUDIO);
        late || self.is_live(now)
    }
}

#[cfg(feature = "streaming")]
#[derive(Default)]
struct DualSourceSlots {
    slot_base: u64,
    next_slot: Option<u64>,
    flushed_any: bool,
    voice: PendingSourceSlots,
    system: PendingSourceSlots,
    /// No microphone works now, so the call side is written without waiting for it.
    voice_missing: bool,
    /// The call side had sound while no microphone worked.
    call_goes_on: bool,
    /// The clock time of the first slot, for a call side that is placed by time.
    clock_origin: Option<Instant>,
    /// Slots that passed before the microphone sent its first sample.
    voice_delay: u64,
    /// The sides are opened again one by one, and the clock says where they go on. This
    /// is the time when both had started.
    by_time: Option<Instant>,
    /// The clock of this system goes on while the computer sleeps, as on Windows.
    counts_sleep: bool,
    checked: Option<Instant>,
    /// When the computer woke up the last time, and how many seconds it slept.
    woke: Option<(Instant, f64)>,
}

/// The tap of macOS sends its first audio when something plays, and a Bluetooth
/// microphone needs seconds. The clock says where such a late side begins.
#[cfg(feature = "streaming")]
const LATE_START: std::time::Duration = std::time::Duration::from_millis(300);

/// After this time, one side is written without waiting for the first audio of the other.
#[cfg(feature = "streaming")]
const QUIET_START: f64 = 1.0;

/// Audio can come two seconds late and is not lost. The place of a side that pauses stays
/// free for so long. After that, one side is written without waiting for the other.
#[cfg(feature = "streaming")]
const LATE_AUDIO: f64 = 2.4;

/// The first audio of a side that comes back is older than now, by its trial and by the
/// time that it took to notice that the old stream is dead. So many slots are held back.
#[cfg(feature = "streaming")]
const HOLD_SLOTS: u64 = 15;

/// One side of a call, and then the other one.
#[cfg(feature = "streaming")]
type Sides = fn(&mut DualSourceSlots) -> [&mut PendingSourceSlots; 2];
#[cfg(feature = "streaming")]
const VOICE: Sides = |slots| [&mut slots.voice, &mut slots.system];
#[cfg(feature = "streaming")]
const CALL: Sides = |slots| [&mut slots.system, &mut slots.voice];

#[cfg(feature = "streaming")]
impl DualSourceSlots {
    fn accept_slot(&mut self, slot: u64) -> bool {
        match self.next_slot {
            None => {
                self.next_slot = Some(slot);
                true
            }
            Some(next) if slot < next && self.flushed_any => {
                // Already emitted `slot`: dropping prevents an unreachable
                // orphan entry from accumulating in `PendingSourceSlots`.
                false
            }
            Some(next) if slot < next => {
                self.next_slot = Some(slot);
                true
            }
            Some(_) => true,
        }
    }

    fn queue_voice(&mut self, mut chunk: AudioChunk, mic_muted: bool) {
        // Muting preserves the slot and frame count of voice audio.
        if mic_muted {
            chunk.samples.fill(0.0);
        }
        if self.by_time.is_some() {
            return self.queue_by_time(chunk, VOICE);
        }
        if chunk.index == 0 {
            if let Some(origin) = self.clock_origin.take() {
                self.voice_delay = self.join_slot(slots_before(origin, chunk.timestamp));
            }
        }
        // A new microphone also has some audio from before it was taken. Its slots are
        // written already, so they are not accepted.
        let slot = dual_source_slot_for_chunk(self.slot_base, &chunk) + self.voice_delay;
        if self.accept_slot(slot) {
            self.voice.insert(slot, chunk.samples);
        }
    }

    fn queue_system(&mut self, chunk: AudioChunk) {
        // Less than this is zero in the file.
        let sounds = |sample: &f32| sample.abs() >= 1.0 / 32_768.0;
        self.call_goes_on |=
            cfg!(target_os = "windows") && self.voice_missing && chunk.samples.iter().any(sounds);
        if self.by_time.is_some() {
            return self.queue_by_time(chunk, CALL);
        }
        let slot = dual_source_slot_for_chunk(self.slot_base, &chunk);
        if self.accept_slot(slot) {
            self.system.insert(slot, chunk.samples);
        }
    }

    /// Chunks are counted. The clock places only a stream that is new, or that paused.
    /// `sides` gives the side of the chunk first, and then the other one.
    fn queue_by_time(&mut self, chunk: AudioChunk, sides: Sides) {
        self.skip_sleep(chunk.timestamp);
        let now = self.time(chunk.timestamp);
        let [side, _] = sides(self);
        let is_late = now > (LATE_START + CHUNK_AGE).as_secs_f64();
        let paused = side.pace.paused(now, SLOT) || (side.pace.heard().is_none() && is_late);
        if paused || (side.joins && !side.pace.is_waiting()) {
            self.end_wait(sides);
            sides(self)[0].pace.wait(now);
        }
        let [side, _] = sides(self);
        let end = (chunk.index + side.shift + 1) as f64 * SLOT;
        side.pace.hear(now, end);
        if side.pace.is_waiting() {
            side.waiting.push(chunk);
        } else {
            self.place(chunk, sides);
        }
    }

    fn place(&mut self, chunk: AudioChunk, sides: Sides) {
        let next = *self.next_slot.get_or_insert(0);
        let [side, _] = sides(self);
        let slot = chunk.index + side.shift;
        // What is written already stays.
        if slot >= next {
            side.insert(slot, chunk.samples);
        } else {
            side.last = side.last.max(Some(slot));
        }
    }

    /// Finds the place of a side that paused or that is new.
    fn end_wait(&mut self, sides: Sides) {
        let by_clock = self.clock_offset();
        let started = self.by_time;
        let [side, other] = sides(self);
        let Some((offset, after)) = side.pace.settle() else {
            return;
        };
        let now = side.pace.heard().unwrap_or_default();
        let joins = std::mem::take(&mut side.joins);
        let before = side.pace.offset();
        if joins || before.is_none_or(|before| offset - before >= LOST) {
            // Both sides must be in step, so the other one says it best.
            let in_step = other.pace.offset().map(|offset| (offset, other.error));
            let in_step = in_step.filter(|_| other.is_live(now) && !other.pace.is_waiting());
            let (place, error) = in_step.unwrap_or((by_clock, 0.0));
            let least = if joins { -(side.shift as f64) } else { 0.0 };
            let slots = ((offset - place) / SLOT).round().max(least);
            let offset = offset - slots * SLOT;
            side.shift = (side.shift as f64 + slots) as u64;
            side.error = offset - place + error;
            side.pace.go_on(offset, now);
            // The recovery writes down what is lost before another device joins.
            let paused = started.zip(after).filter(|_| !joins && slots > 0.0);
            if let Some((started, after)) = paused {
                let after = std::time::Duration::from_secs_f64(after.max(0.0));
                let lost = std::time::Duration::from_secs_f64(slots * SLOT);
                side.lost.push((started + after, lost));
            }
        }
        for chunk in std::mem::take(&mut side.waiting) {
            self.place(chunk, sides);
        }
    }

    /// Seconds since the start, without the time that the computer slept.
    fn time(&self, at: Instant) -> f64 {
        let Some(started) = self.by_time else {
            return 0.0;
        };
        let since = |at: Instant| match at.checked_duration_since(started) {
            Some(after) => after.as_secs_f64(),
            None => -started.duration_since(at).as_secs_f64(),
        };
        match self.woke {
            // This is from before the sleep.
            Some((woke, slept)) if at < woke => (since(at) + slept).min(since(woke)),
            _ => since(at),
        }
    }

    /// The clock minus the count, from the side that was there last.
    fn clock_offset(&self) -> f64 {
        let sides = [&self.voice, &self.system].into_iter();
        let known = sides.filter_map(|side| {
            let offset = side.pace.offset()?;
            Some((side.pace.heard()?, offset - side.error))
        });
        let newest = known.max_by(|one, other| one.0.total_cmp(&other.0));
        newest.map_or(0.0, |(_, offset)| offset)
    }

    /// The last slot that is over at `now`.
    fn slot_at(&self, now: f64) -> Option<u64> {
        let slots = ((now - self.clock_offset()) / SLOT + 0.5).floor();
        (slots >= 1.0).then(|| slots as u64 - 1)
    }

    fn drain(
        &mut self,
        voice_rx: &Receiver<AudioChunk>,
        system_rx: &Receiver<AudioChunk>,
        is_mic_muted: impl Fn() -> bool,
    ) -> bool {
        let [voice, system] = [voice_rx, system_rx].map(|side| side.try_iter().collect::<Vec<_>>());
        let got_any = !voice.is_empty() || !system.is_empty();
        for chunk in voice {
            self.queue_voice(chunk, is_mic_muted());
        }
        for chunk in system {
            self.queue_system(chunk);
        }
        got_any
    }

    fn begin_next_generation(
        &mut self,
        retired_voice_rx: Receiver<AudioChunk>,
        retired_system_rx: Receiver<AudioChunk>,
        is_mic_muted: impl Fn() -> bool,
    ) -> (Sender<AudioChunk>, Receiver<AudioChunk>) {
        // The caller has stopped both producers. Queued chunks still belong
        // to the current base, including any that arrived during teardown.
        self.drain(&retired_voice_rx, &retired_system_rx, is_mic_muted);
        if let Some(last) = self.last_slot() {
            self.slot_base = last.saturating_add(1);
        }
        self.voice_delay = 0;
        self.clock_origin = None;
        // The new producer starts its chunk index at zero. It gets its own
        // channel, just as the replacement microphone stream does.
        crossbeam_channel::bounded(DUAL_SYSTEM_QUEUE_CAPACITY)
    }

    fn last_slot(&self) -> Option<u64> {
        self.voice.last.max(self.system.last)
    }

    /// Where a microphone joins the call side. The origin already leaves out the time
    /// that the computer slept. If that is ever wrong, a place near the end is better
    /// than hours of silence.
    fn join_slot(&self, by_clock: u64) -> u64 {
        const AWAKE: u64 = 90;
        match self.system.last {
            Some(last) if last.saturating_sub(self.slot_base).abs_diff(by_clock) >= AWAKE => {
                last.saturating_sub(self.slot_base)
            }
            _ => by_clock,
        }
    }

    /// Puts the last audio of a microphone that is replaced or lost in its place. The
    /// next one, if there is one already, joins the call side that began at `origin`.
    fn change_microphone(
        &mut self,
        retired: Option<&AudioStream>,
        origin: Option<Instant>,
        is_mic_muted: impl Fn() -> bool,
    ) {
        if let Some(retired) = retired {
            retired.stop();
            self.end_microphone(retired, is_mic_muted);
        }
        self.end_wait(VOICE);
        self.voice_missing = origin.is_none();
        self.clock_origin = origin;
        self.voice.joins = true;
    }

    /// Takes all the audio that a microphone still has. After a stall it holds some, until
    /// the place of that audio is known.
    fn end_microphone(&mut self, microphone: &AudioStream, is_mic_muted: impl Fn() -> bool) {
        microphone.finish();
        let no_more = crossbeam_channel::never();
        self.drain(&microphone.receiver, &no_more, is_mic_muted);
        self.voice.lost.extend(microphone.take_lost());
    }

    /// The same for the call side, for a call side that is opened again on its own.
    fn change_call_side(&mut self, retired: Option<&CallSide>) {
        if let Some(retired) = retired {
            self.drain(&crossbeam_channel::never(), &retired.chunks, || false);
        }
        self.end_wait(CALL);
        self.system.joins = true;
    }

    /// Which slots are complete now, and which are at the end when `ended` is set.
    fn complete_slot(&mut self, now: Instant, ended: bool) -> Option<u64> {
        if self.by_time.is_none() {
            return if ended {
                self.last_slot()
            } else {
                self.safe_slot()
            };
        }
        self.skip_sleep(now);
        let now = self.time(now);
        for sides in [VOICE, CALL] {
            if ended || sides(self)[0].pace.is_settled(now) {
                self.end_wait(sides);
            }
        }
        self.next_slot.get_or_insert(0);
        let sides = [&self.voice, &self.system];
        // A side that was never there yet is only slow to start.
        let starts = |side: &PendingSourceSlots| side.pace.heard().is_none() && !side.joins;
        if ended {
            let live = sides.iter().any(|side| side.is_live(now));
            let by_clock = self.slot_at(now).filter(|_| !live);
            return by_clock.max(self.last_slot());
        }
        if sides.into_iter().any(starts) && now < QUIET_START {
            return None;
        }
        let held = self.slot_at(now);
        let held = held.and_then(|slot| slot.checked_sub(HOLD_SLOTS));
        // The audio of a side that waits goes after its last slot. So all up to there can
        // be written, also when the two sides wait in turn and one always does.
        match sides.map(|side| side.can_be_late(now)) {
            [true, true] => self.safe_slot(),
            [true, false] => held.min(self.voice.last?.checked_sub(1)),
            [false, true] => held.min(self.system.last?.checked_sub(1)),
            [false, false] => held,
        }
    }

    /// The files do not have the time that the computer slept, so both sides count on
    /// from now.
    fn skip_sleep(&mut self, now: Instant) {
        const ASLEEP: std::time::Duration = std::time::Duration::from_secs(9);
        let checked = self.checked.max(Some(now));
        let before = std::mem::replace(&mut self.checked, checked).unwrap_or(now);
        let slept = now.saturating_duration_since(before);
        if self.counts_sleep && slept >= ASLEEP {
            self.by_time = self.by_time.map(|started| started + slept);
            self.woke = Some((now, slept.as_secs_f64()));
        }
    }

    fn safe_slot(&self) -> Option<u64> {
        if self.voice_missing && self.by_time.is_none() {
            // The first audio of a new microphone is a little older than the call side.
            return self.system.last?.checked_sub(3);
        }
        // Let both sources reach a slot before padding missing audio.
        Some(self.voice.last?.min(self.system.last?).saturating_sub(1))
    }

    /// The next slot up to `last_slot`, with the audio of both sides.
    fn take_slot(&mut self, last_slot: Option<u64>) -> Option<[Option<Vec<f32>>; 2]> {
        let slot = self.next_slot.filter(|slot| Some(*slot) <= last_slot)?;
        self.next_slot = Some(slot + 1);
        self.flushed_any = true;
        Some([&mut self.voice, &mut self.system].map(|side| side.samples.remove(&slot)))
    }

    fn flush_slots_with<E>(
        &mut self,
        last_slot: Option<u64>,
        slot_stats: &mut DualSlotStats,
        mut on_slot: impl FnMut(u64, Option<Vec<f32>>, Option<Vec<f32>>) -> Result<(), E>,
    ) -> Result<(), E> {
        while let Some(slot) = self.next_slot {
            let Some([voice, system]) = self.take_slot(last_slot) else {
                break;
            };
            // A slot with neither source pads both stems.
            slot_stats.record(voice.is_some(), system.is_some());
            on_slot(slot, voice, system)?;
        }
        Ok(())
    }

    fn flush_through(
        &mut self,
        last_slot: Option<u64>,
        writers: &mut DualCaptureWriters,
        live_tx: &Option<crate::live_audio_coverage::LiveAudioSender>,
        slot_stats: &mut DualSlotStats,
    ) -> Result<(), CaptureError> {
        self.flush_slots_with(last_slot, slot_stats, |_slot, voice, system| {
            writers.write_slot(&padded_slot(voice), &padded_slot(system), live_tx)
        })
    }
}

/// How long the call side waits for the microphone at the start of a recording, and how
/// long a call side that is opened again has for its first audio.
#[cfg(feature = "streaming")]
const START_LIMIT: std::time::Duration = std::time::Duration::from_secs(3);

/// A stream that joins has so many chunks when the mixer places it. They wait in the
/// channel, so none of them is lost.
#[cfg(feature = "streaming")]
const JOIN_CHUNKS: usize = 3;

/// Waits for the first chunks of a stream. `None` as in `first_sample_time`.
#[cfg(feature = "streaming")]
fn first_chunks(
    chunks: &Receiver<AudioChunk>,
    limit: std::time::Duration,
    give_up: impl Fn() -> bool,
) -> Option<()> {
    let waiting = Instant::now();
    while chunks.len() < JOIN_CHUNKS {
        if waiting.elapsed() >= limit || give_up() {
            return None;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    Some(())
}

/// Waits until `first_sample` has a time. `None` if none came within `limit`, or if
/// `give_up` says so.
#[cfg(feature = "streaming")]
fn first_sample_time(
    first_sample: impl Fn() -> Option<Instant>,
    limit: std::time::Duration,
    give_up: impl Fn() -> bool,
) -> Option<Instant> {
    let waiting = Instant::now();
    loop {
        let first = first_sample();
        if first.is_some() || waiting.elapsed() >= limit || give_up() {
            return first;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
}

/// Whether the recording must stop. Ctrl+C sets the flag, and `minutes stop` leaves a
/// file.
#[cfg(feature = "streaming")]
fn stop_requested(stop_flag: &AtomicBool) -> bool {
    if crate::pid::check_and_clear_sentinel() {
        tracing::info!("stop sentinel detected — stopping dual-source recording");
        // Set the shared flag so everything watching it (screen capture,
        // live sidecar, streams) winds down like on Ctrl+C (#423).
        stop_flag.store(true, Ordering::Relaxed);
    }
    stop_flag.load(Ordering::Relaxed)
}

/// Whole slots between the start of the recording and a microphone that was late.
#[cfg(feature = "streaming")]
fn slots_before(origin: Instant, first_chunk: Instant) -> u64 {
    let late = first_chunk
        .checked_sub(CHUNK_AGE)
        .unwrap_or(first_chunk)
        .saturating_duration_since(origin);
    (late.as_millis() as u64 + 50) / 100
}

/// A device that Windows lists, by its own id.
///
/// cpal's default device is another thing: a virtual one that Windows opens on one of
/// a few worker threads of its own, in the multithreaded COM apartment. The device
/// notifications of cpal run on the same threads. When a device goes away, they leave
/// their thread in a single-threaded apartment. `ActivateAudioInterfaceAsync` then
/// fails with RPC_E_CHANGED_MODE each time that it gets such a thread, and it gets no
/// other after some more changes. That lasted for more than a minute in a real call.
/// A device by id opens on the calling thread, and it has no notifications.
pub(crate) fn listed_device(device: &cpal::Device) -> Option<cpal::Device> {
    use cpal::traits::{DeviceTrait, HostTrait};
    cached_default_host().device_by_id(&device.id().ok()?)
}

/// The microphones that a recording can use.
struct Microphones {
    /// The name that the user chose, or `None` for the system default.
    wanted: Option<String>,
}

impl Microphones {
    fn wanted_device(&self) -> Option<cpal::Device> {
        use cpal::traits::HostTrait;
        match &self.wanted {
            Some(name) => {
                let bare = strip_device_format_suffix(name);
                microphones().find_map(|(device, description)| {
                    let found = description.name();
                    (found == name || found == bare).then_some(device)
                })
            }
            None => {
                let default = cached_default_host().default_input_device()?;
                // Other systems have no virtual default device.
                if cfg!(target_os = "windows") {
                    listed_device(&default)
                } else {
                    Some(default)
                }
            }
        }
    }

    fn preferred(&self) -> Option<cpal::DeviceId> {
        use cpal::traits::DeviceTrait;
        self.wanted_device()?.id().ok()
    }

    /// Any other microphone, with the system default first and then the built-in one.
    fn other_device(&self, index: usize) -> Option<cpal::Device> {
        use cpal::traits::{DeviceTrait, HostTrait};
        let wanted = self.preferred();
        let default = cached_default_host().default_input_device();
        let default = default.and_then(|device| device.id().ok());
        let mut others: Vec<_> = microphones()
            // An aggregate can hold the audio of the call. This process makes one itself.
            .filter(|(_, about)| about.interface_type() != cpal::InterfaceType::Aggregate)
            .filter(|(_, about)| can_stand_in(about.name()))
            .filter_map(|(device, _)| Some((device.id().ok()?, device)))
            .filter(|(id, _)| Some(id) != wanted.as_ref())
            .collect();
        others.sort_by_cached_key(|(id, _)| (Some(id) != default.as_ref(), !is_built_in(id)));
        let index = index.checked_rem(others.len())?;
        Some(others.swap_remove(index).1)
    }

    /// The device for this attempt. Others stand in for a wanted one that keeps failing.
    fn select(&self, attempt: u32) -> Result<cpal::Device, CaptureError> {
        let other = stand_in(attempt, PATIENCE).and_then(|index| self.other_device(index));
        match other.or_else(|| self.wanted_device()) {
            Some(device) => Ok(device),
            // Linux can have the wanted device on another host.
            None if cfg!(target_os = "linux") => {
                select_input_device(cached_default_host(), self.wanted.as_deref())
            }
            None => Err(CaptureError::DeviceNotFound),
        }
    }
}

/// Whether an input can be a person's microphone. A virtual cable is an input as well.
///
/// This refuses less than the list of devices does. Real headsets have "Virtual Surround"
/// or "PULSE" in their names, and a headset that is refused leaves your side silent.
fn can_stand_in(name: &str) -> bool {
    const CABLES: [&str; 6] = [
        "virtual cable",
        "virtual audio",
        "vb-audio",
        "voicemeeter",
        "hi-fi cable",
        "cable output",
    ];
    // Sound servers, which are devices of their own there.
    const LINUX: [&str; 2] = ["pulse", "pipewire"];
    let lower = name.to_lowercase();
    let is_server = cfg!(target_os = "linux") && LINUX.iter().any(|hint| lower.contains(hint));
    let is_cable = CABLES.iter().any(|hint| lower.contains(hint));
    !is_server && !is_cable && !is_system_audio_device_name(name)
}

/// The description of a device. cpal panics when a driver does not answer as it
/// should, and one bad device must not hide the others.
pub(crate) fn describe(device: &cpal::Device) -> Option<cpal::DeviceDescription> {
    use cpal::traits::DeviceTrait;
    let ask = std::panic::AssertUnwindSafe(|| device.description().ok());
    std::panic::catch_unwind(ask).ok()?
}

/// The microphones that work now. None of them is opened. A USB headset is one device
/// for both directions on macOS.
fn microphones() -> impl Iterator<Item = (cpal::Device, cpal::DeviceDescription)> {
    use cpal::traits::HostTrait;
    let devices = cached_default_host().devices().into_iter().flatten();
    devices.filter_map(|device| {
        let description = describe(&device)?;
        (description.direction() != cpal::DeviceDirection::Output).then_some((device, description))
    })
}

/// Whether the microphone belongs to this Mac. A telephone can be in the list as well,
/// and it must not wake up for this.
#[cfg(target_os = "macos")]
fn is_built_in(id: &cpal::DeviceId) -> bool {
    use cidre::core_audio::{DeviceTransportType, System};
    let devices = System::devices().unwrap_or_default();
    devices.iter().any(|device| {
        device.uid().is_ok_and(|uid| uid.to_string() == id.id())
            && device.transport_type() == Ok(DeviceTransportType::BUILT_IN)
    })
}

#[cfg(not(target_os = "macos"))]
fn is_built_in(_: &cpal::DeviceId) -> bool {
    false
}

/// The microphones of a call recording.
#[cfg(feature = "streaming")]
struct CallMicrophones {
    microphones: Microphones,
    /// The call side is placed by the clock, so the microphone must keep to it as well.
    on_clock: bool,
    stop: Arc<AtomicBool>,
}

#[cfg(feature = "streaming")]
impl MicrophoneSource for CallMicrophones {
    type Microphone = AudioStream;

    fn preferred(&self) -> Option<cpal::DeviceId> {
        self.microphones.preferred()
    }

    fn side(&self) -> Side {
        Side::Microphone
    }

    fn open(&self, attempt: u32, origin: Instant) -> Result<AudioStream, CaptureError> {
        let device = self.microphones.select(attempt)?;
        let stream = if self.on_clock {
            AudioStream::start_on_clock(&device, Some(origin))?
        } else {
            AudioStream::start_on(&device)?
        };
        let give_up = || self.stop.load(Ordering::Relaxed) || stream.has_error();
        let heard = if self.on_clock {
            first_sample_time(|| stream.first_audio(), NO_FIRST_AUDIO, give_up).map(drop)
        } else {
            first_chunks(&stream.receiver, NO_FIRST_AUDIO, give_up)
        };
        heard.ok_or_else(|| sent_no_audio(&stream.device_name))?;
        Ok(stream)
    }
}

/// The call side of a recording, and the output device that it began with.
#[cfg(feature = "streaming")]
struct CallSide {
    stream: crate::system_audio_backend::StreamHandle,
    chunks: Receiver<AudioChunk>,
    name: String,
    output: Option<cpal::DeviceId>,
    /// Says whether something plays, for a side that sends nothing while nothing does.
    plays: Option<fn() -> bool>,
    quiet: std::cell::RefCell<Quiet>,
    first_audio: Option<Instant>,
}

/// Finds out why a side sends nothing.
#[cfg(feature = "streaming")]
struct Quiet {
    packets: u64,
    /// When the last packet came.
    since: Instant,
    /// The question goes to the audio system, and that can hang.
    asking: BackgroundOpen<bool>,
    nothing_plays: bool,
}

#[cfg(feature = "streaming")]
impl Quiet {
    fn new() -> Self {
        Self {
            packets: 0,
            since: Instant::now(),
            asking: BackgroundOpen::new(),
            nothing_plays: false,
        }
    }

    fn rests(&mut self, packets: u64, plays: fn() -> bool) -> bool {
        // Audio comes ten times per second or more, so this is no jitter. The answer must
        // be there before `BREAK`, or a sound that ends looks like lost audio.
        const SOON: std::time::Duration = std::time::Duration::from_millis(100);
        // A sound that begins ends the rest by itself. But a tap can break in a pause, and
        // then all that plays until the next answer is lost.
        const LATER: std::time::Duration = std::time::Duration::from_millis(500);
        if packets != self.packets {
            self.packets = packets;
            self.since = Instant::now();
            self.nothing_plays = false;
        }
        let pause = if self.nothing_plays { LATER } else { SOON };
        let ask = (self.since.elapsed() >= SOON).then_some(pause);
        let answer = self
            .asking
            .poll(Instant::now(), ask, |_| move || Ok(plays()));
        if let Some(answer) = answer {
            self.nothing_plays = ask.is_some() && answer.is_ok_and(|plays| !plays);
        }
        self.nothing_plays
    }
}

#[cfg(feature = "streaming")]
impl CallSide {
    fn new(
        stream: crate::system_audio_backend::StreamHandle,
        chunks: Receiver<AudioChunk>,
        plan: &DualCapturePlan,
        output: Option<cpal::DeviceId>,
    ) -> Self {
        let name = stream.route().device_name;
        Self {
            name: name.unwrap_or_else(|| plan.call_device_name.clone()),
            stream,
            chunks,
            plays: plan
                .follows_output()
                .then_some(crate::system_audio_backend::something_plays),
            output,
            quiet: std::cell::RefCell::new(Quiet::new()),
            first_audio: None,
        }
    }
}

#[cfg(feature = "streaming")]
impl Microphone for CallSide {
    fn has_error(&self) -> bool {
        self.stream.has_error()
    }

    fn packets(&self) -> u64 {
        self.stream.packets().unwrap_or_default()
    }

    fn rests(&self) -> bool {
        match (self.stream.packets(), self.plays) {
            // This backend does not count, and it reports its own errors.
            (None, _) => true,
            (Some(packets), Some(plays)) => self.quiet.borrow_mut().rests(packets, plays),
            (Some(_), None) => false,
        }
    }

    fn id(&self) -> Option<&cpal::DeviceId> {
        self.output.as_ref()
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn first_audio(&self) -> Option<Instant> {
        self.first_audio
    }
}

#[cfg(feature = "streaming")]
impl DualCapturePlan {
    /// Whether the call side is all that the Mac plays, and not one device. A tap can
    /// stop when the default output changes, or go on with zeros and no error. So a new
    /// one is opened then, while the old one still records.
    fn follows_output(&self) -> bool {
        self.call_capture_backend == crate::system_audio_backend::CaptureBackendKind::CoreAudioTap
    }

    fn output(&self) -> Option<cpal::DeviceId> {
        use cpal::traits::{DeviceTrait, HostTrait};
        let follows = self.follows_output().then(cached_default_host)?;
        follows.default_output_device()?.id().ok()
    }
}

/// Opens the call side again. WASAPI loopback has a recovery of its own.
#[cfg(feature = "streaming")]
struct CallSource {
    config: Config,
    plan: DualCapturePlan,
    stop: Arc<AtomicBool>,
}

#[cfg(feature = "streaming")]
impl MicrophoneSource for CallSource {
    type Microphone = CallSide;

    fn preferred(&self) -> Option<cpal::DeviceId> {
        self.plan.output()
    }

    fn side(&self) -> Side {
        Side::Call
    }

    fn open(&self, _attempt: u32, origin: Instant) -> Result<CallSide, CaptureError> {
        let output = self.plan.output();
        let mut backend = crate::system_audio_backend::system_audio_backend_for_config(
            &self.config,
            self.plan.call_override.clone(),
        )?;
        let (sink, chunks) = crossbeam_channel::bounded(DUAL_SYSTEM_QUEUE_CAPACITY);
        let mut side = CallSide::new(backend.start_at(sink, origin)?, chunks, &self.plan, output);
        let is_quiet = || side.plays.is_some_and(|plays| !plays());
        let give_up = || self.stop.load(Ordering::Relaxed) || side.has_error() || is_quiet();
        let heard = first_chunks(&side.chunks, START_LIMIT, give_up);
        if heard.is_none() && (side.has_error() || !is_quiet()) {
            return Err(sent_no_audio(&side.name));
        }
        const HEARD: std::time::Duration =
            std::time::Duration::from_millis(JOIN_CHUNKS as u64 * 100);
        side.first_audio = heard.and_then(|()| Instant::now().checked_sub(HEARD));
        Ok(side)
    }
}

/// Opens the microphone of a call again when it fails, while the call side goes on.
/// `origin` is the time of the first sample of the call side.
///
/// The time of silence goes on while a side is away. The user can end the call and switch
/// the headset off, and only the silence stops the recording then. Sound on the side that
/// works still counts, because the guard hears the mix.
///
/// Some drivers of Windows apply the volume first, so a call can be too faint for the guard.
/// While no microphone works, each sound of the call counts there. A tap of macOS records
/// before the volume, so faint noise of an app must not keep a recording open.
#[cfg(feature = "streaming")]
fn keep_microphone<S: MicrophoneSource<Microphone = AudioStream>>(
    recovery: &mut MicrophoneRecovery<S>,
    voice: &mut Option<AudioStream>,
    slots: &mut DualSourceSlots,
    safety_guard: &mut RecordingSafetyGuard,
    origin: Instant,
    now: Instant,
) {
    if let Some(retired) = recovery.poll(voice, origin, now) {
        let origin = voice.as_ref().map(|_| origin);
        slots.change_microphone(retired.as_ref(), origin, crate::streaming::is_mic_muted);
        recovery.close(retired);
    }
    safety_guard.follow(recovery, voice, now);
    if std::mem::take(&mut slots.call_goes_on) {
        safety_guard.extend();
    }
}

/// The same for the call side of a Mac call.
#[cfg(feature = "streaming")]
fn keep_call_side<S: MicrophoneSource<Microphone = CallSide>>(
    recovery: &mut MicrophoneRecovery<S>,
    side: &mut Option<CallSide>,
    slots: &mut DualSourceSlots,
    safety_guard: &mut RecordingSafetyGuard,
    origin: Instant,
    now: Instant,
) {
    if let Some(retired) = recovery.poll(side, origin, now) {
        slots.change_call_side(retired.as_ref());
        recovery.close(retired);
    }
    safety_guard.follow(recovery, side, now);
}

#[cfg(feature = "streaming")]
fn log_lost_audio_of_a_call(
    slots: &mut DualSourceSlots,
    voice: &Option<AudioStream>,
    microphone: &MicrophoneRecovery<CallMicrophones>,
    call_side: &MicrophoneRecovery<CallSource>,
) {
    let voice = voice.iter().flat_map(AudioStream::take_lost);
    let voice = slots.voice.lost.drain(..).chain(voice);
    voice.for_each(|lost| microphone.log_silence(lost));
    let call = slots.system.lost.drain(..);
    call.for_each(|lost| call_side.log_silence(lost));
}

/// Say it in the terminal, in the trace, and in the log file. The desktop app has
/// only the log file.
pub(crate) fn report_capture(level: &str, step: &str, message: &str) {
    eprintln!("[minutes] {message}");
    match level {
        "info" => tracing::info!("{message}"),
        "warn" => tracing::warn!("{message}"),
        _ => tracing::error!("{message}"),
    }
    crate::logging::append_log(&serde_json::json!({
        "ts": chrono::Local::now().to_rfc3339(),
        "level": level,
        "step": step,
        "message": message,
    }))
    .ok();
}

/// Whether the call side of a finished recording holds nothing at all.
#[cfg(feature = "streaming")]
fn call_side_is_empty(
    source: &str,
    call_backend: crate::system_audio_backend::CaptureBackendKind,
    content: &StemContent,
) -> bool {
    source == "system"
        && call_backend == crate::system_audio_backend::CaptureBackendKind::WasapiLoopback
        && content.written > 0
        && content.nonzero == 0
}

#[cfg(feature = "streaming")]
fn record_to_wav_dual_source(
    output_path: &Path,
    stop_flag: Arc<AtomicBool>,
    config: &Config,
    plan: DualCapturePlan,
    started_context: Option<RecordingStartedContext>,
    partial_publisher: Option<crate::live_partials::LivePartialPublisher>,
) -> Result<(), CaptureError> {
    crate::pid::check_and_clear_sentinel();
    // Refresh the in-process mic-mute flag from the sentinel. The CLI
    // `--mute-mic` flag writes the sentinel before getting here, and the
    // loop below keeps re-reading it so Tauri/CLI toggles made during the
    // recording take effect.
    crate::streaming::refresh_mic_mute_from_sentinel();

    let mut writers = DualCaptureWriters::new(output_path)?;
    AUDIO_LEVEL.store(0, Ordering::Relaxed);

    let (live_tx, sidecar_handle) = start_live_sidecar_with_source(
        config,
        &stop_flag,
        partial_publisher,
        crate::live_audio_coverage::AudioSource::Mixed,
    );

    // Screen context is an independent evidence lane. Start it before opening
    // either audio stream so a slow or blocked microphone/system-audio setup
    // cannot leave an opted-in session falsely reporting `off`.
    let screen_context_session_id = started_context
        .as_ref()
        .and_then(|context| context.session_id.clone());
    let _screen_handle = start_screen_capture_if_enabled(
        config,
        output_path,
        &stop_flag,
        screen_context_session_id.as_deref(),
    );

    // WASAPI loopback places the call side by the clock, so the voice side must keep
    // to the clock as well. The other backends count samples on both sides.
    let on_clock = plan.call_capture_backend
        == crate::system_audio_backend::CaptureBackendKind::WasapiLoopback;
    let mut voice_stream = Some(if on_clock {
        let host = cached_default_host();
        let device = select_input_device(host, plan.voice_override.as_deref())?;
        let device = listed_device(&device).ok_or(CaptureError::DeviceNotFound)?;
        AudioStream::start_on_clock(&device, None)?
    } else {
        AudioStream::start(plan.voice_override.as_deref())?
    });
    let (system_tx, system_rx) = crossbeam_channel::bounded(DUAL_SYSTEM_QUEUE_CAPACITY);
    let mut system_backend = crate::system_audio_backend::system_audio_backend_for_config(
        config,
        plan.call_override.clone(),
    )?;
    let mut slots = DualSourceSlots {
        counts_sleep: cfg!(target_os = "windows"),
        ..Default::default()
    };
    let output = plan.output();
    // The time of the first sample of the call side.
    let mut system_origin = Instant::now();
    let system_stream = if on_clock {
        // The voice stem begins with the first sample that the microphone delivers,
        // so the call side begins at that same moment.
        let voice = voice_stream.as_ref().expect("voice stream");
        let give_up = || stop_requested(&stop_flag) || voice.has_error();
        first_sample_time(|| voice.first_audio(), START_LIMIT, give_up);
        // A microphone that starts after this moment joins the call side.
        let now = Instant::now();
        voice.join(now);
        if voice.first_audio().is_none() && !stop_flag.load(Ordering::Relaxed) {
            report_capture(
                "warn",
                "microphone_late",
                "The microphone is slow to start. The call side is recorded already, and the microphone joins at the right time.",
            );
        }
        system_origin = voice.first_audio().unwrap_or(now);
        slots.clock_origin = Some(system_origin);
        system_backend.start_at(system_tx, system_origin)?
    } else {
        let stream = system_backend.start(system_tx)?;
        slots.by_time = Some(Instant::now());
        stream
    };
    let mut call_side = Some(CallSide::new(system_stream, system_rx, &plan, output));
    let system_device_name = call_side.as_ref().expect("call side").name.clone();

    eprintln!(
        "[minutes] Using voice input device: {}",
        voice_stream.as_ref().expect("voice stream").device_name
    );
    eprintln!(
        "[minutes] Using system audio device: {}",
        system_device_name
    );
    tracing::info!(
        voice = %voice_stream.as_ref().expect("voice stream").device_name,
        system = %system_device_name,
        "using dual-source audio input devices"
    );
    emit_recording_started(started_context);

    let preflight_intent = config
        .recording
        .auto_call_intent
        .then(|| detect_active_call_app(config).map(|_| RecordingIntent::Call))
        .flatten();
    let mut safety_guard = RecordingSafetyGuard::new(&config.recording, output_path);
    if let Some(intent) = preflight_intent {
        safety_guard = safety_guard.with_intent(intent);
    }
    let mut call_app = CallAppWatch::new();

    let call_microphones = CallMicrophones {
        microphones: Microphones {
            wanted: plan.voice_override.clone(),
        },
        on_clock,
        stop: Arc::clone(&stop_flag),
    };
    let mut microphone = MicrophoneRecovery::new(call_microphones, Instant::now());
    let call_source = CallSource {
        config: config.clone(),
        plan: plan.clone(),
        stop: Arc::clone(&stop_flag),
    };
    let mut call_recovery = MicrophoneRecovery::new(call_source, Instant::now());
    // Mixer stats for diagnosing dual-source issues
    let mut slot_stats = DualSlotStats::default();
    let mut peak_level: u32 = 0;
    let mut mic_silence = crate::mic_silence::MicSilenceDetector::for_config(&config.recording);
    let _mic_silence_guard = crate::mic_silence::LiveMicSilenceGuard::new();
    let mic_device_label = plan.voice_override.clone();

    loop {
        if stop_requested(&stop_flag) {
            break;
        }

        if check_and_clear_extend_sentinel() {
            tracing::info!("extend sentinel detected — resetting safety timers");
            safety_guard.extend();
        }

        // Sync mute state from sentinel so CLI/Tauri toggles made in
        // another process are picked up by this recording loop.
        crate::streaming::refresh_mic_mute_from_sentinel();

        let call_app_active = call_app.is_active(&safety_guard, config);
        let current_level = audio_level();
        if let Some(event) = mic_silence.as_mut().and_then(|detector| {
            detector.observe(
                Instant::now(),
                writers
                    .source_levels
                    .mic_sample(crate::streaming::is_mic_muted()),
            )
        }) {
            match event {
                crate::mic_silence::MicSilenceEvent::Alert(alert) => {
                    let title = crate::mic_silence::alert_title(alert.kind);
                    let detail =
                        crate::mic_silence::alert_body(alert.kind, mic_device_label.as_deref());
                    tracing::warn!(
                        kind = alert.kind.as_str(),
                        silent_secs = alert.silent_secs,
                        "{title}: {detail}"
                    );
                    crate::mic_silence::set_live_mic_silence(Some(
                        crate::mic_silence::LiveMicSilenceAlert {
                            kind: alert.kind.as_str().to_string(),
                            title: title.to_string(),
                            detail: detail.clone(),
                            silent_secs: alert.silent_secs,
                            device: mic_device_label.clone(),
                        },
                    ));
                    send_silence_notification_msg(&format!("{title}: {detail}"));
                }
                crate::mic_silence::MicSilenceEvent::Recovered => {
                    tracing::info!("microphone audio recovered after silence warning");
                    crate::mic_silence::set_live_mic_silence(None);
                }
            }
        }
        match safety_guard.check(current_level, call_app_active) {
            SafetyAction::None => {}
            SafetyAction::Nudge(msg) => {
                tracing::info!("{}", msg);
                send_silence_notification_msg(&msg);
            }
            SafetyAction::Warning(msg) => {
                tracing::warn!("{}", msg);
                send_silence_notification_msg(&msg);
            }
            SafetyAction::Stop(reason, msg) => {
                tracing::warn!(reason = ?reason, "{}", msg);
                send_silence_notification_msg(&msg);
                break;
            }
        }

        // One side can fail while the other works. The side that works does not notice,
        // and the other one is opened again.
        let origin = call_side.as_ref().and_then(|side| side.stream.origin());
        system_origin = origin.unwrap_or(system_origin);
        keep_microphone(
            &mut microphone,
            &mut voice_stream,
            &mut slots,
            &mut safety_guard,
            system_origin,
            Instant::now(),
        );
        if !on_clock {
            keep_call_side(
                &mut call_recovery,
                &mut call_side,
                &mut slots,
                &mut safety_guard,
                system_origin,
                Instant::now(),
            );
        } else if call_side.as_ref().is_some_and(Microphone::has_error) {
            // The capture thread died. Both sides number their chunks from zero, so
            // they start together.
            let retired = voice_stream.take();
            slots.change_microphone(retired.as_ref(), None, crate::streaming::is_mic_muted);
            microphone.close(retired);
            let retired_side = call_side.take().expect("call side");
            let retired = retired_side.chunks.clone();
            call_recovery.close(retired_side);
            let (system_tx, system_rx) = slots.begin_next_generation(
                crossbeam_channel::never(),
                retired,
                crate::streaming::is_mic_muted,
            );
            system_origin = Instant::now();
            match system_backend.start_at(system_tx, system_origin) {
                Ok(stream) => call_side = Some(CallSide::new(stream, system_rx, &plan, None)),
                Err(error) => {
                    report_capture(
                        "error",
                        "call_capture_stopped",
                        &format!("The recording stops, because call capture cannot be started again: {error}"),
                    );
                    break;
                }
            }
        }

        let voice_rx = voice_stream
            .as_ref()
            .map_or_else(crossbeam_channel::never, |stream| stream.receiver.clone());
        let system_rx = call_side
            .as_ref()
            .map_or_else(crossbeam_channel::never, |side| side.chunks.clone());

        // Drain all available chunks from both channels before flushing.
        // The old code used select! to grab ONE chunk per iteration, which
        // on slower machines meant one source got flushed before the other
        // source's chunk for that same slot arrived. (#118)
        // If nothing was available, block briefly for the next chunk
        if !slots.drain(&voice_rx, &system_rx, crate::streaming::is_mic_muted) {
            crossbeam_channel::select! {
                recv(voice_rx) -> chunk => {
                    if let Ok(chunk) = chunk {
                        slots.queue_voice(chunk, crate::streaming::is_mic_muted());
                    }
                }
                recv(system_rx) -> chunk => {
                    if let Ok(chunk) = chunk {
                        slots.queue_system(chunk);
                    }
                }
                default(std::time::Duration::from_millis(50)) => {}
            }
        }

        // Track peak audio level (actual peak, not just last value)
        let current_level = audio_level();
        if current_level > peak_level {
            peak_level = current_level;
        }

        let complete = slots.complete_slot(Instant::now(), false);
        slots.flush_through(complete, &mut writers, &live_tx, &mut slot_stats)?;
        log_lost_audio_of_a_call(&mut slots, &voice_stream, &microphone, &call_recovery);
    }

    if let Some(voice) = voice_stream.as_ref().filter(|_| on_clock) {
        // This is the last read.
        slots.end_microphone(voice, crate::streaming::is_mic_muted);
    }

    // Final flush: write any remaining slots (pad with silence for missing sources)
    let complete = slots.complete_slot(Instant::now(), true);
    slots.flush_through(complete, &mut writers, &live_tx, &mut slot_stats)?;
    log_lost_audio_of_a_call(&mut slots, &voice_stream, &microphone, &call_recovery);

    // Stop optional recognition before publication. Keep OS teardown after
    // mixed WAV/stem sealing, just as in the single-source capture path.
    stop_flag.store(true, Ordering::Release);

    // Clear mute state so the next recording starts fresh.
    crate::streaming::clear_mic_mute_for_new_recording();

    let sidecar_drops = SIDECAR_DROPS.swap(0, Ordering::Relaxed);
    if sidecar_drops > 0 {
        tracing::warn!(
            dropped_chunks = sidecar_drops,
            "live transcript sidecar: chunks dropped (sidecar channel full, transcript may have gaps)"
        );
        // Persist as well: the desktop app has no tracing subscriber.
        crate::logging::append_log(&serde_json::json!({
            "ts": chrono::Local::now().to_rfc3339(),
            "level": "warn",
            "step": "live_sidecar_chunks_dropped",
            "file": "",
            "message": "live transcript sidecar dropped audio chunks because it could not keep up; the live transcript may have gaps (the recording is unaffected)",
            "extra": {"dropped_chunks": sidecar_drops},
        }))
        .ok();
    }

    let finalized = writers.finalize();
    retire_capture_resource(voice_stream.take());
    retire_capture_resource(call_side.take());
    let (total_samples, stem_contents) = finalized?;

    // Say it here, while the audio still exists. The #792 reporter lost three
    // of four meetings in a day to a stem that was ~10% nonzero: the recording
    // finished, the file looked plausible, and the only signal was a decode
    // budget error hours later in another subsystem, about audio that was by
    // then unrecoverable.
    for (source, content) in stem_contents {
        if call_side_is_empty(source, plan.call_capture_backend, &content) {
            report_capture(
                "warn",
                "system_audio_never_heard",
                "WARNING: the call side of this recording is completely silent. Windows played nothing on the default output or on the default communications device. If you heard the other side, the call app plays on another device: choose the default device in its audio settings.",
            );
        }
        if content.looks_zero_stuffed() && zeros_mean_corruption(source, plan.call_capture_backend)
        {
            let percent = content.nonzero_ratio().unwrap_or(0.0) * 100.0;
            eprintln!(
                "[minutes] WARNING: the {source} stem is {percent:.1}% audio and the rest exact silence. That is the signature of a corrupted capture, not a quiet room. Keep the recording and report it."
            );
            tracing::error!(
                source,
                nonzero_percent = percent,
                written_samples = content.written,
                "stem finalized mostly zero-valued, which indicates capture corruption"
            );
        }
    }
    let duration_secs = total_samples as f64 / 16000.0;
    let total_slots = slot_stats.both + slot_stats.voice_only + slot_stats.system_only;

    drop(live_tx);
    if let Some(handle) = sidecar_handle {
        handle.join().ok();
    }
    // The disabled state has no sidecar thread to clear it; mirror the single-source path.
    #[cfg(feature = "whisper")]
    crate::live_transcript::clear_status_file();

    eprintln!(
        "[minutes] Captured {} mixed samples ({:.1}s), peak audio level: {}",
        total_samples, duration_secs, peak_level
    );
    if total_slots > 0 {
        let pct_both = (slot_stats.both as f64 / total_slots as f64 * 100.0) as u64;
        eprintln!(
            "[minutes] Mixer stats: {} slots total, {}% with both sources ({} both, {} voice-only, {} system-only)",
            total_slots, pct_both, slot_stats.both, slot_stats.voice_only, slot_stats.system_only
        );
        tracing::info!(
            total_slots,
            slots_both = slot_stats.both,
            slots_voice_only = slot_stats.voice_only,
            slots_system_only = slot_stats.system_only,
            pct_both,
            "dual-source mixer stats"
        );

        // A source that stops delivering is written as silence, slot after
        // slot, and the stem comes out the right length and completely empty.
        // Every failure in issue #792 reached the user as either nothing at
        // all or a transcript full of hallucinated sound effects, so say it
        // here, where it is measured rather than guessed at later.
        for (source, seconds) in slot_stats.faults() {
            eprintln!(
                "[minutes] WARNING: the {source} source stopped delivering audio for {seconds:.0}s during this recording. That part of the {source} stem is silence, not quiet audio."
            );
            tracing::warn!(
                source,
                longest_gap_secs = seconds,
                "a capture source stopped delivering audio mid-recording"
            );
        }
    }

    // Silence alone is no recording.
    if total_samples == 0 || slots.last_slot().is_none() {
        return Err(CaptureError::EmptyRecording);
    }

    Ok(())
}

/// Start recording audio from the default input device.
/// Blocks until `stop_flag` is set to true (via signal handler) or a stop
/// sentinel file is detected (from `minutes stop`).
/// Writes raw PCM to a WAV file at the given path.
/// If screen context is enabled, also captures periodic screenshots.
/// Automatically reconnects if the audio device changes mid-recording.
pub fn record_to_wav(
    output_path: &Path,
    stop_flag: Arc<AtomicBool>,
    config: &Config,
) -> Result<(), CaptureError> {
    record_to_wav_with_lifecycle(output_path, stop_flag, config, None)
}

/// Capture an ephemeral, bounded mono 16 kHz microphone clip directly in RAM.
///
/// Designed for Voice Studio enrollment & verification:
/// - Writes zero raw audio files to disk (crash/SIGKILL leaves nothing behind).
/// - Never starts a live sidecar, mutates `live-transcript.jsonl`, or checks
///   recording stop sentinels.
/// - Still streams live RMS levels through [`audio_level`] for the UI meter.
pub fn record_ephemeral_mic_16khz(
    stop_flag: Arc<AtomicBool>,
    config: &Config,
    max_secs: u64,
) -> Result<Vec<f32>, CaptureError> {
    let host = cached_default_host();
    let voice_override = normalize_source_name(
        config
            .recording
            .sources
            .as_ref()
            .and_then(|sources| sources.voice.as_deref()),
    )
    .or_else(|| normalize_source_name(config.recording.device.as_deref()));
    let device = select_input_device(host, voice_override.as_deref())?;

    let max_samples = (max_secs.clamp(1, 60) as usize).saturating_add(1) * 16_000;
    let buffer: Arc<std::sync::Mutex<Vec<f32>>> = Arc::new(std::sync::Mutex::new(
        Vec::with_capacity(max_samples.min(16_000 * 16)),
    ));
    let err_flag = Arc::new(AtomicBool::new(false));

    let buf_cb = Arc::clone(&buffer);
    let stop_cb = Arc::clone(&stop_flag);
    let mut level_accum: f64 = 0.0;
    let mut level_count: u32 = 0;
    let level_interval: u32 = 1600;

    AUDIO_LEVEL.store(0, Ordering::Relaxed);
    let (stream, _device_name, _stream_config) = crate::resample::build_resampled_input_stream(
        &device,
        &stop_flag,
        &err_flag,
        move |resampled: &[f32]| {
            for &sample in resampled {
                level_accum += (sample as f64) * (sample as f64);
                level_count += 1;
                if level_count >= level_interval {
                    let rms = (level_accum / level_count as f64).sqrt();
                    let level = (rms * 2000.0).min(100.0) as u32;
                    AUDIO_LEVEL.store(level, Ordering::Relaxed);
                    level_accum = 0.0;
                    level_count = 0;
                }
            }
            if let Ok(mut guard) = buf_cb.lock() {
                let remaining = max_samples.saturating_sub(guard.len());
                if remaining > 0 {
                    let take = remaining.min(resampled.len());
                    guard.extend_from_slice(&resampled[..take]);
                }
                if guard.len() >= max_samples {
                    stop_cb.store(true, Ordering::Release);
                }
            }
        },
    )?;

    while !stop_flag.load(Ordering::Acquire) && !err_flag.load(Ordering::Acquire) {
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    drop(stream);
    AUDIO_LEVEL.store(0, Ordering::Relaxed);

    if err_flag.load(Ordering::Acquire) {
        return Err(CaptureError::Io(std::io::Error::other(
            "microphone stream interrupted during ephemeral voice capture",
        )));
    }

    let samples = buffer
        .lock()
        .map(|mut guard| std::mem::take(&mut *guard))
        .unwrap_or_default();
    Ok(samples)
}

pub fn record_to_wav_with_lifecycle(
    output_path: &Path,
    stop_flag: Arc<AtomicBool>,
    config: &Config,
    started_context: Option<RecordingStartedContext>,
) -> Result<(), CaptureError> {
    if INPUT_SHUTDOWNS.load(Ordering::Acquire) != 0 {
        return Err(CaptureError::CaptureOwnerBusy);
    }
    let capture_plan = resolve_capture_plan(config)?;
    // The capture owner exposes finalized evidence plus one replaceable,
    // in-memory current-speech draft over a transient local relay. The draft
    // producer is bounded and optional; relay failure disables drafts without
    // changing capture or the durable transcript path.
    let relay_epoch = chrono::Utc::now().timestamp_millis().unsigned_abs().max(1);
    // No sidecar means no partial producer, so the relay advertises final-only evidence.
    let (mut recording_partial_publisher, recording_partial_subscriber) =
        if cfg!(all(feature = "whisper", feature = "streaming"))
            && config.live_transcript.recording_sidecar
        {
            let (publisher, subscriber) = crate::live_partials::channel_with_source(
                relay_epoch,
                crate::live_partials::DEFAULT_PARTIAL_CHANNEL_CAPACITY,
                "recording-sidecar",
            );
            (Some(publisher), Some(subscriber))
        } else {
            (None, None)
        };
    let relay_evidence_mode = if recording_partial_subscriber.is_some() {
        crate::copilot::CopilotEvidenceMode::CaptureRelayPartials
    } else {
        crate::copilot::CopilotEvidenceMode::FinalOnly
    };
    let _capture_relay = match crate::copilot::CaptureRelayServer::start(
        relay_evidence_mode,
        recording_partial_subscriber,
    ) {
        Ok(relay) => Some(relay),
        Err(crate::copilot::CaptureRelayError::AlreadyOwned(owner_pid)) => {
            eprintln!(
                "[minutes] Another Minutes process (PID {owner_pid}) already owns capture. This process did not open a second microphone."
            );
            return Err(CaptureError::AlreadyRecording(owner_pid));
        }
        Err(crate::copilot::CaptureRelayError::OwnershipBusy) => {
            eprintln!(
                "[minutes] Another Minutes process is starting or stopping capture. This process did not open a second microphone."
            );
            return Err(CaptureError::CaptureOwnerBusy);
        }
        Err(error) => {
            recording_partial_publisher = None;
            eprintln!(
                "[minutes] Live coaching attachment is unavailable for this recording: {error}. Recording continues; Minutes will not let another process silently open a second microphone."
            );
            tracing::warn!(error = %error, "capture attachment relay unavailable");
            None
        }
    };
    #[cfg(feature = "streaming")]
    if let CapturePlan::Dual(plan) = capture_plan.clone() {
        return record_to_wav_dual_source(
            output_path,
            stop_flag,
            config,
            plan,
            started_context,
            recording_partial_publisher,
        );
    }

    // Clear any stale stop sentinel from a previous session
    crate::pid::check_and_clear_sentinel();
    // Single-source recording has no gate (muting a mic-only stream just
    // produces silence, not a useful outcome), but we clear any stale
    // mute sentinel so it doesn't leak into the next dual-source session.
    #[cfg(feature = "streaming")]
    crate::streaming::clear_mic_mute_for_new_recording();

    let host = cached_default_host();
    let device_override = match &capture_plan {
        CapturePlan::Single(plan) => plan.device_override.as_deref(),
        #[cfg(feature = "streaming")]
        CapturePlan::Dual(_) => None,
    };
    let mut device = select_input_device(host, device_override)?;
    if cfg!(target_os = "windows") {
        device = listed_device(&device).ok_or(CaptureError::DeviceNotFound)?;
    }

    let device_name = cpal::traits::DeviceTrait::description(&device)
        .map_or_else(|_| "unknown".to_string(), |d| d.name().to_string());
    eprintln!("[minutes] Using input device: {}", device_name);
    tracing::info!(device = %device_name, "using audio input device");

    // Create WAV writer — always write as 16kHz mono 16-bit for whisper
    if let Some(parent) = output_path.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let writer = create_wav_writer(output_path)?;

    let sample_count = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let storage_failed = Arc::new(AtomicBool::new(false));

    // Reset audio level
    AUDIO_LEVEL.store(0, Ordering::Relaxed);

    // Start live transcript sidecar — streams real-time transcription to JSONL
    // so agents can see what's being discussed during the recording.
    let (live_tx, sidecar_handle) =
        start_live_sidecar(config, &stop_flag, recording_partial_publisher);
    let mut writer_pump = CaptureWriterPump::start(
        writer,
        Arc::clone(&sample_count),
        Arc::clone(&storage_failed),
        live_tx.clone(),
    );

    // Screen context is independent of microphone readiness. Start it before
    // building the audio stream so permission prompts or a slow device cannot
    // strand the observed state at `off` after the recording session starts.
    let screen_context_session_id = started_context
        .as_ref()
        .and_then(|context| context.session_id.clone());
    let _screen_handle = start_screen_capture_if_enabled(
        config,
        output_path,
        &stop_flag,
        screen_context_session_id.as_deref(),
    );

    // Build the initial stream. It is `None` while no microphone works.
    let initial_input = build_capture_stream(&device, &writer_pump.queue, &stop_flag, true);
    let mut input = Some(match initial_input {
        Ok(input) => input,
        Err(error) => {
            // Sidecars may already be running. Retire them even when the
            // microphone cannot start. Propagate pending finalization rather
            // than hiding it behind a device error that permits temp cleanup.
            stop_flag.store(true, Ordering::Release);
            writer_pump.finish()?;
            return Err(error);
        }
    });
    tracing::info!("audio capture started");
    emit_recording_started(started_context);

    // Opens a microphone again when it goes away, or when a better one is there. A
    // device that the user pinned stays the wanted one, whatever the default is.
    let only_microphones = OnlyMicrophones {
        microphones: Microphones {
            wanted: device_override.map(str::to_string),
        },
        queue: Arc::clone(&writer_pump.queue),
        stop: Arc::clone(&stop_flag),
    };
    let mut recovery = MicrophoneRecovery::new(only_microphones, Instant::now());
    let mut current_device_name = device_name;

    // Safety guard for auto-stop on silence, time cap, disk space
    let preflight_intent = config
        .recording
        .auto_call_intent
        .then(|| detect_active_call_app(config).map(|_| RecordingIntent::Call))
        .flatten();
    let mut safety_guard = RecordingSafetyGuard::new(&config.recording, output_path);
    if let Some(intent) = preflight_intent {
        safety_guard = safety_guard.with_intent(intent);
    }
    let mut call_app = CallAppWatch::new();
    let mut peak_level = 0;
    let mut mic_silence = crate::mic_silence::MicSilenceDetector::for_config(&config.recording);
    let _mic_silence_guard = crate::mic_silence::LiveMicSilenceGuard::new();

    // Wait for stop signal (Ctrl+C sets stop_flag, `minutes stop` writes sentinel)
    while !stop_flag.load(Ordering::Relaxed) {
        std::thread::sleep(std::time::Duration::from_millis(100));

        if crate::pid::check_and_clear_sentinel() {
            tracing::info!("stop sentinel detected — stopping recording");
            // Set the shared flag so everything watching it (screen capture,
            // live sidecar, streams) winds down like on Ctrl+C (#423).
            stop_flag.store(true, Ordering::Relaxed);
            break;
        }

        if storage_failed.load(Ordering::Acquire)
            || writer_pump.queue.overrun.load(Ordering::Acquire)
        {
            tracing::error!("recording storage failed; preserving the audio written so far");
            send_silence_notification_msg("Recording stopped because audio could not be saved. The partial recording has been preserved.");
            break;
        }

        // Check for extend sentinel from CLI `minutes extend`
        if check_and_clear_extend_sentinel() {
            tracing::info!("extend sentinel detected — resetting safety timers");
            safety_guard.extend();
        }

        // Safety guard check (silence, time cap, disk space)
        let call_app_active = call_app.is_active(&safety_guard, config);
        let current_level = audio_level();
        peak_level = peak_level.max(current_level);
        #[cfg(feature = "streaming")]
        let mic_muted = crate::streaming::is_mic_muted();
        #[cfg(not(feature = "streaming"))]
        let mic_muted = false;
        if let Some(event) = mic_silence.as_mut().and_then(|detector| {
            detector.observe(
                Instant::now(),
                crate::mic_silence::MicLevelSample {
                    mic_level: current_level,
                    mic_muted,
                    remote_audio_active: false,
                },
            )
        }) {
            match event {
                crate::mic_silence::MicSilenceEvent::Alert(alert) => {
                    let title = crate::mic_silence::alert_title(alert.kind);
                    let detail = crate::mic_silence::alert_body(
                        alert.kind,
                        Some(current_device_name.as_str()),
                    );
                    tracing::warn!(
                        kind = alert.kind.as_str(),
                        silent_secs = alert.silent_secs,
                        "{title}: {detail}"
                    );
                    crate::mic_silence::set_live_mic_silence(Some(
                        crate::mic_silence::LiveMicSilenceAlert {
                            kind: alert.kind.as_str().to_string(),
                            title: title.to_string(),
                            detail: detail.clone(),
                            silent_secs: alert.silent_secs,
                            device: Some(current_device_name.clone()),
                        },
                    ));
                    send_silence_notification_msg(&format!("{title}: {detail}"));
                }
                crate::mic_silence::MicSilenceEvent::Recovered => {
                    tracing::info!("microphone audio recovered after silence warning");
                    crate::mic_silence::set_live_mic_silence(None);
                }
            }
        }
        match safety_guard.check(current_level, call_app_active) {
            SafetyAction::None => {}
            SafetyAction::Nudge(msg) => {
                tracing::info!("{}", msg);
                send_silence_notification_msg(&msg);
            }
            SafetyAction::Warning(msg) => {
                tracing::warn!("{}", msg);
                send_silence_notification_msg(&msg);
            }
            SafetyAction::Stop(reason, msg) => {
                tracing::warn!(reason = ?reason, "{}", msg);
                send_silence_notification_msg(&msg);
                break;
            }
        }

        let queue = &writer_pump.queue;
        let now = Instant::now();
        if follow_microphones(&mut recovery, &mut input, queue, &mut safety_guard, now) {
            let name = input.as_ref().map(|input| input.name.clone());
            if let Some(name) = name.filter(|name| *name != current_device_name) {
                let old_name = std::mem::replace(&mut current_device_name, name);
                send_device_change_notification(&old_name, &current_device_name);

                // Log event for agent reactivity
                crate::events::append_event(crate::events::MinutesEvent::DeviceChanged {
                    old_device: old_name,
                    new_device: current_device_name.clone(),
                });
            }
        }
    }

    // Stop and finalize. Report any final overloads outside the audio callback.
    if let Some(input) = &input {
        input.diagnostics.report_pending();
    } else {
        let queue = &writer_pump.queue;
        queue.fill_until(queue.started, Instant::now());
    }
    // Stop callbacks before closing the writer queue. Seal the WAV before
    // touching OS teardown, which can block inside a driver.
    stop_flag.store(true, Ordering::Release);
    let has_audio = writer_pump.queue.has_audio();
    let finalized = writer_pump.finish();
    log_lost_audio(&recovery, &writer_pump.queue);
    retire_capture_resource(input);
    finalized?;
    let total_samples = sample_count.load(Ordering::Relaxed);
    let duration_secs = total_samples as f64 / 16000.0;
    tracing::info!(
        samples = total_samples,
        duration_secs = format!("{:.1}", duration_secs),
        "audio capture stopped"
    );

    // The supervised writer has already finalized its exact WAV handle.
    drop(live_tx);
    if let Some(handle) = sidecar_handle {
        handle.join().ok();
    }
    #[cfg(all(feature = "whisper", feature = "streaming"))]
    crate::live_transcript::clear_status_file();
    let sidecar_drops = SIDECAR_DROPS.swap(0, Ordering::Relaxed);
    if sidecar_drops > 0 {
        tracing::warn!(
            dropped_chunks = sidecar_drops,
            "live sidecar: audio chunks dropped (transcript may have gaps)"
        );
    }

    eprintln!(
        "[minutes] Captured {} samples ({:.1}s), peak audio level during recording: {}",
        total_samples, duration_secs, peak_level
    );

    if storage_failed.load(Ordering::Acquire) || writer_pump.queue.overrun.load(Ordering::Acquire) {
        return Err(CaptureError::Io(std::io::Error::other(
            "recording storage failed; partial audio preserved",
        )));
    }
    if total_samples == 0 || !has_audio {
        return Err(CaptureError::EmptyRecording);
    }

    Ok(())
}

fn emit_recording_started(started_context: Option<RecordingStartedContext>) {
    if let Some(context) = started_context {
        crate::events::append_event(crate::events::recording_started_event(
            context.session_id,
            context.source,
            context.capabilities,
        ));
    }
}

/// Start screen-context capture for a recording when enabled in config.
/// Returns None (and reports the failure) when the Screen Recording
/// permission probe fails; recording continues without screenshots.
pub fn start_screen_capture_if_enabled(
    config: &crate::config::Config,
    output_path: &Path,
    stop_flag: &Arc<AtomicBool>,
    context_session_id: Option<&str>,
) -> Option<crate::screen::ScreenCaptureHandle> {
    if let Some(session_id) = context_session_id {
        match crate::context_store::initialize_screen_context(
            session_id,
            config.screen_context.enabled,
            config.screen_context.interval_secs,
            config.screen_context.keep_after_summary,
        ) {
            Ok(status) => {
                crate::screen::write_current_session_status(&status).ok();
            }
            Err(error) => {
                tracing::warn!(session_id, error = %error, "failed to initialize screen context state");
            }
        }
    }

    if !config.screen_context.enabled {
        return None;
    }

    if !crate::screen::check_screen_permission() {
        if let Some(session_id) = context_session_id {
            if let Ok(status) = crate::context_store::mark_screen_context_unavailable(
                session_id,
                "Screen Recording permission is unavailable",
            ) {
                crate::screen::write_current_session_status(&status).ok();
            }
        }
        report_screen_permission_failure(output_path);
        return None;
    }

    let screen_dir = crate::screen::screens_dir_for(output_path);
    let event_sink = context_session_id.map(|session_id| {
        let session_id = session_id.to_string();
        std::sync::Arc::new(move |event| {
            let update = match event {
                crate::screen::ScreenCaptureEvent::Captured {
                    path,
                    observed_at,
                    capture_index,
                    elapsed_seconds,
                    byte_size,
                } => crate::context_store::record_screen_capture_success(
                    &session_id,
                    &path,
                    observed_at,
                    capture_index,
                    elapsed_seconds,
                    byte_size,
                ),
                crate::screen::ScreenCaptureEvent::Failed { observed_at, error } => {
                    crate::context_store::record_screen_capture_failure(
                        &session_id,
                        observed_at,
                        &error,
                    )
                }
                crate::screen::ScreenCaptureEvent::Stopped { observed_at } => {
                    crate::context_store::mark_screen_context_stopped(&session_id, observed_at)
                }
            };
            match update {
                Ok(status) => {
                    crate::screen::write_current_session_status(&status).ok();
                }
                Err(error) => {
                    tracing::warn!(session_id, error = %error, "failed to persist screen capture event");
                }
            }
        }) as crate::screen::ScreenCaptureEventSink
    });
    match crate::screen::start_capture_with_events(
        &screen_dir,
        std::time::Duration::from_secs(config.screen_context.interval_secs.max(1)),
        Arc::clone(stop_flag),
        event_sink,
    ) {
        Ok(handle) => {
            if let Some(session_id) = context_session_id {
                match crate::context_store::mark_screen_context_waiting(session_id, &screen_dir) {
                    Ok(status) => {
                        crate::screen::write_current_session_status(&status).ok();
                    }
                    Err(error) => {
                        tracing::warn!(session_id, error = %error, "failed to link screen capture directory");
                    }
                }
            }
            eprintln!(
                "[minutes] Screen context capture enabled (every {}s)",
                config.screen_context.interval_secs
            );
            Some(handle)
        }
        Err(e) => {
            if let Some(session_id) = context_session_id {
                if let Ok(status) = crate::context_store::record_screen_capture_failure(
                    session_id,
                    chrono::Local::now(),
                    &e.to_string(),
                ) {
                    crate::screen::write_current_session_status(&status).ok();
                }
            }
            tracing::warn!(
                "screen capture init failed: {} — continuing without screen context",
                e
            );
            None
        }
    }
}

/// Surface a failed Screen Recording permission probe at recording start.
/// stderr is discarded for GUI launches and System Settings can show a stale
/// grant as enabled after the app's signature changes, so the failure must
/// also reach the structured log, the event stream, and the desktop (#424).
fn report_screen_permission_failure(output_path: &Path) {
    let message = "Screen context is enabled but Screen Recording permission is unavailable — recording continues without screenshots. If System Settings already shows Minutes as enabled, the grant is stale: toggle it off and on under Privacy & Security > Screen & System Audio Recording, then restart the recording.";

    eprintln!("[minutes] {}", message);
    crate::logging::log_error(
        "screen_context",
        &output_path.display().to_string(),
        message,
    );
    crate::events::append_event(crate::events::MinutesEvent::ScreenContextUnavailable {
        reason: "screen-recording-permission".into(),
        message: message.into(),
    });
    send_desktop_notification(
        "Screen context is on, but Screen Recording permission is missing or stale — this recording will have no screenshots. Re-enable it in System Settings > Privacy & Security.",
    );
}

/// Spawn a live transcript sidecar thread that receives audio samples and
/// produces a JSONL transcript in real-time. Returns (sender, join_handle).
/// When the whisper+streaming features are not available, returns (None, None).
pub(crate) fn start_live_sidecar(
    config: &Config,
    stop_flag: &Arc<AtomicBool>,
    partial_publisher: Option<crate::live_partials::LivePartialPublisher>,
) -> (
    Option<crate::live_audio_coverage::LiveAudioSender>,
    Option<std::thread::JoinHandle<()>>,
) {
    start_live_sidecar_with_source(
        config,
        stop_flag,
        partial_publisher,
        crate::live_audio_coverage::AudioSource::Unknown,
    )
}

#[cfg(all(feature = "whisper", feature = "streaming"))]
pub(crate) fn start_live_sidecar_with_source(
    config: &Config,
    stop_flag: &Arc<AtomicBool>,
    partial_publisher: Option<crate::live_partials::LivePartialPublisher>,
    source: crate::live_audio_coverage::AudioSource,
) -> (
    Option<crate::live_audio_coverage::LiveAudioSender>,
    Option<std::thread::JoinHandle<()>>,
) {
    if !config.live_transcript.recording_sidecar {
        // Every recording path comes through here. Without a sender the pump
        // never forwards audio, and no thread writes live status, so readers
        // get the explicit disabled state instead of "failed to start".
        crate::logging::log_step(
            "live_sidecar_skipped",
            "",
            0,
            serde_json::json!({ "reason": "live_transcript.recording_sidecar = false" }),
        );
        tracing::info!(
            "live transcript sidecar is off (live_transcript.recording_sidecar = false); recording audio only"
        );
        crate::live_transcript::mark_recording_sidecar_disabled();
        return (None, None);
    }
    let (tx, rx) = std::sync::mpsc::sync_channel(200);
    let tx = crate::live_audio_coverage::LiveAudioSender::new(tx, source)
        .with_source_tracking(config.live_transcript.coverage_shadow);
    let sidecar_config = config.clone();
    let sidecar_stop = stop_flag.clone();
    match std::thread::Builder::new()
        .name("live-sidecar".into())
        .spawn(move || {
            crate::live_transcript::run_tracked_sidecar_mpsc(
                rx,
                sidecar_stop,
                &sidecar_config,
                partial_publisher,
            );
        }) {
        Ok(handle) => (Some(tx), Some(handle)),
        Err(e) => {
            tracing::warn!("failed to spawn live sidecar thread: {}", e);
            (None, None)
        }
    }
}

#[cfg(not(all(feature = "whisper", feature = "streaming")))]
pub(crate) fn start_live_sidecar_with_source(
    _config: &Config,
    _stop_flag: &Arc<AtomicBool>,
    _partial_publisher: Option<crate::live_partials::LivePartialPublisher>,
    _source: crate::live_audio_coverage::AudioSource,
) -> (
    Option<crate::live_audio_coverage::LiveAudioSender>,
    Option<std::thread::JoinHandle<()>>,
) {
    (None, None)
}

/// If `name` ends with the decorated format produced by [`list_input_devices`]
/// (e.g. `"Ground Control (16000Hz, 1 ch)"`), return the bare device name.
/// Otherwise, return the input unchanged.
///
/// This lets callers accept either form: saved configs that captured the
/// decorated label from the Tauri picker still resolve to the bare CPAL name.
pub fn strip_device_format_suffix(name: &str) -> &str {
    let Some(open_idx) = name.rfind(" (") else {
        return name;
    };
    let inside = &name[open_idx + 2..];
    let Some(inside) = inside.strip_suffix(')') else {
        return name;
    };
    let Some((hz_part, ch_part)) = inside.split_once(", ") else {
        return name;
    };
    let Some(hz_num) = hz_part.strip_suffix("Hz") else {
        return name;
    };
    let Some(ch_num) = ch_part.strip_suffix(" ch") else {
        return name;
    };
    if hz_num.parse::<u32>().is_err() || ch_num.parse::<u16>().is_err() {
        return name;
    }
    &name[..open_idx]
}

/// Normalize a persisted input-device setting to the canonical CPAL device
/// name by trimming whitespace and stripping any UI decoration suffix like
/// `" (16000Hz, 1 ch)"`.
pub fn canonicalize_input_device_setting(value: &str) -> Option<String> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return None;
    }
    Some(strip_device_format_suffix(trimmed).to_string())
}

/// Select the best input device.
///
/// If `device_name` is provided, matches by name against available devices.
/// The match first tries the exact string, then falls back to the bare name
/// if `device_name` is in the decorated `"Name (NHz, N ch)"` format. That
/// fallback is what lets legacy configs saved from the Tauri settings UI
/// (which used to persist the decorated label) continue to resolve.
/// Otherwise, queries the macOS system default (via `system_profiler`),
/// then falls back to cpal's `default_input_device()`.
///
/// cpal's `default_input_device()` picks the first device in enumeration order,
/// which on macOS is often a virtual device (Descript Loopback, Zoom Audio, etc.)
/// rather than the actual system default.
/// Remembers which cpal `HostId` successfully resolved a pinned device name
/// this process. cpal's Linux `default_host()` is nondeterministic when PipeWire
/// and ALSA are both compiled in (successive calls can return different hosts,
/// and re-creating PipeWire via `host_from_id` sometimes enumerates zero
/// devices). Caching the first host that works keeps later lookups stable.
static PREFERRED_HOST: std::sync::OnceLock<std::sync::Mutex<Option<cpal::HostId>>> =
    std::sync::OnceLock::new();

/// AIDEV-NOTE: Keeps the cpal `Host` alive for the entire process lifetime.
/// On Linux with the PipeWire backend, dropping a `cpal::Host` calls `pw_deinit()`,
/// and re-creating one calls `pw_init()` again — but PipeWire's internal state is
/// corrupted after deinit/reinit, causing a segfault in `pw_main_loop_new()`.
/// By leaking the Host (intentionally never freeing it), we prevent Drop from
/// running, so PipeWire stays initialized. The leak is negligible: one Host per
/// process lifetime. This matches cpal's own `PwInitGuard` design intent (the
/// Host holds the guard), but ensures the guard survives across multiple
/// `default_host()` call sites within minutes.
static HOST_CACHE: std::sync::OnceLock<&'static cpal::Host> = std::sync::OnceLock::new();

/// Return a reference to the process-wide cached `cpal::Host`, creating it on
/// first call. Uses `cpal::default_host()` internally, but ensures the Host
/// (and its PipeWire init guard) is never dropped, preventing the segfault
/// described in HOST_CACHE.
pub fn cached_default_host() -> &'static cpal::Host {
    HOST_CACHE.get_or_init(|| {
        // Intentionally leak: Host must live for the process duration so that
        // PipeWire's pw_deinit() is never called between enumeration and stream
        // creation, which would corrupt PipeWire state and segfault on re-init.
        Box::leak(Box::new(cpal::default_host()))
    })
}

fn preferred_host_id() -> Option<cpal::HostId> {
    *PREFERRED_HOST
        .get_or_init(|| std::sync::Mutex::new(None))
        .lock()
        .ok()?
}

fn set_preferred_host_id(id: cpal::HostId) {
    if let Ok(mut guard) = PREFERRED_HOST
        .get_or_init(|| std::sync::Mutex::new(None))
        .lock()
    {
        *guard = Some(id);
    }
}

/// Look up a device by exact name on the given host. Retries enumeration a few
/// times because the PipeWire cpal backend occasionally reports zero devices on
/// the first `input_devices()` call after a fresh `host_from_id`.
fn find_device_on_host(host: &cpal::Host, requested: &str) -> Option<cpal::Device> {
    use cpal::traits::{DeviceTrait, HostTrait};
    let bare = strip_device_format_suffix(requested);
    for attempt in 0..3 {
        if let Ok(devices) = host.input_devices() {
            for device in devices {
                if let Ok(desc) = device.description() {
                    let name = desc.name();
                    if name == requested || name == bare {
                        tracing::info!(
                            device = %name,
                            host_id = ?host.id(),
                            attempt,
                            "using requested input device"
                        );
                        return Some(device);
                    }
                }
            }
        }
        if attempt < 2 {
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
    }
    None
}

pub fn select_input_device(
    host: &cpal::Host,
    device_name: Option<&str>,
) -> Result<cpal::Device, CaptureError> {
    use cpal::traits::{DeviceTrait, HostTrait};

    tracing::info!(host_id = ?host.id(), "cpal host for input device selection");

    // If a specific device was requested, find it by name
    if let Some(requested) = device_name {
        // Fast path: previous call in this process already proved a host works.
        // (Bare-name fallback for decorated device labels like "Mic (16000Hz, 1 ch)"
        // is handled inside find_device_on_host via strip_device_format_suffix.)
        if let Some(preferred) = preferred_host_id() {
            if preferred == host.id() {
                if let Some(device) = find_device_on_host(host, requested) {
                    return Ok(device);
                }
            } else if let Ok(preferred_host) = cpal::host_from_id(preferred) {
                if let Some(device) = find_device_on_host(&preferred_host, requested) {
                    tracing::info!(
                        device = %requested,
                        from_host = ?preferred,
                        called_with_host = ?host.id(),
                        "using cached preferred cpal host"
                    );
                    return Ok(device);
                }
            }
        }

        // Try the host the caller handed us.
        let primary_id = host.id();
        if let Some(device) = find_device_on_host(host, requested) {
            set_preferred_host_id(primary_id);
            return Ok(device);
        }

        // Fallback: cpal's `default_host()` on Linux is nondeterministic when both
        // PipeWire and ALSA are available — successive calls can return different
        // hosts. Try every other compiled-in host before giving up so a pinned
        // device name (e.g. "sink_default" on PipeWire, "pulse" on ALSA) keeps
        // working regardless of which host was handed to us.
        let mut searched_hosts = vec![format!("{:?}", primary_id)];
        for host_id in cpal::available_hosts() {
            if host_id == primary_id {
                continue;
            }
            searched_hosts.push(format!("{:?}", host_id));
            if let Ok(alt_host) = cpal::host_from_id(host_id) {
                if let Some(device) = find_device_on_host(&alt_host, requested) {
                    tracing::info!(
                        device = %requested,
                        from_host = ?host_id,
                        primary_host = ?primary_id,
                        "recovered pinned device from alternate cpal host"
                    );
                    set_preferred_host_id(host_id);
                    return Ok(device);
                }
            }
        }

        let available: Vec<String> = host
            .input_devices()
            .map(|devs| {
                devs.filter_map(|d| d.description().ok().map(|desc| desc.name().to_string()))
                    .collect()
            })
            .unwrap_or_default();
        tracing::error!(
            requested = %requested,
            searched_hosts = ?searched_hosts,
            available = ?available,
            "requested audio device not found"
        );
        return Err(CaptureError::Io(std::io::Error::other(format!(
            "audio device '{}' not found. Available devices: {}",
            requested,
            if available.is_empty() {
                "(none)".to_string()
            } else {
                available.join(", ")
            }
        ))));
    }

    // Try to get the macOS system default input device name
    #[cfg(target_os = "macos")]
    if let Some(system_default_name) = get_macos_default_input_name() {
        // Search cpal's device list for a matching name
        if let Ok(devices) = host.input_devices() {
            for device in devices {
                if let Ok(desc) = device.description() {
                    let name = desc.name().to_string();
                    if name == system_default_name {
                        tracing::info!(
                            device = %name,
                            "matched macOS system default input device"
                        );
                        return Ok(device);
                    }
                }
            }
        }
        tracing::warn!(
            system_default = %system_default_name,
            "could not find macOS default input in cpal devices, using cpal default"
        );
    }

    // Fallback: cpal's default (works on all platforms)
    host.default_input_device()
        .ok_or(CaptureError::DeviceNotFound)
}

/// Query macOS for the actual system default input device name.
/// Uses `system_profiler` which is more reliable than AppleScript for audio devices.
#[cfg(target_os = "macos")]
pub fn get_macos_default_input_name() -> Option<String> {
    // Try AppleScript to get the system-level default input device
    let output = crate::engine_process::command("system_profiler")
        .args(["SPAudioDataType", "-json"])
        .output()
        .ok()?;

    if !output.status.success() {
        return None;
    }

    let json: serde_json::Value = serde_json::from_slice(&output.stdout).ok()?;
    let items = json.get("SPAudioDataType")?.as_array()?;

    // Devices are nested under _items in each top-level entry
    for item in items {
        if let Some(sub_items) = item.get("_items").and_then(|v| v.as_array()) {
            for sub in sub_items {
                let is_default_input = sub
                    .get("coreaudio_default_audio_input_device")
                    .and_then(|v| v.as_str())
                    .map(|s| s == "spaudio_yes")
                    .unwrap_or(false);

                if is_default_input {
                    return sub
                        .get("_name")
                        .and_then(|v| v.as_str())
                        .map(|s| s.to_string());
                }
            }
        }
    }

    None
}

fn detect_call_app_from_processes(
    running: &[String],
    config: &crate::config::CallDetectionConfig,
) -> Option<String> {
    for config_app in &config.apps {
        let config_lower = config_app.to_lowercase();
        if running.iter().any(|process_name| {
            let process_lower = process_name.to_lowercase();
            process_lower.contains(&config_lower) || config_lower.contains(&process_lower)
        }) {
            return Some(match config_app.as_str() {
                "zoom.us" => "Zoom".into(),
                "Microsoft Teams" | "Microsoft Teams (work or school)" => "Teams".into(),
                "FaceTime" => "FaceTime".into(),
                "Webex" => "Webex".into(),
                "Slack" => "Slack".into(),
                other => other.into(),
            });
        }
    }
    None
}

fn running_process_names() -> Vec<String> {
    let output = crate::engine_process::command("ps")
        .args(["-eo", "comm="])
        .output();

    match output {
        Ok(out) if out.status.success() => String::from_utf8_lossy(&out.stdout)
            .lines()
            .filter_map(|line| {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    return None;
                }
                Some(trimmed.rsplit('/').next().unwrap_or(trimmed).to_string())
            })
            .collect(),
        _ => Vec::new(),
    }
}

pub fn detect_active_call_app(config: &Config) -> Option<String> {
    detect_call_app_from_processes(&running_process_names(), &config.call_detection)
}

/// True if the device name matches a known system audio capture driver.
///
/// Three groups of patterns, all substring-matched against the lowercased name:
///
/// 1. Generic loopback/aggregate drivers: `blackhole`, `loopback`, `soundflower`,
///    `vb-cable`, `stereo mix`, `multi-output`, `aggregate`. These are the
///    drivers most users install for system audio capture on macOS / Windows.
///
/// 2. App-installed virtual drivers on macOS: `mmaudio`, `loomaudio`,
///    `zoomaudio`, `teams audio`. These are installed by Loom, Zoom, Microsoft
///    Teams, and similar apps for screen-recording / call-capture and
///    consistently report `supports_input == true && supports_output == true`
///    on CoreAudio. Empirically verified on Mat's machine 2026-04-06.
///    Substrings are chosen specifically enough to avoid false positives on
///    real microphones (e.g., "Camo Microphone" is a real mic via a 2-way
///    iPhone bridge that also reports as Duplex).
///
/// 3. PulseAudio monitor sources: anything containing `.monitor`. PulseAudio
///    exposes monitor sources as `Device::Source` entries with names ending in
///    `<sink_name>.monitor` (cpal/host/pulseaudio/mod.rs:107), so they pass
///    through `host.input_devices()` like regular sources and would otherwise
///    be lumped under Microphone. The PipeWire backend uses a different model
///    (Sinks-as-Duplex, see `categorize_device` for the host-gated check),
///    so this pattern only kicks in on PulseAudio.
pub fn is_system_audio_device_name(name: &str) -> bool {
    let lower = name.to_lowercase();
    [
        // Generic loopback / aggregate
        "blackhole",
        "loopback",
        "soundflower",
        "vb-cable",
        "stereo mix",
        "multi-output",
        "aggregate",
        "core audio process tap",
        // macOS app-installed virtual drivers (verified 2026-04-06)
        "mmaudio",
        "loomaudio",
        "zoomaudio",
        "teams audio",
        // PulseAudio monitor source pattern
        ".monitor",
    ]
    .iter()
    .any(|hint| lower.contains(hint))
}

/// Categorize a device into Microphone / SystemAudio / Virtual.
///
/// On PipeWire, `Audio/Sink` nodes (your speakers, headphones) are exposed
/// with `direction = Duplex` so they appear in `host.input_devices()`. Recording
/// from one transparently uses the sink's monitor port via `STREAM_CAPTURE_SINK`
/// at stream creation. We surface that to users by categorizing them as
/// `SystemAudio` rather than `Microphone`. The PipeWire-only gate is necessary
/// because (a) ALSA backend Duplex devices are typically USB headsets where the
/// user wants the mic, not the speaker monitor, and (b) on macOS, virtual
/// drivers like Camo Microphone, Loom, Zoom, and Teams all report
/// `supports_output() == true` and would be wrongly bucketed.
///
/// Test fixture for unit tests — pure function, no cpal dependency.
fn categorize_device(
    name: &str,
    supports_input: bool,
    supports_output: bool,
    is_pipewire: bool,
) -> DeviceCategory {
    if is_pipewire && supports_input && supports_output {
        // PipeWire sink with monitor port — see doc comment above.
        return DeviceCategory::SystemAudio;
    }
    if is_system_audio_device_name(name) {
        return DeviceCategory::SystemAudio;
    }
    let lower = name.to_lowercase();
    if lower.contains("virtual") || lower.contains("pipewire") || lower.contains("pulse") {
        return DeviceCategory::Virtual;
    }
    DeviceCategory::Microphone
}

/// True when the cpal default host is the PipeWire backend.
///
/// Compiles to a const `false` on platforms where cpal doesn't expose a
/// `HostId::PipeWire` variant (macOS, Windows, etc.), so callers don't need
/// their own cfg guards. The `#[cfg]` set matches cpal's own pipewire feature
/// gate (`linux | dragonfly | freebsd | netbsd`) so BSD-with-PipeWire users
/// get the fix too.
#[cfg(any(
    target_os = "linux",
    target_os = "dragonfly",
    target_os = "freebsd",
    target_os = "netbsd"
))]
fn is_pipewire_host(host_id: cpal::HostId) -> bool {
    matches!(host_id, cpal::HostId::PipeWire)
}

#[cfg(not(any(
    target_os = "linux",
    target_os = "dragonfly",
    target_os = "freebsd",
    target_os = "netbsd"
)))]
fn is_pipewire_host(_: cpal::HostId) -> bool {
    false
}

pub fn selected_input_device_name(config: &Config) -> Result<String, CaptureError> {
    use cpal::traits::DeviceTrait;

    let host = cached_default_host();
    let device = select_input_device(host, config.recording.device.as_deref())?;
    device
        .description()
        .map(|d| d.name().to_string())
        .map_err(|error| CaptureError::Io(std::io::Error::other(error.to_string())))
}

fn infer_recording_intent(
    mode: CaptureMode,
    requested_intent: Option<RecordingIntent>,
    detected_call_app: Option<&str>,
    config: &Config,
) -> Result<RecordingIntent, String> {
    if mode == CaptureMode::QuickThought {
        if let Some(intent) = requested_intent {
            if intent != RecordingIntent::Memo {
                return Err(
                    "Quick thoughts only support memo intent. Use meeting mode for room or call capture."
                        .into(),
                );
            }
        }
        return Ok(RecordingIntent::Memo);
    }

    if let Some(intent) = requested_intent {
        return Ok(intent);
    }

    if config.recording.auto_call_intent && detected_call_app.is_some() {
        Ok(RecordingIntent::Call)
    } else {
        Ok(RecordingIntent::Room)
    }
}

#[cfg(not(target_os = "windows"))]
const MICROPHONE_ONLY_CALL_HINT: &str = "To record both sides, use the desktop app's native call capture path or choose a system-audio device like BlackHole.";
#[cfg(target_os = "windows")]
const MICROPHONE_ONLY_CALL_HINT: &str = "To record both sides, run `minutes record --call` or set [recording.sources] call = \"auto\". Both record what Windows plays, with no extra driver.";

#[cfg(not(target_os = "windows"))]
const MISSING_CALL_ROUTE_HINT: &str = "To record both sides, choose a loopback/system-audio device like BlackHole for the call source or use the desktop app's native call capture path.";
#[cfg(target_os = "windows")]
const MISSING_CALL_ROUTE_HINT: &str = "To record both sides, connect speakers or headphones, and run `minutes record --call` or set [recording.sources] call = \"auto\". Both record what Windows plays, with no extra driver.";

fn evaluate_capture_preflight(
    mode: CaptureMode,
    requested_intent: Option<RecordingIntent>,
    detected_call_app: Option<String>,
    input_device: String,
    allow_degraded: bool,
    config: &Config,
) -> Result<CapturePreflight, String> {
    let intent =
        infer_recording_intent(mode, requested_intent, detected_call_app.as_deref(), config)?;
    let system_audio_ready = is_system_audio_device_name(&input_device);
    let allow_degraded = allow_degraded || config.recording.allow_degraded_call_capture;
    let mut warnings = Vec::new();
    let mut blocking_reason = None;
    let mut blocking_kind = None;

    if intent == RecordingIntent::Call {
        if let Some(app_name) = detected_call_app.as_deref() {
            warnings.push(format!("Detected active {} call.", app_name));
        }
        if system_audio_ready {
            warnings.push(format!(
                "Using '{}' as the input route for call capture.",
                input_device
            ));
        } else if allow_degraded {
            warnings.push(format!(
                "Starting degraded call capture from '{}'. This will likely miss the remote side of the call.",
                input_device
            ));
        } else {
            blocking_reason = Some(format!(
                "Minutes inferred a call capture, but '{}' looks like a microphone input, not a call-audio route. {MICROPHONE_ONLY_CALL_HINT} If you intentionally want mic-only capture, explicitly allow degraded call capture.",
                input_device
            ));
            blocking_kind = Some(CapturePreflightBlockKind::CallRoute);
        }
    }

    Ok(CapturePreflight {
        intent,
        inferred_call_app: detected_call_app,
        input_device,
        system_audio_ready,
        allow_degraded,
        microphone_permission: MacPermissionStatus::Unknown,
        screen_recording_permission: MacPermissionStatus::Unknown,
        blocking_reason,
        blocking_kind,
        warnings,
    })
}

pub fn preflight_recording(
    mode: CaptureMode,
    requested_intent: Option<RecordingIntent>,
    allow_degraded: bool,
    config: &Config,
) -> Result<CapturePreflight, String> {
    preflight_recording_with_native_call_capture(
        mode,
        requested_intent,
        allow_degraded,
        false,
        config,
    )
}

pub fn preflight_recording_with_native_call_capture(
    mode: CaptureMode,
    requested_intent: Option<RecordingIntent>,
    allow_degraded: bool,
    native_call_capture_available: bool,
    config: &Config,
) -> Result<CapturePreflight, String> {
    let host = cached_default_host();
    let detected_call_app = detect_active_call_app(config);
    let intent =
        infer_recording_intent(mode, requested_intent, detected_call_app.as_deref(), config)?;
    let capture_plan = match resolve_capture_plan_with_host(host, config) {
        Ok(plan) => plan,
        Err(error)
            if should_bypass_loopback_preflight_for_native_call_capture(
                intent,
                native_call_capture_available,
                config,
                &error,
            ) =>
        {
            resolve_native_call_preflight_capture_plan_with_host(host, config)
                .map_err(|fallback_error| fallback_error.to_string())?
        }
        Err(error) => return Err(error.to_string()),
    };
    let mut preflight = evaluate_capture_preflight(
        mode,
        Some(intent),
        detected_call_app,
        capture_plan.input_summary(),
        allow_degraded,
        config,
    )?;

    preflight.system_audio_ready = capture_plan.system_audio_ready(host);
    if preflight.intent == RecordingIntent::Call {
        if preflight.system_audio_ready {
            preflight.blocking_reason = None;
            preflight.blocking_kind = None;
            if preflight.warnings.is_empty() {
                preflight.warnings.push(format!(
                    "Using '{}' as the capture route for call recording.",
                    preflight.input_device
                ));
            }
        } else if !preflight.allow_degraded {
            preflight.blocking_reason = Some(format!(
                "Minutes inferred a call capture, but '{}' does not include a recognized system-audio route. {MISSING_CALL_ROUTE_HINT} If you intentionally want mic-only capture, explicitly allow degraded call capture.",
                preflight.input_device
            ));
            preflight.blocking_kind = Some(CapturePreflightBlockKind::CallRoute);
        }
    }

    let microphone_permission = microphone_status();
    let screen_recording_permission = screen_recording_status();
    let permission_system_audio_ready = preflight.system_audio_ready
        || (preflight.intent == RecordingIntent::Call
            && native_call_capture_available
            && screen_recording_permission.is_granted());
    let permission_preflight = evaluate_permission_preflight(
        preflight.intent,
        microphone_permission,
        screen_recording_permission,
        permission_system_audio_ready,
    );
    preflight.microphone_permission = microphone_permission;
    preflight.screen_recording_permission = screen_recording_permission;
    if permission_preflight.blocking_reason.is_some() {
        preflight.blocking_reason = permission_preflight.blocking_reason;
        preflight.blocking_kind = permission_preflight.blocking_kind;
    }
    preflight.warnings.extend(permission_preflight.warnings);

    Ok(preflight)
}

/// Send a macOS notification when silence is detected during recording.
fn send_silence_notification_msg(body: &str) {
    send_desktop_notification(body);
}

/// Send a desktop notification (macOS notification center; stderr elsewhere).
fn send_desktop_notification(body: &str) {
    #[cfg(all(target_os = "macos", not(test)))]
    {
        let script = format!(
            "display notification \"{}\" with title \"Minutes\" sound name \"Submarine\"",
            body.replace('\\', "\\\\").replace('"', "\\\"")
        );
        match crate::engine_process::command("osascript")
            .args(["-e", &script])
            .output()
        {
            Ok(_) => tracing::debug!("desktop notification sent"),
            Err(e) => tracing::warn!("failed to send notification: {}", e),
        }
    }

    #[cfg(any(not(target_os = "macos"), test))]
    {
        eprintln!("[minutes] {}", body);
    }
}

/// Send a macOS notification when the audio input device changes mid-recording.
fn send_device_change_notification(old_device: &str, new_device: &str) {
    let body = format!(
        "Audio input switched from \"{}\" to \"{}\".",
        old_device, new_device
    );

    #[cfg(all(target_os = "macos", not(test)))]
    {
        let script = format!(
            "display notification \"{}\" with title \"Minutes\" sound name \"Blow\"",
            body.replace('\\', "\\\\").replace('"', "\\\"")
        );
        match crate::engine_process::command("osascript")
            .args(["-e", &script])
            .output()
        {
            Ok(_) => tracing::debug!("device change notification sent"),
            Err(e) => tracing::warn!("failed to send notification: {}", e),
        }
    }

    #[cfg(any(not(target_os = "macos"), test))]
    {
        eprintln!("[minutes] {}", body);
    }
}

/// An input device entry with both the canonical CPAL name and the
/// human-readable label shown in diagnostics and device pickers.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct InputDeviceEntry {
    /// Canonical device name as reported by CPAL. This is the string that
    /// must be stored in `config.recording.device` so that capture can
    /// match it back to a device later.
    pub name: String,
    /// Human-readable label (e.g. `"Ground Control (16000Hz, 1 ch)"`).
    /// Suitable for UI display and `minutes devices` output.
    pub label: String,
}

/// List available audio input devices with both canonical names and labels.
///
/// Prefer this over [`list_input_devices`] when building UIs or storing
/// a device selection: save `name` into config, show `label` to the user.
pub fn list_input_devices_detailed() -> Vec<InputDeviceEntry> {
    use cpal::traits::{DeviceTrait, HostTrait};

    let host = cached_default_host();
    tracing::debug!(host_id = ?host.id(), "cpal host for input device listing");
    let mut devices = Vec::new();

    if let Ok(input_devices) = host.input_devices() {
        for device in input_devices {
            if let Ok(desc) = device.description() {
                let name = desc.name().to_string();
                let label = if let Ok(config) = device.default_input_config() {
                    format!(
                        "{} ({}Hz, {} ch)",
                        name,
                        config.sample_rate(),
                        config.channels()
                    )
                } else {
                    name.clone()
                };
                devices.push(InputDeviceEntry { name, label });
            }
        }
    }

    devices
}

/// List available audio input devices as decorated label strings.
///
/// Kept for backwards compatibility with existing diagnostics output
/// (`minutes devices`, `minutes setup`). For UI pickers or any caller
/// that will persist the selection, use [`list_input_devices_detailed`]
/// so the canonical name can be stored separately from the label.
pub fn list_input_devices() -> Vec<String> {
    list_input_devices_detailed()
        .into_iter()
        .map(|entry| entry.label)
        .collect()
}

/// Result of checking whether a configured input device is currently
/// available on the host. Three-state because audio enumeration can
/// itself fail (e.g. coreaudiod crashed mid-launch), and we don't want
/// to clobber a real config based on a transient failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceAvailability {
    /// Device is present (or `name` is empty/whitespace, meaning "use default").
    Available,
    /// Enumeration succeeded and the device is definitely not present.
    Missing,
    /// Enumeration returned no devices at all — can't be sure.
    Unknown,
}

/// Check whether a previously-configured input device name is currently
/// resolvable. Empty/whitespace input is treated as "use default" and
/// reported `Available`. Legacy decorated values like
/// `"MacBook Pro Microphone (96000Hz, 1 ch)"` are accepted too —
/// canonicalized via [`canonicalize_input_device_setting`] before lookup
/// so older configs that persisted the picker label are not falsely
/// flagged Missing.
pub fn check_input_device_availability(name: &str) -> DeviceAvailability {
    let Some(canonical) = canonicalize_input_device_setting(name) else {
        return DeviceAvailability::Available;
    };
    let devices = list_input_devices_detailed();
    if devices.is_empty() {
        return DeviceAvailability::Unknown;
    }
    let matches = |entry: &InputDeviceEntry| {
        entry.name == canonical || strip_device_format_suffix(entry.label.as_str()) == canonical
    };
    if devices.iter().any(matches) {
        DeviceAvailability::Available
    } else {
        DeviceAvailability::Missing
    }
}

/// Auto-heal a stale `recording.device` pin. Used at startup so that
/// when a previously-pinned device (USB mixer, Bluetooth headset,
/// virtual loopback) is unplugged before launch, we transparently fall
/// back to the system default instead of failing recording start —
/// historically a deterministic crash path on the desktop because the
/// missing-device error reached call sites that aborted the process.
///
/// Returns `true` when the config was modified. Caller decides whether
/// to persist (`Config::save`); leaving persistence to the caller keeps
/// this function side-effect-free for tests.
pub fn auto_heal_missing_recording_device(config: &mut crate::config::Config) -> bool {
    let Some(name) = config
        .recording
        .device
        .as_deref()
        .map(|s| s.trim().to_string())
    else {
        return false;
    };
    if name.is_empty() {
        return false;
    }
    match check_input_device_availability(&name) {
        DeviceAvailability::Missing => {
            tracing::warn!(
                device = %name,
                "configured recording.device is not available; clearing pin and falling back to system default. Re-pin via Settings when the device is reconnected."
            );
            config.recording.device = None;
            true
        }
        DeviceAvailability::Available | DeviceAvailability::Unknown => false,
    }
}

/// A device with its category for the `minutes sources` command.
#[derive(Debug, Clone)]
pub struct CategorizedDevice {
    pub name: String,
    pub category: DeviceCategory,
    pub sample_rate: u32,
    pub channels: u16,
    pub is_default: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeviceCategory {
    Microphone,
    SystemAudio,
    Virtual,
}

/// List audio input devices grouped by category.
pub fn list_devices_categorized() -> Vec<CategorizedDevice> {
    use cpal::traits::{DeviceTrait, HostTrait};

    let host = cached_default_host();
    let host_id = host.id();
    tracing::debug!(host_id = ?host_id, "cpal host for categorized device listing");
    let is_pipewire = is_pipewire_host(host_id);
    let default_name = host
        .default_input_device()
        .and_then(|d| d.description().ok().map(|desc| desc.name().to_string()))
        .unwrap_or_default();

    let mut devices = Vec::new();

    if let Ok(input_devices) = host.input_devices() {
        for device in input_devices {
            let Ok(desc) = device.description() else {
                continue;
            };
            let name = desc.name().to_string();
            let (sample_rate, channels) = device
                .default_input_config()
                .map(|c| (c.sample_rate(), c.channels()))
                .unwrap_or((0, 0));

            // host.input_devices() already filters by supports_input, but we re-check
            // supports_output here to detect Duplex devices (PipeWire sinks-as-inputs).
            let supports_output = device.supports_output();
            let category = categorize_device(&name, true, supports_output, is_pipewire);

            devices.push(CategorizedDevice {
                is_default: name == default_name,
                name,
                category,
                sample_rate,
                channels,
            });
        }
    }

    devices
}

/// Auto-detect a loopback/system-audio device for `--call` / `call = "auto"`.
/// Returns the value for `[recording.sources] call` if found, None otherwise.
/// That is a device name, except on Windows: every output device can be recorded
/// there, so the value is the WASAPI loopback route and no driver is needed.
pub fn detect_loopback_device() -> Option<String> {
    if windows_plays_to_an_output() {
        return Some(crate::system_audio_backend::WASAPI_LOOPBACK_CAPTURE_BACKEND.into());
    }
    let devices = list_devices_categorized();
    devices
        .into_iter()
        .find(|d| d.category == DeviceCategory::SystemAudio)
        .map(|d| d.name)
}

#[cfg(feature = "streaming")]
#[doc(hidden)]
#[path = "capture_device_check.rs"]
pub mod device_check;

#[cfg(test)]
#[path = "capture_device_tests.rs"]
mod device_tests;

#[cfg(test)]
#[path = "recovery_review_tests.rs"]
mod recovery_review_tests;

#[cfg(test)]
#[path = "recovery_review_fault_tests.rs"]
mod recovery_review_fault_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_bytes_are_identical_with_and_without_a_live_sidecar_sender() {
        use std::sync::atomic::AtomicU64;
        let dir = tempfile::tempdir().unwrap();
        let samples: Vec<f32> = (0..48_000)
            .map(|i| ((i as f32) * 0.01).sin() * 0.5)
            .collect();

        let record = |name: &str, live_tx: Option<crate::live_audio_coverage::LiveAudioSender>| {
            let path = dir.path().join(name);
            let count = Arc::new(AtomicU64::new(0));
            let failed = Arc::new(AtomicBool::new(false));
            let mut pump = CaptureWriterPump::start(
                create_wav_writer(&path).unwrap(),
                Arc::clone(&count),
                Arc::clone(&failed),
                live_tx,
            );
            pump.queue.push_samples(&samples);
            // This checks WAV integrity, not stop latency. Hosted Windows file
            // finalization can exceed the production two-second stop budget.
            // The blocked-writer tests below exercise that deadline separately.
            pump.finish_with_timeout(std::time::Duration::from_secs(15))
                .unwrap();
            assert!(!failed.load(Ordering::Acquire));
            assert_eq!(count.load(Ordering::Relaxed), samples.len() as u64);
            std::fs::read(path).unwrap()
        };

        // The pump drops chunks when a sidecar falls behind, by design. Room for
        // every possible chunk keeps a slow runner's drain thread from turning
        // that into a failure of this test, which is about WAV integrity.
        let (tx, rx) =
            std::sync::mpsc::sync_channel::<crate::live_audio_coverage::AudioPacket>(samples.len());
        let tx = crate::live_audio_coverage::LiveAudioSender::new(
            tx,
            crate::live_audio_coverage::AudioSource::Unknown,
        );
        let drain =
            std::thread::spawn(move || rx.iter().map(|chunk| chunk.samples.len()).sum::<usize>());
        let with_sidecar = record("with-sidecar.wav", Some(tx));
        let forwarded = drain.join().unwrap();
        let without_sidecar = record("without-sidecar.wav", None);

        assert_eq!(forwarded, samples.len(), "the sender saw every sample");
        assert_eq!(
            with_sidecar, without_sidecar,
            "the WAV must not depend on whether a sidecar consumer exists"
        );
        let reader = hound::WavReader::new(std::io::Cursor::new(&without_sidecar)).unwrap();
        assert_eq!(reader.spec().sample_rate, 16_000);
        assert_eq!(reader.duration(), samples.len() as u32);
    }

    #[test]
    fn wav_creation_preserves_existing_nonempty_recording() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("recording.wav");
        std::fs::write(&path, b"previous recording").unwrap();
        assert!(create_wav_writer(&path).is_err());
        assert_eq!(std::fs::read(path).unwrap(), b"previous recording");
    }

    #[test]
    fn wav_creation_accepts_an_exclusive_empty_reservation() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("reserved.wav");
        #[cfg(windows)]
        drop(crate::overlays::create_owner_only_staged_file(&path).unwrap());
        #[cfg(not(windows))]
        {
            let file = std::fs::File::create(&path).unwrap();
            crate::overlays::secure_private_file_handle(&file).unwrap();
        }
        let mut writer = create_wav_writer(&path).unwrap();
        writer.write_sample(123_i16).unwrap();
        writer.finalize().unwrap();
        let mut reader = hound::WavReader::open(path).unwrap();
        assert_eq!(reader.samples::<i16>().next().unwrap().unwrap(), 123);
    }

    #[cfg(unix)]
    #[test]
    fn wav_creation_refuses_a_public_empty_reservation() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("public.wav");
        std::fs::File::create(&path).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        assert!(create_wav_writer(&path).is_err());
        assert_eq!(std::fs::metadata(&path).unwrap().len(), 0);
    }

    #[test]
    fn wav_creation_reuses_a_private_header_only_leftover() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("leftover.wav");
        let writer = create_wav_writer(&path).unwrap();
        writer.finalize().unwrap();
        assert_eq!(std::fs::metadata(&path).unwrap().len(), WAV_HEADER_LEN);

        let mut writer = create_wav_writer(&path).unwrap();
        writer.write_sample(7_i16).unwrap();
        writer.finalize().unwrap();
        let mut reader = hound::WavReader::open(path).unwrap();
        assert_eq!(reader.len(), 1);
        assert_eq!(reader.samples::<i16>().next().unwrap().unwrap(), 7);
    }

    #[test]
    fn wav_creation_still_refuses_a_leftover_with_samples() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("recorded.wav");
        let mut writer = create_wav_writer(&path).unwrap();
        writer.write_sample(7_i16).unwrap();
        writer.finalize().unwrap();
        let before = std::fs::read(&path).unwrap();
        assert!(create_wav_writer(&path).is_err());
        assert_eq!(std::fs::read(path).unwrap(), before);
    }

    #[test]
    fn wav_creation_preserves_a_locked_header_only_leftover() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("locked.wav");
        create_wav_writer(&path).unwrap().finalize().unwrap();
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        let before = std::fs::read(&path).unwrap();
        fs2::FileExt::try_lock_exclusive(&file).unwrap();
        assert!(create_wav_writer(&path).is_err());
        drop(file);
        assert_eq!(std::fs::read(path).unwrap(), before);
    }

    #[cfg(unix)]
    #[test]
    fn wav_creation_preserves_a_public_header_only_leftover() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("public-header.wav");
        create_wav_writer(&path).unwrap().finalize().unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        let before = std::fs::read(&path).unwrap();
        assert!(create_wav_writer(&path).is_err());
        assert_eq!(std::fs::read(path).unwrap(), before);
    }

    #[cfg(unix)]
    #[test]
    fn wav_is_private_while_recording_and_symlink_destination_is_refused() {
        use std::os::unix::fs::{symlink, PermissionsExt};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("live.wav");
        let writer = create_wav_writer(&path).unwrap();
        assert_eq!(
            std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        let target = dir.path().join("untouched");
        std::fs::write(&target, b"keep").unwrap();
        let link = dir.path().join("link.wav");
        symlink(&target, &link).unwrap();
        assert!(create_wav_writer(&link).is_err());
        assert_eq!(std::fs::read(target).unwrap(), b"keep");
        writer.finalize().unwrap();
    }

    #[cfg(windows)]
    #[test]
    fn wav_has_owner_only_dacl_before_finalization() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("live.wav");
        let writer = create_wav_writer(&path).unwrap();
        let file = std::fs::File::open(path).unwrap();
        crate::overlays::attest_owner_only_file_handle(&file).unwrap();
        writer.finalize().unwrap();
    }

    #[test]
    fn transient_audio_write_failure_is_latched_and_preserves_sample_count() {
        use std::io::{Cursor, Seek, SeekFrom, Write};
        use std::sync::atomic::{AtomicU64, AtomicUsize};
        struct FailingWriter {
            cursor: Cursor<Vec<u8>>,
            writes_left: Arc<AtomicUsize>,
        }
        impl Write for FailingWriter {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                if self.writes_left.load(Ordering::Relaxed) == 0 {
                    return Err(std::io::Error::other("injected storage failure"));
                }
                self.writes_left.fetch_sub(1, Ordering::Relaxed);
                self.cursor.write(bytes)
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        impl Seek for FailingWriter {
            fn seek(&mut self, position: SeekFrom) -> std::io::Result<u64> {
                self.cursor.seek(position)
            }
        }
        let writes_left = Arc::new(AtomicUsize::new(usize::MAX));
        let mut writer = hound::WavWriter::new(
            FailingWriter {
                cursor: Cursor::new(Vec::new()),
                writes_left: Arc::clone(&writes_left),
            },
            wav_spec_16k_mono(),
        )
        .unwrap();
        writes_left.store(1, Ordering::Relaxed);
        let count = AtomicU64::new(0);
        let failed = AtomicBool::new(false);
        write_capture_samples(&mut writer, &[0.1, 0.2, 0.3], &count, &failed);
        assert!(failed.load(Ordering::Acquire));
        assert_eq!(count.load(Ordering::Relaxed), 1);
        writes_left.store(100, Ordering::Relaxed);
        write_capture_samples(&mut writer, &[0.4], &count, &failed);
        assert_eq!(
            count.load(Ordering::Relaxed),
            1,
            "an intermittent failure must not resume silently"
        );
    }

    #[test]
    fn bounded_capture_queue_latches_overrun_without_losing_queued_prefix() {
        let queue = CaptureWriteQueue::new(3);
        queue.push_samples(&[1.0, 2.0, 3.0, 4.0]);
        assert!(queue.overrun.load(Ordering::Acquire));
        assert_eq!(queue.samples.len(), 3);
        assert_eq!(queue.samples.pop(), Some(1.0));
        queue.push_samples(&[5.0]);
        assert_eq!(queue.samples.pop(), Some(2.0));
        assert_eq!(queue.samples.pop(), Some(3.0));
        assert!(queue.samples.is_empty(), "overrun must not silently resume");
    }

    #[test]
    fn capture_writer_pump_drains_the_final_tail_before_finalization() {
        use std::sync::atomic::AtomicU64;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tail.wav");
        let writer = create_wav_writer(&path).unwrap();
        let count = Arc::new(AtomicU64::new(0));
        let failed = Arc::new(AtomicBool::new(false));
        let mut pump =
            CaptureWriterPump::start(writer, Arc::clone(&count), Arc::clone(&failed), None);
        let samples = vec![0.25_f32; 32_137];
        pump.queue.push_samples(&samples);
        let finish_started = Instant::now();
        // Allow slow hosted filesystems to seal the file in this tail-integrity
        // test; dedicated blocked-writer tests still enforce bounded stop.
        pump.finish_with_timeout(std::time::Duration::from_secs(15))
            .unwrap_or_else(|error| {
            panic!(
                "capture writer stop failed: {error:?}; elapsed_us={}, accepted={}/{}, queued={}, storage_failed={}",
                finish_started.elapsed().as_micros(),
                count.load(Ordering::Relaxed),
                samples.len(),
                pump.queue.samples.len(),
                failed.load(Ordering::Acquire),
            )
        });
        assert!(!failed.load(Ordering::Acquire));
        assert_eq!(count.load(Ordering::Relaxed), samples.len() as u64);
        let reader = hound::WavReader::open(path).unwrap();
        assert_eq!(reader.duration(), samples.len() as u32);
    }

    #[test]
    fn blocked_device_retirement_preserves_a_sealed_wav_and_pending_ownership() {
        struct BlockedDevice(std::sync::mpsc::Receiver<()>);
        impl Drop for BlockedDevice {
            fn drop(&mut self) {
                let _ = self.0.recv();
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sealed.wav");
        let samples = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let failed = Arc::new(AtomicBool::new(false));
        let mut pump =
            CaptureWriterPump::start(create_wav_writer(&path).unwrap(), samples, failed, None);
        pump.queue.push_samples(&vec![0.25; 1600]);
        pump.finish().unwrap();
        let (release, blocked) = std::sync::mpsc::channel();
        let pending = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let start = Instant::now();
        assert!(!retire_resource_with_timeout(
            BlockedDevice(blocked),
            Arc::clone(&pending),
            std::time::Duration::from_millis(10),
        ));
        assert!(start.elapsed() < std::time::Duration::from_secs(1));
        assert_eq!(pending.load(Ordering::Acquire), 1);
        assert_eq!(hound::WavReader::open(&path).unwrap().duration(), 1600);
        release.send(()).unwrap();
        let deadline = Instant::now() + std::time::Duration::from_secs(1);
        while pending.load(Ordering::Acquire) != 0 {
            assert!(Instant::now() < deadline);
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(retire_resource_with_timeout(
            (),
            pending,
            std::time::Duration::from_secs(1),
        ));
    }

    #[test]
    fn capture_writer_stop_deadline_does_not_wait_for_a_blocked_worker() {
        let (release, blocked) = std::sync::mpsc::channel::<()>();
        let handle = std::thread::spawn(move || {
            let _ = blocked.recv();
        });
        let mut pump = CaptureWriterPump {
            queue: Arc::new(CaptureWriteQueue::new(1)),
            thread: Some(handle),
        };
        let start = Instant::now();
        assert!(pump
            .finish_with_timeout(std::time::Duration::from_millis(10))
            .unwrap_err()
            .storage_is_retiring());
        assert!(start.elapsed() < std::time::Duration::from_secs(1));
        assert!(pump.queue.finished.load(Ordering::Acquire));
        assert!(
            pump.thread.is_none(),
            "timeout must not join again during Drop"
        );
        release.send(()).unwrap();
    }

    #[test]
    fn capture_stop_deadline_also_bounds_wav_finalization() {
        use std::io::{Cursor, Seek, SeekFrom, Write};
        use std::sync::atomic::AtomicU64;
        struct BlockedFlush {
            cursor: Cursor<Vec<u8>>,
            gate: Arc<AtomicBool>,
            entered: std::sync::mpsc::Sender<()>,
            release: std::sync::mpsc::Receiver<()>,
        }
        impl Write for BlockedFlush {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.cursor.write(bytes)
            }
            fn flush(&mut self) -> std::io::Result<()> {
                if self.gate.swap(false, Ordering::AcqRel) {
                    self.entered.send(()).unwrap();
                    self.release.recv().unwrap();
                }
                Ok(())
            }
        }
        impl Seek for BlockedFlush {
            fn seek(&mut self, position: SeekFrom) -> std::io::Result<u64> {
                self.cursor.seek(position)
            }
        }
        let gate = Arc::new(AtomicBool::new(false));
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let writer = hound::WavWriter::new(
            BlockedFlush {
                cursor: Cursor::new(Vec::new()),
                gate: Arc::clone(&gate),
                entered: entered_tx,
                release: release_rx,
            },
            wav_spec_16k_mono(),
        )
        .unwrap();
        gate.store(true, Ordering::Release);
        let mut pump = CaptureWriterPump::start(
            writer,
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicBool::new(false)),
            None,
        );
        pump.queue.finished.store(true, Ordering::Release);
        entered_rx
            .recv_timeout(std::time::Duration::from_secs(1))
            .unwrap();
        let started = Instant::now();
        assert!(pump
            .finish_with_timeout(std::time::Duration::from_millis(10))
            .unwrap_err()
            .storage_is_retiring());
        assert!(started.elapsed() < std::time::Duration::from_secs(1));
        release_tx.send(()).unwrap();
    }

    #[test]
    fn strip_device_format_suffix_strips_decorated_label() {
        assert_eq!(
            strip_device_format_suffix("Ground Control (16000Hz, 1 ch)"),
            "Ground Control"
        );
        assert_eq!(
            strip_device_format_suffix("MacBook Pro Microphone (48000Hz, 2 ch)"),
            "MacBook Pro Microphone"
        );
    }

    #[test]
    fn strip_device_format_suffix_passes_through_bare_names() {
        assert_eq!(
            strip_device_format_suffix("Ground Control"),
            "Ground Control"
        );
        assert_eq!(strip_device_format_suffix(""), "");
    }

    #[test]
    fn strip_device_format_suffix_ignores_non_matching_parens() {
        // Device names can legitimately contain parentheses; only the exact
        // "(NHz, N ch)" format produced by list_input_devices should be
        // stripped.
        assert_eq!(
            strip_device_format_suffix("USB Mic (rev 2)"),
            "USB Mic (rev 2)"
        );
        assert_eq!(
            strip_device_format_suffix("Mic (16000Hz, two ch)"),
            "Mic (16000Hz, two ch)"
        );
        assert_eq!(
            strip_device_format_suffix("Mic (abcHz, 1 ch)"),
            "Mic (abcHz, 1 ch)"
        );
    }

    #[test]
    fn strip_device_format_suffix_roundtrips_list_output() {
        // Anything list_input_devices_detailed produces as a label must
        // strip back to the canonical name.
        let entry = InputDeviceEntry {
            name: "Ground Control".into(),
            label: "Ground Control (16000Hz, 1 ch)".into(),
        };
        assert_eq!(strip_device_format_suffix(&entry.label), entry.name);
    }

    #[test]
    fn canonicalize_input_device_setting_strips_picker_decoration() {
        assert_eq!(
            canonicalize_input_device_setting(" Ground Control (16000Hz, 1 ch) "),
            Some("Ground Control".into())
        );
        assert_eq!(
            canonicalize_input_device_setting("Ground Control"),
            Some("Ground Control".into())
        );
        assert_eq!(canonicalize_input_device_setting("   "), None);
    }

    #[test]
    fn meeting_audio_artifact_paths_include_stems_and_embeddings_sidecar() {
        let markdown = Path::new("/tmp/meetings/2026-04-01-standup.md");
        let artifacts = meeting_audio_artifact_paths(markdown);
        let wav_path = markdown.with_extension("wav");
        let wav_stems = stem_paths_for(&wav_path).expect("expected stem paths for meeting audio");
        let mov_path = markdown.with_extension("mov");
        let mov_stems =
            stem_paths_for(&mov_path).expect("expected stem paths for native meeting audio");

        assert_eq!(
            artifacts,
            vec![
                wav_path,
                wav_stems.voice,
                wav_stems.system,
                mov_path,
                crate::voice::meeting_embeddings_sidecar_path(markdown),
            ]
        );
        assert_eq!(
            mov_stems.voice,
            Path::new("/tmp/meetings/2026-04-01-standup.voice.wav")
        );
        assert_eq!(
            mov_stems.system,
            Path::new("/tmp/meetings/2026-04-01-standup.system.wav")
        );
    }

    #[test]
    fn is_system_audio_route_matches_known_name_regardless_of_host() {
        // Fast path: a BlackHole-style name is recognized without needing to
        // touch the pipewire-duplex fallback (and thus without needing a real
        // cpal Host/device for the name to resolve on).
        let host = cached_default_host();
        assert!(is_system_audio_route(host, "BlackHole 2ch"));
    }

    #[test]
    fn is_system_audio_route_rejects_unknown_name_on_non_pipewire_host() {
        // Regression guard for the bug where a PipeWire Bluetooth/real
        // speaker sink picked by detect_loopback_device() (via
        // categorize_device's is_pipewire+Duplex check) was then rejected by
        // this function because it only knew name patterns. On a host that
        // ISN'T pipewire, an arbitrary device name must still be rejected —
        // this function should not blanket-accept unknown names just because
        // the pipewire fallback branch exists.
        assert!(!is_system_audio_route(
            cached_default_host(),
            "__minutes_test_device_that_should_never_exist_12345__"
        ));
    }

    #[test]
    fn categorize_pipewire_sink_returns_system_audio() {
        // PipeWire host: a sink (output device) appears in input_devices() with
        // supports_output() == true. This is a "monitor source" and should be
        // categorized as SystemAudio so users know they can record system audio
        // from it.
        let category = categorize_device(
            "Built-in Audio Analog Stereo",
            true, // supports_input (cpal already filtered)
            true, // supports_output (the Duplex signal)
            true, // is_pipewire
        );
        assert_eq!(category, DeviceCategory::SystemAudio);
    }

    #[test]
    fn categorize_pipewire_real_microphone_returns_microphone() {
        // PipeWire host: a real microphone (Audio/Source) only supports input.
        let category = categorize_device(
            "Built-in Audio Analog Mono",
            true,
            false, // input-only
            true,
        );
        assert_eq!(category, DeviceCategory::Microphone);
    }

    #[test]
    fn categorize_alsa_duplex_does_not_become_system_audio() {
        // ALSA host: a USB headset that genuinely supports both directions on
        // the same node. Without the host gate, this would be wrongly categorized
        // as SystemAudio. This test pins the gate behavior — if it ever fails,
        // someone removed the is_pipewire check and broke ALSA users.
        let category = categorize_device(
            "USB Headset Mono",
            true,
            true,
            false, // NOT pipewire — this is the ALSA path
        );
        assert_eq!(category, DeviceCategory::Microphone);
    }

    #[test]
    fn categorize_macos_camo_microphone_does_not_become_system_audio() {
        // macOS-style false positive: Camo Microphone is a real mic that bridges
        // to an iPhone, but CoreAudio reports it as Duplex (verified empirically
        // on Mat's machine, see PLAN.md.cpal-pipewire-fix P2 results). The
        // PipeWire-only gate prevents this false positive.
        let category = categorize_device("Camo Microphone", true, true, false);
        assert_eq!(category, DeviceCategory::Microphone);
    }

    #[test]
    fn categorize_loopback_device_by_name_still_works() {
        // Existing name-based heuristic still applies as a fallback.
        let category = categorize_device("Descript Loopback Recorder", true, true, false);
        assert_eq!(category, DeviceCategory::SystemAudio);
    }

    #[test]
    fn categorize_virtual_device_by_name_still_works() {
        let category = categorize_device("VirtualMicSomething", true, false, false);
        assert_eq!(category, DeviceCategory::Virtual);
    }

    #[test]
    fn categorize_blackhole_still_works() {
        // BlackHole is an output-only loopback driver on macOS — supports_output
        // is false from the input_devices() perspective in our existing setup,
        // but the name heuristic catches it.
        let category = categorize_device("BlackHole 2ch", true, false, false);
        assert_eq!(category, DeviceCategory::SystemAudio);
    }

    #[test]
    fn categorize_mmaudio_returns_system_audio() {
        // MMAudio is a virtual loopback driver on macOS. Both the main device
        // and the "(UI Sounds)" variant should be SystemAudio.
        assert_eq!(
            categorize_device("MMAudio Device", true, true, false),
            DeviceCategory::SystemAudio
        );
        assert_eq!(
            categorize_device("MMAudio Device (UI Sounds)", true, true, false),
            DeviceCategory::SystemAudio
        );
    }

    #[test]
    fn categorize_loom_audio_device_returns_system_audio() {
        // Loom installs LoomAudioDevice for screen-recording audio capture.
        let category = categorize_device("LoomAudioDevice", true, true, false);
        assert_eq!(category, DeviceCategory::SystemAudio);
    }

    #[test]
    fn categorize_zoom_audio_device_returns_system_audio() {
        // Zoom installs ZoomAudioDevice for screen-share audio capture.
        let category = categorize_device("ZoomAudioDevice", true, true, false);
        assert_eq!(category, DeviceCategory::SystemAudio);
    }

    #[test]
    fn categorize_teams_audio_returns_system_audio() {
        // Microsoft Teams installs "Microsoft Teams Audio" for call audio routing.
        let category = categorize_device("Microsoft Teams Audio", true, true, false);
        assert_eq!(category, DeviceCategory::SystemAudio);
    }

    #[test]
    fn categorize_pulseaudio_monitor_source_returns_system_audio() {
        // PulseAudio exposes monitor sources as separate Source devices with
        // names ending in `.monitor`. They appear in input_devices() like real
        // mics and were previously lumped into Microphone.
        let category = categorize_device(
            "alsa_output.pci-0000_00_1f.3.analog-stereo.monitor",
            true,
            false, // PulseAudio Source has direction = Input, not Duplex
            false, // not pipewire
        );
        assert_eq!(category, DeviceCategory::SystemAudio);
    }

    #[test]
    fn core_audio_process_tap_route_counts_as_system_audio() {
        assert!(is_system_audio_device_name(
            crate::system_audio_backend::CORE_AUDIO_TAP_ROUTE_NAME
        ));
    }

    #[test]
    fn core_audio_tap_probe_route_does_not_require_loopback_device() {
        let mut config = Config::default();
        config.recording.capture_backend =
            crate::system_audio_backend::CORE_AUDIO_TAP_CAPTURE_BACKEND.into();
        config.recording.sources = Some(crate::config::SourcesConfig {
            voice: Some("default".into()),
            call: Some("auto".into()),
        });

        let route = resolve_system_audio_probe_device(&config).unwrap();

        assert_eq!(
            route.as_deref(),
            Some(crate::system_audio_backend::CORE_AUDIO_TAP_CAPTURE_BACKEND)
        );
    }

    #[test]
    fn core_audio_tap_rejects_named_loopback_call_source() {
        let mut config = Config::default();
        config.recording.capture_backend =
            crate::system_audio_backend::CORE_AUDIO_TAP_CAPTURE_BACKEND.into();
        config.recording.sources = Some(crate::config::SourcesConfig {
            voice: Some("default".into()),
            call: Some("BlackHole 2ch".into()),
        });

        let error = resolve_system_audio_probe_device(&config).unwrap_err();

        assert!(error.contains("call = \"auto\""));
    }

    #[test]
    fn given_pocketstation_application_when_probe_route_resolves_then_value_is_preserved() {
        let mut config = Config::default();
        config.recording.capture_backend =
            crate::system_audio_backend::POCKETSTATION_CAPTURE_BACKEND.into();
        config.recording.sources = Some(crate::config::SourcesConfig {
            voice: Some("default".into()),
            call: Some("Zoom".into()),
        });

        let route = resolve_system_audio_probe_device(&config).unwrap();

        assert_eq!(route.as_deref(), Some("Zoom"));
    }

    #[test]
    fn given_pocketstation_auto_selection_when_probe_route_resolves_then_error_explains_choice() {
        let mut config = Config::default();
        config.recording.capture_backend =
            crate::system_audio_backend::POCKETSTATION_CAPTURE_BACKEND.into();
        config.recording.sources = Some(crate::config::SourcesConfig {
            voice: Some("default".into()),
            call: Some("auto".into()),
        });

        let error = resolve_system_audio_probe_device(&config).unwrap_err();

        assert!(error.contains("application name"));
    }

    #[cfg(all(target_os = "windows", feature = "streaming"))]
    #[test]
    fn windows_call_capture_needs_no_virtual_cable() {
        let sources = |call: &str| crate::config::SourcesConfig {
            voice: Some("default".into()),
            call: Some(call.into()),
        };
        let mut config = Config::default();
        config.recording.sources = Some(sources("auto"));
        assert_eq!(
            resolve_system_audio_probe_device(&config)
                .unwrap()
                .as_deref(),
            Some("wasapi-loopback")
        );

        // A named device still wins over the automatic route.
        config.recording.sources = Some(sources("CABLE Output"));
        assert_eq!(
            resolve_system_audio_probe_device(&config)
                .unwrap()
                .as_deref(),
            Some("CABLE Output")
        );

        config.recording.capture_backend = "wasapi-loopback".into();
        let error = resolve_system_audio_probe_device(&config).unwrap_err();
        assert!(error.contains("CABLE Output"), "{error}");
    }

    #[cfg(feature = "streaming")]
    #[test]
    fn digital_silence_in_a_wasapi_loopback_stem_is_not_corruption() {
        use crate::system_audio_backend::CaptureBackendKind::{CoreAudioTap, Cpal, WasapiLoopback};

        // Nobody speaks for most of a call, and Windows then plays exact zeros.
        assert!(!zeros_mean_corruption("system", WasapiLoopback));
        assert!(zeros_mean_corruption("voice", WasapiLoopback));
        for backend in [Cpal, CoreAudioTap] {
            assert!(zeros_mean_corruption("system", backend));
            assert!(zeros_mean_corruption("voice", backend));
        }
    }

    #[test]
    fn categorize_camo_microphone_is_not_false_positive() {
        // Critical regression test: Camo Microphone is a REAL microphone
        // (via a 2-way iPhone bridge) that also reports as Duplex on macOS.
        // None of the new hints should accidentally match it. If this test
        // ever fails, someone added a hint that's too broad.
        let category = categorize_device("Camo Microphone", true, true, false);
        assert_eq!(category, DeviceCategory::Microphone);
    }

    #[test]
    fn categorize_real_mic_named_with_monitor_substring_does_not_false_positive() {
        // Edge case: a microphone named "Studio Monitor Microphone" or similar
        // contains "monitor" but should NOT be SystemAudio. The PulseAudio
        // pattern uses ".monitor" specifically (with the leading dot), so this
        // should fall through to Microphone.
        let category = categorize_device("Studio Monitor Microphone", true, false, false);
        assert_eq!(category, DeviceCategory::Microphone);
    }

    #[test]
    fn detect_call_app_matches_configured_processes() {
        let running = vec![
            "/Applications/Microsoft Teams.app/Contents/MacOS/Microsoft Teams".to_string(),
            "/System/Library/CoreServices/Finder.app/Contents/MacOS/Finder".to_string(),
        ];
        let config = crate::config::CallDetectionConfig::default();

        let detected = detect_call_app_from_processes(&running, &config);

        assert_eq!(detected.as_deref(), Some("Teams"));
    }

    #[test]
    fn evaluate_capture_preflight_blocks_plain_mic_for_call_intent() {
        let config = Config::default();
        let preflight = evaluate_capture_preflight(
            CaptureMode::Meeting,
            Some(RecordingIntent::Call),
            Some("Teams".into()),
            "Built-in Microphone".into(),
            false,
            &config,
        )
        .unwrap();

        assert_eq!(preflight.intent, RecordingIntent::Call);
        assert!(!preflight.system_audio_ready);
        assert!(preflight.blocking_reason.is_some());
        assert_eq!(
            preflight.blocking_kind,
            Some(CapturePreflightBlockKind::CallRoute)
        );
    }

    #[test]
    fn evaluate_capture_preflight_allows_known_system_audio_route() {
        let config = Config::default();
        let preflight = evaluate_capture_preflight(
            CaptureMode::Meeting,
            Some(RecordingIntent::Call),
            Some("Zoom".into()),
            "BlackHole 2ch".into(),
            false,
            &config,
        )
        .unwrap();

        assert!(preflight.system_audio_ready);
        assert!(preflight.blocking_reason.is_none());
        assert_eq!(preflight.blocking_kind, None);
        assert!(!preflight.warnings.is_empty());
    }

    #[test]
    fn evaluate_capture_preflight_honors_degraded_override() {
        let config = Config::default();
        let preflight = evaluate_capture_preflight(
            CaptureMode::Meeting,
            Some(RecordingIntent::Call),
            Some("Meet".into()),
            "Built-in Microphone".into(),
            true,
            &config,
        )
        .unwrap();

        assert!(preflight.blocking_reason.is_none());
        assert_eq!(preflight.blocking_kind, None);
        assert!(preflight.allow_degraded);
        assert!(!preflight.warnings.is_empty());
    }

    #[test]
    fn permission_preflight_granted_meeting_has_no_warning_or_block() {
        let preflight = evaluate_permission_preflight(
            RecordingIntent::Room,
            MacPermissionStatus::Granted,
            MacPermissionStatus::Granted,
            false,
        );

        assert!(preflight.blocking_reason.is_none());
        assert_eq!(preflight.blocking_kind, None);
        assert!(preflight.warnings.is_empty());
    }

    #[test]
    fn permission_preflight_denied_meeting_blocks_with_mic_fix() {
        let preflight = evaluate_permission_preflight(
            RecordingIntent::Room,
            MacPermissionStatus::Denied,
            MacPermissionStatus::Granted,
            false,
        );

        assert_eq!(
            preflight.blocking_kind,
            Some(CapturePreflightBlockKind::Permission)
        );
        let blocking_reason = preflight
            .blocking_reason
            .expect("denied mic should block meeting capture");
        assert!(blocking_reason.contains("microphone permission"));
        assert!(blocking_reason.contains("System Settings > Privacy & Security > Microphone"));
        assert!(preflight.warnings.is_empty());
    }

    #[test]
    fn permission_preflight_denied_system_only_call_warns_without_blocking() {
        let preflight = evaluate_permission_preflight(
            RecordingIntent::Call,
            MacPermissionStatus::Denied,
            MacPermissionStatus::Granted,
            true,
        );

        assert!(preflight.blocking_reason.is_none());
        assert_eq!(preflight.blocking_kind, None);
        assert_eq!(preflight.warnings.len(), 1);
        assert_eq!(preflight.warnings[0], MIC_PERMISSION_DEGRADED_CALL_WARNING);
        assert!(!preflight.warnings[0].contains("would capture silence"));
    }

    #[test]
    fn permission_preflight_denied_call_without_system_audio_blocks() {
        let preflight = evaluate_permission_preflight(
            RecordingIntent::Call,
            MacPermissionStatus::Denied,
            MacPermissionStatus::Granted,
            false,
        );

        assert!(preflight.blocking_reason.is_some());
        assert_eq!(
            preflight.blocking_kind,
            Some(CapturePreflightBlockKind::Permission)
        );
        assert!(preflight.warnings.is_empty());
    }

    #[test]
    fn permission_preflight_not_determined_meeting_warns_without_blocking() {
        let preflight = evaluate_permission_preflight(
            RecordingIntent::Room,
            MacPermissionStatus::NotDetermined,
            MacPermissionStatus::Granted,
            false,
        );

        assert!(preflight.blocking_reason.is_none());
        assert_eq!(preflight.blocking_kind, None);
        assert_eq!(preflight.warnings.len(), 1);
        assert!(preflight.warnings[0].contains("not yet confirmed microphone access"));
    }

    #[test]
    fn permission_preflight_stale_meeting_warns_without_blocking() {
        let preflight = evaluate_permission_preflight(
            RecordingIntent::Room,
            MacPermissionStatus::StaleOrRestartNeeded,
            MacPermissionStatus::Granted,
            false,
        );

        assert!(preflight.blocking_reason.is_none());
        assert_eq!(preflight.blocking_kind, None);
        assert_eq!(preflight.warnings.len(), 1);
        assert!(preflight.warnings[0].contains("not yet confirmed microphone access"));
    }

    #[test]
    fn permission_preflight_screen_recording_denied_call_warns_only() {
        let preflight = evaluate_permission_preflight(
            RecordingIntent::Call,
            MacPermissionStatus::Granted,
            MacPermissionStatus::Denied,
            true,
        );

        assert!(preflight.blocking_reason.is_none());
        assert_eq!(preflight.blocking_kind, None);
        assert_eq!(preflight.warnings.len(), 1);
        assert!(preflight.warnings[0].contains("Screen Recording permission"));
    }

    #[test]
    fn permission_preflight_preserves_call_mode_block_when_mic_is_granted() {
        let config = Config::default();
        let mut preflight = evaluate_capture_preflight(
            CaptureMode::Meeting,
            Some(RecordingIntent::Call),
            Some("Teams".into()),
            "Built-in Microphone".into(),
            false,
            &config,
        )
        .unwrap();
        let original_blocking_reason = preflight.blocking_reason.clone();
        let permission_preflight = evaluate_permission_preflight(
            preflight.intent,
            MacPermissionStatus::Granted,
            MacPermissionStatus::Granted,
            preflight.system_audio_ready,
        );

        if permission_preflight.blocking_reason.is_some() {
            preflight.blocking_reason = permission_preflight.blocking_reason;
        }
        preflight.warnings.extend(permission_preflight.warnings);

        assert_eq!(preflight.blocking_reason, original_blocking_reason);
        assert!(preflight.blocking_reason.is_some());
        assert_eq!(
            preflight.blocking_kind,
            Some(CapturePreflightBlockKind::CallRoute)
        );
    }

    #[test]
    fn native_call_capture_bypass_only_skips_call_route_blocks() {
        let config = Config::default();
        let mut preflight = evaluate_capture_preflight(
            CaptureMode::Meeting,
            Some(RecordingIntent::Call),
            Some("Teams".into()),
            "Built-in Microphone".into(),
            false,
            &config,
        )
        .unwrap();

        assert!(should_bypass_preflight_block_for_native_call_capture(
            &preflight, true
        ));

        preflight.blocking_kind = Some(CapturePreflightBlockKind::Permission);
        preflight.blocking_reason = Some(MIC_PERMISSION_BLOCKING_MESSAGE.into());
        assert!(!should_bypass_preflight_block_for_native_call_capture(
            &preflight, true
        ));

        preflight.blocking_kind = None;
        assert!(!should_bypass_preflight_block_for_native_call_capture(
            &preflight, true
        ));
    }

    #[test]
    fn microphone_only_preflight_granted_has_no_warning_or_block() {
        let preflight = evaluate_microphone_only_permission_preflight(MacPermissionStatus::Granted);

        assert!(preflight.blocking_reason.is_none());
        assert_eq!(preflight.blocking_kind, None);
        assert!(preflight.warnings.is_empty());
    }

    #[test]
    fn microphone_only_preflight_denied_blocks_with_permission_kind() {
        let preflight = evaluate_microphone_only_permission_preflight(MacPermissionStatus::Denied);

        assert_eq!(
            preflight.blocking_kind,
            Some(CapturePreflightBlockKind::Permission)
        );
        assert_eq!(
            preflight.blocking_reason.as_deref(),
            Some(MIC_PERMISSION_BLOCKING_MESSAGE)
        );
        assert!(preflight.warnings.is_empty());
    }

    #[test]
    fn microphone_only_preflight_not_determined_warns_without_blocking() {
        let preflight =
            evaluate_microphone_only_permission_preflight(MacPermissionStatus::NotDetermined);

        assert!(preflight.blocking_reason.is_none());
        assert_eq!(preflight.blocking_kind, None);
        assert_eq!(preflight.warnings.len(), 1);
        assert!(preflight.warnings[0].contains("not yet confirmed microphone access"));
    }

    #[test]
    fn native_call_capture_bypass_only_applies_to_call_auto_loopback_failure() {
        let mut config = Config::default();
        config.recording.sources = Some(crate::config::SourcesConfig {
            voice: Some("default".into()),
            call: Some("auto".into()),
        });

        let loopback_error =
            CaptureError::Io(std::io::Error::other(MISSING_DUAL_SOURCE_LOOPBACK_MESSAGE));
        assert!(should_bypass_loopback_preflight_for_native_call_capture(
            RecordingIntent::Call,
            true,
            &config,
            &loopback_error,
        ));

        assert!(!should_bypass_loopback_preflight_for_native_call_capture(
            RecordingIntent::Room,
            true,
            &config,
            &loopback_error,
        ));

        assert!(!should_bypass_loopback_preflight_for_native_call_capture(
            RecordingIntent::Call,
            false,
            &config,
            &loopback_error,
        ));

        config.recording.sources = Some(crate::config::SourcesConfig {
            voice: Some("default".into()),
            call: Some("BlackHole 2ch".into()),
        });
        assert!(!should_bypass_loopback_preflight_for_native_call_capture(
            RecordingIntent::Call,
            true,
            &config,
            &loopback_error,
        ));

        let different_error = CaptureError::Io(std::io::Error::other("different error"));
        config.recording.sources = Some(crate::config::SourcesConfig {
            voice: Some("default".into()),
            call: Some("auto".into()),
        });
        assert!(!should_bypass_loopback_preflight_for_native_call_capture(
            RecordingIntent::Call,
            true,
            &config,
            &different_error,
        ));
    }

    #[cfg(feature = "streaming")]
    #[test]
    fn dual_source_slot_for_chunk_ignores_wall_clock_jitter() {
        use crate::streaming::{AudioChunk, SourceRole};

        let base = 40;
        let first = AudioChunk {
            samples: vec![0.0; 1600],
            rms: 0.0,
            timestamp: Instant::now(),
            index: 7,
            source: SourceRole::Voice,
        };
        let delayed = AudioChunk {
            samples: vec![0.0; 1600],
            rms: 0.0,
            timestamp: Instant::now() + std::time::Duration::from_millis(175),
            index: 7,
            source: SourceRole::Call,
        };

        assert_eq!(dual_source_slot_for_chunk(base, &first), 47);
        assert_eq!(dual_source_slot_for_chunk(base, &delayed), 47);
    }

    #[cfg(feature = "streaming")]
    fn assert_dual_source_restart_preserves_stems(generation_lengths: &[u64]) {
        use crate::streaming::SourceRole;
        use std::time::Duration;

        // Vary samples by slot and source so a moved, dropped, or duplicated
        // chunk fails the test even if the final duration happens to be right.
        let sample = |slot: u64, source| {
            let magnitude = (slot % 16 + 1) as f32 / 32.0;
            match source {
                SourceRole::Voice => magnitude,
                SourceRole::Call => -magnitude,
                SourceRole::Default => unreachable!(),
            }
        };
        let recording_start = Instant::now();
        let make_chunk = |index, slot, source| AudioChunk {
            samples: vec![sample(slot, source); DUAL_SOURCE_SLOT_SAMPLES],
            rms: sample(slot, source).abs(),
            timestamp: recording_start + Duration::from_millis((slot + 1) * 100),
            index,
            source,
        };
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mixed.wav");
        let mut writers = DualCaptureWriters::new(&path).unwrap();
        let mut stats = DualSlotStats::default();
        let mut slots = DualSourceSlots::default();
        let (mut voice_tx, mut voice_rx) = crossbeam_channel::bounded(64);
        let (mut system_tx, mut system_rx) = crossbeam_channel::bounded(DUAL_SYSTEM_QUEUE_CAPACITY);
        let mut elapsed = 0;

        for (generation, &length) in generation_lengths.iter().enumerate() {
            let restarting = generation + 1 < generation_lengths.len();
            for index in 0..length {
                voice_tx
                    .try_send(make_chunk(index, elapsed + index, SourceRole::Voice))
                    .unwrap();
                if index + 1 == length && restarting {
                    // At the first restart only system audio is queued. At the
                    // second, both retired receivers hold a chunk.
                    if generation == 0 {
                        slots.drain(&voice_rx, &system_rx, || false);
                    }
                    system_tx
                        .try_send(make_chunk(index, elapsed + index, SourceRole::Call))
                        .unwrap();
                } else {
                    system_tx
                        .try_send(make_chunk(index, elapsed + index, SourceRole::Call))
                        .unwrap();
                    assert!(slots.drain(&voice_rx, &system_rx, || false));
                }
                slots
                    .flush_through(slots.safe_slot(), &mut writers, &None, &mut stats)
                    .unwrap();
            }
            elapsed += length;

            if restarting {
                drop(voice_tx);
                drop(system_tx);
                let retired_system_rx = system_rx.clone();
                (system_tx, system_rx) = slots.begin_next_generation(voice_rx, system_rx, || false);
                assert!(retired_system_rx.is_empty());
                assert!(!system_rx.same_channel(&retired_system_rx));
                (voice_tx, voice_rx) = crossbeam_channel::bounded(64);
            }
        }

        slots
            .flush_through(slots.last_slot(), &mut writers, &None, &mut stats)
            .unwrap();
        let (written, _) = writers.finalize().unwrap();
        let expected = elapsed * DUAL_SOURCE_SLOT_SAMPLES as u64;
        assert_eq!(written, expected);
        assert_eq!(stats.both, elapsed);
        assert!(stats.faults().is_empty());

        let paths = stem_paths_for(&path).unwrap();
        for (path, source) in [
            (paths.voice, SourceRole::Voice),
            (paths.system, SourceRole::Call),
        ] {
            let mut reader = hound::WavReader::open(path).unwrap();
            assert_eq!(u64::from(reader.duration()), expected);
            for (frame, actual) in reader.samples::<i16>().enumerate() {
                let slot = (frame / DUAL_SOURCE_SLOT_SAMPLES) as u64;
                assert_eq!(actual.unwrap(), (sample(slot, source) * 32767.0) as i16);
            }
        }
    }

    #[cfg(feature = "streaming")]
    #[test]
    fn dual_source_restart_does_not_pad_both_stems_from_a_queued_old_system_chunk() {
        assert_dual_source_restart_preserves_stems(&[400, 50]);
    }

    #[cfg(feature = "streaming")]
    #[test]
    fn dual_source_restart_twice_does_not_pad_the_middle_of_either_stem() {
        assert_dual_source_restart_preserves_stems(&[400, 50, 25]);
    }

    #[cfg(feature = "streaming")]
    #[test]
    fn the_recording_starts_with_the_first_microphone_sample_and_not_before() {
        use std::time::Duration;

        // A Bluetooth headset needs about a second to switch its microphone on.
        let started = Instant::now();
        let expected = started + Duration::from_millis(300);
        let first = || (Instant::now() >= expected).then_some(expected);
        let limit = Duration::from_secs(5);
        assert_eq!(first_sample_time(first, limit, || false), Some(expected));

        // A microphone that never delivers must not hold up the other side, and a
        // recording that stops does not wait for it at all.
        let limit = Duration::from_millis(100);
        assert_eq!(first_sample_time(|| None, limit, || false), None);
        let stopping = Instant::now();
        let limit = Duration::from_secs(60);
        assert_eq!(first_sample_time(|| None, limit, || true), None);
        assert!(stopping.elapsed() < Duration::from_secs(1));
    }

    /// `minutes stop` is another process, and a microphone can send nothing for seconds.
    #[cfg(feature = "streaming")]
    #[test]
    fn a_stop_from_another_process_ends_the_wait_for_the_microphone() {
        use std::time::Duration;

        crate::test_support::with_temp_home(|_| {
            let stop_flag = AtomicBool::new(false);
            let limit = Duration::from_secs(20);
            assert!(!stop_requested(&stop_flag));
            crate::pid::write_stop_sentinel().unwrap();
            let started = Instant::now();
            assert_eq!(
                first_sample_time(|| None, limit, || stop_requested(&stop_flag)),
                None
            );
            assert!(
                stop_flag.load(Ordering::Relaxed),
                "the screen capture reads the flag"
            );
            crate::pid::check_and_clear_sentinel();
            assert!(started.elapsed() < Duration::from_secs(5));
        });
    }

    #[cfg(feature = "streaming")]
    fn test_chunk(index: u64, level: f32, timestamp: Instant) -> AudioChunk {
        AudioChunk {
            samples: vec![level; DUAL_SOURCE_SLOT_SAMPLES],
            rms: level,
            timestamp,
            index,
            source: crate::streaming::SourceRole::Default,
        }
    }

    /// Writes the slots of `run` and returns the level of each 100 ms of both stems.
    #[cfg(feature = "streaming")]
    fn stem_levels(
        run: impl FnOnce(&mut DualSourceSlots, &mut DualCaptureWriters, &mut DualSlotStats),
    ) -> [Vec<i16>; 2] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("call.wav");
        let mut writers = DualCaptureWriters::new(&path).unwrap();
        let mut stats = DualSlotStats::default();
        let mut slots = DualSourceSlots::default();
        run(&mut slots, &mut writers, &mut stats);
        slots
            .flush_through(slots.last_slot(), &mut writers, &None, &mut stats)
            .unwrap();
        writers.finalize().unwrap();
        let paths = stem_paths_for(&path).unwrap();
        [paths.voice, paths.system].map(|path| {
            let samples = hound::WavReader::open(path).unwrap().into_samples::<i16>();
            let samples: Vec<i16> = samples.map(Result::unwrap).collect();
            let slots = samples.chunks(DUAL_SOURCE_SLOT_SAMPLES);
            slots.map(|slot| slot[0] / 327).collect()
        })
    }

    /// The headset goes off and on three times. The call side is one stream from
    /// begin to end, and each new microphone counts its chunks from zero.
    #[cfg(feature = "streaming")]
    #[test]
    fn the_call_side_goes_on_while_the_microphone_goes_away_again_and_again() {
        use std::time::Duration;

        let origin = Instant::now();
        let at = |slot: u64| origin + Duration::from_millis(slot * 100) + CHUNK_AGE;
        let [voice, system] = stem_levels(|slots, writers, stats| {
            slots.clock_origin = Some(origin);
            // The slots in which a microphone works.
            let on = [0..10, 50..60, 63..70, 90..100];
            for slot in 0..100 {
                slots.queue_system(test_chunk(slot, 0.2, at(slot)));
                if on.iter().any(|on| on.end == slot) {
                    slots.change_microphone(None, None, || false);
                }
                if let Some(on) = on.iter().find(|on| on.contains(&slot)) {
                    if slot == on.start {
                        slots.change_microphone(None, Some(origin), || false);
                    }
                    slots.queue_voice(test_chunk(slot - on.start, 0.1, at(slot)), false);
                } else {
                    assert_eq!(
                        slots.safe_slot(),
                        Some(slot - 3),
                        "the call side does not wait"
                    );
                }
                slots
                    .flush_through(slots.safe_slot(), writers, &None, stats)
                    .unwrap();
            }
        });
        let part = |level, slots| vec![level; slots];
        let expected = [
            (10, 10),
            (0, 40),
            (10, 10),
            (0, 3),
            (10, 7),
            (0, 20),
            (10, 10),
        ];
        let expected = expected.map(|(level, slots)| part(level, slots)).concat();
        assert_eq!(voice, expected);
        assert_eq!(system, part(20, 100));
    }

    /// Runs both sides for `length` slots. A side has audio in the slots of its list, and
    /// a stream that is new begins there when `opened` is set.
    #[cfg(feature = "streaming")]
    fn by_time(length: u64, on: [&[std::ops::Range<u64>]; 2], opened: bool) -> [Vec<i16>; 2] {
        let origin = Instant::now();
        let at = |slot: u64| origin + std::time::Duration::from_millis(slot * 100);
        stem_levels(|slots, writers, stats| {
            slots.by_time = Some(origin);
            let mut sent = [0; 2];
            for slot in 0..length {
                for (side, on) in on.iter().enumerate() {
                    let Some(on) = on.iter().find(|on| on.contains(&slot)) else {
                        continue;
                    };
                    if opened && slot == on.start && slot > 0 {
                        sent[side] = 0;
                        match side {
                            0 => slots.change_microphone(None, Some(origin), || false),
                            _ => slots.change_call_side(None),
                        }
                    }
                    let chunk = test_chunk(sent[side], [0.1, 0.2][side], at(slot));
                    sent[side] += 1;
                    match side {
                        0 => slots.queue_voice(chunk, false),
                        _ => slots.queue_system(chunk),
                    }
                }
                let complete = slots.complete_slot(at(slot), false);
                slots
                    .flush_through(complete, writers, &None, stats)
                    .unwrap();
                let waits = slot - slots.next_slot.unwrap().min(slot);
                assert!(waits <= 25, "{waits} slots wait at {slot}");
            }
            let end = slots.complete_slot(at(length - 1), true);
            slots.flush_through(end, writers, &None, stats).unwrap();
        })
    }

    #[cfg(feature = "streaming")]
    fn levels(length: u64, level: i16, on: &[std::ops::Range<u64>]) -> Vec<i16> {
        let heard = |slot| on.iter().any(|on| on.contains(&slot));
        (0..length)
            .map(|slot| if heard(slot) { level } else { 0 })
            .collect()
    }

    /// Each side goes away for a while, then both at once, and then to the end.
    #[cfg(feature = "streaming")]
    #[test]
    fn each_side_of_a_mac_call_is_silent_only_while_it_is_away() {
        let voice = [0..20, 50..100, 150..200];
        let call = [0..70, 90..120, 160..180];
        for opened in [true, false] {
            let stems = by_time(230, [&voice, &call], opened);
            assert_eq!(stems[0], levels(230, 10, &voice), "opened again: {opened}");
            assert_eq!(stems[1], levels(230, 20, &call), "opened again: {opened}");
        }
    }

    #[cfg(feature = "streaming")]
    #[test]
    fn a_mac_call_with_no_device_change_only_counts_chunks() {
        let start = Instant::now();
        let after = |millis| start + std::time::Duration::from_millis(millis);
        let mut slots = DualSourceSlots {
            by_time: Some(start),
            ..Default::default()
        };
        for index in 0..600 {
            // The clock of the microphone runs a little slow, and that of the tap fast.
            let jitter = [0, 70, 20, 250][index as usize % 4];
            slots.queue_voice(test_chunk(index, 0.1, after(index * 101 + jitter)), false);
            let call = after(150 + index * 99 + jitter);
            slots.queue_system(test_chunk(index, 0.2, call));
        }
        assert_eq!((slots.voice.shift, slots.system.shift), (0, 0));
        assert_eq!(slots.voice.last, Some(599));
        assert_eq!(slots.system.last, Some(599));
    }

    /// The first packets of a headset can come late, all at once, or never.
    #[cfg(feature = "streaming")]
    #[test]
    fn a_stall_when_a_side_joins_does_not_move_it() {
        let origin = Instant::now();
        let at = |millis: u64| origin + std::time::Duration::from_millis(millis);
        for (late, index_lost) in [(0, 0), (150, 0), (150, 1), (290, 2)] {
            let mut slots = DualSourceSlots {
                by_time: Some(origin),
                ..Default::default()
            };
            for slot in 0..60 {
                slots.queue_system(test_chunk(slot, 0.2, at(slot * 100)));
            }
            slots.change_microphone(None, Some(origin), || false);
            // The first chunk ends at 5 s, and it arrives late with the next ones.
            let (sender, receiver) = crossbeam_channel::bounded(64);
            for index in 0..8 - index_lost {
                let ends = 5_000 + (index + index_lost) * 100;
                let arrives = ends.max(5_000 + late);
                sender.send(test_chunk(index, 0.1, at(arrives))).unwrap();
            }
            slots.drain(&receiver, &crossbeam_channel::never(), || false);
            slots.complete_slot(at(5_800), true);
            assert_eq!(
                slots.voice.last,
                Some(57),
                "{late} ms late, {index_lost} lost"
            );
        }
    }

    /// The computer slept with no microphone, and it slept while one worked.
    #[test]
    fn an_in_person_recording_does_not_hold_the_time_of_sleep() {
        let queue = CaptureWriteQueue::new(CAPTURE_WRITE_QUEUE_SAMPLES);
        let at = |millis| queue.started + std::time::Duration::from_millis(millis);
        let packets = |times: std::ops::Range<u64>, joins: bool| {
            for (index, time) in times.step_by(10).enumerate() {
                queue.push_packet(&[0.1; 160], joins && index == 0, at(time + 10));
            }
        };
        packets(0..20, false);
        packets(3_600_000..3_600_020, false);
        // No microphone works for a second.
        queue.fill_until(queue.started, at(3_600_520));
        queue.fill_until(queue.started, at(3_601_020));
        // Then the computer sleeps, and a microphone joins after another half second.
        queue.fill_until(queue.started, at(7_200_000));
        packets(7_200_500..7_201_500, true);
        // The device stops for a second.
        packets(7_202_500..7_203_000, false);
        queue.finish();
        assert_eq!(
            in_order(queue),
            [
                (true, 40),
                (false, 1_500),
                (true, 1_000),
                (false, 1_000),
                (true, 500)
            ]
        );
    }

    /// Audio and silence in the order of the file, with the length in ms.
    fn in_order(queue: CaptureWriteQueue) -> Vec<(bool, usize)> {
        let mut reader = CaptureReader::new(Arc::new(queue));
        let mut batch = [0.0; 1_600];
        let mut parts: Vec<(bool, usize)> = Vec::new();
        loop {
            let count = reader.take(&mut batch);
            if count == 0 {
                break;
            }
            for sample in &batch[..count] {
                let heard = *sample != 0.0;
                match parts.last_mut() {
                    Some((last, length)) if *last == heard => *length += 1,
                    _ => parts.push((heard, 1)),
                }
            }
        }
        // One sample less than a ms is the edge of a part.
        parts.retain(|(_, length)| *length > 1);
        parts
            .into_iter()
            .map(|(heard, length)| (heard, (length + 8) / 16))
            .collect()
    }

    /// The audio of a pause can come after it all at once, or a part of it, or nothing.
    #[test]
    fn late_audio_is_in_an_in_person_recording_once() {
        for pause in [100, 280, 380, 420, 600, 1_900] {
            for late in [0, pause / 2, pause] {
                let queue = CaptureWriteQueue::new(CAPTURE_WRITE_QUEUE_SAMPLES);
                let at = |millis| queue.started + std::time::Duration::from_millis(millis);
                for time in (0..5_000).step_by(10) {
                    let into = (time + 10_u64).saturating_sub(2_000);
                    if into <= pause - late && into > 0 {
                        continue;
                    }
                    let arrives = if into > 0 && into < pause {
                        2_000 + pause
                    } else {
                        time + 10
                    };
                    queue.push_packet(&[0.1; 160], false, at(arrives));
                }
                queue.finish();
                let parts = in_order(queue);
                let lost = pause - late;
                let length: usize = parts.iter().map(|(_, length)| length).sum();
                if lost == 0 {
                    assert_eq!(parts, [(true, 5_000)], "{pause} ms, {late} ms late");
                } else if pause > 410 {
                    // The silence is where the audio is lost.
                    let expected = [
                        (true, 2_000),
                        (false, lost as usize),
                        (true, 3_000 - lost as usize),
                    ];
                    assert_eq!(parts, expected, "{pause} ms, {late} ms late");
                } else {
                    assert_eq!(length, 5_000 - lost as usize, "a short pause is not filled");
                }
            }
        }
    }

    /// The tap of macOS waits for the first sound of the call. The microphone is written
    /// in the meantime, and the call joins at the right time.
    #[cfg(feature = "streaming")]
    #[test]
    fn a_mac_call_that_starts_with_silence_is_in_step() {
        let origin = Instant::now();
        let at = |slot: u64| origin + std::time::Duration::from_millis(slot * 100);
        for quiet in [5, 9, 10, 16, 50, 380] {
            let length = quiet + 100;
            let call = [quiet..quiet + 20, quiet + 50..length];
            let [voice, system] = stem_levels(|slots, writers, stats| {
                slots.by_time = Some(origin);
                let mut sent = 0;
                for slot in 0..length {
                    slots.queue_voice(test_chunk(slot, 0.1, at(slot)), false);
                    if call.iter().any(|call| call.contains(&slot)) {
                        slots.queue_system(test_chunk(sent, 0.2, at(slot)));
                        sent += 1;
                    }
                    let complete = slots.complete_slot(at(slot), false);
                    slots
                        .flush_through(complete, writers, &None, stats)
                        .unwrap();
                    let waits = slot - slots.next_slot.unwrap();
                    assert!(waits <= 25, "{waits} slots wait at {slot}");
                }
            });
            assert_eq!(voice, vec![10; length as usize]);
            assert_eq!(
                system,
                levels(length, 20, &call),
                "{quiet} slots of silence"
            );
        }
    }

    /// With sound from the start, all three files are the same as with chunks that are only
    /// counted, whatever the delay of the first audio and the jitter are.
    #[cfg(feature = "streaming")]
    #[test]
    fn a_mac_call_that_starts_with_sound_is_the_same_byte_for_byte() {
        let origin = Instant::now();
        let at = |millis: u64| origin + std::time::Duration::from_millis(millis);
        let record = |by_time: Option<Instant>, opened: u64, delay: u64| {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("call.wav");
            let mut writers = DualCaptureWriters::new(&path).unwrap();
            let mut stats = DualSlotStats::default();
            let mut slots = DualSourceSlots {
                by_time,
                ..Default::default()
            };
            let mut arrivals: Vec<(u64, bool, u64)> = (0..300)
                .flat_map(|index| {
                    let jitter = |factor| index * factor % 90;
                    let voice = 100 + index * 100 + jitter(37);
                    let call = opened + delay + 100 + index * 100 + jitter(53);
                    [(voice, true, index), (call, false, index)]
                })
                .collect();
            arrivals.sort_unstable();
            for (time, is_voice, index) in arrivals {
                let mut chunk = test_chunk(index, 0.0, at(time));
                let noise = |i: usize| ((i as u64 * 7_919 + index * 104_729) % 2_001) as f32;
                let sample = |i| (noise(i) - 1_000.0) / 4_000.0;
                chunk.samples = (0..DUAL_SOURCE_SLOT_SAMPLES).map(sample).collect();
                if is_voice {
                    slots.queue_voice(chunk, false);
                } else {
                    slots.queue_system(chunk);
                }
                let complete = slots.complete_slot(at(time), false);
                let written = slots.flush_through(complete, &mut writers, &None, &mut stats);
                written.unwrap();
            }
            let end = slots.complete_slot(at(31_000), true);
            let written = slots.flush_through(end, &mut writers, &None, &mut stats);
            written.unwrap();
            writers.finalize().unwrap();
            let stems = stem_paths_for(&path).unwrap();
            [path, stems.voice, stems.system].map(|path| std::fs::read(path).unwrap())
        };
        // How long it took to open the tap, and then until its first packet.
        for opened in [0, 90, 400, 2_000] {
            for delay in [0, 40, 150, 300] {
                let counted = record(None, opened, delay);
                assert!(counted[0].len() > 300 * 2 * DUAL_SOURCE_SLOT_SAMPLES);
                let placed = record(Some(at(opened)), opened, delay);
                assert!(counted == placed, "opened {opened} ms, delay {delay} ms");
            }
        }
    }

    /// The clock of Windows counts the sleep and that of macOS does not. The last chunks
    /// from before the sleep can arrive after it.
    #[cfg(feature = "streaming")]
    #[test]
    fn a_call_that_is_placed_by_time_does_not_hold_the_time_of_sleep() {
        let origin = Instant::now();
        for (counts_sleep, slept) in [(false, 0), (true, 3_600_000)] {
            let at = |slot: u64| {
                let slept = if slot >= 40 { slept } else { 0 };
                origin + std::time::Duration::from_millis(slot * 100 + slept)
            };
            let stems = stem_levels(|slots, writers, stats| {
                slots.by_time = Some(origin);
                slots.counts_sleep = counts_sleep;
                for slot in 0..100 {
                    // The headset is away from slot 60 on, and back at slot 70.
                    let voice = match slot {
                        0..=59 => Some(slot),
                        70.. => Some(slot - 70),
                        _ => None,
                    };
                    if slot == 60 || slot == 70 {
                        slots.change_microphone(None, None, || false);
                    }
                    if let Some(index) = voice {
                        slots.queue_voice(test_chunk(index, 0.1, at(slot)), false);
                    }
                    // This chunk is from before the sleep, and the one above is not.
                    if slot == 40 {
                        slots.queue_system(test_chunk(39, 0.2, at(39)));
                    }
                    if slot != 39 {
                        slots.queue_system(test_chunk(slot, 0.2, at(slot)));
                    }
                    let complete = slots.complete_slot(at(slot), false);
                    slots
                        .flush_through(complete, writers, &None, stats)
                        .unwrap();
                }
            });
            assert_eq!(stems[0], levels(100, 10, &[0..60, 70..100]));
            assert_eq!(stems[1], [20; 100]);
        }
    }

    /// The tap had nothing to send for some time. The rest of the call must not be older
    /// than what is written already.
    #[cfg(feature = "streaming")]
    #[test]
    fn a_tap_that_was_quiet_loses_nothing_after_that() {
        let origin = Instant::now();
        let at = |slot: u64| origin + std::time::Duration::from_millis(slot * 100);
        let [voice, call] = stem_levels(|slots, writers, stats| {
            slots.by_time = Some(origin);
            let mut sent = 0;
            for slot in 0..150 {
                slots.queue_voice(test_chunk(slot, 0.1, at(slot)), false);
                if !(20..100).contains(&slot) {
                    slots.queue_system(test_chunk(sent, 0.2, at(slot)));
                    sent += 1;
                }
                let complete = slots.complete_slot(at(slot), false);
                slots
                    .flush_through(complete, writers, &None, stats)
                    .unwrap();
            }
        });
        assert_eq!(voice, [10; 150]);
        assert_eq!(call, levels(150, 20, &[0..20, 100..150]));
    }

    /// A tap that sends nothing is broken only while something plays.
    #[cfg(feature = "streaming")]
    #[test]
    fn a_quiet_tap_is_not_opened_again_and_again() {
        use crate::system_audio_backend::{
            RouteDescription, StreamHandle, SystemAudioStreamHandle,
        };
        struct QuietTap;
        impl SystemAudioStreamHandle for QuietTap {
            fn has_error(&self) -> bool {
                false
            }
            fn route(&self) -> RouteDescription {
                RouteDescription {
                    capture_backend: "test".into(),
                    device_name: None,
                }
            }
            fn packets(&self) -> Option<u64> {
                Some(5)
            }
        }
        for (plays, rests) in [((|| true) as fn() -> bool, false), (|| false, true)] {
            let side = CallSide {
                stream: StreamHandle::new(QuietTap),
                chunks: crossbeam_channel::never(),
                name: "tap".into(),
                output: None,
                plays: Some(plays),
                quiet: std::cell::RefCell::new(Quiet::new()),
                first_audio: None,
            };
            let begin = Instant::now();
            while side.rests() != rests || begin.elapsed().as_millis() < 300 {
                assert!(
                    begin.elapsed().as_secs() < 20,
                    "something plays: {}",
                    !rests
                );
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        }
    }

    /// The call side does not count the time that the computer slept.
    #[cfg(feature = "streaming")]
    #[test]
    fn a_microphone_that_joins_after_sleep_is_not_placed_hours_later() {
        let origin = Instant::now();
        let mut slots = DualSourceSlots::default();
        for index in 0..50 {
            slots.queue_system(test_chunk(index, 0.2, origin));
        }
        slots.change_microphone(None, Some(origin), || false);
        let woke = origin + std::time::Duration::from_secs(3_600);
        slots.queue_voice(test_chunk(0, 0.1, woke), false);
        assert_eq!(slots.last_slot(), Some(49));
    }

    #[test]
    fn a_virtual_cable_does_not_stand_in_for_a_microphone() {
        for cable in [
            "CABLE Output (VB-Audio Virtual Cable)",
            "Stereo Mix (Realtek(R) Audio)",
            "BlackHole 2ch",
            "Voicemeeter Out B1",
            "Voicemeeter Out B1 (VB-Audio Voicemeeter VAIO)",
            "Hi-Fi Cable Output",
            "Virtual Audio Device",
        ] {
            assert!(!can_stand_in(cable), "{cable}");
        }
        // The name of a headset can say what it does, or be a brand.
        assert!(can_stand_in("Microphone (HyperX Virtual Surround Sound)"));
        let is_brand = !cfg!(target_os = "linux");
        assert_eq!(can_stand_in("PULSE 3D Wireless Headset"), is_brand);
        assert_eq!(can_stand_in("PulseAudio Sound Server"), is_brand);
        for microphone in [
            "Microphone Array (Realtek(R) Audio)",
            "MacBook Pro Microphone",
        ] {
            assert!(can_stand_in(microphone), "{microphone}");
        }
    }

    /// See `listed_device`. CI has no microphone.
    #[cfg(all(feature = "streaming", target_os = "windows"))]
    #[test]
    fn the_microphone_of_a_call_is_never_the_virtual_default_device() {
        use cpal::traits::HostTrait;
        let Some(virtual_default) = cached_default_host().default_input_device() else {
            return;
        };
        let microphones = Microphones { wanted: None };
        assert!(microphones.wanted_device().unwrap() != virtual_default);
        assert!(microphones.preferred().is_some());
    }

    #[cfg(feature = "streaming")]
    #[test]
    fn a_microphone_that_starts_late_joins_at_the_right_time() {
        use std::time::Duration;

        let origin = Instant::now();
        let [voice, _] = stem_levels(|slots, _, _| {
            slots.clock_origin = Some(origin);
            for index in 0..80 {
                slots.queue_system(test_chunk(index, 0.2, origin));
            }
            for index in 0..30 {
                let captured = Duration::from_millis(5_000 + index * 100);
                slots.queue_voice(test_chunk(index, 0.1, origin + captured + CHUNK_AGE), false);
            }
        });
        assert_eq!(voice, [vec![0; 50], vec![10; 30]].concat());

        // A normal start has only a few milliseconds of error, and no shift.
        let on_time = origin + CHUNK_AGE + Duration::from_millis(15);
        assert_eq!(slots_before(origin, on_time), 0);
    }

    #[cfg(feature = "streaming")]
    #[test]
    fn a_call_side_with_no_sound_at_all_is_reported() {
        use crate::system_audio_backend::CaptureBackendKind::{CoreAudioTap, WasapiLoopback};

        let mut silent = StemContent::default();
        silent.record(&[0; 1_600]);
        let mut heard = silent;
        heard.record(&[5]);
        assert!(call_side_is_empty("system", WasapiLoopback, &silent));
        assert!(!call_side_is_empty("system", WasapiLoopback, &heard));
        assert!(!call_side_is_empty("voice", WasapiLoopback, &silent));
        assert!(!call_side_is_empty("system", CoreAudioTap, &silent));
        let nothing = StemContent::default();
        assert!(!call_side_is_empty("system", WasapiLoopback, &nothing));
    }

    /// A Bluetooth output sends nothing while nobody speaks, and then it is
    /// replaced by another device. The stems must not notice either.
    #[cfg(feature = "streaming")]
    #[test]
    fn loopback_stem_stays_aligned_with_the_microphone_through_idle_time_and_a_device_change() {
        use crate::wasapi_loopback::{
            LoopbackEngine, LoopbackEvent, LoopbackPacket, Role, StreamId,
        };
        use std::time::Duration;

        const STEP_MS: u64 = 20;
        const LENGTH_MS: u64 = 40_000;
        let start = Instant::now();
        let at = |millis| start + Duration::from_millis(millis);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mixed.wav");
        let mut writers = DualCaptureWriters::new(&path).unwrap();
        let mut stats = DualSlotStats::default();
        let mut slots = DualSourceSlots::default();
        let (voice_tx, voice_rx) = crossbeam_channel::bounded(64);
        let (system_tx, system_rx) = crossbeam_channel::bounded(DUAL_SYSTEM_QUEUE_CAPACITY);
        let mut engine = LoopbackEngine::new(start, system_tx);

        let mut stream = StreamId {
            role: Role::Default,
            generation: 0,
        };
        for now in (0..LENGTH_MS).step_by(STEP_MS as usize) {
            // Each side speaks at 35 s, through a 44.1 kHz device by then.
            let level = match now {
                0..=999 => 0.25,
                35_000..=36_999 => 0.5,
                _ => 0.0,
            };
            let rate = if now < 20_000 { 48_000 } else { 44_100 };
            if now == 20_000 {
                engine.handle(
                    LoopbackEvent::StreamFailed {
                        stream,
                        reason: "changed".into(),
                    },
                    at(now),
                );
            }
            for wanted in engine.tick(at(now)) {
                if wanted.role == Role::Communications {
                    continue;
                }
                stream = wanted;
                let device = "Speakers".into();
                engine.handle(LoopbackEvent::Opened { stream, device }, at(now));
            }
            if level > 0.0 {
                for captured in [now, now + 10] {
                    let packet = LoopbackPacket {
                        captured_at: at(captured),
                        received_at: at(captured + 10),
                        sample_rate: rate,
                        samples: vec![level; rate as usize / 100],
                    };
                    engine.handle(LoopbackEvent::Packet { stream, packet }, at(now));
                }
            }
            if (now + STEP_MS).is_multiple_of(100) {
                voice_tx
                    .try_send(AudioChunk {
                        samples: vec![level; DUAL_SOURCE_SLOT_SAMPLES],
                        rms: level,
                        timestamp: at(now),
                        index: now / 100,
                        source: crate::streaming::SourceRole::Voice,
                    })
                    .unwrap();
            }
            slots.drain(&voice_rx, &system_rx, || false);
            slots
                .flush_through(slots.safe_slot(), &mut writers, &None, &mut stats)
                .unwrap();
        }
        slots
            .flush_through(slots.last_slot(), &mut writers, &None, &mut stats)
            .unwrap();
        assert_eq!(stream.generation, 2);
        assert!(stats.system_gap_longest <= 4, "the mixer never starved");
        writers.finalize().unwrap();

        let paths = stem_paths_for(&path).unwrap();
        let [voice, system] = [paths.voice, paths.system].map(|path| {
            let samples: Vec<i16> = hound::WavReader::open(path)
                .unwrap()
                .into_samples::<i16>()
                .map(Result::unwrap)
                .collect();
            assert_eq!(samples.len() as u64, LENGTH_MS * 16);
            samples
        });
        for (level, near) in [(0.25_f32, 0), (0.5, 35_000 * 16)] {
            let begins = |stem: &[i16]| {
                let loud = (level * 32767.0 * 0.9) as i16;
                stem.iter()
                    .enumerate()
                    .position(|(index, sample)| index >= near && *sample > loud)
                    .unwrap()
            };
            let (voice, system) = (begins(&voice), begins(&system));
            assert_eq!(voice, near);
            assert!(system.abs_diff(voice) <= 32, "{system} and {voice}");
        }
    }

    #[cfg(feature = "streaming")]
    #[test]
    fn dual_source_slots_preserves_slot_zero_when_slot_one_arrives_first_and_never_leaks_orphans() {
        use crate::streaming::SourceRole;

        let make = |index, source, val: f32| AudioChunk {
            samples: vec![val; 4],
            index,
            rms: val.abs(),
            timestamp: Instant::now(),
            source,
        };
        let mut slots = DualSourceSlots::default();
        let mut stats = DualSlotStats::default();
        let mut emitted = Vec::new();

        // Voice delivers index 1 before system delivers index 0 (e.g. startup skew).
        slots.queue_voice(make(1, SourceRole::Voice, 0.5), false);
        slots.queue_system(make(0, SourceRole::Call, 0.25));
        slots.queue_system(make(1, SourceRole::Call, 0.25));

        // Flush up to safe_slot() (= 0), then arrive a stale duplicate/out-of-order
        // chunk for already-emitted slot 0: it must be dropped instead of leaking.
        slots
            .flush_slots_with::<()>(slots.safe_slot(), &mut stats, |slot, v, s| {
                emitted.push((slot, v.is_some(), s.is_some()));
                Ok(())
            })
            .unwrap();
        slots.queue_voice(make(0, SourceRole::Voice, 0.9), false);

        // Final flush must emit slot 1 and leave BOTH pending maps completely empty.
        slots
            .flush_slots_with::<()>(slots.last_slot(), &mut stats, |slot, v, s| {
                emitted.push((slot, v.is_some(), s.is_some()));
                Ok(())
            })
            .unwrap();

        assert_eq!(emitted, vec![(0, false, true), (1, true, true)]);
        assert!(
            slots.voice.samples.is_empty() && slots.system.samples.is_empty(),
            "final flush left orphaned entries in pending maps"
        );
    }

    #[cfg(feature = "streaming")]
    #[test]
    fn dual_source_slots_reconnect_and_ordering_is_exhaustively_proved() {
        use crate::streaming::SourceRole;
        use crate::verify::{explore_bfs, ExploreConfig, InvariantFailure, Model};
        use std::collections::BTreeSet;

        fn chunk(index: u64, source: SourceRole, val: f32) -> AudioChunk {
            AudioChunk {
                samples: vec![val],
                index,
                rms: val.abs(),
                timestamp: Instant::now(),
                source,
            }
        }

        #[derive(Debug, Clone, PartialEq, Eq, Hash)]
        struct CaptureSlotsState {
            generation: u8,
            slot_base: u64,
            next_slot: Option<u64>,
            flushed_any: bool,
            voice_last: Option<u64>,
            system_last: Option<u64>,
            voice_pending: Vec<u64>,
            system_pending: Vec<u64>,
            voice_gen_next: u64,
            system_gen_next: u64,
            emitted_count: u64,
            double_silence_slots: u64,
            skipped_a_chunk: bool,
            violation: Option<(&'static str, String)>,
        }

        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        enum SlotAction {
            VoiceChunk { muted: bool },
            VoiceSkipOneThenChunk,
            SystemChunk,
            FlushSafe,
            RestartGeneration { stale_system_in_retired_queue: bool },
            FinalFlush,
        }

        struct DualSourceModel {
            max_generations: u8,
            max_chunks_per_gen: u64,
        }

        impl DualSourceModel {
            fn hydrate(state: &CaptureSlotsState) -> DualSourceSlots {
                let mut voice = PendingSourceSlots {
                    last: state.voice_last,
                    samples: BTreeMap::new(),
                    ..PendingSourceSlots::default()
                };
                for &slot in &state.voice_pending {
                    voice.samples.insert(slot, vec![0.25]);
                }
                let mut system = PendingSourceSlots {
                    last: state.system_last,
                    samples: BTreeMap::new(),
                    ..PendingSourceSlots::default()
                };
                for &slot in &state.system_pending {
                    system.samples.insert(slot, vec![0.25]);
                }
                DualSourceSlots {
                    slot_base: state.slot_base,
                    next_slot: state.next_slot,
                    flushed_any: state.flushed_any,
                    voice,
                    system,
                    ..DualSourceSlots::default()
                }
            }
        }

        impl Model for DualSourceModel {
            type State = CaptureSlotsState;
            type Action = SlotAction;

            fn init(&self) -> Vec<Self::State> {
                vec![CaptureSlotsState {
                    generation: 0,
                    slot_base: 0,
                    next_slot: None,
                    flushed_any: false,
                    voice_last: None,
                    system_last: None,
                    voice_pending: Vec::new(),
                    system_pending: Vec::new(),
                    voice_gen_next: 0,
                    system_gen_next: 0,
                    emitted_count: 0,
                    double_silence_slots: 0,
                    skipped_a_chunk: false,
                    violation: None,
                }]
            }

            fn actions(&self, state: &Self::State, out: &mut Vec<Self::Action>) {
                if state.violation.is_some() {
                    return;
                }
                if state.voice_gen_next < self.max_chunks_per_gen {
                    out.push(SlotAction::VoiceChunk { muted: false });
                    out.push(SlotAction::VoiceChunk { muted: true });
                    if state.voice_gen_next == 0 && !state.flushed_any {
                        out.push(SlotAction::VoiceSkipOneThenChunk);
                    }
                }
                if state.system_gen_next < self.max_chunks_per_gen {
                    out.push(SlotAction::SystemChunk);
                }
                out.push(SlotAction::FlushSafe);
                if state.generation < self.max_generations
                    && (state.voice_gen_next > 0 || state.system_gen_next > 0)
                {
                    out.push(SlotAction::RestartGeneration {
                        stale_system_in_retired_queue: false,
                    });
                    out.push(SlotAction::RestartGeneration {
                        stale_system_in_retired_queue: true,
                    });
                }
                if !state.voice_pending.is_empty() || !state.system_pending.is_empty() {
                    out.push(SlotAction::FinalFlush);
                }
            }

            fn step(&self, state: &Self::State, action: &Self::Action) -> Option<Self::State> {
                let mut slots = Self::hydrate(state);
                let mut stats = DualSlotStats::default();
                let mut emitted_count = state.emitted_count;
                let mut double_silence_slots = state.double_silence_slots;
                let mut skipped_a_chunk = state.skipped_a_chunk;
                let mut generation = state.generation;
                let mut voice_gen_next = state.voice_gen_next;
                let mut system_gen_next = state.system_gen_next;
                let mut violation = None;

                match *action {
                    SlotAction::VoiceChunk { muted } => {
                        let idx = voice_gen_next;
                        voice_gen_next += 1;
                        slots.queue_voice(chunk(idx, SourceRole::Voice, 0.5), muted);
                        if muted {
                            let expected_slot = slots.slot_base + idx;
                            if let Some(buf) = slots.voice.samples.get(&expected_slot) {
                                if buf.iter().any(|&s| s != 0.0) {
                                    violation = Some((
                                        "muted_voice_zeroed",
                                        "muted voice chunk retained non-zero samples".into(),
                                    ));
                                }
                            }
                        }
                    }
                    SlotAction::VoiceSkipOneThenChunk => {
                        // Deliver index 1 before index 0 to test early-slot lowering.
                        skipped_a_chunk = true;
                        voice_gen_next = 2;
                        slots.queue_voice(chunk(1, SourceRole::Voice, 0.5), false);
                    }
                    SlotAction::SystemChunk => {
                        let idx = system_gen_next;
                        system_gen_next += 1;
                        slots.queue_system(chunk(idx, SourceRole::Call, 0.25));
                    }
                    SlotAction::FlushSafe => {
                        let mut prev_slot = state.next_slot.map(|n| n.saturating_sub(1));
                        slots
                            .flush_slots_with::<()>(slots.safe_slot(), &mut stats, |slot, v, s| {
                                if let Some(prev) = prev_slot {
                                    if state.flushed_any && slot != prev + 1 {
                                        violation = Some((
                                            "contiguous_slots",
                                            format!("non-contiguous slot {slot} after {prev}"),
                                        ));
                                    }
                                }
                                prev_slot = Some(slot);
                                emitted_count += 1;
                                if v.is_none() && s.is_none() {
                                    double_silence_slots += 1;
                                }
                                Ok(())
                            })
                            .unwrap();
                    }
                    SlotAction::RestartGeneration {
                        stale_system_in_retired_queue,
                    } => {
                        let (_vtx, vrx) = crossbeam_channel::bounded::<AudioChunk>(4);
                        let (stx, srx) = crossbeam_channel::bounded::<AudioChunk>(4);
                        if stale_system_in_retired_queue {
                            // Simulate a chunk from the retiring stream still sitting in
                            // its channel during teardown (#1374 / #1376).
                            let _ = stx.try_send(chunk(system_gen_next, SourceRole::Call, 0.25));
                        }
                        let (_new_stx, _new_srx) = slots.begin_next_generation(vrx, srx, || false);
                        generation += 1;
                        voice_gen_next = 0;
                        system_gen_next = 0;
                    }
                    SlotAction::FinalFlush => {
                        slots
                            .flush_slots_with::<()>(slots.last_slot(), &mut stats, |_slot, v, s| {
                                emitted_count += 1;
                                if v.is_none() && s.is_none() {
                                    double_silence_slots += 1;
                                }
                                Ok(())
                            })
                            .unwrap();
                        if !slots.voice.samples.is_empty() || !slots.system.samples.is_empty() {
                            violation = Some((
                                "no_orphaned_slots_after_final_flush",
                                format!(
                                    "orphaned slots remained: voice={:?}, system={:?}",
                                    slots.voice.samples.keys().collect::<Vec<_>>(),
                                    slots.system.samples.keys().collect::<Vec<_>>()
                                ),
                            ));
                        }
                    }
                }

                // Every pending key must be >= next_slot whenever next_slot is set.
                if violation.is_none() {
                    if let Some(next_slot) = slots.next_slot {
                        let orphans: BTreeSet<u64> = slots
                            .voice
                            .samples
                            .keys()
                            .chain(slots.system.samples.keys())
                            .copied()
                            .filter(|&k| k < next_slot)
                            .collect();
                        if !orphans.is_empty() {
                            violation = Some((
                                "no_unreachable_pending_slots",
                                format!(
                                    "pending slots {orphans:?} fell behind next_slot {next_slot}"
                                ),
                            ));
                        }
                    }
                }

                Some(CaptureSlotsState {
                    generation,
                    slot_base: slots.slot_base,
                    next_slot: slots.next_slot,
                    flushed_any: slots.flushed_any,
                    voice_last: slots.voice.last,
                    system_last: slots.system.last,
                    voice_pending: slots.voice.samples.keys().copied().collect(),
                    system_pending: slots.system.samples.keys().copied().collect(),
                    voice_gen_next,
                    system_gen_next,
                    emitted_count,
                    double_silence_slots,
                    skipped_a_chunk,
                    violation,
                })
            }

            fn check(&self, state: &Self::State, broken: &mut Vec<InvariantFailure>) {
                if let Some((inv, detail)) = &state.violation {
                    broken.push(InvariantFailure::new(inv, detail.clone()));
                    return;
                }
                if !state.skipped_a_chunk && state.double_silence_slots > 0 {
                    broken.push(InvariantFailure::new(
                        "no_double_silence_slot_from_restart",
                        format!(
                            "emitted {} double-silence slot(s) across contiguous restart",
                            state.double_silence_slots
                        ),
                    ));
                }
            }
        }

        let verdict = explore_bfs(
            &DualSourceModel {
                max_generations: 1,
                max_chunks_per_gen: 2,
            },
            ExploreConfig {
                max_states: 15_000,
                max_depth: 14,
            },
        );
        verdict.assert_proved("dual_source_slots_reconnect_and_ordering");
    }

    #[cfg(feature = "streaming")]
    #[test]
    fn dual_source_remote_audio_never_masks_a_silent_microphone() {
        use crate::mic_silence::{MicSilenceAlertKind, MicSilenceDetector, MicSilenceEvent};

        let speech: Vec<f32> = (0..DUAL_SOURCE_SLOT_SAMPLES)
            .map(|i| 0.2 * (i as f32 * 0.17).sin())
            .collect();
        let silence = vec![0.0f32; DUAL_SOURCE_SLOT_SAMPLES];

        // Replays one minute of slots through the real writer and the detector.
        let run = |voice: &[f32], system: &[f32]| {
            let dir = tempfile::tempdir().unwrap();
            let mut writers = DualCaptureWriters::new(&dir.path().join("call.wav")).unwrap();
            let mut detector = MicSilenceDetector::default();
            let start = Instant::now();
            let event = (0..600u64).find_map(|slot| {
                writers.write_slot(voice, system, &None).unwrap();
                detector.observe(
                    start + std::time::Duration::from_millis(slot * 100),
                    writers.source_levels.mic_sample(false),
                )
            });
            (writers.source_levels, event)
        };

        let (levels, event) = run(&silence, &speech);
        assert_eq!(levels.voice, 0);
        assert!(levels.system >= 2);
        assert!(
            levels.mic_sample(false).remote_audio_active,
            "system audio must be reported as remote activity"
        );
        assert!(
            matches!(event, Some(MicSilenceEvent::Alert(alert))
                if alert.kind == MicSilenceAlertKind::NeverHeard),
            "a loud call must not hide a dead microphone, got {event:?}"
        );

        let (levels, event) = run(&speech, &silence);
        assert!(levels.voice >= 2);
        assert!(!levels.mic_sample(false).remote_audio_active);
        assert_eq!(event, None, "a working microphone must not alert");
    }

    fn test_config() -> crate::config::RecordingConfig {
        crate::config::RecordingConfig {
            silence_reminder_secs: 10,
            silence_threshold: 3,
            silence_auto_stop_secs: 30,
            max_duration_secs: 60,
            min_disk_space_mb: 0,
            ..Default::default()
        }
    }

    #[test]
    fn safety_guard_no_action_when_audio_present() {
        let config = test_config();
        let mut guard = RecordingSafetyGuard::new(&config, Path::new("/tmp/test.wav"));
        assert!(matches!(guard.check(50, false), SafetyAction::None));
    }

    #[test]
    fn safety_guard_escalating_nudge_schedule() {
        assert_eq!(nudge_threshold_secs(300, 0), 300);
        assert_eq!(nudge_threshold_secs(300, 1), 900);
        assert_eq!(nudge_threshold_secs(300, 2), 1800);
        assert_eq!(nudge_threshold_secs(300, 3), 1800);
    }

    #[test]
    fn safety_guard_suppresses_for_active_call() {
        let config = test_config();
        let mut guard = RecordingSafetyGuard::new(&config, Path::new("/tmp/test.wav"))
            .with_intent(RecordingIntent::Call);
        assert!(matches!(guard.check(0, true), SafetyAction::None));
    }

    /// Each step is one pass of a recording loop. Returns the passes with an action, the
    /// questions for a call app, and how long the last pass was.
    fn guard_a_call(
        seconds: u64,
        level: impl Fn(u64) -> u32,
        call_app: impl Fn(u64) -> bool,
    ) -> (Vec<(u64, SafetyAction)>, Vec<u64>) {
        let config = crate::config::RecordingConfig {
            min_disk_space_mb: 0,
            max_duration_secs: 0,
            ..Default::default()
        };
        let mut guard = RecordingSafetyGuard::new(&config, Path::new("test.wav"))
            .with_intent(RecordingIntent::Call);
        let mut watch = CallAppWatch::new();
        let start = Instant::now();
        let (mut actions, mut questions) = (Vec::new(), Vec::new());
        for pass in 0..seconds * 10 {
            let (second, now) = (
                pass / 10,
                start + std::time::Duration::from_millis(pass * 100),
            );
            let active = watch.is_active_at(&guard, now, || {
                questions.push(second);
                let active = call_app(second);
                move || active
            });
            while watch.asking.is_busy() {
                std::thread::yield_now();
            }
            match guard.check_at(level(pass), active, now) {
                SafetyAction::None => {}
                action => actions.push((second, action)),
            }
        }
        (actions, questions)
    }

    /// It started a process 10 to 20 times per second before.
    #[test]
    fn a_call_with_sound_never_asks_for_the_call_app() {
        // Somebody speaks for a minute, and then nobody does for four.
        let level = |pass: u64| if pass % 3_000 < 600 { 50 } else { 0 };
        let (actions, questions) = guard_a_call(3_600, level, |_| panic!("asked"));
        assert_eq!((actions.len(), questions.len()), (0, 0));
        // An in-person recording never needs it, also when it is silent.
        let mut guard = RecordingSafetyGuard::new(&Default::default(), Path::new("test.wav"));
        let start = Instant::now();
        guard.check_at(0, false, start);
        assert!(!guard.needs_call_app(start + std::time::Duration::from_secs(9_000)));
    }

    #[test]
    fn a_silent_call_is_left_alone_until_the_call_app_is_gone() {
        let (actions, questions) = guard_a_call(7_200, |_| 0, |second| second < 5_000);
        // The nudges and the auto-stop come as before, at most 15 seconds late.
        let times: Vec<u64> = actions.iter().map(|(second, _)| *second).collect();
        assert!((5_000..=5_016).contains(&times[0]), "{times:?}");
        assert!(matches!(actions[0].1, SafetyAction::Warning(_)));
        let stop = actions
            .iter()
            .find(|(_, action)| matches!(action, SafetyAction::Stop(..)));
        assert_eq!(stop.unwrap().0, times[0] + GRACE_PERIOD_SECS);
        assert!(questions[0] >= 280, "the answer matters after five minutes");
        assert!(questions.windows(2).all(|pair| pair[1] - pair[0] >= 15));
    }

    #[test]
    fn the_recording_does_not_wait_for_the_process_list() {
        let mut guard = RecordingSafetyGuard::new(&Default::default(), Path::new("test.wav"))
            .with_intent(RecordingIntent::Call);
        let mut watch = CallAppWatch::new();
        let start = Instant::now();
        guard.check_at(0, false, start);
        let hangs = || {
            || -> bool {
                loop {
                    std::thread::park();
                }
            }
        };
        let mut asked = 0;
        for second in 290..1_000 {
            let now = start + std::time::Duration::from_secs(second);
            let active = watch.is_active_at(&guard, now, || {
                asked += 1;
                hangs()
            });
            assert!(active, "no answer is no reason to stop a call");
        }
        assert!(start.elapsed().as_secs() < 5);
        assert!((1..=20).contains(&asked), "{asked} threads");
    }

    #[test]
    fn safety_guard_extend_resets_silence() {
        let config = test_config();
        let mut guard = RecordingSafetyGuard::new(&config, Path::new("/tmp/test.wav"));
        guard.check(0, false);
        assert!(guard.silence_start.is_some());
        guard.extend();
        assert!(guard.silence_start.is_none());
        assert_eq!(guard.nudge_count, 0);
    }

    #[test]
    fn safety_guard_audio_resume_resets_silence() {
        let config = test_config();
        let mut guard = RecordingSafetyGuard::new(&config, Path::new("/tmp/test.wav"));
        guard.check(0, false);
        assert!(guard.silence_start.is_some());
        guard.check(50, false);
        assert!(guard.silence_start.is_none());
    }

    #[test]
    fn safety_guard_time_cap_warning_at_90_percent() {
        let config = crate::config::RecordingConfig {
            max_duration_secs: 10,
            silence_reminder_secs: 0,
            silence_auto_stop_secs: 0,
            min_disk_space_mb: 0,
            ..Default::default()
        };
        let mut guard = RecordingSafetyGuard::new(&config, Path::new("/tmp/test.wav"));
        guard.recording_start = Instant::now() - std::time::Duration::from_secs(9);
        let action = guard.check(50, false);
        assert!(matches!(action, SafetyAction::Warning(_)));
        assert!(guard.time_cap_warned);
    }

    #[test]
    fn safety_guard_time_cap_stops_at_limit() {
        let config = crate::config::RecordingConfig {
            max_duration_secs: 10,
            silence_reminder_secs: 0,
            silence_auto_stop_secs: 0,
            min_disk_space_mb: 0,
            ..Default::default()
        };
        let mut guard = RecordingSafetyGuard::new(&config, Path::new("/tmp/test.wav"));
        guard.recording_start = Instant::now() - std::time::Duration::from_secs(11);
        guard.time_cap_warned = true;
        let action = guard.check(50, false);
        assert!(matches!(
            action,
            SafetyAction::Stop(StopReason::TimeCapReached, _)
        ));
    }

    #[test]
    fn native_time_and_disk_guard_warns_then_stops_without_silence_inference() {
        let config = crate::config::RecordingConfig {
            max_duration_secs: 10,
            min_disk_space_mb: 0,
            silence_reminder_secs: 1,
            silence_auto_stop_secs: 1,
            ..Default::default()
        };
        let mut guard = RecordingSafetyGuard::new(&config, Path::new("/tmp/test.wav"));
        let warning_at = guard.recording_start + std::time::Duration::from_secs(9);
        assert!(matches!(
            guard.check_time_and_disk_at(warning_at),
            SafetyAction::Warning(_)
        ));
        assert!(matches!(
            guard.check_time_and_disk_at(warning_at),
            SafetyAction::None
        ));
        assert!(guard.silence_start.is_none());
        let expired_at = guard.recording_start + std::time::Duration::from_secs(10);
        assert!(matches!(
            guard.check_time_and_disk_at(expired_at),
            SafetyAction::Stop(StopReason::TimeCapReached, _)
        ));
        let unlimited = crate::config::RecordingConfig {
            max_duration_secs: 0,
            min_disk_space_mb: 0,
            ..config
        };
        let mut guard = RecordingSafetyGuard::new(&unlimited, Path::new("/tmp/test.wav"));
        let much_later = guard.recording_start + std::time::Duration::from_secs(7201);
        assert!(matches!(
            guard.check_time_and_disk_at(much_later),
            SafetyAction::None
        ));
    }

    #[test]
    fn native_time_and_disk_guard_stops_for_low_disk() {
        let dir = tempfile::tempdir().unwrap();
        let config = crate::config::RecordingConfig {
            max_duration_secs: 0,
            min_disk_space_mb: u64::MAX,
            ..Default::default()
        };
        let mut guard = RecordingSafetyGuard::new(&config, dir.path());
        let disk_check_at = guard.last_disk_check + std::time::Duration::from_secs(61);
        assert!(matches!(
            guard.check_time_and_disk_at(disk_check_at),
            SafetyAction::Stop(StopReason::DiskSpaceLow, _)
        ));
    }

    #[test]
    fn stem_size_guard_warns_once_then_stops_below_the_wav_limit() {
        let mut guard = StemSizeGuard::new();
        assert!(matches!(guard.check(1024), SafetyAction::None));
        let stop_at = WAV_STEM_BYTE_LIMIT - STEM_STOP_HEADROOM_BYTES;
        assert!(matches!(
            guard.check(stop_at / 10 * 9),
            SafetyAction::Warning(_)
        ));
        // The warning fires once.
        assert!(matches!(
            guard.check(stop_at / 10 * 9 + 1),
            SafetyAction::None
        ));
        assert!(matches!(
            guard.check(stop_at),
            SafetyAction::Stop(StopReason::StemSizeLimit, _)
        ));
        // Two minutes of 96 kHz mono f32 still fit between the stop point and
        // the header limit: far more than the 5 s check interval plus stop.
        assert!(stop_at + 2 * 60 * 96_000 * 4 < WAV_STEM_BYTE_LIMIT);
    }

    #[test]
    fn time_cap_warning_handles_large_configured_values() {
        let config = crate::config::RecordingConfig {
            max_duration_secs: u64::MAX,
            min_disk_space_mb: 0,
            ..Default::default()
        };
        let mut guard = RecordingSafetyGuard::new(&config, Path::new("/tmp/test.wav"));
        assert!(matches!(guard.check_time_and_disk(), SafetyAction::None));
    }

    #[test]
    fn safety_guard_disabled_when_zeros() {
        let config = crate::config::RecordingConfig {
            silence_reminder_secs: 0,
            silence_auto_stop_secs: 0,
            max_duration_secs: 0,
            min_disk_space_mb: 0,
            ..Default::default()
        };
        let mut guard = RecordingSafetyGuard::new(&config, Path::new("/tmp/test.wav"));
        assert!(matches!(guard.check(0, false), SafetyAction::None));
    }

    #[test]
    fn safety_guard_call_intent_doubles_auto_stop_threshold() {
        let config = test_config();
        let mut guard = RecordingSafetyGuard::new(&config, Path::new("/tmp/test.wav"))
            .with_intent(RecordingIntent::Call);
        guard.silence_start = Some(Instant::now() - std::time::Duration::from_secs(31));
        let action = guard.check(0, false);
        assert!(!matches!(
            action,
            SafetyAction::Stop(StopReason::Silence, _)
        ));
    }

    #[test]
    fn available_disk_space_returns_some_for_valid_path() {
        let result = available_disk_space_mb(&std::env::temp_dir());
        assert!(result.is_some());
        assert!(result.unwrap() > 0);
    }

    // Skipped on Windows CI: calling cpal twice in the same process (here + health test)
    // triggers STATUS_ACCESS_VIOLATION on runners without audio hardware.
    #[test]
    #[cfg_attr(target_os = "windows", ignore)]
    fn list_input_devices_returns_vec_of_strings() {
        let devices = list_input_devices();
        // Should return a Vec<String> (may be empty in CI, but must not panic)
        assert!(devices.iter().all(|d| !d.is_empty()));
    }

    /// Round-trip: `set_preferred_host_id` is observable via `preferred_host_id`.
    /// Uses a serial guard because `PREFERRED_HOST` is process-wide static and
    /// other parallel tests could otherwise race the read/write.
    #[test]
    fn preferred_host_cache_round_trips() {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _g = LOCK.lock().unwrap();

        let prior = preferred_host_id();
        let id = cached_default_host().id();
        set_preferred_host_id(id);
        assert_eq!(preferred_host_id(), Some(id));

        // Restore prior state so other tests see what they expect.
        if let Some(p) = prior {
            set_preferred_host_id(p);
        } else {
            // No public clear; overwrite with current default is fine for tests.
            set_preferred_host_id(id);
        }
    }

    #[test]
    fn check_input_device_availability_treats_empty_as_available() {
        assert_eq!(
            check_input_device_availability(""),
            DeviceAvailability::Available
        );
        assert_eq!(
            check_input_device_availability("   "),
            DeviceAvailability::Available
        );
    }

    /// Older configs persisted the decorated picker label
    /// (`"Name (NHz, N ch)"`) rather than the canonical CPAL name.
    /// The availability check must canonicalize the input first or it
    /// would falsely flag legitimate pins as Missing and clear them.
    ///
    /// Ignored on Windows: cpal's WASAPI host enumeration on GitHub
    /// runners triggers `STATUS_ACCESS_VIOLATION` (0xc0000005) once
    /// the per-process cpal call count crosses a small threshold.
    /// Same convention as `list_input_devices_returns_vec_of_strings`.
    /// macOS + Linux coverage is sufficient for this platform-agnostic
    /// Rust behavior.
    #[test]
    #[cfg_attr(target_os = "windows", ignore)]
    fn check_input_device_availability_handles_decorated_pin() {
        // Find an actually-available device on this host, then build a
        // decorated form of its canonical name and verify the check
        // accepts it. If enumeration returns nothing (CI sans audio),
        // the test trivially passes — `Unknown` is also valid.
        let devices = list_input_devices_detailed();
        let Some(any) = devices.first() else {
            return;
        };
        let decorated = format!(" {} (96000Hz, 1 ch) ", any.name);
        assert_eq!(
            check_input_device_availability(&decorated),
            DeviceAvailability::Available,
            "decorated form of an existing device should canonicalize and resolve"
        );
    }

    #[test]
    fn auto_heal_missing_recording_device_noop_when_unset() {
        let mut config = crate::config::Config::default();
        config.recording.device = None;
        assert!(!auto_heal_missing_recording_device(&mut config));
        assert!(config.recording.device.is_none());
    }

    #[test]
    fn auto_heal_missing_recording_device_noop_when_empty_string() {
        let mut config = crate::config::Config::default();
        config.recording.device = Some(String::new());
        assert!(!auto_heal_missing_recording_device(&mut config));
        // Empty string is left as-is — caller can normalize separately.
        // The healer only acts when there's a real pin that fails.
        assert_eq!(config.recording.device, Some(String::new()));
    }

    /// Ignored on Windows: this test makes two back-to-back cpal
    /// enumeration calls (one through `auto_heal`, one through
    /// `check_input_device_availability`), and combined with other
    /// cpal-driven tests in the same binary it pushes WASAPI on
    /// GitHub runners over the threshold that triggers
    /// `STATUS_ACCESS_VIOLATION`. Same convention as
    /// `list_input_devices_returns_vec_of_strings`.
    #[test]
    #[cfg_attr(target_os = "windows", ignore)]
    fn auto_heal_missing_recording_device_clears_when_definitely_missing() {
        // Use a device name that no real system would expose so the
        // verdict is deterministic regardless of the test host's audio
        // setup, but only act if enumeration actually returned devices
        // (CI runners with no audio hardware get DeviceAvailability::Unknown
        // and the healer correctly leaves the pin alone).
        let mut config = crate::config::Config::default();
        let bogus = "__minutes_test_device_that_should_never_exist_12345__";
        config.recording.device = Some(bogus.to_string());

        let changed = auto_heal_missing_recording_device(&mut config);
        match check_input_device_availability(bogus) {
            DeviceAvailability::Missing => {
                assert!(changed, "should clear pin when device is missing");
                assert!(
                    config.recording.device.is_none(),
                    "missing pin should be cleared"
                );
            }
            DeviceAvailability::Unknown => {
                assert!(!changed, "Unknown verdict must not modify config");
                assert_eq!(config.recording.device.as_deref(), Some(bogus));
            }
            DeviceAvailability::Available => {
                panic!("bogus device name unexpectedly available — test invariant violated");
            }
        }
    }

    /// Issue #189 regression guard. The desktop's recording entry
    /// points (`start_recording`, `run_live_session`,
    /// `start_dictation_session`) call `auto_heal_missing_recording_device`
    /// against an in-memory `Config` clone; they must NOT persist the
    /// healed config. Persistence is the startup-only concern handled
    /// in `main.rs` so users keep their pin for when the device
    /// reconnects on a future launch.
    ///
    /// This test confirms the function leaves persistence to the
    /// caller by writing a config to disk, healing an in-memory copy
    /// with a missing device, and verifying the on-disk config is
    /// unchanged.
    #[test]
    #[cfg_attr(target_os = "windows", ignore)]
    fn auto_heal_in_memory_does_not_persist() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let path = tmp.path().join("config.toml");

        // Write a config with a real-looking but missing device pin.
        let bogus = "__minutes_test_device_that_should_never_exist_runtime__";
        let original = format!(
            "[recording]\ndevice = \"{}\"\nallow_degraded_call_capture = false\n",
            bogus
        );
        std::fs::write(&path, &original).expect("write");

        // Heal an in-memory copy.
        let mut runtime = crate::config::Config::load_from(&path);
        let result = check_input_device_availability(bogus);
        let changed = auto_heal_missing_recording_device(&mut runtime);

        // On hosts where enumeration returns Unknown, the test trivially
        // passes — there's nothing to heal.
        if matches!(result, DeviceAvailability::Unknown) {
            assert!(!changed);
            return;
        }

        // Otherwise: in-memory copy was modified, on-disk file was not.
        assert!(changed, "should heal an in-memory missing pin");
        assert!(runtime.recording.device.is_none());
        let disk_after = std::fs::read_to_string(&path).expect("read");
        assert!(
            disk_after.contains(bogus),
            "on-disk config must still reference the original pin so users can reconnect later; runtime heal must NOT touch the file. Got:\n{}",
            disk_after
        );
    }

    #[test]
    fn screen_capture_start_initializes_context_state() {
        crate::test_support::with_temp_home(|home| {
            let session = crate::context_store::start_capture_session(
                crate::pid::CaptureMode::Meeting,
                Some("screen-context".into()),
                chrono::Local::now(),
            )
            .unwrap();
            let mut config = crate::config::Config::default();
            config.screen_context.enabled = true;
            config.screen_context.interval_secs = 3600;
            let output_path = home.join("native-call.mov");
            let stop_flag = Arc::new(AtomicBool::new(false));

            let handle = start_screen_capture_if_enabled(
                &config,
                &output_path,
                &stop_flag,
                Some(&session.id),
            );

            let status = crate::context_store::screen_context_status_for_session(&session.id)
                .unwrap()
                .unwrap();
            assert_ne!(status.state, crate::context_store::ScreenContextState::Off);
            assert_eq!(status.configured_interval_secs, Some(3600));
            drop(handle);
        });
    }
}

#[cfg(all(test, feature = "streaming"))]
mod source_gap_tests {
    use super::{DualSlotStats, SOURCE_GAP_FAULT_SLOTS};

    #[test]
    fn a_source_that_dies_partway_is_caught_even_though_the_totals_look_healthy() {
        // Issue #792 bug 6: the microphone delivered normally, then a default
        // input device change killed it and it never recovered. The stem came
        // out the right length and at exact digital zero, and nothing
        // complained. Cumulative counts cannot see this, because most of the
        // recording really was fine.
        let mut stats = DualSlotStats::default();
        for _ in 0..600 {
            stats.record(true, true);
        }
        for _ in 0..600 {
            stats.record(false, true);
        }

        assert_eq!(stats.both, 600, "the healthy half still counts as healthy");
        assert_eq!(stats.system_only, 600);
        assert_eq!(
            stats.faults(),
            vec![("voice", 60.0)],
            "the 60s of silence after the device change must be reported"
        );
    }

    #[test]
    fn brief_absences_are_not_faults_and_do_not_accumulate_across_recoveries() {
        // Jitter, a dropped buffer, a moment of rescheduling. A source that
        // comes back is working, and repeated short gaps must not add up into
        // a fault, or every long recording would report one.
        let mut stats = DualSlotStats::default();
        for _ in 0..20 {
            for _ in 0..(SOURCE_GAP_FAULT_SLOTS - 1) {
                stats.record(false, true);
            }
            stats.record(true, true);
        }

        assert!(
            stats.faults().is_empty(),
            "gaps that recover are not faults, however many of them there are"
        );
        assert_eq!(stats.voice_gap_longest, SOURCE_GAP_FAULT_SLOTS - 1);
    }

    #[test]
    fn the_threshold_is_the_boundary_it_claims_to_be() {
        let mut just_under = DualSlotStats::default();
        for _ in 0..(SOURCE_GAP_FAULT_SLOTS - 1) {
            just_under.record(false, true);
        }
        assert!(just_under.faults().is_empty());

        let mut exactly_at = DualSlotStats::default();
        for _ in 0..SOURCE_GAP_FAULT_SLOTS {
            exactly_at.record(false, true);
        }
        assert_eq!(exactly_at.faults(), vec![("voice", 30.0)]);
    }

    #[test]
    fn both_sources_can_fault_and_each_is_named() {
        let mut stats = DualSlotStats::default();
        for _ in 0..SOURCE_GAP_FAULT_SLOTS {
            stats.record(false, true);
        }
        for _ in 0..SOURCE_GAP_FAULT_SLOTS {
            stats.record(true, false);
        }
        assert_eq!(stats.faults(), vec![("voice", 30.0), ("system", 30.0)]);
    }
}

#[cfg(all(test, feature = "streaming"))]
mod stem_content_tests {
    use super::{StemContent, STEM_CORRUPTION_NONZERO_RATIO};

    fn stem(pattern: &[i16], repeats: usize) -> StemContent {
        let mut content = StemContent::default();
        for _ in 0..repeats {
            content.record(pattern);
        }
        content
    }

    #[test]
    fn the_reported_zero_stuffing_is_flagged() {
        // #792 measured 7.9% to 10.7% nonzero on the corrupted system stems.
        // One real sample followed by nine zeros is 10%, the middle of that.
        let mut pattern = [0i16; 10];
        pattern[0] = 4_000;
        let content = stem(&pattern, 160);

        assert_eq!(content.nonzero_ratio(), Some(0.1));
        assert!(
            content.looks_zero_stuffed(),
            "a stem that is 10% audio is the failure this exists to catch"
        );
    }

    #[test]
    fn a_quiet_but_healthy_microphone_is_not_flagged() {
        // The microphone stems in the same recordings measured 97% to 99.7%
        // nonzero even where nobody was speaking, because a live input carries
        // dither rather than exact zeros. Flagging those would make this
        // warning worthless within a week.
        let mut pattern = [1i16; 1000];
        pattern[0] = 0;
        pattern[1] = 0;
        pattern[2] = 0;
        let content = stem(&pattern, 4);

        assert_eq!(content.nonzero_ratio(), Some(0.997));
        assert!(!content.looks_zero_stuffed());
    }

    #[test]
    fn a_completely_silent_stem_is_left_to_the_gap_counters() {
        // All zeros is a source that never delivered, which is a different
        // fault with a different message. Reporting it here as well would give
        // the user two explanations for one problem, one of them wrong.
        let content = stem(&[0i16; 100], 10);

        assert_eq!(content.nonzero_ratio(), Some(0.0));
        assert!(!content.looks_zero_stuffed());
    }

    #[test]
    fn an_empty_stem_has_no_opinion() {
        let content = StemContent::default();
        assert_eq!(content.nonzero_ratio(), None);
        assert!(!content.looks_zero_stuffed());
    }

    #[test]
    fn the_threshold_is_the_boundary_it_claims_to_be() {
        // Just under the threshold is corruption, at it is not, so the
        // constant means what the doc comment says rather than being
        // approximately right.
        let under = StemContent {
            written: 1000,
            nonzero: (STEM_CORRUPTION_NONZERO_RATIO * 1000.0) as u64 - 1,
        };
        assert!(under.looks_zero_stuffed());

        let at = StemContent {
            written: 1000,
            nonzero: (STEM_CORRUPTION_NONZERO_RATIO * 1000.0) as u64,
        };
        assert!(!at.looks_zero_stuffed());
    }
}

#[cfg(all(test, feature = "streaming"))]
#[path = "capture_headset_review_tests.rs"]
mod headset_review_tests;

#[cfg(all(test, feature = "streaming"))]
#[path = "final_review_tests.rs"]
mod final_review_tests;
