//! Tells the user about changes in system-audio capture.

use super::engine::Notice;
use crate::microphone_recovery::log_lost_part_until;
use chrono::{DateTime, Local};
use std::cell::{Cell, RefCell};

/// Reports the notices of one capture, and the parts that have no call side.
#[derive(Default)]
pub(super) struct Reporter {
    lost_since: Cell<Option<DateTime<Local>>>,
    stand_in: RefCell<Option<String>>,
}

impl Reporter {
    pub(super) fn report(&self, notice: &Notice) {
        match notice {
            Notice::Interrupted { .. } | Notice::NoOutputDevice | Notice::Lost { .. } => {
                let since = self.lost_since.get().unwrap_or_else(Local::now);
                self.lost_since.set(Some(since));
            }
            // The call may play on the default device, so its part is still lost.
            Notice::StandIn { device } => {
                self.stand_in.replace(Some(device.clone()));
            }
            Notice::Following { .. } => self.end_lost_part(),
            _ => {}
        }
        say(notice);
    }

    fn end_lost_part(&self) {
        let stand_in = self.stand_in.take();
        if let Some(from) = self.lost_since.take() {
            log_lost_part_until("call", from, Local::now(), stand_in.as_deref());
        }
    }
}

/// The recording can end while no output works.
impl Drop for Reporter {
    fn drop(&mut self) {
        self.end_lost_part();
    }
}

/// Say what happened in the terminal, in the trace, and in the log file. The
/// desktop app has only the log file.
fn say(notice: &Notice) {
    let (level, step, message) = match notice {
        Notice::Interrupted { reason } => (
            "warn",
            "system_audio_interrupted",
            format!("System audio capture was interrupted ({reason}). Reconnecting. The recording continues."),
        ),
        Notice::Following { device } => (
            "info",
            "system_audio_route_changed",
            format!("System audio capture now follows \"{device}\"."),
        ),
        Notice::StandIn { device } => (
            "warn",
            "system_audio_stand_in",
            format!("The default output device cannot be recorded, so system audio capture records \"{device}\" for now. The call side can be missing. Minutes keeps trying."),
        ),
        Notice::AlsoFollowing { device } => (
            "info",
            "system_audio_communications_route",
            format!("Windows plays calls on \"{device}\", so system audio capture records that device too."),
        ),
        Notice::NoOutputDevice => (
            "warn",
            "system_audio_no_output_device",
            "Windows has no audio output device. The call side of the recording is silent until one is connected.".into(),
        ),
        Notice::Lost { reason } => (
            "error",
            "system_audio_lost",
            format!("System audio cannot be recorded now: {reason}. The call side of the recording is silent until it works again. Minutes keeps trying."),
        ),
        Notice::CommunicationsLost { reason } => (
            "error",
            "system_audio_communications_lost",
            format!("The Windows communications device cannot be recorded: {reason}. A call that plays there is missing from the recording. Minutes keeps trying."),
        ),
        Notice::Overruns { count } => (
            "warn",
            "system_audio_overruns",
            format!("System audio has {count} short gaps, because the computer was too busy. They are silence in the recording."),
        ),
        Notice::ChunksDropped { count } => (
            "warn",
            "system_audio_chunks_dropped",
            format!("{count} chunks (100 ms each) of system audio were dropped because the recorder could not keep up. They are silence in the recording."),
        ),
    };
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
