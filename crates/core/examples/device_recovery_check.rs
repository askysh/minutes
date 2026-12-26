//! Checks with a real headset that a recording goes on when the headset goes away.
//!
//! ```text
//! cargo run -p minutes-core --no-default-features --features streaming \
//!     --example device_recovery_check -- <call | in-person | test-headset>
//! ```
//!
//! Connect the headset first. The check asks for three rounds: into the case and out
//! again. It prints the state of both sides each second, and PASS or FAIL at the end. No
//! audio goes to a file. `call` needs a Mac. `test-headset` needs a Mac and no headset:
//! the check makes a microphone device that only this process can see.

use minutes_core::capture::device_check;
use std::process::ExitCode;
use std::sync::mpsc;

const MICROPHONE: &str = "\
PERMISSION: the system can ask whether the app that runs this check (for example Terminal)
may use the MICROPHONE. The check needs it to see whether the microphone sends audio.
";

const CALL: &str = "\
PERMISSION: macOS can also ask whether that app may record SYSTEM AUDIO. The check needs
it to see whether the call side works. Some terminal apps get no question, and then the
call side has only zeros. In that case open System Settings > Privacy & Security >
Screen & System Audio Recording, add the app under \"System Audio Recording Only\", and
start the app again.
Stop all other sound first. After some seconds a soft tone plays until the end of the
check. It stands for the other person in the call.
";

fn main() -> ExitCode {
    let kind = std::env::args().nth(1).unwrap_or_default();
    if !["call", "in-person", "test-headset"].contains(&kind.as_str()) {
        eprintln!("usage: device_recovery_check <call | in-person | test-headset>");
        return ExitCode::from(2);
    }
    let folder = match tempfile::tempdir() {
        Ok(folder) => folder,
        Err(error) => {
            eprintln!("no temporary folder: {error}");
            return ExitCode::from(2);
        }
    };
    // Nothing else runs yet, so no other thread can read the environment now. The log
    // and the settings of the user stay out of this.
    for name in ["HOME", "USERPROFILE", "MINUTES_DATA_DIR", "XDG_CONFIG_HOME"] {
        std::env::set_var(name, folder.path());
    }

    println!("No audio is saved.\n\n{MICROPHONE}");
    let result = match kind.as_str() {
        #[cfg(target_os = "macos")]
        "test-headset" => device_check::with_a_test_headset(),
        kind => {
            let call = kind == "call";
            if call {
                println!("{CALL}");
            }
            let mut tone = None;
            let play = || tone = Some(Tone::play(folder.path()));
            device_check::with_a_headset(call, play, &return_key())
        }
    };
    match result {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(error) => {
            println!("FAIL. The check did not start: {error}");
            ExitCode::FAILURE
        }
    }
}

fn return_key() -> mpsc::Receiver<()> {
    let (sender, receiver) = mpsc::channel();
    std::thread::spawn(move || {
        for line in std::io::stdin().lines() {
            if line.is_err() || sender.send(()).is_err() {
                return;
            }
        }
    });
    receiver
}

/// A soft tone from another process, because a tap hears what other apps play.
struct Tone(Option<std::process::Child>);

impl Tone {
    fn play(folder: &std::path::Path) -> Self {
        let path = folder.join("tone.wav");
        let player = write_tone(&path)
            .ok()
            .and_then(|()| device_check::play(&path).ok());
        if player.is_none() {
            println!("The tone does not play. Play some music instead.");
        }
        Self(player)
    }
}

impl Drop for Tone {
    fn drop(&mut self) {
        if let Some(player) = &mut self.0 {
            player.kill().ok();
            player.wait().ok();
        }
    }
}

/// Twenty minutes of a tone at -40 dB.
fn write_tone(path: &std::path::Path) -> Result<(), hound::Error> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 8_000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec)?;
    for index in 0..20 * 60 * 8_000_u32 {
        // 400 Hz is 20 samples long, so the phase never needs a large number.
        let phase = (index % 20) as f32 / 20.0 * std::f32::consts::TAU;
        writer.write_sample((phase.sin() * 327.0) as i16)?;
    }
    writer.finalize()
}
