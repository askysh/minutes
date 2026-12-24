//! Records a call for some seconds through the public recording path, and prints
//! what each stem holds. Use it to test system-audio capture on real devices.
//!
//! ```text
//! cargo run -p minutes-core --no-default-features --features streaming \
//!     --example record_call_stems -- <seconds> <folder> [call source]
//! ```
//!
//! Play something on this computer while it runs. The call source defaults to
//! "auto". On Windows that records the default output with no virtual cable. The
//! folder then has `call.wav`, `call.voice.wav` and `call.system.wav`.
//!
//! Minutes keeps its state in `<folder>/minutes`, not in your own data folder.

use minutes_core::config::{Config, SourcesConfig};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let (Some(seconds), Some(folder)) = (args.next(), args.next()) else {
        return Err("usage: record_call_stems <seconds> <folder> [call source]".into());
    };
    let seconds: u64 = seconds.parse()?;
    let folder = PathBuf::from(folder);
    std::fs::create_dir_all(folder.join("minutes"))?;
    let folder = std::path::absolute(folder)?;
    // Nothing else runs yet, so no other thread can read the environment now.
    std::env::set_var("MINUTES_DATA_DIR", folder.join("minutes"));

    let mut config = Config::default();
    config.live_transcript.recording_sidecar = false;
    config.recording.sources = Some(SourcesConfig {
        voice: Some("default".into()),
        call: Some(args.next().unwrap_or_else(|| "auto".into())),
    });

    let stop = Arc::new(AtomicBool::new(false));
    let timer = Arc::clone(&stop);
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_secs(seconds));
        timer.store(true, Ordering::Release);
    });
    let recording = folder.join("call.wav");
    minutes_core::capture::record_to_wav(&recording, stop, &config)?;

    let stems = minutes_core::capture::stem_paths_for(&recording).ok_or("no stem paths")?;
    print_levels("voice", &stems.voice)?;
    print_levels("system", &stems.system)?;
    Ok(())
}

/// One number per second: the level in dBFS, or `-` for digital silence.
fn print_levels(name: &str, path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let samples = hound::WavReader::open(path)?
        .into_samples::<i16>()
        .collect::<Result<Vec<_>, _>>()?;
    let levels: Vec<String> = samples
        .chunks(16_000)
        .map(|second| {
            let energy: f64 = second.iter().map(|&s| f64::from(s).powi(2)).sum();
            let rms = (energy / second.len() as f64).sqrt() / 32_768.0;
            if rms == 0.0 {
                "-".into()
            } else {
                format!("{:.0}", 20.0 * rms.log10())
            }
        })
        .collect();
    let seconds = samples.len() as f64 / 16_000.0;
    println!(
        "{name}: {seconds:.1} s, dBFS per second: {}",
        levels.join(" ")
    );
    Ok(())
}
