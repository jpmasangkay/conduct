mod engine;
mod filter;

use std::f32::consts::PI;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::thread;
use std::time::Duration;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, Sample, SampleFormat, SizedSample, Stream, StreamConfig};

use crate::engine::{
    load_soundfont, resolve_soundfont_path, ChordEngine, MAX_CHORD_NOTES, PRESETS,
};
use crate::filter::norm_to_cutoff_hz;

/// Bounded command ring capacity between control plane and audio callback.
const COMMAND_QUEUE_CAPACITY: usize = 128;
/// Explicit upper bound on commands drained in a single audio callback invocation.
const MAX_COMMANDS_PER_CALLBACK: usize = 64;
/// Upper bound on CLI tokens parsed.
const MAX_CLI_ARGS: usize = 32;

/// Copy-only command message so the real-time audio callback never allocates or drops heap memory.
#[derive(Clone, Copy, Debug)]
enum SynthCommand {
    Chord {
        notes: [i32; MAX_CHORD_NOTES],
        len: u8,
        velocity: i32,
    },
    Preset(usize),
    Volume(f32),
    Filter(f32),
    Panic,
}

impl SynthCommand {
    fn chord(slice: &[i32], velocity: i32) -> Self {
        let mut notes = [0i32; MAX_CHORD_NOTES];
        let count = slice.len().min(MAX_CHORD_NOTES);
        notes[..count].copy_from_slice(&slice[..count]);
        Self::Chord {
            notes,
            len: count as u8,
            velocity,
        }
    }
}

#[derive(Debug)]
struct CliOptions {
    test_progression: bool,
    preset_index: usize,
    soundfont_path: Option<PathBuf>,
    show_help: bool,
}

fn parse_cli_args() -> Result<CliOptions, String> {
    let mut opts = CliOptions {
        test_progression: false,
        preset_index: 1, // Default to Bright Synth (GM 90 PolySynth) so filter sweeps shine; 0..=4 supported
        soundfont_path: None,
        show_help: false,
    };

    let mut args = std::env::args().skip(1).take(MAX_CLI_ARGS);
    for _ in 0..MAX_CLI_ARGS {
        let Some(arg) = args.next() else {
            break;
        };
        match arg.as_str() {
            "--test-progression" => opts.test_progression = true,
            "--preset" => {
                let raw = args
                    .next()
                    .ok_or_else(|| "--preset requires an index in 0..=4".to_string())?;
                let idx: usize = raw
                    .parse()
                    .map_err(|_| format!("Invalid --preset index '{raw}' (expected 0..=4)"))?;
                if idx >= PRESETS.len() {
                    return Err(format!(
                        "--preset index {idx} out of range (expected 0..={})",
                        PRESETS.len() - 1
                    ));
                }
                opts.preset_index = idx;
            }
            "--soundfont" => {
                let raw = args
                    .next()
                    .ok_or_else(|| "--soundfont requires a file path".to_string())?;
                opts.soundfont_path = Some(PathBuf::from(raw));
            }
            "-h" | "--help" => opts.show_help = true,
            other => {
                return Err(format!(
                    "Unknown argument '{other}'. Pass --help for usage."
                ));
            }
        }
    }

    Ok(opts)
}

fn print_usage() {
    println!("gesture-synth audio-engine v{}", env!("CARGO_PKG_VERSION"));
    println!();
    println!("USAGE:");
    println!("  cargo run -- --test-progression [--preset <0..4>] [--soundfont <path>]");
    println!();
    println!("PRESETS:");
    for spec in PRESETS {
        println!(
            "  [{}] {:<13} (GM Bank {}, Program {:>2})",
            spec.index, spec.name, spec.bank, spec.program
        );
    }
}

fn drain_commands_bounded(engine: &mut ChordEngine, rx: &Receiver<SynthCommand>) {
    for _ in 0..MAX_COMMANDS_PER_CALLBACK {
        let Ok(cmd) = rx.try_recv() else {
            break;
        };
        match cmd {
            SynthCommand::Chord {
                notes,
                len,
                velocity,
            } => {
                let n = (len as usize).min(MAX_CHORD_NOTES);
                engine.set_chord(&notes[..n], velocity);
            }
            SynthCommand::Preset(idx) => engine.set_preset(idx),
            SynthCommand::Volume(vol) => engine.set_volume(vol),
            SynthCommand::Filter(cutoff) => engine.set_filter(cutoff),
            SynthCommand::Panic => engine.panic(),
        }
    }
}

fn build_typed_output_stream<T>(
    device: &cpal::Device,
    config: StreamConfig,
    mut engine: ChordEngine,
    rx: Receiver<SynthCommand>,
) -> Result<Stream, String>
where
    T: SizedSample + FromSample<f32>,
{
    let channels = config.channels as usize;
    assert!(channels >= 1, "output stream must have at least 1 channel");

    let err_fn = |err| {
        eprintln!("[audio-engine] Audio output stream error: {err}");
    };

    device
        .build_output_stream(
            config,
            move |data: &mut [T], _: &cpal::OutputCallbackInfo| {
                drain_commands_bounded(&mut engine, &rx);

                let frames = data.len() / channels;
                engine.render_frames_with(frames, |frame_idx, left, right| {
                    let base = frame_idx * channels;
                    if channels == 1 {
                        let mono = 0.5 * (left + right);
                        data[base] = T::from_sample(mono);
                    } else {
                        data[base] = T::from_sample(left);
                        data[base + 1] = T::from_sample(right);
                        for ch in 2..channels {
                            data[base + ch] = Sample::EQUILIBRIUM;
                        }
                    }
                });
            },
            err_fn,
            None,
        )
        .map_err(|e| format!("Failed to build output audio stream: {e}"))
}

fn open_default_output_device() -> Result<(cpal::Device, cpal::SupportedStreamConfig), String> {
    let host = cpal::default_host();
    let device = host
        .default_output_device()
        .ok_or_else(|| "No default audio output device found on this system.".to_string())?;
    let device_label = device.to_string();
    let supported_config = device
        .default_output_config()
        .map_err(|e| format!("Failed querying default output config for '{device_label}': {e}"))?;
    Ok((device, supported_config))
}

fn start_audio_output(
    device: &cpal::Device,
    supported_config: cpal::SupportedStreamConfig,
    engine: ChordEngine,
    rx: Receiver<SynthCommand>,
) -> Result<Stream, String> {
    let device_label = device.to_string();
    let sample_format = supported_config.sample_format();
    let config: StreamConfig = supported_config.into();

    assert_eq!(
        config.sample_rate,
        engine.sample_rate(),
        "ChordEngine sample rate must match output device sample rate"
    );

    let stream = match sample_format {
        SampleFormat::F32 => build_typed_output_stream::<f32>(device, config, engine, rx)?,
        SampleFormat::I16 => build_typed_output_stream::<i16>(device, config, engine, rx)?,
        SampleFormat::U16 => build_typed_output_stream::<u16>(device, config, engine, rx)?,
        SampleFormat::I32 => build_typed_output_stream::<i32>(device, config, engine, rx)?,
        SampleFormat::F64 => build_typed_output_stream::<f64>(device, config, engine, rx)?,
        SampleFormat::I8 => build_typed_output_stream::<i8>(device, config, engine, rx)?,
        SampleFormat::U8 => build_typed_output_stream::<u8>(device, config, engine, rx)?,
        other => {
            return Err(format!(
                "Unsupported output sample format '{other}' on device '{device_label}'"
            ));
        }
    };

    stream
        .play()
        .map_err(|e| format!("Failed starting audio playback stream: {e}"))?;

    Ok(stream)
}

struct ProgressionStep {
    roman: &'static str,
    label: &'static str,
    notes: &'static [i32],
    filter_start: f32,
    filter_peak: f32,
    filter_end: f32,
}

/// Run a smooth `I -> V -> vi -> IV` progression in C Major with shared-tone voice leading
/// and continuous low-pass filter movement (~250 Hz <-> ~6000 Hz), then exit cleanly.
fn run_test_progression(
    tx: &SyncSender<SynthCommand>,
    sample_rate: u32,
    preset_index: usize,
) -> Result<(), String> {
    // Voice-led chords in C Major sharing common tones across transitions:
    //   I  -> V  keeps G4 (67)
    //   V  -> vi moves smoothly in contrary motion
    //   vi -> IV keeps C4 (60), A4 (69), and C5 (72) seamlessly sustained!
    const PROGRESSION: [ProgressionStep; 4] = [
        ProgressionStep {
            roman: "I",
            label: "C Major",
            notes: &[48, 60, 64, 67, 72],
            filter_start: 0.12,
            filter_peak: 0.92,
            filter_end: 0.35,
        },
        ProgressionStep {
            roman: "V",
            label: "G Major",
            notes: &[43, 59, 62, 67, 71],
            filter_start: 0.35,
            filter_peak: 1.00,
            filter_end: 0.20,
        },
        ProgressionStep {
            roman: "vi",
            label: "A minor",
            notes: &[45, 60, 64, 69, 72],
            filter_start: 0.20,
            filter_peak: 0.88,
            filter_end: 0.30,
        },
        ProgressionStep {
            roman: "IV",
            label: "F Major",
            notes: &[41, 60, 65, 69, 72],
            filter_start: 0.30,
            filter_peak: 1.00,
            filter_end: 0.15,
        },
    ];

    const TICKS_PER_CHORD: u32 = 90; // 90 * 20 ms = 1.80s per chord
    const TICK_DURATION: Duration = Duration::from_millis(20);
    const RELEASE_TAIL_TICKS: u32 = 60; // 60 * 20 ms = 1.20s smooth release tail

    let preset = PRESETS[preset_index];
    let send = |cmd: SynthCommand| -> Result<(), String> {
        tx.send(cmd)
            .map_err(|e| format!("Audio stream channel closed unexpectedly: {e}"))
    };

    send(SynthCommand::Preset(preset_index))?;
    send(SynthCommand::Volume(0.82))?;
    send(SynthCommand::Filter(PROGRESSION[0].filter_start))?;
    // Allow initial filter/preset state to settle before Note On.
    thread::sleep(Duration::from_millis(25));

    println!(
        "Playing C Major progression (I -> V -> vi -> IV) on preset [{}] '{}' (GM Program {})...",
        preset.index, preset.name, preset.program
    );

    let sr_f32 = sample_rate as f32;
    for (idx, step) in PROGRESSION.iter().enumerate() {
        println!(
            "  [{}/{}] {:<3} ({:<7}) notes={:?} | filter sweep {:.0} Hz -> {:.0} Hz -> {:.0} Hz",
            idx + 1,
            PROGRESSION.len(),
            step.roman,
            step.label,
            step.notes,
            norm_to_cutoff_hz(step.filter_start, sr_f32),
            norm_to_cutoff_hz(step.filter_peak, sr_f32),
            norm_to_cutoff_hz(step.filter_end, sr_f32),
        );

        send(SynthCommand::chord(step.notes, 98))?;

        for tick in 0..TICKS_PER_CHORD {
            let phase = (tick as f32) / ((TICKS_PER_CHORD - 1) as f32);
            // Smooth raised-cosine bell from start -> peak (first half) and peak -> end (second half).
            let cutoff_norm = if phase <= 0.5 {
                let u = phase * 2.0;
                let w = 0.5 * (1.0 - (PI * u).cos());
                step.filter_start + w * (step.filter_peak - step.filter_start)
            } else {
                let u = (phase - 0.5) * 2.0;
                let w = 0.5 * (1.0 - (PI * u).cos());
                step.filter_peak + w * (step.filter_end - step.filter_peak)
            };
            send(SynthCommand::Filter(cutoff_norm))?;
            thread::sleep(TICK_DURATION);
        }
    }

    // Release all chord notes naturally so SoundFont release envelopes ring out smoothly,
    // while gently gliding master volume down to zero before panic/shutdown.
    println!("  Releasing final chord and fading out cleanly...");
    send(SynthCommand::chord(&[], 0))?;
    for tick in 0..RELEASE_TAIL_TICKS {
        let progress = (tick as f32) / (RELEASE_TAIL_TICKS as f32);
        let vol = 0.82 * (1.0 - progress);
        send(SynthCommand::Volume(vol))?;
        thread::sleep(TICK_DURATION);
    }

    send(SynthCommand::Panic)?;
    thread::sleep(Duration::from_millis(30));
    println!("Progression complete.");
    Ok(())
}

fn run() -> Result<(), String> {
    let opts = parse_cli_args()?;
    if opts.show_help {
        print_usage();
        return Ok(());
    }

    let sf_path = resolve_soundfont_path(opts.soundfont_path.as_deref())?;
    let soundfont = load_soundfont(&sf_path)?;

    let (device, supported_config) = open_default_output_device()?;
    let sample_rate = supported_config.sample_rate();

    println!(
        "gesture-synth audio-engine v{} | device='{}' | rate={} Hz | channels={} | format={} | sf2='{}'",
        env!("CARGO_PKG_VERSION"),
        device,
        sample_rate,
        supported_config.channels(),
        supported_config.sample_format(),
        sf_path.display()
    );

    if !opts.test_progression {
        println!("SoundFont and audio device verified. Pass `--test-progression` to audition Phase 1 chords + filter sweep.");
        return Ok(());
    }

    let engine = ChordEngine::new(&soundfont, sample_rate)?;
    let (tx, rx) = mpsc::sync_channel::<SynthCommand>(COMMAND_QUEUE_CAPACITY);
    let stream = start_audio_output(&device, supported_config, engine, rx)?;

    let result = run_test_progression(&tx, sample_rate, opts.preset_index);
    let _ = stream.pause();
    drop(stream);
    result
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("[audio-engine] ERROR: {err}");
            ExitCode::FAILURE
        }
    }
}
