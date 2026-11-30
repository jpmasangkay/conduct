mod engine;
mod filter;
mod osc;

use std::f32::consts::PI;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, Sample, SampleFormat, SizedSample, Stream, StreamConfig};
use rtrb::{Consumer, Producer, RingBuffer};

use crate::engine::{
    load_soundfont, resolve_soundfont_path, ChordEngine, MAX_CHORD_NOTES, PRESETS,
};
use crate::filter::norm_to_cutoff_hz;
use crate::osc::{
    bind_localhost_udp, run_osc_listener_loop, spawn_waveform_sender_thread, SynthCommand,
    WaveformDecimator, WaveformFrame, DEFAULT_OSC_IN_PORT, DEFAULT_WAVE_OUT_PORT, WAVE_SAMPLES,
};

/// Lock-free SPSC command ring buffer capacity (control plane -> audio callback).
const COMMAND_RING_CAPACITY: usize = 256;
/// Lock-free SPSC waveform ring buffer capacity (audio callback -> UDP telemetry thread).
const WAVEFORM_RING_CAPACITY: usize = 32;
/// Explicit upper bound on commands drained in a single audio callback invocation.
const MAX_COMMANDS_PER_CALLBACK: usize = 64;
/// Upper bound on CLI tokens parsed.
const MAX_CLI_ARGS: usize = 32;

#[derive(Debug)]
struct CliOptions {
    test_progression: bool,
    preset_index: usize,
    osc_port: u16,
    wave_port: u16,
    soundfont_path: Option<PathBuf>,
    show_help: bool,
}

fn parse_cli_args() -> Result<CliOptions, String> {
    let mut opts = CliOptions {
        test_progression: false,
        preset_index: 0, // Default live preset: [0] Warm Synth (GM 89); --test-progression defaults to [1] unless overridden
        osc_port: DEFAULT_OSC_IN_PORT,
        wave_port: DEFAULT_WAVE_OUT_PORT,
        soundfont_path: None,
        show_help: false,
    };
    let mut preset_explicitly_set = false;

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
                preset_explicitly_set = true;
            }
            "--osc-port" => {
                let raw = args
                    .next()
                    .ok_or_else(|| "--osc-port requires a UDP port (1..=65535)".to_string())?;
                let port: u16 = raw
                    .parse()
                    .map_err(|_| format!("Invalid --osc-port '{raw}'"))?;
                if port == 0 {
                    return Err("--osc-port must be non-zero".to_string());
                }
                opts.osc_port = port;
            }
            "--wave-port" => {
                let raw = args
                    .next()
                    .ok_or_else(|| "--wave-port requires a UDP port (1..=65535)".to_string())?;
                let port: u16 = raw
                    .parse()
                    .map_err(|_| format!("Invalid --wave-port '{raw}'"))?;
                if port == 0 {
                    return Err("--wave-port must be non-zero".to_string());
                }
                opts.wave_port = port;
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

    if opts.test_progression && !preset_explicitly_set {
        opts.preset_index = 1; // Bright Synth highlights the progression's 250 Hz..6 kHz filter sweep
    }

    Ok(opts)
}

fn print_usage() {
    println!("gesture-synth audio-engine v{}", env!("CARGO_PKG_VERSION"));
    println!();
    println!("USAGE:");
    println!("  cargo run                                  # Live OSC daemon (127.0.0.1:9000 in, 127.0.0.1:9001 wave out)");
    println!("  cargo run -- --test-progression            # Self-test I -> V -> vi -> IV progression + filter sweep");
    println!("  cargo run -- [--preset <0..4>] [--osc-port <u16>] [--wave-port <u16>] [--soundfont <path>]");
    println!();
    println!("OSC ENDPOINTS (127.0.0.1:9000):");
    println!("  /synth/chord   [i32...]   Set active MIDI notes (empty list releases all)");
    println!("  /synth/volume  f32        Set smoothed volume (0.0..=1.0)");
    println!("  /synth/filter  f32        Set smoothed low-pass cutoff (0.0..=1.0 -> 250..6000 Hz)");
    println!("  /synth/preset  i32        Select preset index (0..=4)");
    println!("  /synth/panic              Immediate click-free mute");
    println!();
    println!("TELEMETRY OUT (127.0.0.1:9001):");
    println!(
        "  /vis/wave      f32[{}]    Downsampled mono waveform (~40 Hz)",
        WAVE_SAMPLES
    );
    println!();
    println!("PRESETS:");
    for spec in PRESETS {
        println!(
            "  [{}] {:<13} (GM Bank {}, Program {:>2})",
            spec.index, spec.name, spec.bank, spec.program
        );
    }
}

#[inline]
fn drain_commands_lock_free(engine: &mut ChordEngine, cmd_rx: &mut Consumer<SynthCommand>) {
    for _ in 0..MAX_COMMANDS_PER_CALLBACK {
        let Ok(cmd) = cmd_rx.pop() else {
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
    mut cmd_rx: Consumer<SynthCommand>,
    mut wave_tx: Producer<WaveformFrame>,
) -> Result<Stream, String>
where
    T: SizedSample + FromSample<f32>,
{
    let channels = config.channels as usize;
    assert!(channels >= 1, "output stream must have at least 1 channel");

    let mut decimator = WaveformDecimator::new(config.sample_rate);
    let err_fn = |err| {
        eprintln!("[audio-engine] Audio output stream error: {err}");
    };

    device
        .build_output_stream(
            config,
            move |data: &mut [T], _: &cpal::OutputCallbackInfo| {
                drain_commands_lock_free(&mut engine, &mut cmd_rx);

                let frames = data.len() / channels;
                engine.render_frames_with(frames, |frame_idx, left, right| {
                    decimator.push_stereo_sample(left, right, &mut wave_tx);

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
    cmd_rx: Consumer<SynthCommand>,
    wave_tx: Producer<WaveformFrame>,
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
        SampleFormat::F32 => {
            build_typed_output_stream::<f32>(device, config, engine, cmd_rx, wave_tx)?
        }
        SampleFormat::I16 => {
            build_typed_output_stream::<i16>(device, config, engine, cmd_rx, wave_tx)?
        }
        SampleFormat::U16 => {
            build_typed_output_stream::<u16>(device, config, engine, cmd_rx, wave_tx)?
        }
        SampleFormat::I32 => {
            build_typed_output_stream::<i32>(device, config, engine, cmd_rx, wave_tx)?
        }
        SampleFormat::F64 => {
            build_typed_output_stream::<f64>(device, config, engine, cmd_rx, wave_tx)?
        }
        SampleFormat::I8 => {
            build_typed_output_stream::<i8>(device, config, engine, cmd_rx, wave_tx)?
        }
        SampleFormat::U8 => {
            build_typed_output_stream::<u8>(device, config, engine, cmd_rx, wave_tx)?
        }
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

fn push_cmd_with_retry(
    cmd_tx: &mut Producer<SynthCommand>,
    cmd: SynthCommand,
) -> Result<(), String> {
    for _ in 0..50 {
        match cmd_tx.push(cmd) {
            Ok(()) => return Ok(()),
            Err(_) => {
                if cmd_tx.is_abandoned() {
                    return Err("Audio stream consumer closed unexpectedly".to_string());
                }
                thread::sleep(Duration::from_millis(2));
            }
        }
    }
    Err("Timed out pushing SynthCommand to full ring buffer".to_string())
}

/// Run a smooth `I -> V -> vi -> IV` progression in C Major with shared-tone voice leading
/// and continuous low-pass filter movement (~250 Hz <-> ~6000 Hz), respecting `Ctrl+C`.
fn run_test_progression(
    cmd_tx: &mut Producer<SynthCommand>,
    sample_rate: u32,
    preset_index: usize,
    running: &Arc<AtomicBool>,
) -> Result<(), String> {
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
    push_cmd_with_retry(cmd_tx, SynthCommand::Preset(preset_index))?;
    push_cmd_with_retry(cmd_tx, SynthCommand::Volume(0.82))?;
    push_cmd_with_retry(cmd_tx, SynthCommand::Filter(PROGRESSION[0].filter_start))?;
    thread::sleep(Duration::from_millis(25));

    println!(
        "Playing C Major progression (I -> V -> vi -> IV) on preset [{}] '{}' (GM Program {})...",
        preset.index, preset.name, preset.program
    );

    let sr_f32 = sample_rate as f32;
    'progression: for (idx, step) in PROGRESSION.iter().enumerate() {
        if !running.load(Ordering::Relaxed) {
            break;
        }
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

        push_cmd_with_retry(cmd_tx, SynthCommand::chord(step.notes, 98))?;

        for tick in 0..TICKS_PER_CHORD {
            if !running.load(Ordering::Relaxed) {
                break 'progression;
            }
            let phase = (tick as f32) / ((TICKS_PER_CHORD - 1) as f32);
            let cutoff_norm = if phase <= 0.5 {
                let u = phase * 2.0;
                let w = 0.5 * (1.0 - (PI * u).cos());
                step.filter_start + w * (step.filter_peak - step.filter_start)
            } else {
                let u = (phase - 0.5) * 2.0;
                let w = 0.5 * (1.0 - (PI * u).cos());
                step.filter_peak + w * (step.filter_end - step.filter_peak)
            };
            push_cmd_with_retry(cmd_tx, SynthCommand::Filter(cutoff_norm))?;
            thread::sleep(TICK_DURATION);
        }
    }

    if running.load(Ordering::Relaxed) {
        println!("  Releasing final chord and fading out cleanly...");
        push_cmd_with_retry(cmd_tx, SynthCommand::chord(&[], 0))?;
        for tick in 0..RELEASE_TAIL_TICKS {
            if !running.load(Ordering::Relaxed) {
                break;
            }
            let progress = (tick as f32) / (RELEASE_TAIL_TICKS as f32);
            let vol = 0.82 * (1.0 - progress);
            push_cmd_with_retry(cmd_tx, SynthCommand::Volume(vol))?;
            thread::sleep(TICK_DURATION);
        }
        println!("Progression complete.");
    }

    let _ = cmd_tx.push(SynthCommand::Panic);
    thread::sleep(Duration::from_millis(25));
    Ok(())
}

fn install_ctrlc_handler() -> Result<Arc<AtomicBool>, String> {
    let running = Arc::new(AtomicBool::new(true));
    let running_flag = Arc::clone(&running);
    ctrlc::set_handler(move || {
        running_flag.store(false, Ordering::SeqCst);
    })
    .map_err(|e| format!("Failed installing Ctrl+C handler: {e}"))?;
    Ok(running)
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

    // Bind OSC UDP socket upfront (when running live daemon mode) so port conflicts fail fast
    // before starting the WASAPI audio output stream.
    let osc_socket = if opts.test_progression {
        None
    } else {
        Some(bind_localhost_udp(opts.osc_port)?)
    };

    let running = install_ctrlc_handler()?;

    let mut engine = ChordEngine::new(&soundfont, sample_rate)?;
    engine.set_preset(opts.preset_index);

    let (mut cmd_tx, cmd_rx) = RingBuffer::<SynthCommand>::new(COMMAND_RING_CAPACITY);
    let (wave_tx, wave_rx) = RingBuffer::<WaveformFrame>::new(WAVEFORM_RING_CAPACITY);

    let wave_thread =
        spawn_waveform_sender_thread(wave_rx, opts.wave_port, Arc::clone(&running))?;
    let stream = start_audio_output(&device, supported_config, engine, cmd_rx, wave_tx)?;

    println!(
        "gesture-synth audio-engine v{} | device='{}' | rate={} Hz | channels={} | format={} | preset='{}' | sf2='{}'",
        env!("CARGO_PKG_VERSION"),
        device,
        sample_rate,
        supported_config.channels(),
        supported_config.sample_format(),
        PRESETS[opts.preset_index].name,
        sf_path.display()
    );

    let run_result = if let Some(socket) = osc_socket {
        println!(
            "OSC bridge ready: listening on 127.0.0.1:{} -> streaming /vis/wave ({} floats @ ~40 Hz) to 127.0.0.1:{}. Press Ctrl+C to stop.",
            opts.osc_port, WAVE_SAMPLES, opts.wave_port
        );
        run_osc_listener_loop(socket, &mut cmd_tx, &running);
        println!("\nShutting down audio engine cleanly...");
        let _ = cmd_tx.push(SynthCommand::Panic);
        thread::sleep(Duration::from_millis(25));
        Ok(())
    } else {
        let res = run_test_progression(&mut cmd_tx, sample_rate, opts.preset_index, &running);
        running.store(false, Ordering::SeqCst);
        res
    };

    let _ = wave_thread.join();
    let _ = stream.pause();
    drop(stream);
    run_result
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
