mod engine;
mod filter;
mod midi;
mod osc;
mod va_synth;

use std::f32::consts::PI;
use std::io::{self, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, Sample, SampleFormat, SizedSample, Stream, StreamConfig};
use midir::MidiOutputConnection;
use rtrb::{Consumer, Producer, RingBuffer};
use rustysynth::{SoundFont, Synthesizer};

use crate::engine::{
    build_prepared_soundfont, load_custom_soundfont, load_soundfont, resolve_soundfont_path,
    ChordEngine, EngineSnapshot, PreparedSoundFont, DEFAULT_CHORD_VELOCITY, MAX_CHORD_NOTES,
    PRESETS,
};
use crate::filter::norm_to_cutoff_hz;
use crate::midi::{enumerate_midi_ports, MidiOutEngine};
use crate::osc::{
    bind_localhost_udp, poll_osc_socket_once, spawn_waveform_sender_thread, SynthCommand,
    WaveformDecimator, WaveformFrame, DEFAULT_OSC_IN_PORT, DEFAULT_WAVE_OUT_PORT, WAVE_SAMPLES,
};

/// Lock-free SPSC command ring buffer capacity (control plane -> audio callback).
const COMMAND_RING_CAPACITY: usize = 256;
/// Lock-free SPSC waveform ring buffer capacity (audio callback -> UDP telemetry thread).
const WAVEFORM_RING_CAPACITY: usize = 32;
/// Lock-free SPSC SoundFont hot-swap & retirement ring capacity.
const SOUNDFONT_RING_CAPACITY: usize = 4;
/// Explicit upper bound on commands drained in a single audio callback invocation.
const MAX_COMMANDS_PER_CALLBACK: usize = 64;
/// Cooldown between WASAPI output stream rebuild attempts when hardware is re-enumerating.
const STREAM_REBUILD_COOLDOWN: Duration = Duration::from_millis(250);
/// Upper bound on CLI tokens parsed.
const MAX_CLI_ARGS: usize = 32;

#[derive(Debug)]
struct CliOptions {
    test_progression: bool,
    list_midi: bool,
    preset_index: usize,
    osc_port: u16,
    wave_port: u16,
    soundfont_path: Option<PathBuf>,
    show_help: bool,
}

fn parse_cli_args() -> Result<CliOptions, String> {
    let mut opts = CliOptions {
        test_progression: false,
        list_midi: false,
        preset_index: 0, // Default live preset: [0] Warm Synth (GM 89)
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
            "--list-midi" => opts.list_midi = true,
            "--preset" => {
                let raw = args
                    .next()
                    .ok_or_else(|| "--preset requires an index in 0..=6".to_string())?;
                let idx: usize = raw
                    .parse()
                    .map_err(|_| format!("Invalid --preset index '{raw}' (expected 0..=6)"))?;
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
        opts.preset_index = 1; // Electric Piano (Rhodes) showcases warm strum + filter sweep
    }

    Ok(opts)
}

fn print_usage() {
    println!("Conduct audio-engine v{}", env!("CARGO_PKG_VERSION"));
    println!();
    println!("USAGE:");
    println!("  cargo run                                  # Live OSC daemon (127.0.0.1:9000 in, 127.0.0.1:9001 wave out)");
    println!("  cargo run -- --test-progression            # Self-test I -> V -> vi -> IV progression + filter sweep");
    println!("  cargo run -- [--preset <0..6>] [--osc-port <u16>] [--wave-port <u16>] [--soundfont <path>]");
    println!();
    println!("PRESETS:");
    for spec in PRESETS {
        println!(
            "  [{}] {:<15} (GM Bank {}, Program {:>2}, Trim {:.2}x{})",
            spec.index,
            spec.name,
            spec.bank,
            spec.program,
            spec.gain_trim,
            if spec.plucked { ", Strummed" } else { "" }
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
            SynthCommand::Strum {
                velocity,
                up_stroke,
            } => {
                engine.strum_held_chord(velocity as i32, up_stroke);
            }
            SynthCommand::ArpNote {
                note,
                velocity,
                duration_ms,
                companion,
            } => {
                engine.trigger_arp_note(note as i32, velocity as i32, duration_ms, companion);
            }
            SynthCommand::LeadNote(note) => engine.set_lead_note(note),
            SynthCommand::LeadPitch(bend) => engine.set_lead_pitch(bend),
            SynthCommand::LeadExpr(expr) => engine.set_lead_expression(expr),
            SynthCommand::LeadVibrato(vib) => engine.set_lead_vibrato(vib),
            SynthCommand::Preset(idx) => engine.set_preset(idx),
            SynthCommand::Volume(vol) => engine.set_volume(vol),
            SynthCommand::Filter(cutoff) => engine.set_filter(cutoff),
            SynthCommand::LocalAudio(enabled) => engine.set_local_audio(enabled),
            SynthCommand::Panic | SynthCommand::Quit => engine.panic(),
        }
    }
}

/// Apply queued commands directly onto an `EngineSnapshot` while an invalidated audio device is mid-rebuild.
fn drain_commands_into_snapshot(snap: &mut EngineSnapshot, cmd_rx: &mut Consumer<SynthCommand>) {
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
                let mut mask: u128 = 0;
                let n = (len as usize).min(MAX_CHORD_NOTES);
                if velocity > 0 {
                    for &note in &notes[..n] {
                        if (0..128).contains(&note) {
                            mask |= 1u128 << (note as u32);
                        }
                    }
                    if mask != 0 {
                        snap.last_velocity = velocity.clamp(1, 127);
                    }
                }
                snap.active_notes_mask = mask;
            }
            SynthCommand::Strum { .. } | SynthCommand::ArpNote { .. } => {}
            SynthCommand::LeadNote(note) => {
                snap.active_lead_note = if (0..=127).contains(&note) { note } else { -1 };
            }
            SynthCommand::LeadPitch(bend) => snap.lead_pitch_bend = bend.clamp(-1.0, 1.0),
            SynthCommand::LeadExpr(expr) => snap.lead_expression = expr.clamp(0.0, 1.0),
            SynthCommand::LeadVibrato(vib) => snap.lead_vibrato = vib.clamp(0.0, 1.0),
            SynthCommand::Preset(idx) => snap.preset_index = idx.min(PRESETS.len() - 1),
            SynthCommand::Volume(vol) => snap.target_volume = vol.clamp(0.0, 1.0),
            SynthCommand::Filter(flt) => snap.target_filter = flt.clamp(0.0, 1.0),
            SynthCommand::LocalAudio(enabled) => snap.local_audio_enabled = enabled,
            SynthCommand::Panic | SynthCommand::Quit => {
                snap.active_notes_mask = 0;
                snap.active_lead_note = -1;
                snap.lead_pitch_bend = 0.0;
                snap.lead_vibrato = 0.0;
            }
        }
    }
}

/// Returned to the control-plane supervisor ONLY when a `cpal::Stream` is dropped.
struct CallbackEndpoints {
    snapshot: EngineSnapshot,
    cmd_rx: Consumer<SynthCommand>,
    wave_tx: Producer<WaveformFrame>,
    sf_swap_rx: Consumer<PreparedSoundFont>,
    sf_retire_tx: Producer<Box<Synthesizer>>,
}

type SpscBundle = (
    Consumer<SynthCommand>,
    Producer<WaveformFrame>,
    Consumer<PreparedSoundFont>,
    Producer<Box<Synthesizer>>,
);

/// Owns `ChordEngine` + `rtrb` SPSC endpoints directly on the audio callback thread with
/// zero steady-state locks or allocations; hands endpoints back to `handoff` solely on `Drop`.
struct ActiveCallbackState {
    engine: ChordEngine,
    decimator: WaveformDecimator,
    endpoints: Option<SpscBundle>,
    handoff: Arc<Mutex<Option<CallbackEndpoints>>>,
}

impl Drop for ActiveCallbackState {
    fn drop(&mut self) {
        if let Some((cmd_rx, wave_tx, sf_swap_rx, sf_retire_tx)) = self.endpoints.take() {
            let snapshot = self.engine.snapshot();
            if let Ok(mut guard) = self.handoff.lock() {
                *guard = Some(CallbackEndpoints {
                    snapshot,
                    cmd_rx,
                    wave_tx,
                    sf_swap_rx,
                    sf_retire_tx,
                });
            }
        }
    }
}

fn build_typed_output_stream<T>(
    device: &cpal::Device,
    config: StreamConfig,
    mut state: ActiveCallbackState,
    invalidated_flag: Arc<AtomicBool>,
) -> Result<Stream, String>
where
    T: SizedSample + FromSample<f32>,
{
    let channels = config.channels as usize;
    assert!(channels >= 1, "output stream must have at least 1 channel");

    let err_fn = move |err| {
        if !invalidated_flag.swap(true, Ordering::SeqCst) {
            eprintln!(
                "[audio-engine] Output stream interrupted ({err}); scheduling automatic WASAPI rebuild..."
            );
        }
    };

    device
        .build_output_stream(
            config,
            move |data: &mut [T], _: &cpal::OutputCallbackInfo| {
                let Some((cmd_rx, wave_tx, sf_swap_rx, sf_retire_tx)) =
                    state.endpoints.as_mut()
                else {
                    for s in data.iter_mut() {
                        *s = Sample::EQUILIBRIUM;
                    }
                    return;
                };

                drain_commands_lock_free(&mut state.engine, cmd_rx);
                state.engine.poll_soundfont_swap(sf_swap_rx, sf_retire_tx);

                let frames = data.len() / channels;
                state
                    .engine
                    .render_frames_with(frames, |frame_idx, left, right| {
                        state.decimator.push_stereo_sample(left, right, wave_tx);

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

/// Manages the active WASAPI output stream and rebuilds it automatically if Windows invalidates
/// the endpoint (e.g. webcam mic activation, headset hot-plug, or sample-rate change).
struct OutputStreamSupervisor {
    shared_soundfont: Arc<Mutex<Arc<SoundFont>>>,
    shared_sample_rate: Arc<AtomicU32>,
    stream: Option<Stream>,
    parked: Option<CallbackEndpoints>,
    handoff: Arc<Mutex<Option<CallbackEndpoints>>>,
    invalidated: Arc<AtomicBool>,
    last_rebuild_attempt: Instant,
    sample_rate: u32,
}

impl OutputStreamSupervisor {
    fn start_initial(
        soundfont: Arc<SoundFont>,
        preset_index: usize,
        bundle: SpscBundle,
    ) -> Result<(Self, String, u32, u16, SampleFormat), String> {
        let (device, supported_config) = open_default_output_device()?;
        let device_name = device.to_string();
        let sample_rate = supported_config.sample_rate();
        let channels = supported_config.channels();
        let sample_format = supported_config.sample_format();

        let mut engine = ChordEngine::new(&soundfont, sample_rate)?;
        engine.set_preset(preset_index);

        let shared_soundfont = Arc::new(Mutex::new(soundfont));
        let shared_sample_rate = Arc::new(AtomicU32::new(sample_rate));
        let handoff = Arc::new(Mutex::new(None));
        let invalidated = Arc::new(AtomicBool::new(false));
        let state = ActiveCallbackState {
            engine,
            decimator: WaveformDecimator::new(sample_rate),
            endpoints: Some(bundle),
            handoff: Arc::clone(&handoff),
        };

        let stream = Self::spawn_stream_for_device(
            &device,
            supported_config,
            state,
            Arc::clone(&invalidated),
        )?;

        Ok((
            Self {
                shared_soundfont,
                shared_sample_rate,
                stream: Some(stream),
                parked: None,
                handoff,
                invalidated,
                last_rebuild_attempt: Instant::now(),
                sample_rate,
            },
            device_name,
            sample_rate,
            channels,
            sample_format,
        ))
    }

    fn spawn_stream_for_device(
        device: &cpal::Device,
        supported_config: cpal::SupportedStreamConfig,
        state: ActiveCallbackState,
        invalidated: Arc<AtomicBool>,
    ) -> Result<Stream, String> {
        let device_label = device.to_string();
        let sample_format = supported_config.sample_format();
        let config: StreamConfig = supported_config.into();

        assert_eq!(
            config.sample_rate,
            state.engine.sample_rate(),
            "ChordEngine sample rate must match output device sample rate"
        );

        let stream = match sample_format {
            SampleFormat::F32 => {
                build_typed_output_stream::<f32>(device, config, state, invalidated)?
            }
            SampleFormat::I16 => {
                build_typed_output_stream::<i16>(device, config, state, invalidated)?
            }
            SampleFormat::U16 => {
                build_typed_output_stream::<u16>(device, config, state, invalidated)?
            }
            SampleFormat::I32 => {
                build_typed_output_stream::<i32>(device, config, state, invalidated)?
            }
            SampleFormat::F64 => {
                build_typed_output_stream::<f64>(device, config, state, invalidated)?
            }
            SampleFormat::I8 => {
                build_typed_output_stream::<i8>(device, config, state, invalidated)?
            }
            SampleFormat::U8 => {
                build_typed_output_stream::<u8>(device, config, state, invalidated)?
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

    /// Check whether WASAPI invalidated the stream and transparently rebuild it if needed.
    fn maintain(&mut self) {
        if self.stream.is_some() && !self.invalidated.load(Ordering::Acquire) {
            return;
        }

        // 1. Tear down invalidated stream so `ActiveCallbackState::drop` returns SPSC endpoints.
        if let Some(dead_stream) = self.stream.take() {
            drop(dead_stream);
            if let Ok(mut guard) = self.handoff.lock() {
                self.parked = guard.take();
            }
        }

        // Keep command ring drained into snapshot even while waiting on device re-enumeration!
        if let Some(ref mut endpoints) = self.parked {
            drain_commands_into_snapshot(&mut endpoints.snapshot, &mut endpoints.cmd_rx);
        } else {
            return;
        }

        if self.last_rebuild_attempt.elapsed() < STREAM_REBUILD_COOLDOWN {
            return;
        }
        self.last_rebuild_attempt = Instant::now();

        let Ok((device, supported_config)) = open_default_output_device() else {
            return;
        };
        let new_rate = supported_config.sample_rate();
        let current_sf = match self.shared_soundfont.lock() {
            Ok(g) => Arc::clone(&g),
            Err(_) => return,
        };
        let Ok(mut new_engine) = ChordEngine::new(&current_sf, new_rate) else {
            return;
        };

        let Some(endpoints) = self.parked.take() else {
            return;
        };
        new_engine.restore_snapshot(endpoints.snapshot);
        self.invalidated.store(false, Ordering::Release);

        let state = ActiveCallbackState {
            engine: new_engine,
            decimator: WaveformDecimator::new(new_rate),
            endpoints: Some((
                endpoints.cmd_rx,
                endpoints.wave_tx,
                endpoints.sf_swap_rx,
                endpoints.sf_retire_tx,
            )),
            handoff: Arc::clone(&self.handoff),
        };

        let device_name = device.to_string();
        match Self::spawn_stream_for_device(
            &device,
            supported_config,
            state,
            Arc::clone(&self.invalidated),
        ) {
            Ok(rebuilt_stream) => {
                self.sample_rate = new_rate;
                self.shared_sample_rate.store(new_rate, Ordering::Release);
                self.stream = Some(rebuilt_stream);
                eprintln!(
                    "[audio-engine] Rebuilt output stream cleanly on '{device_name}' ({new_rate} Hz)."
                );
            }
            Err(err) => {
                // `state` was dropped on error, returning endpoints to `self.handoff`.
                if let Ok(mut guard) = self.handoff.lock() {
                    self.parked = guard.take();
                }
                eprintln!("[audio-engine] Rebuild attempt deferred ({err}); will retry...");
            }
        }
    }

    fn shutdown(mut self) {
        if let Some(stream) = self.stream.take() {
            let _ = stream.pause();
            drop(stream);
        }
    }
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

fn run_test_progression(
    cmd_tx: &mut Producer<SynthCommand>,
    supervisor: &mut OutputStreamSupervisor,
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

    const TICKS_PER_CHORD: u32 = 90;
    const TICK_DURATION: Duration = Duration::from_millis(20);
    const RELEASE_TAIL_TICKS: u32 = 60;

    let preset = PRESETS[preset_index];
    push_cmd_with_retry(cmd_tx, SynthCommand::Preset(preset_index))?;
    push_cmd_with_retry(cmd_tx, SynthCommand::Volume(0.75))?;
    push_cmd_with_retry(cmd_tx, SynthCommand::Filter(PROGRESSION[0].filter_start))?;
    thread::sleep(Duration::from_millis(25));

    println!(
        "Playing C Major progression (I -> V -> vi -> IV) on preset [{}] '{}' (GM Program {})...",
        preset.index, preset.name, preset.program
    );

    'progression: for (idx, step) in PROGRESSION.iter().enumerate() {
        if !running.load(Ordering::Relaxed) {
            break;
        }
        supervisor.maintain();
        let sr_f32 = supervisor.sample_rate as f32;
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

        push_cmd_with_retry(cmd_tx, SynthCommand::chord(step.notes, DEFAULT_CHORD_VELOCITY))?;

        for tick in 0..TICKS_PER_CHORD {
            if !running.load(Ordering::Relaxed) {
                break 'progression;
            }
            supervisor.maintain();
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
            supervisor.maintain();
            let progress = (tick as f32) / (RELEASE_TAIL_TICKS as f32);
            let vol = 0.75 * (1.0 - progress);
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

fn print_midi_ports() {
    let ports = enumerate_midi_ports();
    for p in &ports {
        println!(
            "MIDI_PORT|{}|{}|{}",
            p.sorted_index,
            p.kind.as_tag(),
            p.name.replace('|', "/")
        );
    }
}

fn spawn_soundfont_loader_thread(
    shared_soundfont: Arc<Mutex<Arc<SoundFont>>>,
    shared_sample_rate: Arc<AtomicU32>,
    mut sf_swap_tx: Producer<PreparedSoundFont>,
    mut sf_retire_rx: Consumer<Box<Synthesizer>>,
    running: Arc<AtomicBool>,
) -> Result<(SyncSender<PathBuf>, thread::JoinHandle<()>), String> {
    let (req_tx, req_rx) = mpsc::sync_channel::<PathBuf>(SOUNDFONT_RING_CAPACITY);
    let handle = thread::Builder::new()
        .name("sf2-hot-loader".to_string())
        .spawn(move || {
            while running.load(Ordering::Relaxed) {
                while let Ok(retired_synth) = sf_retire_rx.pop() {
                    drop(retired_synth);
                }

                match req_rx.recv_timeout(Duration::from_millis(50)) {
                    Ok(path) => match load_custom_soundfont(&path) {
                        Ok(sf) => {
                            let sr = shared_sample_rate.load(Ordering::Acquire);
                            let is_custom = path
                                .file_name()
                                .and_then(|n| n.to_str())
                                .map(|name| !name.eq_ignore_ascii_case("generaluser-gs.sf2"))
                                .unwrap_or(true);
                            match build_prepared_soundfont(&sf, sr, is_custom) {
                                Ok(prepared) => {
                                    if let Ok(mut guard) = shared_soundfont.lock() {
                                        *guard = Arc::clone(&sf);
                                    }
                                    if sf_swap_tx.push(prepared).is_ok() {
                                        eprintln!(
                                            "[soundfont] Hot-swapped '{}' cleanly ({} Hz).",
                                            path.display(),
                                            sr
                                        );
                                    }
                                }
                                Err(err) => {
                                    eprintln!("[soundfont] Failed preparing '{}': {err}", path.display());
                                }
                            }
                        }
                        Err(err) => {
                            eprintln!("[soundfont] Ignored '{}': {err}", path.display());
                        }
                    },
                    Err(RecvTimeoutError::Timeout) => {}
                    Err(RecvTimeoutError::Disconnected) => break,
                }
            }
            while let Ok(retired_synth) = sf_retire_rx.pop() {
                drop(retired_synth);
            }
        })
        .map_err(|e| format!("Failed spawning SoundFont loader thread: {e}"))?;
    Ok((req_tx, handle))
}

fn run() -> Result<(), String> {
    let opts = parse_cli_args()?;
    if opts.show_help {
        print_usage();
        return Ok(());
    }
    if opts.list_midi {
        print_midi_ports();
        return Ok(());
    }

    let sf_path = resolve_soundfont_path(opts.soundfont_path.as_deref())?;
    let soundfont = if opts.soundfont_path.is_some() {
        load_custom_soundfont(&sf_path)?
    } else {
        load_soundfont(&sf_path)?
    };

    // Bind OSC UDP socket upfront so port conflicts fail fast before starting WASAPI.
    let osc_socket = if opts.test_progression {
        None
    } else {
        Some(bind_localhost_udp(opts.osc_port)?)
    };

    let running = install_ctrlc_handler()?;

    let (mut cmd_tx, cmd_rx) = RingBuffer::<SynthCommand>::new(COMMAND_RING_CAPACITY);
    let (wave_tx, wave_rx) = RingBuffer::<WaveformFrame>::new(WAVEFORM_RING_CAPACITY);
    let (sf_swap_tx, sf_swap_rx) = RingBuffer::<PreparedSoundFont>::new(SOUNDFONT_RING_CAPACITY);
    let (sf_retire_tx, sf_retire_rx) =
        RingBuffer::<Box<Synthesizer>>::new(SOUNDFONT_RING_CAPACITY);

    let wave_thread =
        spawn_waveform_sender_thread(wave_rx, opts.wave_port, Arc::clone(&running))?;
    let (mut supervisor, device_name, sample_rate, channels, sample_format) =
        OutputStreamSupervisor::start_initial(
            soundfont,
            opts.preset_index,
            (cmd_rx, wave_tx, sf_swap_rx, sf_retire_tx),
        )?;
    let (sf_req_tx, sf_loader_thread) = spawn_soundfont_loader_thread(
        Arc::clone(&supervisor.shared_soundfont),
        Arc::clone(&supervisor.shared_sample_rate),
        sf_swap_tx,
        sf_retire_rx,
        Arc::clone(&running),
    )?;

    println!(
        "Conduct audio-engine v{} | device='{}' | rate={} Hz | channels={} | format={} | preset='{}' | sf2='{}'",
        env!("CARGO_PKG_VERSION"),
        device_name,
        sample_rate,
        channels,
        sample_format,
        PRESETS[opts.preset_index].name,
        sf_path.display()
    );

    let run_result = if let Some(socket) = osc_socket {
        let mut midi_out: MidiOutEngine<MidiOutputConnection> = MidiOutEngine::new();
        midi_out.set_preset(opts.preset_index);

        print_midi_ports();
        println!(
            "[READY] OSC listening on 127.0.0.1:{} | /vis/wave ({} floats @ ~40 Hz) -> 127.0.0.1:{}",
            opts.osc_port, WAVE_SAMPLES, opts.wave_port
        );
        let _ = io::stdout().flush();

        while running.load(Ordering::Relaxed) {
            poll_osc_socket_once(&socket, &mut cmd_tx, &mut midi_out, &sf_req_tx, &running);
            supervisor.maintain();
        }

        midi_out.all_notes_off();
        let _ = cmd_tx.push(SynthCommand::Panic);
        thread::sleep(Duration::from_millis(25));
        Ok(())
    } else {
        let res = run_test_progression(&mut cmd_tx, &mut supervisor, opts.preset_index, &running);
        running.store(false, Ordering::SeqCst);
        res
    };

    drop(sf_req_tx);
    let _ = sf_loader_thread.join();
    let _ = wave_thread.join();
    supervisor.shutdown();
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
