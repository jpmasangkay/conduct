use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use rustysynth::{SoundFont, Synthesizer, SynthesizerSettings};

use crate::filter::{
    sanitize_unit, StereoBiquadHighPass, StereoBiquadLowPass, StereoPeakLimiter,
    HIGH_PASS_CUTOFF_HZ,
};
use crate::va_synth::{VaPatch, VaSynth};

/// Fixed internal render slice size (zero heap allocations in the real-time callback).
pub const RENDER_CHUNK_FRAMES: usize = 64;
/// Upper bound on notes accepted in a single chord command.
pub const MAX_CHORD_NOTES: usize = 16;
/// Gentle musical MIDI velocity avoiding harsh SoundFont velocity-layer bark/distortion.
pub const DEFAULT_CHORD_VELOCITY: i32 = 82;
/// Expressive velocity for monophonic Theremin / Lead solo notes.
pub const DEFAULT_LEAD_VELOCITY: i32 = 96;
/// Minimum valid bundled GeneralUser SoundFont size (20 MiB) matching Phase 0 safety invariant.
const MIN_BUNDLED_SF2_BYTES: u64 = 20 * 1024 * 1024;
/// Minimum valid user custom SoundFont size (8 KiB — supports compact single-patch custom .sf2s).
const MIN_CUSTOM_SF2_BYTES: u64 = 8 * 1024;
/// Maximum valid SoundFont size (512 MiB) bounding memory usage on untrusted custom .sf2 files.
const MAX_SF2_BYTES: u64 = 512 * 1024 * 1024;
/// MIDI channel used for polyphonic chord & primary arpeggio playback (Channel 1 = index 0).
const SYNTH_MIDI_CHANNEL: i32 = 0;
/// Companion MIDI channel (Channel 2 = index 1) for soft motif accompaniment (e.g. Canon in D).
const COMPANION_MIDI_CHANNEL: i32 = 1;
/// GM Program for companion motif voice (46 = Orchestral Harp, gentle blend over Strings/Pads).
const COMPANION_GM_PROGRAM: i32 = 46;
/// Dedicated MIDI channel used for monophonic Theremin / Lead playback (isolates ±12st pitch bend).
const LEAD_MIDI_CHANNEL: i32 = 2;
/// GM RPN 0,0 Pitch Bend Sensitivity (±12 semitones -> ±1 octave, 24-semitone total span).
const LEAD_PITCH_BEND_SEMITONES: i32 = 12;
/// Warm GM Reverb Send (CC 91) and Chorus Send (CC 93) for lush, natural chord transitions.
const GM_REVERB_SEND: i32 = 62;
const GM_CHORUS_SEND: i32 = 30;
/// Per-sample volume smoothing time constant (30 ms for silky Hand-Y volume swells).
const VOLUME_SMOOTH_TAU_SECS: f32 = 0.030;
/// Anti-click mute ramp duration on `panic()` (5 ms is perceptually instant yet click-free).
const PANIC_FADE_SECS: f32 = 0.005;
/// Anti-click fade-in duration when resuming from panic mute (2 ms).
const RESUME_FADE_SECS: f32 = 0.002;
/// Click-free crossfade duration when switching between native `VaSynth` and `rustysynth` (5 ms).
const BUS_CROSSFADE_SECS: f32 = 0.005;
/// Gentle upward chord strum stagger per note (24 ms within 22..26 ms spec).
const STRUM_STEP_SECS: f32 = 0.024;
/// Upper bound on concurrent sample-counted arpeggio/pulse/motif note gates (zero RT allocations).
const MAX_ARP_GATES: usize = 32;
/// Clean master headroom gain calibrated so 4–5 note chords peak around `0.60..0.74` at default volume.
const MASTER_HEADROOM_GAIN: f32 = 5.30;

/// General MIDI preset definition mapped to the 7-preset Gesture Synth palette.
#[derive(Clone, Copy, Debug)]
pub struct PresetSpec {
    pub index: usize,
    pub name: &'static str,
    pub bank: i32,
    pub program: i32,
    pub gain_trim: f32,
    pub plucked: bool,
}

/// The 7 musical General MIDI presets ordered with the smoothest, most playable sounds first.
pub const PRESETS: [PresetSpec; 7] = [
    PresetSpec {
        index: 0,
        name: "Warm Synth",
        bank: 0,
        program: 89, // GM Pad 2 (Warm Pad)
        gain_trim: 2.35,
        plucked: false,
    },
    PresetSpec {
        index: 1,
        name: "Electric Piano",
        bank: 0,
        program: 4, // GM Electric Piano 1 (Rhodes) — plucked/strummed
        gain_trim: 2.48,
        plucked: true,
    },
    PresetSpec {
        index: 2,
        name: "Clean Guitar",
        bank: 0,
        program: 26, // GM Electric Guitar (Jazz — warm, clean) — plucked/strummed
        gain_trim: 1.10,
        plucked: true,
    },
    PresetSpec {
        index: 3,
        name: "Strings",
        bank: 0,
        program: 48, // GM String Ensemble 1
        gain_trim: 1.38,
        plucked: false,
    },
    PresetSpec {
        index: 4,
        name: "Bright Synth",
        bank: 0,
        program: 90, // GM Pad 3 (Polysynth — gently trimmed so it isn't piercing)
        gain_trim: 1.34,
        plucked: false,
    },
    PresetSpec {
        index: 5,
        name: "Retro Synth",
        bank: 0,
        program: 80, // GM Lead 1 (Square — gently trimmed & warmed)
        gain_trim: 0.76,
        plucked: false,
    },
    PresetSpec {
        index: 6,
        name: "Horns",
        bank: 0,
        program: 61, // GM Brass Section (gently trimmed so it never blares)
        gain_trim: 1.26,
        plucked: false,
    },
];

/// Portable snapshot of live synth state preserved across WASAPI output stream rebuilds.
#[derive(Clone, Copy, Debug)]
pub struct EngineSnapshot {
    pub preset_index: usize,
    pub using_custom_sf2: bool,
    pub target_volume: f32,
    pub target_filter: f32,
    pub local_audio_enabled: bool,
    pub active_notes_mask: u128,
    pub last_velocity: i32,
    pub active_lead_note: i32,
    pub lead_pitch_bend: f32,
    pub lead_expression: f32,
    pub lead_vibrato: f32,
}

#[derive(Clone, Copy, Debug, Default)]
struct PendingStrumNote {
    note: i32,
    velocity: i32,
    frames_remaining: u32,
}

#[derive(Clone, Copy, Debug, Default)]
struct ArpVoiceGate {
    active: bool,
    channel: i32,
    note: i32,
    frames_remaining: u32,
}

/// Pre-built off-thread `Synthesizer` + resolved `(bank, program)` map for zero-allocation RT hot-swap.
pub struct PreparedSoundFont {
    pub synth: Box<Synthesizer>,
    pub patch_map: [(i32, i32); PRESETS.len()],
    pub companion_patch: (i32, i32),
    pub is_custom: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum GateState {
    Active,
    FadingIn { current: f32, step: f32 },
    SwappingOut { current: f32, step: f32 },
    Panicking { current: f32, step: f32 },
    Muted,
}

/// Resolve `assets/GeneralUser-GS.sf2` cleanly in dev mode (repo root or `audio-engine/`)
/// AND in packaged Windows portable mode (beside `GestureSynth.exe` / `_internal/assets/`).
pub fn resolve_soundfont_path(explicit: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(custom) = explicit {
        if custom.is_file() {
            return Ok(custom.to_path_buf());
        }
        return Err(format!(
            "Explicit SoundFont path does not exist: {}",
            custom.display()
        ));
    }

    let mut candidates: [Option<PathBuf>; 8] = [
        Some(PathBuf::from("assets/GeneralUser-GS.sf2")),
        Some(PathBuf::from("../assets/GeneralUser-GS.sf2")),
        None,
        None,
        None,
        None,
        None,
        Some(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../assets/GeneralUser-GS.sf2"),
        ),
    ];

    if let Ok(exe_path) = std::env::current_exe() {
        if let Some(exe_dir) = exe_path.parent() {
            candidates[2] = Some(exe_dir.join("assets/GeneralUser-GS.sf2"));
            candidates[3] = Some(exe_dir.join("_internal/assets/GeneralUser-GS.sf2"));
            candidates[4] = Some(exe_dir.join("../assets/GeneralUser-GS.sf2"));
            candidates[5] = Some(exe_dir.join("../../assets/GeneralUser-GS.sf2"));
            candidates[6] = Some(exe_dir.join("../../../assets/GeneralUser-GS.sf2"));
        }
    }

    for candidate in candidates.into_iter().flatten() {
        if candidate.is_file() {
            return Ok(candidate);
        }
    }

    Err(
        "Could not locate assets/GeneralUser-GS.sf2 (checked ./assets, ../assets, and app bundle). \
         Run `python3.11 scripts/fetch_assets.py` first."
            .to_string(),
    )
}

/// Validate `.sf2` size + `RIFF....sfbk` magic bytes at the boundary and parse into `Arc<SoundFont>`.
pub fn load_soundfont(path: &Path) -> Result<Arc<SoundFont>, String> {
    load_soundfont_with_min_size(path, MIN_BUNDLED_SF2_BYTES)
}

/// Validate and load a custom user `.sf2` (`8 KiB ..= 512 MiB` + `RIFF....sfbk` magic header).
pub fn load_custom_soundfont(path: &Path) -> Result<Arc<SoundFont>, String> {
    load_soundfont_with_min_size(path, MIN_CUSTOM_SF2_BYTES)
}

fn load_soundfont_with_min_size(path: &Path, min_bytes: u64) -> Result<Arc<SoundFont>, String> {
    let mut file = File::open(path)
        .map_err(|e| format!("Failed to open SoundFont {}: {e}", path.display()))?;

    let metadata = file
        .metadata()
        .map_err(|e| format!("Failed to stat SoundFont {}: {e}", path.display()))?;

    let size = metadata.len();
    if !(min_bytes..=MAX_SF2_BYTES).contains(&size) {
        return Err(format!(
            "SoundFont {} failed size check ({} bytes; expected {}..={} bytes)",
            path.display(),
            size,
            min_bytes,
            MAX_SF2_BYTES
        ));
    }

    let mut header = [0u8; 12];
    file.read_exact(&mut header)
        .map_err(|e| format!("Failed reading SoundFont header {}: {e}", path.display()))?;

    if &header[0..4] != b"RIFF" || &header[8..12] != b"sfbk" {
        return Err(format!(
            "SoundFont {} failed RIFF/sfbk magic byte verification",
            path.display()
        ));
    }

    file.seek(SeekFrom::Start(0))
        .map_err(|e| format!("Failed seeking SoundFont {}: {e}", path.display()))?;

    let sf = SoundFont::new(&mut file)
        .map_err(|e| format!("rustysynth failed to parse {}: {e}", path.display()))?;

    Ok(Arc::new(sf))
}

/// Resolve each of the 7 preset slots to `(bank, program)` in `soundfont`, falling back
/// gracefully to the first melodic preset when a custom `.sf2` only defines a subset of patches.
pub fn resolve_patch_map_for_soundfont(soundfont: &SoundFont) -> [(i32, i32); PRESETS.len()] {
    let sf_presets = soundfont.get_presets();
    let fallback = sf_presets
        .iter()
        .find(|p| p.get_bank_number() < 128)
        .or_else(|| sf_presets.first())
        .map(|p| (p.get_bank_number(), p.get_patch_number()))
        .unwrap_or((0, 0));

    let mut out = [(0i32, 0i32); PRESETS.len()];
    for (idx, spec) in PRESETS.iter().enumerate() {
        let exact = sf_presets
            .iter()
            .any(|p| p.get_bank_number() == spec.bank && p.get_patch_number() == spec.program);
        out[idx] = if exact {
            (spec.bank, spec.program)
        } else {
            fallback
        };
    }
    out
}

/// Build a `PreparedSoundFont` off the real-time audio thread for wait-free hot-swapping.
pub fn build_prepared_soundfont(
    soundfont: &Arc<SoundFont>,
    sample_rate: u32,
    is_custom: bool,
) -> Result<PreparedSoundFont, String> {
    if !(8_000..=384_000).contains(&sample_rate) {
        return Err(format!("Unsupported output sample rate: {sample_rate} Hz"));
    }
    let mut settings = SynthesizerSettings::new(sample_rate as i32);
    settings.maximum_polyphony = 64;
    settings.enable_reverb_and_chorus = true;

    let mut synth = Synthesizer::new(soundfont, &settings)
        .map_err(|e| format!("Failed to initialize rustysynth at {sample_rate} Hz: {e}"))?;
    synth.set_master_volume(0.55);

    let patch_map = resolve_patch_map_for_soundfont(soundfont);
    let has_harp = soundfont
        .get_presets()
        .iter()
        .any(|p| p.get_bank_number() == 0 && p.get_patch_number() == COMPANION_GM_PROGRAM);
    let companion_patch = if has_harp {
        (0, COMPANION_GM_PROGRAM)
    } else {
        patch_map[0]
    };
    Ok(PreparedSoundFont {
        synth: Box::new(synth),
        patch_map,
        companion_patch,
        is_custom,
    })
}

/// Hybrid Real-Time Synth Engine:
/// - Native pure-Rust `VaSynth` (PolyBLEP + 4x warmth + Cytomic ZDF resonant SVF + Freeverb)
///   for `Warm Synth` (0), `Bright Synth` (4), and `Retro Synth` (5) on the default bank.
/// - `rustysynth` (`GeneralUser-GS.sf2` + hot-swappable custom `.sf2`) with non-resonant Q=0.707 LP
///   for `Electric Piano` (1), `Clean Guitar` (2), `Strings` (3), `Horns` (6), and custom `.sf2`s.
/// - Click-free 5 ms bus crossfade, 85 Hz speaker-protection HPF, and stereo 0.88 peak limiter.
pub struct ChordEngine {
    synth: Box<Synthesizer>,
    va_synth: Box<VaSynth>,
    using_custom_sf2: bool,
    va_bus_gain: f32,
    va_bus_target: f32,
    sf2_bus_gain: f32,
    sf2_bus_target: f32,
    bus_crossfade_step: f32,
    patch_map: [(i32, i32); PRESETS.len()],
    pending_swap: Option<PreparedSoundFont>,
    retired_synth: Option<Box<Synthesizer>>,
    high_pass: StereoBiquadHighPass,
    low_pass: StereoBiquadLowPass,
    limiter: StereoPeakLimiter,
    sample_rate: u32,
    sounding_notes_mask: u128,
    target_chord_mask: u128,
    strum_queue: [PendingStrumNote; MAX_CHORD_NOTES],
    strum_len: usize,
    strum_step_frames: u32,
    arp_gates: [ArpVoiceGate; MAX_ARP_GATES],
    companion_patch: (i32, i32),
    last_velocity: i32,
    active_lead_note: i32,
    lead_pitch_bend: f32,
    lead_expression: f32,
    lead_vibrato: f32,
    current_preset_index: usize,
    current_volume: f32,
    target_volume: f32,
    local_audio_current: f32,
    local_audio_target: f32,
    volume_smooth_alpha: f32,
    panic_step: f32,
    resume_step: f32,
    gate: GateState,
    scratch_left: [f32; RENDER_CHUNK_FRAMES],
    scratch_right: [f32; RENDER_CHUNK_FRAMES],
    va_scratch_left: [f32; RENDER_CHUNK_FRAMES],
    va_scratch_right: [f32; RENDER_CHUNK_FRAMES],
}

impl ChordEngine {
    pub fn new(soundfont: &Arc<SoundFont>, sample_rate: u32) -> Result<Self, String> {
        let mut prepared = build_prepared_soundfont(soundfont, sample_rate, false)?;

        let sr_f32 = sample_rate as f32;
        let volume_smooth_alpha = 1.0 - (-1.0 / (VOLUME_SMOOTH_TAU_SECS * sr_f32)).exp();
        let panic_frames = (PANIC_FADE_SECS * sr_f32).max(16.0);
        let resume_frames = (RESUME_FADE_SECS * sr_f32).max(8.0);
        let crossfade_frames = (BUS_CROSSFADE_SECS * sr_f32).max(16.0);
        let strum_step_frames = ((STRUM_STEP_SECS * sr_f32).round() as u32).max(1);

        let initial_volume = 0.75f32;
        let initial_filter = 0.50f32;

        let (b0, p0) = prepared.patch_map[0];
        let (cb, cp) = prepared.companion_patch;
        apply_channel_bank_program(&mut prepared.synth, SYNTH_MIDI_CHANNEL, b0, p0);
        apply_channel_bank_program(&mut prepared.synth, COMPANION_MIDI_CHANNEL, cb, cp);
        apply_channel_bank_program(&mut prepared.synth, LEAD_MIDI_CHANNEL, b0, p0);
        configure_lead_channel_controllers(&mut prepared.synth);

        let mut va_synth = VaSynth::new(sample_rate, initial_filter);
        va_synth.set_patch(VaPatch::Warm);

        let engine = Self {
            synth: prepared.synth,
            va_synth,
            using_custom_sf2: false,
            va_bus_gain: 1.0,
            va_bus_target: 1.0,
            sf2_bus_gain: 0.0,
            sf2_bus_target: 0.0,
            bus_crossfade_step: 1.0 / crossfade_frames,
            patch_map: prepared.patch_map,
            pending_swap: None,
            retired_synth: None,
            high_pass: StereoBiquadHighPass::new(sample_rate, HIGH_PASS_CUTOFF_HZ),
            low_pass: StereoBiquadLowPass::new(sample_rate, initial_filter),
            limiter: StereoPeakLimiter::new(sample_rate),
            sample_rate,
            sounding_notes_mask: 0,
            target_chord_mask: 0,
            strum_queue: [PendingStrumNote::default(); MAX_CHORD_NOTES],
            strum_len: 0,
            strum_step_frames,
            arp_gates: [ArpVoiceGate::default(); MAX_ARP_GATES],
            companion_patch: prepared.companion_patch,
            last_velocity: DEFAULT_CHORD_VELOCITY,
            active_lead_note: -1,
            lead_pitch_bend: 0.0,
            lead_expression: 1.0,
            lead_vibrato: 0.0,
            current_preset_index: 0,
            current_volume: initial_volume,
            target_volume: initial_volume,
            local_audio_current: 1.0,
            local_audio_target: 1.0,
            volume_smooth_alpha,
            panic_step: 1.0 / panic_frames,
            resume_step: 1.0 / resume_frames,
            gate: GateState::Active,
            scratch_left: [0.0; RENDER_CHUNK_FRAMES],
            scratch_right: [0.0; RENDER_CHUNK_FRAMES],
            va_scratch_left: [0.0; RENDER_CHUNK_FRAMES],
            va_scratch_right: [0.0; RENDER_CHUNK_FRAMES],
        };

        assert_eq!(engine.sounding_notes_mask, 0);
        assert_eq!(engine.current_preset().program, PRESETS[0].program);
        assert!(engine.using_va_synth());
        Ok(engine)
    }

    #[inline]
    pub fn using_va_synth(&self) -> bool {
        !self.using_custom_sf2 && VaPatch::from_preset_index(self.current_preset_index).is_some()
    }

    pub fn snapshot(&self) -> EngineSnapshot {
        EngineSnapshot {
            preset_index: self.current_preset_index,
            using_custom_sf2: self.using_custom_sf2,
            target_volume: self.target_volume,
            target_filter: self.low_pass.target_cutoff_norm(),
            local_audio_enabled: self.local_audio_target >= 0.5,
            active_notes_mask: self.target_chord_mask,
            last_velocity: self.last_velocity,
            active_lead_note: self.active_lead_note,
            lead_pitch_bend: self.lead_pitch_bend,
            lead_expression: self.lead_expression,
            lead_vibrato: self.lead_vibrato,
        }
    }

    pub fn restore_snapshot(&mut self, snap: EngineSnapshot) {
        let clamped_idx = snap.preset_index.min(PRESETS.len() - 1);
        self.current_preset_index = clamped_idx;
        self.using_custom_sf2 = snap.using_custom_sf2;
        if let Some(patch) = VaPatch::from_preset_index(clamped_idx) {
            self.va_synth.set_patch(patch);
        }
        let use_va = self.using_va_synth();
        self.va_bus_gain = if use_va { 1.0 } else { 0.0 };
        self.va_bus_target = self.va_bus_gain;
        self.sf2_bus_gain = if use_va { 0.0 } else { 1.0 };
        self.sf2_bus_target = self.sf2_bus_gain;

        let (bank, prog) = self.patch_map[clamped_idx];
        let (cb, cp) = self.companion_patch;
        apply_channel_bank_program(&mut self.synth, SYNTH_MIDI_CHANNEL, bank, prog);
        apply_channel_bank_program(&mut self.synth, COMPANION_MIDI_CHANNEL, cb, cp);
        apply_channel_bank_program(&mut self.synth, LEAD_MIDI_CHANNEL, bank, prog);
        configure_lead_channel_controllers(&mut self.synth);

        let clean_vol = sanitize_unit(snap.target_volume);
        self.current_volume = clean_vol;
        self.target_volume = clean_vol;
        let local_g = if snap.local_audio_enabled { 1.0 } else { 0.0 };
        self.local_audio_current = local_g;
        self.local_audio_target = local_g;
        self.low_pass = StereoBiquadLowPass::new(self.sample_rate, snap.target_filter);
        self.va_synth.set_filter_norm(snap.target_filter);
        self.last_velocity = snap.last_velocity.clamp(1, 127);
        self.sounding_notes_mask = 0;
        self.target_chord_mask = 0;
        self.strum_len = 0;
        self.active_lead_note = -1;

        if snap.active_notes_mask != 0 {
            let mut notes = [0i32; MAX_CHORD_NOTES];
            let mut count = 0usize;
            let mut mask = snap.active_notes_mask;
            while mask != 0 && count < MAX_CHORD_NOTES {
                notes[count] = mask.trailing_zeros() as i32;
                mask &= mask - 1;
                count += 1;
            }
            self.set_chord(&notes[..count], self.last_velocity);
        }

        self.set_lead_pitch(snap.lead_pitch_bend);
        self.set_lead_expression(snap.lead_expression);
        self.set_lead_vibrato(snap.lead_vibrato);
        if (0..=127).contains(&snap.active_lead_note) {
            self.set_lead_note(snap.active_lead_note);
        }
    }

    #[inline]
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    #[cfg(test)]
    #[inline]
    pub fn active_notes_mask(&self) -> u128 {
        self.target_chord_mask
    }

    #[inline]
    pub fn current_preset(&self) -> PresetSpec {
        PRESETS[self.current_preset_index]
    }

    /// Set target MIDI notes (`0..=127`):
    /// - Sustained presets smoothly diff against active notes (keeping shared chord tones sustaining).
    /// - Plucked presets (`Electric Piano`, `Clean Guitar`) cleanly release the old chord and strum
    ///   all notes of the new chord from low to high (~18 ms per note).
    pub fn set_chord(&mut self, notes: &[i32], velocity: i32) {
        let clamped_vel = velocity.clamp(0, 127);
        let mut target_mask: u128 = 0;

        for &note in notes.iter().take(MAX_CHORD_NOTES) {
            if (0..128).contains(&note) && clamped_vel > 0 {
                target_mask |= 1u128 << (note as u32);
            }
        }

        if target_mask != 0 {
            self.last_velocity = clamped_vel;
            match self.gate {
                GateState::Muted => {
                    self.gate = GateState::FadingIn {
                        current: 0.0,
                        step: self.resume_step,
                    };
                }
                GateState::Panicking { current, .. } => {
                    self.gate = GateState::FadingIn {
                        current,
                        step: self.resume_step,
                    };
                }
                GateState::Active
                | GateState::FadingIn { .. }
                | GateState::SwappingOut { .. } => {}
            }
        }

        if target_mask == 0 {
            self.strum_len = 0;
            self.release_mask(self.sounding_notes_mask);
            self.va_synth.release_all_chord_and_arp_voices();
            self.sounding_notes_mask = 0;
            self.target_chord_mask = 0;
            self.release_all_arp_gates();
            return;
        }

        if self.using_va_synth() {
            // Native VaSynth: infinite-sustain shared-tone voice leading (S = 1.0)
            self.strum_len = 0;
            let to_release = self.sounding_notes_mask & !target_mask;
            let to_trigger = target_mask & !self.sounding_notes_mask;
            assert_eq!(to_release & to_trigger, 0);

            let mut rel = to_release;
            while rel != 0 {
                let note = rel.trailing_zeros() as i32;
                rel &= rel - 1;
                self.va_synth.chord_note_off(note);
            }
            let mut trig = to_trigger;
            while trig != 0 {
                let note = trig.trailing_zeros() as i32;
                trig &= trig - 1;
                self.va_synth.chord_note_on(note, self.last_velocity);
            }
            self.sounding_notes_mask = target_mask;
            self.target_chord_mask = target_mask;
            return;
        }

        let is_plucked = PRESETS[self.current_preset_index].plucked;

        if is_plucked {
            if target_mask == self.target_chord_mask {
                return;
            }
            // Release ONLY non-shared chord tones immediately so shared voices keep ringing
            // until the gentle 24 ms upward strum roll reaches each string!
            let non_shared = self.sounding_notes_mask & !target_mask;
            self.release_mask(non_shared);
            self.sounding_notes_mask &= target_mask;
            self.strum_len = 0;
            self.target_chord_mask = target_mask;

            let mut mask = target_mask;
            let mut order_idx = 0u32;
            while mask != 0 && self.strum_len < MAX_CHORD_NOTES {
                let note = mask.trailing_zeros() as i32;
                mask &= mask - 1;
                let tapered_vel = (self.last_velocity - (order_idx as i32) * 3).clamp(44, 127);
                if order_idx == 0 {
                    let bit = 1u128 << (note as u32);
                    if (self.sounding_notes_mask & bit) != 0 {
                        self.synth.note_off(SYNTH_MIDI_CHANNEL, note);
                    }
                    self.synth
                        .note_on(SYNTH_MIDI_CHANNEL, note, tapered_vel);
                    self.sounding_notes_mask |= bit;
                } else {
                    self.strum_queue[self.strum_len] = PendingStrumNote {
                        note,
                        velocity: tapered_vel,
                        frames_remaining: order_idx * self.strum_step_frames,
                    };
                    self.strum_len += 1;
                }
                order_idx += 1;
            }
            return;
        }

        // Sustained preset: cancel any pending strum and diff smoothly
        self.strum_len = 0;
        let to_release = self.sounding_notes_mask & !target_mask;
        let to_trigger = target_mask & !self.sounding_notes_mask;
        assert_eq!(
            to_release & to_trigger,
            0,
            "released and triggered MIDI note sets must be strictly disjoint"
        );

        self.release_mask(to_release);

        let mut trig = to_trigger;
        while trig != 0 {
            let note = trig.trailing_zeros() as i32;
            trig &= trig - 1;
            self.synth
                .note_on(SYNTH_MIDI_CHANNEL, note, self.last_velocity);
        }

        self.sounding_notes_mask = target_mask;
        self.target_chord_mask = target_mask;
        assert_eq!(self.sounding_notes_mask, target_mask);
    }

    #[inline]
    fn release_mask(&mut self, mut mask: u128) {
        while mask != 0 {
            let note = mask.trailing_zeros() as i32;
            mask &= mask - 1;
            self.synth.note_off(SYNTH_MIDI_CHANNEL, note);
        }
    }

    /// Select one of the 7 musical presets (`0..=6`) with click-free 5 ms VA/SF2 crossfade.
    pub fn set_preset(&mut self, index: usize) {
        let clamped_idx = index.min(PRESETS.len() - 1);
        if clamped_idx == self.current_preset_index {
            return;
        }

        let was_va = self.using_va_synth();
        let held_target = self.target_chord_mask;
        let held_lead = self.active_lead_note;

        self.current_preset_index = clamped_idx;
        let now_va = self.using_va_synth();
        if let Some(patch) = VaPatch::from_preset_index(clamped_idx) {
            self.va_synth.set_patch(patch);
        }

        // Switching within native VaSynth presets updates patch timbre smoothly in-place!
        if was_va && now_va {
            assert_eq!(self.current_preset_index, clamped_idx);
            assert_eq!(self.target_chord_mask, held_target);
            return;
        }

        // Release notes cleanly on outgoing synth engine (no stuck notes!)
        if was_va {
            self.va_synth.release_all_chord_and_arp_voices();
            self.va_synth.set_lead_note(-1);
        } else {
            self.release_mask(self.sounding_notes_mask);
            self.release_all_arp_gates();
            if (0..=127).contains(&held_lead) {
                self.synth.note_off(LEAD_MIDI_CHANNEL, held_lead);
            }
        }
        self.sounding_notes_mask = 0;
        self.target_chord_mask = 0;
        self.strum_len = 0;
        self.active_lead_note = -1;

        self.va_bus_target = if now_va { 1.0 } else { 0.0 };
        self.sf2_bus_target = if now_va { 0.0 } else { 1.0 };

        let (bank, prog) = self.patch_map[clamped_idx];
        let (cb, cp) = self.companion_patch;
        apply_channel_bank_program(&mut self.synth, SYNTH_MIDI_CHANNEL, bank, prog);
        apply_channel_bank_program(&mut self.synth, COMPANION_MIDI_CHANNEL, cb, cp);
        apply_channel_bank_program(&mut self.synth, LEAD_MIDI_CHANNEL, bank, prog);
        configure_lead_channel_controllers(&mut self.synth);
        self.set_lead_pitch(self.lead_pitch_bend);
        self.set_lead_expression(self.lead_expression);
        self.set_lead_vibrato(self.lead_vibrato);

        if held_target != 0 {
            let mut notes = [0i32; MAX_CHORD_NOTES];
            let mut count = 0usize;
            let mut m = held_target;
            while m != 0 && count < MAX_CHORD_NOTES {
                notes[count] = m.trailing_zeros() as i32;
                m &= m - 1;
                count += 1;
            }
            self.set_chord(&notes[..count], self.last_velocity);
        }
        if (0..=127).contains(&held_lead) {
            self.set_lead_note(held_lead);
        }

        assert_eq!(self.current_preset_index, clamped_idx);
        assert_eq!(self.target_chord_mask, held_target);
    }

    /// Trigger or legato-switch the monophonic Theremin lead note (`0..=127`, or `-1` for note off).
    pub fn set_lead_note(&mut self, note: i32) {
        let next = if (0..=127).contains(&note) { note } else { -1 };
        if next == self.active_lead_note {
            return;
        }
        if next >= 0 {
            self.wake_gate_if_needed();
        }
        if self.using_va_synth() {
            self.active_lead_note = next;
            self.va_synth.set_lead_note(next);
            return;
        }
        if (0..=127).contains(&self.active_lead_note) {
            self.synth.note_off(LEAD_MIDI_CHANNEL, self.active_lead_note);
        }
        self.active_lead_note = next;
        if next >= 0 {
            self.synth
                .note_on(LEAD_MIDI_CHANNEL, next, DEFAULT_LEAD_VELOCITY);
        }
    }

    /// Set continuous lead pitch bend in `-1.0..=1.0` (`±12` semitones via RPN 0,0 / VaLeadVoice).
    pub fn set_lead_pitch(&mut self, bend_unit: f32) {
        let clean = if bend_unit.is_finite() {
            bend_unit.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        self.lead_pitch_bend = clean;
        self.va_synth.set_lead_pitch_bend(clean);
        let bend_14 = ((clean * 8191.0) + 8192.0).round().clamp(0.0, 16383.0) as i32;
        let lsb = bend_14 & 0x7F;
        let msb = (bend_14 >> 7) & 0x7F;
        self.synth
            .process_midi_message(LEAD_MIDI_CHANNEL, 0xE0, lsb, msb);
    }

    /// Set 14-bit lead expression (`0.0..=1.0` -> CC 11 + CC 43 & VaLeadVoice).
    pub fn set_lead_expression(&mut self, expr_norm: f32) {
        let clean = sanitize_unit(expr_norm);
        self.lead_expression = clean;
        self.va_synth.set_lead_expression(clean);
        let expr_14 = (clean * 16383.0).round().clamp(0.0, 16383.0) as i32;
        let coarse = (expr_14 >> 7) & 0x7F;
        let fine = expr_14 & 0x7F;
        self.synth
            .process_midi_message(LEAD_MIDI_CHANNEL, 0xB0, 0x0B, coarse);
        self.synth
            .process_midi_message(LEAD_MIDI_CHANNEL, 0xB0, 0x2B, fine);
    }

    /// Set lead vibrato / modulation wheel (`0.0..=1.0` -> CC 1 + CC 33 & VaLeadVoice).
    pub fn set_lead_vibrato(&mut self, vib_norm: f32) {
        let clean = sanitize_unit(vib_norm);
        self.lead_vibrato = clean;
        self.va_synth.set_lead_vibrato(clean);
        let mod_14 = (clean * 16383.0).round().clamp(0.0, 16383.0) as i32;
        let coarse = (mod_14 >> 7) & 0x7F;
        let fine = mod_14 & 0x7F;
        self.synth
            .process_midi_message(LEAD_MIDI_CHANNEL, 0xB0, 0x01, coarse);
        self.synth
            .process_midi_message(LEAD_MIDI_CHANNEL, 0xB0, 0x21, fine);
    }

    #[inline]
    pub fn set_volume(&mut self, volume: f32) {
        self.target_volume = sanitize_unit(volume);
    }

    #[inline]
    pub fn set_filter(&mut self, cutoff_norm: f32) {
        self.low_pass.set_cutoff_norm(cutoff_norm);
        self.va_synth.set_filter_norm(cutoff_norm);
    }

    /// Smoothly mute (`false`) or unmute (`true`) built-in SoundFont audio when driving an external DAW.
    #[inline]
    pub fn set_local_audio(&mut self, enabled: bool) {
        self.local_audio_target = if enabled { 1.0 } else { 0.0 };
    }

    /// Re-strum currently held `target_chord_mask` notes (downstroke low->high or upstroke high->low)
    /// without prematurely choking upper/lower strings before the pick reaches them.
    pub fn strum_held_chord(&mut self, velocity: i32, up_stroke: bool) {
        if self.target_chord_mask == 0 {
            return;
        }
        let base_vel = velocity.clamp(28, 127);
        self.wake_gate_if_needed();

        let mut notes = [0i32; MAX_CHORD_NOTES];
        let mut count = 0usize;
        let mut mask = self.target_chord_mask;
        while mask != 0 && count < MAX_CHORD_NOTES {
            notes[count] = mask.trailing_zeros() as i32;
            mask &= mask - 1;
            count += 1;
        }
        if count == 0 {
            return;
        }

        self.strum_len = 0;
        let step_frames = if up_stroke {
            ((self.strum_step_frames * 3) / 4).max(1)
        } else {
            self.strum_step_frames
        };

        // On upstrokes over >=4-voice chords, brush upper voices down to index 1 so the low bass root keeps ringing!
        let mut ordered = [0i32; MAX_CHORD_NOTES];
        let mut ordered_len = 0usize;
        if up_stroke {
            let stop_idx = if count >= 4 { 1 } else { 0 };
            for i in (stop_idx..count).rev() {
                ordered[ordered_len] = notes[i];
                ordered_len += 1;
            }
        } else {
            ordered[..count].copy_from_slice(&notes[..count]);
            ordered_len = count;
        }

        let use_va = self.using_va_synth();
        for (order_idx, &note) in ordered[..ordered_len].iter().enumerate() {
            let tapered = (base_vel - (order_idx as i32) * 3).clamp(32, 127);
            if order_idx == 0 {
                let bit = 1u128 << (note as u32);
                if use_va {
                    self.va_synth.chord_note_retrigger(note, tapered);
                } else {
                    if (self.sounding_notes_mask & bit) != 0 {
                        self.synth.note_off(SYNTH_MIDI_CHANNEL, note);
                    }
                    self.synth.note_on(SYNTH_MIDI_CHANNEL, note, tapered);
                }
                self.sounding_notes_mask |= bit;
            } else if self.strum_len < MAX_CHORD_NOTES {
                self.strum_queue[self.strum_len] = PendingStrumNote {
                    note,
                    velocity: tapered,
                    frames_remaining: (order_idx as u32) * step_frames,
                };
                self.strum_len += 1;
            }
        }
    }

    /// Trigger a sample-counted arpeggio, Synth Pulse, or companion motif note (zero RT allocations).
    pub fn trigger_arp_note(
        &mut self,
        note: i32,
        velocity: i32,
        duration_ms: u16,
        companion: bool,
    ) {
        if !(0..=127).contains(&note) || velocity <= 0 {
            return;
        }
        self.wake_gate_if_needed();

        if self.using_va_synth() {
            self.va_synth
                .trigger_timed_note(note, velocity, duration_ms, companion);
            return;
        }

        let channel = if companion {
            COMPANION_MIDI_CHANNEL
        } else {
            SYNTH_MIDI_CHANNEL
        };
        let vel_clamped = velocity.clamp(1, 127);
        let dur_frames =
            (((duration_ms.clamp(20, 8000) as f32) * 0.001 * (self.sample_rate as f32)).round()
                as u32)
                .max(64);

        // Re-articulate existing gate for same (channel, note) or claim free/shortest-remaining slot
        let mut slot_idx: Option<usize> = None;
        let mut min_rem = u32::MAX;
        let mut steal_idx = 0usize;

        for (idx, gate) in self.arp_gates.iter().enumerate() {
            if gate.active && gate.channel == channel && gate.note == note {
                slot_idx = Some(idx);
                break;
            }
            if !gate.active && slot_idx.is_none() {
                slot_idx = Some(idx);
            }
            if gate.active && gate.frames_remaining < min_rem {
                min_rem = gate.frames_remaining;
                steal_idx = idx;
            }
        }

        let target_idx = slot_idx.unwrap_or(steal_idx);
        if self.arp_gates[target_idx].active {
            let prev = self.arp_gates[target_idx];
            self.synth.note_off(prev.channel, prev.note);
        }

        self.synth.note_on(channel, note, vel_clamped);
        self.arp_gates[target_idx] = ArpVoiceGate {
            active: true,
            channel,
            note,
            frames_remaining: dur_frames,
        };
    }

    #[inline]
    fn wake_gate_if_needed(&mut self) {
        match self.gate {
            GateState::Muted => {
                self.gate = GateState::FadingIn {
                    current: 0.0,
                    step: self.resume_step,
                };
            }
            GateState::Panicking { current, .. } => {
                self.gate = GateState::FadingIn {
                    current,
                    step: self.resume_step,
                };
            }
            GateState::Active
            | GateState::FadingIn { .. }
            | GateState::SwappingOut { .. } => {}
        }
    }

    #[inline]
    fn release_all_arp_gates(&mut self) {
        for gate in &mut self.arp_gates {
            if gate.active {
                self.synth.note_off(gate.channel, gate.note);
                gate.active = false;
                gate.frames_remaining = 0;
            }
        }
    }

    pub fn panic(&mut self) {
        self.sounding_notes_mask = 0;
        self.target_chord_mask = 0;
        self.strum_len = 0;
        self.release_all_arp_gates();
        self.active_lead_note = -1;
        self.lead_pitch_bend = 0.0;
        self.lead_vibrato = 0.0;
        self.synth.note_off_all(false);
        self.va_synth.release_all_chord_and_arp_voices();
        self.va_synth.set_lead_note(-1);

        let start_level = match self.gate {
            GateState::Active => 1.0,
            GateState::FadingIn { current, .. }
            | GateState::SwappingOut { current, .. }
            | GateState::Panicking { current, .. } => current,
            GateState::Muted => 0.0,
        };

        if start_level <= 0.0 {
            self.complete_panic_reset();
        } else {
            self.gate = GateState::Panicking {
                current: start_level,
                step: self.panic_step,
            };
        }

        assert_eq!(self.target_chord_mask, 0);
    }

    fn complete_panic_reset(&mut self) {
        self.synth.reset();
        self.va_synth.panic_reset();
        self.high_pass.reset_state();
        self.low_pass.reset_state();
        self.limiter.reset_state();
        let (bank, prog) = self.patch_map[self.current_preset_index];
        let (cb, cp) = self.companion_patch;
        apply_channel_bank_program(&mut self.synth, SYNTH_MIDI_CHANNEL, bank, prog);
        apply_channel_bank_program(&mut self.synth, COMPANION_MIDI_CHANNEL, cb, cp);
        apply_channel_bank_program(&mut self.synth, LEAD_MIDI_CHANNEL, bank, prog);
        configure_lead_channel_controllers(&mut self.synth);
        self.gate = GateState::Muted;
    }

    /// Wait-free RT SoundFont swap hook: initiates a 5 ms fade-out, swaps `Box<Synthesizer>`,
    /// pushes the retired `Box<Synthesizer>` back out for off-thread drop, and fades in over 5 ms.
    pub fn poll_soundfont_swap(
        &mut self,
        swap_rx: &mut rtrb::Consumer<PreparedSoundFont>,
        retire_tx: &mut rtrb::Producer<Box<Synthesizer>>,
    ) {
        if let Some(retired) = self.retired_synth.take() {
            let _ = retire_tx.push(retired);
        }

        if self.pending_swap.is_some() {
            return;
        }
        let Ok(prepared) = swap_rx.pop() else {
            return;
        };

        let start_level = match self.gate {
            GateState::Active => 1.0,
            GateState::FadingIn { current, .. }
            | GateState::SwappingOut { current, .. }
            | GateState::Panicking { current, .. } => current,
            GateState::Muted => 0.0,
        };

        self.pending_swap = Some(prepared);
        if start_level <= 0.0 {
            self.complete_pending_swap();
            if let Some(retired) = self.retired_synth.take() {
                let _ = retire_tx.push(retired);
            }
        } else {
            self.gate = GateState::SwappingOut {
                current: start_level,
                step: self.panic_step,
            };
        }
    }

    fn complete_pending_swap(&mut self) {
        let Some(mut prep) = self.pending_swap.take() else {
            return;
        };
        std::mem::swap(&mut self.synth, &mut prep.synth);
        self.retired_synth = Some(prep.synth);
        self.patch_map = prep.patch_map;
        self.companion_patch = prep.companion_patch;
        self.using_custom_sf2 = prep.is_custom;
        self.arp_gates = [ArpVoiceGate::default(); MAX_ARP_GATES];

        self.va_synth.release_all_chord_and_arp_voices();
        self.va_synth.set_lead_note(-1);
        let use_va = self.using_va_synth();
        self.va_bus_gain = if use_va { 1.0 } else { 0.0 };
        self.va_bus_target = self.va_bus_gain;
        self.sf2_bus_gain = if use_va { 0.0 } else { 1.0 };
        self.sf2_bus_target = self.sf2_bus_gain;

        self.high_pass.reset_state();
        self.low_pass.reset_state();
        self.limiter.reset_state();

        let (bank, prog) = self.patch_map[self.current_preset_index];
        let (cb, cp) = self.companion_patch;
        apply_channel_bank_program(&mut self.synth, SYNTH_MIDI_CHANNEL, bank, prog);
        apply_channel_bank_program(&mut self.synth, COMPANION_MIDI_CHANNEL, cb, cp);
        apply_channel_bank_program(&mut self.synth, LEAD_MIDI_CHANNEL, bank, prog);
        configure_lead_channel_controllers(&mut self.synth);
        self.set_lead_pitch(self.lead_pitch_bend);
        self.set_lead_expression(self.lead_expression);
        self.set_lead_vibrato(self.lead_vibrato);

        let held_chord = self.target_chord_mask;
        let held_lead = self.active_lead_note;
        self.sounding_notes_mask = 0;
        self.target_chord_mask = 0;
        self.strum_len = 0;
        self.active_lead_note = -1;

        self.gate = GateState::FadingIn {
            current: 0.0,
            step: self.panic_step,
        };

        if held_chord != 0 {
            let mut notes = [0i32; MAX_CHORD_NOTES];
            let mut count = 0usize;
            let mut m = held_chord;
            while m != 0 && count < MAX_CHORD_NOTES {
                notes[count] = m.trailing_zeros() as i32;
                m &= m - 1;
                count += 1;
            }
            self.set_chord(&notes[..count], self.last_velocity);
        }
        if (0..=127).contains(&held_lead) {
            self.set_lead_note(held_lead);
        }
    }

    #[inline]
    fn advance_strum(&mut self, frames_elapsed: u32) {
        if self.strum_len == 0 {
            return;
        }
        let use_va = self.using_va_synth();
        let mut write_idx = 0usize;
        for read_idx in 0..self.strum_len {
            let mut item = self.strum_queue[read_idx];
            if item.frames_remaining <= frames_elapsed {
                let bit = 1u128 << (item.note as u32);
                if use_va {
                    self.va_synth
                        .chord_note_retrigger(item.note, item.velocity);
                } else {
                    if (self.sounding_notes_mask & bit) != 0 {
                        self.synth.note_off(SYNTH_MIDI_CHANNEL, item.note);
                    }
                    self.synth
                        .note_on(SYNTH_MIDI_CHANNEL, item.note, item.velocity);
                }
                self.sounding_notes_mask |= bit;
            } else {
                item.frames_remaining -= frames_elapsed;
                self.strum_queue[write_idx] = item;
                write_idx += 1;
            }
        }
        self.strum_len = write_idx;
    }

    #[inline]
    fn advance_arp_gates(&mut self, frames_elapsed: u32) {
        for gate in &mut self.arp_gates {
            if !gate.active {
                continue;
            }
            if gate.frames_remaining <= frames_elapsed {
                self.synth.note_off(gate.channel, gate.note);
                gate.active = false;
                gate.frames_remaining = 0;
            } else {
                gate.frames_remaining -= frames_elapsed;
            }
        }
    }

    #[inline]
    fn advance_gate(&mut self) -> f32 {
        match self.gate {
            GateState::Active => 1.0,
            GateState::Muted => 0.0,
            GateState::FadingIn { current, step } => {
                let next = current + step;
                if next >= 1.0 {
                    self.gate = GateState::Active;
                    1.0
                } else {
                    self.gate = GateState::FadingIn {
                        current: next,
                        step,
                    };
                    next
                }
            }
            GateState::SwappingOut { current, step } => {
                let next = current - step;
                if next <= 0.0 {
                    self.complete_pending_swap();
                    0.0
                } else {
                    self.gate = GateState::SwappingOut {
                        current: next,
                        step,
                    };
                    next
                }
            }
            GateState::Panicking { current, step } => {
                let next = current - step;
                if next <= 0.0 {
                    self.complete_panic_reset();
                    0.0
                } else {
                    self.gate = GateState::Panicking {
                        current: next,
                        step,
                    };
                    next
                }
            }
        }
    }

    #[cfg(test)]
    pub fn render_stereo(&mut self, left: &mut [f32], right: &mut [f32]) {
        assert_eq!(
            left.len(),
            right.len(),
            "left and right output slices must have identical frame counts"
        );

        let total_frames = left.len();
        let mut offset = 0usize;

        while offset < total_frames {
            let chunk_len = (total_frames - offset).min(RENDER_CHUNK_FRAMES);
            self.render_chunk(chunk_len);
            left[offset..offset + chunk_len].copy_from_slice(&self.scratch_left[..chunk_len]);
            right[offset..offset + chunk_len].copy_from_slice(&self.scratch_right[..chunk_len]);
            offset += chunk_len;
        }
    }

    pub fn render_frames_with<F>(&mut self, frames: usize, mut write_frame: F)
    where
        F: FnMut(usize, f32, f32),
    {
        let mut offset = 0usize;
        while offset < frames {
            let chunk_len = (frames - offset).min(RENDER_CHUNK_FRAMES);
            self.render_chunk(chunk_len);
            for i in 0..chunk_len {
                write_frame(offset + i, self.scratch_left[i], self.scratch_right[i]);
            }
            offset += chunk_len;
        }
    }

    fn render_chunk(&mut self, chunk_len: usize) {
        assert!(chunk_len <= RENDER_CHUNK_FRAMES);

        if self.gate == GateState::Muted {
            for i in 0..chunk_len {
                self.current_volume +=
                    self.volume_smooth_alpha * (self.target_volume - self.current_volume);
                self.local_audio_current += self.volume_smooth_alpha
                    * (self.local_audio_target - self.local_audio_current);
                let _ = self.high_pass.process_frame(0.0, 0.0);
                let _ = self.low_pass.process_frame(0.0, 0.0);
                self.scratch_left[i] = 0.0;
                self.scratch_right[i] = 0.0;
            }
            return;
        }

        self.advance_strum(chunk_len as u32);
        self.advance_arp_gates(chunk_len as u32);

        let render_sf2 = self.sf2_bus_gain > 0.0 || self.sf2_bus_target > 0.0;
        let render_va = self.va_bus_gain > 0.0 || self.va_bus_target > 0.0;

        if render_sf2 {
            self.synth.render(
                &mut self.scratch_left[..chunk_len],
                &mut self.scratch_right[..chunk_len],
            );
        } else {
            self.scratch_left[..chunk_len].fill(0.0);
            self.scratch_right[..chunk_len].fill(0.0);
        }

        if render_va {
            self.va_synth.render(
                &mut self.va_scratch_left[..chunk_len],
                &mut self.va_scratch_right[..chunk_len],
            );
        } else {
            self.va_scratch_left[..chunk_len].fill(0.0);
            self.va_scratch_right[..chunk_len].fill(0.0);
        }

        let preset_trim = PRESETS[self.current_preset_index].gain_trim;
        let sf2_scale = MASTER_HEADROOM_GAIN * preset_trim;
        let xf_step = self.bus_crossfade_step;

        for i in 0..chunk_len {
            self.current_volume +=
                self.volume_smooth_alpha * (self.target_volume - self.current_volume);
            self.local_audio_current +=
                self.volume_smooth_alpha * (self.local_audio_target - self.local_audio_current);

            // Smooth 5 ms linear bus crossfade between native VaSynth and rustysynth
            self.va_bus_gain = step_towards(self.va_bus_gain, self.va_bus_target, xf_step);
            self.sf2_bus_gain = step_towards(self.sf2_bus_gain, self.sf2_bus_target, xf_step);

            let was_swapping = matches!(self.gate, GateState::SwappingOut { .. });
            let gate_gain = self.advance_gate();
            if was_swapping && !matches!(self.gate, GateState::SwappingOut { .. }) {
                for z in i..chunk_len {
                    self.scratch_left[z] = 0.0;
                    self.scratch_right[z] = 0.0;
                    self.va_scratch_left[z] = 0.0;
                    self.va_scratch_right[z] = 0.0;
                }
            }

            // 1. Acoustic / SF2 path: non-resonant Butterworth Q=0.707 low-pass
            let (sf2_l, sf2_r) = self
                .low_pass
                .process_frame(self.scratch_left[i], self.scratch_right[i]);

            // 2. Sum SF2 + native VaSynth (which already ran 4x warmth + Cytomic ZDF resonant SVF + Freeverb)
            let bus_l = sf2_l * (sf2_scale * self.sf2_bus_gain)
                + self.va_scratch_left[i] * self.va_bus_gain;
            let bus_r = sf2_r * (sf2_scale * self.sf2_bus_gain)
                + self.va_scratch_right[i] * self.va_bus_gain;

            // 3. Shared 85 Hz Butterworth high-pass (cleans laptop speaker rumble & any micro DC)
            let (hp_l, hp_r) = self.high_pass.process_frame(bus_l, bus_r);

            // 4. Master volume + local-audio + panic gate + transparent 0.88 stereo peak limiter
            let master_gain = self.current_volume * self.local_audio_current * gate_gain;
            let (out_l, out_r) = self
                .limiter
                .process_frame(hp_l * master_gain, hp_r * master_gain);

            self.scratch_left[i] = out_l;
            self.scratch_right[i] = out_r;
        }
    }
}

#[inline]
fn step_towards(current: f32, target: f32, max_step: f32) -> f32 {
    if current < target {
        (current + max_step).min(target)
    } else if current > target {
        (current - max_step).max(target)
    } else {
        target
    }
}

#[inline]
fn apply_channel_bank_program(synth: &mut Synthesizer, channel: i32, bank: i32, program: i32) {
    // Bank Select MSB (CC 0) + LSB (CC 32) + Warm GM Reverb (CC 91) + Chorus (CC 93) + Program Change
    synth.process_midi_message(channel, 0xB0, 0x00, bank);
    synth.process_midi_message(channel, 0xB0, 0x20, 0);
    synth.process_midi_message(channel, 0xB0, 0x5B, GM_REVERB_SEND);
    synth.process_midi_message(channel, 0xB0, 0x5D, GM_CHORUS_SEND);
    synth.process_midi_message(channel, 0xC0, program, 0);
}

#[inline]
fn configure_lead_channel_controllers(synth: &mut Synthesizer) {
    // GM RPN 0,0 = Pitch Bend Sensitivity (±12 semitones, 0 cents)
    synth.process_midi_message(LEAD_MIDI_CHANNEL, 0xB0, 101, 0);
    synth.process_midi_message(LEAD_MIDI_CHANNEL, 0xB0, 100, 0);
    synth.process_midi_message(LEAD_MIDI_CHANNEL, 0xB0, 6, LEAD_PITCH_BEND_SEMITONES);
    synth.process_midi_message(LEAD_MIDI_CHANNEL, 0xB0, 38, 0);
    // Null RPN (127, 127) so stray Data Entry messages cannot alter sensitivity
    synth.process_midi_message(LEAD_MIDI_CHANNEL, 0xB0, 101, 127);
    synth.process_midi_message(LEAD_MIDI_CHANNEL, 0xB0, 100, 127);
    // Center pitch bend (8192 = LSB 0, MSB 64) + full expression + zero vibrato
    synth.process_midi_message(LEAD_MIDI_CHANNEL, 0xE0, 0, 64);
    synth.process_midi_message(LEAD_MIDI_CHANNEL, 0xB0, 0x0B, 127);
    synth.process_midi_message(LEAD_MIDI_CHANNEL, 0xB0, 0x2B, 127);
    synth.process_midi_message(LEAD_MIDI_CHANNEL, 0xB0, 0x01, 0);
    synth.process_midi_message(LEAD_MIDI_CHANNEL, 0xB0, 0x21, 0);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filter::LIMITER_CEILING;

    fn load_test_sf2() -> Arc<SoundFont> {
        let path =
            resolve_soundfont_path(None).expect("GeneralUser-GS.sf2 should exist in assets/");
        load_soundfont(&path).expect("GeneralUser-GS.sf2 should parse cleanly")
    }

    #[test]
    fn soundfont_contains_all_seven_configured_gm_presets() {
        let sf = load_test_sf2();
        let sf_presets = sf.get_presets();
        assert_eq!(PRESETS.len(), 7);

        for spec in PRESETS {
            let found = sf_presets.iter().find(|p| {
                p.get_bank_number() == spec.bank && p.get_patch_number() == spec.program
            });
            assert!(
                found.is_some(),
                "Preset {} (bank {}, program {}) missing from GeneralUser-GS.sf2",
                spec.name,
                spec.bank,
                spec.program
            );
        }
    }

    #[test]
    fn chord_diffing_plucked_strum_and_panic_work_cleanly() {
        let sf = load_test_sf2();
        let mut engine = ChordEngine::new(&sf, 48_000).expect("engine init");

        // Test plucked strum on Electric Piano (index 1)
        engine.set_preset(1);
        engine.set_chord(&[48, 60, 64, 67], DEFAULT_CHORD_VELOCITY);
        // Immediately on frame 0: only lowest bass note (48) has fired; 3 upper notes are queued!
        assert_eq!(engine.sounding_notes_mask, 1u128 << 48);
        assert_eq!(engine.strum_len, 3);

        // Render 85 ms (4,080 frames at 48 kHz) -> all 4 strummed notes (0, 24, 48, 72 ms) must have fired!
        let mut left = vec![0.0f32; 4_080];
        let mut right = vec![0.0f32; 4_080];
        engine.render_stereo(&mut left, &mut right);
        assert_eq!(engine.strum_len, 0);
        assert_eq!(
            engine.sounding_notes_mask,
            (1u128 << 48) | (1u128 << 60) | (1u128 << 64) | (1u128 << 67)
        );

        // Panic must fade to exact silence within 5 ms without click discontinuity
        let prev_sample = left[left.len() - 1];
        engine.panic();
        assert_eq!(engine.active_notes_mask(), 0);

        let mut panic_l = vec![0.0f32; 512];
        let mut panic_r = vec![0.0f32; 512];
        engine.render_stereo(&mut panic_l, &mut panic_r);

        let first_step_jump = (panic_l[0] - prev_sample).abs();
        assert!(
            first_step_jump < 0.25,
            "panic caused abrupt click discontinuity: jump={first_step_jump}"
        );
        let tail_peak = panic_l[350..]
            .iter()
            .chain(panic_r[350..].iter())
            .fold(0.0f32, |acc, &s| acc.max(s.abs()));
        assert_eq!(tail_peak, 0.0);
    }

    #[test]
    fn all_seven_presets_stay_clean_headroom_without_clipping() {
        let sf = load_test_sf2();
        let mut engine = ChordEngine::new(&sf, 48_000).expect("engine init");
        engine.set_volume(0.75); // Default comfortable master volume
        engine.set_filter(0.75);

        let mut left = vec![0.0f32; 24_000]; // 500 ms window
        let mut right = vec![0.0f32; 24_000];

        for (idx, preset) in PRESETS.iter().enumerate() {
            engine.set_preset(idx);
            engine.set_chord(&[48, 60, 64, 67, 71], DEFAULT_CHORD_VELOCITY);
            engine.render_stereo(&mut left, &mut right);

            let full_peak = left
                .iter()
                .chain(right.iter())
                .fold(0.0f32, |acc, &s| acc.max(s.abs()));
            let steady_peak = left[12_000..]
                .iter()
                .chain(right[12_000..].iter())
                .fold(0.0f32, |acc, &s| acc.max(s.abs()));

            assert!(
                (0.55..=LIMITER_CEILING + 1.0e-5).contains(&full_peak),
                "preset [{}] {} out of clean sweet-spot bounds: full_peak={full_peak}",
                idx,
                preset.name
            );
            assert!(
                steady_peak <= 0.78,
                "preset [{}] {} steady-state too hot (> 0.78): steady_peak={steady_peak}",
                idx,
                preset.name
            );
            engine.panic();
            let mut flush_l = vec![0.0f32; 512];
            let mut flush_r = vec![0.0f32; 512];
            engine.render_stereo(&mut flush_l, &mut flush_r);
        }

        // Verify WASAPI stream-rebuild snapshot across sample rate change (48 kHz -> 44.1 kHz)
        engine.set_preset(2); // Clean Guitar
        engine.set_volume(0.75);
        engine.set_filter(0.70);
        engine.set_chord(&[44, 56, 59, 64], DEFAULT_CHORD_VELOCITY);
        let snap = engine.snapshot();

        let mut rebuilt = ChordEngine::new(&sf, 44_100).expect("rebuilt engine");
        rebuilt.restore_snapshot(snap);
        assert_eq!(rebuilt.current_preset().index, 2);
        assert_eq!(rebuilt.active_notes_mask(), snap.active_notes_mask);
    }

    #[test]
    fn theremin_lead_note_pitch_bend_and_expression_render_cleanly() {
        let sf = load_test_sf2();
        let mut engine = ChordEngine::new(&sf, 48_000).expect("engine init");
        engine.set_preset(0); // Warm Synth
        engine.set_lead_expression(0.85);
        engine.set_lead_pitch(0.0);
        engine.set_lead_vibrato(0.25);
        engine.set_lead_note(69); // A4

        let mut left = vec![0.0f32; 4_800];
        let mut right = vec![0.0f32; 4_800];
        engine.render_stereo(&mut left, &mut right);

        // Glide smoothly up +1 octave (+1.0 bend = A5) without clicks or clipping
        engine.set_lead_pitch(1.0);
        engine.render_stereo(&mut left, &mut right);
        let peak = left
            .iter()
            .chain(right.iter())
            .fold(0.0f32, |acc, &s| acc.max(s.abs()));
        assert!(peak > 0.05 && peak <= LIMITER_CEILING + 1.0e-5);

        // Release lead note (-1)
        engine.set_lead_note(-1);
        assert_eq!(engine.snapshot().active_lead_note, -1);
    }

    #[test]
    fn wait_free_soundfont_hot_swap_crossfades_and_retires_old_synth() {
        let sf = load_test_sf2();
        let mut engine = ChordEngine::new(&sf, 48_000).expect("engine init");
        engine.set_preset(0);
        engine.set_chord(&[48, 60, 64, 67], DEFAULT_CHORD_VELOCITY);

        let mut left = vec![0.0f32; 2_400];
        let mut right = vec![0.0f32; 2_400];
        engine.render_stereo(&mut left, &mut right);

        let (mut swap_tx, mut swap_rx) = rtrb::RingBuffer::<PreparedSoundFont>::new(4);
        let (mut retire_tx, mut retire_rx) = rtrb::RingBuffer::<Box<Synthesizer>>::new(4);

        let prepared = build_prepared_soundfont(&sf, 48_000, true).expect("prepared sf2");
        swap_tx.push(prepared).expect("push prepared");

        // Trigger swap -> 5 ms fade-out (240 samples @ 48 kHz) -> swap -> 5 ms fade-in
        engine.poll_soundfont_swap(&mut swap_rx, &mut retire_tx);
        engine.render_stereo(&mut left, &mut right);
        engine.poll_soundfont_swap(&mut swap_rx, &mut retire_tx);
        assert!(!engine.using_va_synth(), "custom .sf2 should route through rustysynth");

        // Old Box<Synthesizer> must have been handed back across retire_rx (zero RT drop!)
        let retired = retire_rx.pop().expect("old synth retired off-thread");
        drop(retired);

        // Engine continues sounding held chord cleanly after hot-swap!
        let mut post_l = vec![0.0f32; 12_000];
        let mut post_r = vec![0.0f32; 12_000];
        engine.render_stereo(&mut post_l, &mut post_r);
        let peak = post_l
            .iter()
            .chain(post_r.iter())
            .fold(0.0f32, |acc, &s| acc.max(s.abs()));
        assert!(peak > 0.15 && peak <= LIMITER_CEILING + 1.0e-5);
    }

    #[test]
    fn groove_strum_and_arp_note_gates_render_and_release_cleanly() {
        let sf = load_test_sf2();
        let mut engine = ChordEngine::new(&sf, 48_000).expect("engine init");
        engine.set_preset(2); // Clean Guitar
        engine.set_chord(&[48, 60, 64, 67], DEFAULT_CHORD_VELOCITY);

        let mut left = vec![0.0f32; 4_800];
        let mut right = vec![0.0f32; 4_800];
        engine.render_stereo(&mut left, &mut right);

        // Downstroke & Upstroke re-strumming over held chord
        engine.strum_held_chord(84, false);
        engine.render_stereo(&mut left, &mut right);
        engine.strum_held_chord(68, true);
        engine.render_stereo(&mut left, &mut right);

        // Sample-counted arpeggio note + companion Channel 2 Canon motif note (50 ms = 2,400 frames)
        engine.trigger_arp_note(72, 74, 50, false);
        engine.trigger_arp_note(76, 56, 50, true);
        assert!(engine.arp_gates.iter().any(|g| g.active));
        engine.render_stereo(&mut left, &mut right);
        assert!(engine.arp_gates.iter().all(|g| !g.active));
    }

    #[test]
    fn va_synth_patches_filter_sweep_and_simultaneous_theremin() {
        let sf = load_test_sf2();
        let mut engine = ChordEngine::new(&sf, 48_000).expect("engine init");
        engine.set_volume(0.75);

        let mut left = vec![0.0f32; 9_600]; // 200 ms
        let mut right = vec![0.0f32; 9_600];

        for preset_idx in [0usize, 4, 5] {
            engine.set_preset(preset_idx);
            assert!(engine.using_va_synth());
            engine.set_chord(&[48, 60, 64, 67], DEFAULT_CHORD_VELOCITY);

            // Measure high-frequency spectral brightness (first-difference RMS) across 0.0 -> 0.5 -> 1.0
            let mut hf_energy = [0.0f32; 3];
            for (slot, flt) in [0.0f32, 0.5, 1.0].into_iter().enumerate() {
                engine.set_filter(flt);
                // Settle 35 ms filter smoothing before measuring
                engine.render_stereo(&mut left, &mut right);
                engine.render_stereo(&mut left, &mut right);

                let mut diff_sq = 0.0f32;
                let mut peak = 0.0f32;
                for i in 1..left.len() {
                    let l = left[i];
                    let r = right[i];
                    assert!(l.is_finite() && r.is_finite(), "NaN/Inf on VA preset {preset_idx} flt={flt}");
                    peak = peak.max(l.abs()).max(r.abs());
                    let dl = l - left[i - 1];
                    diff_sq += dl * dl;
                }
                assert!(
                    peak > 0.12 && peak <= LIMITER_CEILING + 1.0e-5,
                    "VA preset {preset_idx} flt={flt} bad peak={peak}"
                );
                hf_energy[slot] = (diff_sq / (left.len() as f32)).sqrt();
            }
            assert!(
                hf_energy[2] > hf_energy[0] * 1.8,
                "VA preset {preset_idx} resonant filter sweep too subtle: dark={}, mid={}, bright={}",
                hf_energy[0],
                hf_energy[1],
                hf_energy[2]
            );

            // Simultaneous chord + Theremin lead solo without stealing chord voices or clipping
            engine.set_filter(0.65);
            engine.set_lead_expression(0.90);
            engine.set_lead_vibrato(0.35);
            engine.set_lead_note(79); // G5
            engine.set_lead_pitch(0.25);
            engine.render_stereo(&mut left, &mut right);
            let solo_peak = left
                .iter()
                .chain(right.iter())
                .fold(0.0f32, |acc, &s| acc.max(s.abs()));
            assert!(solo_peak > 0.25 && solo_peak <= LIMITER_CEILING + 1.0e-5);
            assert_eq!(
                engine.active_notes_mask(),
                (1u128 << 48) | (1u128 << 60) | (1u128 << 64) | (1u128 << 67)
            );

            engine.set_lead_note(-1);
            engine.set_chord(&[], 0);
            engine.panic();
            let mut flush_l = vec![0.0f32; 512];
            let mut flush_r = vec![0.0f32; 512];
            engine.render_stereo(&mut flush_l, &mut flush_r);
        }
    }

    #[test]
    fn ten_second_infinite_sustain_regression_across_all_sustained_presets() {
        let sf = load_test_sf2();
        let mut engine = ChordEngine::new(&sf, 48_000).expect("engine init");
        engine.set_volume(0.75);
        engine.set_filter(0.65);

        // Render 10 full seconds in 1-second chunks for Warm Synth (0), Strings (3),
        // Bright Synth (4), Retro Synth (5), and Horns (6) with ZERO new commands!
        let mut left = vec![0.0f32; 48_000];
        let mut right = vec![0.0f32; 48_000];

        for preset_idx in [0usize, 3, 4, 5, 6] {
            engine.set_preset(preset_idx);
            engine.set_chord(&[48, 60, 64, 67], DEFAULT_CHORD_VELOCITY);

            let mut sec1_rms = 0.0f32;
            let mut sec10_rms = 0.0f32;
            for sec in 0..10 {
                engine.render_stereo(&mut left, &mut right);
                let sq_sum: f32 = left
                    .iter()
                    .zip(right.iter())
                    .map(|(&l, &r)| {
                        assert!(l.is_finite() && r.is_finite());
                        0.5 * (l * l + r * r)
                    })
                    .sum();
                let rms = (sq_sum / (left.len() as f32)).sqrt();
                if sec == 1 {
                    sec1_rms = rms;
                }
                if sec == 9 {
                    sec10_rms = rms;
                }
            }

            assert!(
                sec1_rms > 0.08,
                "Preset [{}] '{}' too quiet at sec 1..2: rms={sec1_rms}",
                preset_idx,
                PRESETS[preset_idx].name
            );
            assert!(
                sec10_rms > 0.08 && sec10_rms >= sec1_rms * 0.55,
                "Preset [{}] '{}' decayed during 10-second hold! sec1_rms={sec1_rms:.4}, sec10_rms={sec10_rms:.4}",
                preset_idx,
                PRESETS[preset_idx].name
            );

            engine.panic();
            let mut fl = vec![0.0f32; 512];
            let mut fr = vec![0.0f32; 512];
            engine.render_stereo(&mut fl, &mut fr);
        }
    }

    #[test]
    fn va_to_sf2_preset_switch_crossfades_cleanly_without_clicks() {
        let sf = load_test_sf2();
        let mut engine = ChordEngine::new(&sf, 48_000).expect("engine init");
        engine.set_volume(0.75);
        engine.set_filter(0.65);
        engine.set_preset(0); // Warm Synth (VaSynth)
        engine.set_chord(&[48, 60, 64, 67], DEFAULT_CHORD_VELOCITY);

        let mut left = vec![0.0f32; 4_800];
        let mut right = vec![0.0f32; 4_800];
        engine.render_stereo(&mut left, &mut right);

        for next_idx in [1usize, 4, 2, 5, 3, 0] {
            let prev_last = left[left.len() - 1];
            engine.set_preset(next_idx);
            engine.render_stereo(&mut left, &mut right);
            let step_jump = (left[0] - prev_last).abs();
            assert!(
                step_jump < 0.25,
                "Abrupt click switching to preset {next_idx}: jump={step_jump}"
            );
            let peak = left
                .iter()
                .chain(right.iter())
                .fold(0.0f32, |acc, &s| acc.max(s.abs()));
            assert!(peak > 0.08 && peak <= LIMITER_CEILING + 1.0e-5);
        }
    }
}
