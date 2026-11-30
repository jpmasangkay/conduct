use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use rustysynth::{SoundFont, Synthesizer, SynthesizerSettings};

use crate::filter::{
    sanitize_unit, StereoBiquadHighPass, StereoBiquadLowPass, StereoPeakLimiter,
    HIGH_PASS_CUTOFF_HZ,
};

/// Fixed internal render slice size (zero heap allocations in the real-time callback).
pub const RENDER_CHUNK_FRAMES: usize = 64;
/// Upper bound on notes accepted in a single chord command.
pub const MAX_CHORD_NOTES: usize = 16;
/// Gentle musical MIDI velocity avoiding harsh SoundFont velocity-layer bark/distortion.
pub const DEFAULT_CHORD_VELOCITY: i32 = 82;
/// Minimum valid SoundFont size (20 MiB) matching Phase 0 safety invariant.
const MIN_SF2_BYTES: u64 = 20 * 1024 * 1024;
/// Maximum valid SoundFont size (128 MiB) matching Phase 0 safety invariant.
const MAX_SF2_BYTES: u64 = 128 * 1024 * 1024;
/// MIDI channel used for polyphonic chord playback (Channel 1 = index 0).
const SYNTH_MIDI_CHANNEL: i32 = 0;
/// Subtle GM Reverb Send (CC 91) and Chorus Send (CC 93) for lush, warm stereo width.
const GM_REVERB_SEND: i32 = 45;
const GM_CHORUS_SEND: i32 = 25;
/// Per-sample volume smoothing time constant (15 ms prevents zipper noise).
const VOLUME_SMOOTH_TAU_SECS: f32 = 0.015;
/// Anti-click mute ramp duration on `panic()` (5 ms is perceptually instant yet click-free).
const PANIC_FADE_SECS: f32 = 0.005;
/// Anti-click fade-in duration when resuming from panic mute (2 ms).
const RESUME_FADE_SECS: f32 = 0.002;
/// Low-to-high plucked chord strum stagger per note (18 ms within 16..20 ms spec).
const STRUM_STEP_SECS: f32 = 0.018;
/// Clean master headroom gain calibrated so 4–5 note chords peak around `0.60..0.70` at default volume.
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
        gain_trim: 2.35,
        plucked: true,
    },
    PresetSpec {
        index: 2,
        name: "Clean Guitar",
        bank: 0,
        program: 26, // GM Electric Guitar (Jazz — warm, clean) — plucked/strummed
        gain_trim: 0.94,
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
    pub target_volume: f32,
    pub target_filter: f32,
    pub active_notes_mask: u128,
    pub last_velocity: i32,
}

#[derive(Clone, Copy, Debug, Default)]
struct PendingStrumNote {
    note: i32,
    velocity: i32,
    frames_remaining: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum GateState {
    Active,
    FadingIn { current: f32, step: f32 },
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
    let mut file = File::open(path)
        .map_err(|e| format!("Failed to open SoundFont {}: {e}", path.display()))?;

    let metadata = file
        .metadata()
        .map_err(|e| format!("Failed to stat SoundFont {}: {e}", path.display()))?;

    let size = metadata.len();
    if !(MIN_SF2_BYTES..=MAX_SF2_BYTES).contains(&size) {
        return Err(format!(
            "SoundFont {} failed size check ({} bytes; expected {}..={} bytes)",
            path.display(),
            size,
            MIN_SF2_BYTES,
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

/// Real-time polyphonic SoundFont engine with:
/// - `u128` shared-tone voice leading for sustained presets
/// - 18 ms sample-counted low-to-high strum stagger for plucked presets (`Electric Piano`, `Clean Guitar`)
/// - 85 Hz Butterworth high-pass + 250..4500 Hz Butterworth low-pass + stereo-linked peak limiter
pub struct ChordEngine {
    synth: Synthesizer,
    high_pass: StereoBiquadHighPass,
    low_pass: StereoBiquadLowPass,
    limiter: StereoPeakLimiter,
    sample_rate: u32,
    sounding_notes_mask: u128,
    target_chord_mask: u128,
    strum_queue: [PendingStrumNote; MAX_CHORD_NOTES],
    strum_len: usize,
    strum_step_frames: u32,
    last_velocity: i32,
    current_preset_index: usize,
    current_volume: f32,
    target_volume: f32,
    volume_smooth_alpha: f32,
    panic_step: f32,
    resume_step: f32,
    gate: GateState,
    scratch_left: [f32; RENDER_CHUNK_FRAMES],
    scratch_right: [f32; RENDER_CHUNK_FRAMES],
}

impl ChordEngine {
    pub fn new(soundfont: &Arc<SoundFont>, sample_rate: u32) -> Result<Self, String> {
        if !(8_000..=384_000).contains(&sample_rate) {
            return Err(format!("Unsupported output sample rate: {sample_rate} Hz"));
        }

        let mut settings = SynthesizerSettings::new(sample_rate as i32);
        settings.maximum_polyphony = 64;
        settings.enable_reverb_and_chorus = true;

        let mut synth = Synthesizer::new(soundfont, &settings)
            .map_err(|e| format!("Failed to initialize rustysynth at {sample_rate} Hz: {e}"))?;

        let sr_f32 = sample_rate as f32;
        let volume_smooth_alpha = 1.0 - (-1.0 / (VOLUME_SMOOTH_TAU_SECS * sr_f32)).exp();
        let panic_frames = (PANIC_FADE_SECS * sr_f32).max(16.0);
        let resume_frames = (RESUME_FADE_SECS * sr_f32).max(8.0);
        let strum_step_frames = ((STRUM_STEP_SECS * sr_f32).round() as u32).max(1);

        let initial_volume = 0.75f32;
        let initial_filter = 0.68f32;

        apply_channel_preset(&mut synth, PRESETS[0]);

        let mut engine = Self {
            synth,
            high_pass: StereoBiquadHighPass::new(sample_rate, HIGH_PASS_CUTOFF_HZ),
            low_pass: StereoBiquadLowPass::new(sample_rate, initial_filter),
            limiter: StereoPeakLimiter::new(sample_rate),
            sample_rate,
            sounding_notes_mask: 0,
            target_chord_mask: 0,
            strum_queue: [PendingStrumNote::default(); MAX_CHORD_NOTES],
            strum_len: 0,
            strum_step_frames,
            last_velocity: DEFAULT_CHORD_VELOCITY,
            current_preset_index: 0,
            current_volume: initial_volume,
            target_volume: initial_volume,
            volume_smooth_alpha,
            panic_step: 1.0 / panic_frames,
            resume_step: 1.0 / resume_frames,
            gate: GateState::Active,
            scratch_left: [0.0; RENDER_CHUNK_FRAMES],
            scratch_right: [0.0; RENDER_CHUNK_FRAMES],
        };

        assert_eq!(engine.sounding_notes_mask, 0);
        assert_eq!(engine.current_preset().program, PRESETS[0].program);
        engine.synth.set_master_volume(0.55);
        Ok(engine)
    }

    pub fn snapshot(&self) -> EngineSnapshot {
        EngineSnapshot {
            preset_index: self.current_preset_index,
            target_volume: self.target_volume,
            target_filter: self.low_pass.target_cutoff_norm(),
            active_notes_mask: self.target_chord_mask,
            last_velocity: self.last_velocity,
        }
    }

    pub fn restore_snapshot(&mut self, snap: EngineSnapshot) {
        let clamped_idx = snap.preset_index.min(PRESETS.len() - 1);
        self.current_preset_index = clamped_idx;
        apply_channel_preset(&mut self.synth, PRESETS[clamped_idx]);

        let clean_vol = sanitize_unit(snap.target_volume);
        self.current_volume = clean_vol;
        self.target_volume = clean_vol;
        self.low_pass = StereoBiquadLowPass::new(self.sample_rate, snap.target_filter);
        self.last_velocity = snap.last_velocity.clamp(1, 127);
        self.sounding_notes_mask = 0;
        self.target_chord_mask = 0;
        self.strum_len = 0;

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
                GateState::Active | GateState::FadingIn { .. } => {}
            }
        }

        let is_plucked = PRESETS[self.current_preset_index].plucked;

        if is_plucked {
            if target_mask == self.target_chord_mask {
                return;
            }
            // Release all sounding notes cleanly and reset pending strum queue
            self.release_mask(self.sounding_notes_mask);
            self.sounding_notes_mask = 0;
            self.strum_len = 0;
            self.target_chord_mask = target_mask;

            if target_mask == 0 {
                return;
            }

            let mut mask = target_mask;
            let mut order_idx = 0u32;
            while mask != 0 && self.strum_len < MAX_CHORD_NOTES {
                let note = mask.trailing_zeros() as i32;
                mask &= mask - 1;
                if order_idx == 0 {
                    // Trigger lowest bass note immediately on frame 0 for tight rhythmic feel
                    self.synth
                        .note_on(SYNTH_MIDI_CHANNEL, note, self.last_velocity);
                    self.sounding_notes_mask |= 1u128 << (note as u32);
                } else {
                    self.strum_queue[self.strum_len] = PendingStrumNote {
                        note,
                        velocity: self.last_velocity,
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

    /// Select one of the 7 musical presets (`0..=6`).
    pub fn set_preset(&mut self, index: usize) {
        let clamped_idx = index.min(PRESETS.len() - 1);
        if clamped_idx == self.current_preset_index {
            return;
        }

        let held_target = self.target_chord_mask;
        self.release_mask(self.sounding_notes_mask);
        self.sounding_notes_mask = 0;
        self.target_chord_mask = 0;
        self.strum_len = 0;

        self.current_preset_index = clamped_idx;
        let spec = PRESETS[clamped_idx];
        apply_channel_preset(&mut self.synth, spec);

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

        assert_eq!(self.current_preset_index, clamped_idx);
        assert_eq!(self.target_chord_mask, held_target);
    }

    #[inline]
    pub fn set_volume(&mut self, volume: f32) {
        self.target_volume = sanitize_unit(volume);
    }

    #[inline]
    pub fn set_filter(&mut self, cutoff_norm: f32) {
        self.low_pass.set_cutoff_norm(cutoff_norm);
    }

    pub fn panic(&mut self) {
        self.sounding_notes_mask = 0;
        self.target_chord_mask = 0;
        self.strum_len = 0;
        self.synth.note_off_all(false);

        let start_level = match self.gate {
            GateState::Active => 1.0,
            GateState::FadingIn { current, .. } | GateState::Panicking { current, .. } => current,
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
        self.high_pass.reset_state();
        self.low_pass.reset_state();
        self.limiter.reset_state();
        apply_channel_preset(&mut self.synth, PRESETS[self.current_preset_index]);
        self.gate = GateState::Muted;
    }

    #[inline]
    fn advance_strum(&mut self, frames_elapsed: u32) {
        if self.strum_len == 0 {
            return;
        }
        let mut write_idx = 0usize;
        for read_idx in 0..self.strum_len {
            let mut item = self.strum_queue[read_idx];
            if item.frames_remaining <= frames_elapsed {
                self.synth
                    .note_on(SYNTH_MIDI_CHANNEL, item.note, item.velocity);
                self.sounding_notes_mask |= 1u128 << (item.note as u32);
            } else {
                item.frames_remaining -= frames_elapsed;
                self.strum_queue[write_idx] = item;
                write_idx += 1;
            }
        }
        self.strum_len = write_idx;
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
                let _ = self.high_pass.process_frame(0.0, 0.0);
                let _ = self.low_pass.process_frame(0.0, 0.0);
                self.scratch_left[i] = 0.0;
                self.scratch_right[i] = 0.0;
            }
            return;
        }

        self.advance_strum(chunk_len as u32);

        self.synth.render(
            &mut self.scratch_left[..chunk_len],
            &mut self.scratch_right[..chunk_len],
        );

        let preset_trim = PRESETS[self.current_preset_index].gain_trim;
        for i in 0..chunk_len {
            self.current_volume +=
                self.volume_smooth_alpha * (self.target_volume - self.current_volume);
            let gate_gain = self.advance_gate();

            let raw_l = self.scratch_left[i];
            let raw_r = self.scratch_right[i];

            // 1. 85 Hz Butterworth high-pass (cleans laptop speaker cone-rattling sub-bass)
            let (hp_l, hp_r) = self.high_pass.process_frame(raw_l, raw_r);
            // 2. Non-resonant (Q=0.707) 250..4500 Hz tone low-pass
            let (lp_l, lp_r) = self.low_pass.process_frame(hp_l, hp_r);
            // 3. Clean gain + stereo-linked envelope peak limiter (0.88 ceiling, zero waveshaper IMD)
            let gain = self.current_volume * gate_gain * MASTER_HEADROOM_GAIN * preset_trim;
            let (out_l, out_r) = self.limiter.process_frame(lp_l * gain, lp_r * gain);

            self.scratch_left[i] = out_l;
            self.scratch_right[i] = out_r;
        }
    }
}

#[inline]
fn apply_channel_preset(synth: &mut Synthesizer, spec: PresetSpec) {
    // Bank Select MSB (CC 0) + LSB (CC 32) + Warm GM Reverb (CC 91) + Chorus (CC 93) + Program Change
    synth.process_midi_message(SYNTH_MIDI_CHANNEL, 0xB0, 0x00, spec.bank);
    synth.process_midi_message(SYNTH_MIDI_CHANNEL, 0xB0, 0x20, 0);
    synth.process_midi_message(SYNTH_MIDI_CHANNEL, 0xB0, 0x5B, GM_REVERB_SEND);
    synth.process_midi_message(SYNTH_MIDI_CHANNEL, 0xB0, 0x5D, GM_CHORUS_SEND);
    synth.process_midi_message(SYNTH_MIDI_CHANNEL, 0xC0, spec.program, 0);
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

        // Render 70 ms (3,360 frames at 48 kHz) -> all 4 strummed notes (0, 18, 36, 54 ms) must have fired!
        let mut left = vec![0.0f32; 3_360];
        let mut right = vec![0.0f32; 3_360];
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
}
