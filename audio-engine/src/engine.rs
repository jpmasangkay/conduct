use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use rustysynth::{SoundFont, Synthesizer, SynthesizerSettings};

use crate::filter::{sanitize_unit, StereoBiquadLowPass};

/// Fixed internal render slice size (zero heap allocations in the real-time callback).
pub const RENDER_CHUNK_FRAMES: usize = 64;
/// Upper bound on notes accepted in a single chord command.
pub const MAX_CHORD_NOTES: usize = 16;
/// Minimum valid SoundFont size (20 MiB) matching Phase 0 safety invariant.
const MIN_SF2_BYTES: u64 = 20 * 1024 * 1024;
/// Maximum valid SoundFont size (128 MiB) matching Phase 0 safety invariant.
const MAX_SF2_BYTES: u64 = 128 * 1024 * 1024;
/// MIDI channel used for polyphonic chord playback (Channel 1 = index 0).
const SYNTH_MIDI_CHANNEL: i32 = 0;
/// Per-sample volume smoothing time constant (15 ms prevents zipper noise).
const VOLUME_SMOOTH_TAU_SECS: f32 = 0.015;
/// Anti-click mute ramp duration on `panic()` (5 ms is perceptually instant yet click-free).
const PANIC_FADE_SECS: f32 = 0.005;
/// Anti-click fade-in duration when resuming from panic mute (2 ms).
const RESUME_FADE_SECS: f32 = 0.002;
/// Post-synth headroom multiplier before soft saturation.
const MASTER_HEADROOM_GAIN: f32 = 1.35;

/// General MIDI preset definition mapped to the Gesture Synth palette.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PresetSpec {
    pub index: usize,
    pub name: &'static str,
    pub bank: i32,
    pub program: i32,
}

/// The 5 musical General MIDI presets mapped to the Gesture Synth vibe.
pub const PRESETS: [PresetSpec; 5] = [
    PresetSpec {
        index: 0,
        name: "Warm Synth",
        bank: 0,
        program: 89, // GM Pad 2 (Warm Pad)
    },
    PresetSpec {
        index: 1,
        name: "Bright Synth",
        bank: 0,
        program: 90, // GM Pad 3 (PolySynth)
    },
    PresetSpec {
        index: 2,
        name: "Retro Synth",
        bank: 0,
        program: 80, // GM Lead 1 (Square)
    },
    PresetSpec {
        index: 3,
        name: "Strings",
        bank: 0,
        program: 48, // GM String Ensemble 1
    },
    PresetSpec {
        index: 4,
        name: "Horns",
        bank: 0,
        program: 61, // GM Brass Section
    },
];

#[derive(Clone, Copy, Debug, PartialEq)]
enum GateState {
    Active,
    FadingIn { current: f32, step: f32 },
    Panicking { current: f32, step: f32 },
    Muted,
}

/// Resolve `assets/GeneralUser-GS.sf2` cleanly whether invoked from repo root,
/// `audio-engine/`, or directly via compiled binary in `target/`.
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

    let mut candidates: [Option<PathBuf>; 5] = [
        Some(PathBuf::from("assets/GeneralUser-GS.sf2")),
        Some(PathBuf::from("../assets/GeneralUser-GS.sf2")),
        Some(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../assets/GeneralUser-GS.sf2"),
        ),
        None,
        None,
    ];

    if let Ok(exe_path) = std::env::current_exe() {
        if let Some(exe_dir) = exe_path.parent() {
            candidates[3] = Some(exe_dir.join("../../assets/GeneralUser-GS.sf2"));
            candidates[4] = Some(exe_dir.join("../../../assets/GeneralUser-GS.sf2"));
        }
    }

    for candidate in candidates.into_iter().flatten() {
        if candidate.is_file() {
            return Ok(candidate);
        }
    }

    Err(
        "Could not locate assets/GeneralUser-GS.sf2 (checked ./assets and ../assets). \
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

/// Real-time polyphonic SoundFont engine with O(1) bitmask chord diffing,
/// smoothed gain ramping, stereo biquad low-pass filter, and click-free panic mute.
pub struct ChordEngine {
    synth: Synthesizer,
    filter: StereoBiquadLowPass,
    sample_rate: u32,
    active_notes_mask: u128,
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

        let initial_volume = 0.80f32;
        let initial_filter = 0.65f32;

        apply_channel_preset(&mut synth, PRESETS[0]);

        let mut engine = Self {
            synth,
            filter: StereoBiquadLowPass::new(sample_rate, initial_filter),
            sample_rate,
            active_notes_mask: 0,
            last_velocity: 96,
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

        assert_eq!(engine.active_notes_mask, 0);
        assert_eq!(engine.current_preset().program, PRESETS[0].program);
        engine.synth.set_master_volume(0.65);
        Ok(engine)
    }

    #[inline]
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    #[cfg(test)]
    #[inline]
    pub fn active_notes_mask(&self) -> u128 {
        self.active_notes_mask
    }

    #[inline]
    pub fn current_preset(&self) -> PresetSpec {
        PRESETS[self.current_preset_index]
    }

    /// Set target MIDI notes (`0..=127`) and smoothly diff against active notes:
    /// releases removed notes, leaves shared chord tones untouched (no re-trigger),
    /// and triggers only newly added notes.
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

        let to_release = self.active_notes_mask & !target_mask;
        let to_trigger = target_mask & !self.active_notes_mask;
        assert_eq!(
            to_release & to_trigger,
            0,
            "released and triggered MIDI note sets must be strictly disjoint"
        );

        let mut rel = to_release;
        while rel != 0 {
            let note = rel.trailing_zeros() as i32;
            rel &= rel - 1;
            self.synth.note_off(SYNTH_MIDI_CHANNEL, note);
        }

        let mut trig = to_trigger;
        while trig != 0 {
            let note = trig.trailing_zeros() as i32;
            trig &= trig - 1;
            self.synth
                .note_on(SYNTH_MIDI_CHANNEL, note, self.last_velocity);
        }

        self.active_notes_mask = target_mask;
        assert_eq!(self.active_notes_mask, target_mask);
    }

    /// Select one of the 5 musical presets (`0..=4`).
    /// If a chord is currently held, smoothly releases old voices and re-triggers with the new patch.
    pub fn set_preset(&mut self, index: usize) {
        let clamped_idx = index.min(PRESETS.len() - 1);
        if clamped_idx == self.current_preset_index {
            return;
        }

        let held_mask = self.active_notes_mask;
        if held_mask != 0 {
            let mut rel = held_mask;
            while rel != 0 {
                let note = rel.trailing_zeros() as i32;
                rel &= rel - 1;
                self.synth.note_off(SYNTH_MIDI_CHANNEL, note);
            }
        }

        self.current_preset_index = clamped_idx;
        let spec = PRESETS[clamped_idx];
        apply_channel_preset(&mut self.synth, spec);

        if held_mask != 0 {
            let mut trig = held_mask;
            while trig != 0 {
                let note = trig.trailing_zeros() as i32;
                trig &= trig - 1;
                self.synth
                    .note_on(SYNTH_MIDI_CHANNEL, note, self.last_velocity);
            }
        }

        assert_eq!(self.current_preset_index, clamped_idx);
        assert_eq!(self.active_notes_mask, held_mask);
    }

    /// Set normalized output volume (`0.0..=1.0`), smoothed per sample.
    #[inline]
    pub fn set_volume(&mut self, volume: f32) {
        self.target_volume = sanitize_unit(volume);
    }

    /// Set normalized low-pass filter cutoff (`0.0..=1.0` -> `250 Hz ..= 6000 Hz`), smoothed per sample.
    #[inline]
    pub fn set_filter(&mut self, cutoff_norm: f32) {
        self.filter.set_cutoff_norm(cutoff_norm);
    }

    /// Immediate, click-free panic mute: releases voices and ramps output to exact `0.0` in 5 ms,
    /// then clears all voices, reverb/chorus delay lines, and filter registers.
    pub fn panic(&mut self) {
        self.active_notes_mask = 0;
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

        assert_eq!(self.active_notes_mask, 0);
    }

    fn complete_panic_reset(&mut self) {
        self.synth.reset();
        self.filter.reset_state();
        apply_channel_preset(&mut self.synth, PRESETS[self.current_preset_index]);
        self.gate = GateState::Muted;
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

    /// Render stereo audio into equal-length `left` and `right` slices with zero allocations.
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

    /// Render `frames` stereo frames in fixed 64-frame chunks, invoking `write_frame(frame_idx, l, r)`.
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
                let _ = self.filter.process_frame(0.0, 0.0);
                self.scratch_left[i] = 0.0;
                self.scratch_right[i] = 0.0;
            }
            return;
        }

        self.synth.render(
            &mut self.scratch_left[..chunk_len],
            &mut self.scratch_right[..chunk_len],
        );

        for i in 0..chunk_len {
            self.current_volume +=
                self.volume_smooth_alpha * (self.target_volume - self.current_volume);
            let gate_gain = self.advance_gate();

            let raw_l = self.scratch_left[i];
            let raw_r = self.scratch_right[i];
            let (filt_l, filt_r) = self.filter.process_frame(raw_l, raw_r);

            let gain = self.current_volume * gate_gain * MASTER_HEADROOM_GAIN;
            self.scratch_left[i] = soft_limit(filt_l * gain);
            self.scratch_right[i] = soft_limit(filt_r * gain);
        }
    }
}

#[inline]
fn apply_channel_preset(synth: &mut Synthesizer, spec: PresetSpec) {
    // Bank Select MSB (CC 0) + LSB (CC 32) + Program Change (0xC0)
    synth.process_midi_message(SYNTH_MIDI_CHANNEL, 0xB0, 0x00, spec.bank);
    synth.process_midi_message(SYNTH_MIDI_CHANNEL, 0xB0, 0x20, 0);
    synth.process_midi_message(SYNTH_MIDI_CHANNEL, 0xC0, spec.program, 0);
}

/// Smooth soft knee above `|x| = 0.85`, asymptotically bounded inside `[-1.0, 1.0]`.
#[inline]
fn soft_limit(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    let abs_x = x.abs();
    if abs_x <= 0.85 {
        x
    } else {
        let excess = abs_x - 0.85;
        let compressed = 0.85 + 0.15 * (excess / (0.15 + excess));
        compressed.copysign(x).clamp(-1.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load_test_sf2() -> Arc<SoundFont> {
        let path = resolve_soundfont_path(None).expect("GeneralUser-GS.sf2 should exist in assets/");
        load_soundfont(&path).expect("GeneralUser-GS.sf2 should parse cleanly")
    }

    #[test]
    fn soundfont_contains_all_five_configured_gm_presets() {
        let sf = load_test_sf2();
        let sf_presets = sf.get_presets();

        for spec in PRESETS {
            let found = sf_presets
                .iter()
                .find(|p| p.get_bank_number() == spec.bank && p.get_patch_number() == spec.program);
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
    fn chord_diffing_preserves_shared_notes_and_panic_silences_cleanly() {
        let sf = load_test_sf2();
        let mut engine = ChordEngine::new(&sf, 48_000).expect("engine init");
        engine.set_preset(1); // Bright Synth
        engine.set_volume(0.85);
        engine.set_filter(0.90);

        // C Major: C4 (60), E4 (64), G4 (67)
        engine.set_chord(&[60, 64, 67], 100);
        assert_eq!(
            engine.active_notes_mask(),
            (1u128 << 60) | (1u128 << 64) | (1u128 << 67)
        );

        let mut left = vec![0.0f32; 2_048];
        let mut right = vec![0.0f32; 2_048];
        engine.render_stereo(&mut left, &mut right);

        let peak_before = left
            .iter()
            .chain(right.iter())
            .fold(0.0f32, |acc, &s| acc.max(s.abs()));
        assert!(
            peak_before > 0.02 && peak_before <= 1.0,
            "expected audible, non-clipping chord output, got peak={peak_before}"
        );

        // Transition to A minor: A3 (57), C4 (60 shared), E4 (64 shared)
        engine.set_chord(&[57, 60, 64], 100);
        assert_eq!(
            engine.active_notes_mask(),
            (1u128 << 57) | (1u128 << 60) | (1u128 << 64)
        );
        engine.render_stereo(&mut left, &mut right);

        // Panic must fade to exact silence within 5 ms (~240 samples at 48 kHz) without discontinuity.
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
        assert_eq!(
            tail_peak, 0.0,
            "expected exact zero output after 5 ms panic fade, got {tail_peak}"
        );
    }
}
