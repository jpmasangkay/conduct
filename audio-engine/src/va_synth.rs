//! Pure-Rust, zero-allocation Polyphonic Virtual-Analog Synthesizer (`VaSynth`).
//!
//! Renders the 3 native analog synth presets on the default bank:
//!   - `WarmSynth`   (Preset 0): Stereo detuned saw+triangle (`±7c`) + `-12st` sine sub + chorus
//!   - `BrightSynth` (Preset 4): 3-voice stereo supersaw (`-10c`, `0c`, `+10c`) + subtle sub
//!   - `RetroSynth`  (Preset 5): Slow-PWM analog pulse/square (`0.6 Hz` LFO) + warm sub body
//!
//! Signal chain (100% wait-free & allocation-free after `Box::new`):
//!   24 polyphonic chord/arp voices + 1 dedicated monophonic Theremin lead voice
//!     -> Stereo Chorus
//!     -> 4x Oversampled Gentle Analog Soft-Saturation (zero-alias warmth)
//!     -> Cytomic Zero-Delay Feedback (ZDF) 2-Pole Resonant Stereo SVF Low-Pass (`250..5000 Hz`, `Q 0.85..4.6`)
//!     -> Lightweight Fixed-Buffer Stereo Freeverb Tail

use std::f32::consts::{PI, TAU};

use crate::filter::sanitize_unit;

/// Fixed polyphonic voice pool for chords, strums, arpeggios, and companion motifs.
pub const MAX_VA_CHORD_VOICES: usize = 24;
/// Maximum comb delay length supporting up to 96 kHz sample rates with zero heap allocations.
const MAX_COMB_LEN: usize = 4096;
/// Maximum all-pass diffuser delay length supporting up to 96 kHz.
const MAX_ALLPASS_LEN: usize = 2048;
/// Power-of-two stereo chorus delay ring length (~42 ms @ 48 kHz).
const CHORUS_RING_LEN: usize = 2048;
const CHORUS_RING_MASK: usize = CHORUS_RING_LEN - 1;
/// Per-sample smoothing time constant for Cytomic resonant filter cutoff & Q (~35 ms).
const VA_FILTER_SMOOTH_TAU_SECS: f32 = 0.035;
/// Recompute SVF trig coefficients every N samples while smoothing continuously.
const VA_SVF_COEFF_STRIDE: u32 = 8;
/// Flush subnormals in IIR/reverb feedback loops below this epsilon.
const DENORMAL_EPS: f32 = 1.0e-20;

/// Native analog synth patch identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VaPatch {
    Warm,
    Bright,
    Retro,
}

impl VaPatch {
    /// Map preset index (`0..=6`) to native VA synth patch when using the bundled default bank.
    #[inline]
    pub fn from_preset_index(index: usize) -> Option<Self> {
        match index {
            0 => Some(Self::Warm),
            4 => Some(Self::Bright),
            5 => Some(Self::Retro),
            _ => None,
        }
    }

    #[inline]
    fn attack_secs(self, snappy: bool) -> f32 {
        if snappy {
            match self {
                Self::Warm => 0.008,
                Self::Bright => 0.007,
                Self::Retro => 0.006,
            }
        } else {
            match self {
                Self::Warm => 0.028,
                Self::Bright => 0.018,
                Self::Retro => 0.016,
            }
        }
    }

    #[inline]
    fn release_secs(self) -> f32 {
        match self {
            Self::Warm => 0.460,
            Self::Bright => 0.400,
            Self::Retro => 0.350,
        }
    }

    #[inline]
    fn chorus_wet(self) -> f32 {
        match self {
            Self::Warm => 0.34,
            Self::Bright => 0.22,
            Self::Retro => 0.28,
        }
    }

    #[inline]
    fn reverb_wet(self) -> f32 {
        match self {
            Self::Warm => 0.28,
            Self::Bright => 0.24,
            Self::Retro => 0.22,
        }
    }

    /// Calibrated per-patch output gain so steady 4-note chords sit cleanly in `0.58..0.74` headroom.
    #[inline]
    pub fn output_gain(self) -> f32 {
        match self {
            Self::Warm => 2.18,
            Self::Bright => 1.92,
            Self::Retro => 1.85,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VoiceRole {
    Chord,
    Arp,
    Companion,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EnvStage {
    Idle,
    Attack,
    Sustain,
    Release,
}

#[derive(Clone, Copy, Debug)]
struct VaVoice {
    active: bool,
    role: VoiceRole,
    note: i32,
    velocity_gain: f32,
    freq_hz: f32,
    phase1: f32,
    phase2: f32,
    phase3: f32,
    sub_phase: f32,
    env: f32,
    stage: EnvStage,
    attack_inc: f32,
    release_mul: f32,
    gate_frames_left: u32, // >0 for timed Arp/Companion voices; 0 = infinite sustain until note_off
    age: u64,
}

impl Default for VaVoice {
    fn default() -> Self {
        Self {
            active: false,
            role: VoiceRole::Chord,
            note: -1,
            velocity_gain: 0.0,
            freq_hz: 261.63,
            phase1: 0.0,
            phase2: 0.0,
            phase3: 0.0,
            sub_phase: 0.0,
            env: 0.0,
            stage: EnvStage::Idle,
            attack_inc: 0.001,
            release_mul: 0.999,
            gate_frames_left: 0,
            age: 0,
        }
    }
}

/// Dedicated monophonic expressive lead voice for Theremin soloing (never steals chord voices).
#[derive(Clone, Copy, Debug)]
struct VaLeadVoice {
    active: bool,
    note: i32,
    target_midi: f32,
    current_midi: f32,
    pitch_bend_st: f32,
    target_expr: f32,
    current_expr: f32,
    vibrato_depth: f32,
    vib_phase: f32,
    phase1: f32,
    phase2: f32,
    sub_phase: f32,
    env: f32,
    stage: EnvStage,
    attack_inc: f32,
    release_mul: f32,
    glide_alpha: f32,
    expr_alpha: f32,
}

impl VaLeadVoice {
    fn new(sample_rate: f32) -> Self {
        let attack_frames = (0.008 * sample_rate).max(16.0);
        let release_frames = (0.120 * sample_rate).max(64.0);
        Self {
            active: false,
            note: -1,
            target_midi: 69.0,
            current_midi: 69.0,
            pitch_bend_st: 0.0,
            target_expr: 1.0,
            current_expr: 1.0,
            vibrato_depth: 0.0,
            vib_phase: 0.0,
            phase1: 0.0,
            phase2: 0.0,
            sub_phase: 0.0,
            env: 0.0,
            stage: EnvStage::Idle,
            attack_inc: 1.0 / attack_frames,
            release_mul: (-4.6_f32 / release_frames).exp(),
            glide_alpha: 1.0 - (-1.0 / (0.018 * sample_rate)).exp(),
            expr_alpha: 1.0 - (-1.0 / (0.015 * sample_rate)).exp(),
        }
    }

    fn reset(&mut self) {
        self.active = false;
        self.note = -1;
        self.pitch_bend_st = 0.0;
        self.vibrato_depth = 0.0;
        self.env = 0.0;
        self.stage = EnvStage::Idle;
    }

    fn set_note(&mut self, note: i32) {
        if !(0..=127).contains(&note) {
            self.note = -1;
            if self.active && self.stage != EnvStage::Idle {
                self.stage = EnvStage::Release;
            }
            return;
        }
        let was_idle = !self.active || self.stage == EnvStage::Idle;
        self.note = note;
        self.target_midi = note as f32;
        if was_idle {
            self.current_midi = self.target_midi;
            self.phase1 = 0.0;
            self.phase2 = 0.25;
            self.sub_phase = 0.0;
        }
        self.active = true;
        self.stage = EnvStage::Attack;
    }

    #[inline]
    fn process_sample(
        &mut self,
        patch: VaPatch,
        inv_sr: f32,
        pwm_width: f32,
    ) -> (f32, f32) {
        if !self.active {
            return (0.0, 0.0);
        }

        match self.stage {
            EnvStage::Idle => {
                self.active = false;
                return (0.0, 0.0);
            }
            EnvStage::Attack => {
                self.env += self.attack_inc;
                if self.env >= 1.0 {
                    self.env = 1.0;
                    self.stage = EnvStage::Sustain;
                }
            }
            EnvStage::Sustain => {
                self.env = 1.0;
            }
            EnvStage::Release => {
                self.env *= self.release_mul;
                if self.env < 1.0e-4 {
                    self.env = 0.0;
                    self.stage = EnvStage::Idle;
                    self.active = false;
                    return (0.0, 0.0);
                }
            }
        }

        self.current_midi += self.glide_alpha * (self.target_midi - self.current_midi);
        self.current_expr += self.expr_alpha * (self.target_expr - self.current_expr);

        // Smooth 5.4 Hz vibrato (±0.42 semitones at max wrist tilt)
        self.vib_phase = (self.vib_phase + 5.4 * inv_sr).fract();
        let vib_st = (TAU * self.vib_phase).sin() * (0.42 * self.vibrato_depth);
        let eff_midi = (self.current_midi + self.pitch_bend_st + vib_st).clamp(12.0, 118.0);
        let freq = midi_to_hz(eff_midi);

        let dt1 = (freq * 0.9977 * inv_sr).clamp(1.0e-6, 0.45);
        let dt2 = (freq * 1.0023 * inv_sr).clamp(1.0e-6, 0.45);
        let dt_sub = (freq * 0.5 * inv_sr).clamp(1.0e-6, 0.45);

        self.phase1 = (self.phase1 + dt1).fract();
        self.phase2 = (self.phase2 + dt2).fract();
        self.sub_phase = (self.sub_phase + dt_sub).fract();

        let (raw_l, raw_r) = match patch {
            VaPatch::Warm => {
                let s1 = 0.58 * poly_saw(self.phase1, dt1) + 0.42 * tri_wave(self.phase1);
                let s2 = 0.58 * poly_saw(self.phase2, dt2) + 0.42 * tri_wave(self.phase2);
                let sub = 0.28 * (TAU * self.sub_phase).sin();
                (0.65 * s1 + 0.35 * s2 + sub, 0.35 * s1 + 0.65 * s2 + sub)
            }
            VaPatch::Bright => {
                let s1 = poly_saw(self.phase1, dt1);
                let s2 = poly_saw(self.phase2, dt2);
                let sub = 0.22 * (TAU * self.sub_phase).sin();
                (0.68 * s1 + 0.32 * s2 + sub, 0.32 * s1 + 0.68 * s2 + sub)
            }
            VaPatch::Retro => {
                let p1 = poly_pulse(self.phase1, dt1, pwm_width);
                let p2 = poly_pulse(self.phase2, dt2, 1.0 - pwm_width);
                let sub = 0.30 * tri_wave(self.sub_phase);
                (0.62 * p1 + 0.38 * p2 + sub, 0.38 * p1 + 0.62 * p2 + sub)
            }
        };

        let gain = 0.34 * self.env * self.current_expr;
        (raw_l * gain, raw_r * gain)
    }
}

/// 4x oversampled gentle analog soft-saturation with 2-pole anti-imaging / anti-aliasing filters.
struct OversampledWarmth {
    prev_l: f32,
    prev_r: f32,
    // 2-pole Butterworth LP coefficients at 4x sample rate (fc = 0.42 * base_sr)
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    // Decimation filter states (L/R)
    dec_s1_l: f32,
    dec_s2_l: f32,
    dec_s1_r: f32,
    dec_s2_r: f32,
}

impl OversampledWarmth {
    fn new(sample_rate: f32) -> Self {
        let os_sr = sample_rate * 4.0;
        let fc = (0.42 * sample_rate).min(0.45 * os_sr);
        let omega = TAU * fc / os_sr;
        let (sin_w, cos_w) = omega.sin_cos();
        let alpha = sin_w / (2.0 * std::f32::consts::FRAC_1_SQRT_2);
        let inv_a0 = 1.0 / (1.0 + alpha);
        let b1 = (1.0 - cos_w) * inv_a0;
        let b0 = 0.5 * b1;
        let b2 = b0;
        let a1 = (-2.0 * cos_w) * inv_a0;
        let a2 = (1.0 - alpha) * inv_a0;
        assert!(a2.abs() < 1.0);
        Self {
            prev_l: 0.0,
            prev_r: 0.0,
            b0,
            b1,
            b2,
            a1,
            a2,
            dec_s1_l: 0.0,
            dec_s2_l: 0.0,
            dec_s1_r: 0.0,
            dec_s2_r: 0.0,
        }
    }

    fn reset(&mut self) {
        self.prev_l = 0.0;
        self.prev_r = 0.0;
        self.dec_s1_l = 0.0;
        self.dec_s2_l = 0.0;
        self.dec_s1_r = 0.0;
        self.dec_s2_r = 0.0;
    }

    #[inline]
    fn saturate(x: f32) -> f32 {
        // Gentle analog warmth: mild 1.42x drive + subtle asymmetric 2nd-harmonic bias
        let d = (x * 1.42).clamp(-6.0, 6.0);
        let warm = d + 0.045 * d * d;
        warm.tanh() * (1.0 / 1.42)
    }

    #[inline]
    fn process_frame(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        let dl = in_l - self.prev_l;
        let dr = in_r - self.prev_r;

        let mut out_l = 0.0f32;
        let mut out_r = 0.0f32;
        for step in 1..=4 {
            let frac = (step as f32) * 0.25;
            let xl = Self::saturate(self.prev_l + dl * frac);
            let xr = Self::saturate(self.prev_r + dr * frac);

            let yl = self.b0 * xl + self.dec_s1_l;
            let ns1_l = self.b1 * xl - self.a1 * yl + self.dec_s2_l;
            let ns2_l = self.b2 * xl - self.a2 * yl;
            self.dec_s1_l = flush_denormal(ns1_l);
            self.dec_s2_l = flush_denormal(ns2_l);

            let yr = self.b0 * xr + self.dec_s1_r;
            let ns1_r = self.b1 * xr - self.a1 * yr + self.dec_s2_r;
            let ns2_r = self.b2 * xr - self.a2 * yr;
            self.dec_s1_r = flush_denormal(ns1_r);
            self.dec_s2_r = flush_denormal(ns2_r);

            out_l = yl;
            out_r = yr;
        }

        self.prev_l = in_l;
        self.prev_r = in_r;
        (out_l, out_r)
    }
}

/// Cytomic Zero-Delay Feedback (ZDF) 2-pole resonant stereo State-Variable Low-Pass filter.
///
/// Filter control `u` in `0.0..=1.0` (neutral at `0.5`):
///   - `0.5`          -> `1200 Hz`, `Q = 0.85`
///   - `0.5 -> 0.0`   -> `1200 Hz -> 250 Hz`, `Q: 0.85 -> 2.20` (warm woody punch)
///   - `0.5 -> 1.0`   -> `1200 Hz -> 5000 Hz`, `Q: 0.85 -> 4.60` (expressive resonant sweep)
///
/// Smooth resonance gain compensation: `1 / (1 + 0.18 * (Q - 0.707))`.
pub struct CytomicZdfSvf {
    sample_rate: f32,
    smooth_alpha: f32,
    target_norm: f32,
    current_norm: f32,
    applied_norm: f32,
    stride: u32,
    a1: f32,
    a2: f32,
    a3: f32,
    comp_gain: f32,
    ic1_l: f32,
    ic2_l: f32,
    ic1_r: f32,
    ic2_r: f32,
}

impl CytomicZdfSvf {
    pub fn new(sample_rate_hz: u32, initial_norm: f32) -> Self {
        assert!((8_000..=384_000).contains(&sample_rate_hz));
        let sr = sample_rate_hz as f32;
        let norm = sanitize_unit(initial_norm);
        let smooth_alpha = 1.0 - (-1.0 / (VA_FILTER_SMOOTH_TAU_SECS * sr)).exp();
        let (a1, a2, a3, comp_gain) = Self::compute_coeffs(norm, sr);
        Self {
            sample_rate: sr,
            smooth_alpha,
            target_norm: norm,
            current_norm: norm,
            applied_norm: norm,
            stride: 0,
            a1,
            a2,
            a3,
            comp_gain,
            ic1_l: 0.0,
            ic2_l: 0.0,
            ic1_r: 0.0,
            ic2_r: 0.0,
        }
    }

    #[inline]
    pub fn map_norm_to_fc_and_q(norm: f32, sample_rate: f32) -> (f32, f32) {
        let u = sanitize_unit(norm);
        let (raw_fc, q) = if u <= 0.5 {
            let t = u * 2.0; // 0.0 at u=0.0 -> 1.0 at u=0.5
            let fc = 250.0 * (1_200.0_f32 / 250.0).powf(t);
            let q_val = 0.85 + (2.20 - 0.85) * (1.0 - t).powf(1.25);
            (fc, q_val)
        } else {
            let t = (u - 0.5) * 2.0; // 0.0 at u=0.5 -> 1.0 at u=1.0
            let fc = 1_200.0 * (5_000.0_f32 / 1_200.0).powf(t);
            let q_val = 0.85 + (4.60 - 0.85) * t.powf(1.35);
            (fc, q_val)
        };
        let safe_fc = raw_fc.clamp(40.0, 0.44 * sample_rate);
        let safe_q = q.clamp(0.707, 5.0);
        (safe_fc, safe_q)
    }

    #[inline]
    fn compute_coeffs(norm: f32, sample_rate: f32) -> (f32, f32, f32, f32) {
        let (fc, q) = Self::map_norm_to_fc_and_q(norm, sample_rate);
        let g = (PI * fc / sample_rate).tan();
        let k = 1.0 / q;
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;
        let comp = 1.0 / (1.0 + 0.18 * (q - 0.707).max(0.0));
        assert!(a1.is_finite() && a2.is_finite() && a3.is_finite());
        (a1, a2, a3, comp)
    }

    #[inline]
    pub fn set_norm(&mut self, norm: f32) {
        self.target_norm = sanitize_unit(norm);
    }

    #[inline]
    pub fn reset_state(&mut self) {
        self.ic1_l = 0.0;
        self.ic2_l = 0.0;
        self.ic1_r = 0.0;
        self.ic2_r = 0.0;
    }

    #[inline]
    pub fn process_frame(&mut self, left: f32, right: f32) -> (f32, f32) {
        self.current_norm += self.smooth_alpha * (self.target_norm - self.current_norm);
        self.stride = self.stride.wrapping_add(1);
        if (self.stride & (VA_SVF_COEFF_STRIDE - 1)) == 0
            && (self.current_norm - self.applied_norm).abs() > 1.0e-5
        {
            let (a1, a2, a3, comp) = Self::compute_coeffs(self.current_norm, self.sample_rate);
            self.a1 = a1;
            self.a2 = a2;
            self.a3 = a3;
            self.comp_gain = comp;
            self.applied_norm = self.current_norm;
        }

        let v3_l = left - self.ic2_l;
        let v1_l = self.a1 * self.ic1_l + self.a2 * v3_l;
        let v2_l = self.ic2_l + self.a2 * self.ic1_l + self.a3 * v3_l;
        self.ic1_l = flush_denormal(2.0 * v1_l - self.ic1_l);
        self.ic2_l = flush_denormal(2.0 * v2_l - self.ic2_l);

        let v3_r = right - self.ic2_r;
        let v1_r = self.a1 * self.ic1_r + self.a2 * v3_r;
        let v2_r = self.ic2_r + self.a2 * self.ic1_r + self.a3 * v3_r;
        self.ic1_r = flush_denormal(2.0 * v1_r - self.ic1_r);
        self.ic2_r = flush_denormal(2.0 * v2_r - self.ic2_r);

        (v2_l * self.comp_gain, v2_r * self.comp_gain)
    }
}

/// Fixed-size stereo modulated chorus (zero RT allocations).
struct StereoChorus {
    buf_l: [f32; CHORUS_RING_LEN],
    buf_r: [f32; CHORUS_RING_LEN],
    write_idx: usize,
    lfo_l: f32,
    lfo_r: f32,
    sample_rate: f32,
}

impl StereoChorus {
    fn new(sample_rate: f32) -> Self {
        Self {
            buf_l: [0.0; CHORUS_RING_LEN],
            buf_r: [0.0; CHORUS_RING_LEN],
            write_idx: 0,
            lfo_l: 0.0,
            lfo_r: 0.25,
            sample_rate,
        }
    }

    fn reset(&mut self) {
        self.buf_l.fill(0.0);
        self.buf_r.fill(0.0);
        self.write_idx = 0;
    }

    #[inline]
    fn read_frac(buf: &[f32; CHORUS_RING_LEN], write_idx: usize, delay_samples: f32) -> f32 {
        let clamped = delay_samples.clamp(2.0, (CHORUS_RING_LEN - 4) as f32);
        let d_int = clamped as usize;
        let frac = clamped - (d_int as f32);
        let i0 = write_idx.wrapping_sub(d_int) & CHORUS_RING_MASK;
        let i1 = write_idx.wrapping_sub(d_int + 1) & CHORUS_RING_MASK;
        buf[i0] + frac * (buf[i1] - buf[i0])
    }

    #[inline]
    fn process_frame(&mut self, in_l: f32, in_r: f32, wet: f32) -> (f32, f32) {
        self.buf_l[self.write_idx] = in_l;
        self.buf_r[self.write_idx] = in_r;

        let inv_sr = 1.0 / self.sample_rate;
        self.lfo_l = (self.lfo_l + 0.41 * inv_sr).fract();
        self.lfo_r = (self.lfo_r + 0.49 * inv_sr).fract();

        let center_s = 0.0085 * self.sample_rate;
        let depth_s = 0.0021 * self.sample_rate;
        let del_l = center_s + depth_s * (TAU * self.lfo_l).sin();
        let del_r = center_s + depth_s * (TAU * self.lfo_r).cos();

        let wl = Self::read_frac(&self.buf_l, self.write_idx, del_l);
        let wr = Self::read_frac(&self.buf_r, self.write_idx, del_r);

        self.write_idx = (self.write_idx + 1) & CHORUS_RING_MASK;
        let dry = 1.0 - 0.35 * wet;
        (in_l * dry + wl * wet, in_r * dry + wr * wet)
    }
}

struct CombFilter {
    buf: [f32; MAX_COMB_LEN],
    len: usize,
    idx: usize,
    filter_store: f32,
}

impl CombFilter {
    fn new(len: usize) -> Self {
        let clamped = len.clamp(64, MAX_COMB_LEN);
        Self {
            buf: [0.0; MAX_COMB_LEN],
            len: clamped,
            idx: 0,
            filter_store: 0.0,
        }
    }

    fn reset(&mut self) {
        self.buf[..self.len].fill(0.0);
        self.idx = 0;
        self.filter_store = 0.0;
    }

    #[inline]
    fn process(&mut self, input: f32, feedback: f32, damp: f32) -> f32 {
        let out = self.buf[self.idx];
        self.filter_store = flush_denormal(out * (1.0 - damp) + self.filter_store * damp);
        self.buf[self.idx] = flush_denormal(input + self.filter_store * feedback);
        self.idx += 1;
        if self.idx >= self.len {
            self.idx = 0;
        }
        out
    }
}

struct AllPassFilter {
    buf: [f32; MAX_ALLPASS_LEN],
    len: usize,
    idx: usize,
}

impl AllPassFilter {
    fn new(len: usize) -> Self {
        let clamped = len.clamp(32, MAX_ALLPASS_LEN);
        Self {
            buf: [0.0; MAX_ALLPASS_LEN],
            len: clamped,
            idx: 0,
        }
    }

    fn reset(&mut self) {
        self.buf[..self.len].fill(0.0);
        self.idx = 0;
    }

    #[inline]
    fn process(&mut self, input: f32) -> f32 {
        let buf_out = self.buf[self.idx];
        let out = -input + buf_out;
        self.buf[self.idx] = flush_denormal(input + buf_out * 0.5);
        self.idx += 1;
        if self.idx >= self.len {
            self.idx = 0;
        }
        out
    }
}

/// Lightweight fixed-buffer stereo Freeverb-style algorithmic reverb tail.
struct StereoFreeverb {
    combs_l: [CombFilter; 4],
    combs_r: [CombFilter; 4],
    ap_l: [AllPassFilter; 2],
    ap_r: [AllPassFilter; 2],
}

impl StereoFreeverb {
    fn new(sample_rate_hz: u32) -> Self {
        let scale = (sample_rate_hz as f32) / 44_100.0;
        let s = |n: usize| ((n as f32) * scale).round() as usize;
        Self {
            combs_l: [
                CombFilter::new(s(1116)),
                CombFilter::new(s(1277)),
                CombFilter::new(s(1422)),
                CombFilter::new(s(1617)),
            ],
            combs_r: [
                CombFilter::new(s(1116 + 23)),
                CombFilter::new(s(1277 + 23)),
                CombFilter::new(s(1422 + 23)),
                CombFilter::new(s(1617 + 23)),
            ],
            ap_l: [AllPassFilter::new(s(556)), AllPassFilter::new(s(225))],
            ap_r: [
                AllPassFilter::new(s(556 + 23)),
                AllPassFilter::new(s(225 + 23)),
            ],
        }
    }

    fn reset(&mut self) {
        for c in &mut self.combs_l {
            c.reset();
        }
        for c in &mut self.combs_r {
            c.reset();
        }
        for a in &mut self.ap_l {
            a.reset();
        }
        for a in &mut self.ap_r {
            a.reset();
        }
    }

    #[inline]
    fn process_frame(&mut self, in_l: f32, in_r: f32, wet: f32) -> (f32, f32) {
        let mono_in = 0.5 * (in_l + in_r) * 0.24;
        let fb = 0.78;
        let damp = 0.38;

        let mut wl = 0.0f32;
        let mut wr = 0.0f32;
        for c in &mut self.combs_l {
            wl += c.process(mono_in, fb, damp);
        }
        for c in &mut self.combs_r {
            wr += c.process(mono_in, fb, damp);
        }
        for a in &mut self.ap_l {
            wl = a.process(wl);
        }
        for a in &mut self.ap_r {
            wr = a.process(wr);
        }

        let dry = 1.0 - 0.18 * wet;
        (in_l * dry + wl * wet, in_r * dry + wr * wet)
    }
}

/// Pure-Rust polyphonic virtual-analog synthesizer (24 chord/arp voices + 1 independent lead voice).
pub struct VaSynth {
    sample_rate: f32,
    inv_sr: f32,
    patch: VaPatch,
    voices: [VaVoice; MAX_VA_CHORD_VOICES],
    lead: VaLeadVoice,
    voice_age_counter: u64,
    pwm_lfo_phase: f32,
    chorus: StereoChorus,
    warmth: OversampledWarmth,
    svf: CytomicZdfSvf,
    reverb: StereoFreeverb,
}

impl VaSynth {
    pub fn new(sample_rate_hz: u32, initial_filter_norm: f32) -> Box<Self> {
        assert!((8_000..=384_000).contains(&sample_rate_hz));
        let sr = sample_rate_hz as f32;
        Box::new(Self {
            sample_rate: sr,
            inv_sr: 1.0 / sr,
            patch: VaPatch::Warm,
            voices: [VaVoice::default(); MAX_VA_CHORD_VOICES],
            lead: VaLeadVoice::new(sr),
            voice_age_counter: 0,
            pwm_lfo_phase: 0.0,
            chorus: StereoChorus::new(sr),
            warmth: OversampledWarmth::new(sr),
            svf: CytomicZdfSvf::new(sample_rate_hz, initial_filter_norm),
            reverb: StereoFreeverb::new(sample_rate_hz),
        })
    }

    #[inline]
    pub fn set_patch(&mut self, patch: VaPatch) {
        self.patch = patch;
    }

    #[inline]
    pub fn set_filter_norm(&mut self, norm: f32) {
        self.svf.set_norm(norm);
    }

    /// Trigger a sustained chord note (`S = 1.0` infinite sustain until `chord_note_off`).
    pub fn chord_note_on(&mut self, note: i32, velocity: i32) {
        self.trigger_voice(note, velocity, VoiceRole::Chord, 0, false);
    }

    /// Re-articulate a chord voice crisply (used by `Pop Strum` on synth presets).
    pub fn chord_note_retrigger(&mut self, note: i32, velocity: i32) {
        self.trigger_voice(note, velocity, VoiceRole::Chord, 0, true);
    }

    /// Release any sustaining chord voice matching `note` smoothly over patch release time.
    pub fn chord_note_off(&mut self, note: i32) {
        for v in &mut self.voices {
            if v.active && v.role == VoiceRole::Chord && v.note == note {
                v.stage = EnvStage::Release;
            }
        }
    }

    /// Release all chord + timed arp/pulse/companion voices cleanly (leaves Theremin lead untouched!).
    pub fn release_all_chord_and_arp_voices(&mut self) {
        for v in &mut self.voices {
            if v.active {
                v.stage = EnvStage::Release;
                v.gate_frames_left = 0;
            }
        }
    }

    /// Trigger a sample-counted arpeggio, `Synth Pulse`, or companion motif note (zero allocations).
    pub fn trigger_timed_note(
        &mut self,
        note: i32,
        velocity: i32,
        duration_ms: u16,
        companion: bool,
    ) {
        let dur_frames = (((duration_ms.clamp(20, 8000) as f32) * 0.001 * self.sample_rate).round()
            as u32)
            .max(64);
        let role = if companion {
            VoiceRole::Companion
        } else {
            VoiceRole::Arp
        };
        self.trigger_voice(note, velocity, role, dur_frames, true);
    }

    fn trigger_voice(
        &mut self,
        note: i32,
        velocity: i32,
        role: VoiceRole,
        gate_frames: u32,
        snappy: bool,
    ) {
        if !(0..=127).contains(&note) || velocity <= 0 {
            return;
        }
        let vel_norm = (velocity.clamp(1, 127) as f32) / 127.0;
        let vel_gain = 0.25 + 0.75 * vel_norm;

        // Reuse existing voice for same (role, note), else claim first idle, else oldest releasing, else oldest active.
        let mut chosen: Option<usize> = None;
        for (idx, v) in self.voices.iter().enumerate() {
            if v.active && v.role == role && v.note == note {
                chosen = Some(idx);
                break;
            }
        }
        if chosen.is_none() {
            for (idx, v) in self.voices.iter().enumerate() {
                if !v.active {
                    chosen = Some(idx);
                    break;
                }
            }
        }
        if chosen.is_none() {
            let mut best_rel: Option<(usize, u64)> = None;
            let mut oldest: (usize, u64) = (0, u64::MAX);
            for (idx, v) in self.voices.iter().enumerate() {
                if v.stage == EnvStage::Release
                    && best_rel.is_none_or(|(_, a)| v.age < a)
                {
                    best_rel = Some((idx, v.age));
                }
                if v.age < oldest.1 {
                    oldest = (idx, v.age);
                }
            }
            chosen = Some(best_rel.map_or(oldest.0, |(i, _)| i));
        }

        let idx = chosen.unwrap_or(0);
        self.voice_age_counter = self.voice_age_counter.wrapping_add(1);
        let attack_s = if role == VoiceRole::Companion {
            0.006
        } else {
            self.patch.attack_secs(snappy)
        };
        let release_s = if role == VoiceRole::Companion {
            0.420
        } else {
            self.patch.release_secs()
        };
        let attack_frames = (attack_s * self.sample_rate).max(16.0);
        let release_frames = (release_s * self.sample_rate).max(64.0);

        // Preserve current envelope amplitude on retrigger so there is never an abrupt click!
        let prev = self.voices[idx];
        let start_env = if prev.active && prev.note == note && prev.role == role {
            prev.env * 0.45
        } else {
            0.0
        };
        // Spread initial oscillator phases slightly across voices so chords never phase-stack identically
        let phase_seed = ((note as f32) * 0.137 + (idx as f32) * 0.071).fract();

        self.voices[idx] = VaVoice {
            active: true,
            role,
            note,
            velocity_gain: vel_gain,
            freq_hz: midi_to_hz(note as f32),
            phase1: if start_env > 0.0 { prev.phase1 } else { phase_seed },
            phase2: if start_env > 0.0 {
                prev.phase2
            } else {
                (phase_seed + 0.33).fract()
            },
            phase3: if start_env > 0.0 {
                prev.phase3
            } else {
                (phase_seed + 0.67).fract()
            },
            sub_phase: if start_env > 0.0 {
                prev.sub_phase
            } else {
                phase_seed
            },
            env: start_env,
            stage: EnvStage::Attack,
            attack_inc: 1.0 / attack_frames,
            release_mul: (-5.0_f32 / release_frames).exp(),
            gate_frames_left: gate_frames,
            age: self.voice_age_counter,
        };
    }

    pub fn set_lead_note(&mut self, note: i32) {
        self.lead.set_note(note);
    }

    pub fn set_lead_pitch_bend(&mut self, bend_unit: f32) {
        let clean = if bend_unit.is_finite() {
            bend_unit.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        self.lead.pitch_bend_st = clean * 12.0;
    }

    pub fn set_lead_expression(&mut self, expr_norm: f32) {
        self.lead.target_expr = sanitize_unit(expr_norm);
    }

    pub fn set_lead_vibrato(&mut self, vib_norm: f32) {
        self.lead.vibrato_depth = sanitize_unit(vib_norm);
    }

    pub fn panic_reset(&mut self) {
        for v in &mut self.voices {
            *v = VaVoice::default();
        }
        self.lead.reset();
        self.chorus.reset();
        self.warmth.reset();
        self.svf.reset_state();
        self.reverb.reset();
    }

    /// Render `left.len()` stereo samples cleanly with zero heap allocations.
    pub fn render(&mut self, left: &mut [f32], right: &mut [f32]) {
        assert_eq!(left.len(), right.len());
        let patch = self.patch;
        let inv_sr = self.inv_sr;
        let chorus_wet = patch.chorus_wet();
        let reverb_wet = patch.reverb_wet();
        let patch_gain = patch.output_gain();

        for (out_l, out_r) in left.iter_mut().zip(right.iter_mut()) {
            // Slow 0.60 Hz analog PWM LFO for Retro Synth (sweeps pulse width 0.36..=0.64)
            self.pwm_lfo_phase = (self.pwm_lfo_phase + 0.60 * inv_sr).fract();
            let pwm_width = 0.50 + 0.14 * (TAU * self.pwm_lfo_phase).sin();

            let mut sum_l = 0.0f32;
            let mut sum_r = 0.0f32;

            for v in &mut self.voices {
                if !v.active {
                    continue;
                }

                if v.gate_frames_left > 0 {
                    v.gate_frames_left -= 1;
                    if v.gate_frames_left == 0 && v.stage != EnvStage::Release {
                        v.stage = EnvStage::Release;
                    }
                }

                match v.stage {
                    EnvStage::Idle => {
                        v.active = false;
                        continue;
                    }
                    EnvStage::Attack => {
                        v.env += v.attack_inc;
                        if v.env >= 1.0 {
                            v.env = 1.0;
                            v.stage = EnvStage::Sustain;
                        }
                    }
                    EnvStage::Sustain => {
                        // Sustain strictly locked at S = 1.0 for true infinite hold!
                        v.env = 1.0;
                    }
                    EnvStage::Release => {
                        v.env *= v.release_mul;
                        if v.env < 1.0e-4 {
                            v.env = 0.0;
                            v.stage = EnvStage::Idle;
                            v.active = false;
                            continue;
                        }
                    }
                }

                let (vl, vr) = if v.role == VoiceRole::Companion {
                    let dt = (v.freq_hz * inv_sr).clamp(1.0e-6, 0.45);
                    v.phase1 = (v.phase1 + dt).fract();
                    v.phase2 = (v.phase2 + (dt * 2.0).min(0.45)).fract();
                    let bell = 0.78 * (TAU * v.phase1).sin() + 0.22 * tri_wave(v.phase2);
                    let g = 0.16 * v.env * v.velocity_gain;
                    (bell * g, bell * g)
                } else {
                    match patch {
                        VaPatch::Warm => {
                            // -7 cents L, +7 cents R (~0.995965 / 1.004051) + -12st sine sub
                            let dt1 = (v.freq_hz * 0.995_965 * inv_sr).clamp(1.0e-6, 0.45);
                            let dt2 = (v.freq_hz * 1.004_051 * inv_sr).clamp(1.0e-6, 0.45);
                            let dt_sub = (v.freq_hz * 0.5 * inv_sr).clamp(1.0e-6, 0.45);
                            v.phase1 = (v.phase1 + dt1).fract();
                            v.phase2 = (v.phase2 + dt2).fract();
                            v.sub_phase = (v.sub_phase + dt_sub).fract();

                            let o1 = 0.62 * poly_saw(v.phase1, dt1) + 0.38 * tri_wave(v.phase1);
                            let o2 = 0.62 * poly_saw(v.phase2, dt2) + 0.38 * tri_wave(v.phase2);
                            let sub = 0.34 * (TAU * v.sub_phase).sin();
                            let g = 0.20 * v.env * v.velocity_gain;
                            ((0.72 * o1 + 0.28 * o2 + sub) * g, (0.28 * o1 + 0.72 * o2 + sub) * g)
                        }
                        VaPatch::Bright => {
                            // 3-voice stereo supersaw (-10c, 0c, +10c) + gentle sub foundation
                            let dt1 = (v.freq_hz * 0.994_241 * inv_sr).clamp(1.0e-6, 0.45);
                            let dt2 = (v.freq_hz * inv_sr).clamp(1.0e-6, 0.45);
                            let dt3 = (v.freq_hz * 1.005_793 * inv_sr).clamp(1.0e-6, 0.45);
                            let dt_sub = (v.freq_hz * 0.5 * inv_sr).clamp(1.0e-6, 0.45);
                            v.phase1 = (v.phase1 + dt1).fract();
                            v.phase2 = (v.phase2 + dt2).fract();
                            v.phase3 = (v.phase3 + dt3).fract();
                            v.sub_phase = (v.sub_phase + dt_sub).fract();

                            let o1 = poly_saw(v.phase1, dt1);
                            let o2 = poly_saw(v.phase2, dt2);
                            let o3 = poly_saw(v.phase3, dt3);
                            let sub = 0.18 * (TAU * v.sub_phase).sin();
                            let g = 0.19 * v.env * v.velocity_gain;
                            let sl = 0.46 * o1 + 0.42 * o2 + 0.12 * o3 + sub;
                            let sr_mix = 0.12 * o1 + 0.42 * o2 + 0.46 * o3 + sub;
                            (sl * g, sr_mix * g)
                        }
                        VaPatch::Retro => {
                            // Slow-PWM pulse + slightly detuned companion pulse + warm sub body
                            let dt1 = (v.freq_hz * 0.997_116 * inv_sr).clamp(1.0e-6, 0.45);
                            let dt2 = (v.freq_hz * 1.002_892 * inv_sr).clamp(1.0e-6, 0.45);
                            let dt_sub = (v.freq_hz * 0.5 * inv_sr).clamp(1.0e-6, 0.45);
                            v.phase1 = (v.phase1 + dt1).fract();
                            v.phase2 = (v.phase2 + dt2).fract();
                            v.sub_phase = (v.sub_phase + dt_sub).fract();

                            let p1 = poly_pulse(v.phase1, dt1, pwm_width);
                            let p2 = poly_pulse(v.phase2, dt2, 1.0 - pwm_width);
                            let sub = 0.34 * tri_wave(v.sub_phase)
                                + 0.14 * poly_pulse(v.sub_phase, dt_sub, 0.50);
                            let g = 0.185 * v.env * v.velocity_gain;
                            ((0.68 * p1 + 0.32 * p2 + sub) * g, (0.32 * p1 + 0.68 * p2 + sub) * g)
                        }
                    }
                };

                sum_l += vl;
                sum_r += vr;
            }

            // Sum independent monophonic Theremin lead voice cleanly alongside chords
            let (lead_l, lead_r) = self.lead.process_sample(patch, inv_sr, pwm_width);
            sum_l += lead_l;
            sum_r += lead_r;

            // 1. Stereo analog chorus
            let (ch_l, ch_r) = self.chorus.process_frame(sum_l, sum_r, chorus_wet);
            // 2. 4x oversampled gentle soft-saturation warmth (zero aliasing)
            let (wm_l, wm_r) = self.warmth.process_frame(ch_l, ch_r);
            // 3. Cytomic ZDF resonant stereo low-pass filter (`250..5000 Hz`, `Q 0.85..4.6`)
            let (flt_l, flt_r) = self.svf.process_frame(wm_l, wm_r);
            // 4. Lightweight stereo Freeverb ambient bloom
            let (rv_l, rv_r) = self.reverb.process_frame(flt_l, flt_r, reverb_wet);

            *out_l = rv_l * patch_gain;
            *out_r = rv_r * patch_gain;
        }
    }
}

#[inline]
fn midi_to_hz(midi_note: f32) -> f32 {
    440.0 * ((midi_note - 69.0) / 12.0).exp2()
}

#[inline]
fn poly_blep(t: f32, dt: f32) -> f32 {
    if t < dt {
        let x = t / dt;
        x + x - x * x - 1.0
    } else if t > 1.0 - dt {
        let x = (t - 1.0) / dt;
        x * x + x + x + 1.0
    } else {
        0.0
    }
}

#[inline]
fn poly_saw(phase: f32, dt: f32) -> f32 {
    (2.0 * phase - 1.0) - poly_blep(phase, dt)
}

#[inline]
fn poly_pulse(phase: f32, dt: f32, width: f32) -> f32 {
    let naive = if phase < width { 1.0 } else { -1.0 };
    let shifted = (phase + 1.0 - width).fract();
    naive + poly_blep(phase, dt) - poly_blep(shifted, dt)
}

#[inline]
fn tri_wave(phase: f32) -> f32 {
    4.0 * (phase - 0.5).abs() - 1.0
}

#[inline]
fn flush_denormal(x: f32) -> f32 {
    if x.abs() < DENORMAL_EPS {
        0.0
    } else {
        x
    }
}
