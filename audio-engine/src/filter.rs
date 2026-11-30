use std::f32::consts::{FRAC_1_SQRT_2, TAU};

/// Minimum tone low-pass cutoff frequency (Hz) when wrist-tilt filter control is `0.0`.
pub const MIN_CUTOFF_HZ: f32 = 250.0;
/// Warm, non-harsh maximum tone low-pass cutoff frequency (Hz) when control is `1.0`.
pub const MAX_CUTOFF_HZ: f32 = 4_500.0;
/// Laptop-speaker protection high-pass cutoff (Hz) removing cone-rattling sub-bass rumble.
pub const HIGH_PASS_CUTOFF_HZ: f32 = 85.0;
/// Strictly non-resonant Butterworth Q (`1 / sqrt(2) ~= 0.7071`).
const BUTTERWORTH_Q: f32 = FRAC_1_SQRT_2;
/// One-pole smoothing time constant (seconds) for normalized cutoff control.
const CUTOFF_SMOOTH_TAU_SECS: f32 = 0.020;
/// Recompute biquad trig coefficients every N samples while smoothing continuously.
const COEFF_UPDATE_STRIDE: u32 = 16;
/// Hard ceiling for the stereo-linked envelope peak limiter (zero static waveshaping).
pub const LIMITER_CEILING: f32 = 0.88;
/// Fast limiter attack time constant (~1.5 ms).
const LIMITER_ATTACK_SECS: f32 = 0.0015;
/// Smooth limiter release time constant (~100 ms) preventing cycle-rate intermodulation buzz.
const LIMITER_RELEASE_SECS: f32 = 0.100;
/// Flush IEEE-754 subnormals in IIR delay registers below this threshold.
const DENORMAL_EPSILON: f32 = 1.0e-20;

#[derive(Clone, Copy, Debug)]
struct BiquadCoeffs {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
}

impl BiquadCoeffs {
    fn low_pass(sample_rate_hz: f32, cutoff_hz: f32, q: f32) -> Self {
        assert!(
            (8_000.0..=384_000.0).contains(&sample_rate_hz),
            "sample_rate_hz out of valid audio range: {sample_rate_hz}"
        );
        let nyquist_safe_max = 0.45 * sample_rate_hz;
        let clamped_fc = cutoff_hz.clamp(20.0, nyquist_safe_max);
        assert!(q > 0.0 && q <= 20.0, "filter Q out of bounds: {q}");

        let omega = TAU * clamped_fc / sample_rate_hz;
        let (sin_w, cos_w) = omega.sin_cos();
        let alpha = sin_w / (2.0 * q);
        let inv_a0 = 1.0 / (1.0 + alpha);

        let b1 = (1.0 - cos_w) * inv_a0;
        let b0 = 0.5 * b1;
        let b2 = b0;
        let a1 = (-2.0 * cos_w) * inv_a0;
        let a2 = (1.0 - alpha) * inv_a0;

        Self::assert_stable(b0, b1, b2, a1, a2)
    }

    fn high_pass(sample_rate_hz: f32, cutoff_hz: f32, q: f32) -> Self {
        assert!(
            (8_000.0..=384_000.0).contains(&sample_rate_hz),
            "sample_rate_hz out of valid audio range: {sample_rate_hz}"
        );
        let nyquist_safe_max = 0.45 * sample_rate_hz;
        let clamped_fc = cutoff_hz.clamp(15.0, nyquist_safe_max);
        assert!(q > 0.0 && q <= 20.0, "filter Q out of bounds: {q}");

        let omega = TAU * clamped_fc / sample_rate_hz;
        let (sin_w, cos_w) = omega.sin_cos();
        let alpha = sin_w / (2.0 * q);
        let inv_a0 = 1.0 / (1.0 + alpha);

        let one_plus_cos = 1.0 + cos_w;
        let b0 = 0.5 * one_plus_cos * inv_a0;
        let b1 = -one_plus_cos * inv_a0;
        let b2 = b0;
        let a1 = (-2.0 * cos_w) * inv_a0;
        let a2 = (1.0 - alpha) * inv_a0;

        Self::assert_stable(b0, b1, b2, a1, a2)
    }

    #[inline]
    fn assert_stable(b0: f32, b1: f32, b2: f32, a1: f32, a2: f32) -> Self {
        // Jury stability criterion for 2nd-order discrete-time IIR poles inside unit circle.
        assert!(a2.abs() < 1.0, "unstable biquad pole a2={a2}");
        assert!(
            (1.0 + a1 + a2) > 0.0 && (1.0 - a1 + a2) > 0.0,
            "unstable biquad denominator a1={a1}, a2={a2}"
        );
        Self { b0, b1, b2, a1, a2 }
    }
}

/// Stereo 2nd-order Butterworth (`Q = 0.707`) 85 Hz high-pass filter removing cone-rattling sub-bass.
#[derive(Clone, Debug)]
pub struct StereoBiquadHighPass {
    coeffs: BiquadCoeffs,
    s1_l: f32,
    s2_l: f32,
    s1_r: f32,
    s2_r: f32,
}

impl StereoBiquadHighPass {
    pub fn new(sample_rate_hz: u32, cutoff_hz: f32) -> Self {
        assert!(
            (8_000..=384_000).contains(&sample_rate_hz),
            "unsupported sample rate: {sample_rate_hz}"
        );
        let coeffs = BiquadCoeffs::high_pass(sample_rate_hz as f32, cutoff_hz, BUTTERWORTH_Q);
        Self {
            coeffs,
            s1_l: 0.0,
            s2_l: 0.0,
            s1_r: 0.0,
            s2_r: 0.0,
        }
    }

    #[inline]
    pub fn reset_state(&mut self) {
        self.s1_l = 0.0;
        self.s2_l = 0.0;
        self.s1_r = 0.0;
        self.s2_r = 0.0;
    }

    #[inline]
    pub fn process_frame(&mut self, left: f32, right: f32) -> (f32, f32) {
        let c = self.coeffs;

        let out_l = c.b0 * left + self.s1_l;
        let next_s1_l = c.b1 * left - c.a1 * out_l + self.s2_l;
        let next_s2_l = c.b2 * left - c.a2 * out_l;

        let out_r = c.b0 * right + self.s1_r;
        let next_s1_r = c.b1 * right - c.a1 * out_r + self.s2_r;
        let next_s2_r = c.b2 * right - c.a2 * out_r;

        self.s1_l = flush_denormal(next_s1_l);
        self.s2_l = flush_denormal(next_s2_l);
        self.s1_r = flush_denormal(next_s1_r);
        self.s2_r = flush_denormal(next_s2_r);

        (out_l, out_r)
    }
}

/// Lightweight, zero-allocation stereo Transposed Direct Form II (TDF-II) low-pass biquad.
///
/// Maps normalized control `0.0..=1.0` logarithmically across `250 Hz ..= 4500 Hz`
/// with `Q = 0.707` (strictly non-resonant) and per-sample parameter smoothing.
#[derive(Clone, Debug)]
pub struct StereoBiquadLowPass {
    sample_rate_hz: f32,
    smooth_alpha: f32,
    target_norm: f32,
    current_norm: f32,
    applied_norm: f32,
    stride_counter: u32,
    coeffs: BiquadCoeffs,
    s1_l: f32,
    s2_l: f32,
    s1_r: f32,
    s2_r: f32,
}

impl StereoBiquadLowPass {
    pub fn new(sample_rate_hz: u32, initial_norm: f32) -> Self {
        assert!(
            (8_000..=384_000).contains(&sample_rate_hz),
            "unsupported sample rate: {sample_rate_hz}"
        );
        let sr = sample_rate_hz as f32;
        let norm = sanitize_unit(initial_norm);
        let smooth_alpha = 1.0 - (-1.0 / (CUTOFF_SMOOTH_TAU_SECS * sr)).exp();
        assert!(
            smooth_alpha > 0.0 && smooth_alpha <= 1.0,
            "invalid smoothing alpha: {smooth_alpha}"
        );

        let cutoff_hz = norm_to_cutoff_hz(norm, sr);
        let coeffs = BiquadCoeffs::low_pass(sr, cutoff_hz, BUTTERWORTH_Q);

        Self {
            sample_rate_hz: sr,
            smooth_alpha,
            target_norm: norm,
            current_norm: norm,
            applied_norm: norm,
            stride_counter: 0,
            coeffs,
            s1_l: 0.0,
            s2_l: 0.0,
            s1_r: 0.0,
            s2_r: 0.0,
        }
    }

    #[inline]
    pub fn set_cutoff_norm(&mut self, cutoff_norm: f32) {
        self.target_norm = sanitize_unit(cutoff_norm);
    }

    #[inline]
    pub fn target_cutoff_norm(&self) -> f32 {
        self.target_norm
    }

    #[inline]
    pub fn reset_state(&mut self) {
        self.s1_l = 0.0;
        self.s2_l = 0.0;
        self.s1_r = 0.0;
        self.s2_r = 0.0;
    }

    #[inline]
    pub fn process_frame(&mut self, left: f32, right: f32) -> (f32, f32) {
        self.current_norm += self.smooth_alpha * (self.target_norm - self.current_norm);
        self.stride_counter = self.stride_counter.wrapping_add(1);

        if (self.stride_counter & (COEFF_UPDATE_STRIDE - 1)) == 0
            && (self.current_norm - self.applied_norm).abs() > 1.0e-5
        {
            let fc = norm_to_cutoff_hz(self.current_norm, self.sample_rate_hz);
            self.coeffs = BiquadCoeffs::low_pass(self.sample_rate_hz, fc, BUTTERWORTH_Q);
            self.applied_norm = self.current_norm;
        }

        let c = self.coeffs;

        let out_l = c.b0 * left + self.s1_l;
        let next_s1_l = c.b1 * left - c.a1 * out_l + self.s2_l;
        let next_s2_l = c.b2 * left - c.a2 * out_l;

        let out_r = c.b0 * right + self.s1_r;
        let next_s1_r = c.b1 * right - c.a1 * out_r + self.s2_r;
        let next_s2_r = c.b2 * right - c.a2 * out_r;

        self.s1_l = flush_denormal(next_s1_l);
        self.s2_l = flush_denormal(next_s2_l);
        self.s1_r = flush_denormal(next_s1_r);
        self.s2_r = flush_denormal(next_s2_r);

        (out_l, out_r)
    }
}

/// Clean stereo-linked envelope-following peak limiter (~1.5 ms attack, ~100 ms release, `0.88` ceiling).
/// Applies pure linear gain reduction (zero static waveshaping / tanh intermodulation fuzz).
#[derive(Clone, Debug)]
pub struct StereoPeakLimiter {
    attack_alpha: f32,
    release_alpha: f32,
    env_peak: f32,
    current_gain: f32,
}

impl StereoPeakLimiter {
    pub fn new(sample_rate_hz: u32) -> Self {
        assert!(
            (8_000..=384_000).contains(&sample_rate_hz),
            "unsupported sample rate: {sample_rate_hz}"
        );
        let sr = sample_rate_hz as f32;
        let attack_alpha = 1.0 - (-1.0 / (LIMITER_ATTACK_SECS * sr)).exp();
        let release_alpha = 1.0 - (-1.0 / (LIMITER_RELEASE_SECS * sr)).exp();
        assert!(attack_alpha > release_alpha && release_alpha > 0.0);

        Self {
            attack_alpha,
            release_alpha,
            env_peak: 0.0,
            current_gain: 1.0,
        }
    }

    #[inline]
    pub fn reset_state(&mut self) {
        self.env_peak = 0.0;
        self.current_gain = 1.0;
    }

    #[inline]
    pub fn process_frame(&mut self, left: f32, right: f32) -> (f32, f32) {
        let clean_l = if left.is_finite() { left } else { 0.0 };
        let clean_r = if right.is_finite() { right } else { 0.0 };
        let link_peak = clean_l.abs().max(clean_r.abs());

        if link_peak > self.env_peak {
            self.env_peak += self.attack_alpha * (link_peak - self.env_peak);
        } else {
            self.env_peak += self.release_alpha * (link_peak - self.env_peak);
        }
        self.env_peak = flush_denormal(self.env_peak);

        let target_gain = if self.env_peak > LIMITER_CEILING {
            LIMITER_CEILING / self.env_peak
        } else {
            1.0
        };

        if target_gain < self.current_gain {
            self.current_gain += self.attack_alpha * (target_gain - self.current_gain);
        } else {
            self.current_gain += self.release_alpha * (target_gain - self.current_gain);
        }

        // Guard instantaneous sub-1.5ms spikes with stereo-linked linear gain latch
        // so output never exceeds +/-LIMITER_CEILING while recovering smoothly over 100 ms.
        if link_peak * self.current_gain > LIMITER_CEILING && link_peak > 1.0e-9 {
            self.current_gain = LIMITER_CEILING / link_peak;
            self.env_peak = self.env_peak.max(link_peak);
        }

        let g = self.current_gain;
        (
            (clean_l * g).clamp(-LIMITER_CEILING, LIMITER_CEILING),
            (clean_r * g).clamp(-LIMITER_CEILING, LIMITER_CEILING),
        )
    }
}

/// Map normalized `0.0..=1.0` exponentially across `250 Hz ..= 4500 Hz`.
#[inline]
pub fn norm_to_cutoff_hz(norm: f32, sample_rate_hz: f32) -> f32 {
    let u = sanitize_unit(norm);
    let ratio = MAX_CUTOFF_HZ / MIN_CUTOFF_HZ; // 18.0
    let raw_hz = MIN_CUTOFF_HZ * ratio.powf(u);
    raw_hz.min(0.45 * sample_rate_hz)
}

#[inline]
pub fn sanitize_unit(value: f32) -> f32 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn flush_denormal(x: f32) -> f32 {
    if x.abs() < DENORMAL_EPSILON {
        0.0
    } else {
        x
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cutoff_mapping_spans_250hz_to_4500hz_monotonically() {
        let sr = 48_000.0;
        let f_min = norm_to_cutoff_hz(0.0, sr);
        let f_mid = norm_to_cutoff_hz(0.5, sr);
        let f_max = norm_to_cutoff_hz(1.0, sr);

        assert!((f_min - 250.0).abs() < 0.01);
        assert!((f_max - 4_500.0).abs() < 0.1);
        // Geometric midpoint sqrt(250 * 4500) ~= 1060.66 Hz
        assert!(f_mid > 1_040.0 && f_mid < 1_080.0);
    }

    #[test]
    fn high_pass_removes_sub_bass_and_low_pass_tames_fizz() {
        let sr = 48_000u32;
        let frames = 4_800usize;

        let mut hpf = StereoBiquadHighPass::new(sr, HIGH_PASS_CUTOFF_HZ);
        let mut sub_rms = 0.0f32;
        let mut mid_rms = 0.0f32;
        for n in 0..frames {
            let sub = (TAU * 35.0 * (n as f32) / (sr as f32)).sin() * 0.5;
            let (ys, _) = hpf.process_frame(sub, sub);
            if n >= 1_200 {
                sub_rms += ys * ys;
            }
        }
        hpf.reset_state();
        for n in 0..frames {
            let mid = (TAU * 440.0 * (n as f32) / (sr as f32)).sin() * 0.5;
            let (ym, _) = hpf.process_frame(mid, mid);
            if n >= 1_200 {
                mid_rms += ym * ym;
            }
        }
        sub_rms = (sub_rms / 3_600.0).sqrt();
        mid_rms = (mid_rms / 3_600.0).sqrt();
        assert!(sub_rms < mid_rms * 0.25, "85 Hz HPF should attenuate 35 Hz rumble");

        let mut closed = StereoBiquadLowPass::new(sr, 0.0);
        let mut open = StereoBiquadLowPass::new(sr, 1.0);
        let mut rms_closed = 0.0f32;
        let mut rms_open = 0.0f32;
        for n in 0..frames {
            let x = (TAU * 3_200.0 * (n as f32) / (sr as f32)).sin() * 0.5;
            let (yc, _) = closed.process_frame(x, x);
            let (yo, _) = open.process_frame(x, x);
            if n >= 1_200 {
                rms_closed += yc * yc;
                rms_open += yo * yo;
            }
        }
        rms_closed = (rms_closed / 3_600.0).sqrt();
        rms_open = (rms_open / 3_600.0).sqrt();
        assert!(rms_closed < rms_open * 0.05);
    }

    #[test]
    fn peak_limiter_transparently_bounds_peaks_within_ceiling() {
        let mut lim = StereoPeakLimiter::new(48_000);
        // Below ceiling: unity gain
        let (yl, yr) = lim.process_frame(0.5, -0.4);
        assert!((yl - 0.5).abs() < 1e-6);
        assert!((yr + 0.4).abs() < 1e-6);

        // Hot burst: strictly bounded by LIMITER_CEILING (0.88) while keeping L/R ratio intact
        for _ in 0..2_000 {
            let (hl, hr) = lim.process_frame(1.40, -0.70);
            assert!(hl.abs() <= LIMITER_CEILING + 1e-6);
            assert!(hr.abs() <= LIMITER_CEILING + 1e-6);
            assert!((hl.abs() - 2.0 * hr.abs()).abs() < 1e-4);
        }
    }
}
