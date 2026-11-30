use std::f32::consts::TAU;

/// Minimum cutoff frequency (Hz) when wrist-tilt filter control is `0.0`.
pub const MIN_CUTOFF_HZ: f32 = 250.0;
/// Maximum cutoff frequency (Hz) when wrist-tilt filter control is `1.0`.
pub const MAX_CUTOFF_HZ: f32 = 6_000.0;
/// Gentle musical Q (slightly above Butterworth 0.7071 for warm body without harsh resonance).
const FILTER_Q: f32 = 0.75;
/// One-pole smoothing time constant (seconds) for normalized cutoff control.
const CUTOFF_SMOOTH_TAU_SECS: f32 = 0.020;
/// Recompute biquad trig coefficients every N samples while smoothing continuously.
const COEFF_UPDATE_STRIDE: u32 = 16;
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

        // Jury stability criterion for 2nd-order discrete-time IIR poles inside unit circle.
        assert!(a2.abs() < 1.0, "unstable biquad pole a2={a2}");
        assert!(
            (1.0 + a1 + a2) > 0.0 && (1.0 - a1 + a2) > 0.0,
            "unstable biquad denominator a1={a1}, a2={a2}"
        );

        Self { b0, b1, b2, a1, a2 }
    }
}

/// Lightweight, zero-allocation stereo Transposed Direct Form II (TDF-II) low-pass biquad.
///
/// Maps normalized control `0.0..=1.0` logarithmically across `250 Hz ..= 6000 Hz`
/// with per-sample one-pole parameter smoothing to prevent zipper noise.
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
        let coeffs = BiquadCoeffs::low_pass(sr, cutoff_hz, FILTER_Q);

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

    /// Set target normalized cutoff (`0.0..=1.0`, clamped and NaN-safe).
    #[inline]
    pub fn set_cutoff_norm(&mut self, cutoff_norm: f32) {
        self.target_norm = sanitize_unit(cutoff_norm);
    }

    /// Clear delay state registers (used after panic fade reaches zero).
    #[inline]
    pub fn reset_state(&mut self) {
        self.s1_l = 0.0;
        self.s2_l = 0.0;
        self.s1_r = 0.0;
        self.s2_r = 0.0;
    }

    /// Process a stereo frame in-place with per-sample cutoff smoothing.
    #[inline]
    pub fn process_frame(&mut self, left: f32, right: f32) -> (f32, f32) {
        self.current_norm += self.smooth_alpha * (self.target_norm - self.current_norm);
        self.stride_counter = self.stride_counter.wrapping_add(1);

        if (self.stride_counter & (COEFF_UPDATE_STRIDE - 1)) == 0
            && (self.current_norm - self.applied_norm).abs() > 1.0e-5
        {
            let fc = norm_to_cutoff_hz(self.current_norm, self.sample_rate_hz);
            self.coeffs = BiquadCoeffs::low_pass(self.sample_rate_hz, fc, FILTER_Q);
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

/// Map normalized `0.0..=1.0` exponentially across `250 Hz ..= 6000 Hz`.
#[inline]
pub fn norm_to_cutoff_hz(norm: f32, sample_rate_hz: f32) -> f32 {
    let u = sanitize_unit(norm);
    let ratio = MAX_CUTOFF_HZ / MIN_CUTOFF_HZ; // 24.0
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
    fn cutoff_mapping_spans_250hz_to_6000hz_monotonically() {
        let sr = 48_000.0;
        let f_min = norm_to_cutoff_hz(0.0, sr);
        let f_mid = norm_to_cutoff_hz(0.5, sr);
        let f_max = norm_to_cutoff_hz(1.0, sr);

        assert!((f_min - 250.0).abs() < 0.01);
        assert!((f_max - 6_000.0).abs() < 0.1);
        // Geometric midpoint sqrt(250 * 6000) ~= 1224.74 Hz
        assert!(f_mid > 1_200.0 && f_mid < 1_250.0);
    }

    #[test]
    fn low_pass_attenuates_high_frequency_more_when_closed() {
        let sr = 48_000u32;
        let freq_hz = 4_000.0f32;
        let frames = 4_800usize;

        let mut closed = StereoBiquadLowPass::new(sr, 0.0); // 250 Hz
        let mut open = StereoBiquadLowPass::new(sr, 1.0); // 6000 Hz

        let mut rms_closed = 0.0f32;
        let mut rms_open = 0.0f32;

        for n in 0..frames {
            let x = (TAU * freq_hz * (n as f32) / (sr as f32)).sin() * 0.5;
            let (yc, _) = closed.process_frame(x, x);
            let (yo, _) = open.process_frame(x, x);
            if n >= 1_200 {
                rms_closed += yc * yc;
                rms_open += yo * yo;
            }
        }

        rms_closed = (rms_closed / 3_600.0).sqrt();
        rms_open = (rms_open / 3_600.0).sqrt();

        // At 4 kHz, 250 Hz 2-pole LPF attenuates by > 40 dB (< 1% of open amplitude).
        assert!(
            rms_closed < rms_open * 0.03,
            "expected strong HF attenuation: rms_closed={rms_closed}, rms_open={rms_open}"
        );
        assert!(rms_open > 0.25, "expected open filter to pass 4 kHz: rms_open={rms_open}");
    }
}
