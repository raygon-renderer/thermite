//! Reverb and response metrics in plain f64, independent of the kernels they judge.
//!
//! Everything takes an impulse response (or any signal) as a slice of samples:
//! Schroeder's energy decay curve and the ISO 3382-1 decay times from it, Abel and
//! Huang's normalized echo density, interchannel coherence, and energy. Band-limited
//! decay times split the response with Butterworth filters computed here, not with the
//! crate's own filters.

use alloc::vec::Vec;
use thermite::prelude::*;

/// `erfc(1 / sqrt(2))`, the fraction of a Gaussian beyond one standard deviation
/// (mpmath, 30 digits: 0.317310507862914102829534908736).
const ERFC_INV_SQRT2: f64 = 0.317_310_507_862_914_1;

/// Total energy, `sum h^2`.
#[thermite::no_panic]
pub fn energy(h: &[f64]) -> f64 {
    h.iter().map(|v| v * v).sum()
}

/// Schroeder's energy decay curve (backward integration, JASA 37:409, 1965) in dB
/// relative to the total: `EDC(t) = 10 log10(sum_{tau >= t} h(tau)^2 / sum h^2)`.
pub fn edc_db(h: &[f64]) -> Vec<f64> {
    let mut out = alloc::vec![0.0; h.len()];
    let mut acc = 0.0;
    for i in (0..h.len()).rev() {
        acc += h[i] * h[i];
        out[i] = acc;
    }
    let total = out.first().copied().unwrap_or(0.0);
    for v in &mut out {
        *v = if total > 0.0 && *v > 0.0 {
            10.0 * (*v / total).scalar_log10()
        } else {
            f64::NEG_INFINITY
        };
    }
    out
}

/// Decay time to -60 dB from a least-squares line through the EDC between `start_db` and
/// `end_db` (both negative, `start_db > end_db`), or `None` if the EDC never reaches
/// `end_db` or the fit has no slope.
#[thermite::no_panic]
pub fn decay_time(edc_db: &[f64], sample_rate: f64, start_db: f64, end_db: f64) -> Option<f64> {
    let first = edc_db.iter().position(|&d| d <= start_db)?;
    let last = edc_db.iter().position(|&d| d <= end_db)?;
    if last <= first + 1 {
        return None;
    }
    let n = (last - first + 1) as f64;
    let (mut sx, mut sy, mut sxx, mut sxy) = (0.0, 0.0, 0.0, 0.0);
    for (k, &d) in edc_db[first..=last].iter().enumerate() {
        let x = (first + k) as f64 / sample_rate;
        sx += x;
        sy += d;
        sxx += x * x;
        sxy += x * d;
    }
    let slope = (n * sxy - sx * sy) / (n * sxx - sx * sx);
    (slope < 0.0).then(|| -60.0 / slope)
}

/// T20: decay time fitted over -5...-25 dB.
pub fn t20(h: &[f64], sample_rate: f64) -> Option<f64> {
    decay_time(&edc_db(h), sample_rate, -5.0, -25.0)
}

/// T30 (ISO 3382-1): the time to fall 60 dB, extrapolated from a line fitted to the
/// Schroeder curve over -5...-35 dB (skipping the direct sound, staying above the
/// noise floor). [`band_t30`] is the per-octave form room measurements report.
pub fn t30(h: &[f64], sample_rate: f64) -> Option<f64> {
    decay_time(&edc_db(h), sample_rate, -5.0, -35.0)
}

/// Early decay time: fitted over 0...-10 dB.
pub fn edt(h: &[f64], sample_rate: f64) -> Option<f64> {
    decay_time(&edc_db(h), sample_rate, 0.0, -10.0)
}

/// A second-order section in f64, `y = b0 x + b1 x1 + b2 x2 - a1 y1 - a2 y2`.
#[derive(Clone, Copy)]
struct Section {
    b: [f64; 3],
    a: [f64; 2],
}

#[thermite::no_panic_all]
impl Section {
    /// Butterworth (Q = 1/sqrt 2) lowpass or highpass at `f` Hz, bilinear with prewarp.
    fn butterworth(sample_rate: f64, f: f64, high: bool) -> Self {
        let w = core::f64::consts::TAU * f / sample_rate;
        let (sin, cos) = w.scalar_sin_cos();
        let alpha = sin / core::f64::consts::SQRT_2;
        let a0 = 1.0 + alpha;
        let b = if high {
            [(1.0 + cos) / 2.0, -(1.0 + cos), (1.0 + cos) / 2.0]
        } else {
            [(1.0 - cos) / 2.0, 1.0 - cos, (1.0 - cos) / 2.0]
        };
        Self {
            b: b.map(|v| v / a0),
            a: [-2.0 * cos / a0, (1.0 - alpha) / a0],
        }
    }

    fn run(&self, x: &mut [f64]) {
        let (mut x1, mut x2, mut y1, mut y2) = (0.0, 0.0, 0.0, 0.0);
        for v in x {
            let y = self.b[0] * *v + self.b[1] * x1 + self.b[2] * x2 - self.a[0] * y1 - self.a[1] * y2;
            (x2, x1, y2, y1) = (x1, *v, y1, y);
            *v = y;
        }
    }

    /// `|H(e^jw)|^2` at `w` radians per sample.
    fn power(&self, w: f64) -> f64 {
        let (s1, c1) = w.scalar_sin_cos();
        let (s2, c2) = (2.0 * w).scalar_sin_cos();
        let (nr, ni) = (
            self.b[0] + self.b[1] * c1 + self.b[2] * c2,
            self.b[1] * s1 + self.b[2] * s2,
        );
        let (dr, di) = (1.0 + self.a[0] * c1 + self.a[1] * c2, self.a[0] * s1 + self.a[1] * s2);
        (nr * nr + ni * ni) / (dr * dr + di * di)
    }
}

/// `h` band-limited to `lo...hi` Hz by two cascaded Butterworth sections at each edge
/// (fourth order per edge, `lo = 0` or `hi >= sample_rate / 2` skips that edge).
pub fn band(h: &[f64], sample_rate: f64, lo: f64, hi: f64) -> Vec<f64> {
    band_sharp(h, sample_rate, lo, hi, 2)
}

/// [`band`] with `sections` cascaded Butterworth sections at each edge (order `2
/// sections` per edge, skirts of `12 sections` dB per octave): sharper bands separate a
/// band's own decay from its neighbours', at the cost of longer filter ringing.
pub fn band_sharp(h: &[f64], sample_rate: f64, lo: f64, hi: f64, sections: usize) -> Vec<f64> {
    let mut x = h.to_vec();
    for _ in 0..sections {
        if lo > 0.0 {
            Section::butterworth(sample_rate, lo, true).run(&mut x);
        }
        if hi < sample_rate / 2.0 {
            Section::butterworth(sample_rate, hi, false).run(&mut x);
        }
    }
    x
}

/// Power response at `f` Hz of the [`band_sharp`] filter.
#[thermite::no_panic]
pub fn band_power(sample_rate: f64, lo: f64, hi: f64, sections: usize, f: f64) -> f64 {
    let w = core::f64::consts::TAU * f / sample_rate;
    let mut p = 1.0;
    if lo > 0.0 {
        p *= Section::butterworth(sample_rate, lo, true).power(w);
    }
    if hi < sample_rate / 2.0 {
        p *= Section::butterworth(sample_rate, hi, false).power(w);
    }
    let mut out = 1.0;
    for _ in 0..sections {
        out *= p;
    }
    out
}

/// T30 of `h` within `lo...hi` Hz ([`band`], then [`t30`]). The band filters ring a
/// little, so very short decays (a few band periods) read long.
pub fn band_t30(h: &[f64], sample_rate: f64, lo: f64, hi: f64) -> Option<f64> {
    t30(&band(h, sample_rate, lo, hi), sample_rate)
}

/// The T30 a [`band_sharp`] measurement reads from a response whose energy density is
/// flat at onset and decays 60 dB in `t60(f)` seconds at `f` Hz.
///
/// A band holds many decay rates, so its Schroeder curve is a sum of exponentials, not
/// one: with filter power `|H(f)|^2`,
///
/// ```math
/// \mathrm{EDC}(t) \propto \int_0^{f_s/2} |H(f)|^2 \, T_{60}(f) \, e^{-t \ln(10^6) / T_{60}(f)} \, df,
/// ```
///
/// and the -5...-35 dB fit leans toward the slowest decays in the band (and, through the
/// skirts, beside it). This is the band T30 a decay curve `t60(f)` should produce, to
/// compare a measured band T30 against without the band integration as an error.
/// Integrated on a log grid of 64 points per octave from `lo / 16` to `16 hi` (capped at
/// Nyquist), where the skirts are at least `48 sections` dB down.
pub fn predicted_band_t30(
    t60: impl Fn(f64) -> f64,
    sample_rate: f64,
    lo: f64,
    hi: f64,
    sections: usize,
) -> Option<f64> {
    const PER_OCTAVE: usize = 64;
    let lo_f = if lo > 0.0 { lo / 16.0 } else { hi / 1024.0 };
    let hi_f = (hi * 16.0).min(0.5 * sample_rate);
    let n = ((hi_f / lo_f).scalar_log2() * PER_OCTAVE as f64) as usize + 2;
    let step = (hi_f / lo_f).scalar_ln() / (n - 1) as f64;
    // Per point: weight |H|^2 T60 df (df = f dlnf) and decay rate ln(10^6) / T60.
    let ln_1e6 = 6.0 * core::f64::consts::LN_10;
    let mut pts: Vec<(f64, f64)> = Vec::with_capacity(n);
    let mut peak = 0.0f64;
    for k in 0..n {
        let f = lo_f * (step * k as f64).scalar_exp();
        let t = t60(f);
        let w = band_power(sample_rate, lo, hi, sections, f) * t * f;
        peak = peak.max(w);
        pts.push((w, ln_1e6 / t));
    }
    // Long enough for every point within 40 dB of the peak weight to pass -35 dB.
    let slowest = pts
        .iter()
        .filter(|p| p.0 > 1e-4 * peak)
        .fold(f64::MAX, |m, p| m.min(p.1));
    let len = 1024;
    let dt = 2.0 * 35.0 * core::f64::consts::LN_10 / 10.0 / slowest / len as f64;
    let mut edc = alloc::vec![0.0; len];
    for (i, e) in edc.iter_mut().enumerate() {
        let t = i as f64 * dt;
        *e = pts.iter().map(|&(w, r)| w * (-r * t).scalar_exp()).sum();
    }
    let total = edc[0];
    for e in &mut edc {
        *e = 10.0 * (*e / total).scalar_log10();
    }
    decay_time(&edc, 1.0 / dt, -5.0, -35.0)
}

/// Abel and Huang's normalized echo density (AES 121st Convention, 2006), per sample:
/// the fraction of samples in a Hann window of `window_seconds` lying beyond the
/// window's RMS, normalized by the Gaussian fraction `erfc(1 / sqrt 2)`. About 1 for a
/// dense diffuse tail, near 0 for sparse early echoes.
pub fn echo_density(h: &[f64], sample_rate: f64, window_seconds: f64) -> Vec<f64> {
    let len = ((window_seconds * sample_rate) as usize).max(3) | 1;
    let half = len / 2;
    let w: Vec<f64> = (0..len)
        .map(|k| 0.5 - 0.5 * (core::f64::consts::TAU * (k as f64 + 0.5) / len as f64).scalar_cos())
        .collect();
    let wsum: f64 = w.iter().sum();
    let mut out = alloc::vec![0.0; h.len()];
    for (n, o) in out.iter_mut().enumerate() {
        let (mut sigma2, mut count) = (0.0, 0.0);
        let at = |k: usize| (n + k).checked_sub(half).and_then(|i| h.get(i)).copied().unwrap_or(0.0);
        for k in 0..len {
            sigma2 += w[k] * at(k) * at(k);
        }
        let sigma = (sigma2 / wsum).scalar_sqrt();
        for k in 0..len {
            if at(k).abs() > sigma {
                count += w[k];
            }
        }
        *o = count / wsum / ERFC_INV_SQRT2;
    }
    out
}

/// Interchannel coherence: the largest normalized cross-correlation between `a` and `b`
/// within `max_lag_seconds` either way (1 for identical, about 0 for independent).
#[thermite::no_panic]
pub fn coherence(a: &[f64], b: &[f64], sample_rate: f64, max_lag_seconds: f64) -> f64 {
    let max_lag = (max_lag_seconds * sample_rate) as isize;
    let norm = (energy(a) * energy(b)).scalar_sqrt();
    if norm == 0.0 {
        return 0.0;
    }
    let n = a.len().min(b.len()) as isize;
    let mut best = 0.0f64;
    for lag in -max_lag..=max_lag {
        let mut acc = 0.0;
        for i in 0..n {
            let j = i + lag;
            if (0..n).contains(&j) {
                acc += a[i as usize] * b[j as usize];
            }
        }
        best = best.max((acc / norm).abs());
    }
    best
}
