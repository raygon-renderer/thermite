//! Init-time and offline filter design in `f64`: minimum-phase responses from a
//! magnitude by the real cepstrum, Welch power spectra, filters that shape white noise
//! to a measured spectrum (run one per voice with [`LaneFir`](crate::filter::LaneFir)).

use alloc::vec;
use alloc::vec::Vec;

use thermite::math::ScalarMath;

use crate::conv::FftBackend;

/// The minimum-phase spectrum with log magnitude `log_mag` (`ln |H|`, `fft.len() / 2 + 1`
/// bins) into `re`, `im`, by the real cepstrum: the inverse transform of `ln |H|`,
/// folded onto positive quefrencies (doubled, the negative half zeroed), transformed
/// back as `ln |H| + i phase` and exponentiated (Oppenheim and Schafer, "Discrete-Time
/// Signal Processing", homomorphic minimum-phase construction). `zero` is `bins` zeros,
/// `ceps` is `fft.len()` scratch. Aliasing of the cepstrum is negligible when the
/// transform is several times longer than the response.
pub fn minimum_phase_spectrum(
    fft: &mut impl FftBackend<f64>,
    log_mag: &[f64],
    zero: &[f64],
    ceps: &mut [f64],
    re: &mut [f64],
    im: &mut [f64],
) {
    let n = fft.len();
    fft.inverse(log_mag, zero, ceps);
    // Unnormalized inverse: divide by `n`. Fold negative quefrencies onto positive.
    let scale = 1.0 / n as f64;
    ceps[0] *= scale;
    for v in &mut ceps[1..n / 2] {
        *v *= 2.0 * scale;
    }
    ceps[n / 2] *= scale;
    ceps[n / 2 + 1..].fill(0.0);
    fft.forward(ceps, re, im);
    for k in 0..re.len() {
        let (s, c) = im[k].scalar_sin_cos();
        let m = re[k].scalar_exp();
        (re[k], im[k]) = (m * c, m * s);
    }
}

/// The minimum-phase impulse response (`fft.len()` samples into `out`) with magnitude
/// `exp(log_mag)` per bin (`fft.len() / 2 + 1` bins).
///
/// # Panics
///
/// If the lengths do not match the transform.
pub fn minimum_phase(fft: &mut impl FftBackend<f64>, log_mag: &[f64], out: &mut [f64]) {
    let n = fft.len();
    let bins = n / 2 + 1;
    assert!(
        log_mag.len() == bins && out.len() == n,
        "lengths must match the transform"
    );
    let zero = vec![0.0; bins];
    let mut ceps = vec![0.0; n];
    let (mut re, mut im) = (vec![0.0; bins], vec![0.0; bins]);
    minimum_phase_spectrum(fft, log_mag, &zero, &mut ceps, &mut re, &mut im);
    fft.inverse(&re, &im, out);
    let scale = 1.0 / n as f64;
    for v in out.iter_mut() {
        *v *= scale;
    }
}

/// Fractional-octave smoothing of a power spectrum on evenly spaced bins from DC (bin
/// `k` at `k` times the spacing): each bin above DC becomes the mean power over the bins
/// within `fraction / 2` octave on either side of it (third-octave: `fraction = 1 / 3`).
/// DC is kept as is.
pub fn octave_smooth(power: &[f64], fraction: f64) -> Vec<f64> {
    let bins = power.len();
    // Prefix sums: the mean over bins `a..b` is `(s[b] - s[a]) / (b - a)`.
    let mut s = vec![0.0; bins + 1];
    for (k, p) in power.iter().enumerate() {
        s[k + 1] = s[k] + p;
    }
    let half = (0.5 * fraction * core::f64::consts::LN_2).scalar_exp();
    let mut out = vec![0.0; bins];
    out[0] = power[0];
    for (k, o) in out.iter_mut().enumerate().skip(1) {
        let a = ((k as f64 / half).ceil() as usize).max(1);
        let b = (((k as f64 * half).floor() as usize) + 1).min(bins);
        let (a, b) = (a.min(k), b.max(k + 1));
        *o = (s[b] - s[a]) / (b - a) as f64;
    }
    out
}

/// Welch's power spectrum of `x` into `psd` (`fft.len() / 2 + 1` bins): Hann-windowed
/// segments of `n = fft.len()` samples at hop `n / 2`, each bin the mean of `|X_k|^2 /
/// sum(w^2)` (P. Welch, IEEE Trans. Audio Electroacoust. 15(2), 1967). With this scaling
/// white noise of variance `s^2` reads `s^2` in every bin, and per segment Parseval
/// gives `sum_k c_k psd_k / n = sum (w x)^2 / sum w^2` (`c_k` = 1 at DC and Nyquist, 2
/// between). Returns the number of segments (0 if `x` is shorter than `n`, and `psd`
/// is then zero).
pub fn welch_psd(x: &[f64], fft: &mut impl FftBackend<f64>, psd: &mut [f64]) -> usize {
    let n = fft.len();
    let bins = n / 2 + 1;
    assert_eq!(psd.len(), bins, "psd must have fft.len() / 2 + 1 bins");
    psd.fill(0.0);
    let mut w = vec![0.0; n];
    let mut w2 = 0.0;
    for (i, v) in w.iter_mut().enumerate() {
        // Periodic Hann: overlap-adds to a constant at hop n / 2.
        *v = 0.5 - 0.5 * (2.0 * core::f64::consts::PI * i as f64 / n as f64).scalar_cos();
        w2 += *v * *v;
    }
    let (mut seg, mut re, mut im) = (vec![0.0; n], vec![0.0; bins], vec![0.0; bins]);
    let mut count = 0;
    let mut start = 0;
    while start + n <= x.len() {
        for i in 0..n {
            seg[i] = w[i] * x[start + i];
        }
        fft.forward(&seg, &mut re, &mut im);
        for k in 0..bins {
            psd[k] += re[k] * re[k] + im[k] * im[k];
        }
        count += 1;
        start += n / 2;
    }
    if count > 0 {
        let s = 1.0 / (count as f64 * w2);
        for v in psd.iter_mut() {
            *v *= s;
        }
    }
    count
}

/// A minimum-phase FIR of `out.len()` taps whose power response is `psd` (per bin of
/// `fft`, `fft.len() / 2 + 1` bins, Welch-scaled as [`welch_psd`]): unit-variance white
/// noise through it has that spectrum. Bins are floored 100 dB below the peak. The taps
/// are the first `out.len()` samples of the minimum-phase response, faded out over the
/// last quarter with a half Hann window.
///
/// # Panics
///
/// If `psd` does not match the transform or `out` is longer than it.
pub fn fir_from_psd(fft: &mut impl FftBackend<f64>, psd: &[f64], out: &mut [f64]) {
    let n = fft.len();
    assert!(psd.len() == n / 2 + 1 && out.len() <= n, "psd must match the transform");
    let peak = psd.iter().fold(0.0f64, |m, &v| m.max(v));
    let floor = (peak * 1e-10).max(f64::MIN_POSITIVE);
    let log: Vec<f64> = psd.iter().map(|&p| 0.5 * p.max(floor).scalar_ln()).collect();
    let mut h = vec![0.0; n];
    minimum_phase(fft, &log, &mut h);
    let len = out.len();
    let fade = len / 4;
    for t in 0..len {
        let mut w = 1.0;
        if fade > 0 && t >= len - fade {
            let u = (t - (len - fade)) as f64 / fade as f64;
            w = 0.5 * (1.0 + (core::f64::consts::PI * u).scalar_cos());
        }
        out[t] = h[t] * w;
    }
}
