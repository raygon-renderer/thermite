//! Averaged spectra of one signal: periodogram, Welch, cross spectral density, coherence,
//! spectrogram, plus the short-time Fourier transform with its exact inverse. Conventions
//! match `scipy.signal` (P. Welch, "The use of fast Fourier transform for the estimation of
//! power spectra", IEEE Trans. Audio Electroacoust. 15(2), 1967), except where scipy
//! is inconsistent:
//!
//! - Segments of `window.len()` samples start at 0 and step by `hop`. A trailing partial
//!   segment is dropped. Each segment is detrended, multiplied by the window and
//!   transformed with `fft` (whose length may exceed the window: zero padding).
//! - [`Scaling::Density`] divides `$|X_k|^2$` by `$f_s \sum w^2$` (a PSD, units`$^2$`/Hz),
//!   [`Scaling::Spectrum`] by `$(\sum w)^2$` (a power spectrum: a sine of amplitude `A` on a
//!   bin reads `$A^2 / 2$`). One-sided spectra double every bin but DC and (for an even
//!   transform) Nyquist.
//! - Cross spectra are `$\overline{X} Y$` (scipy's `csd`), so a `y` that lags `x` by `d`
//!   samples has phase `$-2\pi f d$`.
//! - The median average divides by the bias of the median of `$\chi^2_2$` variables,
//!   `$1 + \sum_{i=1}^{\lfloor (n-1)/2 \rfloor} (1/(2i+1) - 1/(2i))$` (B. Allen et al.,
//!   "FINDCHIRP", Phys. Rev. D 85, 2012, appendix B), exact for auto spectra of noise.

use alloc::vec;
use alloc::vec::Vec;

use thermite::math::ScalarMath;
use thermite::prelude::*;

use crate::conv::FftBackend;

/// What is removed from each segment before windowing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Detrend {
    /// Nothing.
    None,
    /// The segment's mean.
    Constant,
    /// The segment's least-squares line.
    Linear,
}

/// The units of a power spectrum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scaling {
    /// Power spectral density: `$|X|^2 / (f_s \sum w^2)$`.
    Density,
    /// Power spectrum: `$|X|^2 / (\sum w)^2$`.
    Spectrum,
}

/// How segments are combined.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Average {
    /// Arithmetic mean.
    Mean,
    /// Median (real and imaginary parts separately for cross spectra), bias-corrected.
    Median,
}

/// The segmenting and scaling shared by the estimators.
#[derive(Debug, Clone, Copy)]
pub struct Segments<'a, E> {
    /// The window, one value per segment sample (`scipy`'s default is the periodic Hann
    /// window: [`fill`](crate::window::fill) with `periodic = true`).
    pub window: &'a [E],
    /// Samples between segment starts (`nperseg - noverlap`).
    pub hop: usize,
    /// Per-segment detrending.
    pub detrend: Detrend,
    /// Units.
    pub scaling: Scaling,
    /// Combination of segments.
    pub average: Average,
    /// Sample rate (Hz): frequencies are bin `k` times `sample_rate / fft.len()`.
    pub sample_rate: E,
}

#[thermite::no_panic_all]
impl<'a, E: FloatElement + ScalarMath> Segments<'a, E> {
    /// `window`, half-overlapped, constant detrend, density, mean: scipy's `welch`
    /// defaults (given its window).
    pub fn welch(window: &'a [E], sample_rate: E) -> Self {
        Self {
            window,
            hop: (window.len() - window.len() / 2).max(1),
            detrend: Detrend::Constant,
            scaling: Scaling::Density,
            average: Average::Mean,
            sample_rate,
        }
    }

    /// Number of whole segments in `n` samples.
    // Divides by the public `hop`.
    #[may_panic]
    pub fn count(&self, n: usize) -> usize {
        let len = self.window.len();
        if n < len { 0 } else { (n - len) / self.hop + 1 }
    }

    fn scale(&self) -> E {
        match self.scaling {
            Scaling::Density => {
                let s2 = self.window.iter().fold(E::ZERO, |s, &w| w.mul_add(w, s));
                E::ONE / (self.sample_rate * s2)
            }
            Scaling::Spectrum => {
                let s = self.window.iter().fold(E::ZERO, |s, &w| s + w);
                E::ONE / (s * s)
            }
        }
    }

    /// Segment `i` of `x`, detrended and windowed, zero padded to `out.len()`.
    #[may_panic]
    fn segment(&self, x: &[E], i: usize, out: &mut [E]) {
        let len = self.window.len();
        let seg = &x[i * self.hop..][..len];
        let n = E::from_int(len as thermite::LargeInt);
        let (mut a, mut b) = (E::ZERO, E::ZERO);
        match self.detrend {
            Detrend::None => {}
            Detrend::Constant => a = seg.iter().fold(E::ZERO, |s, &v| s + v) / n,
            Detrend::Linear => {
                // x ~ a + b (t - c), c = (len - 1) / 2: centred, so a is the mean.
                let c = E::from_int((len - 1) as thermite::LargeInt) / (E::ONE + E::ONE);
                let (mut sx, mut stx, mut stt) = (E::ZERO, E::ZERO, E::ZERO);
                for (t, &v) in seg.iter().enumerate() {
                    let tc = E::from_int(t as thermite::LargeInt) - c;
                    sx = sx + v;
                    stx = tc.mul_add(v, stx);
                    stt = tc.mul_add(tc, stt);
                }
                a = sx / n;
                b = if stt > E::ZERO { stx / stt } else { E::ZERO };
                // Fold the centring into a: x - a - b (t - c) = x - (a - b c) - b t.
                a = a - b * c;
            }
        }
        for (t, (o, (&v, &w))) in out.iter_mut().zip(seg.iter().zip(self.window)).enumerate() {
            let trend = b.mul_add(E::from_int(t as thermite::LargeInt), a);
            *o = (v - trend) * w;
        }
        out[len..].fill(E::ZERO);
    }
}

/// `true` where a one-sided power bin is doubled.
#[inline(always)]
#[thermite::no_panic]
fn doubled(k: usize, nfft: usize) -> bool {
    k > 0 && !(nfft.is_multiple_of(2) && k == nfft / 2)
}

/// The median bias of `n` `$\chi^2_2$` variables.
#[thermite::no_panic]
fn median_bias<E: FloatElement>(n: usize) -> E {
    let mut b = E::ONE;
    for i in 1..=(n.saturating_sub(1)) / 2 {
        let (odd, even) = (E::from_int((2 * i + 1) as thermite::LargeInt), E::from_int((2 * i) as thermite::LargeInt));
        b = b + (E::ONE / odd - E::ONE / even);
    }
    b
}

/// The median of `v` (reordered in place).
fn median<E: FloatElement>(v: &mut [E]) -> E {
    // Total order with NaN last.
    v.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or_else(|| (a != a).cmp(&(b != b))));
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / (E::ONE + E::ONE) }
}

/// The cross spectral density of `x` and `y` (equal lengths), `$\overline{X} Y$`
/// averaged over segments, one-sided, into `re` and `im` (`fft.len() / 2 + 1` bins each).
/// Returns the number of segments (0 if the signals are shorter than the window, and
/// the outputs are then zero). With `y` the same slice as `x` this is the PSD (imaginary part
/// zero), computed with one transform per segment.
///
/// # Panics
///
/// If the lengths do not match, `hop` is zero, or the window is longer than `fft`.
pub fn csd<E: FloatElement + ScalarMath>(
    x: &[E],
    y: &[E],
    fft: &mut impl FftBackend<E>,
    seg: &Segments<E>,
    re: &mut [E],
    im: &mut [E],
) -> usize {
    csd_p::<E, crate::policy::DefaultDspPolicy>(x, y, fft, seg, re, im)
}

/// [`csd`] under policy `P`. At `Best` and `Reference` precision the per-segment spectra
/// are summed with error-free 2Sum (Neumaier compensation), so the mean-average error no
/// longer grows with the segment count (about `eps` instead of `count eps`). The
/// segments' own FFT rounding is unchanged. The median average is unaffected.
///
/// # Panics
///
/// As [`csd`].
pub fn csd_p<E: FloatElement + ScalarMath, P: thermite::math::policy::Policy>(
    x: &[E],
    y: &[E],
    fft: &mut impl FftBackend<E>,
    seg: &Segments<E>,
    re: &mut [E],
    im: &mut [E],
) -> usize {
    let comp = crate::policy::accurate::<P>();
    let nfft = fft.len();
    let bins = nfft / 2 + 1;
    assert!(x.len() == y.len(), "x and y must have the same length");
    assert!(re.len() == bins && im.len() == bins, "outputs must have fft.len() / 2 + 1 bins");
    assert!(seg.hop > 0 && !seg.window.is_empty() && seg.window.len() <= nfft, "bad segmenting");
    let same = core::ptr::eq(x, y);
    let count = seg.count(x.len());
    re.fill(E::ZERO);
    im.fill(E::ZERO);
    if count == 0 {
        return 0;
    }
    let mut buf = vec![E::ZERO; nfft];
    let (mut xr, mut xi) = (vec![E::ZERO; bins], vec![E::ZERO; bins]);
    let (mut yr, mut yi) = (vec![E::ZERO; bins], vec![E::ZERO; bins]);
    let median = seg.average == Average::Median && count > 1;
    let (mut lo_re, mut lo_im) = if comp && !median { (vec![E::ZERO; bins], vec![E::ZERO; bins]) } else { (Vec::new(), Vec::new()) };
    let (mut all_re, mut all_im) = if median {
        (vec![E::ZERO; count * bins], vec![E::ZERO; count * bins])
    } else {
        (Vec::new(), Vec::new())
    };
    for i in 0..count {
        seg.segment(x, i, &mut buf);
        fft.forward(&buf, &mut xr, &mut xi);
        if !same {
            seg.segment(y, i, &mut buf);
            fft.forward(&buf, &mut yr, &mut yi);
        }
        for k in 0..bins {
            // conj(X) Y.
            let (a, b) = (xr[k], xi[k]);
            let (c, d) = if same { (a, b) } else { (yr[k], yi[k]) };
            let (pr, pi) = (a.mul_adde(c, b * d), a.mul_adde(d, -(b * c)));
            if median {
                all_re[k * count + i] = pr;
                all_im[k * count + i] = pi;
            } else if comp {
                let (s, e) = crate::policy::two_sum_e(re[k], pr);
                (re[k], lo_re[k]) = (s, lo_re[k] + e);
                let (s, e) = crate::policy::two_sum_e(im[k], pi);
                (im[k], lo_im[k]) = (s, lo_im[k] + e);
            } else {
                re[k] = re[k] + pr;
                im[k] = im[k] + pi;
            }
        }
    }
    if comp && !median {
        for k in 0..bins {
            re[k] = re[k] + lo_re[k];
            im[k] = im[k] + lo_im[k];
        }
    }
    let scale = seg.scale();
    let (norm, bias) = if median {
        (E::ONE, median_bias::<E>(count))
    } else {
        (E::from_int(count as thermite::LargeInt), E::ONE)
    };
    for k in 0..bins {
        if median {
            re[k] = self::median(&mut all_re[k * count..][..count]);
            im[k] = if same { E::ZERO } else { self::median(&mut all_im[k * count..][..count]) };
        }
        let mut s = scale / (norm * bias);
        if doubled(k, nfft) {
            s = s + s;
        }
        re[k] = re[k] * s;
        im[k] = if same { E::ZERO } else { im[k] * s };
    }
    count
}

/// Welch's power spectrum of `x` into `psd` (`fft.len() / 2 + 1` bins, one-sided):
/// [`csd`] of `x` with itself. Returns the number of segments.
///
/// # Panics
///
/// As [`csd`].
pub fn welch<E: FloatElement + ScalarMath>(x: &[E], fft: &mut impl FftBackend<E>, seg: &Segments<E>, psd: &mut [E]) -> usize {
    welch_p::<E, crate::policy::DefaultDspPolicy>(x, fft, seg, psd)
}

/// [`welch`] under policy `P`: [`csd_p`] of `x` with itself (compensated segment mean at
/// `Best`, the median average is not compensated).
///
/// # Panics
///
/// As [`csd`].
pub fn welch_p<E: FloatElement + ScalarMath, P: thermite::math::policy::Policy>(
    x: &[E],
    fft: &mut impl FftBackend<E>,
    seg: &Segments<E>,
    psd: &mut [E],
) -> usize {
    let mut im = vec![E::ZERO; psd.len()];
    csd_p::<E, P>(x, x, fft, seg, psd, &mut im)
}

/// The periodogram of all of `x` (one segment, `window.len() == x.len()`, and `fft` may
/// be longer: zero padding), one-sided, into `psd`. As `scipy.signal.periodogram` (its
/// default window is rectangular).
///
/// # Panics
///
/// If the window length is not `x.len()`, or as [`csd`].
pub fn periodogram<E: FloatElement + ScalarMath>(
    x: &[E],
    fft: &mut impl FftBackend<E>,
    window: &[E],
    detrend: Detrend,
    scaling: Scaling,
    sample_rate: E,
    psd: &mut [E],
) {
    assert_eq!(window.len(), x.len(), "the window must cover the signal");
    let seg = Segments {
        window,
        hop: window.len(),
        detrend,
        scaling,
        average: Average::Mean,
        sample_rate,
    };
    welch(x, fft, &seg, psd);
}

/// The magnitude-squared coherence `$|P_{xy}|^2 / (P_{xx} P_{yy})$` of `x` and `y` into
/// `out` (`fft.len() / 2 + 1` bins), from one pass over the segments. It is 1 for a
/// single segment, and NaN where either signal has no power. Returns the number of
/// segments.
///
/// # Panics
///
/// As [`csd`].
pub fn coherence<E: FloatElement + ScalarMath>(
    x: &[E],
    y: &[E],
    fft: &mut impl FftBackend<E>,
    seg: &Segments<E>,
    out: &mut [E],
) -> usize {
    coherence_p::<E, crate::policy::DefaultDspPolicy>(x, y, fft, seg, out)
}

/// [`coherence`] under policy `P`: the three spectra come from [`csd_p`].
///
/// # Panics
///
/// As [`csd`].
pub fn coherence_p<E: FloatElement + ScalarMath, P: thermite::math::policy::Policy>(
    x: &[E],
    y: &[E],
    fft: &mut impl FftBackend<E>,
    seg: &Segments<E>,
    out: &mut [E],
) -> usize {
    let bins = out.len();
    let (mut pr, mut pi) = (vec![E::ZERO; bins], vec![E::ZERO; bins]);
    let (mut pxx, mut pyy) = (vec![E::ZERO; bins], vec![E::ZERO; bins]);
    let count = csd_p::<E, P>(x, y, fft, seg, &mut pr, &mut pi);
    welch_p::<E, P>(x, fft, seg, &mut pxx);
    welch_p::<E, P>(y, fft, seg, &mut pyy);
    for k in 0..bins {
        // Normalized before squaring: products of two powers leave the range early.
        let d = pxx[k].scalar_sqrt() * pyy[k].scalar_sqrt();
        let (r, i) = (pr[k] / d, pi[k] / d);
        out[k] = r.mul_adde(r, i * i);
    }
    count
}

/// The spectrogram of `x`: one scaled, one-sided power spectrum per segment (no
/// averaging), `count * (fft.len() / 2 + 1)` values, segment-major. Segment `i` is
/// centred on sample `i hop + window.len() / 2`. Returns the segment count.
///
/// # Panics
///
/// As [`csd`].
pub fn spectrogram<E: FloatElement + ScalarMath>(x: &[E], fft: &mut impl FftBackend<E>, seg: &Segments<E>) -> (usize, Vec<E>) {
    let nfft = fft.len();
    let bins = nfft / 2 + 1;
    assert!(seg.hop > 0 && !seg.window.is_empty() && seg.window.len() <= nfft, "bad segmenting");
    let count = seg.count(x.len());
    let mut out = vec![E::ZERO; count * bins];
    let mut buf = vec![E::ZERO; nfft];
    let (mut re, mut im) = (vec![E::ZERO; bins], vec![E::ZERO; bins]);
    let scale = seg.scale();
    for i in 0..count {
        seg.segment(x, i, &mut buf);
        fft.forward(&buf, &mut re, &mut im);
        for k in 0..bins {
            let s = if doubled(k, nfft) { scale + scale } else { scale };
            out[i * bins + k] = re[k].mul_adde(re[k], im[k] * im[k]) * s;
        }
    }
    (count, out)
}

/// The short-time Fourier transform of `x`: frame `i` is the transform of `x[i hop ..][..
/// window.len()]` times the window (zero padded to `fft.len()`), `fft.len() / 2 + 1`
/// complex bins, unscaled. `x` is implicitly zero outside its samples, and frames run
/// from the one ending at sample 0 to the one starting at the last sample, so every
/// sample is covered by every window position ([`istft`] inverts exactly when the
/// window satisfies [`check_nola`]). Returns (frame count, real parts, imaginary parts),
/// frame-major. Frame `i` starts at sample `i hop - (window.len() - 1)`.
///
/// # Panics
///
/// If `hop` is zero or the window is empty or longer than `fft`.
pub fn stft<E: FloatElement + ScalarMath>(
    x: &[E],
    fft: &mut impl FftBackend<E>,
    window: &[E],
    hop: usize,
) -> (usize, Vec<E>, Vec<E>) {
    let nfft = fft.len();
    let (len, bins) = (window.len(), nfft / 2 + 1);
    assert!(hop > 0 && len > 0 && len <= nfft, "bad segmenting");
    // Frame starts s_i = i hop - (len - 1), for s_i <= n - 1.
    let frames = (x.len() + len - 1).div_ceil(hop);
    let (mut re, mut im) = (vec![E::ZERO; frames * bins], vec![E::ZERO; frames * bins]);
    let mut buf = vec![E::ZERO; nfft];
    for i in 0..frames {
        let start = (i * hop) as isize - (len - 1) as isize;
        for (t, (b, &w)) in buf.iter_mut().zip(window).enumerate() {
            let j = start + t as isize;
            *b = if j >= 0 && (j as usize) < x.len() { x[j as usize] * w } else { E::ZERO };
        }
        buf[len..].fill(E::ZERO);
        fft.forward(&buf, &mut re[i * bins..][..bins], &mut im[i * bins..][..bins]);
    }
    (frames, re, im)
}

/// The inverse of [`stft`] for a signal of `n` samples: each frame's inverse transform,
/// times the window, overlap-added and divided by the overlap-added squared window (the
/// least-squares inverse, D. Griffin and J. Lim, "Signal estimation from modified
/// short-time Fourier transform", IEEE Trans. ASSP 32(2), 1984). Exact on unmodified
/// frames when [`check_nola`] holds. For modified frames it is the signal whose STFT is
/// closest to them.
///
/// # Panics
///
/// If `hop` is 0, if the window is empty or longer than the FFT, or if the frame data does
/// not match `fft`, the window and `n` (as [`stft`] made them).
pub fn istft<E: FloatElement + ScalarMath>(
    re: &[E],
    im: &[E],
    fft: &mut impl FftBackend<E>,
    window: &[E],
    hop: usize,
    n: usize,
) -> Vec<E> {
    let nfft = fft.len();
    assert!(hop > 0, "istft: hop must be positive");
    assert!(!window.is_empty() && window.len() <= nfft, "istft: window must be non-empty and no longer than the FFT");
    let (len, bins) = (window.len(), nfft / 2 + 1);
    let frames = (n + len - 1).div_ceil(hop);
    assert!(re.len() == frames * bins && im.len() == frames * bins, "frames do not match");
    let (mut out, mut norm) = (vec![E::ZERO; n], vec![E::ZERO; n]);
    let mut buf = vec![E::ZERO; nfft];
    let inv = E::ONE / E::from_int(nfft as thermite::LargeInt);
    for i in 0..frames {
        fft.inverse(&re[i * bins..][..bins], &im[i * bins..][..bins], &mut buf);
        let start = (i * hop) as isize - (len - 1) as isize;
        for (t, &w) in window.iter().enumerate() {
            let j = start + t as isize;
            if j >= 0 && (j as usize) < n {
                let j = j as usize;
                out[j] = (buf[t] * inv).mul_adde(w, out[j]);
                norm[j] = w.mul_adde(w, norm[j]);
            }
        }
    }
    for (o, &d) in out.iter_mut().zip(&norm) {
        if d > E::ZERO {
            *o = *o / d;
        }
    }
    out
}

/// The window folded onto one hop: `$\sum_i w[t + i \cdot \text{hop}]$` for `t < hop`.
fn fold<E: FloatElement>(window: &[E], hop: usize, square: bool) -> Vec<E> {
    let mut f = vec![E::ZERO; hop];
    for (t, &w) in window.iter().enumerate() {
        f[t % hop] = f[t % hop] + if square { w * w } else { w };
    }
    f
}

/// Constant overlap-add: the window's shifts by `hop` sum to a constant (within `tol`
/// relative to that sum), so plain overlap-add of windowed frames reconstructs the
/// signal times that constant. The constant must be nonzero (scipy accepts zero).
///
/// # Panics
///
/// If `hop` is zero.
pub fn check_cola<E: FloatElement>(window: &[E], hop: usize, tol: E) -> bool {
    assert!(hop > 0, "hop must be nonzero");
    let f = fold(window, hop, false);
    let (lo, hi) = f.iter().fold((f[0], f[0]), |(lo, hi), &v| (if v < lo { v } else { lo }, if v > hi { v } else { hi }));
    let scale = if -lo > hi { -lo } else { hi };
    scale > E::ZERO && hi - lo <= tol * scale
}

/// Nonzero overlap-add: the squared window's shifts by `hop` stay above `tol` relative to
/// their largest sum everywhere, the condition for [`istft`] to invert.
///
/// # Panics
///
/// If `hop` is zero.
pub fn check_nola<E: FloatElement>(window: &[E], hop: usize, tol: E) -> bool {
    assert!(hop > 0, "hop must be nonzero");
    let f = fold(window, hop, true);
    let hi = f.iter().fold(E::ZERO, |m, &v| if v > m { v } else { m });
    hi > E::ZERO && f.iter().all(|&v| v > tol * hi)
}
