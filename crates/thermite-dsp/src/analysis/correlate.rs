//! FFT correlation and time-delay estimation by generalized cross-correlation.
//!
//! [`Correlator`] computes linear auto- and cross-correlations through one real FFT
//! length, with `scipy.signal.correlate`'s `full` / `same` / `valid` output windows
//! ([`CorrelationMode`]) and the usual normalizations ([`CorrelationScaling`]).
//!
//! [`Gcc`] estimates the delay between two sensors by the generalized cross-correlation
//! of C. H. Knapp and G. C. Carter, "The generalized correlation method for estimation of
//! time delay" (IEEE Trans. Acoust., Speech, Signal Process. 24(4), 1976): the averaged
//! cross spectrum of framed signals, weighted by a frequency function `$\psi(f)$`
//! ([`GccWeighting`]: plain, Roth, SCOT, PHAT, PHAT-beta, Hannan-Thomson maximum
//! likelihood, Eckart), transformed back to a correlation over lag, whose argmax is the
//! delay. The inverse transform may be longer than the forward one (a zero-padded
//! spectrum: the correlation sampled at a fraction of a sample), and the peak is refined
//! by a three-point fit or by maximizing the band-limited correlation itself
//! ([`PeakInterpolation`]).
//!
//! Sign convention: when `x2` is `x1` delayed by `D` samples (`$x_2[n] = x_1[n - D]$`),
//! the correlation `$\sum_n x_1[n]\, x_2[n + \tau]$` peaks at `$\tau = +D$`. In the
//! frequency domain this is the cross spectrum `$\overline{X_1} X_2$` with an inverse
//! transform of kernel `$e^{+2\pi i k \tau / L}$`. (The paper writes its model with `x2`
//! leading, `$x_2(t) = s(t + D)$`, and `$G_{12} = E[X_1 \overline{X_2}]$`. Both give a peak
//! at `+D` for their own model.)

use alloc::vec;
use alloc::vec::Vec;

use thermite::math::ScalarMath;
use thermite::prelude::*;

use crate::conv::FftBackend;

#[inline(always)]
#[thermite::no_panic]
fn abs<E: FloatElement>(x: E) -> E {
    if x < E::ZERO { -x } else { x }
}

#[inline(always)]
#[thermite::no_panic]
fn from_usize<E: FloatElement>(n: usize) -> E {
    E::from_int(n as thermite::LargeInt)
}

/// Which lags of a linear correlation of `x` (length `m`) with `y` (length `n`) to keep,
/// as `scipy.signal.correlate`'s `mode`.
///
/// Output `i` is lag `first_lag + i` of `$z[\ell] = \sum_j x[j + \ell]\, y[j]$`, whose
/// support is `$-(n - 1) \le \ell \le m - 1$`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CorrelationMode {
    /// Every lag with an overlap: `m + n - 1` outputs from lag `-(n - 1)`.
    Full,
    /// `m` outputs centred in the full ones, from lag `-(n - 1) + (n - 1) / 2`.
    Same,
    /// Only lags where the shorter input lies wholly inside the longer: `|m - n| + 1`
    /// outputs from lag `min(m, n) - n`.
    Valid,
}

impl CorrelationMode {
    /// Number of outputs for inputs of lengths `m` (`x`) and `n` (`y`).
    pub const fn len(self, m: usize, n: usize) -> usize {
        match self {
            Self::Full => m + n - 1,
            Self::Same => m,
            Self::Valid => m.abs_diff(n) + 1,
        }
    }

    /// Lag of the first output for inputs of lengths `m` and `n`.
    pub const fn first_lag(self, m: usize, n: usize) -> isize {
        let full = -(n as isize - 1);
        match self {
            Self::Full => full,
            Self::Same => full + ((n - 1) / 2) as isize,
            Self::Valid => full + (if m < n { m } else { n }) as isize - 1,
        }
    }
}

/// Normalization of a correlation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CorrelationScaling {
    /// The raw sum of products.
    None,
    /// Divided by `max(m, n)` (the autocorrelation's biased estimate, divided by `n`):
    /// a positive semi-definite sequence.
    Biased,
    /// Each lag divided by its number of overlapping products: unbiased for stationary
    /// inputs, with variance growing at the large lags.
    Unbiased,
    /// Divided by `$\sqrt{\sum x^2 \sum y^2}$`: the correlation coefficient, 1 at lag 0
    /// of an autocorrelation (all zeros when either input is all zero).
    Coeff,
}

/// Smallest even FFT length for which [`Correlator::correlate`] returns `mode`'s lags of
/// inputs of lengths `m` and `n` without circular wrap: lags `lo..=hi` need `$L \ge hi +
/// n$` and `$L \ge m - lo$`. Any longer even length works too (pick a fast one).
///
/// # Panics
///
/// If `m` or `n` is zero.
pub const fn correlation_fft_len(m: usize, n: usize, mode: CorrelationMode) -> usize {
    assert!(m > 0 && n > 0, "empty correlation input");
    let lo = mode.first_lag(m, n);
    let hi = lo + mode.len(m, n) as isize - 1;
    let mut len = (hi + n as isize) as usize;
    let back = (m as isize - lo) as usize;
    if back > len {
        len = back;
    }
    if m > len {
        len = m;
    }
    if n > len {
        len = n;
    }
    len + (len & 1)
}

/// Linear correlations through a real FFT of fixed length.
///
/// One correlation costs two forward transforms and one inverse
/// ([`autocorrelate`](Self::autocorrelate): one forward, one inverse) plus `O(L)` work.
/// The rounding is that of the FFT: about `$\epsilon \log_2 L \sqrt{\sum x^2 \sum y^2}$`
/// per output, absolute, so lags whose true value is far below the peak carry a
/// relative error the direct sum would not have.
pub struct Correlator<E, F> {
    fft: F,
    buf: Vec<E>,
    re1: Vec<E>,
    im1: Vec<E>,
    re2: Vec<E>,
    im2: Vec<E>,
}

impl<E: FloatElement + ScalarMath, F: FftBackend<E>> Correlator<E, F> {
    /// A correlator on the transform `fft` (length `L`, even): inputs whose correlation
    /// window fits in `L` ([`correlation_fft_len`]).
    ///
    /// # Panics
    ///
    /// If `fft.len()` is zero or odd.
    pub fn new(fft: F) -> Self {
        let len = fft.len();
        assert!(len > 0 && len.is_multiple_of(2), "FFT length must be even and nonzero");
        let bins = len / 2 + 1;
        Self {
            fft,
            buf: vec![E::ZERO; len],
            re1: vec![E::ZERO; bins],
            im1: vec![E::ZERO; bins],
            re2: vec![E::ZERO; bins],
            im2: vec![E::ZERO; bins],
        }
    }

    /// The transform length `L`.
    pub fn fft_len(&self) -> usize {
        self.buf.len()
    }

    #[inline(always)]
    fn spectrum(&mut self, x: &[E], second: bool) {
        let n = x.len();
        self.buf[..n].copy_from_slice(x);
        self.buf[n..].fill(E::ZERO);
        let (re, im) = if second {
            (&mut self.re2, &mut self.im2)
        } else {
            (&mut self.re1, &mut self.im1)
        };
        self.fft.forward(&self.buf, re, im);
    }

    /// The cross-correlation `$z[\ell] = \sum_j x[j + \ell]\, y[j]$` over `mode`'s lags
    /// into `out` (`mode.len(x.len(), y.len())` values, output `i` at lag
    /// `mode.first_lag(..) + i`), as `scipy.signal.correlate(x, y, mode)` for real input.
    /// If `y` is `x` delayed by `D` samples, `correlate(y, x)` peaks at lag `+D`.
    ///
    /// # Panics
    ///
    /// If either input is empty, `out` has the wrong length, or the FFT is shorter than
    /// [`correlation_fft_len`].
    pub fn correlate(&mut self, x: &[E], y: &[E], mode: CorrelationMode, scaling: CorrelationScaling, out: &mut [E]) {
        let (m, n) = (x.len(), y.len());
        let len = self.fft_len();
        assert!(len >= correlation_fft_len(m, n, mode), "FFT too short for this correlation");
        assert_eq!(out.len(), mode.len(m, n), "output length must be mode.len(m, n)");

        self.spectrum(x, false);
        self.spectrum(y, true);
        // X conj(Y): the inverse is sum_j x[j + l] y[j] at index l mod L.
        for k in 0..self.re1.len() {
            let (xr, xi, yr, yi) = (self.re1[k], self.im1[k], self.re2[k], self.im2[k]);
            self.re1[k] = xr.mul_adde(yr, xi * yi);
            self.im1[k] = xi.mul_adde(yr, -(xr * yi));
        }
        self.fft.inverse(&self.re1, &self.im1, &mut self.buf);

        let lo = mode.first_lag(m, n);
        let inv_len = E::ONE / from_usize::<E>(len);
        let common = match scaling {
            CorrelationScaling::None | CorrelationScaling::Unbiased => inv_len,
            CorrelationScaling::Biased => inv_len / from_usize::<E>(m.max(n)),
            CorrelationScaling::Coeff => {
                let energy = |v: &[E]| v.iter().fold(E::ZERO, |s, &a| a.mul_add(a, s));
                // Separate roots: the product of two energies overflows long before either.
                let d = energy(x).scalar_sqrt() * energy(y).scalar_sqrt();
                if d > E::ZERO { inv_len / d } else { E::ZERO }
            }
        };
        for (i, o) in out.iter_mut().enumerate() {
            let lag = lo + i as isize;
            let idx = lag.rem_euclid(len as isize) as usize;
            let mut v = self.buf[idx] * common;
            if scaling == CorrelationScaling::Unbiased {
                // Overlap of x[j + lag], y[j]: j in [max(0, -lag), min(n, m - lag)).
                let hi = (n as isize).min(m as isize - lag);
                let count = (hi - (-lag).max(0)) as usize;
                v = v / from_usize::<E>(count);
            }
            *o = v;
        }
    }

    /// The autocorrelation `$r[\ell] = \sum_j x[j + \ell]\, x[j]$` at lags `0..out.len()`
    /// (one-sided: `r` is even). [`CorrelationScaling::Biased`] divides by `n`,
    /// `Unbiased` by `n - l`, `Coeff` by `r[0]`.
    ///
    /// # Panics
    ///
    /// If `x` or `out` is empty, `out.len() > x.len()`, or the FFT is shorter than
    /// `x.len() + out.len() - 1` (no wrap onto the requested lags).
    pub fn autocorrelate(&mut self, x: &[E], scaling: CorrelationScaling, out: &mut [E]) {
        let (n, lags) = (x.len(), out.len());
        let len = self.fft_len();
        assert!(n > 0 && lags > 0 && lags <= n, "need 1 ..= x.len() lags of a nonempty input");
        assert!(len >= n + lags - 1, "FFT too short for these lags");

        self.spectrum(x, false);
        for k in 0..self.re1.len() {
            let (r, i) = (self.re1[k], self.im1[k]);
            self.re1[k] = r.mul_adde(r, i * i);
            self.im1[k] = E::ZERO;
        }
        self.fft.inverse(&self.re1, &self.im1, &mut self.buf);

        let inv_len = E::ONE / from_usize::<E>(len);
        let common = match scaling {
            CorrelationScaling::None | CorrelationScaling::Unbiased => inv_len,
            CorrelationScaling::Biased => inv_len / from_usize::<E>(n),
            CorrelationScaling::Coeff => {
                let r0 = self.buf[0];
                if r0 > E::ZERO { E::ONE / r0 } else { E::ZERO }
            }
        };
        for (l, o) in out.iter_mut().enumerate() {
            let mut v = self.buf[l] * common;
            if scaling == CorrelationScaling::Unbiased {
                v = v / from_usize::<E>(n - l);
            }
            *o = v;
        }
        if scaling == CorrelationScaling::Coeff && self.buf[0] > E::ZERO {
            out[0] = E::ONE;
        }
    }
}

/// The frequency weighting `$\psi(f)$` of a generalized cross-correlation (Knapp and
/// Carter 1976, Table I). `$G_{11}, G_{22}$` are the averaged auto spectra,
/// `$G_{12} = \overline{X_1} X_2$` averaged, and `$\gamma^2 = |G_{12}|^2 / (G_{11} G_{22})$`
/// the magnitude-squared coherence. Each spectrum a weighting divides by is first raised
/// to at least `$\epsilon$` times its largest value over the bins: bins at the transform's
/// rounding level (no signal at all) then get almost no weight instead of a unit-magnitude
/// random phase, and an all-zero spectrum gives weight zero.
///
/// For a white signal in white noise every weighting is a constant, so all reach the same
/// delay variance. They differ on coloured spectra:
/// - [`Cc`](Self::Cc) keeps the signal's autocorrelation width (a broad peak for a
///   lowpass source). Robust with few frames.
/// - [`Roth`](Self::Roth) and [`Scot`](Self::Scot) whiten by one or both auto spectra.
/// - [`Phat`](Self::Phat) keeps only the phase: an ideal impulse at the delay without
///   noise, but bands without signal get full weight and add noise.
/// - [`PhatBeta`](Self::PhatBeta) divides by `$|G_{12}|^\beta$`: `$\beta = 1$` is PHAT,
///   0 is plain. Values near 0.4 to 0.8 are reported robust under noise and
///   reverberation (scene dependent, with 1 the conventional default).
/// - [`HannanThomson`](Self::HannanThomson), the maximum-likelihood processor, is PHAT
///   weighted by the inverse phase variance. It reaches the Cramer-Rao bound but needs a
///   coherence estimate: one frame has `$\gamma^2 = 1$` exactly, and with a few frames
///   the estimate is biased high. Use many frames (dozens).
/// - [`Eckart`](Self::Eckart) maximizes the correlator's deflection. With equal gains
///   (`$\alpha = 1$`) its weight is `$G_{ss} / (G_{n_1 n_1} G_{n_2 n_2})$` with the signal
///   spectrum estimated as `$|G_{12}|$` and the noise spectra as `$G_{ii} - |G_{12}|$`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GccWeighting<E> {
    /// Plain cross-correlation, `$\psi = 1$`.
    Cc,
    /// Roth, `$\psi = 1 / G_{11}$`.
    Roth,
    /// Smoothed coherence transform, `$\psi = 1 / \sqrt{G_{11} G_{22}}$`.
    Scot,
    /// Phase transform, `$\psi = 1 / |G_{12}|$`.
    Phat,
    /// Partial whitening, `$\psi = |G_{12}|^{-\beta}$` (`$\beta \ge 0$`).
    PhatBeta(E),
    /// Maximum likelihood, `$\psi = \gamma^2 / (|G_{12}| (1 - \gamma^2))$`, with
    /// `$\gamma^2$` clipped to `max_coherence` (below 1, usually 0.999).
    HannanThomson {
        /// Upper clip of the estimated coherence.
        max_coherence: E,
    },
    /// Eckart filter for equal gains, `$\psi = |G_{12}| / ((G_{11} - |G_{12}|)(G_{22} -
    /// |G_{12}|))$`, with each noise estimate floored at `(1 - max_coherence)` times its
    /// auto spectrum.
    Eckart {
        /// Sets the noise floor, as for [`HannanThomson`](Self::HannanThomson).
        max_coherence: E,
    },
}

/// How [`Gcc::delay`] refines the correlation's largest sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PeakInterpolation {
    /// The grid point itself (resolution: one sample over the upsampling).
    None,
    /// The vertex of the parabola through the peak and its neighbours
    /// ([`parabolic_peak`]). Biased except at a grid point or halfway. The bias shrinks
    /// quickly with upsampling (2x is a common choice).
    Parabolic,
    /// The vertex of a Gaussian through the three samples ([`gaussian_peak`]). Falls
    /// back to the parabola when a sample is not positive.
    Gaussian,
    /// The maximum of the band-limited correlation itself,
    /// `$R(\tau) = \frac{1}{L} \sum_k c_k \operatorname{Re}\{W_k e^{2\pi i k \tau / L}\}$`
    /// (the correlation between the samples, as an infinitely zero-padded inverse
    /// transform would show it), by safeguarded Newton steps on `$R'$` from the
    /// parabolic estimate. Unbiased, at `O(L)` per step.
    BandLimited,
}

/// A refined peak of a generalized cross-correlation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GccPeak<E> {
    /// Delay of `x2` behind `x1`, in samples (fractional).
    pub delay: E,
    /// The correlation at the grid peak.
    pub value: E,
}

/// Offset of the vertex of the parabola through `(-1, ym1)`, `(0, y0)`, `(1, yp1)`:
/// `$\delta = (y_{-1} - y_1) / (2 (y_{-1} - 2 y_0 + y_1))$`, in `[-1/2, 1/2]` when `y0`
/// is the largest. Zero when the three points do not curve downwards.
#[inline]
#[thermite::no_panic]
pub fn parabolic_peak<E: FloatElement>(ym1: E, y0: E, yp1: E) -> E {
    let curve = ym1 - (y0 + y0) + yp1;
    if curve < E::ZERO {
        (ym1 - yp1) / (curve + curve)
    } else {
        E::ZERO
    }
}

/// Offset of the centre of the Gaussian `$a e^{-(t - \delta)^2 / (2 s^2)}$` through
/// `(-1, ym1)`, `(0, y0)`, `(1, yp1)`: the parabolic vertex of the logarithms,
/// `$\delta = (\ln y_1 - \ln y_{-1}) / (2 (2 \ln y_0 - \ln y_1 - \ln y_{-1}))$`. Falls back
/// to [`parabolic_peak`] when a value is not positive.
#[inline]
#[thermite::no_panic]
pub fn gaussian_peak<E: FloatElement + ScalarMath>(ym1: E, y0: E, yp1: E) -> E {
    if ym1 > E::ZERO && y0 > E::ZERO && yp1 > E::ZERO {
        parabolic_peak(ym1.scalar_ln(), y0.scalar_ln(), yp1.scalar_ln())
    } else {
        parabolic_peak(ym1, y0, yp1)
    }
}

/// Generalized cross-correlation of two sensor signals: averaged spectra of framed
/// signals, a [`GccWeighting`], the weighted cross spectrum transformed back over lag,
/// and its interpolated peak.
///
/// Frames of `frame_len` samples are zero-padded to the forward transform length `L`
/// (`L >= 2 frame_len` gives the linear correlation, `L = frame_len` the circular one,
/// whose wrap is harmless while the delay is small against the frame). The inverse
/// transform has length `p L` (the upsampling `p`, an integer): the weighted spectrum is
/// zero-padded (the Nyquist bin split between its two images), so the correlation comes
/// out at lags `j / p`.
///
/// The delay variance of a consistent estimator near the true peak is Knapp and Carter's
/// eq (51). For the Hannan-Thomson weighting it is the Cramer-Rao bound, eq (52),
/// ```math
/// \operatorname{var}[\hat D] = \left[ T \int_{-\infty}^{\infty} (2\pi f)^2
/// \frac{\gamma^2(f)}{1 - \gamma^2(f)}\, df \right]^{-1},
/// ```
/// with `T` the observation time (frames times frame length, in samples when `f` is in
/// cycles per sample). These are small-error results: at low SNR or with short records
/// the estimate also jumps to wrong peaks.
pub struct Gcc<E, F> {
    fwd: F,
    inv: F,
    frame: usize,
    buf: Vec<E>,
    re1: Vec<E>,
    im1: Vec<E>,
    re2: Vec<E>,
    im2: Vec<E>,
    /// Sums over frames of |X1|^2, |X2|^2, conj(X1) X2.
    g11: Vec<E>,
    g22: Vec<E>,
    s_re: Vec<E>,
    s_im: Vec<E>,
    /// Weighted, averaged cross spectrum of the last `correlation` call.
    w_re: Vec<E>,
    w_im: Vec<E>,
    /// Zero-padded spectrum for the inverse.
    p_re: Vec<E>,
    p_im: Vec<E>,
    corr: Vec<E>,
    frames: usize,
}

impl<E: FloatElement + ScalarMath, F: FftBackend<E>> Gcc<E, F> {
    /// A processor for frames of `frame_len` samples, with forward transform `fwd` (length
    /// `L >= frame_len`, even) and inverse transform `inv` (length `p L`, `p >= 1`).
    ///
    /// # Panics
    ///
    /// If `frame_len` is zero, `fwd.len()` is odd or shorter than `frame_len`, or
    /// `inv.len()` is not a nonzero multiple of `fwd.len()`.
    pub fn new(frame_len: usize, fwd: F, inv: F) -> Self {
        let len = fwd.len();
        assert!(frame_len > 0 && len >= frame_len, "forward FFT shorter than the frame");
        assert!(len.is_multiple_of(2), "FFT length must be even");
        assert!(
            inv.len() >= len && inv.len().is_multiple_of(len),
            "inverse FFT length must be a multiple of the forward one"
        );
        let bins = len / 2 + 1;
        let long = inv.len();
        Self {
            frame: frame_len,
            buf: vec![E::ZERO; len],
            re1: vec![E::ZERO; bins],
            im1: vec![E::ZERO; bins],
            re2: vec![E::ZERO; bins],
            im2: vec![E::ZERO; bins],
            g11: vec![E::ZERO; bins],
            g22: vec![E::ZERO; bins],
            s_re: vec![E::ZERO; bins],
            s_im: vec![E::ZERO; bins],
            w_re: vec![E::ZERO; bins],
            w_im: vec![E::ZERO; bins],
            p_re: vec![E::ZERO; long / 2 + 1],
            p_im: vec![E::ZERO; long / 2 + 1],
            corr: vec![E::ZERO; long],
            frames: 0,
            fwd,
            inv,
        }
    }

    /// Samples per frame.
    pub fn frame_len(&self) -> usize {
        self.frame
    }

    /// The forward transform length `L`.
    pub fn fft_len(&self) -> usize {
        self.buf.len()
    }

    /// The upsampling `p` of the correlation (inverse length over forward length).
    pub fn upsampling(&self) -> usize {
        self.corr.len() / self.buf.len()
    }

    /// Frames averaged so far.
    pub fn frames(&self) -> usize {
        self.frames
    }

    /// Forgets all frames.
    pub fn reset(&mut self) {
        for v in [&mut self.g11, &mut self.g22, &mut self.s_re, &mut self.s_im] {
            v.fill(E::ZERO);
        }
        self.frames = 0;
    }

    /// Adds one frame of each signal (apply any analysis window first).
    ///
    /// # Panics
    ///
    /// If either frame is not `frame_len` long.
    pub fn add_frame(&mut self, x1: &[E], x2: &[E]) {
        assert!(x1.len() == self.frame && x2.len() == self.frame, "frames must be frame_len long");
        let n = self.frame;
        self.buf[..n].copy_from_slice(x1);
        self.buf[n..].fill(E::ZERO);
        self.fwd.forward(&self.buf, &mut self.re1, &mut self.im1);
        self.buf[..n].copy_from_slice(x2);
        self.fwd.forward(&self.buf, &mut self.re2, &mut self.im2);
        for k in 0..self.g11.len() {
            let (ar, ai, br, bi) = (self.re1[k], self.im1[k], self.re2[k], self.im2[k]);
            self.g11[k] = self.g11[k] + ar.mul_adde(ar, ai * ai);
            self.g22[k] = self.g22[k] + br.mul_adde(br, bi * bi);
            // conj(X1) X2
            self.s_re[k] = self.s_re[k] + ar.mul_adde(br, ai * bi);
            self.s_im[k] = self.s_im[k] + ar.mul_adde(bi, -(ai * br));
        }
        self.frames += 1;
    }

    /// Adds the frames of two equally long signals starting every `hop` samples (the
    /// rectangular frames `x[s .. s + frame_len]` for `s = 0, hop, ...` that fit) and
    /// returns how many.
    ///
    /// # Panics
    ///
    /// If the signals differ in length or `hop` is zero.
    pub fn add_signals(&mut self, x1: &[E], x2: &[E], hop: usize) -> usize {
        assert_eq!(x1.len(), x2.len(), "signals differ in length");
        assert!(hop > 0, "hop must be positive");
        let mut count = 0;
        let mut s = 0;
        while s + self.frame <= x1.len() {
            self.add_frame(&x1[s..s + self.frame], &x2[s..s + self.frame]);
            s += hop;
            count += 1;
        }
        count
    }

    /// The magnitude-squared coherence `$|G_{12}|^2 / (G_{11} G_{22})$` per bin
    /// (`L / 2 + 1` values, zero where an auto spectrum is zero). Identically 1 after a
    /// single frame.
    ///
    /// # Panics
    ///
    /// If `out` does not have `L / 2 + 1` values.
    pub fn coherence(&self, out: &mut [E]) {
        assert_eq!(out.len(), self.g11.len(), "one coherence per bin");
        for (k, o) in out.iter_mut().enumerate() {
            // Normalized before squaring: products of two powers leave the range early.
            let d = self.g11[k].scalar_sqrt() * self.g22[k].scalar_sqrt();
            let (r, i) = (self.s_re[k] / d, self.s_im[k] / d);
            *o = if d > E::ZERO { r.mul_adde(r, i * i) } else { E::ZERO };
        }
    }

    /// Fills `w_re`, `w_im` with the averaged cross spectrum times the weighting.
    fn weigh(&mut self, weighting: GccWeighting<E>) {
        assert!(self.frames > 0, "no frames added");
        let inv_k = E::ONE / from_usize::<E>(self.frames);
        let ratio = |num: E, den: E| if den > E::ZERO { num / den } else { E::ZERO };
        let max = |a: E, b: E| if a > b { a } else { b };
        // Spectra below eps times their peak are transform rounding: floor the
        // denominators there, so such bins get (almost) no weight.
        let (mut m11, mut m22, mut ms) = (E::ZERO, E::ZERO, E::ZERO);
        for k in 0..self.g11.len() {
            m11 = max(m11, self.g11[k]);
            m22 = max(m22, self.g22[k]);
            ms = max(ms, self.s_re[k].scalar_hypot(self.s_im[k]));
        }
        let (f11, f22, fs) = (m11 * inv_k * E::EPSILON, m22 * inv_k * E::EPSILON, ms * inv_k * E::EPSILON);
        for k in 0..self.g11.len() {
            let (g11, g22) = (max(self.g11[k] * inv_k, f11), max(self.g22[k] * inv_k, f22));
            let (sr, si) = (self.s_re[k] * inv_k, self.s_im[k] * inv_k);
            let mag = sr.scalar_hypot(si);
            let den = max(mag, fs);
            let psi = match weighting {
                GccWeighting::Cc => E::ONE,
                GccWeighting::Roth => ratio(E::ONE, g11),
                GccWeighting::Scot => ratio(E::ONE, g11.scalar_sqrt() * g22.scalar_sqrt()),
                GccWeighting::Phat => ratio(E::ONE, den),
                GccWeighting::PhatBeta(beta) => {
                    if den > E::ZERO {
                        (-(beta * den.scalar_ln())).scalar_exp()
                    } else {
                        E::ZERO
                    }
                }
                GccWeighting::HannanThomson { max_coherence } => {
                    let c = ratio(mag, g11.scalar_sqrt() * g22.scalar_sqrt());
                    let c2 = c * c;
                    let c2 = if c2 > max_coherence { max_coherence } else { c2 };
                    ratio(c2, den * (E::ONE - c2))
                }
                GccWeighting::Eckart { max_coherence } => {
                    let floor = E::ONE - max_coherence;
                    let n1 = max(g11 - mag, floor * g11);
                    let n2 = max(g22 - mag, floor * g22);
                    ratio(ratio(mag, n1), n2)
                }
            };
            self.w_re[k] = psi * sr;
            self.w_im[k] = psi * si;
        }
    }

    /// The generalized cross-correlation of the frames so far under `weighting`: `p L`
    /// values, value `j` at lag `j / p` samples for `j < p L / 2` and `(j - p L) / p`
    /// after (negative lags at the end, as an inverse FFT returns them). Scaled as the
    /// averaged correlation: with [`GccWeighting::Cc`], one frame and `L >= 2 frame_len`,
    /// value `p l` is `$\sum_n x_1[n]\, x_2[n + l]$`.
    ///
    /// # Panics
    ///
    /// If no frames were added.
    pub fn correlation(&mut self, weighting: GccWeighting<E>) -> &[E] {
        self.weigh(weighting);
        self.transform();
        &self.corr
    }

    fn transform(&mut self) {
        let bins = self.w_re.len();
        let nyq = bins - 1;
        self.p_re[..bins].copy_from_slice(&self.w_re);
        self.p_im[..bins].copy_from_slice(&self.w_im);
        if self.p_re.len() > bins {
            // The Nyquist bin of L has two images in the longer transform.
            self.p_re[nyq] = self.p_re[nyq] * E::FRAC_1_2;
            self.p_im[nyq] = E::ZERO;
            self.p_re[bins..].fill(E::ZERO);
            self.p_im[bins..].fill(E::ZERO);
        }
        self.inv.inverse(&self.p_re, &self.p_im, &mut self.corr);
        let s = E::ONE / from_usize::<E>(self.buf.len());
        for v in &mut self.corr {
            *v = *v * s;
        }
    }

    /// The delay of `x2` behind `x1` (samples): the largest correlation value at lags
    /// `|l| <= max_lag` (signed: a negative peak is not a match), refined by `interp`.
    /// Restrict `max_lag` to the physical limit (sensor spacing over propagation speed)
    /// and well inside `L / 2`.
    ///
    /// # Panics
    ///
    /// If no frames were added or `max_lag >= L / 2`.
    pub fn delay(&mut self, weighting: GccWeighting<E>, max_lag: usize, interp: PeakInterpolation) -> GccPeak<E> {
        let len = self.buf.len();
        assert!(max_lag < len / 2, "max_lag must be below half the FFT length");
        self.weigh(weighting);
        self.transform();
        let p = self.upsampling();
        let long = self.corr.len() as isize;
        let reach = (max_lag * p) as isize;
        let at = |j: isize| self.corr[j.rem_euclid(long) as usize];
        let mut best = -reach;
        for j in -reach..=reach {
            if at(j) > at(best) {
                best = j;
            }
        }
        let (ym1, y0, yp1) = (at(best - 1), at(best), at(best + 1));
        let inv_p = E::ONE / from_usize::<E>(p);
        let grid = E::from_int(best as thermite::LargeInt) * inv_p;
        let delay = match interp {
            PeakInterpolation::None => grid,
            PeakInterpolation::Parabolic => grid + parabolic_peak(ym1, y0, yp1) * inv_p,
            PeakInterpolation::Gaussian => grid + gaussian_peak(ym1, y0, yp1) * inv_p,
            PeakInterpolation::BandLimited => {
                let start = grid + parabolic_peak(ym1, y0, yp1) * inv_p;
                self.refine(start, grid - inv_p, grid + inv_p)
            }
        };
        GccPeak { delay, value: y0 }
    }

    /// `R'(tau)` and `R''(tau)` of the band-limited correlation, up to the positive
    /// factor `2 pi / L^2`.
    fn slopes(&self, tau: E) -> (E, E) {
        let len = self.buf.len();
        let nyq = self.w_re.len() - 1;
        // Phase 2 pi k tau / L = pi (k * 2 tau / L).
        let step = (tau + tau) / from_usize::<E>(len);
        let (mut d1, mut d2) = (E::ZERO, E::ZERO);
        for k in 1..=nyq {
            let kf = from_usize::<E>(k);
            let x = kf * step;
            let (s, c) = (x.scalar_sin_pi(), x.scalar_cos_pi());
            let (wr, wi) = (self.w_re[k], self.w_im[k]);
            let w = if k == nyq { E::ONE } else { E::ONE + E::ONE };
            // d/dtau Re{W e^{i theta}} = -theta' Im{W e^{i theta}}.
            let im = wr.mul_add(s, wi * c);
            let re = wr.mul_add(c, -(wi * s));
            d1 = d1 - w * kf * im;
            d2 = d2 - w * kf * kf * re;
        }
        (d1, d2 * E::TAU / from_usize::<E>(len))
    }

    /// Safeguarded Newton on `R'` inside `[a, b]`, from `start`.
    fn refine(&self, start: E, mut a: E, mut b: E) -> E {
        let (fa, _) = self.slopes(a);
        let (fb, _) = self.slopes(b);
        // A maximum inside needs R' > 0 at a and < 0 at b.
        if !(fa > E::ZERO && fb < E::ZERO) {
            return start;
        }
        let mut x = start;
        for _ in 0..60 {
            let (f, df) = self.slopes(x);
            if f > E::ZERO {
                a = x;
            } else {
                b = x;
            }
            let newton = if df < E::ZERO { x - f / df } else { a - E::ONE };
            let next = if newton > a && newton < b {
                newton
            } else {
                (a + b) * E::FRAC_1_2
            };
            let tol = E::EPSILON * from_usize::<E>(4) * (E::ONE + abs(x));
            if abs(next - x) <= tol || b - a <= tol {
                return next;
            }
            x = next;
        }
        x
    }
}
