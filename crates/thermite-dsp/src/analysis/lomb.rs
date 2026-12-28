//! Lomb-Scargle periodograms of unevenly sampled data.
//!
//! The generalized periodogram of M. Zechmeister and M. Kurster, "The generalised
//! Lomb-Scargle periodogram" (Astronomy & Astrophysics 496, 2009): at each angular
//! frequency `$\omega$` a weighted least-squares fit of `$y(t) \approx a \cos \omega t + b
//! \sin \omega t\ (+ c)$`, the offset `c` present with a floating mean. The power is the
//! weighted sum of squares the sinusoid explains. With unit weights and the data's mean
//! removed it is the classic periodogram of N. R. Lomb, "Least-squares frequency analysis
//! of unequally spaced data" (Astrophysics and Space Science 39, 1976) and J. D. Scargle,
//! "Studies in astronomical time series analysis. II" (Astrophysical Journal 263, 1982).
//! Inputs, frequencies (angular, radians per unit of `t`) and normalizations follow
//! `scipy.signal.lombscargle`.
//!
//! Per frequency, with weights normalized to `$\sum_j w_j = 1$`, `$\phi_j = \omega t_j$`:
//! ```math
//! Y = \sum w_j y_j,\quad C = \sum w_j \cos\phi_j,\quad S = \sum w_j \sin\phi_j,\quad
//! \hat{CC} = \sum w_j \cos^2\phi_j - C^2,\ \hat{SS} = \sum w_j \sin^2\phi_j - S^2,\
//! \hat{CS} = \sum w_j \cos\phi_j \sin\phi_j - C S
//! ```
//! (the `C`, `S` corrections only with a floating mean), the phase
//! `$\tau = \tfrac12 \operatorname{atan2}(2\hat{CS}, \hat{CC} - \hat{SS})$` that decouples the
//! fit (Zechmeister and Kurster eq 19), the same sums in the basis `$\phi_j - \tau$` (`YC`,
//! `YS`, `CC`, `SS`, with `YC`, `YS` the weighted data sums less `Y` times `C`, `S`), and
//! the power `$p = 2 (YC^2 / CC + YS^2 / SS)$`. The rotated sums are formed from the
//! unrotated ones by the angle-difference identities, so each sample costs one sine and
//! cosine per frequency.
//!
//! Three evaluations. [`LombScargle::power_fast`] takes `$O(N w + n \log n)$` on an
//! evenly spaced grid by non-uniform FFTs, to a chosen tolerance. The direct ones are
//! `O(N F)` with lanes = frequencies, exact to rounding:
//! - [`LombScargle::power`] / [`amplitude`](LombScargle::amplitude) at arbitrary
//!   frequencies: one vector sine and cosine per sample per vector of frequencies.
//! - [`LombScargle::power_grid`] on an evenly spaced grid: the phasors `$e^{i \omega_k
//!   t_j}$` advance from one vector of frequencies to the next by one complex multiply per
//!   sample (the "phase winding" of Press and Teukolsky), resynchronized exactly every
//!   few vectors so the rotation error stays at a few ulps.

use alloc::vec;
use alloc::vec::Vec;

use num_traits::ToPrimitive;
use thermite::math::{RealMath, ScalarMath};
use thermite::prelude::*;

use crate::conv::FftBackend;

/// Output scaling of [`LombScargle::power`], as `scipy.signal.lombscargle`'s `normalize`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LombNormalization {
    /// `$p N / 4$` (`normalize=False`): for unit weights and a sinusoid of amplitude
    /// `A`, about `$A^2 N / 4$` at its frequency (the legacy Lomb-Scargle units, and with
    /// unit weights and even sampling, the classic periodogram `$|X_k|^2 / N$` at the
    /// Fourier frequencies).
    Power,
    /// `$p / (2\, YY)$` with `$YY = \sum w_j y_j^2$` (less `$Y^2$` with a floating mean)
    /// (`normalize=True`): the fraction of the weighted sum of squares the sinusoid
    /// explains, in `[0, 1]`, and 1 at the frequency of a pure sinusoid.
    Normalize,
}

/// Weighted, unevenly sampled data prepared for Lomb-Scargle periodograms.
#[derive(Debug, Clone, PartialEq)]
pub struct LombScargle<E> {
    t: Vec<E>,
    w: Vec<E>,
    wy: Vec<E>,
    /// `Y = sum w y` (of the centred data with a floating mean).
    y_mean: E,
    /// `YY`, less `Y^2` with a floating mean.
    yy: E,
    floating_mean: bool,
}

/// Weighted sums at one vector of frequencies (weights summing to 1).
struct Sums<V> {
    c: V,
    s: V,
    cc: V,
    cs: V,
    yc: V,
    ys: V,
}

/// The decoupled fit: `a`, `b` in the basis rotated by `tau`, and the rotated data sums.
struct Fit<V> {
    a: V,
    b: V,
    yc: V,
    ys: V,
    cos_tau: V,
    sin_tau: V,
}

impl<E: FloatElement> LombScargle<E> {
    /// Data `y` sampled at times `t` (any order, any spacing), with optional
    /// non-negative `weights` (`$1/\sigma_j^2$` for known errors, unit when `None`),
    /// fitted around zero or, with `floating_mean`, around a fitted offset (use it unless
    /// the data are centred).
    ///
    /// # Panics
    ///
    /// If the slices are empty or differ in length, or the weights have a negative entry
    /// or a zero sum.
    pub fn new(t: &[E], y: &[E], weights: Option<&[E]>, floating_mean: bool) -> Self {
        let n = t.len();
        assert!(n > 0 && y.len() == n, "t and y must be nonempty and equally long");
        let mut w = match weights {
            Some(w) => {
                assert_eq!(w.len(), n, "one weight per sample");
                assert!(w.iter().all(|&v| v >= E::ZERO), "weights must be non-negative");
                w.to_vec()
            }
            None => vec![E::ONE; n],
        };
        let total = w.iter().fold(E::ZERO, |s, &v| s + v);
        assert!(total > E::ZERO, "weights must have a positive sum");
        let inv = E::ONE / total;
        for v in &mut w {
            *v = *v * inv;
        }
        // With a fitted offset the data's own mean drops out of the fit. Removing it first keeps
        // `yy` from cancelling. `y_mean` is then what rounding left of it.
        let offset = if floating_mean {
            w.iter().zip(y).fold(E::ZERO, |s, (&a, &b)| a.mul_add(b, s))
        } else {
            E::ZERO
        };
        let wy: Vec<E> = w.iter().zip(y).map(|(&a, &b)| a * (b - offset)).collect();
        let y_mean = wy.iter().fold(E::ZERO, |s, &v| s + v);
        let mut yy = wy.iter().zip(y).fold(E::ZERO, |s, (&a, &b)| a.mul_add(b - offset, s));
        if floating_mean {
            yy = (-y_mean).mul_add(y_mean, yy);
        }
        Self {
            t: t.to_vec(),
            w,
            wy,
            y_mean,
            yy,
            floating_mean,
        }
    }

    /// Number of samples.
    #[thermite::no_panic]
    pub fn len(&self) -> usize {
        self.t.len()
    }

    /// No samples (never true: [`new`](Self::new) rejects empty data).
    #[thermite::no_panic]
    pub fn is_empty(&self) -> bool {
        self.t.is_empty()
    }

    /// The scale applied to `p` for `normalization`.
    #[thermite::no_panic]
    fn scale(&self, normalization: LombNormalization) -> E {
        match normalization {
            LombNormalization::Power => E::from_int(self.t.len() as thermite::LargeInt) * E::FRAC_1_4,
            LombNormalization::Normalize => E::FRAC_1_2 / self.yy,
        }
    }

    /// The periodogram at angular frequencies `freqs` (radians per unit of `t`, nonzero:
    /// at `$\omega = 0$` the sine column vanishes and the value is meaningless) into
    /// `out`, as `scipy.signal.lombscargle(t, y, freqs, normalize=..., weights=...,
    /// floating_mean=...)`.
    ///
    /// # Panics
    ///
    /// If `out` and `freqs` differ in length.
    // RULE ZERO: forwards to the dispatched `direct_kernel`; no `V` arithmetic.
    pub fn power<V: RealMath<Element = E>>(&self, freqs: &[E], normalization: LombNormalization, out: &mut [E]) {
        assert_eq!(freqs.len(), out.len(), "one output per frequency");
        let scale = self.scale(normalization);
        direct_kernel::<V>(self, freqs, Output::Power(scale, out));
    }

    /// The fitted sinusoid at each frequency as a complex amplitude `re + i im`, so that
    /// the fit is `$y(t) \approx \mathrm{re} \cos \omega t + \mathrm{im} \sin \omega t\ (+
    /// c)$`, as `scipy.signal.lombscargle(..., normalize='amplitude')` (whose value is
    /// `re + 1j * im`). A sinusoid `$A \cos(\omega t + \varphi)$` gives `$A e^{-i \varphi}$`.
    ///
    /// # Panics
    ///
    /// If the slices differ in length.
    // RULE ZERO: forwards to the dispatched `direct_kernel`; no `V` arithmetic.
    pub fn amplitude<V: RealMath<Element = E>>(&self, freqs: &[E], re: &mut [E], im: &mut [E]) {
        assert!(re.len() == freqs.len() && im.len() == freqs.len(), "one output per frequency");
        direct_kernel::<V>(self, freqs, Output::Amplitude(re, im));
    }

    /// The periodogram on the evenly spaced grid `$\omega_k = \omega_0 + k\, \Delta\omega$`,
    /// `k < out.len()`, by phase winding. Equal to [`power`](Self::power) at the same
    /// frequencies up to a few ulps of rotation error per resynchronization interval.
    // RULE ZERO: forwards to the dispatched `grid_kernel`; no `V` arithmetic.
    pub fn power_grid<V: RealMath<Element = E>>(&self, w0: E, dw: E, normalization: LombNormalization, out: &mut [E]) {
        let scale = self.scale(normalization);
        grid_kernel::<V>(self, w0, dw, scale, out);
    }

    /// The periodogram on the grid `$\omega_k = \omega_0 + k\, \Delta\omega$`, `k <
    /// out.len()`, in `$O(N w + n \log n)$` by non-uniform FFTs (the approach of L. H.
    /// Garrison, D. Foreman-Mackey, Y. Shih and A. Barnett, "nifty-ls: fast and accurate
    /// Lomb-Scargle periodograms using a non-uniform FFT", arXiv:2409.08090, 2024).
    ///
    /// The weighted sums `$\sum_j h_j e^{i \omega_k t_j}$` the fit needs (data and
    /// weights at `$\omega_k$`, weights at `$2\omega_k$`) are type-1 non-uniform DFTs on
    /// the modes `$k - F/2$`. Each is evaluated as in A. H. Barnett, J. Magland and L. af
    /// Klinteberg, "A parallel nonuniform fast Fourier transform library based on an
    /// 'exponential of semicircle' kernel" (SIAM J. Sci. Comput. 41(5), 2019): every point
    /// is spread onto the `fft.len()`-point grid with the kernel `$e^{\beta(\sqrt{1 -
    /// z^2} - 1)}$` over `w` grid points (`w = ceil(log10(10 / tolerance))`, at most 16,
    /// `$\beta = 2.3 w$`), the grid is transformed, and each mode is divided by the
    /// kernel's Fourier transform (Gauss-Legendre quadrature). This replaces the Lagrange
    /// "extirpolation" of W. H. Press and G. B. Rybicki, "Fast algorithm for spectral
    /// analysis of unevenly sampled data" (Astrophysical Journal 338, 1989), which is
    /// orders of magnitude less accurate at the same cost.
    ///
    /// Accuracy: each sum has absolute error about `tolerance` times the sum of its
    /// strengths' magnitudes, which the fit carries into the power in proportion to its
    /// conditioning. The sums themselves cannot beat about `$F \epsilon$` relative (the
    /// conditioning of the transform). Times are shifted to their midpoint first (the
    /// power does not depend on the time origin), which halves the phase rounding. On 500
    /// samples and 2000 frequencies the normalized power agrees with the direct sums to
    /// 0.02 to 0.2 times `tolerance` (1e-13 at a tolerance of 1e-12). In f32, with a
    /// tolerance of 1e-4, to 1e-5. f32 suits only coarse tolerances and small grids.
    ///
    /// The grid must be at least twice the frequency count: `fft.len() >= 2 out.len()`
    /// (and `>= 2 w`). A larger one costs more and gains nothing.
    ///
    /// # Panics
    ///
    /// If `out` is empty, `dw` is not positive, `tolerance` is not in `(0, 1)`, or the FFT
    /// is shorter than `2 out.len()` or `2 w` or has odd length.
    // RULE ZERO: scalar NUFFT driver; its `V` work runs in the dispatched
    // `nufft_strengths` and `finish_kernel`.
    pub fn power_fast<V: RealMath<Element = E>, F: FftBackend<E>>(
        &self,
        w0: E,
        dw: E,
        normalization: LombNormalization,
        fft: &mut F,
        tolerance: E,
        out: &mut [E],
    ) where
        E: ScalarMath + ToPrimitive,
    {
        let count = out.len();
        let n = fft.len();
        assert!(count > 0 && dw > E::ZERO, "need frequencies and a positive spacing");
        assert!(tolerance > E::ZERO && tolerance < E::ONE, "tolerance must be in (0, 1)");
        let kernel = EsKernel::<E>::new(tolerance);
        assert!(
            n.is_multiple_of(2) && n >= 2 * count && n >= 2 * kernel.width,
            "fft.len() must be even, >= 2 * out.len() and >= 2 * kernel width"
        );

        // Time origin at the midpoint.
        let (lo, hi) = self.t.iter().fold((self.t[0], self.t[0]), |(a, b), &v| {
            (if v < a { v } else { a }, if v > b { v } else { b })
        });
        let mid = (lo + hi) * E::FRAC_1_2;
        let shifted: Vec<E> = self.t.iter().map(|&v| v - mid).collect();

        // Centre mode K0: strengths carry e^{i w_c t}, w_c = w0 + K0 dw, modes m = k - K0.
        let k0 = count / 2;
        let wc = w0 + from_usize::<E>(k0) * dw;
        let grid_per_time = dw * from_usize::<E>(n) / E::TAU;
        let mut nufft = Nufft::new(n, k0, count, &kernel);

        let mut c = vec![E::ZERO; count];
        let mut s = vec![E::ZERO; count];
        let mut cc = vec![E::ZERO; count];
        let mut cs = vec![E::ZERO; count];
        let mut yc = vec![E::ZERO; count];
        let mut ys = vec![E::ZERO; count];

        // Data at w: sum wy e^{i w t}.
        let (hr, hi_) = nufft_strengths::<V>(&shifted, &self.wy, wc);
        nufft.run(fft, &shifted, grid_per_time, &hr, &hi_, &mut yc, &mut ys);
        if self.floating_mean {
            let (hr, hi_) = nufft_strengths::<V>(&shifted, &self.w, wc);
            nufft.run(fft, &shifted, grid_per_time, &hr, &hi_, &mut c, &mut s);
        }
        // Weights at 2w: C2 + i S2, then cc = (1 + C2) / 2, cs = S2 / 2.
        let (hr, hi_) = nufft_strengths::<V>(&shifted, &self.w, (E::ONE + E::ONE) * wc);
        nufft.run(fft, &shifted, grid_per_time + grid_per_time, &hr, &hi_, &mut cc, &mut cs);
        for k in 0..count {
            cc[k] = (E::ONE + cc[k]) * E::FRAC_1_2;
            cs[k] = cs[k] * E::FRAC_1_2;
        }

        let scale = self.scale(normalization);
        let sums = SumSlices {
            c: &c,
            s: &s,
            cc: &cc,
            cs: &cs,
            yc: &yc,
            ys: &ys,
        };
        finish_kernel::<V>(&sums, self.y_mean, self.floating_mean, scale, out);
    }
}

#[inline(always)]
#[thermite::no_panic]
fn from_usize<E: FloatElement>(n: usize) -> E {
    E::from_int(n as thermite::LargeInt)
}

/// The NUFFT strengths `$h_j e^{i w t_j}$` of `values` at the times `shifted`, as
/// (real, imaginary) parts.
#[thermite::dispatch(V, outline)]
fn nufft_strengths<V: RealMath>(
    shifted: &[V::Element],
    values: &[V::Element],
    w: V::Element,
) -> (Vec<V::Element>, Vec<V::Element>) {
    let mut re = Vec::with_capacity(values.len());
    let mut im = Vec::with_capacity(values.len());
    for (&t, &h) in shifted.iter().zip(values) {
        let (sn, cn) = sincos_scalar::<V>(w * t);
        re.push(h * cn);
        im.push(h * sn);
    }
    (re, im)
}

/// Sine and cosine of a scalar through the vector math (one lane).
#[inline(always)]
#[thermite::no_panic]
fn sincos_scalar<V: RealMath>(x: V::Element) -> (V::Element, V::Element) {
    let (s, c) = V::splat(x).sin_cos();
    (s.extractv(0), c.extractv(0))
}

/// The "exponential of semicircle" spreading kernel `exp(beta (sqrt(1 - z^2) - 1))`, `z`
/// = distance over half the width, with the width and shape finufft picks for an
/// upsampling of 2.
struct EsKernel<E> {
    width: usize,
    half: E,
    beta: E,
}

#[thermite::no_panic_all]
impl<E: FloatElement + ScalarMath> EsKernel<E> {
    fn new(tolerance: E) -> Self {
        // Smallest w with 10^w * tolerance >= 10, i.e. ceil(log10(10 / tolerance)).
        let ten = from_usize::<E>(10);
        let (mut w, mut p) = (1usize, ten);
        while p * tolerance < ten && w < 16 {
            w += 1;
            p = p * ten;
        }
        let w = w.max(2);
        let per = match w {
            2 => E::from_ratio(220, 100),
            3 => E::from_ratio(226, 100),
            4 => E::from_ratio(238, 100),
            _ => E::from_ratio(230, 100),
        };
        Self {
            width: w,
            half: from_usize::<E>(w) * E::FRAC_1_2,
            beta: per * from_usize::<E>(w),
        }
    }

    /// The kernel at `x` grid points from its centre (zero outside the support).
    #[inline(always)]
    fn eval(&self, x: E) -> E {
        let z = x / self.half;
        let r = E::ONE - z * z;
        if r > E::ZERO {
            (self.beta * (r.scalar_sqrt() - E::ONE)).scalar_exp()
        } else {
            E::ZERO
        }
    }
}

/// A type-1 non-uniform DFT onto modes `-k0 .. count - k0` with an `n`-point grid.
struct Nufft<'a, E> {
    kernel: &'a EsKernel<E>,
    k0: usize,
    count: usize,
    /// 1 / (kernel transform) per output mode.
    inv_hat: Vec<E>,
    grid_re: Vec<E>,
    grid_im: Vec<E>,
    rr: Vec<E>,
    ri: Vec<E>,
    ir: Vec<E>,
    ii: Vec<E>,
}

impl<'a, E: FloatElement + ScalarMath + ToPrimitive> Nufft<'a, E> {
    fn new(n: usize, k0: usize, count: usize, kernel: &'a EsKernel<E>) -> Self {
        // Kernel transform Phi(xi) = int phi(x) cos(xi x) dx over |x| < w / 2, by
        // Gauss-Legendre on z = x / (w / 2): (w / 2) sum_i g_i phi(z_i) cos(xi (w / 2) z_i).
        let (nodes, weights) = gauss_legendre::<E>(3 * kernel.width + 10);
        let h = E::TAU / from_usize::<E>(n);
        let mut inv_hat = vec![E::ZERO; count];
        for (k, v) in inv_hat.iter_mut().enumerate() {
            let m = if k >= k0 { from_usize::<E>(k - k0) } else { -from_usize::<E>(k0 - k) };
            let a = m * h * kernel.half;
            let mut sum = E::ZERO;
            for (&z, &g) in nodes.iter().zip(&weights) {
                let phi = kernel.eval(z * kernel.half);
                sum = (g * phi).mul_add((a * z).scalar_cos(), sum);
            }
            *v = E::ONE / (sum * kernel.half);
        }
        let bins = n / 2 + 1;
        Self {
            kernel,
            k0,
            count,
            inv_hat,
            grid_re: vec![E::ZERO; n],
            grid_im: vec![E::ZERO; n],
            rr: vec![E::ZERO; bins],
            ri: vec![E::ZERO; bins],
            ir: vec![E::ZERO; bins],
            ii: vec![E::ZERO; bins],
        }
    }

    /// `sum_j (hr_j + i hi_j) e^{i m x_j}` with `x_j = 2 pi q_j / n`, `q_j = t_j * scale`
    /// (grid units), into `out_re`, `out_im` (mode `k - k0` at `k`).
    #[allow(clippy::too_many_arguments)]
    fn run<F: FftBackend<E>>(&mut self, fft: &mut F, t: &[E], scale: E, hr: &[E], hi: &[E], out_re: &mut [E], out_im: &mut [E]) {
        let n = self.grid_re.len();
        self.grid_re.fill(E::ZERO);
        self.grid_im.fill(E::ZERO);
        let reach = self.kernel.width / 2 + 1;
        for j in 0..t.len() {
            let q = t[j] * scale;
            // floor(q) as an integer, and the fraction in [0, 1).
            let mut i0 = q.to_i64().expect("grid position out of range");
            if E::from_int(i0 as thermite::LargeInt) > q {
                i0 -= 1;
            }
            let frac = q - E::from_int(i0 as thermite::LargeInt);
            for d in -(reach as i64)..=reach as i64 {
                let phi = self.kernel.eval(frac - E::from_int(d as thermite::LargeInt));
                if phi > E::ZERO {
                    let l = (i0 + d).rem_euclid(n as i64) as usize;
                    self.grid_re[l] = phi.mul_add(hr[j], self.grid_re[l]);
                    self.grid_im[l] = phi.mul_add(hi[j], self.grid_im[l]);
                }
            }
        }
        // B_m = sum_l b_l e^{+i m l h} from the forward (e^{-i}) real transforms R, I of
        // the grid's real and imaginary parts: B_m = conj(R_m) + i conj(I_m) for m >= 0,
        // R_|m| + i I_|m| for m < 0.
        fft.forward(&self.grid_re, &mut self.rr, &mut self.ri);
        fft.forward(&self.grid_im, &mut self.ir, &mut self.ii);
        for k in 0..self.count {
            let (re, im) = if k >= self.k0 {
                let m = k - self.k0;
                (self.rr[m] + self.ii[m], self.ir[m] - self.ri[m])
            } else {
                let m = self.k0 - k;
                (self.rr[m] - self.ii[m], self.ri[m] + self.ir[m])
            };
            out_re[k] = re * self.inv_hat[k];
            out_im[k] = im * self.inv_hat[k];
        }
    }
}

/// Gauss-Legendre nodes and weights on [-1, 1] (Newton on the Legendre recurrence).
fn gauss_legendre<E: FloatElement + ScalarMath>(q: usize) -> (Vec<E>, Vec<E>) {
    let mut nodes = vec![E::ZERO; q];
    let mut weights = vec![E::ZERO; q];
    let qf = from_usize::<E>(q);
    for i in 0..q.div_ceil(2) {
        // Initial guess cos(pi (i + 3/4) / (q + 1/2)).
        let mut x = (E::PI * (from_usize::<E>(i) + E::FRAC_3_4) / (qf + E::FRAC_1_2)).scalar_cos();
        let mut dp = E::ONE;
        for _ in 0..100 {
            let (mut p0, mut p1) = (E::ONE, x);
            for j in 2..=q {
                let jf = from_usize::<E>(j);
                let p2 = ((jf + jf - E::ONE) * x * p1 - (jf - E::ONE) * p0) / jf;
                (p0, p1) = (p1, p2);
            }
            dp = qf * (x * p1 - p0) / (x * x - E::ONE);
            let dx = p1 / dp;
            x = x - dx;
            if !(dx > E::EPSILON || -dx > E::EPSILON) {
                break;
            }
        }
        let w = (E::ONE + E::ONE) / ((E::ONE - x * x) * dp * dp);
        nodes[i] = x;
        nodes[q - 1 - i] = -x;
        weights[i] = w;
        weights[q - 1 - i] = w;
    }
    (nodes, weights)
}

/// The six sums per frequency, as slices.
struct SumSlices<'a, E> {
    c: &'a [E],
    s: &'a [E],
    cc: &'a [E],
    cs: &'a [E],
    yc: &'a [E],
    ys: &'a [E],
}

#[thermite::dispatch(V, outline)]
fn finish_kernel<V: RealMath>(
    sums: &SumSlices<'_, V::Element>,
    y_mean: V::Element,
    floating_mean: bool,
    scale: V::Element,
    out: &mut [V::Element],
) {
    let y_mean = V::splat(y_mean);
    let scale2 = V::splat(scale + scale);
    let mut i = 0;
    while i < out.len() {
        let count = (out.len() - i).min(V::LANES);
        let r = i..i + count;
        let m = Sums {
            c: load_lanes(&sums.c[r.clone()]),
            s: load_lanes(&sums.s[r.clone()]),
            cc: load_lanes(&sums.cc[r.clone()]),
            cs: load_lanes(&sums.cs[r.clone()]),
            yc: load_lanes(&sums.yc[r.clone()]),
            ys: load_lanes(&sums.ys[r]),
        };
        let fit = solve(&m, y_mean, floating_mean);
        let p = fit.a.mul_adde(fit.yc, fit.b * fit.ys) * scale2;
        store_lanes(p, &mut out[i..i + count]);
        i += count;
    }
}

enum Output<'a, E> {
    Power(E, &'a mut [E]),
    Amplitude(&'a mut [E], &'a mut [E]),
}

/// Accumulates the sums for one sample's sine and cosine.
#[inline(always)]
#[thermite::no_panic]
fn accumulate<V: RealMath>(acc: &mut Sums<V>, w: V, wy: V, s: V, c: V) {
    let wc = w * c;
    acc.c += wc;
    acc.s = w.mul_adde(s, acc.s);
    acc.cc = wc.mul_adde(c, acc.cc);
    acc.cs = wc.mul_adde(s, acc.cs);
    acc.yc = wy.mul_adde(c, acc.yc);
    acc.ys = wy.mul_adde(s, acc.ys);
}

#[inline(always)]
#[thermite::no_panic]
fn zero_sums<V: RealMath>() -> Sums<V> {
    Sums {
        c: V::ZERO,
        s: V::ZERO,
        cc: V::ZERO,
        cs: V::ZERO,
        yc: V::ZERO,
        ys: V::ZERO,
    }
}

/// Solves the decoupled least-squares fit from the sums.
#[inline(always)]
#[thermite::no_panic]
fn solve<V: RealMath>(m: &Sums<V>, y_mean: V, floating_mean: bool) -> Fit<V> {
    let ss_raw = V::ONE - m.cc;
    let (mut cc, mut ss, mut cs) = (m.cc, ss_raw, m.cs);
    if floating_mean {
        cc = m.c.nmul_adde(m.c, cc);
        ss = m.s.nmul_adde(m.s, ss);
        cs = m.c.nmul_adde(m.s, cs);
    }
    let tau = (cs + cs).atan2(cc - ss) * V::HALF;
    let (st, ct) = tau.sin_cos();
    // Sums in the basis phi - tau: cos(phi - tau) = cos phi ct + sin phi st,
    // sin(phi - tau) = sin phi ct - cos phi st.
    let mut yc = m.yc.mul_adde(ct, m.ys * st);
    let mut ys = m.ys.mul_sube(ct, m.yc * st);
    let ct2 = ct * ct;
    let cst = ct * st;
    let mut ccr = m.cc.mul_adde(ct2, (m.cs + m.cs).mul_adde(cst, ss_raw * (st * st)));
    let mut ssr = V::ONE - ccr;
    if floating_mean {
        let cr = m.c.mul_adde(ct, m.s * st);
        let sr = m.s.mul_sube(ct, m.c * st);
        yc = y_mean.nmul_adde(cr, yc);
        ys = y_mean.nmul_adde(sr, ys);
        ccr = cr.nmul_adde(cr, ccr);
        ssr = sr.nmul_adde(sr, ssr);
    }
    // Both are clamped to epsneg = eps / 2 against division by zero, as scipy does.
    let floor = V::splat(<V::Element as FloatConsts>::EPSILON * <V::Element as FloatConsts>::FRAC_1_2);
    let ccr = ccr.max(floor);
    let ssr = ssr.max(floor);
    Fit {
        a: yc / ccr,
        b: ys / ssr,
        yc,
        ys,
        cos_tau: ct,
        sin_tau: st,
    }
}

/// Writes one vector of results (`count <= LANES` lanes) at `i`.
#[inline(always)]
fn store<V: RealMath>(fit: &Fit<V>, out: &mut Output<'_, V::Element>, i: usize, count: usize) {
    match out {
        Output::Power(scale, p) => {
            let v = fit.a.mul_adde(fit.yc, fit.b * fit.ys) * V::splat(*scale + *scale);
            store_lanes(v, &mut p[i..i + count]);
        }
        Output::Amplitude(re, im) => {
            // (a + i b) e^{i tau}
            let r = fit.a.mul_sube(fit.cos_tau, fit.b * fit.sin_tau);
            let m = fit.a.mul_adde(fit.sin_tau, fit.b * fit.cos_tau);
            store_lanes(r, &mut re[i..i + count]);
            store_lanes(m, &mut im[i..i + count]);
        }
    }
}

#[inline(always)]
fn store_lanes<V: GenericVector>(v: V, out: &mut [V::Element]) {
    if out.len() == V::LANES {
        v.copy_to_slice(out);
    } else {
        for (lane, o) in out.iter_mut().enumerate() {
            *o = v.extractv(lane);
        }
    }
}

/// Loads `count <= LANES` values, the rest padded with the last.
#[inline(always)]
#[thermite::no_panic]
fn load_lanes<V: GenericVector>(x: &[V::Element]) -> V {
    if x.len() == V::LANES {
        V::from_slice(x)
    } else {
        let mut v = V::splat(x[x.len() - 1]);
        for (lane, &e) in x.iter().enumerate() {
            v = v.insertv(lane, e);
        }
        v
    }
}

#[thermite::dispatch(V, outline)]
fn direct_kernel<V: RealMath>(ls: &LombScargle<V::Element>, freqs: &[V::Element], out: Output<'_, V::Element>) {
    let mut out = out;
    let n = ls.t.len();
    let (t, w, wy) = (&ls.t[..n], &ls.w[..n], &ls.wy[..n]);
    let y_mean = V::splat(ls.y_mean);
    let mut i = 0;
    while i < freqs.len() {
        let count = (freqs.len() - i).min(V::LANES);
        let omega: V = load_lanes(&freqs[i..i + count]);
        let mut acc = zero_sums::<V>();
        for j in 0..n {
            let (s, c) = (omega * V::splat(t[j])).sin_cos();
            accumulate(&mut acc, V::splat(w[j]), V::splat(wy[j]), s, c);
        }
        let fit = solve(&acc, y_mean, ls.floating_mean);
        store(&fit, &mut out, i, count);
        i += count;
    }
}

/// Vectors of frequencies between exact phasor evaluations in [`grid_kernel`].
const RESYNC: usize = 16;

#[thermite::dispatch(V, outline)]
fn grid_kernel<V: RealMath>(ls: &LombScargle<V::Element>, w0: V::Element, dw: V::Element, scale: V::Element, out: &mut [V::Element]) {
    let n = ls.t.len();
    let (t, w, wy) = (&ls.t[..n], &ls.w[..n], &ls.wy[..n]);
    let y_mean = V::splat(ls.y_mean);
    let lanes = <V::Element as FloatElement>::from_int(V::LANES as thermite::LargeInt);
    // Per sample: the phasor of the current frequencies, and the step e^{i LANES dw t}.
    let mut pc = vec![V::ZERO; n];
    let mut ps = vec![V::ZERO; n];
    let mut step_c = vec![<V::Element as Element>::ZERO; n];
    let mut step_s = vec![<V::Element as Element>::ZERO; n];
    let (pc, ps) = (&mut pc[..n], &mut ps[..n]);
    let (step_c, step_s) = (&mut step_c[..n], &mut step_s[..n]);
    let lane_step = V::splat(lanes * dw);
    for j in 0..n {
        let (s, c) = (lane_step * V::splat(t[j])).sin_cos();
        step_c[j] = c.extractv(0);
        step_s[j] = s.extractv(0);
    }
    let scale2 = V::splat(scale + scale);
    let mut i = 0;
    let mut group = 0;
    while i < out.len() {
        let count = (out.len() - i).min(V::LANES);
        if group % RESYNC == 0 {
            let k0 = <V::Element as FloatElement>::from_int(i as thermite::LargeInt);
            let omega = (V::indexed() + V::splat(k0)).mul_adde(V::splat(dw), V::splat(w0));
            for j in 0..n {
                let (s, c) = (omega * V::splat(t[j])).sin_cos();
                pc[j] = c;
                ps[j] = s;
            }
        }
        // Step the phasors to the next vector of frequencies in the same pass, unless the
        // next group resyncs them or this is the last vector.
        let rotate = (group + 1) % RESYNC != 0 && i + count < out.len();
        let mut acc = zero_sums::<V>();
        if rotate {
            for j in 0..n {
                let (oc, os) = (pc[j], ps[j]);
                accumulate(&mut acc, V::splat(w[j]), V::splat(wy[j]), os, oc);
                let (c, s) = (V::splat(step_c[j]), V::splat(step_s[j]));
                pc[j] = oc.mul_sube(c, os * s);
                ps[j] = os.mul_adde(c, oc * s);
            }
        } else {
            for j in 0..n {
                accumulate(&mut acc, V::splat(w[j]), V::splat(wy[j]), ps[j], pc[j]);
            }
        }
        let fit = solve(&acc, y_mean, ls.floating_mean);
        let p = fit.a.mul_adde(fit.yc, fit.b * fit.ys) * scale2;
        store_lanes(p, &mut out[i..i + count]);
        i += count;
        group += 1;
    }
}
