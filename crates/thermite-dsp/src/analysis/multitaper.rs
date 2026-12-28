//! Multitaper spectrum estimation after D. J. Thomson, "Spectrum estimation and harmonic
//! analysis" (Proc. IEEE 70(9), 1982): eigencoefficients of one record under a set of
//! orthonormal tapers, their weighted average (equal, fixed, or Thomson's adaptive
//! weights), degrees of freedom, a jackknife variance, and the harmonic F-test for line
//! components with removal of the detected lines. Also the sine tapers of K. S. Riedel and
//! A. Sidorenko, "Minimum bias multiple taper spectral estimation" (IEEE Trans. Signal
//! Process. 43(1), 1995). Two records give cross spectra, coherence and its jackknife
//! variance. [`QuadraticInverse`] estimates the local slope and curvature of the spectrum
//! and removes the curvature bias (Prieto et al. 2007, Thomson 1990).
//!
//! Conventions: the record is `$x_0 \dots x_{N-1}$`, the tapers `$v^{(k)}$` (unit
//! energy), and an FFT of even length `$L \ge N$` gives the eigencoefficients
//!
//! ```math
//! y_k(f_j) = \sum_{n=0}^{N-1} x_n v^{(k)}_n e^{-2\pi i f_j n}, \qquad f_j = j / L,
//! \quad j = 0 \dots L/2 ,
//! ```
//!
//! without Thomson's centring phase (it cancels in every quantity here). The eigenspectra
//! `$S_k = |y_k|^2$` and every spectrum returned are two-sided densities per unit
//! frequency (cycles per sample): white noise of variance `$\sigma^2$` has `$E\{S\} =
//! \sigma^2$`, and `$\int_{-1/2}^{1/2} S\,df$` is the mean square. For a one-sided
//! density double the bins strictly between DC and Nyquist. For a density per hertz divide
//! by the sample rate.

// The lanes-over-bins kernels spell `a = a + b` to mirror the scalar operation order, and
// take every per-bin array as its own argument.
#![allow(clippy::assign_op_pattern, clippy::too_many_arguments)]

use alloc::vec;
use alloc::vec::Vec;

use thermite::math::ScalarMath;
use thermite::prelude::*;

use super::dpss::Dpss;
use crate::conv::FftBackend;

/// Switch for the lanes-over-bins kernels (bit-identical to the scalar paths, checked by
/// tests/analysis.rs mod multitaper_lanes): off, every path is the scalar code.
const NATIVE_LANES: bool = true;

/// Padded bin count multiple: the widest native vector (16 lanes of `f32`).
const PAD: usize = 16;

/// The one place in this module that maps the element type to a native vector type:
/// for `E = f64` / `f32` it views the listed `Vec<E>`s as `Vec<f64>` / `Vec<f32>` (a
/// safe `Any` downcast, which succeeds exactly when the `TypeId`s match), runs
/// `kernel::<f64xN>` / `kernel::<f32xN>` under runtime ISA dispatch, and evaluates to
/// `true`. For any other `E` it does nothing and evaluates to `false` (the caller then
/// runs its scalar path). Inputs `[..]`, outputs `[..]`, then plain parameters.
macro_rules! native_lanes {
    ($E:ty; [$($v:ident),*]; [$($m:ident),*]; [$($p:ident: $pt:ty),*]; $kernel:ident($($arg:ident),*)) => {{
        use core::any::{Any, TypeId};
        if NATIVE_LANES && TypeId::of::<$E>() ==TypeId::of::<f64>() {
            $(let $v: &[f64] = (&$v as &dyn Any).downcast_ref::<Vec<f64>>().expect("same type");)*
            $(let $m: &mut [f64] = (&mut $m as &mut dyn Any).downcast_mut::<Vec<f64>>().expect("same type");)*
            thermite::dispatch_dyn!(for<S> |$($v: &[f64],)* $($m: &mut [f64],)* $($p: $pt),*| {
                $kernel::<f64xN>($($arg),*)
            });
            true
        } else if NATIVE_LANES && TypeId::of::<$E>() ==TypeId::of::<f32>() {
            $(let $v: &[f32] = (&$v as &dyn Any).downcast_ref::<Vec<f32>>().expect("same type");)*
            $(let $m: &mut [f32] = (&mut $m as &mut dyn Any).downcast_mut::<Vec<f32>>().expect("same type");)*
            thermite::dispatch_dyn!(for<S> |$($v: &[f32],)* $($m: &mut [f32],)* $($p: $pt),*| {
                $kernel::<f32xN>($($arg),*)
            });
            true
        } else {
            false
        }
    }};
}

/// [`Eigencoefficients::adapt`] with lanes = bins: `pw` and `bias` are `K x bp`
/// (taper-major, `bp` a multiple of the lanes), `tol = [tolerance]`. Outputs per bin: the
/// estimate, the degrees of freedom, `$d_k^2$` (`K x bp`), the iterations taken and 1
/// where converged. Every lane performs the scalar path's operations in its order.
#[allow(clippy::too_many_arguments)]
#[thermite::dispatch(V, outline)]
fn adapt_kernel<V: FloatVector>(
    pw: &[V::Element],
    bias: &[V::Element],
    lam: &[V::Element],
    tol: &[V::Element],
    max_it: usize,
    psd: &mut [V::Element],
    dof: &mut [V::Element],
    wts: &mut [V::Element],
    its: &mut [V::Element],
    conv: &mut [V::Element],
) {
    let bp = psd.len();
    let k = lam.len();
    let tol = V::splat(tol[0]);
    let mut j = 0;
    while j + V::LANES <= bp {
        let mut s = if k > 1 { (lane_at::<V>(pw, bp, 0, j) + lane_at::<V>(pw, bp, 1, j)) * V::HALF } else { lane_at::<V>(pw, bp, 0, j) };
        // 1 while iterating, 0 once stopped, and done = 1 where converged.
        let (mut act, mut done, mut it) = (V::ONE, V::ZERO, V::ZERO);
        for _ in 0..max_it {
            if !act.cmp_eq(V::ONE).any() {
                break;
            }
            it = it + act;
            let (num, den) = weigh_lanes::<V>(pw, bias, lam, bp, j, s, None);
            let zero_den = den.cmp_le(V::ZERO);
            let next = num / den;
            let step = next.cmp_gt(s).select(next - s, s - next);
            let live = act.cmp_eq(V::ONE);
            let ns = zero_den.select(s, next);
            s = live.select(ns, s);
            let c = step.cmp_le(tol * ns).select(V::ONE, zero_den.select(V::ONE, V::ZERO));
            let c = live.select(c, V::ZERO);
            done = c.cmp_eq(V::ONE).select(V::ONE, done);
            act = c.cmp_eq(V::ONE).select(V::ZERO, act);
        }
        let (_, den) = weigh_lanes::<V>(pw, bias, lam, bp, j, s, Some(&mut *wts));
        s.copy_to_slice(&mut psd[j..j + V::LANES]);
        (den + den).copy_to_slice(&mut dof[j..j + V::LANES]);
        it.copy_to_slice(&mut its[j..j + V::LANES]);
        done.copy_to_slice(&mut conv[j..j + V::LANES]);
        j += V::LANES;
    }
}

/// [`QuadraticInverse::fit`] with lanes = bins: `zr`, `zi` are the normalized
/// eigencoefficients (`K x bp`), `h` the three packed model columns, `ai` the 3 x 3
/// inverse normal matrix (row-major), `par = [W, W^2, W^4, m, K^2 - 3, K, sqrt2 / 2]`.
/// Outputs per bin as [`QuadraticFit`]'s fields, in its order. Every lane performs
/// `fit_packed`'s operations in its order (including the four-accumulator dot products).
#[allow(clippy::too_many_arguments)]
#[thermite::dispatch(V, outline)]
fn fit_kernel<V: FloatVector>(
    zr: &[V::Element],
    zi: &[V::Element],
    h: &[V::Element],
    ai: &[V::Element],
    par: &[V::Element],
    mt: &mut [V::Element],
    val: &mut [V::Element],
    slo: &mut [V::Element],
    cur: &mut [V::Element],
    vv: &mut [V::Element],
    sv: &mut [V::Element],
    cv: &mut [V::Element],
    cor: &mut [V::Element],
) {
    let bp = mt.len();
    let kk = h.len() / 3;
    let k = zr.len() / bp;
    let (w, w2, w4, moment, dof, kf, r2) =
        (V::splat(par[0]), V::splat(par[1]), V::splat(par[2]), V::splat(par[3]), V::splat(par[4]), V::splat(par[5]), V::splat(par[6]));
    let ai = &ai[..9];
    let s = [V::splat(ai[0]), V::splat(ai[1]), V::splat(ai[2]), V::splat(ai[3]), V::splat(ai[4]), V::splat(ai[5]), V::splat(ai[6]), V::splat(ai[7]), V::splat(ai[8])];
    let mut c = alloc::vec![V::ZERO; kk];
    let mut j = 0;
    while j + V::LANES <= bp {
        for p in 0..k {
            let (ar, aim) = (lane_at::<V>(zr, bp, p, j), lane_at::<V>(zi, bp, p, j));
            c[p * k + p] = V::ZERO + (ar * ar + aim * aim);
            for q in p + 1..k {
                let (br, bim) = (lane_at::<V>(zr, bp, q, j), lane_at::<V>(zi, bp, q, j));
                let pr = ar * br + aim * bim;
                let pi = aim * br - ar * bim;
                c[p * k + q] = V::ZERO + r2 * (pr + pr);
                c[q * k + p] = V::ZERO + r2 * (pi + pi);
            }
        }
        let b0 = dot_lanes::<V>(&h[..kk], &c);
        let b1 = dot_lanes::<V>(&h[kk..2 * kk], &c);
        let b2 = dot_lanes::<V>(&h[2 * kk..], &c);
        let x0 = s[0] * b0 + s[1] * b1 + s[2] * b2;
        let x1 = s[3] * b0 + s[4] * b1 + s[5] * b2;
        let x2 = s[6] * b0 + s[7] * b1 + s[8] * b2;
        let mut rss = V::ZERO;
        for (p, &cp) in c.iter().enumerate() {
            let e = cp - x0 * V::splat(h[p]) - x1 * V::splat(h[kk + p]) - x2 * V::splat(h[2 * kk + p]);
            rss = rss + e * e;
        }
        let sigma2 = rss / dof;
        let mut m = V::ZERO;
        for p in 0..k {
            m = m + c[p * k + p];
        }
        let m = m / kf;
        let curvature = x2 / w2;
        let curvature_var = sigma2 * s[8] / w4;
        let c2 = curvature * curvature;
        let rho = c2.cmp_gt(V::ZERO).select(c2 / (c2 + curvature_var), V::ZERO);
        let r = j..j + V::LANES;
        m.copy_to_slice(&mut mt[r.clone()]);
        x0.copy_to_slice(&mut val[r.clone()]);
        (x1 / w).copy_to_slice(&mut slo[r.clone()]);
        curvature.copy_to_slice(&mut cur[r.clone()]);
        (sigma2 * s[0]).copy_to_slice(&mut vv[r.clone()]);
        (sigma2 * s[4] / w2).copy_to_slice(&mut sv[r.clone()]);
        curvature_var.copy_to_slice(&mut cv[r.clone()]);
        (m - rho * moment * curvature).copy_to_slice(&mut cor[r]);
        j += V::LANES;
    }
}

/// `dotp` of a splatted row with per-lane values, in `dotp`'s summation order.
#[inline(always)]
fn dot_lanes<V: FloatVector>(x: &[V::Element], y: &[V]) -> V {
    let n = x.len();
    let full = n / 4 * 4;
    let mut s = [V::ZERO; 4];
    let mut i = 0;
    while i < full {
        s[0] = s[0] + V::splat(x[i]) * y[i];
        s[1] = s[1] + V::splat(x[i + 1]) * y[i + 1];
        s[2] = s[2] + V::splat(x[i + 2]) * y[i + 2];
        s[3] = s[3] + V::splat(x[i + 3]) * y[i + 3];
        i += 4;
    }
    let mut t = (s[0] + s[1]) + (s[2] + s[3]);
    while i < n {
        t = t + V::splat(x[i]) * y[i];
        i += 1;
    }
    t
}

/// [`Eigencoefficients::cross_spectrum`] with lanes = bins: all tables `K x bp`.
#[allow(clippy::too_many_arguments)]
#[thermite::dispatch(V, outline)]
fn cross_kernel<V: FloatVector>(
    xr: &[V::Element],
    xi: &[V::Element],
    yr: &[V::Element],
    yi: &[V::Element],
    wt: &[V::Element],
    re: &mut [V::Element],
    im: &mut [V::Element],
) {
    let bp = re.len();
    let k = xr.len() / bp;
    let mut j = 0;
    while j + V::LANES <= bp {
        let (mut a, mut b, mut den) = (V::ZERO, V::ZERO, V::ZERO);
        for t in 0..k {
            let w = lane_at::<V>(wt, bp, t, j);
            let (pr, pi) = (lane_at::<V>(xr, bp, t, j), lane_at::<V>(xi, bp, t, j));
            let (qr, qi) = (lane_at::<V>(yr, bp, t, j), lane_at::<V>(yi, bp, t, j));
            a = a + w * (pr * qr + pi * qi);
            b = b + w * (pr * qi - pi * qr);
            den = den + w;
        }
        (a / den).copy_to_slice(&mut re[j..j + V::LANES]);
        (b / den).copy_to_slice(&mut im[j..j + V::LANES]);
        j += V::LANES;
    }
}

/// Row `i` of a `rows x bp` table at lanes `j..j + LANES`.
#[inline(always)]
fn lane_at<V: FloatVector>(t: &[V::Element], bp: usize, i: usize, j: usize) -> V {
    V::from_slice(&t[i * bp + j..i * bp + j + V::LANES])
}

/// `(sum d_k^2 S_k, sum d_k^2)` at estimate `s`, optionally storing the `$d_k^2$`.
#[inline(always)]
fn weigh_lanes<V: FloatVector>(
    pw: &[V::Element],
    bias: &[V::Element],
    lam: &[V::Element],
    bp: usize,
    j: usize,
    s: V,
    mut out: Option<&mut [V::Element]>,
) -> (V, V) {
    let (mut num, mut den) = (V::ZERO, V::ZERO);
    for (i, &li) in lam.iter().enumerate() {
        let l = V::splat(li);
        let q = l * s + lane_at::<V>(bias, bp, i, j);
        let w = q.cmp_gt(V::ZERO).select(l * s * s / (q * q), V::ONE / l);
        if let Some(o) = out.as_deref_mut() {
            w.copy_to_slice(&mut o[i * bp + j..i * bp + j + V::LANES]);
        }
        num = num + w * lane_at::<V>(pw, bp, i, j);
        den = den + w;
    }
    (num, den)
}

/// The eigencoefficients `$y_k(f_j)$` of one record: `K` tapers by `L / 2 + 1` bins.
#[derive(Debug, Clone, PartialEq)]
pub struct Eigencoefficients<E> {
    count: usize,
    bins: usize,
    fft_len: usize,
    /// Real parts, taper-major (`re[k * bins + j]`).
    re: Vec<E>,
    /// Imaginary parts, as `re`.
    im: Vec<E>,
}

impl<E: FloatElement + ScalarMath> Eigencoefficients<E> {
    /// Tapers `x` with each of the tapers in `tapers` (taper-major, `K * x.len()` samples,
    /// as [`Dpss::tapers`] or [`sine_tapers`]) and transforms with `fft`, zero padded to
    /// `fft.len()`.
    ///
    /// # Panics
    ///
    /// If `x` is empty, `tapers.len()` is not a nonzero multiple of `x.len()`, or
    /// `fft.len() < x.len()`.
    pub fn new<F: FftBackend<E>>(x: &[E], tapers: &[E], fft: &mut F) -> Self {
        let n = x.len();
        assert!(n > 0, "empty record");
        assert!(!tapers.is_empty() && tapers.len().is_multiple_of(n), "tapers must be K rows of x.len() samples");
        let l = fft.len();
        assert!(l >= n, "FFT shorter than the record");
        let count = tapers.len() / n;
        let bins = l / 2 + 1;
        let mut buf = vec![E::ZERO; l];
        let (mut re, mut im) = (vec![E::ZERO; count * bins], vec![E::ZERO; count * bins]);
        for (k, v) in tapers.chunks_exact(n).enumerate() {
            for ((b, &xi), &vi) in buf.iter_mut().zip(x).zip(v) {
                *b = xi * vi;
            }
            fft.forward(&buf, &mut re[k * bins..(k + 1) * bins], &mut im[k * bins..(k + 1) * bins]);
        }
        Self { count, bins, fft_len: l, re, im }
    }

    /// Number of tapers `K`.
    #[thermite::no_panic]
    pub fn count(&self) -> usize {
        self.count
    }

    /// Number of bins, `L / 2 + 1`. Bin `j` is frequency `j / L`.
    #[thermite::no_panic]
    pub fn bins(&self) -> usize {
        self.bins
    }

    /// The FFT length `L`.
    pub fn fft_len(&self) -> usize {
        self.fft_len
    }

    /// `$(\mathrm{Re}\, y_k, \mathrm{Im}\, y_k)$` over the bins.
    ///
    /// # Panics
    ///
    /// If `k >= count`.
    pub fn taper(&self, k: usize) -> (&[E], &[E]) {
        assert!(k < self.count, "taper index out of range");
        let r = k * self.bins..(k + 1) * self.bins;
        (&self.re[r.clone()], &self.im[r])
    }

    /// The eigenspectrum `$S_k(f_j) = |y_k(f_j)|^2$`.
    fn power(&self, k: usize, j: usize) -> E {
        let i = k * self.bins + j;
        self.re[i] * self.re[i] + self.im[i] * self.im[i]
    }

    /// The eigenspectrum `$S_k = |y_k|^2$` over the bins.
    ///
    /// # Panics
    ///
    /// If `k >= count`.
    pub fn eigenspectrum(&self, k: usize) -> Vec<E> {
        assert!(k < self.count, "taper index out of range");
        (0..self.bins).map(|j| self.power(k, j)).collect()
    }

    /// The equally weighted estimate `$\frac1K \sum_k S_k$` (`2K` degrees of freedom for
    /// white Gaussian data).
    pub fn psd(&self) -> Vec<E> {
        self.psd_weighted(&vec![E::ONE; self.count])
    }

    /// `$\sum_k w_k S_k / \sum_k w_k$` with one fixed weight per taper (such as
    /// [`parabolic_weights`] for sine tapers, or the concentrations, Thomson's eq 3.7
    /// weighting up to normalization).
    ///
    /// # Panics
    ///
    /// If `weights.len() != count` or the weights sum to zero.
    pub fn psd_weighted(&self, weights: &[E]) -> Vec<E> {
        assert!(weights.len() == self.count, "one weight per taper");
        let total = weights.iter().fold(E::ZERO, |s, &w| s + w);
        assert!(total != E::ZERO, "weights sum to zero");
        let inv = E::ONE / total;
        (0..self.bins)
            .map(|j| (0..self.count).fold(E::ZERO, |s, k| s + weights[k] * self.power(k, j)) * inv)
            .collect()
    }

    /// Thomson's adaptive estimate (eq 5.2 to 5.5) for DPSS eigencoefficients, with the
    /// broad-band bias of taper `k` taken as `$B_k = \sigma^2 (1 - \lambda_k)$` at every
    /// frequency (the bound of eq 4.7, Thomson's initial estimate). `variance` is
    /// `$\sigma^2$`, the process variance (the mean square of a zero-mean record, see
    /// [`multitaper_psd`]). Per bin, from `$\hat S = (S_0 + S_1) / 2$`, iterates
    ///
    /// ```math
    /// d_k = \frac{\sqrt{\lambda_k}\, \hat S}{\lambda_k \hat S + B_k}, \qquad
    /// \hat S \leftarrow \frac{\sum_k d_k^2 S_k}{\sum_k d_k^2}
    /// ```
    ///
    /// until `$\hat S$` moves by at most `options.tolerance` relative. The limit is the root
    /// of eq 5.4 and lies between the smallest and largest `$S_k$`. Degrees of freedom are
    /// `$\nu = 2 \sum_k d_k^2$` (eq 5.5): about `2K` where the bias is negligible, fewer
    /// where leakage dominates.
    ///
    /// # Panics
    ///
    /// If `dpss.count != count` or `dpss` has no concentrations ([`dpss_tapers`](super::dpss_tapers)).
    pub fn psd_adaptive(&self, dpss: &Dpss<E>, variance: E, options: AdaptiveOptions<E>) -> AdaptivePsd<E> {
        self.check_dpss(dpss);
        self.adapt(&dpss.concentrations, |k, _| variance * dpss.leakage[k], options)
    }

    /// [`psd_adaptive`](Self::psd_adaptive) followed by Thomson's refinement of the bias
    /// (eq 5.6): `$B_k(f) = \int_{|\xi| > W} |V_k(\xi)|^2 \hat S(f + \xi)\, d\xi$`, the
    /// first estimate seen through the out-of-band part of taper `k`'s spectral window
    /// (`$V_k$` its transform), evaluated as a circular convolution on the `L`-point grid,
    /// then a second adaptive pass from the same start. Thomson asks for `$L$` well above
    /// `$2N$` here: the convolution is circular, and `$B_k$` is extrapolated beyond the record.
    ///
    /// # Panics
    ///
    /// As [`psd_adaptive`](Self::psd_adaptive), and if `fft.len()` differs from the length the
    /// eigencoefficients were computed with.
    pub fn psd_adaptive_refined<F: FftBackend<E>>(
        &self,
        dpss: &Dpss<E>,
        variance: E,
        options: AdaptiveOptions<E>,
        fft: &mut F,
    ) -> AdaptivePsd<E> {
        self.check_dpss(dpss);
        assert!(fft.len() == self.fft_len, "FFT length differs from the eigencoefficients'");
        let first = self.psd_adaptive(dpss, variance, options);
        let (l, bins) = (self.fft_len, self.bins);
        let (mut sr, mut si) = (vec![E::ZERO; bins], vec![E::ZERO; bins]);
        let mut full = vec![E::ZERO; l];
        circle(&first.psd, &mut full);
        fft.forward(&full, &mut sr, &mut si);
        let spectra = TaperSpectra::new(&dpss.tapers, dpss.len, fft);
        let (mut wr, mut wi) = (vec![E::ZERO; bins], vec![E::ZERO; bins]);
        let mut w = vec![E::ZERO; bins];
        let mut out = vec![E::ZERO; l];
        let mut bias = vec![E::ZERO; self.count * bins];
        let inv = E::ONE / int::<E>(l);
        let cut = dpss.half_bandwidth;
        for k in 0..self.count {
            for (j, wj) in w.iter_mut().enumerate() {
                let outer = int::<E>(j) * inv > cut;
                *wj = if outer { spectra.power(k, j) * inv } else { E::ZERO };
            }
            circle(&w, &mut full);
            fft.forward(&full, &mut wr, &mut wi);
            for j in 0..bins {
                let (a, b) = (wr[j] * sr[j] - wi[j] * si[j], wr[j] * si[j] + wi[j] * sr[j]);
                wr[j] = a;
                wi[j] = b;
            }
            fft.inverse(&wr, &wi, &mut out);
            for j in 0..bins {
                let b = out[j] * inv;
                bias[k * bins + j] = if b > E::ZERO { b } else { E::ZERO };
            }
        }
        self.adapt(&dpss.concentrations, |k, j| bias[k * bins + j], options)
    }

    fn check_dpss(&self, dpss: &Dpss<E>) {
        assert!(dpss.count == self.count, "taper count differs from the eigencoefficients'");
        assert!(dpss.concentrations.len() == self.count, "DPSS without concentrations");
    }

    /// The adaptive iteration with bias `bias(k, j)`: lanes = bins for `f32` / `f64`
    /// ([`adapt_kernel`], the same operations in the same order), scalar otherwise.
    fn adapt(&self, lam: &[E], bias: impl Fn(usize, usize) -> E, options: AdaptiveOptions<E>) -> AdaptivePsd<E> {
        let (count, bins) = (self.count, self.bins);
        let bp = bins.next_multiple_of(PAD);
        // Padding lanes: unit power, zero bias (they converge at once).
        let mut pw = vec![E::ONE; count * bp];
        let mut bt = vec![E::ZERO; count * bp];
        for k in 0..count {
            for j in 0..bins {
                pw[k * bp + j] = self.power(k, j);
                bt[k * bp + j] = bias(k, j);
            }
        }
        let lamv = lam.to_vec();
        let tolv = vec![options.tolerance];
        let max_it = options.max_iterations;
        let (mut psd_p, mut dof_p, mut w_p) = (vec![E::ZERO; bp], vec![E::ZERO; bp], vec![E::ZERO; count * bp]);
        let (mut its_p, mut conv_p) = (vec![E::ZERO; bp], vec![E::ZERO; bp]);
        let done = native_lanes!(E; [pw, bt, lamv, tolv]; [psd_p, dof_p, w_p, its_p, conv_p]; [max_it: usize];
            adapt_kernel(pw, bt, lamv, tolv, max_it, psd_p, dof_p, w_p, its_p, conv_p));
        if done {
            let mut weights = vec![E::ZERO; count * bins];
            for k in 0..count {
                weights[k * bins..(k + 1) * bins].copy_from_slice(&w_p[k * bp..k * bp + bins]);
            }
            let iterations = its_p[..bins].iter().map(|&i| floor_to(i, max_it.max(1))).max().unwrap_or(0);
            let unconverged = conv_p[..bins].iter().filter(|&&c| c != E::ONE).count();
            psd_p.truncate(bins);
            dof_p.truncate(bins);
            return AdaptivePsd {
                psd: psd_p,
                dof: dof_p,
                weights,
                iterations,
                unconverged,
            };
        }
        let mut psd = vec![E::ZERO; bins];
        let mut dof = vec![E::ZERO; bins];
        let mut weights = vec![E::ZERO; count * bins];
        let (mut iterations, mut unconverged) = (0, 0);
        let mut d2 = vec![E::ZERO; count];
        // d_k^2 at estimate s. Returns sum d_k^2 S_k and sum d_k^2.
        let weigh = |s: E, j: usize, d2: &mut [E]| {
            let (mut num, mut den) = (E::ZERO, E::ZERO);
            for k in 0..count {
                let q = lam[k] * s + bias(k, j);
                let w = if q > E::ZERO { lam[k] * s * s / (q * q) } else { E::ONE / lam[k] };
                d2[k] = w;
                num = num + w * self.power(k, j);
                den = den + w;
            }
            (num, den)
        };
        for j in 0..bins {
            let mut s = if count > 1 { (self.power(0, j) + self.power(1, j)) * E::FRAC_1_2 } else { self.power(0, j) };
            let mut converged = false;
            let mut it = 0;
            while it < options.max_iterations {
                it += 1;
                let (num, den) = weigh(s, j, &mut d2);
                if den <= E::ZERO {
                    converged = true;
                    break;
                }
                let next = num / den;
                let step = if next > s { next - s } else { s - next };
                s = next;
                if step <= options.tolerance * s {
                    converged = true;
                    break;
                }
            }
            iterations = iterations.max(it);
            if !converged {
                unconverged += 1;
            }
            let (_, den) = weigh(s, j, &mut d2);
            psd[j] = s;
            dof[j] = den + den;
            for k in 0..count {
                weights[k * bins + j] = d2[k];
            }
        }
        AdaptivePsd {
            psd,
            dof,
            weights,
            iterations,
            unconverged,
        }
    }

    /// Jackknife variance of `$\ln \hat S$` over tapers (D. J. Thomson and A. D. Chave,
    /// "Jackknifed error estimates for spectra, coherences, and transfer functions", in
    /// S. Haykin (ed.), Advances in Spectrum Analysis and Array Processing, Prentice Hall
    /// 1991): with `$\hat S_{(i)}$` the weighted average leaving out taper `i` (same
    /// weights, not readapted),
    ///
    /// ```math
    /// \widehat{\mathrm{var}}\{\ln \hat S\} = \frac{K - 1}{K} \sum_{i=0}^{K-1}
    /// \left(\ln \hat S_{(i)} - \overline{\ln \hat S_{(\cdot)}}\right)^2 ,
    /// ```
    ///
    /// the standard delete-one jackknife factor `(K - 1) / K` (B. Efron, "The Jackknife,
    /// the Bootstrap and Other Resampling Plans", SIAM 1982). Some implementations use
    /// `$(K-1)^2 / (K (K - 1/2))$` instead. `weights` are per taper and bin (`K * bins`,
    /// as [`AdaptivePsd::weights`]). `None` weighs the tapers equally. A confidence
    /// interval treats the result as Student-t with `K - 1` degrees of freedom. Bins with a
    /// zero leave-one-out estimate give infinities or NaN.
    ///
    /// # Panics
    ///
    /// If `count < 2` or `weights` has the wrong length.
    pub fn jackknife_log_variance(&self, weights: Option<&[E]>) -> Vec<E> {
        let (count, bins) = (self.count, self.bins);
        assert!(count >= 2, "the jackknife needs two tapers");
        if let Some(w) = weights {
            assert!(w.len() == count * bins, "weights must be K * bins");
        }
        let wt = |k: usize, j: usize| weights.map_or(E::ONE, |w| w[k * bins + j]);
        let kk = int::<E>(count);
        let factor = (kk - E::ONE) / kk;
        let mut logs = vec![E::ZERO; count];
        (0..bins)
            .map(|j| {
                let (mut num, mut den) = (E::ZERO, E::ZERO);
                for k in 0..count {
                    num = num + wt(k, j) * self.power(k, j);
                    den = den + wt(k, j);
                }
                let mut mean = E::ZERO;
                for (i, li) in logs.iter_mut().enumerate() {
                    let w = wt(i, j);
                    *li = ((num - w * self.power(i, j)) / (den - w)).scalar_ln();
                    mean = mean + *li;
                }
                mean = mean / kk;
                logs.iter().fold(E::ZERO, |s, &li| s + (li - mean) * (li - mean)) * factor
            })
            .collect()
    }

    /// Thomson's harmonic F-test (eq 13.5 and 13.10). At each bin the line amplitude is
    /// the regression of the eigencoefficients on the tapers' DC values `$U_k = \sum_n
    /// v^{(k)}_n$`,
    ///
    /// ```math
    /// \hat\mu(f) = \frac{\sum_k U_k\, y_k(f)}{\sum_k U_k^2}, \qquad
    /// F(f) = \frac{(K - 1)\, |\hat\mu(f)|^2 \sum_k U_k^2}{\sum_k |y_k(f) - \hat\mu(f) U_k|^2},
    /// ```
    ///
    /// distributed as `F(2, 2K - 2)` where there is no line ([`f_test_threshold`]). A real
    /// sinusoid `$A \cos(2\pi f_0 n + \phi)$` gives `$\hat\mu(f_0) \approx (A/2) e^{i\phi}$`.
    /// `tapers` are those the eigencoefficients were computed with.
    ///
    /// # Panics
    ///
    /// If `tapers.len()` is not `count` rows, or every `$U_k$` is zero.
    pub fn f_test(&self, tapers: &[E]) -> HarmonicFTest<E> {
        let u = dc_values(tapers, self.count);
        let su2 = u.iter().fold(E::ZERO, |s, &x| s + x * x);
        assert!(su2 > E::ZERO, "no taper has a DC component");
        let km1 = int::<E>(self.count - 1);
        let bins = self.bins;
        let (mut f, mut mu_re, mut mu_im) = (vec![E::ZERO; bins], vec![E::ZERO; bins], vec![E::ZERO; bins]);
        for j in 0..bins {
            let (mut a, mut b) = (E::ZERO, E::ZERO);
            for (k, &uk) in u.iter().enumerate() {
                a = a + uk * self.re[k * bins + j];
                b = b + uk * self.im[k * bins + j];
            }
            let (mr, mi) = (a / su2, b / su2);
            let mut resid = E::ZERO;
            for (k, &uk) in u.iter().enumerate() {
                let (dr, di) = (self.re[k * bins + j] - mr * uk, self.im[k * bins + j] - mi * uk);
                resid = resid + dr * dr + di * di;
            }
            f[j] = km1 * (mr * mr + mi * mi) * su2 / resid;
            mu_re[j] = mr;
            mu_im[j] = mi;
        }
        HarmonicFTest { f, mu_re, mu_im }
    }

    /// Removes the lines at bins `lines` (as [`HarmonicFTest::lines`]) from the
    /// eigencoefficients, and returns the line spectrum to add back (Thomson eq 13.11):
    /// each line's expected eigencoefficients `$\hat\mu V_k(f - f_0) + \bar{\hat\mu}
    /// V_k(f + f_0)$` (the line and its negative-frequency image; `$V_k$` is taper `k`'s
    /// transform) are subtracted at every bin, with `$\hat\mu$` from `ftest` (all lines are
    /// estimated from the original coefficients, so they should be at least `2W` apart).
    /// The returned density is `$|\hat\mu|^2 L$` at each line bin and zero elsewhere: the
    /// line's power `$|\hat\mu|^2$` as the area of one bin. A spectrum of the residual
    /// coefficients plus this is Thomson's reshaped spectrum (he averages the residual with
    /// equal weights).
    ///
    /// # Panics
    ///
    /// If `tapers.len()` is not `count` rows of the record length, `fft.len()` differs from
    /// the eigencoefficients', `ftest` has another number of bins, or a line bin is DC,
    /// Nyquist or out of range.
    pub fn remove_lines<F: FftBackend<E>>(
        &mut self,
        lines: &[usize],
        ftest: &HarmonicFTest<E>,
        tapers: &[E],
        fft: &mut F,
    ) -> Vec<E> {
        let (count, bins, l) = (self.count, self.bins, self.fft_len);
        assert!(fft.len() == l, "FFT length differs from the eigencoefficients'");
        assert!(ftest.f.len() == bins, "F-test of another length");
        assert!(tapers.len().is_multiple_of(count), "tapers must be K rows");
        let spectra = TaperSpectra::new(tapers, tapers.len() / count, fft);
        let mut line = vec![E::ZERO; bins];
        for &j0 in lines {
            assert!(j0 > 0 && j0 + 1 < bins, "line bins must lie strictly between DC and Nyquist");
            let (mr, mi) = (ftest.mu_re[j0], ftest.mu_im[j0]);
            line[j0] = line[j0] + (mr * mr + mi * mi) * int::<E>(l);
            for k in 0..count {
                for j in 0..bins {
                    // mu V_k(f_j - f_0)
                    let (vr, vi) = spectra.at(k, j as isize - j0 as isize);
                    let (mut pr, mut pi) = (mr * vr - mi * vi, mr * vi + mi * vr);
                    // conj(mu) V_k(f_j + f_0)
                    let (wr, wi) = spectra.at(k, (j + j0) as isize);
                    pr = pr + (mr * wr + mi * wi);
                    pi = pi + (mr * wi - mi * wr);
                    self.re[k * bins + j] = self.re[k * bins + j] - pr;
                    self.im[k * bins + j] = self.im[k * bins + j] - pi;
                }
            }
        }
        line
    }
}

/// Settings of the adaptive weighting.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdaptiveOptions<E> {
    /// Stop when the estimate moves by at most this fraction of itself (Thomson used 5
    /// percent).
    pub tolerance: E,
    /// Iterations per bin before giving up (counted in [`AdaptivePsd::unconverged`]).
    pub max_iterations: usize,
}

impl<E: FloatElement> Default for AdaptiveOptions<E> {
    fn default() -> Self {
        Self {
            tolerance: E::from_ratio(1, 1_000_000),
            max_iterations: 100,
        }
    }
}

/// An adaptively weighted multitaper estimate.
#[derive(Debug, Clone, PartialEq)]
pub struct AdaptivePsd<E> {
    /// The spectrum per bin (two-sided density, see the module docs).
    pub psd: Vec<E>,
    /// Degrees of freedom `$\nu = 2 \sum_k d_k^2$` per bin.
    pub dof: Vec<E>,
    /// `$d_k^2$` per taper and bin (`weights[k * bins + j]`), for
    /// [`Eigencoefficients::jackknife_log_variance`].
    pub weights: Vec<E>,
    /// The most iterations any bin took.
    pub iterations: usize,
    /// Bins that hit the iteration limit.
    pub unconverged: usize,
}

/// The harmonic F-test of [`Eigencoefficients::f_test`].
#[derive(Debug, Clone, PartialEq)]
pub struct HarmonicFTest<E> {
    /// `F(f_j)`.
    pub f: Vec<E>,
    /// `$\mathrm{Re}\, \hat\mu(f_j)$`.
    pub mu_re: Vec<E>,
    /// `$\mathrm{Im}\, \hat\mu(f_j)$`.
    pub mu_im: Vec<E>,
}

impl<E: FloatElement> HarmonicFTest<E> {
    /// Bins strictly between DC and Nyquist where `F` exceeds `threshold` and both
    /// neighbours (so a line spread over adjacent bins is reported once, at its peak).
    pub fn lines(&self, threshold: E) -> Vec<usize> {
        let f = &self.f;
        (1..f.len().saturating_sub(1))
            .filter(|&j| f[j] > threshold && f[j] > f[j - 1] && f[j] > f[j + 1])
            .collect()
    }
}

/// The `$1 - \alpha$` quantile of `F(2, 2K - 2)`, the level the harmonic F-test of `K`
/// tapers exceeds with probability `alpha` at a bin without a line. Closed form for two
/// numerator degrees of freedom: `$(K - 1)(\alpha^{-1/(K-1)} - 1)$`. Over `B` bins expect
/// about `$\alpha B$` false detections.
///
/// # Panics
///
/// If `tapers < 2` or `alpha` is not in `(0, 1)`.
pub fn f_test_threshold<E: FloatElement + ScalarMath>(tapers: usize, alpha: E) -> E {
    assert!(tapers >= 2, "the F-test needs two tapers");
    assert!(alpha > E::ZERO && alpha < E::ONE, "alpha must be in (0, 1)");
    let km1 = int::<E>(tapers - 1);
    km1 * (-alpha.scalar_ln() / km1).scalar_exp_m1()
}

/// Thomson's adaptive multitaper spectrum of `x` under the DPSS `dpss` (of length
/// `x.len()`), with `$\sigma^2$` the mean square of `x` and default options: a shorthand
/// for [`Eigencoefficients::new`] and [`Eigencoefficients::psd_adaptive`]. Remove the
/// mean first if `x` is not zero-mean. Bin `j` is frequency `j / fft.len()`.
///
/// # Panics
///
/// As [`Eigencoefficients::new`] and [`Eigencoefficients::psd_adaptive`], and if
/// `dpss.len != x.len()`.
pub fn multitaper_psd<E: FloatElement + ScalarMath, F: FftBackend<E>>(x: &[E], dpss: &Dpss<E>, fft: &mut F) -> AdaptivePsd<E> {
    assert!(dpss.len == x.len(), "taper length differs from the record");
    let coeffs = Eigencoefficients::new(x, &dpss.tapers, fft);
    let ms = x.iter().fold(E::ZERO, |s, &v| s + v * v) / int::<E>(x.len());
    coeffs.psd_adaptive(dpss, ms, AdaptiveOptions::default())
}

/// Settings of [`sine_psd_adaptive`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SineAdaptiveOptions<E> {
    /// Tapers of the pilot estimate. 0 picks `$\lfloor 3 + \sqrt{f N} / 5 \rfloor$` with
    /// `f` the smoothing factor.
    pub pilot_tapers: usize,
    /// Refinement passes after the pilot (each re-estimates the taper counts from the
    /// previous spectrum).
    pub iterations: usize,
    /// Smoothing factor `f`: the optimal taper count scales with `$f^{2/5}$`.
    pub smoothing: E,
}

impl<E: FloatElement> Default for SineAdaptiveOptions<E> {
    fn default() -> Self {
        Self {
            pilot_tapers: 0,
            iterations: 2,
            smoothing: E::ONE,
        }
    }
}

/// A sine multitaper spectrum with a taper count per bin.
#[derive(Debug, Clone, PartialEq)]
pub struct SinePsd<E> {
    /// Two-sided density at `$f_m = m / (N + 1)$`, `m = 0 \dots \lfloor (N+1)/2 \rfloor`.
    pub psd: Vec<E>,
    /// Tapers used at each bin.
    pub tapers: Vec<usize>,
}

/// The parabolically weighted sine multitaper spectrum ([`sine_tapers`],
/// [`parabolic_weights`]) of `x` with `tapers[m]` tapers at bin `m`, from a single FFT:
/// the eigencoefficient of sine taper `k` at `$f_m = m / (N + 1)$` is `$(X_{2m-k} -
/// X_{2m+k}) / (i \sqrt{2 (N+1)})$` up to a common phase, with `X` the DFT of length
/// `2(N + 1)` of `x` delayed by one sample (K. S. Riedel and A. Sidorenko 1995, with the
/// single-FFT form is R. L. Parker's). Bin `m` is frequency `m / (N + 1)`.
///
/// # Panics
///
/// If `x` is empty, `fft.len() != 2 (x.len() + 1)`, `tapers` is not `$\lfloor (N+1)/2
/// \rfloor + 1$` long, or a count is 0 or above `N`.
pub fn sine_psd<E: FloatElement + ScalarMath, F: FftBackend<E>>(x: &[E], tapers: &[usize], fft: &mut F) -> Vec<E> {
    let spec = SineSpectrum::new(x, fft);
    assert!(tapers.len() == spec.bins, "one taper count per bin");
    spec.psd(tapers)
}

/// Riedel and Sidorenko's adaptive sine multitaper estimate, with the taper count at
/// each frequency chosen to minimize the mean square error of the local estimate (K. S.
/// Riedel and A. Sidorenko, "Minimum bias multiple taper spectral estimation", IEEE
/// Trans. Signal Process. 43(1), 1995: the optimal count grows like `$|S/S''|^{2/5}$`),
/// by R. L. Parker's algorithm (A. J. Barbour and R. L. Parker, "psd: Adaptive, sine
/// multitaper power spectral density estimation for R", Computers and Geosciences 63,
/// 2014): from a pilot estimate with a fixed
/// count, each pass fits a parabola to `$\ln S$` over `$\pm 1.4 K$` bins (reflected at
/// the ends), takes `$R = (\ln S)'' + ((\ln S)')^2 = S''/S$`, its sampling spread
/// `$\sigma_R$`, and the count `$K = 3.437\, f^{2/5} / (R^2 + 1.4 \sigma_R^2)^{1/5}$`
/// (per-bin units), clipped to rise at most one per bin away from each local minimum,
/// floored at 3 and capped at `N`. Bins as [`sine_psd`].
///
/// # Panics
///
/// As [`sine_psd`].
pub fn sine_psd_adaptive<E: FloatElement + ScalarMath, F: FftBackend<E>>(
    x: &[E],
    options: SineAdaptiveOptions<E>,
    fft: &mut F,
) -> SinePsd<E> {
    let spec = SineSpectrum::new(x, fft);
    let (n, nf) = (x.len(), spec.bins);
    let pilot = if options.pilot_tapers > 0 {
        options.pilot_tapers
    } else {
        // floor(3 + sqrt(f N) / 5)
        let v = int::<E>(3) + (options.smoothing * int::<E>(n)).scalar_sqrt() / int::<E>(5);
        floor_to(v, n)
    };
    let mut kopt = vec![pilot.clamp(1, n); nf];
    let mut psd = spec.psd(&kopt);
    let mut opt = vec![E::ZERO; nf];
    let mut y = vec![E::ZERO; nf];
    let c2 = E::from_ratio(3437, 1000);
    let f2 = options.smoothing * options.smoothing;
    for _ in 0..options.iterations {
        for (yi, &p) in y.iter_mut().zip(&psd) {
            *yi = p.scalar_ln();
        }
        for j in 0..nf {
            let k = kopt[j];
            // floor(1.4 k) in floating point, as the reference implementations.
            let span = floor_to(int::<E>(k) * E::from_ratio(14, 10), 2 * n).max(1);
            let (d1, d2) = parabola(&y, j, span);
            let r = d2 + d1 * d1;
            let ak = int::<E>(k) / int::<E>(2 * span);
            let ak2 = ak * ak;
            let ak5 = ak2 * ak2 * ak;
            let phi = int::<E>(720) * ak5 * (E::ONE - E::from_ratio(1286, 1000) * ak + E::from_ratio(476, 1000) * ak2 * ak - E::from_ratio(909, 10000) * ak5);
            let kf = int::<E>(k);
            let sig2 = phi / (kf * kf * kf * kf * kf);
            let den = (r * r + E::from_ratio(14, 10) * sig2) / f2;
            // c2 / den^(1/5)
            opt[j] = c2 * (-(den.scalar_ln()) / int::<E>(5)).scalar_exp();
        }
        curb(&mut opt);
        for (k, &o) in kopt.iter_mut().zip(&opt) {
            *k = floor_to(o, n).max(3).min(n);
        }
        psd = spec.psd(&kopt);
    }
    SinePsd { psd, tapers: kopt }
}

/// The DFT of length `2 (N + 1)` of `x` delayed by one sample.
struct SineSpectrum<E> {
    n: usize,
    bins: usize,
    re: Vec<E>,
    im: Vec<E>,
}

impl<E: FloatElement + ScalarMath> SineSpectrum<E> {
    fn new<F: FftBackend<E>>(x: &[E], fft: &mut F) -> Self {
        let n = x.len();
        assert!(n > 0, "empty record");
        let l = 2 * (n + 1);
        assert!(fft.len() == l, "the sine multitaper needs an FFT of length 2 (N + 1)");
        let mut buf = vec![E::ZERO; l];
        buf[1..=n].copy_from_slice(x);
        let (mut re, mut im) = (vec![E::ZERO; n + 2], vec![E::ZERO; n + 2]);
        fft.forward(&buf, &mut re, &mut im);
        Self { n, bins: n.div_ceil(2) + 1, re, im }
    }

    /// `X_i` for any integer `i` (period `2 (N + 1)`, Hermitian).
    fn at(&self, i: isize) -> (E, E) {
        let l = 2 * (self.n as isize + 1);
        let i = i.rem_euclid(l) as usize;
        if i <= self.n + 1 { (self.re[i], self.im[i]) } else { (self.re[l as usize - i], -self.im[l as usize - i]) }
    }

    fn psd(&self, tapers: &[usize]) -> Vec<E> {
        let scale = E::ONE / int::<E>(2 * (self.n + 1));
        tapers
            .iter()
            .enumerate()
            .map(|(m, &kk)| {
                assert!(kk > 0 && kk <= self.n, "taper count must be in 1..=N");
                let k2 = int::<E>(kk * kk);
                let (mut num, mut den) = (E::ZERO, E::ZERO);
                for k in 1..=kk {
                    let (ar, ai) = self.at(2 * m as isize - k as isize);
                    let (br, bi) = self.at(2 * m as isize + k as isize);
                    let (zr, zi) = (ar - br, ai - bi);
                    let w = E::ONE - int::<E>((k - 1) * (k - 1)) / k2;
                    num = num + w * (zr * zr + zi * zi);
                    den = den + w;
                }
                num / den * scale
            })
            .collect()
    }
}

/// First and second derivative (per bin) at `j` of the least-squares parabola through
/// `y[j - span..=j + span]`, reflected at both ends (`y[-i] = y[i]`, `y[n-1+i] =
/// y[n-1-i]`), in the orthogonal basis `1, t, t^2 - (L^2 - 1)/12`.
fn parabola<E: FloatElement>(y: &[E], j: usize, span: usize) -> (E, E) {
    let n = y.len() as isize;
    let l = 2 * span + 1;
    let el = int::<E>(l);
    let gamma = (el * el - E::ONE) / int::<E>(12);
    let u1 = el * (el * el - E::ONE) / int::<E>(12);
    let u2 = el * (el * el - E::ONE) * (el * el - int::<E>(4)) / int::<E>(180);
    let (mut d1, mut d2) = (E::ZERO, E::ZERO);
    for o in -(span as isize)..=span as isize {
        let mut i = j as isize + o;
        if i < 0 {
            i = -i;
        }
        if i > n - 1 {
            i = 2 * (n - 1) - i;
        }
        let i = i.clamp(0, n - 1) as usize;
        let t = E::from_int(o as thermite::LargeInt);
        d1 = d1 + t * y[i];
        d2 = d2 + (t * t - gamma) * y[i];
    }
    (d1 / u1, (d2 + d2) / u2)
}

/// Clips `v` below `v[k] + |j - k|` around each strict interior local minimum `k` (out
/// to `min(v[k], 20)` bins), so the taper count rises at most one per bin from a valley.
fn curb<E: FloatElement>(v: &mut [E]) {
    let n = v.len();
    for j in 1..n.saturating_sub(1) {
        if v[j] < v[j + 1] && v[j] < v[j - 1] {
            let vloc = v[j];
            let kmax = floor_to(vloc, 20) as isize;
            for k in -kmax..=kmax {
                let j2 = j as isize + k;
                if j2 >= 0 && (j2 as usize) < n {
                    let c = vloc + int::<E>(k.unsigned_abs());
                    if c < v[j2 as usize] {
                        v[j2 as usize] = c;
                    }
                }
            }
        }
    }
}

/// `floor(min(v, cap))` as an integer, 0 for negative or NaN `v`.
#[thermite::no_panic]
fn floor_to<E: FloatElement>(v: E, cap: usize) -> usize {
    // Also catches NaN.
    if v.partial_cmp(&E::ONE).is_none_or(|o| o == core::cmp::Ordering::Less) {
        return 0;
    }
    let (mut lo, mut hi) = (1usize, cap);
    if int::<E>(hi) <= v {
        return hi;
    }
    // int(lo) <= v < int(hi)
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if int::<E>(mid) <= v {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

/// The first `count` sine tapers of length `len` (Riedel and Sidorenko 1995),
/// taper-major:
///
/// ```math
/// v^{(k)}_n = \sqrt{\frac{2}{N + 1}} \sin \frac{\pi (k + 1)(n + 1)}{N + 1},
/// \qquad k = 0 \dots K - 1, \quad n = 0 \dots N - 1 ,
/// ```
///
/// an orthonormal family (the DST-I basis) whose `k`-th member has local bias `$\int f^2
/// |V_k(f)|^2 df \approx (k + 1)^2 / (4 N^2)$`, close to the minimum-bias tapers. Their
/// far sidelobes decay more slowly than the DPSS', so they suit smooth spectra rather
/// than a high dynamic range. Use with equal or [`parabolic_weights`].
///
/// # Panics
///
/// If `len == 0`, `count == 0` or `count > len`.
pub fn sine_tapers<E: FloatElement + ScalarMath>(len: usize, count: usize) -> Vec<E> {
    assert!(len > 0 && count > 0 && count <= len, "need 0 < count <= len");
    let p = len + 1;
    let scale = (int::<E>(2) / int::<E>(p)).scalar_sqrt();
    let mut out = Vec::with_capacity(count * len);
    for k in 1..=count {
        for n in 1..=len {
            // sin(pi r / p) with r = k n reduced mod 2p, so the argument stays exact.
            let r = (k * n) % (2 * p);
            out.push(scale * (int::<E>(r) / int::<E>(p)).scalar_sin_pi());
        }
    }
    out
}

/// Riedel and Sidorenko's parabolic taper weights `$w_k \propto 1 - k^2 / K^2$`, `k = 0
/// \dots K - 1`, normalized to sum to 1: they minimize the expected squared error of the
/// equivalent kernel smoother and make the estimate smooth in frequency. (The paper writes
/// `$1 - j^2/K^2$` over `$j = 1 \dots K$`, which zeroes the last taper. This counts from
/// zero, as R's `psd` package does, so every taper contributes.)
///
/// # Panics
///
/// If `count == 0`.
pub fn parabolic_weights<E: FloatElement>(count: usize) -> Vec<E> {
    assert!(count > 0, "need a taper");
    let k2 = int::<E>(count * count);
    let mut w: Vec<E> = (0..count).map(|k| E::ONE - int::<E>(k * k) / k2).collect();
    let total = w.iter().fold(E::ZERO, |s, &x| s + x);
    for x in &mut w {
        *x = *x / total;
    }
    w
}

/// `$U_k = \sum_n v^{(k)}_n$`, summed in mirrored pairs so an antisymmetric taper gives
/// exactly zero.
fn dc_values<E: FloatElement>(tapers: &[E], count: usize) -> Vec<E> {
    assert!(count > 0 && tapers.len().is_multiple_of(count), "tapers must be K rows");
    let n = tapers.len() / count;
    tapers
        .chunks_exact(n)
        .map(|v| {
            let mut s = E::ZERO;
            for t in 0..n / 2 {
                s = s + (v[t] + v[n - 1 - t]);
            }
            if !n.is_multiple_of(2) {
                s = s + v[n / 2];
            }
            s
        })
        .collect()
}

/// The tapers' transforms `$V_k(f_j)$` on the FFT grid, `j = 0 \dots L/2`.
struct TaperSpectra<E> {
    bins: usize,
    len: usize,
    re: Vec<E>,
    im: Vec<E>,
}

impl<E: FloatElement> TaperSpectra<E> {
    fn new<F: FftBackend<E>>(tapers: &[E], n: usize, fft: &mut F) -> Self {
        let l = fft.len();
        assert!(n > 0 && n <= l && tapers.len().is_multiple_of(n), "tapers must be rows no longer than the FFT");
        let count = tapers.len() / n;
        let bins = l / 2 + 1;
        let mut buf = vec![E::ZERO; l];
        let (mut re, mut im) = (vec![E::ZERO; count * bins], vec![E::ZERO; count * bins]);
        for (k, v) in tapers.chunks_exact(n).enumerate() {
            buf[..n].copy_from_slice(v);
            fft.forward(&buf, &mut re[k * bins..(k + 1) * bins], &mut im[k * bins..(k + 1) * bins]);
        }
        Self { bins, len: l, re, im }
    }

    fn power(&self, k: usize, j: usize) -> E {
        let i = k * self.bins + j;
        self.re[i] * self.re[i] + self.im[i] * self.im[i]
    }

    /// `$V_k(j / L)$` for any integer `j` (periodic, and `$V(-f) = \overline{V(f)}$`).
    fn at(&self, k: usize, j: isize) -> (E, E) {
        let l = self.len as isize;
        let j = j.rem_euclid(l) as usize;
        let i = k * self.bins;
        if j < self.bins {
            (self.re[i + j], self.im[i + j])
        } else {
            let m = self.len - j;
            (self.re[i + m], -self.im[i + m])
        }
    }
}

/// The full-circle even extension of a half spectrum (`L / 2 + 1` bins) into `out` (`L`).
fn circle<E: Copy>(half: &[E], out: &mut [E]) {
    let l = out.len();
    out[..half.len()].copy_from_slice(half);
    for j in half.len()..l {
        out[j] = half[l - j];
    }
}

impl<E: FloatElement + ScalarMath> Eigencoefficients<E> {
    /// The multitaper cross spectrum of this record (`x`) with `other` (`y`), in the
    /// convention of [`csd`](super::csd), `$\overline{X} Y$`:
    ///
    /// ```math
    /// \hat S_{xy}(f_j) = \frac{\sum_k w_{kj}\, \overline{y^x_k(f_j)}\, y^y_k(f_j)}{\sum_k w_{kj}}
    /// ```
    ///
    /// (D. J. Thomson, "Spectrum estimation and harmonic analysis", Proc. IEEE 70(9), 1982,
    /// section XIV). `weights` are per taper and bin (`K * bins`, `weights[k * bins + j]`),
    /// for example `$\sqrt{d^2_{x,k} d^2_{y,k}}$` from two [`AdaptivePsd::weights`].
    /// `None` weighs the tapers equally. With the same weights, the auto spectra are
    /// [`cross_spectrum`](Self::cross_spectrum) of a record with itself. Returns `(re,
    /// im)`.
    ///
    /// # Panics
    ///
    /// If the two sets differ in taper count or bins, or `weights` has the wrong length.
    pub fn cross_spectrum(&self, other: &Self, weights: Option<&[E]>) -> (Vec<E>, Vec<E>) {
        assert!(other.count == self.count && other.bins == self.bins, "eigencoefficients of different shapes");
        let (count, bins) = (self.count, self.bins);
        if let Some(w) = weights {
            assert!(w.len() == count * bins, "weights must be K * bins");
        }
        {
            // Lanes = bins (padding lanes: unit weight, zero data).
            let bp = bins.next_multiple_of(PAD);
            let pad = |src: &[E], fill: E| {
                let mut t = vec![fill; count * bp];
                for k in 0..count {
                    t[k * bp..k * bp + bins].copy_from_slice(&src[k * bins..(k + 1) * bins]);
                }
                t
            };
            let (xr, xi, yr, yi) = (pad(&self.re, E::ZERO), pad(&self.im, E::ZERO), pad(&other.re, E::ZERO), pad(&other.im, E::ZERO));
            let wt = match weights {
                Some(w) => pad(w, E::ONE),
                None => vec![E::ONE; count * bp],
            };
            let (mut re, mut im) = (vec![E::ZERO; bp], vec![E::ZERO; bp]);
            if native_lanes!(E; [xr, xi, yr, yi, wt]; [re, im]; []; cross_kernel(xr, xi, yr, yi, wt, re, im)) {
                re.truncate(bins);
                im.truncate(bins);
                return (re, im);
            }
        }
        let (mut re, mut im) = (vec![E::ZERO; bins], vec![E::ZERO; bins]);
        for j in 0..bins {
            let (mut a, mut b, mut den) = (E::ZERO, E::ZERO, E::ZERO);
            for k in 0..count {
                let i = k * bins + j;
                let w = weights.map_or(E::ONE, |w| w[i]);
                let (xr, xi, yr, yi) = (self.re[i], self.im[i], other.re[i], other.im[i]);
                a = a + w * (xr * yr + xi * yi);
                b = b + w * (xr * yi - xi * yr);
                den = den + w;
            }
            re[j] = a / den;
            im[j] = b / den;
        }
        (re, im)
    }

    /// Multitaper coherency of this record (`x`) with `other` (`y`): the cross spectrum of
    /// [`cross_spectrum`](Self::cross_spectrum) normalized by the two auto spectra under the
    /// same weights, `$\hat\gamma = \hat S_{xy} / \sqrt{\hat S_{xx} \hat S_{yy}}$`, and the
    /// magnitude-squared coherence `$|\hat\gamma|^2 \in [0, 1]$` (Thomson 1982, section XIV.
    /// With `K` equally weighted tapers and independent Gaussian records `$|\hat\gamma|^2$`
    /// is Beta(1, K - 1), mean `1 / K`). Bins where an auto spectrum is zero give NaN.
    ///
    /// # Panics
    ///
    /// As [`cross_spectrum`](Self::cross_spectrum).
    pub fn coherence(&self, other: &Self, weights: Option<&[E]>) -> MultitaperCoherence<E> {
        let (re, im) = self.cross_spectrum(other, weights);
        let (sxx, _) = self.cross_spectrum(self, weights);
        let (syy, _) = other.cross_spectrum(other, weights);
        let bins = self.bins;
        let (mut cr, mut ci, mut msc) = (vec![E::ZERO; bins], vec![E::ZERO; bins], vec![E::ZERO; bins]);
        for j in 0..bins {
            // Separate roots: products of two powers leave the range early.
            let s = sxx[j].scalar_sqrt() * syy[j].scalar_sqrt();
            cr[j] = re[j] / s;
            ci[j] = im[j] / s;
            msc[j] = cr[j] * cr[j] + ci[j] * ci[j];
        }
        MultitaperCoherence {
            cross_re: re,
            cross_im: im,
            coherency_re: cr,
            coherency_im: ci,
            msc,
        }
    }

    /// Jackknife variance over tapers of the transformed coherence `$\operatorname{artanh}
    /// |\hat\gamma|$` (D. J. Thomson and A. D. Chave, "Jackknifed error estimates for
    /// spectra, coherences, and transfer functions", in S. Haykin (ed.), Advances in
    /// Spectrum Analysis and Array Processing, Prentice Hall 1991): with `$\theta_{(i)}$`
    /// the transformed coherence leaving taper `i` out of all three spectra (same weights),
    /// `$\frac{K-1}{K} \sum_i (\theta_{(i)} - \bar\theta_{(\cdot)})^2$`. The transform makes
    /// the sampling distribution close to normal with a variance nearly independent of the
    /// true coherence, about `$1 / (2K - 2)$` for `K` equally weighted tapers. A
    /// leave-one-out coherence of exactly 1 gives infinities or NaN.
    ///
    /// # Panics
    ///
    /// As [`cross_spectrum`](Self::cross_spectrum), and if `count < 2`.
    pub fn coherence_jackknife(&self, other: &Self, weights: Option<&[E]>) -> Vec<E> {
        assert!(other.count == self.count && other.bins == self.bins, "eigencoefficients of different shapes");
        let (count, bins) = (self.count, self.bins);
        assert!(count >= 2, "the jackknife needs two tapers");
        if let Some(w) = weights {
            assert!(w.len() == count * bins, "weights must be K * bins");
        }
        let kk = int::<E>(count);
        let factor = (kk - E::ONE) / kk;
        // Per taper: w |x|^2, w |y|^2, w conj(x) y.
        let mut parts = vec![(E::ZERO, E::ZERO, E::ZERO, E::ZERO); count];
        let mut theta = vec![E::ZERO; count];
        (0..bins)
            .map(|j| {
                let mut tot = (E::ZERO, E::ZERO, E::ZERO, E::ZERO);
                for (k, p) in parts.iter_mut().enumerate() {
                    let i = k * bins + j;
                    let w = weights.map_or(E::ONE, |w| w[i]);
                    let (xr, xi, yr, yi) = (self.re[i], self.im[i], other.re[i], other.im[i]);
                    *p = (w * (xr * xr + xi * xi), w * (yr * yr + yi * yi), w * (xr * yr + xi * yi), w * (xr * yi - xi * yr));
                    tot = (tot.0 + p.0, tot.1 + p.1, tot.2 + p.2, tot.3 + p.3);
                }
                let mut mean = E::ZERO;
                for (t, p) in theta.iter_mut().zip(&parts) {
                    let (sxx, syy, cr, ci) = (tot.0 - p.0, tot.1 - p.1, tot.2 - p.2, tot.3 - p.3);
                    let s = sxx.scalar_sqrt() * syy.scalar_sqrt();
                    let (cr, ci) = (cr / s, ci / s);
                    let g = (cr * cr + ci * ci).scalar_sqrt();
                    // artanh g = ln_1p(2g / (1 - g)) / 2
                    *t = ((g + g) / (E::ONE - g)).scalar_ln_1p() * E::FRAC_1_2;
                    mean = mean + *t;
                }
                mean = mean / kk;
                theta.iter().fold(E::ZERO, |s, &t| s + (t - mean) * (t - mean)) * factor
            })
            .collect()
    }
}

/// The multitaper cross spectrum and coherence of
/// [`Eigencoefficients::coherence`].
#[derive(Debug, Clone, PartialEq)]
pub struct MultitaperCoherence<E> {
    /// `$\mathrm{Re}\, \hat S_{xy}$` (two-sided density, `$\overline{X} Y$`).
    pub cross_re: Vec<E>,
    /// `$\mathrm{Im}\, \hat S_{xy}$`.
    pub cross_im: Vec<E>,
    /// `$\mathrm{Re}\, \hat\gamma$`, the complex coherency.
    pub coherency_re: Vec<E>,
    /// `$\mathrm{Im}\, \hat\gamma$`, whose argument is the cross phase.
    pub coherency_im: Vec<E>,
    /// The magnitude-squared coherence `$|\hat\gamma|^2$`.
    pub msc: Vec<E>,
}

/// The quadratic-inverse machinery for a set of DPSS: G. A. Prieto, R. L. Parker, D. J.
/// Thomson, F. L. Vernon and R. L. Graham, "Reducing the bias of multitaper spectrum
/// estimates" (Geophys. J. Int. 171, 2007), and D. J. Thomson, "Quadratic-inverse
/// spectrum estimates: applications to palaeoclimatology" (Phil. Trans. R. Soc. A 332,
/// 1990).
///
/// With `$U_k = V_k / \sqrt{\lambda_k}$` (`$V_k$` the transform of taper `k`) and
/// `$z_k = y_k / \sqrt{\lambda_k}$`, the expected outer product of the eigencoefficients at
/// frequency `f`, restricted to the inner band, is a linear image of the spectrum near `f`:
///
/// ```math
/// E\{z z^H\}(f) = \int_{-W}^{W} G(\xi)\, S(f - \xi)\, d\xi, \qquad G(\xi) = U(\xi)\,
/// U(\xi)^H ,
/// ```
///
/// a `K x K` Hermitian matrix per bin, of which the ordinary multitaper estimate uses only
/// the trace. Two inversions of it are provided:
///
/// - [`fit`](Self::fit), Prieto et al.: `$S(f - \xi) \approx S - \xi S' + \tfrac12 \xi^2
///   S''$` across the band, fitted to `$z z^H$` by least squares over its `$K^2$` real
///   degrees of freedom. It gives `S`, `S'`, `S''` at each bin and the curvature-corrected
///   multitaper estimate (their eq 33).
/// - [`qi_spectrum`](Self::qi_spectrum), Thomson: the singular functions `$F_l$` of the
///   map `$S \mapsto \int G S$` (the quadratic-inverse basis, orthonormal on `$(-W, W)$`,
///   singular values `$\gamma_l$`), with the spectrum near `f` expanded in the first
///   `terms` of them.
///
/// The band integrals use Gauss-Legendre quadrature exact to rounding (the integrands are
/// trigonometric polynomials of degree below `2N` in `$\xi$`, and the node count grows
/// with `$4 \pi N W$`). Everything is a per-bin quadratic form in the eigencoefficients.
/// The setup costs `$O(K N Q + K^6)$` for `Q` nodes (the `$K^6$` from a Jacobi
/// eigensolver on the `$K^2 \times K^2$` Gram matrix).
#[derive(Debug, Clone, PartialEq)]
pub struct QuadraticInverse<E> {
    count: usize,
    half_bandwidth: E,
    inv_sqrt_lambda: Vec<E>,
    /// Columns `h_0, h_1, h_2` (packed, `K^2` each) of the model in `t = xi / W`:
    /// `c0 h_0 + c1 h_1 + c2 h_2` for `S(f - xi) = c0 - c1 t + c2 t^2 / 2`.
    poly: Vec<E>,
    /// `(H^T H)^{-1}` of those columns.
    poly_inv: [[E; 3]; 3],
    moment: E,
    gamma: Vec<E>,
    /// Row `l`: the packed `A^{(l)}`.
    basis: Vec<E>,
    /// Rows `F_l(0)`, `F_l'(0)`, `F_l''(0)` (`xi` derivatives), `K^2` each.
    at_zero: Vec<E>,
}

/// The local quadratic fit of [`QuadraticInverse::fit`] at every bin. Derivatives are
/// per unit frequency (cycles per sample).
#[derive(Debug, Clone, PartialEq)]
pub struct QuadraticSpectrum<E> {
    /// The reference multitaper estimate `$\hat S = \frac1K \sum_k |y_k|^2 / \lambda_k$`.
    pub multitaper: Vec<E>,
    /// The fitted `$S(f)$`: unbiased for a spectrum quadratic across the band, noisier
    /// than `multitaper`.
    pub value: Vec<E>,
    /// The fitted `$S'(f)$`.
    pub slope: Vec<E>,
    /// The fitted `$S''(f)$`.
    pub curvature: Vec<E>,
    /// Variance estimate of `value` (see [`QuadraticFit`]).
    pub value_var: Vec<E>,
    /// Variance estimate of `slope`.
    pub slope_var: Vec<E>,
    /// Variance estimate of `curvature`.
    pub curvature_var: Vec<E>,
    /// The curvature-corrected estimate `$\hat S - \rho\, m\, \hat S''$` (Prieto et al.
    /// eq 33, see [`QuadraticFit::corrected`]).
    pub corrected: Vec<E>,
}

/// The fit of [`QuadraticInverse::fit_matrix`] at one frequency.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuadraticFit<E> {
    /// `$\frac1K \operatorname{tr}$` of the normalized matrix: the multitaper estimate
    /// `$\frac1K \sum_k |y_k|^2 / \lambda_k$`.
    pub multitaper: E,
    /// `$S(f)$`.
    pub value: E,
    /// `$S'(f)$`.
    pub slope: E,
    /// `$S''(f)$`.
    pub curvature: E,
    /// `$\hat\sigma^2 (H^T H)^{-1}_{00}$`, with `$\hat\sigma^2$` the residual sum of squares
    /// over `$K^2 - 3$` (Prieto et al., appendix A). The `$K^2$` entries of a single outer
    /// product are not independent, so this is a heuristic scale, not a sampling variance.
    pub value_var: E,
    /// As `value_var`, for the slope.
    pub slope_var: E,
    /// As `value_var`, for the curvature.
    pub curvature_var: E,
    /// `$\hat S - \rho\, m\, \hat S''$` with `$\rho = \hat S''^2 / (\hat S''^2 +
    /// \mathrm{var}\, \hat S'')$` (Prieto et al. eqs 33 and 34): `m` is
    /// [`QuadraticInverse::curvature_moment`], the exact second moment of the equally
    /// weighted kernel, where the paper uses its flat-band value `$W^2/6$`.
    pub corrected: E,
}

/// The quadratic-inverse estimates of [`QuadraticInverse::qi_spectrum`].
#[derive(Debug, Clone, PartialEq)]
pub struct QiSpectrum<E> {
    /// `$S(f)$`.
    pub psd: Vec<E>,
    /// `$S'(f)$`.
    pub slope: Vec<E>,
    /// `$S''(f)$`.
    pub curvature: Vec<E>,
}

impl<E: FloatElement + ScalarMath> QuadraticInverse<E> {
    /// Precomputes the band integrals for the DPSS `dpss` (with concentrations).
    ///
    /// # Panics
    ///
    /// If `dpss` has fewer than two tapers or no concentrations
    /// ([`dpss_tapers`](super::dpss_tapers)).
    pub fn new(dpss: &Dpss<E>) -> Self {
        let (k, n) = (dpss.count, dpss.len);
        assert!(k >= 2, "the quadratic fit needs two tapers");
        assert!(dpss.concentrations.len() == k, "DPSS without concentrations");
        let kk = k * k;
        let w = dpss.half_bandwidth;
        let inv_sqrt_lambda: Vec<E> = dpss.concentrations.iter().map(|&l| E::ONE / l.scalar_sqrt()).collect();

        // Products of two G entries are trigonometric polynomials in t = xi / W of
        // frequency below 4 pi W N, and Gauss-Legendre needs about e/4 nodes per radian.
        let span = w * int::<E>(n) * E::PI * int::<E>(4);
        let target = span * E::from_ratio(3, 4) + int::<E>(24);
        let mut q = 24usize;
        while int::<E>(q) < target {
            q += 1;
        }
        let (t, wt) = gauss_legendre::<E>(q);

        // U_k(W t_i), centred phase, for every node.
        let (mut ur, mut ui) = (vec![E::ZERO; q * k], vec![E::ZERO; q * k]);
        let n1 = n as thermite::LargeInt - 1;
        for (i, &ti) in t.iter().enumerate() {
            let xi = w * ti;
            let (r, im) = (&mut ur[i * k..(i + 1) * k], &mut ui[i * k..(i + 1) * k]);
            for s in 0..n {
                // 2 pi xi (s - (n - 1) / 2) = pi xi (2 s - n + 1)
                let a = xi * E::from_int(2 * s as thermite::LargeInt - n1);
                let (sn, cs) = (a.scalar_sin_pi(), a.scalar_cos_pi());
                for j in 0..k {
                    let v = dpss.tapers[j * n + s];
                    r[j] = r[j] + v * cs;
                    im[j] = im[j] - v * sn;
                }
            }
            for j in 0..k {
                r[j] = r[j] * inv_sqrt_lambda[j];
                im[j] = im[j] * inv_sqrt_lambda[j];
            }
        }
        // U, U', U'' at xi = 0 (xi derivatives).
        let (mut u0, mut u1, mut u2) = (vec![(E::ZERO, E::ZERO); k], vec![(E::ZERO, E::ZERO); k], vec![(E::ZERO, E::ZERO); k]);
        for j in 0..k {
            let (mut a, mut b, mut c) = (E::ZERO, E::ZERO, E::ZERO);
            for s in 0..n {
                let v = dpss.tapers[j * n + s];
                let d = E::from_int(2 * s as thermite::LargeInt - n1);
                a = a + v;
                b = b + v * d;
                c = c + v * d * d;
            }
            let isl = inv_sqrt_lambda[j];
            u0[j] = (a * isl, E::ZERO);
            // d/dxi of e^{-i pi xi d} is -i pi d.
            u1[j] = (E::ZERO, -(E::PI * b * isl));
            u2[j] = (-(E::PI * E::PI * c * isl), E::ZERO);
        }

        let mut g = vec![E::ZERO; kk];
        let mut poly = vec![E::ZERO; 3 * kk];
        let mut gram = vec![E::ZERO; kk * kk];
        let mut u = vec![(E::ZERO, E::ZERO); k];
        for i in 0..q {
            for j in 0..k {
                u[j] = (ur[i * k + j], ui[i * k + j]);
            }
            g.fill(E::ZERO);
            pack_cross(&u, &u, E::FRAC_1_2, &mut g);
            let wi = wt[i] * w;
            let (c0, c1, c2) = (wi, -(wi * t[i]), wi * t[i] * t[i] * E::FRAC_1_2);
            for p in 0..kk {
                poly[p] = poly[p] + c0 * g[p];
                poly[kk + p] = poly[kk + p] + c1 * g[p];
                poly[2 * kk + p] = poly[2 * kk + p] + c2 * g[p];
            }
            for p in 0..kk {
                let gp = wi * g[p];
                if gp != E::ZERO {
                    for (m, &gm) in gram[p * kk..(p + 1) * kk].iter_mut().zip(&g) {
                        *m = *m + gp * gm;
                    }
                }
            }
        }
        let mut a = [[E::ZERO; 3]; 3];
        for r in 0..3 {
            for c in 0..3 {
                a[r][c] = dotp(&poly[r * kk..(r + 1) * kk], &poly[c * kk..(c + 1) * kk]);
            }
        }
        let poly_inv = inverse3(a);
        let trace = |m: &[E]| (0..k).fold(E::ZERO, |s, j| s + m[j * k + j]);
        let moment = w * w * trace(&poly[2 * kk..]) / int::<E>(k);

        let (values, vectors) = jacobi_eigh(&mut gram, kk);
        let mut gz = [vec![E::ZERO; kk], vec![E::ZERO; kk], vec![E::ZERO; kk]];
        pack_cross(&u0, &u0, E::FRAC_1_2, &mut gz[0]);
        pack_cross(&u1, &u0, E::ONE, &mut gz[1]);
        pack_cross(&u2, &u0, E::ONE, &mut gz[2]);
        pack_cross(&u1, &u1, E::ONE, &mut gz[2]);
        let mut gamma = Vec::with_capacity(kk);
        let mut at_zero = vec![E::ZERO; 3 * kk];
        for (l, &v) in values.iter().enumerate() {
            let gl = if v > E::ZERO { v.scalar_sqrt() } else { E::ZERO };
            gamma.push(gl);
            if gl > E::ZERO {
                let a = &vectors[l * kk..(l + 1) * kk];
                for d in 0..3 {
                    at_zero[d * kk + l] = dotp(a, &gz[d]) / gl;
                }
            }
        }
        Self {
            count: k,
            half_bandwidth: w,
            inv_sqrt_lambda,
            poly,
            poly_inv,
            moment,
            gamma,
            basis: vectors,
            at_zero,
        }
    }

    /// Number of tapers `K`.
    #[thermite::no_panic]
    pub fn count(&self) -> usize {
        self.count
    }

    /// The half bandwidth `W` (cycles per sample).
    #[thermite::no_panic]
    pub fn half_bandwidth(&self) -> E {
        self.half_bandwidth
    }

    /// `m` with `$E\{\hat S\} = S + m S''$` for a spectrum quadratic across the band
    /// (inner band only), `$\hat S$` the multitaper estimate of [`QuadraticFit`]:
    /// `$m = \frac{1}{2K} \sum_k \int_{-W}^{W} \xi^2 |V_k(\xi)|^2 d\xi / \lambda_k$`. Close
    /// to the flat-band `$W^2/6$` of Prieto et al. when `$K \approx 2NW$`.
    #[thermite::no_panic]
    pub fn curvature_moment(&self) -> E {
        self.moment
    }

    /// `$\mu_k = \frac12 \int_{-W}^{W} \xi^2 |V_k(\xi)|^2 d\xi / \lambda_k$` per taper:
    /// for a spectrum quadratic across the band (inner band only), `$E\{|y_k|^2\} =
    /// \lambda_k (S + \mu_k S'')$`. [`curvature_moment`](Self::curvature_moment) is their
    /// mean.
    pub fn taper_moments(&self) -> Vec<E> {
        let (k, kk, w) = (self.count, self.count * self.count, self.half_bandwidth);
        (0..k).map(|j| w * w * self.poly[2 * kk + j * k + j]).collect()
    }

    /// Prieto et al.'s curvature correction (eqs 33 and 34) applied to another estimate
    /// of the same eigencoefficients: `psd` is `$\sum_k w_{kj} |y_k|^2 / \sum_k w_{kj}$`
    /// with `weights` per taper and bin (`K * bins`, as [`AdaptivePsd::weights`]), `None`
    /// for equal weights ([`Eigencoefficients::psd`]). Its curvature bias is
    /// `$m_j S''$` with the exact weighted moment `$m_j = \sum_k w_{kj} \lambda_k \mu_k /
    /// \sum_k w_{kj}$` ([`taper_moments`](Self::taper_moments)); the result is `$\hat S -
    /// \rho\, m_j \hat S''$`, `$\rho$` as in [`QuadraticFit::corrected`], with `$\hat S''$`
    /// and its variance from `fit`. (Data-dependent weights make this approximate.)
    ///
    /// # Panics
    ///
    /// If `psd` and `fit` differ in length, or `weights` is not `K * bins`.
    pub fn correct(&self, psd: &[E], fit: &QuadraticSpectrum<E>, weights: Option<&[E]>) -> Vec<E> {
        let (k, bins) = (self.count, psd.len());
        assert!(fit.curvature.len() == bins && fit.curvature_var.len() == bins, "fit of another length");
        if let Some(w) = weights {
            assert!(w.len() == k * bins, "weights must be K * bins");
        }
        let mu = self.taper_moments();
        // lambda_k = 1 / (inv_sqrt_lambda_k)^2
        let lam: Vec<E> = self.inv_sqrt_lambda.iter().map(|&s| E::ONE / (s * s)).collect();
        (0..bins)
            .map(|j| {
                let (mut num, mut den) = (E::ZERO, E::ZERO);
                for t in 0..k {
                    let w = weights.map_or(E::ONE, |w| w[t * bins + j]);
                    num = num + w * lam[t] * mu[t];
                    den = den + w;
                }
                let (c, v) = (fit.curvature[j], fit.curvature_var[j]);
                let c2 = c * c;
                let rho = if c2 > E::ZERO { c2 / (c2 + v) } else { E::ZERO };
                psd[j] - rho * (num / den) * c
            })
            .collect()
    }

    /// The singular values `$\gamma_l$` of the quadratic-inverse basis, decreasing,
    /// `$K^2$` of them (some zero or at rounding level: the basis rank is below `$K^2$`).
    #[thermite::no_panic]
    pub fn singular_values(&self) -> &[E] {
        &self.gamma
    }

    /// [`fit_matrix`](Self::fit_matrix) at every bin of `coeffs`, from the outer products
    /// `$y y^H$`.
    ///
    /// # Panics
    ///
    /// If `coeffs` has another taper count.
    pub fn fit(&self, coeffs: &Eigencoefficients<E>) -> QuadraticSpectrum<E> {
        assert!(coeffs.count == self.count, "taper count differs");
        let bins = coeffs.bins;
        let mut out = QuadraticSpectrum {
            multitaper: vec![E::ZERO; bins],
            value: vec![E::ZERO; bins],
            slope: vec![E::ZERO; bins],
            curvature: vec![E::ZERO; bins],
            value_var: vec![E::ZERO; bins],
            slope_var: vec![E::ZERO; bins],
            curvature_var: vec![E::ZERO; bins],
            corrected: vec![E::ZERO; bins],
        };
        {
            // Lanes = bins: normalized coefficients, padding lanes zero.
            let (k, kk) = (self.count, self.count * self.count);
            let bp = bins.next_multiple_of(PAD);
            let (mut zr, mut zi) = (vec![E::ZERO; k * bp], vec![E::ZERO; k * bp]);
            for t in 0..k {
                for j in 0..bins {
                    let i = t * bins + j;
                    zr[t * bp + j] = coeffs.re[i] * self.inv_sqrt_lambda[t];
                    zi[t * bp + j] = coeffs.im[i] * self.inv_sqrt_lambda[t];
                }
            }
            let h = self.poly.clone();
            let ai: Vec<E> = self.poly_inv.iter().flatten().copied().collect();
            let w = self.half_bandwidth;
            let par = vec![w, w * w, w * w * w * w, self.moment, int::<E>(kk - 3), int::<E>(k), E::SQRT_2 * E::FRAC_1_2];
            let [mut mt, mut val, mut slo, mut cur, mut vv, mut sv, mut cv, mut cor]: [Vec<E>; 8] =
                core::array::from_fn(|_| vec![E::ZERO; bp]);
            if native_lanes!(E; [zr, zi, h, ai, par]; [mt, val, slo, cur, vv, sv, cv, cor]; [];
                fit_kernel(zr, zi, h, ai, par, mt, val, slo, cur, vv, sv, cv, cor))
            {
                for v in [&mut mt, &mut val, &mut slo, &mut cur, &mut vv, &mut sv, &mut cv, &mut cor] {
                    v.truncate(bins);
                }
                return QuadraticSpectrum {
                    multitaper: mt,
                    value: val,
                    slope: slo,
                    curvature: cur,
                    value_var: vv,
                    slope_var: sv,
                    curvature_var: cv,
                    corrected: cor,
                };
            }
        }
        let mut c = vec![E::ZERO; self.count * self.count];
        let mut z = vec![(E::ZERO, E::ZERO); self.count];
        for j in 0..bins {
            self.outer(coeffs, j, &mut z, &mut c);
            let f = self.fit_packed(&c);
            out.multitaper[j] = f.multitaper;
            out.value[j] = f.value;
            out.slope[j] = f.slope;
            out.curvature[j] = f.curvature;
            out.value_var[j] = f.value_var;
            out.slope_var[j] = f.slope_var;
            out.curvature_var[j] = f.curvature_var;
            out.corrected[j] = f.corrected;
        }
        out
    }

    /// The quadratic fit to one Hermitian `K x K` matrix `R` of eigencoefficient products,
    /// `$R_{jk} \approx y_j \overline{y_k}$` (row-major real and imaginary parts): a single
    /// outer product, or an average of several (segments, ensembles), or an exact
    /// covariance. Normalized internally by `$\sqrt{\lambda_j \lambda_k}$`.
    ///
    /// # Panics
    ///
    /// If `re` or `im` is not `$K^2$` long.
    pub fn fit_matrix(&self, re: &[E], im: &[E]) -> QuadraticFit<E> {
        let c = self.pack_matrix(re, im);
        self.fit_packed(&c)
    }

    /// Thomson's quadratic-inverse estimates of `S`, `S'` and `S''` at every bin of
    /// `coeffs`, with the spectrum across the band expanded in the first `terms` basis
    /// functions: `$\hat\beta_l = \operatorname{tr}(A^{(l)} z z^H) / \gamma_l$` and
    ///
    /// ```math
    /// \hat S(f - \xi) = \sum_{l < \mathrm{terms}} \hat\beta_l F_l(\xi), \qquad
    /// \gamma_l F_l(\xi) = \operatorname{tr}(A^{(l)} G(\xi)), \qquad
    /// \gamma_l A^{(l)} = \int_{-W}^{W} G(\xi) F_l(\xi)\, d\xi .
    /// ```
    ///
    /// The estimate is the projection of the local spectrum onto the leading basis
    /// functions. Small `$\gamma_l$` amplify noise by `$1 / \gamma_l$`, so `terms` well below
    /// `$K^2$` (Thomson keeps those with `$\gamma_l$` near the first) trades resolution of
    /// the local structure for variance. A flat spectrum is reproduced only as well as the
    /// leading functions span a constant on `$(-W, W)$` (they vanish towards the band
    /// edges): check `qi_matrix` of the white-noise matrix `$\mathrm{diag}(\lambda_k)$`
    /// for the chosen `terms`. Basis functions with `$\gamma_l = 0$` are skipped.
    ///
    /// # Panics
    ///
    /// If `coeffs` has another taper count or `terms > K^2`.
    pub fn qi_spectrum(&self, coeffs: &Eigencoefficients<E>, terms: usize) -> QiSpectrum<E> {
        assert!(coeffs.count == self.count, "taper count differs");
        let r = self.qi_forms(terms);
        let kk = self.count * self.count;
        let bins = coeffs.bins;
        let mut out = QiSpectrum {
            psd: vec![E::ZERO; bins],
            slope: vec![E::ZERO; bins],
            curvature: vec![E::ZERO; bins],
        };
        let mut c = vec![E::ZERO; kk];
        let mut z = vec![(E::ZERO, E::ZERO); self.count];
        for j in 0..bins {
            self.outer(coeffs, j, &mut z, &mut c);
            out.psd[j] = dotp(&r[..kk], &c);
            out.slope[j] = dotp(&r[kk..2 * kk], &c);
            out.curvature[j] = dotp(&r[2 * kk..], &c);
        }
        out
    }

    /// [`qi_spectrum`](Self::qi_spectrum) of one matrix, as [`fit_matrix`](Self::fit_matrix):
    /// `(S, S', S'')`.
    ///
    /// # Panics
    ///
    /// As [`fit_matrix`](Self::fit_matrix), and if `terms > K^2`.
    pub fn qi_matrix(&self, re: &[E], im: &[E], terms: usize) -> (E, E, E) {
        let c = self.pack_matrix(re, im);
        let r = self.qi_forms(terms);
        let kk = c.len();
        (dotp(&r[..kk], &c), dotp(&r[kk..2 * kk], &c), dotp(&r[2 * kk..], &c))
    }

    /// The three packed quadratic forms `sum_l F^{(d)}_l(0) A^{(l)} / gamma_l`, with the
    /// sign of the slope turned from `xi` to `f`.
    fn qi_forms(&self, terms: usize) -> Vec<E> {
        let kk = self.count * self.count;
        assert!(terms <= kk, "terms exceeds K^2");
        let mut r = vec![E::ZERO; 3 * kk];
        for l in 0..terms {
            let g = self.gamma[l];
            if g == E::ZERO {
                continue;
            }
            let a = &self.basis[l * kk..(l + 1) * kk];
            for d in 0..3 {
                let s = self.at_zero[d * kk + l] / g;
                let s = if d == 1 { -s } else { s };
                for (x, &ai) in r[d * kk..(d + 1) * kk].iter_mut().zip(a) {
                    *x = *x + s * ai;
                }
            }
        }
        r
    }

    fn pack_matrix(&self, re: &[E], im: &[E]) -> Vec<E> {
        let k = self.count;
        assert!(re.len() == k * k && im.len() == k * k, "need K * K entries");
        let mut c = vec![E::ZERO; k * k];
        let r2 = E::SQRT_2;
        for a in 0..k {
            for b in a..k {
                let s = self.inv_sqrt_lambda[a] * self.inv_sqrt_lambda[b];
                if a == b {
                    c[a * k + a] = re[a * k + a] * s;
                } else {
                    c[a * k + b] = r2 * re[a * k + b] * s;
                    c[b * k + a] = r2 * im[a * k + b] * s;
                }
            }
        }
        c
    }

    /// Packed `z z^H` at bin `j`.
    fn outer(&self, coeffs: &Eigencoefficients<E>, j: usize, z: &mut [(E, E)], c: &mut [E]) {
        let bins = coeffs.bins;
        for (k, zk) in z.iter_mut().enumerate() {
            let i = k * bins + j;
            *zk = (coeffs.re[i] * self.inv_sqrt_lambda[k], coeffs.im[i] * self.inv_sqrt_lambda[k]);
        }
        c.fill(E::ZERO);
        pack_cross(z, z, E::FRAC_1_2, c);
    }

    fn fit_packed(&self, c: &[E]) -> QuadraticFit<E> {
        let (k, kk) = (self.count, self.count * self.count);
        let h = |m: usize| &self.poly[m * kk..(m + 1) * kk];
        let b = [dotp(h(0), c), dotp(h(1), c), dotp(h(2), c)];
        let ai = &self.poly_inv;
        let x: [E; 3] = core::array::from_fn(|r| ai[r][0] * b[0] + ai[r][1] * b[1] + ai[r][2] * b[2]);
        let mut rss = E::ZERO;
        for p in 0..kk {
            let e = c[p] - x[0] * h(0)[p] - x[1] * h(1)[p] - x[2] * h(2)[p];
            rss = rss + e * e;
        }
        let sigma2 = rss / int::<E>(kk - 3);
        let w = self.half_bandwidth;
        let (w2, w4) = (w * w, w * w * w * w);
        let mt = (0..k).fold(E::ZERO, |s, j| s + c[j * k + j]) / int::<E>(k);
        let curvature = x[2] / w2;
        let curvature_var = sigma2 * ai[2][2] / w4;
        let c2 = curvature * curvature;
        let rho = if c2 > E::ZERO { c2 / (c2 + curvature_var) } else { E::ZERO };
        QuadraticFit {
            multitaper: mt,
            value: x[0],
            slope: x[1] / w,
            curvature,
            value_var: sigma2 * ai[0][0],
            slope_var: sigma2 * ai[1][1] / w2,
            curvature_var,
            corrected: mt - rho * self.moment * curvature,
        }
    }
}

/// Adds `scale` times the packed form of the Hermitian `x y^H + y x^H` to `out`. Packing
/// of a Hermitian `K x K` matrix `H` into `K^2` reals, slot `a * K + b`: `H_aa` on the
/// diagonal, `sqrt 2 Re H_ab` above it and `sqrt 2 Im H_ab` at the mirrored slot `b * K +
/// a` (`a < b`), so the Frobenius inner product is the dot product.
fn pack_cross<E: FloatElement>(x: &[(E, E)], y: &[(E, E)], scale: E, out: &mut [E]) {
    let k = x.len();
    let r2 = E::SQRT_2 * scale;
    for a in 0..k {
        // x_a conj(y_a) + y_a conj(x_a) = 2 Re(x_a conj(y_a))
        let d = x[a].0 * y[a].0 + x[a].1 * y[a].1;
        out[a * k + a] = out[a * k + a] + (scale + scale) * d;
        for b in a + 1..k {
            // P = x_a conj(y_b), Q = y_a conj(x_b); entry P + Q.
            let pr = x[a].0 * y[b].0 + x[a].1 * y[b].1;
            let pi = x[a].1 * y[b].0 - x[a].0 * y[b].1;
            let qr = y[a].0 * x[b].0 + y[a].1 * x[b].1;
            let qi = y[a].1 * x[b].0 - y[a].0 * x[b].1;
            out[a * k + b] = out[a * k + b] + r2 * (pr + qr);
            out[b * k + a] = out[b * k + a] + r2 * (pi + qi);
        }
    }
}

/// Gauss-Legendre nodes (decreasing) and weights on `[-1, 1]`, by Newton's method on the
/// three-term recurrence.
pub(super) fn gauss_legendre<E: FloatElement + ScalarMath>(q: usize) -> (Vec<E>, Vec<E>) {
    let (mut x, mut w) = (vec![E::ZERO; q], vec![E::ZERO; q]);
    let qe = int::<E>(q);
    // (P_q(t), P_q'(t))
    let eval = |t: E| {
        let (mut p0, mut p1) = (E::ONE, t);
        for m in 2..=q {
            let me = int::<E>(m);
            let p2 = ((me + me - E::ONE) * t * p1 - (me - E::ONE) * p0) / me;
            p0 = p1;
            p1 = p2;
        }
        let (p, pm) = if q == 1 { (t, E::ONE) } else { (p1, p0) };
        (p, qe * (t * p - pm) / (t * t - E::ONE))
    };
    for i in 0..q.div_ceil(2) {
        let mut t = (int::<E>(4 * i + 3) / int::<E>(4 * q + 2)).scalar_cos_pi();
        for _ in 0..100 {
            let (p, dp) = eval(t);
            let dx = p / dp;
            t = t - dx;
            // Stops on NaN too.
            if abs(dx).partial_cmp(&E::EPSILON) != Some(core::cmp::Ordering::Greater) {
                break;
            }
        }
        if !q.is_multiple_of(2) && i == q / 2 {
            t = E::ZERO;
        }
        let (_, dp) = eval(t);
        let wi = int::<E>(2) / ((E::ONE - t * t) * dp * dp);
        x[i] = t;
        x[q - 1 - i] = -t;
        w[i] = wi;
        w[q - 1 - i] = wi;
    }
    (x, w)
}

/// Eigenvalues (decreasing) and unit eigenvectors (rows) of the symmetric `n x n` matrix
/// `a` (destroyed), by cyclic Jacobi rotations with the Demmel-Veselic skip test
/// `|a_pq| <= eps sqrt(|a_pp a_qq|)`, which keeps small eigenvalues relatively accurate
/// (J. Demmel and K. Veselic, "Jacobi's method is more accurate than QR", SIAM J. Matrix
/// Anal. Appl. 13, 1992).
fn jacobi_eigh<E: FloatElement + ScalarMath>(a: &mut [E], n: usize) -> (Vec<E>, Vec<E>) {
    let mut v = vec![E::ZERO; n * n];
    for i in 0..n {
        v[i * n + i] = E::ONE;
    }
    let norm = a.iter().fold(E::ZERO, |m, &x| max(m, abs(x)));
    let floor = norm * E::EPSILON * E::EPSILON;
    for _ in 0..64 {
        let mut rotated = false;
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p * n + q];
                let (app, aqq) = (a[p * n + p], a[q * n + q]);
                if abs(apq) <= floor || apq * apq <= E::EPSILON * E::EPSILON * abs(app * aqq) {
                    continue;
                }
                rotated = true;
                let theta = (aqq - app) / (apq + apq);
                let t = if abs(theta) * E::EPSILON > E::ONE {
                    E::FRAC_1_2 / theta
                } else {
                    let s = E::ONE / (abs(theta) + (theta * theta + E::ONE).scalar_sqrt());
                    if theta < E::ZERO { -s } else { s }
                };
                let c = E::ONE / (t * t + E::ONE).scalar_sqrt();
                let s = t * c;
                for r in 0..n {
                    let (x, y) = (a[r * n + p], a[r * n + q]);
                    a[r * n + p] = c * x - s * y;
                    a[r * n + q] = s * x + c * y;
                }
                for r in 0..n {
                    let (x, y) = (a[p * n + r], a[q * n + r]);
                    a[p * n + r] = c * x - s * y;
                    a[q * n + r] = s * x + c * y;
                }
                a[p * n + q] = E::ZERO;
                a[q * n + p] = E::ZERO;
                for r in 0..n {
                    let (x, y) = (v[r * n + p], v[r * n + q]);
                    v[r * n + p] = c * x - s * y;
                    v[r * n + q] = s * x + c * y;
                }
            }
        }
        if !rotated {
            break;
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a[j * n + j].partial_cmp(&a[i * n + i]).unwrap_or(core::cmp::Ordering::Equal));
    let values = order.iter().map(|&i| a[i * n + i]).collect();
    let mut vectors = vec![E::ZERO; n * n];
    for (l, &i) in order.iter().enumerate() {
        for r in 0..n {
            vectors[l * n + r] = v[r * n + i];
        }
    }
    (values, vectors)
}

/// Inverse of a symmetric 3 x 3 matrix by cofactors.
fn inverse3<E: FloatElement>(a: [[E; 3]; 3]) -> [[E; 3]; 3] {
    let c = |r0: usize, r1: usize, c0: usize, c1: usize| a[r0][c0] * a[r1][c1] - a[r0][c1] * a[r1][c0];
    let adj = [
        [c(1, 2, 1, 2), -c(0, 2, 1, 2), c(0, 1, 1, 2)],
        [-c(1, 2, 0, 2), c(0, 2, 0, 2), -c(0, 1, 0, 2)],
        [c(1, 2, 0, 1), -c(0, 2, 0, 1), c(0, 1, 0, 1)],
    ];
    let det = a[0][0] * adj[0][0] + a[0][1] * adj[1][0] + a[0][2] * adj[2][0];
    assert!(det != E::ZERO, "singular quadratic-fit normal matrix");
    let inv = E::ONE / det;
    core::array::from_fn(|r| core::array::from_fn(|s| adj[r][s] * inv))
}

fn dotp<E: FloatElement>(a: &[E], b: &[E]) -> E {
    let mut s = [E::ZERO; 4];
    let (ac, ar) = a.as_chunks::<4>();
    let (bc, br) = b[..a.len()].as_chunks::<4>();
    for (x, y) in ac.iter().zip(bc) {
        for i in 0..4 {
            s[i] = s[i] + x[i] * y[i];
        }
    }
    let mut t = (s[0] + s[1]) + (s[2] + s[3]);
    for (&x, &y) in ar.iter().zip(br) {
        t = t + x * y;
    }
    t
}

#[thermite::no_panic]
fn abs<E: FloatElement>(x: E) -> E {
    if x < E::ZERO { -x } else { x }
}

#[thermite::no_panic]
fn max<E: FloatElement>(a: E, b: E) -> E {
    if b > a { b } else { a }
}

#[thermite::no_panic]
fn int<E: FloatElement>(n: usize) -> E {
    E::from_int(n as thermite::LargeInt)
}
