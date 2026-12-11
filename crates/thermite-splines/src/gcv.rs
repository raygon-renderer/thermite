//! Smoothing splines with the smoothing chosen by generalized cross
//! validation (GCV), or given.
//!
//! For data `(x_k, y_k)` with weights `w_k` and smoothing `$\lambda$`, the cubic
//! spline minimizing
//!
//! ```math
//! \sum_k w_k \left(y_k - f(x_k)\right)^2 + \lambda \int f''(u)^2\, du
//! ```
//!
//! is a natural cubic spline with a breakpoint at every `x_k` (Reinsch 1967).
//! Its second derivatives `$\gamma$` at the interior samples solve the
//! pentadiagonal system `$(R + \lambda Q^T W^{-1} Q)\gamma = Q^T y$`, and the
//! fitted values are `$g = y - \lambda W^{-1} Q \gamma$` (Green and Silverman,
//! _Nonparametric Regression and Generalized Linear Models_, 1994, ch. 2-3).
//! GCV picks `$\lambda$` minimizing
//! `$\frac{1}{n}\sum_k (y_k - g_k)^2 / (1 - \operatorname{tr}A / n)^2$`, with the
//! trace of the influence matrix `$\operatorname{tr}A = 2 + \operatorname{tr}(R M^{-1})$` from the central
//! bands of `M^{-1}` (Hutchinson and de Hoog, _Smoothing noisy data with
//! spline functions_, Numer. Math. 47, 1985). scipy's `make_smoothing_spline` solves the same
//! problem, with the same weight convention (weights not squared, unlike FITPACK)
//! and the same unweighted GCV numerator.
//!
//! Bank layout as in [`fit`](crate::fit). Lanes run across data sets, and each
//! lane has its own `lambda` (and, for robust fitting, its own weights): the
//! band solve, the trace recursion and the GCV search are all vector code.

use alloc::vec;
use alloc::vec::Vec;

use thermite::prelude::*;

use crate::SplineVector;
use crate::lsq::{FitError, lsq_rows};

/// A [`smoothing_spline`] result: [`Monomial`](crate::Monomial)
/// coefficients for `Spline::new(NonUniform::new(x), ..)`, in the bank layout.
#[derive(Debug, Clone)]
pub struct SmoothingSpline<E> {
    /// [`lsq_rows(n - 1)`](lsq_rows) rows of `stride` entries.
    pub coeffs: Vec<E>,
    /// The smoothing used, per data set (`stride` entries).
    pub lambda: Vec<E>,
    /// Effective degrees of freedom `tr A`, per data set: from 2 (a straight
    /// line) to `n` (interpolation).
    pub edf: Vec<E>,
}

/// Grid points of the coarse GCV scan, log-spaced over 16 decades.
const SCAN: usize = 33;
/// Golden-section steps refining the best grid cell (in `log lambda`).
const GOLDEN: usize = 48;

/// The penalized cubic smoothing spline for each data set: `lambda` given,
/// or chosen per data set by GCV when `None`. See the [module docs](self).
///
/// `x` must be strictly increasing, with at least 3 samples. `weights`, one
/// per sample (default 1), must be positive.
///
/// # Errors
///
/// [`FitError::Unsorted`] for `x` not strictly increasing,
/// [`FitError::BadWeight`] for a weight that is not positive and finite,
/// [`FitError::Underdetermined`] for fewer than 3 samples.
///
/// # Panics
///
/// If `stride` is not a positive multiple of `V::LANES`, `ys` is not
/// `x.len()` rows, `weights` has the wrong length, or `lambda` is negative.
#[inline(always)]
pub fn smoothing_spline<V: SplineVector>(
    x: &[V::Element],
    ys: &[V::Element],
    stride: usize,
    weights: Option<&[V::Element]>,
    lambda: Option<V::Element>,
) -> Result<SmoothingSpline<V::Element>, FitError> {
    smoothing_impl::<V>(x, ys, stride, weights, None, lambda)
}

/// [`smoothing_spline`] with an extra weight per sample and data set
/// (`set_weights[k * stride + s]`, multiplying `weights`), as robust fitting
/// needs.
#[thermite::dispatch(V, outline)]
pub(crate) fn smoothing_impl<V: SplineVector>(
    x: &[V::Element],
    ys: &[V::Element],
    stride: usize,
    weights: Option<&[V::Element]>,
    set_weights: Option<&[V::Element]>,
    lambda: Option<V::Element>,
) -> Result<SmoothingSpline<V::Element>, FitError> {
    assert!(
        stride > 0 && stride % V::LANES == 0,
        "stride must be a positive multiple of V::LANES"
    );
    let n = x.len();
    assert_eq!(Some(ys.len()), n.checked_mul(stride), "ys must be x.len() rows");
    if let Some(w) = weights {
        assert_eq!(w.len(), n, "one weight per sample");
    }
    if let Some(sw) = set_weights {
        assert_eq!(sw.len(), ys.len(), "one set weight per sample and set");
    }
    if let Some(l) = lambda {
        assert!(l >= V::Element::ZERO, "lambda must be non-negative");
    }
    if n < 3 {
        return Err(FitError::Underdetermined);
    }
    if !x.windows(2).all(|p| p[0] < p[1]) {
        return Err(FitError::Unsorted);
    }
    let positive = |w: &V::Element| *w > V::Element::ZERO && (*w - *w) == V::Element::ZERO;
    if weights.is_some_and(|w| !w.iter().all(positive)) || set_weights.is_some_and(|w| !w.iter().all(positive)) {
        return Err(FitError::BadWeight);
    }
    let mut out = SmoothingSpline {
        coeffs: vec![V::Element::ZERO; lsq_rows(n - 1) * stride],
        lambda: vec![V::Element::ZERO; stride],
        edf: vec![V::Element::ZERO; stride],
    };
    let fixed = lambda.unwrap_or(-V::Element::ONE);
    gcv_kernel::<V>(x, ys, stride, weights, set_weights, fixed, &mut out);
    Ok(out)
}

/// Per-interior-sample constants shared by every data set: the three
/// nonzeros of column `j` of `Q` and the bands of `R`.
struct Bands<E> {
    qa: Vec<E>,
    qb: Vec<E>,
    qc: Vec<E>,
    r0: Vec<E>,
    r1: Vec<E>,
}

fn bands<E: FloatElement>(x: &[E]) -> Bands<E> {
    let m = x.len() - 2;
    let (three, six) = (E::from_int(3), E::from_int(6));
    let mut b = Bands {
        qa: Vec::with_capacity(m),
        qb: Vec::with_capacity(m),
        qc: Vec::with_capacity(m),
        r0: Vec::with_capacity(m),
        r1: Vec::with_capacity(m),
    };
    for j in 0..m {
        let (h0, h1) = (x[j + 1] - x[j], x[j + 2] - x[j + 1]);
        let (i0, i1) = (E::ONE / h0, E::ONE / h1);
        b.qa.push(i0);
        b.qb.push(-(i0 + i1));
        b.qc.push(i1);
        b.r0.push((h0 + h1) / three);
        // R[j][j + 1], which the last row does not have.
        b.r1.push(if j + 1 < m { h1 / six } else { E::ZERO });
    }
    b
}

/// Work space for one vector of data sets.
struct Work<V> {
    iw: Vec<V>,
    y: Vec<V>,
    p0: Vec<V>,
    p1: Vec<V>,
    p2: Vec<V>,
    qty: Vec<V>,
    d: Vec<V>,
    e: Vec<V>,
    f: Vec<V>,
    gamma: Vec<V>,
}

/// One penalized solve at `lam` (per lane): fills `w.gamma`, returns
/// `(gcv, tr A)`.
#[inline(always)]
fn solve<V: SplineVector>(b: &Bands<V::Element>, w: &mut Work<V>, lam: V) -> (V, V) {
    let m = b.qa.len();
    let n = m + 2;
    // LDL^T of M = R + lam P (pentadiagonal).
    let (mut d1, mut d2, mut e1, mut f1, mut f2) = (V::ONE, V::ONE, V::ZERO, V::ZERO, V::ZERO);
    for j in 0..m {
        let a = lam.mul_adde(w.p0[j], V::splat(b.r0[j]));
        let bb = lam.mul_adde(w.p1[j], V::splat(b.r1[j]));
        let c = lam * w.p2[j];
        // d1, e1: row j - 1. d2, f2: row j - 2. f1: f of row j - 1.
        let dj = a - e1 * e1 * d1 - f2 * f2 * d2;
        let ej = (bb - f1 * e1 * d1) / dj;
        let fj = c / dj;
        w.d[j] = dj;
        w.e[j] = ej;
        w.f[j] = fj;
        (d2, d1) = (d1, dj);
        (f2, f1, e1) = (f1, fj, ej);
    }
    // L z = Q^T y, then D, then L^T gamma = z.
    let (mut z1, mut z2) = (V::ZERO, V::ZERO);
    let (mut e1, mut f2, mut f1) = (V::ZERO, V::ZERO, V::ZERO);
    for j in 0..m {
        let z = w.qty[j] - e1 * z1 - f2 * z2;
        w.gamma[j] = z;
        (z2, z1) = (z1, z);
        (f2, f1, e1) = (f1, w.f[j], w.e[j]);
    }
    let (mut g1, mut g2) = (V::ZERO, V::ZERO);
    let mut j = m;
    while j > 0 {
        j -= 1;
        let g = w.gamma[j] / w.d[j] - w.e[j] * g1 - w.f[j] * g2;
        w.gamma[j] = g;
        (g2, g1) = (g1, g);
    }
    // Central bands of M^-1, backward (Hutchinson and de Hoog), and
    // tr(R M^-1) on the way.
    let (mut s11, mut s12, mut s22) = (V::ZERO, V::ZERO, V::ZERO);
    let mut tr = V::ZERO;
    let mut j = m;
    while j > 0 {
        j -= 1;
        let (ej, fj) = (w.e[j], w.f[j]);
        let s02 = -(ej * s12 + fj * s22);
        let s01 = -(ej * s11 + fj * s12);
        let s00 = V::ONE / w.d[j] - (ej * s01 + fj * s02);
        let r1 = V::splat(b.r1[j]);
        tr = V::splat(b.r0[j]).mul_adde(s00, (r1 + r1).mul_adde(s01, tr));
        (s22, s12, s11) = (s11, s01, s00);
    }
    // Residuals y - g = lam W^-1 Q gamma, unweighted sum of squares.
    let mut rss = V::ZERO;
    for k in 0..n {
        let r = lam * w.iw[k] * q_gamma(b, &w.gamma, k);
        rss = r.mul_adde(r, rss);
    }
    let nf = V::splat(V::Element::from_int(n as thermite::LargeInt));
    let tra = V::TWO + tr;
    let den = V::ONE - tra / nf;
    ((rss / nf) / (den * den), tra)
}

/// `(Q gamma)_k`: column `j` of `Q` touches samples `j .. j + 2`.
#[inline(always)]
fn q_gamma<V: SplineVector>(b: &Bands<V::Element>, gamma: &[V], k: usize) -> V {
    let m = gamma.len();
    let mut acc = V::ZERO;
    if k < m {
        acc = V::splat(b.qa[k]).mul_adde(gamma[k], acc);
    }
    if k >= 1 && k - 1 < m {
        acc = V::splat(b.qb[k - 1]).mul_adde(gamma[k - 1], acc);
    }
    if k >= 2 && k - 2 < m {
        acc = V::splat(b.qc[k - 2]).mul_adde(gamma[k - 2], acc);
    }
    acc
}

#[thermite::dispatch(V, outline)]
fn gcv_kernel<V: SplineVector>(
    x: &[V::Element],
    ys: &[V::Element],
    stride: usize,
    weights: Option<&[V::Element]>,
    set_weights: Option<&[V::Element]>,
    fixed: V::Element,
    out: &mut SmoothingSpline<V::Element>,
) {
    let n = x.len();
    let m = n - 2;
    let b = bands(x);
    let mut w = Work {
        iw: vec![V::ZERO; n],
        y: vec![V::ZERO; n],
        p0: vec![V::ZERO; m],
        p1: vec![V::ZERO; m],
        p2: vec![V::ZERO; m],
        qty: vec![V::ZERO; m],
        d: vec![V::ZERO; m],
        e: vec![V::ZERO; m],
        f: vec![V::ZERO; m],
        gamma: vec![V::ZERO; m],
    };
    let mut tr_r = V::Element::ZERO;
    for &r in &b.r0 {
        tr_r = tr_r + r;
    }
    let mut col = 0;
    while col < stride {
        for k in 0..n {
            let base = match weights {
                Some(wt) => wt[k],
                None => V::Element::ONE,
            };
            // SAFETY: row k has `stride` entries and col + LANES <= stride.
            let ws = match set_weights {
                Some(sw) => (unsafe { V::load_unaligned(sw.as_ptr().add(k * stride + col)) }) * V::splat(base),
                None => V::splat(base),
            };
            w.iw[k] = V::ONE / ws;
            w.y[k] = unsafe { V::load_unaligned(ys.as_ptr().add(k * stride + col)) };
        }
        // P = Q^T W^-1 Q (bands) and Q^T y.
        let mut tr_p = V::ZERO;
        for j in 0..m {
            let (qa, qb, qc) = (V::splat(b.qa[j]), V::splat(b.qb[j]), V::splat(b.qc[j]));
            let (i0, i1, i2) = (w.iw[j], w.iw[j + 1], w.iw[j + 2]);
            w.p0[j] = (qa * qa).mul_adde(i0, (qb * qb).mul_adde(i1, qc * qc * i2));
            w.p1[j] = if j + 1 < m {
                let (qa1, qb1) = (V::splat(b.qa[j + 1]), V::splat(b.qb[j + 1]));
                (qb * qa1).mul_adde(i1, qc * qb1 * i2)
            } else {
                V::ZERO
            };
            w.p2[j] = if j + 2 < m {
                qc * V::splat(b.qa[j + 2]) * i2
            } else {
                V::ZERO
            };
            w.qty[j] = qa.mul_adde(w.y[j], qb.mul_adde(w.y[j + 1], qc * w.y[j + 2]));
            tr_p = tr_p + w.p0[j];
        }
        let lam = if fixed >= V::Element::ZERO {
            V::splat(fixed)
        } else {
            // GCV: a log-spaced scan around the scale where R and lam P
            // balance, then golden section inside the best cell.
            let center = (V::splat(tr_r) / tr_p).ln();
            let span = V::splat(V::Element::from_int(16)) * V::splat(V::Element::from_int(10)).ln();
            let step = span / V::splat(V::Element::from_int((SCAN - 1) as thermite::LargeInt));
            let lo0 = center - span * V::HALF;
            let (mut best, mut best_at) = (V::splat(V::Element::ORDER_MAX), lo0);
            let mut at = lo0;
            for _ in 0..SCAN {
                let (g, _) = solve(&b, &mut w, at.exp());
                let better = g.cmp_lt(best);
                best = better.select(g, best);
                best_at = better.select(at, best_at);
                at = at + step;
            }
            let (mut lo, mut hi) = (best_at - step, best_at + step);
            let five = V::splat(V::Element::from_int(5));
            let inv_phi = (five.sqrt() - V::ONE) * V::HALF;
            let mut c1 = hi - inv_phi * (hi - lo);
            let mut c2 = lo + inv_phi * (hi - lo);
            let mut g1 = solve(&b, &mut w, c1.exp()).0;
            let mut g2 = solve(&b, &mut w, c2.exp()).0;
            for _ in 0..GOLDEN {
                // Keep the side holding the smaller value, per lane.
                let left = g1.cmp_lt(g2);
                let nlo = left.select(lo, c1);
                let nhi = left.select(c2, hi);
                let nc1 = left.select(nhi - inv_phi * (nhi - nlo), c2);
                let nc2 = left.select(c1, nlo + inv_phi * (nhi - nlo));
                let probe = left.select(nc1, nc2);
                let gp = solve(&b, &mut w, probe.exp()).0;
                let ng1 = left.select(gp, g2);
                let ng2 = left.select(g1, gp);
                (lo, hi, c1, c2, g1, g2) = (nlo, nhi, nc1, nc2, ng1, ng2);
            }
            // The best of the final pair and the grid point.
            let pick = g1.cmp_lt(g2).select(c1, c2);
            let gpick = g1.min(g2);
            gpick.cmp_le(best).select(pick, best_at).exp()
        };
        let (_, tra) = solve(&b, &mut w, lam);
        // SAFETY: col + LANES <= stride = the lengths of lambda and edf.
        unsafe {
            lam.store_unaligned(out.lambda.as_mut_ptr().add(col));
            tra.store_unaligned(out.edf.as_mut_ptr().add(col));
        }
        // Fitted values and second derivatives (zero at the ends) to
        // per-segment monomials.
        let six = V::splat(V::Element::from_int(6));
        for i in 0..n - 1 {
            let h = V::splat(x[i + 1] - x[i]);
            let h2 = h * h;
            let (g0, g1v) = (fitted(&b, &w, lam, i), fitted(&b, &w, lam, i + 1));
            let (c0, c1v) = (second(&w, i), second(&w, i + 1));
            let a2 = h2 * c0 * V::HALF;
            let a3 = h2 * (c1v - c0) / six;
            let a1 = (g1v - g0) - h2 * (c0 + c0 + c1v) / six;
            // SAFETY: output rows 4i .. 4i + 4 exist with `stride` entries.
            unsafe {
                let p = out.coeffs.as_mut_ptr();
                let r = 4 * i * stride + col;
                g0.store_unaligned(p.add(r));
                a1.store_unaligned(p.add(r + stride));
                a2.store_unaligned(p.add(r + 2 * stride));
                a3.store_unaligned(p.add(r + 3 * stride));
            }
        }
        col += V::LANES;
    }
}

/// Fitted value `$g_k = y_k - \lambda w_k^{-1} (Q\gamma)_k$`.
#[inline(always)]
fn fitted<V: SplineVector>(b: &Bands<V::Element>, w: &Work<V>, lam: V, k: usize) -> V {
    w.y[k] - lam * w.iw[k] * q_gamma(b, &w.gamma, k)
}

/// Second derivative at sample `k`: zero at the ends (natural spline).
#[inline(always)]
fn second<V: SplineVector>(w: &Work<V>, k: usize) -> V {
    if k == 0 || k == w.gamma.len() + 1 {
        V::ZERO
    } else {
        w.gamma[k - 1]
    }
}
