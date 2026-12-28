//! Outlier-robust fitting: iteratively reweighted least squares (IRLS) over
//! the smoothing fits.
//!
//! Each round fits with weights `$w_k \rho_k$`, then sets `$\rho_k = \psi(u_k) / u_k$`
//! from the standardized residuals `$u_k = r_k / \sigma$`, with the scale `$\sigma$`
//! from the median absolute deviation (MAD / 0.6745, consistent for normal
//! noise). Samples far from the curve lose weight instead of pulling it
//! toward them, and with [`Loss::Tukey`] they drop out entirely. (Huber, _Robust
//! estimation of a location parameter_, 1964; Holland and Welsch, _Robust
//! regression using iteratively reweighted least-squares_, 1977, for the
//! scheme and the 95%-efficiency tuning constants.)

use alloc::vec;
use alloc::vec::Vec;

use thermite::prelude::*;

use crate::gcv::{SmoothingSpline, smoothing_impl};
use crate::lsq::FitError;
use crate::smooth::{Smoothed, smooth};
use crate::{Monomial, NonUniform, Spline, SplineVector};

/// The robust loss, by its tuning constant on standardized residuals.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Loss<E> {
    /// Quadratic within `k`, linear beyond: outliers keep weight `k / |u|`.
    Huber(E),
    /// Tukey's biweight: weight `$\left(1 - (u / c)^2\right)^2$` within `c`, none beyond.
    Tukey(E),
}

#[thermite::no_panic_all]
impl<E: FloatElement> Loss<E> {
    /// Huber with `k = 1.345` (95% efficiency under normal noise).
    pub fn huber() -> Self {
        Self::Huber(E::from_int(1345) / E::from_int(1000))
    }

    /// Tukey with `c = 4.685` (95% efficiency under normal noise).
    pub fn tukey() -> Self {
        Self::Tukey(E::from_int(4685) / E::from_int(1000))
    }

    /// `psi(u) / u`, floored at `floor` so no sample's weight reaches zero.
    fn weight(self, u: E, floor: E) -> E {
        let a = if u < E::ZERO { -u } else { u };
        let w = match self {
            Self::Huber(k) => {
                if a <= k {
                    E::ONE
                } else {
                    k / a
                }
            }
            Self::Tukey(c) => {
                if a < c {
                    let v = E::ONE - (u / c) * (u / c);
                    v * v
                } else {
                    E::ZERO
                }
            }
        };
        if w < floor { floor } else { w }
    }
}

/// How the reweighting ended, per call.
#[derive(Debug, Clone)]
pub struct Robust<E, F> {
    /// The final fit.
    pub fit: F,
    /// The robustness weights `rho` (multiplying the given weights), in the
    /// bank layout `rho[k * stride + s]` (one data set: one per sample).
    pub rho: Vec<E>,
    /// The residual scale `sigma` per data set.
    pub scale: Vec<E>,
    pub iterations: usize,
    /// Whether the weights settled (largest change under 1e-6) before
    /// `max_iter`.
    pub converged: bool,
}

/// Smallest robustness weight: the penalized solver needs `1 / weight`.
#[thermite::no_panic]
fn floor<E: FloatElement>() -> E {
    E::ONE / E::from_int(1_000_000)
}

/// `$\Phi^{-1}(\tfrac34)$`, the MAD of a unit normal (mpmath:
/// `$\sqrt{2}\,\mathrm{erfinv}(\tfrac12)$` = 0.674489750196081743...).
#[thermite::no_panic]
fn mad_normal<E: FloatElement>() -> E {
    // Seven digits per step: every integer stays exact in f32 too.
    let ten7 = E::from_int(10_000_000);
    (E::from_int(6_744_897) + (E::from_int(5_019_608) + E::from_int(1_743_202) / ten7) / ten7) / ten7
}

/// Median of `v` (reordered in place). Even lengths average the middle pair.
fn median<E: FloatElement>(v: &mut [E]) -> E {
    let n = v.len();
    let cmp = |a: &E, b: &E| a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal);
    let (_, &mut hi, _) = v.select_nth_unstable_by(n / 2, cmp);
    if n % 2 == 1 {
        return hi;
    }
    let lo = v[..n / 2]
        .iter()
        .copied()
        .fold(E::ORDER_MIN, |a, b| if b > a { b } else { a });
    (lo + hi) / (E::ONE + E::ONE)
}

/// Residual scale by MAD.
fn mad_scale<E: FloatElement>(r: &mut [E]) -> E {
    let med = median(r);
    for v in r.iter_mut() {
        let d = *v - med;
        *v = if d < E::ZERO { -d } else { d };
    }
    median(r) / mad_normal::<E>()
}

/// Updates `rho` for one data set from its residuals and returns the scale and
/// the largest weight change.
fn reweight<E: FloatElement>(r: &[E], loss: Loss<E>, rho: &mut [E], scratch: &mut [E]) -> (E, E) {
    scratch.copy_from_slice(r);
    let sigma = mad_scale(scratch);
    let mut change = E::ZERO;
    if sigma > E::ZERO {
        for (k, &rk) in r.iter().enumerate() {
            let w = loss.weight(rk / sigma, floor());
            let d = w - rho[k];
            let d = if d < E::ZERO { -d } else { d };
            if d > change {
                change = d;
            }
            rho[k] = w;
        }
    }
    (sigma, change)
}

/// Fitted values of per-segment monomial rows at the breakpoints: segment
/// `k`'s constant term, and the last segment's sum at the far end.
fn value_at_break<E: FloatElement>(coeffs: &[E], stride: usize, s: usize, k: usize, segments: usize) -> E {
    if k < segments {
        coeffs[4 * k * stride + s]
    } else {
        let r = 4 * (segments - 1) * stride + s;
        coeffs[r] + coeffs[r + stride] + coeffs[r + 2 * stride] + coeffs[r + 3 * stride]
    }
}

/// Robust [`smoothing_spline`](crate::gcv::smoothing_spline): IRLS with
/// `loss`, refitting (and, for `lambda = None`, re-choosing `lambda` by
/// GCV) every round, for at most `max_iter` rounds. Every data set has its
/// own weights, scale and `lambda`. Padding lanes past `sets` are fitted
/// like the others.
///
/// # Errors
///
/// As [`smoothing_spline`](crate::gcv::smoothing_spline).
///
/// # Panics
///
/// As [`smoothing_spline`](crate::gcv::smoothing_spline), or if
/// `sets > stride` or `max_iter` is zero.
#[allow(clippy::too_many_arguments)]
#[thermite::dispatch(V, outline)]
pub fn robust_smoothing_spline<V: SplineVector>(
    x: &[V::Element],
    ys: &[V::Element],
    stride: usize,
    sets: usize,
    weights: Option<&[V::Element]>,
    lambda: Option<V::Element>,
    loss: Loss<V::Element>,
    max_iter: usize,
) -> Result<Robust<V::Element, SmoothingSpline<V::Element>>, FitError> {
    assert!(sets <= stride, "sets must not exceed stride");
    assert!(max_iter > 0, "at least one round");
    let n = x.len();
    let mut rho = vec![V::Element::ONE; ys.len()];
    let mut scale = vec![V::Element::ZERO; stride];
    let (mut r, mut scratch) = (vec![V::Element::ZERO; n], vec![V::Element::ZERO; n]);
    let mut rho_s = vec![V::Element::ZERO; n];
    let mut fit = smoothing_impl::<V>(x, ys, stride, weights, None, lambda)?;
    let (mut iterations, mut converged) = (0, false);
    while iterations < max_iter {
        iterations += 1;
        let mut change = V::Element::ZERO;
        for s in 0..sets {
            for k in 0..n {
                r[k] = ys[k * stride + s] - value_at_break(&fit.coeffs, stride, s, k, n - 1);
                rho_s[k] = rho[k * stride + s];
            }
            let (sigma, c) = reweight(&r, loss, &mut rho_s, &mut scratch);
            scale[s] = sigma;
            if c > change {
                change = c;
            }
            for k in 0..n {
                rho[k * stride + s] = rho_s[k];
            }
        }
        fit = smoothing_impl::<V>(x, ys, stride, weights, Some(&rho), lambda)?;
        if change < floor() {
            converged = true;
            break;
        }
    }
    Ok(Robust {
        fit,
        rho,
        scale,
        iterations,
        converged,
    })
}

/// Robust [`smooth`]: the fit with residual budget `s` and at most
/// `max_segments` segments, reweighted by `loss`, for one data set `y`.
///
/// [`smooth`] squares its weights, so each round fits with weights
/// `$w_k \sqrt{\rho_k}$`. The budget then bounds the reweighted residual
/// `$\sum_k w_k^2 \rho_k r_k^2$`, which at convergence is the robust loss's
/// IRLS objective: outliers spend little of it.
///
/// The weights start from [`robust_smoothing_spline`] (lambda by GCV) on the
/// same data, so a fit with room to chase the outliers still sees them.
///
/// # Errors
///
/// As [`smooth`], and also those of [`robust_smoothing_spline`], which is
/// stricter: [`FitError::Unsorted`] for `x` not strictly increasing and
/// [`FitError::BadWeight`] for a zero weight. Drop a sample to ignore it.
///
/// # Panics
///
/// As [`smooth`], or if `y` and `x` differ in length or `max_iter` is zero.
#[allow(clippy::too_many_arguments)]
#[thermite::dispatch(V, outline)]
pub fn robust_smooth<V: SplineVector>(
    x: &[V::Element],
    y: &[V::Element],
    weights: Option<&[V::Element]>,
    s: V::Element,
    max_segments: usize,
    loss: Loss<V::Element>,
    max_iter: usize,
) -> Result<Robust<V::Element, Smoothed<V::Element>>, FitError> {
    let n = x.len();
    assert_eq!(y.len(), n, "one y per x");
    assert!(max_iter > 0, "at least one round");
    // One data set in lane 0 of a `V::LANES`-wide bank, and the other lanes copy it.
    let stride = V::LANES;
    let mut ys = vec![V::Element::ZERO; n * stride];
    for k in 0..n {
        ys[k * stride..(k + 1) * stride].fill(y[k]);
    }
    let base = |k: usize| weights.map_or(V::Element::ONE, |w| w[k]);
    // Seed the weights from the robust GCV smoothing spline: a first
    // budget fit with a generous segment cap can chase the outliers so
    // closely that their residuals never single them out. (The budget fit
    // squares its weights, but the penalized fit does not.)
    let w2: Vec<V::Element> = (0..n).map(|k| base(k) * base(k)).collect();
    let seed = robust_smoothing_spline::<V>(x, &ys, stride, 1, Some(&w2), None, loss, max_iter)?;
    let mut rho: Vec<V::Element> = seed.rho.iter().step_by(stride).copied().collect();
    let mut w_eff: Vec<V::Element> = (0..n)
        .map(|k| base(k) * V::splat(rho[k]).sqrt().extract::<0>())
        .collect();
    let (mut r, mut scratch) = (vec![V::Element::ZERO; n], vec![V::Element::ZERO; n]);
    let mut fit = smooth::<V>(x, &ys, stride, 1, Some(&w_eff), s, max_segments)?;
    let mut scale = vec![V::Element::ZERO; 1];
    let (mut iterations, mut converged) = (0, false);
    while iterations < max_iter {
        iterations += 1;
        // Residuals at the samples, through the spline itself.
        let col: Vec<V::Element> = fit.coeffs.iter().step_by(stride).copied().collect();
        Spline::<_, _, Monomial>::new(NonUniform::new(&fit.breaks), &col).eval_slice::<V>(x, &mut r);
        for (rk, &yk) in r.iter_mut().zip(y) {
            *rk = yk - *rk;
        }
        let (sigma, change) = reweight(&r, loss, &mut rho, &mut scratch);
        scale[0] = sigma;
        for k in 0..n {
            w_eff[k] = base(k) * V::splat(rho[k]).sqrt().extract::<0>();
        }
        fit = smooth::<V>(x, &ys, stride, 1, Some(&w_eff), s, max_segments)?;
        if change < floor() {
            converged = true;
            break;
        }
    }
    Ok(Robust {
        fit,
        rho,
        scale,
        iterations,
        converged,
    })
}
