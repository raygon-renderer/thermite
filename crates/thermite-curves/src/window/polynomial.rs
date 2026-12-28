//! Polynomial and rational windows, and Bohman, the one with a trigonometric tail.

use core::ops::{Div, Mul};

use thermite::{
    const_splat,
    math::{RealMath, policy::Policy},
    prelude::*,
};

use super::{Knots, PrimalElement, Profile, Reduced, Span, WindowQuadrature, edge_ranges, quadrature};
use thermite_quadrature::tables::gauss_legendre::GaussLegendreTables as _;

/// Bartlett (triangle): `$1 - a/R$`, evaluated as `$d/R$`.
#[derive(Clone, Copy, Debug, thermite::Promote)]
pub struct Bartlett<S> {
    span: Span<S>,
}

#[thermite::no_panic_all]
impl<S> Bartlett<S> {
    /// The triangle window on `span`.
    #[inline(always)]
    pub fn new(span: Span<S>) -> Self {
        Bartlett { span }
    }
}

// Edge orders: `d` for Bartlett and Welch, `$d^3$` for Parzen's outer cubic and Bohman's series.
stored_span!(Bartlett: 2, Welch: 2, Rectangular, Parzen: 6, Bohman: 6, Cauchy);

#[thermite::no_panic_all]
impl<V: RealMath, S: IntoVector<V>> Profile<V, S> for Bartlett<S> {
    jet_via_profile!();

    #[inline(always)]
    fn profile<P: Policy>(&self, span: &Span<V>, r: Reduced<V>) -> V {
        r.d.approx_div_p::<P>(span.half)
    }

    /// Exact: `$\int d/R\,\mathrm{d}d = (d_1 - d_0)(d_1 + d_0)/2R$` per side.
    #[inline(always)]
    fn integral<P: Policy, A: IntoVector<V>, B: IntoVector<V>>(&self, a: A, b: B) -> V
    where
        V: WindowQuadrature,
    {
        let span: Span<V> = self.span.into_vector();
        let [(p0, p1), (n0, n1)] = edge_ranges(a, b, &span);
        ((p1 - p0) * (p1 + p0) + (n1 - n0) * (n1 + n0)).approx_div_p::<P>(span.width)
    }
}

/// Welch (parabolic): `$1 - (a/R)^2$`, evaluated as `$(R^2 - a^2)/R^2$`.
#[derive(Clone, Copy, Debug, thermite::Promote)]
pub struct Welch<S> {
    span: Span<S>,
}

#[thermite::no_panic_all]
impl<S> Welch<S> {
    /// The Welch window on `span`.
    #[inline(always)]
    pub fn new(span: Span<S>) -> Self {
        Welch { span }
    }
}

#[thermite::no_panic_all]
impl<V: RealMath, S: IntoVector<V>> Profile<V, S> for Welch<S> {
    jet_via_profile!();

    #[inline(always)]
    fn profile<P: Policy>(&self, span: &Span<V>, r: Reduced<V>) -> V {
        r.rr.approx_div_p::<P>(span.half_sq)
    }

    /// Exact: with `$R^2 - a^2 = d(2R - d)$`, each side is
    /// `$(d_1 - d_0)\left(R(d_0 + d_1) - (d_0^2 + d_0 d_1 + d_1^2)/3\right)/R^2$`.
    #[inline(always)]
    fn integral<P: Policy, A: IntoVector<V>, B: IntoVector<V>>(&self, a: A, b: B) -> V
    where
        V: WindowQuadrature,
    {
        let span: Span<V> = self.span.into_vector();
        let r = span.half;
        let third: V = const_splat!(ratio <V::Element>: 1 / 3);
        let mut acc = V::ZERO;
        for (d0, d1) in edge_ranges(a, b, &span) {
            let sq = d0.mul_adde(d0 + d1, d1 * d1);
            acc = (d1 - d0).mul_adde(r.mul_adde(d0 + d1, -(sq * third)), acc);
        }
        acc.approx_div_p::<P>(span.half_sq)
    }
}

/// Rectangular (box, Dirichlet): 1 over the support.
#[derive(Clone, Copy, Debug, thermite::Promote)]
pub struct Rectangular<S> {
    span: Span<S>,
}

#[thermite::no_panic_all]
impl<S> Rectangular<S> {
    /// The rectangular window on `span`.
    #[inline(always)]
    pub fn new(span: Span<S>) -> Self {
        Rectangular { span }
    }
}

#[thermite::no_panic_all]
impl<V: RealMath, S: IntoVector<V>> Profile<V, S> for Rectangular<S> {
    jet_via_profile!();

    #[inline(always)]
    fn profile<P: Policy>(&self, _: &Span<V>, _: Reduced<V>) -> V {
        V::ONE
    }

    /// Exact: the length of `[a, b]` inside the support.
    #[inline(always)]
    fn integral<P: Policy, A: IntoVector<V>, B: IntoVector<V>>(&self, a: A, b: B) -> V
    where
        V: WindowQuadrature,
    {
        let [(p0, p1), (n0, n1)] = edge_ranges(a, b, &self.span.into_vector());
        (p1 - p0) + (n1 - n0)
    }
}

/// Parzen (de la Vallee Poussin), the cubic B-spline: with `$u = a/R$` and `$v = d/R = 1 - u$`,
/// `$1 - 6u^2 v$` for `$u \le 1/2$` and `$2v^3$` beyond (scipy `parzen`, whose natural sampling is
/// [`Sampling::Centered`](super::Sampling::Centered)).
#[derive(Clone, Copy, Debug, thermite::Promote)]
pub struct Parzen<S> {
    span: Span<S>,
}

#[thermite::no_panic_all]
impl<S> Parzen<S> {
    /// The Parzen window on `span`.
    #[inline(always)]
    pub fn new(span: Span<S>) -> Self {
        Parzen { span }
    }
}

#[thermite::no_panic_all]
impl<V: RealMath, S: IntoVector<V>> Profile<V, S> for Parzen<S> {
    jet_via_profile!();

    #[inline(always)]
    fn profile<P: Policy>(&self, span: &Span<V>, r: Reduced<V>) -> V {
        let u = r.a.approx_div_p::<P>(span.half);
        let v = r.d.approx_div_p::<P>(span.half);
        let six: V = const_splat!(int <V::Element>: 6);
        let inner = (u * u * v).mul_adde(-six, V::ONE);
        let outer = v * v * (v + v);
        u.cmp_le(V::HALF).select(inner, outer)
    }

    /// The join of the two cubics.
    #[inline(always)]
    fn knots(&self) -> Knots<V> {
        let half: V = self.span.half.into_vector();
        Knots::one(half * V::HALF)
    }

    /// Exact: the 2-point Gauss rule integrates each cubic piece exactly.
    #[inline(always)]
    fn integral<P: Policy, A: IntoVector<V>, B: IntoVector<V>>(&self, a: A, b: B) -> V
    where
        V: WindowQuadrature,
    {
        quadrature::<P, V, S, Self, A, B, false, false, 1>(self, a, b, &<PrimalElement<V>>::GL2)
    }
}

/// Bohman: `$(1 - u)\cos(\pi u) + \sin(\pi u)/\pi$`, `$u = a/R$` (scipy `bohman`).
///
/// About the edge it is `$(\sin y - y \cos y)/\pi$` with `$y = \pi d/R$`, which vanishes like
/// `$y^3/3\pi$` and cancels to nothing if formed directly. Below `y = 1` it is the series
/// `$\frac{y^3}{3\pi} \left(1 - \frac{y^2}{10}\left(1 - \frac{y^2}{28}\left(1 - \cdots\right)\right)\right)$`,
/// the `k`-th ratio `$1/(2k(2k+3))$`.
#[derive(Clone, Copy, Debug, thermite::Promote)]
pub struct Bohman<S> {
    span: Span<S>,
}

#[thermite::no_panic_all]
impl<S> Bohman<S> {
    /// The Bohman window on `span`.
    #[inline(always)]
    pub fn new(span: Span<S>) -> Self {
        Bohman { span }
    }
}

#[thermite::no_panic_all]
impl<V: RealMath, S: IntoVector<V>> Profile<V, S> for Bohman<S> {
    jet_via_profile!();

    #[inline(always)]
    fn profile<P: Policy>(&self, span: &Span<V>, r: Reduced<V>) -> V {
        let v = r.d.approx_div_p::<P>(span.half);
        let y = v * V::PI;
        let (sin, cos) = v.sincos_pi_p::<P>();
        let direct = (-y).mul_adde(cos, sin) * V::FRAC_1_PI;

        // 1 - y^2/(2k(2k+3)) (...), k = 9 down to 1.
        let y2 = y * y;
        let mut t = V::ONE;
        t = (y2 * t).mul_adde(const_splat!(ratio <V::Element>: -1 / 378), V::ONE);
        t = (y2 * t).mul_adde(const_splat!(ratio <V::Element>: -1 / 304), V::ONE);
        t = (y2 * t).mul_adde(const_splat!(ratio <V::Element>: -1 / 238), V::ONE);
        t = (y2 * t).mul_adde(const_splat!(ratio <V::Element>: -1 / 180), V::ONE);
        t = (y2 * t).mul_adde(const_splat!(ratio <V::Element>: -1 / 130), V::ONE);
        t = (y2 * t).mul_adde(const_splat!(ratio <V::Element>: -1 / 88), V::ONE);
        t = (y2 * t).mul_adde(const_splat!(ratio <V::Element>: -1 / 54), V::ONE);
        t = (y2 * t).mul_adde(const_splat!(ratio <V::Element>: -1 / 28), V::ONE);
        t = (y2 * t).mul_adde(const_splat!(ratio <V::Element>: -1 / 10), V::ONE);
        // y^3/(3 pi) = v^3 pi^2/3.
        let series = v * v * v * (V::PI_SQUARED * V::FRAC_1_3) * t;

        y.cmp_lt(V::ONE).select(series, direct)
    }
}

/// Cauchy (Abel-Poisson): `$1/(1 + (\alpha a/R)^2)$`, unit peak (Doerry, "Catalog of Window Taper
/// Functions for Sidelobe Control", Sandia SAND2017-4042, 2017, section 4.35, without its DC
/// normalization).
#[derive(Clone, Copy, Debug, thermite::Promote)]
pub struct Cauchy<S> {
    span: Span<S>,
    k: S,
}

#[thermite::no_panic_all]
impl<S: Copy + Mul<Output = S> + Div<Output = S>> Cauchy<S> {
    /// The Cauchy window with shape `alpha` on `span`.
    #[inline(always)]
    pub fn new(span: Span<S>, alpha: S) -> Self {
        let q = alpha / span.half;
        Cauchy { span, k: q * q }
    }
}

#[thermite::no_panic_all]
impl<V: RealMath, S: IntoVector<V>> Profile<V, S> for Cauchy<S> {
    jet_via_profile!();

    #[inline(always)]
    fn profile<P: Policy>(&self, _: &Span<V>, r: Reduced<V>) -> V {
        V::ONE.approx_div_p::<P>(r.a2.mul_adde(self.k.into_vector(), V::ONE))
    }
}
