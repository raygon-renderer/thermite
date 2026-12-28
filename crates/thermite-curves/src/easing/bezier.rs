//! CSS `cubic-bezier()` easing.

use thermite::into_vector::promote_value;
use thermite::math::algorithms::{RootFinder, StandardNewton};
use thermite::math::policy::Policy;
use thermite::math::scalar::Unwrap;
use thermite::math::{CoreMathWithPolicy, FloatConsts, PrimalProjection, RealMathWithPolicy};
use thermite::prelude::*;

use super::{Easing, fold, unfold};
use crate::CurveVector;

/// One direction of a [`CubicBezier`]: power-form coefficients of `x(s)` and
/// `y(s)`, and the end gradients used past `[0, 1]`.
#[derive(Clone, Copy, Debug, Unwrap)]
struct Unit<V> {
    ax: V,
    bx: V,
    cx: V,
    ay: V,
    by: V,
    cy: V,
    start: V,
    end: V,
}

#[thermite::no_panic_all]
impl<V: FloatVector> Unit<V> {
    /// Power-basis coefficients: `c = 3 p1`, `b = 3 (p2 - p1) - c`, `a = 1 - c - b`.
    #[inline(always)]
    fn new(x1: V, y1: V, x2: V, y2: V) -> Self {
        let three: V = thermite::const_splat!(int <V::Element>: 3);
        let (cx, cy) = (three * x1, three * y1);
        let (bx, by) = (three.mul_sube(x2 - x1, cx), three.mul_sube(y2 - y1, cy));
        // Gradients at the ends, for inputs outside [0, 1], the same as WebKit's.
        let start = x1.cmp_gt(V::ZERO).select(
            y1 / x1,
            (y1.cmp_eq(V::ZERO) & x2.cmp_gt(V::ZERO)).select(y2 / x2, V::ZERO),
        );
        let end = x2.cmp_lt(V::ONE).select(
            (y2 - V::ONE) / (x2 - V::ONE),
            (y2.cmp_eq(V::ONE) & x1.cmp_lt(V::ONE)).select((y1 - V::ONE) / (x1 - V::ONE), V::ZERO),
        );
        Self {
            ax: V::ONE - cx - bx,
            bx,
            cx,
            ay: V::ONE - cy - by,
            by,
            cy,
            start,
            end,
        }
    }
}

#[thermite::no_panic_all]
impl<S: Copy> Unit<S> {
    #[inline(always)]
    fn eval<P: Policy, V: CoreMathWithPolicy + PrimalProjection>(&self, t: V) -> V
    where
        S: IntoVector<V::Primal>,
    {
        let (ax, bx, cx): (V, V, V) = (
            promote_value::<V>(self.ax),
            promote_value::<V>(self.bx),
            promote_value::<V>(self.cx),
        );
        let (ay, by, cy): (V, V, V) = (
            promote_value::<V>(self.ay),
            promote_value::<V>(self.by),
            promote_value::<V>(self.cy),
        );
        // Solve x(s) = t on the open interval. The ends are exact (x(0) = 0,
        // x(1) = 1). Other lanes solve a stand-in so the bracket stays valid.
        let inside = t.cmp_gt(V::ZERO) & t.cmp_lt(V::ONE);
        let target = inside.select(t, V::HALF);
        let three: V = thermite::const_splat!(int <V::Element>: 3);
        let a3 = three * ax;
        // Halley: x'' is one more FMA, and cubic convergence takes a third fewer
        // steps. The solve runs until its slowest lane is done.
        let (mut s, _) = StandardNewton::new(<V as FloatVector>::EPSILON + <V as FloatVector>::EPSILON)
            .bounded(V::ZERO, V::ONE)
            .solve_halley::<P, _>(target, inside, |s: V| {
                let x = ax.mul_adde(s, bx).mul_adde(s, cx) * s;
                let dx = a3.mul_adde(s, bx + bx).mul_adde(s, cx);
                let ddx = (a3 + a3).mul_adde(s, bx + bx);
                (x - target, dx, ddx)
            });
        // The solve stops on the value alone. On a composite each Newton step from there
        // doubles the derivative orders that are right, and a composite of `n` parts
        // carries orders below `n`.
        let mut known = 1;
        while known < const { size_of::<V>() / size_of::<V::Primal>() } {
            let x = ax.mul_adde(s, bx).mul_adde(s, cx) * s;
            let dx = a3.mul_adde(s, bx + bx).mul_adde(s, cx);
            s = dx.cmp_ne(V::ZERO).select(s - (x - target) / dx, s);
            known *= 2;
        }
        // At and past the ends: the end's value (exact) and its gradient.
        let start = t.cmp_le(V::ZERO);
        let end = start.select(V::ZERO, V::ONE);
        let slope = start.select(
            promote_value::<V>(self.start),
            promote_value::<V>(self.end),
        );
        inside.select(
            ay.mul_adde(s, by).mul_adde(s, cy) * s,
            slope.mul_adde(t - end, end),
        )
    }
}

/// CSS `cubic-bezier(x1, y1, x2, y2)`: the cubic Bezier from `(0, 0)` to
/// `(1, 1)` with control points `(x1, y1)` and `(x2, y2)`, read as `y` against
/// `x`. `x1` and `x2` must lie in `[0, 1]` so `x` is monotonic. `y1` and `y2`
/// are free, so the curve may overshoot.
///
/// Each evaluation solves `x(s) = t` per lane with Halley's method bracketed
/// on `[0, 1]` (bisection when a step leaves it), then evaluates `y(s)`.
/// Outside `[0, 1]` the curve continues along its end tangents, as WebKit
/// does.
///
/// | Variant | Form |
/// |---|---|
/// | in | the curve as given |
/// | out | the curve with mirrored control points `(1 - x2, 1 - y2)`, `(1 - x1, 1 - y1)`, built once |
/// | in-out | the in curve at `2m`, halved, folded about `$1/2$` |
/// | out-in | the out curve at `2m`, halved, folded about `$1/2$` |
///
/// CSS Easing Functions Level 1, "Cubic Bezier easing functions".
#[derive(Clone, Copy, Debug, Unwrap)]
pub struct CubicBezier<V> {
    in_: Unit<V>,
    out: Unit<V>,
}

#[thermite::no_panic_all]
impl<V: FloatVector> CubicBezier<V> {
    /// Control points `(x1, y1)` and `(x2, y2)`, `x1, x2` in `[0, 1]`.
    #[inline(always)]
    pub fn new(x1: V, y1: V, x2: V, y2: V) -> Self {
        Self {
            in_: Unit::new(x1, y1, x2, y2),
            out: Unit::new(V::ONE - x2, V::ONE - y2, V::ONE - x1, V::ONE - y1),
        }
    }

    /// CSS `ease`: `cubic-bezier(0.25, 0.1, 0.25, 1)`.
    #[inline(always)]
    pub fn css_ease() -> Self {
        let (q, t): (V, V) = (
            thermite::const_splat!(ratio <V::Element>: 1 / 4),
            thermite::const_splat!(ratio <V::Element>: 1 / 10),
        );
        Self::new(q, t, q, V::ONE)
    }

    /// CSS `ease-in`: `cubic-bezier(0.42, 0, 1, 1)`.
    #[inline(always)]
    pub fn css_ease_in() -> Self {
        Self::new(
            thermite::const_splat!(ratio <V::Element>: 21 / 50),
            V::ZERO,
            V::ONE,
            V::ONE,
        )
    }

    /// CSS `ease-out`: `cubic-bezier(0, 0, 0.58, 1)`.
    #[inline(always)]
    pub fn css_ease_out() -> Self {
        Self::new(
            V::ZERO,
            V::ZERO,
            thermite::const_splat!(ratio <V::Element>: 29 / 50),
            V::ONE,
        )
    }

    /// CSS `ease-in-out`: `cubic-bezier(0.42, 0, 0.58, 1)`.
    #[inline(always)]
    pub fn css_ease_in_out() -> Self {
        Self::new(
            thermite::const_splat!(ratio <V::Element>: 21 / 50),
            V::ZERO,
            thermite::const_splat!(ratio <V::Element>: 29 / 50),
            V::ONE,
        )
    }
}

#[thermite::no_panic_all]
impl<E: FloatElement, S: Copy> Easing<E, S> for CubicBezier<S> {
    #[inline(always)]
    fn ease_in_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        S: IntoVector<T::Primal>,
    {
        self.in_.eval::<P, T>(t)
    }

    #[inline(always)]
    fn ease_out_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        S: IntoVector<T::Primal>,
    {
        self.out.eval::<P, T>(t)
    }

    #[inline(always)]
    fn ease_in_out_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        S: IntoVector<T::Primal>,
    {
        let (lo, m) = fold(t);
        unfold(lo, self.in_.eval::<P, T>(m + m) * T::HALF)
    }

    #[inline(always)]
    fn ease_out_in_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        S: IntoVector<T::Primal>,
    {
        let (lo, m) = fold(t);
        unfold(lo, self.out.eval::<P, T>(m + m) * T::HALF)
    }
}
