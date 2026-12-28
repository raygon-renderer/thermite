//! Smoothstep easings of any order, and CSS-style steps.

use thermite::into_vector::promote_value;
use thermite::math::policy::Policy;
use thermite::math::scalar::Unwrap;
use thermite::math::{CoreMathWithPolicy, FloatConsts, PrimalProjection, RealMathWithPolicy};
use thermite::prelude::*;

use super::{Easing, fold, unfold};
use crate::CurveVector;

/// The order-`N` smoothstep `S` (degree `2N - 1`, flat to order `N - 1` at
/// both ends, `N = 2` is `$3t^2 - 2t^3$`, `N = 3` smootherstep), as
/// [`smoothstep`](thermite::math::RealMath::smoothstep) numbers it.
///
/// `S` is itself an in-out curve. In and out are its two halves stretched to
/// `[0, 1]` (Bevy's `SmoothStepIn` / `SmoothStepOut`):
///
/// | Variant | Form |
/// |---|---|
/// | in | `$2 S(t/2)$` |
/// | out | `$2 D(t/2)$`, `$D(x) = S(1/2 + x) - 1/2$` |
/// | in-out | `S(t)` |
/// | out-in | `D(m)` folded about `$1/2$` |
///
/// `D` is [`smoothstep_centered`](thermite::math::RealMath::smoothstep_centered),
/// evaluated directly, so the out halves stay relatively accurate near their
/// start instead of cancelling `$S(1/2) - 1/2$`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Smoothstep<const N: usize>;

#[thermite::no_panic_all]
impl<E: FloatElement, const N: usize> Easing<E> for Smoothstep<N> {
    #[inline(always)]
    fn ease_in_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        E: IntoVector<T::Primal>,
    {
        let y = (t * T::HALF).smoothstep_p::<P, N>(None);
        y + y
    }

    #[inline(always)]
    fn ease_out_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        E: IntoVector<T::Primal>,
    {
        let y = (t * T::HALF).smoothstep_centered_p::<P, N>();
        y + y
    }

    #[inline(always)]
    fn ease_in_out_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        E: IntoVector<T::Primal>,
    {
        t.smoothstep_p::<P, N>(None)
    }

    #[inline(always)]
    fn ease_out_in_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        E: IntoVector<T::Primal>,
    {
        let (lo, m) = fold(t);
        unfold(lo, m.smoothstep_centered_p::<P, N>())
    }
}

/// Where a [`Steps`] easing jumps, as CSS `steps()` names it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Jump {
    /// The first jump at `t = 0`: `n` steps, never 0 inside the range.
    Start,
    /// The last jump at `t = 1` (CSS's default): `n` steps from 0.
    #[default]
    End,
    /// Jumps strictly inside: `n - 1` jumps, holding 0 and 1 at the ends.
    None,
    /// Jumps at both ends: `n + 1` levels.
    Both,
}

/// CSS `steps(n, jump)`: `clamp((floor(n t) + a) / s, 0, 1)` with
/// `(a, s) = (1, n)`, `(0, n)`, `(0, n - 1)`, `(1, n + 1)` for
/// [`Jump::Start`], [`End`](Jump::End), [`None`](Jump::None),
/// [`Both`](Jump::Both). `s` is at least 1.
///
/// In is CSS's curve. Out is its mirror, `1 - in(1 - t)`, which swaps which
/// side of each jump is closed. In-out and out-in fold the in and out curves
/// about `$1/2$`. `$\lfloor n t \rfloor$` at an exact multiple can land one step either
/// way after rounding, as it does in browsers.
///
/// CSS Easing Functions Level 1, "Step easing functions".
#[derive(Clone, Copy, Debug, Unwrap)]
pub struct Steps<V> {
    n: V,
    a: V,
    s: V,
    #[unwrap(skip)]
    jump: Jump,
}

#[thermite::no_panic_all]
impl<V: FloatVector> Steps<V> {
    /// `n` steps (a positive integer per lane) jumping at `jump`.
    #[inline(always)]
    pub fn new(n: V, jump: Jump) -> Self {
        let (a, s) = match jump {
            Jump::Start => (V::ONE, n),
            Jump::End => (V::ZERO, n),
            Jump::None => (V::ZERO, n - V::ONE),
            Jump::Both => (V::ONE, n + V::ONE),
        };
        Self {
            n,
            a,
            s: s.max(V::ONE),
            jump,
        }
    }

    /// The jump mode this was built with.
    #[inline(always)]
    pub fn jump(&self) -> Jump {
        self.jump
    }
}

#[thermite::no_panic_all]
impl<S: Copy> Steps<S> {
    #[inline(always)]
    fn in_<T: CoreMathWithPolicy + PrimalProjection>(&self, t: T) -> T
    where
        S: IntoVector<T::Primal>,
    {
        let (n, a, s): (T, T, T) = (
            promote_value::<T>(self.n),
            promote_value::<T>(self.a),
            promote_value::<T>(self.s),
        );
        ((t * n).floor() + a) / s
    }

    #[inline(always)]
    fn clamp<V: CoreMathWithPolicy>(y: V) -> V {
        if const { thermite::features::STRICT_IEEE754 } {
            let y = y.cmp_lt(V::ZERO).select(V::ZERO, y);
            y.cmp_gt(V::ONE).select(V::ONE, y)
        } else {
            y.max(V::ZERO).min(V::ONE)
        }
    }
}

#[thermite::no_panic_all]
impl<E: FloatElement, S: Copy> Easing<E, S> for Steps<S> {
    #[inline(always)]
    fn ease_in_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        S: IntoVector<T::Primal>,
    {
        Self::clamp(self.in_(t))
    }

    #[inline(always)]
    fn ease_out_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        S: IntoVector<T::Primal>,
    {
        T::ONE - Self::clamp(self.in_(T::ONE - t))
    }

    #[inline(always)]
    fn ease_in_out_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        S: IntoVector<T::Primal>,
    {
        let (lo, m) = fold(t);
        unfold(lo, Self::clamp(self.in_(m + m)) * T::HALF)
    }

    #[inline(always)]
    fn ease_out_in_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        S: IntoVector<T::Primal>,
    {
        let (lo, m) = fold(t);
        unfold(lo, (T::ONE - Self::clamp(self.in_(T::ONE - (m + m)))) * T::HALF)
    }
}
