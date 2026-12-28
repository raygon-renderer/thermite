//! Sine and circular easings.

use thermite::math::policy::Policy;
use thermite::math::{CoreMathWithPolicy, FloatConsts, PrimalProjection, RealMathWithPolicy};
use thermite::prelude::*;

use super::{Easing, fold, unfold};
use crate::CurveVector;

/// A quarter or half sine wave.
///
/// | Variant | Form |
/// |---|---|
/// | in | `2 sin_pi(t/4)^2`, equal to `$1 - \cos(\pi t / 2)$` but relatively accurate near 0 |
/// | out | `sin_pi(t/2)` |
/// | in-out | `sin_pi(t/2)^2`, equal to `$(1 - \cos(\pi t)) / 2$` |
/// | out-in | `sin_pi(t) / 2` folded about `$1/2$` |
#[derive(Clone, Copy, Debug, Default)]
pub struct Sine;

/// A quarter circle.
///
/// | Variant | Form |
/// |---|---|
/// | in | `$t^2 / (1 + \sqrt{(1 - t)(1 + t)})$`, equal to `$1 - \sqrt{1 - t^2}$` without its cancellation near 0 |
/// | out | `$\sqrt{t (2 - t)}$` |
/// | in-out | the in curve at `2m`, halved, folded about `$1/2$` |
/// | out-in | the out curve at `2m`, halved, folded about `$1/2$` |
///
/// Outside `[0, 1]` the square roots go negative and the result is NaN.
#[derive(Clone, Copy, Debug, Default)]
pub struct Circ;

#[thermite::no_panic_all]
impl<E: FloatElement> Easing<E> for Sine {
    #[inline(always)]
    fn ease_in_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        E: IntoVector<T::Primal>,
    {
        let quarter: T = thermite::const_splat!(ratio <T::Element>: 1 / 4);
        let s = (t * quarter).sin_pi_p::<P>();
        (s + s) * s
    }

    #[inline(always)]
    fn ease_out_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        E: IntoVector<T::Primal>,
    {
        (t * T::HALF).sin_pi_p::<P>()
    }

    #[inline(always)]
    fn ease_in_out_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        E: IntoVector<T::Primal>,
    {
        let s = (t * T::HALF).sin_pi_p::<P>();
        s * s
    }

    #[inline(always)]
    fn ease_out_in_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        E: IntoVector<T::Primal>,
    {
        // sin_pi(m) = sin_pi(t) on both halves, so no fold of the argument.
        let half: T = T::HALF;
        let lo = t.cmp_lt(half);
        unfold(lo, t.sin_pi_p::<P>() * half)
    }
}

#[thermite::no_panic_all]
impl Circ {
    #[inline(always)]
    fn in_<V: CoreMathWithPolicy>(t: V) -> V {
        let q = (V::ONE - t) * (V::ONE + t);
        (t * t) / (V::ONE + q.sqrt())
    }

    #[inline(always)]
    fn out<V: CoreMathWithPolicy>(t: V) -> V {
        let two: V = thermite::const_splat!(int <V::Element>: 2);
        (t * (two - t)).sqrt()
    }
}

#[thermite::no_panic_all]
impl<E: FloatElement> Easing<E> for Circ {
    #[inline(always)]
    fn ease_in_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        E: IntoVector<T::Primal>,
    {
        Self::in_(t)
    }

    #[inline(always)]
    fn ease_out_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        E: IntoVector<T::Primal>,
    {
        Self::out(t)
    }

    #[inline(always)]
    fn ease_in_out_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        E: IntoVector<T::Primal>,
    {
        let (lo, m) = fold(t);
        unfold(lo, Self::in_(m + m) * T::HALF)
    }

    #[inline(always)]
    fn ease_out_in_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        E: IntoVector<T::Primal>,
    {
        let (lo, m) = fold(t);
        unfold(lo, Self::out(m + m) * T::HALF)
    }
}
