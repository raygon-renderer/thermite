//! Overshoot: a cubic that dips below 0 (in) or overshoots 1 (out) before settling.

use thermite::into_vector::promote_value;
use thermite::math::policy::Policy;
use thermite::math::scalar::Unwrap;
use thermite::math::{FloatConsts, PrimalProjection, RealMathWithPolicy};
use thermite::prelude::*;

use super::Easing;
use crate::CurveVector;

/// Cubic overshoot easing with overshoot `s`: in is `$t^2 ((s + 1) t - s)$`.
///
/// This is Penner's "back" easing.
///
/// | Variant | Form |
/// |---|---|
/// | in | `$t^2 ((s + 1) t - s)$` |
/// | out | `$t (t ((s + 1) t - (2s + 3)) + (s + 3))$`, the mirror of in expanded so it stays relatively accurate near 0 |
/// | in-out | `$T^2 ((s' + 1) T / 2 \mp s' / 2) + c$` with `$(T, c) = (2t, 0)$` below `$1/2$` and `$(2t - 2, 1)$` above |
/// | out-in | `$w^2 ((s + 1) w / 2 - \mathrm{sign}(w)\, s / 2) + 1/2$`, `$w = 2t - 1$` |
///
/// `s` sets the in curve's dip: its minimum is `$-4 s^3 / (27 (s + 1)^2)$`, so
/// the default `s = 1.70158` dips 10%. In-out uses `s' = 1.525 s` by default
/// (Penner's factor, which keeps each half's dip near 10%), and out-in uses `s`, as Qt
/// does. `s = 0` is [`Cubic`](type@super::Cubic).
///
/// Robert Penner, _Easing Equations_ v1.5 (BSD).
#[derive(Clone, Copy, Debug, Unwrap)]
#[doc(alias = "Back")]
pub struct Overshoot<V> {
    s: V,
    s1: V,
    out_b: V,
    out_c: V,
    io_a: V,
    io_b: V,
    oi_a: V,
    oi_b: V,
}

#[thermite::no_panic_all]
impl<V: FloatVector> Overshoot<V> {
    /// Overshoot `s` for in, out and out-in, and `1.525 s` for in-out.
    #[inline(always)]
    pub fn new(s: V) -> Self {
        let factor: V = thermite::const_splat!(ratio <V::Element>: 61 / 40);
        Self::with_in_out(s, s * factor)
    }

    /// Overshoot `s` for in, out and out-in, and `s_in_out` for in-out.
    #[inline(always)]
    pub fn with_in_out(s: V, s_in_out: V) -> Self {
        let half: V = thermite::const_splat!(ratio <V::Element>: 1 / 2);
        let (two, three): (V, V) = (
            thermite::const_splat!(int <V::Element>: 2),
            thermite::const_splat!(int <V::Element>: 3),
        );
        let s1 = s + V::ONE;
        Self {
            s,
            s1,
            out_b: s.mul_adde(two, three),
            out_c: s + three,
            io_a: (s_in_out + V::ONE) * half,
            io_b: s_in_out * half,
            oi_a: s1 * half,
            oi_b: s * half,
        }
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> Default for Overshoot<V> {
    /// Penner's `s = 1.70158`.
    #[inline(always)]
    fn default() -> Self {
        Self::new(thermite::const_splat!(ratio <V::Element>: 170158 / 100000))
    }
}

#[thermite::no_panic_all]
impl<E: FloatElement, S: Copy> Easing<E, S> for Overshoot<S> {
    #[inline(always)]
    fn ease_in_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        S: IntoVector<T::Primal>,
    {
        promote_value::<T>(self.s1).mul_adde(t, -promote_value::<T>(self.s)) * (t * t)
    }

    #[inline(always)]
    fn ease_out_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        S: IntoVector<T::Primal>,
    {
        promote_value::<T>(self.s1)
            .mul_adde(t, -promote_value::<T>(self.out_b))
            .mul_adde(t, promote_value::<T>(self.out_c))
            * t
    }

    #[inline(always)]
    fn ease_in_out_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        S: IntoVector<T::Primal>,
    {
        let half: T = thermite::const_splat!(ratio <T::Element>: 1 / 2);
        let two: T = thermite::const_splat!(int <T::Element>: 2);
        let lo = t.cmp_lt(half);
        let t2 = t + t;
        // `2t - 2` is exact on [1/2, 1].
        let w = lo.select(t2, t2 - two);
        let k = lo.select(
            -promote_value::<T>(self.io_b),
            promote_value::<T>(self.io_b),
        );
        let c = lo.select(T::ZERO, T::ONE);
        (promote_value::<T>(self.io_a).mul_adde(w, k) * w).mul_adde(w, c)
    }

    #[inline(always)]
    fn ease_out_in_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        S: IntoVector<T::Primal>,
    {
        let half: T = thermite::const_splat!(ratio <T::Element>: 1 / 2);
        let w = (t + t) - T::ONE;
        let k = w.cmp_lt(T::ZERO).select(
            promote_value::<T>(self.oi_b),
            -promote_value::<T>(self.oi_b),
        );
        (promote_value::<T>(self.oi_a).mul_adde(w, k) * w).mul_adde(w, half)
    }
}
