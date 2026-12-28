//! Bounce: a ball dropped onto the target, rebounding `N` times.

use thermite::into_vector::promote_value;
use thermite::math::policy::Policy;
use thermite::math::scalar::Unwrap;
use thermite::math::{FloatConsts, PrimalProjection, RealMathWithPolicy};
use thermite::prelude::*;

use super::{Easing, fold, unfold};
use crate::CurveVector;

/// A ball under constant gravity with coefficient of restitution `e`,
/// rebounding `N` times. Out is the ball dropped onto 1.
///
/// The first arc falls from 0 to 1 in time `d0`, and rebound `k` lasts
/// `$2 d_0 e^k$` and rises `$e^{2k}$` back off the target, with
/// `$d_0 = 1 / (1 + 2 (e + \cdots + e^N))$`. Every arc has the same curvature
/// `$c = 1 / d_0^2$`. The defaults `$e = 1/2$`, `N = 3` are Penner's bounce exactly
/// (`$c = 7.5625 = 2.75^2$`, arcs ending at 4/11, 8/11, 10/11 and 1, rebounds
/// of 1/4, 1/16, 1/64).
///
/// | Variant | Form |
/// |---|---|
/// | out | `$c t^2$` on the first arc, then `$1 - c (t - S)(E - t)$` on the rebound spanning `[S, E]` |
/// | in | the mirror: `$c (t - S')(E' - t)$` on the mirrored rebounds, `$1 - c (1 - t)^2$` on the last arc |
/// | in-out | the in curve at `2m`, halved, folded about `$1/2$` |
/// | out-in | the out curve at `2m`, halved, folded about `$1/2$` |
///
/// The product form keeps each arc relatively accurate near its ends, where
/// the curve meets 0 or 1. Each evaluation is `N` compares and one quadratic.
/// Penner's in is `1 - out(1 - t)`. This evaluates the mirrored arcs directly.
#[derive(Clone, Copy, Debug, Unwrap)]
pub struct Bounce<V, const N: usize = 3> {
    c: V,
    /// Rebound spans for out, in increasing order.
    start: [V; N],
    end: [V; N],
    /// Mirrored rebound spans for in, in increasing order, then the start of
    /// the mirrored first arc.
    in_start: [V; N],
    in_end: [V; N],
    in_last: V,
}

#[thermite::no_panic_all]
impl<V: FloatVector, const N: usize> Bounce<V, N> {
    /// Coefficient of restitution `e` in `(0, 1)`.
    #[inline(always)]
    pub fn new(e: V) -> Self {
        const { assert!(N >= 1, "Bounce needs at least one rebound") };
        let two: V = thermite::const_splat!(int <V::Element>: 2);
        // Positions are accumulated in units of `d0` and divided once.
        let mut widths = [V::ZERO; N];
        let mut ek = V::ONE;
        let mut total = V::ONE;
        let mut k = 0;
        while k < N {
            ek *= e;
            widths[k] = two * ek;
            total += widths[k];
            k += 1;
        }
        let inv_d0 = total;
        let (mut start, mut end) = ([V::ZERO; N], [V::ZERO; N]);
        let mut acc = V::ONE;
        let mut k = 0;
        while k < N {
            start[k] = acc / inv_d0;
            acc += widths[k];
            end[k] = acc / inv_d0;
            k += 1;
        }
        end[N - 1] = V::ONE;
        let (mut in_start, mut in_end) = ([V::ZERO; N], [V::ZERO; N]);
        let mut j = 0;
        while j < N {
            in_start[j] = V::ONE - end[N - 1 - j];
            in_end[j] = V::ONE - start[N - 1 - j];
            j += 1;
        }
        Self {
            c: inv_d0 * inv_d0,
            start,
            end,
            in_start,
            in_end,
            in_last: V::ONE - V::ONE / inv_d0,
        }
    }
}

#[thermite::no_panic_all]
impl<S: Copy, const N: usize> Bounce<S, N> {
    #[inline(always)]
    fn out<T: FloatVector + PrimalProjection>(&self, t: T) -> T
    where
        S: IntoVector<T::Primal>,
    {
        let (mut a, mut b, mut base) = (T::ZERO, T::ZERO, T::ZERO);
        let mut k = 0;
        while k < N {
            let start: T = promote_value::<T>(self.start[k]);
            let m = t.cmp_ge(start);
            a = m.select(start, a);
            b = m.select(promote_value::<T>(self.end[k]), b);
            base = m.select(T::ONE, base);
            k += 1;
        }
        (promote_value::<T>(self.c) * (t - a)).nmul_adde(b - t, base)
    }

    #[inline(always)]
    fn in_<T: FloatVector + PrimalProjection>(&self, t: T) -> T
    where
        S: IntoVector<T::Primal>,
    {
        let (mut a, mut b, mut base): (T, T, T) = (
            promote_value::<T>(self.in_start[0]),
            promote_value::<T>(self.in_end[0]),
            T::ZERO,
        );
        let mut j = 1;
        while j < N {
            let start: T = promote_value::<T>(self.in_start[j]);
            let m = t.cmp_ge(start);
            a = m.select(start, a);
            b = m.select(promote_value::<T>(self.in_end[j]), b);
            j += 1;
        }
        let m = t.cmp_ge(promote_value::<T>(self.in_last));
        a = m.select(T::ONE, a);
        b = m.select(T::ONE, b);
        base = m.select(T::ONE, base);
        (promote_value::<T>(self.c) * (t - a)).mul_adde(b - t, base)
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> Default for Bounce<V, 3> {
    /// Penner's bounce: `$e = 1/2$`, three rebounds.
    #[inline(always)]
    fn default() -> Self {
        Self::new(V::HALF)
    }
}

#[thermite::no_panic_all]
impl<E: FloatElement, S: Copy, const N: usize> Easing<E, S> for Bounce<S, N> {
    #[inline(always)]
    fn ease_in_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        S: IntoVector<T::Primal>,
    {
        self.in_(t)
    }

    #[inline(always)]
    fn ease_out_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        S: IntoVector<T::Primal>,
    {
        self.out(t)
    }

    #[inline(always)]
    fn ease_in_out_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        S: IntoVector<T::Primal>,
    {
        let (lo, m) = fold(t);
        unfold(lo, self.in_(m + m) * T::HALF)
    }

    #[inline(always)]
    fn ease_out_in_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        S: IntoVector<T::Primal>,
    {
        let (lo, m) = fold(t);
        unfold(lo, self.out(m + m) * T::HALF)
    }
}
