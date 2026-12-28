//! A curve restricted to a sub-range and reparameterized onto `[0, 1]`.

use thermite::prelude::*;

use super::{breakpoint_at, splat_index};
use thermite::math::{PrimalProjection, RealMath};
use thermite_jet::JetMathVector;

use thermite::into_vector::promote_value;
use crate::{AnalyticCurve, Curve, CurveAt, CurveNumber, CurveVector, Integral, Jet, Point};

/// Powers of `b - a` kept from construction. Higher ones are multiplied on.
const POWERS: usize = 16;

/// The inner curve on `[a, b]`, reparameterized onto `u` in `[0, 1]`:
/// `$\tilde r(u) = r(a + (b - a) u)$`, so coefficient `k` scales by
/// `$(b - a)^k$` (powers precomputed at construction).
///
/// # Breakpoints
///
/// The inner breakpoints strictly inside `(a, b)` are kept, mapped to
/// `$(b_j - a) / (b - a)$`, so arc length and sampling still split where the
/// inner curve's smoothness changes: `segments()` is one more than their
/// count, with `0` and `1` at the ends. They are found by binary search at
/// construction (the inner breakpoints must increase). Evaluating one costs an
/// inner breakpoint lookup and a division.
///
/// `[a, b]` may reach outside the inner domain, which then extrapolates
/// however the inner curve does.
#[derive(Clone, Copy, Debug)]
pub struct Trim<K, E> {
    inner: K,
    a: E,
    len: E,
    pow: [E; POWERS],
    /// First inner breakpoint index inside `(a, b)`.
    first: usize,
    /// Inner breakpoints inside `(a, b)`.
    interior: usize,
}

/// Smallest breakpoint index of `inner` (of `n` segments) whose breakpoint passes `t`: `> t`,
/// or `>= t` when not `strict`.
#[inline(always)]
fn first_past<V: CurveVector, K: CurveAt<V, D, V::Element>, const D: usize>(
    inner: &K,
    n: usize,
    t: V::Element,
    strict: bool,
) -> usize {
    let (mut lo, mut hi) = (0, n + 1);
    while lo < hi {
        let mid = (lo + hi) / 2;
        let bp = breakpoint_at::<V, K, D>(inner, mid);
        if bp > t || (!strict && bp == t) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo
}

#[thermite::no_panic_all]
impl<K, E: FloatElement> Trim<K, E> {
    /// The inner breakpoints are read in `V`.
    ///
    /// # Panics
    ///
    /// Unless `a < b`.
    #[inline(always)]
    #[may_panic]
    pub fn new<V: CurveVector<Element = E>, const D: usize>(inner: K, a: E, b: E) -> Self
    where
        K: CurveAt<V, D, E>,
    {
        assert!(a < b, "Trim needs a < b");
        let len = b - a;
        let mut pow = [E::from_int(1); POWERS];
        let mut k = 1;
        while k < POWERS {
            pow[k] = pow[k - 1] * len;
            k += 1;
        }
        let n = inner.segments();
        let first = first_past::<V, K, D>(&inner, n, a, true);
        let end = first_past::<V, K, D>(&inner, n, b, false);
        Self {
            inner,
            a,
            len,
            pow,
            first,
            interior: end.saturating_sub(first),
        }
    }

    #[inline(always)]
    pub fn inner(&self) -> &K {
        &self.inner
    }

    #[inline(always)]
    fn param<V: FloatVector>(&self, u: V) -> V
    where
        E: IntoVector<V>,
    {
        u.mul_adde(self.len.into_vector(), self.a.into_vector())
    }
}

#[thermite::no_panic_all]
impl<E, S, K, const D: usize> Curve<D, S> for Trim<K, E> {
    #[inline(always)]
    fn segments(&self) -> usize {
        self.interior + 1
    }
}

impl<E: FloatElement + IntoVector<V>, V: RealMath, S, K: CurveAt<V, D, S>, const D: usize> CurveAt<V, D, S>
    for Trim<K, E>
{
    /// The inner curve's length between the trim ends.
    #[inline(always)]
    fn length(&self) -> Integral<V, V::Mask>
    where
        V: CurveVector,
        S: IntoVector<V>,
        Self: Sized,
    {
        self.inner.length_between(self.a, self.a + self.len)
    }

    #[inline(always)]
    fn breakpoint(&self, i: V) -> V {
        let last = splat_index::<V, E>(self.interior + 1);
        let mut u = V::ZERO;
        if self.interior > 0 {
            // Interior break i (1..=interior) is inner breakpoint first + i - 1.
            let top = splat_index::<V, E>(self.interior);
            let shift = splat_index::<V, E>(self.first) - V::ONE;
            let j = i.max(V::ONE).min(top) + shift;
            u = (self.inner.breakpoint(j) - self.a.into_vector()) / self.len.into_vector();
        }
        u = i.cmp_ge(last).select(V::ONE, u);
        i.cmp_le(V::ZERO).select(V::ZERO, u)
    }

    #[inline(always)]
    fn jet<const C: usize>(&self, u: V) -> Jet<V, D, C>
    where
        V: PrimalProjection<Primal = V> + JetMathVector,
        S: IntoVector<V>,
    {
        let mut j = self.inner.jet::<C>(self.param(u));
        let mut p = self.pow[POWERS - 1];
        let mut k = 1;
        while k < C {
            let s = if k < POWERS {
                self.pow[k]
            } else {
                p = p * self.len;
                p
            };
            let s = s.into_vector();
            for_each_coord!(D, d => {
                j.coords[d].c[k] *= s;
            });
            k += 1;
        }
        j
    }

    #[inline(always)]
    fn eval(&self, u: V) -> Point<V, D> {
        self.inner.eval(self.param(u))
    }
}

impl<E: FloatElement, S, K: AnalyticCurve<E, D, S>, const D: usize> AnalyticCurve<E, D, S> for Trim<K, E> {
    #[inline(always)]
    fn position<T: CurveNumber<E>>(&self, u: T) -> [T; D]
    where
        S: IntoVector<T::Primal>,
    {
        self.inner.position(u.mul_adde(promote_value::<T>(self.len), promote_value::<T>(self.a)))
    }
}
