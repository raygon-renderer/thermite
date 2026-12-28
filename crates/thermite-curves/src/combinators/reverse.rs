//! A curve traversed backwards over the same domain.

use thermite::prelude::*;

use super::breakpoint_pair;
use thermite::math::{PrimalProjection, RealMath};
use thermite_jet::JetMathVector;

use thermite::into_vector::promote_value;
use crate::{AnalyticCurve, Curve, CurveAt, CurveNumber, CurveVector, Integral, Jet, Point};

/// The inner curve run backwards over its own domain `[lo, hi]`:
/// `$\tilde r(x) = r(lo + hi - x)$`.
///
/// Coefficient `k` picks up `$(-1)^k$`, and breakpoint `i` is
/// `lo + hi - b_{n - i}`. `lo + hi` is rounded once at construction, so the
/// mirrored parameter (and a mirrored breakpoint) can be off by an ulp of the
/// domain. Reversing twice reproduces the inner curve up to that rounding.
#[derive(Clone, Copy, Debug)]
pub struct Reverse<K, S> {
    inner: K,
    sum: S,
    segments: usize,
}

impl<K, E: FloatElement> Reverse<K, E> {
    /// Reads the inner domain through its breakpoints, evaluated in `V`. A
    /// scalar-parameter inner curve.
    #[inline(always)]
    pub fn new<V: CurveVector<Element = E>, const D: usize>(inner: K) -> Self
    where
        K: CurveAt<V, D, E>,
    {
        let n = inner.segments();
        let (lo, hi) = breakpoint_pair::<V, K, D>(&inner, 0, n);
        let sum = lo + hi;
        Self {
            inner,
            sum,
            segments: n,
        }
    }
}

impl<K, V: CurveVector> Reverse<K, V> {
    /// As [`new`](Reverse::new), for an inner curve with per-lane parameters
    /// in `V`, its domain held per lane.
    #[inline(always)]
    pub fn new_v<const D: usize>(inner: K) -> Self
    where
        K: CurveAt<V, D, V>,
    {
        let n = inner.segments();
        let sum = inner.breakpoint(V::ZERO) + inner.breakpoint(V::splat(V::Element::from_int(n as thermite::LargeInt)));
        Self {
            inner,
            sum,
            segments: n,
        }
    }
}

#[thermite::no_panic_all]
impl<K, S> Reverse<K, S> {
    #[inline(always)]
    pub fn inner(&self) -> &K {
        &self.inner
    }
}

#[thermite::no_panic_all]
impl<S, K, const D: usize> Curve<D, S> for Reverse<K, S> {
    #[inline(always)]
    fn segments(&self) -> usize {
        self.segments
    }
}

impl<V: RealMath, S: Copy + IntoVector<V>, K: CurveAt<V, D, S>, const D: usize> CurveAt<V, D, S> for Reverse<K, S> {
    #[inline(always)]
    fn breakpoint(&self, i: V) -> V {
        let n = V::splat(V::Element::from_int(self.segments as thermite::LargeInt));
        self.sum.into_vector() - self.inner.breakpoint(n - i)
    }

    /// The inner curve's: reversal keeps the length.
    #[inline(always)]
    fn length(&self) -> Integral<V, V::Mask>
    where
        V: CurveVector,
        S: IntoVector<V>,
        Self: Sized,
    {
        self.inner.length()
    }

    #[inline(always)]
    fn jet<const C: usize>(&self, x: V) -> Jet<V, D, C>
    where
        V: PrimalProjection<Primal = V> + JetMathVector,
        S: IntoVector<V>,
    {
        let sum: V = IntoVector::<V>::into_vector(self.sum);
        let mut j = self.inner.jet::<C>(sum - x);
        let mut k = 1;
        while k < C {
            for_each_coord!(D, d => {
                j.coords[d].c[k] = -j.coords[d].c[k];
            });
            k += 2;
        }
        j
    }

    #[inline(always)]
    fn eval(&self, x: V) -> Point<V, D> {
        self.inner.eval(self.sum.into_vector() - x)
    }
}

impl<E: FloatElement, S: Copy, K: AnalyticCurve<E, D, S>, const D: usize> AnalyticCurve<E, D, S> for Reverse<K, S> {
    #[inline(always)]
    fn position<T: CurveNumber<E>>(&self, x: T) -> [T; D]
    where
        S: IntoVector<T::Primal>,
    {
        self.inner.position(promote_value::<T>(self.sum) - x)
    }
}
