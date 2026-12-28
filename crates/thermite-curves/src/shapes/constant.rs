//! A curve that stays at one point.

use thermite::math::{PrimalProjection, RealMath};
use thermite::prelude::*;
use thermite_jet::JetMathVector;

use crate::arc::exact_integral;
use crate::combinators::one_segment;
use thermite::into_vector::promote_value;
use crate::{AnalyticCurve, Curve, CurveAt, CurveNumber, CurveVector, Integral, Jet, Point};

/// The fixed point `p` over the domain `[lo, hi]` (one segment): every
/// derivative is zero.
///
/// Mostly a building block: a constant [`Blend`](crate::combinators::Blend)
/// weight, a fixed term of a [`Sum`](crate::combinators::Sum).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Constant<S, const D: usize> {
    pub point: [S; D],
    pub lo: S,
    pub hi: S,
}

#[thermite::no_panic_all]
impl<E: FloatElement, const D: usize> Constant<E, D> {
    /// `point` over `[0, 1]`.
    #[inline(always)]
    pub fn new(point: [E; D]) -> Self {
        Self::on(point, E::from_int(0), E::from_int(1))
    }
}

impl<S, const D: usize> Constant<S, D> {
    /// `point` over `[lo, hi]`.
    #[inline(always)]
    pub const fn on(point: [S; D], lo: S, hi: S) -> Self {
        Self { point, lo, hi }
    }
}

#[thermite::no_panic_all]
impl<S: Copy, const D: usize> Curve<D, S> for Constant<S, D> {
    #[inline(always)]
    fn segments(&self) -> usize {
        1
    }
}

#[thermite::no_panic_all]
impl<V: RealMath, S: IntoVector<V>, const D: usize> CurveAt<V, D, S> for Constant<S, D> {
    #[inline(always)]
    fn breakpoint(&self, i: V) -> V {
        one_segment(i, self.lo, self.hi)
    }

    #[inline(always)]
    fn jet<const C: usize>(&self, _x: V) -> Jet<V, D, C>
    where
        V: PrimalProjection<Primal = V> + JetMathVector,
        S: IntoVector<V>,
    {
        let mut j = Jet::zero();
        for_each_coord!(D, d => {
            j.coords[d].c[0] = self.point[d].into_vector();
        });
        j
    }

    #[inline(always)]
    fn eval(&self, _x: V) -> Point<V, D> {
        let mut p = Point::ZERO;
        for_each_coord!(D, d => {
            p[d] = self.point[d].into_vector();
        });
        p
    }

    /// Zero: the curve does not move.
    #[inline(always)]
    fn length(&self) -> Integral<V, V::Mask>
    where
        V: CurveVector,
        S: IntoVector<V>,
        Self: Sized,
    {
        exact_integral(V::ZERO)
    }
}

#[thermite::no_panic_all]
impl<E: FloatElement, S: Copy, const D: usize> AnalyticCurve<E, D, S> for Constant<S, D> {
    #[inline(always)]
    fn position<T: CurveNumber<E>>(&self, _x: T) -> [T; D]
    where
        S: IntoVector<T::Primal>,
    {
        let mut p = [T::ZERO; D];
        for_each_coord!(D, d => {
            p[d] = promote_value::<T>(self.point[d]);
        });
        p
    }
}
