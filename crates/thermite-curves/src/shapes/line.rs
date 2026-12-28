//! Straight line segments.

use thermite::math::{PrimalProjection, RealMath};
use thermite::prelude::*;
use thermite_geometry::soa::prim::Vector;
use thermite_geometry::soa::prim::vector::VectorOps as _;
use thermite_jet::JetMathVector;

use crate::arc::exact_integral;
use thermite::into_vector::promote_value;
use crate::{AnalyticCurve, Curve, CurveAt, CurveNumber, CurveVector, Integral, Jet, Point};

/// The segment from `a` to `b`, `$r(x) = a + (b - a)\,x$` for `x` in `[0, 1]`.
///
/// Position is evaluated as a lerp exact at both ends. The velocity is the
/// constant `b - a`, and every higher derivative is zero.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Line<S, const D: usize> {
    a: [S; D],
    b: [S; D],
    delta: [S; D],
}

#[thermite::no_panic_all]
impl<E: FloatElement, const D: usize> Line<E, D> {
    /// The segment from `a` (at `x = 0`) to `b` (at `x = 1`).
    pub fn new(a: [E; D], b: [E; D]) -> Self {
        let mut delta = a;
        for (o, (&bd, &ad)) in delta.iter_mut().zip(b.iter().zip(a.iter())) {
            *o = bd - ad;
        }
        Self { a, b, delta }
    }

    /// The start point `a`.
    pub fn start(&self) -> [E; D] {
        self.a
    }

    /// The end point `b`.
    pub fn end(&self) -> [E; D] {
        self.b
    }

    /// `b - a`, the velocity `$\mathrm{d}r/\mathrm{d}x$`.
    pub fn direction(&self) -> [E; D] {
        self.delta
    }
}

#[thermite::no_panic_all]
impl<S: Copy, const D: usize> Curve<D, S> for Line<S, D> {
    #[inline(always)]
    fn segments(&self) -> usize {
        1
    }
}

#[thermite::no_panic_all]
impl<V: RealMath, S: IntoVector<V>, const D: usize> CurveAt<V, D, S> for Line<S, D> {
    #[inline(always)]
    fn breakpoint(&self, i: V) -> V {
        i
    }

    #[inline(always)]
    fn jet<const C: usize>(&self, x: V) -> Jet<V, D, C>
    where
        V: PrimalProjection<Primal = V> + JetMathVector,
        S: IntoVector<V>,
    {
        let mut j = Jet::zero();
        for_each_coord!(D, d => {
            j.coords[d].c[0] = x.mix(self.a[d].into_vector(), self.b[d].into_vector());
            if const { C > 1 } {
                j.coords[d].c[1] = self.delta[d].into_vector();
            }
        });
        j
    }

    #[inline(always)]
    fn eval(&self, x: V) -> Point<V, D> {
        let mut p = Point::ZERO;
        for_each_coord!(D, d => {
            p[d] = x.mix(self.a[d].into_vector(), self.b[d].into_vector());
        });
        p
    }

    /// `|b - a|` times the domain length 1.
    #[inline(always)]
    fn length(&self) -> Integral<V, V::Mask>
    where
        V: CurveVector,
        S: IntoVector<V>,
        Self: Sized,
    {
        let mut v = Vector::<V, D>::ZERO;
        for_each_coord!(D, d => {
            v[d] = self.delta[d].into_vector();
        });
        exact_integral(v.dot(&v).sqrt())
    }
}

#[thermite::no_panic_all]
impl<E: FloatElement, S: Copy, const D: usize> AnalyticCurve<E, D, S> for Line<S, D> {
    #[inline(always)]
    fn position<T: CurveNumber<E>>(&self, x: T) -> [T; D]
    where
        S: IntoVector<T::Primal>,
    {
        let mut p = [T::ZERO; D];
        for_each_coord!(D, d => {
            p[d] = x.mix(promote_value::<T>(self.a[d]), promote_value::<T>(self.b[d]));
        });
        p
    }
}
