//! Vector-valued splines: curves in `D` dimensions, and their tangents,
//! normals and curvature.
//!
//! A curve is `D` coordinate splines sharing one knot set. Each point is
//! located, and its basis weights computed, once for all `D` coordinates, and only
//! the coefficient reads are per coordinate. Lanes are points along the curve,
//! and every result is one vector per coordinate (structure of arrays).

use core::marker::PhantomData;

use thermite::prelude::*;

use crate::fetch::{self, Fetch};

use crate::spline::{dot, segment_coeffs_at, segment_ref};

use thermite::math::PrimalProjection;

use crate::{Basis, Curve, Jet, Knots, Point, SplineVector, coeff_count};
use thermite_curves::{CurveAt, JetMathVector, Vector, for_each_coord};

/// A curve in `D` dimensions: one coefficient table per coordinate, every
/// table `(segments - 1) * STRIDE + WIDTH` long, sharing `knots`.
///
/// The parameter `x` is whatever the knots measure (time, arc length, a
/// normalized `[0, 1]`), and derivatives are with respect to it.
#[derive(Debug)]
pub struct SplineCurve<'a, E, K, B, const D: usize> {
    knots: K,
    coeffs: [&'a [E]; D],
    _basis: PhantomData<B>,
}

#[thermite::no_panic_all]
impl<E, K: Clone, B, const D: usize> Clone for SplineCurve<'_, E, K, B, D> {
    fn clone(&self) -> Self {
        Self {
            knots: self.knots.clone(),
            coeffs: self.coeffs,
            _basis: PhantomData,
        }
    }
}
#[thermite::no_panic_all]
impl<'a, E: FloatElement, K: Knots<E>, B: Basis, const D: usize> SplineCurve<'a, E, K, B, D> {
    /// # Panics
    ///
    /// If `D` is zero, or any table is not `(segments - 1) * STRIDE + WIDTH`
    /// long, or longer than `i32::MAX`.
    #[may_panic]
    pub fn new(knots: K, coeffs: [&'a [E]; D]) -> Self {
        assert!(D > 0, "at least one coordinate");
        let n = coeff_count::<B>(knots.segments());
        for c in &coeffs {
            assert_eq!(c.len(), n, "coefficient count must be (segments - 1) * STRIDE + WIDTH");
            assert!(c.len() <= i32::MAX as usize, "too many coefficients");
        }
        Self {
            knots,
            coeffs,
            _basis: PhantomData,
        }
    }

    pub fn knots(&self) -> &K {
        &self.knots
    }

    pub fn coeffs(&self) -> &[&'a [E]; D] {
        &self.coeffs
    }

    /// [`CurveAt::jet`] with a chosen coefficient-read strategy: position and derivatives
    /// through order `C - 1` (normalized Taylor coefficients), from one locate and one
    /// coefficient read per coordinate. Cubic bases give every order (zero past the third).
    #[inline(always)]
    pub fn jet_with<V: SplineVector<Element = E>, F: Fetch, const C: usize>(&self, x: V) -> Jet<V, D, C> {
        const { assert!(C >= 1, "a jet holds at least the position") };
        let (i, t, dt) = self.knots.locate_scaled(x);
        let seg = segment_ref::<V, B, F>(i);
        // Coefficient k in x is coefficient k in t times dt^k.
        let mut scale = [dt; C];
        let mut k = 2;
        while k < C {
            scale[k] = scale[k - 1] * dt;
            k += 1;
        }
        let mut j = Jet::zero();
        for_each_coord!(D, d => {
            let c = segment_coeffs_at::<V, K, B, F>(self.coeffs[d], &seg);
            let taylor = B::combine_taylor::<V, C>(t, &c);
            j.coords[d].c[0] = taylor[0];
            let mut k = 1;
            while k < C {
                j.coords[d].c[k] = taylor[k] * scale[k];
                k += 1;
            }
        });
        j
    }

    /// `$\frac{dr}{dx}$` at each lane of `x`, without the position or second derivative.
    #[inline(always)]
    pub fn velocity<V: SplineVector<Element = E>>(&self, x: V) -> Vector<V, D> {
        let (i, t, dt) = self.knots.locate_scaled(x);
        let w = B::d_weights(t);
        let seg = segment_ref::<V, B, fetch::Transposed>(i);
        let mut v = Vector::ZERO;
        for_each_coord!(D, d => {
            v[d] = dot::<V, B>(w.as_ref(), segment_coeffs_at::<V, K, B, fetch::Transposed>(self.coeffs[d], &seg).as_ref()) * dt;
        });
        v
    }
}

/// Coefficient tables are scalars, the same for every lane, so a spline curve
/// has scalar parameters and evaluates at any width.
#[thermite::no_panic_all]
impl<E, K, B, const D: usize> Curve<D, E> for SplineCurve<'_, E, K, B, D>
where
    E: FloatElement,
    K: Knots<E>,
    B: Basis,
{
    #[inline(always)]
    fn segments(&self) -> usize {
        self.knots.segments()
    }
}

#[thermite::no_panic_all]
impl<E, V, K, B, const D: usize> CurveAt<V, D, E> for SplineCurve<'_, E, K, B, D>
where
    E: FloatElement,
    V: SplineVector<Element = E>,
    K: Knots<E>,
    B: Basis,
{
    #[inline(always)]
    fn breakpoint(&self, i: V) -> V {
        self.knots.knot_at(i)
    }

    #[inline(always)]
    fn jet<const C: usize>(&self, x: V) -> Jet<V, D, C>
    where
        V: PrimalProjection<Primal = V> + JetMathVector,
        E: IntoVector<V>,
    {
        self.jet_with::<V, fetch::Transposed, C>(x)
    }

    #[inline(always)]
    fn eval(&self, x: V) -> Point<V, D> {
        let (i, t) = self.knots.locate(x);
        let w = B::weights(t);
        let seg = segment_ref::<V, B, fetch::Transposed>(i);
        let mut p = Point::ZERO;
        for_each_coord!(D, d => {
            p[d] = dot::<V, B>(w.as_ref(), segment_coeffs_at::<V, K, B, fetch::Transposed>(self.coeffs[d], &seg).as_ref());
        });
        p
    }
}
