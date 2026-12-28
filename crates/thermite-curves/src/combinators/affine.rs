//! A linear map plus translation applied to a curve.

use thermite::prelude::*;

use thermite::math::{PrimalProjection, RealMath};
use thermite_jet::JetMathVector;

use thermite::into_vector::promote_value;
use crate::{AnalyticCurve, Curve, CurveAt, CurveNumber, Jet, Point};

/// `$A r(x) + t$`: the inner `DI`-dimensional curve mapped into `DO` dimensions
/// by the `DO x DI` matrix `A` (row-major, `m[o][i]`) and translated by `t`.
/// A non-square `A` projects (3D to 2D) or embeds (2D into 3D).
///
/// The map is linear, so it applies to every Taylor coefficient,
/// `$c_k \mapsto A c_k$`, and the translation only to the position. Domain
/// and breakpoints are the inner curve's.
#[derive(Clone, Copy, Debug)]
pub struct Affine<K, S, const DI: usize, const DO: usize> {
    pub inner: K,
    pub matrix: [[S; DI]; DO],
    pub translation: [S; DO],
}

impl<K, S, const DI: usize, const DO: usize> Affine<K, S, DI, DO> {
    #[inline(always)]
    pub const fn new(inner: K, matrix: [[S; DI]; DO], translation: [S; DO]) -> Self {
        Self {
            inner,
            matrix,
            translation,
        }
    }
}

#[thermite::no_panic_all]
impl<K, E: FloatElement, const DI: usize, const DO: usize> Affine<K, E, DI, DO> {
    /// Linear map only, no translation.
    #[inline(always)]
    pub fn linear(inner: K, matrix: [[E; DI]; DO]) -> Self {
        Self::new(inner, matrix, [E::from_int(0); DO])
    }
}

#[thermite::no_panic_all]
impl<K, S: Copy, const DI: usize, const DO: usize> Affine<K, S, DI, DO> {
    /// `A p`, plus `t` when `translate` (points, while directions take none).
    #[inline(always)]
    fn apply<V: RealMath>(&self, p: &[V; DI], translate: bool) -> [V; DO]
    where
        S: IntoVector<V>,
    {
        const { assert!(DI >= 1, "Affine needs DI >= 1") };
        let mut out = [V::ZERO; DO];
        for_each_coord!(DO, o => {
            let row = &self.matrix[o];
            let mut acc = V::ZERO;
            for_each_coord!(DI, i => {
                let a: V = row[i].into_vector();
                acc = if i != 0 {
                    a.mul_adde(p[i], acc)
                } else if translate {
                    a.mul_adde(p[0], self.translation[o].into_vector())
                } else {
                    a * p[0]
                };
            });
            out[o] = acc;
        });
        out
    }
}

impl<S: Copy, K: Curve<DI, S>, const DI: usize, const DO: usize> Curve<DO, S> for Affine<K, S, DI, DO> {
    #[inline(always)]
    fn segments(&self) -> usize {
        self.inner.segments()
    }
}

impl<V: RealMath, S: Copy + IntoVector<V>, K: CurveAt<V, DI, S>, const DI: usize, const DO: usize> CurveAt<V, DO, S>
    for Affine<K, S, DI, DO>
{
    #[inline(always)]
    fn breakpoint(&self, i: V) -> V {
        self.inner.breakpoint(i)
    }

    #[inline(always)]
    fn jet<const C: usize>(&self, x: V) -> Jet<V, DO, C>
    where
        V: PrimalProjection<Primal = V> + JetMathVector,
        S: IntoVector<V>,
    {
        let j = self.inner.jet::<C>(x);
        let mut out = Jet::<V, DO, C>::zero();
        let mut k = 0;
        while k < C {
            let q = self.apply(&j.coefficient(k).0, k == 0);
            for_each_coord!(DO, o => {
                out.coords[o].c[k] = q[o];
            });
            k += 1;
        }
        out
    }

    #[inline(always)]
    fn eval(&self, x: V) -> Point<V, DO> {
        Point(self.apply(&self.inner.eval(x).0, true))
    }
}

impl<E: FloatElement, S: Copy, K: AnalyticCurve<E, DI, S>, const DI: usize, const DO: usize> AnalyticCurve<E, DO, S>
    for Affine<K, S, DI, DO>
{
    #[inline(always)]
    fn position<T: CurveNumber<E>>(&self, x: T) -> [T; DO]
    where
        S: IntoVector<T::Primal>,
    {
        let p = self.inner.position(x);
        let mut out = [T::ZERO; DO];
        for_each_coord!(DO, o => {
            let row = &self.matrix[o];
            let mut acc = promote_value::<T>(self.translation[o]);
            for_each_coord!(DI, i => {
                acc = promote_value::<T>(row[i]).mul_adde(p[i], acc);
            });
            out[o] = acc;
        });
        out
    }
}
