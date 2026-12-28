//! A scalar-parameter curve presented as vector storage.

use core::marker::PhantomData;

use thermite::math::PrimalProjection;
use thermite::prelude::*;
use thermite_jet::JetMathVector;

use crate::{AnalyticCurve, Curve, CurveAt, CurveNumber, CurveVector, Jet, Point};

/// A curve with scalar parameters (`K: Curve<E, D>`) presented as a curve
/// with parameter storage `T` (a vector of `E`), so it can join per-lane
/// parts in a combinator, which needs one storage of all its parts:
/// `Sum::new(Vectorize::<_, f64x4>::new(circle), per_lane_curve)`.
///
/// Every lane still holds the same curve. Only the storage type changes, so
/// algorithms treat it as per-lane (a length is integrated per lane).
pub struct Vectorize<K, T> {
    pub inner: K,
    _t: PhantomData<T>,
}

impl<K, T> Vectorize<K, T> {
    #[inline(always)]
    pub const fn new(inner: K) -> Self {
        Self { inner, _t: PhantomData }
    }
}

#[thermite::no_panic_all]
impl<K: Clone, T> Clone for Vectorize<K, T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        Self::new(self.inner.clone())
    }
}

impl<K: Copy, T> Copy for Vectorize<K, T> {}

impl<K: core::fmt::Debug, T> core::fmt::Debug for Vectorize<K, T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Vectorize").field("inner", &self.inner).finish()
    }
}

impl<K, T, const D: usize> Curve<D, T> for Vectorize<K, T>
where
    K: Curve<D, <T as GenericVector>::Element>,
    T: GenericVector,
{
    #[inline(always)]
    fn segments(&self) -> usize {
        self.inner.segments()
    }
}

/// The inner curve keeps its scalar storage, which converts into `V`.
impl<V: CurveVector, K: CurveAt<V, D, V::Element>, T, const D: usize> CurveAt<V, D, T> for Vectorize<K, T>
where
    T: GenericVector<Element = V::Element>,
{
    #[inline(always)]
    fn breakpoint(&self, i: V) -> V {
        self.inner.breakpoint(i)
    }

    #[inline(always)]
    fn jet<const C: usize>(&self, x: V) -> Jet<V, D, C>
    where
        V: PrimalProjection<Primal = V> + JetMathVector,
        T: IntoVector<V>,
    {
        self.inner.jet::<C>(x)
    }

    #[inline(always)]
    fn eval(&self, x: V) -> Point<V, D> {
        self.inner.eval(x)
    }
}

impl<E: FloatElement, K: AnalyticCurve<E, D>, T, const D: usize> AnalyticCurve<E, D, T> for Vectorize<K, T> {
    #[inline(always)]
    fn position<N: CurveNumber<E>>(&self, x: N) -> [N; D]
    where
        T: IntoVector<N::Primal>,
    {
        self.inner.position(x)
    }
}
