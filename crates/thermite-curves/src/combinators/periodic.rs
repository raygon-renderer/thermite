//! Domain adapters: periodic repetition, back-and-forth, and moving the
//! domain while keeping breakpoints.

use thermite::prelude::*;

use super::{breakpoint_pair, splat_index};
use crate::arc::repeat_integral;
use thermite::math::{PrimalProjection, RealMath};
use thermite_jet::JetMathVector;

use thermite::into_vector::promote_value;
use crate::{AnalyticCurve, Curve, CurveAt, CurveNumber, CurveVector, Integral, Jet, Point};


/// Inner domain `(lo, hi)` read through the breakpoints, in `V`.
#[inline(always)]
fn domain<V: CurveVector, K: CurveAt<V, D, V::Element>, const D: usize>(inner: &K) -> (V::Element, V::Element) {
    breakpoint_pair::<V, K, D>(inner, 0, inner.segments())
}

/// Pass index `$\lfloor i / n \rfloor$` and local index `$i - p n$` of breakpoint `i`.
#[inline(always)]
#[thermite::no_panic]
fn split_index<V: FloatVector, E: FloatElement + IntoVector<V>>(i: V, n: usize) -> (V, V) {
    let nv = splat_index::<V, E>(n);
    let p = ((i + V::HALF) / nv).floor();
    (p, p.nmul_adde(nv, i))
}

/// The inner curve repeated with period `L = hi - lo`:
/// `$\tilde r(x) = r(x - L \lfloor (x - lo) / L \rfloor)$`.
///
/// Jets are the inner jets at the wrapped parameter (the wrap has slope 1).
/// The domain is `count` periods, `[lo, lo + count L]`, with every period's
/// copy of the inner breakpoints (`segments() = count * inner.segments()`).
/// Parameters past it keep repeating.
///
/// Within the first period the wrapped parameter is `x` itself, bit for bit.
/// The seam at each `lo + k L` belongs to the period it starts, so the curve
/// is continuous there only if the inner curve is closed (`r(hi) = r(lo)`),
/// and only as smooth as its ends match. Rounding in the wrap can land a
/// parameter an ulp outside `[lo, hi]`, which the inner curve extrapolates.
#[derive(Clone, Copy, Debug)]
pub struct Repeat<K, E> {
    inner: K,
    lo: E,
    period: E,
    inv_period: E,
    n: usize,
    count: usize,
}

#[thermite::no_panic_all]
impl<K, E: FloatElement> Repeat<K, E> {
    /// `count` periods (at least 1). The inner domain is read in `V`.
    #[inline(always)]
    #[may_panic]
    pub fn new<V: CurveVector<Element = E>, const D: usize>(inner: K, count: usize) -> Self
    where
        K: CurveAt<V, D, E>,
    {
        assert!(count >= 1, "Repeat needs at least one period");
        let (lo, hi) = domain::<V, K, D>(&inner);
        let period = hi - lo;
        Self {
            n: inner.segments(),
            inner,
            lo,
            period,
            inv_period: E::from_int(1) / period,
            count,
        }
    }

    #[inline(always)]
    pub fn inner(&self) -> &K {
        &self.inner
    }

    /// The period `L`.
    #[inline(always)]
    pub fn period(&self) -> E {
        self.period
    }

    /// `x` wrapped into the inner domain.
    #[inline(always)]
    pub fn wrap<V: RealMath>(&self, x: V) -> V
    where
        E: IntoVector<V>,
    {
        let k = ((x - self.lo.into_vector()) * self.inv_period.into_vector()).floor();
        k.nmul_adde(self.period.into_vector(), x)
    }
}

#[thermite::no_panic_all]
impl<E, S, K, const D: usize> Curve<D, S> for Repeat<K, E> {
    #[inline(always)]
    fn segments(&self) -> usize {
        self.count * self.n
    }
}

impl<E: FloatElement + IntoVector<V>, V: RealMath, S, K: CurveAt<V, D, S>, const D: usize> CurveAt<V, D, S>
    for Repeat<K, E>
{
    /// `count` times the inner length.
    #[inline(always)]
    fn length(&self) -> Integral<V, V::Mask>
    where
        V: CurveVector,
        S: IntoVector<V>,
        Self: Sized,
    {
        repeat_integral(self.inner.length(), self.count)
    }

    #[inline(always)]
    fn breakpoint(&self, i: V) -> V {
        let (p, j) = split_index::<V, E>(i, self.n);
        p.mul_adde(self.period.into_vector(), self.inner.breakpoint(j))
    }

    #[inline(always)]
    fn jet<const C: usize>(&self, x: V) -> Jet<V, D, C>
    where
        V: PrimalProjection<Primal = V> + JetMathVector,
        S: IntoVector<V>,
    {
        self.inner.jet::<C>(self.wrap(x))
    }

    #[inline(always)]
    fn eval(&self, x: V) -> Point<V, D> {
        self.inner.eval(self.wrap(x))
    }
}

/// The inner curve played forward then backward, period `2L` (`L = hi - lo`):
/// a parameter whose offset from `lo`, taken modulo `2L`, passes `L` reflects
/// to `$2\,hi - (\cdot)$`.
///
/// On the return pass the parameter runs backwards, so coefficient `k` of the
/// jet picks up `$(-1)^k$` (velocity and every odd derivative flip sign). The
/// domain is `passes` traversals, `[lo, lo + passes L]`, with each pass's copy
/// of the inner breakpoints (mirrored on return passes).
///
/// The curve is continuous at every turn, but its odd derivatives flip there
/// unless they vanish at the inner curve's ends: a turn is a cusp in
/// velocity. The turn parameter itself (`lo + L`, `lo + 3L`, ...) takes the
/// forward pass.
#[derive(Clone, Copy, Debug)]
pub struct PingPong<K, E> {
    inner: K,
    lo: E,
    hi: E,
    len: E,
    inv_period: E,
    n: usize,
    passes: usize,
}

#[thermite::no_panic_all]
impl<K, E: FloatElement> PingPong<K, E> {
    /// `passes` traversals (at least 1, and 2 is there and back). The inner domain
    /// is read in `V`.
    #[inline(always)]
    #[may_panic]
    pub fn new<V: CurveVector<Element = E>, const D: usize>(inner: K, passes: usize) -> Self
    where
        K: CurveAt<V, D, E>,
    {
        assert!(passes >= 1, "PingPong needs at least one pass");
        let (lo, hi) = domain::<V, K, D>(&inner);
        let len = hi - lo;
        Self {
            n: inner.segments(),
            inner,
            lo,
            hi,
            len,
            inv_period: E::from_int(1) / (len + len),
            passes,
        }
    }

    #[inline(always)]
    pub fn inner(&self) -> &K {
        &self.inner
    }

    /// `x` mapped into the inner domain, and the lanes on a return pass.
    #[inline(always)]
    pub fn wrap<V: RealMath>(&self, x: V) -> (V, V::Mask)
    where
        E: IntoVector<V>,
    {
        let len = self.len.into_vector();
        let k = ((x - self.lo.into_vector()) * self.inv_period.into_vector()).floor();
        let r = k.nmul_adde(len + len, x);
        let hi = self.hi.into_vector();
        let back = r.cmp_gt(hi);
        (back.select((hi + hi) - r, r), back)
    }
}

#[thermite::no_panic_all]
impl<E, S, K, const D: usize> Curve<D, S> for PingPong<K, E> {
    #[inline(always)]
    fn segments(&self) -> usize {
        self.passes * self.n
    }
}

impl<E: FloatElement + IntoVector<V>, V: RealMath, S, K: CurveAt<V, D, S>, const D: usize> CurveAt<V, D, S>
    for PingPong<K, E>
{
    /// `passes` times the inner length.
    #[inline(always)]
    fn length(&self) -> Integral<V, V::Mask>
    where
        V: CurveVector,
        S: IntoVector<V>,
        Self: Sized,
    {
        repeat_integral(self.inner.length(), self.passes)
    }

    #[inline(always)]
    fn breakpoint(&self, i: V) -> V {
        let (p, j) = split_index::<V, E>(i, self.n);
        let len = self.len.into_vector();
        let odd = (p * V::HALF).floor().nmul_adde(V::TWO, p).cmp_gt(V::HALF);
        // Forward pass p: p L + b_j. Return pass: (p + 1) L + 2 lo - b_{n - j}.
        let fwd = p.mul_adde(len, self.inner.breakpoint(j));
        if odd.none() {
            return fwd;
        }
        let lo = self.lo.into_vector();
        let mirrored = self.inner.breakpoint(splat_index::<V, E>(self.n) - j);
        let back = (p + V::ONE).mul_adde(len, lo + lo) - mirrored;
        odd.select(back, fwd)
    }

    #[inline(always)]
    fn jet<const C: usize>(&self, x: V) -> Jet<V, D, C>
    where
        V: PrimalProjection<Primal = V> + JetMathVector,
        S: IntoVector<V>,
    {
        let (x, back) = self.wrap(x);
        let mut j = self.inner.jet::<C>(x);
        if back.any() {
            let mut k = 1;
            while k < C {
                for_each_coord!(D, d => {
                    let c = j.coords[d].c[k];
                    j.coords[d].c[k] = back.select(-c, c);
                });
                k += 2;
            }
        }
        j
    }

    #[inline(always)]
    fn eval(&self, x: V) -> Point<V, D> {
        self.inner.eval(self.wrap(x).0)
    }
}

/// The whole inner curve moved onto a new domain `[u0, u1]`:
/// `$\tilde r(u) = r(lo + s\,(u - u_0))$`, `$s = (hi - lo) / (u_1 - u_0)$`,
/// keeping every inner breakpoint (mapped to `$u_0 + (b_i - lo) / s$`).
///
/// Coefficient `k` scales by `$s^k$` (powers multiplied up per call in
/// scalars). Use it to give two curves a common domain for [`Sum`](super::Sum),
/// [`Blend`](super::Blend) and the like. It differs from
/// [`Reparam`](super::Reparam) with a [`Line<E, 1>`](crate::shapes::Line) map,
/// which drops the inner breakpoints, and from [`Trim`](super::Trim), which
/// takes a sub-range onto `[0, 1]`. The end breakpoints are exactly `u0` and
/// `u1`, and `s` is rounded once.
#[derive(Clone, Copy, Debug)]
pub struct Rescale<K, E> {
    inner: K,
    lo: E,
    u0: E,
    u1: E,
    scale: E,
    n: usize,
}

#[thermite::no_panic_all]
impl<K, E: FloatElement> Rescale<K, E> {
    /// The inner domain is read in `V`.
    ///
    /// # Panics
    ///
    /// Unless `u0 < u1`.
    #[inline(always)]
    #[may_panic]
    pub fn new<V: CurveVector<Element = E>, const D: usize>(inner: K, u0: E, u1: E) -> Self
    where
        K: CurveAt<V, D, E>,
    {
        assert!(u0 < u1, "Rescale needs u0 < u1");
        let (lo, hi) = domain::<V, K, D>(&inner);
        Self {
            n: inner.segments(),
            inner,
            lo,
            u0,
            u1,
            scale: (hi - lo) / (u1 - u0),
        }
    }

    #[inline(always)]
    pub fn inner(&self) -> &K {
        &self.inner
    }

    /// `dx/du`, the inner parameter's rate.
    #[inline(always)]
    pub fn scale(&self) -> E {
        self.scale
    }

    #[inline(always)]
    fn param<V: FloatVector>(&self, u: V) -> V
    where
        E: IntoVector<V>,
    {
        (u - self.u0.into_vector()).mul_adde(self.scale.into_vector(), self.lo.into_vector())
    }
}

#[thermite::no_panic_all]
impl<E, S, K, const D: usize> Curve<D, S> for Rescale<K, E> {
    #[inline(always)]
    fn segments(&self) -> usize {
        self.n
    }
}

impl<E: FloatElement + IntoVector<V>, V: RealMath, S, K: CurveAt<V, D, S>, const D: usize> CurveAt<V, D, S>
    for Rescale<K, E>
{
    /// The inner length: an increasing linear reparameterization keeps it.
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
    fn breakpoint(&self, i: V) -> V {
        let u = (self.inner.breakpoint(i) - self.lo.into_vector()) / self.scale.into_vector() + self.u0.into_vector();
        let u = i.cmp_ge(splat_index::<V, E>(self.n)).select(self.u1.into_vector(), u);
        i.cmp_le(V::ZERO).select(self.u0.into_vector(), u)
    }

    #[inline(always)]
    fn jet<const C: usize>(&self, u: V) -> Jet<V, D, C>
    where
        V: PrimalProjection<Primal = V> + JetMathVector,
        S: IntoVector<V>,
    {
        let mut j = self.inner.jet::<C>(self.param(u));
        let mut p = E::from_int(1);
        let mut k = 1;
        while k < C {
            p = p * self.scale;
            let s = p.into_vector();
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

impl<E: FloatElement, S, K: AnalyticCurve<E, D, S>, const D: usize> AnalyticCurve<E, D, S> for Repeat<K, E> {
    /// The wrap subtracts a whole number of periods, a constant: derivatives
    /// pass through unchanged.
    #[inline(always)]
    fn position<T: CurveNumber<E>>(&self, x: T) -> [T; D]
    where
        S: IntoVector<T::Primal>,
    {
        let k = ((x - promote_value::<T>(self.lo)) * promote_value::<T>(self.inv_period)).floor();
        self.inner.position(k.nmul_adde(promote_value::<T>(self.period), x))
    }
}

impl<E: FloatElement, S, K: AnalyticCurve<E, D, S>, const D: usize> AnalyticCurve<E, D, S> for PingPong<K, E> {
    #[inline(always)]
    fn position<T: CurveNumber<E>>(&self, x: T) -> [T; D]
    where
        S: IntoVector<T::Primal>,
    {
        let len = promote_value::<T>(self.len);
        let k = ((x - promote_value::<T>(self.lo)) * promote_value::<T>(self.inv_period)).floor();
        let r = k.nmul_adde(len + len, x);
        let hi = promote_value::<T>(self.hi);
        self.inner.position(r.cmp_gt(hi).select((hi + hi) - r, r))
    }
}

impl<E: FloatElement, S, K: AnalyticCurve<E, D, S>, const D: usize> AnalyticCurve<E, D, S> for Rescale<K, E> {
    #[inline(always)]
    fn position<T: CurveNumber<E>>(&self, u: T) -> [T; D]
    where
        S: IntoVector<T::Primal>,
    {
        self.inner
            .position((u - promote_value::<T>(self.u0)).mul_adde(promote_value::<T>(self.scale), promote_value::<T>(self.lo)))
    }
}
