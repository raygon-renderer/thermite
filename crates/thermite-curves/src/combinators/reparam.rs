//! A curve driven through a 1-D parameter map, such as an easing.

use core::marker::PhantomData;

use thermite::math::policy::{DefaultPolicy, Policy};
use thermite::math::{FloatConsts, PrimalProjection, RealMath, RealMathWithPolicy};
use thermite::prelude::*;

use crate::analytic::variable;
use crate::easing::Easing;
use thermite_jet::JetMathVector;

use crate::{AnalyticCurve, Curve, CurveAt, CurveNumber, CurveVector, Jet, Point, TaylorJet};

/// Breakpoint `i` of a single segment `[lo, hi]`, exact at both ends.
#[inline(always)]
#[thermite::no_panic]
pub(crate) fn one_segment<V: thermite::math::RealMath, S: IntoVector<V>>(i: V, lo: S, hi: S) -> V {
    i.cmp_le(V::ZERO).select(lo.into_vector(), hi.into_vector())
}

/// Which variant of an easing an [`Eased`] map evaluates.
pub trait EaseVariant {
    /// Segments of `[0, 1]` the variant is smooth on: 2 for the folded
    /// in-out and out-in curves, which are piecewise about `$1/2$`.
    const SEGMENTS: usize;

    fn eval<E: FloatElement, S, K: Easing<E, S>, P: Policy, T>(kind: K, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        S: IntoVector<T::Primal>;
}

macro_rules! variants {
    ($($(#[$meta:meta])* $name:ident => $method:ident, $segs:literal;)*) => {$(
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, Default)]
        pub struct $name;

        impl EaseVariant for $name {
            const SEGMENTS: usize = $segs;

            #[inline(always)]
            fn eval<E: FloatElement, S, K: Easing<E, S>, P: Policy, T>(kind: K, t: T) -> T
            where
                T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
                S: IntoVector<T::Primal>,
            {
                kind.$method::<P, T>(t)
            }
        }
    )*};
}

variants! {
    /// [`Easing::ease_in`].
    In => ease_in_p, 1;
    /// [`Easing::ease_out`].
    Out => ease_out_p, 1;
    /// [`Easing::ease_in_out`].
    InOut => ease_in_out_p, 2;
    /// [`Easing::ease_out_in`].
    OutIn => ease_out_in_p, 2;
}

/// An easing as a 1-D curve on `[0, 1]`: `x = ease(u)`, variant `M`,
/// evaluated with policy `P`.
///
/// Its jets come from evaluating the easing itself on `TaylorJet<V, C>`, so
/// every order is exact Taylor-mode differentiation of the very formula used
/// for positions. Its parameter storage is the easing's (scalar
/// parameters for `Overshoot<f64>`, per lane for `Overshoot<f64x4>`). Pair it with an inner
/// curve on `[0, 1]`, e.g. a [`Trim`](super::Trim).
///
/// Limits: the jet is that of the branch each lane takes. Families that
/// `select` between pieces (in-out/out-in folds, [`Bounce`](crate::easing::Bounce),
/// [`Steps`](crate::easing::Steps), [`Clamped`](crate::easing::Clamped)) have
/// derivative jumps at the piece boundaries. Only the in-out/out-in boundary
/// at `$1/2$` is reported as a breakpoint. `Steps` has zero derivatives
/// everywhere.
#[derive(Clone, Copy, Debug)]
pub struct Eased<K, M = In, P = DefaultPolicy> {
    pub kind: K,
    _m: PhantomData<(M, P)>,
}

impl<K, M, P> Eased<K, M, P> {
    #[inline(always)]
    pub const fn new(kind: K) -> Self {
        Self { kind, _m: PhantomData }
    }
}

#[thermite::no_panic_all]
impl<S, K, M: EaseVariant, P> Curve<1, S> for Eased<K, M, P> {
    #[inline(always)]
    fn segments(&self) -> usize {
        M::SEGMENTS
    }
}

impl<E: FloatElement, V: CurveVector<Element = E>, S: IntoVector<V>, K, M, P> CurveAt<V, 1, S> for Eased<K, M, P>
where
    K: Easing<E, S>,
    M: EaseVariant,
    P: Policy,
{
    #[inline(always)]
    #[thermite::no_panic]
    fn breakpoint(&self, i: V) -> V {
        if const { M::SEGMENTS == 1 } {
            one_segment(i, E::from_int(0), E::from_int(1))
        } else {
            i * V::HALF
        }
    }

    #[inline(always)]
    fn jet<const C: usize>(&self, u: V) -> Jet<V, 1, C>
    where
        V: PrimalProjection<Primal = V> + JetMathVector,
        S: IntoVector<V>,
    {
        Jet {
            coords: [M::eval::<E, S, K, P, TaylorJet<V, C>>(self.kind, variable::<V, C>(u))],
        }
    }

    #[inline(always)]
    fn eval(&self, u: V) -> Point<V, 1> {
        Point([M::eval::<E, S, K, P, V>(self.kind, u)])
    }
}

/// The inner curve driven through the map `x = m(u)`:
/// `$\tilde r(u) = r(m(u))$`, over the map's domain and segments.
///
/// The map is any 1-D [`Curve`]: an [`Eased`] easing, a
/// [`Line<E, 1>`](crate::shapes::Line) (affine), an
/// [`Affine`](super::Affine) of either, or another `Reparam`.
///
/// With `$h(\epsilon) = m(u + \epsilon) - m(u)$` (the map's jet minus its
/// constant term), the jet is `$\sum_k a_k h^k$` truncated to `C` terms, `a_k`
/// the inner jet at `m(u)` (Faa di Bruno to any order). Powers of `h` are
/// built once and shared by every coordinate: `O(C^3 + D C^2)`.
///
/// Limits: the inner curve's breakpoints are not carried over (that needs
/// `$m^{-1}$`). For an affine map use [`Trim`](super::Trim), which keeps them.
#[derive(Clone, Copy, Debug)]
pub struct Reparam<K, M> {
    pub inner: K,
    pub map: M,
}

impl<K, M> Reparam<K, M> {
    #[inline(always)]
    pub const fn new(inner: K, map: M) -> Self {
        Self { inner, map }
    }
}

/// `$\sum_k a_k h^k$` truncated to `C` terms, `h = m - m.c[0]` (Faa di Bruno): the jet of
/// `r(m(u))` from `r`'s jet `a` at `m(u)` and `m`'s jet. Powers of `h` are built once,
/// in place, and shared by every coordinate.
#[inline(always)]
#[thermite::no_panic]
pub(crate) fn compose_jet<V: FloatVector, const D: usize, const C: usize>(
    a: Jet<V, D, C>,
    m: &TaylorJet<V, C>,
) -> Jet<V, D, C> {
    if const { C == 1 } {
        return a;
    }
    let mut out = Jet::<V, D, C>::zero();
    for_each_coord!(D, d => {
        out.coords[d].c[0] = a.coords[d].c[0];
    });
    // p = h^k, and entries below index k are zero and never read.
    let mut p = m.c;
    let mut k = 1;
    while k < C {
        for_each_coord!(D, d => {
            let ak = a.coords[d].c[k];
            for (o, &pn) in out.coords[d].c.iter_mut().zip(p.iter()).skip(k) {
                *o = if k == 1 { ak * pn } else { ak.mul_adde(pn, *o) };
            }
        });
        // p <- p h, in place from the top: entry n needs p[k..n].
        let mut n = C - 1;
        while n > k {
            if let Some((lo, hi)) = p.split_at_mut_checked(n) {
                // (m.c[j], p[n - j]) for j = 1..=n - k.
                let mut terms = m.c.iter().skip(1).zip(lo.iter().skip(k).rev());
                if let (Some((m1, p1)), Some(dst)) = (terms.next(), hi.first_mut()) {
                    let mut acc = *m1 * *p1;
                    for (mj, pj) in terms {
                        acc = mj.mul_adde(*pj, acc);
                    }
                    *dst = acc;
                }
            }
            n -= 1;
        }
        k += 1;
    }
    out
}

impl<S, K, M: Curve<1, S>, const D: usize> Curve<D, S> for Reparam<K, M> {
    #[inline(always)]
    fn segments(&self) -> usize {
        self.map.segments()
    }
}

impl<V: RealMath, S, K, M, const D: usize> CurveAt<V, D, S> for Reparam<K, M>
where
    K: CurveAt<V, D, S>,
    M: CurveAt<V, 1, S>,
{
    #[inline(always)]
    fn breakpoint(&self, i: V) -> V {
        self.map.breakpoint(i)
    }

    #[inline(always)]
    fn jet<const C: usize>(&self, u: V) -> Jet<V, D, C>
    where
        V: PrimalProjection<Primal = V> + JetMathVector,
        S: IntoVector<V>,
    {
        let [m] = self.map.jet::<C>(u).coords;
        compose_jet(self.inner.jet::<C>(m.c[0]), &m)
    }

    #[inline(always)]
    fn eval(&self, u: V) -> Point<V, D> {
        let Point([x]) = self.map.eval(u);
        self.inner.eval(x)
    }
}

impl<E: FloatElement, S, K, M, const D: usize> AnalyticCurve<E, D, S> for Reparam<K, M>
where
    K: AnalyticCurve<E, D, S>,
    M: AnalyticCurve<E, 1, S>,
{
    #[inline(always)]
    fn position<T: CurveNumber<E>>(&self, u: T) -> [T; D]
    where
        S: IntoVector<T::Primal>,
    {
        let [x] = self.map.position(u);
        self.inner.position(x)
    }
}
