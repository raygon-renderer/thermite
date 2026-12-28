//! Elastic easing: a decaying sine wave.

use thermite::into_vector::promote_value;
use thermite::math::policy::Policy;
use thermite::math::scalar::Unwrap;
use thermite::math::{FloatConsts, PrimalProjection, RealMathWithPolicy};
use thermite::prelude::*;

use super::Easing;
use crate::CurveVector;

/// Penner's elastic easing with amplitude `a` and period `p`, under an
/// exponential envelope normalized so the endpoints are exact.
///
/// With `$E(x) = (2^{k x} - 1) / (2^k - 1)$` (`k = 10`), `$w = 2 / p$` and phase
/// `$\varphi = \arcsin(1/a) / \pi$` (`$1/2$` at `a = 1`):
///
/// | Variant | Form |
/// |---|---|
/// | in | `$-a E(t) \sin(\pi (w (t - 1) - \varphi))$` |
/// | out | `$1 + a E(1 - t) \sin(\pi (w t - \varphi))$` |
/// | in-out | `$c + b E(1 - \lvert u \rvert) \sin(\pi (w' u - \varphi))$`, `u = 2t - 1`, `$(b, c) = (-a/2, 0)$` below `$1/2$` and `$(a/2, 1)$` above |
/// | out-in | `$1/2 + b E(\lvert u \rvert) \sin(\pi (w (u + o) - \varphi))$`, `$(b, o) = (a/2, 1)$` below `$1/2$` and `$(-a/2, -1)$` above |
///
/// Each variant is one envelope and one sine: the halves differ only in
/// selected constants. Penner's envelope is `$2^{10 (t - 1)}$`, which is
/// `$2^{-10}$` rather than 0 at `t = 0` and needs a special case there. The
/// normalized envelope is the same as d3's. `a < 1` is raised to 1 (Penner's rule). The
/// in-out period `p'` defaults to Penner's `1.5 p`, and out-in uses `p`, as Qt does.
///
/// Robert Penner, _Easing Equations_ v1.5 (BSD).
#[derive(Clone, Copy, Debug, Unwrap)]
pub struct Elastic<V> {
    a: V,
    half_a: V,
    phase: V,
    w: V,
    w_io: V,
    k: V,
    d: V,
}

#[thermite::no_panic_all]
impl<V: RealMathWithPolicy + FloatConsts> Elastic<V> {
    /// Amplitude `a` and period `p`. In-out uses period `1.5 p`.
    #[inline(always)]
    pub fn new(a: V, p: V) -> Self {
        let factor: V = thermite::const_splat!(ratio <V::Element>: 3 / 2);
        Self::with_in_out(a, p, p * factor)
    }

    /// Amplitude `a`, period `p`, and period `p_in_out` for in-out.
    #[inline(always)]
    pub fn with_in_out(a: V, p: V, p_in_out: V) -> Self {
        let two: V = thermite::const_splat!(int <V::Element>: 2);
        let k: V = thermite::const_splat!(int <V::Element>: 10);
        let a = a.max(V::ONE);
        Self {
            a,
            half_a: a * V::HALF,
            phase: (V::ONE / a).asin() * V::FRAC_1_PI,
            w: two / p,
            w_io: two / p_in_out,
            k,
            d: k.exp2_m1(),
        }
    }
}

#[thermite::no_panic_all]
impl<S: Copy> Elastic<S> {
    #[inline(always)]
    fn envelope<P: Policy, T: RealMathWithPolicy + PrimalProjection>(&self, x: T) -> T
    where
        S: IntoVector<T::Primal>,
    {
        let (k, d): (T, T) = (
            promote_value::<T>(self.k),
            promote_value::<T>(self.d),
        );
        (k * x).exp2_m1_p::<P>() / d
    }
}

#[thermite::no_panic_all]
impl<V: RealMathWithPolicy + FloatConsts> Default for Elastic<V> {
    /// Penner's `a = 1`, `p = 0.3` (in-out `0.45`).
    #[inline(always)]
    fn default() -> Self {
        Self::new(V::ONE, thermite::const_splat!(ratio <V::Element>: 3 / 10))
    }
}

#[thermite::no_panic_all]
impl<E: FloatElement, S: Copy> Easing<E, S> for Elastic<S> {
    #[inline(always)]
    fn ease_in_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        S: IntoVector<T::Primal>,
    {
        let s = promote_value::<T>(self.w)
            .mul_adde(t - T::ONE, -promote_value::<T>(self.phase))
            .sin_pi_p::<P>();
        -(promote_value::<T>(self.a) * self.envelope::<P, T>(t) * s)
    }

    #[inline(always)]
    fn ease_out_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        S: IntoVector<T::Primal>,
    {
        let s = promote_value::<T>(self.w)
            .mul_adde(t, -promote_value::<T>(self.phase))
            .sin_pi_p::<P>();
        (promote_value::<T>(self.a) * self.envelope::<P, T>(T::ONE - t)).mul_adde(s, T::ONE)
    }

    #[inline(always)]
    fn ease_in_out_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        S: IntoVector<T::Primal>,
    {
        let u = (t + t) - T::ONE;
        let lo = u.cmp_lt(T::ZERO);
        let b = lo.select(
            -promote_value::<T>(self.half_a),
            promote_value::<T>(self.half_a),
        );
        let c = lo.select(T::ZERO, T::ONE);
        let s = promote_value::<T>(self.w_io)
            .mul_adde(u, -promote_value::<T>(self.phase))
            .sin_pi_p::<P>();
        (b * self.envelope::<P, T>(T::ONE - u.abs())).mul_adde(s, c)
    }

    #[inline(always)]
    fn ease_out_in_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        S: IntoVector<T::Primal>,
    {
        let u = (t + t) - T::ONE;
        let lo = u.cmp_lt(T::ZERO);
        let b = lo.select(
            promote_value::<T>(self.half_a),
            -promote_value::<T>(self.half_a),
        );
        let o = lo.select(T::ONE, -T::ONE);
        let s = promote_value::<T>(self.w)
            .mul_adde(u + o, -promote_value::<T>(self.phase))
            .sin_pi_p::<P>();
        (b * self.envelope::<P, T>(u.abs())).mul_adde(s, T::HALF)
    }
}
