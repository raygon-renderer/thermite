//! Power easings: a compile-time integer exponent ([`Power`] and its aliases)
//! or a runtime exponent per lane ([`Pow`]).

use thermite::into_vector::promote_value;
use thermite::math::policy::Policy;
use thermite::math::scalar::Unwrap;
use thermite::math::{
    CoreMathWithPolicy, FloatConsts, PrimalProjection, RealMathWithPolicy, TranscendentalMathWithPolicy,
};
use thermite::prelude::*;

use super::{Easing, fold, unfold};
use crate::CurveVector;

/// `$t^N$` and its variants, `N >= 1`.
///
/// | Variant | Form |
/// |---|---|
/// | in | `$t^N$` |
/// | out | `$t (1 + u + \cdots + u^{N-1})$`, `u = 1 - t`: `$1 - (1 - t)^N$` as a geometric sum, relatively accurate near 0 |
/// | in-out | `$2^{N-1} m^N$` folded about `$1/2$` |
/// | out-in | the out curve at `2m`, halved, folded about `$1/2$` |
///
/// `m = min(t, 1 - t)` is exact, so the folded halves are as accurate as the
/// in and out curves themselves.
#[derive(Clone, Copy, Debug, Default)]
pub struct Power<const N: u32>;

/// `$t^2$`.
pub type Quad = Power<2>;
/// `$t^3$`.
pub type Cubic = Power<3>;
/// `$t^4$`.
pub type Quart = Power<4>;
/// `$t^5$`.
pub type Quint = Power<5>;

// Values for the aliases, so `Cubic.ease_in(t)` reads like a unit struct.
#[allow(non_upper_case_globals)]
pub const Quad: Quad = Power;
#[allow(non_upper_case_globals)]
pub const Cubic: Cubic = Power;
#[allow(non_upper_case_globals)]
pub const Quart: Quart = Power;
#[allow(non_upper_case_globals)]
pub const Quint: Quint = Power;

#[thermite::no_panic_all]
impl<const N: u32> Power<N> {
    /// `$1 + u + \cdots + u^{N-1}$`, so that `$1 - (1 - t)^N = t \cdot \mathrm{geometric}(1 - t)$`.
    #[inline(always)]
    fn geometric<V: CoreMathWithPolicy>(u: V) -> V {
        let mut s = V::ONE;
        let mut k = 1;
        while k < N {
            s = s.mul_adde(u, V::ONE);
            k += 1;
        }
        s
    }

    /// `$2^{N-1}$`, exact.
    #[inline(always)]
    fn half_scale<V: CoreMathWithPolicy>() -> V {
        let two: V = thermite::const_splat!(int <V::Element>: 2);
        two.powi(N as i32 - 1)
    }
}

#[thermite::no_panic_all]
impl<E: FloatElement, const N: u32> Easing<E> for Power<N> {
    #[inline(always)]
    fn ease_in_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        E: IntoVector<T::Primal>,
    {
        const { assert!(N >= 1, "Power needs N >= 1") };
        t.powi(N as i32)
    }

    #[inline(always)]
    fn ease_out_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        E: IntoVector<T::Primal>,
    {
        t * Self::geometric(T::ONE - t)
    }

    #[inline(always)]
    fn ease_in_out_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        E: IntoVector<T::Primal>,
    {
        let (lo, m) = fold(t);
        unfold(lo, Self::half_scale::<T>() * m.powi(N as i32))
    }

    #[inline(always)]
    fn ease_out_in_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        E: IntoVector<T::Primal>,
    {
        // out(2m) / 2 = m * geometric(1 - 2m).
        let (lo, m) = fold(t);
        unfold(lo, m * Self::geometric(T::ONE - (m + m)))
    }
}

/// `$t^p$` for a runtime exponent `p > 0`, per lane.
///
/// | Variant | Form |
/// |---|---|
/// | in | `$t^p$` |
/// | out | `-expm1(p ln1p(-t))`, `$1 - (1 - t)^p$` relatively accurate near 0 |
/// | in-out | `$(2m)^p / 2$` folded about `$1/2$` |
/// | out-in | `-expm1(p ln1p(-2m)) / 2` folded about `$1/2$` |
///
/// Android's `AccelerateInterpolator(f)` is `p = 2f`, and Godot's `ease(x, c)` is
/// in with `p = c` for `c >= 1` and out with `$p = 1/c$` for `0 < c < 1`.
#[derive(Clone, Copy, Debug, Unwrap)]
pub struct Pow<V> {
    p: V,
}

impl<V> Pow<V> {
    /// Exponent `p`, which should be positive.
    #[inline(always)]
    pub const fn new(p: V) -> Self {
        Self { p }
    }
}

#[thermite::no_panic_all]
impl<S: Copy> Pow<S> {
    #[inline(always)]
    fn out<P: Policy, T: TranscendentalMathWithPolicy + PrimalProjection>(self, t: T) -> T
    where
        S: IntoVector<T::Primal>,
    {
        -(promote_value::<T>(self.p) * (-t).ln_1p_p::<P>()).exp_m1_p::<P>()
    }
}

#[thermite::no_panic_all]
impl<E: FloatElement, S: Copy> Easing<E, S> for Pow<S> {
    #[inline(always)]
    fn ease_in_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        S: IntoVector<T::Primal>,
    {
        t.powf_p::<P>(promote_value::<T>(self.p))
    }

    #[inline(always)]
    fn ease_out_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        S: IntoVector<T::Primal>,
    {
        self.out::<P, T>(t)
    }

    #[inline(always)]
    fn ease_in_out_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        S: IntoVector<T::Primal>,
    {
        let (lo, m) = fold(t);
        unfold(lo, (m + m).powf_p::<P>(promote_value::<T>(self.p)) * T::HALF)
    }

    #[inline(always)]
    fn ease_out_in_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        S: IntoVector<T::Primal>,
    {
        let (lo, m) = fold(t);
        unfold(lo, self.out::<P, T>(m + m) * T::HALF)
    }
}
