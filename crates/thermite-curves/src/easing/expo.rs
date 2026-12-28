//! Exponential easing.

use thermite::into_vector::promote_value;
use thermite::math::policy::Policy;
use thermite::math::scalar::Unwrap;
use thermite::math::{FloatConsts, PrimalProjection, RealMathWithPolicy, TranscendentalMathWithPolicy};
use thermite::prelude::*;

use super::{Easing, fold, unfold};
use crate::CurveVector;

/// `$(2^{k t} - 1) / (2^k - 1)$`: exponential growth normalized to hit 0 and 1
/// exactly, with `k` doublings over the curve (default 10).
///
/// | Variant | Form |
/// |---|---|
/// | in | `expm1_2(k t) / expm1_2(k)` |
/// | out | `expm1_2(-k t) / expm1_2(-k)`, the mirror written directly, relatively accurate near 0 |
/// | in-out | `expm1_2(2k m) / (2 expm1_2(k))` folded about `$1/2$` |
/// | out-in | `expm1_2(-2k m) / (2 expm1_2(-k))` folded about `$1/2$` |
///
/// (`$\mathrm{expm1\_2}(x) = 2^x - 1$`.) The default is the curve Bevy, d3 and Blender
/// use. A base `b` with steepness `s`, `$(b^{s t} - 1) / (b^s - 1)$`, is
/// `$k = s \log_2 b$`. `k = 0` is undefined (the linear limit). Penner's form,
/// which jumps at one end, is [`compat::ExpoPenner`](super::compat::ExpoPenner).
#[derive(Clone, Copy, Debug, Unwrap)]
pub struct Expo<V> {
    k: V,
    k2: V,
    d: V,
    dn: V,
}

#[thermite::no_panic_all]
impl<V: TranscendentalMathWithPolicy> Expo<V> {
    /// `k` doublings over the curve.
    #[inline(always)]
    pub fn new(k: V) -> Self {
        Self {
            k,
            k2: k + k,
            d: k.exp2_m1(),
            dn: (-k).exp2_m1(),
        }
    }
}

#[thermite::no_panic_all]
impl<V: TranscendentalMathWithPolicy> Default for Expo<V> {
    /// `k = 10`.
    #[inline(always)]
    fn default() -> Self {
        Self::new(thermite::const_splat!(int <V::Element>: 10))
    }
}

#[thermite::no_panic_all]
impl<E: FloatElement, S: Copy> Easing<E, S> for Expo<S> {
    #[inline(always)]
    fn ease_in_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        S: IntoVector<T::Primal>,
    {
        (promote_value::<T>(self.k) * t).exp2_m1_p::<P>() / promote_value::<T>(self.d)
    }

    #[inline(always)]
    fn ease_out_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        S: IntoVector<T::Primal>,
    {
        (-(promote_value::<T>(self.k) * t)).exp2_m1_p::<P>() / promote_value::<T>(self.dn)
    }

    #[inline(always)]
    fn ease_in_out_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        S: IntoVector<T::Primal>,
    {
        let (lo, m) = fold(t);
        unfold(
            lo,
            (promote_value::<T>(self.k2) * m).exp2_m1_p::<P>()
                / (promote_value::<T>(self.d) + promote_value::<T>(self.d)),
        )
    }

    #[inline(always)]
    fn ease_out_in_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        S: IntoVector<T::Primal>,
    {
        let (lo, m) = fold(t);
        unfold(
            lo,
            (-(promote_value::<T>(self.k2) * m)).exp2_m1_p::<P>()
                / (promote_value::<T>(self.dn) + promote_value::<T>(self.dn)),
        )
    }
}
