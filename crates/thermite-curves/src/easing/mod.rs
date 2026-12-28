//! Easing functions: maps of `[0, 1]` onto itself for animation timing,
//! evaluated through the [`Easing`] trait.
//!
//! ```rust,ignore
//! let y = Cubic.ease_in(t);
//! let z = Overshoot::<f64x4>::default().ease_in_out(t);
//! let c = Clamped(Cubic).ease_out(t);   // input clamped to [0, 1] first
//! ```
//!
//! An easing is a value whose type picks the family, carrying its parameters
//! as scalars (one easing for every lane) or vectors (per-lane parameters).
//! Constants are precomputed at construction. Every family
//! implements each variant (in, out, in-out, out-in) with its own direct
//! formula rather than deriving one from another by `1 - f(1 - t)`, sharing
//! the parts the variants have in common.
//!
//! Inputs outside `[0, 1]` are not clamped. Wrap the easing in [`Clamped`].

mod bezier;
mod bounce;
pub mod compat;
mod elastic;
mod expo;
mod overshoot;
mod power;
mod sine;
mod smoothstep;
mod spring;

pub use bezier::CubicBezier;
pub use bounce::Bounce;
pub use elastic::Elastic;
pub use expo::Expo;
pub use overshoot::Overshoot;
pub use power::{Cubic, Pow, Power, Quad, Quart, Quint};
pub use sine::{Circ, Sine};
pub use smoothstep::{Jump, Smoothstep, Steps};
pub use spring::Spring;

use thermite::math::policy::{DefaultPolicy, Policy};
use thermite::math::{FloatConsts, PrimalProjection, RealMathWithPolicy};
use thermite::prelude::*;

use crate::CurveVector;

/// In-out and out-in curves are point-symmetric about `$(1/2, 1/2)$`, so both
/// halves are one half-curve `h(m)` at `m = min(t, 1 - t)`: `h` below `$1/2$` and
/// `1 - h` above. Returns the lanes below `$1/2$` and `m`. `1 - t` is exact on
/// `$[1/2, 1]$` (Sterbenz), so the fold loses nothing.
#[inline(always)]
#[thermite::no_panic]
pub(crate) fn fold<V: FloatVector>(t: V) -> (V::Mask, V) {
    let half: V = thermite::const_splat!(ratio <V::Element>: 1 / 2);
    let lo = t.cmp_lt(half);
    (lo, lo.select(t, V::ONE - t))
}

/// The other half of [`fold`]: `h` on the lanes below `$1/2$`, `1 - h` above.
#[inline(always)]
#[thermite::no_panic]
pub(crate) fn unfold<V: FloatVector>(lo: V::Mask, h: V) -> V {
    lo.select(h, V::ONE - h)
}

/// An easing family: one direct formula per variant, evaluated on any
/// number `T` built on a vector of `E` (a plain vector, a
/// [`TaylorJet`](crate::TaylorJet) of one, a `Dual`, ...).
///
/// `E` is the element and `S` the storage of the parameters, as for
/// [`Curve`](crate::Curve): `E` (scalar parameters, the default, which works
/// at every width) or a vector of `E` (per-lane parameters, at that width).
/// Parameters enter the formula as constants of `T`,
/// [`promote_value::<T>(field)`](thermite::into_vector::promote_value).
///
/// The `_p` methods take a math policy, and the plain ones use
/// [`DefaultPolicy`].
pub trait Easing<E: FloatElement, S = E>: Copy {
    /// Starts slowly, ends fast.
    fn ease_in_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        S: IntoVector<T::Primal>;

    /// Starts fast, ends slowly.
    fn ease_out_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        S: IntoVector<T::Primal>;

    /// Slow at both ends: the in curve on the first half, the out curve on the
    /// second.
    fn ease_in_out_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        S: IntoVector<T::Primal>;

    /// Fast at both ends: the out curve on the first half, the in curve on the
    /// second.
    fn ease_out_in_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        S: IntoVector<T::Primal>;

    /// [`ease_in_p`](Self::ease_in_p) with [`DefaultPolicy`].
    #[inline(always)]
    fn ease_in<T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        S: IntoVector<T::Primal>,
    {
        self.ease_in_p::<DefaultPolicy, T>(t)
    }

    /// [`ease_out_p`](Self::ease_out_p) with [`DefaultPolicy`].
    #[inline(always)]
    fn ease_out<T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        S: IntoVector<T::Primal>,
    {
        self.ease_out_p::<DefaultPolicy, T>(t)
    }

    /// [`ease_in_out_p`](Self::ease_in_out_p) with [`DefaultPolicy`].
    #[inline(always)]
    fn ease_in_out<T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        S: IntoVector<T::Primal>,
    {
        self.ease_in_out_p::<DefaultPolicy, T>(t)
    }

    /// [`ease_out_in_p`](Self::ease_out_in_p) with [`DefaultPolicy`].
    #[inline(always)]
    fn ease_out_in<T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        S: IntoVector<T::Primal>,
    {
        self.ease_out_in_p::<DefaultPolicy, T>(t)
    }
}

/// Clamps the input to `[0, 1]` before evaluating the wrapped easing. NaN
/// input stays NaN under `strict_ieee754`. Otherwise it follows the
/// backend's `min`/`max`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Clamped<K>(pub K);

#[inline(always)]
#[thermite::no_panic]
fn clamp<T: FloatVector>(t: T) -> T {
    if const { thermite::features::STRICT_IEEE754 } {
        // Compares are false on NaN, so NaN passes through both selects.
        let t = t.cmp_lt(T::ZERO).select(T::ZERO, t);
        t.cmp_gt(T::ONE).select(T::ONE, t)
    } else {
        t.max(T::ZERO).min(T::ONE)
    }
}

impl<E: FloatElement, S, K: Easing<E, S>> Easing<E, S> for Clamped<K> {
    #[inline(always)]
    fn ease_in_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        S: IntoVector<T::Primal>,
    {
        self.0.ease_in_p::<P, T>(clamp(t))
    }

    #[inline(always)]
    fn ease_out_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        S: IntoVector<T::Primal>,
    {
        self.0.ease_out_p::<P, T>(clamp(t))
    }

    #[inline(always)]
    fn ease_in_out_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        S: IntoVector<T::Primal>,
    {
        self.0.ease_in_out_p::<P, T>(clamp(t))
    }

    #[inline(always)]
    fn ease_out_in_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        S: IntoVector<T::Primal>,
    {
        self.0.ease_out_in_p::<P, T>(clamp(t))
    }
}
