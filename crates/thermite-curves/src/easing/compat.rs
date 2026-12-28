//! Easings that exist to match a particular library's output. Each is the
//! same idea as a main easing but a different curve. Prefer the main one
//! unless the match matters.

use thermite::math::policy::Policy;
use thermite::math::{FloatConsts, PrimalProjection, RealMathWithPolicy, TranscendentalMathWithPolicy};
use thermite::prelude::*;

use super::{Easing, fold, unfold};
use crate::CurveVector;

/// Penner's exponential easing (v1.5), as easings.net, tween.js, Svelte and
/// Phaser write it: `$2^{10 (t - 1)}$`, forced to 0 at `t = 0`, so it jumps
/// by `$2^{-10}$` there (out jumps at `t = 1`). [`Expo`](super::Expo) is the
/// continuous normalized form.
///
/// | Variant | Form |
/// |---|---|
/// | in | `$2^{10 (t - 1)}$`, 0 at `t = 0` |
/// | out | `$1 - 2^{-10 t}$`, 1 at `t = 1` |
/// | in-out | `$2^{20 m - 11}$` folded about `$1/2$`, 0 and 1 at the ends |
/// | out-in | `$(1 - 2^{-20 m}) / 2$` folded about `$1/2$`, `$1/2$` at the middle (Penner has none. This is the out-then-in composition Godot and tween.lua use) |
///
/// Robert Penner, _Easing Equations_ v1.5 (BSD).
#[derive(Clone, Copy, Debug, Default)]
pub struct ExpoPenner;

/// The bounce from mattdesl's `eases` package, also used by Svelte, Bevy,
/// Popmotion and AHEasing. Not a physical bounce: its arcs have different
/// curvatures, and the first rebound is 0.3 deep where
/// [`Bounce`](super::Bounce)'s is 0.25.
///
/// Out is four quadratics split at 4/11, 8/11 and 9/10. In is
/// `1 - out(1 - t)`, in-out `(1 - out(1 - 2t)) / 2` then
/// `(out(2t - 1) + 1) / 2`, as the package writes them. Out-in is the out
/// curve at `2m`, halved, folded about `$1/2$`.
///
/// mattdesl/eases (MIT), `bounce-out.js`, `bounce-in-out.js`.
#[derive(Clone, Copy, Debug, Default)]
pub struct EasesBounce;

/// Android's `BounceInterpolator`: four parabolas of curvature 8 over
/// `1.1226 t`, rebounding to 0.7, 0.9 and 0.95. It ends at 1.00005, not 1.
/// Android defines only out. In is `1 - out(1 - t)`, and in-out and out-in
/// fold the in and out curves about `$1/2$`. Evaluated at the source's
/// decimal constants in the vector's precision, not Android's `f32`.
///
/// AOSP `android/view/animation/BounceInterpolator.java` (Apache-2.0).
#[derive(Clone, Copy, Debug, Default)]
pub struct AndroidBounce;

#[thermite::no_panic_all]
impl ExpoPenner {
    #[inline(always)]
    fn in_<P: Policy, V: TranscendentalMathWithPolicy>(t: V) -> V {
        let ten: V = thermite::const_splat!(int <V::Element>: 10);
        let y = ((t - V::ONE) * ten).exp2_p::<P>();
        t.cmp_eq(V::ZERO).select(V::ZERO, y)
    }

    #[inline(always)]
    fn out<P: Policy, V: TranscendentalMathWithPolicy>(t: V) -> V {
        let ten: V = thermite::const_splat!(int <V::Element>: 10);
        let y = -(-(t * ten)).exp2_m1_p::<P>();
        t.cmp_eq(V::ONE).select(V::ONE, y)
    }
}

#[thermite::no_panic_all]
impl<E: FloatElement> Easing<E> for ExpoPenner {
    #[inline(always)]
    fn ease_in_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        E: IntoVector<T::Primal>,
    {
        Self::in_::<P, T>(t)
    }

    #[inline(always)]
    fn ease_out_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        E: IntoVector<T::Primal>,
    {
        Self::out::<P, T>(t)
    }

    #[inline(always)]
    fn ease_in_out_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        E: IntoVector<T::Primal>,
    {
        let (twenty, eleven): (T, T) = (
            thermite::const_splat!(int <T::Element>: 20),
            thermite::const_splat!(int <T::Element>: 11),
        );
        let (lo, m) = fold(t);
        let h = twenty.mul_adde(m, -eleven).exp2_p::<P>();
        unfold(lo, m.cmp_eq(T::ZERO).select(T::ZERO, h))
    }

    #[inline(always)]
    fn ease_out_in_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        E: IntoVector<T::Primal>,
    {
        let twenty: T = thermite::const_splat!(int <T::Element>: 20);
        let (lo, m) = fold(t);
        let g = -(-(twenty * m)).exp2_m1_p::<P>() * T::HALF;
        unfold(lo, m.cmp_eq(T::HALF).select(T::HALF, g))
    }
}

#[thermite::no_panic_all]
impl EasesBounce {
    #[inline(always)]
    fn out<V: TranscendentalMathWithPolicy>(t: V) -> V {
        macro_rules! r {
            ($n:literal / $d:literal) => {
                thermite::const_splat!(ratio <V::Element>: $n / $d)
            };
        }
        let (a, b, c): (V, V, V) = (r!(4 / 11), r!(8 / 11), r!(9 / 10));
        // Coefficients of `p2 t^2 + p1 t + p0` per piece.
        let (m1, m2, m3) = (t.cmp_ge(a), t.cmp_ge(b), t.cmp_ge(c));
        let p2: V = m3.select(
            r!(54 / 5),
            m2.select(r!(4356 / 361), m1.select(r!(363 / 40), r!(121 / 16))),
        );
        let p1: V = -m3.select(
            r!(513 / 25),
            m2.select(r!(35442 / 1805), m1.select(r!(99 / 10), V::ZERO)),
        );
        let p0: V = m3.select(
            r!(268 / 25),
            m2.select(r!(16061 / 1805), m1.select(r!(17 / 5), V::ZERO)),
        );
        p2.mul_adde(t, p1).mul_adde(t, p0)
    }
}

#[thermite::no_panic_all]
impl<E: FloatElement> Easing<E> for EasesBounce {
    #[inline(always)]
    fn ease_in_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        E: IntoVector<T::Primal>,
    {
        T::ONE - Self::out(T::ONE - t)
    }

    #[inline(always)]
    fn ease_out_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        E: IntoVector<T::Primal>,
    {
        Self::out(t)
    }

    #[inline(always)]
    fn ease_in_out_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        E: IntoVector<T::Primal>,
    {
        let (lo, m) = fold(t);
        unfold(lo, (T::ONE - Self::out(T::ONE - (m + m))) * T::HALF)
    }

    #[inline(always)]
    fn ease_out_in_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        E: IntoVector<T::Primal>,
    {
        let (lo, m) = fold(t);
        unfold(lo, Self::out(m + m) * T::HALF)
    }
}

#[thermite::no_panic_all]
impl AndroidBounce {
    #[inline(always)]
    fn out<V: TranscendentalMathWithPolicy>(t: V) -> V {
        macro_rules! r {
            ($n:literal / $d:literal) => {
                thermite::const_splat!(ratio <V::Element>: $n / $d)
            };
        }
        let eight: V = thermite::const_splat!(int <V::Element>: 8);
        let t = t * r!(11226 / 10000);
        let (m1, m2, m3) = (
            t.cmp_ge(r!(3535 / 10000)),
            t.cmp_ge(r!(7408 / 10000)),
            t.cmp_ge(r!(9644 / 10000)),
        );
        let o: V = m3.select(
            r!(10435 / 10000),
            m2.select(r!(8526 / 10000), m1.select(r!(54719 / 100000), V::ZERO)),
        );
        let h: V = m3.select(r!(95 / 100), m2.select(r!(9 / 10), m1.select(r!(7 / 10), V::ZERO)));
        let d = t - o;
        (eight * d).mul_adde(d, h)
    }
}

#[thermite::no_panic_all]
impl<E: FloatElement> Easing<E> for AndroidBounce {
    #[inline(always)]
    fn ease_in_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        E: IntoVector<T::Primal>,
    {
        T::ONE - Self::out(T::ONE - t)
    }

    #[inline(always)]
    fn ease_out_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        E: IntoVector<T::Primal>,
    {
        Self::out(t)
    }

    #[inline(always)]
    fn ease_in_out_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        E: IntoVector<T::Primal>,
    {
        let (lo, m) = fold(t);
        unfold(lo, (T::ONE - Self::out(T::ONE - (m + m))) * T::HALF)
    }

    #[inline(always)]
    fn ease_out_in_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        E: IntoVector<T::Primal>,
    {
        let (lo, m) = fold(t);
        unfold(lo, Self::out(m + m) * T::HALF)
    }
}
