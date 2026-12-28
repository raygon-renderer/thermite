//! **Experimental.** Complex bases, and the complex `exponential`.
//!
//! Two halves:
//!
//! 1. The real bases ([`BaseE`], [`Base2`], [`Base10`]) implemented over a _complex_ element,
//!    so `Complex<V>` can name them. Their `LOG_FACTOR` is real with a zero imaginary part,
//!    and [`Base::IS_REAL`] is what lets the kernel `const`-branch onto the cheap path.
//! 2. Non-real bases ([`BaseI`] and [`BaseNegOne`]), which need the full form.
//!
//! # The mathematics
//!
//! `b^z = exp(z * Log b)`, with `Log b = ln|b| + i*Arg b`. That is **multivalued**: any
//! `2*pi*k` added to the argument gives another value, and the values coincide only when `z`
//! is a whole number. Everything here takes the **principal** branch, `Arg b` in `(-pi, pi]`.
//!
//! Writing `z = a + ci` and `Log b = L`, the exponent splits into
//!
//! | part of `z * L` | value |
//! |---|---|
//! | real | `a*ln\|b\| - c*Arg b` |
//! | imaginary | `a*Arg b + c*ln\|b\|` |
//!
//! and then `exp` of that is `e^real * (cos(imag) + i*sin(imag))`. So the base collapses to a
//! single complex constant and one complex multiply, and the reduction moves entirely into
//! the existing real `exp` and the `sin_cos` argument reduction. With a real base `Arg b` is
//! zero, the cross terms vanish, and the multiply degenerates to scaling both components by
//! `ln b`.
//!
//! # Flexibility over speed
//!
//! This path is built to reach everything, not to be fast. One place that
//! shows: the real-base branch sends its magnitude through the base-`e` kernel as
//! `exp(a * ln b)` rather than through the base's own kernel, because the trait method only
//! hands it `Base<Complex<E>>` and the real kernels want `Base<E>`. Rounding `a * ln b`
//! first costs roughly 300 ulp at large `a`, which is the same trade the shipped complex
//! `exp2` documents and declines below `Average`. Recovering it would need `Base` to name a
//! real counterpart, which is a design question rather than a fix.
//!
//! # What this reaches that nothing else does
//!
//! Negative real and imaginary bases. `(-1)^0.5` is `i` and `i^i` is `e^(-pi/2)`, a real
//! number. Both are NaN through every other entry point in the workspace.

use thermite::math::FloatConsts;
use thermite::math::base::{
    Base, Base2, Base10, BaseE, BaseKind, Dynamic, Fixed, OnePlus, PowerBase, PowerBaseKind, PowerKind,
};
use thermite::math::policy::Policy;
use thermite::math::specialized::{SpecializedExperimentalMath, SpecializedTranscendentalMath};
use thermite::prelude::*;

use crate::math::specialized::SpecializedComplexMath;
use crate::vector::RealFloatVector;
use crate::{Complex, RealValue};

/// Base `i`. `Log i` is `i*pi/2`, so `i^z = exp(i*pi*z/2)`, and `i^i` is `e^(-pi/2)`, real.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BaseI;

/// Base `-1`. `Log(-1)` is `i*pi` on the principal branch, so `(-1)^z = exp(i*pi*z)` and
/// `(-1)^0.5` is `i`. The whole family of negative real bases works the same way, and this
/// is the representative one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BaseNegOne;

impl BaseKind for BaseI {}
impl BaseKind for BaseNegOne {}

/// Real bases over a complex element.
///
/// `reduce` extracts no power of two, which is intended: `base^z` is
/// `2^0 * e^(z * Log base)`, so returning `(0, z * Log base)` satisfies the contract
/// exactly. The complex kernel does not call it (it reduces the real component _after_ the
/// multiply, where the real kernel's own power-of-two extraction applies), but a caller
/// using `reduce` on a complex base still gets a correct result.
macro_rules! impl_complex_base {
    ($(
        $base:ident for $elem:ty {
            log_factor: ($lf_re:expr, $lf_im:expr),
            fast_max: $fast_max:expr,
            is_real: $is_real:expr,
        }
    )*) => {$(
        #[thermite::no_panic_all]
        impl Base<Complex<$elem>> for $base {
            const LOG_FACTOR: Complex<$elem> = Complex { re: $lf_re, im: $lf_im };
            const FAST_MAX_EXP: Complex<$elem> = Complex { re: $fast_max, im: 0.0 };
            const IS_REAL: bool = $is_real;

            #[inline(always)]
            fn reduce<P: Policy, V>(z: V) -> (V, V, V)
            where
                V: FloatVector<Element = Complex<$elem>>,
            {
                // `Log base` is the reciprocal of `LOG_FACTOR`. A real base takes it as a
                // real constant (`1 / re`, folded): one rounding, and the complex product
                // against a real is one rounding per part. A complex base needs the full
                // complex reciprocal, formed at runtime to keep it out of const context.
                let l = if const { $is_real } {
                    V::splat(Complex { re: 1.0 / $lf_re, im: 0.0 })
                } else {
                    V::ONE / V::splat(Self::LOG_FACTOR)
                };

                // Always natural, whatever `BaseKind::NATURAL` says of the base: a log2-unit
                // real part with a natural angle cannot be formed on a generic `V`, and
                // `power_reduced` below re-reduces the real part as natural anyway.
                (V::ZERO, z * l, <V as FloatVector>::NEG_ZERO)
            }
        }
    )*};
}

impl_complex_base! {
    BaseE for f32 { log_factor: (1.0, 0.0), fast_max: 88.3, is_real: true, }
    BaseE for f64 { log_factor: (1.0, 0.0), fast_max: 709.42, is_real: true, }

    Base2 for f32 { log_factor: (core::f32::consts::LOG2_E, 0.0), fast_max: 126.0, is_real: true, }
    Base2 for f64 { log_factor: (core::f64::consts::LOG2_E, 0.0), fast_max: 1022.0, is_real: true, }

    Base10 for f32 { log_factor: (core::f32::consts::LOG10_E, 0.0), fast_max: 37.9, is_real: true, }
    Base10 for f64 { log_factor: (core::f64::consts::LOG10_E, 0.0), fast_max: 307.65, is_real: true, }

    // `1 / Log i` = `1 / (i pi/2)` = `-2i/pi`. Purely imaginary, so `IS_REAL` is false and the
    // kernel takes the full complex multiply.
    BaseI for f32 { log_factor: (0.0, -0.63661977), fast_max: 88.3, is_real: false, }
    BaseI for f64 { log_factor: (0.0, -0.6366197723675814), fast_max: 709.42, is_real: false, }

    // `1 / Log(-1)` = `1 / (i pi)` = `-i/pi`.
    BaseNegOne for f32 { log_factor: (0.0, -0.31830989), fast_max: 88.3, is_real: false, }
    BaseNegOne for f64 { log_factor: (0.0, -0.3183098861837907), fast_max: 709.42, is_real: false, }
}

/// The power kinds over a complex element. `z` and `1 + z` as they are: no "invalid
/// below -1", every complex number has a principal power.
#[thermite::no_panic_all]
impl<E: RealValue> PowerBase<Complex<E>> for Dynamic
where
    Complex<E>: FloatElement,
{
    #[inline(always)]
    fn base<V: FloatVector<Element = Complex<E>>>(z: V) -> V {
        z
    }

    #[inline(always)]
    fn reduce<P: Policy, V>(z: V, w: V) -> (V, V, V)
    where
        V: FloatVector<Element = Complex<E>> + SpecializedTranscendentalMath<Complex<E>>,
    {
        V::pow_reduce::<P, false>(z, w)
    }

    #[inline(always)]
    fn from_log<P: Policy, V>(z: V, k: V, f: V) -> V
    where
        V: FloatVector<Element = Complex<E>> + SpecializedTranscendentalMath<Complex<E>> + FloatConsts,
    {
        thermite::math::base::dynamic_from_log::<P, V, Complex<E>, false>(z, k, f)
    }
}

#[thermite::no_panic_all]
impl<E: RealValue> PowerBase<Complex<E>> for OnePlus
where
    Complex<E>: FloatElement,
{
    #[inline(always)]
    fn base<V: FloatVector<Element = Complex<E>>>(z: V) -> V {
        V::ONE + z
    }

    #[inline(always)]
    fn reduce<P: Policy, V>(z: V, w: V) -> (V, V, V)
    where
        V: FloatVector<Element = Complex<E>> + SpecializedTranscendentalMath<Complex<E>>,
    {
        V::pow_reduce::<P, true>(z, w)
    }

    #[inline(always)]
    fn from_log<P: Policy, V>(z: V, k: V, f: V) -> V
    where
        V: FloatVector<Element = Complex<E>> + SpecializedTranscendentalMath<Complex<E>> + FloatConsts,
    {
        thermite::math::base::dynamic_from_log::<P, V, Complex<E>, true>(z, k, f)
    }
}

#[thermite::no_panic_all]
impl<E, V> SpecializedExperimentalMath<Complex<E>> for Complex<V>
where
    E: RealValue,
    V: RealFloatVector + FloatVector<Element = E> + SpecializedTranscendentalMath<E> + SpecializedExperimentalMath<E>,
    // The magnitude always goes through the base-`e` real kernel, whatever `B` is: after the
    // multiply by `Log b` the exponent is already in natural units.
    BaseE: Base<E>,
{
    /// `power` on a complex: the modulus finishes on the real kernel, the angle is the
    /// imaginary part of the reduced exponent. A fixed base's complex `reduce` extracts
    /// no power of two and is always natural (`(0, z Log b)`), so its real part is
    /// reduced here by base `e` and finished as the natural fixed kind, whatever the
    /// base. The power kinds arrive reduced from `pow_reduce` and finish as themselves.
    ///
    /// `M1` is `(b^z - 1) 2^-shift` with both cancellations inside kernels built for
    /// them: `Re = (|b^z| - 1) 2^-s cos phi + (cos phi - 1) 2^-s`, `Im = |b^z| 2^-s sin phi`.
    /// The power kinds reduce through `pow_reduce_complex`
    /// here rather than through `K::reduce`, which would reach `Complex`'s
    /// `SpecializedTranscendentalMath::pow_reduce` (the composite default) since that impl
    /// cannot name the real element's seam (see the function's doc). A fixed base is its
    /// own `reduce`.
    #[inline(always)]
    fn power<P: Policy, K: PowerBase<Complex<E>>, const M1: bool>(self, y: Self, shift: Self) -> Self {
        let x0 = K::base(self);
        let (k, f, f_lo) = if const { matches!(K::KIND, PowerBaseKind::Dynamic) } {
            let (k, f) = super::pow_reduce_complex::<P, V, E, false>(self, y);
            (k, f, <Self as FloatVector>::NEG_ZERO)
        } else if const { matches!(K::KIND, PowerBaseKind::OnePlus) } {
            let (k, f) = super::pow_reduce_complex::<P, V, E, true>(self, y);
            (k, f, <Self as FloatVector>::NEG_ZERO)
        } else {
            K::reduce::<P, Self>(self, y)
        };
        Self::power_reduced::<P, K, M1>(x0, y, k, f, f_lo, shift)
    }

    /// `f_lo` is not read: a fixed base's complex fraction is re-reduced here (its real
    /// part's own low word comes from that), and the power kinds' is one word.
    #[inline(always)]
    fn power_reduced<P: Policy, K: PowerKind, const M1: bool>(
        x0: Self,
        y: Self,
        k: Self,
        f: Self,
        f_lo: Self,
        shift: Self,
    ) -> Self {
        let _ = f_lo;
        let (k_re, f_re, f_re_lo) = if const { matches!(K::KIND, PowerBaseKind::Fixed) } {
            let (k2, fr, fr_lo) = BaseE::reduce::<P, V>(f.re);
            (k.re + k2, fr, fr_lo)
        } else {
            (k.re, f.re, <V as FloatVector>::NEG_ZERO)
        };

        // The base as one word for the real tail's special cases is its modulus. A NaN in
        // the exponent's imaginary part reaches the angle and propagates from there.
        let x0 = x0.abs().re;

        // The real tail's exponent carries the sign, `y == 0`, infinite and NaN rules. A
        // fixed base is finished as base `e`, so its exponent is the natural one. For the
        // power kinds it is `Re y`, except that the real `x^0 = 1` holds only where the
        // whole exponent is zero: an imaginary one still has the modulus `e^{-d theta}`.
        let y_re = if const { matches!(K::KIND, PowerBaseKind::Fixed) } {
            f.re
        } else {
            (y.re.is_zero() & !y.im.is_zero()).select(V::ONE, y.re)
        };

        macro_rules! real_tail {
            ($m1:expr) => {
                if const { matches!(K::KIND, PowerBaseKind::Fixed) } {
                    V::power_reduced::<P, Fixed<BaseE>, $m1>(x0, y_re, k_re, f_re, f_re_lo, shift.re)
                } else {
                    V::power_reduced::<P, K, $m1>(x0, y_re, k_re, f_re, f_re_lo, shift.re)
                }
            };
        }

        let mag = real_tail!(false);

        if const { !M1 } {
            return <Self as SpecializedComplexMath<Complex<E>>>::from_polar::<P>(mag, f.im);
        }

        let mag_m1 = real_tail!(true);
        let s = V::power_reduced::<P, Fixed<Base2>, false>(
            V::TWO,
            V::ZERO,
            V::ZERO,
            V::ZERO,
            <V as FloatVector>::NEG_ZERO,
            shift.re,
        );

        let (sin, cos) = f.im.sin_cos_p::<P>();
        let cm1 = f.im.cos_m1_p::<P>();

        Self::new(mag_m1.mul_adde(cos, cm1 * s), mag * sin)
    }

    #[inline(always)]
    fn exponential<P: Policy, B: Base<Complex<E>>, const SCALE: i32, const M1: bool>(self) -> Self {
        // ---- the exponent, `w = z * Log b` ------------------------------------------------
        //
        // With a real base the cross terms vanish and this is one broadcast multiply. With a
        // complex one it is a full complex multiply. The branch is `const`, so a real base
        // pays nothing for the general case existing.
        let (a, c) = if const { B::IS_REAL } {
            let ln_b = V::ONE / V::splat(B::LOG_FACTOR.re);

            (self.re * ln_b, self.im * ln_b)
        } else {
            let l = Complex::<V> {
                re: V::splat(B::LOG_FACTOR.re),
                im: V::splat(B::LOG_FACTOR.im),
            }
            .inv();

            let w = self * l;

            (w.re, w.im)
        };

        // ---- `e^a * 2^-SCALE`, and the rotation by `c` -------------------------------------
        if const { !M1 } {
            let mag = <V as SpecializedExperimentalMath<E>>::exponential::<P, BaseE, SCALE, false>(a);

            return <Self as SpecializedComplexMath<Complex<E>>>::from_polar::<P>(mag, c);
        }

        // ---- the `M1` form ----------------------------------------------------------------
        //
        // `(b^z - 1) * 2^-SCALE`. The one is real, so it comes off the real component. But
        // near the origin TWO things head for one at once, `e^a` and `cos c`, so the naive
        // subtraction cancels twice over. Written instead as
        //
        //     Re = expm1(a)*cos(c) + cos_m1(c)   (both scaled)
        //     Im = e^a * sin(c)                  (scaled)
        //
        // each cancellation is inside a kernel built to absorb it. Expanding confirms the
        // identity: `(e^a - 1)*cos c + (cos c - 1)` is `e^a*cos c - 1`.
        let (sin_c, cos_c) = c.sin_cos_p::<P>();

        // `2^-SCALE` itself, from the same kernel rather than a bit pattern: `base^0` is one,
        // so the scaled exponential at zero IS the scale factor, exactly.
        let scale = <V as SpecializedExperimentalMath<E>>::exponential::<P, BaseE, SCALE, false>(V::ZERO);

        let em1 = <V as SpecializedExperimentalMath<E>>::exponential::<P, BaseE, SCALE, true>(a);
        let mag = <V as SpecializedExperimentalMath<E>>::exponential::<P, BaseE, SCALE, false>(a);

        Self {
            re: em1.mul_adde(cos_c, c.cos_m1_p::<P>() * scale),
            im: mag * sin_c,
        }
    }
}
