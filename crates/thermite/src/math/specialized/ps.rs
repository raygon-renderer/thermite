use crate::{
    divider::Divider,
    math::policy::policies::MediumPrecision,
    vector::ops::{AddMasked as _, BitAndNot as _, MulMasked as _, SubMasked as _},
};

use core::f32::consts::{FRAC_1_PI, FRAC_PI_2, LN_10, LOG2_E, SQRT_2};

use super::*;
use crate::math::base::{Base, Base2, Base10, BaseE, Dynamic, Fixed, OnePlus, PowerBase, PowerBaseKind, PowerKind};

use super::reference::{is_reference, map1, map1x2, map2};

// The `PrimalProjection<Primal = V>` pin: the rigid `PrimalProjection` supertrait
// of `SpecializedCoreMath` shadows the fixpoint blanket impl on a generic `V`, so
// without it `V::Primal` would not normalize to `V` for `Primal` coefficient sources.
impl<V: FloatVectorWithBits<Element = f32> + PrimalProjection<Primal = V>> SpecializedCoreMath<f32> for V {
    // Scaled by the smallest input so a denormal cannot overflow the reciprocal sum. See
    // `generic::inv_sum_inv_internal` for why the composites keep the direct form.
    #[inline(always)]
    fn harmonic_mean_n<P: Policy, const N: usize>(values: [Self; N]) -> Self {
        let n = Self::splat(Self::Element::from_int(N as crate::LargeInt));
        super::generic::inv_sum_inv_internal::<V, f32, P, N>(values, n)
    }

    #[inline(always)]
    fn inv_sum_inv_n<P: Policy, const N: usize>(values: [Self; N]) -> Self {
        super::generic::inv_sum_inv_internal::<V, f32, P, N>(values, Self::ONE)
    }

    #[inline(always)]
    fn harmonic_mean<P: Policy>(values: &[Self]) -> Self {
        let n = Self::splat(Self::Element::from_int(values.len() as crate::LargeInt));
        super::generic::inv_sum_inv_slice_internal::<V, f32, P>(values, n)
    }

    #[inline(always)]
    fn inv_sum_inv<P: Policy>(values: &[Self]) -> Self {
        super::generic::inv_sum_inv_slice_internal::<V, f32, P>(values, Self::ONE)
    }

    #[inline(always)]
    fn difference_of_products<P: Policy>(self, b: Self, c: Self, d: Self) -> Self {
        super::generic::difference_of_products_internal::<V, f32, P>(self, b, c, d)
    }

    #[inline(always)]
    fn sum_of_products<P: Policy>(self, b: Self, c: Self, d: Self) -> Self {
        super::generic::sum_of_products_internal::<V, f32, P>(self, b, c, d)
    }

    /// Estrin, Horner or compensated Horner by policy, for every coefficient source.
    /// `Primal = Self` here, so primal coefficients take this lowering too.
    #[inline(always)]
    fn poly<P: Policy, C: PolyCoeffs<Self>>(self, coeffs: C) -> Self {
        super::generic::poly_internal::<V, P, false, C>(self, coeffs)
    }

    #[inline(always)]
    fn poly_rev<P: Policy, C: PolyCoeffs<Self>>(self, coeffs: C) -> Self {
        super::generic::poly_internal::<V, P, true, C>(self, coeffs)
    }

    #[inline(always)]
    fn inverse_sqrt<P: Policy>(self) -> Self {
        super::generic::inverse_sqrt_internal::<V, f32, P>(self)
    }
}

impl<V: FloatVectorWithBits<Element = f32>> SpecializedPrimalMath<f32> for V {}

#[rustfmt::skip]
impl<V: FloatVectorWithBits<Element = f32>> SpecializedSpatialMath<f32> for V {
    // A real float vector has a bit representation, so it takes the power-of-two
    // rescaling in `hypot_n_pow2_scaled` rather than the divide-based generic body. The
    // composites (Complex, Dual, Interval, Jet, Compensated, Trace) keep the generic one,
    // which has no exponent field to read.
    #[inline(always)]
    fn hypot_n<P: Policy, const N: usize>(values: [Self; N]) -> Self {
        // `libm` has a two-argument `hypot` and nothing wider, so the reference arm
        // exists at `N = 2` only. Dropping it would cost `Reference` its bit-identity at
        // the one arity `libm` covers.
        if const { is_reference::<P>() && N == 2 } {
            return map2(values[0], values[1], libm::hypotf);
        }

        super::generic::hypot_n_pow2_scaled::<Self, f32, P, N, false>(values)
    }

    #[inline(always)]
    fn inv_hypot_n<P: Policy, const N: usize>(values: [Self; N]) -> Self {
        super::generic::hypot_n_pow2_scaled::<Self, f32, P, N, true>(values)
    }

    #[inline(always)]
    fn hypot_s<P: Policy>(values: &[Self]) -> Self {
        super::generic::hypot_slice_pow2_scaled::<Self, f32, P, false>(values)
    }

    #[inline(always)]
    fn inv_hypot_s<P: Policy>(values: &[Self]) -> Self {
        super::generic::hypot_slice_pow2_scaled::<Self, f32, P, true>(values)
    }

    #[inline(always)] fn l2_norm_squared<P: Policy>(self) -> Self { self * self }
    #[inline(always)] fn l2_norm<P: Policy>(self) -> Self { self.abs() }
    #[inline(always)] fn l1_norm<P: Policy>(self) -> Self { self.abs() }
}

impl<V: FloatVectorWithBits<Element = f32>> SpecializedTranscendentalMath<f32> for V {
    #[inline(always)]
    fn sinc<P: Policy>(self) -> Self {
        super::generic::sinc_internal::<V, f32, P>(self)
    }

    #[inline(always)]
    fn sinhc<P: Policy>(self) -> Self {
        super::generic::sinhc_internal::<V, f32, P>(self)
    }

    #[inline(always)]
    fn atanhc<P: Policy>(self) -> Self {
        super::generic::atanhc_internal::<V, f32, P>(self)
    }

    #[inline(always)]
    fn sinc_pi<P: Policy>(self) -> Self {
        super::generic::sinc_pi_internal::<V, f32, P>(self)
    }

    #[inline(always)]
    fn log1pmx<P: Policy>(self) -> Self {
        super::generic::log1pmx_internal::<V, f32, P>(self)
    }

    #[inline(always)]
    fn log_n_n<P: Policy, const N: usize>(self) -> Self {
        if const { is_reference::<P>() } {
            return crate::const_match! { N;
                2 => map1(self, |x| libm::log2(x as f64) as f32),
                10 => map1(self, |x| libm::log10(x as f64) as f32),
                _ => map1(self, |x| (libm::log(x as f64) / libm::log(N as f64)) as f32),
            };
        }

        super::generic::log_n_internal_n::<V, f32, P, N>(self)
    }

    #[inline(always)]
    fn log_n<P: Policy>(self, n: u32) -> Self {
        if const { is_reference::<P>() } {
            return match n {
                2 => map1(self, |x| libm::log2(x as f64) as f32),
                10 => map1(self, |x| libm::log10(x as f64) as f32),
                _ => map1(self, |x| (libm::log(x as f64) / libm::log(n as f64)) as f32),
            };
        }

        super::generic::log_n_internal::<V, f32, P>(self, n)
    }

    #[inline(always)]
    fn sin_cos<P: Policy>(self) -> (Self, Self) {
        if const { is_reference::<P>() } {
            return map1x2(self, libm::sincosf);
        }

        if const {
            P::POLICY.use_native.ge(UseNative::Transcendentals)
                && Self::NATIVE_CAP.has(NativeCapability::SIN | NativeCapability::COS)
        } {
            return unsafe { self.native_sin_cos::<P>() };
        }

        sin_cos_f_internal::<P, V, false, false>(self)
    }

    #[inline(always)]
    fn sin<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, libm::sinf);
        }

        if const { P::POLICY.use_native.ge(UseNative::Transcendentals) && Self::NATIVE_CAP.has(NativeCapability::SIN) }
        {
            return unsafe { self.native_sin::<P>() };
        }

        sin_cos_f_internal::<P, V, false, true>(self).0
    }

    #[inline(always)]
    fn cos<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, libm::cosf);
        }

        if const { P::POLICY.use_native.ge(UseNative::Transcendentals) && Self::NATIVE_CAP.has(NativeCapability::COS) }
        {
            return unsafe { self.native_cos::<P>() };
        }

        sin_cos_f_internal::<P, V, false, true>(self).1
    }

    #[inline(always)]
    fn tan<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, libm::tanf);
        }

        if const { P::POLICY.use_native.ge(UseNative::Transcendentals) && Self::NATIVE_CAP.has(NativeCapability::TAN) }
        {
            return unsafe { self.native_tan::<P>() };
        }

        let d = self;

        // Instead of computing sin(x)/cos(x) (which suffers from catastrophic cancellation near pi/2),
        // this uses a direct polynomial approximation for tan on [-pi/4, pi/4] and handles odd
        // quadrants via negation + reciprocal (i.e. -cot(x) = -1/tan(x)).

        let xa = d.abs().flush_denormals::<P>();

        let (mut x, mut x_lo, q) = trig_range_reduction::<P, V, false>(xa);

        // For odd quadrants (q & 1 == 1), negate x before the polynomial.
        // Combined with reciprocal at the end, this gives -cot(x) = -1/tan(x).
        let odd_sign = V::from_bits(q.shli::<31>());
        x ^= odd_sign;
        x_lo ^= odd_sign;

        // Polynomial: tan(x) ~= x + x^3 * P(x^2)
        // Minimax coefficients for (tan(x)/x - 1) / x^2 on [-pi/4, pi/4]
        let x2 = x * x;
        let mut x0 = x;

        if const { P::POLICY.precision.ge(PrecisionPolicy::Best) } {
            x0 += x_lo;
        }

        #[rustfmt::skip]
        let mut r = x2.poly_rev_p::<P, _>(&[
            9.38540185543E-3,   // x^12
            3.11992232697E-3,   // x^10
            2.44301354525E-2,   //  x^8
            5.34112807005E-2,   //  x^6 : ~17/315
            1.33387994085E-1,   //  x^4 : ~2/15
            3.33331568548E-1,   //  x^2 : ~1/3
        ]).mul_adde(x2 * x, x0);

        // For odd quadrants, take reciprocal: 1/tan(-x) = -1/tan(x) = -cot(x)
        let odd = (q & V::Bits::ONE).cmp_ne(V::Bits::ZERO);

        if const { P::POLICY.avoid_branching } || odd.any() {
            r = odd.select(r.approx_reciprocal_p::<P>(), r);
        }

        // Apply sign of original input (tan is an odd function)
        r = r.mul_sign(d);

        if const { P::POLICY.check_overflow } {
            // tan(±inf) = NaN, tan(NaN) = NaN
            r = d.is_finite().select(r, V::NAN);
        }

        r
    }

    #[inline(always)]
    fn sincos_pi<P: Policy>(self) -> (Self, Self) {
        if const {
            P::POLICY.use_native.ge(UseNative::Transcendentals)
                && Self::NATIVE_CAP.has(NativeCapability::SIN | NativeCapability::COS)
        } {
            return unsafe { (self * Self::PI).native_sin_cos::<P>() };
        }

        sin_cos_f_internal::<P, V, true, false>(self)
    }

    #[inline(always)]
    fn sin_pi<P: Policy>(self) -> Self {
        if const { P::POLICY.use_native.ge(UseNative::Transcendentals) && Self::NATIVE_CAP.has(NativeCapability::SIN) }
        {
            return unsafe { (self * Self::PI).native_sin::<P>() };
        }

        sin_cos_f_internal::<P, V, true, true>(self).0
    }

    #[inline(always)]
    fn cos_pi<P: Policy>(self) -> Self {
        if const { P::POLICY.use_native.ge(UseNative::Transcendentals) && Self::NATIVE_CAP.has(NativeCapability::COS) }
        {
            return unsafe { (self * Self::PI).native_cos::<P>() };
        }

        sin_cos_f_internal::<P, V, true, true>(self).1
    }

    #[inline(always)]
    fn tan_pi<P: Policy>(self) -> Self {
        if const { P::POLICY.use_native.ge(UseNative::Transcendentals) && Self::NATIVE_CAP.has(NativeCapability::TAN) }
        {
            return unsafe { (self * Self::PI).native_tan::<P>() };
        }

        let (s, c) = self.sincos_pi::<P>();
        s / c
    }

    #[inline(always)]
    fn sinh_cosh<P: Policy>(self) -> (Self, Self) {
        if const { is_reference::<P>() } {
            return map1x2(self, |v| (libm::sinhf(v), libm::coshf(v)));
        }

        let x0 = self;
        let x = x0.abs().flush_denormals::<P>();
        let y = x.exph_p::<P>();
        let qy = V::FRAC_1_4 / y;

        let mut sinh = y - qy;
        let cosh = y + qy;

        let x_small = x.cmp_lt(V::ONE);

        // if any are small, use a polynomial approximation
        if const { P::POLICY.precision.ge(PrecisionPolicy::Average) } && (P::POLICY.avoid_branching || x_small.any()) {
            let x2 = x * x;

            let y1 = x2
                .poly_rev_p::<P, _>(&[2.03721912945E-4, 8.33028376239E-3, 1.66667160211E-1])
                .mul_adde(x2 * x, x);

            sinh = x_small.select(y1, sinh);
        }

        (sinh.mul_sign(x0), cosh)
    }

    #[inline(always)]
    fn sinh<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, libm::sinhf);
        }

        let x0 = self;
        let x = x0.abs().flush_denormals::<P>();

        let x_small = x.cmp_lt(V::ONE);

        let mut y2 = V::EMPTY;

        // if not all are small, use exponential functions. Tiers with
        // `precision < Average` skip the small-x polynomial below, so they must
        // run this path unconditionally, or all-small input leaves
        // `y2 == 0` and `sinh(small)` returns 0.
        if const { P::POLICY.avoid_branching || P::POLICY.precision.lt(PrecisionPolicy::Average) } || !x_small.all() {
            y2 = x.exph_p::<P>();
            y2 -= V::FRAC_1_4 / y2;

            if const { P::POLICY.avoid_precision_branches() } {
                return y2.mul_sign(x0);
            }
        }

        // if any are small, use a polynomial approximation
        if const { P::POLICY.precision.ge(PrecisionPolicy::Average) } && (P::POLICY.avoid_branching || x_small.any()) {
            let x2 = x * x;

            let y1 = x2
                .poly_rev_p::<P, _>(&[2.03721912945E-4, 8.33028376239E-3, 1.66667160211E-1])
                .mul_adde(x2 * x, x);

            y2 = x_small.select(y1, y2);
        }

        y2.mul_sign(x0)
    }

    #[inline(always)]
    fn cosh<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, libm::coshf);
        }

        let y = self.abs().exph_p::<P>();
        y + V::FRAC_1_4 / y
    }

    #[inline(always)]
    #[rustfmt::skip]
    fn tanh<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, libm::tanhf);
        }

        let x0 = self;
        let one = V::ONE;

        let x = x0.abs().flush_denormals::<P>();
        let x_small = x.cmp_lt(crate::const_splat!(f32: 0.625));

        let mut y2 = V::EMPTY;

        // if not all are small. Tiers with `precision < Average` skip the
        // small-x polynomial below, so they must run this path unconditionally
        // (else all-small input leaves `y2 == 0` and `tanh(small)` returns 0).
        if const { P::POLICY.avoid_branching || P::POLICY.precision.lt(PrecisionPolicy::Average) } || !x_small.all() {
            // tanh(x) = (e^2x - 1) / (e^2x + 1). `exph` returns e^t / 2 with one
            // extra bit of exponent headroom, so with h = exph(2x) = e^2x / 2
            // the identity folds to (h - 1/2) / (h + 1/2): same value, e^2x
            // overflows slightly later, and no extra square is needed.
            // (Note `exph(x)^2` would be e^2x / 4, which is *not* what tanh
            // wants.)
            let h = (x + x).exph_p::<P>();
            y2 = (h - V::HALF) / (h + V::HALF);

            if const { P::POLICY.check_overflow } {
                y2 = x.cmp_gt(crate::const_splat!(f32: 44.4)).select(one, y2);
            }

            if const { P::POLICY.avoid_precision_branches() } {
                return y2.mul_sign(x0);
            }
        }

        // if any are small
        if const { P::POLICY.precision.ge(PrecisionPolicy::Average) } && (P::POLICY.avoid_branching || x_small.any()) {
            let x2 = x * x;

            let y1 = x2.poly_rev_p::<P, _>(&[
                -5.70498872745E-3,
                2.06390887954E-2,
                -5.37397155531E-2,
                1.33314422036E-1,
                -3.33332819422E-1,
            ]).mul_adde(x2 * x, x);

            y2 = x_small.select(y1, y2);
        }

        y2.mul_sign(x0)
    }

    #[inline(always)]
    fn asin<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, libm::asinf);
        }

        asin_f_internal::<P, Self, false>(self)
    }

    #[inline(always)]
    fn acos<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, libm::acosf);
        }

        asin_f_internal::<P, Self, true>(self)
    }

    #[inline(always)]
    fn atan<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, libm::atanf);
        }

        let x = self;
        let t = x.abs().flush_denormals::<P>();

        if const { P::POLICY.precision.le(PrecisionPolicy::Medium) } {
            /* http://mathforum.org/library/drmath/view/62672.html
             * Examined 4278190080 values of atan:
             *   2.36864877 avg ULP diff, 302 max ULP, 6.55651e-06 max error      // (with  denormals)
             * Examined 4278190080 values of atan:
             *   171160502 avg ULP diff, 855638016 max ULP, 6.55651e-06 max error // (crush denormals)
             */
            let a = t;

            let gt1 = a.cmp_gt(V::ONE);

            let s = gt1.select(a.approx_reciprocal_p::<ExtraPrecision<P>>().flush_denormals::<P>(), a);

            let t = s * s;

            // place the s * 0.43157974 in the FMA to encourage instruction-level parallelism
            let r = t.mul_adde(s * crate::const_splat!(f32: 0.43157974), s)
                / t.mul_adde(
                    crate::const_splat!(f32: 0.05831938),
                    crate::const_splat!(f32: 0.76443945),
                )
                .mul_adde(t, V::ONE);

            let r = gt1.select(V::FRAC_PI_2 - r, r);

            return r.copysign(x);
        }

        let not_small = t.cmp_ge(crate::const_splat!(f32: SQRT_2 - 1.0)); // t >= tan  pi/8
        let not_big = t.cmp_le(crate::const_splat!(f32: SQRT_2 + 1.0)); // t <= tan 3pi/8

        let s = not_big.select(V::FRAC_PI_4, V::FRAC_PI_2);

        // small:  z = t / 1.0;
        // medium: z = (t-1.0) / (t+1.0);
        // big:    z = -1.0 / t;

        // lightweight select logic using zeroing and conditional adds
        let a = V::NEG_ONE.zz(not_small).add_c(not_big, t);
        let b = V::ONE.zz(not_big).add_c(not_small, t);

        let z = a / b;
        let z2 = z * z;

        z2.poly_rev_p::<P, _>(&[8.05374449538E-2, -1.38776856032E-1, 1.99777106478E-1, -3.33329491539E-1])
            .mul_adde(z2 * z, z.add_c(not_small, s)) // z += select(not_small, s, 0.0);
            .mul_sign(x)
    }

    #[inline(always)]
    fn asinh<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, libm::asinhf);
        }

        let x0 = self;

        let x = x0.abs().flush_denormals::<P>();
        let x2 = x * x;

        let x_small = x.cmp_le(crate::const_splat!(f32: 0.51));

        let mut y2 = V::EMPTY;

        if const { P::POLICY.avoid_branching } || !x_small.all() {
            let x21 = if const { matches!(V::HAS_NATIVE_FMA, tribool::True) } {
                x.mul_add(x, V::ONE)
            } else {
                x2 + V::ONE
            };

            // `x^2` overflows above sqrt(FLT_MAX) = 1.84e19, saturating everything past it at
            // ln(FLT_MAX). Above 1e10 `sqrt(x^2 + 1)` rounds to exactly `x`, so `ln(2x)` gives
            // the same number. The `ln 2` is folded into the log's argument, which costs one
            // transcendental and no branch, and applies at every tier instead of only under
            // `check_overflow`.
            let x_huge = x.cmp_gt(crate::const_splat!(f32: 1e10));

            y2 = x_huge.select(x, x21.sqrt() + x).ln_p::<P>().add_c(x_huge, V::LN_2);

            if const { P::POLICY.avoid_precision_branches() } {
                // `asinh(x) = x` below the polynomial's threshold, rather than the log form.
                // This tier's `ln` is a linear fit on the bit pattern with a **0.0397
                // absolute** error (see `ln_f_internal`), which dominates the result once `x`
                // is small: `asinh(1e-5)` came back as 0.0397 instead of 1e-5. The neglected
                // term here is `x^3/6`, which is 0.022 at the 0.51 threshold and falls off
                // fast, so returning `x` stays inside the tier's existing error budget. The
                // `P1` arm of `ln_f_internal` has the same guard for the same reason.
                return x_small.select(x, y2).mul_sign(x0);
            }
        }

        if const { P::POLICY.avoid_branching } || x_small.any() {
            let y1 = x2
                .poly_rev_p::<P, _>(&[2.0122003309E-2, -4.2699340972E-2, 7.4847586088E-2, -1.6666288134E-1])
                .mul_adde(x2 * x, x);

            y2 = x_small.select(y1, y2);
        }

        y2.mul_sign(x0)
    }

    #[inline(always)]
    fn acosh<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, libm::acoshf);
        }

        let x0 = self.flush_denormals::<P>();
        let x1 = x0 - V::ONE;

        let x_small = x1.cmp_lt(crate::const_splat!(f32: 0.49)); // use Pade approximation if abs(x-1) < 0.5

        let mut y2 = V::EMPTY;

        // if not all are small
        if const { P::POLICY.avoid_branching } || !x_small.all() {
            // See `asinh`: `x0*x0 - 1` overflows above sqrt(FLT_MAX), and `ln(2x)` is the
            // identical number above 1e10, so it folds into the log's argument.
            let x_huge = x1.cmp_gt(crate::const_splat!(f32: 1e10));

            y2 = x_huge
                .select(x0, x0.mul_sube(x0, V::ONE).sqrt() + x0)
                .ln_p::<P>()
                .add_c(x_huge, V::LN_2);

            if const { P::POLICY.avoid_precision_branches() } {
                // Same problem as `asinh`/`atanh` at this tier: near `x = 1` the log's
                // argument is near 1 too, so the 0.0397 **absolute** error of this tier's
                // `ln` dominates the result. `acosh(1 + t) = sqrt(2t)(1 - t/12 + ...)`, and
                // two terms of that cost a square root and one FMA and hold 0.0044 at the
                // 0.49 threshold. `sqrt(2t)` alone would be 0.040, about the same as the log
                // form's error, so saving the one FMA is not worth it.
                let s = (x1 + x1).sqrt();
                let y1 = s.nmul_adde(x1 * crate::const_splat!(f32: 1.0 / 12.0), s);

                return x_small.select(y1, y2);
            }
        }

        // if any are small
        if const { P::POLICY.avoid_branching } || x_small.any() {
            #[rustfmt::skip]
            let mut y1 = x1.sqrt() * x1.poly_rev_p::<P, _>(&[
                1.7596881071E-3,
                -7.5272886713E-3,
                2.6454905019E-2,
                -1.1784741703E-1,
                1.4142135263E0,
            ]);

            if const { P::POLICY.check_overflow } {
                // result is NaN if less-than 1
                y1 = x0.cmp_lt(V::ONE).select(V::NAN, y1);
            }

            y2 = x_small.select(y1, y2);
        }

        y2
    }

    #[inline(always)]
    fn atanh<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, libm::atanhf);
        }

        let x = self.abs().flush_denormals::<P>();

        let x_small = x.cmp_lt(V::HALF);

        let mut y2 = V::EMPTY;

        if const { P::POLICY.avoid_branching } || !x_small.all() {
            let one = V::ONE;

            y2 = ((one + x) / (one - x)).ln_p::<P>().scale(0.5);

            if const { P::POLICY.check_overflow } {
                let y3 = x.cmp_eq(one).select(V::INFINITY, V::NAN);
                y2 = x.cmp_ge(one).select(y3, y2);
            }

            if const { P::POLICY.avoid_precision_branches() } {
                // `atanh(x) = x` for small `|x|`, for the reason spelled out in `asinh`:
                // this tier's `ln` carries a 0.0397 **absolute** error, halved to 0.0199
                // here by the `scale(0.5)`, which swamps the answer as `x -> 0`.
                // `atanh(1e-5)` came back as 0.0199. The neglected term is `x^3/3`, so the
                // threshold is 0.375 rather than the polynomial's 0.5: 0.0176 there, just
                // inside what the log form costs, where 0.5 would be 0.042 and just outside.
                let x_tiny = x.cmp_lt(crate::const_splat!(f32: 0.375));

                return x_tiny.select(x, y2).mul_sign(self);
            }
        }

        if const { P::POLICY.avoid_branching } || x_small.any() {
            let x2 = x * x;

            #[rustfmt::skip]
            let y1 = x2.poly_rev_p::<P, _>(&[
                1.81740078349E-1,
                8.24370301058E-2,
                1.46691431730E-1,
                1.99782164500E-1,
                3.33337300303E-1,
            ])
            .mul_adde(x2 * x, x);

            y2 = x_small.select(y1, y2);
        }

        y2.mul_sign(self)
    }

    #[inline(always)]
    // The exponential family is `power` over a fixed base: the base's own
    // reduction, the matching Taylor series, and the power kernel's reconstruction.
    // `exph` and `exp_scaled` are the shift, and the `_m1` forms are `M1`. A backend's native
    // `exp`/`exp2` still take the fast tiers.
    fn exp<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, libm::expf);
        }

        exponential_f::<Self, P, BaseE, false>(self, Self::ZERO)
    }

    #[inline(always)]
    fn exph<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, |x| (libm::exp(x as f64) * 0.5) as f32);
        }

        exponential_f::<Self, P, BaseE, false>(self, Self::ONE)
    }

    #[inline(always)]
    fn exp_scaled<P: Policy, const SCALE: i32>(self) -> Self {
        if const { is_reference::<P>() } {
            // `ldexp` rather than a multiply: the bias is exact and must stay that way even
            // where the unscaled `exp` it is applied to has already overflowed.
            return map1(self, |x| libm::ldexp(libm::exp(x as f64), -SCALE) as f32);
        }

        exponential_f::<Self, P, BaseE, false>(self, Self::splat(SCALE as f32))
    }

    #[inline(always)]
    fn exp2<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, libm::exp2f);
        }

        exponential_f::<Self, P, Base2, false>(self, Self::ZERO)
    }

    #[inline(always)]
    fn exp10<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, libm::exp10f);
        }

        exponential_f::<Self, P, Base10, false>(self, Self::ZERO)
    }

    #[inline(always)]
    fn exp_m1<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, libm::expm1f);
        }

        exponential_f::<Self, P, BaseE, true>(self, Self::ZERO)
    }

    #[inline(always)]
    fn exp2_m1<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, |x| libm::expm1(x as f64 * core::f64::consts::LN_2) as f32);
        }

        exponential_f::<Self, P, Base2, true>(self, Self::ZERO)
    }

    #[inline(always)]
    fn exp10_m1<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, |x| libm::expm1(x as f64 * core::f64::consts::LN_10) as f32);
        }

        exponential_f::<Self, P, Base10, true>(self, Self::ZERO)
    }

    #[inline(always)]
    fn powf<P: Policy>(self, y: Self) -> Self {
        power_f_internal::<Self, P, Dynamic, false>(self, y, Self::ZERO)
    }

    #[inline(always)]
    fn powf_m1<P: Policy>(self, y: Self) -> Self {
        power_f_internal::<Self, P, Dynamic, true>(self, y, Self::ZERO)
    }

    #[inline(always)]
    fn compound<P: Policy>(self, n: Self) -> Self {
        power_f_internal::<Self, P, OnePlus, false>(self, n, Self::ZERO)
    }

    #[inline(always)]
    fn compound_m1<P: Policy>(self, n: Self) -> Self {
        power_f_internal::<Self, P, OnePlus, true>(self, n, Self::ZERO)
    }

    #[inline(always)]
    fn pow_reduce<P: Policy, const ONE_PLUS: bool>(self, y: Self) -> (Self, Self, Self) {
        pow_reduce_f::<Self, P, ONE_PLUS>(self, y)
    }

    #[inline(always)]
    fn log_reduce<P: Policy, const ONE_PLUS: bool, const NATURAL: bool>(self) -> (Self, Self) {
        log_reduce_f::<Self, P, ONE_PLUS, NATURAL>(self)
    }

    #[inline(always)]
    fn nth_root_approx<P: Policy, const N: usize>(self, n: u32) -> Option<Self> {
        // A const degree wins, so the constants below fold as literals.
        let n = if const { N != 0 } { N as u32 } else { n };

        // The f32 twin of pd.rs's (see there for the step arrangement). Two Halley steps
        // reach full f32 precision up to n ~ 10, so Medium and Average (sent only n <= 8)
        // both take two, at 1 ulp and well under the cost of powf + one step.
        if n > 32 {
            return None;
        }

        let x = self.flush_denormals::<P>();

        // Only Preserve lets a subnormal through the flush: scale it into the normal range by
        // 2^(n s), the root back by the exact 2^-s.
        let (sub, xs, down) = if const { matches!(P::POLICY.denormal_behavior, DenormalBehavior::Preserve) } {
            let s = (24 + n - 1) / n;
            let up = Self::splat(f32::from_bits((127 + n * s) << 23));
            let down = Self::splat(f32::from_bits((127 - s) << 23));
            let sub = x.cmp_lt(Self::splat(f32::MIN_POSITIVE));
            (sub, sub.select(x * up, x), down)
        } else {
            (GenericMask::FALSY, x, Self::ONE)
        };

        // The top of the range: for x >= 2^125 an overshooting seed's y^n can overflow (see
        // pd.rs). Scale by the exact 2^-n and the root back by exactly 2.
        let big = xs.cmp_ge(Self::splat(f32::from_bits(0x7E000000)));
        let xs = big.select(xs * Self::splat(f32::from_bits((127 - n) << 23)), xs);

        // bits(x^(1/n)) ~ bits(x)/n + (bits(1) - bits(1)/n).
        const ONE: u32 = 0x3F800000;
        let hx: V::Bits = xs.into_bits();
        let mut y = Self::from_bits(hx / Divider::u32(n) + V::Bits::splat(ONE - ONE / n));

        let np1 = Self::splat((n + 1) as f32);
        let nm1 = Self::splat((n - 1) as f32);

        let steps = if const { P::POLICY.precision.le(PrecisionPolicy::Worst) } {
            1
        } else {
            2
        };

        // 1/x hoisted. Every step but the last multiplies by an estimated reciprocal of
        // d in [n, 3n], the last divides exactly. See pd.rs.
        // Exact: it overlaps the seed and the first powi, so an estimate saves nothing. See pd.rs.
        let rx = Self::ONE / xs;

        let mut i = 0;
        while i < steps {
            let q = y.powi_p::<P>(n as i32) * rx;
            let d = q.mul_adde(np1, nm1);

            let t = if i + 1 < steps {
                let r = if const { Self::HAS_APPROX_RCP } {
                    let r = d.rcp();
                    r * d.nmul_adde(r, Self::TWO)
                } else {
                    // bits(1/d) ~ magic - bits(d), the f32 "fast reciprocal".
                    let r = Self::from_bits(V::Bits::splat(0x7EF311C7) - d.into_bits());
                    let r = r * d.nmul_adde(r, Self::TWO);
                    r * d.nmul_adde(r, Self::TWO)
                };
                (Self::ONE - q) * r
            } else {
                (Self::ONE - q) / d
            };

            y = t.mul_adde(y + y, y);
            i += 1;
        }

        y = big.select(y + y, y);

        if const { matches!(P::POLICY.denormal_behavior, DenormalBehavior::Preserve) } {
            y = sub.select(y * down, y);
        }

        if const { P::POLICY.check_overflow } {
            y = (x.cmp_eq(Self::ZERO) | x.cmp_eq(Self::INFINITY)).select(x, y);
            y = x.cmp_lt(Self::ZERO).select(Self::NAN, y);
        }

        Some(y)
    }

    #[inline(always)]
    fn cbrt<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, libm::cbrtf);
        }

        let x = self.flush_denormals::<P>();

        let b1: V::Bits = crate::const_splat!(u32: 709958130); // B1 = (127-127.0/3-0.03306235651)*2**23
        let m: V::Bits = crate::const_splat!(u32: 0x7fffffff); // u32::MAX >> 1

        let hx0: V::Bits = x.into_bits::<V::Bits>() & m;

        let (mut ui, mut hx, b): (V::Bits, V::Bits, V::Bits) =
            if const { matches!(P::POLICY.denormal_behavior, DenormalBehavior::Preserve) } {
                let b2: V::Bits = crate::const_splat!(u32: 642849266); // B2 = (127-127.0/3-24/3-0.03306235651)*2**23
                let x1p24 = x * crate::const_splat!(f32: f32::from_bits(0x4b800000)); // 0x1p24f === 2 ^ 24
                let x_small = hx0.cmp_lt(crate::const_splat!(u32: 0x00800000));
                let xs = x_small.select(x1p24, x);
                let ui: V::Bits = xs.into_bits();
                (ui, ui & m, x_small.select(b2, b1))
            } else {
                (x.into_bits(), hx0, b1)
            };

        // NOTE: Using the branched divider with a constant
        // leads to better codegen when the branch is inlined.
        hx = hx / Divider::u32(3) + b;

        ui &= V::Bits::splat(0x80000000);
        ui |= hx;

        let mut t = V::from_bits(ui);

        // Extended precision is slower but fully accurate. The single-precision
        // branch is only reasonably accurate with fused multiply-adds.
        //
        // Preserving denormals also forces this path: the fast branch cubes the
        // root, and for a denormal `x` the cube lands back in the denormal range
        // (x = 1e-45 -> t = 1.12e-15 -> t^3 = 1e-45, one significant bit left),
        // which ruins the refinement there. Extended precision keeps t^3 normal. A policy that preserves denormals has already opted into extra
        // cost for them, so this is the cheapest consistent fix. The alternative,
        // refining against the pre-scaled value, would restructure the kernel for
        // one policy combination.
        if const {
            P::POLICY.precision.ge(PrecisionPolicy::Best)
                || !matches!(Self::HAS_NATIVE_FMA, tribool::True)
                || matches!(P::POLICY.denormal_behavior, DenormalBehavior::Preserve)
        } {
            let mut td: Self::ExtendedPrecision = t.cast();
            let xd: Self::ExtendedPrecision = x.cast();

            // First iteration accurate to 16 bits, second iteration to 47 bits.
            for _ in 0..2 {
                let r = td * td * td;
                let rxd = xd + r;
                td *= (xd + rxd) / (r + rxd);
            }

            t = td.cast();
        } else if const { P::POLICY.precision.ge(PrecisionPolicy::Average) } {
            // Halley's method, with the ratio scaled by 1/4.
            //
            // `t^3` alone is ~x and never overflows. The sum does: the raw
            // form's `2t^3 + x` is ~3x and overflows to NaN for the last
            // binade (|x| > ~MAX/3). Scaling numerator and denominator
            // by 1/4 leaves the quotient bit-identical (both factors are exact
            // powers of two) while capping the intermediates near 0.75x, so no
            // input can overflow. Costs one multiply per iteration plus one
            // hoisted, and still runs ONE division per iteration against the
            // exact form's two.
            let xq = x * V::FRAC_1_4;

            for _ in 0..2 {
                // t^3/4, with the 1/4 folded INTO the cube: the initial guess is
                // only ~5 bits, so an overshoot near MAX makes a plain `t*t*t`
                // overflow before the ratio is ever formed.
                let t3q = (t * t) * (t * V::FRAC_1_4);

                // (2x + t^3) / (2t^3 + x), scaled: (0.5x + 0.25t^3) / (0.5t^3 + 0.25x)
                t *= x.mul_add(V::HALF, t3q) / t3q.mul_add(V::TWO, xq);
            }

            // FMA residual correction: compute t^3 - x precisely, then one Newton step
            let t2 = t * t;
            t -= t2.mul_sub(t, x) / (t2 * crate::const_splat!(f32: 3.0)); // t^3 - x, exact to FMA precision
        } else {
            // Medium and below: the raw ratio, one multiply per iteration
            // cheaper. `2t^3 + x` overflows for |x| > ~MAX/3, so the top binade
            // gives NaN, accepted at this tier, which trades edge-case range
            // for speed by design.
            let two = V::TWO;

            for _ in 0..2 {
                let t3 = t * t * t;
                t *= two.mul_add(x, t3) / two.mul_add(t3, x);
            }
        }

        if const { !P::POLICY.check_overflow } {
            return x.cmp_eq(V::ZERO).select(x, t);
        }

        // cbrt(NaN, INF, +-0) is itself. `>=` rather than `>`: infinity IS
        // 0x7f800000, so `>` would let it fall through to the algorithm, where
        // the Halley step divides inf by inf and produces NaN. musl uses `>=`
        // here for the same reason. (`hx0 == 0` is a sound zero test for f32,
        // since it is the whole word, unlike the f64 kernel's high word.)
        (hx0.cmp_ge(V::Bits::splat(0x7f800000)) | hx0.cmp_eq(V::Bits::ZERO)).select(x, t)
    }

    #[inline(always)]
    fn ln<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, libm::logf);
        }

        ln_f_internal::<P, Self, false>(self)
    }

    #[inline(always)]
    fn ln_1p<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, libm::log1pf);
        }

        ln_f_internal::<P, Self, true>(self)
    }

    #[inline(always)]
    fn log2<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, libm::log2f);
        }

        ln_2_internal::<P, Self>(self)
    }

    #[inline(always)]
    fn log10<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, libm::log10f);
        }

        ln_10_internal::<P, Self>(self)
    }

    #[inline(always)]
    fn ln1m_expnx<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, |x| libm::log1p(-libm::exp(-(x as f64))) as f32);
        }

        let x = self;

        if const { P::POLICY.precision.le(PrecisionPolicy::Medium) } {
            return x.ln1m_expnx_ext_p::<P>(x.ln_p::<P>());
        }

        super::generic::ln1m_expnx_internal::<V, f32, P>(x)
    }

    #[inline(always)]
    fn ln1m_expnx_ext<P: Policy>(self, lnx: Self) -> Self {
        let x = self;

        if const { P::POLICY.precision.le(PrecisionPolicy::Medium) } {
            let x = x.flush_denormals::<P>();

            // determined empirically
            const X1: f32 = 9.1;
            const X2: f32 = 16.3;

            const B: f32 = 1.0 / (X2 - X1); // b
            const AB: f32 = X1 / (X2 - X1); // a*b where a=x1

            // combined into fma
            //let u1 = (x - V::splat(x1)) * V::splat(1.0 / (x2 - x1));
            let u1 = x.mul_sube(crate::const_splat!(f32: B), crate::const_splat!(f32: AB));

            // clamp
            let mut u1 = u1.min(V::ONE).max(V::ZERO);

            if const { P::POLICY.precision.eq(PrecisionPolicy::Medium) } {
                u1 = u1.smoothstep_p::<P, 2>(None);
            }

            // ResourceFunction["MiniMaxApproximation"][Log[x] - Log[1 - Exp[-x]], {x, {0.01, 20.0}, 3, 5}]
            // let c = x.poly_p::<P, _>(&[-0.000165121, 0.501311, 0.0308712, 0.0123851])
            //     / x.poly_p::<P, _>(&[1.0, 0.149063, 0.0346305, 0.00306313, -0.0000128591]);

            // ResourceFunction["MiniMaxApproximation"][Log[x] - Log[1 - Exp[-x]], {x, {0.01, 20.0}, 5, 7}]
            let c = x.poly_rational_n_p::<P, _, _>(
                &[0.0, 0.5, 0.0439145, 0.0116566, 0.000713523, 0.0000392684],
                &[
                    1.0,
                    0.171161,
                    0.0375791,
                    0.0038616,
                    0.000283035,
                    7.93625e-6,
                    -1.02103e-8,
                    7.10327e-12,
                ],
            );

            // Bring to zero on the tail. Written as `a * (1 - u1)` rather than
            // `u1.lerp_p(a, ZERO)`, which is the same function, because it keeps the sign
            // of the zero. `ln(1 - e^-x)` is negative on its whole domain, and past
            // x = 16.3 the true value is a negative number too small to represent, so
            // `-0.0` is its correct representation. A negative `a` times `+0.0` gives that
            // directly. `lerp` cannot: its FMA lowering is `a + (b - a) * t`, which at
            // `t = 1` is `a + (-a)`, **`+0.0` whatever `b`'s sign is**. Lerping to
            // `NEG_ZERO` fixes only the non-FMA lowering, so it would be right on scalar
            // and WASM and quietly wrong on x86_v3 and NEON.
            //
            // It is also one instruction cheaper (`sub` + `mul` against `sub` + `mul_add`,
            // plus a sign-OR that is no longer needed), and `1 - u1` is exact by Sterbenz
            // on `[0, 1]`, so nothing cancels as `u1 -> 1`.
            let mut res = (lnx - c) * (V::ONE - u1);

            if const { P::POLICY.check_overflow } {
                // Guards on `x`, not on `res`. `ln(1 - e^-x)` is negative throughout, so
                // testing `res` would map every valid result to NaN and the tail to
                // `-inf`. No shipped policy compiles this in, since both built-in tiers
                // at `precision <= Medium` have `check_overflow = false`, but a custom
                // `CheckOverflow<.., true>` at Medium reaches it.
                res = x.cmp_lt(V::ZERO).select(V::NAN, res); // out of domain
                res = x.cmp_eq(V::ZERO).select(V::NEG_INFINITY, res); // ln(1 - 1) = ln(0)
            }

            return res;
        }

        // Above Medium the supplied `ln(x)` does not help, so this defers entirely to
        // `ln1m_expnx` and its two-branch Maechler kernel (and the libm arm at
        // `Reference`). `pd.rs` does the same, ignoring its `_lnx`.
        //
        // The naive `ln(1 - exp(-x))` would be less accurate than the fast tiers. Besides
        // the cancellation, `1 - exp(-x)` is limited by the float spacing near 1, which
        // for float32 is 2^-24 = 5.96e-08. At x = 2.98e-08 the subtraction rounds to
        // exactly 2^-24, which is `2x`, so the result is `ln(2x)`, too big by `ln 2`:
        // -16.6355 against the correct -17.3283.
        self.ln1m_expnx_p::<P>()
    }
}

impl<V: FloatVectorWithBits<Element = f32>> SpecializedRealMath<f32> for V {
    #[inline(always)]
    fn wrap_angle<P: Policy>(self) -> Self {
        let x = self;
        let n = ((x + Self::PI) * (Self::FRAC_1_PI * Self::HALF)).floor();

        if const { P::POLICY.precision.le(PrecisionPolicy::Average) } {
            return n.nmul_adde(Self::TAU, x);
        }

        // Cody-Waite against the TRUE 2 pi. See the f64 twin in `pd.rs` for the full
        // explanation. fl32(2 pi) is 2 pi to only half an f32 ulp (1.7e-7), so a fused
        // `x - n * TAU` alone drifts by `n * 1.7e-7`.
        let mut r = if const { matches!(Self::HAS_NATIVE_FMA, tribool::True) } {
            // Two fused steps (the estimating forms are single instructions here, so
            // emulated FMA is never used): tau_hi = fl32(2 pi), tau_lo the next 24 bits.
            let tau_hi: V = crate::const_splat!(f32: hexf::hexf32!("0x1.921fb60000000p+2"));
            let tau_lo: V = crate::const_splat!(f32: hexf::hexf32!("-0x1.777a5c0000000p-23"));

            let r = n.nmul_adde(tau_hi, x);
            n.nmul_adde(tau_lo, r)
        } else {
            // No FMA: exact-by-construction split, plain mul/sub only, as in the f64
            // twin. 8-bit parts keep `n * part` exact while bits(n) <= 16 (8 + 16 = 24),
            // and with the full-mantissa tail the constant reaches 2 pi * 2^-49.
            // Measured ~0.4 ulp within validity |x| <~ 2^16 * 2 pi ~ 4.1e5, decaying
            // gradually beyond (the FMA path reaches ~2^24 pi).
            let tau_a: V = crate::const_splat!(f32: hexf::hexf32!("0x1.92p+2"));
            let tau_b: V = crate::const_splat!(f32: hexf::hexf32!("0x1.fcp-10"));
            let tau_c: V = crate::const_splat!(f32: hexf::hexf32!("-0x1.58p-19"));
            let tau_d: V = crate::const_splat!(f32: hexf::hexf32!("0x1.10b462p-28"));

            // Chained `nmul_adde`, not bare operators; see `wrap_angle` in `pd.rs`.
            n.nmul_adde(tau_d, n.nmul_adde(tau_c, n.nmul_adde(tau_b, n.nmul_adde(tau_a, x))))
        };

        // One-period repair for a floor that landed on the wrong side of a seam. Beyond
        // |x| ~ 2^24 * pi the f32 quotient stops determining the period at all
        // (ulp(x) > 2 pi there).
        r = r.add_c(r.cmp_lt(-Self::PI), Self::TAU);
        r = r.sub_c(r.cmp_ge(Self::PI), Self::TAU);

        r
    }

    #[inline(always)]
    fn atan2<P: Policy>(self, x: Self) -> Self {
        if const { is_reference::<P>() } {
            return map2(self, x, libm::atan2f);
        }

        let y = self;
        let neg_one = V::NEG_ONE;
        let zero = V::ZERO;

        if const { P::POLICY.precision.le(PrecisionPolicy::Medium) } {
            let (mut xa, mut ya) = (x.abs(), y.abs());
            if const {
                !matches!(
                    P::POLICY.denormal_behavior,
                    DenormalBehavior::Preserve | DenormalBehavior::Ignore
                )
            } {
                // The angle depends only on the ratio, but flushing would turn a pair of
                // subnormals into 0 / 0. Lift a pair whose larger part is below 2^-100 by
                // 2^60 (exact) first: every subnormal becomes normal and nothing overflows.
                let tiny = xa.max(ya).cmp_lt(crate::const_splat!(f32: hexf::hexf32!("0x1p-100")));
                if crate::unlikely(tiny.any()) {
                    let lift: V = crate::const_splat!(f32: hexf::hexf32!("0x1p60"));
                    xa = tiny.select(xa * lift, xa);
                    ya = tiny.select(ya * lift, ya);
                }
            }
            let x1 = xa.flush_denormals::<P>();
            let y1 = ya.flush_denormals::<P>();

            let swap_xy = y1.cmp_gt(x1);
            let (a, b) = (x1, y1);

            let n = swap_xy.select(a, b);
            let d = swap_xy.select(b, a);

            let mut k = n / d;

            if const { P::POLICY.check_overflow } {
                k = a.cmp_eq(b).select(V::ONE, k);
            }

            k = d.cmp_eq(V::ZERO).select(V::ZERO, k);

            let s = k.flush_denormals::<P>();

            let t = s * s;

            let mut r = t.mul_adde(s * crate::const_splat!(f32: 0.43157974), s)
                / t.mul_adde(
                    crate::const_splat!(f32: 0.05831938),
                    crate::const_splat!(f32: 0.76443945),
                )
                .mul_adde(t, V::ONE);

            r = swap_xy.select(V::FRAC_PI_2 - r, r);
            r = x.select_negative(V::PI - r, r);

            return r.copysign(y);
        }

        let (xa, ya) = (x.abs(), y.abs());
        let swap_xy = ya.cmp_gt(xa);
        let mut x2 = swap_xy.select(ya, xa);
        let mut y2 = swap_xy.select(xa, ya);

        // Single cold guard for all extreme magnitudes:
        // - tiny (`x2 < 2^-100`): lift both by exact `2^60` so subnormal pairs stay normal
        //   before flushing and keep full mantissa precision in `x2 * (sqrt(2) - 1)`.
        // - non-finite (`inf`, `NaN`): map `(+-inf, +-inf)` to `(1.0, 1.0)` under `check_overflow`.
        // - huge finite (`x2 >= 2^124`): halve both by exact `0.5` so `x2 + y2` never overflows.
        let normal_x = x2.cmp_ge(crate::const_splat!(f32: hexf::hexf32!("0x1p-100")))
            & x2.cmp_lt(crate::const_splat!(f32: hexf::hexf32!("0x1p124")));

        if const { P::POLICY.avoid_branching } || crate::unlikely(!normal_x.all()) {
            let tiny = x2.cmp_lt(crate::const_splat!(f32: hexf::hexf32!("0x1p-100")));
            let lift: V = crate::const_splat!(f32: hexf::hexf32!("0x1p60"));
            x2 = tiny.select(x2 * lift, x2);
            y2 = tiny.select(y2 * lift, y2);
            x2 = x2.flush_denormals::<P>();

            if const { P::POLICY.check_overflow } {
                let both_infinite = x.is_infinite() & y.is_infinite();
                x2 = both_infinite.select(x2 & neg_one, x2); // get 1.0 with the sign of x
                y2 = both_infinite.select(y2 & neg_one, y2); // get 1.0 with the sign of y
            }

            let huge = x2.cmp_ge(crate::const_splat!(f32: hexf::hexf32!("0x1p124"))) & x2.is_finite();
            x2 = huge.select(x2 * V::HALF, x2);
            y2 = huge.select(y2 * V::HALF, y2);
        }

        // On the hot path `x2 >= 2^-100` is already normal; only `y2` can be subnormal.
        y2 = y2.flush_denormals::<P>();

        // Direct octant split without first dividing `y2 / x2`:
        // - small:  `z = y2 / x2`
        // - medium: `z = (y2 - x2) / (x2 + y2)`
        // x = y = 0 will produce NAN. No problem, fixed below.
        let not_small = y2.cmp_ge(x2 * crate::const_splat!(f32: SQRT_2 - 1.0));
        let a = y2.sub_c(not_small, x2);
        let b = x2.add_c(not_small, y2);
        let s = V::FRAC_PI_4.zz(not_small);

        let z = a / b;
        let z2 = z * z;

        let mut re = z2
            .poly_rev_p::<P, _>(&[8.05374449538E-2, -1.38776856032E-1, 1.99777106478E-1, -3.33329491539E-1])
            .mul_adde(z2 * z, z + s);

        re = swap_xy.select(V::FRAC_PI_2 - re, re);
        re = (x | y).is_zero().select(zero, re); // atan2(0,+0) = 0 by convention
        re = x.select_negative(V::PI - re, re); // also for x = -0.

        re.copysign(y)
    }
}

impl<V: FloatVectorWithBits<Element = f32> + PrimalProjection<Primal = V>> SpecializedExperimentalMath<f32> for V {
    #[inline(always)]
    fn exponential<P: Policy, B: Base<f32>, const SCALE: i32, const M1: bool>(self) -> Self {
        exponential_f::<V, P, B, M1>(self, V::splat(SCALE as f32))
    }

    #[inline(always)]
    fn power<P: Policy, K: PowerBase<f32>, const M1: bool>(self, y: Self, shift: Self) -> Self {
        power_f_internal::<V, P, K, M1>(self, y, shift)
    }

    #[inline(always)]
    fn power_reduced<P: Policy, K: PowerKind, const M1: bool>(
        x0: Self,
        y: Self,
        k: Self,
        f: Self,
        f_lo: Self,
        shift: Self,
    ) -> Self {
        power_reduced_f::<V, P, K, M1>(x0, y, k, f, f_lo, shift)
    }
}

#[thermite_macros::dispatch(V, thermite = "crate")]
fn payne_hanek_reduction<P: Policy, V: FloatVectorWithBits<Element = f32>>(xa: &V) -> (V, V, V::Bits) {
    let xa_bits: V::Bits = xa.into_bits();

    // Extract unbiased exponent and significand
    let exp = (V::SignedBits::from_bits(xa_bits.shri::<23>()) & V::SignedBits::splat(0xFF)) - V::SignedBits::splat(127);
    let exp_u: V::Unsigned = V::Bits::from_bits(exp.max(V::SignedBits::ZERO)).cast();

    // 24-bit significand with implicit hidden bit restored
    let sig = (xa_bits & V::Bits::splat(0x007FFFFF)) | V::Bits::splat(0x00800000);

    // Padded 2/pi table: one zero word prepended to absorb the -26 offset.
    // Index with (exp + 6) instead of (exp - 26) to avoid unsigned underflow.
    // The largest index is (127 + 6) / 32 + 3 = 7.
    const INVPI_TABLE: [u32; 8] = [
        0x00000000, // padding
        0xA2F9836E, 0x4E441529, 0xFC2757D1, 0xF534DDC0, 0xDB629599, 0x3C439041, 0xFE5163AB,
    ];

    let biased = exp_u + V::Unsigned::splat(6); // always >= 6, never underflows
    let idx: V::Unsigned = biased.shri::<5>();
    let shift = biased & V::Unsigned::splat(31);
    let inv_shift = (V::Unsigned::splat(32) - shift) & V::Unsigned::splat(31);

    let c0 = unsafe { V::Unsigned::lookup_unchecked(&INVPI_TABLE, idx) };
    let c1 = unsafe { V::Unsigned::lookup_unchecked(&INVPI_TABLE, idx + V::Unsigned::ONE) };
    let c2 = unsafe { V::Unsigned::lookup_unchecked(&INVPI_TABLE, idx + V::Unsigned::TWO) };
    let c3 = unsafe { V::Unsigned::lookup_unchecked(&INVPI_TABLE, idx + V::Unsigned::splat(3)) };

    // Shift chunks to align binary point
    // Mask shifts by 31 to prevent UB on shift == 32 in some ISAs
    let mask = shift.cmp_ne(V::Unsigned::ZERO);
    let aligned_hi = c0.shlv(shift) | c1.shrv(inv_shift).zz(mask);
    let aligned_lo = c1.shlv(shift) | c2.shrv(inv_shift).zz(mask);
    let aligned_next = c2.shlv(shift) | c3.shrv(inv_shift).zz(mask);

    let aligned_hi: V::Bits = aligned_hi.cast();
    let aligned_lo: V::Bits = aligned_lo.cast();
    let aligned_next: V::Bits = aligned_next.cast();

    // Multiply significand by aligned chunks.
    // 88-bit product: sig(24) * aligned(64).
    // Binary point at bit 61: bits 62:61 = quadrant, bits 60:0 = fraction.
    let prod_hi = sig.mullo(aligned_hi); // bits 63:32 (low half of sig * hi)
    let prod_lo = sig.mulhi(aligned_lo); // bits 55:32 (high half of sig * lo)
    let prod_lo_lo = sig.mullo(aligned_lo); // bits 31:0

    // The high half of sig * (the next 32 bits of 2/pi), with its carry. An argument close to
    // a multiple of pi/2 cancels the leading fraction bits, and these are what is left.
    let low_bits = prod_lo_lo + sig.mulhi(aligned_next);
    let carry = low_bits.cmp_lt(prod_lo_lo);
    let mid_bits = (prod_hi + prod_lo).add_c(carry, V::Bits::ONE); // bits 63:32

    // Extract quadrant from bits 30:29 of mid_bits.
    let mut q_ph: V::Bits = (mid_bits.shri::<29>()) & V::Bits::splat(3);

    // 61-bit fraction: 29 bits from mid_bits (bits 28:0) + 32 bits from low_bits. Half a unit
    // of frac_hi is added here and taken back out of frac_lo, so frac_hi is rounded to nearest
    // and frac_lo is signed: a fraction just below 1 is then a small frac_lo, not a
    // cancellation between the two.
    let fraction_hi_int = (mid_bits & V::Bits::splat(0x1FFFFFFF)) + V::Bits::splat(0x20);

    // Reconstruct as double-float.
    //
    // frac_hi: fraction_hi_int >> 6, at most 2^23, added into the bits of 1.0 (exact, and
    // 2^23 carries into the exponent to give 2.0). Represents (fraction_hi_int >> 6) * 2^-23.
    let frac_hi_bits = fraction_hi_int.shri::<6>() + V::Bits::splat(0x3F800000);
    let frac_hi = V::from_bits(frac_hi_bits) - V::ONE;

    // frac_lo: bottom 6 bits of fraction_hi_int | top 18 bits of low_bits, less the half unit:
    // residual * 2^-47, exact since |residual| <= 2^23. The last 14 bits follow at 2^-61.
    let residual = (fraction_hi_int & V::Bits::splat(0x3F)).shli::<18>() | low_bits.shri::<14>();
    let frac_lo_int: V::SignedBits = (residual - V::Bits::splat(0x0080_0000)).cast();
    let frac_tail_int: V::SignedBits = (low_bits & V::Bits::splat(0x3FFF)).cast();
    let frac_lo = V::cast_from(frac_lo_int) * crate::const_splat!(f32: f32::from_bits(0x28000000)) // 2^-47
        + V::cast_from(frac_tail_int) * crate::const_splat!(f32: f32::from_bits(0x21000000)); // 2^-61

    // Center from [0, 1) to [-0.5, 0.5) to match Cody-Waite's round().
    // Only frac_hi needs adjustment, and frac_lo is unchanged since
    // (frac_hi - 1) + frac_lo = old_total - 1.
    let needs_round = frac_hi.cmp_ge(V::HALF);
    let frac_hi = frac_hi.sub_c(needs_round, V::ONE);
    q_ph = q_ph.add_c(needs_round.cast(), V::Bits::ONE);

    // Multiply by π/2 as double-float.
    // π/2 = pi2_hi + pi2_lo where pi2_hi = f32(π/2) and pi2_lo = π/2 - f32(π/2).
    let pi2_hi = V::FRAC_PI_2;
    let pi2_lo = crate::const_splat!(f32: -4.37113882867379288655e-08);

    let x_hi = frac_hi * pi2_hi;

    // Recover rounding error via exact FMA, then add cross terms.
    // frac_lo * pi2_lo is O(2^-71), negligible.
    //
    // Without hardware FMA the exact `mul_add` is much slower, which is accepted here
    // for accuracy.
    let x_lo = frac_hi.mul_add(pi2_hi, -x_hi) + frac_hi * pi2_lo + frac_lo * pi2_hi;

    // Close to a multiple of pi/2, frac_hi is a few units or zero and x_lo is not small beside it.
    let (x_hi, x_lo) = x_hi.two_sum(x_lo);

    (x_hi, x_lo, q_ph)
}

/// Shared Cody-Waite range reduction for single-precision trig functions.
///
/// Reduces `xa` (absolute value, flushed) modulo pi/2, returning (x_hi, x_lo, quadrant_bits).
/// `x_lo` is nonzero only when Payne-Hanek is used (large args, Best+ precision).
/// When `PI` is true, performs sinpi/cospi reduction instead (no CW, no Payne-Hanek).
#[inline(always)]
pub(crate) fn trig_range_reduction<P: Policy, V: FloatVectorWithBits<Element = f32>, const PI: bool>(
    mut xa: V,
) -> (V, V, V::Bits) {
    let mut is_large = V::Mask::FALSY;

    let y0 = if const { PI } {
        // sinpi/cospi have period 2, a power of two, so `x mod 2` is exact without a
        // division: `x - 2 trunc(x/2)`. Taken first, it keeps `2x` below 4, so the
        // quadrant cast below never sees an out-of-range value and `2x` cannot overflow.
        xa = (xa * V::HALF).trunc().nmul_adde(V::TWO, xa);
        xa + xa
    } else {
        // The limit means something different in each tier, as in `pd.rs`. At Best+
        // it is the handoff to Payne-Hanek, the last point where Cody-Waite is still
        // ~1 ulp. At <= Average it is a clamp to zero, the last point where
        // Cody-Waite still produces a usable number.
        //
        // With FMA both land at 2^20. Without it they are four binades apart.
        //
        // Ulp figures below are against mpmath, 400 points per binade, in ulp of the
        // output scale.
        is_large = xa.cmp_gt(if const { P::POLICY.precision.gt(PrecisionPolicy::Average) } {
            crate::const_splat!(<V> = <V: FloatVector> f32: {
                match V::HAS_NATIVE_FMA {
                    // Cody-Waite holds 0.5-0.7 ulp through 2^19, then 2.5 ulp at
                    // 2^20, 18 at 2^21, 394 at 2^22 and 387 at 2^23.
                    tribool::True => 1048576.0, // 2^20
                    // Clean through 2^12, then 1.6 / 4.1 / 8.0 / 8.0 ulp across
                    // 2^13..2^16: hand off before the first of those.
                    // Indeterminate lands here too: the thresholds are
                    // compile-time, so only the definitely-fused budget may
                    // assume the fused reduction.
                    _ => 8192.0, // 2^13
                }
            })
        } else {
            crate::const_splat!(<V> = <V: FloatVector> f32: {
                match V::HAS_NATIVE_FMA {
                    // By the handoff the unclamped result has lost most of its
                    // bits, so clamping there costs almost nothing.
                    tribool::True => 1048576.0, // 2^20
                    // `y * dp1f` below is exact while `y * 201 < 2^24` (dp1f is
                    // 201/128), which holds for x up to ~131113. Up to there the
                    // error grows gently (16 ulp in the 2^16 binade). In the 2^17
                    // binade it jumps to 4.7e4 ulp and doubles per binade after.
                    // Indeterminate takes this arm too.
                    _ => 131072.0, // 2^17
                }
            })
        });

        // At Average precision and below there is no Payne-Hanek fallback (it is
        // reserved for Best+; these tiers stay fast): zero out-of-range lanes so
        // they at least produce a bounded result. Finite ones only: an infinite
        // angle must stay infinite and reduce to NaN (IEEE 754), since it is
        // almost always an upstream overflow that a finite answer would hide.
        if const { P::POLICY.check_overflow && P::POLICY.precision.le(PrecisionPolicy::Average) } {
            xa = xa.nz(is_large & xa.is_finite()); // set to zero if too large
        }

        xa.scale(FloatConsts::FRAC_2_PI)
    };

    let y = y0.round();
    let mut q: V::Bits = V::SignedBits::fast_cast_from(y).into_bits();

    // pi/2 split into four parts for extended precision modular arithmetic.
    // dp1 (7 sig bits) + dp2 (10 sig bits) + dp3 (10 sig bits) + dp4 (10 sig bits) = pi/4.
    // All constants are doubled since we reduce by pi/2, not pi/4.
    let mut x = if const { PI } {
        // sinpi/cospi: x = pi * (xa - y * 0.5)
        y.nmul_adde(V::HALF, xa).scale(FloatConsts::PI)
    } else if const { P::POLICY.precision.le(PrecisionPolicy::Medium) } {
        // Single-step reduction: xa - y * (pi/2). One FMA, no extended precision.
        // Loses ~7 bits relative to the full Cody-Waite, acceptable at Medium.
        y.nmul_adde(V::FRAC_PI_2, xa)
    } else {
        let dp1f = crate::const_splat!(f32: 0.78515625 * 2.0);
        let dp2f = crate::const_splat!(f32: 2.4187564849853515625E-4 * 2.0);
        let dp3f = crate::const_splat!(f32: 3.77476681023836135864E-8 * 2.0);
        let dp4f = crate::const_splat!(f32: 1.28164145962728071027E-12 * 2.0);

        if const { matches!(V::HAS_NATIVE_FMA, tribool::True) } {
            // dp1f + dp2f is exact in f32; three chained FMAs
            y.nmul_add(dp4f, y.nmul_add(dp3f, y.nmul_add(dp2f + dp1f, xa)))
        } else {
            // `(((xa - y*dp1f) - y*dp2f) - y*dp3f) - y*dp4f` via `nmul_adde`, not bare
            // operators, so `algebraic-scalar` cannot factor the products. See `pd.rs`.
            y.nmul_adde(dp4f, y.nmul_adde(dp3f, y.nmul_adde(dp2f, y.nmul_adde(dp1f, xa))))
        }
    };

    let mut x_lo = V::ZERO;

    // Payne-Hanek fallback for large arguments (non-PI only, Best+ precision).
    // Non-finite lanes are excluded so inf/NaN still propagate NaN via Cody-Waite.
    if const { P::POLICY.precision.gt(PrecisionPolicy::Average) && !PI }
        && (P::POLICY.avoid_branching || is_large.any())
    {
        let is_large = is_large & xa.is_finite();

        let (x_ph, x_lo_ph, q_ph) = payne_hanek_reduction::<P, V>(&xa);

        x = is_large.select(x_ph, x);
        x_lo = x_lo_ph.zz(is_large); // zero out x_lo when not using Payne-Hanek
        q = is_large.select(q_ph, q);
    }

    (x, x_lo, q)
}

#[inline(always)]
fn sin_cos_f_internal<P: Policy, V: FloatVectorWithBits<Element = f32>, const PI: bool, const SINGLE: bool>(
    xx: V,
) -> (V, V) {
    if const { SINGLE && P::POLICY.precision.le(PrecisionPolicy::Worst) } {
        // Max error about 0.00092, avg error about 0.00053
        // https://stackoverflow.com/a/28050328/2083075
        // the actual instruction count isn't that much better,
        // but it avoids integer conversions and branches
        #[inline(always)] #[rustfmt::skip]
        fn inner<V: FloatVector<Element = f32>>(mut x: V) -> V {
            // rearrange for FMA, no chance of overflow since x is (-0.5, 0.5) here
            //x *= V::splat(16.0) * (x.abs() - V::splat(0.5));
            x *= x.abs().mul_sube(
                crate::const_splat!(f32: 16.0),
                crate::const_splat!(f32: 8.0),
            );

            // https://stackoverflow.com/questions/18662261/#comment138971102_28050328
            // increases average error but decreases max error
            let p = crate::const_splat!(f32: 0.22400815333595678); // original P = 0.225

            x.mul_adde(x.abs().mul_sube(p, p), x)
        }

        let xx = xx.flush_denormals::<P>();

        // scaling factor
        let m = if PI {
            V::HALF // (1/pi) / 2 * pi = 0.5
        } else {
            crate::const_splat!(f32: FRAC_1_PI / 2.0)
        };

        return if const { matches!(V::HAS_NATIVE_FMA, tribool::True) && V::ISA.has_instruction_level_parallelism() } {
            // if FMA is available, we can improve ILP by doing product with m in parallel
            (
                inner::<V>(xx.mul_sub(m, V::HALF) - (xx * m).floor()), // sine
                inner::<V>(xx.mul_sub(m, V::FRAC_1_4) - xx.mul_add(m, V::FRAC_1_4).floor()), // cosine
            )
        } else {
            let x = m * xx;

            (
                inner::<V>((x - V::HALF) - x.floor()),                     // sine
                inner::<V>((x - V::FRAC_1_4) - (x + V::FRAC_1_4).floor()), // cosine
            )
        };
    }

    let xa = xx.abs().flush_denormals::<P>();

    let (x, x_lo, q) = trig_range_reduction::<P, V, PI>(xa);

    // Taylor expansion of sin and cos, valid for -pi/4 <= x <= pi/4
    let x2 = x * x;
    let mut x0 = x;

    if const { P::POLICY.precision.ge(PrecisionPolicy::Best) } {
        x0 += x_lo;
    }

    #[rustfmt::skip]
    let s = x2.poly_rev_p::<P, _>(&[
        -1.9515295891E-4,
        8.3321608736E-3,
        -1.6666654611E-1,
    ])
    .mul_adde(x2 * x, x0);

    #[rustfmt::skip]
    let mut c = x2.poly_rev_p::<P, _>(&[
        2.443315711809948E-5,
        -1.388731625493765E-3,
        4.166664568298827E-2,
    ])
    .mul_adde(x2 * x2, x2.nmul_adde(V::HALF, V::ONE));

    if const { P::POLICY.precision.ge(PrecisionPolicy::Best) } {
        c = x.nmul_adde(x_lo, c);
    }

    let swap = (q & V::Bits::ONE).cmp_ne(V::Bits::ZERO);

    let sin1 = swap.select(c, s);
    let cos1 = swap.select(s, c);

    let signcos = V::from_bits((q + V::Bits::ONE).shri::<1>().shli::<31>());

    if const { PI && is_reference::<P>() } {
        // IEEE 754-2019 zero signs, as `pd.rs`: `sinPi(n)` takes `x`'s sign, `cosPi(n + 1/2)`
        // is `+0`. Quadrant sign, a strict `+ 0` to clear any `-0`, then `x`'s sign.
        let sin = sin1
            .mul_sign(V::from_bits(q.shli::<30>()))
            .two_sum(V::ZERO)
            .0
            .mul_sign(xx);
        let cos = (cos1 ^ signcos).two_sum(V::ZERO).0;
        return (sin, cos);
    }

    let signsin = V::from_bits(q.shli::<30>()) ^ xx;

    (sin1.mul_sign(signsin), cos1 ^ signcos)
}

#[inline(always)]
fn asin_f_internal<P: Policy, V: FloatVectorWithBits<Element = f32>, const ACOS: bool>(x: V) -> V {
    let xa = x.abs().flush_denormals::<P>();

    if const { P::POLICY.precision.le(PrecisionPolicy::Medium) } {
        /* Based on http://www.pouet.net/topic.php?which=9132&page=2
         * 85% accurate (ULP 0)
         * Examined 2130706434 values of acos:
         *   15.2000597 avg ULP diff, 4492 max ULP, 4.51803e-05 max error // without "denormal crush"
         * Examined 2130706434 values of acos:
         *   15.2007108 avg ULP diff, 4492 max ULP, 4.51803e-05 max error // with "denormal crush"
         */
        let m = xa.min(V::ONE); // clamp

        let a0 = (V::ONE - m).sqrt();
        let a1 = m.poly_rev_p::<P, _>(&[-0.02164095, 0.077980478, -0.213300989, FRAC_PI_2]);

        if ACOS {
            if const { matches!(V::HAS_NATIVE_FMA, tribool::True) && V::ISA.has_instruction_level_parallelism() } {
                // if FMA is available we can at least exploit instruction-level parallelism
                return x.select_negative(a0.nmul_add(a1, V::PI), a0 * a1);
            }

            let a = a0 * a1;
            return x.select_negative(V::PI - a, a);
        } else {
            // Max error is 4.51133e-05 (ULPS are higher because we are consistently off by a little amount).
            return a0.nmul_adde(a1, V::FRAC_PI_2).copysign(x);
        }
    }

    let is_big = xa.cmp_gt(V::HALF);

    // TODO: Branch to avoid sqrt?
    let x1 = V::HALF * (V::ONE - xa);
    let x3 = is_big.select(x1, xa * xa);
    let x4 = is_big.select(x1.sqrt(), xa);

    #[rustfmt::skip]
    let z = x3.poly_rev_p::<P, _>(&[
        4.2163199048E-2,
        2.4181311049E-2,
        4.5470025998E-2,
        7.4953002686E-2,
        1.6666752422E-1,
    ])
    .mul_adde(x3 * x4, x4);

    let z1 = z + z;

    if ACOS {
        let z1 = x.select_negative(V::PI - z1, z1);
        let z2 = V::FRAC_PI_2 - z.mul_sign(x);

        is_big.select(z1, z2)
    } else {
        let z1 = V::FRAC_PI_2 - z1;

        is_big.select(z1, z).mul_sign(x)
    }
}

/// `powf`'s mantissa log at `Best`: fdlibm's `atanh` core, in log2, as two words.
///
/// Returns `(l2, l2_lo, ef)` with `log2(x1) = ef + l2 + l2_lo`. `x1` is positive,
/// finite and normal. Same reduction and words as the f64 twin in `pd.rs`, which
/// carries the derivation and the source citation (`libm` 0.2.15 `src/math/pow.rs`,
/// fdlibm e_pow.c). The differences here are the f32 constants and a 4-term `r`:
/// `r = s^4 (L1 + L2 s^2 + L3 s^2^2 + L4 s^2^3)` with `L_k = 3/(2k+3)` (the series of
/// `3 atanh(s)/s - 3 - s^2`), dropping the rest at 4.2e-9 relative to `r`, which
/// weighs `s^4/3 < 3.5e-5` of the log. fdlibm's f32 `L1..L4` are the same numbers.
/// Constants from mpmath.
#[inline(always)]
fn pow_log2_atanh_f<P: Policy, V: FloatVectorWithBits<Element = f32>, const NATURAL: bool>(x1: V) -> (V, V, V) {
    let m = fraction2::<V>(x1);
    let m = m + m; // [1, 2)
    let mut ef = V::cast_from(exponent::<V>(x1));

    let upper = m.cmp_ge(crate::const_splat!(f32: 1.7320508)); // sqrt(3)
    let m = upper.select(m * V::HALF, m);
    ef = ef.add_c(upper, V::ONE);
    let big = m.cmp_ge(crate::const_splat!(f32: 1.2247449)); // sqrt(3/2)
    let bp = big.select(crate::const_splat!(f32: 1.5), V::ONE);

    let num = m - bp; // exact: bp is within a factor of two of m

    // Fast2Sum is exact with the larger exponent first: `m` is never a binade above `bp`.
    let (den, den_lo) = bp.fast_two_sum(m);

    // One division: `s = num / den` within an ulp or two, the rest carried in `s_lo`.
    let rden = V::ONE / den;
    let s = num * rden;
    let (p, p_lo) = s.two_prod(den);
    // `num - p` first (exact by Sterbenz), every join strict, the last included: see `pd.rs`.
    let s_r = num.two_diff(p).0.two_diff(p_lo).0;
    let s_lo = s_r.two_diff(s * den_lo).0 * rden;
    let (s2, s2_lo) = s.two_square();
    let s2_lo = (s + s).mul_adde(s_lo, s2_lo);

    let r = (s2 * s2) * s2.poly_rev_p::<P, _>(&[0.27272728, 0.33333334, 0.42857143, 0.6]);

    // t = 3 + s^2 + r as two words, by two Fast2Sums (`3 >= s^2 >= r`). The bare fdlibm
    // spelling folds away under `algebraic-scalar`. See `pd.rs`.
    let three: V = crate::const_splat!(f32: 3.0);
    let (u3, u3_lo) = three.fast_two_sum(s2);
    let (t_h, t_e) = u3.fast_two_sum(r);
    let t_l = u3_lo.two_sum(t_e).0.two_sum(s2_lo).0;

    // u + v = s * t.
    let (u, u_lo) = s.two_prod(t_h);
    let v = s_lo.mul_adde(t_h, s.mul_adde(t_l, u_lo));
    let (p_h, p_l) = u.fast_two_sum(v);

    // The `ef = -1`, `m > 1` cancellation fold from `pd.rs`.
    let fold = ef.cmp_eq(crate::const_splat!(f32: -1.0));
    ef = ef.add_c(fold, V::ONE);

    macro_rules! dp {
        ($big:expr, $big_fold:expr, $fold:expr) => {
            fold.select(big.select($big_fold, $fold), big.select($big, V::ZERO))
        };
    }

    let (a_h, a_l, dp_h, dp_l) = if const { NATURAL } {
        // Natural: `ln m = ln bp + 2s + (2/3) s (s^2 + r)`, `2s` exact as two words, the
        // rest `s^3`-sized, plus `ln(3/2)` as two words (mpmath), `ln(3/4)` /
        // `-ln 2` on the folded lanes. See `pd.rs`.
        let q = (s * (s2 + r)) * crate::const_splat!(f32: 2.0 / 3.0);
        let (a_h, a_l) = (s + s).fast_two_sum(q + (s_lo + s_lo));
        let _ = (p_h, p_l);
        (
            a_h,
            a_l,
            dp!(
                crate::const_splat!(f32: 0.40546510),
                crate::const_splat!(f32: -0.28768209),
                crate::const_splat!(f32: -0.6931472)
            ),
            dp!(
                crate::const_splat!(f32: 1.1872889e-8),
                crate::const_splat!(f32: 1.3777544e-8),
                crate::const_splat!(f32: 1.9046542e-9)
            ),
        )
    } else {
        // Times 2/(3 ln 2), as two words: `log2(m) = log2(bp) + (2/(3 ln2)) s (3 + s^2 + r)`,
        // plus log2(3/2) as two words on the lanes that took the 3/2 centre, `log2(3/4)` /
        // `-1` on the folded lanes.
        let c_h: V = crate::const_splat!(f32: 0.9617967);
        let c_l: V = crate::const_splat!(f32: -7.0284618e-9);
        let (a_h, a_l) = p_h.two_prod(c_h);
        let a_l = p_l.mul_adde(c_h, p_h.mul_adde(c_l, a_l));
        (
            a_h,
            a_l,
            dp!(
                crate::const_splat!(f32: 0.5849625),
                crate::const_splat!(f32: -0.41503751),
                crate::const_splat!(f32: -1.0)
            ),
            dp!(
                crate::const_splat!(f32: 1.3500392e-8),
                crate::const_splat!(f32: 1.3500392e-8),
                V::ZERO
            ),
        )
    };

    // Fast2Sum: `|dp_h|` is 0.585 / 0.415 / 1 (0.405 / 0.288 / 0.693) or zero, `|a_h|`
    // at most 0.29 (0.2).
    let (l2, e) = dp_h.fast_two_sum(a_h);
    let l2_lo = e.two_sum(a_l).0.two_sum(dp_l).0; // strict: see `pd.rs`

    (l2, l2_lo, ef)
}

/// `powf`'s two-word mantissa log at `Average`: the Agner form `x - x^2/2 + x^3 P(x)`
/// around two centres, 1 and 4/3, so `|x| <= 0.2` instead of 0.414.
///
/// `powf` multiplies the log by `y`, so what matters is the rounding of `x^3 P(x)`, which
/// the smaller range shrinks about fourfold relative to the log, and a shorter
/// polynomial pays for the second centre. The 4/3 centre is chosen because its reduction
/// is exact with plain operations: `x = (m - 1) - m/4` (`m/4` is exact, and both
/// subtractions are exact since `x` needs at most 23 bits), so neither FMA nor a division
/// is involved. `ln(4/3)` rides as two words (mpmath).
///
/// `P` from `python/remez`: `--expr "(log1p(x)-x+x**2/2)/x**3 if x else mpf(1)/3"
/// --interval -0.2 0.2 --scale-expr "log1p(x)/x**3 if x else mpf(10)**30" --degree 6
/// --format f32 --strategy polish --score-as-evaluated`.
#[inline(always)]
fn pow_log2_two_centre_f<P: Policy, V: FloatVectorWithBits<Element = f32>, const NATURAL: bool>(x1: V) -> (V, V, V) {
    // `m` in [0.8, 1.6): the lanes below 0.8 are doubled into [1, 1.6).
    let m = fraction2::<V>(x1);
    let keep = m.cmp_ge(crate::const_splat!(f32: 0.8));
    let m = m.add_c(!keep, m);
    let ef = V::cast_from(exponent::<V>(x1)).add_c(keep, V::ONE);

    // Centre 4/3 from 1.125 up: `x = 0.75 m - 1` in [-0.156, 0.2], else `m - 1` in [-0.2, 0.125].
    let centre = m.cmp_ge(crate::const_splat!(f32: 1.125));
    let x = (m - V::ONE) - m.mul_z(centre, crate::const_splat!(f32: 0.25));

    let lg1 = x.poly_rev_p::<P, _>(&[
        0.121815264,
        -0.1337668,
        0.14246005,
        -0.16643561,
        0.20000537,
        -0.2500018,
        0.3333333,
    ]);

    let (x2, x2_lo) = x.two_square();
    let lg1 = lg1 * (x2 * x);

    // Two words as in `pow_log2_agner_f`, every join strict.
    let lg = V::HALF.nmul_adde(x2, x).two_sum(lg1).0;
    let x2err = V::HALF * x2_lo;
    let lgerr = V::HALF.mul_adde(x2, lg.two_diff(x).0).two_diff(lg1).0;
    let lg_lo = -lgerr.two_sum(x2err).0;

    // Plus `ln(4/3)` on the centre lanes. Fast2Sum: `ln(4/3) = 0.288 >= |lg| <= 0.183`,
    // and a zero first operand is exact too.
    let ln43_h: V = crate::const_splat!(f32: 0.2876821);
    let ln43_l: V = crate::const_splat!(f32: -1.37775436e-8);
    let c_h = ln43_h.zz(centre);
    let c_l = ln43_l.zz(centre);
    let (lg, e) = c_h.fast_two_sum(lg);
    let lg_lo = e.two_sum(lg_lo).0.two_sum(c_l).0;

    if const { NATURAL } {
        return (lg, lg_lo, ef);
    }

    // (lg + lg_lo) * log2(e) as two words.
    let c_h: V = crate::const_splat!(f32: 1.442695);
    let c_l: V = crate::const_splat!(f32: 1.925963e-8);
    let (l2, l2_lo) = lg.two_prod(c_h);
    let l2_lo = lg.mul_adde(c_l, lg_lo.mul_adde(c_h, l2_lo));

    (l2, l2_lo, ef)
}

/// `powf`'s mantissa log below `Best`: Agner Fog's polynomial around 1 on
/// `[sqrt(2)/2, sqrt(2))`, in log2.
///
/// Returns `(l2, l2_lo, ef)` with `log2(x1) = ef + l2 + l2_lo`. Above `Medium` the
/// log's two rounding errors (the `x^2/2` product and the additions) are recovered
/// and ride `l2_lo` through the two-word conversion. At and below `Medium` `l2_lo`
/// is zero and the conversion is one multiply. The residuals are strict error-free
/// transformations, not estimating FMAs: without a hardware FMA `mul_sube` rounds
/// twice and the "residual" is noise (31 ulp on the scalar backend without `+fma`).
#[inline(always)]
fn pow_log2_agner_f<P: Policy, V: FloatVectorWithBits<Element = f32>, const TWO_WORD: bool, const NATURAL: bool>(
    x1: V,
) -> (V, V, V) {
    if const { TWO_WORD && P::POLICY.precision.gt(PrecisionPolicy::Medium) } {
        return pow_log2_two_centre_f::<P, V, NATURAL>(x1);
    }

    let mut x = fraction2::<V>(x1);

    let blend = x.cmp_gt(crate::const_splat!(f32: SQRT_2 * 0.5));

    // reduce range of x = +/- sqrt(2)/2
    x.add_assign_c(!blend, x); // conditional assign, only if blend is false
    x -= V::ONE;

    let ef = V::cast_from(exponent::<V>(x1)).add_c(blend, V::ONE);

    let mut lg1 = x.poly_rev_p::<P, _>(&[
        7.0376836292E-2,
        -1.1514610310E-1,
        1.1676998740E-1,
        -1.2420140846E-1,
        1.4249322787E-1,
        -1.6668057665E-1,
        2.0000714765E-1,
        -2.4999993993E-1,
        3.3333331174E-1,
    ]);

    let (x2, x2_lo) = x.two_square();
    lg1 *= x2 * x;

    // lg = (x - 0.5 * x2) + lg1. A strict add: `lgerr` below recovers this rounding from
    // `lg - x`, which `algebraic-scalar` could otherwise re-bracket as `(t - x) + lg1`, a
    // value that never contains it.
    let lg = V::HALF.nmul_adde(x2, x).two_sum(lg1).0;

    // One word at `Medium` and below, or whenever the caller wants one (a plain log,
    // whose answer is one word: the two-word tail below is `powf`'s, which multiplies
    // the log by `y`, and adds substantial latency to `logarithm`).
    if const { !TWO_WORD || P::POLICY.precision.le(PrecisionPolicy::Medium) } {
        return (
            if const { NATURAL } {
                lg
            } else {
                lg.scale(FloatConsts::LOG2_E)
            },
            V::ZERO,
            ef,
        );
    }

    // rounding error in 0.5*x*x, then in the additions and subtractions. Every join strict:
    // an algebraic subtract or add can fold back through `lg`'s strict add, and
    // `((t + lg1) - x + 0.5 x2) - lg1` is algebraically the rounding it exists to measure.
    let x2err = V::HALF * x2_lo;
    let lgerr = V::HALF.mul_adde(x2, lg.two_diff(x).0).two_diff(lg1).0; // ((lg - x) + 0.5 * x2) - lg1
    let lg_lo = -lgerr.two_sum(x2err).0;

    if const { NATURAL } {
        return (lg, lg_lo, ef);
    }

    // (lg + lg_lo) * log2(e) as two words.
    let c_h: V = crate::const_splat!(f32: 1.442695);
    let c_l: V = crate::const_splat!(f32: 1.925963e-8);
    let (l2, l2_lo) = lg.two_prod(c_h);
    let l2_lo = lg.mul_adde(c_l, lg_lo.mul_adde(c_h, l2_lo));

    (l2, l2_lo, ef)
}

/// `P(r)` of `e^r - 1 = r + r^2 P(r)`, the coefficients by tier. `Worst`: a near-minimax
/// linear `P`. `Medium`/`Average`: minimax, one term shorter than Taylor for the same
/// accuracy in plain evaluation. `Best` keeps Taylor (`1 / k!`, `k = 7..2`): its
/// compensated evaluation leaves the truncation error, where Taylor is already tiny.
#[inline(always)]
fn exp_poly_f<V: FloatVectorWithBits<Element = f32>, P: Policy>(r: V) -> V {
    if const { P::POLICY.precision.eq(PrecisionPolicy::Worst) } {
        r.poly_rev_p::<P, _>(&[0.16741898655891418, 0.503764808177948])
    } else if const { P::POLICY.precision.le(PrecisionPolicy::Average) } {
        // From `python/remez`:
        //   --expr "(expm1(x)-x)/x**2 if x else mpf(1)/2" --interval -0.3467 0.3467
        //   --scale-expr "exp(x)/x**2 if x else mpf(10)**30" --degree 4 --format f32
        //   --strategy polish --score-as-evaluated
        r.poly_rev_p::<P, _>(&[0.001383042, 0.008368566, 0.041668165, 0.16666521, 0.49999994])
    } else {
        r.poly_rev_p::<P, _>(&[
            0.00019841270113829523,
            0.0013888889225199819,
            0.008333333767950535,
            0.0416666679084301,
            0.1666666716337204,
            0.5,
        ])
    }
}

/// `2^(f + f_lo)` for `|f| <= 1/2`, or `e^(f + f_lo)` for `|f| <= ln2 / 2` when the kind's
/// fraction is natural, as `(z, zm1, h, lo)`. See the float64 twin `pow2_frac_d` in
/// `pd.rs` for the shape. Above `Worst`, the log2 series is Taylor to degree 7 with
/// `c0 = 1` (`ln2^k / k!`, where rounding `c1 = ln 2` costs a negligible 2^-25 relative
/// times `|f| <= 1/2`), and the natural one is [`exp_poly_f`]. At `Worst` a near-minimax
/// cubic with `c0 = 1` held exact (mpmath `chebyfit` of `(b^f - 1) / f`, 2.0e-4 relative
/// on the interval where the Taylor cubic is 7.9e-4 at the ends). All constants mpmath.
#[inline(always)]
fn pow2_frac_f<V: FloatVectorWithBits<Element = f32>, P: Policy, K: PowerKind, const M1: bool>(
    f: V,
    f_lo: V,
) -> (V, V, V, V) {
    // The 1 inside the plain log2 polynomial, not a separate multiply-add: the evaluation
    // policy's scheme is chosen over the whole coefficient list (a separate multiply-add
    // reads 1.63 against 1.11 ulp at `Average`).
    if const { K::NATURAL } {
        // `e^r - 1 = r + r^2 P(r)`: the leading term exact. The reconstruction fuses the 1
        // into the scale.
        if const { P::POLICY.precision.ge(PrecisionPolicy::Best) } {
            // `f + s`, `s = f_lo + r^2 P(r)`, `r = f + f_lo` rounded only inside the
            // quadratic term, and `1 + f = h + e1` exactly. See `pd.rs`.
            let r = f + f_lo;
            let s = exp_poly_f::<V, P>(r).mul_adde(r * r, f_lo);
            let zm1 = f + s;
            let (h, e1) = V::ONE.fast_two_sum(f);
            return (zm1 + V::ONE, zm1, h, s + e1);
        }

        // One word below `Best`: the f32 reductions hand no low word on there (the extra
        // operations cost more than they buy), so `r` folds to `f` at `Average`.
        let r = if const { P::POLICY.precision.gt(PrecisionPolicy::Medium) } {
            f + f_lo
        } else {
            f
        };
        let zm1 = exp_poly_f::<V, P>(r).mul_adde(r * r, r);
        return (zm1 + V::ONE, zm1, V::ONE, zm1);
    }

    if const { P::POLICY.precision.eq(PrecisionPolicy::Worst) } {
        if const { M1 } {
            let zm1 = f.poly_rev_p::<P, _>(&[0.0557546503841877, 0.24203532934188843, 0.6931471824645996]) * f;
            (zm1 + V::ONE, zm1, V::ONE, zm1)
        } else {
            (
                f.poly_rev_p::<P, _>(&[0.0557546503841877, 0.24203532934188843, 0.6931471824645996, 1.0]),
                V::ZERO,
                V::ONE,
                V::ZERO,
            )
        }
    } else {
        // `2^f - 1 = f P(f)`.
        let p = f.poly_rev_p::<P, _>(&[
            1.5252733646775596e-05,
            0.0001540352968731895,
            0.0013333557872101665,
            0.009618128649890423,
            0.05550410971045494,
            0.24022650718688965,
            0.6931471824645996,
        ]);

        // The power kinds' low word, as in `pd.rs`: `zm1 = f P(f) + c 2^f`,
        // `c = f_lo ln 2`, rounded once before the 1 goes on, where the 1 would not be the
        // last addition (Estrin) or for `M1`. Base 2 has no low word.
        if const {
            P::POLICY.precision.gt(PrecisionPolicy::Medium)
                && !matches!(K::KIND, PowerBaseKind::Fixed)
                && (M1 || P::POLICY.precision.eq(PrecisionPolicy::Average))
        } {
            let c = f_lo * V::LN_2;
            let zm1 = p.mul_adde(f, c.mul_adde(p * f, c));
            return (zm1 + V::ONE, zm1, V::ONE, zm1);
        }

        // `Best`'s Horner adds the 1 last, exactly inside the FMA: round `f + f_lo` once.
        let f = if const { P::POLICY.precision.gt(PrecisionPolicy::Medium) && !matches!(K::KIND, PowerBaseKind::Fixed) }
        {
            f + f_lo
        } else {
            f
        };

        if const { M1 } {
            let zm1 = p * f;
            return (zm1 + V::ONE, zm1, V::ONE, zm1);
        }

        let z = f.poly_rev_p::<P, _>(&[
            1.5252733646775596e-05,
            0.0001540352968731895,
            0.0013333557872101665,
            0.009618128649890423,
            0.05550410971045494,
            0.24022650718688965,
            0.6931471824645996,
            1.0,
        ]);
        (z, V::ZERO, V::ONE, V::ZERO)
    }
}

/// The f32 twin of `pd.rs`'s `log_words_d`: `(x0, l2, l2_lo, ef)`. `TWO_WORD` off
/// makes the `Average` arm one word.
#[inline(always)]
fn log_words_f<V, P, const ONE_PLUS: bool, const TWO_WORD: bool, const NATURAL: bool>(x: V) -> (V, V, V, V)
where
    V: FloatVectorWithBits<Element = f32>,
    P: Policy,
{
    let (x0, x_lo) = if const { ONE_PLUS } {
        V::ONE.two_sum(x)
    } else {
        (x, V::ZERO)
    };

    // A subnormal base has no exponent field to split, so `fraction2`/`exponent`
    // cannot reduce it and the kernel returns garbage: `powf(1.375e-39, -1.33e-16)`
    // would give `inf` where the answer is 1.0. That only matters when denormals are
    // preserved, since the default flushes them (the call below). Same fix as
    // `ln_f_internal`: lift into the normal range by 2^25, then subtract those 25 powers
    // of two from `ef` with one masked subtract.
    let mut x1 = x0.abs().flush_denormals::<P>();

    let mut lifted = GenericMask::FALSY;

    if const { matches!(P::POLICY.denormal_behavior, DenormalBehavior::Preserve) } {
        lifted = x1.is_subnormal();
        x1 = x1.mul_c(lifted, crate::const_splat!(f32: hexf::hexf32!("0x1.0p25")));
    }

    // `log2(x1) = ef + l2 + l2_lo`: the mantissa's log2 as two words (one word
    // below `Average`, where `l2_lo` is zero and folds away).
    let (mut l2, mut l2_lo, mut ef) = if const { P::POLICY.precision.ge(PrecisionPolicy::Best) } {
        pow_log2_atanh_f::<P, V, NATURAL>(x1)
    } else {
        pow_log2_agner_f::<P, V, TWO_WORD, NATURAL>(x1)
    };

    if const { ONE_PLUS } {
        // log2(hi + lo) = log2(hi) + lo / (hi ln 2) to first order. See `pd.rs`.
        let corr = x_lo.mul_sign(x0) / x0.abs();
        let corr = if const { NATURAL } {
            corr
        } else {
            corr.scale(FloatConsts::LOG2_E)
        };
        if const { P::POLICY.precision.gt(PrecisionPolicy::Medium) } {
            l2_lo = l2_lo.two_sum(corr).0; // strict: `l2_lo` is a residual chain
        } else {
            l2 += corr;
        }
    }

    if const { matches!(P::POLICY.denormal_behavior, DenormalBehavior::Preserve) } {
        ef = ef.sub_c(lifted, crate::const_splat!(f32: 25.0));
    }

    (x0, l2, l2_lo, ef)
}

/// The f32 twin of `pd.rs`'s `log_reduce_d`.
#[inline(always)]
fn log_reduce_f<V, P, const ONE_PLUS: bool, const NATURAL: bool>(x: V) -> (V, V)
where
    V: FloatVectorWithBits<Element = f32>,
    P: Policy,
{
    // The backend's native log as a zero-exponent fraction in the base's unit. The
    // one-word `1 + x` is the price of `ONE_PLUS` here.
    if const {
        !is_reference::<P>()
            && P::POLICY.use_native.ge(UseNative::Transcendentals)
            && V::NATIVE_CAP.has(NativeCapability::LOG2)
    } {
        let x1 = if const { ONE_PLUS } { x + V::ONE } else { x };
        let f = if const { !NATURAL } {
            unsafe { x1.native_log2::<P>() }
        } else if const { V::NATIVE_CAP.has(NativeCapability::LN) } {
            unsafe { x1.native_ln::<P>() }
        } else {
            (unsafe { x1.native_log2::<P>() }) * V::LN_2
        };
        return (V::ZERO, f);
    }

    if const { is_reference::<P>() } {
        let l = if const { ONE_PLUS } {
            map1(x, libm::log1pf)
        } else {
            map1(x, libm::logf)
        };
        let l2 = l.scale(FloatConsts::LOG2_E);
        let k = l2.round();
        let f = if const { NATURAL } {
            k.nmul_adde(V::LN_2, l)
        } else {
            l2 - k
        };
        return (k, l.is_finite().select(f, V::ZERO));
    }

    // `Worst`: `fasterlog2`, the bit pattern as a line (fastapprox, as the shipped
    // `Worst` `ln`): `bits * 2^-23 - 126.94269504`, at most ~0.06 absolute. No special
    // cases. `k` is zero and the value rides `f`.
    if const { P::POLICY.precision.eq(PrecisionPolicy::Worst) } {
        let x1 = if const { ONE_PLUS } { x + V::ONE } else { x };
        let l = V::cast_from(V::SignedBits::from_bits(x1)).mul_sube(
            crate::const_splat!(f32: 1.1920928955078125e-7),
            crate::const_splat!(f32: 126.94269504),
        );
        return (V::ZERO, if const { NATURAL } { l * V::LN_2 } else { l });
    }

    // `Medium`: the shipped `Medium` `ln`'s degree-5 `log1p` on `[-1/3, 1/3]`
    // (https://stackoverflow.com/a/39822314/2083075, 9.45e-5 relative), the integer
    // part off the bits and the fraction rescaled to log2.
    if const { P::POLICY.precision.eq(PrecisionPolicy::Medium) } {
        let x1 = if const { ONE_PLUS } { x + V::ONE } else { x };

        let a = V::SignedBits::from_bits(x1);
        let e = (a - V::SignedBits::splat(0x3f2aaaab)) & V::SignedBits::splat(0xff800000u32 as i32);
        let i = V::cast_from(e) * crate::const_splat!(f32: 1.19209290e-7);
        let f = V::from_bits(a - e) - V::ONE;

        let s = f * f;
        let r = f.mul_adde(
            crate::const_splat!(f32: 0.230836749),
            crate::const_splat!(f32: -0.279208571),
        );
        let t = f.mul_adde(
            crate::const_splat!(f32: 0.331826031),
            crate::const_splat!(f32: -0.498910338),
        );
        let r = r.mul_adde(s, t).mul_adde(s, f);

        let (mut k, mut f) = (
            i,
            if const { NATURAL } {
                r
            } else {
                r.scale(FloatConsts::LOG2_E)
            },
        );

        if const { P::POLICY.check_overflow } {
            // The bit trick returns garbage outside (0, inf), so patch the edges.
            let zero = x1.cmp_eq(V::ZERO);
            let bad = x1.cmp_lt(V::ZERO) | x1.is_nan();
            let inf = x1.cmp_eq(<V as FloatVector>::INFINITY);
            k = zero.select(<V as FloatVector>::NEG_INFINITY, k);
            k = inf.select(<V as FloatVector>::INFINITY, k);
            k = bad.select(V::NAN, k);
            f = (zero | bad | inf).select(V::ZERO, f);
        }

        return (k, f);
    }

    // Two words above `Average` only, see `pd.rs`.
    let (x0, l2, l2_lo, ef) = if const { P::POLICY.precision.gt(PrecisionPolicy::Average) } {
        log_words_f::<V, P, ONE_PLUS, true, NATURAL>(x)
    } else {
        log_words_f::<V, P, ONE_PLUS, false, NATURAL>(x)
    };

    log_special_cases_f::<V, P>(x0, ef, l2 + l2_lo)
}

/// The log's special cases on `(k, f)`, behind a branch the common case skips (as the
/// shipped `ln`'s fixup): `0 -> -inf`, negative or NaN `-> NaN`, `inf -> inf`, `f` zero
/// there. Nothing under a policy without `check_overflow`.
#[inline(always)]
fn log_special_cases_f<V: FloatVectorWithBits<Element = f32>, P: Policy>(x0: V, k: V, f: V) -> (V, V) {
    if const { !P::POLICY.check_overflow } {
        return (k, f);
    }

    // The core flushed its operand under a flushing policy, and the zero rule follows it.
    let x0 = x0.flush_denormals::<P>();
    // Every special case is `!(0 < x0 < inf)`: one compare pair, one `any`.
    let special = !(x0.cmp_gt(V::ZERO) & x0.cmp_lt(<V as FloatVector>::INFINITY));

    if const { P::POLICY.avoid_branching } || crate::unlikely(special.any()) {
        let zero = x0.cmp_eq(V::ZERO);
        let inf = x0.cmp_eq(<V as FloatVector>::INFINITY);
        let k = zero.select(<V as FloatVector>::NEG_INFINITY, k);
        let k = inf.select(<V as FloatVector>::INFINITY, k);
        let k = (special & !zero & !inf).select(V::NAN, k);
        return (k, special.select(V::ZERO, f));
    }

    (k, f)
}

/// `x^y = 2^k 2^f` for float32 (`(1 + x)^y` with `ONE_PLUS`): the reduction. Two words
/// above `Medium` (`Best` takes fdlibm's `atanh` log core, `Average` Agner's polynomial
/// with its residuals), one word at `Medium` and below. Returns `(k, f, f_lo)`,
/// `|f| <= 1/2`, `f_lo` the tail (`-0.0` at `Medium` and below): the
/// `SpecializedTranscendentalMath::pow_reduce` override. See the float64 twin
/// `pow_reduce_d` in `pd.rs`.
#[inline(always)]
fn pow_reduce_f<V, P, const ONE_PLUS: bool>(x: V, y: V) -> (V, V, V)
where
    V: FloatVectorWithBits<Element = f32>,
    P: Policy,
{
    let (_, l2, l2_lo, ef) = log_words_f::<V, P, ONE_PLUS, true, false>(x);

    if const { P::POLICY.precision.gt(PrecisionPolicy::Medium) } {
        // One integer extraction, with no two-word `ln 2`
        // constants: the total is assembled from exact products and one Fast2Sum, so
        // `t - e` is exact and the low words carry everything else.
        // `|ly| <= 0.79 |y| <= 0.79 |efy|` whenever `ef != 0`, and Fast2Sum with a
        // zero first operand is exact too, so the ordering holds on every lane.
        let (efy, efy_lo) = ef.two_prod(y);
        let (ly, ly_lo) = l2.two_prod(y);
        let ly_lo = l2_lo.mul_adde(y, ly_lo);

        let (t, t_lo) = efy.fast_two_sum(ly);
        let e = t.round();

        // `t - e` first and strict, the tail a separate low word: see `pd.rs`.
        let tail = t_lo.two_sum(efy_lo).0.two_sum(ly_lo).0;
        (e, t.two_diff(e).0, tail)
    } else {
        // Single-word, the "GPU" `exp2(y * log2(x))` except that the exponent's
        // contribution `ef * y` is folded in by one FMA instead of rounding through
        // `log2(x)` first: `log2(1000) = 9.97` rounded once costs the plain
        // `exp2(log2(x) * y)` composition ten times what the mantissa's log costs.
        // Error is `|y log2 x|` ulps plus the log polynomial's, the tier's contract.
        let mut t = ef.mul_adde(y, l2 * y);

        // The exponent field takes `k` by an integer add, which carries into the sign
        // bit outside `[-127, 127]`. The kernel's range gate repairs that only under
        // `check_overflow`, so the fast policies saturate here instead. Results above
        // 2^127 therefore saturate to exactly 2^127 (`pow(10, 38.3)` is 1.7e38, not
        // 2.0e38): the tier's limitation, see `power_reduced_f`.
        if const { !P::POLICY.check_overflow } {
            t = t.clamp(crate::const_splat!(f32: -127.0), crate::const_splat!(f32: 127.0));
        }

        let e = t.round();

        (e, t - e, <V as FloatVector>::NEG_ZERO)
    }
}

/// `base^y * 2^-shift` for a fixed base (`- 1` with `M1`): the exp family's entry, with
/// the backend's native `exp`/`exp2` at the policy's level. `Transcendentals` takes the
/// plain forms. `M1` as the native value minus one (cancelling near zero) needs `All`.
#[inline(always)]
fn exponential_f<V, P, B, const M1: bool>(y: V, shift: V) -> V
where
    V: FloatVectorWithBits<Element = f32>,
    P: Policy,
    B: Base<f32>,
{
    if const {
        !is_reference::<P>()
            && P::POLICY
                .use_native
                .ge(if M1 { UseNative::All } else { UseNative::Transcendentals })
            && V::NATIVE_CAP.has(NativeCapability::EXP2)
    } {
        let s = pow2n_f::<V>(-shift);
        let r = if const { !B::NATURAL } {
            // Base 2: `y - shift` is the whole argument.
            unsafe { (y - shift).native_exp2::<P>() }
        } else if const { B::LOG_FACTOR == 1.0 && V::NATIVE_CAP.has(NativeCapability::EXP) } {
            (unsafe { y.native_exp::<P>() }) * s
        } else {
            // `log2(base) = log2(e) / log_base(e)`, folded at compile time.
            unsafe {
                y.mul_adde(V::splat(const { core::f32::consts::LOG2_E / B::LOG_FACTOR }), -shift)
                    .native_exp2::<P>()
            }
        };
        return if const { M1 } { r - s } else { r };
    }

    power_f_internal::<V, P, Fixed<B>, M1>(V::ZERO, y, shift)
}

/// `base^y * 2^-shift`, minus one if `M1`, for float32: the whole power family. See the
/// float64 twin `power_d_internal` in `pd.rs` for the design. This one also has a native
/// `powf` at `Average` and below where a backend offers one, and a one-word fused tier
/// (`Medium` and below) on the fast `exp`'s `2^f` polynomial.
#[inline(always)]
fn power_f_internal<V, P, K, const M1: bool>(x: V, y: V, shift: V) -> V
where
    V: FloatVectorWithBits<Element = f32>,
    P: Policy,
    K: PowerBase<f32>,
{
    // `libm` has the plain `powf` and nothing else of this family. The scaled, minus-one and
    // `1 + x` forms composed from it would overflow early or cancel, so they (and any shifted
    // lane, below) take the kernel, which is the most accurate form there is.
    if const { is_reference::<P>() && matches!(K::KIND, PowerBaseKind::Dynamic) && !M1 } && shift.is_all_zero() {
        return map2(x, y, libm::powf);
    }

    // A dynamic base on the backend's native `powf` (or `exp2(y log2 x)` without one),
    // only at `All`: the one-word `1 + x` and the `M1` cancellation are the price.
    if const {
        P::POLICY.use_native.ge(UseNative::All)
            && !matches!(K::KIND, PowerBaseKind::Fixed)
            && V::NATIVE_CAP.has(NativeCapability::EXP2 | NativeCapability::LOG2)
    } {
        let x1 = if const { matches!(K::KIND, PowerBaseKind::OnePlus) } {
            x + V::ONE
        } else {
            x
        };
        let s = pow2n_f::<V>(-shift);
        let r = if const { V::NATIVE_CAP.has(NativeCapability::POWF) } {
            (unsafe { x1.native_powf::<P>(y) }) * s
        } else {
            unsafe { y.mul_adde(x1.native_log2::<P>(), -shift).native_exp2::<P>() }
        };
        return if const { M1 } { r - s } else { r };
    }

    let y0 = y;
    let y = y.flush_denormals::<P>();

    // The base as one word, for the special cases, and the reduction `2^k 2^f`. The
    // kind owns both (`OnePlus` forms `1 + x` as two words inside its reduction).
    let x0 = K::base(x);
    let (k, f, f_lo) = K::reduce::<P, V>(x, y);

    let r = power_reduced_f::<V, P, K, M1>(x0, y, k, f, f_lo, shift);

    if const { is_reference::<P>() && matches!(K::KIND, PowerBaseKind::Dynamic) && !M1 } {
        // An unshifted lane is libm's whatever its neighbours hold.
        return shift.cmp_eq(V::ZERO).select(map2(x, y0, libm::powf), r);
    }

    if const { P::POLICY.check_overflow && matches!(K::KIND, PowerBaseKind::OnePlus) } {
        // `x^0 = 1` holds for a NaN `x`, but `compound` is invalid below -1 even at `y = 0`,
        // and `x0` is NaN for both.
        return x.cmp_lt(V::NEG_ONE).select(V::NAN, r);
    }

    r
}

/// The second half of [`power_f_internal`], the f32 twin of `pd.rs`'s `power_reduced_d`.
#[inline(always)]
fn power_reduced_f<V, P, K, const M1: bool>(x0: V, y: V, k: V, f: V, f_lo: V, shift: V) -> V
where
    V: FloatVectorWithBits<Element = f32>,
    P: Policy,
    K: PowerKind,
{
    let zero = V::ZERO;
    let one = V::ONE;

    let x1 = x0.abs();

    // The shift rides the integer part: exact, and `x^y * 2^-shift` is then right
    // where `x^y` alone would have left the format.
    let ee = k - shift;

    // x^0 == 1 for every x, NaN and infinity included, times the shift: `2^-shift`
    // exactly (`exph(0)` is 1/2). Also the `M1` form's unit. Two factors, since the shift
    // may leave the exponent field: a subnormal unit, 0 or inf, never a wrapped sign.
    let (s1, s2) = pow2n_f_safe::<V>((-shift).clamp(crate::const_splat!(f32: -254.0), crate::const_splat!(f32: 254.0)));
    let one_shifted = s1 * s2;

    let (z, zm1, h, lo) = pow2_frac_f::<V, P, K, M1>(f, f_lo);

    // `M1` is `(x^y - 1) * 2^-shift`: `zm1 * 2^-shift` where the unshifted exponent is
    // zero and the result is the plain positive one, `r - 2^-shift` elsewhere. See
    // `pd.rs`.
    // A macro over a free `#[inline(always)]` fn, not a closure. See `pd.rs`.
    macro_rules! finish {
        // `r` may hold a special case's answer, which `zm1` knows nothing about. First, or
        // `special (..)` would match `$r:expr` as a call.
        (special $r:expr) => {
            power_finish_f::<V, K, M1, true>($r, k, zm1, y, one_shifted)
        };
        ($r:expr) => {
            power_finish_f::<V, K, M1, false>($r, k, zm1, y, one_shifted)
        };
    }

    // One scale while every lane's `2^ee` fits the exponent field, which is nearly all
    // real input. A lane with `ee <= -151` is exactly 0 (the result is below half the
    // smallest subnormal), which keeps `-inf`-masked softmax rows on this path. Any
    // other lane, including NaN (it fails both compares), takes the full arm below.
    if const { P::POLICY.precision.gt(PrecisionPolicy::Medium) && !P::POLICY.avoid_branching } {
        let zero_lane = ee.cmp_le(crate::const_splat!(f32: -151.0));
        let fits = ee.abs().cmp_le(crate::const_splat!(f32: 126.0));

        // A runtime base also needs no special case of its own: positive, finite, and
        // not a flushed subnormal. A non-finite `y` already fails `fits` through `ee`.
        let ok = if const { matches!(K::KIND, PowerBaseKind::Fixed) } {
            fits | zero_lane
        } else {
            let positive = if const { matches!(P::POLICY.denormal_behavior, DenormalBehavior::Preserve) } {
                x0.cmp_gt(zero)
            } else {
                x0.cmp_ge(crate::const_splat!(f32: 1.17549435e-38)) // MIN_POSITIVE
            };
            positive & x0.is_finite() & (fits | zero_lane)
        };

        if crate::likely(ok.all()) {
            let n2 = pow2n_f::<V>(ee);

            // In range, `round(z * 2^ee)` equals the two-scale arm's result. With a
            // native FMA the natural fraction takes its 1 from the scale instead,
            // rounding once, which only differs (by being closer) at subnormal results.
            // `Best` splits `z = h + lo` (see `pow2_frac_f`), one rounding with or
            // without FMA since both products are exact.
            let r = if const { K::NATURAL && P::POLICY.precision.ge(PrecisionPolicy::Best) } {
                lo.mul_adde(n2, h.two_prod(n2).0)
            } else if const { K::NATURAL && matches!(V::HAS_NATIVE_FMA, tribool::True) } {
                zm1.mul_adde(n2, n2)
            } else {
                z * n2
            };

            return finish!(r.nz(zero_lane));
        }
    }

    let (mut z, overflow, underflow) = if const { P::POLICY.precision.gt(PrecisionPolicy::Medium) } {
        // Two-scale reconstruction: two halves of `2^ee` each inside the exponent field,
        // so the result reaches the subnormals and the top binade instead of flushing at
        // one field's limits. Past the clamp, `2^127 * 2^127` overflows and
        // `2^-127 * 2^-127` underflows on their own, giving the correct inf and 0.
        let (a, b) = pow2n_f_safe::<V>(ee.clamp(crate::const_splat!(f32: -254.0), crate::const_splat!(f32: 254.0)));
        // A natural fraction arrives as `z - 1` and takes its 1 from the scale, fused.
        // Strict multiplies, so `a * b` is never formed: see `pd.rs`.
        let r = if const { K::NATURAL && P::POLICY.precision.ge(PrecisionPolicy::Best) } {
            lo.mul_adde(a, h.two_prod(a).0).two_prod(b).0
        } else if const { K::NATURAL } {
            zm1.mul_adde(a, a).two_prod(b).0
        } else {
            z.two_prod(a).0.two_prod(b).0
        };
        // Past the field the answer is inf or 0 whatever `z` holds. See `pd.rs`.
        (
            r,
            ee.cmp_gt(crate::const_splat!(f32: 254.0)),
            ee.cmp_lt(crate::const_splat!(f32: -254.0)),
        )
    } else {
        // One scale, saturated at the field's edge: the tier flushes anyway, and an
        // unclamped field wraps into the sign bit when the range gate is compiled out.
        // The masks give the gated policies exact 0 and inf.
        //
        // Known limitation: `k = round(t)` reaches 128 just below overflow, which the
        // clamp turns into 2^127, so the top half-binade (results in [2^127.5, 2^128),
        // `exp(x)` for x in [88.37, 88.72]) comes back HALVED. Accepted at this tier.
        // The fix, if wanted: clamp to 128 and double those lanes, exact (`r + r` of a
        // true overflow is inf). With it, `pow_reduce_f` should clamp `t` at 128 too.
        //
        //     let n2 = pow2n_f::<V>(ee.clamp(crate::const_splat!(f32: -127.0), crate::const_splat!(f32: 127.0)));
        //     let r = ...;
        //     let r = r.add_c(ee.cmp_ge(crate::const_splat!(f32: 128.0)), r);
        let n2 = pow2n_f::<V>(ee.clamp(crate::const_splat!(f32: -127.0), crate::const_splat!(f32: 127.0)));
        let r = if const { K::NATURAL } {
            zm1.mul_adde(n2, n2)
        } else {
            z * n2
        };

        (
            r,
            ee.cmp_ge(crate::const_splat!(f32: 128.0)),
            ee.cmp_le(crate::const_splat!(f32: -127.0)),
        )
    };

    if const { !P::POLICY.check_overflow } {
        // Kept even on the fast path: a non-finite base leaves garbage in the log. A
        // fixed base has no log, and `y == 0` reduces to `2^-shift` exactly on its own.
        if const { matches!(K::KIND, PowerBaseKind::Fixed) } {
            return finish!(z);
        }
        return finish!(y.cmp_eq(zero).select(one_shifted, z));
    }

    // check for special cases
    let xfinite = x0.is_finite();
    let yfinite = y.is_finite();
    let efinite = ee.is_finite();

    // `is_zero_or_subnormal` is right only while denormals are FLUSHED, where a
    // subnormal base really has become zero by this point. Under `Preserve` it would
    // send every subnormal base to the `x == 0` rule below, ignoring the log computed
    // from the lifted base.
    let xzero = if const { matches!(P::POLICY.denormal_behavior, DenormalBehavior::Preserve) } {
        x0.is_zero()
    } else {
        x0.is_zero_or_subnormal()
    };
    // The sign bit, so `pow(-0, odd y)` keeps the minus sign (`pow(-0, -3) = -inf`).
    let xsign = x0.is_negative();

    z = underflow.select(zero, z);
    z = overflow.select(V::INFINITY, z);

    let yzero = y.cmp_eq(zero);
    let yneg = y.cmp_lt(zero);

    let mut yodd = zero;

    // A fixed base is the constant 2: its rules are compiled out, since a compare of
    // two constants does not fold on x86 (see `pd.rs`).
    if const { !matches!(K::KIND, PowerBaseKind::Fixed) } {
        // pow_case_x0
        z = xzero.select(yneg.select(V::INFINITY, yzero.select(one_shifted, zero)), z);

        if xsign.any() {
            let yint = y.cmp_eq(y.round());
            // Parity from `y / 2`, not the float's low bit. See `pd.rs`.
            let yhalf = y * V::HALF;
            yodd = yhalf.cmp_ne(yhalf.round()).select(<V as FloatVector>::NEG_ZERO, zero);

            let z0 = x0.cmp_eq(zero).select(z, V::NAN);
            let z1 = yint.select(z | yodd, z0);

            yodd = yint.select(yodd, zero);

            z = xsign.select(z1, z);
        }
    }

    // x^0 == 1 for every (finite) x. Without this the `not_special` fast return
    // below leaks the log's garbage for a non-finite base at y == 0. Not for a fixed
    // base, where `y == 0` reconstructs to `2^-shift` exactly on its own.
    if const { !matches!(K::KIND, PowerBaseKind::Fixed) } {
        z = yzero.select(one_shifted, z);
    }

    // A fixed base: `y` infinite or NaN makes `ee` the same, so `ee` alone gates.
    let not_special = if const { matches!(K::KIND, PowerBaseKind::Fixed) } {
        efinite
    } else {
        xfinite & yfinite & (efinite | xzero)
    };

    if crate::likely(not_special.all()) {
        return finish!(special z); // fast return
    }

    if const { matches!(K::KIND, PowerBaseKind::Fixed) } {
        // Base 2: `2^+inf` is inf, `2^-inf` is 0, an overflowed `ee` the same, and a NaN
        // `y` propagates. See `pd.rs`.
        let z1 = efinite.select(z, yneg.select(zero, V::INFINITY));
        return finish!(y.is_nan().select(x0 + y, z1));
    }

    // handle special error cases: y infinite
    let z1 = (yfinite & efinite).select(
        z,
        x1.cmp_eq(one)
            .select(one_shifted, (x1.cmp_gt(one) ^ y.is_negative()).select(V::INFINITY, zero)),
    );

    // handle x infinite
    let z1 = xfinite.select(
        z1,
        yzero.select(
            one_shifted,
            yneg.select(
                yodd & z, // 0.0 with the sign of z from above
                // x1 | (x0 & yodd), // get sign of x0 only if y is odd integer
                V::ternlog::<{ crate::ternlog_imm!(A | (B & C)) }>(x1, x0, yodd),
            ),
        ),
    );

    // Propagate NaN, except `pow(NaN, 0) = 1` (C99 / IEEE 754: `x^0 = 1` for
    // every x, and `z1` already holds it). Deliberately NOT the standard's
    // `pow(1, NaN) = 1`: a NaN exponent always propagates here.
    finish!(special (x0.is_nan().bitandnot(yzero) | y.is_nan()).select(x0 + y, z1))
}

/// The `M1` finish of [`power_f_internal`], the f32 twin of `pd.rs`'s `power_finish_d`.
#[inline(always)]
fn power_finish_f<V: FloatVectorWithBits<Element = f32>, K: PowerKind, const M1: bool, const SPECIAL: bool>(
    r: V,
    k: V,
    zm1: V,
    y: V,
    one_shifted: V,
) -> V {
    if const { !M1 } {
        return r;
    }

    let zm1 = if const { matches!(K::KIND, PowerBaseKind::Fixed) } {
        zm1 | (y & <V as FloatVector>::NEG_ZERO)
    } else {
        zm1
    };

    let mut near = k.cmp_eq(V::ZERO) & r.cmp_gt(one_shifted * V::HALF);
    if const { SPECIAL && !matches!(K::KIND, PowerBaseKind::Fixed) } {
        // See `pd.rs`.
        near = near & r.is_finite() & y.cmp_ne(V::ZERO);
    }
    near.select(zm1 * one_shifted, r - one_shifted)
}

#[inline(always)]
fn pow2n_f<V: FloatVectorWithBits<Element = f32>>(n: V) -> V {
    let pow2_23: V = crate::const_splat!(f32: 8388608.0);
    let bias: V = crate::const_splat!(f32: 127.0);

    V::from_bits(V::Bits::from_bits(n + (bias + pow2_23)).shli::<23>())
}

/// Split 2^r into two multiplications so neither one leaves normal range
#[inline(always)]
fn pow2n_f_safe<V: FloatVectorWithBits<Element = f32>>(n: V) -> (V, V) {
    // Split n into two halves, each in [-126, 127]
    let half = n.scale(0.5).floor();
    let other = n - half;
    (pow2n_f(half), pow2n_f(other))
}

#[inline(always)]
fn fraction2<V: FloatVectorWithBits<Element = f32>>(x: V) -> V {
    // set exponent to 0 + bias
    let b = crate::const_splat!(f32: f32::from_bits(0x007FFFFF));
    let c = crate::const_splat!(f32: f32::from_bits(0x3F000000));

    //(x & b) | c
    V::ternlog::<{ crate::ternlog_imm!((A & B) | C) }>(x, b, c)
}

#[inline(always)]
fn exponent<V: FloatVectorWithBits<Element = f32>>(x: V) -> V::SignedBits {
    // shift out sign, extract exp, subtract bias
    V::SignedBits::from_bits((V::Bits::from_bits(x).shli::<1>()).shri::<24>()) - V::SignedBits::splat(0x7F)
}

#[inline(always)]
fn ln_2_internal<P: Policy, V: FloatVectorWithBits<Element = f32>>(x: V) -> V {
    if const { P::POLICY.use_native.ge(UseNative::Transcendentals) && V::NATIVE_CAP.has(NativeCapability::LOG2) } {
        return unsafe { x.native_log2::<P>() };
    }

    if const { P::POLICY.precision.eq(PrecisionPolicy::Worst) } {
        // // https://github.com/nadavrot/fast_log/blob/83bd112c330976c291300eaa214e668f809367ab/src/log_approx.cc#L47
        // return fraction2::<V>(x).poly_p::<P, _>(&[-3.21430967, 6.30371424, -4.42852392, 1.33755322])
        //     + (exponent::<V>(x) + V::SignedBits::ONE).cast();

        // https://github.com/romeric/fastapprox/blob/ccc534400ec3e0f67de4eafb53377334962d9db6/fastapprox/src/fastonebigheader.h#L384
        // between 1e-4 and 1000, avg error: 0.00536, max error 0.0573 at 31.999878
        return V::cast_from(V::SignedBits::from_bits(x)).mul_sube(
            crate::const_splat!(f32: 1.1920928955078125e-7),
            crate::const_splat!(f32: 126.94269504),
        );
    }

    ln_f_internal::<P, V, false>(x).scale(FloatConsts::LOG2_E)
}

#[inline(always)]
fn ln_10_internal<P: Policy, V: FloatVectorWithBits<Element = f32>>(x: V) -> V {
    if const { P::POLICY.use_native.ge(UseNative::Transcendentals) && V::NATIVE_CAP.has(NativeCapability::LOG2) } {
        return unsafe { x.native_log2::<P>().scale(FloatConsts::LOG10_2) };
    }

    if const { P::POLICY.precision.eq(PrecisionPolicy::Worst) } {
        // ln(x) * LOG10_E
        // between 1e-4 and 1000, avg error: 0.00212, max error 0.0173 at 31.999878
        return V::cast_from(V::SignedBits::from_bits(x)).mul_sube(
            crate::const_splat!(f32: 3.5885571887588505e-8),
            crate::const_splat!(f32: 38.213558906),
        );
    }

    ln_f_internal::<P, V, false>(x).scale(FloatConsts::LOG10_E)
}

#[inline(always)]
fn ln_f_internal<P: Policy, V: FloatVectorWithBits<Element = f32>, const P1: bool>(x0: V) -> V {
    // TODO: How to handle P1?
    if const { P::POLICY.use_native.ge(UseNative::Transcendentals) && V::NATIVE_CAP.has(NativeCapability::LN) && !P1 } {
        return unsafe { x0.native_ln::<P>() };
    }

    if const { P::POLICY.precision.eq(PrecisionPolicy::Worst) } {
        let x1 = if P1 { x0 + V::ONE } else { x0 };

        // https://github.com/romeric/fastapprox/blob/ccc534400ec3e0f67de4eafb53377334962d9db6/fastapprox/src/fastonebigheader.h#L393
        // between 1e-4 and 1000, avg error: 0.00536, max error 0.0397 at 3.9999847
        let r = V::cast_from(V::SignedBits::from_bits(x1)).mul_sube(
            crate::const_splat!(f32: 8.2629582881927490e-8),
            crate::const_splat!(f32: 87.989971088),
        );

        if const { P1 } {
            // `ln_1p(x) = x` for small |x|, the same shortcut the Medium branch below
            // takes, but with a larger effect here. The fit above is a linear function of the
            // bit pattern with a ~0.04 ABSOLUTE error, so wherever the true answer is
            // small the result is dominated by the offset and can come out with the wrong
            // SIGN: without this, `ln_1p(-3.456e-04)` comes out **+3.924e-02**.
            //
            // The threshold is 0.25 rather than Medium's 1e-4 because this tier's budget
            // is four orders looser. `|ln_1p(x) - x| ~ x^2/2` is 0.027 at the edge and
            // falls off fast, so `x` beats the fit over the whole interval, which is
            // already allowed 0.0397.
            //
            // Two instructions, and only in the P1 instantiation, since plain `ln` is a
            // separate monomorph.
            let small = x0.abs().cmp_lt(crate::const_splat!(f32: 0.25));
            return small.select(x0, r);
        }

        return r;
    }

    if const { P::POLICY.precision.eq(PrecisionPolicy::Medium) } {
        // https://stackoverflow.com/a/39822314/2083075
        // natural log on [0x1.f7a5ecp-127, 0x1.fffffep127]. Maximum relative error 9.4529e-5

        // ln_1p reduces to ln(1 + x); the bit-level exponent split below only
        // works on the actual argument of ln, so form it first. The rounding
        // this costs near zero is patched up after the polynomial.
        let x1 = if P1 { x0 + V::ONE } else { x0 };

        let a = V::SignedBits::from_bits(x1);
        let e = (a - V::SignedBits::splat(0x3f2aaaab)) & V::SignedBits::splat(0xff800000u32 as i32);
        let i = V::cast_from(e) * crate::const_splat!(f32: 1.19209290e-7);
        let f = V::from_bits(a - e) - V::ONE;

        let s = f * f;

        /* Compute log1p(f) for f in [-1/3, 1/3] */
        let r = f.mul_adde(
            crate::const_splat!(f32: 0.230836749),
            crate::const_splat!(f32: -0.279208571),
        ); // 0x1.d8c0f0p-3, -0x1.1de8dap-2
        let t = f.mul_adde(
            crate::const_splat!(f32: 0.331826031),
            crate::const_splat!(f32: -0.498910338),
        ); // 0x1.53ca34p-2, -0x1.fee25ap-2
        let r = r.mul_adde(s, t).mul_adde(s, f);
        let mut r = i.mul_adde(crate::const_splat!(f32: 0.693147182), r); // 0x1.62e430p-1 // log(2)

        if const { P1 } {
            // Forming 1 + x rounds away the low bits of x, which dominates the
            // relative error once |x| < ~1e-4. There ln_1p(x) = x to ~5e-5
            // relative, inside the Medium tolerance, so just return x.
            let small = x0.abs().cmp_lt(crate::const_splat!(f32: 1e-4));
            r = small.select(x0, r);
        }

        if const { P::POLICY.check_overflow } {
            // the bit trick above returns garbage outside (0, inf); patch the edges
            r = x1.cmp_lt(V::ZERO).select(V::NAN, r);
            r = x1.cmp_eq(V::ZERO).select(V::NEG_INFINITY, r);
            r = x1.is_infinite().bitandnot(x1.is_negative()).select(x1, r);
            r = x1.is_nan().select(x1, r);
        }

        return r;
    }

    let x0 = x0.flush_denormals::<P>();

    let ln2f_hi = crate::const_splat!(f32: 0.693359375);
    let ln2f_lo = crate::const_splat!(f32: -2.12194440E-4);

    let mut x1 = if P1 { x0 + V::ONE } else { x0 };

    // A subnormal has no exponent field to split, so `fraction2`/`exponent` cannot
    // reduce it and the tail below returns -inf for all of them. That is correct only
    // because denormals are flushed by default, and the flush call above does nothing
    // when they are not. Under `Preserve`, they are scaled into the normal range by
    // 2^25 and those 25 powers of two are taken back out of the exponent. The
    // correction goes through the existing `ln2f_hi`/`ln2f_lo` multiplies, so
    // `ln(1e-45)` is -103.28 instead of -inf.
    let mut scaled = GenericMask::FALSY;

    if const { matches!(P::POLICY.denormal_behavior, DenormalBehavior::Preserve) } {
        scaled = x1.is_subnormal();
        x1 = x1.mul_c(scaled, crate::const_splat!(f32: hexf::hexf32!("0x1.0p25")));
    }

    let mut x = fraction2::<V>(x1);
    let mut e = exponent::<V>(x1);

    let blend = x.cmp_gt(crate::const_splat!(f32: SQRT_2 * 0.5));

    x = x.add_c(!blend, x);
    e = e.add_c(blend.cast(), V::SignedBits::ONE);

    if const { matches!(P::POLICY.denormal_behavior, DenormalBehavior::Preserve) } {
        e = e.sub_c(scaled.cast(), V::SignedBits::splat(25));
    }

    let fe: V = e.cast();

    let xp1 = x - V::ONE;

    x = if P1 {
        // log(x+1). Avoid loss of precision when adding 1 and later subtracting 1 if exponent = 0
        e.cmp_eq(V::SignedBits::ZERO).select(x0, xp1)
    } else {
        xp1 // log(x). Expand around 1.0
    };

    let x2 = x * x;
    let mut res = x.poly_rev_p::<P, _>(&[
        7.0376836292E-2,
        -1.1514610310E-1,
        1.1676998740E-1,
        -1.2420140846E-1,
        1.4249322787E-1,
        -1.6668057665E-1,
        2.0000714765E-1,
        -2.4999993993E-1,
        3.3333331174E-1,
        0.0, // multiply all by x
    ]);

    res = fe.mul_adde(ln2f_lo, res.mul_adde(x2, x2.nmul_adde(V::HALF, x)));
    res = fe.mul_adde(ln2f_hi, res);

    if const { P1 } {
        // Restore the sign of a zero result. `ln_1p(x)` has the same sign as `x` everywhere
        // in its domain, so OR-ing in `x`'s sign bit only has an effect at `x = -0.0`.
        // That input gives `x1 = 1.0`, `fe = +0.0`, and a final `fe * ln2_hi + res` of
        // `+0.0 + -0.0`, which IEEE rounds to **+0.0**. C99 Annex F wants `-0.0`, libm
        // gives `-0.0`, and `cbrt`/`sqrt1pm1` in this tree give `-0.0`.
        //
        // Real callers hit this. `ln1m_expnx(x) = ln(1 - e^-x)` reaches this path with
        // `-e^-x`, which underflows to `-0.0` past x = 104 in float32, where the answer is
        // a negative number too small to represent. `-0.0` represents it and `+0.0` does
        // not.
        //
        // Placed here rather than in the `check_overflow` block below, which early-returns
        // on `likely((overflow | underflow).none())`. A signed zero is neither, so code
        // there runs only for inputs that already took an edge path.
        //
        // Two bitwise ops, on FP pipes the surrounding multiplies leave idle, and only in
        // the P1 monomorph. Because the signs always agree, no comparison or select is
        // needed.
        res = res | (x0 & <V as FloatConsts>::NEG_ZERO);
    }

    if const { !P::POLICY.check_overflow } {
        return res;
    }

    let overflow = !x1.is_finite();
    let underflow = x1.cmp_lt(crate::const_splat!(f32: 1.17549435e-38));

    if const { !P::POLICY.avoid_branching } && crate::likely((overflow | underflow).none()) {
        return res;
    }

    res = underflow.select(V::NAN, res); // x1 < 0 gives NAN
    res = x1.is_zero_or_subnormal().select(V::NEG_INFINITY, res); // x1 == 0 gives -INF
    res = overflow.select(x1, res); // INF or NAN goes through
    res = (x1.is_infinite() & x1.is_negative()).select(V::NAN, res); // -INF gives NAN

    res
}

#[cfg(test)]
mod exp_scaled_tests {
    use super::*;
    use crate::Vector;
    use crate::math::policy::policies::{HighPerformance, Performance, Precision, UltraPerformance};

    type V = Vector<f32>;

    /// The shift moves only the power of two the polynomial is scaled by, so where `exp`
    /// itself is finite the two must agree **bit for bit** after scaling back, with no
    /// tolerance. `2^-SCALE` is exact and the reduced argument is untouched, so any
    /// difference here means the shift leaked into the polynomial.
    fn agrees_with_exp<P: Policy>() {
        for &x in &[-80.0f32, -10.0, -1.0, 0.0, 0.5, 1.0, 10.0, 40.0, 80.0, 88.0] {
            let plain = <V as SpecializedTranscendentalMath<f32>>::exp::<P>(V::splat(x)).extract::<0>();
            if !plain.is_finite() || plain == 0.0 {
                continue;
            }

            let scaled = <V as SpecializedTranscendentalMath<f32>>::exp_scaled::<P, 8>(V::splat(x)).extract::<0>();
            assert_eq!(
                scaled * 256.0,
                plain,
                "exp_scaled::<8>({x}) * 2^8 = {} should equal exp({x}) = {plain}",
                scaled * 256.0
            );
        }
    }

    #[test]
    fn scaled_agrees_with_exp_at_every_tier() {
        agrees_with_exp::<UltraPerformance>();
        agrees_with_exp::<HighPerformance>();
        agrees_with_exp::<Performance>();
        agrees_with_exp::<Precision>();
    }

    /// The range the scaled mode is for: `e^x` overflows float32 at 88.72, but `e^x * 2^-32`
    /// does not until 110.9. Expected values are `2^(x log2 e - 32)`, derived, not observed.
    #[test]
    fn scaled_reaches_past_exps_overflow() {
        for &x in &[89.0f32, 95.0, 100.0, 105.0, 110.0] {
            let got =
                <V as SpecializedTranscendentalMath<f32>>::exp_scaled::<Precision, 32>(V::splat(x)).extract::<0>();
            let want = (x as f64 * core::f64::consts::LOG2_E - 32.0).exp2() as f32;

            assert!(
                got.is_finite(),
                "exp_scaled::<32>({x}) = {got}, but e^{x} * 2^-32 = {want:e} is inside f32"
            );
            assert!(
                ((got - want) / want).abs() < 1e-5,
                "exp_scaled::<32>({x}) = {got:e}, want {want:e}"
            );
        }

        // And it must still overflow where the SCALED result itself does: 88.72 + 32 ln 2.
        let past =
            <V as SpecializedTranscendentalMath<f32>>::exp_scaled::<Precision, 32>(V::splat(112.0)).extract::<0>();
        assert!(past.is_infinite(), "exp_scaled::<32>(112) = {past}, should overflow");
    }
}
