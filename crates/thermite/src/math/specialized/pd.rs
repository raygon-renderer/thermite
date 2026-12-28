use crate::divider::Divider;
use crate::vector::ops::{AddMasked as _, MulMasked as _, SubMasked as _};
use core::f64::consts::{LN_10, LOG2_E, SQRT_2};

use super::*;
use crate::math::base::{Base, Base2, Base10, BaseE, Dynamic, Fixed, OnePlus, PowerBase, PowerBaseKind, PowerKind};

use super::reference::{is_reference, map1, map1x2, map2};

// The `PrimalProjection<Primal = V>` pin: the rigid `PrimalProjection` supertrait
// of `SpecializedCoreMath` shadows the fixpoint blanket impl on a generic `V`, so
// without it `V::Primal` would not normalize to `V` for `Primal` coefficient sources.
impl<V: FloatVectorWithBits<Element = f64> + PrimalProjection<Primal = V>> SpecializedCoreMath<f64> for V {
    // Scaled by the smallest input so a denormal cannot overflow the reciprocal sum. See
    // `generic::inv_sum_inv_internal` for why the composites keep the direct form.
    #[inline(always)]
    fn harmonic_mean_n<P: Policy, const N: usize>(values: [Self; N]) -> Self {
        let n = Self::splat(Self::Element::from_int(N as crate::LargeInt));
        super::generic::inv_sum_inv_internal::<V, f64, P, N>(values, n)
    }

    #[inline(always)]
    fn inv_sum_inv_n<P: Policy, const N: usize>(values: [Self; N]) -> Self {
        super::generic::inv_sum_inv_internal::<V, f64, P, N>(values, Self::ONE)
    }

    #[inline(always)]
    fn harmonic_mean<P: Policy>(values: &[Self]) -> Self {
        let n = Self::splat(Self::Element::from_int(values.len() as crate::LargeInt));
        super::generic::inv_sum_inv_slice_internal::<V, f64, P>(values, n)
    }

    #[inline(always)]
    fn inv_sum_inv<P: Policy>(values: &[Self]) -> Self {
        super::generic::inv_sum_inv_slice_internal::<V, f64, P>(values, Self::ONE)
    }

    #[inline(always)]
    fn difference_of_products<P: Policy>(self, b: Self, c: Self, d: Self) -> Self {
        super::generic::difference_of_products_internal::<V, f64, P>(self, b, c, d)
    }

    #[inline(always)]
    fn sum_of_products<P: Policy>(self, b: Self, c: Self, d: Self) -> Self {
        super::generic::sum_of_products_internal::<V, f64, P>(self, b, c, d)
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
        super::generic::inverse_sqrt_internal::<V, f64, P>(self)
    }
}

impl<V: FloatVectorWithBits<Element = f64>> SpecializedPrimalMath<f64> for V {}

impl<V: FloatVectorWithBits<Element = f64>> SpecializedRealMath<f64> for V {
    #[inline(always)]
    fn atan2<P: Policy>(self, x: Self) -> Self {
        if const { is_reference::<P>() } {
            return map2(self, x, libm::atan2);
        }

        atan_internal::<Self, P, true>(self, x)
    }

    #[inline(always)]
    fn wrap_angle<P: Policy>(self) -> Self {
        let x = self;
        let n = ((x + Self::PI) * (Self::FRAC_1_PI * Self::HALF)).floor();

        if const { P::POLICY.precision.le(PrecisionPolicy::Average) } {
            return n.nmul_adde(Self::TAU, x);
        }

        // Cody-Waite against the true 2 pi rather than fl(2 pi). At large |x| the rounding
        // of `n * TAU` is minor, since a fused step rounds it once. The dominant error is
        // that TAU matches 2 pi only to half an ulp, so even a fused `x - n * TAU` drifts
        // by `n * 2.45e-16`. That is 0.04 rad at x = 1e15, which gives the wrong angle
        // once the result crosses the +-pi seam.
        let mut r = if const { matches!(Self::HAS_NATIVE_FMA, tribool::True) } {
            // Two fused steps: tau_hi is fl(2 pi) == TAU (full mantissa, so the FMA
            // multiplies it exactly), tau_lo the next 53 bits, together 2 pi to ~1e-32
            // relative. The estimating forms ARE single fused instructions on this
            // hardware, so emulated FMA is never used.
            let tau_hi: V = crate::const_splat!(f64: hexf::hexf64!("0x1.921fb54442d18p+2"));
            let tau_lo: V = crate::const_splat!(f64: hexf::hexf64!("0x1.1a62633145c07p-52"));

            let r = n.nmul_adde(tau_hi, x);
            n.nmul_adde(tau_lo, r)
        } else {
            // No FMA: exact-by-construction split, plain mul/sub only. The 24-bit parts
            // make `n * tau_a` and `n * tau_b` exact products while bits(n) <= 29
            // (24 + 29 = 53), the first subtraction is exact by Sterbenz (x and
            // n * tau_a agree to within a factor of two), and the remaining subtractions
            // are correctly rounded at the RESULT's magnitude, so the whole chain lands
            // within ~1.5 ulp of pi. The full-mantissa tail takes the constant to
            // 2 pi * 2^-101.
            //
            // Valid to |x| <~ 2^29 * 2 pi ~ 3.4e9. Past that the products start rounding
            // and accuracy decays gradually toward the naive form's (3.3e-6 rad at
            // 1e11), still confined to [-pi, pi) by the repair below. The FMA path above
            // reaches ~2^53 * pi instead.
            let tau_a: V = crate::const_splat!(f64: hexf::hexf64!("0x1.921fb60000000p+2"));
            let tau_b: V = crate::const_splat!(f64: hexf::hexf64!("-0x1.777a5c0000000p-23"));
            let tau_c: V = crate::const_splat!(f64: hexf::hexf64!("-0x1.ee59d9cceba40p-48"));

            // Chained `nmul_adde`, not bare operators. Written `((x - n*tau_a) - ...)`
            // the scalar backend's `alg_sub`/`alg_mul` let `algebraic-scalar` re-bracket
            // it into `x - n*(tau_a + tau_b + tau_c)`, rounding the split constant back to
            // one word (`wrap_angle(1.00000001e8)` measured 2.9426951408 vs a true
            // 2.9426951345). `nmul_adde` is strict on that backend.
            n.nmul_adde(tau_c, n.nmul_adde(tau_b, n.nmul_adde(tau_a, x)))
        };

        // The floor can land one period off: its quotient rounds (`x + pi` alone costs up
        // to half an ulp of x), so near a seam `n` is off by one and `r` by 2 pi. One
        // masked add/sub each way repairs it. Beyond |x| ~ 2^53 * pi the quotient's own
        // ulp exceeds one period and the result degrades to "some representative of an
        // angle". At that magnitude ulp(x) > 2 pi, so the input no longer determines an
        // angle anyway.
        r = r.add_c(r.cmp_lt(-Self::PI), Self::TAU);
        r = r.sub_c(r.cmp_ge(Self::PI), Self::TAU);

        r
    }
}

#[rustfmt::skip]
impl<V: FloatVectorWithBits<Element = f64>> SpecializedSpatialMath<f64> for V {
    // A real float vector has a bit representation, so it takes the power-of-two
    // rescaling in `hypot_n_pow2_scaled` rather than the divide-based generic body. The
    // composites (Complex, Dual, Interval, Jet, Compensated, Trace) keep the generic
    // one, which has no exponent field to read.
    #[inline(always)]
    fn hypot_n<P: Policy, const N: usize>(values: [Self; N]) -> Self {
        // `libm` covers `N = 2` only.
        if const { is_reference::<P>() && N == 2 } {
            return map2(values[0], values[1], libm::hypot);
        }

        super::generic::hypot_n_pow2_scaled::<Self, f64, P, N, false>(values)
    }

    #[inline(always)]
    fn inv_hypot_n<P: Policy, const N: usize>(values: [Self; N]) -> Self {
        super::generic::hypot_n_pow2_scaled::<Self, f64, P, N, true>(values)
    }

    #[inline(always)]
    fn hypot_s<P: Policy>(values: &[Self]) -> Self {
        super::generic::hypot_slice_pow2_scaled::<Self, f64, P, false>(values)
    }

    #[inline(always)]
    fn inv_hypot_s<P: Policy>(values: &[Self]) -> Self {
        super::generic::hypot_slice_pow2_scaled::<Self, f64, P, true>(values)
    }

    #[inline(always)] fn l2_norm_squared<P: Policy>(self) -> Self { self * self }
    #[inline(always)] fn l2_norm<P: Policy>(self) -> Self { self.abs() }
    #[inline(always)] fn l1_norm<P: Policy>(self) -> Self { self.abs() }
}

impl<V: FloatVectorWithBits<Element = f64>> SpecializedTranscendentalMath<f64> for V {
    #[inline(always)]
    fn sinc<P: Policy>(self) -> Self {
        super::generic::sinc_internal::<V, f64, P>(self)
    }

    #[inline(always)]
    fn sinhc<P: Policy>(self) -> Self {
        super::generic::sinhc_internal::<V, f64, P>(self)
    }

    #[inline(always)]
    fn atanhc<P: Policy>(self) -> Self {
        super::generic::atanhc_internal::<V, f64, P>(self)
    }

    #[inline(always)]
    fn sinc_pi<P: Policy>(self) -> Self {
        super::generic::sinc_pi_internal::<V, f64, P>(self)
    }

    #[inline(always)]
    fn log1pmx<P: Policy>(self) -> Self {
        super::generic::log1pmx_internal::<V, f64, P>(self)
    }

    #[inline(always)]
    fn log_n_n<P: Policy, const N: usize>(self) -> Self {
        super::generic::log_n_internal_n::<V, f64, P, N>(self)
    }

    #[inline(always)]
    fn log_n<P: Policy>(self, n: u32) -> Self {
        super::generic::log_n_internal::<V, f64, P>(self, n)
    }

    #[inline(always)]
    fn sin_cos<P: Policy>(self) -> (Self, Self) {
        if const { is_reference::<P>() } {
            return map1x2(self, libm::sincos);
        }

        sincos_d_internal::<P, V, false>(self)
    }

    #[inline(always)]
    fn sin<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, libm::sin);
        }

        Self::sin_cos::<P>(self).0
    }

    #[inline(always)]
    fn cos<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, libm::cos);
        }

        Self::sin_cos::<P>(self).1
    }

    #[inline(always)]
    fn tan<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, libm::tan);
        }

        let (s, c) = Self::sin_cos::<P>(self);
        s / c
    }

    #[inline(always)]
    fn sincos_pi<P: Policy>(self) -> (Self, Self) {
        sincos_d_internal::<P, V, true>(self)
    }

    #[inline(always)]
    fn sinh_cosh<P: Policy>(self) -> (Self, Self) {
        if const { is_reference::<P>() } {
            return map1x2(self, |v| (libm::sinh(v), libm::cosh(v)));
        }

        let x0 = self;
        let x = x0.abs().flush_denormals::<P>();
        let y = x.exph_p::<P>();
        let qy = V::FRAC_1_4 / y;

        let mut sinh = y - qy;
        let cosh = y + qy;

        let x_small = x.cmp_le(V::ONE);

        // if any are small, use a polynomial approximation
        if const { P::POLICY.avoid_branching } || x_small.any() {
            sinh = x_small.select(sinh_small_d::<Self, P>(x), sinh);
        }

        (sinh.mul_sign(x0), cosh)
    }

    #[inline(always)]
    fn sinh<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, libm::sinh);
        }

        let x0 = self;
        let x = x0.abs().flush_denormals::<P>();

        let x_small = x.cmp_le(V::ONE);

        let mut y2 = V::EMPTY;

        if const { P::POLICY.avoid_branching } || !x_small.all() {
            y2 = x.exph_p::<P>();
            y2 -= V::FRAC_1_4 / y2;

            // if we don't care about small x, we can skip the next branch
            if const { P::POLICY.avoid_precision_branches() } {
                return y2.mul_sign(x0);
            }
        }

        if const { P::POLICY.avoid_branching } || x_small.any() {
            y2 = x_small.select(sinh_small_d::<Self, P>(x), y2);
        }

        y2.mul_sign(x0)
    }

    #[inline(always)]
    fn cosh<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, libm::cosh);
        }

        let y = self.abs().exph_p::<P>();
        y + V::FRAC_1_4 / y
    }

    #[inline(always)]
    fn tanh<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, libm::tanh);
        }

        let x0 = self;
        let x = x0.abs().flush_denormals::<P>();

        let x_small = x.cmp_le(crate::const_splat!(f64: 0.625));

        let mut y2 = V::EMPTY;

        if const { P::POLICY.avoid_branching } || !x_small.all() {
            let h = (x + x).exph_p::<P>();
            y2 = (h - V::HALF) / (h + V::HALF);

            if const { P::POLICY.check_overflow } {
                y2 = x.cmp_gt(crate::const_splat!(f64: 350.0)).select(V::ONE, y2);
            }

            if const { P::POLICY.avoid_precision_branches() } {
                return y2.mul_sign(x0);
            }
        }

        if const { P::POLICY.avoid_branching } || x_small.any() {
            let x2 = x * x;

            // `x2 <= 0.625^2 < 1` on every lane selected by `x_small`.
            #[rustfmt::skip]
            let y1 = x2.poly_p::<P, _>(&[
                -1.61468768441708447952E3,
                -9.92877231001918586564E1,
                -9.64399179425052238628E-1,
            ]).approx_div_p::<P>(x2.poly_p::<P, _>(&[
                 4.84406305325125486048E3,
                2.23548839060100448583E3,
                1.12811678491632931402E2,
                1.0,
            ])).mul_adde(x * x2, x);

            y2 = x_small.select(y1, y2);
        }

        y2.mul_sign(x0)
    }

    #[inline(always)]
    fn asin<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, libm::asin);
        }

        asin_internal::<Self, P, false>(self)
    }

    #[inline(always)]
    fn acos<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, libm::acos);
        }

        asin_internal::<Self, P, true>(self)
    }

    #[inline(always)]
    fn atan<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, libm::atan);
        }

        atan_internal::<Self, P, false>(self, V::ZERO)
    }

    #[inline(always)]
    fn asinh<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, libm::asinh);
        }

        let x0 = self;
        let x = x0.abs().flush_denormals::<P>();
        let x2 = x * x;

        let x_small = x.cmp_le(crate::const_splat!(f64: 0.533));

        let mut y2 = V::EMPTY;

        if const { P::POLICY.avoid_branching } || !x_small.all() {
            // asinh(x) = ln(sqrt(x^2 + 1) + x), except that `x^2` overflows above
            // sqrt(DBL_MAX) = 1.34e154 and the whole upper half of the exponent range then
            // saturates at ln(DBL_MAX). Above 1e20, `x^2 + 1` rounds to `x^2` and its square
            // root is exactly `x`, so the large-|x| form `ln(2x) = ln(x) + ln 2` gives the
            // same number as the full form there.
            //
            // The `ln 2` is folded into the argument rather than computed by a second `ln`,
            // which keeps this to one transcendental and no dynamic branch. It applies at
            // every tier, since saturating to a constant over half the range is an error
            // rather than an accuracy loss.
            let x_huge = x.cmp_gt(crate::const_splat!(f64: 1e20));

            y2 = x_huge
                .select(x, (x2 + V::ONE).sqrt() + x)
                .ln_p::<P>()
                .add_c(x_huge, V::LN_2);
        }

        if const { P::POLICY.avoid_branching } || x_small.any() {
            // `x2 <= 0.533^2 < 1` on every lane selected by `x_small`.
            let y1 = x2
                .poly_p::<P, _>(&[
                    -5.56682227230859640450E0,
                    -9.09030533308377316566E0,
                    -4.37390226194356683570E0,
                    -5.91750212056387121207E-1,
                    -4.33231683752342103572E-3,
                ])
                .approx_div_p::<P>(x2.poly_p::<P, _>(&[
                    3.34009336338516356383E1,
                    6.95722521337257608734E1,
                    4.86042483805291788324E1,
                    1.28757002067426453537E1,
                    1.0,
                ]))
                .mul_adde(x * x2, x);

            y2 = x_small.select(y1, y2);
        }

        y2.mul_sign(x0)
    }

    #[inline(always)]
    fn acosh<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, libm::acosh);
        }

        let x0 = self.flush_denormals::<P>();
        let x1 = x0 - V::ONE;

        let x_small = x1.cmp_le(crate::const_splat!(f64: 0.49));

        let mut y2 = V::EMPTY;

        if const { P::POLICY.avoid_branching } || !x_small.all() {
            // See `asinh`: `x0*x0 - 1` overflows above sqrt(DBL_MAX) and saturates the whole
            // upper half of the range at ln(DBL_MAX). Above 1e20 `ln(2x)` is the identical
            // number, so folding it into the log's argument costs one compare and one masked
            // add and removes both the second `ln` and its branch.
            let x_huge = x1.cmp_gt(crate::const_splat!(f64: 1e20));

            y2 = x_huge
                .select(x0, x0.mul_sube(x0, V::ONE).sqrt() + x0)
                .ln_p::<P>()
                .add_c(x_huge, V::LN_2);

            if const { P::POLICY.avoid_precision_branches() } {
                // certain overflow checks can still be important even if precision is not
                if const { P::POLICY.check_overflow } {
                    y2 = x0.cmp_lt(V::ONE).select(V::NAN, y2);
                }

                return y2;
            }
        }

        if const { P::POLICY.avoid_branching } || x_small.any() {
            // `x1 <= 0.49 < 1` on every lane selected by `x_small`.
            let mut y1 = x1.sqrt()
                * x1.poly_p::<P, _>(&[
                    1.10855947270161294369E5,
                    1.08102874834699867335E5,
                    3.43989375926195455866E4,
                    3.94726656571334401102E3,
                    1.18801130533544501356E2,
                ])
                .approx_div_p::<P>(x1.poly_p::<P, _>(&[
                    7.83869920495893927727E4,
                    8.29725251988426222434E4,
                    2.97683430363289370382E4,
                    4.15352677227719831579E3,
                    1.86145380837903397292E2,
                    1.0,
                ]));

            if const { P::POLICY.check_overflow } {
                y1 = x0.cmp_lt(V::ONE).select(V::NAN, y1);
            }

            y2 = x_small.select(y1, y2);
        }

        y2
    }

    #[inline(always)]
    fn atanh<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, libm::atanh);
        }

        let x0 = self;
        let x = x0.abs().flush_denormals::<P>();

        let x_small = x.cmp_le(V::HALF);

        let mut y2 = V::EMPTY;

        if const { P::POLICY.avoid_branching } || !x_small.all() {
            y2 = ((V::ONE + x) / (V::ONE - x)).ln_p::<P>().scale(0.5);

            if const { P::POLICY.check_overflow } {
                let y3 = x.cmp_eq(V::ONE).select(V::INFINITY, V::NAN);
                y2 = x.cmp_ge(V::ONE).select(y3, y2);
            }

            if const { P::POLICY.avoid_precision_branches() } {
                // `atanh(x) = x` for tiny `|x|`. In the float32 twin the error comes from the
                // `ln` fit. Here float64's fit is exact at these points, and the error comes
                // from `(1 + x)/(1 - x)` itself. The quotient rounds to a relative eps on a
                // value near 1, so the log inherits an _absolute_ eps and `atanh` half of
                // one. Once `x` is small enough that error exceeds `x` itself
                // (`atanh(1e-17)` would be exactly 0).
                // The two errors cross where `x^3/3 = eps/2`, at 6.9e-6, and 5e-6 keeps the
                // neglected `x^2/3` relative term at 8e-12, inside this tier's budget.
                let x_tiny = x.cmp_lt(crate::const_splat!(f64: 5e-6));

                return x_tiny.select(x, y2).mul_sign(x0);
            }
        }

        if const { P::POLICY.avoid_branching } || x_small.any() {
            let x2 = x * x;

            // `x2 <= 0.25 < 1` on every lane selected by `x_small`.
            let y1 = x2
                .poly_p::<P, _>(&[
                    -3.09092539379866942570E1,
                    6.54566728676544377376E1,
                    -4.61252884198732692637E1,
                    1.20426861384072379242E1,
                    -8.54074331929669305196E-1,
                ])
                .approx_div_p::<P>(x2.poly_p::<P, _>(&[
                    -9.27277618139601130017E1,
                    2.52006675691344555838E2,
                    -2.49839401325893582852E2,
                    1.08938092147140262656E2,
                    -1.95638849376911654834E1,
                    1.0,
                ]))
                .mul_adde(x * x2, x);

            y2 = x_small.select(y1, y2);
        }

        y2.mul_sign(x0)
    }

    #[inline(always)]
    // The exponential family is `power` over a fixed base: the base's own
    // reduction, the matching Taylor series, and the power kernel's reconstruction.
    // `exph` and `exp_scaled` are the shift, and the `_m1` forms are `M1`.
    fn exp<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, libm::exp);
        }

        exponential_d::<Self, P, BaseE, false>(self, Self::ZERO)
    }

    #[inline(always)]
    fn exph<P: Policy>(self) -> Self {
        exponential_d::<Self, P, BaseE, false>(self, Self::ONE)
    }

    #[inline(always)]
    fn exp_scaled<P: Policy, const SCALE: i32>(self) -> Self {
        // No reference arm, here or in `exph`: `libm` has only the unscaled `exp`, which
        // overflows before the scaled result does.
        exponential_d::<Self, P, BaseE, false>(self, Self::splat(SCALE as f64))
    }

    #[inline(always)]
    fn exp2<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, libm::exp2);
        }

        exponential_d::<Self, P, Base2, false>(self, Self::ZERO)
    }

    #[inline(always)]
    fn exp10<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, libm::exp10);
        }

        exponential_d::<Self, P, Base10, false>(self, Self::ZERO)
    }

    #[inline(always)]
    fn exp_m1<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, libm::expm1);
        }

        exponential_d::<Self, P, BaseE, true>(self, Self::ZERO)
    }

    #[inline(always)]
    fn exp2_m1<P: Policy>(self) -> Self {
        exponential_d::<Self, P, Base2, true>(self, Self::ZERO)
    }

    #[inline(always)]
    fn exp10_m1<P: Policy>(self) -> Self {
        exponential_d::<Self, P, Base10, true>(self, Self::ZERO)
    }

    #[inline(always)]
    fn powf<P: Policy>(self, y: Self) -> Self {
        power_d_internal::<Self, P, Dynamic, false>(self, y, Self::ZERO)
    }

    #[inline(always)]
    fn powf_m1<P: Policy>(self, y: Self) -> Self {
        power_d_internal::<Self, P, Dynamic, true>(self, y, Self::ZERO)
    }

    #[inline(always)]
    fn compound<P: Policy>(self, n: Self) -> Self {
        power_d_internal::<Self, P, OnePlus, false>(self, n, Self::ZERO)
    }

    #[inline(always)]
    fn compound_m1<P: Policy>(self, n: Self) -> Self {
        power_d_internal::<Self, P, OnePlus, true>(self, n, Self::ZERO)
    }

    #[inline(always)]
    fn pow_reduce<P: Policy, const ONE_PLUS: bool>(self, y: Self) -> (Self, Self, Self) {
        pow_reduce_d::<Self, P, ONE_PLUS>(self, y)
    }

    #[inline(always)]
    fn log_reduce<P: Policy, const ONE_PLUS: bool, const NATURAL: bool>(self) -> (Self, Self) {
        log_reduce_d::<Self, P, ONE_PLUS, NATURAL>(self)
    }

    #[inline(always)]
    fn nth_root_approx<P: Policy, const N: usize>(self, n: u32) -> Option<Self> {
        // A const degree wins, so the Divider and step constants below fold as literals.
        let n = if const { N != 0 } { N as u32 } else { n };

        // Max relative error at n = 5 / 8 / 16 / 32 (measured): the bit seed is 6.1% off at
        // every n. One Halley step leaves 4e-4 / 1e-3 / 4e-3 / 1.3e-2, two leave 1e-10 / 6e-9 /
        // 1.5e-6 / 2e-4, and three reach 1 ulp for n <= 16. Worst takes one step, Medium two,
        // Average three (the caller only sends it n <= 8, where that is measured at 1 ulp).
        // Past n = 32 the seed stops converging quickly and the general path is the accurate one.
        if n > 32 {
            return None;
        }

        let x = self.flush_denormals::<P>();

        // The bit pattern is linear over the subnormals, not logarithmic. Only Preserve lets
        // one through the flush (Ignore disregards them by definition), so only there are they
        // scaled into the normal range by 2^(n s) and the root back down by the exact 2^-s.
        let (sub, xs, down) = if const { matches!(P::POLICY.denormal_behavior, DenormalBehavior::Preserve) } {
            let s = (54 + n - 1) / n;
            let up = Self::splat(f64::from_bits((1023 + (n * s) as u64) << 52));
            let down = Self::splat(f64::from_bits((1023 - s as u64) << 52));
            let sub = x.cmp_lt(Self::splat(f64::MIN_POSITIVE));
            (sub, sub.select(x * up, x), down)
        } else {
            (GenericMask::FALSY, x, Self::ONE)
        };

        // The top of the range: the seed overshoots by up to 6.1%, and 1.061^32 < 8, so for
        // x >= 2^1021 the first y^n can overflow to inf (and 1/x is subnormal). Scale those by
        // the exact 2^-n and the root back by exactly 2.
        let big = xs.cmp_ge(Self::splat(f64::from_bits(0x7FC0000000000000)));
        let xs = big.select(xs * Self::splat(f64::from_bits((1023 - n as u64) << 52)), xs);

        // bits(x^(1/n)) ~ bits(1) + (bits(x) - bits(1)) / n, a float's bit pattern being
        // roughly a scaled log2 of its value. Kept unsigned as bits(x)/n + (bits(1) - bits(1)/n).
        const ONE: u64 = 0x3FF0000000000000;
        let hx: V::Bits = xs.into_bits();
        let mut y = Self::from_bits(hx / Divider::u64(n as u64) + V::Bits::splat(ONE - ONE / n as u64));

        let np1 = Self::splat((n + 1) as f64);
        let nm1 = Self::splat((n - 1) as f64);

        let steps = if const { P::POLICY.precision.le(PrecisionPolicy::Worst) } {
            1
        } else if const { P::POLICY.precision.le(PrecisionPolicy::Medium) } {
            2
        } else {
            3
        };

        // The dimensionless Halley step of the general path, t = (1 - q) / (q(n+1) + (n-1))
        // with q = y^n / x, arranged to run on two divisions however many steps it takes
        // (1 ulp, at markedly higher throughput than powf + one step):
        //
        // - 1/x is hoisted. q only ever feeds the correction, where a 1-ulp error in it moves
        //   the result by ~ulp/n.
        // - Every step but the last multiplies by an estimated reciprocal of d. d = q(n+1) +
        //   (n-1) sits in [n, 3n] for any seed this close, so a bit-trick estimate and two
        //   Newton steps (or the hardware estimate and one) suffice: each Halley step cubes the
        //   error, so the next one cleans up what the estimate leaves. The last divides exactly.
        // Exact, not approx_reciprocal: it runs in parallel with the seed and the first powi
        // and is ready before q needs it (mca timeline), so an estimate saves nothing here.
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
                    // bits(1/d) ~ magic - bits(d), within 12% (the f64 "fast reciprocal").
                    let r = Self::from_bits(V::Bits::splat(0x7FDE623822FC16E6) - d.into_bits());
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
            // 0 and +inf are their own roots, and an even root of a negative (including -inf) is NaN.
            y = (x.cmp_eq(Self::ZERO) | x.cmp_eq(Self::INFINITY)).select(x, y);
            y = x.cmp_lt(Self::ZERO).select(Self::NAN, y);
        }

        Some(y)
    }

    #[inline(always)]
    fn cbrt<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, libm::cbrt);
        }

        let x = self.flush_denormals::<P>();

        let b1 = crate::const_splat!(u64: 715094163); // B1 = (1023-1023/3-0.03306235651)*2**20
        let m = crate::const_splat!(u64: 0x7fffffff); // u32::MAX >> 1

        let hx0 = (x.into_bits::<V::Bits>() >> 32) & m;

        let (mut ui, mut hx, b): (V::Bits, V::Bits, V::Bits) =
            if const { matches!(P::POLICY.denormal_behavior, DenormalBehavior::Preserve) } {
                let b2 = crate::const_splat!(u64: 696219795); // B2 = (1023-1023/3-54/3-0.03306235651)*2**20
                let x1p54 = x * Self::splat(f64::from_bits(0x4350000000000000)); // 0x1p54 === 2 ^ 54
                let x_small = hx0.cmp_lt(V::Bits::splat(0x00100000));
                let xs = x_small.select(x1p54, x);
                let ui: V::Bits = xs.into_bits();
                (ui, (ui >> 32) & m, x_small.select(b2, b1))
            } else {
                (x.into_bits(), hx0, b1)
            };

        // NOTE: Using the branched divider with a constant
        // leads to better codegen when the branch is inlined.
        hx = hx / Divider::u64(3) + b;

        ui &= V::Bits::splat(1 << 63);
        ui |= hx << 32;

        let mut t = Self::from_bits(ui);

        let r = (t * t) * (t / x); // encourage ILP

        t *= r.poly_p::<P, _>(&[
            1.87595182427177009643,   /* 0x3ffe03e6, 0x0f61e692 */
            -1.88497979543377169875,  /* 0xbffe28e0, 0x92f02420 */
            1.621429720105354466140,  /* 0x3ff9f160, 0x4a49d6c2 */
            -0.758397934778766047437, /* 0xbfe844cb, 0xbee751d9 */
            0.145996192886612446982,  /* 0x3fc2b000, 0xd4e4edd7 */
        ]);

        ui = t.into_bits();
        ui = (ui + V::Bits::splat(0x80000000)) & V::Bits::splat(0xffffffffc0000000);
        t = Self::from_bits(ui);

        // Preserving denormals also forces the exact form: the fast one cubes
        // the root, and for a denormal `x` that lands back in the denormal
        // range with almost no precision left. `x / (t * t)` never does. See
        // the matching note in `ps.rs`.
        let r = if const {
            P::POLICY.precision.ge(PrecisionPolicy::Best)
                || !matches!(Self::HAS_NATIVE_FMA, tribool::True)
                || matches!(P::POLICY.denormal_behavior, DenormalBehavior::Preserve)
        } {
            // original form, 5 simple ops, 2 divisions. Every intermediate is
            // provably well-behaved (`t*t` exact, `t+t` exact, `r-t` exact,
            // |r| < |t|), which gives the <0.667 ulp bound. fdlibm, musl and
            // Rust's own libm use this same form and never form t^3.
            let xtt = x / (t * t);
            (xtt - t) / ((t + t) + xtt)
        } else if const { P::POLICY.precision.ge(PrecisionPolicy::Average) } {
            // fast form with the ratio scaled by 1/4: `2t^3 + x` is ~3x and
            // overflows to NaN for |x| > ~MAX/3, but both scale factors are
            // exact powers of two, so this is the same quotient with the
            // intermediates capped near 0.75x. Keeps the single division.
            //
            // The 1/4 is folded INTO the cube rather than applied after: the
            // guess is only ~5 bits, so an overshoot near MAX makes a plain
            // `t*t*t` overflow before the ratio is ever formed.
            let t3q = (t * t) * (t * Self::FRAC_1_4); // t^3/4
            let xq = x * Self::FRAC_1_4;

            (xq - t3q) / t3q.mul_add(Self::TWO, xq)
        } else {
            // fast form, 3 simple ops, 1 division, 1 fma. Overflows for the top
            // binade, accepted at Medium and below.
            let t3 = t * t * t;
            (x - t3) / t3.mul_add(Self::TWO, x)
        };

        t = r.mul_adde(t, t);

        if const { !P::POLICY.check_overflow } {
            return x.cmp_eq(Self::ZERO).select(x, t);
        }

        // cbrt(NaN, INF, +-0) is itself.
        //
        // `hx0` is the HIGH word of the f64, so the non-finite threshold is
        // 0x7FF00000 (f64's infinity there). The f32 pattern 0x7F800000 would
        // misclassify every finite value with exponent >= 1017 (|x| > ~1.4e306,
        // `f64::MAX` included) as non-finite and hand it straight back. `>=`
        // rather than `>` so infinity itself is caught, matching musl.
        //
        // The zero test is on the float for the same reason: `hx0 == 0` is also
        // true for every subnormal below 2^-1043, which would return those
        // unchanged (`cbrt(5e-324)` giving `5e-324`). musl tests it after its
        // 2^54 rescale to avoid exactly this.
        let non_finite = hx0.cmp_ge(V::Bits::splat(0x7ff00000)).cast::<Self::Mask>();

        (non_finite | x.cmp_eq(Self::ZERO)).select(x, t)
    }

    #[inline(always)]
    fn ln<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, libm::log);
        }

        ln_d_internal::<Self, P, false>(self)
    }

    #[inline(always)]
    fn ln_1p<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, libm::log1p);
        }

        ln_d_internal::<Self, P, true>(self)
    }

    #[inline(always)]
    fn log2<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, libm::log2);
        }

        ln_d_internal::<Self, P, false>(self).scale(FloatConsts::LOG2_E)
    }

    #[inline(always)]
    fn log10<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, libm::log10);
        }

        ln_d_internal::<Self, P, false>(self).scale(FloatConsts::LOG10_E)
    }

    #[inline(always)]
    fn ln1m_expnx<P: Policy>(self) -> Self {
        // f64 has no fast rational approximation (unlike f32's Medium path), so below
        // Average this keeps the cheap naive form and its documented failure modes at the
        // extremes. Average and up get the accurate two-branch kernel.
        if const { P::POLICY.precision.ge(PrecisionPolicy::Average) } {
            return super::generic::ln1m_expnx_internal::<V, f64, P>(self);
        }

        (V::ONE - (-self).exp_p::<P>()).ln_p::<P>()
    }

    #[inline(always)]
    fn ln1m_expnx_ext<P: Policy>(self, _lnx: Self) -> Self {
        self.ln1m_expnx_p::<P>()
    }
}

impl<V: FloatVectorWithBits<Element = f64> + PrimalProjection<Primal = V>> SpecializedExperimentalMath<f64> for V {
    #[inline(always)]
    fn exponential<P: Policy, B: Base<f64>, const SCALE: i32, const M1: bool>(self) -> Self {
        exponential_d::<V, P, B, M1>(self, V::splat(SCALE as f64))
    }

    #[inline(always)]
    fn power<P: Policy, K: PowerBase<f64>, const M1: bool>(self, y: Self, shift: Self) -> Self {
        power_d_internal::<V, P, K, M1>(self, y, shift)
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
        power_reduced_d::<V, P, K, M1>(x0, y, k, f, f_lo, shift)
    }
}

#[inline(always)]
fn fraction2<V: FloatVectorWithBits<Element = f64>>(x: V) -> V {
    // set exponent to 0 + bias
    (x & crate::const_splat!(f64: f64::from_bits(0x000FFFFFFFFFFFFF)))
        | crate::const_splat!(f64: f64::from_bits(0x3FE0000000000000))
}

#[inline(always)]
fn sinh_small_d<V: FloatVectorWithBits<Element = f64>, P: Policy>(x: V) -> V {
    let x2 = x * x;

    // `x2 <= 1` on every lane selected by `x_small`, so evaluate the rational
    // directly without `poly_rational_n`'s `x > 1` inversion branch.
    #[rustfmt::skip]
    let y = x2.poly_p::<P, _>(&[
        -3.51754964808151394800E5,
        -1.15614435765005216044E4,
        -1.63725857525983828727E2,
        -7.89474443963537015605E-1,
    ]).approx_div_p::<P>(x2.poly_p::<P, _>(&[
        -2.11052978884890840399E6,
        3.61578279834431989373E4,
        -2.77711081420602794433E2,
        1.0,
    ])).mul_adde(x * x2, x);
    y
}

#[inline(always)]
fn exponent_f<V: FloatVectorWithBits<Element = f64>>(x: V) -> V {
    let pow2_52: V = crate::const_splat!(f64: 4503599627370496.0);
    let bias: V = crate::const_splat!(f64: 1023.0);

    // Shift out the sign bit so negative inputs also decode cleanly before domain checks.
    V::from_bits(((V::Bits::from_bits(x) << 1) >> 53) | pow2_52.into_bits()) - (pow2_52 + bias)
}

#[inline(always)]
fn ln_d_internal<V: FloatVectorWithBits<Element = f64>, P: Policy, const P1: bool>(x0: V) -> V {
    let ln2_hi = crate::const_splat!(f64: 0.693359375);
    let ln2_lo = crate::const_splat!(f64: -2.121944400546905827679E-4);
    let mut x1 = if P1 { x0 + V::ONE } else { x0 };

    // A subnormal has no exponent field to split, so `fraction2`/`exponent` cannot
    // reduce it and the tail below returns -inf for all of them. That is correct only
    // when denormals are flushed, which is the default. Under `Preserve`, they are
    // scaled into the normal range by 2^54 and those 54 powers of two are taken back
    // out of the exponent. The correction goes through the existing `ln2_hi`/`ln2_lo`
    // multiplies, so it keeps full double-word accuracy and costs only the scale
    // itself (`ln(5e-324)` is -744.44 instead of -inf).
    let mut scaled = GenericMask::FALSY;

    if const { matches!(P::POLICY.denormal_behavior, DenormalBehavior::Preserve) } {
        scaled = x1.is_subnormal();
        x1 = x1.mul_c(scaled, crate::const_splat!(f64: hexf::hexf64!("0x1.0p54")));
    }

    let mut x = fraction2::<V>(x1);
    let mut fe = exponent_f::<V>(x1);

    let blend = x.cmp_gt(crate::const_splat!(f64: SQRT_2 * 0.5));

    x = x.add_c(!blend, x);
    fe = fe.add_c(blend, V::ONE);

    if const { matches!(P::POLICY.denormal_behavior, DenormalBehavior::Preserve) } {
        fe = fe.sub_c(scaled, crate::const_splat!(f64: 54.0));
    }

    let xp1 = x - V::ONE;

    x = if P1 {
        // log(x+1). Avoid loss of precision when adding 1 and later subtracting 1 if exponent = 0
        fe.cmp_eq(V::ZERO).select(x0, xp1)
    } else {
        // log(x). Expand around 1.0
        xp1
    };

    let x2 = x * x;
    let x3 = x * x2;

    let mut res =
        x3 * x.poly_p::<P, _>(&[
            7.70838733755885391666E0,
            1.79368678507819816313E1,
            1.44989225341610930846E1,
            4.70579119878881725854E0,
            4.97494994976747001425E-1,
            1.01875663804580931796E-4,
        ]) / x.poly_p::<P, _>(&[
            2.31251620126765340583E1,
            7.11544750618563894466E1,
            8.29875266912776603211E1,
            4.52279145837532221105E1,
            1.12873587189167450590E1,
            1.0,
        ]);

    res = fe.mul_adde(ln2_lo, res); // res += fe * ln2_lo;
    res += x2.nmul_adde(V::HALF, x); // res += x - 0.5 * x2;
    res = fe.mul_adde(ln2_hi, res); // res += fe * ln2_hi;

    if const { P1 } {
        // Restore the sign of a zero result. `ln_1p(x)` has the same sign as `x` over its
        // whole domain, so OR-ing in `x`'s sign bit changes nothing except at `x = -0.0`.
        // There `x1 = 1.0`, `fe = +0.0`, and the final `fe * ln2_hi + res` is
        // `+0.0 + -0.0`, which IEEE rounds to **+0.0**. C99 Annex F wants `-0.0`, libm
        // gives `-0.0`, and `cbrt`/`sqrt1pm1` in this tree give `-0.0`.
        //
        // This matters in practice. `ln1m_expnx(x) = ln(1 - e^-x)` reaches this path with
        // `-e^-x`, which underflows to `-0.0` far enough out in the tail, where the answer
        // is a negative number too small to represent. `-0.0` represents it and `+0.0`
        // does not.
        //
        // Placed here rather than in the `check_overflow` block below, which early-returns
        // on `likely((overflow | underflow).none())`. A signed zero is neither, so code
        // there runs only for inputs that already took an edge path.
        //
        // Two bitwise ops, on FP pipes the surrounding multiplies leave idle, and only in
        // the P1 monomorph. The sign always agrees, so this needs no comparison and no
        // select.
        res = res | (x0 & <V as FloatConsts>::NEG_ZERO);
    }

    if const { !P::POLICY.check_overflow } {
        return res;
    }

    let overflow = !x1.is_finite();
    let underflow = x1.cmp_lt(crate::const_splat!(f64: 2.2250738585072014E-308));

    if const { !P::POLICY.avoid_branching } && crate::likely((overflow | underflow).none()) {
        return res;
    }

    res = underflow.select(V::NAN, res); // x1 < 0 gives NAN
    res = x1.is_zero_or_subnormal().select(V::NEG_INFINITY, res); // x1 == 0 gives -INF
    res = overflow.select(x1, res); // INF or NAN goes through
    res = (x1.is_infinite() & x1.is_negative()).select(V::NAN, res); // -INF gives NAN

    res
}

#[inline(always)]
fn atan_internal<V: FloatVectorWithBits<Element = f64>, P: Policy, const ATAN2: bool>(y: V, x: V) -> V {
    let morebits: V = crate::const_splat!(f64: 6.123233995736765886130E-17);
    let morebitso2: V = crate::const_splat!(f64: 6.123233995736765886130E-17 * 0.5);

    let (z, not_small, s, fac, swapxy) = if const { ATAN2 } {
        let (xa, ya) = (x.abs(), y.abs());
        let swapxy = ya.cmp_gt(xa);
        let mut x2 = swapxy.select(ya, xa);
        let mut y2 = swapxy.select(xa, ya);

        // Single cold guard for all extreme magnitudes:
        // - tiny (`x2 < 2^-900`): lift both by exact `2^200` so subnormal pairs stay normal
        //   before flushing and keep full mantissa precision in `x2 * 0.5`.
        // - non-finite (`inf`, `NaN`): map `(+-inf, +-inf)` to `(1.0, 1.0)` under `check_overflow`.
        // - huge finite (`x2 >= 2^1020`): halve both by exact `0.5` so `x2 + y2` never overflows.
        let normal_x = x2.cmp_ge(crate::const_splat!(f64: hexf::hexf64!("0x1p-900")))
            & x2.cmp_lt(crate::const_splat!(f64: hexf::hexf64!("0x1p1020")));

        if const { P::POLICY.avoid_branching } || crate::unlikely(!normal_x.all()) {
            let tiny = x2.cmp_lt(crate::const_splat!(f64: hexf::hexf64!("0x1p-900")));
            let lift: V = crate::const_splat!(f64: hexf::hexf64!("0x1p200"));
            x2 = tiny.select(x2 * lift, x2);
            y2 = tiny.select(y2 * lift, y2);
            x2 = x2.flush_denormals::<P>();

            if const { P::POLICY.check_overflow } {
                let both_inf = x.is_infinite() & y.is_infinite();
                x2 = both_inf.select(x2 & V::NEG_ONE, x2);
                y2 = both_inf.select(y2 & V::NEG_ONE, y2);
            }

            let huge = x2.cmp_ge(crate::const_splat!(f64: hexf::hexf64!("0x1p1020"))) & x2.is_finite();
            x2 = huge.select(x2 * V::HALF, x2);
            y2 = huge.select(y2 * V::HALF, y2);
        }

        // On the hot path `x2 >= 2^-900` is already normal; only `y2` can be subnormal.
        y2 = y2.flush_denormals::<P>();

        // Direct octant split at `y2 / x2 >= 0.5` without first dividing `y2 / x2`:
        // - small (`y2 < 0.5 * x2`):   `z = y2 / x2` in `[0, 0.5)`
        // - medium (`0.5 * x2 <= y2 <= x2`): `z = (y2 - x2) / (x2 + y2)` in `[-1/3, 0]`,
        //   where `y2 - x2` is exact by Sterbenz's lemma and `|z| <= 0.5`.
        let not_small = y2.cmp_ge(x2 * V::HALF);
        let a = y2.sub_c(not_small, x2);
        let b = x2.add_c(not_small, y2);
        let z = a / b;

        (z, not_small, V::FRAC_PI_4, morebitso2, swapxy)
    } else {
        let t = y.abs().flush_denormals::<P>();

        // On FMA backends, split at exact powers of two (`0.5` and `2.0`) so `|z| <= 0.5`
        // everywhere and `t - 1.0` is exact by Sterbenz's lemma on `[0.5, 2.0]`.
        let (not_small, not_big) = if const { matches!(V::HAS_NATIVE_FMA, tribool::True) } {
            (t.cmp_ge(V::HALF), t.cmp_le(V::TWO))
        } else {
            (
                t.cmp_ge(crate::const_splat!(f64: 0.66)),
                t.cmp_le(crate::const_splat!(f64: SQRT_2 + 1.0)),
            )
        };

        let s = not_big.select(V::FRAC_PI_4, V::FRAC_PI_2);
        let fac = not_big.select(morebitso2, morebits);

        let a = V::NEG_ONE.zz(not_small).add_c(not_big, t);
        let b = V::ONE.zz(not_big).add_c(not_small, t);
        let z = a / b;

        (z, not_small, s, fac, GenericMask::FALSY)
    };

    let zz = z * z;

    // Use the division-free minimax polynomial for `atan2` on every backend (eliminating
    // 2 of 3 divisions) and for `atan` when native FMA is available. Non-FMA `atan` keeps
    // the Cephes rational, which avoids extra mul/add pairs on narrow SSE registers.
    let re0 = if const { ATAN2 || matches!(V::HAS_NATIVE_FMA, tribool::True) } {
        // Weighted Remez minimax polynomial for `(atan(z) / z - 1) / z^2` on `z^2 in [0, 0.25]`
        // (max relative error `4.19e-18`, ~0.038 half-ulp in f64), split into balanced 6+6
        // even/odd chains for ILP under both Estrin (`Performance`) and Horner (`Precision`).
        let zz2 = zz * zz;
        let even = zz2.poly_rev_p::<P, _>(&[
            -0.027435430569637542,
            -0.05122018074382191,
            -0.06663811098355436,
            -0.09090896248388883,
            -0.14285714276390069,
            -0.3333333333333298,
        ]);
        let odd = zz2.poly_rev_p::<P, _>(&[
            0.010117163951225677,
            0.04186536359339236,
            0.058583019062846214,
            0.07692073964272632,
            0.11111110659798829,
            0.19999999999903162,
        ]);
        odd.mul_adde(zz, even)
    } else {
        zz.poly_p::<P, _>(&[
            -6.485021904942025371773E1,
            -1.228866684490136173410E2,
            -7.500855792314704667340E1,
            -1.615753718733365076637E1,
            -8.750608600031904122785E-1,
        ]) / zz.poly_p::<P, _>(&[
            1.945506571482613964425E2,
            4.853903996359136964868E2,
            4.328810604912902668951E2,
            1.650270098316988542046E2,
            2.485846490142306297962E1,
            1.0,
        ])
    };

    // place additions before mul_add to lessen dependency chain
    // also use conditional adds to avoid branching
    let mut re = re0.mul_adde(z * zz, z.add_c(not_small, s).add_c(not_small, fac));

    if const { ATAN2 } {
        re = swapxy.select(V::FRAC_PI_2 - re, re);
        re = (x | y).cmp_eq(V::ZERO).select(V::ZERO, re); // atan2(0,0) = 0 by convention
        // also for x = -0.
        re = x.select_negative(V::PI - re, re);
    }

    re.mul_sign(y)
}

#[inline(always)]
fn asin_internal<V: FloatVectorWithBits<Element = f64>, P: Policy, const ACOS: bool>(x: V) -> V {
    let xa = x.abs().flush_denormals::<P>();

    // On FMA backends, unify both branches at `|x| > 0.5` into a single branchless,
    // division-free minimax polynomial on `u in [0, 0.25]`, overlapping its FMAs with `sqrt`.
    if const { matches!(V::HAS_NATIVE_FMA, tribool::True) } {
        let is_big = xa.cmp_gt(V::HALF);
        let x1 = V::HALF * (V::ONE - xa);
        let u = is_big.select(x1, xa * xa);
        let r = is_big.select(x1.sqrt(), xa);

        // Weighted Remez minimax polynomial for `(asin(sqrt(u)) / sqrt(u) - 1) / u`
        // on `u in [0, 0.25]` (max relative error `1.64e-17`, ~0.15 half-ulp in f64),
        // split into balanced 6+6 even/odd chains for ILP under both Estrin and Horner.
        let u2 = u * u;
        let even = u2.poly_rev_p::<P, _>(&[
            -0.01622415910550496,
            0.006527995938264611,
            0.013885236128837547,
            0.022371758054628335,
            0.04464285682833281,
            0.16666666666665408,
        ]);
        let odd = u2.poly_rev_p::<P, _>(&[
            0.03191220476089676,
            0.01952820677199644,
            0.01216920706762239,
            0.01735970469890208,
            0.030381959136790454,
            0.07500000000337008,
        ]);
        let z = odd.mul_adde(u, even).mul_adde(u * r, r);

        let z1 = z + z;
        return if const { ACOS } {
            let z1 = x.select_negative(V::PI - z1, z1);
            let z2 = V::FRAC_PI_2 - z.mul_sign(x);
            is_big.select(z1, z2)
        } else {
            let z1 = V::FRAC_PI_2 - z1;
            is_big.select(z1, z).mul_sign(x)
        };
    }

    let is_big = xa.cmp_ge(crate::const_splat!(f64: 0.625));

    let x1 = is_big.select(V::ONE - xa, xa * xa);

    let mut px = V::EMPTY;
    let mut qx = V::EMPTY;
    let mut rx = V::EMPTY;
    let mut sx = V::EMPTY;
    let mut xb = V::EMPTY;

    // if not all are big (if any are small)
    if const { P::POLICY.avoid_branching } || !is_big.all() {
        px = x1.poly_rev_p::<P, _>(&[
            4.253011369004428248960E-3,
            -6.019598008014123785661E-1,
            5.444622390564711410273E0,
            -1.626247967210700244449E1,
            1.956261983317594739197E1,
            -8.198089802484824371615E0,
        ]);

        qx = x1.poly_rev_p::<P, _>(&[
            1.0,
            -1.474091372988853791896E1,
            7.049610280856842141659E1,
            -1.471791292232726029859E2,
            1.395105614657485689735E2,
            -4.918853881490881290097E1,
        ]);
    }

    // if any are big
    if const { P::POLICY.avoid_branching } || is_big.any() {
        xb = (x1 + x1).sqrt();

        rx = x1.poly_p::<P, _>(&[
            2.853665548261061424989E1,
            -2.556901049652824852289E1,
            6.968710824104713396794E0,
            -5.634242780008963776856E-1,
            2.967721961301243206100E-3,
        ]);

        sx = x1.poly_p::<P, _>(&[
            3.424398657913078477438E2,
            -3.838770957603691357202E2,
            1.470656354026814941758E2,
            -2.194779531642920639778E1,
            1.0,
        ]);
    }

    let vx = is_big.select(rx, px);
    let wx = is_big.select(sx, qx);

    let y1 = vx / wx * x1;

    // avoid branching again for this single instruction, just do it
    let z1 = xb.mul_adde(y1, xb);
    let z2 = xa.mul_adde(y1, xa);

    if ACOS {
        let z1 = x.select_negative(V::PI - z1, z1);
        let z2 = V::FRAC_PI_2 - z2.mul_sign(x);
        is_big.select(z1, z2)
    } else {
        let z1 = V::FRAC_PI_2 - z1;
        is_big.select(z1, z2).mul_sign(x)
    }
}

#[inline(always)]
fn pow2n_d<V: FloatVectorWithBits<Element = f64>>(n: V) -> V {
    let pow2_52: V = crate::const_splat!(f64: 4503599627370496.0);
    let bias: V = crate::const_splat!(f64: 1023.0);

    V::from_bits(V::Bits::from_bits(n + (bias + pow2_52)) << 52)
}

/// Split 2^n into two multiplications so neither one leaves normal range, the
/// counterpart of `ps.rs`'s `pow2n_f_safe`. The Best-tier exp family uses it to cover
/// its entire domain. A single `pow2n_d` caps the scale at `2^1023`, which loses results
/// in `(2^1023 * 1.42, DBL_MAX]` and every subnormal. Two halves reach both ends exactly.
#[inline(always)]
fn pow2n_d_safe<V: FloatVectorWithBits<Element = f64>>(n: V) -> (V, V) {
    // Split n into two halves, each comfortably inside the exponent range
    let half = n.scale(0.5).floor();
    let other = n - half;

    (pow2n_d(half), pow2n_d(other))
}

/// Payne-Hanek reduction of `xa` (absolute value, flushed) modulo pi/2 for large
/// double-precision arguments, returning `(x_hi, x_lo, quadrant)`.
///
/// Multiplies the 53-bit significand by a 192-bit window of 2/pi taken from
/// `INVPI_TABLE` at the argument's exponent, keeping 125 fraction bits. The closest a
/// double comes to a multiple of pi/2 cancels about 61 of them, so the reduction is accurate
/// in relative terms for every finite `xa`. [`trig_range_reduction`] calls it above the Cody-Waite limit, at
/// `Best` and above only.
#[thermite_macros::dispatch(V, thermite = "crate")]
fn payne_hanek_reduction<P: Policy, V: FloatVectorWithBits<Element = f64>>(xa: &V) -> (V, V, V::Bits) {
    let xa_bits: V::Bits = xa.into_bits();

    // Extract unbiased exponent and significand
    let exp =
        (V::SignedBits::from_bits(xa_bits.shri::<52>()) & V::SignedBits::splat(0x7FF)) - V::SignedBits::splat(1023);
    let exp_u: V::Unsigned = V::Bits::from_bits(exp.max(V::SignedBits::ZERO)).cast();

    // 53-bit significand with implicit hidden bit restored
    let sig = (xa_bits & V::Bits::splat(0x000F_FFFF_FFFF_FFFF)) | V::Bits::splat(0x0010_0000_0000_0000);

    // Padded 2/pi table: one zero word prepended to absorb the -55 offset.
    // Index with (exp + 9) instead of (exp - 55) to avoid unsigned underflow.
    // 19 fraction words = 1216 bits, enough for the max f64 exponent (1023):
    // window start (exp - 55) + 192 window bits <= 1160 < 1216.
    const INVPI_TABLE: [u64; 20] = [
        0x0000000000000000, // padding
        0xA2F9836E4E441529,
        0xFC2757D1F534DDC0,
        0xDB6295993C439041,
        0xFE5163ABDEBBC561,
        0xB7246E3A424DD2E0,
        0x06492EEA09D1921C,
        0xFE1DEB1CB129A73E,
        0xE88235F52EBB4484,
        0xE99C7026B45F7E41,
        0x3991D639835339F4,
        0x9C845F8BBDF9283B,
        0x1FF897FFDE05980F,
        0xEF2F118B5A0A6D1F,
        0x6D367ECF27CB09B7,
        0x4F463F669E5FEA2D,
        0x7527BAC7EBE5F17B,
        0x3D0739F78A5292EA,
        0x6BFB5FB11F8D5D08,
        0x56033046FC7B6BAB,
    ];

    let biased = exp_u + V::Unsigned::splat(9); // always >= 9, never underflows
    let idx: V::Unsigned = biased.shri::<6>();
    let shift = biased & V::Unsigned::splat(63);
    let inv_shift = (V::Unsigned::splat(64) - shift) & V::Unsigned::splat(63);

    let c0 = unsafe { V::Unsigned::lookup_unchecked(&INVPI_TABLE, idx) };
    let c1 = unsafe { V::Unsigned::lookup_unchecked(&INVPI_TABLE, idx + V::Unsigned::ONE) };
    let c2 = unsafe { V::Unsigned::lookup_unchecked(&INVPI_TABLE, idx + V::Unsigned::TWO) };
    let c3 = unsafe { V::Unsigned::lookup_unchecked(&INVPI_TABLE, idx + V::Unsigned::splat(3)) };

    // Shift chunks to align binary point.
    // Mask shifts by 63 to prevent UB on shift == 64 in some ISAs.
    let mask = shift.cmp_ne(V::Unsigned::ZERO);
    let aligned_hi = c0.shlv(shift) | c1.shrv(inv_shift).zz(mask);
    let aligned_lo = c1.shlv(shift) | c2.shrv(inv_shift).zz(mask);
    let aligned_next = c2.shlv(shift) | c3.shrv(inv_shift).zz(mask);

    let aligned_hi: V::Bits = aligned_hi.cast();
    let aligned_lo: V::Bits = aligned_lo.cast();
    let aligned_next: V::Bits = aligned_next.cast();

    // Multiply significand by aligned chunks.
    // 181-bit product: sig(53) * aligned(128); only the low 128 bits matter,
    // everything above integer bit 127 is a multiple of 4 (discarded mod 4).
    // Binary point at bit 125: bits 126:125 = quadrant, bits 124:0 = fraction.
    let prod_hi = sig.mullo(aligned_hi); // bits 127:64 (low half of sig * hi)
    let prod_lo = sig.mulhi(aligned_lo); // bits 116:64 (high half of sig * lo)
    let prod_lo_lo = sig.mullo(aligned_lo); // bits 63:0

    // The high half of sig * (the next 64 bits of 2/pi), with its carry. An argument close to
    // a multiple of pi/2 cancels the leading fraction bits, and these are what is left.
    let low_bits = prod_lo_lo + sig.mulhi(aligned_next);
    let carry = low_bits.cmp_lt(prod_lo_lo);
    let mid_bits = (prod_hi + prod_lo).add_c(carry, V::Bits::ONE); // bits 127:64

    // Extract quadrant from bits 62:61 of mid_bits.
    let mut q_ph: V::Bits = mid_bits.shri::<61>() & V::Bits::splat(3);

    // 61-bit fraction: mid_bits bits 60:0, extended by low_bits below. Half a unit of frac_hi
    // is added here and taken back out of frac_lo, so frac_hi is rounded to nearest and frac_lo
    // is signed: a fraction just below 1 is then a small frac_lo, not a cancellation between
    // the two.
    let fraction_hi_int = (mid_bits & V::Bits::splat(0x1FFF_FFFF_FFFF_FFFF)) + V::Bits::splat(0x100);

    // Reconstruct as double-double.
    //
    // frac_hi: fraction_hi_int >> 9, at most 2^52, added into the bits of 1.0 (exact, and
    // 2^52 carries into the exponent to give 2.0). Represents (fraction_hi_int >> 9) * 2^-52.
    let frac_hi_bits = fraction_hi_int.shri::<9>() + V::Bits::splat(0x3FF0_0000_0000_0000);
    let frac_hi = V::from_bits(frac_hi_bits) - V::ONE;

    // frac_lo: bottom 9 bits of fraction_hi_int | top 43 bits of low_bits, less the half unit:
    // residual * 2^-104, exact since |residual| <= 2^51. The last 21 bits follow at 2^-125.
    let residual = (fraction_hi_int & V::Bits::splat(0x1FF)).shli::<43>() | low_bits.shri::<21>();
    let frac_lo_int: V::SignedBits = (residual - V::Bits::splat(0x0008_0000_0000_0000)).cast();
    let frac_tail_int: V::SignedBits = (low_bits & V::Bits::splat(0x1F_FFFF)).cast();
    let frac_lo = V::cast_from(frac_lo_int) * crate::const_splat!(f64: hexf::hexf64!("0x1.0p-104"))
        + V::cast_from(frac_tail_int) * crate::const_splat!(f64: hexf::hexf64!("0x1.0p-125"));

    // Center from [0, 1) to [-0.5, 0.5) to match Cody-Waite's round().
    // Only frac_hi needs adjustment, and frac_lo is unchanged since
    // (frac_hi - 1) + frac_lo = old_total - 1.
    let needs_round = frac_hi.cmp_ge(V::HALF);
    let frac_hi = frac_hi.sub_c(needs_round, V::ONE);
    q_ph = q_ph.add_c(needs_round.cast(), V::Bits::ONE);

    // Multiply by π/2 as double-double.
    // π/2 = pi2_hi + pi2_lo where pi2_hi = f64(π/2) and pi2_lo = π/2 - f64(π/2).
    let pi2_hi = V::FRAC_PI_2;
    let pi2_lo = crate::const_splat!(f64: 6.123233995736766e-17);

    let x_hi = frac_hi * pi2_hi;

    // Recover rounding error via exact FMA, then add cross terms.
    // frac_lo * pi2_lo is O(2^-158), negligible.
    let x_lo = frac_hi.mul_add(pi2_hi, -x_hi) + frac_hi * pi2_lo + frac_lo * pi2_hi;

    // Close to a multiple of pi/2, frac_hi is a few units or zero and x_lo is not small beside it.
    let (x_hi, x_lo) = x_hi.two_sum(x_lo);

    (x_hi, x_lo, q_ph)
}

/// Shared Cody-Waite range reduction for double-precision trig functions, the
/// counterpart to `ps.rs`'s.
///
/// Reduces `xa` (absolute value, flushed) modulo pi/2 with a three-part pi/2, returning
/// `(x_hi, x_lo, quadrant_bits)`. Above the limit below, `Best` and higher hand off to
/// [`payne_hanek_reduction`], and `x_lo` is nonzero only for those lanes. Lower tiers
/// zero out-of-range lanes under `check_overflow` instead.
///
/// When `PI` is true this performs the sinpi/cospi reduction instead: the argument is
/// reduced in units of one half turn and scaled by pi afterwards, which needs no
/// extended-precision split.
#[inline(always)]
pub(crate) fn trig_range_reduction<P: Policy, V: FloatVectorWithBits<Element = f64>, const PI: bool>(
    mut xa: V,
) -> (V, V, V::Bits) {
    let mut is_large = V::Mask::FALSY;

    let y = if const { PI } {
        // sinpi/cospi have period 2, a power of two, so `x mod 2` is exact without a
        // division: `x - 2 trunc(x/2)`. Taken first, it keeps `2x` below 4, so the
        // quadrant cast below (only valid under 2^52 on some backends) never sees an
        // out-of-range value and `2x` cannot overflow.
        xa = (xa * V::HALF).trunc().nmul_adde(V::TWO, xa);
        xa + xa
    } else {
        // The limit means something different in each tier, so the two values differ.
        //
        // At Best+ it is a handoff: above it, Payne-Hanek takes over, so the limit is
        // the last point where Cody-Waite is still ~1 ulp.
        //
        // At <= Average it is a clamp to zero (there is no Payne-Hanek at those
        // tiers), so the limit is the last point where Cody-Waite still produces a
        // usable number, which is considerably further out.
        //
        // Ulp figures below are against mpmath, 400 points per binade, in ulp of the
        // output scale.
        is_large = xa.cmp_gt(if const { P::POLICY.precision.gt(PrecisionPolicy::Average) } {
            crate::const_splat!(<V> = <V: FloatVectorWithBits> f64: {
                match V::HAS_NATIVE_FMA {
                    // Cody-Waite holds 0.5-0.7 ulp through 2^48 and spikes in the
                    // 2^49 binade (7-77 ulp, sample-dependent, the error is
                    // spiky). Hand off at 2^49.
                    tribool::True => 562949953421312.0, // 2^49
                    // Measured 0.5-0.7 ulp all the way to this limit with no
                    // degradation. Possibly conservative, since the truncated-split
                    // path is documented valid to |x| ~ 3.4e9, but handing off early
                    // only costs speed. Indeterminate takes this arm too (the
                    // threshold is compile-time, so only definitely-fused may assume it).
                    _ => 1e7,
                }
            })
        } else {
            crate::const_splat!(<V> = <V: FloatVectorWithBits> f64: {
                match V::HAS_NATIVE_FMA {
                    // Unclamped Cody-Waite still delivers ~35 bits through the
                    // 2^51 binade and fails abruptly at 2^52 (2.1e5 ulp -> 8.6e15
                    // ulp). 2^52 is also where consecutive f64 values become >= 1
                    // apart and the quotient stops being representable at all.
                    tribool::True => 4503599627370496.0, // 2^52
                    // Without FMA the error has no sudden jump. It grows in
                    // proportion to x (5.3e11 ulp at 2^40, doubling per binade) up
                    // to 2^52. So this is a chosen bits budget rather than a
                    // measured validity limit: 1e13 keeps roughly 11 bits of the
                    // result. Indeterminate takes this arm too.
                    _ => 1e13,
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

    let y = y.round();

    let mut q = V::Bits::fast_cast_from(y);

    // pi/2 split into three parts for extended precision modular arithmetic
    let dp1 = crate::const_splat!(f64: 7.853981554508209228515625E-1 * 2.0);
    let dp2 = crate::const_splat!(f64: 7.94662735614792836714E-9 * 2.0);
    let dp3 = crate::const_splat!(f64: 3.06161699786838294307E-17 * 2.0);

    // Reduce by extended precision modular arithmetic
    // x = ((xa - y * DP1) - y * DP2) - y * DP3;
    // or if calculating sinpi/cospi:
    // x = pi * (xa - y * 0.5)
    let mut x = if const { PI } {
        y.nmul_adde(V::HALF, xa).scale(FloatConsts::PI)
    } else if const { matches!(V::HAS_NATIVE_FMA, tribool::True) } {
        // if true FMA is available, we only have to do two FMAs
        y.nmul_add(dp3, y.nmul_add(dp2 + dp1, xa))
    } else {
        // `((xa - y * dp1) - y * dp2) - y * dp3` via `nmul_adde`, not bare operators.
        // Same arithmetic (no fused multiply on this branch), but bare operators let
        // `algebraic-scalar` factor the products into `y * (dp1 + dp2 + dp3)`, which
        // rounds the split constant back to one word.
        y.nmul_adde(dp3, y.nmul_adde(dp2, y.nmul_adde(dp1, xa)))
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
fn sincos_d_internal<P: Policy, V: FloatVectorWithBits<Element = f64>, const PI: bool>(xx: V) -> (V, V) {
    let xa = xx.abs().flush_denormals::<P>();

    let (x, x_lo, q) = trig_range_reduction::<P, V, PI>(xa);

    // Taylor expansion of sin and cos, valid for -pi/4 <= x <= pi/4
    let x2 = x * x;
    let x4 = x2 * x2;

    let mut s = x2.poly_rev_p::<P, _>(&[
        1.58962301576546568060E-10,
        -2.50507477628578072866E-8,
        2.75573136213857245213E-6,
        -1.98412698295895385996E-4,
        8.33333333332211858878E-3,
        -1.66666666666666307295E-1,
    ]);

    let mut c = x2.poly_rev_p::<P, _>(&[
        -1.13585365213876817300E-11,
        2.08757008419747316778E-9,
        -2.75573141792967388112E-7,
        2.48015872888517045348E-5,
        -1.38888888888730564116E-3,
        4.16666666666665929218E-2,
    ]);

    let mut x0 = x;

    if const { P::POLICY.precision.ge(PrecisionPolicy::Best) } {
        x0 += x_lo; // fold in the Payne-Hanek low word for Best+ precision
    }

    s = s.mul_adde(x2 * x, x0); // s = x + (x * x2) * s;
    c = c.mul_adde(x4, x2.nmul_adde(V::HALF, V::ONE)); // c = 1.0 - x2 * 0.5 + (x2 * x2) * c;

    if const { P::POLICY.precision.ge(PrecisionPolicy::Best) } {
        c = x.nmul_adde(x_lo, c); // d cos = -sin ~= -x for the low word
    }

    // swap sin and cos if odd quadrant
    let swap = (q & V::Bits::ONE).cmp_ne(V::Bits::ZERO);

    let sin1 = swap.select(c, s);
    let cos1 = swap.select(s, c);

    let signcos = V::from_bits(((q + V::Bits::ONE) & V::Bits::splat(2)) << 62);

    if const { PI && is_reference::<P>() } {
        // IEEE 754-2019 zero signs (as C23 `sinpi`/`cospi`): `sinPi(n)` takes `x`'s sign and
        // `cosPi(n + 1/2)` is `+0`, where the quadrant sign alone would give `-0` for odd
        // `n`. Apply the quadrant sign, turn any `-0` into `+0` with a strict `+ 0` (a plain
        // add is `nsz`-foldable under `algebraic-scalar`), then `x`'s sign.
        let sin = sin1.mul_sign(V::from_bits(q << 62)).two_sum(V::ZERO).0.mul_sign(xx);
        let cos = (cos1 ^ signcos).two_sum(V::ZERO).0;
        return (sin, cos);
    }

    let signsin = V::from_bits(q << 62) ^ xx;

    // combine signs
    (sin1.mul_sign(signsin), cos1 ^ signcos)
}

/// `base^y * 2^-shift` for a fixed base (`- 1` with `M1`): the exp family's entry, with
/// the backend's native `exp`/`exp2` at the policy's level. `Transcendentals` takes the
/// plain forms. `M1` as the native value minus one (cancelling near zero) needs `All`.
#[inline(always)]
fn exponential_d<V, P, B, const M1: bool>(y: V, shift: V) -> V
where
    V: FloatVectorWithBits<Element = f64>,
    P: Policy,
    B: Base<f64>,
{
    if const {
        !is_reference::<P>()
            && P::POLICY
                .use_native
                .ge(if M1 { UseNative::All } else { UseNative::Transcendentals })
            && V::NATIVE_CAP.has(NativeCapability::EXP2)
    } {
        let s = pow2n_d::<V>(-shift);
        let r = if const { !B::NATURAL } {
            // Base 2: `y - shift` is the whole argument.
            unsafe { (y - shift).native_exp2::<P>() }
        } else if const { B::LOG_FACTOR == 1.0 && V::NATIVE_CAP.has(NativeCapability::EXP) } {
            (unsafe { y.native_exp::<P>() }) * s
        } else {
            // `log2(base) = log2(e) / log_base(e)`, folded at compile time.
            unsafe {
                y.mul_adde(V::splat(const { core::f64::consts::LOG2_E / B::LOG_FACTOR }), -shift)
                    .native_exp2::<P>()
            }
        };
        return if const { M1 } { r - s } else { r };
    }

    power_d_internal::<V, P, Fixed<B>, M1>(V::ZERO, y, shift)
}

/// `base^y * 2^-shift`, minus one if `M1`, for float64: the whole power family.
///
/// `x^y = 2^(y log2 x)`. The base kind `K` decides where `log2(base)` comes from, and the
/// tail is common: the total `y log2(base)` is split into an integer `ee` (which becomes
/// the result's exponent field, less `shift`) and a fraction `f` in `[-1/2, 1/2]` through
/// `2^f`'s Taylor series. `M1` takes the small answer straight from the polynomial on the
/// lanes where `ee - shift` is zero, so `x^y - 1` never cancels.
///
/// Two log cores: `Average` and above take fdlibm's `atanh` form as two words (f64
/// `Average` is what people reach for by default, so it gets the accurate log), and `Medium`
/// and below Agner's rational polynomial as one word. `OnePlus` forms `1 + x` as two words
/// and adds `lo / (hi ln 2)` to the log. `Fixed` skips the core, `log2(base)` being a
/// two-word constant.
///
/// The two-word path uses strict error-free transformations for its residuals: an
/// estimating `mul_sube` is two roundings on a backend without a hardware FMA, and a
/// residual formed that way is noise. The `ef * y` remainder at `ef * y ~ 770` is then off
/// by an ulp of 770, hundreds of ulp of the result (237 on the scalar backend without
/// `+fma`, `thermite-special/tests/audit_ulps.rs`). With a hardware FMA the strict
/// primitives are the same single instruction as the estimating ones.
#[inline(always)]
fn power_d_internal<V, P, K, const M1: bool>(x: V, y: V, shift: V) -> V
where
    V: FloatVectorWithBits<Element = f64>,
    P: Policy,
    K: PowerBase<f64>,
{
    // `libm` has the plain `pow` and nothing else of this family. The scaled, minus-one and
    // `1 + x` forms composed from it would overflow early or cancel, so they (and any shifted
    // lane, below) take the kernel, which is the most accurate form there is.
    if const { is_reference::<P>() && matches!(K::KIND, PowerBaseKind::Dynamic) && !M1 } && shift.is_all_zero() {
        return map2(x, y, libm::pow);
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
        let s = pow2n_d::<V>(-shift);
        let r = if const { V::NATIVE_CAP.has(NativeCapability::POWF) } {
            (unsafe { x1.native_powf::<P>(y) }) * s
        } else {
            unsafe { y.mul_adde(x1.native_log2::<P>(), -shift).native_exp2::<P>() }
        };
        return if const { M1 } { r - s } else { r };
    }

    // The base as one word, for the special cases, and the reduction `2^k 2^f`. The
    // kind owns both (`OnePlus` forms `1 + x` as two words inside its reduction).
    let x0 = K::base(x);
    let (k, f, f_lo) = K::reduce::<P, V>(x, y);

    let r = power_reduced_d::<V, P, K, M1>(x0, y, k, f, f_lo, shift);

    if const { is_reference::<P>() && matches!(K::KIND, PowerBaseKind::Dynamic) && !M1 } {
        // An unshifted lane is libm's whatever its neighbours hold.
        return shift.cmp_eq(V::ZERO).select(map2(x, y, libm::pow), r);
    }

    if const { P::POLICY.check_overflow && matches!(K::KIND, PowerBaseKind::OnePlus) } {
        // `x^0 = 1` holds for a NaN `x`, but `compound` is invalid below -1 even at `y = 0`,
        // and `x0` is NaN for both.
        return x.cmp_lt(V::NEG_ONE).select(V::NAN, r);
    }

    r
}

/// The second half of [`power_d_internal`], from a finished reduction: `2^(k - shift)`
/// times the series of `f`, the special cases from `x0` (the base as one word) and `y`.
/// Behind `SpecializedExperimentalMath::power_reduced`, which is how a composite element
/// (`Dual`, `Complex`) reduces in its own arithmetic and finishes on the real kernel.
/// `K` is only its kind here.
#[inline(always)]
fn power_reduced_d<V, P, K, const M1: bool>(x0: V, y: V, k: V, f: V, f_lo: V, shift: V) -> V
where
    V: FloatVectorWithBits<Element = f64>,
    P: Policy,
    K: PowerKind,
{
    let x1 = x0.abs();

    // The shift rides the integer part: exact, and `x^y * 2^-shift` is then right
    // where `x^y` alone would have left the format.
    let ee = k - shift;

    // x^0 == 1 for every x, NaN and infinity included, times the shift: `2^-shift`
    // exactly (`exph(0)` is 1/2). Also the `M1` form's unit. Two factors, since the shift
    // may leave the exponent field: a subnormal unit, 0 or inf, never a wrapped sign.
    let (s1, s2) = pow2n_d_safe::<V>((-shift).clamp(crate::const_splat!(f64: -2046.0), crate::const_splat!(f64: 2046.0)));
    let one_shifted = s1 * s2;

    let (z, zm1, h, lo) = pow2_frac_d::<V, P, K, M1>(f, f_lo);

    // `M1` is `(x^y - 1) * 2^-shift`: `zm1 * 2^-shift` where the unshifted exponent is
    // zero and the result is the plain positive one (the only lanes where the
    // subtraction cancels), `r - 2^-shift` elsewhere: a larger exponent puts `x^y`
    // outside [1/2, 2), an odd power of a negative base puts it near -1, and the
    // special cases (NaN, 0, inf) subtract to themselves.
    // A macro over a free `#[inline(always)]` fn, not a closure: LLVM outlines a closure
    // past a few ops, and an outlined closure has no target features, so every intrinsic
    // in it becomes a `call` (seen on `exp_m1` at `Precision`).
    macro_rules! finish {
        // `r` may hold a special case's answer, which `zm1` knows nothing about. First, or
        // `special (..)` would match `$r:expr` as a call.
        (special $r:expr) => {
            power_finish_d::<V, K, M1, true>($r, k, zm1, y, one_shifted)
        };
        ($r:expr) => {
            power_finish_d::<V, K, M1, false>($r, k, zm1, y, one_shifted)
        };
    }

    // One scale while every lane's `2^ee` fits the exponent field, and `ee <= -1076` as an
    // exact 0 (below half the smallest subnormal), as in `ps.rs`. Each arm is the two-scale
    // arm's below with `a * b` formed up front, which is exact wherever it fits, so normal
    // results are bit-identical to it.
    if const { P::POLICY.precision.gt(PrecisionPolicy::Medium) && !P::POLICY.avoid_branching } {
        let zero_lane = ee.cmp_le(crate::const_splat!(f64: -1076.0));
        let fits = ee.abs().cmp_le(crate::const_splat!(f64: 1022.0));

        // A runtime base also needs no special case of its own: positive, finite, and
        // not a flushed subnormal. A non-finite `y` already fails `fits` through `ee`.
        let ok = if const { matches!(K::KIND, PowerBaseKind::Fixed) } {
            fits | zero_lane
        } else {
            let positive = if const { matches!(P::POLICY.denormal_behavior, DenormalBehavior::Preserve) } {
                x0.cmp_gt(V::ZERO)
            } else {
                x0.cmp_ge(crate::const_splat!(f64: 2.2250738585072014e-308)) // MIN_POSITIVE
            };
            positive & x0.is_finite() & (fits | zero_lane)
        };

        if crate::likely(ok.all()) {
            let n2 = pow2n_d::<V>(ee);

            let r = if const { K::NATURAL && P::POLICY.precision.ge(PrecisionPolicy::Best) } {
                lo.mul_adde(n2, h.two_prod(n2).0)
            } else if const { K::NATURAL } {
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
        // one field's limits. The clamp keeps each half in range. Past it,
        // `2^1023 * 2^1023` overflows and `2^-1023 * 2^-1023` underflows on their own,
        // which gives the correct inf and 0.
        let (a, b) = pow2n_d_safe::<V>(ee.clamp(crate::const_splat!(f64: -2046.0), crate::const_splat!(f64: 2046.0)));
        // A natural fraction arrives as `z - 1` and takes its 1 from the scale, fused.
        // Strict multiplies: the halves exist so that `a * b` is never formed, and
        // `algebraic-scalar` may re-bracket `(z * a) * b` into `z * (a * b)`, which
        // overflows at the top of the range.
        let r = if const { K::NATURAL && P::POLICY.precision.ge(PrecisionPolicy::Best) } {
            // `z = h + lo` with `h * a` exact (`a` is a normal power of two wherever the
            // result is normal), so the multiply-add is the one rounding before `b`.
            lo.mul_adde(a, h.two_prod(a).0).two_prod(b).0
        } else if const { K::NATURAL } {
            zm1.mul_adde(a, a).two_prod(b).0
        } else {
            z.two_prod(a).0.two_prod(b).0
        };
        // Past the field the answer is inf or 0 whatever `z` holds: at `x ~ 1e37` the
        // two-part `ln 2` reduction is meaningless and the polynomial of that garbage can
        // come out negative (`(0.001)_1e35` would read `-inf`). The masks below force it.
        (
            r,
            ee.cmp_gt(crate::const_splat!(f64: 2046.0)),
            ee.cmp_lt(crate::const_splat!(f64: -2046.0)),
        )
    } else {
        // One scale, saturated at the field's edge: the tier flushes anyway, and an
        // unclamped field wraps into the sign bit when the range gate is compiled out
        // (`langevin(1000)` at `UltraPerformance` would read 2e-3 relative). The masks
        // give the gated policies exact 0 and inf.
        //
        // Known limitation: `k = round(t)` reaches 1024 just below overflow, which the
        // clamp turns into 2^1023, so the top half-binade (results in [2^1023.5, 2^1024),
        // `exp(x)` for x in [709.09, 709.78]) comes back HALVED. Accepted at this tier.
        // The fix, if wanted: double those lanes, exact (`r + r` of a true overflow is inf).
        //
        //     let r = r.add_c(ee.cmp_ge(crate::const_splat!(f64: 1024.0)), r);
        let n2 = pow2n_d::<V>(ee.clamp(crate::const_splat!(f64: -1023.0), crate::const_splat!(f64: 1023.0)));
        let r = if const { K::NATURAL } {
            zm1.mul_adde(n2, n2)
        } else {
            z * n2
        };

        (
            r,
            ee.cmp_ge(crate::const_splat!(f64: 1024.0)),
            ee.cmp_le(crate::const_splat!(f64: -1023.0)),
        )
    };

    if const { !P::POLICY.check_overflow } {
        // Kept even on the fast path: a non-finite base leaves garbage in the log. A
        // fixed base has no log, and `y == 0` reduces to `2^-shift` exactly on its own.
        if const { matches!(K::KIND, PowerBaseKind::Fixed) } {
            return finish!(z);
        }
        return finish!(y.cmp_eq(V::ZERO).select(one_shifted, z));
    }

    // check for special cases
    let xfinite = x0.is_finite();
    let yfinite = y.is_finite();
    let efinite = ee.is_finite();

    // `is_zero_or_subnormal` is right only while denormals are FLUSHED, where a
    // subnormal base really has become zero by this point. Under `Preserve` it would
    // route every subnormal base into the `x == 0` rule below and discard the log that
    // the subnormal lift above computed.
    let xzero = if const { matches!(P::POLICY.denormal_behavior, DenormalBehavior::Preserve) } {
        x0.is_zero()
    } else {
        x0.is_zero_or_subnormal()
    };
    // The sign bit, so `pow(-0, odd y)` keeps the minus sign (`pow(-0, -3) = -inf`).
    let xsign = x0.is_negative();

    if crate::unlikely((overflow | underflow).any()) {
        z = underflow.select(V::ZERO, z);
        z = overflow.select(V::INFINITY, z);
    }

    let yzero = y.cmp_eq(V::ZERO);
    let yneg = y.cmp_lt(V::ZERO);

    let mut yodd = V::ZERO;

    // A fixed base is the constant 2 here: finite, positive, nonzero, so its rules are
    // compiled out rather than left to fold. They would not: on x86 a compare of two
    // constants is still a `vcmppd` (an opaque intrinsic), and the dead masks, blends
    // and sign block would bloat the `exp` family's hot path.
    if const { !matches!(K::KIND, PowerBaseKind::Fixed) } {
        // pow_case_x0
        z = xzero.select(yneg.select(V::INFINITY, yzero.select(one_shifted, V::ZERO)), z);

        if xsign.any() {
            let yint = y.cmp_eq(y.round());
            // An odd integer is one whose half is not an integer, and the result is the
            // sign bit as a value. The float's low mantissa bit is not parity (`(-2)^3` would read
            // `+8`). Every |y| >= 2^53 is even.
            let yhalf = y * V::HALF;
            yodd = yhalf
                .cmp_ne(yhalf.round())
                .select(<V as FloatVector>::NEG_ZERO, V::ZERO);

            let z1 = yint.select(z | yodd, x0.cmp_eq(V::ZERO).select(z, V::NAN));

            yodd = yint.select(yodd, V::ZERO);

            z = xsign.select(z1, z);
        }
    }

    // x^0 == 1 for every (finite) x, and the x == 0 rule above only covered x == 0, so
    // without this the `not_special` fast return below leaks the log's garbage for a
    // non-finite base at y == 0. Not for a fixed base: `y == 0` reduces to `k = f = 0`
    // and the reconstruction is `2^-shift` exactly.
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
        // Base 2: `2^+inf` is inf, `2^-inf` is 0, an `ee` that overflowed from a huge
        // finite `y` the same, and a NaN `y` propagates. The general tail below is the same
        // answer through constant compares that do not fold (and cost registers).
        let z1 = efinite.select(z, yneg.select(V::ZERO, V::INFINITY));
        return finish!(y.is_nan().select(x0 + y, z1));
    }

    // handle special error cases: y infinite
    let z1 = (yfinite & efinite).select(
        z,
        x1.cmp_eq(V::ONE).select(
            one_shifted,
            (x1.cmp_gt(V::ONE) ^ y.is_negative()).select(V::INFINITY, V::ZERO),
        ),
    );

    // handle x infinite
    let z1 = xfinite.select(
        z1,
        yzero.select(
            one_shifted,
            yneg.select(
                yodd & z,         // 0.0 with the sign of z from above
                x1 | (x0 & yodd), // get sign of x0 only if y is odd integer
            ),
        ),
    );

    // Propagate NaN, except `pow(NaN, 0) = 1` (C99 / IEEE 754: `x^0 = 1` for
    // every x, and `z1` already holds it). Deliberately NOT the standard's
    // `pow(1, NaN) = 1`: a NaN exponent always propagates here.
    finish!(special (x0.is_nan().bitandnot(yzero) | y.is_nan()).select(x0 + y, z1))
}

/// The `M1` finish of [`power_d_internal`]: `r` as computed, or `(x^y - 1) * 2^-shift`.
///
/// `zm1 * 2^-shift` where the unshifted exponent is zero and the result is the plain
/// positive one (the only lanes where the subtraction cancels), `r - 2^-shift` elsewhere.
/// `expm1(-0) = -0`: the fused `f + f^2 P` returns `+0 + -0 = +0`, and on the `k == 0`
/// lanes this arm serves `f = y`, so `zm1` has `y`'s sign wherever it is nonzero and
/// OR-ing in `y`'s sign bit changes only that zero. Fixed bases only: `x^-0 - 1` is `+0`.
///
/// `SPECIAL` says `r` may be a special case's answer rather than the kernel's. An infinite
/// `r`, or `x^0`, is then right as it stands while `zm1` is built from the log of a zero or
/// infinite base, so those lanes take the subtraction (exactly 0 for `x^0`).
#[inline(always)]
fn power_finish_d<V: FloatVectorWithBits<Element = f64>, K: PowerKind, const M1: bool, const SPECIAL: bool>(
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
        near = near & r.is_finite() & y.cmp_ne(V::ZERO);
    }
    near.select(zm1 * one_shifted, r - one_shifted)
}

/// `P(r)` of `e^r - 1 = r + r^2 P(r)`: Taylor, `1 / k!` for `k = 13..2`.
#[inline(always)]
fn exp_taylor_d<V: FloatVectorWithBits<Element = f64>, P: Policy>(r: V) -> V {
    r.poly_rev_p::<P, _>(&[
        1.6059043836821613e-10,
        2.08767569878681e-09,
        2.505210838544172e-08,
        2.755731922398589e-07,
        2.7557319223985893e-06,
        2.48015873015873e-05,
        0.0001984126984126984,
        0.001388888888888889,
        0.008333333333333333,
        0.041666666666666664,
        0.16666666666666666,
        0.5,
    ])
}

/// `2^(f + f_lo)` for `|f| <= 1/2`, or `e^(f + f_lo)` for `|f| <= ln2 / 2` when the kind's
/// fraction is natural, as `(z, zm1, h, lo)`: `zm1 = z - 1` from the polynomial without its
/// leading 1 (zero on the forms that never read it), and at `Best` for the natural kinds
/// `h + lo = z` with `h * 2^n` exact, so the reconstruction `lo * 2^n + h * 2^n` rounds
/// once. Both series are Taylor to degree 13 with `c0 = 1`. Base 2 uses `ln2^k / k!` from
/// mpmath, where rounding `c1 = ln 2` costs 2^-55 relative times `|f| <= 1/2`, which is
/// negligible. Base e uses `1 / k!` with `c1 = 1` exact. `f_lo` is ignored at `Medium` and
/// below.
#[inline(always)]
fn pow2_frac_d<V: FloatVectorWithBits<Element = f64>, P: Policy, K: PowerKind, const M1: bool>(
    f: V,
    f_lo: V,
) -> (V, V, V, V) {
    if const { K::NATURAL } {
        // `e^r - 1 = r + r^2 P(r)`: the leading term exact and the polynomial on the rest.
        // The reconstruction fuses the 1 into the scale (`zm1 * n2 + n2`), which is one
        // rounding fewer than adding it here.
        if const { P::POLICY.precision.gt(PrecisionPolicy::Medium) } {
            // `e^(f + f_lo) - 1 = f + s`, `s = f_lo + r^2 P(r)` with `r = f + f_lo`
            // rounded only inside the quadratic term, where its error is scaled by `r`.
            let r = f + f_lo;
            let s = exp_taylor_d::<V, P>(r).mul_adde(r * r, f_lo);
            let zm1 = f + s;

            if const { P::POLICY.precision.ge(PrecisionPolicy::Best) } {
                // `1 + f = h + e1` exactly (Fast2Sum, `|f| < 1`), so `h + (s + e1)` is the
                // whole value and only the final multiply-add rounds.
                let (h, e1) = V::ONE.fast_two_sum(f);
                return (zm1 + V::ONE, zm1, h, s + e1);
            }

            return (zm1 + V::ONE, zm1, V::ONE, zm1);
        }

        let zm1 = exp_taylor_d::<V, P>(f).mul_adde(f * f, f);
        return (zm1 + V::ONE, zm1, V::ONE, zm1);
    }

    // `2^f - 1 = f P(f)`.
    let p = f.poly_rev_p::<P, _>(&[
        1.3691488853904128e-12,
        2.5678435993488206e-11,
        4.4455382718708116e-10,
        7.054911620801123e-09,
        1.01780860092397e-07,
        1.321548679014431e-06,
        1.5252733804059841e-05,
        0.0001540353039338161,
        0.0013333558146428443,
        0.009618129107628477,
        0.05550410866482158,
        0.24022650695910072,
        0.6931471805599453,
    ]);

    // Only the power kinds carry a low word. A fixed log2 base (base 2) has none and keeps
    // the one-polynomial forms below at every tier.
    if const {
        P::POLICY.precision.gt(PrecisionPolicy::Medium)
            && !matches!(K::KIND, PowerBaseKind::Fixed)
            && (M1 || P::POLICY.precision.eq(PrecisionPolicy::Average))
    } {
        // `2^(f + f_lo) - 1 = f P(f) + c 2^f` to first order, `c = f_lo ln 2` (`f_lo` is a
        // few ulp of the unreduced total, so not below `f`'s last bit). `c 2^f` from the
        // rounded `f P(f)` is exact enough, and `zm1` rounds once at its own scale before
        // the 1 goes on. Keeping the 1 out of the polynomial matters under Estrin, where
        // it would not be the last addition.
        let c = f_lo * V::LN_2;
        let zm1 = p.mul_adde(f, c.mul_adde(p * f, c));
        return (zm1 + V::ONE, zm1, V::ONE, zm1);
    }

    // `Best`'s Horner adds the 1 last, with the product exact inside the FMA, so rounding
    // `f + f_lo` once costs less than a separate rounding of `zm1` would.
    let f = if const { P::POLICY.precision.gt(PrecisionPolicy::Medium) && !matches!(K::KIND, PowerBaseKind::Fixed) } {
        f + f_lo
    } else {
        f
    };

    if const { M1 } {
        let zm1 = p * f;
        (zm1 + V::ONE, zm1, V::ONE, zm1)
    } else {
        // The 1 inside the polynomial, not a separate multiply-add: the evaluation
        // policy's scheme is chosen over the whole coefficient list.
        let z = f.poly_rev_p::<P, _>(&[
            1.3691488853904128e-12,
            2.5678435993488206e-11,
            4.4455382718708116e-10,
            7.054911620801123e-09,
            1.01780860092397e-07,
            1.321548679014431e-06,
            1.5252733804059841e-05,
            0.0001540353039338161,
            0.0013333558146428443,
            0.009618129107628477,
            0.05550410866482158,
            0.24022650695910072,
            0.6931471805599453,
            1.0,
        ]);
        (z, V::ZERO, V::ONE, V::ZERO)
    }
}

/// `log2(x)` (`log2(1 + x)` with `ONE_PLUS`) as `(x0, l2, l2_lo, ef)`: the base as one
/// word, the mantissa's log2 as two words (one below `Average`, or whenever `TWO_WORD`
/// is off: a plain log has a one-word answer and does not pay for the second) and the
/// exponent. The core shared by [`pow_reduce_d`] and [`log_reduce_d`].
#[inline(always)]
fn log_words_d<V, P, const ONE_PLUS: bool, const TWO_WORD: bool, const NATURAL: bool>(x: V) -> (V, V, V, V)
where
    V: FloatVectorWithBits<Element = f64>,
    P: Policy,
{
    // The base as `x0 + x_lo`. `ONE_PLUS` keeps `x`'s low bits, which `powf(1 + x, y)`
    // would round away.
    let (x0, x_lo) = if const { ONE_PLUS } {
        V::ONE.two_sum(x)
    } else {
        (x, V::ZERO)
    };

    // A subnormal base has no exponent field to split, so `fraction2`/`exponent`
    // cannot reduce it and the kernel hands back garbage (`powf(1.375e-39, -1.33e-16)`
    // would return `inf` where the answer is 1.0). This is harmless while denormals are
    // flushed (the call below, and the default), but wrong once they are preserved.
    // Same shape as `ln_d_internal`: lift into the normal range by 2^54, then take those
    // 54 powers of two back out of the exponent with one masked subtract on `ef`.
    let mut x1 = x0.abs().flush_denormals::<P>();

    let mut lifted = GenericMask::FALSY;

    if const { matches!(P::POLICY.denormal_behavior, DenormalBehavior::Preserve) } {
        lifted = x1.is_subnormal();
        x1 = x1.mul_c(lifted, crate::const_splat!(f64: hexf::hexf64!("0x1.0p54")));
    }

    // `log2(x1) = ef + l2 + l2_lo`, with the mantissa's log2 as two words at `Average`
    // and above, one word at `Medium` and below (`l2_lo` zero and folded away).
    let (mut l2, mut l2_lo, mut ef) = if const { TWO_WORD && P::POLICY.precision.ge(PrecisionPolicy::Average) } {
        // fdlibm's log (e_pow.c): the mantissa `m` in [1, 2) is reduced against a
        // centre `bp` in {1, 3/2}: `bp = 1` below sqrt(3/2), `bp = 3/2` up to
        // sqrt(3), and above sqrt(3) the mantissa is halved (exponent + 1) and
        // `bp = 1` again, so that
        //
        //   s = (m - bp) / (m + bp),  |s| <= 0.101,
        //   log2(m) = log2(bp) + 2 atanh(s) / ln 2 = log2(bp) + (2/(3 ln 2)) s (3 + s^2 + r),
        //   r = s^4 (L1 + s^2 L2 + ... + s^10 L6).
        //
        // This form is chosen for how small its single-rounded remainder is. In the
        // other core, the rational `x^3 P(x)/Q(x)` is `x^2/3` of the log (4% at
        // x = 0.36), and a power multiplies the log's relative error by `|y ln x|`,
        // up to 700: 10.8 ulp measured at x = 0.339, y = 534. Here `s` and `s^2` are
        // carried exactly as two words, and the only single-rounded piece, `r`, is
        // `s^4/3` of the total (under 4e-5). The six coefficients are fitted for this
        // range: at |s| = 0.101 they are good to 2^-69. A two-centre reduction
        // (|s| up to 0.143) allows only 2^-54, and a single centre (0.172) allows 40 ulp
        // of the log (both measured in exact arithmetic).
        //
        // Coefficients and reduction checked against `libm` 0.2.15 `src/math/pow.rs`
        // (fdlibm e_pow.c, SunPro): `L1..L6` verbatim. The split points there are the
        // mantissa words `0x3988E` and `0xBB67A`, i.e. 1.22475 and 1.73238, and the
        // exact roots used here sit just inside them. That source clears low words
        // for its exact products. This uses the error-free primitives instead. Both
        // work in log2, so the tail's integer extraction is one `round`.
        let m = fraction2(x1);
        let m = m + m; // [1, 2)
        let mut ef = exponent_f(x1);
        let upper = m.cmp_ge(crate::const_splat!(f64: 1.7320508075688772)); // sqrt(3)
        let m = upper.select(m * V::HALF, m);
        ef = ef.add_c(upper, V::ONE);
        let big = m.cmp_ge(crate::const_splat!(f64: 1.224744871391589)); // sqrt(3/2)
        let bp = big.select(crate::const_splat!(f64: 1.5), V::ONE);

        let num = m - bp; // exact: bp is within a factor of two of m

        // Fast2Sum is exact when the first operand's exponent is at least the
        // second's: `bp` is 1 or 3/2, and `m` is in [0.866, 1.225) against 1 and
        // [1.225, 1.732) against 3/2, never a binade above it. (`m` first costs 5 ulp:
        // below sqrt(3/2) the halved `m` sits under 1.)
        let (den, den_lo) = bp.fast_two_sum(m);

        // One division, as fdlibm: `s = num * (1/den)` is within an ulp or two and
        // its error goes into `s_lo` exactly, `num - p` being exact by Sterbenz.
        // `two_quot` plus a second divide for `s_lo` cost twice the divides for the
        // same `s + s_lo`.
        let rden = V::ONE / den;
        let s = num * rden;
        let (p, p_lo) = s.two_prod(den);
        // `num - p` first (exact by Sterbenz), then `p_lo`, then `s den_lo`. Every join is
        // strict, the last included: under `algebraic-scalar`, InstCombine reads only the
        // outer op's flags for `(X - Y) - Z -> X - (Y + Z)`, so a strict `s_r` consumed by an
        // algebraic subtract can become `num - ((p + s den_lo) + p_lo)`, which rounds `p_lo`
        // away.
        let s_r = num.two_diff(p).0.two_diff(p_lo).0;
        let s_lo = s_r.two_diff(s * den_lo).0 * rden; // s_true = s + s_lo, to first order
        let (s2, s2_lo) = s.two_square();
        let s2_lo = (s + s).mul_adde(s_lo, s2_lo);

        let r = (s2 * s2)
            * s2.poly_rev_p::<P, _>(&[
                2.06975017800338417784e-01,
                2.30660745775561754067e-01,
                2.72728123808534006489e-01,
                3.33333329818377432918e-01,
                4.28571428578550184252e-01,
                5.99999999999994648725e-01,
            ]);

        // t = 3 + s^2 + r as two words, by two Fast2Sums (`3 >= s^2 >= r`: `|s| <= 0.101`).
        // fdlibm's single expression `r - ((t_h - 3) - s^2)` is the same pair of residuals,
        // but spelled in bare operators it is algebraically zero, and `algebraic-scalar`
        // may fold it away, costing powf hundreds of ulp.
        let three: V = crate::const_splat!(f64: 3.0);
        // The residuals join strictly too: an algebraic add of two Fast2Sum residuals may be
        // folded back through them to the operands they came from, which cancel.
        let (u3, u3_lo) = three.fast_two_sum(s2);
        let (t_h, t_e) = u3.fast_two_sum(r);
        let t_l = u3_lo.two_sum(t_e).0.two_sum(s2_lo).0;

        // u + v = s * t.
        let (u, u_lo) = s.two_prod(t_h);
        let v = s_lo.mul_adde(t_h, s.mul_adde(t_l, u_lo));
        let (p_h, p_l) = u.fast_two_sum(v);

        // The exponent term cancels the mantissa's log where `ef = -1` and `m > 1`
        // (`x` in [0.61, 0.87)): `-ln 2 + 0.55` leaves a quarter of either. A consumer
        // that takes `f` as one word would then see its rounding error amplified four
        // times (`ln(0.8276)` reads 2 ulp without this). So on those lanes `ln 2` (or `1`,
        // in log2) is folded into the constant term as two words and `ef` is returned as
        // zero. `f` is then the whole log, rounded once.
        let fold = ef.cmp_eq(crate::const_splat!(f64: -1.0));
        ef = ef.add_c(fold, V::ONE);

        macro_rules! dp {
            ($big:expr, $big_fold:expr, $fold:expr) => {
                fold.select(big.select($big_fold, $fold), big.select($big, V::ZERO))
            };
        }

        let (a_h, a_l, dp_h, dp_l) = if const { NATURAL } {
            // Natural: `ln m = ln bp + (2/3) s (3 + s^2 + r) = ln bp + 2s + (2/3) s (s^2 + r)`.
            // `2s` is exact as two words. The rest is `s^3`-sized, so its one-word `2/3`
            // rounds below `2^-60` of the total. Plus `ln(3/2)` as two words (mpmath) on
            // the lanes that took the 3/2 centre, and `ln(3/4)` / `-ln 2`
            // on the folded lanes.
            let q = (s * (s2 + r)) * crate::const_splat!(f64: 2.0 / 3.0);
            let (a_h, a_l) = (s + s).fast_two_sum(q + (s_lo + s_lo));
            let _ = (p_h, p_l);
            (
                a_h,
                a_l,
                dp!(
                    crate::const_splat!(f64: 0.4054651081081644),
                    crate::const_splat!(f64: -0.2876820724517809),
                    crate::const_splat!(f64: -0.6931471805599453)
                ),
                dp!(
                    crate::const_splat!(f64: -2.8811380259626426e-18),
                    crate::const_splat!(f64: -2.607160616442564e-17),
                    crate::const_splat!(f64: -2.3190468138462996e-17)
                ),
            )
        } else {
            // Times 2/(3 ln 2), as two words (mpmath), plus log2(3/2) as two
            // words on the lanes that took the 3/2 centre, and `log2(3/4)` / `-1` folded.
            let c_h: V = crate::const_splat!(f64: 0.9617966939259756);
            let c_l: V = crate::const_splat!(f64: 5.0577616648125907e-17);
            let (a_h, a_l) = p_h.two_prod(c_h);
            let a_l = p_l.mul_adde(c_h, p_h.mul_adde(c_l, a_l));
            (
                a_h,
                a_l,
                dp!(
                    crate::const_splat!(f64: 0.5849625007211562),
                    crate::const_splat!(f64: -0.4150374992788438),
                    crate::const_splat!(f64: -1.0)
                ),
                dp!(
                    crate::const_splat!(f64: -5.224490061390109e-18),
                    crate::const_splat!(f64: -5.224490061390109e-18),
                    V::ZERO
                ),
            )
        };

        // Fast2Sum: `|dp_h|` is 0.585 / 0.415 / 1 (0.405 / 0.288 / 0.693) or zero,
        // `|a_h|` at most 0.29 (0.2), so the first operand's exponent is never below.
        // (A zero first operand is exact too.)
        let (l2, e) = dp_h.fast_two_sum(a_h);
        // Strict: `e` is a residual, and an algebraic add can fold it away (see `t_l`).
        let l2_lo = e.two_sum(a_l).0.two_sum(dp_l).0;

        (l2, l2_lo, ef)
    } else {
        let mut x = fraction2(x1);

        let blend = x.cmp_gt(crate::const_splat!(f64: SQRT_2 / 2.0));

        x.add_assign_c(!blend, x); // conditional assign, only if blend is false
        x -= V::ONE;

        let x2 = x * x;

        #[rustfmt::skip]
        let lg1 = (x2 * x) * x.poly_rational_n_p::<P, _, _>(
            &[
                2.0039553499201281259648E1,
                5.7112963590585538103336E1,
                6.0949667980987787057556E1,
                2.9911919328553073277375E1,
                6.5787325942061044846969E0,
                4.9854102823193375972212E-1,
                4.5270000862445199635215E-5,
            ],
            &[
                6.0118660497603843919306E1,
                2.1642788614495947685003E2,
                3.0909872225312059774938E2,
                2.2176239823732856465394E2,
                8.3047565967967209469434E1,
                1.5062909083469192043167E1,
                1.0,
            ],
        );

        // add initial terms to expansion
        let lg = V::HALF.nmul_adde(x2, x) + lg1; // lg = (x - 0.5f * x2) + lg1;
        let ef = exponent_f(x1).add_c(blend, V::ONE);

        (
            if const { NATURAL } {
                lg
            } else {
                lg.scale(FloatConsts::LOG2_E)
            },
            V::ZERO,
            ef,
        )
    };

    if const { ONE_PLUS } {
        // log2(hi + lo) = log2(hi) + lo / (hi ln 2) to first order. `lo / hi` is at most
        // an ulp, so the second-order term is below working precision. The sign of `lo`
        // follows `x0` because the core took `|x0|`. Not lifted: a subnormal `1 + x` has
        // `x = -1` to within the format and `lo = 0`.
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
        ef = ef.sub_c(lifted, crate::const_splat!(f64: 54.0));
    }

    (x0, l2, l2_lo, ef)
}

/// `log2(x)` (`log2(1 + x)` with `ONE_PLUS`) as `(k, f)`, `k` the exact integer part and
/// `f` the mantissa's log2 rounded once: the `SpecializedTranscendentalMath::log_reduce`
/// override, the log direction's mirror of [`pow_reduce_d`]. The log's own special
/// cases are on `k`: `0 -> -inf`, negative or NaN `-> NaN`, `inf -> inf`, `f` zero there.
#[inline(always)]
fn log_reduce_d<V, P, const ONE_PLUS: bool, const NATURAL: bool>(x: V) -> (V, V)
where
    V: FloatVectorWithBits<Element = f64>,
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
            map1(x, libm::log1p)
        } else {
            map1(x, libm::log)
        };
        let l2 = l.scale(LOG2_E);
        let k = l2.round();
        let f = if const { NATURAL } {
            k.nmul_adde(V::LN_2, l)
        } else {
            l2 - k
        };
        return (k, l.is_finite().select(f, V::ZERO));
    }

    // `Worst`: the log as a straight line through the bit pattern, `bits * 2^-52 - 1023`
    // less fastapprox's `fasterlog2` offset 0.05730496 (`m - 1` under-reads `log2 m` on
    // [1, 2) by up to 0.086, and the offset centres it): the f64 twin of `ps.rs`'s. No
    // special cases, like the f32 `Worst` `ln`. `k` is zero and the whole value rides
    // `f`, which every `from_log2` accepts.
    if const { P::POLICY.precision.eq(PrecisionPolicy::Worst) } {
        let x1 = if const { ONE_PLUS } { x + V::ONE } else { x };
        let l = V::cast_from(V::SignedBits::from_bits(x1)).mul_sube(
            crate::const_splat!(f64: hexf::hexf64!("0x1.0p-52")),
            crate::const_splat!(f64: 1022.94269504),
        );
        return (V::ZERO, if const { NATURAL } { l * V::LN_2 } else { l });
    }

    // The two-word core above `Average` (1 ulp on `log2`, exact at powers of two), and the
    // one-word rational at `Average` and `Medium`, the shipped `ln`'s class. `powf`
    // takes two words from `Average` up because it multiplies the log by `y`. A plain
    // log does not, and the two-word core has substantially more latency.
    let (x0, l2, l2_lo, ef) = if const { P::POLICY.precision.gt(PrecisionPolicy::Average) } {
        log_words_d::<V, P, ONE_PLUS, true, NATURAL>(x)
    } else {
        log_words_d::<V, P, ONE_PLUS, false, NATURAL>(x)
    };

    log_special_cases_d::<V, P>(x0, ef, l2 + l2_lo)
}

/// The log's special cases on `(k, f)`, behind a branch the common case skips (as the
/// shipped `ln`'s fixup): `0 -> -inf`, negative or NaN `-> NaN`, `inf -> inf`, `f` zero
/// there. Nothing under a policy without `check_overflow`.
#[inline(always)]
fn log_special_cases_d<V: FloatVectorWithBits<Element = f64>, P: Policy>(x0: V, k: V, f: V) -> (V, V) {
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

/// `x^y = 2^k 2^f` for float64 (`(1 + x)^y` with `ONE_PLUS`), the two-word reduction:
/// `log2` of the base as two words from [`log_words_d`], its product with `y` from exact
/// products, one `round`. Returns `(k, f, f_lo)` with `|f| <= 1/2` and `f_lo` the tail
/// (`-0.0` at `Medium` and below): the `SpecializedTranscendentalMath::pow_reduce` override.
///
/// The two-word path uses strict error-free transformations for its residuals: an
/// estimating `mul_sube` is two roundings on a backend without a hardware FMA, and a
/// residual formed that way is noise. The `ef * y` remainder at `ef * y ~ 770` is then off
/// by an ulp of 770, hundreds of ulp of the result (237 on the scalar backend without
/// `+fma`, `thermite-special/tests/audit_ulps.rs`). With a hardware FMA the strict
/// primitives are the same single instruction as the estimating ones.
#[inline(always)]
fn pow_reduce_d<V, P, const ONE_PLUS: bool>(x: V, y: V) -> (V, V, V)
where
    V: FloatVectorWithBits<Element = f64>,
    P: Policy,
{
    let (_, l2, l2_lo, ef) = log_words_d::<V, P, ONE_PLUS, true, false>(x);

    // `x^y = 2^(y log2 x)`: the integer part `k` and the fraction `f`.
    if const { P::POLICY.precision.gt(PrecisionPolicy::Medium) } {
        // One integer extraction and no two-word `ln 2` constants. The total is assembled
        // from exact products and one Fast2Sum, so `t - e` is exact and the low words
        // carry everything else.
        // `|ly| <= 0.79 |y| <= 0.79 |efy|` whenever `ef != 0`, and Fast2Sum with a
        // zero first operand is exact too, so the ordering holds on every lane.
        let (efy, efy_lo) = ef.two_prod(y);
        let (ly, ly_lo) = l2.two_prod(y);
        let ly_lo = l2_lo.mul_adde(y, ly_lo);

        let (t, t_lo) = efy.fast_two_sum(ly);
        let e = t.round();

        // `t - e` must come first (exact, `e` being `t` rounded): `(t + tails) - e` rounds
        // the tails at `ulp(t)`, up to an ulp of ~1000. Every join strict, since an algebraic
        // one can be folded back through a strict operand (see `log_words_d`), and `t_lo`
        // folded against `t` is zero. The tail stays a separate low word (`|tail|` is at
        // most a few ulp of `t`, far below `f`'s last bit), so the kernel folds it into
        // `2^f` instead of rounding `f + tail`.
        let tail = t_lo.two_sum(efy_lo).0.two_sum(ly_lo).0;
        (e, t.two_diff(e).0, tail)
    } else {
        // Single-word: `exp2(y * log2(x))` with the exponent's contribution `ef * y`
        // folded in by one FMA rather than rounded through `log2(x)` first. Error is
        // `|y log2 x|` ulps plus the log polynomial's, this tier's contract.
        let t = ef.mul_adde(y, l2 * y);
        let e = t.round();

        (e, t - e, <V as FloatVector>::NEG_ZERO)
    }
}

#[cfg(test)]
mod exp_scaled_tests {
    use super::*;
    use crate::Vector;
    use crate::math::policy::policies::{HighPerformance, Performance, Precision, UltraPerformance};

    type V = Vector<f64>;

    /// See the float32 twin. The shift moves only the power of two the polynomial is scaled
    /// by, so where `exp` is finite the two must agree **bit for bit** after scaling back:
    /// `2^-SCALE` is exact and the reduced argument is untouched.
    fn agrees_with_exp<P: Policy>() {
        for &x in &[-700.0f64, -100.0, -1.0, 0.0, 0.5, 1.0, 10.0, 100.0, 500.0, 709.0] {
            let plain = <V as SpecializedTranscendentalMath<f64>>::exp::<P>(V::splat(x)).extract::<0>();
            if !plain.is_finite() || plain == 0.0 {
                continue;
            }

            let scaled = <V as SpecializedTranscendentalMath<f64>>::exp_scaled::<P, 8>(V::splat(x)).extract::<0>();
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

    /// The range the scaled mode is for: `e^x` overflows float64 at 709.78, but `e^x * 2^-32`
    /// does not until 731.96. `sinhc`, `phi_n` and the unscaled Bessel `I` need that range.
    /// Expected values are `2^(x log2 e - 32)`, derived, not observed.
    #[test]
    fn scaled_reaches_past_exps_overflow() {
        for &x in &[710.0f64, 715.0, 720.0, 725.0, 730.0] {
            let got =
                <V as SpecializedTranscendentalMath<f64>>::exp_scaled::<Precision, 32>(V::splat(x)).extract::<0>();
            let want = (x * core::f64::consts::LOG2_E - 32.0).exp2();

            assert!(
                got.is_finite(),
                "exp_scaled::<32>({x}) = {got}, but e^{x} * 2^-32 = {want:e} is inside f64"
            );
            assert!(
                ((got - want) / want).abs() < 1e-12,
                "exp_scaled::<32>({x}) = {got:e}, want {want:e}"
            );
        }

        // And it must still overflow where the SCALED result itself does: 709.78 + 32 ln 2.
        let past =
            <V as SpecializedTranscendentalMath<f64>>::exp_scaled::<Precision, 32>(V::splat(733.0)).extract::<0>();
        assert!(past.is_infinite(), "exp_scaled::<32>(733) = {past}, should overflow");
    }
}
