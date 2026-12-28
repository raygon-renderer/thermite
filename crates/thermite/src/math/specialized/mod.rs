#![allow(clippy::excessive_precision, clippy::approx_constant)]

//! Element-parameterized implementations behind the public math traits.
//!
//! The traits in this module carry the actual
//! algorithms (polynomial approximations, range reductions, Newton iterations,
//! etc.) for `sin`, `exp`, `ln`, and the rest. Each is generic over an element
//! type `E`, and the corresponding public trait in [`crate::math`]
//! ([`CoreMath`](crate::math::CoreMath),
//! [`TranscendentalMath`](crate::math::TranscendentalMath), ...) is a thin shim
//! that simply forwards to the specialized method for its element type.
//!
//! # The element as the unit of specialization
//!
//! Splitting the implementation out by *element type* (rather than by vector or
//! backend) is what lets the math library extend to composite number systems.
//! A vector's element is not required to be a primitive `f32`/`f64`: it can
//! itself be a structured value, and a math implementation written against that
//! element flows through the exact same public traits.
//!
//! The motivating case is compensated (double-double) arithmetic: a
//! `Compensated` vector's "element" is itself a `Compensated` value, so
//! implementing the specialized traits for that element gives every
//! `Compensated` vector full transcendental support with no changes to generic
//! callers. `Complex` (in `thermite-complex`) and `Dual` (in `thermite-dual`) work
//! the same way: implementing the specialized math for a new element type gives
//! it the entire public math API.
//!
//! Most code should never name these traits directly. Bound on the public
//! `*Math` traits instead. They are documented here for implementors adding a
//! new element type.

use core::marker::PhantomData;

use crate::{
    element::{FloatElement, FloatElementWithBits},
    mask::*,
    math::{
        CoreMathWithPolicy, FloatConsts, PolyCoeffs, PrimalProjection, RealMathWithPolicy,
        TranscendentalMathWithPolicy, algorithms,
        policy::policies::{ExtraPrecision, LessPrecision},
    },
    register::NativeCapability,
    vector::{ops::BitAndNot, *},
};

// use super::MathWithPolicy;
use super::policy::{DenormalBehavior, Policy, PrecisionPolicy, UseNative};

use generic_array::{ArrayLength, GenericArray, typenum::Unsigned};

mod generic;

/// Public for `thermite-dual`, whose slice norms scale their values the way `hypot_s` does.
#[doc(hidden)]
pub use generic::pow2_scales;

/// Scalarized `libm` machinery for the [`Reference`](PrecisionPolicy::Reference) tier.
///
/// Public because the sibling crates wire their own reference arms with it
/// (`thermite-special` maps `erf`/`tgamma`/`lgamma` onto libm the same way), and
/// `#[doc(hidden)]` because that is the only audience. Depend on the tier's contract,
/// not on these helpers.
#[doc(hidden)]
pub mod reference;

use crate::math::policy::policies::MediumPrecision;

pub(crate) mod pd;
pub(crate) mod ps;

/// `AsFloatVectorWithBitsKernel` that calls `flush_denormals` on each input with the given policy.
pub struct FlushDenormals<P: Policy>(PhantomData<P>);

pub struct Smoothstep<const N: usize>(PhantomData<[crate::LargeInt; N]>);

pub trait SpecializedFloatMath<E: FloatElementWithBits>: FloatVectorWithBits<Element = E> {
    #[inline(always)]
    fn ldexp<P: Policy>(self, exp: Self::SignedBits) -> Self {
        if const { P::POLICY.use_native.ge(UseNative::Basic) && Self::NATIVE_CAP.has(NativeCapability::LDEXP) } {
            return unsafe { Self::native_ldexp(self, exp) };
        }

        // constants
        let mantissa_bits = <Self::Element as FloatElementWithBits>::MANTISSA_BITS;
        let exp_lsb_mask: Self::Bits = crate::const_splat!(<Self> = <S: FloatVectorWithBits>
            <S::Bits as GenericVector>::Element: <S::Element as FloatElementWithBits>::EXP_LSB_MASK);
        let sign_mantissa_mask: Self::Bits = crate::const_splat!(<Self> = <S: FloatVectorWithBits>
            <S::Bits as GenericVector>::Element: <S::Element as FloatElementWithBits>::SIGN_MANTISSA_MASK);
        let max_biased_exp: Self::SignedBits = crate::const_splat!(<Self> = <S: FloatVectorWithBits>
            <S::SignedBits as GenericVector>::Element: <S::Element as FloatElementWithBits>::MAX_BIASED_EXP);
        let exp_bias: Self::SignedBits = crate::const_splat!(<Self> = <S: FloatVectorWithBits>
            <S::SignedBits as GenericVector>::Element: <S::Element as FloatElementWithBits>::EXP_BIAS);

        // special handling for denormals when we want to preserve them, since the normal path would flush them to zero
        if const {
            matches!(P::POLICY.denormal_behavior, DenormalBehavior::Preserve if <Self::Element as FloatElement>::HAS_SUBNORMALS)
        } {
            // libm/musl-style product chain, branchless: peel off up to three
            // power-of-two factors. The chunk bounds are chosen so that
            // (a) every factor is a normal float, and (b) on the negative side
            // (`exp_min + sig_total`: -102 for f32, -969 for f64) the running
            // product cannot land subnormal until the FINAL multiply, so IEEE
            // gradual underflow rounds exactly once. Three chunks cover the
            // full useful range (max finite down past the smallest subnormal
            // and back). In the common case the first chunk absorbs the whole
            // exponent and the remaining two factors are an exact `* 1.0`.
            //
            // Wrap-free for extreme requests like `ldexp(x, i32::MIN)`: each
            // step subtracts a same-sign clamped chunk, moving `exp`
            // monotonically toward zero.
            let mant_p2 = Self::SignedBits::splat(unsafe {
                <E as FloatElementWithBits>::SignedBits::try_from(E::MANTISSA_BITS + 2).unwrap_unchecked()
            });
            let chunk_neg = mant_p2 - exp_bias; // exp_min + sig_total
            let chunk_pos = exp_bias;

            let mut exp = exp;
            let mut result = self;

            let mut i = 0;
            while i < 3 {
                let k = exp.max(chunk_neg).min(chunk_pos);
                result *= Self::from_bits((k + exp_bias) << mantissa_bits);
                exp -= k;
                i += 1;
            }

            if const { P::POLICY.check_overflow } {
                // preserve the exact input NaN payload rather than whatever the
                // multiplies quiet it into
                result = self.is_nan().select(self, result);
            }

            return result;
        }

        let bits: Self::Bits = self.into_bits();

        let biased_exp = Self::SignedBits::from_bits((bits >> mantissa_bits) & exp_lsb_mask);

        let mut exp = exp;

        if const { P::POLICY.check_overflow } {
            // Saturate the requested shift so `biased_exp + exp` cannot wrap
            // (e.g. `ldexp(1.0, i32::MAX)`); +-4*bias is already far past the
            // overflow/underflow thresholds, so saturation doesn't change results.
            let exp_limit = exp_bias.shli::<2>();
            exp = exp.max(-exp_limit).min(exp_limit);
        }

        // the true (unclamped) new biased exponent, wrap-free thanks to the saturation above
        let new_exp = biased_exp + exp;

        if const { !P::POLICY.check_overflow } {
            // garbage in, garbage out per the policy contract: assemble and return
            let sign_mantissa = Self::SignedBits::from_bits(bits & sign_mantissa_mask);
            return Self::from_bits((new_exp << mantissa_bits) | sign_mantissa);
        }

        // Checked tail. Both forms clamp the biased exponent, which already
        // lands on the right FIELD value for the special cases (0 on underflow,
        // MAX_BIASED_EXP on overflow), and then fix up the specials:
        // - out of range: zero the mantissa, so the clamped field reads as a
        //   signed zero / signed infinity (never the NaN a mantissa-preserving
        //   clamp would encode);
        // - zero/subnormal input (flushed on this path): zero the exponent
        //   field too, giving a signed zero regardless of the shift;
        // - non-finite input: force the exponent field to all-ones and keep the
        //   mantissa, so inf and NaN pass through (incl. `ldexp(inf, -k)`).
        //
        // Which lowering is cheaper depends on the hardware: the bit assembly
        // is 4 ternlogs plus mask fixups (one instruction each with AVX-512),
        // while without native ternary logic each ternlog expands to a DNF
        // chain and the blend form wins.
        let clamped_exp = new_exp.max(Self::SignedBits::ZERO).min(max_biased_exp);

        let zero_sub = biased_exp.cmp_eq(Self::SignedBits::ZERO);

        if const { <Self::SignedBits as BitwiseVector>::HAS_NATIVE_TERNLOG } {
            let out_of_range = new_exp.cmp_le(Self::SignedBits::ZERO) | new_exp.cmp_ge(max_biased_exp);
            let non_finite = biased_exp.cmp_eq(max_biased_exp);

            let keep_mantissa =
                GenericMask::ternlog::<{ crate::ternlog_imm!(!(A | B) | C) }>(out_of_range, zero_sub, non_finite);

            let ibits = Self::SignedBits::from_bits(bits);
            let sign_bit = Self::SignedBits::from_bits(<Self as FloatVector>::NEG_ZERO);
            let sign_mantissa = Self::SignedBits::from_bits(sign_mantissa_mask);
            let exp_field = max_biased_exp << mantissa_bits;

            // ibits & mantissa-field mask (= sign_mantissa & !sign), gated by keep_mantissa
            let mantissa =
                Self::SignedBits::ternlog::<{ crate::ternlog_imm!(A & B & !C) }>(ibits, sign_mantissa, sign_bit)
                    .zz(keep_mantissa);

            // clamped exponent field | forced all-ones field | mantissa
            let field = Self::SignedBits::ternlog::<{ crate::ternlog_imm!(A | B | C) }>(
                (clamped_exp << mantissa_bits).nz(zero_sub),
                exp_field.zz(non_finite),
                mantissa,
            );

            // (bits & SIGN) | field
            return Self::from_bits(Self::SignedBits::ternlog::<{ crate::ternlog_imm!((A & B) | C) }>(
                ibits, sign_bit, field,
            ));
        }

        let sign_mantissa = Self::SignedBits::from_bits(bits & sign_mantissa_mask);

        let mut result = Self::from_bits((clamped_exp << mantissa_bits) | sign_mantissa);

        let overflow = new_exp.cmp_ge(max_biased_exp);

        // a zero/subnormal input flushes to a signed zero for ANY
        // shift, so it must be applied after (and therefore win over) the
        // overflow select: `ldexp(0.0, 300)` is 0.0, not infinity.
        result = overflow
            .cast::<Self::Mask>()
            .select(Self::INFINITY.copysign(self), result);
        result = (new_exp.cmp_le(Self::SignedBits::ZERO) | zero_sub)
            .cast::<Self::Mask>()
            .select(Self::ZERO.copysign(self), result);
        result = biased_exp
            .cmp_eq(max_biased_exp)
            .cast::<Self::Mask>()
            .select(self, result);

        result
    }

    #[inline(always)]
    fn frexp<P: Policy>(self) -> (Self, Self::SignedBits) {
        if const { P::POLICY.use_native.ge(UseNative::Basic) && Self::NATIVE_CAP.has(NativeCapability::FREXP) } {
            return unsafe { Self::native_frexp(self) };
        }

        let exp_lsb_mask: Self::Bits = crate::const_splat!(<Self> = <S: FloatVectorWithBits>
            <S::Bits as GenericVector>::Element: <S::Element as FloatElementWithBits>::EXP_LSB_MASK);
        let frexp_bias_offset: Self::SignedBits = crate::const_splat!(<Self> = <S: FloatVectorWithBits>
            <S::SignedBits as GenericVector>::Element: <S::Element as FloatElementWithBits>::FREXP_BIAS_OFFSET);
        let sign_mantissa_mask: Self::Bits = crate::const_splat!(<Self> = <S: FloatVectorWithBits>
            <S::Bits as GenericVector>::Element: <S::Element as FloatElementWithBits>::SIGN_MANTISSA_MASK);
        let half_exp_bits: Self::Bits = crate::const_splat!(<Self> = <S: FloatVectorWithBits>
            <S::Bits as GenericVector>::Element: <S::Element as FloatElementWithBits>::HALF_EXP_BITS);

        let bits: Self::Bits = self.into_bits();

        // Exponent field as given: zero means the input is a zero or a
        // subnormal. The validity guard below needs this mask anyway, so it
        // doubles as the renormalization predicate at no extra cost.
        let biased_exp = Self::SignedBits::from_bits((bits >> E::MANTISSA_BITS) & exp_lsb_mask);
        let zero_exp = biased_exp.cmp_eq(Self::SignedBits::ZERO);

        // subtract bias to get actual exponent
        let mut exp: Self::SignedBits = biased_exp - frexp_bias_offset;

        // extract sign and mantissa, then give it the correct exponent
        // let mut fraction = (bits & sign_mantissa_mask) | half_exp_bits;
        let mut fraction =
            Self::Bits::ternlog::<{ crate::ternlog_imm!((A & B) | C) }>(bits, sign_mantissa_mask, half_exp_bits);

        // A subnormal carries no implicit leading one, so its exponent field
        // means nothing until the value is renormalized. Skip this and
        // `frexp(1e-40f32)` answers `(1e-40, 0)`, silently breaking the
        // `0.5 <= |frac| < 1` postcondition while still satisfying
        // `x == frac * 2^exp`.
        //
        // Renormalizing costs a multiply, a second extraction and two selects.
        // Under a flushing policy subnormals are rare by assumption, so that
        // work sits behind a branch and the common path stays cheap (nearly half
        // the cost of running the fixup unconditionally).
        // Under `Preserve` subnormals are expected, and the branch would only
        // mispredict, so the fixup runs straight-line there.
        //
        // The branch stays faster until roughly one element in 90 is subnormal.
        // Past that the mispredicts dominate, worst at a 50% vector rate where
        // the branch is least predictable. When every vector has a subnormal it
        // is predictable again and the cost falls back. Callers who expect
        // dense subnormals under a flushing policy can use
        // `AvoidBranching<P, true>`, though `PreserveDenormals<P>` is usually
        // the better fit.
        // `Ignore` promises the hardware is running with denormals disabled
        // (DAZ/FTZ), so one can never arrive here. Skip the fixup and even its
        // test entirely, exactly as `flush_denormals` does for that policy.
        if const {
            <Self::Element as FloatElement>::HAS_SUBNORMALS
                && !matches!(P::POLICY.denormal_behavior, DenormalBehavior::Ignore)
        } {
            if const { P::POLICY.avoid_branching || matches!(P::POLICY.denormal_behavior, DenormalBehavior::Preserve) }
                || crate::unlikely(zero_exp.any())
            {
                let exp_bias: Self::SignedBits = crate::const_splat!(<Self> = <S: FloatVectorWithBits>
                    <S::SignedBits as GenericVector>::Element: <S::Element as FloatElementWithBits>::EXP_BIAS);

                let shift_amount = Self::SignedBits::splat(unsafe {
                    <E as FloatElementWithBits>::SignedBits::try_from(E::MANTISSA_BITS + 1).unwrap_unchecked()
                });

                let normalizer = Self::from_bits((exp_bias + shift_amount) << E::MANTISSA_BITS);

                // scale the zero-exponent lanes up into the normal range, then
                // redo the extraction for them and undo the scale in `exp`
                let scaled: Self::Bits = self.mul_c(zero_exp.cast(), normalizer).into_bits();
                let scaled_exp = Self::SignedBits::from_bits((scaled >> E::MANTISSA_BITS) & exp_lsb_mask);

                exp = zero_exp.select(scaled_exp - frexp_bias_offset - shift_amount, exp);
                fraction = zero_exp.cast::<Self::Mask>().select(
                    Self::Bits::ternlog::<{ crate::ternlog_imm!((A & B) | C) }>(
                        scaled,
                        sign_mantissa_mask,
                        half_exp_bits,
                    ),
                    fraction,
                );
            }
        }

        if const { P::POLICY.check_overflow } {
            // `+-0` must come back as `(+-0, 0)`, and inf/NaN pass through. The
            // zero test is on the float rather than the exponent field: after
            // the fixup above a subnormal is a legitimate result, so only a
            // true zero should be rejected here.
            let valid = self.is_finite() & self.cmp_ne(Self::ZERO);

            exp = exp.zz(valid.cast());
            fraction = valid.select(fraction, bits);
        }

        (Self::from_bits(fraction), exp)
    }

    #[inline(always)]
    fn flush_denormals<P: Policy>(self) -> Self {
        if const {
            matches!(
                P::POLICY.denormal_behavior,
                DenormalBehavior::Preserve | DenormalBehavior::Ignore
            ) || !<Self::Element as FloatElement>::HAS_SUBNORMALS
        } {
            return self;
        }

        if const { matches!(P::POLICY.denormal_behavior, DenormalBehavior::Crush) } {
            let denormal_trick: Self::Bits = crate::const_splat!(
                <Self> = <S: FloatVectorWithBits>
                <S::Bits as GenericVector>::Element: <S::Element as FloatElementWithBits>::DENORMAL_TRICK
            );

            let dt = Self::from_bits(denormal_trick);

            return dt - (dt - self);
        }

        let abs_bits = Self::SignedBits::from_bits(self.abs());

        let max_subnormal: Self::Bits = crate::const_splat!(
            <Self> = <S: FloatVectorWithBits>
            <S::Bits as GenericVector>::Element: <S::Element as FloatElementWithBits>::MAX_SUBNORMAL
        );

        let max_subnormal_signed: Self::SignedBits = Self::SignedBits::from_bits(max_subnormal);

        // zero self if subnormal (when cmp_gt is false)
        //
        // NOTE: Use a Signed comparison here, since that's faster than unsigned comparisons on most archs,
        // and we know that abs_bits is considered positive as an integer since the msb is zero.
        // Keep the sign of a flushed input from `Average` up, so `-0.0` survives.
        if const { P::POLICY.precision.ge(PrecisionPolicy::Average) && <Self::Element as FloatElement>::HAS_SIGNED_ZERO }
        {
            let sign = <Self as FloatVector>::NEG_ZERO;

            // A vector mask ORs straight into the bits: `self & (keep | sign)`. A k-mask
            // (AVX-512) or bool instead masks one AND onto the flushed lanes.
            if const { <Self::Mask as GenericMask>::IS_LANE_WIDE } {
                let keep = Self::from_bits(!Self::Bits::ZERO).zz(abs_bits.cmp_gt(max_subnormal_signed).cast());
                return Self::ternlog::<{ crate::ternlog_imm!(A & (B | C)) }>(self, keep, sign);
            }

            return self.bitand_c(abs_bits.cmp_le(max_subnormal_signed).cast(), sign);
        }

        self.zz(abs_bits.cmp_gt(max_subnormal_signed).cast())
    }

    #[inline(always)]
    fn fmod<P: Policy>(self, y: Self) -> Self {
        float_rem::<E, Self, P, crate::rem::Trunc>(self, y)
    }

    #[inline(always)]
    fn remainder<P: Policy>(self, y: Self) -> Self {
        float_rem::<E, Self, P, crate::rem::Nearest>(self, y)
    }

    #[inline(always)]
    fn modulo<P: Policy, M: crate::rem::RemMode>(self, y: Self) -> Self {
        float_rem::<E, Self, P, M>(self, y)
    }

    #[inline(always)]
    fn divmod<P: Policy, M: crate::rem::RemMode>(self, y: Self) -> (Self::SignedBits, Self) {
        // 52 asks for every bit the mantissa can carry, and `rem_quot` clamps it for f32
        let (r, n) = float_rem_quot::<E, Self, P, M, 52>(self, y);
        (n, r)
    }
}

/// [`FloatMath::fmod`](crate::math::FloatMath::fmod),
/// [`remainder`](crate::math::FloatMath::remainder) and
/// [`modulo`](crate::math::FloatMath::modulo): `rem_quot` with the policy applied.
#[inline(always)]
fn float_rem<E, V, P, M>(x: V, y: V) -> V
where
    E: FloatElementWithBits,
    V: SpecializedFloatMath<E>,
    P: Policy,
    M: crate::rem::RemMode,
{
    float_rem_quot::<E, V, P, M, 0>(x, y).0
}

/// [`float_rem`] with the low `QBITS` bits of the quotient, for
/// [`divmod`](crate::math::FloatMath::divmod).
#[inline(always)]
fn float_rem_quot<E, V, P, M, const QBITS: u32>(x: V, y: V) -> (V, V::SignedBits)
where
    E: FloatElementWithBits,
    V: SpecializedFloatMath<E>,
    P: Policy,
    M: crate::rem::RemMode,
{
    // `Reference` answers as libm does, subnormals included
    let (x, y) = if const { reference::is_reference::<P>() } {
        (x, y)
    } else {
        (
            <V as SpecializedFloatMath<E>>::flush_denormals::<P>(x),
            <V as SpecializedFloatMath<E>>::flush_denormals::<P>(y),
        )
    };

    // Best covers every quotient. Below it, `2^64` costs a second pass (a third for f32)
    // that is skipped whenever no lane needs it.
    let (r, n) = if const { P::POLICY.precision.ge(PrecisionPolicy::Best) } {
        x.rem_quot::<M, QBITS, { u32::MAX }>(y)
    } else {
        x.rem_quot::<M, QBITS, 64>(y)
    };

    if const { reference::is_reference::<P>() } {
        // libm's NaN (`fmod` and `remainder` both build it this way), so `Reference` keeps
        // the input payloads bit-for-bit
        let xy = x * y;
        #[allow(clippy::eq_op, reason = "xy / xy is the NaN, carrying the input payloads")]
        return (r.is_nan().select(xy / xy, r), n);
    }

    (r, n)
}

pub trait SpecializedCoreMath<E>: FloatVector<Element = E> + PrimalProjection {
    /// Backing definition of [`CoreMath::poly`](crate::math::CoreMath::poly).
    ///
    /// Plain Horner, each step taken by the source's
    /// [`mul_add_coeff_unchecked`](crate::math::PolyCoeffs::mul_add_coeff_unchecked), so primal
    /// coefficients add through [`mul_add_primal`](Self::mul_add_primal). Real vectors
    /// override this with the Estrin/compensated lowering.
    #[inline(always)]
    fn poly<P: Policy, C: PolyCoeffs<Self>>(self, coeffs: C) -> Self {
        generic::horner::<Self, P, false, C>(self, coeffs)
    }

    /// Backing definition of [`CoreMath::poly_rev`](crate::math::CoreMath::poly_rev).
    #[inline(always)]
    fn poly_rev<P: Policy, C: PolyCoeffs<Self>>(self, coeffs: C) -> Self {
        generic::horner::<Self, P, true, C>(self, coeffs)
    }

    /// One Horner step against a primal addend: `self * m + a`.
    ///
    /// The single point where a composite says how to add an unaugmented constant, so
    /// [`Primal`](crate::math::Primal) coefficients and anything else built on it inherit
    /// the saving from one override rather than reimplementing the evaluator. The default
    /// is correct for every type. It just lifts, which is free only when `Self` is its
    /// own primal.
    #[inline(always)]
    fn mul_add_primal<P: Policy>(self, m: Self, a: Self::Primal) -> Self {
        self.mul_adde(m, Self::from_primal(a))
    }

    /// `-(self * m) + a`, the negated twin of [`mul_add_primal`](Self::mul_add_primal).
    ///
    /// Exists because the fused complex Horner step spends one of its two FMAs negated
    /// (`re*zr - im*zi + c`), so a composite that overrides only the positive form still
    /// pays the augmented add on every other term.
    ///
    /// The default negates a multiplicand and defers, which is correct for every type
    /// and free wherever the negation folds into the multiply. Override it alongside
    /// `mul_add_primal` when the fused form is worth spelling out. There are no `_sub`
    /// twins: nothing needs them yet.
    #[inline(always)]
    fn nmul_add_primal<P: Policy>(self, m: Self, a: Self::Primal) -> Self {
        (-self).mul_add_primal::<P>(m, a)
    }

    /// The naive form, the fallback for composite arithmetics only.
    ///
    /// Kahan's compensated lowering needs a single-rounding multiply-add, which `Complex`
    /// and `Dual` do not have. `HAS_NATIVE_FMA` cannot gate this, since a composite over a
    /// hardware-FMA vector answers `True`. Real vectors override with
    /// `generic::difference_of_products_internal`, and composites build their own out of the
    /// inner type's version.
    #[inline(always)]
    fn difference_of_products<P: Policy>(self, b: Self, c: Self, d: Self) -> Self {
        self * b - c * d
    }

    /// The naive form, the fallback for composite arithmetics only. See
    /// [`difference_of_products`](Self::difference_of_products).
    #[inline(always)]
    fn sum_of_products<P: Policy>(self, b: Self, c: Self, d: Self) -> Self {
        self * b + c * d
    }

    #[inline(always)]
    fn poly_rational_n<P: Policy, const N: usize, const D: usize>(
        self,
        numerator: &[E; N],
        denominator: &[E; D],
    ) -> Self {
        let x = self;

        if const { P::POLICY.precision.le(PrecisionPolicy::Average) } {
            let n = Self::poly::<P, _>(x, numerator);
            let d = Self::poly::<P, _>(x, denominator);

            return n.approx_div_p::<P>(d);
        }

        // On `|x|`: a large negative `x` overflows the direct polynomials just as a positive one.
        let invert = x.abs().cmp_gt(Self::ONE);

        let mut n0 = Self::EMPTY;
        let mut n1 = Self::EMPTY;
        let mut d0 = Self::EMPTY;
        let mut d1 = Self::EMPTY;

        if const { P::POLICY.avoid_branching } || !invert.all() {
            n0 = Self::poly::<P, _>(x, numerator);
            d0 = Self::poly::<P, _>(x, denominator);
        }

        let mut z = Self::EMPTY;

        if const { P::POLICY.avoid_branching } || invert.any() {
            z = Self::approx_reciprocal::<P>(x);
            n1 = Self::poly_rev::<P, _>(z, numerator);
            d1 = Self::poly_rev::<P, _>(z, denominator);
        }

        let n = invert.select(n1, n0);
        let d = invert.select(d1, d0);

        let res = n.approx_div_p::<P>(d);

        // no correction needed if same degree
        if const { N == D } {
            return res;
        }

        if const { P::POLICY.avoid_branching } || invert.any() {
            // when the degree of the numerator and denominator are different, we need to correct
            // the result by shifting over the difference in degrees
            let (mut u, mut e) = if N < D { (z, D - N) } else { (x, N - D) };

            let mut corrected = res;

            // `res = res * powi(u, e)` assuming e > 0
            // because e > 0 we can jump straight into the loop without a pre-check,
            // and avoid an extra square of u at the end
            loop {
                if e & 1 != 0 {
                    corrected *= u;
                }

                e >>= 1;

                if e == 0 {
                    // correction isn't actually needed for non-inverted case
                    return invert.select(corrected, res);
                }

                u = u.square();
            }
        }

        res
    }

    #[inline(always)]
    fn approx_reciprocal<P: Policy>(self) -> Self {
        // Two policy reasons to spend a real division: `Best` wants full precision, and
        // `Preserve` cannot use the estimate at all. `rcpps`/`rsqrtps` treat a denormal
        // OPERAND as zero in hardware regardless of MXCSR, so the estimate returns `inf`
        // for a subnormal input and the Newton step below turns that into `-inf`.
        //
        // No `HAS_APPROX_RCP` here: when the backend has no estimate, `rcp()` IS
        // `Self::ONE / self`, so the path below already lands on this answer.
        if const {
            P::POLICY.precision.ge(PrecisionPolicy::Best)
                || matches!(P::POLICY.denormal_behavior, DenormalBehavior::Preserve)
        } {
            return Self::ONE / self;
        }

        let mut y = self.rcp();

        // The capability DOES gate the refinement: with no estimate `y` is already exact,
        // and a Newton step on an exact value is pure cost.
        if const { Self::HAS_APPROX_RCP && P::POLICY.precision.gt(PrecisionPolicy::Worst) } {
            // One iteration of Newton's method. It is invalid at `self = 0` and
            // `self = inf`, where the estimate was already exactly right and the step
            // turns it into `inf * NaN`. This is deliberately left unguarded. The path
            // only exists on the fast tiers (the registers set `HAS_APPROX_RCP` false
            // under `strict_ieee754`, so the strict build takes the exact `rcp()` above),
            // and those tiers do not pay for a fixup on edges this rare.
            y = y * self.nmul_adde(y, Self::TWO);
        }

        y
    }

    #[inline(always)]
    fn approx_div<P: Policy>(self, rhs: Self) -> Self {
        // Same shape as `reciprocal`: a real divide when the estimate is either not
        // precise enough or, under `Preserve`, not permitted. Only `Worst` without
        // `Preserve` reaches the multiply, so the estimate is taken exactly where it was
        // asked for.
        //
        // Unlike `approx_reciprocal`, a missing capability still needs the escape here:
        // with no hardware estimate `rhs.rcp()` is a division, so the fallthrough would
        // be a divide AND a multiply for a doubly-rounded answer. The divide below is
        // cheaper and more accurate.
        //
        // `strict_ieee754` takes the escape outright rather than patching the estimate
        // the way `approx_reciprocal` does, because a select cannot fix this path. The
        // estimate treats a DENORMAL `rhs` as zero (regardless of MXCSR), so `0 / 2e-39`
        // gives `0 * inf = NaN` and `x / 2e-39` a wrong infinity. The correct answer to
        // the second is a huge _finite_ quotient that only a real divide can produce.
        // Unlike `approx_reciprocal`, `HAS_APPROX_RCP = false` does not solve this under
        // strict: even the exact `1/rhs` OVERFLOWS to infinity for `rhs` below
        // ~2^-126-ish, so `0 * inf = NaN` survives an exact reciprocal and only
        // `self / rhs` avoids it. Compiled out, not policy-gated, so a hand-built flush
        // policy cannot reintroduce it under the strict build.
        if const {
            P::POLICY.precision.gt(PrecisionPolicy::Worst)
                || !Self::HAS_APPROX_RCP
                || matches!(P::POLICY.denormal_behavior, DenormalBehavior::Preserve)
                || cfg!(feature = "strict_ieee754")
        } {
            return self / rhs;
        }

        self * rhs.rcp()
    }

    /// `$a/\sqrt{b}$`, spelled `a.approx_div_sqrt(b)`, as one kernel rather than a
    /// divide bolted onto a square root.
    ///
    /// The shape is [`approx_div`](Self::approx_div)'s, one level up: multiply by the
    /// reciprocal square root where the estimate is both permitted and profitable, and
    /// take the exact route otherwise. Same two escapes, for the same reasons: `Best`
    /// wants full precision, and `Preserve` cannot use the estimate at all, because
    /// `rsqrtps` treats a denormal operand as zero in hardware regardless of MXCSR (see
    /// `generic::sqrt::inverse_sqrt_internal`).
    ///
    /// Like `approx_div`, a backend without the estimate also takes the exact route: there
    /// `rsqrt()` *is* `ONE / sqrt()`, so multiplying by it would be a square root, a
    /// divide and a multiply for a doubly-rounded answer. The exact form below is both
    /// cheaper and more accurate there.
    ///
    /// # Why there is no Newton step with the numerator in it
    ///
    /// A refinement that corrects the whole quotient rather than just the root would be
    /// useful, but neither of the two candidate approaches below works, for different
    /// reasons.
    ///
    /// **Refining an estimate cannot see the numerator.** Newton for
    /// `$r \approx 1/\sqrt{b}$` is `$r' = r(3 - br^2)/2$`, whose correction factor is built
    /// from `b` and `r` alone. Carrying `a` through it as `$y = ar$`,
    /// `$y' = y(3 - br^2)/2$` leaves the rounding of `$ar$` uncorrected, because the
    /// residual has no term that knows about `a`. An iteration that does see it means solving
    /// `$f(y) = b - a^2/y^2$`, whose step is `$y(3a^2 - by^2)/(2a^2)$`: it reintroduces a
    /// division by `$a^2$`, and squaring the numerator overflows on inputs where the
    /// function itself is perfectly finite.
    ///
    /// **A Karp-Markstein correction on the exact path gains nothing here.** That form is
    /// `$r = 1/s$`, `$y = ar$`, `$e = a - sy$` (exact under a true FMA),
    /// `$y' = y + re$`, the standard trick for recovering a correctly rounded quotient. It
    /// measured **bit-identical to `self / s` on 4096 random inputs**, because a hardware
    /// divide already returns the correctly rounded `$a/s$`. The trick is for machines
    /// that synthesize division from a reciprocal, and every backend here has a
    /// `divps`/`fdiv` that returns the correctly rounded quotient directly. It would cost a
    /// divide, three operations and an overflow guard with no accuracy gain.
    ///
    /// Neither form can remove the half ulp already inside `s` itself, which `$a/s$`
    /// inherits. Removing that means compensating the root, which is double-double work
    /// and belongs to `Reference` rather than to this function.
    ///
    /// The numerator does help scheduling: it is folded into the
    /// estimate before the correction multiply (`$y = (ar)(3 - br^2)/2$` rather than
    /// `$a \cdot r(3 - br^2)/2$`), so `$ar$` issues in parallel with `$r^2$` and the
    /// post-`rsqrt` dependency chain is one multiply shorter, at the same instruction
    /// count and the same one interior rounding.
    #[inline(always)]
    fn approx_div_sqrt<P: Policy>(self, denom: Self) -> Self {
        if const {
            P::POLICY.precision.ge(PrecisionPolicy::Best)
                || matches!(P::POLICY.denormal_behavior, DenormalBehavior::Preserve)
                || !Self::HAS_APPROX_RSQRT
        } {
            return self / denom.sqrt();
        }

        // `rsqrt` and the Newton step are written out here rather than delegated to
        // `inverse_sqrt`, deliberately. That method carries its own `Best`/`Preserve`
        // escapes and its own capability gate, so composing the two would make one answer
        // depend on two independent policy ladders, and a tier could silently take an
        // exact route inside an approximate one. The gate above is the only gate.
        //
        // `HAS_APPROX_RSQRT` is already known true here: the exact route above claims
        // every backend without an estimate, so this really is the hardware instruction.
        //
        // The numerator is folded in BEFORE the correction multiply, not after: `ar` and
        // `y0.square()` depend only on `y0`, so they issue in parallel and the post-rsqrt
        // chain is square -> fma -> mul rather than square -> fma -> mul -> mul. Same
        // instruction count, one multiply shorter in latency. Accuracy is unchanged, since
        // both spellings carry one interior rounding (`round(a*r)*u` vs `round(r*u)*a`),
        // and for a power-of-two numerator (the hypot kernels) `a * y0` is exact.
        let y0 = denom.rsqrt();
        let ar = self * y0;
        let mut y = ar;

        if const { P::POLICY.precision.gt(PrecisionPolicy::Worst) } {
            // One iteration of Newton's method, the same step `inverse_sqrt_internal`
            // takes, scaled through by the numerator: y' = (a y)(3 - b y^2)/2.
            let nx2 = denom.scale(const { <Self::Element as FloatElement>::ConstRatio::<{ -1 }, { 2 }>::VALUE });
            let threehalfs = Self::splat(const { <Self::Element as FloatElement>::ConstRatio::<{ 3 }, { 2 }>::VALUE });

            y = ar * y0.square().mul_adde(nx2, threehalfs);

            if const { P::POLICY.check_overflow && cfg!(not(target_arch = "aarch64")) } {
                // The step is only valid where the estimate is finite and nonzero, which
                // is exactly the interior of the domain. At both ends it manufactures a
                // NaN out of a correct answer:
                //
                //   b = 0    -> y0 = +inf, and the step is inf * (inf * -0.0 + 1.5)
                //   b = inf  -> y0 = 0,    and the step is 0   * (0   * -inf + 1.5)
                //
                // Both are `inf * NaN`. The raw `a * y0` is already exactly right in both
                // cases (`a/sqrt(0)` is a signed infinity, `a/sqrt(inf)` is a signed
                // zero), so keep it rather than patching the result afterwards. The
                // condition is still built from `y0`: `ar` mixes in the numerator's own
                // zeros and infinities, which are interior points, not step failures.
                //
                // This is the same failure mode `inverse_sqrt_internal` documents for a
                // denormal operand, one step further out: there the estimate itself is
                // wrong, here the estimate is right and the refinement breaks it.
                y = y0.is_finite().bitandnot(y0.is_zero()).select(y, ar);
            }
        }

        #[cfg(target_arch = "aarch64")]
        if const { P::POLICY.check_overflow } {
            // NEON's register-level `rsqrt` is NaN at both ends itself (see
            // `inverse_sqrt_internal`), so the raw estimate cannot be kept and even the raw
            // tier needs the patch. Keyed on the denominator, not the estimate: `ar` mixes
            // in the numerator's own zeros and infinities, which are interior points.
            // `a * (+inf | 0)` gives `a/sqrt(0)` (signed infinity, NaN for a = 0) and
            // `a/sqrt(inf)` (signed zero, NaN for an infinite `a`) with no extra cases.
            let zero = denom.is_zero();
            let fixed = self * zero.select(Self::INFINITY, Self::ZERO);
            y = (zero | denom.cmp_eq(Self::INFINITY)).select(fixed, y);
        }

        y
    }

    /// `numer / sum(1/x_i)` the direct way, backing both
    /// [`harmonic_mean`](Self::harmonic_mean) and [`inv_sum_inv`](Self::inv_sum_inv), which
    /// differ only in whether the numerator is `N` or `1`.
    ///
    /// Every type can run this form, and it is the default because it needs no ordering.
    /// Real f32/f64 vectors override it with a version that scales by the smallest element
    /// to keep the sum from overflowing. That rewrite does not work for `Complex`, whose
    /// `min` is _lexicographic by (re, im)_ and can return an element of large magnitude,
    /// which gives no protection and can make the result worse. See
    /// `generic::inv_sum_inv_internal`.
    ///
    /// On a plain float vector this form handles both limits without a guard, which the
    /// scaled form does not: a zero input sends its reciprocal to infinity so the answer is
    /// `0`, and an all-infinite input sums to `0` so the answer is infinite.
    ///
    /// Those limits come from **IEEE division** itself, and neither composite has them.
    /// `Complex` division forms `1/(c^2 + d^2)` first, so a zero gives `0 * inf =` NaN with
    /// no infinity to sum toward. `Compensated` is real but still loses it, because
    /// double-double division forms `two_prod(q1, rhs)`, which is `inf * 0` at a zero
    /// divisor and makes the error term NaN. Both therefore return NaN at a zero input,
    /// matching what that type's own `1/x` returns. Their test suites check this.
    #[inline(always)]
    fn inv_sum_inv_direct<P: Policy, const N: usize>(mut values: [Self; N], numer: Self) -> Self {
        if const { N == 0 } {
            return Self::approx_div::<P>(numer, Self::ZERO);
        }

        let mut i = 0;
        while i < N {
            values[i] = Self::approx_reciprocal::<P>(values[i]);
            i += 1;
        }

        // Log-depth rather than a running accumulator: the adds are otherwise a serial
        // dependency chain N deep, and it is the same reduction `hypot_n` uses.
        crate::math::algorithms::reduce_in_place(
            &mut values,
            #[inline(always)]
            |a, b| a + b,
        );

        Self::approx_div::<P>(numer, values[0])
    }

    #[inline(always)]
    fn harmonic_mean_n<P: Policy, const N: usize>(values: [Self; N]) -> Self {
        let n = Self::splat(Self::Element::from_int(N as crate::LargeInt));
        Self::inv_sum_inv_direct::<P, N>(values, n)
    }

    #[inline(always)]
    fn inv_sum_inv_n<P: Policy, const N: usize>(values: [Self; N]) -> Self {
        Self::inv_sum_inv_direct::<P, N>(values, Self::ONE)
    }

    /// `$1/\sum_i 1/x_i$` over a runtime-length slice.
    ///
    /// [`inv_sum_inv_direct`](Self::inv_sum_inv_direct) with the array pass rewritten as a
    /// slice pass: one reciprocal per element, one sum, one divide. Read that function for
    /// the zero-input behavior, which is inherited here unchanged.
    ///
    /// No composite overrides `inv_sum_inv_n`, so there is nothing for a runtime-length form
    /// to inherit by routing back through the const kernel, and routing through it would
    /// only add an inversion per batch. Real vectors, which *do* want something else, take
    /// `generic::inv_sum_inv_slice_internal` via the `ps`/`pd` override instead.
    ///
    /// The empty sum of reciprocals is `0`, so the answer is `numer / 0`, matching the const
    /// form at `N = 0` and the real-vector slice form.
    #[inline(always)]
    fn inv_sum_inv<P: Policy>(values: &[Self]) -> Self {
        let mut acc = Self::ZERO;
        for &v in values {
            acc += Self::approx_reciprocal::<P>(v);
        }

        Self::approx_div::<P>(Self::ONE, acc)
    }

    /// `$N/\sum_i 1/x_i$` over a runtime-length slice.
    ///
    /// `N` is the only thing the harmonic mean adds to
    /// [`inv_sum_inv`](Self::inv_sum_inv), and it cannot be folded in per chunk without
    /// counting the padding, so it is applied once at the end. The mean of no values is
    /// `$0 \cdot \infty =$` NaN, which is the empty-average convention rather than an
    /// invented value.
    #[inline(always)]
    fn harmonic_mean<P: Policy>(values: &[Self]) -> Self {
        let n = Self::splat(Self::Element::from_int(values.len() as crate::LargeInt));

        n * Self::inv_sum_inv::<P>(values)
    }

    #[inline(always)]
    fn reciprocal_adde<P: Policy>(self, a: Self) -> Self {
        // See `reciprocal`. Same two escapes, same reasons, same split over which
        // condition belongs to the policy and which to the capability.
        if const {
            P::POLICY.precision.ge(PrecisionPolicy::Best)
                || matches!(P::POLICY.denormal_behavior, DenormalBehavior::Preserve)
        } {
            return Self::ONE / self + a;
        }

        let mut y = self.rcp();

        if const { Self::HAS_APPROX_RCP && P::POLICY.precision.gt(PrecisionPolicy::Worst) } {
            // one iteration of Newton's method
            y = y.mul_adde(self.nmul_adde(y, Self::TWO), a);
        } else {
            y += a;
        }

        y
    }

    fn inverse_sqrt<P: Policy>(self) -> Self;

    // TODO: Look into better algorithms than doubling
    #[inline(always)]
    fn powi<P: Policy>(self, e: i32) -> Self {
        let mut x = self;
        let mut res = Self::ONE;

        let mut e = if e < 0 {
            x = powi_reciprocal::<Self, E, P>(x);

            e.wrapping_neg() as u32
        } else {
            e as u32
        };

        while e != 0 {
            if e & 1 != 0 {
                res *= x;
            }

            x = x.square();
            e >>= 1;
        }

        res
    }

    #[inline(always)]
    fn powic<P: Policy, const N: i32>(self) -> Self {
        self.powi_p::<P>(N)
    }

    #[inline(always)]
    fn powiv<P: Policy>(self, mut e: Self::Signed) -> Self {
        let mut x = self;
        let mut res = Self::ONE;

        x = e.is_negative().select(powi_reciprocal::<Self, E, P>(x), x);
        e = e.abs();

        loop {
            let odd = (e & Self::Signed::ONE).cmp_eq(Self::Signed::ONE);

            res = res.mul_c(odd.cast(), x);

            e >>= 1;

            if e.is_all_zero() {
                return res;
            }

            x = x.square();
        }
    }
}

/// `1 / x` for a negative integer power: [`approx_reciprocal`](SpecializedCoreMath::approx_reciprocal)
/// with its ends repaired under `check_overflow`. The Newton step there gives NaN at `x = 0` and
/// `x = inf`, where the raw estimate is already the exact answer.
#[inline(always)]
fn powi_reciprocal<V: SpecializedCoreMath<E>, E, P: Policy>(x: V) -> V {
    let y = V::approx_reciprocal::<P>(x);

    // The policies that refine an estimate: see `approx_reciprocal`.
    if const {
        V::HAS_APPROX_RCP
            && P::POLICY.check_overflow
            && P::POLICY.precision.gt(PrecisionPolicy::Worst)
            && P::POLICY.precision.lt(PrecisionPolicy::Best)
            && !matches!(P::POLICY.denormal_behavior, DenormalBehavior::Preserve)
    } {
        let y0 = x.rcp();
        return y0.is_finite().bitandnot(y0.is_zero()).select(y, y0);
    }

    y
}

/// `x` with subnormals zeroed wherever `ln` reads them as zero, which is every policy but
/// `Preserve`. The entropy family's zero guards test this, so that a guard and the logarithm
/// beside it agree on what zero is: otherwise a subnormal `x` gives `x * -inf`.
#[inline(always)]
fn flush_like_ln<V: FloatVector, P: Policy>(x: V) -> V {
    if const { matches!(P::POLICY.denormal_behavior, DenormalBehavior::Preserve) } {
        return x;
    }

    x.nz(x.abs().cmp_lt(V::MIN_POSITIVE))
}

/// **Experimental.** Specialized counterpart to
/// [`ExperimentalMath`](crate::math::ExperimentalMath).
///
/// Nothing here is stable. See that module for what "experimental" buys and costs. Kept as
/// its own trait rather than added to [`SpecializedTranscendentalMath`] so an experiment can
/// be added or dropped without touching a trait every composite implements.
pub trait SpecializedExperimentalMath<E>: SpecializedTranscendentalMath<E> {
    /// `base^self * 2^-SCALE`, minus one if `M1`. See
    /// [`ExperimentalMath::exponential`](crate::math::ExperimentalMath::exponential).
    fn exponential<P: Policy, B: crate::math::base::Base<E>, const SCALE: i32, const M1: bool>(self) -> Self;

    /// `base^y * 2^-shift`, minus one if `M1`, the base given by `K`. See
    /// [`ExperimentalMath::power`](crate::math::ExperimentalMath::power).
    ///
    /// The default is the composite path, in terms of the kind's own reduction:
    /// `b^f * 2^(k - shift)`, and for `M1` (`(base^y - 1) * 2^-shift`) the kind's
    /// `- 1` series times `2^-shift` on the lanes where `k` is zero (the only ones where
    /// the subtraction would cancel), `r - 2^-shift` elsewhere.
    #[inline(always)]
    fn power<P: Policy, K: crate::math::base::PowerBase<E>, const M1: bool>(self, y: Self, shift: Self) -> Self {
        let x0 = K::base(self);
        let (k, f, f_lo) = K::reduce::<P, Self>(self, y);
        Self::power_reduced::<P, K, M1>(x0, y, k, f, f_lo, shift)
    }

    /// The second half of [`power`](Self::power): `2^(k - shift) * 2^(f + f_lo)`
    /// (`e^(f + f_lo)` if the kind is natural) from a finished reduction, with the kind's
    /// special cases (`x0` is the base as one word, `y` the exponent, and a fixed kind
    /// ignores `x0`). `M1` is `(base^y - 1) * 2^-shift` without cancellation. `f_lo` is the
    /// reduction's low word (`-0.0` if it has none), used above `Medium` only.
    ///
    /// Takes the kind as a [`PowerKind`](crate::math::base::PowerKind), the element-free
    /// half of `PowerBase`, so a composite element (`Dual`, `Complex`) can
    /// reduce in its own arithmetic and hand `(k, f, f_lo)` to the real kernel underneath.
    /// `f32`/`f64` override this with the fused kernel. The default composes on `f`
    /// alone: a composite's own reductions are one word.
    #[inline(always)]
    fn power_reduced<P: Policy, K: crate::math::base::PowerKind, const M1: bool>(
        x0: Self,
        y: Self,
        k: Self,
        f: Self,
        f_lo: Self,
        shift: Self,
    ) -> Self {
        let _ = (x0, y, f_lo);
        let z = if const { K::NATURAL } {
            Self::exp::<P>(f)
        } else {
            Self::exp2::<P>(f)
        };
        let r = z * Self::exp2::<P>(k - shift);

        if const { M1 } {
            let s = Self::exp2::<P>(-shift);
            let zm1 = if const { K::NATURAL } {
                Self::exp_m1::<P>(f)
            } else {
                Self::exp2_m1::<P>(f)
            };
            k.cmp_eq(Self::ZERO).select(zm1 * s, r - s)
        } else {
            r
        }
    }

    /// `log_base(y)` (`log_base(1 + y)` with `M1`), the base given by `K`. See
    /// [`ExperimentalMath::logarithm`](crate::math::ExperimentalMath::logarithm).
    ///
    /// Never overridden: the element specializes through
    /// [`log_reduce`](SpecializedTranscendentalMath::log_reduce) and the kind through
    /// [`PowerBase::from_log`](crate::math::base::PowerBase::from_log), and a composite
    /// gets both in its own arithmetic.
    #[inline(always)]
    fn logarithm<P: Policy, K: crate::math::base::PowerBase<E>, const M1: bool>(self, y: Self) -> Self {
        // The fraction in the kind's own unit (`NATURAL`), as `power` evaluates its series.
        let (k, f) = if const { K::NATURAL } {
            Self::log_reduce::<P, M1, true>(y)
        } else {
            Self::log_reduce::<P, M1, false>(y)
        };
        K::from_log::<P, Self>(self, k, f)
    }
}

pub trait SpecializedTranscendentalMath<E>: SpecializedCoreMath<E> {
    fn sin_cos<P: Policy>(self) -> (Self, Self);

    #[inline(always)]
    fn sin<P: Policy>(self) -> Self {
        Self::sin_cos::<P>(self).0
    }

    #[inline(always)]
    fn cos<P: Policy>(self) -> Self {
        Self::sin_cos::<P>(self).1
    }

    #[inline(always)]
    fn tan<P: Policy>(self) -> Self {
        let (s, c) = Self::sin_cos::<P>(self);
        s / c
    }

    #[inline(always)]
    fn sincos_pi<P: Policy>(self) -> (Self, Self) {
        Self::sin_cos::<P>(self * Self::PI)
    }

    #[inline(always)]
    fn sin_pi<P: Policy>(self) -> Self {
        Self::sincos_pi::<P>(self).0
    }

    #[inline(always)]
    fn cos_pi<P: Policy>(self) -> Self {
        Self::sincos_pi::<P>(self).1
    }

    #[inline(always)]
    fn tan_pi<P: Policy>(self) -> Self {
        let (s, c) = Self::sincos_pi::<P>(self);
        s.approx_div_p::<P>(c)
    }

    fn sinc<P: Policy>(self) -> Self;

    #[inline(always)]
    fn sinc_pi<P: Policy>(self) -> Self {
        Self::sinc::<P>(self * Self::PI)
    }

    /// `x * ln_of_y`, with `x == 0` winning over an infinite log but a NaN `y` winning over
    /// both. Shared by [`xlogy`](Self::xlogy), [`xlog1py`](Self::xlog1py) and
    /// [`entr`](SpecializedRealMath::entr); the other two members of the family guard on the
    /// sign of both arguments instead and cannot use it.
    ///
    /// `y` is passed separately from its logarithm because the NaN test belongs to `y`: a
    /// negative `y` makes the log NaN without being NaN itself, and there the zero guard
    /// still applies.
    #[inline(always)]
    fn xlog_guarded(x: Self, y: Self, ln_y: Self) -> Self {
        (x.is_zero() & !y.is_nan()).select(Self::ZERO, x * ln_y)
    }

    #[inline(always)]
    fn xlogy<P: Policy>(self, y: Self) -> Self {
        #[allow(unused_mut)]
        let mut x = self;

        // `ln` flushes `y`, so `x` is flushed with it, or two subnormals give `x * -inf`.
        #[cfg(not(target_arch = "spirv"))]
        if let Some([flushed]) = FlushDenormals::<P>::flush_denormals([x]) {
            x = flushed;
        }

        Self::xlog_guarded(x, y, Self::ln::<P>(y))
    }

    #[inline(always)]
    fn xlog1py<P: Policy>(self, y: Self) -> Self {
        Self::xlog_guarded(self, y, Self::ln_1p::<P>(y))
    }

    fn sinhc<P: Policy>(self) -> Self;

    fn atanhc<P: Policy>(self) -> Self;

    fn sinh_cosh<P: Policy>(self) -> (Self, Self);

    #[inline(always)]
    fn sinh<P: Policy>(self) -> Self {
        Self::sinh_cosh::<P>(self).0
    }

    /// `cosh(x) - 1 = 2 sinh^2(x/2)`, an exact identity, so no type needs to override this:
    /// the composition inherits whatever accuracy that type's `sinh` has, and near zero
    /// `sinh(x/2)` is already `x/2` to full relative precision, giving `x^2/2` with no
    /// cancellation anywhere. Same treatment as `versin` above.
    #[inline(always)]
    fn cosh_m1<P: Policy>(self) -> Self {
        let s = Self::sinh::<P>(self * Self::HALF);
        let h = s * s;
        h + h
    }

    #[inline(always)]
    fn cosh<P: Policy>(self) -> Self {
        Self::sinh_cosh::<P>(self).1
    }

    fn tanh<P: Policy>(self) -> Self;

    fn asin<P: Policy>(self) -> Self;
    fn acos<P: Policy>(self) -> Self;
    fn atan<P: Policy>(self) -> Self;

    fn asinh<P: Policy>(self) -> Self;
    fn acosh<P: Policy>(self) -> Self;
    fn atanh<P: Policy>(self) -> Self;

    fn exp<P: Policy>(self) -> Self;
    fn exph<P: Policy>(self) -> Self;

    /// `e^x * 2^-SCALE`. See the public [`exp_scaled`](crate::math::TranscendentalMath::exp_scaled).
    ///
    /// The default forms the exponential whole and scales afterwards, so its domain is the
    /// same as `exp`'s. `ps.rs` and `pd.rs` override it by folding `SCALE` into the
    /// exponent the kernel already builds, which extends the domain by `SCALE * ln 2` at no
    /// extra cost.
    #[inline(always)]
    fn exp_scaled<P: Policy, const SCALE: i32>(self) -> Self {
        // Repeated squaring of 2 or 1/2 is exact, and has no integer range to leave.
        let factor = if const { SCALE >= 0 } {
            Self::HALF.powi_p::<P>(SCALE)
        } else {
            Self::TWO.powi_p::<P>(SCALE.wrapping_neg())
        };

        Self::exp::<P>(self) * factor
    }

    fn exp2<P: Policy>(self) -> Self;
    fn exp10<P: Policy>(self) -> Self;
    fn exp_m1<P: Policy>(self) -> Self;
    fn exp2_m1<P: Policy>(self) -> Self;
    fn exp10_m1<P: Policy>(self) -> Self;

    fn powf<P: Policy>(self, e: Self) -> Self;

    /// `x^y = 2^k 2^(f + f_lo)` (`(1 + x)^y` with `ONE_PLUS`) as `(k, f, f_lo)`, `k`
    /// integer-valued, `|f| <= 1/2` and `f_lo` a low word far below `f`'s last bit (`-0.0`
    /// where there is none): the reduction behind `power`, and where the element
    /// specializes it. `f32`/`f64` carry the base and the exponent as two words
    /// (`pd.rs`/`ps.rs`) and hand the low word on above `Medium`. This default is one
    /// word, for the composites.
    #[inline(always)]
    fn pow_reduce<P: Policy, const ONE_PLUS: bool>(self, y: Self) -> (Self, Self, Self) {
        let l2 = if const { ONE_PLUS } {
            Self::ln_1p::<P>(self) * Self::LOG2_E
        } else {
            Self::log2::<P>(self)
        };
        crate::math::base::single_word_reduce(l2, y)
    }

    /// `log2(x)` (`log2(1 + x)` with `ONE_PLUS`) as `(k, f)`, `k` integer-valued: the
    /// reduction behind `logarithm`, the log direction's mirror of
    /// [`pow_reduce`](Self::pow_reduce), and where the element specializes it.
    /// `f32`/`f64` take `k` exactly from the exponent and `f` from the two-word mantissa
    /// log (`pd.rs`/`ps.rs`). This default is one word, for the composites. A
    /// non-finite log (`0`, a negative, `inf`) is all in `k`, with `f` zero.
    #[inline(always)]
    fn log_reduce<P: Policy, const ONE_PLUS: bool, const NATURAL: bool>(self) -> (Self, Self) {
        let l = if const { ONE_PLUS } {
            Self::ln_1p::<P>(self)
        } else {
            Self::ln::<P>(self)
        };
        let l2 = l * Self::LOG2_E;
        let k = l2.round();
        let f = if const { NATURAL } {
            k.nmul_adde(Self::LN_2, l)
        } else {
            l2 - k
        };
        (k, l.is_finite().select(f, Self::ZERO))
    }

    fn cbrt<P: Policy>(self) -> Self;

    #[inline(always)]
    fn sqrt1pm1<P: Policy>(self) -> Self {
        // sqrt(1 + x) - 1 = x / (sqrt(1 + x) + 1); no cancellation near x = 0.
        let s = (self + Self::ONE).sqrt();
        let mut r = Self::approx_div::<P>(self, s + Self::ONE);

        if const { P::POLICY.check_overflow } {
            // x = +inf would give inf/inf = NaN; the naive form is correct for the
            // non-finite inputs (and only those need the fallback).
            r = self.is_finite().select(r, s - Self::ONE);
        }

        r
    }

    #[inline(always)]
    fn sqrt1mexp<P: Policy>(self) -> Self {
        // sqrt(1 - e^-x) = sqrt(-expm1(-x)), since the direct form annihilates for small x.
        // No singularity to patch: x = 0 gives 0, x = +inf gives 1, and x < 0 is out of
        // domain and correctly yields NaN from the square root of a negative.
        Self::exp_m1::<P>(-self).neg().sqrt()
    }

    /// The composite form. `f32`/`f64` override with the `power` kernel (`pd.rs`/`ps.rs`),
    /// which forms `1 + x` as two words and carries the exponent as two words.
    #[inline(always)]
    fn compound<P: Policy>(self, n: Self) -> Self {
        // (1 + x)^n = exp(n * ln(1 + x)); routing through ln_1p keeps it accurate for small x.
        Self::exp::<P>(n * Self::ln_1p::<P>(self))
    }

    /// The composite form of [`compound`](Self::compound).
    #[inline(always)]
    fn compound_m1<P: Policy>(self, n: Self) -> Self {
        // (1 + x)^n - 1 = expm1(n * ln(1 + x)). `ln_1p` keeps x's low bits, which
        // `powf_m1(1 + x, n)` would round away, and `expm1` keeps the outer subtraction
        // from cancelling, which `compound(x, n) - 1` would not.
        Self::exp_m1::<P>(n * Self::ln_1p::<P>(self))
    }

    #[inline(always)]
    fn powf_m1<P: Policy>(self, e: Self) -> Self {
        // x^e - 1 = expm1(e * ln(x)); avoids the outer cancellation of pow(x, e) - 1.
        //
        // At `Worst`, take the log as `ln_1p(x - 1)` instead. It is the same value, but
        // `ln_1p` has a small-argument shortcut that `ln` lacks, and this tier needs it.
        // The `Worst` log is a linear function of the bit pattern with ~0.04 ABSOLUTE
        // error. Near x = 1, where this function is normally used, that leaves roughly a
        // constant 0.0397 instead of the true small value. `ln(1.000189)` at
        // `UltraPerformance` gives **3.986e-02** against a true 1.889e-04, which would
        // make `powf_m1(1.000189, 4.857)` return 0.214 instead of 9.18e-04.
        //
        // One subtract, at one tier, and the hot `ln` path is untouched, since `ln` is
        // called from far more places than this and the low tiers cannot afford extra
        // cycles. `(x - 1) + 1` recovers `x` to one rounding, negligible next to this
        // tier's own 0.04.
        //
        // The log also takes `Medium` here: any ABSOLUTE error `d` in the log becomes a
        // RELATIVE error `e*d` in the result, so the `Worst` log's 0.04 leaves ~2 bits for
        // an exponent of 5 (1.6 bits at its best magnitude), against a 5-bit floor.
        let l = if const { P::POLICY.precision.eq(PrecisionPolicy::Worst) } {
            Self::ln_1p::<MediumPrecision<P>>(self - Self::ONE)
        } else {
            Self::ln::<P>(self)
        };

        // The composite form. `f32`/`f64` override with the `power` kernel, whose `M1`
        // takes the small answer straight from the two-word log's polynomial.
        Self::exp_m1::<P>(e * l)
    }

    #[inline(always)]
    fn haversin<P: Policy>(self) -> Self {
        // (1 - cos(x)) / 2 = sin^2(x/2); no cancellation near x = 0.
        let s = Self::sin::<P>(self * Self::HALF);
        s * s
    }

    #[inline(always)]
    fn versin<P: Policy>(self) -> Self {
        // 1 - cos(x) = 2 sin^2(x/2)
        let h = Self::haversin::<P>(self);
        h + h
    }

    #[inline(always)]
    fn versinc<P: Policy>(self) -> Self {
        // (1 - cos x)/x^2 = 2 sin^2(x/2) / x^2 = (1/2) * (sin(x/2)/(x/2))^2, an exact
        // identity rather than an approximation, so there is no series and no cutoff.
        // Every singularity is `sinc`'s: it already returns 1 at the origin (giving 1/2
        // here, the true limit) and 0 at infinity (giving 0, likewise correct).
        let s = Self::sinc::<P>(self * Self::HALF);
        (s * s) * Self::HALF
    }

    #[inline(always)]
    fn cos_m1<P: Policy>(self) -> Self {
        // cos(x) - 1 = -(1 - cos(x))
        -Self::versin::<P>(self)
    }

    /// A cheap `n`th root, or `None` to take the general path.
    ///
    /// Called by [`nth_root_n`](Self::nth_root_n) and [`nth_root`](Self::nth_root) at the
    /// `Worst` and `Medium` tiers, and at `Average` for `n <= 8` (the callers gate on the
    /// policy), for `n >= 5`, on
    /// `self` with an odd root's sign already stripped, so a negative `self` here means an
    /// even root of a negative number. `N` is the degree when the caller knows it at compile
    /// time and `0` otherwise. A nonzero `N` takes precedence over `n`. Both callers share the
    /// arithmetic, which keeps them bit-identical. A good estimate needs the element's bit
    /// pattern, which a generic body cannot reach at a concrete width, so the default
    /// declines and `ps`/`pd` override it.
    #[inline(always)]
    fn nth_root_approx<P: Policy, const N: usize>(self, n: u32) -> Option<Self> {
        let _ = n;
        None
    }

    #[inline(always)]
    fn nth_root_n<P: Policy, const N: usize>(self) -> Self {
        let mut x = self;

        crate::const_match! { N;
            0 => Self::NAN, // undefined
            1 => x,
            2 => x.sqrt(),
            3 => x.cbrt_p::<P>(),

            // 4th root is just two square roots, and for regular precision policies this is usually faster than a dedicated 4th root method
            4 if P::POLICY.precision.le(PrecisionPolicy::Average) => x.sqrt().sqrt(),

            _ => {
                let mut is_neg = GenericMask::FALSY;

                // for odd powers, work with absolute value and restore sign later
                if const { N & 1 == 1 } {
                    is_neg = x.is_negative();
                    x = x.abs(); // abs is faster than neg_c, just 1 AND
                }

                // Worst and Medium at any degree it accepts; Average only up to 8, where its
                // bit seed + Halley steps are measured at 1 ulp and faster than below.
                if const {
                    P::POLICY.precision.le(PrecisionPolicy::Medium)
                        || (P::POLICY.precision.le(PrecisionPolicy::Average) && N <= 8)
                } && let Some(r) = Self::nth_root_approx::<P, N>(x, N as u32)
                {
                    return if const { N & 1 == 1 } { r.neg_c(is_neg) } else { r };
                }

                // initial guess using reduced precision
                let y = x.powf_p::<LessPrecision<P>>(Self::splat(E::from_ratio(1, N as crate::LargeInt)));

                // One iteration of Halley's method for nth root
                let y_nm1 = y.powi_p::<P>(N as i32 - 1);

                let np1 = Self::splat(E::from_int((N + 1) as crate::LargeInt));
                let nm1 = Self::splat(E::from_int((N - 1) as crate::LargeInt));

                // Dimensionless form of the correction: q = y^N / x is ~1 whatever the
                // magnitude of x, so t ~ guess_error / 2N and nothing here can overflow
                // or underflow. It is formed as (y^(N-1) / x) * y, about (1/y) * y, because y^N
                // itself can round past MAX when x is near it. The textbook `y * (x - y^N) / ((N+1) y^N + (N-1) x)` has
                // an O(x^{(N+1)/N}) numerator: for N = 5 it overflows past x ~ 1e269
                // (returning infinities with arbitrary sign) and underflows to zero below
                // x ~ 1e-250, silently dropping the refinement there. The extra
                // division's rounding only perturbs t by ~ulp, an O(ulp/2N) relative
                // effect on y, far below the final rounding.
                let q = (y_nm1 / x) * y;
                let t = (Self::ONE - q) / q.mul_adde(np1, nm1);

                // y += 2*y*t
                let mut y2 = t.mul_adde(y + y, y);

                if const { P::POLICY.check_overflow } {
                    // x = 0 makes q = 0/0 and x = inf makes 1 - inf/inf: NaN in t,
                    // while the uncorrected guess is already exact for both. NaN
                    // inputs still pass through (the guess is NaN too).
                    y2 = (x.cmp_eq(Self::ZERO) | x.is_infinite()).select(y, y2);
                }

                if const { N & 1 == 1 } {
                    y2 = y2.neg_c(is_neg);
                }

                y2
            }
        }
    }

    /// The runtime twin of [`nth_root_n`](Self::nth_root_n): the same arithmetic with the degree
    /// as a value, so the two agree to the bit at every `n`. The special cases are one uniform
    /// branch on `n` rather than a compile-time fold.
    #[inline(always)]
    fn nth_root<P: Policy>(self, n: u32) -> Self {
        let mut x = self;

        match n {
            0 => Self::NAN, // undefined
            1 => x,
            2 => x.sqrt(),
            3 => x.cbrt_p::<P>(),
            4 if const { P::POLICY.precision.le(PrecisionPolicy::Average) } => x.sqrt().sqrt(),

            _ => {
                let odd = n & 1 == 1;
                let mut is_neg = GenericMask::FALSY;

                // for odd powers, work with absolute value and restore sign later
                if odd {
                    is_neg = x.is_negative();
                    x = x.abs();
                }

                if (const { P::POLICY.precision.le(PrecisionPolicy::Medium) }
                    || (const { P::POLICY.precision.le(PrecisionPolicy::Average) } && n <= 8))
                    && let Some(r) = Self::nth_root_approx::<P, 0>(x, n)
                {
                    return if odd { r.neg_c(is_neg) } else { r };
                }

                let y = x.powf_p::<LessPrecision<P>>(Self::splat(E::from_ratio(1, n as crate::LargeInt)));

                // Degrees whose `n - 1` leaves `powi`'s range. There the guess is `1 + O(1e-7)`,
                // and `y^n` would only feed `powf`'s own rounding back into it.
                let Ok(nm1_i32) = i32::try_from(n - 1) else {
                    return if odd { y.neg_c(is_neg) } else { y };
                };

                let y_nm1 = y.powi_p::<P>(nm1_i32);

                let np1 =Self::splat(E::from_int((n + 1) as crate::LargeInt));
                let nm1 = Self::splat(E::from_int((n - 1) as crate::LargeInt));

                // The dimensionless Halley step. See the const form for why.
                let q = (y_nm1 / x) * y;
                let t = (Self::ONE - q) / q.mul_adde(np1, nm1);
                let mut y2 = t.mul_adde(y + y, y);

                if const { P::POLICY.check_overflow } {
                    y2 = (x.cmp_eq(Self::ZERO) | x.is_infinite()).select(y, y2);
                }

                if odd {
                    y2 = y2.neg_c(is_neg);
                }

                y2
            }
        }
    }

    fn ln<P: Policy>(self) -> Self;
    fn ln_1p<P: Policy>(self) -> Self;
    fn log2<P: Policy>(self) -> Self;
    fn log10<P: Policy>(self) -> Self;

    // log_b(1 + x) = ln(1 + x) / ln(b) = ln_1p(x) * log_b(e). Routing through the
    // cancellation-safe ln_1p keeps the near-zero accuracy, and scaling by a constant
    // preserves the relative error.
    #[inline(always)]
    fn log2_p1<P: Policy>(self) -> Self {
        Self::ln_1p::<P>(self) * Self::LOG2_E
    }

    #[inline(always)]
    fn log10_p1<P: Policy>(self) -> Self {
        Self::ln_1p::<P>(self) * Self::LOG10_E
    }

    /// The direct form, which cancels near zero (see the trait method's docs). Real f32/f64
    /// vectors override this with `generic::log1pmx_internal`. The default exists so that
    /// ordered-comparison-free types (`Complex` above all, which cannot select a window at
    /// all) still get a correct answer rather than blocking the whole method.
    #[inline(always)]
    fn log1pmx<P: Policy>(self) -> Self {
        Self::ln_1p::<P>(self) - self
    }

    fn log_n_n<P: Policy, const N: usize>(self) -> Self;

    /// The runtime twin of [`log_n_n`](Self::log_n_n). This default goes through
    /// [`log`](Self::log). The real f32/f64 vectors override it with the same table lookup the
    /// const form uses, so the two agree to the bit there.
    #[inline(always)]
    fn log_n<P: Policy>(self, n: u32) -> Self {
        match n {
            0 => Self::ZERO,
            1 => <Self as FloatVector>::INFINITY,
            _ => Self::log::<P>(self, Self::splat(E::from_int(n as crate::LargeInt))),
        }
    }

    #[inline(always)]
    fn log<P: Policy>(self, base: Self) -> Self {
        Self::log2::<P>(self) / Self::log2::<P>(base)
    }

    /// ln(1 - e^(-x))
    #[inline(always)]
    fn ln1m_expnx<P: Policy>(self) -> Self {
        Self::ln::<P>(Self::ONE - Self::exp::<P>(-self))
    }

    fn ln1m_expnx_ext<P: Policy>(self, lnx: Self) -> Self;
}

pub trait SpecializedSpatialMath<E>: SpecializedCoreMath<E> {
    // type Scalar: SpecializedRealMath<E>;

    #[inline(always)]
    fn hypot_n<P: Policy, const N: usize>(values: [Self; N]) -> Self {
        generic::hypot_n_recip_scaled::<Self, E, P, N, false>(values)
    }

    /// The two-argument form of `hypot_n`, with no kernel of its own.
    ///
    /// Both lowerings of `hypot_n` write `N = 2` out as their own arm (the real-vector
    /// `generic::hypot_n_pow2_scaled` and the composite `generic::hypot_n_recip_scaled`),
    /// so this delegates rather than carrying a third kernel that would have to be kept in
    /// step with them. A backend should override `hypot_n`'s `N = 2` arm instead of this
    /// method, so the N-ary callers benefit too.
    #[inline(always)]
    fn hypot<P: Policy>(self, y: Self) -> Self {
        Self::hypot_n::<P, 2>([self, y])
    }

    #[inline(always)]
    fn inv_hypot_n<P: Policy, const N: usize>(values: [Self; N]) -> Self {
        generic::hypot_n_recip_scaled::<Self, E, P, N, true>(values)
    }

    /// The two-argument spelling of `inv_hypot_n`, for the same reason as
    /// [`hypot`](Self::hypot): override `inv_hypot_n`'s `N = 2` arm instead.
    #[inline(always)]
    fn inv_hypot<P: Policy>(self, y: Self) -> Self {
        Self::inv_hypot_n::<P, 2>([self, y])
    }

    #[inline(always)]
    fn hypot_s<P: Policy>(values: &[Self]) -> Self {
        generic::hypot_slice_recip_scaled::<Self, E, P, false>(values)
    }

    #[inline(always)]
    fn inv_hypot_s<P: Policy>(values: &[Self]) -> Self {
        generic::hypot_slice_recip_scaled::<Self, E, P, true>(values)
    }

    fn l1_norm<P: Policy>(self) -> Self;

    #[inline(always)]
    fn l2_norm<P: Policy>(self) -> Self {
        Self::l2_norm_squared::<P>(self).sqrt()
    }

    fn l2_norm_squared<P: Policy>(self) -> Self;
}

/// Backing trait of [`PrimalMathWithPolicy`](crate::math::PrimalMathWithPolicy):
/// a marker for _single-value_ real numbers (plain float vectors, `Compensated`),
/// never derivative- or component-carrying composites like `Dual` or `Complex`.
///
/// Implementing this is also what _provides_ the [`PrimalProjection`] fixpoint:
/// the blanket impl in [`crate::math`] gives every `SpecializedPrimalMath` type
/// `Primal = Self` with identity conversions.
pub trait SpecializedPrimalMath<E>:
    SpecializedRealMath<E> + SpecializedCoreMath<E> + PrimalProjection<Primal = Self>
{
}

pub trait SpecializedRealMath<E>: SpecializedTranscendentalMath<E> + SpecializedSpatialMath<E> {
    #[inline(always)]
    fn tolerance<P: Policy>() -> Self {
        Self::splat(Self::Element::from_int(P::POLICY.precision.tolerance()) * Self::Element::EPSILON)
    }

    #[inline(always)]
    fn to_degrees<P: Policy>(self) -> Self {
        self * Self::FRAC_180_PI
    }

    /// `-x ln x`, `0` at zero, `-inf` below it. The zero case rides the shared guard, since
    /// `ln 0` is the same `0 * -inf` that `xlogy` exists to absorb. Only the negative branch
    /// is specific to this one.
    #[inline(always)]
    fn entr<P: Policy>(self) -> Self {
        let x = flush_like_ln::<Self, P>(self);
        let v = Self::xlog_guarded(x, x, Self::ln::<P>(x));
        x.cmp_lt(Self::ZERO).select(Self::NEG_INFINITY, -v)
    }

    /// `ln(x/y)` for positive `x` and `y`, accurate near `x = y` where the plain ratio is
    /// not. The shared core of [`rel_entr`](Self::rel_entr) and [`kl_div`](Self::kl_div).
    ///
    /// `x/y` rounds to a relative `eps`, so `ln(x/y)` carries an _absolute_ error of `eps`
    /// while the answer itself is `O((x-y)/y)`. That is a relative error of `eps*y/(x-y)`,
    /// unbounded as the arguments approach each other, and a converging optimizer spends
    /// most of its time in exactly that region. Near the diagonal this instead uses
    /// `ln1p((x-y)/y)`, where `x - y` is exact by Sterbenz and no cancellation occurs.
    ///
    /// Neither form is accurate everywhere, so this selects between them per lane.
    /// `ln1p` degrades as `x/y -> 0`, its argument approaching `-1`, while the ratio degrades
    /// on the diagonal. Measured against a 50-digit oracle over 211 points, the split at
    /// `|x - y| < y/2` is never worse than the plain ratio and is up to ten orders better:
    /// worst case `2.0e-16` against `3.7e-6`.
    ///
    /// A third form, `ln x - ln y`, is the only one that works when the ratio leaves the
    /// exponent range: `kl_div(1e-300, 1e300)` underflows the quotient to zero, and
    /// `ln(0) = -inf` for an answer of `-1381.5`. It cancels on the diagonal just as the
    /// ratio does and costs a second `log`, so it is not the general form. Those lanes are
    /// easy to detect: the quotient is outside `[MIN_POSITIVE, MAX]`, meaning it has either
    /// left the exponent range or gone subnormal and lost precision. The fallback sits
    /// behind an `any()` guard, so a packet with no such lane pays one compare. SciPy
    /// returns the infinity here.
    #[inline(always)]
    fn ln_ratio<P: Policy>(x: Self, y: Self) -> Self {
        let d = x - y;
        let near = d.abs().cmp_lt(y * Self::HALF);

        if const { !P::POLICY.avoid_branching } && near.all() {
            return Self::ln_1p::<P>(d / y);
        }

        let q = x / y;
        let spent = q.cmp_lt(Self::MIN_POSITIVE) | q.cmp_gt(Self::MAX);

        let mut far = Self::ln::<P>(q);

        if const { P::POLICY.avoid_branching } || crate::unlikely(spent.any()) {
            far = spent.select(Self::ln::<P>(x) - Self::ln::<P>(y), far);
        }

        if const { !P::POLICY.avoid_branching } && near.none() {
            return far;
        }

        near.select(Self::ln_1p::<P>(d / y), far)
    }

    /// `x ln(x/y)`, the Kullback-Leibler summand, extended by `0` at `x = 0, y >= 0` and
    /// `+inf` everywhere else in the plane. NaN in either argument propagates.
    #[inline(always)]
    fn rel_entr<P: Policy>(self, y: Self) -> Self {
        let x = flush_like_ln::<Self, P>(self);

        // Explicit comparisons rather than the sign-bit predicates: -0.0 has to count as
        // zero here, and `is_negative` would call it negative.
        let inside = x.cmp_gt(Self::ZERO) & y.cmp_gt(Self::ZERO);
        let at_zero = x.cmp_eq(Self::ZERO) & y.cmp_ge(Self::ZERO);
        let nan = x.is_nan() | y.is_nan();

        let v = x * Self::ln_ratio::<P>(x, y);

        at_zero.select(
            Self::ZERO,
            inside.select(v, nan.select(Self::NAN, Self::INFINITY)),
        )
    }

    /// [`rel_entr`](Self::rel_entr) plus the Bregman tail `-x + y`, which is what makes this
    /// non-negative for unnormalized arguments. Note the `x = 0` case is `y`, not `0`: the
    /// tail survives when the log term vanishes.
    ///
    /// This one has a cancellation of its own, worse than `rel_entr`'s and in a different
    /// place. With `y = x(1 + u)`, the log term is `-xu + xu^2/2` and the tail is `+xu`, so
    /// two first-order quantities cancel to a **second**-order answer. Near the diagonal
    /// the textbook form has 100% relative error (measured against a 50-digit oracle).
    /// Written instead as
    ///
    /// ```text
    /// kl_div(x, y) = -x * log1pmx((y - x)/x)
    /// ```
    ///
    /// the cancellation moves inside [`log1pmx`](SpecializedTranscendentalMath::log1pmx),
    /// which is built to handle it. This is an exact identity, the same one the Poisson
    /// deviance uses: `bd0(k, lambda)` in `thermite-special` is this function under another
    /// name.
    ///
    /// The parametrization degrades as `u -> -1`, i.e. `y << x`, so past `|u| >= 1/2` the
    /// direct form runs instead. There the two terms no longer cancel, the answer being
    /// `O(x)` rather than `O(x u^2)`. Worst case over 160 sampled points: `1.8e-15` against
    /// the direct form's `1.0e+00`.
    #[inline(always)]
    fn kl_div<P: Policy>(self, y: Self) -> Self {
        let x = flush_like_ln::<Self, P>(self);

        let inside = x.cmp_gt(Self::ZERO) & y.cmp_gt(Self::ZERO);
        let at_zero = x.cmp_eq(Self::ZERO) & y.cmp_ge(Self::ZERO);
        let nan = x.is_nan() | y.is_nan();

        let u = (y - x) / x;
        let near = u.abs().cmp_lt(Self::HALF);

        let v = if const { !P::POLICY.avoid_branching } && near.all() {
            -(x * Self::log1pmx::<P>(u))
        } else if const { !P::POLICY.avoid_branching } && near.none() {
            x.mul_adde(Self::ln_ratio::<P>(x, y), y - x)
        } else {
            near.select(
                -(x * Self::log1pmx::<P>(u)),
                x.mul_adde(Self::ln_ratio::<P>(x, y), y - x),
            )
        };

        at_zero.select(y, inside.select(v, nan.select(Self::NAN, Self::INFINITY)))
    }

    #[inline(always)]
    fn to_radians<P: Policy>(self) -> Self {
        self * Self::FRAC_PI_180
    }

    #[inline(always)]
    fn wrap_angle<P: Policy>(self) -> Self {
        // self - floor((self + π) / 2π) * 2π
        (-Self::TAU).mul_adde(((self + Self::PI) * (Self::FRAC_1_PI * Self::HALF)).floor(), self)
    }

    #[inline(always)]
    fn angle_diff<P: Policy>(self, other: Self) -> Self {
        (self - other).wrap_angle_p::<P>()
    }

    fn atan2<P: Policy>(self, x: Self) -> Self;

    #[inline(always)]
    fn step<P: Policy>(self, t: Self) -> Self {
        // use z() masked zeroing to avoid branching or select
        Self::ONE.zz(self.cmp_ge(t))
    }

    #[inline(always)]
    fn lerp<P: Policy>(self, a: Self, b: Self) -> Self {
        self.mix(a, b)
    }

    #[inline(always)]
    fn rescale<P: Policy>(self, in_min: Self, in_max: Self, out_min: Self, out_max: Self) -> Self {
        let in_range = in_max - in_min;
        let t = (self - in_min).approx_div_p::<P>(in_range);

        Self::lerp::<P>(t, out_min, out_max)
    }

    #[inline(always)]
    fn logaddexp<P: Policy>(self, other: Self) -> Self {
        // max(a, b) + ln(1 + exp(-|a - b|)): stable against overflow for large a, b.
        let m = self.max(other);
        let d = (self - other).abs();
        let mut r = m + Self::ln_1p::<P>(Self::exp::<P>(-d));

        if const { P::POLICY.check_overflow } {
            // a == b == +-inf makes a - b NaN, but the answer is that infinity (= m). A NaN
            // operand makes it NaN too, and compares unequal, so it propagates through `r`.
            r = (d.is_nan() & self.cmp_eq(other)).select(m, r);
        }

        r
    }

    #[inline(always)]
    fn logmean<P: Policy>(self, other: Self) -> Self {
        // (x - y)/(ln x - ln y) = (x - y)/(2 atanh(f)) with f = (x - y)/(x + y), and since
        // 2 atanh(f) = 2 f atanhc(f) while (x - y)/(2 f) is exactly the arithmetic mean, that
        // whole expression collapses to
        //
        //     logmean(x, y) = (x + y) / (2 atanhc(f))
        //
        // Both halves of the defining form cancel as x approaches y. This one does not: for
        // nearby arguments the subtraction is exact by Sterbenz's lemma, and the ratio `f`
        // is then near zero, where atanhc is most accurate.
        //
        // Going through `atanhc` rather than `atanh` also moves the x == y limit into a
        // function that already fills it in (`atanhc(0) = 1`, giving the arithmetic mean,
        // which is the correct limit), so the guard below is only for exact equality, where
        // f is 0/0 rather than 0.
        //
        // The arithmetic mean `h` is formed from halves, so that `x + y` cannot overflow.
        let d = self - other;
        let h = self.mul_adde(Self::HALF, other * Self::HALF);
        let f = Self::approx_div::<P>(d * Self::HALF, h);
        let mut r = Self::approx_div::<P>(h, Self::atanhc::<P>(f));

        // Far apart (a ratio past 3), `f` rounds toward +-1, where `atanh` is ill-conditioned
        // and then infinite, while neither half of the defining form cancels.
        let far = f.abs().cmp_gt(Self::HALF);
        if const { P::POLICY.avoid_branching } || far.any() {
            r = far.select(Self::approx_div::<P>(d, Self::ln_ratio::<P>(self, other)), r);
        }

        if const { P::POLICY.check_overflow } {
            // x == y makes f itself 0/0, so the limit has to be supplied here.
            r = d.is_zero().select(self, r);
        }

        r
    }

    #[inline(always)]
    fn logsumexp<P: Policy>(values: &[Self]) -> Self {
        // [`logsumexp_n`](Self::logsumexp_n) with the array passes rewritten as slice
        // passes. Every step below is that function's (the shared max, the `ln_1p` split
        // that drops exactly one dominant term, the `used` tie-breaker, the non-finite max
        // select) and is documented there rather than repeated here. The only cost of the
        // runtime length is that the tree reductions become serial folds.
        let Some((&first, rest)) = values.split_first() else {
            // The empty sum is 0, and ln(0) = -inf.
            return Self::NEG_INFINITY;
        };

        if rest.is_empty() {
            return first;
        }

        if rest.len() == 1 {
            return Self::logaddexp::<P>(first, rest[0]);
        }

        let m = fold_slice(
            values,
            #[inline(always)]
            |a, b| a.max(b),
        );

        let mut acc = Self::ZERO;
        let mut r;

        if const { P::POLICY.precision.le(PrecisionPolicy::Worst) } {
            for &v in values {
                acc += Self::exp::<P>(v - m);
            }

            r = m + Self::ln::<P>(acc);
        } else {
            let mut used = <Self::Mask as GenericMask>::FALSY;

            for &v in values {
                let d = v - m;
                let dominant = d.cmp_eq(Self::ZERO).bitandnot(used);

                used |= dominant;
                acc += Self::exp::<P>(d).nz(dominant);
            }

            r = m + Self::ln_1p::<P>(acc);
        }

        if const { P::POLICY.check_overflow } {
            r = m.is_finite().select(r, m);
        }

        r
    }

    #[inline(always)]
    fn logsumexp_n<P: Policy, const N: usize>(mut values: [Self; N]) -> Self {
        // The empty sum is 0, and ln(0) = -inf: the identity element of logaddexp,
        // so folding logsumexp_n over any partition of the inputs agrees.
        if const { N == 0 } {
            return Self::NEG_INFINITY;
        }

        if const { N == 1 } {
            return values[0];
        }

        // The pairwise form is a max, a subtract and one exp. The general path below
        // cannot beat that, and `logaddexp` already handles its own edge cases.
        if const { N == 2 } {
            return Self::logaddexp::<P>(values[0], values[1]);
        }

        // Tree-reduced max, and then a tree-reduced sum below: the max gates every
        // exp and the sum gates the final log, so both reductions sit on the
        // critical path, where O(log N) dependency depth beats a running fold's
        // O(N). (`reduce_array` copies, so `values` is still intact after this.)
        let m = algorithms::reduce_array(
            values,
            #[inline(always)]
            |a, b| a.max(b),
        );

        let mut r;

        if const { P::POLICY.precision.le(PrecisionPolicy::Worst) } {
            let mut i = 0;
            while i < N {
                values[i] = Self::exp::<P>(values[i] - m);
                i += 1;
            }

            algorithms::reduce_in_place(
                &mut values,
                #[inline(always)]
                |a, b| a + b,
            );

            r = m + Self::ln::<P>(values[0]);
        } else {
            // Sum every term _except_ the dominant one, so the total can go into
            // `ln_1p`. The one term at the max contributes exactly exp(0) = 1, which
            // `ln_1p` adds exactly. Summing it in and taking `ln` instead would round
            // `1 + s` before the log sees `s`. In the usual log-domain case (one weight
            // dominating the rest) `s` is tiny, and rounding `1 + s` loses most or all of
            // it, although `s` is the entire correction to `m`.
            //
            // `used` handles ties: duplicates of the max must still contribute, so only
            // the first lane-wise occurrence is dropped. It is a
            // serial chain across the loop, but of single-cycle bitwise ops, so the exps
            // around it stay independent.
            let mut used = <Self::Mask as GenericMask>::FALSY;

            let mut i = 0;
            while i < N {
                let d = values[i] - m;
                let dominant = d.cmp_eq(Self::ZERO).bitandnot(used);

                used |= dominant;
                values[i] = Self::exp::<P>(d).nz(dominant);

                i += 1;
            }

            algorithms::reduce_in_place(
                &mut values,
                #[inline(always)]
                |a, b| a + b,
            );

            r = m + Self::ln_1p::<P>(values[0]);
        }

        if const { P::POLICY.check_overflow } {
            // An infinite (or NaN) max is the answer: every difference against it is
            // NaN otherwise. All-(-inf) inputs are the log-domain zero and must stay
            // -inf rather than becoming NaN, which is why this select is needed.
            r = m.is_finite().select(r, m);
        }

        r
    }

    #[inline(always)]
    fn logsubexp<P: Policy>(self, other: Self) -> Self {
        // ln(e^a - e^b) = a + ln(1 - e^-(a - b)). Nothing here needs a max: the gap has
        // to be positive for the result to exist at all, so the subtraction is already
        // the stable one.
        let d = self - other;

        // `ln(1 - e^-d)` is exactly `ln1m_expnx` of the gap, and the element ladders carry
        // the regime handling. At Average and above both f32 and f64 use the shared
        // two-branch Maechler kernel (`generic::ln1m_expnx_internal`, whose docs cover why
        // no single expression survives both ends of the gap). The lower tiers keep their
        // cheap forms (f32: the clamped rational approximation, f64: the naive
        // expression) with the accuracy losses those tiers accept.
        let mut r = self + Self::ln1m_expnx::<P>(d);

        if const { P::POLICY.check_overflow } {
            // a == b == -inf is the log-domain 0 - 0: the difference is NaN, but the
            // answer is 0, i.e. -inf. (a == b == +inf correctly stays NaN, since
            // inf - inf is not defined.)
            r = (d.is_nan() & self.cmp_eq(Self::NEG_INFINITY)).select(Self::NEG_INFINITY, r);
        }

        r
    }

    #[inline(always)]
    fn smoothstep<P: Policy, const N: usize>(self, edges: Option<(Self, Self)>) -> Self {
        let mut t = self;

        #[cfg(not(target_arch = "spirv"))]
        if let Some(new_t) = FlushDenormals::<P>::flush_denormals([t]) {
            t = new_t[0];
        }

        if let Some((a, b)) = edges {
            t = (t - a).approx_div_p::<P>(b - a);
        }

        if const { P::POLICY.check_overflow } {
            t = clamp_unit_keep_nan(t);
        }

        if const { N == 0 } {
            // t was already scaled to between the edges
            Self::step::<P>(t, Self::HALF)
        } else if const { N == 1 } {
            t // linear
        } else if const { N == 2 } {
            // 3t^2 - 2t^3: two coefficients, no cancellation worth folding for.
            let three: Self = Self::splat(E::from_int(3));
            (Self::TWO.nmul_adde(t, three)) * (t * t)
        } else {
            // S(t) + S(1 - t) = 1, so evaluate on m = min(t, 1 - t) (exact) and reflect. On
            // [0, 1/2] the expansion about m = 1/2 has integer-times-power-of-two
            // coefficients that barely cancel, while the monomial form about 0 cancels badly
            // toward t = 1 (thousands of ulp by N = 6). The identity holds for the
            // polynomial, so inputs outside [0, 1] extrapolate exactly as before.
            let lo = t.cmp_lt(Self::HALF);
            let m = t.min(Self::ONE - t);
            let h = smoothstep_shifted::<Self, P, N>(m) * m.powi_p::<P>(N as i32);
            lo.select(h, Self::ONE - h)
        }
    }

    #[inline(always)]
    fn smoothstep_centered<P: Policy, const N: usize>(self) -> Self {
        let x = self;

        if const { N == 0 } {
            Self::step::<P>(x + Self::HALF, Self::HALF) - Self::HALF
        } else if const { N == 1 } {
            x
        } else {
            // x P(z) with z = 1/4 - x^2: about z = 0 every coefficient is an odd integer
            // times a power of two, and small (at most 32 bits through N = 20).
            let quarter = Self::HALF * Self::HALF;
            let z = x.nmul_adde(x, quarter);

            let odd = const { SmoothstepCentered::<N>::ODD };
            let exp = const { SmoothstepCentered::<N>::EXP };
            const { assert!(all_exact::<E, N>(&SmoothstepCentered::<N>::ODD), "smoothstep order too high for this element type") };

            // Exact by the assertion above, so the fallback is never taken.
            let mut y = Self::splat(E::try_from_int(odd[N - 1]).unwrap_or(E::ZERO)) * Self::TWO.powi_p::<P>(exp[N - 1]);
            let mut k = N - 1;
            while k > 0 {
                k -= 1;
                let c = Self::splat(E::try_from_int(odd[k]).unwrap_or(E::ZERO)) * Self::TWO.powi_p::<P>(exp[k]);
                y = y.mul_adde(z, c);
            }

            x * y
        }
    }

    #[inline(always)]
    fn smoothstep_derivative<P: Policy, const N: usize>(self, edges: Option<(Self, Self)>) -> Self {
        let mut t = self;
        let mut dt_dx = Self::ONE;

        #[cfg(not(target_arch = "spirv"))]
        if let Some(new_t) = FlushDenormals::<P>::flush_denormals([t]) {
            t = new_t[0];
        }

        if let Some((a, b)) = edges {
            let xa = t - a;
            let ba = b - a;

            dt_dx = ba.approx_reciprocal_p::<P>();
            t = xa.approx_div_p::<P>(ba);
        }

        if const { N == 0 } {
            // derivative of step function is infinite at 0.5, so-called Dirac delta function
            t.cmp_eq(Self::HALF).select(Self::INFINITY, Self::ZERO)
        } else if const { N == 1 } {
            dt_dx
        } else {
            if const { P::POLICY.check_overflow } {
                t = clamp_unit_keep_nan(t);
            }

            // S'(t) = c (t (1 - t))^(N - 1), c = (2N - 1) C(2N - 2, N - 1): one product
            // and a power, accurate everywhere (1 - t is exact where it matters).
            let c = const {
                let c = (2 * N as crate::LargeInt - 1) * binomial(2 * N as i32 - 2, N as i32 - 1);
                assert!(c.unsigned_abs() < E::MAX_LARGE_UINT, "smoothstep order too high for this element type");
                c
            };
            // Exact by the assertion above, so the fallback is never taken.
            Self::splat(E::try_from_int(c).unwrap_or(E::ZERO)) * (t * (Self::ONE - t)).powi_p::<P>(N as i32 - 1) * dt_dx
        }
    }

    #[inline(always)]
    fn inverse_smoothstep<P: Policy, const N: usize>(mut y: Self, edges: Option<(Self, Self)>) -> Self {
        let mut ba = Self::ONE;

        #[cfg(not(target_arch = "spirv"))]
        if let Some(new_y) = FlushDenormals::<P>::flush_denormals([y]) {
            y = new_y[0];
        }

        // The search always runs in unit t-space and rescales once at the end. Mapping the
        // bracket through an approximate reciprocal of (b - a) would put the endpoints a
        // rounding error inside [0, 1], so S(t_max) < 1 and y = 1 would have no bracket.
        if let Some((a, b)) = edges {
            ba = b - a;

            crate::const_match! { N;
                0 => return y.step_p::<P>(Self::HALF).mul_adde(ba, a),
                1 => return y.mul_adde(ba, a),
                _ => {}
            }
        }

        // The bracket needs f(0) = -y strictly negative and f(1) = 1 - y not, so the solve
        // runs on y clamped into (0, 1]; lanes at or past either end get the exact endpoint
        // afterwards (S(0) = 0, S(1) = 1), which also covers out-of-range y. A NaN fails the
        // compare and solves as MIN_POSITIVE, since `max` would keep it on some backends and
        // leave the bracket without a sign change. It is restored afterwards.
        let ys = y
            .cmp_gt(Self::MIN_POSITIVE)
            .select(y, Self::MIN_POSITIVE)
            .min(Self::ONE);

        crate::const_match! { N;
            0 => return y.step_p::<P>(Self::HALF),
            1 => return y,
            _ => {}
        }

        if const { N == 2 } {
            // N=2 has a closed-form solution.
            // Out-of-range y would take asin past +-1 into NaN, and the endpoints come
            // back an ulp off through asin/sin, so both get the same treatment as the
            // Newton path below: clamp, then exact endpoints.
            let yc = if const { P::POLICY.check_overflow } {
                clamp_unit_keep_nan(y)
            } else {
                y
            };

            let mut t = if const { P::POLICY.precision.ge(PrecisionPolicy::Best) } {
                // t = 1/2 - sin(asin(1 - 2y)/3) cancels as y -> 0 (inverse(1e-300) came
                // out 5.6e-17). The same root with no subtraction: with
                // a = asin(sqrt(y))/3 in [0, pi/6],
                //   t = 2 sin(a) sin(a + pi/3) = s (s + sqrt(3) c),
                // both terms non-negative. asin(sqrt(y)) is ill-conditioned as y -> 1,
                // so the upper half solves the mirror S(1 - t) = 1 - S(t) on 1 - y,
                // which is exact there. 3.8 ulp against a 400-digit reference down to
                // y = 2^-999, where the form below reads 1.6e150.
                let flip = yc.cmp_gt(Self::HALF);
                let ym = flip.select(Self::ONE - yc, yc);

                let a = ym.sqrt().asin_p::<P>() / Self::splat(E::from_int(3));
                let (s, c) = a.sin_cos_p::<P>();
                let tm = s * c.mul_adde(Self::SQRT_3, s);

                flip.select(Self::ONE - tm, tm)
            } else {
                let mut t = yc.nmul_adde(Self::TWO, Self::ONE).asin_p::<P>();

                if const { P::POLICY.precision.le(PrecisionPolicy::Medium) } {
                    t *= Self::splat(E::from_ratio(1, 3)); // multiply by 1/3 for medium precision
                } else {
                    // exact division for higher precisions
                    t /= Self::splat(E::from_int(3));
                }

                let mut t = Self::HALF - t.sin_p::<P>();

                if const { P::POLICY.check_overflow } {
                    t = yc.cmp_le(Self::ZERO).select(Self::ZERO, t);
                    t = yc.cmp_ge(Self::ONE).select(Self::ONE, t);
                }

                t
            };

            if let Some((a, _)) = edges {
                // rescale to original edges
                t = t.mul_adde(ba, a);
            }

            return t;
        }

        use crate::math::algorithms::{RelativeNewton, RootFinder as _, StandardNewton};

        let coeffs = const { Smoothstep::<N>::COEFFICIENTS };

        // (S(t) / t, S'(t)), sharing a = t^(N-2): S = t a t K(t - 1/2) with K the expansion
        // `smoothstep` uses on [0, 1/2], and S' = c a (1 - t)^(N-2) t (1 - t). The first
        // element is the factor the residual multiplies by t and subtracts the target from,
        // fused. K is well conditioned where the accurate tier solves (u <= 1/2). The fast
        // tier also reaches t > 1/2, where it stays a correct polynomial.
        //
        // Only reached for N >= 3, but still monomorphized (and its const-generic arithmetic
        // const-evaluated) for N = 0/1, where `N - 2` would underflow at compile time.
        #[inline(always)]
        fn eval<V: FloatVector + CoreMathWithPolicy, P: Policy, const N: usize>(t: V) -> (V, V) {
            let c = const {
                let c = (2 * N as crate::LargeInt - 1) * binomial(2 * N as i32 - 2, N as i32 - 1);
                assert!(
                    c.unsigned_abs() < <V::Element as FloatElement>::MAX_LARGE_UINT,
                    "smoothstep order too high for this element type"
                );
                c
            };

            let n = V::ONE - t;
            let a = t.powi_p::<P>(N as i32 - 2);
            let ab = a * n.powi_p::<P>(N as i32 - 2);

            // The derivative needs no clamp: every solve below is bracketed.
            let s_over_t = (a * t) * smoothstep_shifted::<V, P, N>(t);
            // Exact by the assertion above, so the fallback is never taken.
            let ds = V::splat(<V::Element as FloatElement>::try_from_int(c).unwrap_or(<V::Element as crate::element::Element>::ZERO)) * ab * (t * n);
            (s_over_t, ds)
        }

        if const { P::POLICY.precision.lt(PrecisionPolicy::Average) } {
            // The fast tiers: midpoint seed, absolute |f| <= tol stop, no mirror. Converges
            // in a few steps for mid-range y, but stops hundreds of ulp short in the interior
            // and loses all relative accuracy for tiny y or y near 1 (see the path below).
            let (v, _converged) = StandardNewton::new(Self::tolerance::<P>())
                .bounded(Self::ZERO, Self::ONE)
                .solve::<P, _>(
                    Self::HALF,
                    GenericMask::TRUTHY,
                    #[inline(always)]
                    move |t: Self| {
                        let (s, ds) = eval::<Self, P, N>(t);
                        (t.mul_sube(s, ys), ds)
                    },
                );

            let t = y.cmp_le(Self::ZERO).select(Self::ZERO, v);
            let mut t = y.cmp_ge(Self::ONE).select(Self::ONE, t);

            if const { P::POLICY.check_overflow } {
                t = y.is_nan().select(y, t);
            }

            return match edges {
                Some((a, _)) => t.mul_adde(ba, a),
                None => t,
            };
        }

        // Solve on the lower half only. S(1 - t) = 1 - S(t), so for y > 1/2 the root is 1 - u
        // with S(u) = 1 - y, and 1 - y is exact there. Solving S(t) = y directly near t = 1
        // forms S(t) - y from two values near 1, whose cancellation error is amplified by
        // 1/S'(t) where S is flat: order 8 read 9400 ulp at y = 0.99. The floor keeps
        // f(0) = -ym strictly negative for the bracket. y = 1 is snapped to 1 below anyway.
        let flip = ys.cmp_gt(Self::HALF);
        let ym = flip.select(Self::ONE - ys, ys).max(Self::MIN_POSITIVE);

        // Seed from the leading term, S(u) ~ C u^N with C the constant coefficient of the
        // Horner polynomial: u0 = (ym / C)^(1/N). From the midpoint, Newton on a power law
        // gains only a factor (N-1)/N per step, so a root at 1e-38 would exhaust the
        // iteration budget. From here a few quadratic steps finish it. Only the iteration
        // count depends on the seed, so the lowest precision tier is enough.
        let lead = coeffs.last().copied().unwrap_or(1);
        let u0 = (ym * Self::splat(E::from_ratio(1, lead)))
            .nth_root_n_p::<crate::math::policy::policies::WorstPrecision<P>, N>()
            .min(Self::HALF);

        // Relative stop: |step| <= tol * |u|, so a tiny root is resolved to a few ulp of
        // itself. An absolute |f| <= tol test would stop at any u whose S(u) is below the
        // tolerance, 36 orders of magnitude early for y = 1e-300 at order 8. The bracket is
        // [0, 1] although u <= 1/2: at y = 1/2 the root IS 1/2, and a root on the bracket's
        // edge rejects every Newton step that reaches it, degrading to bisection.
        let (u, _converged) = RelativeNewton::new(Self::tolerance::<P>())
            .bounded(Self::ZERO, Self::ONE)
            .solve::<P, _>(
                u0,
                GenericMask::TRUTHY,
                #[inline(always)]
                move |t: Self| {
                    let (s, ds) = eval::<Self, P, N>(t);
                    (t.mul_sube(s, ym), ds)
                },
            );

        let v = flip.select(Self::ONE - u, u);

        let t = y.cmp_le(Self::ZERO).select(Self::ZERO, v);
        let mut t = y.cmp_ge(Self::ONE).select(Self::ONE, t);

        if const { P::POLICY.check_overflow } {
            t = y.is_nan().select(y, t);
        }

        match edges {
            Some((a, _)) => t.mul_adde(ba, a),
            None => t,
        }
    }

    #[inline(always)]
    fn smooth_interpolator<P: Policy>(x: Self, edges: Option<(Self, Self)>, k: Self) -> Self {
        let mut t = x;

        #[cfg(not(target_arch = "spirv"))]
        if let Some(new_t) = FlushDenormals::<P>::flush_denormals([t]) {
            t = new_t[0];
        }

        if let Some((a, b)) = edges {
            // rescale t to [0, 1]
            t = (t - a) / (b - a);
        }

        let kt = k * t;

        // (2x-1) / (kx^2-kx)
        let e = t.mul_sube(Self::TWO, Self::ONE) / kt.mul_sube(t, kt);

        // exp(e) + 1
        let d = e.exp_p::<P>() + Self::ONE;

        // 1/(exp(e) + 1), it's important this is done in extra precision
        let mut res = d.approx_reciprocal_p::<ExtraPrecision<P>>();

        let overflow = e.is_infinite();

        // If the denominator is small enough, it could cause overflow,
        // however that only really happens when t is very close to 0 or 1,
        // or when k is very small. So approximate it with a step function.
        if const { P::POLICY.avoid_branching } || crate::unlikely(overflow.any()) {
            res = overflow.select(t.step_p::<P>(Self::HALF), res);
        }

        // these are important since the Exp formulation is discontinuous at 0 and 1,
        // and this maintains the asymptotes when t is outside the range [0, 1]
        res = t.cmp_ge(Self::ONE).select(Self::ONE, res);
        res = t.cmp_le(Self::ZERO).select(Self::ZERO, res);

        res
    }

    #[inline(always)]
    fn smooth_interpolator_inverse<P: Policy>(y: Self, edges: Option<(Self, Self)>, k: Self) -> Self {
        // k ln(1/y - 1)
        let l = k * (y.approx_reciprocal_p::<P>() - Self::ONE).ln_p::<P>();

        // ((l + 2) - sqrt(l^2 + 4)) / 2l. For l >= 0 `a - b` cancels (and is 0/0 at l = 0), so
        // take the conjugate there, 2 / (a + b). For l < 0 it is `a + b` that would cancel.
        let a = l + Self::TWO;
        let b = l.mul_adde(l, Self::splat(E::from_int(4))).sqrt();
        let pos = l.cmp_ge(Self::ZERO);
        let mut t = pos.select(Self::TWO, a - b) / pos.select(a + b, Self::TWO * l);

        // handle out-of-bounds inputs
        t = y.cmp_ge(Self::ONE).select(Self::ONE, t);
        t = y.cmp_le(Self::ZERO).select(Self::ZERO, t);

        if let Some((a, b)) = edges {
            // rescale t to the original edges
            t = t.mul_adde(b - a, a);
        }

        t
    }
}

impl<E, V> SpecializedFloatMath<E> for V
where
    E: FloatElement,
    V: FloatVectorWithBits<Element = E>,
{
}

impl<P: Policy> FlushDenormals<P> {
    #[inline(always)]
    pub fn flush_denormals<V: FloatVector, const N: usize>(values: [V; N]) -> Option<[V; N]> {
        V::with_bits(values, FlushDenormals::<P>(PhantomData))
    }
}

impl<P: Policy, const N: usize, V: FloatVector> AsFloatVectorWithBitsKernel<V, N> for FlushDenormals<P> {
    type Output = [V; N];

    #[inline(always)]
    fn with_bits<
        W: FloatVectorWithBits<
                Element = <V>::Element,
                Lanes = <V>::Lanes,
                Mask = <V>::Mask,
                Signed = <V>::Signed,
                Unsigned = <V>::Unsigned,
                ExtendedPrecision = <V as FloatVector>::ExtendedPrecision,
            > + CastVector<V>,
    >(
        self,
        v: [W; N],
    ) -> Self::Output {
        let mut out: [core::mem::MaybeUninit<V>; N] = [const { core::mem::MaybeUninit::uninit() }; N];
        for i in 0..N {
            out[i].write(W::cast_into(v[i].flush_denormals::<P>()));
        }
        // SAFETY: every slot was written by the loop above.
        unsafe { core::mem::transmute_copy(&out) }
    }
}

impl<const N: usize> Smoothstep<N> {
    // ensure these coefficients are generated at compile time
    pub const COEFFICIENTS: [crate::LargeInt; N] = const {
        let mut coeffs = [0; N];
        // `N as i32 - 1` (not `(N - 1) as i32`) so the N=0 case, an empty coeff
        // array whose loop never runs and leaves `n` unused, doesn't underflow `usize`
        // at compile time. This lets `smoothstep`/`inverse_smoothstep::<0>` compile.
        let n = N as i32 - 1;

        let mut k = 0;
        while k < N {
            let c = binomial(-1 - n, k as i32) * binomial(n + n + 1, n - k as i32);

            // store in reverse order for easier polynomial evaluation
            coeffs[N - k - 1] = c;
            k += 1;
        }

        coeffs
    };
}

/// `t` clamped to `[0, 1]` with NaN kept. `clamp` would turn a NaN into a bound on the backends
/// whose `min`/`max` return their second operand.
#[inline(always)]
fn clamp_unit_keep_nan<V: FloatVector>(t: V) -> V {
    let t = t.cmp_lt(V::ZERO).select(V::ZERO, t);
    t.cmp_gt(V::ONE).select(V::ONE, t)
}

/// `S_N(t) / t^N` expanded about `t = 1/2`: `sum_j R_j 2^(j + 1 - N) (t - 1/2)^j`, the
/// powers of two exact and folded into the constants. Well conditioned on `[0, 1/2]`, where
/// [`smoothstep`](SpecializedRealMath::smoothstep) folds its input and
/// [`inverse_smoothstep`](SpecializedRealMath::inverse_smoothstep) solves, and a polynomial
/// identity everywhere. `N >= 2`.
#[inline(always)]
fn smoothstep_shifted<V: FloatVector + CoreMathWithPolicy, P: Policy, const N: usize>(t: V) -> V {
    let w = t - V::HALF;
    let r = const { SmoothstepFolded::<N>::R };
    const { assert!(all_exact::<V::Element, N>(&SmoothstepFolded::<N>::R), "smoothstep order too high for this element type") };

    // Exact by the assertion above, so the fallback is never taken.
    let mut y = V::splat(<V::Element as FloatElement>::try_from_int(r[N - 1]).unwrap_or(<V::Element as crate::element::Element>::ZERO));
    let mut j = N - 1;
    while j > 0 {
        j -= 1;
        let c = V::splat(<V::Element as FloatElement>::try_from_int(r[j]).unwrap_or(<V::Element as crate::element::Element>::ZERO))
            * V::TWO.powi_p::<P>(j as i32 + 1 - N as i32);
        y = y.mul_adde(w, c);
    }
    y
}

/// Whether every entry is below `E`'s exact integer range, so `try_from_int` accepts it.
const fn all_exact<E: FloatElement, const N: usize>(table: &[crate::LargeInt; N]) -> bool {
    let mut i = 0;
    while i < N {
        if table[i].unsigned_abs() >= E::MAX_LARGE_UINT {
            return false;
        }
        i += 1;
    }
    true
}

/// `C(n, k)` in `i128`, for the coefficient builders below.
const fn binomial_wide(n: i128, k: i128) -> i128 {
    let mut res = 1;
    let mut i = 0;
    while i < k {
        res = res * (n - i) / (i + 1);
        i += 1;
    }
    res
}

/// `i128` to `LargeInt`, failing at compile time rather than truncating.
const fn narrow(v: i128) -> crate::LargeInt {
    assert!(
        v >= crate::LargeInt::MIN as i128 && v <= crate::LargeInt::MAX as i128,
        "smoothstep coefficient out of range for this N"
    );
    v as crate::LargeInt
}

/// The order-`N` smoothstep folded onto `[0, 1/2]`: `S(t) = u^N R(u - 1) / 2^(2N - 1)` with
/// `u = 2t`, ascending. With `S(t) = t^N sum_k c_k t^k`,
/// `R_j = sum_{k >= j} c_k 2^(N - 1 - k) C(k, j)`, integers. They fit `from_int` exactly
/// through the supported orders (23.5 bits at `N = 10`, 52.5 at `N = 20`).
pub struct SmoothstepFolded<const N: usize>;

impl<const N: usize> SmoothstepFolded<N> {
    pub const R: [crate::LargeInt; N] = const {
        let n = N as i128;
        let mut r = [0; N];
        let mut j = 0;
        while j < N {
            let mut acc: i128 = 0;
            let mut k = j;
            while k < N {
                let ki = k as i128;
                let sign = if k % 2 == 0 { 1 } else { -1 };
                let c = sign * binomial_wide(n + ki - 1, ki) * binomial_wide(2 * n - 1, n - 1 - ki);
                acc += c * (1i128 << (N - 1 - k)) * binomial_wide(ki, j as i128);
                k += 1;
            }
            r[j] = narrow(acc);
            j += 1;
        }
        r
    };
}

/// `smoothstep_centered`: `S(1/2 + x) - 1/2 = x sum_k p_k z^k` with `z = 1/4 - x^2`,
/// `p_k = ODD[k] 2^EXP[k]`, `ODD[k]` odd (or 0).
///
/// From `D(x) = c int_0^x (1/4 - y^2)^M dy`, `M = N - 1`, `c = (2M + 1) C(2M, M)`:
/// `p_k = (-1)^k 4^(k - M) sum_{j >= k} (-1)^j (c C(M, j) / (2j + 1)) C(j, k)`. Each
/// `c C(M, j)` is a multiple of `2j + 1`, so the sum is an integer. Its odd part is at most
/// 32 bits through `N = 20`.
pub struct SmoothstepCentered<const N: usize>;

impl<const N: usize> SmoothstepCentered<N> {
    const PARTS: ([crate::LargeInt; N], [i32; N]) = const {
        let m = N as i128 - 1;
        let c = (2 * m + 1) * binomial_wide(2 * m, m);
        let (mut odd, mut exp) = ([0; N], [0; N]);
        let mut k = 0;
        while k < N {
            let ki = k as i128;
            let mut t: i128 = 0;
            let mut j = k;
            while j < N {
                let ji = j as i128;
                let num = c * binomial_wide(m, ji);
                assert!(
                    num % (2 * ji + 1) == 0,
                    "smoothstep_centered coefficient is not an integer"
                );
                let sign = if j % 2 == 0 { 1 } else { -1 };
                t += sign * (num / (2 * ji + 1)) * binomial_wide(ji, ki);
                j += 1;
            }
            if k % 2 == 1 {
                t = -t;
            }
            let mut e = 2 * k as i32 - 2 * (N as i32 - 1);
            while t != 0 && t % 2 == 0 {
                t /= 2;
                e += 1;
            }
            odd[k] = narrow(t);
            exp[k] = e;
            k += 1;
        }
        (odd, exp)
    };

    pub const ODD: [crate::LargeInt; N] = Self::PARTS.0;
    pub const EXP: [i32; N] = Self::PARTS.1;
}

/// Reduce a slice with `f`, seeded from its first element. The slice must be non-empty.
///
/// A serial fold rather than the log-depth `algorithms::reduce_*`, which take an array that
/// the slice forms do not have. The runtime length costs dependency depth, so the slice
/// forms are for convenience rather than speed. A caller who wants the tree uses `*_n`.
#[inline(always)]
fn fold_slice<V: Copy>(values: &[V], f: impl Fn(V, V) -> V) -> V {
    let (&first, rest) = values.split_first().expect("fold_slice on an empty slice");

    let mut acc = first;
    for &v in rest {
        acc = f(acc, v);
    }

    acc
}

const fn binomial(a: i32, b: i32) -> crate::LargeInt {
    if b <= 0 {
        return 1;
    }

    let mut res: crate::LargeInt = 1;
    let mut i = 0;

    while i < b {
        let n: crate::LargeInt = res * (a - i) as crate::LargeInt;
        res = n / (i + 1) as crate::LargeInt;

        i += 1;
    }

    res
}
