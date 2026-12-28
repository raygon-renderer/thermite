use crate::{Compensated, CompensatedFloatVector, ScalarValue};

use thermite::prelude::*;

use thermite::element::FloatElementWithBits;
use thermite::vector::AsFloatVectorWithBitsKernel;

use thermite::math::policy::{
    PrecisionPolicy,
    policies::{CheckOverflow, PreserveDenormals},
};
use thermite::math::specialized::{
    SpecializedCoreMath, SpecializedPrimalMath, SpecializedRealMath, SpecializedSpatialMath,
    SpecializedTranscendentalMath,
};
use thermite::math::{PrimalProjection, RealMathWithPolicy, TranscendentalMathWithPolicy};

const EXP_MODE_EXP: u8 = ExpMode::Exp as u8;
const EXP_MODE_EXPM1: u8 = ExpMode::Expm1 as u8;
const EXP_MODE_EXPH: u8 = ExpMode::Exph as u8;
const EXP_MODE_POW2: u8 = ExpMode::Pow2 as u8;
const EXP_MODE_POW2M1: u8 = ExpMode::Pow2m1 as u8;
const EXP_MODE_POW10: u8 = ExpMode::Pow10 as u8;
const EXP_MODE_POW10M1: u8 = ExpMode::Pow10m1 as u8;

//         Self { value, error }
//     }

//     #[inline(always)]
//     pub(crate) fn frexp_p<P: Policy>(self) -> (Self, V::SignedBits) {
//         let (value, exp) = self.value.frexp_p::<P>();
//         let result = Self {
//             value,
//             error: self.error.ldexp_p::<P>(-exp), // scale error accordingly
//         };
//         (result, exp)
//     }
// }

const MAX_PRECISION_HI_ONLY: PrecisionPolicy = PrecisionPolicy::Average;

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum ExpMode {
    Exp = 0, // exp(x)
    Expm1,   // exp(x) - 1
    Exph,    // exp(x) / 2
    Pow2,    // 2^x
    Pow2m1,  // 2^x - 1
    Pow10,   // 10^x
    Pow10m1, // 10^x - 1
}

// Deliberately its own primal: the error half of a double-double constant
// carries real precision, not augmentation, so tables must keep it.
#[thermite::no_panic_all]
impl<V: CompensatedFloatVector> PrimalProjection for Compensated<V>
where
    V: RealMathWithPolicy,
{
    type Primal = Self;

    #[inline(always)]
    fn from_primal(p: Self::Primal) -> Self {
        p
    }

    #[inline(always)]
    fn to_primal(self) -> Self::Primal {
        self
    }
}

#[thermite::no_panic_all]
impl<V: CompensatedFloatVector> SpecializedCoreMath<Compensated<V::Element>> for Compensated<V>
where
    V: RealMathWithPolicy,
{
    #[inline(always)]
    fn inverse_sqrt<P: Policy>(self) -> Self {
        Self::rsqrt(self)
    }
}

impl<V: CompensatedFloatVector> SpecializedPrimalMath<Compensated<V::Element>> for Compensated<V> where
    V: RealMathWithPolicy
{
}

#[thermite::no_panic_all]
impl<V: CompensatedFloatVector> SpecializedTranscendentalMath<Compensated<V::Element>> for Compensated<V>
where
    V: RealMathWithPolicy,
{
    /// `$(\sin \pi x, \cos \pi x)$`, reducing **before** multiplying by pi.
    ///
    /// The inherited default is `sin_cos(self * PI)`, which loses much of the extra
    /// precision. Forming `x * PI` rounds the product, so the argument passed to `sin_cos`
    /// already carries an absolute error of about `|x| * 2^-106`. At `x = -1000.5` (an
    /// ordinary argument for the gamma reflection) that costs three or four digits before
    /// the trigonometry starts.
    ///
    /// Reducing first avoids that error. `sin(pi(n + r)) = (-1)^n sin(pi r)` for integer
    /// `n`, and `x - round(x)` is *exact*, so the only rounded product is `r * PI` with
    /// `|r| <= 1/2`. Same for cosine, with the same sign flip.
    #[inline(always)]
    fn sincos_pi<P: Policy>(self) -> (Self, Self) {
        // n = round(x), r = x - n exactly, |r| <= 1/2.
        let n = self.value().round();
        let r = self - Self::new(n);

        let (s, c) = <Self as SpecializedTranscendentalMath<Compensated<V::Element>>>::sin_cos::<P>(r * Self::PI);

        // (-1)^n: odd n flips both. Halving is exact, so `n/2` having a fractional part
        // is the oddness test. Past 2^mantissa every representable value is even, and the
        // test reports those as even too.
        let half = n * V::HALF;
        let odd = half.cmp_ne(half.floor());

        (s.neg_c(odd), c.neg_c(odd))
    }

    #[inline(always)]
    fn sin_cos<P: Policy>(self) -> (Self, Self) {
        // 1. Argument Reduction
        // Reduce x to r in [-pi/4, pi/4]
        // k = round(x / (pi/2))

        // 1a. Calculate k = round(x / (pi/2)) = round(x * (2/pi))
        let mut k = (self * Self::FRAC_2_PI).value().round();
        let k_comp = Self::new(k);

        // 1b. Compute r = x - k * (pi/2)
        // We must use the Compensated constant FRAC_PI_2 for high precision subtraction.
        // x - (k * PI/2)
        let mut r = k_comp.mul_add(-Self::FRAC_PI_2, self);

        if const { P::POLICY.check_overflow } {
            // Once x * 2/pi passes the mantissa width, neighbouring `k` are more than 1
            // apart and `r` is still many quadrants long. Reduce the remainder again, and
            // keep the quadrant number modulo 4, so it also stays in integer range. This is
            // a no-op for ordinary arguments, and good up to where the two words of pi/2
            // run out of bits.
            let k2 = (r * Self::FRAC_2_PI).value().round();
            r = Self::new(k2).mul_add(-Self::FRAC_PI_2, r);

            let quarter_k = (k * V::splat(FloatElement::from_ratio(1, 4))).floor();
            k = quarter_k.nmul_adde(V::splat(<V::Element as FloatElement>::ConstInt::<4>::VALUE), k) + k2;

            // Past that point `r` is noise. Zero it, since the series would overflow.
            r = r.nz(r.value.abs().cmp_gt(V::ONE));
        }

        let r2 = -r.square(); // -r^2, used for iterative multiplication

        // 2. Series Expansion
        // sin(r) = r - r^3/3! + r^5/5! ...
        // cos(r) = 1 - r^2/2! + r^4/4! ...

        // Initialize sums and terms
        // Term indices:
        // k=1: sin term needs /2*3, cos term needs /1*2

        let mut sin = r;
        let mut term_s = r;

        let mut cos = Self::ONE;
        let mut term_c = Self::ONE;

        let shift = if P::POLICY.unroll_loops { 1 } else { 0 }; // Conservative unroll
        let mut i = 1;

        // NaN never equals itself, so those lanes count as converged from the start.
        let is_nan = r.is_nan();

        // Approx 20 iterations sufficient for full compensated precision
        let max_i = (P::POLICY.max_iterations >> shift) + 1;

        while i < max_i {
            let next_i = i + (1 << shift);
            let prev_s = sin;
            let prev_c = cos;

            for k in i..next_i {
                let k2 = (2 * k) as i64;

                let div_c = (k2 - 1) * k2; // ((2k-1)*2k)
                let div_s = k2 * (k2 + 1); // (2k*(2k+1))

                // These should almost always succeed, since within the iteration limits
                // k will be at most around 20, so div_c and div_s will be at most
                // around 1600 or so before converging. This is well within the range of
                // even f32 integer representation.
                let (Some(div_c), Some(div_s)) = (FloatElement::try_from_int(div_c), FloatElement::try_from_int(div_s))
                else {
                    #[cold]
                    fn this_branch_is_unlikely() {}
                    this_branch_is_unlikely();
                    break;
                };

                // Update Cosine Term: prev_term * (-r^2) / div_c
                term_c *= r2 / V::splat(div_c);
                cos.accumulate_unnormalized(term_c);

                // Update Sine Term: prev_term * (-r^2) / div_s
                term_s *= r2 / V::splat(div_s);
                sin.accumulate_unnormalized(term_s);
            }

            if (is_nan | (prev_s.cmp_eq(sin) & prev_c.cmp_eq(cos))).all() {
                // println!("trig converged at i={}", next_i - 1);
                break;
            }

            i = next_i;
        }

        // If we have bit manipulation capabilities, we can analyze k directly
        // for efficient quadrant handling.
        if let Some((bit0, bit1)) = thermite::with_bits!([k]: [V; 1]
            as fn(values: [W; _]) -> (V::Mask, V::Mask) where V: CompensatedFloatVector
        {
            // Use integer mask logic on k. We can check the low 2 bits of k.
            let k_int: W::SignedBits = values[0].cast();

            // Construct bitmasks
            let bit0 = (k_int & NumericVector::ONE).cmp_ne(NumericVector::ZERO); // true if k % 2 != 0 (quadrants 1, 3)
            let bit1 = (k_int & NumericVector::TWO).cmp_ne(NumericVector::ZERO); // true if k % 4 >= 2 (quadrants 2, 3)

            (bit0.cast(), bit1.cast())
        }) {
            // Reconstruction using bitwise quadrant logic
            // Determine the final sin/cos based on the quadrant k.
            // The quadrant mapping for sin(x) / cos(x) where x = k * pi/2 + r:
            // k % 4 == 0:  sin ->  s,   cos ->  c
            // k % 4 == 1:  sin ->  c,   cos -> -s
            // k % 4 == 2:  sin -> -s,   cos -> -c
            // k % 4 == 3:  sin -> -c,   cos ->  s

            // Swap sin/cos if k is odd (quadrants 1, 3), and normalize the results
            let mut final_sin = bit0.select(cos, sin).normalize();
            let mut final_cos = bit0.select(sin, cos).normalize(); // Note: sign is handled next

            // Sign logic:
            // Sin sign: positive in 0, 1. Negative in 2, 3. -> invert if bit1 is true.
            // Cos sign: positive in 0, 3. Negative in 1, 2. -> invert if (bit0 ^ bit1) is true.
            let neg_sin = bit1;
            let neg_cos = bit0 ^ bit1;

            final_sin.value = final_sin.value.neg_c(neg_sin);
            final_sin.error = final_sin.error.neg_c(neg_sin);

            final_cos.value = final_cos.value.neg_c(neg_cos);
            final_cos.error = final_cos.error.neg_c(neg_cos);

            return (final_sin, final_cos); // skip the fallback implementation
        }

        // Reconstruction (Pure Float)
        //
        // We calculate coefficients S_k and C_k based on k mod 4 using only float math.
        // k_rem = k - 4 * round(k / 4). Range is {-2, -1, 0, 1, 2}.
        //
        // Mapping:
        // k_rem  |  C_k (cos k*pi/2)  |  S_k (sin k*pi/2)
        // ------------------------------------------------
        //   0    |    1               |    0
        //   1    |    0               |    1
        //   2    |   -1               |    0
        //  -1    |    0               |   -1
        //  -2    |   -1               |    0
        //
        // Formulas:
        // C_k = 1 - |k_rem|
        // S_k = k_rem * (2 - |k_rem|)

        let k_div4 = (k * V::splat(FloatElement::from_ratio(1, 4))).round();
        let k_rem = k_div4.nmul_adde(V::splat(<V::Element as FloatElement>::ConstInt::<4>::VALUE), k);
        let k_rem_abs = k_rem.abs();

        let c_k = V::ONE - k_rem_abs;
        let s_k = k_rem * (V::TWO - k_rem_abs);

        // Apply rotation:
        // sin(out) = sin(r)*C_k + cos(r)*S_k
        // cos(out) = cos(r)*C_k - sin(r)*S_k

        // Efficient mixing without full compensated addition (since terms are disjoint/zero)
        let final_sin = Compensated {
            value: cos.value.mul_adde(s_k, sin.value * c_k),
            error: cos.error.mul_adde(s_k, sin.error * c_k),
        };

        let final_cos = Compensated {
            value: sin.value.nmul_adde(s_k, cos.value * c_k),
            error: sin.error.nmul_adde(s_k, cos.error * c_k),
        };

        (final_sin, final_cos)
    }

    #[inline(always)]
    fn sinc<P: Policy>(self) -> Self {
        // The compensated 4th root epsilon, so the dropped x^6 term is below the low word.
        let is_tiny = self.value().abs().cmp_lt(<Self as FloatConsts>::FOURTH_ROOT_EPSILON.value);

        let x2 = self.square();

        // if branching, use Taylor series for tiny x without calling sine.
        if const { !P::POLICY.avoid_branching } && is_tiny.all() {
            let res = x2 / V::splat(<V::Element as FloatElement>::ConstInt::<120>::VALUE);
            return x2.mul_add(res - Self::FRAC_1_6, Self::ONE);
        }

        // For very small x, sinc(x) ~ 1 - x^2/6 + x^4/120
        let num = is_tiny.select(x2, self.sin_p::<P>());
        let den = is_tiny.select(
            Self::splat_value(<V::Element as FloatElement>::ConstInt::<120>::VALUE),
            self,
        );

        // combined division, since division is expensive
        let mut y = num / den;

        y = is_tiny.select(x2.mul_add(y - Self::FRAC_1_6, Self::ONE), y);

        if const { P::POLICY.check_overflow } {
            y = self.value().is_infinite().select(Self::ZERO, y);
        }

        y
    }

    /// `atanh(x)/x`, the cardinal form of `atanh`: same structure as `sinc` below, with the
    /// even series `1 + x^2/3 + x^4/5`. Domain `[-1, 1]`, where both ends are `+inf`.
    #[inline(always)]
    fn atanhc<P: Policy>(self) -> Self {
        let is_tiny = self.value().abs().cmp_lt(<Self as FloatConsts>::FOURTH_ROOT_EPSILON.value);

        let x2 = self.square();

        if const { !P::POLICY.avoid_branching } && is_tiny.all() {
            let res = x2 / V::splat(<V::Element as FloatElement>::ConstInt::<5>::VALUE);
            return x2.mul_add(res + Self::FRAC_1_3, Self::ONE);
        }

        let num = is_tiny.select(x2, self.atanh_p::<P>());
        let den = is_tiny.select(
            Self::splat_value(<V::Element as FloatElement>::ConstInt::<5>::VALUE),
            self,
        );

        let mut y = num / den;

        y = is_tiny.select(x2.mul_add(y + Self::FRAC_1_3, Self::ONE), y);

        if const { P::POLICY.check_overflow } {
            // atanh(+-1)/+-1, where the double-double division turns the infinity into NaN
            y = num.value.is_infinite().select(Self::INFINITY, y);
        }

        y
    }

    /// `sinh(x)/x`, the hyperbolic twin of `sinc` above and structurally identical to it:
    /// the series `1 + x^2/6 + x^4/120` adds where `sinc` subtracts, and the limit at
    /// infinity is `+inf` rather than zero.
    #[inline(always)]
    fn sinhc<P: Policy>(self) -> Self {
        let is_tiny = self.value().abs().cmp_lt(<Self as FloatConsts>::FOURTH_ROOT_EPSILON.value);

        let x2 = self.square();

        if const { !P::POLICY.avoid_branching } && is_tiny.all() {
            let res = x2 / V::splat(<V::Element as FloatElement>::ConstInt::<120>::VALUE);
            return x2.mul_add(res + Self::FRAC_1_6, Self::ONE);
        }

        let num = is_tiny.select(x2, self.sinh_p::<P>());
        let den = is_tiny.select(
            Self::splat_value(<V::Element as FloatElement>::ConstInt::<120>::VALUE),
            self,
        );

        let mut y = num / den;

        y = is_tiny.select(x2.mul_add(y + Self::FRAC_1_6, Self::ONE), y);

        if const { P::POLICY.check_overflow } {
            // The double-double division is NaN once sinh(x) is infinite; the limit is +inf
            // from both sides.
            y = num.value.is_infinite().select(Self::INFINITY, y);
        }

        y
    }

    #[inline(always)]
    fn sinh_cosh<P: Policy>(self) -> (Self, Self) {
        // sinh = (e^x - e^-x) / 2, sinh is an odd function, so sinh(x) == -sinh(-x)
        // cosh = (e^x + e^-x) / 2, cosh is an even function, so cosh(x) == cosh(|x|)
        //
        // Everything comes from one m = expm1(b):
        //   |x| <= 1: b = |x|,        sinh = (m + m/(m + 1))/2, which does not cancel
        //   |x| >  1: b = |x| - ln 2, m + 1 = e^|x|/2, so the exponential overflows only
        //             where sinh and cosh do
        let abs_x = self.abs();
        let is_large = abs_x.value.cmp_gt(V::ONE);

        let m = is_large.select(abs_x - Self::LN_2, abs_x).exp_m1_p::<P>();
        let e = m + V::ONE;
        let inv = Self::ONE / e;

        let quarter_inv = inv * V::splat(<V::Element as FloatElement>::ConstRatio::<1, 4>::VALUE);

        let mut s = is_large.select(e - quarter_inv, (m + m * inv) * <V as FloatVector>::HALF);
        let mut c = is_large.select(e + quarter_inv, (e + inv) * <V as FloatVector>::HALF);

        if const { P::POLICY.check_overflow } {
            // double-double arithmetic on an infinity is NaN
            let overflows = m.value.is_infinite() | abs_x.value.is_infinite();

            s = overflows.select(Self::INFINITY, s);
            c = overflows.select(Self::INFINITY, c);
        }

        (s.mul_sign(self), c)
    }

    #[inline(always)]
    fn tanh<P: Policy>(self) -> Self {
        // (e^2x - 1) / (e^2x + 1)
        // Doubling each word is exact, and keeps an infinity from becoming NaN.
        let two_x = Self {
            value: self.value + self.value,
            error: self.error + self.error,
        };

        let e2x_m1 = two_x.exp_m1_p::<P>();
        let y = e2x_m1 / (e2x_m1 + Self::TWO);

        if const { P::POLICY.check_overflow } {
            e2x_m1.value.is_infinite().select(Self::ONE, y)
        } else {
            y
        }
    }

    #[inline(always)]
    fn asin<P: Policy>(self) -> Self {
        // asin(x) = 2 atan(x / (1 + sqrt(1 - x^2))), the half-angle form, whose argument
        // stays within [-1, 1] and so has no pole at x = +-1.

        let omx2 = if const { P::POLICY.precision.lt(PrecisionPolicy::Average) } {
            -self.square() + V::ONE // less accurate but faster
        } else {
            // (1-x)*(1+x) is generally more accurate than 1-x^2 near 1
            (Self::ONE - self) * (self + V::ONE)
        };

        let half = (self / (omx2.sqrt() + V::ONE)).atan_p::<P>();

        half + half
    }

    #[inline(always)]
    fn acos<P: Policy>(self) -> Self {
        // acos(x) = pi/2 - asin(x)
        Self::FRAC_PI_2 - self.asin_p::<P>()
    }

    #[inline(always)]
    fn atan<P: Policy>(self) -> Self {
        let x = self;
        let abs_x = x.abs();

        // Constants
        // tan(pi/8) = sqrt(2) - 1
        let tan_pi_8 = Self::SQRT_2 - Self::ONE;

        // 1. Argument Reduction
        // Goal: reduce x to [0, tan(pi/8)] approx [0, 0.414]

        // Check if x > 1
        let gt_1 = abs_x.value().cmp_gt(V::ONE);

        // if x > 1: x = 1/x
        // We will compute pi/2 - atan(1/x) later
        let mut curr = gt_1.select(abs_x.approx_reciprocal_p::<P>(), abs_x);

        if const { P::POLICY.check_overflow } {
            // 1/inf is NaN in double-double division
            curr = curr.nz(abs_x.value.is_infinite());
        }

        // Check if x > tan(pi/8)
        let gt_tan_pi8 = curr.value().cmp_gt(tan_pi_8.value());

        // if x > tan(pi/8): x = (x-1)/(x+1)
        // We will add pi/4 later
        let shifted = (curr - Self::ONE) / (curr + Self::ONE);

        curr = gt_tan_pi8.select(shifted, curr);

        // 2. Series Evaluation
        // z - z^3/3 + z^5/5 ...

        let z = curr;
        let z2 = -z.square(); // negative for alternating series subtraction

        let mut sum = z;
        let mut term = z;

        let shift = if P::POLICY.unroll_loops { 2 } else { 0 };

        let mut i = 1;
        let max_i = (P::POLICY.max_iterations >> shift) + 1;

        // NaN lanes never compare equal, so they count as converged.
        let is_nan = z.is_nan();

        // atan is very slow to converge
        while i < max_i {
            let next_i = i + (1 << shift);
            let prev = sum;

            for k in i..next_i {
                let div = (2 * k) + 1; // 3, 5, 7...

                term *= z2;

                // NOTE: Doesn't need explicit normalization later, due to sum being used
                sum.accumulate_unnormalized(term / V::splat(FloatElement::from_int(div as i64)));
            }

            if (is_nan | prev.cmp_eq(sum)).all() {
                // println!("atan converged at i={}", next_i - 1);
                break;
            }

            i = next_i;
        }

        // If we did the tan(pi/8) shift, add pi/4
        // sum = sum + pi/4
        sum = gt_tan_pi8.select(sum + Self::FRAC_PI_4, sum);

        // If we did the >1 inversion, subtract from pi/2
        // sum = pi/2 - sum
        sum = gt_1.select(Self::FRAC_PI_2 - sum, sum);

        // Restore Sign
        let xv = x.value();
        sum.value = sum.value.mul_sign(xv);
        sum.error = sum.error.mul_sign(xv);

        sum
    }

    #[inline(always)]
    fn asinh<P: Policy>(self) -> Self {
        // asinh(x) = ln(x + sqrt(x^2 + 1)), rearranged so the argument never approaches 1.
        //
        // Written directly, small x sends `x + sqrt(x^2 + 1)` to 1 + x + O(x^2). A
        // double-double holds that to 106 bits *relative to 1*, so the part that carries
        // the answer keeps only 106 - log2(1/x) of them. At x = 1e-14 the result was good
        // to ~65 bits, not 106.
        //
        // With s = sqrt(1 + x^2), the offset from 1 is available in closed form:
        //   x + s - 1 = x + (s^2 - 1)/(s + 1) = x + x^2/(1 + s)
        // so feeding that to ln_1p keeps the small quantity small the whole way.

        let x_abs = self.abs();
        let x2 = x_abs.square();
        let s = (x2 + V::ONE).sqrt();
        let mut offset = x2 / (Self::ONE + s) + x_abs;

        // Past 1/eps of the inner type, asinh(x) = ln(2x) to the full double-double
        // precision, and x^2 may overflow. ln(x) + ln(2) keeps 2x from overflowing too.
        let is_large = (x_abs.value * <V as FloatVector>::EPSILON).cmp_gt(V::ONE);
        offset = is_large.select(x_abs - V::ONE, offset);

        let mut y = offset.ln_1p_p::<P>();
        y = is_large.select(y + Self::LN_2, y);

        if const { P::POLICY.check_overflow } {
            y = x_abs.value.is_infinite().select(Self::INFINITY, y);
        }

        // negate result if input was negative
        y.neg_c(self.value().is_negative())
    }

    #[inline(always)]
    fn acosh<P: Policy>(self) -> Self {
        // ln(x + sqrt(x^2 - 1))
        // defined for x >= 1
        //
        // With t = x - 1 (exact to the low word) this is ln_1p(t + sqrt(t (t + 2))), which
        // does not cancel near x = 1.
        let t = self - V::ONE;
        let mut offset = t + (t * (t + V::TWO)).sqrt();

        // ln(2x) = ln(x) + ln(2) for large x, see `asinh`
        let is_large = (self.value * <V as FloatVector>::EPSILON).cmp_gt(V::ONE);
        offset = is_large.select(t, offset);

        let mut y = offset.ln_1p_p::<P>();
        y = is_large.select(y + Self::LN_2, y);

        if const { P::POLICY.check_overflow } {
            y = self.value.cmp_eq(<V as FloatVector>::INFINITY).select(Self::INFINITY, y);
        }

        y
    }

    #[inline(always)]
    fn atanh<P: Policy>(self) -> Self {
        // atanh(x) = 0.5 * ln((1+x)/(1-x)), through ln_1p for the same reason as `asinh`:
        // the ratio tends to 1 as x -> 0, and a double-double near 1 holds its offset from 1
        // to only 106 - log2(1/x) bits.
        //
        //   (1 + x)/(1 - x) = 1 + 2x/(1 - x)
        //
        // so the offset from 1 is computed directly to full relative precision instead of
        // being recovered from a sum near 1, and ln_1p costs the same as ln.
        //
        // On |x|, so both ends of the domain meet the pole at +1.
        let x_abs = self.abs();
        let omx = Self::ONE - x_abs;

        let mut y = ((x_abs + x_abs) / omx).ln_1p_p::<P>() * <V as FloatVector>::HALF;

        if const { P::POLICY.check_overflow } {
            // 2/0 is NaN in double-double division
            y = omx.value.is_zero().select(Self::INFINITY, y);
        }

        y.neg_c(self.value().is_negative())
    }

    #[inline(always)]
    fn exp<P: Policy>(self) -> Self {
        Self::exp_internal::<P, EXP_MODE_EXP>(self)
    }

    #[inline(always)]
    fn exph<P: Policy>(self) -> Self {
        Self::exp_internal::<P, EXP_MODE_EXPH>(self)
    }

    #[inline(always)]
    fn exp2<P: Policy>(self) -> Self {
        Self::exp_internal::<P, EXP_MODE_POW2>(self)
    }

    #[inline(always)]
    fn exp10<P: Policy>(self) -> Self {
        Self::exp_internal::<P, EXP_MODE_POW10>(self)
    }

    #[inline(always)]
    fn exp_m1<P: Policy>(self) -> Self {
        Self::exp_internal::<P, EXP_MODE_EXPM1>(self)
    }

    #[inline(always)]
    fn exp2_m1<P: Policy>(self) -> Self {
        Self::exp_internal::<P, EXP_MODE_POW2M1>(self)
    }

    #[inline(always)]
    fn exp10_m1<P: Policy>(self) -> Self {
        Self::exp_internal::<P, EXP_MODE_POW10M1>(self)
    }

    #[inline(always)]
    fn powf<P: Policy>(self, e: Self) -> Self {
        // pow(x, y) = exp(y * ln|x|), with the sign and domain of a negative base put back
        let is_neg = self.value.cmp_lt(V::ZERO);

        let ln_x = self.abs().ln_p::<P>();
        let mut p = e * ln_x;

        if const { P::POLICY.check_overflow } {
            // x = 0, x = inf and huge products leave NaN in the error word, where the high
            // word alone is the right infinity.
            let hi = e.value * ln_x.value;
            p = hi.is_infinite().select(Self::new(hi), p);
        }

        let mut r = p.exp_p::<P>();

        if const { !P::POLICY.avoid_branching } && !is_neg.any() {
            // nothing to fix up
        } else {
            // Halving is exact, so an integer with a fractional half is odd.
            let half_e = e * <V as FloatVector>::HALF;
            let is_int = e.cmp_eq(FloatVector::trunc(e));
            let is_odd = is_int & half_e.cmp_ne(FloatVector::trunc(half_e));

            r = r.neg_c(is_neg & is_odd);
            r = (is_neg & !is_int).select(Self::NAN, r);
        }

        if const { P::POLICY.check_overflow } {
            // x^0 = 1 for every x, and 1^e = 1 for every e
            r = (e.value.is_zero() | self.cmp_eq(Self::ONE)).select(Self::ONE, r);
        }

        r
    }

    #[inline(always)]
    fn cbrt<P: Policy>(self) -> Self {
        let s = self.value().cbrt_p::<P>();

        if const { P::POLICY.precision.le(PrecisionPolicy::Worst) } {
            return Self::new(s);
        }

        // Compute s^3 using scalar 'two_prod'
        // This avoids full Compensated * Compensated overhead.
        // s^2 = p2 + e2
        let (p2, e2) = <V as ScalarValue>::square(s);
        // s^3 = p3 + e3_base (approx)
        let (p3, e3_base) = V::two_prod(p2, s);

        // Complete the error term for s^3: e3 = s*e2 + e3_base
        let e3 = s.mul_adde(e2, e3_base);

        // Compute High-Precision Residual: r = x - s^3
        //
        // `value - p3` annihilates (`p3` is `s^3`), so the residual IS the result. Strict,
        // same reason as `sqrt`.
        let (diff_hi, _) = V::two_diff(self.value, p3);
        let (diff_lo, _) = V::two_diff(self.error, e3);

        // Collapse to scalar (valid because diff is tiny, approx 10^-16)
        let (r, _) = V::two_sum(diff_hi, diff_lo);

        // Halley Correction Term: s * (r / (2*s^3 + x))

        // Denom: 2*s^3 + x
        // We use p3 for s^3 (high part is sufficient for the denominator slope),
        // and avoid a register by just adding p3 to itself.
        let den = p3 + p3 + self.value;

        // Correction = s * (r / den)
        let correction = s * (r / den);

        // At 0 and infinity (the only values equal to their own double) the correction is
        // NaN and the seed is already exact.
        (s + s).cmp_eq(s).select(Self::new(s), Self::renormalized(s, correction))
    }

    #[inline(always)]
    fn ln<P: Policy>(self) -> Self {
        // Initial Guess using base instruction
        let y_approx = Self::new(self.value().ln_p::<P>());

        if const { P::POLICY.precision.le(PrecisionPolicy::Worst) } {
            return y_approx;
        }

        // Compute exp(y) with our high-precision implementation
        let e_y = y_approx.exp_p::<P>();

        // Halley's Iteration (One pass is sufficient for Double-Double)
        // Correction = 2 * (self - e_y) / (self + e_y)

        let diff = self - e_y;
        let sum = self + e_y;

        let correction = diff / sum;

        let result = y_approx + (correction + correction);

        // Handle Special Cases (Zero, Infinity) if strictly required
        if const { P::POLICY.check_overflow } {
            // ln(0) -> -inf, and ln(inf) -> inf, which the Halley step would turn into NaN
            let result = y_approx.value.is_infinite().select(y_approx, result);
            self.is_zero().select(Self::NEG_INFINITY, result)
        } else {
            result
        }
    }

    #[inline(always)]
    fn ln_1p<P: Policy>(self) -> Self {
        let y_approx = Self::new(self.value().ln_1p_p::<P>());

        if const { P::POLICY.precision.le(PrecisionPolicy::Worst) } {
            return y_approx;
        }

        // We are solving: expm1(y) - x = 0
        //
        // Newton: y - f/f'
        // f(y) = e^y - 1 - x
        // f'(y) = e^y = (e^y - 1) + 1
        //
        // Halley: y - 2 * f * f' / (2(f')^2 - f * f'')
        // Since f'(y) = f''(y) = e^y, this simplifies nicely:
        //
        // Correction = 2 * (expm1(y) - x) / (expm1(y) + x + 2)

        let z = y_approx.exp_m1_p::<P>();

        let n = z - self;
        let d = z + self + Self::TWO;

        let correction = n / d;

        // Note: We subtract the correction because of the sign of the numerator (z - x).
        // Standard form is y - (f/...), here num is f, so we subtract.
        let result = y_approx - (correction + correction);

        if const { P::POLICY.check_overflow } {
            // ln_1p(-1) = -inf and ln_1p(inf) = inf are already exact
            y_approx.value.is_infinite().select(y_approx, result)
        } else {
            result
        }
    }

    #[inline(always)]
    fn log2<P: Policy>(self) -> Self {
        self.ln_p::<P>() * Self::LOG2_E
    }

    #[inline(always)]
    fn log10<P: Policy>(self) -> Self {
        self.ln_p::<P>() * Self::LOG10_E
    }

    #[inline(always)]
    fn log_n_n<P: Policy, const N: usize>(self) -> Self {
        thermite::const_match! { N;
            0 => Self::ZERO,     // log(x)/log(0) = log(x)/-infinity = 0
            1 => Self::INFINITY, // log(x)/log(1) = log(x)/0 = complex infinity, only return real part
            2 => self.log2_p::<P>(),
            10 => self.log10_p::<P>(),
            _ if N <= 32 => {
                // Use precomputed 1/ln(n) table for small integer bases
                self.ln_p::<P>() * <V as crate::consts::CompensatedLogTable<V>>::LOG_TABLE[N - 3]
            },
            _ => self.ln_p::<P>() / Self::splat_value(FloatElement::from_int(N as i64)).ln_p::<P>(),
        }
    }

    #[inline(always)]
    fn log_n<P: Policy>(self, n: u32) -> Self {
        match n {
            0 => Self::ZERO,
            1 => Self::INFINITY,
            2 => self.log2_p::<P>(),
            10 => self.log10_p::<P>(),
            n if n <= 32 => self.ln_p::<P>() * <V as crate::consts::CompensatedLogTable<V>>::LOG_TABLE[n as usize - 3],
            _ => self.ln_p::<P>() / Self::splat_value(FloatElement::from_int(n as i64)).ln_p::<P>(),
        }
    }

    /// The `_ext` form exists so a caller who already has `ln(x)` can hand it to the
    /// low-precision approximation instead of paying for it twice. The compensated
    /// path never takes that approximation (it evaluates `ln(1 - e^-x)` exactly), so
    /// there is nothing to reuse and the hint is dropped, the same way the f64 kernel
    /// (`math/specialized/pd.rs`) and `Complex` do.
    #[inline(always)]
    fn ln1m_expnx_ext<P: Policy>(self, _lnx: Self) -> Self {
        self.ln1m_expnx_p::<P>()
    }

    /// Maechler's split at ln 2, as in the real kernels: the subtraction sits inside
    /// `exp_m1` below it and inside `ln_1p` above, and neither cancels where it is used.
    #[inline(always)]
    fn ln1m_expnx<P: Policy>(self) -> Self {
        let is_lo = self.value().cmp_le(<V as FloatConsts>::LN_2);

        let mut y = Self::ZERO;

        if const { P::POLICY.avoid_branching } || is_lo.any() {
            y = (-(-self).exp_m1_p::<P>()).ln_p::<P>();
        }

        if const { P::POLICY.avoid_branching } || !is_lo.all() {
            y = is_lo.select(y, (-(-self).exp_p::<P>()).ln_1p_p::<P>());
        }

        y
    }

    /// `ln(1 + x) - x`. Near zero this is `r (2 y S(y) - x)` with `r = x/(2 + x)`, `y = r^2`
    /// and `S(y) = sum y^k/(2k + 3)`, which never subtracts two nearly equal quantities. See
    /// the real kernel's docs for the derivation.
    #[inline(always)]
    fn log1pmx<P: Policy>(self) -> Self {
        let x = self;
        let x_value = x.value();

        let near = x_value.cmp_le(V::ONE) & x_value.cmp_ge(-<V as FloatVector>::HALF);

        if const { P::POLICY.precision.le(PrecisionPolicy::Medium) } {
            return x.ln_1p_p::<P>() - x;
        }

        let direct = if const { !P::POLICY.avoid_branching } && near.all() {
            Self::ZERO
        } else {
            x.ln_1p_p::<P>() - x
        };

        if const { !P::POLICY.avoid_branching } && near.none() {
            return direct;
        }

        // zero the other lanes, so they converge at once
        let x = x.zz(near);

        let r = x / (x + V::TWO);
        let y = r.square();

        let mut term = Self::ONE;
        let mut sum = Self::FRAC_1_3;

        // |y| <= 1/9, so about 34 terms reach full double-double precision
        let mut k = 1;
        while k < P::POLICY.max_iterations {
            let prev = sum;

            term *= y;
            sum.accumulate_unnormalized(term / V::splat(FloatElement::from_int((2 * k + 3) as i64)));

            if prev.cmp_eq(sum).all() {
                break;
            }

            k += 1;
        }

        let two_ys = y * (sum + sum);

        near.select(r * (two_ys - x), direct)
    }
}

#[thermite::no_panic_all]
#[rustfmt::skip]
impl<V: CompensatedFloatVector> SpecializedSpatialMath<Compensated<V::Element>> for Compensated<V> where V: RealMathWithPolicy {
    #[inline(always)] fn l2_norm_squared<P: Policy>(self) -> Self { self.square() }
    #[inline(always)] fn l2_norm<P: Policy>(self) -> Self { self.abs() }
    #[inline(always)] fn l1_norm<P: Policy>(self) -> Self { self.abs() }
}

#[thermite::no_panic_all]
impl<V: CompensatedFloatVector> SpecializedRealMath<Compensated<V::Element>> for Compensated<V>
where
    V: RealMathWithPolicy,
{
    #[inline(always)]
    fn atan2<P: Policy>(self, x: Self) -> Self {
        // y = self
        let y = self;

        let y_is_neg = y.value().cmp_lt(V::ZERO);
        let x_is_neg = x.value().cmp_lt(V::ZERO);

        // Divide by the larger magnitude, so the ratio is in [0, 1] and cannot overflow.
        let (ay, ax) = (y.abs(), x.abs());
        let swap = ay.cmp_gt(ax);

        let num = swap.select(ax, ay);
        let den = swap.select(ay, ax);

        // atan2(0, 0) = 0, as in the real kernels
        let den = den.value.is_zero().select(Self::ONE, den);

        let mut z = num / den;

        if const { P::POLICY.check_overflow } {
            // Double-double division by an infinity is NaN. The ratio is 0, or 1 when both
            // are infinite, and a NaN numerator still wins.
            let inf_ratio = num
                .value
                .is_infinite()
                .select(V::ONE, num.value.nz(num.value.is_finite()));

            z = den.value.is_infinite().select(Self::new(inf_ratio), z);
        }

        let mut res = z.atan_p::<P>();

        // Undo the swap, then reflect into the left half plane and take the sign of y.
        res = swap.select(Self::FRAC_PI_2 - res, res);
        res = x_is_neg.select(Self::PI - res, res);

        res.neg_c(y_is_neg)
    }
}

#[thermite::no_panic_all]
impl<V: CompensatedFloatVector> Compensated<V> {
    /// The limit of the `MODE` exponential at `-inf`, in the `underflows` lanes of `y`.
    #[inline(always)]
    fn exp_underflow<const MODE: u8>(y: Self, underflows: V::Mask) -> Self {
        if const { EXP_MODE_EXPM1 == MODE || EXP_MODE_POW2M1 == MODE || EXP_MODE_POW10M1 == MODE } {
            underflows.select(Self::NEG_ONE, y)
        } else {
            y.nz(underflows)
        }
    }

    #[inline(always)]
    fn exp_core<P: Policy, const MODE: u8>(x: Self) -> Self {
        let mut sum = Self::ZERO;
        let mut term = Self::ONE;

        let mut i = 1;
        let shift = if P::POLICY.unroll_loops { 2 } else { 0 };
        let max_i = (P::POLICY.max_iterations >> shift) + i;

        // NaN lanes never compare equal, so they count as converged.
        let is_nan = x.is_nan();

        // Taylor series expansion for expm1:
        while i < max_i {
            let next_i = i + (1 << shift);

            let prev_sum = sum;

            for k in i..next_i {
                let n = V::splat(FloatElement::from_int(k as i64));

                if const { P::POLICY.precision.gt(MAX_PRECISION_HI_ONLY) } {
                    term *= x / n;
                } else {
                    // using only r_hi for term calculation
                    term *= Self::from_fraction(x.value, n);
                }

                // accumulate_unnormalized is safe here because 'term' decreases in magnitude rapidly
                sum.accumulate_unnormalized(term);
            }

            if (is_nan | prev_sum.cmp_eq(sum)).all() {
                // println!("exp converged at i={}", next_i - 1);
                break;
            }

            i = next_i;
        }

        // Note that the with_bits version will
        // need to do this with expm1, just not here.
        if const { EXP_MODE_EXPM1 != MODE && EXP_MODE_POW2M1 != MODE && EXP_MODE_POW10M1 != MODE } {
            sum += V::ONE;
        }

        if const { P::POLICY.precision.le(MAX_PRECISION_HI_ONLY) } {
            // Linear correction for low part
            // sum += exp(r_hi) * r_lo
            if const { EXP_MODE_EXPM1 == MODE || EXP_MODE_POW2M1 == MODE || EXP_MODE_POW10M1 == MODE } {
                sum = (sum + V::ONE).mul_adde(x.error, sum);
            } else {
                sum = sum.mul_adde(x.error, sum);
            }
        }

        sum
    }

    #[inline(always)]
    fn exp_internal<P: Policy, const MODE: u8>(x: Self) -> Self {
        struct ExpKernelWithBits<V: CompensatedFloatVector, P: Policy, const MODE: u8>(
            core::marker::PhantomData<(V, P)>,
        );

        // V _might_ have the ability to do bit-manipulation, but we don't know that. This is
        // a way to access a type `W` that has the same bits as `V`, but implements
        // the necessary traits for bit-level operations. If that's the case, we can use better
        // range-reduction techniques and opt for ldexp instead of repeated squaring.
        #[thermite::no_panic_all]
        impl<V: CompensatedFloatVector, P: Policy, const MODE: u8> AsFloatVectorWithBitsKernel<V, 2>
            for ExpKernelWithBits<V, P, MODE>
        {
            type Output = Compensated<V>;

            #[inline(always)]
            fn with_bits<
                W: FloatVectorWithBits<
                        Element = V::Element,
                        Lanes = V::Lanes,
                        Mask = V::Mask,
                        Signed = V::Signed,
                        Unsigned = V::Unsigned,
                        ExtendedPrecision = <V as FloatVector>::ExtendedPrecision,
                    > + CastVector<V>,
            >(
                self,
                c: [W; 2],
            ) -> Self::Output {
                let mut x = Compensated::<V> {
                    value: c[0].cast_into(),
                    error: c[1].cast_into(),
                };

                let mut overflows: V::Mask = GenericMask::FALSY;
                let mut underflows: V::Mask = GenericMask::FALSY;

                if const { P::POLICY.check_overflow } {
                    let max_exp = <W::Element as FloatElementWithBits>::from_signed(
                        <W::Element as FloatElementWithBits>::EXP_BIAS,
                    ) + Element::ONE;

                    let overflow_boundary = if const { EXP_MODE_POW2 == MODE || EXP_MODE_POW2M1 == MODE } {
                        max_exp
                    } else if const { EXP_MODE_POW10 == MODE || EXP_MODE_POW10M1 == MODE } {
                        max_exp * FloatConsts::LOG10_2
                    } else if const { EXP_MODE_EXP == MODE || EXP_MODE_EXPM1 == MODE || EXP_MODE_EXPH == MODE } {
                        max_exp * FloatConsts::LN_2
                    } else {
                        Element::ZERO // unreachable
                    };

                    overflows = x.value.cmp_gt(V::splat(overflow_boundary));
                    underflows = x.value.cmp_lt(V::splat(-overflow_boundary)); // underflow to 0

                    // zero the lanes to avoid the loop producing NaNs/Infs/subnormals
                    x = x.nz(overflows | underflows);
                }

                let k;
                let mut r;

                // range reduction
                if const { EXP_MODE_POW2 == MODE || EXP_MODE_POW2M1 == MODE } {
                    // Base 2: 2^x, k = round(x), r = (x - k) * ln(2)
                    k = x.value().round();
                    r = (x - k) * Compensated::LN_2;
                } else {
                    if const { EXP_MODE_POW10 == MODE || EXP_MODE_POW10M1 == MODE } {
                        // Base 10: 10^x = e^(x * ln10), k = round(x * log2(10)), r = x * ln(10) - k * ln(2)
                        k = (x.value() * <V as FloatConsts>::LOG2_10).round();

                        r = x * Compensated::LN_10;
                    } else {
                        // Base e: exp(x), expm1(x), exph(x), k = round(x * log2(e)), r = x - k * ln(2)
                        k = (x.value() * <V as FloatConsts>::LOG2_E).round();

                        r = x;
                    }

                    // Standard 3-part Payne-Hanek style reduction
                    r -= k * V::LN_2_EXTENDED[0];
                    r -= k * V::LN_2_EXTENDED[1];
                    r -= k * V::LN_2_EXTENDED[2];
                }

                // we only need k as an integer for ldexp
                let mut k = k.cast::<W>().cast::<W::SignedBits>();

                // exp_core returns either exp or expm1 of the reduced argument
                let mut y = Compensated::<V>::exp_core::<P, MODE>(r);

                let y0 = y; // save for exm1 adjustment

                if const { EXP_MODE_EXPH == MODE } {
                    // to divide res by 2, we can just subtract 1 from the exponent
                    k -= NumericVector::ONE;
                } else if const { EXP_MODE_EXPM1 == MODE || EXP_MODE_POW2M1 == MODE || EXP_MODE_POW10M1 == MODE } {
                    // expm1/exp2m1/exp10m1 needs an adjustment of +1 before scaling
                    y += V::ONE;
                }

                // 2^k * exp(r), go through W WithBits type for ldexp
                // don't bother with overflow checks in ldexp, we've already done that
                //
                // Both words get `Preserve`. The underflow pre-check lets the value reach
                // into the subnormal range, and the low word, ~53 binades below, leaves the
                // normal range first. An unclamped `ldexp` writes a negative biased exponent
                // straight into the exponent field: exp(-700) would come back with a value
                // of 9.86e-305 and a low word of -2.74e+295. That corrupts everything
                // refining through `exp` (`ln(1e-300)` off by exactly 2.0, `ln(1e300)` NaN,
                // because Halley's `(x - e_y)/(x + e_y)` collapses to -1 on a garbage `e_y`).
                //
                // `PreserveDenormals` takes `ldexp`'s two-multiply path, which lets IEEE
                // gradual underflow produce the subnormal instead of wrapping. The low
                // word then still carries a usable correction, not just a harmless value.
                y.value = W::cast_from(y.value)
                    .ldexp_p::<PreserveDenormals<CheckOverflow<P, false>>>(k)
                    .cast_into();
                y.error = W::cast_from(y.error)
                    .ldexp_p::<PreserveDenormals<CheckOverflow<P, false>>>(k)
                    .cast_into();

                // Backstop: a correction can never be as large as the value it corrects.
                // Cannot fire on a well-formed result, and costs one compare.
                y.error = y.error.nz(y.error.abs().cmp_ge(y.value.abs()));

                if const { EXP_MODE_EXPM1 == MODE || EXP_MODE_POW2M1 == MODE || EXP_MODE_POW10M1 == MODE } {
                    // small input values get the raw unscaled result
                    y = k.is_zero().select(y0, y - V::ONE);
                }

                if const { P::POLICY.check_overflow } {
                    // the limit (0, or -1 for the M1 modes) on underflow, infinity on overflow
                    y = overflows.select(Compensated::INFINITY, Compensated::exp_underflow::<MODE>(y, underflows));
                }

                y
            }
        }

        // This will always be zero-cost, but will only succeed if V
        // supports the necessary bit-level operations, returning None otherwise.
        if let Some(res) = V::with_bits(
            [x.value, x.error],
            ExpKernelWithBits::<V, P, MODE>(core::marker::PhantomData),
        ) {
            return res; // skip the fallback implementation
        }

        // approximate scaling factor based on element size
        // f32 = 8, f64 = 12
        let n = size_of::<V::Element>() + 4;

        // crude range-reduction, assumes x is not larger than 2^N,
        // which is reasonable for exp inputs.
        let scale = V::splat(FloatElement::from_int(1 << n));
        let mut r = x / scale;

        let overflows = r.value.cmp_gt(V::ONE);
        let underflows = r.value.cmp_lt(V::NEG_ONE);

        r = r.nz(overflows | underflows); // zero lane on overflow/underflow

        if const { EXP_MODE_POW2 == MODE || EXP_MODE_POW2M1 == MODE } {
            r *= Self::LN_2;
        } else if const { EXP_MODE_POW10 == MODE || EXP_MODE_POW10M1 == MODE } {
            r *= Self::LN_10;
        }

        let mut y = Self::exp_core::<P, MODE>(r);

        for _ in 0..n {
            let y_sq = y.square();

            y = if const { EXP_MODE_EXPM1 == MODE || EXP_MODE_POW2M1 == MODE || EXP_MODE_POW10M1 == MODE } {
                // correction for expm1 squaring
                y_sq + Compensated {
                    value: y.value + y.value, // 2x should be lossless
                    error: y.error + y.error, // using addition for performance
                }
            } else {
                y_sq
            };
        }

        if const { EXP_MODE_EXPH == MODE } {
            y *= Self::HALF;
        }

        // the limit (0, or -1 for the M1 modes) on underflow, infinity on overflow
        y = overflows.select(Self::INFINITY, Self::exp_underflow::<MODE>(y, underflows));

        y
    }
}
// impl<V: FloatVectorWithBits> Compensated<V> {
//     #[inline(always)]
//     pub(crate) fn ldexp_p<P: Policy>(self, exp: V::SignedBits) -> Self {
//         let value = self.value.ldexp_p::<P>(exp);
//         let error = self.error.ldexp_p::<P>(exp);
