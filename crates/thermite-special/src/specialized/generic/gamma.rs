use thermite::{
    element::FloatElementWithBits,
    mask::GenericMask,
    math::{
        CoreMathWithPolicy as _, TranscendentalMathWithPolicy as _,
        policy::{DenormalBehavior, Policy, PrecisionPolicy, policies::ExtraPrecision},
    },
    prelude::*,
};

use crate::specialized::SpecializedSpecialMath;
use crate::tables::gamma::Lanczos;

/// Shared `tgamma` implementation for all real element types.
///
/// Covers only the `precision >= Average` path. The low-precision shortcut through
/// `lgamma_r` stays at the call site, because on f32 `lgamma_r` has its own
/// low-precision Pade branch that this module deliberately does not know about.
///
/// * `int_cap`: the largest integer whose factorial is finite in `E` (36 for f32,
///   172 for f64). Bounds the integer fast-path loop.
/// * `ln_max`: `ln(E::MAX)`, the overflow threshold for the `pow` in the main term.
#[inline(always)]
pub fn tgamma_impl<P, E, V, const N: usize>(z_in: V, l: &Lanczos<E, N>, int_cap: E, ln_max: E) -> V
where
    P: Policy,
    E: FloatElementWithBits,
    V: FloatVectorWithBits<Element = E> + SpecializedSpecialMath<E>,
{
    let mut z = z_in.flush_denormals_p::<P>();

    let orig_z = z;

    let is_negative = z.is_negative();
    let mut reflected = GenericMask::FALSY;

    let mut res = V::ONE;

    // Reflect ALL negative values via Γ(z) = -π / (z*sin(πz)*Γ(|z|))
    // This avoids the repeated-division recurrence which accumulates rounding error.
    if const { P::POLICY.avoid_branching } || is_negative.any() {
        reflected = is_negative;
        let refl_res = z * z.sin_pi_p::<P>(); // z * sin(πz)
        res = reflected.select(refl_res, res);
        z = z.abs();
    }

    // Negative integer poles and ±0
    let is_neg_int = is_negative & orig_z.cmp_eq(orig_z.floor()) & orig_z.cmp_ne(V::ZERO);
    let is_zero = orig_z.cmp_eq(V::ZERO);

    // Shift z ∈ (SQRT_EPSILON, 1) up by 1 via Γ(z) = Γ(z+1)/z.
    // The Lanczos polynomial is fit for z >= 1; evaluating below that is the
    // primary source of error in the (0, 1) range.
    if const { P::POLICY.precision.ge(PrecisionPolicy::Best) } {
        let needs_shift = z.cmp_lt(V::ONE) & z.cmp_ge(V::SQRT_EPSILON);
        res = needs_shift.select(res / z, res);
        z = needs_shift.select(z + V::ONE, z);
    }

    // Integers (positive, after reflection)

    let mut is_int = GenericMask::FALSY;
    let mut int_res = V::ONE;

    if const { P::POLICY.precision.ge(PrecisionPolicy::Best) } {
        let zf = z.floor();
        // Capped at int_cap: Γ overflows beyond that, and the cap bounds the loop.
        is_int = zf.cmp_eq(z) & zf.cmp_lt(V::splat(int_cap)) & !is_neg_int & !is_zero;

        if thermite::unlikely(is_int.any()) {
            let mut j = V::ONE;
            // Mask with is_int so non-integer lanes with large zf can't keep the loop alive.
            let mut k = j.cmp_lt(zf) & is_int;

            while k.any() {
                V::_loop_hint();

                int_res = k.select(int_res * j, int_res);
                j += V::ONE;
                k = j.cmp_lt(zf) & is_int;
            }

            if thermite::unlikely(is_int.all()) {
                return int_res;
            }
        }
    }

    // Full

    let gh = V::splat(l.g) - V::HALF;

    // Uses the leading-term-first (reversed) Lanczos arrays (see `Lanczos`).
    let lanczos_sum = z.poly_rev_p::<P, _>(&l.p_rev) / z.poly_rev_p::<P, _>(&l.q_rev);

    let zgh = z + gh;
    let lzgh = zgh.ln_p::<P>();

    // (z * lzfg) > ln(E::MAX)
    let very_large = (z * lzgh).cmp_gt(V::splat(ln_max));

    // only compute powf once
    let h = zgh.powf_p::<P>(very_large.select(z.mul_sube(V::HALF, V::splat(E::from_f64(0.25))), z - V::HALF));

    // save a couple cycles by avoiding this division, but worst-case precision is slightly worse
    let denom = if const { P::POLICY.precision.ge(PrecisionPolicy::Best) } {
        lanczos_sum / zgh.exp_p::<P>()
    } else {
        lanczos_sum * (-zgh).exp_p::<P>()
    };

    // The ASSOCIATION matters. `h` is the half-exponent power so that `zgh^(z - 1/2)`
    // never forms as one value, but `h * h` forms it anyway: at z = 142.75 (f64) that is
    // 10^308.8, an overflow to +inf, before `denom` (~1e-64, which would bring it back
    // into range) is applied. So `denom` is folded in BETWEEN the two halves. Same instruction count as `(h * h) * denom`.
    let mut normal_res = very_large.select(crate::strict::times_twice(denom, h), denom * h);

    if const { P::POLICY.check_overflow } {
        // Past `int_cap` the answer exceeds the format, and the arithmetic above cannot
        // say so on its own: `h` overflows to `inf` while `denom` underflows to 0, and
        // `inf * 0` is NaN. Without this guard `tgamma(1e30)` and `tgamma(inf)` return
        // **NaN**, as does everything above ~300 (f64) and ~100 (f32).
        //
        // `int_cap` is 172 / 36, the first integer whose factorial overflows, and the
        // true overflow points are 171.624 and 35.040, so this cannot clip a finite
        // result. The interval between is handled by the arithmetic, which reaches `inf`
        // there without help.
        //
        // This is also correct for the reflected lanes: a reflected result is
        // `-pi / res`, so driving `res` to infinity gives -0.0, which is the right
        // saturation for `Gamma` of a large negative non-integer. A NaN input compares
        // false and passes through untouched.
        normal_res = z.cmp_ge(V::splat(int_cap)).select(V::INFINITY, normal_res);
    }

    // Tiny
    if const { P::POLICY.precision.ge(PrecisionPolicy::Best) } {
        let is_tiny = z.cmp_lt(V::SQRT_EPSILON);
        let tiny_res = z.approx_reciprocal_p::<P>() - V::EULER_GAMMA;
        res *= is_tiny.select(tiny_res, normal_res);
    } else {
        res *= normal_res;
    }

    // Edge cases: Γ(-int) = NaN, Γ(±0) = ±∞
    let zero_res = is_negative.select(V::NEG_INFINITY, V::INFINITY);
    let result = reflected.select(-V::PI / res, is_int.select(int_res, res));
    let mut result = is_neg_int.select(V::NAN, result);

    // z sin(pi z) ~ pi z^2 underflows for tiny negative z, long before the result overflows.
    let tiny_neg = reflected & z.cmp_lt(V::SQRT_EPSILON);
    if thermite::unlikely(tiny_neg.any()) {
        result = tiny_neg.select(V::ONE / orig_z - V::EULER_GAMMA, result);
    }

    if const {
        P::POLICY.precision.ge(PrecisionPolicy::Best)
            && matches!(P::POLICY.denormal_behavior, DenormalBehavior::Preserve)
    } {
        let is_subnormal = z.is_subnormal();

        if thermite::unlikely(is_subnormal.any()) {
            result = is_subnormal.select(V::ONE / orig_z, result);
        }
    }

    is_zero.select(zero_res, result)
}

/// The argument of the scaled Lanczos rational: `z` capped at `1 / EPSILON`, before either
/// polynomial overflows. The sum tends to a constant as `$1 + O(1/z)$`, so past the cap it no
/// longer moves.
#[inline(always)]
fn lanczos_arg<E, V>(z: V) -> V
where
    E: FloatElementWithBits,
    V: FloatVector<Element = E>,
{
    let cap = V::splat(E::ONE / E::EPSILON);
    z.cmp_gt(cap).select(cap, z)
}

/// Shared `lgamma_r` implementation (log-gamma with its separate sign) for all real
/// element types, via the `exp(g)`-scaled Lanczos sum.
///
/// f32 short-circuits to a cheaper Pade approximant below `Average` precision. That
/// branch lives at the call site and never reaches here.
#[inline(always)]
pub fn lgamma_r_impl<P, E, V, const N: usize>(z_in: V, l: &Lanczos<E, N>) -> (V, V)
where
    P: Policy,
    E: FloatElementWithBits,
    V: FloatVectorWithBits<Element = E> + SpecializedSpecialMath<E>,
{
    let mut z = z_in.flush_denormals_p::<P>();
    // Gamma(-0.0) = -inf, so lgamma_r(-0.0) has signum -1.0.
    let mut signum = (z.is_zero() & z.is_negative()).select(V::NEG_ONE, V::ONE);

    // Strictly below zero: `-0` must take the `+0` path (lgamma(-0) = +inf), and
    // the reflection at `-0` would evaluate `inf * 0`.
    let reflect = z.cmp_lt(V::ZERO);

    let mut t = V::ONE;

    if const { P::POLICY.avoid_branching } || reflect.any() {
        let pix = z * z.sin_pi_p::<P>(); // z * sin(pi * z)

        // Gamma(z) = -pi / (z sin(pi z) Gamma(|z|)): the opposite sign.
        signum |= reflect.select((-pix).signed_zero(), signum);

        t = reflect.select(pix.abs(), t);
    }

    // Unconditional: also turns `-0` into `+0`, whose tiny-argument path below
    // would otherwise take `1 / -0 = -inf` into the log.
    z = z.abs();

    let b = z - V::HALF;
    let g = V::splat(l.g);

    let mut lanczos_sum = lanczos_arg::<E, V>(z).poly_rational_n_p::<P, _, _>(&l.p_expg_scaled, &l.q);

    // Full A term
    let mut a = (b + g).ln_p::<P>() - V::ONE;

    // tiny value handling
    if const { P::POLICY.precision.gt(PrecisionPolicy::Average) } {
        let is_not_tiny = z.cmp_ge(V::SQRT_EPSILON);

        // shove the tiny result into the log down below
        lanczos_sum = is_not_tiny.select(lanczos_sum, z.approx_reciprocal_p::<P>() - V::EULER_GAMMA);

        // force multiplier to zero for tiny case, allowing the modified
        // lanczos sum and ln(t) to be combined for cheap
        a = a.zz(is_not_tiny);
    }

    let c = (lanczos_sum * t).ln_p::<P>();

    let res = a.mul_adde(b, c);

    let mut y = reflect.select(V::LN_PI - res, res);

    // z sin(pi z) ~ pi z^2 underflows for tiny negative z, where |Gamma(z)| ~ 1 / |z|.
    let tiny_neg = reflect & z.cmp_lt(V::SQRT_EPSILON);
    if thermite::unlikely(tiny_neg.any()) {
        y = tiny_neg.select(-z.ln_p::<P>(), y);
    }

    if const { P::POLICY.check_overflow } {
        let inf = z.is_infinite();
        y = inf.select(V::INFINITY, y);
        signum = inf.select(V::ONE, signum);
    }

    (y, signum)
}

/// Shared `beta` implementation for all real element types.
///
/// `B(a, b) = Gamma(a)Gamma(b)/Gamma(a+b)`, evaluated from the `exp(g)`-scaled
/// Lanczos sums directly rather than through three `tgamma` calls, so the large
/// common factors cancel symbolically instead of overflowing.
///
/// Only defined for `a, b > 0`. Anything else is NaN under `check_overflow`.
#[inline(always)]
pub fn beta_impl<P, E, V, const N: usize>(a: V, b: V, l: &Lanczos<E, N>) -> V
where
    P: Policy,
    E: FloatElementWithBits,
    V: FloatVectorWithBits<Element = E> + SpecializedSpecialMath<E>,
{
    let (a, b) = (a.flush_denormals_p::<P>(), b.flush_denormals_p::<P>());

    let is_valid = a.cmp_gt(V::ZERO) & b.cmp_gt(V::ZERO);

    if const { P::POLICY.check_overflow && !P::POLICY.avoid_branching } && is_valid.none() {
        return V::NAN;
    }

    // The Lanczos sum is fitted for z >= 1 and its own error grows below that: with the
    // 6-term f32 table, `beta_impl` in EXACT arithmetic is 1.4e-5 off (120 f32 ulp) at
    // a = 0.05, b = 0.016 and 0.0 ulp once both arguments pass 1
    // (`tests/audit_ulps.rs`). So at `Best` an argument below 1 is shifted
    // up by one and the recurrence puts the factor back:
    //   B(a, b) = B(a + 1, b) (a + b) / a,   then   B(a + 1, b) = B(a + 1, b + 1) (a + b + 1) / b.
    // One division per shifted lane, each a rounding of about an ulp.
    let (a, b, shift) = if const { P::POLICY.precision.ge(PrecisionPolicy::Best) } {
        let sa = a.cmp_lt(V::ONE);
        let sb = b.cmp_lt(V::ONE);
        let c0 = a + b;
        let fa = sa.select(c0 / a, V::ONE);
        let c1 = c0.add_c(sa, V::ONE);
        let fb = sb.select(c1 / b, V::ONE);
        (a.add_c(sa, V::ONE), b.add_c(sb, V::ONE), fa * fb)
    } else {
        (a, b, V::ONE)
    };

    let c = a + b;

    // if a < b then swap
    let (a, b) = (a.max(b), a.min(b));

    let mut result = shift
        * lanczos_arg::<E, V>(a).poly_rational_n_p::<P, _, _>(&l.p_expg_scaled, &l.q)
        * (lanczos_arg::<E, V>(b).poly_rational_n_p::<P, _, _>(&l.p_expg_scaled, &l.q)
            / lanczos_arg::<E, V>(c).poly_rational_n_p::<P, _, _>(&l.p_expg_scaled, &l.q));

    let gh = V::splat(l.g) - V::HALF;

    let agh = a + gh;
    let bgh = b + gh;
    let cgh = c + gh;

    if const { P::POLICY.precision.ge(PrecisionPolicy::Best) } {
        // The two `powf`s carry their logs to extra precision, but their BASES and the
        // first EXPONENT are single-rounded here, and a power hands a relative `eps`
        // on its base back as `|exponent| eps`, 162 ulp in f32 at b = 193
        // (`tests/audit_ulps.rs`). So each is formed as two words and the power is
        // corrected to first order: `(B (1 + d))^b = B^b (1 + b d)`, exact enough
        // because `d` is under an ulp and `b d` well under `sqrt(eps)` on this domain.
        //
        // The three sums round too, and those roundings are the biggest term: half an
        // ulp on `cgh` alone, carried through `q1^e` and `base^b`, was ~70 of the 144 ulp
        // measured at a = 121, b = 14. So each sum is two words as well, and its low
        // word enters the base corrections as a relative `lo/sum`.
        let (_, c_lo) = a.two_sum(b);
        let (agh, a_lo) = a.two_sum(gh);
        let (bgh, b_lo) = b.two_sum(gh);
        let (cgh, t) = c.two_sum(gh);
        let d_a = a_lo / agh;
        let d_b = b_lo / bgh;
        let d_c = (c_lo + t) / cgh;

        // Base of the second power, always as the product of the two quotients (the
        // `cgh > 1e10` split below exists only to keep `agh * bgh` finite, and two quotients
        // never overflow):  base = q1 q2 (1 + d_q1 + d_q2 + pl/p).
        let (q1, r1) = agh.two_quot(cgh);
        let (q2, r2) = bgh.two_quot(cgh);
        let (p, pl) = q1.two_prod(q2);
        let d_q1 = (r1 / agh + d_a) - d_c;
        let d_q2 = (r2 / bgh + d_b) - d_c;
        let d_base = (d_q1 + d_q2) + pl / p;

        // Exponent of the first power, `a - 1/2 - b`: two subtractions, each rounding
        // to `a`'s ulp, and an absolute error `de` there costs `de ln(q1)` relative.
        let (e_hi, e1) = a.two_diff(V::HALF);
        let (e_hi, e2) = e_hi.two_diff(b);
        let d_exp = (e1 + e2) * q1.ln_p::<P>();

        let denom = V::SQRT_E / bgh.sqrt();

        let first = q1.powf_p::<P>(e_hi);
        let first = (d_q1 * e_hi + d_exp).mul_adde(first, first);
        let second = p.powf_p::<P>(b);
        let second = (b * d_base).mul_adde(second, second);

        result *= first * (second * denom);

        if const { P::POLICY.check_overflow } {
            let sum_over = is_valid & a.is_finite() & b.is_finite() & cgh.is_infinite();
            result = sum_over.select(V::ZERO, is_valid.select(result, V::NAN));
        }

        return result;
    }

    let agh_d_cgh = agh / cgh;
    let bgh_d_cgh = bgh / cgh;
    let agh_p_bgh = agh * bgh;
    let cgh_p_cgh = cgh * cgh;

    let base = cgh
        .cmp_gt(V::splat(E::from_f64(1e10)))
        .select(agh_d_cgh * bgh_d_cgh, agh_p_bgh / cgh_p_cgh);

    // bump up the precision a little to improve beta function accuracy
    let denom = V::SQRT_E * bgh.inverse_sqrt_p::<ExtraPrecision<P>>();

    // encourage instruction-level parallelism
    result *= agh_d_cgh.powf_p::<P>(a - V::HALF - b) * (base.powf_p::<P>(b) * denom);

    if const { P::POLICY.check_overflow } {
        let sum_over = is_valid & a.is_finite() & b.is_finite() & cgh.is_infinite();
        result = sum_over.select(V::ZERO, is_valid.select(result, V::NAN));
    }

    result
}
