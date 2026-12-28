//! The complex Gamma family: `tgamma`, `lgamma`, `digamma`, `trigamma`, and
//! [`polygamma`](self::polygamma) in its own file.
//!
//! Every body here is the real algorithm in complex arithmetic. The pieces that survive
//! the crossing are the analytic ones (the Lanczos sums, the asymptotic expansions),
//! and the pieces that do not are the minimax fits to real intervals, which is why
//! `digamma` and `trigamma` lean on a recurrence where the real versions reach for a
//! rational. See the crate-level notes in the parent module.

pub mod polygamma;

use thermite::math::policy::Policy;
use thermite::math::{CoreMathWithPolicy as _, FloatConsts, Primal, TranscendentalMathWithPolicy as _};
use thermite::prelude::*;
use thermite_special::tables::primal::GammaPrimalTables;

use crate::Complex;
use crate::math::ComplexMathWithPolicy as _;
use crate::vector::RealFloatVector;

/// Shared complex `tgamma`, by the Lanczos approximation.
///
/// Lanczos is an analytic approximation, not a minimax fit, so it carries over from
/// the real implementation unchanged apart from the arithmetic. The left half-plane
/// comes from the reflection formula `Gamma(z)Gamma(1-z) = pi/sin(pi z)`.
///
/// Unlike the real version this does not split the `pow` in two for large arguments,
/// so it overflows around `Re z ~ 171` (f64) rather than reaching the very top of the
/// range. It also has no integer fast path: over C that test would only fire on a
/// measure-zero set.
#[inline(always)]
#[thermite::no_panic]
pub(crate) fn tgamma_impl<P: Policy, V: RealFloatVector>(z: Complex<V>) -> Complex<V>
where
    V::Primal: GammaPrimalTables<<V::Primal as GenericVector>::Element>,
{
    let l = <V::Primal as GammaPrimalTables<_>>::lanczos_primal();

    let reflect = z.re.cmp_lt(V::HALF);
    let w = reflect.select(Complex::ONE - z, z);

    let gh = V::from_primal(l.g) - V::HALF;
    let zgh = Complex::new(w.re + gh, w.im);

    let mut lanczos = w.poly_rev_p::<P, _>(Primal(&l.p_rev)) / w.poly_rev_p::<P, _>(Primal(&l.q_rev));

    let huge = past_direct_ratio(w);
    if thermite::unlikely(huge.any()) {
        // Same degree, so the reversed polynomials in 1/w are the same ratio.
        let u = w.finv_p::<P>();
        let r = u.poly_p::<P, _>(Primal(&l.p_rev)) / u.poly_p::<P, _>(Primal(&l.q_rev));
        lanczos = huge.select(r, lanczos);
    }

    // zgh^(w - 1/2) * e^(-zgh) * lanczos_sum(w), with the two exponentials folded into
    // one: exp((w - 1/2) ln(zgh) - zgh).
    //
    // The real version cannot do this. It calls `powf` and then divides by `exp(zgh)`,
    // so the `pow` overflows on its own well before the product does, and has to
    // split the exponent in half and square the result to compensate. Folding removes
    // the intermediate entirely: nothing overflows until the answer does. It is also
    // one transcendental cheaper, `powf` being `exp(e ln x)` underneath.
    //
    // `Re zgh >= g > 0` on this branch, so the `ln` never approaches its cut.
    let e = Complex::new(w.re - V::HALF, w.im);
    let mut expo = e * zgh.ln_p::<P>() - zgh;

    if const { !P::POLICY.avoid_branching } && !reflect.any() {
        return expo.exp_p::<P>() * lanczos;
    }

    // Gamma(z) = pi / (sin(pi z) Gamma(1 - z)), with Gamma's exponential inverted by its
    // sign, so neither it nor its reciprocal overflows on the way. Far from the axis the
    // sine is one exponential too, `(is/2) e^{-is pi z}`, and joins the same exponent.
    expo = expo.neg_c(reflect);
    let mut den = z.sin_pi_p::<P>() * lanczos;

    let far = reflect & far_from_axis(z);
    if thermite::unlikely(far.any()) {
        let (s, x) = sine_phase(z);
        let grow = Complex::new(-(z.im.abs() * <V as FloatConsts>::PI), x * s * <V as FloatConsts>::PI);
        let half_s = V::HALF * s;

        expo = far.select(expo + grow, expo);
        den = far.select(Complex::new(-(lanczos.im * half_s), lanczos.re * half_s), den);
    }

    let ex = expo.exp_p::<P>();

    reflect.select((ex * <V as FloatConsts>::PI).fdiv_p::<P>(den), ex * lanczos)
}

/// Lanes where `|w|` is large enough that the Lanczos polynomials, whose modulus `/` also
/// squares, are better evaluated in `1/w`. Expects `Re w >= 1/2`.
#[inline(always)]
#[thermite::no_panic]
fn past_direct_ratio<V: RealFloatVector>(w: Complex<V>) -> V::Mask {
    w.re.max(w.im.abs())
        .cmp_gt(thermite::const_splat!(int <V::Element>: 1024))
}

/// Lanes far enough off the real axis that the smaller exponential of `sin(pi z)` and
/// `cos(pi z)` is below rounding: `e^{-16 pi}` relative is 1.5e-22.
#[inline(always)]
#[thermite::no_panic]
fn far_from_axis<V: RealFloatVector>(z: Complex<V>) -> V::Mask {
    z.im.abs().cmp_gt(thermite::const_splat!(int <V::Element>: 8))
}

/// `(s, x)` with `s` the sign of `Im z` and `x` the real part reduced by the period of
/// `sin(pi z)` into `[-1, 1]`, exactly.
#[inline(always)]
#[thermite::no_panic]
fn sine_phase<V: RealFloatVector>(z: Complex<V>) -> (V, V) {
    let turns = (z.re * V::HALF).round();

    (V::ONE.copysign(z.im), turns.nmul_adde(V::TWO, z.re))
}

/// Shared complex `lgamma`, from the `exp(g)`-scaled Lanczos sum.
///
/// # Branch
///
/// For `Re z >= 1/2` this is the _continuous_ log-gamma, not merely a principal
/// value: both logarithms it takes are of arguments confined to the right half-plane,
/// so neither crosses the cut, and the large imaginary parts come from the
/// `(z - 1/2) ln(zgh)` product rather than from a wrapped logarithm.
///
/// The reflected half-plane is another matter: `ln(sin(pi z))` is principal there, so
/// the result can differ from the continuous branch by a multiple of `2 pi i`.
#[inline(always)]
#[thermite::no_panic]
pub(crate) fn lgamma_impl<P: Policy, V: RealFloatVector>(z: Complex<V>) -> Complex<V>
where
    V::Primal: GammaPrimalTables<<V::Primal as GenericVector>::Element>,
{
    let l = <V::Primal as GammaPrimalTables<_>>::lanczos_primal();

    let reflect = z.re.cmp_lt(V::HALF);
    let w = reflect.select(Complex::ONE - z, z);

    let b = Complex::new(w.re - V::HALF, w.im);
    let a = Complex::new(b.re + V::from_primal(l.g), b.im).ln_p::<P>() - Complex::ONE;

    let mut s = w.poly_p::<P, _>(Primal(&l.p_expg_scaled)) / w.poly_p::<P, _>(Primal(&l.q));

    let huge = past_direct_ratio(w);
    if thermite::unlikely(huge.any()) {
        // Same degree, so the reversed polynomials in 1/w are the same ratio.
        let u = w.finv_p::<P>();
        let r = u.poly_rev_p::<P, _>(Primal(&l.p_expg_scaled)) / u.poly_rev_p::<P, _>(Primal(&l.q));
        s = huge.select(r, s);
    }

    let res = a * b + s.ln_p::<P>();

    let mut ln_sin = z.sin_pi_p::<P>().ln_p::<P>();

    let far = reflect & far_from_axis(z);
    if thermite::unlikely(far.any()) {
        // sin(pi z) = (is/2) e^{-is pi z} there, and overflows long before its logarithm
        // is large. The angle `s pi (1/2 - x)` is wrapped to the principal one.
        let (s, x) = sine_phase(z);
        let t = V::HALF - x;
        let t = t.sub_c(t.cmp_gt(V::ONE), V::TWO);

        let l = Complex::new(
            z.im.abs().mul_sube(<V as FloatConsts>::PI, <V as FloatConsts>::LN_2),
            t * s * <V as FloatConsts>::PI,
        );
        ln_sin = far.select(l, ln_sin);
    }

    // ln Gamma(z) = ln(pi) - ln(sin(pi z)) - ln Gamma(1 - z)
    let refl = Complex::real(<V as FloatConsts>::LN_PI) - ln_sin - res;

    reflect.select(refl, res)
}

/// Shared complex `digamma`.
///
/// Only `p_large` of the real [`Digamma`] table is usable here: the `[1, 2]` rational
/// beside it is a minimax fit to a real interval and says nothing off the axis, while
/// `p_large` is an asymptotic series and holds off the axis. The recurrence replaces the
/// rational of the real version, walking `Re z` up to `shift` before expanding.
#[inline(always)]
#[thermite::no_panic]
pub(crate) fn digamma_impl<P: Policy, V: RealFloatVector>(z: Complex<V>) -> Complex<V>
where
    V::Primal: GammaPrimalTables<<V::Primal as GenericVector>::Element>,
{
    let p_large = <V::Primal as GammaPrimalTables<_>>::digamma_p_large();

    let reflect = z.re.cmp_lt(V::HALF);

    let mut w = reflect.select(Complex::ONE - z, z);
    let mut refl = Complex::<V>::ZERO;

    if const { P::POLICY.avoid_branching } || reflect.any() {
        // psi(z) = psi(1 - z) - pi cot(pi z), and cot(pi z) is `-i sign(Im z)` off the axis,
        // where the sine and cosine go on to overflow.
        let (s, c) = z.sincos_pi_p::<P>();
        let limit = Complex::new(V::ZERO, -V::ONE.copysign(z.im));
        let cot = far_from_axis(z).select(limit, c * s.finv_p::<P>());
        refl = -(cot * <V as FloatConsts>::PI);
    }

    // psi(w) = psi(w + 1) - 1/w, walked until the series below applies.
    let shift = V::from_primal(<V::Primal as GammaPrimalTables<_>>::digamma_shift());
    let mut acc = Complex::<V>::ZERO;
    let mut active = w.re.cmp_lt(shift);

    while active.any() {
        acc = active.select(acc - w.finv_p::<P>(), acc);
        w = active.select(w + Complex::ONE, w);
        active = w.re.cmp_lt(shift);
    }

    // psi(w) ~ ln(w-1) + 1/(2(w-1)) - u P(u),  u = 1/(w-1)^2
    let xm1 = w - Complex::ONE;
    let u = (xm1 * xm1).finv_p::<P>();

    let psi = xm1.ln_p::<P>() + (xm1 + xm1).finv_p::<P>() - u * u.poly_p::<P, _>(Primal(&p_large));

    let total = acc + psi;

    reflect.select(refl + total, total)
}

/// Shared complex trigamma.
///
/// Three stages, none of them the real implementation's: that one leans on minimax
/// rationals fitted to intervals of the real line, which say nothing off the axis.
/// This is the classical route instead (reflect, recurse, expand).
///
/// * `bernoulli` are `$B_2, B_4, \ldots$` in order, the asymptotic series coefficients.
/// * `shift` is the `Re z` the recurrence walks up to before that series is used.
///   Both are the per-element tuning knobs: a shorter table wants a larger shift.
#[inline(always)]
#[thermite::no_panic]
pub(crate) fn trigamma_impl<P: Policy, V: RealFloatVector, const NB: usize>(
    z: Complex<V>,
    bernoulli: &[V::Element; NB],
    shift: V::Element,
) -> Complex<V> {
    // Reflect the left half-plane: psi_1(z) + psi_1(1 - z) = pi^2 / sin^2(pi z).
    let reflect = z.re.cmp_lt(V::HALF);

    let mut w = reflect.select(Complex::ONE - z, z);
    let mut refl = Complex::<V>::ZERO;

    if const { P::POLICY.avoid_branching } || reflect.any() {
        // Below rounding off the axis, where the sine goes on to overflow.
        let sr = z.sin_pi_p::<P>().finv_p::<P>();
        refl = far_from_axis(z).select(Complex::ZERO, sr * sr * <V as FloatConsts>::PI_SQUARED);
    }

    // psi_1(w) = 1/w^2 + psi_1(w + 1), walked until Re w is large enough for the
    // series below. Bounded: the reflection already put Re w >= 1/2, so this runs at
    // most `shift` times.
    let shift = V::splat(shift);
    let mut acc = Complex::<V>::ZERO;
    let mut active = w.re.cmp_lt(shift);

    while active.any() {
        let t = (w * w).finv_p::<P>();
        acc = active.select(acc + t, acc);
        w = active.select(w + Complex::ONE, w);
        active = w.re.cmp_lt(shift);
    }

    // psi_1(w) ~ 1/w + 1/(2w^2) + sum_k B_2k / w^(2k+1)
    let u = w.finv_p::<P>();
    let u2 = u * u;

    // Horner in u^2, leading term first. The coefficients are real, so each step is
    // two FMAs on the real part (the coefficient rides the second) and two on the
    // imaginary, never a complex multiply followed by a separate add.
    let tail = if let Some((&last, rest)) = bernoulli.split_last() {
        let mut t = Complex::real(V::splat(last));
        for &bi in rest.iter().rev() {
            let c = V::splat(bi);
            t = Complex::new(
                t.im.nmul_adde(u2.im, t.re.mul_adde(u2.re, c)),
                t.re.mul_adde(u2.im, t.im * u2.re),
            );
        }
        t
    } else {
        Complex::ZERO
    };

    let psi = acc + u + u2 * V::HALF + (u2 * u) * tail;

    reflect.select(refl - psi, psi)
}
