use thermite::{
    element::FloatElementWithBits,
    mask::GenericMask,
    math::{CoreMathWithPolicy as _, TranscendentalMathWithPolicy as _, policy::Policy},
    prelude::*,
};

use crate::specialized::SpecializedSpecialMath;
use crate::tables::gamma::Digamma;

/// Shared digamma (`psi`) implementation for all real element types.
///
/// `psi(x) = d/dx ln(Gamma(x))`. The element-specific rational/asymptotic
/// coefficients are passed in so the f32 and f64 specializations can share this
/// body:
///
/// * `y` / `roots` / `p_12` / `q_12`: the `[1, 2]` rational `psi(x) = (x - root)(Y + R(x-1))`,
///   where `root` is summed from `roots` via staged subtraction to preserve bits.
/// * `p_large`: the `x >= 10` asymptotic expansion in `1/(x-1)^2`.
#[inline(always)]
pub fn digamma_impl<P, E, V, const NR: usize, const NL: usize, const NP: usize, const NQ: usize>(
    x_in: V,
    t: &Digamma<E, NR, NL, NP, NQ>,
) -> V
where
    P: Policy,
    E: FloatElementWithBits,
    V: FloatVectorWithBits<Element = E> + SpecializedSpecialMath<E>,
{
    let x0 = x_in.flush_denormals_p::<P>();

    let mut result = V::ZERO;
    let mut x = x0;

    // --- Reflection for x <= -1: psi(x) = psi(1-x) + pi*cot(pi*(1-x)) ---
    let reflect = x0.cmp_le(V::NEG_ONE);
    let mut refl_pole = GenericMask::FALSY;

    if const { P::POLICY.avoid_branching } || reflect.any() {
        let xr = V::ONE - x0; // 1 - x, >= 2 for reflected lanes
        // fractional part shifted to (-1/2, 1/2] for tan argument reduction
        let mut rem = xr - xr.floor();
        rem = rem.sub_c(rem.cmp_gt(V::HALF), V::ONE);
        // pi * cot(pi*rem) = pi / tan(pi*rem); tan_pi is accurate near the poles
        let refl_term = V::PI / rem.tan_pi_p::<P>();
        result = refl_term.zz(reflect); // result is still zero here
        x = reflect.select(xr, x);
        refl_pole = reflect & rem.is_zero(); // reflected negative integer is a pole
    }

    // Large lanes (x >= 10) use the asymptotic expansion directly. Smaller lanes are
    // reduced into [1, 2] via the recurrence psi(x) = psi(x+1) - 1/x.
    let large = x.cmp_ge(V::splat(E::from_int(10)));

    // Reduce into [1, 2]: lanes above 2 walk down (x -= 1, result += 1/x), lanes
    // below 1 walk up (result -= 1/x, x += 1). The two directions are disjoint per
    // lane, so one loop handles both with a single division per iteration.
    let mut active = (x.cmp_gt(V::TWO) | x.cmp_lt(V::ONE)) & !large;
    while active.any() {
        V::_loop_hint();

        // sign(x-1) is +1 above the interval (walk down: x -= 1, add +1/(x-1)) and
        // -1 below it (walk up: x += 1, add -1/x). The reciprocal point is the smaller
        // of {x, x-sign}: x-1 when walking down, x when walking up.
        let sign = (x - V::ONE).signum();
        let xs = x.sub_c(active, sign); // step toward [1, 2]; inactive lanes keep x
        let term = sign * x.min(xs).approx_reciprocal_p::<P>();
        result = result.add_c(active, term);
        x = xs;
        active = (x.cmp_gt(V::TWO) | x.cmp_lt(V::ONE)) & !large;
    }

    // x - 1 is shared by both the [1, 2] rational and the asymptotic expansion.
    let xm1 = x - V::ONE;

    // --- Rational approximation on [1, 2] (small lanes) ---
    // staged subtraction preserves bits: root = sum(roots). Each stage is strict: bare `-=`,
    // under `algebraic-scalar`, may fold the constants into one rounded root, which is every
    // digit near the zero. The chain ends in a multiply, which LLVM does not distribute, so
    // the last strict subtract is not pulled apart either.
    let mut rational = V::ZERO;
    if const { P::POLICY.avoid_branching } || !large.all() {
        let mut g = x;
        let mut i = 0;
        while i < NR {
            g = g.two_diff(V::splat(t.roots[i])).0;
            i += 1;
        }
        let r = xm1.poly_p::<P, _>(&t.p_12) / xm1.poly_p::<P, _>(&t.q_12);
        rational = g * (V::splat(t.y) + r);
    }

    // --- Asymptotic expansion for x >= 10 (large lanes) ---
    // ln(x-1) + 1/(2(x-1)) - z*P(z), with the trailing product fused into an FMA.
    let mut asymptotic = V::ZERO;
    if const { P::POLICY.avoid_branching } || large.any() {
        let r = xm1.approx_reciprocal_p::<P>();
        let z = r * r;
        asymptotic = z.nmul_adde(
            z.poly_p::<P, _>(&t.p_large),
            xm1.ln_p::<P>() + r * V::HALF,
        );
    }

    // both paths share the accumulated recurrence term
    let mut res = result + large.select(asymptotic, rational);

    // --- Poles: x == 0 and the negative integers -> NaN ---
    if const { P::POLICY.check_overflow } {
        let pole = x0.is_zero() | refl_pole;
        res = pole.select(V::NAN, res);
        res = x0.is_nan().select(V::NAN, res);
    }

    res
}
