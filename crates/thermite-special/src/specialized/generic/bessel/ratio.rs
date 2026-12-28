//! `A_nu(x) = I_nu(x) / I_{nu-1}(x)`, the modified Bessel ratio, and its inverse.
//!
//! # Where it comes from
//!
//! With `p = 2 nu` this is the mean resultant length of a von Mises-Fisher distribution
//! on the sphere `S^{p-1}` as a function of its concentration `kappa`, and its inverse is
//! the maximum-likelihood concentration from an observed mean resultant length: the one
//! step of every vMF fit that is not a matrix product. `p = 2` (`nu = 1`) is the von Mises
//! circle, `I_1/I_0`. `p = 3` (`nu = 3/2`) collapses to the elementary Langevin function
//! `coth x - 1/x`, which is the [`langevin`](crate::RealSpecialMath::langevin) family. The
//! order arrives as a plain vector, so those cases reach the integer and half-integer
//! Bessel kernels through the order simplifier, not the general real-order machinery.
//!
//! # Forward, in three arms
//!
//! The direct quotient of the two scaled Bessel functions fails at small `x` when the
//! order is large: `e^{-x} I_nu(x)` is `(x/2)^nu / Gamma(nu+1)` there and underflows to
//! zero (`I_150(0.5)` is `1e-457`) while the ratio, about `x / 2nu`, is ordinary. It also
//! fails well beyond that: the scaled `I_nu(x)` is below `e^{-0.17 nu}` at `x = nu`.
//!
//! - `x <= 0.9 sqrt(nu)`: the ratio of the two power series, `A = (x / 2nu) S_nu / S_{nu-1}`
//!   with `S_a = sum (x^2/4)^k / (k! (a+1)_k)`, twelve terms each (`1 / (4^12 12!)` at the
//!   edge). Never underflows: only the ratio is formed.
//! - `x < 8 nu`: the Perron continued fraction for `I_{nu}/I_{nu-1}`
//!   (`cf1_i_ratio`, the Bessel kernels' own), which converges for every `(nu, x)` in about
//!   `6 sqrt(x)` iterations.
//! - else: the quotient of the scaled Bessels from [`bessel_iv`](crate::specialized::SpecializedSpecialMath::bessel_iv), where `x` dominates the
//!   order and both are ordinary numbers, and the asymptotic arm inside is fast.
//!
//! # The derivative
//!
//! From the recurrence `I_{nu-1} - I_{nu+1} = (2 nu / x) I_nu`:
//! `A' = 1 - A^2 - (2 nu - 1) A / x`, a closed form in `A` itself. Each Newton step of the
//! inverse therefore needs one evaluation, and `Dual` gets its derivative factor with no
//! extra Bessel call.
//!
//! # Inverse
//!
//! Banerjee's `kappa_0 = r (p - r^2) / (1 - r^2)` (within ten percent everywhere), then
//! `newtons_method` on `A(kappa) - r` with the derivative above, bracketed by a factor of two,
//! eight iterations at most. Sra (2012) found two steps from that seed reach working
//! precision, and the tolerance is a few ulp of `r`. Below `r = 1e-8` the answer is
//! `2 nu r` outright (the next term is `r^3`).
//!
//! The inverse is ill-conditioned as `r -> 1`, where `kappa ~ (p-1)/(2(1-r))`: an ulp of
//! `r` moves `kappa` by `2 kappa^2 eps / (p-1)`, so the _relative_ error grows like
//! `kappa`, and the result is the exact inverse of the given `r` only to that extent. The
//! complement form `inv_bessel_i_ratio_1m_impl` takes `1 - r`, the way `inv_langevin_1m`
//! does for `p = 3`, and is well conditioned there.

use thermite::{
    element::FloatElement,
    math::{
        PrimalProjection,
        algorithms::newtons_method,
        policy::{Policy, policies::MaxIterations},
    },
    prelude::*,
};

use super::ik_real::cf1_i_ratio;
use crate::BesselOrder;
use crate::specialized::SpecializedSpecialMath;
use crate::specialized::generic::ndtr::residual_tolerance;

/// `A' = 1 - A^2 - (2 nu - 1) A / x` from `A` itself.
#[inline(always)]
pub fn bessel_i_ratio_deriv<P, E, V>(a: V, x: V, nu: V) -> V
where
    P: Policy,
    E: FloatElement,
    V: FloatVector<Element = E>,
{
    let two_nu_m1 = nu.mul_sube(V::TWO, V::ONE);
    // A ~ x / (2 nu) at the origin, where `A / x` is 0/0.
    x.is_zero()
        .select(V::HALF / nu, a.nmul_adde(a, V::ONE) - two_nu_m1 * a / x)
}

/// `I_nu(x) / I_{nu-1}(x)`, for `x >= 0` and `nu >= 1`. Odd in `x`.
#[inline(always)]
pub fn bessel_i_ratio_impl<P, E, V>(x: V, nu: V) -> V
where
    P: Policy,
    E: FloatElement,
    V: FloatVector<Element = E> + PrimalProjection<Primal = V> + SpecializedSpecialMath<E>,
{
    let neg = x.is_negative();
    let x = x.abs();

    let two_nu = nu + nu;
    let small = x.cmp_le(nu.sqrt() * V::splat(<E as FloatElement>::ConstRatio::<9, 10>::VALUE));
    let mid = !small & x.cmp_lt(nu * V::splat(<E as FloatElement>::ConstInt::<8>::VALUE));
    let big = !(small | mid);

    let mut a = V::ZERO;

    if const { P::POLICY.avoid_branching } || small.any() {
        // S_a = sum_k (x^2/4)^k / (k! (a+1)_k) for a = nu and a = nu - 1, twelve terms,
        // as the ratio of the running terms so the two sums share the loop.
        let q = x * x * V::FRAC_1_4;
        let mut term_hi = V::ONE;
        let mut term_lo = V::ONE;
        let mut s_hi = V::ONE;
        let mut s_lo = V::ONE;
        let mut k = V::ONE;
        let mut i = 0;
        while i < 12 {
            term_hi *= q / (k * (nu + k));
            term_lo *= q / (k * (nu + k - V::ONE));
            s_hi += term_hi;
            s_lo += term_lo;
            k += V::ONE;
            i += 1;
        }
        a = x / two_nu * (s_hi / s_lo);
    }

    if const { P::POLICY.avoid_branching } || mid.any() {
        // The continued fraction evaluates I_{a+1}/I_a, with a = nu - 1.
        let cf = cf1_i_ratio::<P, E, V, V>(nu - V::ONE, x, mid);
        a = mid.select(cf, a);
    }

    if const { P::POLICY.avoid_branching } || big.any() {
        let hi = <V as SpecializedSpecialMath<E>>::bessel_iv::<P, true>(x, BesselOrder::Real(nu));
        let lo = <V as SpecializedSpecialMath<E>>::bessel_iv::<P, true>(x, BesselOrder::Real(nu - V::ONE));
        a = big.select(hi / lo, a);
    }

    // A(0) = 0 (the series gives 0/1 * 1 = 0 exactly), A(inf) = 1, A(NaN) = NaN.
    let a = x.cmp_eq(V::INFINITY).select(V::ONE, a);
    a.neg_c(neg)
}

/// `A'` from the complement `c = 1 - A`, with `1 - A^2` as `c (2 - c)`: no cancellation
/// where `A` is within an ulp of 1.
#[inline(always)]
pub fn bessel_i_ratio_deriv_1m<P, E, V>(c: V, x: V, nu: V) -> V
where
    P: Policy,
    E: FloatElement,
    V: FloatVector<Element = E>,
{
    let two_nu_m1 = nu.mul_sube(V::TWO, V::ONE);
    // At the origin as in [`bessel_i_ratio_deriv`].
    x.is_zero()
        .select(V::HALF / nu, c * (V::TWO - c) - two_nu_m1 * (V::ONE - c) / x)
}

/// Closed-form `$1/x$` Riccati asymptotic expansion of `$1 - A_\nu(x)$` for `$x \ge \max(8\nu, 1024)$`.
///
/// From the Riccati ODE `$A' = 1 - A^2 - (2\nu - 1)A/x$` with `$a = \nu - 1/2$`, `$t = a/x \le 1/8$`,
/// `$r = \sqrt{1 + t^2}$`, and `$u = 1/x$`, expanding `$c = 1 - A = t \sum_{k=0}^5 p_k(t, r)\,u^k$`
/// yields `< 1.3 ulp` in `f64` for every `$\nu \ge 1$` and `$x \ge \max(8\nu, 1024)$` up to `MAX`,
/// with no loops and no intermediate overflow.
#[inline(always)]
fn riccati_1m_far<E, V>(x: V, nu: V) -> V
where
    E: FloatElement,
    V: FloatVector<Element = E>,
{
    let a = nu - V::HALF;
    let u = V::ONE / x;
    let t = a * u;
    let t2 = t * t;
    let r2 = V::ONE + t2;
    let r = r2.sqrt();
    let inv_r2 = V::ONE / r2;
    let inv_r4 = inv_r2 * inv_r2;
    let inv_r6 = inv_r4 * inv_r2;
    let inv_r8 = inv_r6 * inv_r2;
    let inv_r12 = inv_r6 * inv_r6;
    let tr = t * r;
    let t4 = t2 * t2;
    let t6 = t4 * t2;

    let p0 = V::ONE - t / (V::ONE + r);
    let p1 = (r - t) * (V::HALF * inv_r2);
    let p2 = (V::splat(E::from_int(4))
        - tr * V::splat(E::from_int(5))
        + t2 * V::splat(E::from_int(4)))
        * (inv_r6 * V::splat(E::from_ratio(1, 8)));
    let p3 = (r * t2.mul_adde(V::splat(E::from_int(-13)), V::splat(E::from_int(12)))
        + t * t2.mul_adde(V::splat(E::from_int(14)), V::splat(E::from_int(-16))))
        * (inv_r8 * V::splat(E::from_ratio(1, 16)));
    let p4 = ((t6 * V::splat(E::from_int(160))
        + t4 * V::splat(E::from_int(-448))
        + t2 * V::splat(E::from_int(-416))
        + V::splat(E::from_int(192)))
        + tr * (t4 * V::splat(E::from_int(-164))
            + t2 * V::splat(E::from_int(685))
            + V::splat(E::from_int(-256))))
        * (inv_r12 * V::splat(E::from_ratio(1, 128)));
    let p5 = (r * (t6 * V::splat(E::from_int(-484))
        + t4 * V::splat(E::from_int(4799))
        + t2 * V::splat(E::from_int(-5912))
        + V::splat(E::from_int(960)))
        + t * (t6 * V::splat(E::from_int(488))
            + t4 * V::splat(E::from_int(-5072))
            + t2 * V::splat(E::from_int(6752))
            + V::splat(E::from_int(-1248))))
        * (inv_r12 * inv_r2 * V::splat(E::from_ratio(1, 256)));

    let poly = p5
        .mul_adde(u, p4)
        .mul_adde(u, p3)
        .mul_adde(u, p2)
        .mul_adde(u, p1)
        .mul_adde(u, p0);
    t * poly
}

/// `1 - A_nu(x)`, the complement of the ratio, accurate where `A` is within an ulp of 1.
///
/// For `x >= max(8 nu, 1024)` a 6-term Riccati `1/x` expansion evaluates the complement in
/// closed form with no loops and no overflow up to `MAX`. For `max(8 nu, 20) <= x < 1024`
/// (`nu < 128`), the order is reduced to `nu_0 = nu - K` in `[1, 2)`, where the Hankel
/// expansions of `I_{nu_0}` and `I_{nu_0 - 1}` converge to `e^{-2x}` (40 terms at `x = 20`,
/// differenced term by term), then walked up (`nu^2 <= x`, at most 32 steps) or down from
/// Amos's bound (`nu^2 > x`, at most 151 steps). Elsewhere `c = 1 - A` from the forward:
/// below `x = 8 nu` the complement is at least `1/8` and `1 - A` is within `8 eps`.
///
/// `A` is odd, so `c(-x) = 2 - c(x)`.
#[inline(always)]
pub fn bessel_i_ratio_1m_impl<P, E, V>(x: V, nu: V) -> V
where
    P: Policy,
    E: FloatElement,
    V: FloatVector<Element = E> + PrimalProjection<Primal = V> + SpecializedSpecialMath<E>,
{
    let neg = x.is_negative();
    let x = x.abs();

    let twenty = V::splat(<E as FloatElement>::ConstInt::<20>::VALUE);
    let eighth = V::splat(<E as FloatElement>::ConstRatio::<1, 8>::VALUE);
    let asym = x.is_finite() & nu.is_finite() & nu.cmp_le(x * eighth) & x.cmp_ge(twenty);
    let asym_far = asym & x.cmp_ge(V::splat(<E as FloatElement>::ConstInt::<1024>::VALUE));
    let asym_mid = asym & !asym_far;

    let mut c = V::ONE;
    if const { P::POLICY.avoid_branching } || !asym.all() {
        c = V::ONE - bessel_i_ratio_impl::<P, E, V>(asym.select(V::ONE, x), nu);
    }

    if const { P::POLICY.avoid_branching } || asym_far.any() {
        let xf = asym_far.select(x, V::splat(<E as FloatElement>::ConstInt::<1024>::VALUE));
        let nuf = asym_far.select(nu, V::ONE);
        c = asym_far.select(riccati_1m_far::<E, V>(xf, nuf), c);
    }

    if const { P::POLICY.avoid_branching } || asym_mid.any() {
        // Clamp inactive lanes so huge/non-finite lanes never poison the bounded [20, 1024) loops.
        let xm = asym_mid.select(x, twenty);
        let num = asym_mid.select(nu, V::ONE);

        // Reduce the order into [1, 2).
        let k = (num - V::ONE).floor();
        let nu0 = num - k;

        // Hankel series of I_{nu0} (hi) and I_{nu0 - 1} (lo) in 1/x: a_j = a_{j-1} (mu - (2j-1)^2)/(8j),
        // alternating. `diff` accumulates D - N term by term, `d` accumulates D.
        let mu_hi = nu0 * nu0 * V::splat(<E as FloatElement>::ConstInt::<4>::VALUE);
        let nm1 = nu0 - V::ONE;
        let mu_lo = nm1 * nm1 * V::splat(<E as FloatElement>::ConstInt::<4>::VALUE);
        let neg_xinv = -(V::ONE / xm);
        let mut a_hi = V::ONE;
        let mut a_lo = V::ONE;
        let mut pw = V::ONE;
        let mut d = V::ONE;
        let mut diff = V::ZERO;
        let mut j = 1u32;
        while j <= 40 {
            let odd = E::from_int((2 * j - 1) as i64 * (2 * j - 1) as i64);
            let scale = V::splat(E::ONE / E::from_int(8 * j as i64));
            a_hi *= (mu_hi - V::splat(odd)) * scale;
            a_lo *= (mu_lo - V::splat(odd)) * scale;
            pw *= neg_xinv;
            d = a_lo.mul_adde(pw, d);
            diff = (a_lo - a_hi).mul_adde(pw, diff);
            j += 1;
        }
        let mut cm = diff / d;

        // With `xm < 1024` and `num < 128`, `up` takes at most 32 steps and `down` at most 151,
        // and neither `num * num` nor `xm * xm` can overflow.
        let two_over_x = V::TWO / xm;
        let up = asym_mid & (num * num).cmp_le(xm);
        let down = asym_mid & !up;

        if const { P::POLICY.avoid_branching } || up.any() {
            let mut m = nu0;
            loop {
                let live = up & m.cmp_lt(num - V::HALF);
                if live.none() {
                    break;
                }
                let next = (m * two_over_x) - cm / (V::ONE - cm);
                cm = live.select(next, cm);
                m += V::ONE;
            }
        }

        if const { P::POLICY.avoid_branching } || down.any() {
            let j = (num
                .mul_adde(num, xm * V::splat(<E as FloatElement>::ConstInt::<32>::VALUE))
                .sqrt()
                - num)
                .ceil();
            let mut m = num + j;
            // Amos: A_M(x) ~ x / (M - 1/2 + sqrt((M + 1/2)^2 + x^2)), so
            // 1 - A_M = (M - 1/2 + (sqrt(...) - x)) / (M - 1/2 + sqrt(...)), with the
            // difference of the root and x as (M + 1/2)^2 / (sqrt(...) + x).
            let mh = m + V::HALF;
            let root = mh.mul_adde(mh, xm * xm).sqrt();
            let denom = m - V::HALF + root;
            let mut cd = (m - V::HALF + mh * mh / (root + xm)) / denom;
            loop {
                let live = down & m.cmp_gt(num + V::HALF);
                if live.none() {
                    break;
                }
                m -= V::ONE;
                let y = (m * two_over_x) - cd;
                cd = live.select(y / (V::ONE + y), cd);
            }
            cm = down.select(cd, cm);
        }

        c = asym_mid.select(cm, c);
    }

    // c(0) = 1, c(inf) = 0, and the reflection.
    let c = x.cmp_eq(V::INFINITY).select(V::ZERO, c);
    neg.select(V::TWO - c, c)
}

/// The `kappa` with `1 - A_nu(kappa) = t`, for `0 < t <= 2` (`t = 1 - r`), the complement
/// form of [`inv_bessel_i_ratio_impl`]: well conditioned as `t -> 0`, where the plain form
/// loses `2 kappa eps / (p - 1)` to the rounding of `r`.
#[inline(always)]
pub fn inv_bessel_i_ratio_1m_impl<P, E, V>(t: V, nu: V) -> V
where
    P: Policy,
    E: FloatElement,
    V: FloatVector<Element = E> + PrimalProjection<Primal = V> + SpecializedSpecialMath<E>,
{
    // t in (1, 2] is r < 0: kappa(r) is odd, and 2 - t is exact there.
    let mirror = t.cmp_gt(V::ONE);
    let t = mirror.select(V::TWO - t, t);

    let p = nu + nu;
    // Above t = 1/2 the plain form is well conditioned and 1 - t is exact (Sterbenz), and
    // the complement's bracket would collapse at t = 1 where kappa_0 = 0.
    let plain = t.cmp_ge(V::HALF);
    let active = t.cmp_gt(V::ZERO) & !plain;

    // Banerjee in the complement: r (p - r^2)/(1 - r^2) with r = 1 - t, 1 - r^2 = t (2 - t)
    // and p - r^2 = (p - 1) + t (2 - t), nothing cancelling.
    let u = t * (V::TWO - t);
    let k0 = (V::ONE - t) * ((p - V::ONE) + u) / u;

    let mut kappa = k0;
    if const { P::POLICY.avoid_branching } || plain.any() {
        let via_plain = inv_bessel_i_ratio_impl::<P, E, V>(V::ONE - t, nu);
        kappa = plain.select(via_plain, kappa);
    }
    if const { P::POLICY.avoid_branching } || active.any() {
        let tol = residual_tolerance::<P, E, V>(t);
        let bounds = Some((k0 * V::HALF, k0 + k0));
        let (root, _) = newtons_method::<V, MaxIterations<P, 8>, _>(k0, tol, active, bounds, |k| {
            let c = bessel_i_ratio_1m_impl::<P, E, V>(k, nu);
            (c - t, -bessel_i_ratio_deriv_1m::<P, E, V>(c, k, nu))
        });
        kappa = active.select(root, kappa);
    }

    let kappa = t.cmp_eq(V::ZERO).select(V::INFINITY, kappa);
    let kappa = t.cmp_lt(V::ZERO).select(V::NAN, kappa);
    kappa.neg_c(mirror)
}

/// The `kappa >= 0` with `I_nu(kappa) / I_{nu-1}(kappa) = r`, for `0 <= r < 1`. Odd in `r`.
#[inline(always)]
pub fn inv_bessel_i_ratio_impl<P, E, V>(r: V, nu: V) -> V
where
    P: Policy,
    E: FloatElement,
    V: FloatVector<Element = E> + PrimalProjection<Primal = V> + SpecializedSpecialMath<E>,
{
    let neg = r.is_negative();
    let r = r.abs();

    let p = nu + nu;
    let tiny = r.cmp_lt(V::splat(<E as FloatElement>::ConstRatio::<1, 100_000_000>::VALUE));
    let active = r.cmp_lt(V::ONE) & !tiny;

    // Banerjee: r (p - r^2) / (1 - r^2). No transcendental in it.
    let r2 = r * r;
    let k0 = r * (p - r2) / (V::ONE - r2);

    let mut kappa = p * r;

    if const { P::POLICY.avoid_branching } || active.any() {
        let tol = residual_tolerance::<P, E, V>(r);
        let bounds = Some((k0 * V::HALF, k0 + k0));
        let (root, _) = newtons_method::<V, MaxIterations<P, 8>, _>(k0, tol, active, bounds, |k| {
            let a = bessel_i_ratio_impl::<P, E, V>(k, nu);
            (a - r, bessel_i_ratio_deriv::<P, E, V>(a, k, nu))
        });
        kappa = active.select(root, kappa);
    }

    let kappa = r.cmp_eq(V::ONE).select(V::INFINITY, kappa);
    let kappa = r.cmp_gt(V::ONE).select(V::NAN, kappa);
    kappa.neg_c(neg)
}
