//! Transcendental math for [`TaylorJet`] via Taylor-mode recurrences.
//!
//! This implements Thermite's `Specialized*Math` traits, so the blanket impls in
//! `thermite::math` give jets the full [`CoreMath`](thermite::math::CoreMath) /
//! [`TranscendentalMath`](thermite::math::TranscendentalMath) /
//! [`SpatialMath`](thermite::math::SpatialMath) /
//! [`RealMath`](thermite::math::RealMath) API (and the `_p` policy variants) for
//! free. Non-primitives (`tan`, `powi`, `lerp`, `smoothstep`, ...) come from the
//! trait defaults, which compose out of jet arithmetic and are therefore
//! differentiated to full order automatically.
//!
//! # Why this is not a chain rule
//!
//! `thermite-dual` propagates one derivative with `f(a + b eps) = f(a) + b f'(a) eps`.
//! That is exact for a dual and **wrong for a jet from order 2 onward**: the
//! second coefficient of `f(u)` involves `f''` as well as `f'`. Taylor mode uses
//! a recurrence instead. For `y = f(u)` with `y' = g(u) u'`:
//!
//! ```math
//! y_k = \frac{1}{k}\sum_{i=1}^{k} i\, u_i\, g_{k-i}
//! ```
//!
//! where `g` is the _jet_ of `f'(u)`, not its value.
//!
//! Three shapes recur:
//!
//! - **General** ([`compose`]): build the jet of `f'(u)` out of already-correct
//!   pieces, then apply the rule. Used by the inverse trig/hyperbolic family.
//! - **Self-referential** ([`compose_exp`]): when `f' = s f`, the rule can read
//!   its own partial output, because `y_{k-i}` is always already known. This is
//!   the exponential family, and it costs a single pass with no `g` jet at all.
//! - **Paired**: `sin`/`cos` and `sinh`/`cosh` are each other's derivatives, so
//!   one pass produces both.
//!
//! In every case the **primal is computed by the inner vector's policy math**,
//! never by the recurrence, so `c[0]` keeps the accuracy of Thermite's tuned
//! kernels and only the higher coefficients come from the recurrence.

use thermite::math::policy::Policy;
use thermite::math::specialized::{
    SpecializedCoreMath, SpecializedRealMath, SpecializedSpatialMath, SpecializedTranscendentalMath,
};
use thermite::math::{FloatConsts, PrimalProjection, RealMathWithPolicy};
use thermite::prelude::*;

use crate::TaylorJet;
use crate::common::{
    all_components_zero, power_pole, recip_odd_factorials, recip_odds, sech_squared, splat_int, splat_recip_int,
    unit_scale,
};
use crate::taylor::vector::JetFloatVector;

/// Inner vector requirements for the jet math library: a real float vector with
/// the full policy-aware math suite and float constants.
pub trait JetMathVector: JetFloatVector + RealMathWithPolicy + FloatConsts {}
impl<V> JetMathVector for V where V: JetFloatVector + RealMathWithPolicy + FloatConsts {}

#[thermite::no_panic_all]
impl<V: JetMathVector, const C: usize> PrimalProjection for TaylorJet<V, C> {
    // A constant jet's higher coefficients are identically zero, so tables and
    // cached coefficients live in the inner vector's primal, recursively.
    type Primal = V::Primal;

    #[inline(always)]
    fn from_primal(p: Self::Primal) -> Self {
        Self::constant(V::from_primal(p))
    }

    #[inline(always)]
    fn to_primal(self) -> Self::Primal {
        self.c[0].to_primal()
    }
}

// =====================================================================================
// Trait impls
// =====================================================================================

#[thermite::no_panic_all]
impl<V: JetMathVector, const C: usize> SpecializedCoreMath<TaylorJet<V::Element, C>> for TaylorJet<V, C> {
    /// Composed from the two exact recurrences in the parent module.
    #[inline(always)]
    fn inverse_sqrt<P: Policy>(self) -> Self {
        TaylorJet::recip(TaylorJet::sqrt(self))
    }

    /// One Horner step against an unaugmented addend: `self * m + a`.
    ///
    /// Written this way for a measured reason. The default lifts `a` into
    /// `[a, 0, ..., 0]` and runs the general jet FMA, whose loaded seeds put
    /// every output row live at once and spill the accumulation (see
    /// `jet_fma!` in `taylor/vector.rs`). Running the plain zero-seeded
    /// convolution and then redoing just `c[0]` (whose sum has a single
    /// term, so the redo is exactly one fused multiply-add) keeps the whole
    /// operation at the FMA-port floor, the same cost as a bare multiply and
    /// well below the lifted form or the general jet FMA. The convolution's own `c[0]` is
    /// dead-coded, and the primal stays single-rounded.
    #[inline(always)]
    fn mul_add_primal<P: Policy>(self, m: Self, a: Self::Primal) -> Self {
        let mut out = self * m;
        out.c[0] = self.c[0].mul_adde(m.c[0], V::from_primal(a));
        out
    }

    /// `-(self * m) + a`, the negated twin of
    /// [`mul_add_primal`](Self::mul_add_primal).
    ///
    /// Spelled as the fnma convolution rather than `-(self * m)`: negating a
    /// jet after the fact pays `C` sign flips and their register traffic, while
    /// this form stays at the same FMA-port floor as the positive twin. The two are
    /// bit-equal because IEEE negation is exact, so it distributes over an
    /// FMA chain term by term: `-(fma chain) == fnma chain`.
    #[inline(always)]
    fn nmul_add_primal<P: Policy>(self, m: Self, a: Self::Primal) -> Self {
        let mut out = Self::ZERO;
        let mut i = 0;
        while i < C {
            let s = self.c[i];
            let mut j = 0;
            while j < C - i {
                out.c[i + j] = s.nmul_adde(m.c[j], out.c[i + j]);
                j += 1;
            }
            i += 1;
        }
        out.c[0] = self.c[0].nmul_adde(m.c[0], V::from_primal(a));
        out
    }
}

#[thermite::no_panic_all]
#[rustfmt::skip]
impl<V: JetMathVector, const C: usize> SpecializedTranscendentalMath<TaylorJet<V::Element, C>> for TaylorJet<V, C> {
    #[inline(always)]
    fn sin_cos<P: Policy>(self) -> (Self, Self) { sin_cos_jet::<V, P, C>(self) }

    #[inline(always)]
    fn sinh_cosh<P: Policy>(self) -> (Self, Self) { sinh_cosh_jet::<V, P, C>(self) }

    #[inline(always)]
    fn tanh<P: Policy>(self) -> Self {
        tanh_jet::<V, P, C>(self)
    }

    // --- inverse trig and hyperbolic: general rule, g built from exact pieces ---

    /// `g = 1 / sqrt(1 - u^2)`
    #[inline(always)]
    fn asin<P: Policy>(self) -> Self {
        let g = TaylorJet::recip(TaylorJet::sqrt(Self::one() - self * self));
        compose(self, self.c[0].asin_p::<P>(), g)
    }

    /// `g = -1 / sqrt(1 - u^2)`
    #[inline(always)]
    fn acos<P: Policy>(self) -> Self {
        let g = -TaylorJet::recip(TaylorJet::sqrt(Self::one() - self * self));
        compose(self, self.c[0].acos_p::<P>(), g)
    }

    /// `g = 1 / (1 + u^2)`
    #[inline(always)]
    fn atan<P: Policy>(self) -> Self {
        let g = TaylorJet::recip(self * self + Self::one());
        compose(self, self.c[0].atan_p::<P>(), g)
    }

    /// `g = 1 / sqrt(u^2 + 1)`
    #[inline(always)]
    fn asinh<P: Policy>(self) -> Self {
        let g = TaylorJet::recip(TaylorJet::sqrt(self * self + Self::one()));
        compose(self, self.c[0].asinh_p::<P>(), g)
    }

    /// `g = 1 / sqrt(u^2 - 1)`
    #[inline(always)]
    fn acosh<P: Policy>(self) -> Self {
        let g = TaylorJet::recip(TaylorJet::sqrt(self * self - Self::one()));
        compose(self, self.c[0].acosh_p::<P>(), g)
    }

    #[inline(always)]
    fn atanh<P: Policy>(self) -> Self { atanh_jet::<V, P, C>(self) }

    // --- exponential family: one self-referential pass, differing only in scale ---

    #[inline(always)]
    fn exp<P: Policy>(self) -> Self { exp_jet::<V, P, C>(self) }

    /// `exph(x) = 0.5 e^x`, whose derivative is itself.
    #[inline(always)]
    fn exph<P: Policy>(self) -> Self {
        compose_exp(self, self.c[0].exph_p::<P>(), V::ONE)
    }

    #[inline(always)]
    fn exp2<P: Policy>(self) -> Self {
        compose_exp(self, self.c[0].exp2_p::<P>(), V::LN_2)
    }

    #[inline(always)]
    fn exp10<P: Policy>(self) -> Self {
        compose_exp(self, self.c[0].exp10_p::<P>(), V::LN_10)
    }

    // The _m1 variants share every coefficient above c[0] with their siblings
    // (subtracting a constant only moves the primal), so the recurrence runs on
    // the sibling and only the primal takes the cancellation-safe kernel.
    #[inline(always)]
    fn exp_m1<P: Policy>(self) -> Self {
        respin_primal(exp_jet::<V, P, C>(self), self.c[0].exp_m1_p::<P>())
    }

    #[inline(always)]
    fn exp2_m1<P: Policy>(self) -> Self {
        let e = compose_exp(self, self.c[0].exp2_p::<P>(), V::LN_2);
        respin_primal(e, self.c[0].exp2_m1_p::<P>())
    }

    #[inline(always)]
    fn exp10_m1<P: Policy>(self) -> Self {
        let e = compose_exp(self, self.c[0].exp10_p::<P>(), V::LN_10);
        respin_primal(e, self.c[0].exp10_m1_p::<P>())
    }

    // --- logarithms ---

    #[inline(always)]
    fn ln<P: Policy>(self) -> Self { ln_jet::<V, P, C>(self, self.c[0].ln_p::<P>()) }

    /// `g = 1 / (1 + u)`
    #[inline(always)]
    fn ln_1p<P: Policy>(self) -> Self {
        let g = TaylorJet::recip(self + Self::one());
        compose(self, self.c[0].ln_1p_p::<P>(), g)
    }

    // log_b(u) = ln(u) / ln(b): the higher coefficients are just scaled, so only
    // the primal needs the dedicated kernel.
    #[inline(always)]
    fn log2<P: Policy>(self) -> Self {
        let l = ln_jet::<V, P, C>(self, self.c[0].ln_p::<P>()) * Self::constant(V::LOG2_E);
        respin_primal(l, self.c[0].log2_p::<P>())
    }

    #[inline(always)]
    fn log10<P: Policy>(self) -> Self {
        let l = ln_jet::<V, P, C>(self, self.c[0].ln_p::<P>()) * Self::constant(V::LOG10_E);
        respin_primal(l, self.c[0].log10_p::<P>())
    }

    #[inline(always)]
    fn log_n_n<P: Policy, const M: usize>(self) -> Self {
        let inv_ln_n = splat_int::<V>(M).ln_p::<P>().approx_reciprocal_p::<P>();
        let l = ln_jet::<V, P, C>(self, self.c[0].ln_p::<P>()) * Self::constant(inv_ln_n);
        respin_primal(l, self.c[0].log_n_n_p::<P, M>())
    }

    #[inline(always)]
    fn log_n<P: Policy>(self, n: u32) -> Self {
        let inv_ln_n = splat_int::<V>(n as usize).ln_p::<P>().approx_reciprocal_p::<P>();
        let l = ln_jet::<V, P, C>(self, self.c[0].ln_p::<P>()) * Self::constant(inv_ln_n);
        respin_primal(l, self.c[0].log_n_p::<P>(n))
    }

    // --- powers ---

    /// A constant exponent runs its own recurrence, which needs no logarithm and so covers
    /// zero and negative bases. Otherwise `u^e = exp(e * ln u)`, an exact jet identity. The
    /// primal takes the dedicated kernel either way.
    #[inline(always)]
    fn powf<P: Policy>(self, e: Self) -> Self {
        let mut e_is_constant = true;
        let mut k = 1;
        while k < C {
            e_is_constant &= all_components_zero(e.c[k]);
            k += 1;
        }
        if e_is_constant {
            return powf_const_jet(self, e.c[0], self.c[0].powf_p::<P>(e.c[0]));
        }

        let y = exp_jet::<V, P, C>(e * ln_jet::<V, P, C>(self, self.c[0].ln_p::<P>()));
        respin_primal(y, self.c[0].powf_p::<P>(e.c[0]))
    }

    /// `u^(1/3) = exp(ln(u)/3)`, seeded with the dedicated `cbrt` primal so the
    /// recurrence inherits its accuracy.
    #[inline(always)]
    fn cbrt<P: Policy>(self) -> Self {
        // The log's own primal is never read. Zero, so that the NaN of a negative base does not
        // spread through the product.
        let scaled = ln_jet::<V, P, C>(self, V::VAL_ZERO) * Self::constant(splat_recip_int::<V>(3));
        compose_exp(scaled, self.c[0].cbrt_p::<P>(), V::ONE)
    }

    // --- removable-singularity family ---
    //
    // Each is h(u)/u with a finite limit at the origin, where the jet quotient is
    // unstable. Each therefore blends a Maclaurin series in u^2 into the lanes
    // near zero (see the machinery above for the thresholds, term counts and the
    // measurements behind them). Verified against 60-digit references at x = 0,
    // 1e-8 and 1e-4 by tests/math.rs.
    //
    // The primal always comes from the dedicated kernel, which beats both the
    // quotient and the series on the value itself.

    #[inline(always)]
    fn sinc<P: Policy>(self) -> Self {
        let (s, _) = sin_cos_jet::<V, P, C>(self);
        let q = respin_primal(s / self, self.c[0].sinc_p::<P>());
        let out = blend_near_origin(self, q, V::ONE, recip_odd_factorials::<V, 15>(true));
        // The dedicated kernel beats both paths on the value itself.
        respin_primal(out, self.c[0].sinc_p::<P>())
    }

    #[inline(always)]
    fn sinhc<P: Policy>(self) -> Self {
        let (s, _) = sinh_cosh_jet::<V, P, C>(self);
        let q = respin_primal(s / self, self.c[0].sinhc_p::<P>());
        let out = blend_near_origin(self, q, V::ONE, recip_odd_factorials::<V, 15>(false));
        respin_primal(out, self.c[0].sinhc_p::<P>())
    }

    #[inline(always)]
    fn atanhc<P: Policy>(self) -> Self {
        let q = respin_primal(atanh_jet::<V, P, C>(self) / self, self.c[0].atanhc_p::<P>());
        let out = blend_near_origin(self, q, V::HALF, recip_odds::<V, 52>());
        respin_primal(out, self.c[0].atanhc_p::<P>())
    }

    /// Derivative `1 / (e^x - 1)`, taken as `e^-x / (1 - e^-x)` so that a large `x` does not
    /// overflow, with the denominator's primal from `exp_m1` to avoid cancellation near the
    /// origin.
    #[inline(always)]
    fn ln1m_expnx_ext<P: Policy>(self, lnx: Self) -> Self {
        let n = exp_jet::<V, P, C>(-self);
        let g = n / respin_primal(-n, -(-self.c[0]).exp_m1_p::<P>());
        compose(self, self.c[0].ln1m_expnx_ext_p::<P>(lnx.c[0]), g)
    }
}

#[thermite::no_panic_all]
#[rustfmt::skip]
impl<V: JetMathVector, const C: usize> SpecializedSpatialMath<TaylorJet<V::Element, C>> for TaylorJet<V, C> {
    #[inline(always)]
    fn l1_norm<P: Policy>(self) -> Self { <Self as SignedVector>::abs(self) }

    #[inline(always)]
    fn l2_norm_squared<P: Policy>(self) -> Self { self * self }

    // The default is sqrt(self^2), which for a jet is a full square plus a full
    // sqrt recurrence and is non-finite at the origin. In one dimension the L2
    // norm is just |x|.
    #[inline(always)]
    fn l2_norm<P: Policy>(self) -> Self { <Self as SignedVector>::abs(self) }
}

#[thermite::no_panic_all]
impl<V: JetMathVector, const C: usize> SpecializedRealMath<TaylorJet<V::Element, C>> for TaylorJet<V, C> {
    /// `atan2` is binary, so the `g(u) * u'` shape does not apply. Its derivative
    /// is known directly as a jet, `dz/dt = (x y' - y x') / (x^2 + y^2)`, so
    /// build that and integrate it.
    #[inline(always)]
    fn atan2<P: Policy>(self, x: Self) -> Self {
        // Scaling both operands alike leaves the quotient unchanged, and keeps the squares in
        // range where the derivative still is.
        let s = unit_scale(self.c[0], x.c[0]);
        let (mut ys, mut xs) = (self, x);
        let mut k = 0;
        while k < C {
            ys.c[k] = ys.c[k] * s;
            xs.c[k] = xs.c[k] * s;
            k += 1;
        }

        let (dy, dx) = (deriv_jet(ys), deriv_jet(xs));
        let q = (xs * dy - ys * dx) / (ys * ys + xs * xs);
        integrate(q, self.c[0].atan2_p::<P>(x.c[0]))
    }
}
// =====================================================================================
// Recurrence machinery
// =====================================================================================

/// `w[i] = i * u_i`, the coefficients of `u'` shifted up by one.
///
/// Hoisted out of the `k` loop because every output coefficient reads all of it.
#[inline(always)]
#[thermite::no_panic]
fn weights<V: JetMathVector, const C: usize>(u: &TaylorJet<V, C>) -> [V; C] {
    let mut w = [V::VAL_ZERO; C];
    let mut i = 1;
    while i < C {
        w[i] = splat_int::<V>(i) * u.c[i];
        i += 1;
    }
    w
}

/// The general composition rule: `y = f(u)`, given the primal `y0 = f(u_0)` and
/// the jet `g` of `f'(u)`.
///
/// `y_k = (1/k) sum_{i=1..k} i u_i g_{k-i}`
#[inline(always)]
#[thermite::no_panic]
pub fn compose<V: JetMathVector, const C: usize>(u: TaylorJet<V, C>, y0: V, g: TaylorJet<V, C>) -> TaylorJet<V, C> {
    let w = weights(&u);
    let mut out = TaylorJet::ZERO;
    out.c[0] = y0;
    let mut k = 1;
    while k < C {
        let mut acc = V::VAL_ZERO;
        let mut i = 1;
        while i <= k {
            acc = w[i].mul_adde(g.c[k - i], acc);
            i += 1;
        }
        out.c[k] = acc * splat_recip_int::<V>(k);
        k += 1;
    }
    out
}

/// The self-referential rule for `y' = scale * y * u'`: the exponential family.
///
/// `y_k = (scale/k) sum_{i=1..k} i u_i y_{k-i}`. Legal because every `y_{k-i}` on
/// the right has a strictly lower index than `y_k`, so one forward pass suffices
/// and no separate `g` jet is needed.
#[inline(always)]
#[thermite::no_panic]
pub fn compose_exp<V: JetMathVector, const C: usize>(u: TaylorJet<V, C>, y0: V, scale: V) -> TaylorJet<V, C> {
    let w = weights(&u);
    let mut out = TaylorJet::ZERO;
    out.c[0] = y0;
    let mut k = 1;
    while k < C {
        let mut acc = V::VAL_ZERO;
        let mut i = 1;
        while i <= k {
            acc = w[i].mul_adde(out.c[k - i], acc);
            i += 1;
        }
        out.c[k] = acc * (scale * splat_recip_int::<V>(k));
        k += 1;
    }
    out
}

/// `tanh(u)` from `y' = g u'` with `g = 1 - y^2`, whose own coefficients follow `y`'s by one
/// step: `g_k = -sum_{i=0..k} y_i y_{k-i}`. Only bounded quantities appear, where the
/// quotient `sinh / cosh` overflows.
#[inline(always)]
#[thermite::no_panic]
fn tanh_jet<V: JetMathVector, P: Policy, const C: usize>(u: TaylorJet<V, C>) -> TaylorJet<V, C> {
    let w = weights(&u);
    let mut g = TaylorJet::<V, C>::constant(sech_squared::<V, P>(u.c[0]));
    let mut out = TaylorJet::constant(u.c[0].tanh_p::<P>());
    let mut k = 1;
    while k < C {
        let mut acc = V::VAL_ZERO;
        let mut i = 1;
        while i <= k {
            acc = w[i].mul_adde(g.c[k - i], acc);
            i += 1;
        }
        out.c[k] = acc * splat_recip_int::<V>(k);

        let mut acc = V::VAL_ZERO;
        let mut i = 0;
        while i <= k {
            acc = out.c[i].nmul_adde(out.c[k - i], acc);
            i += 1;
        }
        g.c[k] = acc;
        k += 1;
    }
    out
}

/// `u^e` for a constant `e`, given the primal `y0`.
///
/// From `u y' = e u' y`: `k u_0 y_k = sum_{j=1..k} (e j - (k - j)) u_j y_{k-j}`. That divides
/// by `u_0`, so the lanes at a zero base are filled from the power itself: the product
/// `u^n` where `e = n` is an order the jet tracks, and [`power_pole`] elsewhere.
#[inline(always)]
#[thermite::no_panic]
fn powf_const_jet<V: JetMathVector, const C: usize>(u: TaylorJet<V, C>, e: V, y0: V) -> TaylorJet<V, C> {
    let inv_u0 = V::ONE / u.c[0];
    let mut out = TaylorJet::constant(y0);
    let mut k = 1;
    while k < C {
        let mut acc = V::VAL_ZERO;
        let mut j = 1;
        while j <= k {
            let f = e.mul_sube(splat_int::<V>(j), splat_int::<V>(k - j));
            acc = (f * u.c[j]).mul_adde(out.c[k - j], acc);
            j += 1;
        }
        out.c[k] = acc * (inv_u0 * splat_recip_int::<V>(k));
        k += 1;
    }

    let zero = u.c[0].is_zero();
    if thermite::unlikely(zero.any()) {
        let mut at_zero = TaylorJet::constant(y0);
        let mut s = V::ONE;
        let mut k = 1;
        while k < C {
            s = s * (e - splat_int::<V>(k - 1)) * u.c[1];
            at_zero.c[k] = power_pole(e, k, s);
            k += 1;
        }

        let mut p = TaylorJet::one();
        let mut n = 0;
        while n < C {
            at_zero = e.cmp_eq(splat_int::<V>(n)).select(p, at_zero);
            p *= u;
            n += 1;
        }

        out = respin_primal(zero.select(at_zero, out), y0);
    }
    out
}

/// `ln(u)`, in one pass and without forming `1/u` as a jet.
///
/// From `u' = y' u`: `k u_k = sum_{j=1..k} j y_j u_{k-j}`. Splitting off the
/// `j = k` term leaves
/// `y_k = (u_k - (1/k) sum_{j=1..k-1} j y_j u_{k-j}) / u_0`.
#[inline(always)]
#[thermite::no_panic]
fn ln_jet<V: JetMathVector, P: Policy, const C: usize>(u: TaylorJet<V, C>, y0: V) -> TaylorJet<V, C> {
    let inv_u0 = u.c[0].approx_reciprocal_p::<P>();
    let mut out = TaylorJet::ZERO;
    out.c[0] = y0;
    let mut k = 1;
    while k < C {
        let mut acc = V::VAL_ZERO;
        let mut j = 1;
        while j < k {
            acc = (splat_int::<V>(j) * out.c[j]).mul_adde(u.c[k - j], acc);
            j += 1;
        }
        out.c[k] = acc.nmul_adde(splat_recip_int::<V>(k), u.c[k]) * inv_u0;
        k += 1;
    }
    out
}

/// Replaces only the primal. The `_m1` and `log_b` families share every
/// coefficient above `c[0]` with a sibling function, so the recurrence runs once
/// on the sibling and the primal is recomputed with the accurate kernel.
#[inline(always)]
#[thermite::no_panic]
fn respin_primal<V: JetMathVector, const C: usize>(mut j: TaylorJet<V, C>, primal: V) -> TaylorJet<V, C> {
    j.c[0] = primal;
    j
}

/// `d[m] = (m+1) * u_{m+1}`: the jet of `du/dt`, truncated at `C`.
#[inline(always)]
#[thermite::no_panic]
fn deriv_jet<V: JetMathVector, const C: usize>(u: TaylorJet<V, C>) -> TaylorJet<V, C> {
    let mut out = TaylorJet::ZERO;
    let mut m = 0;
    while m + 1 < C {
        out.c[m] = splat_int::<V>(m + 1) * u.c[m + 1];
        m += 1;
    }
    out
}

/// The inverse of [`deriv_jet`]: given the jet `q` of `dz/dt` and the primal
/// `z0`, recovers `z` via `z_k = q_{k-1} / k`.
///
/// Used where the derivative is known as a jet but is not of the form
/// `g(u) * u'` for a single `u`, i.e. a binary function such as `atan2`.
#[inline(always)]
#[thermite::no_panic]
fn integrate<V: JetMathVector, const C: usize>(q: TaylorJet<V, C>, z0: V) -> TaylorJet<V, C> {
    let mut out = TaylorJet::ZERO;
    out.c[0] = z0;
    let mut k = 1;
    while k < C {
        out.c[k] = q.c[k - 1] * splat_recip_int::<V>(k);
        k += 1;
    }
    out
}

// The trait methods below delegate to these free functions rather than calling
// `Self::exp` and friends. Those names are ambiguous inside the impl, because the
// blanket `TranscendentalMath` impl re-exports every one of them.

#[inline(always)]
#[thermite::no_panic]
fn exp_jet<V: JetMathVector, P: Policy, const C: usize>(u: TaylorJet<V, C>) -> TaylorJet<V, C> {
    compose_exp(u, u.c[0].exp_p::<P>(), V::ONE)
}

#[inline(always)]
#[thermite::no_panic]
fn sin_cos_jet<V: JetMathVector, P: Policy, const C: usize>(u: TaylorJet<V, C>) -> (TaylorJet<V, C>, TaylorJet<V, C>) {
    let (s0, c0) = u.c[0].sin_cos_p::<P>();
    let w = weights(&u);
    let (mut s, mut c) = (TaylorJet::ZERO, TaylorJet::ZERO);
    s.c[0] = s0;
    c.c[0] = c0;
    let mut k = 1;
    while k < C {
        let (mut sa, mut ca) = (V::VAL_ZERO, V::VAL_ZERO);
        let mut i = 1;
        while i <= k {
            sa = w[i].mul_adde(c.c[k - i], sa);
            ca = w[i].nmul_adde(s.c[k - i], ca);
            i += 1;
        }
        let inv = splat_recip_int::<V>(k);
        s.c[k] = sa * inv;
        c.c[k] = ca * inv;
        k += 1;
    }
    (s, c)
}

#[inline(always)]
#[thermite::no_panic]
fn sinh_cosh_jet<V: JetMathVector, P: Policy, const C: usize>(
    u: TaylorJet<V, C>,
) -> (TaylorJet<V, C>, TaylorJet<V, C>) {
    let (s0, c0) = u.c[0].sinh_cosh_p::<P>();
    let w = weights(&u);
    let (mut s, mut c) = (TaylorJet::ZERO, TaylorJet::ZERO);
    s.c[0] = s0;
    c.c[0] = c0;
    let mut k = 1;
    while k < C {
        let (mut sa, mut ca) = (V::VAL_ZERO, V::VAL_ZERO);
        let mut i = 1;
        while i <= k {
            sa = w[i].mul_adde(c.c[k - i], sa);
            ca = w[i].mul_adde(s.c[k - i], ca);
            i += 1;
        }
        let inv = splat_recip_int::<V>(k);
        s.c[k] = sa * inv;
        c.c[k] = ca * inv;
        k += 1;
    }
    (s, c)
}

/// `atanh(u)`, shared by `atanh` and `atanhc`. `g = 1 / (1 - u^2)`.
#[inline(always)]
#[thermite::no_panic]
fn atanh_jet<V: JetMathVector, P: Policy, const C: usize>(u: TaylorJet<V, C>) -> TaylorJet<V, C> {
    let g = TaylorJet::recip(TaylorJet::one() - u * u);
    compose(u, u.c[0].atanh_p::<P>(), g)
}

// =====================================================================================
// Removable-singularity series paths
// =====================================================================================
//
// sinc/sinhc/atanhc are h(u)/u with a finite limit at the origin. Computing them
// as a jet quotient is catastrophically unstable there: a seeded variable is
// `[x, 1, 0, ...]`, so the division recurrence degenerates to
// `q_k = (a_k - q_{k-1}) / x`, a forward recurrence in the unstable direction
// that loses roughly one factor of `eps/x` per order. Measured at C = 5,
// x = 1e-8 the quotient returns -0.5 for an order-2 coefficient whose true value
// is -1/6, and -3.3e15 for one whose true value is 1/120: finite, plausible, and
// wrong.
//
// Below a threshold we evaluate the truncated Maclaurin series in `u^2` with jet
// arithmetic instead. Evaluating a polynomial at a seeded jet yields exactly
// `c_k = P^(k)(x)/k!`, so the requirement is that `P` track `f` AND its first
// C-1 derivatives across the interval. Thresholds and term counts were chosen by
// measuring exactly that against 60-digit references.
//
//   sinc, sinhc   |x| <= 1.0   15 terms   worst derivative error 2.7e-19
//   atanhc        |x| <= 0.5   52 terms   worst derivative error 3.5e-18
//
// The series runs only when some lane actually needs it, so the ordinary path
// keeps quotient cost.

/// Evaluates `sum_{m<N} coef[m] * (u^2)^m` by Horner, in jet arithmetic.
///
/// Adding a constant only touches the primal, so the per-term cost is one
/// truncated convolution.
#[inline(always)]
#[thermite::no_panic]
fn even_series<V: JetMathVector, const C: usize, const N: usize>(u2: TaylorJet<V, C>, coef: [V; N]) -> TaylorJet<V, C> {
    let mut acc = TaylorJet::constant(coef[N - 1]);
    let mut m = N - 1;
    while m > 0 {
        m -= 1;
        acc *= u2;
        acc.c[0] += coef[m];
    }
    acc
}

/// Selects the stable series result into the lanes whose primal is within
/// `threshold` of the origin, leaving the quotient result elsewhere.
///
/// `quotient` is passed as a closure so it is only built once, and the series is
/// skipped entirely when no lane is near zero.
#[inline(always)]
#[thermite::no_panic]
fn blend_near_origin<V: JetMathVector, const C: usize, const N: usize>(
    u: TaylorJet<V, C>,
    quotient: TaylorJet<V, C>,
    threshold: V,
    coef: [V; N],
) -> TaylorJet<V, C> {
    let near = <V as SignedVector>::abs(u.c[0]).cmp_le(threshold);
    if !near.any() {
        return quotient;
    }
    let series = even_series(u * u, coef);
    near.select(series, quotient)
}
