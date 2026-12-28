//! Transcendental math for [`DiagonalJet`] via per-column Taylor-mode
//! recurrences.
//!
//! This implements Thermite's `Specialized*Math` traits, so the blanket impls in
//! `thermite::math` give diagonal jets the full [`CoreMath`](thermite::math::CoreMath) /
//! [`TranscendentalMath`](thermite::math::TranscendentalMath) /
//! [`SpatialMath`](thermite::math::SpatialMath) /
//! [`RealMath`](thermite::math::RealMath) API (and the `_p` policy variants) for
//! free. Non-primitives (`tan`, `powi`, `lerp`, `smoothstep`, ...) come from the
//! trait defaults, which compose out of jet arithmetic and are therefore
//! differentiated to full order automatically.
//!
//! # The whole design in one line
//!
//! Every recurrence here is [`TaylorJet`](crate::TaylorJet)'s recurrence run
//! independently down each column `[value, deriv[0][i], ..., deriv[K-1][i]]`,
//! with the shared primal computed once. See `crate::taylor::math` for the
//! derivations. Only the loop nest changes.
//!
//! As everywhere else in this type, **mixed partials are never produced**. A
//! univariate recurrence along `x_i` reads only `x_i`'s own column, which is
//! exactly what is stored.
//!
//! In every case the **primal is computed by the inner vector's policy math**,
//! never by the recurrence, so the value keeps the accuracy of Thermite's tuned
//! kernels and only the derivatives come from the recurrence.

use thermite::math::PrimalProjection;
use thermite::math::policy::Policy;
use thermite::math::specialized::{
    SpecializedCoreMath, SpecializedRealMath, SpecializedSpatialMath, SpecializedTranscendentalMath,
};
use thermite::prelude::*;

use crate::JetMathVector;
use crate::common::{
    all_components_zero, power_pole, recip_odd_factorials, recip_odds, sech_squared, splat_int, splat_recip_int,
    unit_scale,
};
use crate::diagonal::DiagonalJet;

#[thermite::no_panic_all]
impl<V: JetMathVector, const K: usize, const N: usize> PrimalProjection for DiagonalJet<V, K, N> {
    // A constant jet's derivative table is identically zero, so tables and
    // cached coefficients live in the inner vector's primal, recursively.
    type Primal = V::Primal;

    #[inline(always)]
    fn from_primal(p: Self::Primal) -> Self {
        Self::constant(V::from_primal(p))
    }

    #[inline(always)]
    fn to_primal(self) -> Self::Primal {
        self.value.to_primal()
    }
}

// =====================================================================================
// Trait impls
// =====================================================================================

#[thermite::no_panic_all]
impl<V: JetMathVector, const K: usize, const N: usize> SpecializedCoreMath<DiagonalJet<V::Element, K, N>>
    for DiagonalJet<V, K, N>
{
    /// Composed from the two exact recurrences in the parent module.
    #[inline(always)]
    fn inverse_sqrt<P: Policy>(self) -> Self {
        DiagonalJet::recip(DiagonalJet::sqrt(self))
    }
}

#[thermite::no_panic_all]
#[rustfmt::skip]
impl<V: JetMathVector, const K: usize, const N: usize> SpecializedTranscendentalMath<DiagonalJet<V::Element, K, N>>
    for DiagonalJet<V, K, N>
{
    #[inline(always)]
    fn sin_cos<P: Policy>(self) -> (Self, Self) { sin_cos_jet::<V, P, K, N>(self) }

    #[inline(always)]
    fn sinh_cosh<P: Policy>(self) -> (Self, Self) { sinh_cosh_jet::<V, P, K, N>(self) }

    #[inline(always)]
    fn tanh<P: Policy>(self) -> Self {
        tanh_jet::<V, P, K, N>(self)
    }

    // --- inverse trig and hyperbolic: general rule, g built from exact pieces ---

    /// `g = 1 / sqrt(1 - u^2)`
    #[inline(always)]
    fn asin<P: Policy>(self) -> Self {
        let g = DiagonalJet::recip(DiagonalJet::sqrt(Self::one() - self * self));
        compose(self, self.value.asin_p::<P>(), g)
    }

    /// `g = -1 / sqrt(1 - u^2)`
    #[inline(always)]
    fn acos<P: Policy>(self) -> Self {
        let g = -DiagonalJet::recip(DiagonalJet::sqrt(Self::one() - self * self));
        compose(self, self.value.acos_p::<P>(), g)
    }

    /// `g = 1 / (1 + u^2)`
    #[inline(always)]
    fn atan<P: Policy>(self) -> Self {
        let g = DiagonalJet::recip(self * self + Self::one());
        compose(self, self.value.atan_p::<P>(), g)
    }

    /// `g = 1 / sqrt(u^2 + 1)`
    #[inline(always)]
    fn asinh<P: Policy>(self) -> Self {
        let g = DiagonalJet::recip(DiagonalJet::sqrt(self * self + Self::one()));
        compose(self, self.value.asinh_p::<P>(), g)
    }

    /// `g = 1 / sqrt(u^2 - 1)`
    #[inline(always)]
    fn acosh<P: Policy>(self) -> Self {
        let g = DiagonalJet::recip(DiagonalJet::sqrt(self * self - Self::one()));
        compose(self, self.value.acosh_p::<P>(), g)
    }

    #[inline(always)]
    fn atanh<P: Policy>(self) -> Self { atanh_jet::<V, P, K, N>(self) }

    // --- exponential family: one self-referential pass, differing only in scale ---

    #[inline(always)]
    fn exp<P: Policy>(self) -> Self { exp_jet::<V, P, K, N>(self) }

    /// `exph(x) = 0.5 e^x`, whose derivative is itself.
    #[inline(always)]
    fn exph<P: Policy>(self) -> Self {
        compose_exp(self, self.value.exph_p::<P>(), V::ONE)
    }

    #[inline(always)]
    fn exp2<P: Policy>(self) -> Self {
        compose_exp(self, self.value.exp2_p::<P>(), V::LN_2)
    }

    #[inline(always)]
    fn exp10<P: Policy>(self) -> Self {
        compose_exp(self, self.value.exp10_p::<P>(), V::LN_10)
    }

    // The _m1 variants share every derivative with their siblings (subtracting a
    // constant only moves the primal), so the recurrence runs on the sibling and
    // only the primal takes the cancellation-safe kernel.
    #[inline(always)]
    fn exp_m1<P: Policy>(self) -> Self {
        respin_primal(exp_jet::<V, P, K, N>(self), self.value.exp_m1_p::<P>())
    }

    #[inline(always)]
    fn exp2_m1<P: Policy>(self) -> Self {
        let e = compose_exp(self, self.value.exp2_p::<P>(), V::LN_2);
        respin_primal(e, self.value.exp2_m1_p::<P>())
    }

    #[inline(always)]
    fn exp10_m1<P: Policy>(self) -> Self {
        let e = compose_exp(self, self.value.exp10_p::<P>(), V::LN_10);
        respin_primal(e, self.value.exp10_m1_p::<P>())
    }

    // --- logarithms ---

    #[inline(always)]
    fn ln<P: Policy>(self) -> Self { ln_jet::<V, P, K, N>(self, self.value.ln_p::<P>()) }

    /// `g = 1 / (1 + u)`
    #[inline(always)]
    fn ln_1p<P: Policy>(self) -> Self {
        let g = DiagonalJet::recip(self + Self::one());
        compose(self, self.value.ln_1p_p::<P>(), g)
    }

    // log_b(u) = ln(u) / ln(b): the derivatives are just scaled, so only the
    // primal needs the dedicated kernel.
    #[inline(always)]
    fn log2<P: Policy>(self) -> Self {
        let l = ln_jet::<V, P, K, N>(self, self.value.ln_p::<P>()) * Self::constant(V::LOG2_E);
        respin_primal(l, self.value.log2_p::<P>())
    }

    #[inline(always)]
    fn log10<P: Policy>(self) -> Self {
        let l = ln_jet::<V, P, K, N>(self, self.value.ln_p::<P>()) * Self::constant(V::LOG10_E);
        respin_primal(l, self.value.log10_p::<P>())
    }

    #[inline(always)]
    fn log_n_n<P: Policy, const M: usize>(self) -> Self {
        let inv_ln_n = splat_int::<V>(M).ln_p::<P>().approx_reciprocal_p::<P>();
        let l = ln_jet::<V, P, K, N>(self, self.value.ln_p::<P>()) * Self::constant(inv_ln_n);
        respin_primal(l, self.value.log_n_n_p::<P, M>())
    }

    #[inline(always)]
    fn log_n<P: Policy>(self, n: u32) -> Self {
        let inv_ln_n = splat_int::<V>(n as usize).ln_p::<P>().approx_reciprocal_p::<P>();
        let l = ln_jet::<V, P, K, N>(self, self.value.ln_p::<P>()) * Self::constant(inv_ln_n);
        respin_primal(l, self.value.log_n_p::<P>(n))
    }

    // --- powers ---

    /// A constant exponent runs its own recurrence, which needs no logarithm and so covers
    /// zero and negative bases. Otherwise `u^e = exp(e * ln u)`, an exact jet identity. The
    /// primal takes the dedicated kernel either way.
    #[inline(always)]
    fn powf<P: Policy>(self, e: Self) -> Self {
        let mut e_is_constant = true;
        let mut k = 0;
        while k < K {
            let mut i = 0;
            while i < N {
                e_is_constant &= all_components_zero(e.deriv[k][i]);
                i += 1;
            }
            k += 1;
        }
        if e_is_constant {
            return powf_const_jet(self, e.value, self.value.powf_p::<P>(e.value));
        }

        let y = exp_jet::<V, P, K, N>(e * ln_jet::<V, P, K, N>(self, self.value.ln_p::<P>()));
        respin_primal(y, self.value.powf_p::<P>(e.value))
    }

    /// `u^(1/3) = exp(ln(u)/3)`, seeded with the dedicated `cbrt` primal so the
    /// recurrence inherits its accuracy.
    #[inline(always)]
    fn cbrt<P: Policy>(self) -> Self {
        // The log's own primal is never read. Zero, so that the NaN of a negative base does not
        // spread through the product.
        let scaled = ln_jet::<V, P, K, N>(self, V::VAL_ZERO) * Self::constant(splat_recip_int::<V>(3));
        compose_exp(scaled, self.value.cbrt_p::<P>(), V::ONE)
    }

    // --- removable-singularity family ---
    //
    // Each is h(u)/u with a finite limit at the origin, where the jet quotient is
    // unstable. Each therefore blends a Maclaurin series in u^2 into the lanes
    // near zero (see the machinery above for the thresholds and term counts).
    //
    // The primal always comes from the dedicated kernel, which beats both the
    // quotient and the series on the value itself.

    #[inline(always)]
    fn sinc<P: Policy>(self) -> Self {
        let (s, _) = sin_cos_jet::<V, P, K, N>(self);
        let q = respin_primal(s / self, self.value.sinc_p::<P>());
        let out = blend_near_origin(self, q, V::ONE, recip_odd_factorials::<V, 15>(true));
        respin_primal(out, self.value.sinc_p::<P>())
    }

    #[inline(always)]
    fn sinhc<P: Policy>(self) -> Self {
        let (s, _) = sinh_cosh_jet::<V, P, K, N>(self);
        let q = respin_primal(s / self, self.value.sinhc_p::<P>());
        let out = blend_near_origin(self, q, V::ONE, recip_odd_factorials::<V, 15>(false));
        respin_primal(out, self.value.sinhc_p::<P>())
    }

    #[inline(always)]
    fn atanhc<P: Policy>(self) -> Self {
        let q = respin_primal(atanh_jet::<V, P, K, N>(self) / self, self.value.atanhc_p::<P>());
        let out = blend_near_origin(self, q, V::HALF, recip_odds::<V, 52>());
        respin_primal(out, self.value.atanhc_p::<P>())
    }

    /// Derivative `1 / (e^x - 1)`, taken as `e^-x / (1 - e^-x)` so that a large `x` does not
    /// overflow, with the denominator's primal from `exp_m1` to avoid cancellation near the
    /// origin.
    #[inline(always)]
    fn ln1m_expnx_ext<P: Policy>(self, lnx: Self) -> Self {
        let n = exp_jet::<V, P, K, N>(-self);
        let g = n / respin_primal(-n, -(-self.value).exp_m1_p::<P>());
        compose(self, self.value.ln1m_expnx_ext_p::<P>(lnx.value), g)
    }
}

#[thermite::no_panic_all]
#[rustfmt::skip]
impl<V: JetMathVector, const K: usize, const N: usize> SpecializedSpatialMath<DiagonalJet<V::Element, K, N>>
    for DiagonalJet<V, K, N>
{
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
impl<V: JetMathVector, const K: usize, const N: usize> SpecializedRealMath<DiagonalJet<V::Element, K, N>>
    for DiagonalJet<V, K, N>
{
    /// See [`atan2_jet`] for why this one recurrence runs on per-column locals
    /// rather than on whole jets.
    #[inline(always)]
    fn atan2<P: Policy>(self, x: Self) -> Self {
        atan2_jet::<V, P, K, N>(self, x)
    }
}
// =====================================================================================
// Recurrence machinery
// =====================================================================================

/// `w[k-1][i] = k * u_{k,i}`, the coefficients of `du/dx_i` shifted up by one.
///
/// Hoisted out of the `k` loop because every output coefficient reads all of it.
#[inline(always)]
#[thermite::no_panic]
fn weights<V: JetMathVector, const K: usize, const N: usize>(u: &DiagonalJet<V, K, N>) -> [[V; N]; K] {
    let mut w = [[V::VAL_ZERO; N]; K];
    let mut k = 1;
    while k <= K {
        let scale = splat_int::<V>(k);
        let mut i = 0;
        while i < N {
            w[k - 1][i] = scale * u.deriv[k - 1][i];
            i += 1;
        }
        k += 1;
    }
    w
}

/// The general composition rule: `y = f(u)`, given the primal `y0 = f(u_0)` and
/// the jet `g` of `f'(u)`.
///
/// `y_{k,i} = (1/k) sum_{j=1..k} j u_{j,i} g_{k-j,i}`, per column.
#[inline(always)]
#[thermite::no_panic]
pub fn compose<V: JetMathVector, const K: usize, const N: usize>(
    u: DiagonalJet<V, K, N>,
    y0: V,
    g: DiagonalJet<V, K, N>,
) -> DiagonalJet<V, K, N> {
    let w = weights(&u);
    let mut out = DiagonalJet::constant(y0);
    let mut i = 0;
    while i < N {
        let mut k = 1;
        while k <= K {
            let mut acc = V::VAL_ZERO;
            let mut j = 1;
            while j <= k {
                acc = w[j - 1][i].mul_adde(g.coefficient(k - j, i), acc);
                j += 1;
            }
            out.deriv[k - 1][i] = acc * splat_recip_int::<V>(k);
            k += 1;
        }
        i += 1;
    }
    out
}

/// The self-referential rule for `y' = scale * y * u'`: the exponential family.
///
/// `y_{k,i} = (scale/k) sum_{j=1..k} j u_{j,i} y_{k-j,i}`. Legal because every
/// `y_{k-j,i}` on the right has a strictly lower coefficient index, so one
/// forward pass per column suffices and no separate `g` jet is needed.
#[inline(always)]
#[thermite::no_panic]
pub fn compose_exp<V: JetMathVector, const K: usize, const N: usize>(
    u: DiagonalJet<V, K, N>,
    y0: V,
    scale: V,
) -> DiagonalJet<V, K, N> {
    let w = weights(&u);
    let mut out = DiagonalJet::constant(y0);
    let mut i = 0;
    while i < N {
        let mut k = 1;
        while k <= K {
            let mut acc = V::VAL_ZERO;
            let mut j = 1;
            while j <= k {
                acc = w[j - 1][i].mul_adde(out.coefficient(k - j, i), acc);
                j += 1;
            }
            out.deriv[k - 1][i] = acc * (scale * splat_recip_int::<V>(k));
            k += 1;
        }
        i += 1;
    }
    out
}

/// `tanh(u)`, per column: `y' = g u'` with `g = 1 - y^2`, whose coefficients
/// `g_k = -sum_{j=0..k} y_j y_{k-j}` follow `y`'s by one step. Only bounded quantities
/// appear, where the quotient `sinh / cosh` overflows.
#[inline(always)]
#[thermite::no_panic]
fn tanh_jet<V: JetMathVector, P: Policy, const K: usize, const N: usize>(
    u: DiagonalJet<V, K, N>,
) -> DiagonalJet<V, K, N> {
    let w = weights(&u);
    let mut g = DiagonalJet::<V, K, N>::constant(sech_squared::<V, P>(u.value));
    let mut out = DiagonalJet::constant(u.value.tanh_p::<P>());
    let mut i = 0;
    while i < N {
        let mut k = 1;
        while k <= K {
            let mut acc = V::VAL_ZERO;
            let mut j = 1;
            while j <= k {
                acc = w[j - 1][i].mul_adde(g.coefficient(k - j, i), acc);
                j += 1;
            }
            out.deriv[k - 1][i] = acc * splat_recip_int::<V>(k);

            let mut acc = V::VAL_ZERO;
            let mut j = 0;
            while j <= k {
                acc = out.coefficient(j, i).nmul_adde(out.coefficient(k - j, i), acc);
                j += 1;
            }
            g.deriv[k - 1][i] = acc;
            k += 1;
        }
        i += 1;
    }
    out
}

/// `u^e` for a constant `e`, given the primal `y0`, per column.
///
/// From `u y' = e u' y`: `k u_0 y_k = sum_{j=1..k} (e j - (k - j)) u_j y_{k-j}`. That divides
/// by `u_0`, so the lanes at a zero base are filled from the power itself: the product
/// `u^n` where `e = n` is an order the jet tracks, and [`power_pole`] elsewhere.
#[inline(always)]
#[thermite::no_panic]
fn powf_const_jet<V: JetMathVector, const K: usize, const N: usize>(
    u: DiagonalJet<V, K, N>,
    e: V,
    y0: V,
) -> DiagonalJet<V, K, N> {
    let inv_u0 = V::ONE / u.value;
    let mut out = DiagonalJet::constant(y0);
    let mut i = 0;
    while i < N {
        let mut k = 1;
        while k <= K {
            let mut acc = V::VAL_ZERO;
            let mut j = 1;
            while j <= k {
                let f = e.mul_sube(splat_int::<V>(j), splat_int::<V>(k - j));
                acc = (f * u.deriv[j - 1][i]).mul_adde(out.coefficient(k - j, i), acc);
                j += 1;
            }
            out.deriv[k - 1][i] = acc * (inv_u0 * splat_recip_int::<V>(k));
            k += 1;
        }
        i += 1;
    }

    let zero = u.value.is_zero();
    if thermite::unlikely(zero.any()) {
        let mut at_zero = DiagonalJet::constant(y0);
        let mut i = 0;
        while i < N {
            let mut s = V::ONE;
            let mut k = 1;
            while k <= K {
                s = s * (e - splat_int::<V>(k - 1)) * u.deriv[0][i];
                at_zero.deriv[k - 1][i] = power_pole(e, k, s);
                k += 1;
            }
            i += 1;
        }

        let mut p = DiagonalJet::one();
        let mut n = 0;
        while n <= K {
            at_zero = e.cmp_eq(splat_int::<V>(n)).select(p, at_zero);
            p *= u;
            n += 1;
        }

        out = respin_primal(zero.select(at_zero, out), y0);
    }
    out
}

/// `ln(u)`, in one pass per column and without forming `1/u` as a jet.
///
/// From `u' = y' u`: `k u_k = sum_{j=1..k} j y_j u_{k-j}`. Splitting off the
/// `j = k` term leaves
/// `y_k = (u_k - (1/k) sum_{j=1..k-1} j y_j u_{k-j}) / u_0`.
#[inline(always)]
#[thermite::no_panic]
fn ln_jet<V: JetMathVector, P: Policy, const K: usize, const N: usize>(
    u: DiagonalJet<V, K, N>,
    y0: V,
) -> DiagonalJet<V, K, N> {
    let inv_u0 = u.value.approx_reciprocal_p::<P>();
    let mut out = DiagonalJet::constant(y0);
    let mut i = 0;
    while i < N {
        let mut k = 1;
        while k <= K {
            let mut acc = V::VAL_ZERO;
            let mut j = 1;
            while j < k {
                acc = (splat_int::<V>(j) * out.deriv[j - 1][i]).mul_adde(u.coefficient(k - j, i), acc);
                j += 1;
            }
            out.deriv[k - 1][i] = acc.nmul_adde(splat_recip_int::<V>(k), u.deriv[k - 1][i]) * inv_u0;
            k += 1;
        }
        i += 1;
    }
    out
}

/// Replaces only the primal. The `_m1` and `log_b` families share every
/// derivative with a sibling function, so the recurrence runs once on the
/// sibling and the primal is recomputed with the accurate kernel.
#[inline(always)]
#[thermite::no_panic]
fn respin_primal<V: JetMathVector, const K: usize, const N: usize>(
    mut j: DiagonalJet<V, K, N>,
    primal: V,
) -> DiagonalJet<V, K, N> {
    j.value = primal;
    j
}

/// `atan2(y, x)`, run independently down each column.
///
/// `atan2` is binary, so the `g(u) * u'` composition shape does not apply. Its
/// derivative is known directly, `dz/dx_i = (x y' - y x') / (x^2 + y^2)`, so
/// the algorithm is: shift the operands down by one order, form that quotient,
/// and shift the result back up (`z_k = q_{k-1} / k`).
///
/// This is the one place the diagonal structure genuinely departs from
/// [`TaylorJet`](crate::TaylorJet), which does the shifts with whole jets. A
/// `DiagonalJet` cannot hold a shifted jet: the shifted primal is `du/dx_i`,
/// which differs per column, while the primal slot is shared. So the shifted
/// quantities live in per-column `[V; K]` locals instead: the same recurrence,
/// just kept inside one column at a time.
#[inline(always)]
#[thermite::no_panic]
fn atan2_jet<V: JetMathVector, P: Policy, const K: usize, const N: usize>(
    y: DiagonalJet<V, K, N>,
    x: DiagonalJet<V, K, N>,
) -> DiagonalJet<V, K, N> {
    let mut out = DiagonalJet::constant(y.value.atan2_p::<P>(x.value));
    if K == 0 {
        return out;
    }

    // Scaling both operands alike leaves the quotient unchanged, and keeps the squares in
    // range where the derivative still is.
    let s = unit_scale(y.value, x.value);
    let (mut y, mut x) = (y, x);
    y.value *= s;
    x.value *= s;
    let mut k = 0;
    while k < K {
        let mut i = 0;
        while i < N {
            y.deriv[k][i] *= s;
            x.deriv[k][i] *= s;
            i += 1;
        }
        k += 1;
    }

    let mut i = 0;
    while i < N {
        // The jets of dy/dx_i and dx/dx_i, each truncated to K coefficients:
        // dy_m = (m+1) y_{m+1}.
        let mut dy = [V::VAL_ZERO; K];
        let mut dx = [V::VAL_ZERO; K];
        let mut m = 0;
        while m < K {
            let s = splat_int::<V>(m + 1);
            dy[m] = s * y.deriv[m][i];
            dx[m] = s * x.deriv[m][i];
            m += 1;
        }

        // num = x*dy - y*dx and den = y^2 + x^2, both truncated to K
        // coefficients. One pass builds them together, sharing the operand loads.
        let mut num = [V::VAL_ZERO; K];
        let mut den = [V::VAL_ZERO; K];
        let mut m = 0;
        while m < K {
            let mut n_acc = V::VAL_ZERO;
            let mut d_acc = V::VAL_ZERO;
            let mut j = 0;
            while j <= m {
                let xj = x.coefficient(j, i);
                let yj = y.coefficient(j, i);
                n_acc = xj.mul_adde(dy[m - j], n_acc);
                n_acc = yj.nmul_adde(dx[m - j], n_acc);
                d_acc = yj.mul_adde(y.coefficient(m - j, i), d_acc);
                d_acc = xj.mul_adde(x.coefficient(m - j, i), d_acc);
                j += 1;
            }
            num[m] = n_acc;
            den[m] = d_acc;
            m += 1;
        }

        // q = num / den by the usual forward solve, integrated back up as it goes.
        let inv = den[0].approx_reciprocal_p::<P>();
        let mut q = [V::VAL_ZERO; K];
        let mut m = 0;
        while m < K {
            let mut acc = num[m];
            let mut j = 1;
            while j <= m {
                acc = den[j].nmul_adde(q[m - j], acc);
                j += 1;
            }
            q[m] = acc * inv;
            out.deriv[m][i] = q[m] * splat_recip_int::<V>(m + 1);
            m += 1;
        }
        i += 1;
    }
    out
}

// The trait methods below delegate to these free functions rather than calling
// `Self::exp` and friends. Those names are ambiguous inside the impl, because the
// blanket `TranscendentalMath` impl re-exports every one of them.

#[inline(always)]
#[thermite::no_panic]
fn exp_jet<V: JetMathVector, P: Policy, const K: usize, const N: usize>(
    u: DiagonalJet<V, K, N>,
) -> DiagonalJet<V, K, N> {
    compose_exp(u, u.value.exp_p::<P>(), V::ONE)
}

#[inline(always)]
#[thermite::no_panic]
fn sin_cos_jet<V: JetMathVector, P: Policy, const K: usize, const N: usize>(
    u: DiagonalJet<V, K, N>,
) -> (DiagonalJet<V, K, N>, DiagonalJet<V, K, N>) {
    let (s0, c0) = u.value.sin_cos_p::<P>();
    let w = weights(&u);
    let (mut s, mut c) = (DiagonalJet::constant(s0), DiagonalJet::constant(c0));
    let mut i = 0;
    while i < N {
        let mut k = 1;
        while k <= K {
            let (mut sa, mut ca) = (V::VAL_ZERO, V::VAL_ZERO);
            let mut j = 1;
            while j <= k {
                sa = w[j - 1][i].mul_adde(c.coefficient(k - j, i), sa);
                ca = w[j - 1][i].nmul_adde(s.coefficient(k - j, i), ca);
                j += 1;
            }
            let inv = splat_recip_int::<V>(k);
            s.deriv[k - 1][i] = sa * inv;
            c.deriv[k - 1][i] = ca * inv;
            k += 1;
        }
        i += 1;
    }
    (s, c)
}

#[inline(always)]
#[thermite::no_panic]
fn sinh_cosh_jet<V: JetMathVector, P: Policy, const K: usize, const N: usize>(
    u: DiagonalJet<V, K, N>,
) -> (DiagonalJet<V, K, N>, DiagonalJet<V, K, N>) {
    let (s0, c0) = u.value.sinh_cosh_p::<P>();
    let w = weights(&u);
    let (mut s, mut c) = (DiagonalJet::constant(s0), DiagonalJet::constant(c0));
    let mut i = 0;
    while i < N {
        let mut k = 1;
        while k <= K {
            let (mut sa, mut ca) = (V::VAL_ZERO, V::VAL_ZERO);
            let mut j = 1;
            while j <= k {
                sa = w[j - 1][i].mul_adde(c.coefficient(k - j, i), sa);
                ca = w[j - 1][i].mul_adde(s.coefficient(k - j, i), ca);
                j += 1;
            }
            let inv = splat_recip_int::<V>(k);
            s.deriv[k - 1][i] = sa * inv;
            c.deriv[k - 1][i] = ca * inv;
            k += 1;
        }
        i += 1;
    }
    (s, c)
}

/// `atanh(u)`, shared by `atanh` and `atanhc`. `g = 1 / (1 - u^2)`.
#[inline(always)]
#[thermite::no_panic]
fn atanh_jet<V: JetMathVector, P: Policy, const K: usize, const N: usize>(
    u: DiagonalJet<V, K, N>,
) -> DiagonalJet<V, K, N> {
    let g = DiagonalJet::recip(DiagonalJet::one() - u * u);
    compose(u, u.value.atanh_p::<P>(), g)
}

// =====================================================================================
// Removable-singularity series paths
// =====================================================================================
//
// sinc/sinhc/atanhc are h(u)/u with a finite limit at the origin. Computing them
// as a jet quotient is catastrophically unstable there: a seeded variable is
// `[x, 1, 0, ...]` down its own column, so the division recurrence degenerates
// to `q_k = (a_k - q_{k-1}) / x`, a forward recurrence in the unstable direction
// that loses roughly one factor of `eps/x` per order.
//
// Below a threshold we evaluate the truncated Maclaurin series in `u^2` with jet
// arithmetic instead. The thresholds and term counts are the ones measured for
// `TaylorJet` against 60-digit references and
// carry over unchanged, because a column of a DiagonalJet IS a TaylorJet:
//
//   sinc, sinhc   |x| <= 1.0   15 terms
//   atanhc        |x| <= 0.5   52 terms
//
// The series runs only when some lane actually needs it, so the ordinary path
// keeps quotient cost.

/// Evaluates `sum_{m<M} coef[m] * (u^2)^m` by Horner, in jet arithmetic.
///
/// Adding a constant only touches the primal, so the per-term cost is one
/// per-column convolution.
#[inline(always)]
#[thermite::no_panic]
fn even_series<V: JetMathVector, const K: usize, const N: usize, const M: usize>(
    u2: DiagonalJet<V, K, N>,
    coef: [V; M],
) -> DiagonalJet<V, K, N> {
    let mut acc = DiagonalJet::constant(coef[M - 1]);
    let mut m = M - 1;
    while m > 0 {
        m -= 1;
        acc *= u2;
        acc.value += coef[m];
    }
    acc
}

/// Selects the stable series result into the lanes whose primal is within
/// `threshold` of the origin, leaving the quotient result elsewhere.
#[inline(always)]
#[thermite::no_panic]
fn blend_near_origin<V: JetMathVector, const K: usize, const N: usize, const M: usize>(
    u: DiagonalJet<V, K, N>,
    quotient: DiagonalJet<V, K, N>,
    threshold: V,
    coef: [V; M],
) -> DiagonalJet<V, K, N> {
    let near = <V as SignedVector>::abs(u.value).cmp_le(threshold);
    if !near.any() {
        return quotient;
    }
    let series = even_series(u * u, coef);
    near.select(series, quotient)
}
