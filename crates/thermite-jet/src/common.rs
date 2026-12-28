//! Machinery shared by both jet types' math surfaces.
//!
//! Everything here is a function of the _inner value type_ alone (it never
//! mentions a jet), so `TaylorJet` and `DiagonalJet` use the identical code
//! rather than a copy each.

use thermite::math::policy::Policy;
use thermite::prelude::*;

use crate::taylor::math::JetMathVector;

/// Scalar insertion walk over whole lanes, for widths past the network ladder.
/// Quadratic, like core's `sort_any`. Compares composite elements through
/// `PartialOrd`.
#[inline(always)]
#[thermite::no_panic]
pub(crate) fn sort_lanes_scalar<V: NumericVector, O: thermite::sort::SortOrder>(v: V) -> V
where
    V::Element: PartialOrd,
{
    let mut out = v;
    let mut i = 1;
    while i < V::LANES {
        let key = out.extractv(i);
        let mut j = i;
        while j > 0 {
            let prev = out.extractv(j - 1);
            let misplaced = if O::IS_ASCENDING { prev > key } else { prev < key };
            if !misplaced {
                break;
            }
            out = out.insertv(j, prev);
            j -= 1;
        }
        out = out.insertv(j, key);
        i += 1;
    }
    out
}

/// `i` as a vector constant. Folds to a literal once the caller's loop unrolls.
#[inline(always)]
#[thermite::no_panic]
pub(crate) fn splat_int<V: JetMathVector>(i: usize) -> V {
    V::splat(<V::Element as FloatElement>::from_int(i as thermite::LargeInt))
}

/// `1/i` as an exact vector constant, so a recurrence's division by `k` costs
/// nothing at runtime.
#[inline(always)]
#[thermite::no_panic]
pub(crate) fn splat_recip_int<V: JetMathVector>(i: usize) -> V {
    V::splat(<V::Element as FloatElement>::from_ratio(1, i as thermite::LargeInt))
}

/// `sech^2(x)`, the slope of `tanh`, as `4q / (1 + q)^2` with `q = e^(-2|x|)`. Nothing here
/// overflows, and unlike `1 - tanh^2` it does not cancel as `tanh` rounds to 1.
#[inline(always)]
#[thermite::no_panic]
pub(crate) fn sech_squared<V: JetMathVector, P: Policy>(x: V) -> V {
    let a = <V as SignedVector>::abs(x);
    let q = (-(a + a)).exp_p::<P>();
    let r = V::TWO / (V::ONE + q);
    q * r * r
}

/// Whether every component of `v` is zero in every lane. `is_all_zero` reads only the value
/// of a composite, so a nested jet or dual with a stationary value needs the elementwise
/// comparison, which covers every part.
#[inline(always)]
#[thermite::no_panic]
pub(crate) fn all_components_zero<V: JetMathVector>(v: V) -> bool {
    if !v.is_all_zero() {
        return false;
    }

    if const { V::IS_COMPOSITE } {
        let mut lane = 0;
        while lane < V::LANES {
            if v.extractv(lane) != <V::Element as Element>::ZERO {
                return false;
            }
            lane += 1;
        }
    }

    true
}

/// The factor that brings the larger of `|y|` and `|x|` to 1, or 1 where both are zero.
#[inline(always)]
#[thermite::no_panic]
pub(crate) fn unit_scale<V: JetMathVector>(y: V, x: V) -> V {
    let m = <V as SignedVector>::abs(y).max(<V as SignedVector>::abs(x));
    m.is_zero().select(V::ONE, V::ONE / m)
}

/// The order-`k` coefficient of `u^e` at `u_0 = 0` for an `e` that is not one of the orders
/// tracked: 0 below order `e`, infinite above it with the sign of `s`, the running product
/// `e (e-1) .. (e-k+1) u_1^k`. A zero product (a constant zero base) stays zero.
#[inline(always)]
#[thermite::no_panic]
pub(crate) fn power_pole<V: JetMathVector>(e: V, k: usize, s: V) -> V {
    let pole = s.is_zero().select(V::VAL_ZERO, <V as FloatVector>::INFINITY.mul_sign(s));
    e.cmp_gt(splat_int::<V>(k)).select(V::VAL_ZERO, pole)
}

/// `1/(2m+1)!` for `m` in `0..N`, alternating in sign when `alternate`.
///
/// Built by the exact running division `c_m = -c_{m-1} / ((2m)(2m+1))` so no
/// factorial ever has to be represented.
#[inline(always)]
#[thermite::no_panic]
pub(crate) fn recip_odd_factorials<V: JetMathVector, const N: usize>(alternate: bool) -> [V; N] {
    let mut out = [V::VAL_ONE; N];
    let mut m = 1;
    while m < N {
        let step = splat_recip_int::<V>(2 * m * (2 * m + 1));
        out[m] = if alternate {
            -(out[m - 1] * step)
        } else {
            out[m - 1] * step
        };
        m += 1;
    }
    out
}

/// `1/(2m+1)` for `m` in `0..N`: the `atanhc` series coefficients.
#[inline(always)]
#[thermite::no_panic]
pub(crate) fn recip_odds<V: JetMathVector, const N: usize>() -> [V; N] {
    let mut out = [V::VAL_ONE; N];
    let mut m = 1;
    while m < N {
        out[m] = splat_recip_int::<V>(2 * m + 1);
        m += 1;
    }
    out
}
