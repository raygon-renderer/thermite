//! Machinery shared by both jet types' math surfaces.
//!
//! Everything here is a function of the _inner value type_ alone (it never
//! mentions a jet), so `TaylorJet` and `DiagonalJet` use the identical code
//! rather than a copy each.

use thermite::prelude::*;

use crate::taylor::math::JetMathVector;

/// Scalar insertion walk over whole lanes, for widths past the network ladder.
/// Quadratic, like core's `sort_any`. Compares composite elements through
/// `PartialOrd`.
#[inline(always)]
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
pub(crate) fn splat_int<V: JetMathVector>(i: usize) -> V {
    V::splat(<V::Element as FloatElement>::from_int(i as thermite::LargeInt))
}

/// `1/i` as an exact vector constant, so a recurrence's division by `k` costs
/// nothing at runtime.
#[inline(always)]
pub(crate) fn splat_recip_int<V: JetMathVector>(i: usize) -> V {
    V::splat(<V::Element as FloatElement>::from_ratio(1, i as thermite::LargeInt))
}

/// `1/(2m+1)!` for `m` in `0..N`, alternating in sign when `alternate`.
///
/// Built by the exact running division `c_m = -c_{m-1} / ((2m)(2m+1))` so no
/// factorial ever has to be represented.
#[inline(always)]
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
pub(crate) fn recip_odds<V: JetMathVector, const N: usize>() -> [V; N] {
    let mut out = [V::VAL_ONE; N];
    let mut m = 1;
    while m < N {
        out[m] = splat_recip_int::<V>(2 * m + 1);
        m += 1;
    }
    out
}
