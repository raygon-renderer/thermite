//! Integer layout of spline coefficient tables: row counts, saturated so that a wrapped
//! count can never match a real slice length (no slice of floats holds `usize::MAX`
//! elements), and the `to_monomial` row offsets, proved to end inside the checked
//! lengths. The file is integer-only so a Creusot harness can include it; the contracts
//! are `cfg_attr(thermite_creusot, ..)` and vanish from every other build.

#[cfg(thermite_creusot)]
use creusot_std::prelude::*;

/// Coefficients of `segments` segments, `(segments - 1) * stride + width`, or
/// `usize::MAX` when `segments` is zero or the count does not fit.
#[cfg_attr(thermite_creusot,
    ensures(segments@ >= 1 && (segments@ - 1) * stride@ + width@ <= usize::MAX@
        ==> result@ == (segments@ - 1) * stride@ + width@),
    ensures(result@ < usize::MAX@ ==> segments@ >= 1 && result@ == (segments@ - 1) * stride@ + width@),
)]
#[inline(always)]
pub(crate) const fn coeff_count(segments: usize, stride: usize, width: usize) -> usize {
    match segments.checked_sub(1) {
        Some(s) => s.saturating_mul(stride).saturating_add(width),
        None => usize::MAX,
    }
}

/// Rows of [`to_monomial`](crate::convert::to_monomial)'s output, `4 * segments`,
/// saturated to `usize::MAX`.
#[cfg_attr(thermite_creusot,
    ensures(4 * segments@ <= usize::MAX@ ==> result@ == 4 * segments@),
    ensures(result@ < usize::MAX@ ==> result@ == 4 * segments@),
)]
#[inline(always)]
pub const fn monomial_rows(segments: usize) -> usize {
    segments.saturating_mul(4)
}

/// Input and output offsets of segment `i`, column `c` in `to_monomial`:
/// `i * step * stride + c` and `4 * i * stride + c`. The four rows below each
/// (`stride` apart, to the end of the row) lie inside the input table of
/// `coeff_count(segments, step, width) * stride` and the output of
/// `monomial_rows(segments) * stride` elements, for `width >= 4`.
#[cfg_attr(thermite_creusot,
    requires(i@ < segments@ && c@ < stride@ && width@ >= 4),
    requires(((segments@ - 1) * step@ + width@) * stride@ <= usize::MAX@),
    requires(4 * segments@ * stride@ <= usize::MAX@),
    ensures(result.0@ == i@ * step@ * stride@ + c@),
    ensures(result.0@ - c@ + 4 * stride@ <= ((segments@ - 1) * step@ + width@) * stride@),
    ensures(result.1@ == 4 * i@ * stride@ + c@),
    ensures(result.1@ - c@ + 4 * stride@ <= 4 * segments@ * stride@),
)]
#[inline(always)]
pub(crate) const fn monomial_offsets(
    i: usize,
    c: usize,
    segments: usize,
    stride: usize,
    step: usize,
    width: usize,
) -> (usize, usize) {
    // Hints: segment `i` is at most the last, and its rows fit below the total.
    #[cfg(thermite_creusot)]
    proof_assert!(i@ * step@ <= (segments@ - 1) * step@);
    #[cfg(thermite_creusot)]
    proof_assert!((i@ * step@ + 4) * stride@ <= ((segments@ - 1) * step@ + width@) * stride@);
    #[cfg(thermite_creusot)]
    proof_assert!((4 * i@ + 4) * stride@ <= 4 * segments@ * stride@);
    let _ = (segments, width);
    (i * step * stride + c, 4 * i * stride + c)
}

/// Whether `lanes` columns from `first` fit a row of `stride`: `first + lanes <= stride`,
/// without the sum.
#[cfg_attr(thermite_creusot, ensures(result == (first@ + lanes@ <= stride@)))]
#[inline(always)]
pub(crate) const fn lanes_fit(first: usize, lanes: usize, stride: usize) -> bool {
    lanes <= stride && first <= stride - lanes
}
