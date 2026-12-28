//! Integer gather-capacity guard for `Compensated::lookup_unchecked`: every
//! `Compensated<E>` element is two `E` floats, so the flattened gather slice has
//! `2 * len` elements and must fit within `i32::MAX` without overflow.
//!
//! This file is integer-only so a Creusot harness can include it; the contracts sit
//! behind `cfg_attr(thermite_creusot, ..)` and vanish from every other build.

#[cfg(thermite_creusot)]
use creusot_std::prelude::*;

/// Whether `values.len()` fits `Compensated::lookup_unchecked`'s vector gather:
/// at most `2 * lanes` entries AND `2 * len <= i32::MAX` so the flattened 2-float
/// slice length never overflows `usize` or `i32` gather bounds.
#[cfg_attr(thermite_creusot,
    ensures(result ==> 2 * len@ <= 2147483647 && len@ <= 2 * lanes@),
)]
#[inline(always)]
#[cfg_attr(not(thermite_creusot), thermite::no_panic)]
pub(crate) const fn lookup_fits(len: usize, lanes: usize) -> bool {
    len <= lanes.saturating_mul(2) && len <= i32::MAX as usize / 2
}
