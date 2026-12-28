//! Integer layout of a table of `K`-float elements gathered as plain floats: component
//! `c` of element `i` is float `K * i + c`. The inner gather takes at most `i32::MAX`
//! floats, and an in-bounds `i < len` keeps `K * i + c < K * len`, so one check on `len`
//! covers every index. The file is integer-only so a Creusot harness can include it; the
//! contracts are `cfg_attr(thermite_creusot, ..)` and vanish from every other build.

#[cfg(thermite_creusot)]
use creusot_std::prelude::*;

/// Whether `len` elements of `K` floats fit the inner gather: `K * len <= i32::MAX`.
#[cfg_attr(thermite_creusot,
    requires(K@ >= 1),
    ensures(result == (K@ * len@ <= 2147483647)),
)]
#[inline(always)]
pub(crate) const fn gather_fits<const K: usize>(len: usize) -> bool {
    len <= i32::MAX as usize / K
}
