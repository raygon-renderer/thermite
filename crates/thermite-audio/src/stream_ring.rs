//! Positions inside the stream rings of [`stream`](crate::stream)'s `ring_load` and
//! `ring_store`: the integers their unchecked accesses trust. The file is integer-only
//! so a Creusot harness can include it; the contracts are `cfg_attr(thermite_creusot,
//! ..)` and vanish from every other build.

#[cfg(thermite_creusot)]
use creusot_std::prelude::*;

/// Whether the `lanes` positions from `s` all lie before the end of a ring of `rows`, so
/// one contiguous access covers them.
#[cfg_attr(thermite_creusot,
    requires(s@ + lanes@ <= usize::MAX@),
    ensures(result == (s@ + lanes@ <= rows@)),
)]
#[inline(always)]
#[cfg_attr(not(thermite_creusot), thermite::no_panic)]
pub(crate) fn fits(rows: usize, s: usize, lanes: usize) -> bool {
    s + lanes <= rows
}

/// Position `s + j` masked into a ring of `rows`: below `rows` for any nonzero `rows`.
/// (Only a power of two makes it the position modulo `rows`; the bound does not need it.)
#[cfg_attr(thermite_creusot,
    bitwise_proof,
    requires(1usize <= rows && s <= usize::MAX - j),
    ensures(result < rows),
)]
#[inline(always)]
#[cfg_attr(not(thermite_creusot), thermite::no_panic)]
pub(crate) fn wrapped(rows: usize, s: usize, j: usize) -> usize {
    (s + j) & (rows - 1)
}
