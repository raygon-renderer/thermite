//! Block and tail offsets of the slice map driver (`map.rs`), which its unchecked loads
//! and stores trust. The file is integer-only so a Creusot harness can include it; the
//! contracts are `cfg_attr(thermite_creusot, ..)` and vanish from every other build.

#[cfg(thermite_creusot)]
use creusot_std::prelude::*;

/// Where the full blocks end: the largest multiple of `block` within `len`.
#[cfg_attr(thermite_creusot,
    requires(block@ >= 1),
    ensures(result@ <= len@ && len@ - result@ < block@ && result@ % block@ == 0),
)]
#[inline(always)]
pub(crate) const fn full_end(len: usize, block: usize) -> usize {
    len - len % block
}

/// The block after the one at `idx`. If it starts below `full_end`, all of it is.
#[cfg_attr(thermite_creusot,
    requires(block@ >= 1 && idx@ + block@ <= usize::MAX@),
    requires(idx@ % block@ == 0 && full_end@ % block@ == 0),
    ensures(result@ == idx@ + block@ && result@ % block@ == 0),
    ensures(result@ < full_end@ ==> result@ + block@ <= full_end@),
)]
#[inline(always)]
pub(crate) const fn next_block(idx: usize, block: usize, full_end: usize) -> usize {
    #[cfg(thermite_creusot)]
    proof_assert!(idx@ == (idx@ / block@) * block@ && full_end@ == (full_end@ / block@) * block@);
    #[cfg(thermite_creusot)]
    proof_assert!((idx@ / block@ + 1) * block@ == idx@ + block@);
    #[cfg(thermite_creusot)]
    proof_assert!(idx@ / block@ + 1 < full_end@ / block@
        ==> (idx@ / block@ + 2) * block@ <= (full_end@ / block@) * block@);
    #[cfg(thermite_creusot)]
    proof_assert!(idx@ / block@ + 1 >= full_end@ / block@
        ==> (idx@ / block@ + 1) * block@ >= (full_end@ / block@) * block@);
    #[cfg(thermite_creusot)]
    proof_assert!((idx@ / block@ + 1) * block@ % block@ == 0);
    let _ = full_end;
    idx + block
}

/// The part of a tail of `remaining` elements that vector `j` of `n` lanes covers, as
/// `(start, count)`: inside the tail, at most `n` long, and full up to the last one.
#[cfg_attr(thermite_creusot,
    requires(j@ * n@ <= usize::MAX@),
    ensures(result.0@ + result.1@ <= remaining@ && result.1@ <= n@),
    ensures(result.1@ > 0 ==> result.0@ == j@ * n@),
    ensures(result.0@ + result.1@ < remaining@ ==> result.1@ == n@),
)]
#[inline(always)]
pub(crate) const fn tail_window(j: usize, n: usize, remaining: usize) -> (usize, usize) {
    let at = j * n;
    let lo = if at < remaining { at } else { remaining };
    let left = remaining - lo;
    (lo, if left < n { left } else { n })
}
