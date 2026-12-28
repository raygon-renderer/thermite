//! Integer index math and control-flow helpers protecting `unsafe` accesses in
//! `thermite-sort`: base-case chunking, merge swizzle indices, run-scan window
//! checks, and recursive pivot sampling.
//!
//! This file is integer-only so a Creusot harness can include it; the contracts sit
//! behind `cfg_attr(thermite_creusot, ..)` and vanish from every other build.

#[cfg(thermite_creusot)]
use creusot_std::prelude::*;

/// Chunks in the widest base-case block (`base` and `kv_base`).
pub const MAX_CHUNKS: usize = 16;

/// Widest register staged in the base-case and partition paths, in lanes.
/// Also keeps `skip < MAX_LANES <= 64 < i8::MAX`, so `skip as u8` never wraps
/// negative when cast to signed 8-bit lanes.
pub(crate) const MAX_LANES: usize = 64;

/// Below this slice length, `sample_pivot_index` picks one median-of-three instead
/// of recursing.
const PSEUDO_MEDIAN_REC_THRESHOLD: usize = 64;

/// Cap on `median3_rec_index`'s recursion depth.
const MAX_SAMPLE_DEPTH: u32 = u32::MAX;

/// Smallest power of two >= `k`, proved at most `16` for `1 <= k <= 16`.
#[cfg_attr(thermite_creusot,
    bitwise_proof,
    requires(1usize <= k && k <= 16usize),
    ensures(result >= k && result <= 16usize),
)]
#[inline(always)]
const fn ceil_pow2_16(k: usize) -> usize {
    #[cfg(thermite_creusot)]
    proof_assert!(16usize != 0usize && (16usize & (16usize - 1usize)) == 0usize);
    k.next_power_of_two()
}

/// Splits a base-case slice length `len` into `(full, rem, chunks)` for `lanes`-wide
/// vectors: `full` whole vectors, `rem` ragged-tail keys, and `chunks` power-of-two
/// sorting-network rows (`<= MAX_CHUNKS`).
#[cfg_attr(thermite_creusot,
    requires(1 <= lanes@ && lanes@ <= MAX_LANES@),
    requires(2 <= len@ && len@ <= MAX_CHUNKS@ * lanes@),
    ensures(result.0@ * lanes@ + result.1@ == len@),
    ensures(result.1@ < lanes@),
    ensures(result.0@ <= MAX_CHUNKS@ && (result.1@ != 0 ==> result.0@ < MAX_CHUNKS@)),
    ensures(1 <= result.2@ && result.2@ <= MAX_CHUNKS@),
    ensures(result.0@ * lanes@ <= len@),
)]
#[inline(always)]
pub(crate) const fn base_chunk_plan(len: usize, lanes: usize) -> (usize, usize, usize) {
    let full = len / lanes;
    let rem = len % lanes;
    let used = (len + lanes - 1) / lanes;
    #[cfg(thermite_creusot)]
    proof_assert!(1 <= used@ && used@ <= MAX_CHUNKS@);
    let chunks = ceil_pow2_16(used);
    (full, rem, chunks)
}

/// Lane partner index `i ^ k` for `merge::XorIdx`, clamped to `0` when `k >= n` so
/// dead const-evaluated stages still satisfy `SwizzleIndices` (`< n`).
#[cfg_attr(thermite_creusot,
    bitwise_proof,
    requires(1usize <= n && n <= 64usize && (n & (n - 1usize)) == 0usize),
    requires(i < n && (k == 0usize || (k & (k - 1usize)) == 0usize)),
    ensures((result as usize) < n),
)]
#[inline(always)]
pub(crate) const fn xor_lane(i: usize, k: usize, n: usize) -> u32 {
    let kk = if k < n { k } else { 0 };
    (i ^ kk) as u32
}

/// Mirror lane index within a contiguous power-of-two group of `k` lanes for
/// `merge::RevIdx`, clamped to `n` when `k >= n` so every index stays `< n`.
#[cfg_attr(thermite_creusot,
    bitwise_proof,
    requires(1usize <= n && n <= 64usize && (n & (n - 1usize)) == 0usize),
    requires(i < n && k >= 1usize && (k & (k - 1usize)) == 0usize),
    ensures((result as usize) < n),
)]
#[inline(always)]
pub(crate) const fn rev_lane(i: usize, k: usize, n: usize) -> u32 {
    let kk = if k < n { k } else { n };
    ((i & !(kk - 1)) | (kk - 1 - (i & (kk - 1)))) as u32
}

/// Guard for `runs::is_ordered` and `runs::is_reverse_ordered`: when true, both
/// `n`-wide windows at `i` and `i + 1` lie wholly inside `0..len` without overflow.
#[cfg_attr(thermite_creusot,
    requires(1 <= n@ && n@ <= MAX_LANES@ && 2 * len@ <= usize::MAX@ && i@ <= len@),
    ensures(result == (i@ + n@ < len@)),
    ensures(result ==> i@ + n@ <= len@ && i@ + 1 + n@ <= len@),
)]
#[inline(always)]
pub(crate) const fn ordered_pair_fits(i: usize, n: usize, len: usize) -> bool {
    i + n < len
}

/// Guard for `runs::has_unordered`'s 4-way unrolled loop: when true, all four
/// `n`-wide windows at `i`, `i + n`, `i + 2*n`, `i + 3*n` lie inside `0..len`.
#[cfg_attr(thermite_creusot,
    requires(1 <= n@ && n@ <= MAX_LANES@ && 2 * len@ <= usize::MAX@ && i@ <= len@),
    ensures(result == (i@ + 4 * n@ <= len@)),
    ensures(result ==> i@ + n@ <= len@ && i@ + 2 * n@ <= len@ && i@ + 3 * n@ <= len@ && i@ + 4 * n@ <= len@),
)]
#[inline(always)]
pub(crate) const fn quad_window_fits(i: usize, n: usize, len: usize) -> bool {
    i + 4 * n <= len
}

/// Callback for [`sample_pivot_index`]: picks the median index among three valid
/// slice positions `a`, `b`, `c`.
pub(crate) trait PivotOracle {
    #[cfg(thermite_creusot)]
    #[logic]
    fn len(self) -> Int;

    /// Returns one of `a`, `b`, `c`.
    ///
    /// # Safety
    /// `a < len`, `b < len`, and `c < len`.
    #[cfg_attr(thermite_creusot,
        requires(a@ < self.len() && b@ < self.len() && c@ < self.len()),
        ensures(result@ == a@ || result@ == b@ || result@ == c@),
    )]
    unsafe fn median3(&self, a: usize, b: usize, c: usize) -> usize;
}

/// Recursive Tukey ninther / median-of-three sampler; every index passed to
/// `oracle.median3` and the returned index lie strictly below `oracle.len()`.
#[cfg_attr(thermite_creusot,
    requires(2 * oracle.len() <= usize::MAX@),
    requires(1 <= n@ && n@ * 8 <= oracle.len()),
    requires(a@ + n@ <= oracle.len() && b@ + n@ <= oracle.len() && c@ + n@ <= oracle.len()),
    ensures(result@ < oracle.len()),
)]
fn median3_rec_index<O: PivotOracle>(
    oracle: &O,
    mut a: usize,
    mut b: usize,
    mut c: usize,
    n: usize,
    depth: u32,
) -> usize {
    if depth > 0 && n * 8 >= PSEUDO_MEDIAN_REC_THRESHOLD {
        let n8 = n / 8;
        #[cfg(thermite_creusot)]
        proof_assert!(1 <= n8@ && n8@ * 8 <= n@);
        a = median3_rec_index(oracle, a, a + n8 * 4, a + n8 * 7, n8, depth - 1);
        b = median3_rec_index(oracle, b, b + n8 * 4, b + n8 * 7, n8, depth - 1);
        c = median3_rec_index(oracle, c, c + n8 * 4, c + n8 * 7, n8, depth - 1);
    }
    // SAFETY: either unchanged from `a/b/c` (each `+ n <= len` with `n >= 1`) or
    // returned by a recursive call (each `< len`).
    unsafe { oracle.median3(a, b, c) }
}

/// Chooses a pivot index strictly below `len` for `quicksort::choose_pivot`.
#[cfg_attr(thermite_creusot,
    requires(oracle.len() == len@ && 1 <= len@ && 2 * len@ <= usize::MAX@),
    ensures(result@ < len@),
)]
#[inline(always)]
pub(crate) fn sample_pivot_index<O: PivotOracle>(oracle: &O, len: usize) -> usize {
    if len < 8 {
        // SAFETY: `len >= 1`, so `0`, `len / 2`, and `len - 1` are all `< len`.
        return unsafe { oracle.median3(0, len / 2, len - 1) };
    }

    let d8 = len / 8;
    #[cfg(thermite_creusot)]
    proof_assert!(1 <= d8@ && d8@ * 8 <= len@);
    if len < PSEUDO_MEDIAN_REC_THRESHOLD {
        // SAFETY: `d8 * 7 < d8 * 8 <= len`.
        unsafe { oracle.median3(0, d8 * 4, d8 * 7) }
    } else {
        median3_rec_index(oracle, 0, d8 * 4, d8 * 7, d8, MAX_SAMPLE_DEPTH)
    }
}
