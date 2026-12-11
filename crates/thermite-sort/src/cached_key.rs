//! Sort arbitrary objects by a cached `u32` key: the K32V32 idiom.
//!
//! [`sort_by_cached_key`] is the SIMD analogue of the standard library's
//! `slice::sort_by_cached_key`. The key function runs **exactly once per
//! object**, up front, and the sort itself never sees the objects. Three passes:
//!
//! 1. **Pack**: `(key << 32) | index` into a `u64` scratch buffer.
//! 2. **Sort**: the packed words, with the existing vectorized [`sort_by`]
//!    over `u64` lanes. Plain unsigned `min`/`max` orders by key first and
//!    breaks ties by original index, with no key-value machinery at all, which is
//!    the whole point of the packing (Highway's `K32V32`, Embree's
//!    `(asInt(tNear) & ~7) | lane`).
//! 3. **Apply**: the low words of the sorted buffer are the permutation, and
//!    cycle-following swaps put the objects in place.
//!
//! Because every packed word is unique (the index tiebreak), the result is
//! **stable** (equal keys keep their original order) even though the
//! underlying sort is not. For the same reason the sort never encounters
//! equal words, so duplicate-heavy keys take the uniform-speed path rather
//! than the equal-run fast path.
//!
//! # Keys are unsigned bits
//!
//! The contract is deliberately narrow: the key is a `u32` whose **unsigned**
//! order is the sort order. Signed and floating-point properties map onto
//! that through an order-preserving transform at key-generation time:
//! [`ordered_key_i32`], [`ordered_key_f32`], [`ordered_key_f64`], exactly as
//! a radix sort would. This keeps the hot sort monomorphic and moves every
//! per-type question (signedness, NaN placement, rounding) into one scalar
//! transform the caller controls.
//!
//! A descending sort is a key transform too: `!ordered_key_f32(x)` reverses
//! the order and **stays stable** (ties still break by ascending index),
//! where running the packed sort with [`Descending`](crate::Descending)
//! would reverse the tiebreak as well.
//!
//! When 32 bits of key precision are not enough (exact `f64` order, a full
//! 64-bit property), [`sort_by_cached_key_u64`] carries the key at full
//! width through the two-stream key-value sort ([`crate::kv`]) instead of
//! packing it, trading stability and about half the throughput for the
//! precision.
//!
//! # Cost shape
//!
//! The scratch is `n` words of `u64`, so unlike [`sort`](crate::sort) this
//! cannot be allocation-free. [`sort_by_cached_key_in`] takes the buffer from
//! the caller for `no_std` use. The apply pass is a random-access walk over
//! the objects and grows with `size_of::<T>()`, so for large `T` it can rival
//! the sort itself. Both costs are inherent to cached-key sorting, not to
//! this implementation.

// Only the `std`-gated u64 entry point names the trait in bounds.
#[cfg(feature = "std")]
use thermite::vector::GenericVector;

use crate::merge::MergeVector;
use crate::{Ascending, sort_by};

/// Map an `i32` to a `u32` whose unsigned order is the signed order.
///
/// One xor: biasing by the sign bit shifts `i32::MIN..=i32::MAX` onto
/// `0..=u32::MAX` order-preservingly.
#[inline(always)]
#[must_use]
pub const fn ordered_key_i32(x: i32) -> u32 {
    (x as u32) ^ 0x8000_0000
}

/// Map an `f32` to a `u32` whose unsigned order is the IEEE total order.
///
/// The standard sign-flip: negative encodings are bitwise-inverted (which
/// reverses them), non-negative ones get the sign bit set (which lifts them
/// above). `-inf < ... < -0.0 < +0.0 < ... < +inf` all order correctly.
///
/// NaN is _defined_ here rather than swept: NaNs with the sign bit clear sort
/// above `+inf`, NaNs with it set sort below `-inf` (IEEE `totalOrder`
/// semantics). A caller wanting a different placement clamps before the
/// transform.
#[inline(always)]
#[must_use]
pub const fn ordered_key_f32(x: f32) -> u32 {
    let b = x.to_bits();
    if b >> 31 != 0 { !b } else { b | 0x8000_0000 }
}

/// Map an `f64` to a `u64` whose unsigned order is the IEEE total order.
///
/// [`ordered_key_f32`] on 64 bits, full precision. The key type for
/// [`sort_by_cached_key_u64`], which sorts by exact `f64` order.
#[inline(always)]
#[must_use]
pub const fn ordered_bits_f64(x: f64) -> u64 {
    let b = x.to_bits();
    if b >> 63 != 0 { !b } else { b | (1 << 63) }
}

/// Map an `f64` to a `u32` preserving order to 32 bits of precision.
///
/// [`ordered_bits_f64`] truncated to its most significant half: sign, the
/// full 11-bit exponent, and the top 20 of 52 mantissa bits survive. Full
/// range, every magnitude from subnormal to infinity stays correctly
/// ordered, at about `1e-6` relative resolution.
///
/// Keys agreeing to 20 significand bits collapse, and the collapsed group
/// keeps its **original order** (the index tiebreak), not its `f64` order.
/// When exact `f64` order matters, use [`sort_by_cached_key_u64`], which
/// carries the full 64 bits through the key-value sort.
#[inline(always)]
#[must_use]
pub const fn ordered_key_f64(x: f64) -> u32 {
    (ordered_bits_f64(x) >> 32) as u32
}

/// [`sort_by_cached_key`] with a caller-provided scratch buffer, for `no_std`.
///
/// `scratch` must hold at least `items.len()` words. Only that prefix is
/// used, and its prior contents are ignored and destroyed.
///
/// # Panics
///
/// If `scratch` is shorter than `items`, or `items.len()` exceeds
/// `u32::MAX` (the index must fit the low half of the packed word).
pub fn sort_by_cached_key_in<V, T, F>(items: &mut [T], scratch: &mut [u64], mut key: F)
where
    V: MergeVector<Element = u64>,
    F: FnMut(&T) -> u32,
{
    if items.len() < 2 {
        return;
    }
    assert!(
        scratch.len() >= items.len(),
        "scratch buffer too short: {} words for {} items",
        scratch.len(),
        items.len()
    );
    assert!(items.len() <= u32::MAX as usize, "index must fit in 32 bits");
    let packed = &mut scratch[..items.len()];

    for (i, item) in items.iter().enumerate() {
        packed[i] = ((key(item) as u64) << 32) | i as u64;
    }

    sort_by::<V, Ascending>(packed);

    apply_permutation(items, packed);
}

/// Sort `items` by a `u32` key computed once per object, ascending and
/// stable. The SIMD analogue of `slice::sort_by_cached_key`. See the
/// [module docs](self) for the mechanism and the key contract.
///
/// Allocates `items.len()` words of `u64` scratch. Use
/// [`sort_by_cached_key_in`] to provide the buffer instead.
///
/// ```no_run
/// # // no_run: see the crate docs. Unoptimized doctest builds give the
/// # // inlined sort kernel a ~1 MiB stack frame.
/// # #[cfg(all(feature = "std", any(target_arch = "x86", target_arch = "x86_64")))]
/// # {
/// use thermite::backend::x86_v3::u64x4;
/// use thermite_sort::cached_key::{ordered_key_f64, sort_by_cached_key};
///
/// struct Node {
///     cost: f64,
///     id: u32,
/// }
///
/// let mut nodes: Vec<Node> = [3.5, -1.0, 2.25, -1.0]
///     .iter()
///     .zip(0..)
///     .map(|(&cost, id)| Node { cost, id })
///     .collect();
///
/// sort_by_cached_key::<u64x4, _, _>(&mut nodes, |n| ordered_key_f64(n.cost));
///
/// let ids: Vec<u32> = nodes.iter().map(|n| n.id).collect();
/// assert_eq!(ids, [1, 3, 2, 0]); // the tied -1.0s keep their original order
/// # }
/// ```
#[cfg(feature = "std")]
pub fn sort_by_cached_key<V, T, F>(items: &mut [T], key: F)
where
    V: MergeVector<Element = u64>,
    F: FnMut(&T) -> u32,
{
    extern crate std;
    let mut scratch = std::vec![0u64; items.len()];
    sort_by_cached_key_in::<V, T, F>(items, &mut scratch, key);
}

/// [`sort_by_cached_key`] with a **`u64` key**: full-precision `f64` keys
/// via [`ordered_bits_f64`], or any 64-bit property.
///
/// The 64-bit key cannot share a word with the index, so this rides the
/// two-stream key-value sort ([`crate::kv`]): keys in a `u64` scratch, the
/// index as its `u32` payload, then the same permutation apply. Two
/// consequences versus the packed 32-bit version:
///
/// - **Unstable**: without the packed index tiebreak, equal keys may
///   reorder (matching `sort_unstable_by_key`). With full-precision keys,
///   ties are exact key equality, so this rarely matters.
/// - Roughly half the throughput, the price of moving twice the data
///   through every compare-exchange.
///
/// `VK` is the `u64` key vector for the target ISA (`u64x4` on AVX2), `PM`
/// the matching `u32` vector (`u32x4`).
///
/// # Panics
///
/// If `items.len()` exceeds `u32::MAX`.
#[cfg(feature = "std")]
pub fn sort_by_cached_key_u64<VK, PM, T, F>(items: &mut [T], mut key: F)
where
    VK: crate::kv::KvVectors<PM, Element = u64>,
    PM: GenericVector<Lanes = VK::Lanes, Element = u32>,
    F: FnMut(&T) -> u64,
{
    extern crate std;
    use std::vec::Vec;

    if items.len() < 2 {
        return;
    }
    assert!(items.len() <= u32::MAX as usize, "index must fit in 32 bits");

    let mut keys: Vec<u64> = items.iter().map(&mut key).collect();
    let mut idx: Vec<u32> = (0..items.len() as u32).collect();
    crate::kv::sort_kv_by::<VK, PM, Ascending>(&mut keys, &mut idx);
    apply_permutation_u32(items, &mut idx);
}

/// Rearrange `items` by the permutation in the low words of `perm`, in place.
///
/// The swap-chain walk `slice::sort_by_cached_key` uses: by the time index
/// `i` is processed, positions before `i` are final, so an index pointing
/// into them is forwarded to wherever earlier swaps moved its element, and
/// the forwarding is recorded so each chain is walked once. O(n) swaps total.
fn apply_permutation<T>(items: &mut [T], perm: &mut [u64]) {
    debug_assert_eq!(items.len(), perm.len());
    for i in 0..items.len() {
        let mut idx = perm[i] as u32 as usize;
        while idx < i {
            idx = perm[idx] as u32 as usize;
        }
        perm[i] = idx as u64;
        items.swap(i, idx);
    }
}

/// [`apply_permutation`] over a bare `u32` index array (the key-value sort's
/// payload stream).
#[cfg(feature = "std")]
fn apply_permutation_u32<T>(items: &mut [T], perm: &mut [u32]) {
    debug_assert_eq!(items.len(), perm.len());
    for i in 0..items.len() {
        let mut idx = perm[i] as usize;
        while idx < i {
            idx = perm[idx] as usize;
        }
        perm[i] = idx as u32;
        items.swap(i, idx);
    }
}
