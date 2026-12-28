//! Key-value sort: two parallel slices, keys deciding the order and a
//! payload moving with them.
//!
//! [`sort_kv_by`] sorts `keys` in `O` order while keeping `vals[i]` glued to
//! `keys[i]`, which is Highway's `VQSort(K64V64*)` / `K32V32` capability, done as
//! **separate streams** rather than interleaved wide lanes. The payload never
//! enters a comparison: every mask and pivot decision comes from the keys,
//! and the payload is compressed, stored and swapped under those decisions
//! (see [`crate::partition`], which has the single shared kernel).
//!
//! The payload's element width is independent of the key's. A `u64`-keyed
//! sort can carry a `u32` payload (K64V32) at half the payload memory
//! traffic (in registers the payload rides at key width, converting on load
//! and store for one instruction per vector), or a full `u64` payload
//! (K64V64), where the conversions are identities and fold away. An index
//! payload (`0..n as u32`) turns this into an argsort, and an inline handle or
//! pointer payload skips the apply-permutation pass entirely.
//!
//! # Integer keys only
//!
//! The key and payload elements are bounded to integers. This is not a
//! temporary limitation but a design decision shared with
//! [`crate::cached_key`]: float keys map onto unsigned bits through an
//! order-preserving transform (`ordered_key_*`), which pins down NaN and
//! signed-zero behavior in one user-visible place and keeps the sort itself
//! monomorphic. It is also what makes the narrow-payload load/store cast
//! bit-exact: integer widen/truncate round-trips, a float conversion would
//! rewrite the payload.
//!
//! # Unstable
//!
//! Equal keys may reorder, and their payloads travel with them. For a stable
//! K32V32-shaped sort use [`crate::cached_key`], whose index tiebreak makes
//! stability free.

use thermite::element::IntegerElement;
use thermite::prelude::*;
use thermite::sort::SortOrder;
use thermite::vector::CastVector;

use crate::kv_base::{base_case_kv, kv_max_len};
use crate::merge::MergeVector;
use crate::partition::{partition_equal_kv_uniform, partition_kv};
use crate::quicksort::{assume_split, choose_pivot, sorts_strictly_before};
use crate::runs::{is_ordered, is_reverse_ordered};
use crate::{Ascending, vector_sort_loses};

/// Bound bundle for the key-value entry points: `VK` is the key vector, `PM`
/// the payload's memory vector, lane counts equal, elements integer, and the
/// key vector convertible to the payload's memory type (identity when the
/// widths match).
pub trait KvVectors<PM>: MergeVector<Element: IntegerElement> + CastVector<PM> {}
impl<PM, VK: MergeVector<Element: IntegerElement> + CastVector<PM>> KvVectors<PM> for VK {}

/// Sort `keys` in `O` order, moving `vals` with them. See the [module
/// docs](self) for the contract. `Element` bounds are integers on both sides.
///
/// The same quicksort as [`crate::sort_by`]: entry run detection, recursive
/// pseudomedian pivot, `ancestor_pivot` duplicate handling, heapsort depth
/// fallback, instantiated over the two-stream partition. ISAs where the
/// vector path cannot pay for itself run the heapsort directly: it is the
/// one allocation-free scalar path that moves both slices.
///
/// # Panics
///
/// If the slices' lengths differ.
#[thermite::dispatch(VK)]
pub fn sort_kv_by<VK, PM, O: SortOrder>(keys: &mut [VK::Element], vals: &mut [PM::Element])
where
    VK: KvVectors<PM>,
    PM: GenericVector<Lanes = VK::Lanes>,
    PM::Element: IntegerElement,
{
    // A plain message: `assert_eq!`'s formatting can keep a dispatched body from inlining
    // into its trampoline, which would compile it at the baseline ISA.
    assert!(keys.len() == vals.len(), "key and payload slices must have equal length");

    if const { vector_sort_loses(VK::ISA) } {
        heapsort_kv::<VK, _, O>(keys, vals);
        return;
    }

    // Run detection at entry only, on the keys, and the payload follows. See
    // `crate::quicksort` for why per-level detection loses.
    if is_ordered::<VK, O>(keys) {
        return;
    }
    if is_reverse_ordered::<VK, O>(keys) {
        keys.reverse();
        vals.reverse();
        return;
    }

    let depth = 2 * (usize::BITS - keys.len().leading_zeros()) as usize;
    recurse_kv::<VK, PM, O>(keys, vals, None, depth);
}

/// [`sort_kv_by`] ascending.
#[thermite::dispatch(VK)]
pub fn sort_kv<VK, PM>(keys: &mut [VK::Element], vals: &mut [PM::Element])
where
    VK: KvVectors<PM>,
    PM: GenericVector<Lanes = VK::Lanes>,
    PM::Element: IntegerElement,
{
    sort_kv_by::<VK, PM, Ascending>(keys, vals);
}

/// The recursion, a mirror of `quicksort::recurse` over two streams. The
/// control flow is kept line-for-line parallel on purpose. When editing one,
/// edit the other.
#[thermite::dispatch(VK)]
fn recurse_kv<VK, PM, O: SortOrder>(
    keys: &mut [VK::Element],
    vals: &mut [PM::Element],
    ancestor_pivot: Option<VK::Element>,
    depth: usize,
) where
    VK: KvVectors<PM>,
    PM: GenericVector<Lanes = VK::Lanes>,
    PM::Element: IntegerElement,
{
    let mut keys = keys;
    let mut vals = vals;
    let mut depth = depth;
    let mut ancestor_pivot = ancestor_pivot;
    loop {
        // The two streams enter equal-length and are only ever split at the
        // same point, but each iteration reslices them separately and the
        // optimizer cannot see the invariant across the `#[dispatch]`
        // boundaries. Without stating it, every `vals` reslice below keeps
        // a bounds check (same reasoning as `assume_split`).
        debug_assert_eq!(keys.len(), vals.len());
        // SAFETY: the invariant above.
        unsafe { core::hint::assert_unchecked(keys.len() == vals.len()) };

        if keys.len() <= kv_max_len::<VK>() {
            base_case_kv::<VK, PM, O>(keys, vals);
            return;
        }

        if depth == 0 {
            heapsort_kv::<VK, _, O>(keys, vals);
            return;
        }
        depth -= 1;

        let pivot_val = choose_pivot::<VK, O>(keys);
        let pivot = VK::splat(pivot_val);

        let equal_run = match ancestor_pivot {
            Some(p) => !sorts_strictly_before::<VK, O>(&p, &pivot_val),
            None => false,
        };

        if equal_run {
            let (num_le, right_uniform) = partition_equal_kv_uniform::<VK, PM, O>(keys, vals, pivot);
            // SAFETY: a partition returns a split point within its range.
            unsafe { assume_split(num_le, keys.len()) };
            if num_le == keys.len() {
                return;
            }
            if right_uniform {
                // The remaining keys are one value: sorted in place, payloads
                // already attached. See `quicksort::recurse`.
                return;
            }
            keys = &mut keys[num_le..];
            vals = &mut vals[num_le..];
            ancestor_pivot = None;
            continue;
        }

        let split = partition_kv::<VK, PM, O>(keys, vals, pivot);
        // SAFETY: as above.
        unsafe { assume_split(split, keys.len()) };

        if split == 0 {
            let (num_le, right_uniform) = partition_equal_kv_uniform::<VK, PM, O>(keys, vals, pivot);
            // SAFETY: as above.
            unsafe { assume_split(num_le, keys.len()) };
            if num_le == keys.len() {
                return;
            }
            if right_uniform {
                return;
            }
            keys = &mut keys[num_le..];
            vals = &mut vals[num_le..];
            ancestor_pivot = None;
            continue;
        }

        let (kl, kr) = keys.split_at_mut(split);
        let (vl, vr) = vals.split_at_mut(split);
        if kl.len() < kr.len() {
            recurse_kv::<VK, PM, O>(kl, vl, ancestor_pivot, depth);
            keys = kr;
            vals = vr;
            ancestor_pivot = Some(pivot_val);
        } else {
            recurse_kv::<VK, PM, O>(kr, vr, Some(pivot_val), depth);
            keys = kl;
            vals = vl;
        }
    }
}

/// `O(n log n)` fallback moving both slices. See `quicksort::heapsort` for
/// why `inline(never)` and why heapsort.
#[inline(never)]
fn heapsort_kv<VK: NumericVector, P, O: SortOrder>(keys: &mut [VK::Element], vals: &mut [P])
where
    VK::Element: PartialOrd,
{
    let after = |x: &VK::Element, y: &VK::Element| if const { O::IS_ASCENDING } { x > y } else { x < y };

    // Reslice so the optimizer sees the two lengths agree. Without this,
    // every `vals` access in the sift keeps its own bounds check.
    let n = keys.len();
    let vals = &mut vals[..n];
    for start in (0..n / 2).rev() {
        sift_down_kv::<VK, P>(keys, vals, start, n, &after);
    }
    for end in (1..n).rev() {
        keys.swap(0, end);
        vals.swap(0, end);
        sift_down_kv::<VK, P>(keys, vals, 0, end, &after);
    }
}

#[inline(always)]
fn sift_down_kv<VK: NumericVector, P>(
    keys: &mut [VK::Element],
    vals: &mut [P],
    mut root: usize,
    end: usize,
    after: &impl Fn(&VK::Element, &VK::Element) -> bool,
) {
    loop {
        let mut child = 2 * root + 1;
        if child >= end {
            return;
        }
        if child + 1 < end && after(&keys[child + 1], &keys[child]) {
            child += 1;
        }
        if after(&keys[child], &keys[root]) {
            keys.swap(root, child);
            vals.swap(root, child);
            root = child;
        } else {
            return;
        }
    }
}
