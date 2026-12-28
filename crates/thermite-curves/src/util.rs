//! Small SIMD helpers shared with `thermite-splines`. Not a stable API.

use thermite::prelude::*;
use thermite::vector::RawIntegerVector;

use crate::CurveVector;

/// Lanes `start .. start + LANES` of `s`. Lanes outside `s` are 0 and never
/// read (masked load, so `start` may be negative or run past the end).
#[inline(always)]
#[thermite::no_panic]
pub fn load_window<V: CurveVector>(s: &[V::Element], start: isize) -> V {
    let (len, l) = (s.len() as isize, V::LANES as isize);
    let skip = (-start).clamp(0, l) as usize;
    let keep = (len - start).clamp(0, l) as usize;
    let mask = V::suffix_mask(V::LANES - skip) & V::prefix_mask(keep);
    // SAFETY: only lanes inside `s` are enabled. The pointer is formed with
    // `wrapping_offset` and the disabled lanes are never accessed.
    unsafe { V::load_z(mask, s.as_ptr().wrapping_offset(start)) }
}

/// Whether `count` elements from `start` fit in `len`: `start + count <= len`,
/// without the sum, which could wrap.
#[inline(always)]
const fn lanes_fit(start: usize, count: usize, len: usize) -> bool {
    count <= len && start <= len - count
}

/// Stores the first `count` lanes of `v` at `s[start..]`. A plain store when the
/// whole vector fits: masked stores are microcoded on AMD.
#[inline(always)]
pub fn store_lanes<V: CurveVector>(v: V, s: &mut [V::Element], start: usize, count: usize) {
    let count = count.min(V::LANES);
    assert!(lanes_fit(start, count, s.len()), "store_lanes out of bounds");
    // SAFETY: lanes below `count` land inside `s` (checked above).
    unsafe {
        if count == V::LANES {
            v.store_unaligned(s.as_mut_ptr().add(start));
        } else {
            v.store_masked(V::prefix_mask(count), s.as_mut_ptr().wrapping_add(start));
        }
    }
}

/// `v[l - k]` in lane `l >= k`, `fill` below.
#[inline(always)]
#[thermite::no_panic]
pub fn shift_up<V: CurveVector>(v: V, k: usize, fill: V) -> V {
    let iota = V::Unsigned::indexed();
    let kk = index_splat::<V>(k);
    // Lanes below `k` wrap to huge indices: an unspecified but safe value,
    // replaced by `fill`.
    let moved = v.permutev(iota - kk);
    let keep: V::Mask = iota.cmp_ge(kk).cast();
    keep.select(moved, fill)
}

/// A float vector holding integers in `$[0, 2^{31})$` as table indices.
///
/// Goes through the signed fast convert: one instruction for f32 on x86 (there
/// is no unsigned one below AVX-512), and an add and subtract for f64 on AVX2.
#[inline(always)]
#[thermite::no_panic]
pub fn index_from_float<V: CurveVector>(i: V) -> V::Unsigned {
    i.fast_to_signed_integer().cast_unsigned()
}

/// `n` splatted into `V`'s index vector.
#[inline(always)]
pub fn index_splat<V: CurveVector>(n: usize) -> V::Unsigned {
    V::Unsigned::splat(n.try_into().ok().expect("index fits the lane type"))
}
