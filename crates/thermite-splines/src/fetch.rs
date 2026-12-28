//! Coefficient reads for lanes-as-points evaluation: per lane `l`, the window
//! `c[i_l .. i_l + 4]` of a width-4 basis, returned as four vectors (vector
//! `k` holds `c[i_l + k]` in lane `l`).
//!
//! Three strategies, all producing the same values:
//!
//! - [`gather4`]: four hardware gathers (or [`lookup`](GenericVector::lookup)
//!   permutes for tiny tables).
//! - [`transposed4`]: each lane's window is contiguous, so load it whole and
//!   transpose. Lanes are laid out window after window as one stream of
//!   `4 * LANES` elements, which [`deinterleave_radix_by::<4, 1>`](GenericVector::deinterleave_radix_by)
//!   turns into the four columns.
//! - [`window4`]: when every lane's window fits in `2 * LANES` consecutive
//!   coefficients (dense or sorted points), load those once and pick lanes with
//!   [`swizzle`](GenericVector::swizzle). Returns `None` otherwise.
//! - [`broadcast4`]: when every lane is in the same segment, four broadcasts.
//!   Returns `None` otherwise.
//!
//! Every function needs each `i_l + 4 <= coeffs.len()`, which `Knots::locate`
//! guarantees for a `Spline`'s own table.
//!
//! The [`Fetch`] strategies wrap these for [`Spline::eval_with`](crate::Spline::eval_with).

use thermite::generic_array::GenericArray;
use thermite::prelude::*;


use crate::SplineVector;
use thermite_curves::util::index_splat;

/// # Safety
///
/// Every lane of `i` must satisfy `i + 4 <= coeffs.len()`, and
/// `coeffs.len() <= i32::MAX`.
#[inline(always)]
#[thermite::no_panic]
pub unsafe fn gather4<V: SplineVector>(coeffs: &[V::Element], i: V::Unsigned) -> [V; 4] {
    let one = V::Unsigned::ONE;
    let (i1, i2) = (i + one, i + one + one);
    unsafe {
        [
            V::lookup_unchecked(coeffs, i),
            V::lookup_unchecked(coeffs, i1),
            V::lookup_unchecked(coeffs, i2),
            V::lookup_unchecked(coeffs, i2 + one),
        ]
    }
}

/// # Safety
///
/// As [`gather4`]. `V::LANES` must be 1, 2, or a multiple of 4.
#[inline(always)]
#[thermite::no_panic]
pub unsafe fn transposed4<V: SplineVector>(coeffs: &[V::Element], i: V::Unsigned) -> [V; 4] {
    unsafe { transposed4_at(coeffs, &lane_offsets::<V>(i)) }
}

/// Each lane of `i` as a `usize`, for scalar addressing. Computed once, it
/// serves every table indexed by the same `i` (the coordinates of a curve).
#[inline(always)]
#[thermite::no_panic]
pub fn lane_offsets<V: SplineVector>(i: V::Unsigned) -> GenericArray<usize, V::Lanes> {
    let mut idx = GenericArray::<<V::Unsigned as GenericVector>::Element, V::Lanes>::default();
    // SAFETY: `idx` holds exactly LANES elements.
    unsafe { i.store_unaligned(idx.as_mut_ptr()) };
    let mut out = GenericArray::<usize, V::Lanes>::default();
    let mut l = 0;
    while l < V::LANES {
        out[l] = idx[l].try_into().unwrap_or(0);
        l += 1;
    }
    out
}

/// [`transposed4`] from precomputed [`lane_offsets`].
///
/// # Safety
///
/// As [`transposed4`], for the lanes the offsets came from.
#[inline(always)]
#[thermite::no_panic]
pub unsafe fn transposed4_at<V: SplineVector>(coeffs: &[V::Element], idx: &GenericArray<usize, V::Lanes>) -> [V; 4] {
    let p = coeffs.as_ptr();
    #[inline(always)]
    fn lane<N: thermite::generic_array::ArrayLength>(idx: &GenericArray<usize, N>, l: usize) -> usize {
        idx[l]
    }

    // SAFETY (all arms): lane l reads p[i_l .. i_l + 4], in bounds by
    // the caller's contract. Unmasked loads below read only inside a window.
    unsafe {
        if const { V::LANES == 1 } {
            let i0 = lane(&idx, 0);
            [
                V::load(p.add(i0)),
                V::load(p.add(i0 + 1)),
                V::load(p.add(i0 + 2)),
                V::load(p.add(i0 + 3)),
            ]
        } else if const { V::LANES == 2 } {
            let (i0, i1) = (lane(&idx, 0), lane(&idx, 1));
            V::deinterleave_radix_by::<4, 1>([
                V::load(p.add(i0)),
                V::load(p.add(i0 + 2)),
                V::load(p.add(i1)),
                V::load(p.add(i1 + 2)),
            ])
        } else if const { V::BLOCK_LANES == 2 && V::LANES >= 4 } {
            // 2-element blocks (f64): a window is two blocks. Row (h, r) holds
            // block h of lane 2q + r's window in block q. One in-block
            // interleave of rows (h, 0) and (h, 1) gives taps 2h and 2h + 1.
            let mut rows = [V::ZERO; 4];
            for (n, row) in rows.iter_mut().enumerate() {
                let (h, r) = (n / 2, n % 2);
                let mut blocks = V::ZERO.to_blocks();
                for (q, b) in blocks.iter_mut().enumerate() {
                    *b = <V::Block as GenericVector>::load(p.add(lane(idx, 2 * q + r) + 2 * h));
                }
                *row = V::from_blocks(blocks);
            }
            [
                rows[0].interleave_lower_in_blocks(rows[1]),
                rows[0].interleave_upper_in_blocks(rows[1]),
                rows[2].interleave_lower_in_blocks(rows[3]),
                rows[2].interleave_upper_in_blocks(rows[3]),
            ]
        } else if const { V::LANES == 4 } {
            V::deinterleave_radix_by::<4, 1>([
                V::load(p.add(lane(&idx, 0))),
                V::load(p.add(lane(&idx, 1))),
                V::load(p.add(lane(&idx, 2))),
                V::load(p.add(lane(&idx, 3))),
            ])
        } else if const { V::BLOCK_LANES == 4 } {
            // LANES = 4m with 4-element blocks (f32): block q of row j is lane
            // 4q + j's whole window (one 16-byte load), then a 4x4 transpose
            // inside every block lands tap k of lane 4q + r in block q, lane r.
            let mut rows = [V::ZERO; 4];
            for (j, row) in rows.iter_mut().enumerate() {
                let mut blocks = V::ZERO.to_blocks();
                for (q, b) in blocks.iter_mut().enumerate() {
                    *b = <V::Block as GenericVector>::load(p.add(lane(idx, 4 * q + j)));
                }
                *row = V::from_blocks(blocks);
            }
            let (t0, t1) = (
                rows[0].interleave_lower_in_blocks(rows[2]),
                rows[0].interleave_upper_in_blocks(rows[2]),
            );
            let (t2, t3) = (
                rows[1].interleave_lower_in_blocks(rows[3]),
                rows[1].interleave_upper_in_blocks(rows[3]),
            );
            [
                t0.interleave_lower_in_blocks(t2),
                t0.interleave_upper_in_blocks(t2),
                t1.interleave_lower_in_blocks(t3),
                t1.interleave_upper_in_blocks(t3),
            ]
        } else {
            // LANES = 4m: stream vector j holds the windows of lanes jm .. jm + m,
            // lane jm + q's window in lanes [4q, 4q + 4). A masked load from
            // `p + i - 4q` reads exactly that window. The masked-off lanes may lie
            // outside `coeffs` and are never touched, hence the wrapping pointer
            // arithmetic.
            let m = V::LANES / 4;
            let iota = V::Unsigned::indexed();
            let four = index_splat::<V>(4);
            let mut rows = [V::ZERO; 4];
            for (j, row) in rows.iter_mut().enumerate() {
                let mut lo = V::Unsigned::ZERO;
                for q in 0..m {
                    let hi = lo + four;
                    let mask: V::Mask = (iota.cmp_ge(lo) & iota.cmp_lt(hi)).cast();
                    let ptr = p.wrapping_add(lane(&idx, j * m + q)).wrapping_sub(4 * q);
                    *row = V::load_m(*row, mask, ptr);
                    lo = hi;
                }
            }
            V::deinterleave_radix_by::<4, 1>(rows)
        }
    }
}

/// `None` unless every window lies in one run of `2 * LANES` coefficients
/// that is itself inside `coeffs`. Always `None` below 4 lanes.
///
/// # Safety
///
/// As [`gather4`].
#[inline(always)]
#[thermite::no_panic]
pub unsafe fn window4<V: SplineVector>(coeffs: &[V::Element], i: V::Unsigned) -> Option<[V; 4]> {
    if const { V::LANES < 4 } {
        return None;
    }
    let lo: usize = i.min_element().try_into().unwrap_or(0);
    let hi: usize = i.max_element().try_into().unwrap_or(0);
    let span = 2 * V::LANES;
    if hi - lo + 4 > span || lo + span > coeffs.len() {
        return None;
    }
    // SAFETY: lo + 2 * LANES <= coeffs.len().
    let (a, b) = unsafe {
        let p = coeffs.as_ptr().add(lo);
        (V::load(p), V::load(p.add(V::LANES)))
    };
    let one = V::Unsigned::ONE;
    let r0 = i - index_splat::<V>(lo);
    let (r1, r2) = (r0 + one, r0 + one + one);
    Some([
        a.swizzle(b, r0),
        a.swizzle(b, r1),
        a.swizzle(b, r2),
        a.swizzle(b, r2 + one),
    ])
}

/// `None` unless every lane is in the same segment.
///
/// # Safety
///
/// As [`gather4`].
#[inline(always)]
#[thermite::no_panic]
pub unsafe fn broadcast4<V: SplineVector>(coeffs: &[V::Element], i: V::Unsigned) -> Option<[V; 4]> {
    if !i.cmp_eq(i.broadcast::<0>()).all() {
        return None;
    }
    let i0: usize = i.extract::<0>().try_into().unwrap_or(0);
    // SAFETY: i0 + 4 <= coeffs.len().
    unsafe {
        let p = coeffs.as_ptr().add(i0);
        Some([
            V::splat(*p),
            V::splat(*p.add(1)),
            V::splat(*p.add(2)),
            V::splat(*p.add(3)),
        ])
    }
}

/// A coefficient-read strategy for width-4 bases.
///
/// Reads go through a prepared form of the window starts, so tables indexed
/// alike (a curve's coordinates) prepare once and read many times.
#[thermite::no_panic_all]
pub trait Fetch {
    /// The window starts in the form the reads want.
    type Prepared<V: SplineVector>;

    fn prepare<V: SplineVector>(i: V::Unsigned) -> Self::Prepared<V>;

    /// # Safety
    ///
    /// As [`gather4`], for the starts `p` was prepared from.
    unsafe fn fetch4_at<V: SplineVector>(coeffs: &[V::Element], p: &Self::Prepared<V>) -> [V; 4];

    /// # Safety
    ///
    /// As [`gather4`].
    #[inline(always)]
    unsafe fn fetch4<V: SplineVector>(coeffs: &[V::Element], i: V::Unsigned) -> [V; 4] {
        unsafe { Self::fetch4_at::<V>(coeffs, &Self::prepare::<V>(i)) }
    }
}

/// [`gather4`].
#[derive(Debug, Clone, Copy, Default)]
pub struct Gather;

/// [`transposed4`].
#[derive(Debug, Clone, Copy, Default)]
pub struct Transposed;

/// [`window4`], falling back to [`transposed4`].
#[derive(Debug, Clone, Copy, Default)]
pub struct Window;

/// [`broadcast4`], falling back to [`transposed4`].
#[derive(Debug, Clone, Copy, Default)]
pub struct Broadcast;

#[thermite::no_panic_all]
impl Fetch for Gather {
    type Prepared<V: SplineVector> = V::Unsigned;

    #[inline(always)]
    fn prepare<V: SplineVector>(i: V::Unsigned) -> V::Unsigned {
        i
    }

    #[inline(always)]
    unsafe fn fetch4_at<V: SplineVector>(coeffs: &[V::Element], i: &V::Unsigned) -> [V; 4] {
        unsafe { gather4(coeffs, *i) }
    }
}

#[thermite::no_panic_all]
impl Fetch for Transposed {
    type Prepared<V: SplineVector> = GenericArray<usize, V::Lanes>;

    #[inline(always)]
    fn prepare<V: SplineVector>(i: V::Unsigned) -> GenericArray<usize, V::Lanes> {
        lane_offsets::<V>(i)
    }

    #[inline(always)]
    unsafe fn fetch4_at<V: SplineVector>(coeffs: &[V::Element], p: &GenericArray<usize, V::Lanes>) -> [V; 4] {
        unsafe { transposed4_at(coeffs, p) }
    }
}

#[thermite::no_panic_all]
impl Fetch for Window {
    type Prepared<V: SplineVector> = V::Unsigned;

    #[inline(always)]
    fn prepare<V: SplineVector>(i: V::Unsigned) -> V::Unsigned {
        i
    }

    #[inline(always)]
    unsafe fn fetch4_at<V: SplineVector>(coeffs: &[V::Element], i: &V::Unsigned) -> [V; 4] {
        let i = *i;
        unsafe {
            match window4(coeffs, i) {
                Some(c) => c,
                None => transposed4(coeffs, i),
            }
        }
    }
}

#[thermite::no_panic_all]
impl Fetch for Broadcast {
    type Prepared<V: SplineVector> = V::Unsigned;

    #[inline(always)]
    fn prepare<V: SplineVector>(i: V::Unsigned) -> V::Unsigned {
        i
    }

    #[inline(always)]
    unsafe fn fetch4_at<V: SplineVector>(coeffs: &[V::Element], i: &V::Unsigned) -> [V; 4] {
        let i = *i;
        unsafe {
            match broadcast4(coeffs, i) {
                Some(c) => c,
                None => transposed4(coeffs, i),
            }
        }
    }
}
