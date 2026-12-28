//! One transform of `N = N1 * N2` (`N1, N2 >= LANES`) as two lane-batched passes: the
//! vectorized four-step. It runs the smooth single-signal lengths the planar prologue cannot
//! split (odd `N`, or `N` not a multiple of `LANES^2`), and every large `N`, where its two
//! full read+write passes beat the planar path's one pass per stage.
//!
//! With `n = n1 + N1 n2` and `k = k2 + N2 k1`:
//!
//! ```text
//! X[k2 + N2 k1] = sum_{n1} W_N^{n1 k2} W_{N1}^{n1 k1} sum_{n2} x[n1 + N1 n2] W_{N2}^{n2 k2}
//! ```
//!
//! * **Pass A**, per group of `LANES` consecutive `n1` (a column strip): `LANES` consecutive
//!   AoS values at `x[n1_0 + N1 n2]` are one deinterleaving load, so the inner sums are a
//!   batched length-`N2` Stockham transform with lane = `n1`. Each result is multiplied by the
//!   cross twiddle and `LANES x LANES` tiles are transposed into lane = `k2`.
//! * **Pass B**, per tile of `LANES` consecutive `k2`: a batched length-`N1` transform with
//!   lane = `k2`, whose block `k1` is stored as `LANES` contiguous AoS values at
//!   `X[k2_0 + N2 k1]`.
//!
//! A ragged last group (tile) starts at `N1 - LANES` (`N2 - LANES`) and overlaps the one
//! before it: the overlapped lanes recompute the same values from the same inputs, so their
//! duplicate stores are harmless. Pass A reads the whole input before pass B writes any of
//! it, so the transform is in place.
//!
//! **Large `N`** (at least [`stream_bytes`] of signal) changes three things:
//!
//! * Pass A gathers [`STRIPS`] adjacent strips per row and pass B scatters [`STRIPS`]
//!   adjacent tiles per row. Each row is then one wider contiguous access instead of a page
//!   (and TLB entry) per block, and pass A prefetches the next strips' rows.
//! * The cross twiddle is two-level: `W_N^{(n1_0 + l) k2} = W_N^{n1_0 k2} W_N^{l k2}`, a
//!   per-group scalar times a per-lane vector, so the table is `N / LANES + N2 LANES` entries
//!   instead of `N`.
//! * From [`nt_bytes`], both passes write with non-temporal stores, and the split prefers
//!   the longer pass-B transform on a tie (fewer rows per pass-A strip).
//!
//! # Lane-major batches
//!
//! [`LaneMajorTwoPass`] is the same four-step for [`Plan::execute_batched`](crate::Plan) data, where
//! a block already holds `LANES` independent transforms' values of one bin. Pass A gathers
//! [`LANE_MAJOR_STRIPS`] adjacent columns `n1` per row into contiguous strips (no
//! deinterleave), runs a length-`N2` chain on each, and stores block `k2` of column `n1`, times
//! the scalar cross twiddle `W_N^{n1 k2}`, to `inter[k2 N1 + n1]`. Pass B runs a length-`N1`
//! chain on each row `k2` of `inter` and stores block `k1` to `data[k2 + N2 k1]`, adjacent
//! rows' blocks as one run. No tile transpose: block indices move, lanes never do.
//!
//! Below [`lane_major_in_place_bytes`] per group it runs **in place**, with no `N`-block
//! intermediate: pass A writes back into the columns it gathered, and pass B gathers each band
//! of rows into a small buffer and writes its output slots, first moving any unread input
//! still there into a slot the band freed (`pass_b_in_place`). The moves cost about half a
//! pass of traffic, which pays only while the group fits the L3 and group plus intermediate
//! would not.
//!
//! # Destroying the input
//!
//! An out-of-place call that may clobber its input ([`crate::InputPolicy::Destroy`]) keeps the
//! intermediate there: pass A writes back over what it gathered, pass B reads it and writes the
//! output. No `N`-sized scratch, and two buffers in the footprint instead of three. The single
//! form takes it below [`single_destroy_bytes`] (beyond it the preserving form's streaming
//! intermediate is faster). The lane-major form always takes it.

use alloc::boxed::Box;
use alloc::vec::Vec;

use thermite::prelude::{GenericVector, NumericVector};
use thermite_complex::Complex;
use thermite_complex::prelude::ComplexVector;

use crate::algorithm::single::AosComplex;
use crate::algorithm::stockham::{
    NoPost, NoTrace, RealElement, StageSink, schedule_mixed_max, splat_twiddle, stockham_body,
};
use crate::common::Radix;
use crate::policy::PlanGen;
use crate::tuning::{lane_major_bytes, lane_major_in_place_bytes, nt_bytes, single_destroy_bytes, stream_bytes};
use crate::{Direction, FftReal, twiddles};

/// Strips (tiles) per row access in the large-`N` form.
pub const STRIPS: usize = 4;

/// The first lane of group `g` over an extent of `n`: `g * lanes`, pulled back to `n - lanes`
/// for a ragged last group. Requires `n >= lanes`.
#[inline(always)]
const fn group_start(g: usize, lanes: usize, n: usize) -> usize {
    let s = g * lanes;
    if s + lanes > n { n - lanes } else { s }
}

/// Whether every pass-B store offset `group_start(t, lanes, n2) + n2 * k1` is a multiple of
/// `lanes`.
#[inline(always)]
const fn rows_aligned(n2: usize, lanes: usize) -> bool {
    n2.is_multiple_of(lanes)
}

/// Plan-time data for one two-pass transform.
#[derive(Debug)]
pub struct TwoPass<E: FftReal> {
    /// Transform length `N = N1 * N2`.
    pub len: usize,
    /// The lane count the cross-twiddle table is laid out for.
    pub lanes: usize,
    /// Pass B's transform length (the lane dimension of pass A).
    pub n1: usize,
    /// Pass A's transform length (the lane dimension of pass B).
    pub n2: usize,
    /// Pass B's Stockham schedule (length `N1`).
    pub sched1: Box<[Radix]>,
    /// Pass B's twiddles.
    pub tw1: Box<[Complex<E>]>,
    /// Pass A's Stockham schedule (length `N2`).
    pub sched2: Box<[Radix]>,
    /// Pass A's twiddles.
    pub tw2: Box<[Complex<E>]>,
    /// Cross twiddles, real parts, lane-major. Flat (`coarse` empty):
    /// `[(g * N2 + k2) * LANES + l] = re W_N^{(n1_0(g) + l) k2}`. Two-level:
    /// `[k2 * LANES + l] = re W_N^{l k2}`.
    pub cross_re: Box<[E]>,
    /// Cross twiddles, imaginary parts, paired with [`Self::cross_re`].
    pub cross_im: Box<[E]>,
    /// Two-level coarse factors `[g * N2 + k2] = W_N^{n1_0(g) k2}`, or empty for the flat table.
    pub coarse: Box<[Complex<E>]>,
    /// Strips (tiles) per row access: [`STRIPS`] in the large-`N` form, else 1.
    pub strips: usize,
    /// Whether both passes store non-temporally.
    pub nt: bool,
    /// Signal bytes below which a destroying run keeps its intermediate in the input
    /// ([`single_destroy_bytes`]).
    pub destroy_below: usize,
}

impl<E: FftReal> TwoPass<E> {
    /// Plan `len` at `lanes` lanes, or `None` when `len` has no factorization `N1 * N2` with
    /// both factors at least `lanes`, or a prime factor above [`Radix::MAX_PRIME`].
    #[must_use]
    pub fn new(len: usize, lanes: usize, dir: Direction) -> Option<Self> {
        Self::new_with(len, lanes, dir, &PlanGen::default())
    }

    /// [`TwoPass::new`] under `g`'s policy.
    pub(crate) fn new_with(len: usize, lanes: usize, dir: Direction, pg: &PlanGen<E>) -> Option<Self> {
        let (n1, n2) = Self::factors_max(len, lanes, pg.max_prime)?;

        let sched1 = schedule_mixed_max(n1, pg.max_prime)?;
        let sched2 = schedule_mixed_max(n2, pg.max_prime)?;
        let tw1 = twiddles::build_stockham_with::<E>(n1, &sched1, dir, pg);
        let tw2 = twiddles::build_stockham_with::<E>(n2, &sched2, dir, pg);

        let bytes = len * size_of::<Complex<E>>();
        let large = bytes >= stream_bytes();
        let groups = n1.div_ceil(lanes);

        // Flat: one row per (group, k2). Two-level: one row per k2, plus the coarse factors.
        let two_level = large || pg.compact;
        let rows = if two_level { n2 } else { groups * n2 };
        let mut cross_re = Vec::with_capacity(rows * lanes);
        let mut cross_im = Vec::with_capacity(rows * lanes);
        let mut coarse = Vec::with_capacity(if two_level { groups * n2 } else { 0 });
        for g in 0..groups {
            let n1_0 = group_start(g, lanes, n1);
            for k2 in 0..n2 {
                if two_level {
                    coarse.push(pg.twiddle(n1_0 * k2 % len, len, dir));
                }
                if !two_level || g == 0 {
                    let base = if two_level { 0 } else { n1_0 };
                    for l in 0..lanes {
                        let w = pg.twiddle((base + l) * k2 % len, len, dir);
                        cross_re.push(w.re);
                        cross_im.push(w.im);
                    }
                }
            }
        }

        Some(Self {
            len,
            lanes,
            n1,
            n2,
            sched1: sched1.into_boxed_slice(),
            tw1,
            sched2: sched2.into_boxed_slice(),
            tw2,
            cross_re: cross_re.into_boxed_slice(),
            cross_im: cross_im.into_boxed_slice(),
            coarse: coarse.into_boxed_slice(),
            strips: if large { STRIPS } else { 1 },
            nt: bytes >= nt_bytes(),
            destroy_below: single_destroy_bytes(),
        })
    }

    /// The split `(N1, N2)` [`TwoPass::new`] would use: the divisor nearest `sqrt(N)` with both
    /// sides at least `lanes`, for smooth `N`. On a tie the smaller `N1` wins, or from
    /// [`nt_bytes`] the larger.
    #[must_use]
    pub fn factors(len: usize, lanes: usize) -> Option<(usize, usize)> {
        Self::factors_max(len, lanes, Radix::MAX_PRIME)
    }

    /// [`TwoPass::factors`] with generic prime stages only up to `max_prime`.
    #[must_use]
    pub fn factors_max(len: usize, lanes: usize, max_prime: usize) -> Option<(usize, usize)> {
        if !matches!(lanes, 2 | 4 | 8 | 16) || !crate::algorithm::stockham::is_smooth_max(len, max_prime) {
            return None;
        }

        let wide = len * size_of::<Complex<E>>() >= nt_bytes();
        let mut best: Option<usize> = None;
        let mut d = lanes;
        while d * lanes <= len {
            if len.is_multiple_of(d)
                && best.is_none_or(|b| {
                    let (dd, db) = (d.abs_diff(len / d), b.abs_diff(len / b));
                    dd < db || (wide && dd == db)
                })
            {
                best = Some(d);
            }
            d += 1;
        }

        best.map(|n1| (n1, len / n1))
    }

    /// Blocks each of the `work` and `scratch` buffers must hold: pass B's tile-major buffer in
    /// `work`, and pass A's strips plus one ping-pong buffer, then pass B's scratch, in `scratch`.
    #[must_use]
    pub const fn blocks(&self) -> usize {
        let b = self.n2.div_ceil(self.lanes) * self.n1;
        let a = (self.strips + 1) * self.n2;
        let s = if a > self.n1 { a } else { self.n1 };
        if b > s { b } else { s }
    }

    /// Whether a destroying `execute` keeps its intermediate in the input: no ragged group
    /// or tile, so every pass-A tile lands exactly on input rows it has read, and the signal
    /// is below [`Self::destroy_below`].
    #[must_use]
    pub const fn destroys(&self) -> bool {
        self.n1.is_multiple_of(self.lanes)
            && self.n2.is_multiple_of(self.lanes)
            && self.len * size_of::<Complex<E>>() < self.destroy_below
    }

    /// [`Self::blocks`] for a destroying run: `work` holds only the [`Self::strips`] tiles pass B
    /// gathers back out of the input.
    #[must_use]
    pub const fn destroy_blocks(&self) -> usize {
        let b = self.strips * self.n1;
        let a = (self.strips + 1) * self.n2;
        let s = if a > self.n1 { a } else { self.n1 };
        if b > s { b } else { s }
    }
}

/// Pass B's output: block `k1` as `LANES` contiguous AoS values at `out + N2 * k1`.
struct StridedAos<C: AosComplex> {
    out: *mut Complex<RealElement<C>>,
    stride: usize,
    /// Non-temporal stores. Requires `out` aligned to the component vector and `stride` a
    /// multiple of LANES.
    nt: bool,
}

impl<C: AosComplex> StageSink<C> for StridedAos<C> {
    #[inline(always)]
    unsafe fn put(&mut self, idx: usize, value: C) {
        // SAFETY: `idx < N1` and the tile starts at most `N2 - LANES`, so the store's last
        // value is below `N2 - 1 + N2 (N1 - 1) + 1 = N`.
        unsafe {
            let p = self.out.add(self.stride * idx);
            if self.nt {
                use thermite::prelude::*;
                // The interleaving `store`, split so each half streams.
                let (a, b) = value.re().interleave(value.im());
                let f = p.cast::<RealElement<C>>();
                a.store_streaming(f);
                b.store_streaming(f.add(C::LANES));
            } else {
                value.store(p);
            }
        }
    }
}

/// Stamps pass A's twiddle-and-transpose of one `R x R` tile, `R` = the lane count.
macro_rules! cross_tile {
    ($name:ident, $r:literal, [$($j:literal),*]) => {
        /// Rows `a[k0 + j]` times their cross twiddles, transposed so `out[l]` holds lane `l`'s
        /// row, stored to `b[l * stride]` (non-temporally when `nt`, else unaligned).
        ///
        /// # Safety
        ///
        /// `a` holds rows `k0..k0 + R`, `re`/`im` hold `R * R` values from the tile's table
        /// offset, `coarse` is null or holds `R` values, and `b + l * stride` is valid for one
        /// block for every `l < R` (aligned when `nt`).
        #[inline(always)]
        unsafe fn $name<C: AosComplex>(
            a: *const C,
            k0: usize,
            re: *const RealElement<C>,
            im: *const RealElement<C>,
            coarse: *const Complex<RealElement<C>>,
            b: *mut C,
            stride: usize,
            nt: bool,
        ) {
            // SAFETY: per the contract.
            unsafe {
                let rows = [$({
                    let w = C::from_parts(
                        <C::Real as GenericVector>::load_unaligned(re.add($j * $r)),
                        <C::Real as GenericVector>::load_unaligned(im.add($j * $r)),
                    );
                    let w = if coarse.is_null() { w } else { w * C::splat(*coarse.add($j)) };
                    *a.add(k0 + $j) * w
                }),*];

                let out = C::deinterleave_radix_by::<$r, 1>(rows);

                if nt {
                    $(out[$j].store_streaming_block(b.add($j * stride));)*
                } else {
                    $(b.add($j * stride).write_unaligned(out[$j]);)*
                }
            }
        }
    };
}

cross_tile!(cross_tile2, 2, [0, 1]);
cross_tile!(cross_tile4, 4, [0, 1, 2, 3]);
cross_tile!(cross_tile8, 8, [0, 1, 2, 3, 4, 5, 6, 7]);
cross_tile!(cross_tile16, 16, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]);

/// Run one transform of the length-`N` AoS signal at `src` into `aos_ptr` (pass A reads
/// `src`, pass B writes `aos_ptr`). `work` and `scratch` each hold at least
/// [`TwoPass::blocks`] blocks.
///
/// With `destroy`, `src` is scratch too: pass A writes each `LANES x LANES` tile back over the
/// input rows it gathered (row `k0 + j` of the tile to input row `k0 + j`, columns
/// `n1_0..n1_0 + LANES`), and pass B gathers each tile's `N1` blocks back out of input rows
/// `k0..k0 + LANES`. `work` then holds only the [`TwoPass::strips`] tiles in flight
/// ([`TwoPass::destroy_blocks`]).
///
/// `#[inline(always)]`: called from a `#[dispatch]` function.
///
/// # Safety
///
/// `src` and `aos_ptr` each hold `N` values and are equal or disjoint. With `destroy` they are
/// disjoint and `src` is writable.
///
/// # Panics
///
/// Panics if the lane count or lengths do not match the plan, or on `destroy` without
/// [`TwoPass::destroys`] or with `src == aos_ptr`.
#[inline(always)]
pub(crate) unsafe fn execute<C: AosComplex, const U: bool>(
    tp: &TwoPass<RealElement<C>>,
    src: *const Complex<RealElement<C>>,
    aos_ptr: *mut Complex<RealElement<C>>,
    work: &mut [C],
    scratch: &mut [C],
    dir: Direction,
    destroy: bool,
) where
    RealElement<C>: FftReal,
{
    let lanes = C::LANES;
    let (n1, n2) = (tp.n1, tp.n2);
    let (groups, tiles) = (n1.div_ceil(lanes), n2.div_ceil(lanes));
    let width = tp.strips;
    let two_level = !tp.coarse.is_empty();

    assert!(
        tp.lanes == lanes
            && width >= 1
            && work.len() >= if destroy { width * n1 } else { tiles * n1 }
            && (!destroy || (tp.destroys() && !core::ptr::eq(src, aos_ptr)))
            && scratch.len() >= (width + 1) * n2
            && scratch.len() >= n1
            && tp.cross_re.len() == if two_level { n2 * lanes } else { groups * n2 * lanes }
            && tp.cross_im.len() == tp.cross_re.len()
            && (!two_level || tp.coarse.len() == groups * n2),
        "two-pass buffers do not match the plan"
    );

    let bp = work.as_mut_ptr();
    // The input as blocks, for the destroying form (unaligned: plain AoS memory).
    let ib = src.cast_mut().cast::<C>();
    let g_blocks = n1 / lanes;

    // The streaming AoS store needs every row vector-aligned. Tile `t` stores row `k1` at
    // `group_start(t) + N2 k1` values, a multiple of LANES for every `t` and `k1` only when
    // LANES divides N2, so that and an aligned base are both required. Pass A stores whole
    // blocks into a block slice, aligned for any split. Destroying, it writes lines it has just
    // read, so it stores normally (streaming there measured slower).
    let nt_a = tp.nt && !destroy;
    let nt_b = tp.nt && rows_aligned(n2, lanes) && (aos_ptr as usize).is_multiple_of(align_of::<C>());

    // Pass A: `wc` strips gathered row by row, then transformed, twiddled and transposed
    // one at a time. One `stockham_body` and one tile call site for every width.
    let mut g0 = 0;
    while g0 < groups {
        let wc = if groups - g0 < width { groups - g0 } else { width };
        let (strips, b) = scratch[..(wc + 1) * n2].split_at_mut(wc * n2);
        let sp = strips.as_mut_ptr();

        let mut i = 0;
        while i < n2 {
            let mut w = 0;
            while w < wc {
                let n1_0 = group_start(g0 + w, lanes, n1);
                if width > 1 {
                    // The next strips' row `i`: a hint, so a pointer past the array is harmless.
                    thermite::backend::prefetch::prefetch::<3, false>(src.wrapping_add(n1_0 + n1 * i + wc * lanes).cast());
                }
                // SAFETY: n1_0 + LANES <= N1 and i < N2, so the load ends at most at N, and slot
                // `w * N2 + i` is inside `strips`.
                unsafe { sp.add(w * n2 + i).write(C::load(src.add(n1_0 + n1 * i))) };
                w += 1;
            }
            i += 1;
        }

        let mut w = 0;
        while w < wc {
            let g = g0 + w;
            let n1_0 = group_start(g, lanes, n1);
            let a = &mut strips[w * n2..(w + 1) * n2];

            let last = stockham_body::<C, U>(&mut *a, &mut *b, &tp.sched2, &tp.tw2, dir, &mut NoTrace);
            // SAFETY: `a`/`b` untouched since the body ran.
            unsafe { last.into_data(NoPost) };

            let ap = a.as_ptr();

            let mut t = 0;
            while t < tiles {
                let k0 = group_start(t, lanes, n2);

                // SAFETY: rows k0..k0 + LANES are below N2. The table holds LANES * LANES
                // values from its offset (and the coarse table LANES). The destination tile
                // row `t * N1 + n1_0 .. + LANES` is below `tiles * N1 <= work.len()`.
                // Destroying (no ragged groups or tiles, so k0 = t LANES and n1_0 = g LANES),
                // tile row `j` goes to input block `(k0 + j) N1 / LANES + g`, which this group
                // has already gathered.
                unsafe {
                    let (off, coarse) = if two_level {
                        (k0 * lanes, tp.coarse.as_ptr().add(g * n2 + k0))
                    } else {
                        ((g * n2 + k0) * lanes, core::ptr::null())
                    };
                    let (re, im) = (tp.cross_re.as_ptr().add(off), tp.cross_im.as_ptr().add(off));
                    let (dst, stride) = if destroy {
                        (ib.add(t * n1 + g), g_blocks)
                    } else {
                        (bp.add(t * n1 + n1_0), 1)
                    };

                    thermite::const_match! { C::LANES;
                        2 => cross_tile2::<C>(ap, k0, re, im, coarse, dst, stride, nt_a),
                        4 => cross_tile4::<C>(ap, k0, re, im, coarse, dst, stride, nt_a),
                        8 => cross_tile8::<C>(ap, k0, re, im, coarse, dst, stride, nt_a),
                        16 => cross_tile16::<C>(ap, k0, re, im, coarse, dst, stride, nt_a),
                        _ => unreachable!("no two-pass tile at {} lanes", C::LANES),
                    }
                }

                t += 1;
            }

            w += 1;
        }

        g0 += wc;
    }

    if nt_a {
        sfence();
    }

    // Pass B: `wc` tiles transformed in `work`, then stored row by row: row `k1` of adjacent
    // tiles is one contiguous run of `wc * LANES` values. The small form (one tile) stores
    // straight from the last stage instead. One `stockham_body` for every width.
    // Destroying, `work` holds only the `wc` tiles in flight (tile `t + w` at block `w N1`),
    // gathered back out of the input.
    let mut t = 0;
    while t < tiles {
        let wc = if tiles - t < width { tiles - t } else { width };

        let mut w = 0;
        while w < wc {
            if destroy {
                // Input rows `(t + w) LANES + j` hold the tile's blocks `g LANES + j` at block
                // `j N1 / LANES + g` of the span. Read them in memory order.
                // SAFETY: the span is the tile's `N1` blocks of the input (`destroys`, so
                // `tiles * N1 = N / LANES` blocks), and `w N1 + N1 <= width N1 <= work.len()`.
                unsafe {
                    let s = ib.add((t + w) * n1).cast_const();
                    let d = bp.add(w * n1);
                    let mut j = 0;
                    while j < lanes {
                        let mut g = 0;
                        while g < g_blocks {
                            d.add(g * lanes + j).write(s.add(j * g_blocks + g).read_unaligned());
                            g += 1;
                        }
                        j += 1;
                    }
                }
            }
            let b0 = if destroy { w * n1 } else { (t + w) * n1 };
            let data = &mut work[b0..b0 + n1];
            let last = stockham_body::<C, U>(&mut *data, &mut scratch[..n1], &tp.sched1, &tp.tw1, dir, &mut NoTrace);
            // SAFETY: `data`/`scratch` untouched since the body ran, and the sink writes
            // `aos`, which is distinct from both, inside its bounds per `StridedAos::put`.
            unsafe {
                if width == 1 {
                    let mut out = StridedAos::<C> {
                        out: aos_ptr.add(group_start(t + w, lanes, n2)),
                        stride: n2,
                        nt: nt_b,
                    };
                    last.into_sink(&mut out);
                } else {
                    last.into_data(NoPost);
                }
            }
            w += 1;
        }

        let mut k1 = 0;
        while width > 1 && k1 < n1 {
            let mut w = 0;
            while w < wc {
                let k0 = group_start(t + w, lanes, n2);
                let b0 = if destroy { w * n1 } else { (t + w) * n1 };
                // SAFETY: `b0 + k1 < work.len()`. The store is inside `aos` per
                // `StridedAos::put`, and `aos` is distinct from `work`.
                unsafe {
                    let mut out = StridedAos::<C> {
                        out: aos_ptr.add(k0),
                        stride: n2,
                        nt: nt_b,
                    };
                    out.put(k1, *bp.add(b0 + k1));
                }
                w += 1;
            }
            k1 += 1;
        }

        t += wc;
    }

    if nt_b {
        sfence();
    }
}

/// Columns per pass-A row access and rows per pass-B row store in [`LaneMajorTwoPass`].
pub const LANE_MAJOR_STRIPS: usize = 8;

/// The widest block any backend runs (16 `f32` lanes, 8 `f64` lanes): plans are lane-agnostic,
/// so a plan carries a [`LaneMajorTwoPass`] whenever some backend could take it.
const MAX_BLOCK_BYTES: usize = 128;

/// Plan-time data for the lane-major two-pass form (module docs). Lane-agnostic: every table
/// is scalar.
#[derive(Debug)]
pub struct LaneMajorTwoPass<E: FftReal> {
    /// Transform length `N = N1 * N2`.
    pub len: usize,
    /// Pass B's transform length (the column count of pass A).
    pub n1: usize,
    /// Pass A's transform length.
    pub n2: usize,
    /// The transform direction.
    pub dir: Direction,
    /// Pass B's Stockham schedule (length `N1`).
    pub sched1: Box<[Radix]>,
    /// Pass B's twiddles.
    pub tw1: Box<[Complex<E>]>,
    /// Pass A's Stockham schedule (length `N2`).
    pub sched2: Box<[Radix]>,
    /// Pass A's twiddles.
    pub tw2: Box<[Complex<E>]>,
    /// Cross twiddles, `[n1 * N2 + k2] = W_N^{n1 k2}`.
    pub cross: Box<[Complex<E>]>,
    /// Columns (rows) per pass-A (pass-B) row access.
    pub strips: usize,
    /// Group bytes from which `execute_batched` takes this form (0: always).
    pub min_bytes: usize,
    /// Group bytes from which both passes store non-temporally.
    pub nt_bytes: usize,
    /// Group bytes below which the in-place form runs (no `N`-block intermediate), when
    /// [`Self::strips`] divides both `N1` and `N2`.
    pub in_place_below: usize,
}

impl<E: FftReal> LaneMajorTwoPass<E> {
    /// Plan `len`, or `None` unless it is smooth with a split `N1 * N2`, both at least 2.
    #[must_use]
    pub fn new(len: usize, dir: Direction) -> Option<Self> {
        Self::new_with(len, dir, &PlanGen::default())
    }

    /// [`LaneMajorTwoPass::new`] under `pg`'s policy.
    pub(crate) fn new_with(len: usize, dir: Direction, pg: &PlanGen<E>) -> Option<Self> {
        let (n1, n2) = Self::factors_max(len, pg.max_prime)?;
        Self::with_split_with(n1, n2, dir, pg)
    }

    /// Plan `N1 * N2` with this split, or `None` unless both are smooth and at least 2.
    #[must_use]
    pub fn with_split(n1: usize, n2: usize, dir: Direction) -> Option<Self> {
        Self::with_split_with(n1, n2, dir, &PlanGen::default())
    }

    /// [`LaneMajorTwoPass::with_split`] under `pg`'s policy.
    pub(crate) fn with_split_with(n1: usize, n2: usize, dir: Direction, pg: &PlanGen<E>) -> Option<Self> {
        if n1 < 2 || n2 < 2 {
            return None;
        }
        let len = n1 * n2;

        let sched1 = schedule_mixed_max(n1, pg.max_prime)?;
        let sched2 = schedule_mixed_max(n2, pg.max_prime)?;
        let tw1 = twiddles::build_stockham_with::<E>(n1, &sched1, dir, pg);
        let tw2 = twiddles::build_stockham_with::<E>(n2, &sched2, dir, pg);

        let mut cross = Vec::with_capacity(len);
        for c in 0..n1 {
            for k2 in 0..n2 {
                cross.push(pg.twiddle(c * k2 % len, len, dir));
            }
        }

        Some(Self {
            len,
            n1,
            n2,
            dir,
            sched1: sched1.into_boxed_slice(),
            tw1,
            sched2: sched2.into_boxed_slice(),
            tw2,
            cross: cross.into_boxed_slice(),
            strips: LANE_MAJOR_STRIPS,
            min_bytes: lane_major_bytes(),
            nt_bytes: nt_bytes(),
            in_place_below: lane_major_in_place_bytes(),
        })
    }

    /// Whether a group of `bytes` runs the in-place form.
    #[inline(always)]
    #[must_use]
    pub const fn in_place_at(&self, bytes: usize) -> bool {
        bytes < self.in_place_below && self.n1.is_multiple_of(self.strips) && self.n2.is_multiple_of(self.strips)
    }

    /// The plan a flat batched plan of `len` carries: [`Self::new`] when the widest block
    /// reaches [`lane_major_bytes`], else `None`.
    #[must_use]
    pub fn for_plan(len: usize, dir: Direction) -> Option<Self> {
        Self::for_plan_with(len, dir, &PlanGen::default())
    }

    /// [`LaneMajorTwoPass::for_plan`] under `pg`'s policy.
    pub(crate) fn for_plan_with(len: usize, dir: Direction, pg: &PlanGen<E>) -> Option<Self> {
        if len.saturating_mul(MAX_BLOCK_BYTES) < lane_major_bytes() {
            return None;
        }
        Self::new_with(len, dir, pg)
    }

    /// `(N1, N2)` for smooth `N`: the largest divisor `N2 >= 2` with `4 N2^2 <= N` (pass A,
    /// which holds `STRIPS + 1` columns, gets the shorter transform), else the largest with
    /// `N2^2 <= N`.
    #[must_use]
    pub fn factors(len: usize) -> Option<(usize, usize)> {
        Self::factors_max(len, Radix::MAX_PRIME)
    }

    /// [`LaneMajorTwoPass::factors`] with generic prime stages only up to `max_prime`.
    #[must_use]
    pub fn factors_max(len: usize, max_prime: usize) -> Option<(usize, usize)> {
        if !crate::algorithm::stockham::is_smooth_max(len, max_prime) {
            return None;
        }

        let (mut quarter, mut half) = (None, None);
        let mut d = 2;
        while d * d <= len {
            if len.is_multiple_of(d) {
                half = Some(d);
                if 4 * d * d <= len {
                    quarter = Some(d);
                }
            }
            d += 1;
        }

        quarter.or(half).map(|n2| (len / n2, n2))
    }

    /// Blocks of scratch beyond the `N`-block intermediate: pass A's strips and ping-pong
    /// buffer, or pass B's ping-pong buffer, or (if more) the in-place form's whole scratch
    /// beyond `N` blocks.
    #[must_use]
    pub const fn extra_blocks(&self) -> usize {
        let a = (self.strips + 1) * self.n2;
        let out_of_place = if a > self.n1 { a } else { self.n1 };
        // The in-place tables at the smallest block (a scalar `Complex<f32>`, 8 bytes).
        let in_place = in_place_blocks(self.n1, self.n2, self.strips, 8).saturating_sub(self.len);
        if in_place > out_of_place { in_place } else { out_of_place }
    }
}

/// Scratch blocks of `block_bytes` the in-place form uses: a `strips`-row band buffer, a
/// ping-pong buffer, then the slot tables (`u32`).
const fn in_place_blocks(n1: usize, n2: usize, strips: usize, block_bytes: usize) -> usize {
    let m = if n1 > n2 { n1 } else { n2 };
    (strips + 1) * m + (in_place_words(n1, n2, strips) * 4).div_ceil(block_bytes)
}

/// `u32` words of the in-place slot tables: where each input slot is, what each memory slot
/// holds, and a stack of up to `N1` freed slots.
const fn in_place_words(n1: usize, n2: usize, strips: usize) -> usize {
    2 * (n1 * n2 / strips) + n1
}

/// A Stockham chain over each consecutive `len` blocks of `rows`, in place, with `b` (`len`
/// blocks) as the ping-pong buffer. Out of line: one chain per `C` serves both passes.
#[thermite::dispatch(C, outline)]
fn chains<C: ComplexVector, const U: bool>(
    rows: &mut [C],
    b: &mut [C],
    schedule: &[Radix],
    twiddles: &[Complex<RealElement<C>>],
    dir: Direction,
) {
    let len = b.len();
    let mut lo = 0;
    while lo < rows.len() {
        let last = stockham_body::<C, U>(&mut rows[lo..lo + len], &mut *b, schedule, twiddles, dir, &mut NoTrace);
        // SAFETY: the row and `b` are untouched since the body ran.
        unsafe { last.into_data(NoPost) };
        lo += len;
    }
}

/// Run one group of `LANES` lane-major transforms (`N` blocks) from `src` to `dst`. `scale`
/// multiplies the result. Three memory shapes:
///
/// * `destroy` (out of place): pass A writes back into the input columns it gathered and pass
///   B transforms the input rows where they are, storing to `dst`. `scratch` holds
///   [`LaneMajorTwoPass::extra_blocks`], with no intermediate.
/// * the in-place form ([`LaneMajorTwoPass::in_place_at`]): pass A writes into `dst`'s columns (in
///   place when `src == dst`) and [`pass_b_in_place`] finishes there.
/// * otherwise an `N`-block intermediate at the front of `scratch` (`N + extra` blocks).
///
/// Callers guarantee `src` and `dst` each hold `N` blocks and are equal or disjoint, and with
/// `destroy` that `src` is writable (crate-private, like the other raw-pointer entries).
///
/// # Panics
///
/// Panics if the buffers do not match the plan.
#[thermite::dispatch(C, outline)]
pub(crate) fn execute_lane_major_raw<C: ComplexVector, const U: bool>(
    tp: &LaneMajorTwoPass<RealElement<C>>,
    src: *const C,
    dst: *mut C,
    scratch: &mut [C],
    destroy: bool,
    scale: Option<C::Real>,
) where
    RealElement<C>: FftReal,
{
    let (n, n1, n2, width) = (tp.len, tp.n1, tp.n2, tp.strips);

    let bytes = n * size_of::<C>();
    let destroy = destroy && !core::ptr::eq(src, dst);
    let in_place = !destroy && tp.in_place_at(bytes);
    let inter_len = if destroy || in_place { 0 } else { n };

    assert!(
        n == n1 * n2 && width >= 1 && scratch.len() >= inter_len + tp.extra_blocks() && tp.cross.len() == n,
        "lane-major two-pass buffers do not match the plan"
    );

    let nt = !in_place && bytes >= tp.nt_bytes;
    let (inter, local) = scratch.split_at_mut(inter_len);
    let sp0 = src;
    let dp = dst;
    let cp = tp.cross.as_ptr();
    // Pass A's target: the input's own columns (destroying), `dst`'s (in-place form), or the
    // intermediate.
    let ip = if destroy {
        src.cast_mut()
    } else if in_place {
        dp
    } else {
        inter.as_mut_ptr()
    };
    // Destroying, pass A writes lines it has just read, so plain stores (streaming measured
    // slower).
    let nt_a = nt && !destroy;

    // Pass A: `wc` columns gathered row by row, transformed one at a time, then twiddled and
    // stored row `k2` at a time as one run of `wc` blocks.
    let mut c0 = 0;
    while c0 < n1 {
        let wc = if n1 - c0 < width { n1 - c0 } else { width };
        let (strips, b) = local[..(wc + 1) * n2].split_at_mut(wc * n2);
        let sp = strips.as_mut_ptr();

        let mut i = 0;
        while i < n2 {
            let row = sp0.wrapping_add(c0 + n1 * i);
            let mut w = 0;
            while w < wc {
                // SAFETY: c0 + w < N1 and i < N2, so the block is inside `src`, and slot
                // `w * N2 + i` is inside `strips`.
                unsafe { sp.add(w * n2 + i).write(*row.add(w)) };
                w += 1;
            }
            i += 1;
        }

        chains::<C, U>(&mut *strips, &mut b[..n2], &tp.sched2, &tp.tw2, tp.dir);

        let sp = strips.as_ptr();
        let mut k2 = 0;
        while k2 < n2 {
            let mut w = 0;
            while w < wc {
                // SAFETY: w * N2 + k2 is inside `strips`, (c0 + w) * N2 + k2 < N inside `cross`,
                // and k2 * N1 + c0 + w < N inside `inter` (or `src`, whose strip was gathered,
                // or `dst`, which pass A only writes).
                unsafe {
                    let v = *sp.add(w * n2 + k2) * splat_twiddle::<C>(*cp.add((c0 + w) * n2 + k2));
                    let to = ip.add(k2 * n1 + c0 + w);
                    if nt_a { v.store_streaming_block(to) } else { to.write(v) }
                }
                w += 1;
            }
            k2 += 1;
        }

        c0 += wc;
    }

    if nt_a {
        sfence();
    }

    // Pass B: `wc` rows transformed in `inter` (or the input), then stored to `dst` row `k1` at
    // a time: row `k1` of the adjacent rows is one run of `wc` blocks. An absent scale
    // multiplies by an exact one, so there is one store loop.
    let scale = match scale {
        Some(s) => s,
        None => <C::Real as NumericVector>::ONE,
    };
    if in_place {
        // SAFETY: `dst` holds `N` blocks, and no other view of it is live.
        pass_b_in_place::<C, U>(tp, unsafe { core::slice::from_raw_parts_mut(dp, n) }, local, scale);
        return;
    }
    // SAFETY: `ip` is the intermediate or (destroying) the writable input, `N` blocks either way,
    // distinct from `dst` and `local`.
    let rows = unsafe { core::slice::from_raw_parts_mut(ip, n) };
    let b = &mut local[..n1];
    let mut t0 = 0;
    while t0 < n2 {
        let wc = if n2 - t0 < width { n2 - t0 } else { width };

        chains::<C, U>(&mut rows[t0 * n1..(t0 + wc) * n1], &mut *b, &tp.sched1, &tp.tw1, tp.dir);

        let rp = rows.as_ptr();
        let mut k1 = 0;
        while k1 < n1 {
            let mut w = 0;
            while w < wc {
                // SAFETY: (t0 + w) * N1 + k1 < N inside `rows`, and t0 + w + N2 k1 < N inside
                // `dst`, which is distinct from `rows`.
                unsafe {
                    let v = *rp.add((t0 + w) * n1 + k1) * scale;
                    let to = dp.add(t0 + w + n2 * k1);
                    if nt { v.store_streaming_block(to) } else { to.write(v) }
                }
                w += 1;
            }
            k1 += 1;
        }

        t0 += wc;
    }

    if nt {
        sfence();
    }
}

/// Run one group of `LANES` lane-major transforms in `data` (`N` blocks), in place. `scratch`
/// holds at least `N + `[`LaneMajorTwoPass::extra_blocks`] blocks. `scale` multiplies the result.
///
/// # Panics
///
/// Panics if the buffers do not match the plan.
#[inline(always)]
pub fn execute_lane_major<C: ComplexVector>(
    tp: &LaneMajorTwoPass<RealElement<C>>,
    data: &mut [C],
    scratch: &mut [C],
    scale: Option<C::Real>,
) where
    RealElement<C>: FftReal,
{
    assert_eq!(data.len(), tp.len, "lane-major two-pass buffers do not match the plan");
    let p = data.as_mut_ptr();
    execute_lane_major_raw::<C, true>(tp, p.cast_const(), p, scratch, false, scale);
}

/// [`execute_lane_major`] from `src` to `dst`, `src` untouched. `scratch` as there.
///
/// # Panics
///
/// Panics if the buffers do not match the plan.
#[inline(always)]
pub fn execute_lane_major_to<C: ComplexVector>(
    tp: &LaneMajorTwoPass<RealElement<C>>,
    src: &[C],
    dst: &mut [C],
    scratch: &mut [C],
    scale: Option<C::Real>,
) where
    RealElement<C>: FftReal,
{
    assert!(src.len() == tp.len && dst.len() == tp.len, "lane-major two-pass buffers do not match the plan");
    execute_lane_major_raw::<C, true>(tp, src.as_ptr(), dst.as_mut_ptr(), scratch, false, scale);
}

/// [`execute_lane_major_to`] keeping the intermediate in `src`, which it leaves holding
/// anything: `scratch` needs only [`LaneMajorTwoPass::extra_blocks`] blocks.
///
/// # Panics
///
/// Panics if the buffers do not match the plan.
#[inline(always)]
pub fn execute_lane_major_destroying<C: ComplexVector>(
    tp: &LaneMajorTwoPass<RealElement<C>>,
    src: &mut [C],
    dst: &mut [C],
    scratch: &mut [C],
    scale: Option<C::Real>,
) where
    RealElement<C>: FftReal,
{
    assert!(src.len() == tp.len && dst.len() == tp.len, "lane-major two-pass buffers do not match the plan");
    // Pass A writes into `src`, so its pointer comes from the mutable borrow.
    execute_lane_major_raw::<C, true>(tp, src.as_mut_ptr().cast_const(), dst.as_mut_ptr(), scratch, true, scale);
}

/// Pass B of the in-place form. Memory is `N / W` slots of `W = strips` blocks. After pass A,
/// slot `k2 N1 / W + c` holds row `k2`'s blocks `cW..cW + W`. Band `j` (rows `k2 = jW..jW + W`)
/// is gathered into a buffer, which frees its slots, and transformed there. Its outputs go to
/// the target slots `j + (N2 / W) k1`. A target still holding an unread row's slot first moves
/// it to one this band freed that is no target. Both counts are `N1` minus the band's own
/// targets, so the moves always find room, and every slot is written as output exactly once.
#[inline(always)]
fn pass_b_in_place<C: ComplexVector, const U: bool>(tp: &LaneMajorTwoPass<RealElement<C>>, data: &mut [C], local: &mut [C], scale: C::Real)
where
    RealElement<C>: FftReal,
{
    const EMPTY: u32 = u32::MAX;

    let (n, n1, n2, w) = (tp.len, tp.n1, tp.n2, tp.strips);
    let (s1, s2, slots) = (n1 / w, n2 / w, n / w);
    let m = if n1 > n2 { n1 } else { n2 };

    let (buf, rest) = local.split_at_mut(w * m);
    let (pp, tail) = rest.split_at_mut(m);
    let words = in_place_words(n1, n2, w);
    assert!(
        align_of::<C>() >= align_of::<u32>() && size_of_val(tail) >= 4 * words && slots < EMPTY as usize,
        "in-place two-pass scratch does not match the plan"
    );
    // SAFETY: `tail` is exclusively borrowed, aligned for `u32` and at least `words` words long.
    // The blocks are plain data, so any bit pattern written there is fine.
    let tables = unsafe { core::slice::from_raw_parts_mut(tail.as_mut_ptr().cast::<u32>(), words) };
    let (at, rest) = tables.split_at_mut(slots);
    let (holds, stack) = rest.split_at_mut(slots);

    let mut i = 0;
    while i < slots {
        at[i] = i as u32;
        holds[i] = i as u32;
        i += 1;
    }

    let dp = data.as_mut_ptr();
    let mut j = 0;
    while j < s2 {
        // Gather band `j`. Freed slots that are no target of this band go on the stack.
        let mut top = 0;
        let mut r = 0;
        while r < w {
            let bp = buf.as_mut_ptr();
            let mut c = 0;
            while c < s1 {
                let s = (j * w + r) * s1 + c;
                let src = at[s] as usize;
                holds[src] = EMPTY;
                if src % s2 != j {
                    stack[top] = src as u32;
                    top += 1;
                }
                let mut l = 0;
                while l < w {
                    // SAFETY: src < N / W, so src W + l < N, and
                    // r N1 + c W + l < W N1 inside `buf`.
                    unsafe { bp.add(r * n1 + c * w + l).write(*dp.add(src * w + l)) };
                    l += 1;
                }
                c += 1;
            }
            // Transform each row while it is still hot from the gather.
            chains::<C, U>(&mut buf[r * n1..(r + 1) * n1], &mut pp[..n1], &tp.sched1, &tp.tw1, tp.dir);
            r += 1;
        }

        let bp = buf.as_ptr();
        let mut k1 = 0;
        while k1 < n1 {
            let dst = j + s2 * k1;
            let t = holds[dst];
            if t != EMPTY {
                top -= 1;
                let f = stack[top] as usize;
                let mut l = 0;
                while l < w {
                    // SAFETY: both slots are inside `data` and distinct (`f` is no target).
                    unsafe { dp.add(f * w + l).write(*dp.add(dst * w + l)) };
                    l += 1;
                }
                holds[f] = t;
                at[t as usize] = f as u32;
            }
            holds[dst] = EMPTY;
            let mut l = 0;
            while l < w {
                // SAFETY: dst < N / W, so dst W + l < N, and l N1 + k1 < W N1 inside `buf`.
                unsafe { dp.add(dst * w + l).write(*bp.add(l * n1 + k1) * scale) };
                l += 1;
            }
            k1 += 1;
        }
        j += 1;
    }
}

/// Orders preceding non-temporal stores before later loads.
#[inline(always)]
fn sfence() {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: always sound.
    unsafe {
        core::arch::x86_64::_mm_sfence()
    };
}
