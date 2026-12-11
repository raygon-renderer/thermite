//! Batched transforms over ordinary AoS signals.
//!
//! The caller holds `count` signals back to back, `[Complex<E>]` of `count * N` values.
//! The kernel runs `LANES` of them per **group**, lane `l` of every block being signal
//! `g * LANES + l`:
//!
//! 1. A transposing pass reads `LANES x LANES` tiles (`LANES` consecutive bins of `LANES`
//!    signals, as raw vectors) and writes block layout into `work`, so lane = signal.
//! 2. The ordinary lane-major chain runs on `work`.
//! 3. A transposing pass writes the blocks back to each signal.
//!
//! A partial last group reads signal `g * LANES` in place of the missing lanes and never
//! stores them, so a batch of any count runs without staging copies. Bins past the last whole
//! tile (all of them on a one-lane backend) gather and scatter lane by lane.
//!
//! Fusing the transposes into the chain's first and last stages was built and measured:
//! it tied these passes, which are a small, L1-resident cost next to the chain.

use thermite::prelude::*;
use thermite_complex::Complex;
use thermite_complex::prelude::ComplexVector;

use crate::FftReal;
use crate::algorithm::single::AosComplex;
use crate::algorithm::stockham::RealElement;
use crate::plan::{PlanCore, execute_core};

/// The widest register a group can span.
const MAX_LANES: usize = 16;

type Aos<C> = Complex<RealElement<C>>;

/// Per-lane signal pointers for one group.
struct Group<C: AosComplex> {
    src: [*const Aos<C>; MAX_LANES],
    dst: [*mut Aos<C>; MAX_LANES],
    /// Lanes holding a real signal. The rest read a stand-in and are never stored.
    valid: usize,
}

/// The bins the tile passes cover: the whole `lanes x lanes` tiles at a tiled lane count. The
/// rest (fewer than `lanes` bins) is gathered and scattered lane by lane.
#[inline(always)]
fn tiled(n: usize, lanes: usize) -> usize {
    if matches!(lanes, 2 | 4 | 8 | 16) { n / lanes * lanes } else { 0 }
}

/// Run `count` transforms of `plan.len()` values each, read from `src` and written to `dst`.
///
/// `work` is one group (`plan.len()` blocks), and `scratch` holds `plan.scratch_blocks()` blocks.
///
/// # Safety
///
/// `src` is readable and `dst` writable for `count * plan.len()` values, and the two are
/// either the same pointer (in place) or do not overlap. `C::LANES <= 16`.
#[inline(always)]
pub(crate) unsafe fn execute<C: AosComplex, const U: bool, const T: bool>(
    plan: &PlanCore<RealElement<C>>,
    src: *const Aos<C>,
    dst: *mut Aos<C>,
    count: usize,
    work: &mut [C],
    scratch: &mut [C],
) where
    RealElement<C>: FftReal,
{
    let lanes = C::LANES;
    let n = plan.len();

    assert!(lanes <= MAX_LANES, "no AoS batch path above {MAX_LANES} lanes");
    assert!(
        work.len() == n && scratch.len() >= plan.scratch_blocks(),
        "AoS batch work must be {n} blocks and scratch at least {}",
        plan.scratch_blocks()
    );

    let tiles = tiled(n, lanes);

    let mut first = 0;
    while first < count {
        let valid = if count - first < lanes { count - first } else { lanes };

        let mut grp = Group::<C> {
            src: [src; MAX_LANES],
            dst: [dst; MAX_LANES],
            valid,
        };

        let mut l = 0;
        while l < lanes {
            // SAFETY: `first + l < count` for valid lanes, and the rest alias signal `first`.
            let t = if l < valid { first + l } else { first };
            unsafe {
                grp.src[l] = src.add(t * n);
                grp.dst[l] = dst.add(t * n);
            }
            l += 1;
        }

        // SAFETY: every lane pointer spans `n` values (above). `work` is `n` blocks, and
        // `tiles <= n` is a whole number of tiles.
        unsafe {
            if tiles > 0 {
                tiles_in::<C>(tiles, &grp, work);
            }
            scalar_in::<C>(tiles, n, &grp, work);
        }

        execute_core::<C, U, T>(plan, work, scratch);

        // SAFETY: as above.
        unsafe {
            if tiles > 0 {
                tiles_out::<C>(tiles, &grp, work);
            }
            scalar_out::<C>(tiles, n, &grp, work);
        }

        first += lanes;
    }
}

/// Resolves the lane count to a literal for the tile arrays. Only the matching arm survives
/// monomorphization.
macro_rules! lane_ladder {
    ($f:ident, $($args:expr),*) => {{
        thermite::const_match! { C::LANES;
            2 => $f::<C, 2>($($args),*),
            4 => $f::<C, 4>($($args),*),
            8 => $f::<C, 8>($($args),*),
            16 => $f::<C, 16>($($args),*),
            _ => unreachable!("no tile path at {} lanes", C::LANES),
        }
    }};
}

/// The transposing pass in: every tile of the group into `work`.
///
/// # Safety
///
/// `n` is a whole number of tiles, every lane pointer spans `n` values, and `work.len() >= n`.
#[inline(always)]
unsafe fn tiles_in<C: AosComplex>(n: usize, grp: &Group<C>, work: &mut [C]) {
    unsafe { lane_ladder!(tiles_in_k, n, grp, work) }
}

/// The transposing pass out: every tile of `work` back to the group's valid signals.
///
/// # Safety
///
/// As [`tiles_in`].
#[inline(always)]
unsafe fn tiles_out<C: AosComplex>(n: usize, grp: &Group<C>, work: &[C]) {
    unsafe { lane_ladder!(tiles_out_k, n, grp, work) }
}

#[inline(always)]
unsafe fn tiles_in_k<C: AosComplex, const K: usize>(n: usize, grp: &Group<C>, work: &mut [C]) {
    let wp = work.as_mut_ptr();

    let mut b0 = 0;
    while b0 < n {
        // SAFETY: n is a multiple of K, so b0 + K <= n.
        unsafe { load_tile::<C, K>(&grp.src, b0, wp.add(b0)) };
        b0 += K;
    }
}

#[inline(always)]
unsafe fn tiles_out_k<C: AosComplex, const K: usize>(n: usize, grp: &Group<C>, work: &[C]) {
    let wp = work.as_ptr();

    let mut b0 = 0;
    while b0 < n {
        // SAFETY: as in `tiles_in_k`.
        unsafe { store_tile::<C, K>(wp.add(b0), &grp.dst, b0, grp.valid) };
        b0 += K;
    }
}

/// Lane-by-lane gather of bins `start..n` into block layout: the bins past the last whole tile,
/// or all of them on the one-lane backend.
///
/// # Safety
///
/// Every lane pointer spans `n` values, and `work.len() == n`.
#[inline(always)]
unsafe fn scalar_in<C: AosComplex>(start: usize, n: usize, grp: &Group<C>, work: &mut [C]) {
    let lanes = C::LANES;

    // A block is `LANES` reals then `LANES` imaginaries.
    let ws = work.as_mut_ptr().cast::<RealElement<C>>();

    let mut l = 0;
    while l < lanes {
        let mut b = start;
        while b < n {
            // SAFETY: b < n and l < LANES: inside `work`, and inside the lane's signal.
            unsafe {
                let z = *grp.src[l].add(b);
                *ws.add(b * 2 * lanes + l) = z.re;
                *ws.add(b * 2 * lanes + lanes + l) = z.im;
            }
            b += 1;
        }
        l += 1;
    }
}

/// The scatter matching [`scalar_in`], for the valid lanes.
///
/// # Safety
///
/// As [`scalar_in`].
#[inline(always)]
unsafe fn scalar_out<C: AosComplex>(start: usize, n: usize, grp: &Group<C>, work: &[C]) {
    let lanes = C::LANES;
    let ws = work.as_ptr().cast::<RealElement<C>>();

    let mut l = 0;
    while l < grp.valid {
        let mut b = start;
        while b < n {
            // SAFETY: as in `scalar_in`.
            unsafe {
                *grp.dst[l].add(b) = Complex {
                    re: *ws.add(b * 2 * lanes + l),
                    im: *ws.add(b * 2 * lanes + lanes + l),
                };
            }
            b += 1;
        }
        l += 1;
    }
}

/// Stamps the tile transposes for one literal lane count `K`, with every row and block named
/// by literal index (no rolled loop, no zeroed stack array).
///
/// A lane's `K` complex values are `2K` scalars: two raw vectors `[re, im, re, im, ..]`. A
/// raw `K x K` transpose of the `K` lanes' first vectors yields `re(bin 0), im(bin 0),
/// re(bin 1), ..` across lanes (the first `K/2` blocks, already split), and the second
/// vectors give the rest. Two raw transposes, no separate deinterleave.
///
/// `$q`: half-block index `0..K/2` with its raw pair `($a, $b) = (2q, 2q + 1)`.
/// `$p`: `q + K/2`.
macro_rules! tile_fns {
    (
        $load:ident,
        $store:ident,
        $k:literal,
        [$($l:literal),*],
        [$(($q:literal, $a:literal, $b:literal)),*],
        [$($p:literal),*]
    ) => {
        /// `K` consecutive bins of each lane's signal from `off`, transposed and written as `K`
        /// blocks at `dst` (block `i` = bin `off + i` of every lane).
        ///
        /// # Safety
        ///
        /// Each lane pointer is readable for `off + K` values, and `dst` is writable
        /// for `K` blocks.
        #[inline(always)]
        unsafe fn $load<C: AosComplex>(src: &[*const Aos<C>; MAX_LANES], off: usize, dst: *mut C) {
            type V<C> = <C as ComplexVector>::Real;

            // Raw scalar rows: lane `l`'s bins `off..off + K/2` (lo) and `off + K/2..off + K` (hi).
            let lo = [$(unsafe { V::<C>::load_unaligned(src[$l].add(off).cast::<RealElement<C>>()) }),*];
            let hi = [$(unsafe { V::<C>::load_unaligned(src[$l].add(off).cast::<RealElement<C>>().add($k)) }),*];

            // t[j].lane(l) == row l scalar j.
            let tl = V::<C>::deinterleave_radix_by::<$k, 1>(lo);
            let th = V::<C>::deinterleave_radix_by::<$k, 1>(hi);

            $(unsafe { dst.add($q).write(C::from_parts(tl[$a], tl[$b])) };)*
            $(unsafe { dst.add($p).write(C::from_parts(th[$a], th[$b])) };)*
        }

        /// The inverse of the load: `K` blocks at `src` (block `i` = bin `off + i` of every
        /// lane) stored as `K` consecutive bins of each valid lane's signal.
        ///
        /// # Safety
        ///
        /// `src` is readable for `K` blocks, and each valid lane pointer is writable for `off + K`.
        #[inline(always)]
        unsafe fn $store<C: AosComplex>(src: *const C, dst: &[*mut Aos<C>; MAX_LANES], off: usize, valid: usize) {
            type V<C> = <C as ComplexVector>::Real;

            let lo = [$(unsafe { src.add($q).read().re() }, unsafe { src.add($q).read().im() }),*];
            let hi = [$(unsafe { src.add($p).read().re() }, unsafe { src.add($p).read().im() }),*];

            let rl = V::<C>::deinterleave_radix_by::<$k, 1>(lo);
            let rh = V::<C>::deinterleave_radix_by::<$k, 1>(hi);

            $(
                if $l < valid {
                    unsafe {
                        let d = dst[$l].add(off).cast::<RealElement<C>>();
                        rl[$l].store_unaligned(d);
                        rh[$l].store_unaligned(d.add($k));
                    }
                }
            )*
        }
    };
}

tile_fns!(load_tile2, store_tile2, 2, [0, 1], [(0, 0, 1)], [1]);
tile_fns!(load_tile4, store_tile4, 4, [0, 1, 2, 3], [(0, 0, 1), (1, 2, 3)], [2, 3]);
tile_fns!(
    load_tile8,
    store_tile8,
    8,
    [0, 1, 2, 3, 4, 5, 6, 7],
    [(0, 0, 1), (1, 2, 3), (2, 4, 5), (3, 6, 7)],
    [4, 5, 6, 7]
);
tile_fns!(
    load_tile16,
    store_tile16,
    16,
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [(0, 0, 1), (1, 2, 3), (2, 4, 5), (3, 6, 7), (4, 8, 9), (5, 10, 11), (6, 12, 13), (7, 14, 15)],
    [8, 9, 10, 11, 12, 13, 14, 15]
);

/// [`load_tile8`] and friends at the lane count `K == C::LANES`.
///
/// # Safety
///
/// As the stamped loads.
#[inline(always)]
unsafe fn load_tile<C: AosComplex, const K: usize>(src: &[*const Aos<C>; MAX_LANES], off: usize, dst: *mut C) {
    unsafe {
        thermite::const_match! { K;
            2 => load_tile2::<C>(src, off, dst),
            4 => load_tile4::<C>(src, off, dst),
            8 => load_tile8::<C>(src, off, dst),
            _ => load_tile16::<C>(src, off, dst),
        }
    }
}

/// [`store_tile8`] and friends at the lane count `K == C::LANES`.
///
/// # Safety
///
/// As the stamped stores.
#[inline(always)]
unsafe fn store_tile<C: AosComplex, const K: usize>(src: *const C, dst: &[*mut Aos<C>; MAX_LANES], off: usize, valid: usize) {
    unsafe {
        thermite::const_match! { K;
            2 => store_tile2::<C>(src, dst, off, valid),
            4 => store_tile4::<C>(src, dst, off, valid),
            8 => store_tile8::<C>(src, dst, off, valid),
            _ => store_tile16::<C>(src, dst, off, valid),
        }
    }
}
