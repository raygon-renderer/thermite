//! Straight-line small-`N` DFT bodies on interleaved complex registers, `V::LANES / 2` independent
//! columns per register: one complex per register (`f64x2`, or the low half of `f32x4`, see
//! [`run`]) is a whole single transform of a length no interleaved codelet family covers. Wider
//! registers run several columns at once. Only native-width registers are used.
//!
//! Prime sizes use the conjugate-pair form (`s_k = a_k + a_{p-k}`, `d_k = a_k - a_{p-k}`, see
//! [`crate::algorithm::codelets::dft3`]). Coprime composites use the Good-Thomas prime-factor
//! map, which needs no twiddles. 8 is a radix-2 split, and 9, 16 and 18 are one Cooley-Tukey
//! step with constant twiddles. The direction lives entirely in the plan-time constant
//! table, so one body serves both. Each table entry is one `[a, b]` pair, repeated across the register:
//!
//! * `Cos(p, q)`: `[c, c]`, `c = cos(2 pi p / q)`. The generator only emits positive ones
//!   (`p / q` in `[0, 1/4)`) and folds the sign into the adds.
//! * `Sin(p, q)`: `[-w.im, w.im]` for `w = W_q^p` in the plan's direction, so `swap(z) * Sin`
//!   is the `-/+ i sin` half of a rotation by `w`.
//! * `Rot` / `NegRot`: the sign mask that turns `swap(z)` into `-/+ i z`, or its negation.
//!
//! The odd primes in [`pair_covers`] also have multi-complex bodies ([`run_pair`]) for a single
//! transform on a wider register: two complexes per 4-lane register, four per 8-lane one, or
//! (`f32`) eight per 16-lane one (one pair per 128-bit block). They keep the conjugate-pair form
//! but accumulate `[s_k | sw d_k]` against `[cos | D sin]` constants ([`PK`]), so one fma does the
//! work of two (or four, or eight).
//!
//! Everything from [`covers`] down (the size ladder, `body_ops`, the tables and the bodies) is
//! written by `python gen_dag.py write-small` (`python/fft_small/`): a genfft-style DAG generator
//! (CSE, canonical constants, fma lowering, register-pressure scheduling, one SSA value per line)
//! that checks every program against an mpmath DFT in both directions before emitting it.
//! Regenerate rather than hand-edit them.

use alloc::boxed::Box;
use alloc::vec::Vec;

use thermite::generic_array::{ArrayLength, GenericArray};
use thermite::prelude::*;
use thermite::swizzle::{Swizzle, SwizzleIndices};
use thermite_complex::Complex;

use crate::interleaved::swap_re_im;
use crate::{Direction, FftReal};

/// The register type the bodies run on: interleaved `[re, im, re, im, ..]`.
pub trait Packed: FloatVector + BitwiseVector + Swizzle<<Self as GenericVector>::Lanes> {}
impl<V: FloatVector + BitwiseVector + Swizzle<<V as GenericVector>::Lanes>> Packed for V {}

/// One plan-time constant pair (see the module docs).
#[derive(Clone, Copy)]
pub(crate) enum K {
    Cos(usize, usize),
    Sin(usize, usize),
    Rot,
    /// Emitted for a Cooley-Tukey twiddle of `W^{3/4}`. No current size needs one.
    #[allow(dead_code)]
    NegRot,
}

/// The constants of size `n` in direction `dir` for a `lanes`-wide register: each `[a, b]`
/// pair repeated `lanes / 2` times.
///
/// # Panics
///
/// Panics unless [`covers`]`(n)` and `lanes` is even.
#[must_use]
pub fn build_table<E: FftReal>(n: usize, dir: Direction, lanes: usize) -> Box<[E]> {
    assert!(covers(n) && lanes >= 2 && lanes.is_multiple_of(2), "no small DFT for N={n} at {lanes} lanes");
    build_table_from(table(n), dir, lanes)
}

/// [`build_table`] for an explicit key list (also the real-input bodies' tables).
pub(crate) fn build_table_from<E: FftReal>(keys: &[K], dir: Direction, lanes: usize) -> Box<[E]> {
    let zero = E::from_f64(0.0);
    let nzero = E::from_f64(-0.0);
    let fwd = matches!(dir, Direction::Forward);

    let mut out = Vec::with_capacity(lanes * keys.len());
    for k in keys {
        let (a, b) = match *k {
            K::Cos(p, q) => {
                let c = E::twiddle(p, q, Direction::Forward).re;
                (c, c)
            }
            K::Sin(p, q) => {
                let w = E::twiddle(p, q, dir);
                (zero - w.im, w.im)
            }
            K::Rot if fwd => (zero, nzero),
            K::Rot => (nzero, zero),
            K::NegRot if fwd => (nzero, zero),
            K::NegRot => (zero, nzero),
        };
        for _ in 0..lanes / 2 {
            out.push(a);
            out.push(b);
        }
    }

    out.into_boxed_slice()
}

/// Run the size-`N` body on one AoS signal (`2 N` reals) in place, one complex per register:
/// the whole of a 2-lane `V`, or the low half of a 4-lane one (the upper lanes zero). `k` is
/// [`build_table`] at two lanes either way.
///
/// # Panics
///
/// Panics unless `V` has two or four lanes, [`covers`]`(N)`, and the buffers hold `2 N` reals
/// and the whole table.
#[inline(always)]
pub fn run<V: Packed, const N: usize>(scalars: &mut [V::Element], k: &[V::Element]) {
    assert!(scalars.len() >= 2 * N, "small DFT buffers do not match N={N}");
    let x = scalars.as_mut_ptr();
    // SAFETY: in place over `2 N` scalars.
    unsafe { run_to::<V, N>(x, x, k) }
}

/// [`run`] from the AoS signal at `x` to `y`.
///
/// # Safety
///
/// `x` and `y` are each valid for `2 N` scalars and equal or disjoint.
///
/// # Panics
///
/// Panics unless `V` has two or four lanes, [`covers`]`(N)`, and `k` holds the whole table.
#[inline(always)]
pub unsafe fn run_to<V: Packed, const N: usize>(x: *const V::Element, y: *mut V::Element, k: &[V::Element]) {
    assert!(
        (V::LANES == 2 || V::LANES == 4) && covers(N) && k.len() >= 2 * table(N).len(),
        "small DFT buffers do not match N={N}"
    );

    // SAFETY: checked just above, and per the contract.
    unsafe {
        if const { V::LANES == 2 } {
            run_strided::<V, N, false>(x, 2, y, 2, k.as_ptr());
        } else {
            run_strided::<V, N, true>(x, 2, y, 2, k.as_ptr());
        }
    }
}

/// One constant pair of a multi-complex body: `Cos(p, q, neg)` is `[c, c]`, `Sin(p, q, neg)` the
/// [`K::Sin`] pair, each negated when `neg`.
#[derive(Clone, Copy)]
pub(crate) enum PK {
    Cos(usize, usize, bool),
    Sin(usize, usize, bool),
}

/// Complexes per register of the single-transform body for `n` on a backend whose native
/// register holds `lanes` reals: 8, 4 or 2 for a multi-complex body ([`run_pair`]), else 1 (the
/// one-complex [`run`]). Eight only for `f32` (16 lanes): the eight-complex body keeps a pair of
/// complexes per 128-bit block. It computes outputs in groups of eight, so 11 and 13 (five and
/// six output pairs) waste most of one group and stay on the four-complex body.
#[must_use]
pub const fn pair_complexes(n: usize, lanes: usize) -> usize {
    if !pair_covers(n) || lanes < 4 {
        1
    } else if lanes < 8 {
        2
    } else if lanes < 16 || n < 17 {
        4
    } else {
        8
    }
}

/// The constants of the size-`n` multi-complex body with `c` complexes per register (2, 4 or 8),
/// `2 c` lanes per entry.
///
/// # Panics
///
/// Panics unless [`pair_covers`]`(n)` and `c` is 2, 4 or 8.
#[must_use]
pub fn build_pair_table<E: FftReal>(n: usize, dir: Direction, c: usize) -> Box<[E]> {
    assert!(pair_covers(n) && matches!(c, 2 | 4 | 8), "no multi-complex DFT for N={n}, C={c}");

    let zero = E::from_f64(0.0);
    let table = pair_table(n, c);
    let mut out = Vec::with_capacity(2 * table.len());
    for k in table {
        let (a, b, neg) = match *k {
            PK::Cos(p, q, neg) => {
                let c = E::twiddle(p, q, Direction::Forward).re;
                (c, c, neg)
            }
            PK::Sin(p, q, neg) => {
                let w = E::twiddle(p, q, dir);
                (zero - w.im, w.im, neg)
            }
        };
        if neg {
            out.push(zero - a);
            out.push(zero - b);
        } else {
            out.push(a);
            out.push(b);
        }
    }

    out.into_boxed_slice()
}

/// Run the size-`N` two-complex body on one AoS signal (`2 N` reals) from `x` to `y`, `V` 4
/// lanes.
///
/// # Safety
///
/// `x` and `y` are each valid for `2 N` scalars and equal or disjoint.
///
/// # Panics
///
/// Panics unless `V` has 4 lanes, [`pair_covers`]`(N)`, and `k` holds the whole table
/// ([`build_pair_table`] with `c = 2`).
#[inline(always)]
pub unsafe fn run_pair2<V: Packed, const N: usize>(x: *const V::Element, y: *mut V::Element, k: &[V::Element]) {
    assert!(
        V::LANES == 4 && pair_covers(N) && k.len() >= 2 * pair_table(N, 2).len(),
        "multi-complex DFT buffers do not match N={N}"
    );

    // SAFETY: checked just above, and per the contract.
    unsafe { run_pair2_body::<V, N>(x, y, k.as_ptr()) }
}

/// Run the size-`N` four-complex body on one AoS signal (`2 N` reals) from `x` to `y`, `V` 8
/// lanes.
///
/// # Safety
///
/// `x` and `y` are each valid for `2 N` scalars and equal or disjoint.
///
/// # Panics
///
/// Panics unless `V` has 8 lanes, [`pair_covers`]`(N)`, and `k` holds the whole table
/// ([`build_pair_table`] with `c = 4`).
#[inline(always)]
pub unsafe fn run_pair4<V: Packed + BlockVector, const N: usize>(x: *const V::Element, y: *mut V::Element, k: &[V::Element]) {
    assert!(
        V::LANES == 8 && pair_covers(N) && k.len() >= 2 * pair_table(N, 4).len(),
        "multi-complex DFT buffers do not match N={N}"
    );

    // SAFETY: checked just above, and per the contract.
    unsafe { run_pair4_body::<V, N>(x, y, k.as_ptr()) }
}

/// Run the size-`N` eight-complex body on one AoS signal (`2 N` reals) from `x` to `y`, `V` 16
/// lanes of `f32` (four 128-bit blocks).
///
/// # Safety
///
/// `x` and `y` are each valid for `2 N` scalars and equal or disjoint.
///
/// # Panics
///
/// Panics unless `V` has 16 lanes in 4-lane blocks, [`pair_covers`]`(N)`, and `k` holds the
/// whole table ([`build_pair_table`] with `c = 8`).
#[inline(always)]
pub unsafe fn run_pair8<V: Packed + BlockVector, const N: usize>(x: *const V::Element, y: *mut V::Element, k: &[V::Element]) {
    assert!(
        V::LANES == 16 && V::BLOCK_LANES == 4 && pair_covers(N) && k.len() >= 2 * pair_table(N, 8).len(),
        "multi-complex DFT buffers do not match N={N}"
    );

    // SAFETY: checked just above, and per the contract.
    unsafe { run_pair8_body::<V, N>(x, y, k.as_ptr()) }
}

/// Run the size-`N` body on `count` back-to-back AoS signals (`2 N` reals each) in place,
/// `C = V::LANES / 2` signals at a time: `C x C` complex transposes turn a block of `C` signals
/// into `N` registers that each hold one element of all `C`, the body runs on those at full
/// width, and the transposes undo it. Leftover signals run one complex per register (`P`, as in
/// [`run`]). `k` is the table at `V::LANES`, `k2` at two lanes.
///
/// # Panics
///
/// Panics unless `V::LANES` is 4 or 8, `P::LANES` 2 or 4, `N >= C`, [`covers`]`(N)`, and the
/// buffers hold `count` signals and both tables.
#[inline(always)]
pub fn run_many<V: Packed, P: Packed<Element = V::Element>, const N: usize>(
    scalars: &mut [V::Element],
    k: &[V::Element],
    k2: &[V::Element],
) where
    V::Element: FftReal,
{
    let count = scalars.len() / (2 * N);
    assert!(scalars.len() == count * 2 * N, "small batch buffers do not match N={N}");
    let x = scalars.as_mut_ptr();
    // SAFETY: in place over `count` signals.
    unsafe { run_many_to::<V, P, N>(x, x, count, k, k2) }
}

/// [`run_many`] over `count` signals from `x` to `y`.
///
/// # Safety
///
/// `x` and `y` are each valid for `count * 2 N` scalars and equal or disjoint.
///
/// # Panics
///
/// As [`run_many`].
#[inline(always)]
pub unsafe fn run_many_to<V: Packed, P: Packed<Element = V::Element>, const N: usize>(
    x: *const V::Element,
    y: *mut V::Element,
    count: usize,
    k: &[V::Element],
    k2: &[V::Element],
) where
    V::Element: FftReal,
{
    let lanes = V::LANES;
    let c = lanes / 2;

    assert!(
        (lanes == 4 || lanes == 8)
            && (P::LANES == 2 || P::LANES == 4)
            && N >= c
            && covers(N)
            && k.len() >= lanes * table(N).len()
            && k2.len() >= 2 * table(N).len(),
        "small batch buffers do not match N={N}"
    );

    let mut tile = core::mem::MaybeUninit::<[V; N]>::uninit();
    let t = tile.as_mut_ptr().cast::<V::Element>();

    let mut s = 0;
    while s + c <= count {
        // SAFETY: signals `s..s + C` lie in both buffers, every element block `e0..e0 + C` is
        // within `N` (`N >= C`), and the tile holds `N` registers.
        unsafe {
            let base = x.add(2 * N * s);
            let out = y.add(2 * N * s);

            // Signals to elements: tile row `e` holds element `e` of the `C` signals.
            let mut e = 0;
            while e < N {
                let e0 = group_start(e / c, c, N);
                let mut rows = [V::splat(<V::Element as FftReal>::from_f64(0.0)); 4];
                let mut j = 0;
                while j < c {
                    rows[j] = V::load_unaligned(base.add(2 * (j * N + e0)));
                    j += 1;
                }
                transpose_store::<V>(rows, t.add(e0 * lanes), lanes);
                e += c;
            }

            run_strided::<V, N, false>(t, lanes, t, lanes, k.as_ptr());

            // Elements back to signals.
            let mut e = 0;
            while e < N {
                let e0 = group_start(e / c, c, N);
                let mut rows = [V::splat(<V::Element as FftReal>::from_f64(0.0)); 4];
                let mut j = 0;
                while j < c {
                    rows[j] = V::load_unaligned(t.add((e0 + j) * lanes));
                    j += 1;
                }
                transpose_store::<V>(rows, out.add(2 * e0), 2 * N);
                e += c;
            }
        }
        s += c;
    }

    while s < count {
        // SAFETY: signal `s` lies in both buffers.
        unsafe {
            let (p, q) = (x.add(2 * N * s), y.add(2 * N * s));
            if const { P::LANES == 2 } {
                run_strided::<P, N, false>(p, 2, q, 2, k2.as_ptr());
            } else {
                run_strided::<P, N, true>(p, 2, q, 2, k2.as_ptr());
            }
        }
        s += 1;
    }
}

/// The radices the two-pass path ([`TwoPassSmall`]) splits a length into.
const TWO_PASS_RADICES: [usize; 14] = [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 18, 20];

/// A single transform of `N = R1 x R2` as two passes of straight-line bodies over registers of
/// `C = lanes / 2` complex, for the mid lengths the in-register codelets do not reach.
///
/// With `x[R2 n1 + n2]` and `X[k1 + R1 k2]`:
///
/// 1. For each group of `C` adjacent columns `n2`: the `R1`-point body down the rows (vertical,
///    no shuffles), the twiddle `W_N^{n2 k1}` per lane, then `C x C` complex transposes that store
///    `Y[n2][k1]` to `scratch[R1 n2 + k1]`.
/// 2. For each group of `C` adjacent `k1`: the `R2`-point body down `scratch`'s rows, stored
///    straight to `X[k1 + R1 k2]` (contiguous, natural order).
///
/// A ragged last group starts `C` before the end and recomputes identical values, so any
/// `R1, R2 >= C` works.
#[derive(Debug)]
pub struct TwoPassSmall<E> {
    /// `R1`, the pass-1 radix.
    pub n1: usize,
    /// `R2`, the pass-2 radix.
    pub n2: usize,
    /// Register width the tables are built for.
    pub lanes: usize,
    /// [`build_table`] for `R1`.
    pub k1: Box<[E]>,
    /// [`build_table`] for `R2`.
    pub k2: Box<[E]>,
    /// Pass-1 twiddles: per column group `g`, per `k1 in 0..R1`, `lanes` real parts then `lanes`
    /// imaginary parts, each complex duplicated across its two lanes.
    pub tw: Box<[E]>,
}

impl<E: FftReal> TwoPassSmall<E> {
    /// The cheapest split of `len` into two [`TWO_PASS_RADICES`] of at least `lanes / 2`, by
    /// body operation counts: a ragged column group recomputes part of a register, so a split
    /// whose radices are multiples of `lanes / 2` can beat a balanced one.
    #[must_use]
    pub fn factors(len: usize, lanes: usize) -> Option<(usize, usize)> {
        let c = lanes / 2;
        let mut best: Option<(usize, usize, usize)> = None;

        for r1 in TWO_PASS_RADICES {
            if !len.is_multiple_of(r1) || r1 < c {
                continue;
            }
            let r2 = len / r1;
            if r2 < c || !TWO_PASS_RADICES.contains(&r2) {
                continue;
            }

            // Per pass-1 group: body, row loads and tile stores, then per block of `C` rows the
            // tile and twiddle loads, the multiplies, the transpose and the stores. Per pass-2
            // group: body, loads and stores.
            let transpose = match c {
                4 => 8,
                2 => 2,
                _ => 0,
            };
            let block = 6 * c + transpose + c;
            let pass1 = body_ops(r1) + 2 * r1 + r1.div_ceil(c) * block;
            let pass2 = body_ops(r2) + 2 * r2;
            let cost = r2.div_ceil(c) * pass1 + r1.div_ceil(c) * pass2;
            if best.is_none_or(|(_, _, b)| cost < b) {
                best = Some((r1, r2, cost));
            }
        }

        best.map(|(r1, r2, _)| (r1, r2))
    }

    /// Plan `len` at `lanes` lanes, or `None` when it has no two-radix split.
    #[must_use]
    pub fn new(len: usize, lanes: usize, dir: Direction) -> Option<Self> {
        let (n1, n2) = Self::factors(len, lanes)?;
        let c = lanes / 2;

        let mut tw = Vec::with_capacity(n2.div_ceil(c) * n1 * 2 * lanes);
        for g in 0..n2.div_ceil(c) {
            let p = group_start(g, c, n2);
            for k1 in 0..n1 {
                for part in 0..2 {
                    for l in 0..lanes {
                        let w = E::twiddle((p + l / 2) * k1, len, dir);
                        tw.push(if part == 0 { w.re } else { w.im });
                    }
                }
            }
        }

        Some(Self {
            n1,
            n2,
            lanes,
            k1: build_table::<E>(n1, dir, lanes),
            k2: build_table::<E>(n2, dir, lanes),
            tw: tw.into_boxed_slice(),
        })
    }
}

/// The first element of group `g` of `c`: `g c`, pulled back to end at `n` when ragged.
#[inline(always)]
fn group_start(g: usize, c: usize, n: usize) -> usize {
    if (g + 1) * c > n { n - c } else { g * c }
}

/// Whether `values` complex values and `twiddles` scalars are what an `n1 x n2` split at `lanes`
/// lanes (`C = lanes / 2` complex per register) indexes: exactly `n1 n2` values, and at least
/// `ceil(n2 / C) n1 2 lanes` twiddle scalars. `false` when either product overflows.
#[inline(always)]
const fn two_pass_fits(n1: usize, n2: usize, lanes: usize, values: usize, twiddles: usize) -> bool {
    let c = lanes / 2;
    if c == 0 {
        return false;
    }
    let n = match n1.checked_mul(n2) {
        Some(n) => n,
        None => return false,
    };
    let per_group = match n1.checked_mul(2 * lanes) {
        Some(t) => t,
        None => return false,
    };
    let tw = match n2.div_ceil(c).checked_mul(per_group) {
        Some(t) => t,
        None => return false,
    };
    values == n && twiddles >= tw
}

/// [`TwoPassSmall`] pass 1 with `R = R1`: `src` (the `N` input values) to `dst` (`N` values of
/// scratch, `Y[n2][k1]`).
///
/// # Panics
///
/// Panics unless `V::LANES == tp.lanes`, `R == tp.n1`, and both buffers hold `N` values.
#[inline(always)]
pub fn pass1<V: Packed, const R: usize>(
    tp: &TwoPassSmall<V::Element>,
    src: &[Complex<V::Element>],
    dst: &mut [Complex<V::Element>],
) where
    V::Element: FftReal,
{
    let lanes = V::LANES;
    let c = lanes / 2;
    let (n1, n2) = (tp.n1, tp.n2);
    let groups = n2.div_ceil(c);

    assert!(
        lanes == tp.lanes
            && R == n1
            && n2 >= c
            && two_pass_fits(n1, n2, lanes, src.len(), tp.tw.len())
            && dst.len() == src.len()
            && tp.k1.len() >= lanes * table(R).len(),
        "two-pass small buffers do not match the plan"
    );

    let x = src.as_ptr().cast::<V::Element>();
    let s = dst.as_mut_ptr().cast::<V::Element>();

    // The `R` outputs of one column group, one register each.
    let mut tile = core::mem::MaybeUninit::<[V; R]>::uninit();
    let t = tile.as_mut_ptr().cast::<V::Element>();

    let mut g = 0;
    while g < groups {
        let p = group_start(g, c, n2);

        // SAFETY: rows `n1 < R` of columns `p..p + C` lie in `src` (`p + C <= n2`), the tile holds
        // `R` registers, every twiddle slot is below `groups * R * 2 * lanes`, and each
        // `q0 + C <= R` and `(p + j) R + q0 + C <= N`.
        unsafe {
            run_strided::<V, R, false>(x.add(2 * p), 2 * n2, t, lanes, tp.k1.as_ptr());

            let w = tp.tw.as_ptr().add(g * R * 2 * lanes);
            let mut q = 0;
            while q < R {
                let q0 = group_start(q / c, c, R);
                let mut rows = [V::splat(<V::Element as FftReal>::from_f64(0.0)); 4];
                let mut j = 0;
                while j < c {
                    let k1 = q0 + j;
                    let a = V::load_unaligned(t.add(k1 * lanes));
                    let wr = V::load_unaligned(w.add(k1 * 2 * lanes));
                    let wi = V::load_unaligned(w.add(k1 * 2 * lanes + lanes));
                    rows[j] = crate::interleaved::cmul(a, wr, wi);
                    j += 1;
                }
                transpose_store::<V>(rows, s.add(2 * (p * R + q0)), 2 * R);
                q += c;
            }
        }

        g += 1;
    }
}

/// [`TwoPassSmall`] pass 2 with `R = R2`: `src` (pass 1's `Y`) to `dst` (the `N` outputs).
///
/// # Panics
///
/// Panics unless `V::LANES == tp.lanes`, `R == tp.n2`, and both buffers hold `N` values.
#[inline(always)]
pub fn pass2<V: Packed, const R: usize>(
    tp: &TwoPassSmall<V::Element>,
    src: &[Complex<V::Element>],
    dst: &mut [Complex<V::Element>],
) where
    V::Element: FftReal,
{
    let lanes = V::LANES;
    let c = lanes / 2;
    let n1 = tp.n1;

    assert!(
        lanes == tp.lanes
            && R == tp.n2
            && n1 >= c
            && matches!(n1.checked_mul(R), Some(n) if src.len() == n && dst.len() == n)
            && tp.k2.len() >= lanes * table(R).len(),
        "two-pass small buffers do not match the plan"
    );

    let s = src.as_ptr().cast::<V::Element>();
    let x = dst.as_mut_ptr().cast::<V::Element>();

    let mut q = 0;
    while q < n1 {
        let q0 = group_start(q / c, c, n1);
        // SAFETY: rows `n2 < R` of `k1 in q0..q0 + C` lie in both buffers (`q0 + C <= n1`).
        unsafe { run_strided::<V, R, false>(s.add(2 * q0), 2 * n1, x.add(2 * q0), 2 * n1, tp.k2.as_ptr()) };
        q += c;
    }
}

/// Transpose the first `C = V::LANES / 2` registers of `rows` as a `C x C` complex matrix and
/// store row `j` of the result at `dst + j * stride`.
///
/// # Safety
///
/// Every `dst + j * stride`, `j < C`, is valid for `V::LANES` scalars.
#[inline(always)]
unsafe fn transpose_store<V: Packed>(rows: [V; 4], dst: *mut V::Element, stride: usize) {
    unsafe {
        thermite::const_match! { V::LANES;
            2 => {
                rows[0].store_unaligned(dst);
            },
            4 => {
                let (a, b) = rows[0].interleave_by::<2>(rows[1]);
                a.store_unaligned(dst);
                b.store_unaligned(dst.add(stride));
            },
            8 => {
                let t = V::deinterleave_radix_by::<4, 2>(rows);
                t[0].store_unaligned(dst);
                t[1].store_unaligned(dst.add(stride));
                t[2].store_unaligned(dst.add(2 * stride));
                t[3].store_unaligned(dst.add(3 * stride));
            },
            _ => unreachable!("no two-pass transpose at {} lanes", V::LANES),
        }
    }
}

/// Constant `j` of the table: one register wide, or (`HALF`) one pair in the low lanes.
#[inline(always)]
pub(crate) unsafe fn kc<V: Packed, const HALF: bool>(k: *const V::Element, j: usize) -> V {
    unsafe {
        if const { HALF } {
            ld::<V, true>(k.add(2 * j))
        } else {
            V::load_unaligned(k.add(V::LANES * j))
        }
    }
}

/// `V::load_unaligned`, or (`HALF`) one complex into the low two lanes with the rest zero.
///
/// # Safety
///
/// `p` is valid for `V::LANES` reads (two when `HALF`).
#[inline(always)]
pub(crate) unsafe fn ld<V: Packed, const HALF: bool>(p: *const V::Element) -> V {
    if const { HALF } {
        // SAFETY: native registers are `repr(transparent)` over their storage, lanes in order
        // from offset 0, and an all-zero register is valid.
        unsafe {
            let mut v = core::mem::MaybeUninit::<V>::zeroed();
            core::ptr::copy_nonoverlapping(p, v.as_mut_ptr().cast::<V::Element>(), 2);
            v.assume_init()
        }
    } else {
        unsafe { V::load_unaligned(p) }
    }
}

/// `v.store_unaligned(p)`, or (`HALF`) its low two lanes.
///
/// # Safety
///
/// `p` is valid for `V::LANES` writes (two when `HALF`).
#[inline(always)]
pub(crate) unsafe fn st<V: Packed, const HALF: bool>(p: *mut V::Element, v: V) {
    if const { HALF } {
        // SAFETY: as in `ld`.
        unsafe { core::ptr::copy_nonoverlapping((&raw const v).cast::<V::Element>(), p, 2) }
    } else {
        unsafe { v.store_unaligned(p) }
    }
}

/// Whether a straight-line body exists for `n`.
#[must_use]
pub const fn covers(n: usize) -> bool {
    matches!(n, 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 | 26 | 27 | 29 | 31 | 33 | 34 | 38 | 46)
}

/// The constant table layout of size `n`.
pub(crate) const fn table(n: usize) -> &'static [K] {
    match n {
        2 => TABLE2,
        3 => TABLE3,
        4 => TABLE4,
        5 => TABLE5,
        6 => TABLE6,
        7 => TABLE7,
        8 => TABLE8,
        9 => TABLE9,
        10 => TABLE10,
        11 => TABLE11,
        12 => TABLE12,
        13 => TABLE13,
        14 => TABLE14,
        15 => TABLE15,
        16 => TABLE16,
        17 => TABLE17,
        18 => TABLE18,
        19 => TABLE19,
        20 => TABLE20,
        21 => TABLE21,
        22 => TABLE22,
        23 => TABLE23,
        26 => TABLE26,
        27 => TABLE27,
        29 => TABLE29,
        31 => TABLE31,
        33 => TABLE33,
        34 => TABLE34,
        38 => TABLE38,
        46 => TABLE46,
        _ => panic!("no small DFT for N"),
    }
}

/// Run the size-`N` body on the `N` registers at `src + i * ss` (`V::LANES / 2` complex each),
/// writing output `i` to `dst + i * ds`, with the constants from [`build_table`] at `V::LANES`.
/// `HALF`: one complex per register in its low two lanes (the rest zero), constants at two lanes.
/// All loads happen before any store, so `dst` may be `src`.
///
/// # Safety
///
/// [`covers`]`(N)`, every `src + i * ss` and `dst + i * ds` (`i < N`) is valid for `V::LANES`
/// scalars (two when `HALF`), and `k` holds the table.
#[inline(always)]
pub unsafe fn run_strided<V: Packed, const N: usize, const HALF: bool>(
    src: *const V::Element,
    ss: usize,
    dst: *mut V::Element,
    ds: usize,
    k: *const V::Element,
) {
    macro_rules! arm {
        ($f:ident; $($i:literal),*) => {{
            let y = $f::<V, HALF>([$(ld::<V, HALF>(src.add($i * ss))),*], k);
            $(st::<V, HALF>(dst.add($i * ds), y[$i]);)*
        }};
    }

    unsafe {
        thermite::const_match! { N;
            2 => arm!(dft2; 0, 1),
            3 => arm!(dft3; 0, 1, 2),
            4 => arm!(dft4; 0, 1, 2, 3),
            5 => arm!(dft5; 0, 1, 2, 3, 4),
            6 => arm!(dft6; 0, 1, 2, 3, 4, 5),
            7 => arm!(dft7; 0, 1, 2, 3, 4, 5, 6),
            8 => arm!(dft8; 0, 1, 2, 3, 4, 5, 6, 7),
            9 => arm!(dft9; 0, 1, 2, 3, 4, 5, 6, 7, 8),
            10 => arm!(dft10; 0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
            11 => arm!(dft11; 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10),
            12 => arm!(dft12; 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11),
            13 => arm!(dft13; 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12),
            14 => arm!(dft14; 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13),
            15 => arm!(dft15; 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14),
            16 => arm!(dft16; 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
            17 => arm!(dft17; 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16),
            18 => arm!(dft18; 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17),
            19 => arm!(dft19; 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18),
            20 => arm!(dft20; 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19),
            21 => arm!(dft21; 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20),
            22 => arm!(dft22; 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21),
            23 => arm!(dft23; 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22),
            26 => arm!(dft26; 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25),
            27 => arm!(dft27; 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26),
            29 => arm!(dft29; 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28),
            31 => arm!(dft31; 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30),
            33 => arm!(dft33; 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32),
            34 => arm!(dft34; 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33),
            38 => arm!(dft38; 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37),
            46 => arm!(dft46; 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45),
            _ => unreachable!(),
        }
    }
}

/// Register operations in the size-`n` body (the generator's count), for [`TwoPassSmall::factors`].
const fn body_ops(n: usize) -> usize {
    match n {
        2 => 2,
        3 => 7,
        4 => 10,
        5 => 20,
        6 => 20,
        7 => 36,
        8 => 36,
        9 => 54,
        10 => 50,
        11 => 80,
        12 => 58,
        13 => 108,
        14 => 86,
        15 => 95,
        16 => 106,
        17 => 176,
        18 => 126,
        19 => 216,
        20 => 130,
        21 => 157,
        22 => 182,
        23 => 308,
        26 => 242,
        27 => 273,
        29 => 476,
        31 => 540,
        33 => 317,
        34 => 386,
        38 => 470,
        46 => 662,
        _ => usize::MAX / 4,
    }
}

const TABLE2: &[K] = &[];
const TABLE3: &[K] = &[K::Cos(1, 6), K::Sin(1, 6)];
const TABLE4: &[K] = &[K::Rot];
const TABLE5: &[K] = &[K::Cos(1, 5), K::Cos(1, 10), K::Sin(1, 10), K::Sin(1, 5)];
const TABLE6: &[K] = &[K::Cos(1, 6), K::Sin(1, 6)];
const TABLE7: &[K] = &[K::Cos(1, 7), K::Cos(3, 14), K::Cos(1, 14), K::Sin(3, 14), K::Sin(1, 7), K::Sin(1, 14)];
const TABLE8: &[K] = &[K::Rot, K::Sin(1, 8), K::Cos(1, 8)];
const TABLE9: &[K] = &[K::Cos(1, 6), K::Sin(1, 6), K::Sin(1, 9), K::Cos(1, 9), K::Sin(2, 9), K::Cos(2, 9), K::Sin(1, 18), K::Cos(1, 18)];
const TABLE10: &[K] = &[K::Cos(1, 5), K::Cos(1, 10), K::Sin(1, 10), K::Sin(1, 5)];
const TABLE11: &[K] = &[K::Cos(1, 11), K::Cos(2, 11), K::Cos(5, 22), K::Cos(3, 22), K::Cos(1, 22), K::Sin(2, 11), K::Sin(1, 11), K::Sin(5, 22), K::Sin(3, 22), K::Sin(1, 22)];
const TABLE12: &[K] = &[K::Rot, K::Cos(1, 6), K::Sin(1, 6)];
const TABLE13: &[K] = &[K::Cos(1, 13), K::Cos(2, 13), K::Cos(3, 13), K::Cos(5, 26), K::Cos(3, 26), K::Cos(1, 26), K::Sin(2, 13), K::Sin(1, 13), K::Sin(3, 13), K::Sin(5, 26), K::Sin(3, 26), K::Sin(1, 26)];
const TABLE14: &[K] = &[K::Cos(1, 7), K::Cos(3, 14), K::Cos(1, 14), K::Sin(3, 14), K::Sin(1, 7), K::Sin(1, 14)];
const TABLE15: &[K] = &[K::Cos(1, 5), K::Cos(1, 10), K::Sin(1, 10), K::Sin(1, 5), K::Cos(1, 6), K::Sin(1, 6)];
const TABLE16: &[K] = &[K::Rot, K::Sin(1, 8), K::Cos(1, 8), K::Sin(1, 16), K::Cos(1, 16), K::Sin(3, 16), K::Cos(3, 16)];
const TABLE17: &[K] = &[K::Cos(1, 17), K::Cos(2, 17), K::Cos(3, 17), K::Cos(4, 17), K::Cos(7, 34), K::Cos(5, 34), K::Cos(3, 34), K::Cos(1, 34), K::Sin(2, 17), K::Sin(1, 17), K::Sin(3, 17), K::Sin(4, 17), K::Sin(7, 34), K::Sin(5, 34), K::Sin(3, 34), K::Sin(1, 34)];
const TABLE18: &[K] = &[K::Cos(1, 6), K::Sin(1, 6), K::Sin(1, 9), K::Cos(1, 9), K::Sin(2, 9), K::Cos(2, 9), K::Sin(1, 18), K::Cos(1, 18)];
const TABLE19: &[K] = &[K::Cos(1, 19), K::Cos(2, 19), K::Cos(3, 19), K::Cos(4, 19), K::Cos(9, 38), K::Cos(7, 38), K::Cos(5, 38), K::Cos(3, 38), K::Cos(1, 38), K::Sin(2, 19), K::Sin(1, 19), K::Sin(3, 19), K::Sin(4, 19), K::Sin(9, 38), K::Sin(7, 38), K::Sin(5, 38), K::Sin(3, 38), K::Sin(1, 38)];
const TABLE20: &[K] = &[K::Cos(1, 5), K::Cos(1, 10), K::Sin(1, 10), K::Sin(1, 5), K::Rot];
const TABLE21: &[K] = &[K::Cos(1, 7), K::Cos(3, 14), K::Cos(1, 14), K::Sin(3, 14), K::Sin(1, 7), K::Sin(1, 14), K::Cos(1, 6), K::Sin(1, 6)];
const TABLE22: &[K] = &[K::Cos(1, 11), K::Cos(2, 11), K::Cos(5, 22), K::Cos(3, 22), K::Cos(1, 22), K::Sin(2, 11), K::Sin(1, 11), K::Sin(5, 22), K::Sin(3, 22), K::Sin(1, 22)];
const TABLE23: &[K] = &[K::Cos(1, 23), K::Cos(2, 23), K::Cos(3, 23), K::Cos(4, 23), K::Cos(5, 23), K::Cos(11, 46), K::Cos(9, 46), K::Cos(7, 46), K::Cos(5, 46), K::Cos(3, 46), K::Cos(1, 46), K::Sin(2, 23), K::Sin(1, 23), K::Sin(3, 23), K::Sin(4, 23), K::Sin(5, 23), K::Sin(11, 46), K::Sin(9, 46), K::Sin(7, 46), K::Sin(5, 46), K::Sin(3, 46), K::Sin(1, 46)];
const TABLE26: &[K] = &[K::Cos(1, 13), K::Cos(2, 13), K::Cos(3, 13), K::Cos(5, 26), K::Cos(3, 26), K::Cos(1, 26), K::Sin(2, 13), K::Sin(1, 13), K::Sin(3, 13), K::Sin(5, 26), K::Sin(3, 26), K::Sin(1, 26)];
const TABLE27: &[K] = &[K::Cos(1, 6), K::Sin(1, 6), K::Sin(1, 9), K::Cos(1, 9), K::Sin(2, 9), K::Cos(2, 9), K::Sin(1, 27), K::Cos(1, 27), K::Sin(4, 27), K::Cos(4, 27), K::Sin(13, 54), K::Cos(13, 54), K::Sin(2, 27), K::Cos(2, 27), K::Sin(5, 27), K::Cos(5, 27), K::Sin(11, 54), K::Cos(11, 54), K::Sin(1, 18), K::Cos(1, 18), K::Sin(1, 54), K::Cos(1, 54), K::Sin(7, 54), K::Cos(7, 54), K::Sin(5, 54), K::Cos(5, 54)];
const TABLE29: &[K] = &[K::Cos(1, 29), K::Cos(2, 29), K::Cos(3, 29), K::Cos(4, 29), K::Cos(5, 29), K::Cos(6, 29), K::Cos(7, 29), K::Cos(13, 58), K::Cos(11, 58), K::Cos(9, 58), K::Cos(7, 58), K::Cos(5, 58), K::Cos(3, 58), K::Cos(1, 58), K::Sin(2, 29), K::Sin(1, 29), K::Sin(3, 29), K::Sin(4, 29), K::Sin(5, 29), K::Sin(6, 29), K::Sin(7, 29), K::Sin(13, 58), K::Sin(11, 58), K::Sin(9, 58), K::Sin(7, 58), K::Sin(5, 58), K::Sin(3, 58), K::Sin(1, 58)];
const TABLE31: &[K] = &[K::Cos(1, 31), K::Cos(2, 31), K::Cos(3, 31), K::Cos(4, 31), K::Cos(5, 31), K::Cos(6, 31), K::Cos(7, 31), K::Cos(15, 62), K::Cos(13, 62), K::Cos(11, 62), K::Cos(9, 62), K::Cos(7, 62), K::Cos(5, 62), K::Cos(3, 62), K::Cos(1, 62), K::Sin(2, 31), K::Sin(1, 31), K::Sin(3, 31), K::Sin(4, 31), K::Sin(5, 31), K::Sin(6, 31), K::Sin(7, 31), K::Sin(15, 62), K::Sin(13, 62), K::Sin(11, 62), K::Sin(9, 62), K::Sin(7, 62), K::Sin(5, 62), K::Sin(3, 62), K::Sin(1, 62)];
const TABLE33: &[K] = &[K::Cos(1, 11), K::Cos(2, 11), K::Cos(5, 22), K::Cos(3, 22), K::Cos(1, 22), K::Sin(2, 11), K::Sin(1, 11), K::Sin(5, 22), K::Sin(3, 22), K::Sin(1, 22), K::Cos(1, 6), K::Sin(1, 6)];
const TABLE34: &[K] = &[K::Cos(1, 17), K::Cos(2, 17), K::Cos(3, 17), K::Cos(4, 17), K::Cos(7, 34), K::Cos(5, 34), K::Cos(3, 34), K::Cos(1, 34), K::Sin(2, 17), K::Sin(1, 17), K::Sin(3, 17), K::Sin(4, 17), K::Sin(7, 34), K::Sin(5, 34), K::Sin(3, 34), K::Sin(1, 34)];
const TABLE38: &[K] = &[K::Cos(1, 19), K::Cos(2, 19), K::Cos(3, 19), K::Cos(4, 19), K::Cos(9, 38), K::Cos(7, 38), K::Cos(5, 38), K::Cos(3, 38), K::Cos(1, 38), K::Sin(2, 19), K::Sin(1, 19), K::Sin(3, 19), K::Sin(4, 19), K::Sin(9, 38), K::Sin(7, 38), K::Sin(5, 38), K::Sin(3, 38), K::Sin(1, 38)];
const TABLE46: &[K] = &[K::Cos(1, 23), K::Cos(2, 23), K::Cos(3, 23), K::Cos(4, 23), K::Cos(5, 23), K::Cos(11, 46), K::Cos(9, 46), K::Cos(7, 46), K::Cos(5, 46), K::Cos(3, 46), K::Cos(1, 46), K::Sin(2, 23), K::Sin(1, 23), K::Sin(3, 23), K::Sin(4, 23), K::Sin(5, 23), K::Sin(11, 46), K::Sin(9, 46), K::Sin(7, 46), K::Sin(5, 46), K::Sin(3, 46), K::Sin(1, 46)];

/// `N = 2`: 2 ops, 0 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_table`]).
#[inline(always)]
pub unsafe fn dft2<V: Packed, const HALF: bool>(a: [V; 2], _k: *const V::Element) -> [V; 2] {
    let [v0, v1] = a;
    let v2 = v0 + v1;
    let v3 = v0 - v1;
    [v2, v3]
}

/// `N = 3`: 7 ops, 2 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_table`]).
#[inline(always)]
pub unsafe fn dft3<V: Packed, const HALF: bool>(a: [V; 3], k: *const V::Element) -> [V; 3] {
    unsafe {
        let [v0, v1, v2] = a;
        let v3 = v1 + v2;
        let v4 = v1 - v2;
        let v5 = swap_re_im(v4);
        let v6 = v0 + v3;
        let v7 = v3.nmul_adde(kc::<V, HALF>(k, 0), v0);
        let v8 = v5.mul_adde(kc::<V, HALF>(k, 1), v7);
        let v9 = v5.nmul_adde(kc::<V, HALF>(k, 1), v7);
        [v6, v8, v9]
    }
}

/// `N = 4`: 10 ops, 1 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_table`]).
#[inline(always)]
pub unsafe fn dft4<V: Packed, const HALF: bool>(a: [V; 4], k: *const V::Element) -> [V; 4] {
    unsafe {
        let [v0, v1, v2, v3] = a;
        let v4 = v0 + v2;
        let v5 = v0 - v2;
        let v6 = v1 + v3;
        let v7 = v1 - v3;
        let v8 = swap_re_im(v7);
        let v9 = v4 + v6;
        let v10 = v4 - v6;
        let v11 = v8 ^ kc::<V, HALF>(k, 0);
        let v12 = v5 + v11;
        let v13 = v5 - v11;
        [v9, v12, v10, v13]
    }
}

/// `N = 5`: 20 ops, 4 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_table`]).
#[inline(always)]
pub unsafe fn dft5<V: Packed, const HALF: bool>(a: [V; 5], k: *const V::Element) -> [V; 5] {
    unsafe {
        let [v0, v1, v2, v3, v4] = a;
        let v5 = v2 + v3;
        let v6 = v2 - v3;
        let v7 = swap_re_im(v6);
        let v8 = v7 * kc::<V, HALF>(k, 2);
        let v9 = v7 * kc::<V, HALF>(k, 3);
        let v10 = v1 + v4;
        let v11 = v1 - v4;
        let v12 = swap_re_im(v11);
        let v13 = v12.mul_adde(kc::<V, HALF>(k, 3), v8);
        let v14 = v12.mul_sube(kc::<V, HALF>(k, 2), v9);
        let v15 = v0 + v10;
        let v16 = v5 + v15;
        let v17 = v10.mul_adde(kc::<V, HALF>(k, 0), v0);
        let v18 = v10.nmul_adde(kc::<V, HALF>(k, 1), v0);
        let v19 = v5.mul_adde(kc::<V, HALF>(k, 0), v18);
        let v20 = v5.nmul_adde(kc::<V, HALF>(k, 1), v17);
        let v21 = v20 + v13;
        let v22 = v20 - v13;
        let v23 = v19 + v14;
        let v24 = v19 - v14;
        [v16, v21, v23, v24, v22]
    }
}

/// `N = 6`: 20 ops, 2 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_table`]).
#[inline(always)]
pub unsafe fn dft6<V: Packed, const HALF: bool>(a: [V; 6], k: *const V::Element) -> [V; 6] {
    unsafe {
        let [v0, v1, v2, v3, v4, v5] = a;
        let v6 = v2 + v4;
        let v7 = v2 - v4;
        let v8 = swap_re_im(v7);
        let v9 = v0 + v6;
        let v10 = v6.nmul_adde(kc::<V, HALF>(k, 0), v0);
        let v11 = v8.mul_adde(kc::<V, HALF>(k, 1), v10);
        let v12 = v8.nmul_adde(kc::<V, HALF>(k, 1), v10);
        let v13 = v1 + v5;
        let v14 = v1 - v5;
        let v15 = swap_re_im(v14);
        let v16 = v3 + v13;
        let v17 = v13.nmul_adde(kc::<V, HALF>(k, 0), v3);
        let v18 = v9 + v16;
        let v19 = v9 - v16;
        let v20 = v15.nmul_adde(kc::<V, HALF>(k, 1), v17);
        let v21 = v15.mul_adde(kc::<V, HALF>(k, 1), v17);
        let v22 = v12 + v21;
        let v23 = v12 - v21;
        let v24 = v11 - v20;
        let v25 = v11 + v20;
        [v18, v24, v22, v19, v25, v23]
    }
}

/// `N = 7`: 36 ops, 6 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_table`]).
#[inline(always)]
pub unsafe fn dft7<V: Packed, const HALF: bool>(a: [V; 7], k: *const V::Element) -> [V; 7] {
    unsafe {
        let [v0, v1, v2, v3, v4, v5, v6] = a;
        let v7 = v3 + v4;
        let v8 = v3 - v4;
        let v9 = swap_re_im(v8);
        let v10 = v2 + v5;
        let v11 = v2 - v5;
        let v12 = swap_re_im(v11);
        let v13 = v1 + v6;
        let v14 = v1 - v6;
        let v15 = swap_re_im(v14);
        let v16 = v12 * kc::<V, HALF>(k, 3);
        let v17 = v15.mul_adde(kc::<V, HALF>(k, 4), v16);
        let v18 = v9.mul_adde(kc::<V, HALF>(k, 5), v17);
        let v19 = v12 * kc::<V, HALF>(k, 5);
        let v20 = v15.mul_sube(kc::<V, HALF>(k, 3), v19);
        let v21 = v9.nmul_adde(kc::<V, HALF>(k, 4), v20);
        let v22 = v12 * kc::<V, HALF>(k, 4);
        let v23 = v15.mul_sube(kc::<V, HALF>(k, 5), v22);
        let v24 = v9.mul_adde(kc::<V, HALF>(k, 3), v23);
        let v25 = v0 + v13;
        let v26 = v10 + v25;
        let v27 = v7 + v26;
        let v28 = v13.mul_adde(kc::<V, HALF>(k, 0), v0);
        let v29 = v10.nmul_adde(kc::<V, HALF>(k, 1), v28);
        let v30 = v7.nmul_adde(kc::<V, HALF>(k, 2), v29);
        let v31 = v30 + v18;
        let v32 = v30 - v18;
        let v33 = v13.nmul_adde(kc::<V, HALF>(k, 1), v0);
        let v34 = v13.nmul_adde(kc::<V, HALF>(k, 2), v0);
        let v35 = v10.mul_adde(kc::<V, HALF>(k, 0), v34);
        let v36 = v10.nmul_adde(kc::<V, HALF>(k, 2), v33);
        let v37 = v7.mul_adde(kc::<V, HALF>(k, 0), v36);
        let v38 = v7.nmul_adde(kc::<V, HALF>(k, 1), v35);
        let v39 = v38 + v24;
        let v40 = v38 - v24;
        let v41 = v37 + v21;
        let v42 = v37 - v21;
        [v27, v31, v41, v39, v40, v42, v32]
    }
}

/// `N = 8`: 36 ops, 3 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_table`]).
#[inline(always)]
pub unsafe fn dft8<V: Packed, const HALF: bool>(a: [V; 8], k: *const V::Element) -> [V; 8] {
    unsafe {
        let [v0, v1, v2, v3, v4, v5, v6, v7] = a;
        let v8 = v0 + v4;
        let v9 = v0 - v4;
        let v10 = v2 + v6;
        let v11 = v2 - v6;
        let v12 = swap_re_im(v11);
        let v13 = v12 ^ kc::<V, HALF>(k, 0);
        let v14 = v9 + v13;
        let v15 = v9 - v13;
        let v16 = v8 + v10;
        let v17 = v8 - v10;
        let v18 = v1 + v5;
        let v19 = v1 - v5;
        let v20 = swap_re_im(v19);
        let v21 = v20 * kc::<V, HALF>(k, 1);
        let v22 = v19.mul_adde(kc::<V, HALF>(k, 2), v21);
        let v23 = v3 + v7;
        let v24 = v3 - v7;
        let v25 = swap_re_im(v24);
        let v26 = v25 * kc::<V, HALF>(k, 1);
        let v27 = v24.mul_sube(kc::<V, HALF>(k, 2), v26);
        let v28 = v22 - v27;
        let v29 = v22 + v27;
        let v30 = swap_re_im(v29);
        let v31 = v30 ^ kc::<V, HALF>(k, 0);
        let v32 = v15 + v31;
        let v33 = v15 - v31;
        let v34 = v14 + v28;
        let v35 = v14 - v28;
        let v36 = v18 + v23;
        let v37 = v18 - v23;
        let v38 = swap_re_im(v37);
        let v39 = v38 ^ kc::<V, HALF>(k, 0);
        let v40 = v17 + v39;
        let v41 = v17 - v39;
        let v42 = v16 + v36;
        let v43 = v16 - v36;
        [v42, v34, v40, v32, v43, v35, v41, v33]
    }
}

/// `N = 9`: 54 ops, 8 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_table`]).
#[inline(always)]
pub unsafe fn dft9<V: Packed, const HALF: bool>(a: [V; 9], k: *const V::Element) -> [V; 9] {
    unsafe {
        let [v0, v1, v2, v3, v4, v5, v6, v7, v8] = a;
        let v9 = v3 + v6;
        let v10 = v3 - v6;
        let v11 = swap_re_im(v10);
        let v12 = v0 + v9;
        let v13 = v9.nmul_adde(kc::<V, HALF>(k, 0), v0);
        let v14 = v11.mul_adde(kc::<V, HALF>(k, 1), v13);
        let v15 = v11.nmul_adde(kc::<V, HALF>(k, 1), v13);
        let v16 = v4 + v7;
        let v17 = v4 - v7;
        let v18 = swap_re_im(v17);
        let v19 = v1 + v16;
        let v20 = v16.nmul_adde(kc::<V, HALF>(k, 0), v1);
        let v21 = v18.mul_adde(kc::<V, HALF>(k, 1), v20);
        let v22 = v18.nmul_adde(kc::<V, HALF>(k, 1), v20);
        let v23 = swap_re_im(v22);
        let v24 = v23 * kc::<V, HALF>(k, 4);
        let v25 = v22.mul_adde(kc::<V, HALF>(k, 5), v24);
        let v26 = swap_re_im(v21);
        let v27 = v26 * kc::<V, HALF>(k, 2);
        let v28 = v21.mul_adde(kc::<V, HALF>(k, 3), v27);
        let v29 = v5 + v8;
        let v30 = v5 - v8;
        let v31 = swap_re_im(v30);
        let v32 = v2 + v29;
        let v33 = v29.nmul_adde(kc::<V, HALF>(k, 0), v2);
        let v34 = v31.mul_adde(kc::<V, HALF>(k, 1), v33);
        let v35 = v31.nmul_adde(kc::<V, HALF>(k, 1), v33);
        let v36 = swap_re_im(v35);
        let v37 = v36 * kc::<V, HALF>(k, 6);
        let v38 = v35.mul_sube(kc::<V, HALF>(k, 7), v37);
        let v39 = v25 - v38;
        let v40 = v25 + v38;
        let v41 = swap_re_im(v40);
        let v42 = v15 + v39;
        let v43 = v39.nmul_adde(kc::<V, HALF>(k, 0), v15);
        let v44 = v41.mul_adde(kc::<V, HALF>(k, 1), v43);
        let v45 = v41.nmul_adde(kc::<V, HALF>(k, 1), v43);
        let v46 = swap_re_im(v34);
        let v47 = v46 * kc::<V, HALF>(k, 4);
        let v48 = v34.mul_adde(kc::<V, HALF>(k, 5), v47);
        let v49 = v28 + v48;
        let v50 = v28 - v48;
        let v51 = swap_re_im(v50);
        let v52 = v14 + v49;
        let v53 = v49.nmul_adde(kc::<V, HALF>(k, 0), v14);
        let v54 = v51.mul_adde(kc::<V, HALF>(k, 1), v53);
        let v55 = v51.nmul_adde(kc::<V, HALF>(k, 1), v53);
        let v56 = v19 + v32;
        let v57 = v19 - v32;
        let v58 = swap_re_im(v57);
        let v59 = v12 + v56;
        let v60 = v56.nmul_adde(kc::<V, HALF>(k, 0), v12);
        let v61 = v58.mul_adde(kc::<V, HALF>(k, 1), v60);
        let v62 = v58.nmul_adde(kc::<V, HALF>(k, 1), v60);
        [v59, v52, v42, v61, v54, v44, v62, v55, v45]
    }
}

/// `N = 10`: 50 ops, 4 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_table`]).
#[inline(always)]
pub unsafe fn dft10<V: Packed, const HALF: bool>(a: [V; 10], k: *const V::Element) -> [V; 10] {
    unsafe {
        let [v0, v1, v2, v3, v4, v5, v6, v7, v8, v9] = a;
        let v10 = v4 + v6;
        let v11 = v4 - v6;
        let v12 = swap_re_im(v11);
        let v13 = v12 * kc::<V, HALF>(k, 2);
        let v14 = v12 * kc::<V, HALF>(k, 3);
        let v15 = v2 + v8;
        let v16 = v2 - v8;
        let v17 = swap_re_im(v16);
        let v18 = v17.mul_adde(kc::<V, HALF>(k, 3), v13);
        let v19 = v17.mul_sube(kc::<V, HALF>(k, 2), v14);
        let v20 = v0 + v15;
        let v21 = v10 + v20;
        let v22 = v15.mul_adde(kc::<V, HALF>(k, 0), v0);
        let v23 = v15.nmul_adde(kc::<V, HALF>(k, 1), v0);
        let v24 = v10.mul_adde(kc::<V, HALF>(k, 0), v23);
        let v25 = v10.nmul_adde(kc::<V, HALF>(k, 1), v22);
        let v26 = v25 + v18;
        let v27 = v25 - v18;
        let v28 = v24 + v19;
        let v29 = v24 - v19;
        let v30 = v1 + v9;
        let v31 = v1 - v9;
        let v32 = swap_re_im(v31);
        let v33 = v32 * kc::<V, HALF>(k, 2);
        let v34 = v32 * kc::<V, HALF>(k, 3);
        let v35 = v3 + v7;
        let v36 = v3 - v7;
        let v37 = swap_re_im(v36);
        let v38 = v37.mul_adde(kc::<V, HALF>(k, 3), v33);
        let v39 = v37.mul_sube(kc::<V, HALF>(k, 2), v34);
        let v40 = v5 + v35;
        let v41 = v30 + v40;
        let v42 = v21 + v41;
        let v43 = v21 - v41;
        let v44 = v35.mul_adde(kc::<V, HALF>(k, 0), v5);
        let v45 = v35.nmul_adde(kc::<V, HALF>(k, 1), v5);
        let v46 = v30.mul_adde(kc::<V, HALF>(k, 0), v45);
        let v47 = v30.nmul_adde(kc::<V, HALF>(k, 1), v44);
        let v48 = v47 - v38;
        let v49 = v47 + v38;
        let v50 = v27 + v49;
        let v51 = v27 - v49;
        let v52 = v26 - v48;
        let v53 = v26 + v48;
        let v54 = v46 - v39;
        let v55 = v46 + v39;
        let v56 = v29 - v55;
        let v57 = v29 + v55;
        let v58 = v28 + v54;
        let v59 = v28 - v54;
        [v42, v52, v58, v56, v50, v43, v53, v59, v57, v51]
    }
}

/// `N = 11`: 80 ops, 10 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_table`]).
#[inline(always)]
pub unsafe fn dft11<V: Packed, const HALF: bool>(a: [V; 11], k: *const V::Element) -> [V; 11] {
    unsafe {
        let [v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10] = a;
        let v11 = v5 + v6;
        let v12 = v5 - v6;
        let v13 = swap_re_im(v12);
        let v14 = v4 + v7;
        let v15 = v4 - v7;
        let v16 = swap_re_im(v15);
        let v17 = v3 + v8;
        let v18 = v3 - v8;
        let v19 = swap_re_im(v18);
        let v20 = v2 + v9;
        let v21 = v2 - v9;
        let v22 = swap_re_im(v21);
        let v23 = v1 + v10;
        let v24 = v1 - v10;
        let v25 = swap_re_im(v24);
        let v26 = v0 + v23;
        let v27 = v20 + v26;
        let v28 = v17 + v27;
        let v29 = v14 + v28;
        let v30 = v11 + v29;
        let v31 = v23.mul_adde(kc::<V, HALF>(k, 0), v0);
        let v32 = v20.mul_adde(kc::<V, HALF>(k, 1), v31);
        let v33 = v17.nmul_adde(kc::<V, HALF>(k, 2), v32);
        let v34 = v14.nmul_adde(kc::<V, HALF>(k, 3), v33);
        let v35 = v11.nmul_adde(kc::<V, HALF>(k, 4), v34);
        let v36 = v22 * kc::<V, HALF>(k, 5);
        let v37 = v25.mul_adde(kc::<V, HALF>(k, 6), v36);
        let v38 = v19.mul_adde(kc::<V, HALF>(k, 7), v37);
        let v39 = v16.mul_adde(kc::<V, HALF>(k, 8), v38);
        let v40 = v13.mul_adde(kc::<V, HALF>(k, 9), v39);
        let v41 = v35 + v40;
        let v42 = v35 - v40;
        let v43 = v23.mul_adde(kc::<V, HALF>(k, 1), v0);
        let v44 = v20.nmul_adde(kc::<V, HALF>(k, 3), v43);
        let v45 = v17.nmul_adde(kc::<V, HALF>(k, 4), v44);
        let v46 = v14.nmul_adde(kc::<V, HALF>(k, 2), v45);
        let v47 = v11.mul_adde(kc::<V, HALF>(k, 0), v46);
        let v48 = v22 * kc::<V, HALF>(k, 8);
        let v49 = v25.mul_adde(kc::<V, HALF>(k, 5), v48);
        let v50 = v19.nmul_adde(kc::<V, HALF>(k, 9), v49);
        let v51 = v16.nmul_adde(kc::<V, HALF>(k, 7), v50);
        let v52 = v13.nmul_adde(kc::<V, HALF>(k, 6), v51);
        let v53 = v47 + v52;
        let v54 = v47 - v52;
        let v55 = v23.nmul_adde(kc::<V, HALF>(k, 2), v0);
        let v56 = v20.nmul_adde(kc::<V, HALF>(k, 4), v55);
        let v57 = v17.mul_adde(kc::<V, HALF>(k, 1), v56);
        let v58 = v14.mul_adde(kc::<V, HALF>(k, 0), v57);
        let v59 = v11.nmul_adde(kc::<V, HALF>(k, 3), v58);
        let v60 = v22 * kc::<V, HALF>(k, 9);
        let v61 = v25.mul_sube(kc::<V, HALF>(k, 7), v60);
        let v62 = v19.nmul_adde(kc::<V, HALF>(k, 5), v61);
        let v63 = v16.mul_adde(kc::<V, HALF>(k, 6), v62);
        let v64 = v13.mul_adde(kc::<V, HALF>(k, 8), v63);
        let v65 = v59 + v64;
        let v66 = v59 - v64;
        let v67 = v23.nmul_adde(kc::<V, HALF>(k, 3), v0);
        let v68 = v20.nmul_adde(kc::<V, HALF>(k, 2), v67);
        let v69 = v17.mul_adde(kc::<V, HALF>(k, 0), v68);
        let v70 = v14.nmul_adde(kc::<V, HALF>(k, 4), v69);
        let v71 = v11.mul_adde(kc::<V, HALF>(k, 1), v70);
        let v72 = v22 * kc::<V, HALF>(k, 7);
        let v73 = v25.mul_sube(kc::<V, HALF>(k, 8), v72);
        let v74 = v19.mul_adde(kc::<V, HALF>(k, 6), v73);
        let v75 = v16.mul_adde(kc::<V, HALF>(k, 9), v74);
        let v76 = v13.nmul_adde(kc::<V, HALF>(k, 5), v75);
        let v77 = v71 + v76;
        let v78 = v71 - v76;
        let v79 = v23.nmul_adde(kc::<V, HALF>(k, 4), v0);
        let v80 = v20.mul_adde(kc::<V, HALF>(k, 0), v79);
        let v81 = v17.nmul_adde(kc::<V, HALF>(k, 3), v80);
        let v82 = v14.mul_adde(kc::<V, HALF>(k, 1), v81);
        let v83 = v11.nmul_adde(kc::<V, HALF>(k, 2), v82);
        let v84 = v22 * kc::<V, HALF>(k, 6);
        let v85 = v25.mul_sube(kc::<V, HALF>(k, 9), v84);
        let v86 = v19.mul_adde(kc::<V, HALF>(k, 8), v85);
        let v87 = v16.nmul_adde(kc::<V, HALF>(k, 5), v86);
        let v88 = v13.mul_adde(kc::<V, HALF>(k, 7), v87);
        let v89 = v83 + v88;
        let v90 = v83 - v88;
        [v30, v41, v53, v65, v77, v89, v90, v78, v66, v54, v42]
    }
}

/// `N = 12`: 58 ops, 3 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_table`]).
#[inline(always)]
pub unsafe fn dft12<V: Packed, const HALF: bool>(a: [V; 12], k: *const V::Element) -> [V; 12] {
    unsafe {
        let [v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11] = a;
        let v12 = v0 + v6;
        let v13 = v0 - v6;
        let v14 = v3 + v9;
        let v15 = v3 - v9;
        let v16 = swap_re_im(v15);
        let v17 = v16 ^ kc::<V, HALF>(k, 0);
        let v18 = v13 + v17;
        let v19 = v13 - v17;
        let v20 = v12 + v14;
        let v21 = v12 - v14;
        let v22 = v4 + v10;
        let v23 = v4 - v10;
        let v24 = v1 + v7;
        let v25 = v1 - v7;
        let v26 = swap_re_im(v25);
        let v27 = v26 ^ kc::<V, HALF>(k, 0);
        let v28 = v23 - v27;
        let v29 = v23 + v27;
        let v30 = v22 + v24;
        let v31 = v22 - v24;
        let v32 = v2 + v8;
        let v33 = v2 - v8;
        let v34 = v5 + v11;
        let v35 = v5 - v11;
        let v36 = swap_re_im(v35);
        let v37 = v36 ^ kc::<V, HALF>(k, 0);
        let v38 = v33 + v37;
        let v39 = v33 - v37;
        let v40 = v29 - v39;
        let v41 = v29 + v39;
        let v42 = swap_re_im(v41);
        let v43 = v19 + v40;
        let v44 = v40.nmul_adde(kc::<V, HALF>(k, 1), v19);
        let v45 = v42.mul_adde(kc::<V, HALF>(k, 2), v44);
        let v46 = v42.nmul_adde(kc::<V, HALF>(k, 2), v44);
        let v47 = v28 - v38;
        let v48 = v28 + v38;
        let v49 = swap_re_im(v48);
        let v50 = v18 + v47;
        let v51 = v47.nmul_adde(kc::<V, HALF>(k, 1), v18);
        let v52 = v49.mul_adde(kc::<V, HALF>(k, 2), v51);
        let v53 = v49.nmul_adde(kc::<V, HALF>(k, 2), v51);
        let v54 = v32 + v34;
        let v55 = v32 - v34;
        let v56 = v31 + v55;
        let v57 = v31 - v55;
        let v58 = swap_re_im(v57);
        let v59 = v21 + v56;
        let v60 = v56.nmul_adde(kc::<V, HALF>(k, 1), v21);
        let v61 = v58.nmul_adde(kc::<V, HALF>(k, 2), v60);
        let v62 = v58.mul_adde(kc::<V, HALF>(k, 2), v60);
        let v63 = v30 + v54;
        let v64 = v30 - v54;
        let v65 = swap_re_im(v64);
        let v66 = v20 + v63;
        let v67 = v63.nmul_adde(kc::<V, HALF>(k, 1), v20);
        let v68 = v65.mul_adde(kc::<V, HALF>(k, 2), v67);
        let v69 = v65.nmul_adde(kc::<V, HALF>(k, 2), v67);
        [v66, v52, v61, v43, v68, v53, v59, v45, v69, v50, v62, v46]
    }
}

/// `N = 13`: 108 ops, 12 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_table`]).
#[inline(always)]
pub unsafe fn dft13<V: Packed, const HALF: bool>(a: [V; 13], k: *const V::Element) -> [V; 13] {
    unsafe {
        let [v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12] = a;
        let v13 = v6 + v7;
        let v14 = v6 - v7;
        let v15 = swap_re_im(v14);
        let v16 = v5 + v8;
        let v17 = v5 - v8;
        let v18 = swap_re_im(v17);
        let v19 = v4 + v9;
        let v20 = v4 - v9;
        let v21 = swap_re_im(v20);
        let v22 = v3 + v10;
        let v23 = v3 - v10;
        let v24 = swap_re_im(v23);
        let v25 = v2 + v11;
        let v26 = v2 - v11;
        let v27 = swap_re_im(v26);
        let v28 = v1 + v12;
        let v29 = v1 - v12;
        let v30 = swap_re_im(v29);
        let v31 = v27 * kc::<V, HALF>(k, 9);
        let v32 = v30.mul_adde(kc::<V, HALF>(k, 6), v31);
        let v33 = v24.mul_adde(kc::<V, HALF>(k, 11), v32);
        let v34 = v21.nmul_adde(kc::<V, HALF>(k, 10), v33);
        let v35 = v18.nmul_adde(kc::<V, HALF>(k, 8), v34);
        let v36 = v15.nmul_adde(kc::<V, HALF>(k, 7), v35);
        let v37 = v28.mul_adde(kc::<V, HALF>(k, 1), v0);
        let v38 = v25.nmul_adde(kc::<V, HALF>(k, 3), v37);
        let v39 = v22.nmul_adde(kc::<V, HALF>(k, 5), v38);
        let v40 = v19.nmul_adde(kc::<V, HALF>(k, 4), v39);
        let v41 = v16.mul_adde(kc::<V, HALF>(k, 2), v40);
        let v42 = v13.mul_adde(kc::<V, HALF>(k, 0), v41);
        let v43 = v42 + v36;
        let v44 = v42 - v36;
        let v45 = v27 * kc::<V, HALF>(k, 11);
        let v46 = v30.mul_adde(kc::<V, HALF>(k, 8), v45);
        let v47 = v24.nmul_adde(kc::<V, HALF>(k, 9), v46);
        let v48 = v21.nmul_adde(kc::<V, HALF>(k, 7), v47);
        let v49 = v18.mul_adde(kc::<V, HALF>(k, 6), v48);
        let v50 = v15.mul_adde(kc::<V, HALF>(k, 10), v49);
        let v51 = v28.mul_adde(kc::<V, HALF>(k, 2), v0);
        let v52 = v25.nmul_adde(kc::<V, HALF>(k, 5), v51);
        let v53 = v22.nmul_adde(kc::<V, HALF>(k, 3), v52);
        let v54 = v19.mul_adde(kc::<V, HALF>(k, 0), v53);
        let v55 = v16.mul_adde(kc::<V, HALF>(k, 1), v54);
        let v56 = v13.nmul_adde(kc::<V, HALF>(k, 4), v55);
        let v57 = v56 - v50;
        let v58 = v56 + v50;
        let v59 = v27 * kc::<V, HALF>(k, 7);
        let v60 = v30.mul_sube(kc::<V, HALF>(k, 11), v59);
        let v61 = v24.mul_adde(kc::<V, HALF>(k, 10), v60);
        let v62 = v21.nmul_adde(kc::<V, HALF>(k, 6), v61);
        let v63 = v18.mul_adde(kc::<V, HALF>(k, 9), v62);
        let v64 = v15.nmul_adde(kc::<V, HALF>(k, 8), v63);
        let v65 = v28.nmul_adde(kc::<V, HALF>(k, 5), v0);
        let v66 = v25.mul_adde(kc::<V, HALF>(k, 0), v65);
        let v67 = v22.nmul_adde(kc::<V, HALF>(k, 4), v66);
        let v68 = v19.mul_adde(kc::<V, HALF>(k, 1), v67);
        let v69 = v16.nmul_adde(kc::<V, HALF>(k, 3), v68);
        let v70 = v13.mul_adde(kc::<V, HALF>(k, 2), v69);
        let v71 = v70 - v64;
        let v72 = v70 + v64;
        let v73 = v0 + v28;
        let v74 = v25 + v73;
        let v75 = v22 + v74;
        let v76 = v19 + v75;
        let v77 = v16 + v76;
        let v78 = v13 + v77;
        let v79 = v28.nmul_adde(kc::<V, HALF>(k, 3), v0);
        let v80 = v25.nmul_adde(kc::<V, HALF>(k, 4), v79);
        let v81 = v22.mul_adde(kc::<V, HALF>(k, 0), v80);
        let v82 = v19.mul_adde(kc::<V, HALF>(k, 2), v81);
        let v83 = v16.nmul_adde(kc::<V, HALF>(k, 5), v82);
        let v84 = v13.mul_adde(kc::<V, HALF>(k, 1), v83);
        let v85 = v28.nmul_adde(kc::<V, HALF>(k, 4), v0);
        let v86 = v28.mul_adde(kc::<V, HALF>(k, 0), v0);
        let v87 = v25.mul_adde(kc::<V, HALF>(k, 2), v85);
        let v88 = v25.mul_adde(kc::<V, HALF>(k, 1), v86);
        let v89 = v22.mul_adde(kc::<V, HALF>(k, 1), v87);
        let v90 = v22.mul_adde(kc::<V, HALF>(k, 2), v88);
        let v91 = v19.nmul_adde(kc::<V, HALF>(k, 3), v90);
        let v92 = v19.nmul_adde(kc::<V, HALF>(k, 5), v89);
        let v93 = v16.nmul_adde(kc::<V, HALF>(k, 4), v91);
        let v94 = v16.mul_adde(kc::<V, HALF>(k, 0), v92);
        let v95 = v13.nmul_adde(kc::<V, HALF>(k, 3), v94);
        let v96 = v13.nmul_adde(kc::<V, HALF>(k, 5), v93);
        let v97 = v27 * kc::<V, HALF>(k, 8);
        let v98 = v30.mul_sube(kc::<V, HALF>(k, 10), v97);
        let v99 = v24.mul_adde(kc::<V, HALF>(k, 6), v98);
        let v100 = v21.nmul_adde(kc::<V, HALF>(k, 11), v99);
        let v101 = v18.nmul_adde(kc::<V, HALF>(k, 7), v100);
        let v102 = v15.mul_adde(kc::<V, HALF>(k, 9), v101);
        let v103 = v95 - v102;
        let v104 = v95 + v102;
        let v105 = v27 * kc::<V, HALF>(k, 6);
        let v106 = v30.mul_adde(kc::<V, HALF>(k, 7), v105);
        let v107 = v24.mul_adde(kc::<V, HALF>(k, 8), v106);
        let v108 = v27 * kc::<V, HALF>(k, 10);
        let v109 = v30.mul_sube(kc::<V, HALF>(k, 9), v108);
        let v110 = v24.nmul_adde(kc::<V, HALF>(k, 7), v109);
        let v111 = v21.mul_adde(kc::<V, HALF>(k, 9), v107);
        let v112 = v21.mul_adde(kc::<V, HALF>(k, 8), v110);
        let v113 = v18.mul_adde(kc::<V, HALF>(k, 10), v111);
        let v114 = v18.nmul_adde(kc::<V, HALF>(k, 11), v112);
        let v115 = v15.mul_adde(kc::<V, HALF>(k, 11), v113);
        let v116 = v15.nmul_adde(kc::<V, HALF>(k, 6), v114);
        let v117 = v96 - v115;
        let v118 = v96 + v115;
        let v119 = v84 - v116;
        let v120 = v84 + v116;
        [v78, v118, v43, v58, v120, v104, v72, v71, v103, v119, v57, v44, v117]
    }
}

/// `N = 14`: 86 ops, 6 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_table`]).
#[inline(always)]
pub unsafe fn dft14<V: Packed, const HALF: bool>(a: [V; 14], k: *const V::Element) -> [V; 14] {
    unsafe {
        let [v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13] = a;
        let v14 = v6 + v8;
        let v15 = v6 - v8;
        let v16 = swap_re_im(v15);
        let v17 = v4 + v10;
        let v18 = v4 - v10;
        let v19 = swap_re_im(v18);
        let v20 = v19 * kc::<V, HALF>(k, 3);
        let v21 = v19 * kc::<V, HALF>(k, 5);
        let v22 = v19 * kc::<V, HALF>(k, 4);
        let v23 = v2 + v12;
        let v24 = v2 - v12;
        let v25 = swap_re_im(v24);
        let v26 = v25.mul_adde(kc::<V, HALF>(k, 4), v20);
        let v27 = v16.mul_adde(kc::<V, HALF>(k, 5), v26);
        let v28 = v25.mul_sube(kc::<V, HALF>(k, 3), v21);
        let v29 = v25.mul_sube(kc::<V, HALF>(k, 5), v22);
        let v30 = v16.mul_adde(kc::<V, HALF>(k, 3), v29);
        let v31 = v16.nmul_adde(kc::<V, HALF>(k, 4), v28);
        let v32 = v0 + v23;
        let v33 = v17 + v32;
        let v34 = v14 + v33;
        let v35 = v23.mul_adde(kc::<V, HALF>(k, 0), v0);
        let v36 = v17.nmul_adde(kc::<V, HALF>(k, 1), v35);
        let v37 = v14.nmul_adde(kc::<V, HALF>(k, 2), v36);
        let v38 = v37 + v27;
        let v39 = v37 - v27;
        let v40 = v23.nmul_adde(kc::<V, HALF>(k, 1), v0);
        let v41 = v23.nmul_adde(kc::<V, HALF>(k, 2), v0);
        let v42 = v17.mul_adde(kc::<V, HALF>(k, 0), v41);
        let v43 = v17.nmul_adde(kc::<V, HALF>(k, 2), v40);
        let v44 = v14.mul_adde(kc::<V, HALF>(k, 0), v43);
        let v45 = v14.nmul_adde(kc::<V, HALF>(k, 1), v42);
        let v46 = v45 + v30;
        let v47 = v45 - v30;
        let v48 = v44 + v31;
        let v49 = v44 - v31;
        let v50 = v1 + v13;
        let v51 = v1 - v13;
        let v52 = swap_re_im(v51);
        let v53 = v3 + v11;
        let v54 = v3 - v11;
        let v55 = swap_re_im(v54);
        let v56 = v55 * kc::<V, HALF>(k, 3);
        let v57 = v55 * kc::<V, HALF>(k, 5);
        let v58 = v55 * kc::<V, HALF>(k, 4);
        let v59 = v5 + v9;
        let v60 = v5 - v9;
        let v61 = swap_re_im(v60);
        let v62 = v61.mul_adde(kc::<V, HALF>(k, 4), v56);
        let v63 = v52.mul_adde(kc::<V, HALF>(k, 5), v62);
        let v64 = v61.mul_sube(kc::<V, HALF>(k, 3), v57);
        let v65 = v61.mul_sube(kc::<V, HALF>(k, 5), v58);
        let v66 = v52.mul_adde(kc::<V, HALF>(k, 3), v65);
        let v67 = v52.nmul_adde(kc::<V, HALF>(k, 4), v64);
        let v68 = v7 + v59;
        let v69 = v53 + v68;
        let v70 = v50 + v69;
        let v71 = v34 + v70;
        let v72 = v34 - v70;
        let v73 = v59.mul_adde(kc::<V, HALF>(k, 0), v7);
        let v74 = v53.nmul_adde(kc::<V, HALF>(k, 1), v73);
        let v75 = v50.nmul_adde(kc::<V, HALF>(k, 2), v74);
        let v76 = v75 - v63;
        let v77 = v75 + v63;
        let v78 = v39 + v77;
        let v79 = v39 - v77;
        let v80 = v38 - v76;
        let v81 = v38 + v76;
        let v82 = v59.nmul_adde(kc::<V, HALF>(k, 1), v7);
        let v83 = v59.nmul_adde(kc::<V, HALF>(k, 2), v7);
        let v84 = v53.mul_adde(kc::<V, HALF>(k, 0), v83);
        let v85 = v53.nmul_adde(kc::<V, HALF>(k, 2), v82);
        let v86 = v50.mul_adde(kc::<V, HALF>(k, 0), v85);
        let v87 = v50.nmul_adde(kc::<V, HALF>(k, 1), v84);
        let v88 = v87 - v66;
        let v89 = v87 + v66;
        let v90 = v47 + v89;
        let v91 = v47 - v89;
        let v92 = v46 - v88;
        let v93 = v46 + v88;
        let v94 = v86 - v67;
        let v95 = v86 + v67;
        let v96 = v49 - v95;
        let v97 = v49 + v95;
        let v98 = v48 + v94;
        let v99 = v48 - v94;
        [v71, v80, v98, v92, v90, v96, v78, v72, v81, v99, v93, v91, v97, v79]
    }
}

/// `N = 15`: 95 ops, 6 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_table`]).
#[inline(always)]
pub unsafe fn dft15<V: Packed, const HALF: bool>(a: [V; 15], k: *const V::Element) -> [V; 15] {
    unsafe {
        let [v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14] = a;
        let v15 = v6 + v9;
        let v16 = v6 - v9;
        let v17 = swap_re_im(v16);
        let v18 = v3 + v12;
        let v19 = v3 - v12;
        let v20 = swap_re_im(v19);
        let v21 = v11 + v14;
        let v22 = v11 - v14;
        let v23 = swap_re_im(v22);
        let v24 = v2 + v8;
        let v25 = v2 - v8;
        let v26 = swap_re_im(v25);
        let v27 = v1 + v4;
        let v28 = v1 - v4;
        let v29 = swap_re_im(v28);
        let v30 = v7 + v13;
        let v31 = v7 - v13;
        let v32 = swap_re_im(v31);
        let v33 = v10 + v30;
        let v34 = v27 + v33;
        let v35 = v30.mul_adde(kc::<V, HALF>(k, 0), v10);
        let v36 = v30.nmul_adde(kc::<V, HALF>(k, 1), v10);
        let v37 = v27.mul_adde(kc::<V, HALF>(k, 0), v36);
        let v38 = v27.nmul_adde(kc::<V, HALF>(k, 1), v35);
        let v39 = v29 * kc::<V, HALF>(k, 2);
        let v40 = v32.mul_sube(kc::<V, HALF>(k, 3), v39);
        let v41 = v29 * kc::<V, HALF>(k, 3);
        let v42 = v32.mul_adde(kc::<V, HALF>(k, 2), v41);
        let v43 = v37 - v42;
        let v44 = v37 + v42;
        let v45 = v38 - v40;
        let v46 = v38 + v40;
        let v47 = v5 + v24;
        let v48 = v21 + v47;
        let v49 = v48 + v34;
        let v50 = v48 - v34;
        let v51 = swap_re_im(v50);
        let v52 = v24.mul_adde(kc::<V, HALF>(k, 0), v5);
        let v53 = v24.nmul_adde(kc::<V, HALF>(k, 1), v5);
        let v54 = v21.mul_adde(kc::<V, HALF>(k, 0), v53);
        let v55 = v21.nmul_adde(kc::<V, HALF>(k, 1), v52);
        let v56 = v23 * kc::<V, HALF>(k, 2);
        let v57 = v26.mul_sube(kc::<V, HALF>(k, 3), v56);
        let v58 = v23 * kc::<V, HALF>(k, 3);
        let v59 = v26.mul_adde(kc::<V, HALF>(k, 2), v58);
        let v60 = v54 - v59;
        let v61 = v54 + v59;
        let v62 = v61 + v44;
        let v63 = v61 - v44;
        let v64 = swap_re_im(v63);
        let v65 = v60 + v43;
        let v66 = v60 - v43;
        let v67 = swap_re_im(v66);
        let v68 = v55 - v57;
        let v69 = v55 + v57;
        let v70 = v69 + v46;
        let v71 = v69 - v46;
        let v72 = swap_re_im(v71);
        let v73 = v68 + v45;
        let v74 = v68 - v45;
        let v75 = swap_re_im(v74);
        let v76 = v0 + v18;
        let v77 = v15 + v76;
        let v78 = v77 + v49;
        let v79 = v49.nmul_adde(kc::<V, HALF>(k, 4), v77);
        let v80 = v51.nmul_adde(kc::<V, HALF>(k, 5), v79);
        let v81 = v51.mul_adde(kc::<V, HALF>(k, 5), v79);
        let v82 = v18.mul_adde(kc::<V, HALF>(k, 0), v0);
        let v83 = v18.nmul_adde(kc::<V, HALF>(k, 1), v0);
        let v84 = v15.mul_adde(kc::<V, HALF>(k, 0), v83);
        let v85 = v15.nmul_adde(kc::<V, HALF>(k, 1), v82);
        let v86 = v17 * kc::<V, HALF>(k, 2);
        let v87 = v20.mul_adde(kc::<V, HALF>(k, 3), v86);
        let v88 = v17 * kc::<V, HALF>(k, 3);
        let v89 = v20.mul_sube(kc::<V, HALF>(k, 2), v88);
        let v90 = v84 + v89;
        let v91 = v84 - v89;
        let v92 = v91 + v62;
        let v93 = v62.nmul_adde(kc::<V, HALF>(k, 4), v91);
        let v94 = v64.nmul_adde(kc::<V, HALF>(k, 5), v93);
        let v95 = v64.mul_adde(kc::<V, HALF>(k, 5), v93);
        let v96 = v90 + v65;
        let v97 = v65.nmul_adde(kc::<V, HALF>(k, 4), v90);
        let v98 = v67.nmul_adde(kc::<V, HALF>(k, 5), v97);
        let v99 = v67.mul_adde(kc::<V, HALF>(k, 5), v97);
        let v100 = v85 + v87;
        let v101 = v85 - v87;
        let v102 = v101 + v70;
        let v103 = v70.nmul_adde(kc::<V, HALF>(k, 4), v101);
        let v104 = v72.mul_adde(kc::<V, HALF>(k, 5), v103);
        let v105 = v72.nmul_adde(kc::<V, HALF>(k, 5), v103);
        let v106 = v100 + v73;
        let v107 = v73.nmul_adde(kc::<V, HALF>(k, 4), v100);
        let v108 = v75.mul_adde(kc::<V, HALF>(k, 5), v107);
        let v109 = v75.nmul_adde(kc::<V, HALF>(k, 5), v107);
        [v78, v108, v98, v92, v104, v80, v106, v99, v94, v102, v81, v109, v96, v95, v105]
    }
}

/// `N = 16`: 106 ops, 7 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_table`]).
#[inline(always)]
pub unsafe fn dft16<V: Packed, const HALF: bool>(a: [V; 16], k: *const V::Element) -> [V; 16] {
    unsafe {
        let [v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15] = a;
        let v16 = v0 + v8;
        let v17 = v0 - v8;
        let v18 = v4 + v12;
        let v19 = v4 - v12;
        let v20 = swap_re_im(v19);
        let v21 = v20 ^ kc::<V, HALF>(k, 0);
        let v22 = v17 + v21;
        let v23 = v17 - v21;
        let v24 = v16 + v18;
        let v25 = v16 - v18;
        let v26 = v2 + v10;
        let v27 = v2 - v10;
        let v28 = v6 + v14;
        let v29 = v6 - v14;
        let v30 = swap_re_im(v29);
        let v31 = v30 ^ kc::<V, HALF>(k, 0);
        let v32 = v27 + v31;
        let v33 = v27 - v31;
        let v34 = swap_re_im(v33);
        let v35 = v34 * kc::<V, HALF>(k, 1);
        let v36 = v33.mul_sube(kc::<V, HALF>(k, 2), v35);
        let v37 = v23 - v36;
        let v38 = v23 + v36;
        let v39 = swap_re_im(v32);
        let v40 = v39 * kc::<V, HALF>(k, 1);
        let v41 = v32.mul_adde(kc::<V, HALF>(k, 2), v40);
        let v42 = v22 + v41;
        let v43 = v22 - v41;
        let v44 = v26 + v28;
        let v45 = v26 - v28;
        let v46 = swap_re_im(v45);
        let v47 = v46 ^ kc::<V, HALF>(k, 0);
        let v48 = v25 + v47;
        let v49 = v25 - v47;
        let v50 = v24 + v44;
        let v51 = v24 - v44;
        let v52 = v1 + v9;
        let v53 = v1 - v9;
        let v54 = v5 + v13;
        let v55 = v5 - v13;
        let v56 = swap_re_im(v55);
        let v57 = v56 ^ kc::<V, HALF>(k, 0);
        let v58 = v53 + v57;
        let v59 = v53 - v57;
        let v60 = swap_re_im(v59);
        let v61 = v60 * kc::<V, HALF>(k, 5);
        let v62 = v59.mul_adde(kc::<V, HALF>(k, 6), v61);
        let v63 = swap_re_im(v58);
        let v64 = v63 * kc::<V, HALF>(k, 3);
        let v65 = v58.mul_adde(kc::<V, HALF>(k, 4), v64);
        let v66 = v52 + v54;
        let v67 = v52 - v54;
        let v68 = swap_re_im(v67);
        let v69 = v68 * kc::<V, HALF>(k, 1);
        let v70 = v67.mul_adde(kc::<V, HALF>(k, 2), v69);
        let v71 = v3 + v11;
        let v72 = v3 - v11;
        let v73 = v7 + v15;
        let v74 = v7 - v15;
        let v75 = swap_re_im(v74);
        let v76 = v75 ^ kc::<V, HALF>(k, 0);
        let v77 = v72 + v76;
        let v78 = v72 - v76;
        let v79 = swap_re_im(v78);
        let v80 = v79 * kc::<V, HALF>(k, 3);
        let v81 = v78.mul_adde(kc::<V, HALF>(k, 4), v80);
        let v82 = v62 - v81;
        let v83 = v62 + v81;
        let v84 = swap_re_im(v83);
        let v85 = v84 ^ kc::<V, HALF>(k, 0);
        let v86 = v38 + v85;
        let v87 = v38 - v85;
        let v88 = v37 + v82;
        let v89 = v37 - v82;
        let v90 = swap_re_im(v77);
        let v91 = v90 * kc::<V, HALF>(k, 5);
        let v92 = v77.mul_adde(kc::<V, HALF>(k, 6), v91);
        let v93 = v65 + v92;
        let v94 = v65 - v92;
        let v95 = swap_re_im(v94);
        let v96 = v95 ^ kc::<V, HALF>(k, 0);
        let v97 = v43 + v96;
        let v98 = v43 - v96;
        let v99 = v42 + v93;
        let v100 = v42 - v93;
        let v101 = v71 + v73;
        let v102 = v71 - v73;
        let v103 = swap_re_im(v102);
        let v104 = v103 * kc::<V, HALF>(k, 1);
        let v105 = v102.mul_sube(kc::<V, HALF>(k, 2), v104);
        let v106 = v70 - v105;
        let v107 = v70 + v105;
        let v108 = swap_re_im(v107);
        let v109 = v108 ^ kc::<V, HALF>(k, 0);
        let v110 = v49 + v109;
        let v111 = v49 - v109;
        let v112 = v48 + v106;
        let v113 = v48 - v106;
        let v114 = v66 + v101;
        let v115 = v66 - v101;
        let v116 = swap_re_im(v115);
        let v117 = v116 ^ kc::<V, HALF>(k, 0);
        let v118 = v51 + v117;
        let v119 = v51 - v117;
        let v120 = v50 + v114;
        let v121 = v50 - v114;
        [v120, v99, v112, v88, v118, v97, v110, v86, v121, v100, v113, v89, v119, v98, v111, v87]
    }
}

/// `N = 17`: 176 ops, 16 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_table`]).
#[inline(always)]
pub unsafe fn dft17<V: Packed, const HALF: bool>(a: [V; 17], k: *const V::Element) -> [V; 17] {
    unsafe {
        let [v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16] = a;
        let v17 = v8 + v9;
        let v18 = v8 - v9;
        let v19 = swap_re_im(v18);
        let v20 = v7 + v10;
        let v21 = v7 - v10;
        let v22 = swap_re_im(v21);
        let v23 = v6 + v11;
        let v24 = v6 - v11;
        let v25 = swap_re_im(v24);
        let v26 = v5 + v12;
        let v27 = v5 - v12;
        let v28 = swap_re_im(v27);
        let v29 = v4 + v13;
        let v30 = v4 - v13;
        let v31 = swap_re_im(v30);
        let v32 = v3 + v14;
        let v33 = v3 - v14;
        let v34 = swap_re_im(v33);
        let v35 = v2 + v15;
        let v36 = v2 - v15;
        let v37 = swap_re_im(v36);
        let v38 = v1 + v16;
        let v39 = v1 - v16;
        let v40 = swap_re_im(v39);
        let v41 = v0 + v38;
        let v42 = v35 + v41;
        let v43 = v32 + v42;
        let v44 = v29 + v43;
        let v45 = v26 + v44;
        let v46 = v23 + v45;
        let v47 = v20 + v46;
        let v48 = v17 + v47;
        let v49 = v38.mul_adde(kc::<V, HALF>(k, 0), v0);
        let v50 = v35.mul_adde(kc::<V, HALF>(k, 1), v49);
        let v51 = v32.mul_adde(kc::<V, HALF>(k, 2), v50);
        let v52 = v29.mul_adde(kc::<V, HALF>(k, 3), v51);
        let v53 = v26.nmul_adde(kc::<V, HALF>(k, 4), v52);
        let v54 = v23.nmul_adde(kc::<V, HALF>(k, 5), v53);
        let v55 = v20.nmul_adde(kc::<V, HALF>(k, 6), v54);
        let v56 = v17.nmul_adde(kc::<V, HALF>(k, 7), v55);
        let v57 = v37 * kc::<V, HALF>(k, 8);
        let v58 = v40.mul_adde(kc::<V, HALF>(k, 9), v57);
        let v59 = v34.mul_adde(kc::<V, HALF>(k, 10), v58);
        let v60 = v31.mul_adde(kc::<V, HALF>(k, 11), v59);
        let v61 = v28.mul_adde(kc::<V, HALF>(k, 12), v60);
        let v62 = v25.mul_adde(kc::<V, HALF>(k, 13), v61);
        let v63 = v22.mul_adde(kc::<V, HALF>(k, 14), v62);
        let v64 = v19.mul_adde(kc::<V, HALF>(k, 15), v63);
        let v65 = v56 + v64;
        let v66 = v56 - v64;
        let v67 = v38.mul_adde(kc::<V, HALF>(k, 1), v0);
        let v68 = v35.mul_adde(kc::<V, HALF>(k, 3), v67);
        let v69 = v32.nmul_adde(kc::<V, HALF>(k, 5), v68);
        let v70 = v29.nmul_adde(kc::<V, HALF>(k, 7), v69);
        let v71 = v26.nmul_adde(kc::<V, HALF>(k, 6), v70);
        let v72 = v23.nmul_adde(kc::<V, HALF>(k, 4), v71);
        let v73 = v20.mul_adde(kc::<V, HALF>(k, 2), v72);
        let v74 = v17.mul_adde(kc::<V, HALF>(k, 0), v73);
        let v75 = v37 * kc::<V, HALF>(k, 11);
        let v76 = v40.mul_adde(kc::<V, HALF>(k, 8), v75);
        let v77 = v34.mul_adde(kc::<V, HALF>(k, 13), v76);
        let v78 = v31.mul_adde(kc::<V, HALF>(k, 15), v77);
        let v79 = v28.nmul_adde(kc::<V, HALF>(k, 14), v78);
        let v80 = v25.nmul_adde(kc::<V, HALF>(k, 12), v79);
        let v81 = v22.nmul_adde(kc::<V, HALF>(k, 10), v80);
        let v82 = v19.nmul_adde(kc::<V, HALF>(k, 9), v81);
        let v83 = v74 + v82;
        let v84 = v74 - v82;
        let v85 = v38.mul_adde(kc::<V, HALF>(k, 2), v0);
        let v86 = v35.nmul_adde(kc::<V, HALF>(k, 5), v85);
        let v87 = v32.nmul_adde(kc::<V, HALF>(k, 7), v86);
        let v88 = v29.nmul_adde(kc::<V, HALF>(k, 4), v87);
        let v89 = v26.mul_adde(kc::<V, HALF>(k, 1), v88);
        let v90 = v23.mul_adde(kc::<V, HALF>(k, 0), v89);
        let v91 = v20.mul_adde(kc::<V, HALF>(k, 3), v90);
        let v92 = v17.nmul_adde(kc::<V, HALF>(k, 6), v91);
        let v93 = v37 * kc::<V, HALF>(k, 13);
        let v94 = v40.mul_adde(kc::<V, HALF>(k, 10), v93);
        let v95 = v34.nmul_adde(kc::<V, HALF>(k, 15), v94);
        let v96 = v31.nmul_adde(kc::<V, HALF>(k, 12), v95);
        let v97 = v28.nmul_adde(kc::<V, HALF>(k, 8), v96);
        let v98 = v25.mul_adde(kc::<V, HALF>(k, 9), v97);
        let v99 = v22.mul_adde(kc::<V, HALF>(k, 11), v98);
        let v100 = v19.mul_adde(kc::<V, HALF>(k, 14), v99);
        let v101 = v92 + v100;
        let v102 = v92 - v100;
        let v103 = v38.mul_adde(kc::<V, HALF>(k, 3), v0);
        let v104 = v35.nmul_adde(kc::<V, HALF>(k, 7), v103);
        let v105 = v32.nmul_adde(kc::<V, HALF>(k, 4), v104);
        let v106 = v29.mul_adde(kc::<V, HALF>(k, 0), v105);
        let v107 = v26.mul_adde(kc::<V, HALF>(k, 2), v106);
        let v108 = v23.nmul_adde(kc::<V, HALF>(k, 6), v107);
        let v109 = v20.nmul_adde(kc::<V, HALF>(k, 5), v108);
        let v110 = v17.mul_adde(kc::<V, HALF>(k, 1), v109);
        let v111 = v37 * kc::<V, HALF>(k, 15);
        let v112 = v40.mul_adde(kc::<V, HALF>(k, 11), v111);
        let v113 = v34.nmul_adde(kc::<V, HALF>(k, 12), v112);
        let v114 = v31.nmul_adde(kc::<V, HALF>(k, 9), v113);
        let v115 = v28.mul_adde(kc::<V, HALF>(k, 10), v114);
        let v116 = v25.mul_adde(kc::<V, HALF>(k, 14), v115);
        let v117 = v22.nmul_adde(kc::<V, HALF>(k, 13), v116);
        let v118 = v19.nmul_adde(kc::<V, HALF>(k, 8), v117);
        let v119 = v110 + v118;
        let v120 = v110 - v118;
        let v121 = v38.nmul_adde(kc::<V, HALF>(k, 4), v0);
        let v122 = v35.nmul_adde(kc::<V, HALF>(k, 6), v121);
        let v123 = v32.mul_adde(kc::<V, HALF>(k, 1), v122);
        let v124 = v29.mul_adde(kc::<V, HALF>(k, 2), v123);
        let v125 = v26.nmul_adde(kc::<V, HALF>(k, 7), v124);
        let v126 = v23.mul_adde(kc::<V, HALF>(k, 3), v125);
        let v127 = v20.mul_adde(kc::<V, HALF>(k, 0), v126);
        let v128 = v17.nmul_adde(kc::<V, HALF>(k, 5), v127);
        let v129 = v37 * kc::<V, HALF>(k, 14);
        let v130 = v40.mul_sube(kc::<V, HALF>(k, 12), v129);
        let v131 = v34.nmul_adde(kc::<V, HALF>(k, 8), v130);
        let v132 = v31.mul_adde(kc::<V, HALF>(k, 10), v131);
        let v133 = v28.mul_adde(kc::<V, HALF>(k, 15), v132);
        let v134 = v25.nmul_adde(kc::<V, HALF>(k, 11), v133);
        let v135 = v22.mul_adde(kc::<V, HALF>(k, 9), v134);
        let v136 = v19.mul_adde(kc::<V, HALF>(k, 13), v135);
        let v137 = v128 + v136;
        let v138 = v128 - v136;
        let v139 = v38.nmul_adde(kc::<V, HALF>(k, 5), v0);
        let v140 = v35.nmul_adde(kc::<V, HALF>(k, 4), v139);
        let v141 = v32.mul_adde(kc::<V, HALF>(k, 0), v140);
        let v142 = v29.nmul_adde(kc::<V, HALF>(k, 6), v141);
        let v143 = v26.mul_adde(kc::<V, HALF>(k, 3), v142);
        let v144 = v23.mul_adde(kc::<V, HALF>(k, 1), v143);
        let v145 = v20.nmul_adde(kc::<V, HALF>(k, 7), v144);
        let v146 = v17.mul_adde(kc::<V, HALF>(k, 2), v145);
        let v147 = v37 * kc::<V, HALF>(k, 12);
        let v148 = v40.mul_sube(kc::<V, HALF>(k, 13), v147);
        let v149 = v34.mul_adde(kc::<V, HALF>(k, 9), v148);
        let v150 = v31.mul_adde(kc::<V, HALF>(k, 14), v149);
        let v151 = v28.nmul_adde(kc::<V, HALF>(k, 11), v150);
        let v152 = v25.mul_adde(kc::<V, HALF>(k, 8), v151);
        let v153 = v22.mul_adde(kc::<V, HALF>(k, 15), v152);
        let v154 = v19.nmul_adde(kc::<V, HALF>(k, 10), v153);
        let v155 = v146 + v154;
        let v156 = v146 - v154;
        let v157 = v38.nmul_adde(kc::<V, HALF>(k, 6), v0);
        let v158 = v35.mul_adde(kc::<V, HALF>(k, 2), v157);
        let v159 = v32.mul_adde(kc::<V, HALF>(k, 3), v158);
        let v160 = v29.nmul_adde(kc::<V, HALF>(k, 5), v159);
        let v161 = v26.mul_adde(kc::<V, HALF>(k, 0), v160);
        let v162 = v23.nmul_adde(kc::<V, HALF>(k, 7), v161);
        let v163 = v20.mul_adde(kc::<V, HALF>(k, 1), v162);
        let v164 = v17.nmul_adde(kc::<V, HALF>(k, 4), v163);
        let v165 = v37 * kc::<V, HALF>(k, 10);
        let v166 = v40.mul_sube(kc::<V, HALF>(k, 14), v165);
        let v167 = v34.mul_adde(kc::<V, HALF>(k, 11), v166);
        let v168 = v31.nmul_adde(kc::<V, HALF>(k, 13), v167);
        let v169 = v28.mul_adde(kc::<V, HALF>(k, 9), v168);
        let v170 = v25.mul_adde(kc::<V, HALF>(k, 15), v169);
        let v171 = v22.nmul_adde(kc::<V, HALF>(k, 8), v170);
        let v172 = v19.mul_adde(kc::<V, HALF>(k, 12), v171);
        let v173 = v164 + v172;
        let v174 = v164 - v172;
        let v175 = v38.nmul_adde(kc::<V, HALF>(k, 7), v0);
        let v176 = v35.mul_adde(kc::<V, HALF>(k, 0), v175);
        let v177 = v32.nmul_adde(kc::<V, HALF>(k, 6), v176);
        let v178 = v29.mul_adde(kc::<V, HALF>(k, 1), v177);
        let v179 = v26.nmul_adde(kc::<V, HALF>(k, 5), v178);
        let v180 = v23.mul_adde(kc::<V, HALF>(k, 2), v179);
        let v181 = v20.nmul_adde(kc::<V, HALF>(k, 4), v180);
        let v182 = v17.mul_adde(kc::<V, HALF>(k, 3), v181);
        let v183 = v37 * kc::<V, HALF>(k, 9);
        let v184 = v40.mul_sube(kc::<V, HALF>(k, 15), v183);
        let v185 = v34.mul_adde(kc::<V, HALF>(k, 14), v184);
        let v186 = v31.nmul_adde(kc::<V, HALF>(k, 8), v185);
        let v187 = v28.mul_adde(kc::<V, HALF>(k, 13), v186);
        let v188 = v25.nmul_adde(kc::<V, HALF>(k, 10), v187);
        let v189 = v22.mul_adde(kc::<V, HALF>(k, 12), v188);
        let v190 = v19.nmul_adde(kc::<V, HALF>(k, 11), v189);
        let v191 = v182 + v190;
        let v192 = v182 - v190;
        [v48, v65, v83, v101, v119, v137, v155, v173, v191, v192, v174, v156, v138, v120, v102, v84, v66]
    }
}

/// `N = 18`: 126 ops, 8 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_table`]).
#[inline(always)]
pub unsafe fn dft18<V: Packed, const HALF: bool>(a: [V; 18], k: *const V::Element) -> [V; 18] {
    unsafe {
        let [v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17] = a;
        let v18 = v6 + v12;
        let v19 = v6 - v12;
        let v20 = swap_re_im(v19);
        let v21 = v0 + v18;
        let v22 = v18.nmul_adde(kc::<V, HALF>(k, 0), v0);
        let v23 = v20.mul_adde(kc::<V, HALF>(k, 1), v22);
        let v24 = v20.nmul_adde(kc::<V, HALF>(k, 1), v22);
        let v25 = v8 + v14;
        let v26 = v8 - v14;
        let v27 = swap_re_im(v26);
        let v28 = v2 + v25;
        let v29 = v25.nmul_adde(kc::<V, HALF>(k, 0), v2);
        let v30 = v27.mul_adde(kc::<V, HALF>(k, 1), v29);
        let v31 = v27.nmul_adde(kc::<V, HALF>(k, 1), v29);
        let v32 = swap_re_im(v31);
        let v33 = v32 * kc::<V, HALF>(k, 4);
        let v34 = v31.mul_adde(kc::<V, HALF>(k, 5), v33);
        let v35 = swap_re_im(v30);
        let v36 = v35 * kc::<V, HALF>(k, 2);
        let v37 = v30.mul_adde(kc::<V, HALF>(k, 3), v36);
        let v38 = v10 + v16;
        let v39 = v10 - v16;
        let v40 = swap_re_im(v39);
        let v41 = v4 + v38;
        let v42 = v38.nmul_adde(kc::<V, HALF>(k, 0), v4);
        let v43 = v40.mul_adde(kc::<V, HALF>(k, 1), v42);
        let v44 = v40.nmul_adde(kc::<V, HALF>(k, 1), v42);
        let v45 = swap_re_im(v44);
        let v46 = v45 * kc::<V, HALF>(k, 6);
        let v47 = v44.mul_sube(kc::<V, HALF>(k, 7), v46);
        let v48 = v34 - v47;
        let v49 = v34 + v47;
        let v50 = swap_re_im(v49);
        let v51 = v24 + v48;
        let v52 = v48.nmul_adde(kc::<V, HALF>(k, 0), v24);
        let v53 = v50.mul_adde(kc::<V, HALF>(k, 1), v52);
        let v54 = v50.nmul_adde(kc::<V, HALF>(k, 1), v52);
        let v55 = swap_re_im(v43);
        let v56 = v55 * kc::<V, HALF>(k, 4);
        let v57 = v43.mul_adde(kc::<V, HALF>(k, 5), v56);
        let v58 = v37 + v57;
        let v59 = v37 - v57;
        let v60 = swap_re_im(v59);
        let v61 = v23 + v58;
        let v62 = v58.nmul_adde(kc::<V, HALF>(k, 0), v23);
        let v63 = v60.mul_adde(kc::<V, HALF>(k, 1), v62);
        let v64 = v60.nmul_adde(kc::<V, HALF>(k, 1), v62);
        let v65 = v28 + v41;
        let v66 = v28 - v41;
        let v67 = swap_re_im(v66);
        let v68 = v21 + v65;
        let v69 = v65.nmul_adde(kc::<V, HALF>(k, 0), v21);
        let v70 = v67.mul_adde(kc::<V, HALF>(k, 1), v69);
        let v71 = v67.nmul_adde(kc::<V, HALF>(k, 1), v69);
        let v72 = v3 + v15;
        let v73 = v3 - v15;
        let v74 = swap_re_im(v73);
        let v75 = v9 + v72;
        let v76 = v72.nmul_adde(kc::<V, HALF>(k, 0), v9);
        let v77 = v74.nmul_adde(kc::<V, HALF>(k, 1), v76);
        let v78 = v74.mul_adde(kc::<V, HALF>(k, 1), v76);
        let v79 = v5 + v17;
        let v80 = v5 - v17;
        let v81 = swap_re_im(v80);
        let v82 = v11 + v79;
        let v83 = v79.nmul_adde(kc::<V, HALF>(k, 0), v11);
        let v84 = v81.nmul_adde(kc::<V, HALF>(k, 1), v83);
        let v85 = v81.mul_adde(kc::<V, HALF>(k, 1), v83);
        let v86 = swap_re_im(v85);
        let v87 = v86 * kc::<V, HALF>(k, 4);
        let v88 = v85.mul_adde(kc::<V, HALF>(k, 5), v87);
        let v89 = swap_re_im(v84);
        let v90 = v89 * kc::<V, HALF>(k, 2);
        let v91 = v84.mul_adde(kc::<V, HALF>(k, 3), v90);
        let v92 = v1 + v7;
        let v93 = v1 - v7;
        let v94 = swap_re_im(v93);
        let v95 = v13 + v92;
        let v96 = v92.nmul_adde(kc::<V, HALF>(k, 0), v13);
        let v97 = v94.mul_adde(kc::<V, HALF>(k, 1), v96);
        let v98 = v94.nmul_adde(kc::<V, HALF>(k, 1), v96);
        let v99 = swap_re_im(v98);
        let v100 = v99 * kc::<V, HALF>(k, 6);
        let v101 = v98.mul_sube(kc::<V, HALF>(k, 7), v100);
        let v102 = v88 - v101;
        let v103 = v88 + v101;
        let v104 = swap_re_im(v103);
        let v105 = v78 + v102;
        let v106 = v102.nmul_adde(kc::<V, HALF>(k, 0), v78);
        let v107 = v51 + v105;
        let v108 = v51 - v105;
        let v109 = v104.mul_adde(kc::<V, HALF>(k, 1), v106);
        let v110 = v104.nmul_adde(kc::<V, HALF>(k, 1), v106);
        let v111 = v54 + v110;
        let v112 = v54 - v110;
        let v113 = v53 - v109;
        let v114 = v53 + v109;
        let v115 = swap_re_im(v97);
        let v116 = v115 * kc::<V, HALF>(k, 4);
        let v117 = v97.mul_adde(kc::<V, HALF>(k, 5), v116);
        let v118 = v91 + v117;
        let v119 = v91 - v117;
        let v120 = swap_re_im(v119);
        let v121 = v77 + v118;
        let v122 = v118.nmul_adde(kc::<V, HALF>(k, 0), v77);
        let v123 = v61 - v121;
        let v124 = v61 + v121;
        let v125 = v120.mul_adde(kc::<V, HALF>(k, 1), v122);
        let v126 = v120.nmul_adde(kc::<V, HALF>(k, 1), v122);
        let v127 = v64 - v126;
        let v128 = v64 + v126;
        let v129 = v63 + v125;
        let v130 = v63 - v125;
        let v131 = v82 + v95;
        let v132 = v82 - v95;
        let v133 = swap_re_im(v132);
        let v134 = v75 + v131;
        let v135 = v131.nmul_adde(kc::<V, HALF>(k, 0), v75);
        let v136 = v68 + v134;
        let v137 = v68 - v134;
        let v138 = v133.mul_adde(kc::<V, HALF>(k, 1), v135);
        let v139 = v133.nmul_adde(kc::<V, HALF>(k, 1), v135);
        let v140 = v71 + v139;
        let v141 = v71 - v139;
        let v142 = v70 - v138;
        let v143 = v70 + v138;
        [v136, v123, v107, v142, v129, v113, v140, v127, v111, v137, v124, v108, v143, v130, v114, v141, v128, v112]
    }
}

/// `N = 19`: 216 ops, 18 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_table`]).
#[inline(always)]
pub unsafe fn dft19<V: Packed, const HALF: bool>(a: [V; 19], k: *const V::Element) -> [V; 19] {
    unsafe {
        let [v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18] = a;
        let v19 = v9 + v10;
        let v20 = v9 - v10;
        let v21 = swap_re_im(v20);
        let v22 = v8 + v11;
        let v23 = v8 - v11;
        let v24 = swap_re_im(v23);
        let v25 = v7 + v12;
        let v26 = v7 - v12;
        let v27 = swap_re_im(v26);
        let v28 = v6 + v13;
        let v29 = v6 - v13;
        let v30 = swap_re_im(v29);
        let v31 = v5 + v14;
        let v32 = v5 - v14;
        let v33 = swap_re_im(v32);
        let v34 = v4 + v15;
        let v35 = v4 - v15;
        let v36 = swap_re_im(v35);
        let v37 = v3 + v16;
        let v38 = v3 - v16;
        let v39 = swap_re_im(v38);
        let v40 = v2 + v17;
        let v41 = v2 - v17;
        let v42 = swap_re_im(v41);
        let v43 = v1 + v18;
        let v44 = v1 - v18;
        let v45 = swap_re_im(v44);
        let v46 = v0 + v43;
        let v47 = v40 + v46;
        let v48 = v37 + v47;
        let v49 = v34 + v48;
        let v50 = v31 + v49;
        let v51 = v28 + v50;
        let v52 = v25 + v51;
        let v53 = v22 + v52;
        let v54 = v19 + v53;
        let v55 = v43.mul_adde(kc::<V, HALF>(k, 0), v0);
        let v56 = v40.mul_adde(kc::<V, HALF>(k, 1), v55);
        let v57 = v37.mul_adde(kc::<V, HALF>(k, 2), v56);
        let v58 = v34.mul_adde(kc::<V, HALF>(k, 3), v57);
        let v59 = v31.nmul_adde(kc::<V, HALF>(k, 4), v58);
        let v60 = v28.nmul_adde(kc::<V, HALF>(k, 5), v59);
        let v61 = v25.nmul_adde(kc::<V, HALF>(k, 6), v60);
        let v62 = v22.nmul_adde(kc::<V, HALF>(k, 7), v61);
        let v63 = v19.nmul_adde(kc::<V, HALF>(k, 8), v62);
        let v64 = v42 * kc::<V, HALF>(k, 9);
        let v65 = v45.mul_adde(kc::<V, HALF>(k, 10), v64);
        let v66 = v39.mul_adde(kc::<V, HALF>(k, 11), v65);
        let v67 = v36.mul_adde(kc::<V, HALF>(k, 12), v66);
        let v68 = v33.mul_adde(kc::<V, HALF>(k, 13), v67);
        let v69 = v30.mul_adde(kc::<V, HALF>(k, 14), v68);
        let v70 = v27.mul_adde(kc::<V, HALF>(k, 15), v69);
        let v71 = v24.mul_adde(kc::<V, HALF>(k, 16), v70);
        let v72 = v21.mul_adde(kc::<V, HALF>(k, 17), v71);
        let v73 = v63 + v72;
        let v74 = v63 - v72;
        let v75 = v43.mul_adde(kc::<V, HALF>(k, 1), v0);
        let v76 = v40.mul_adde(kc::<V, HALF>(k, 3), v75);
        let v77 = v37.nmul_adde(kc::<V, HALF>(k, 5), v76);
        let v78 = v34.nmul_adde(kc::<V, HALF>(k, 7), v77);
        let v79 = v31.nmul_adde(kc::<V, HALF>(k, 8), v78);
        let v80 = v28.nmul_adde(kc::<V, HALF>(k, 6), v79);
        let v81 = v25.nmul_adde(kc::<V, HALF>(k, 4), v80);
        let v82 = v22.mul_adde(kc::<V, HALF>(k, 2), v81);
        let v83 = v19.mul_adde(kc::<V, HALF>(k, 0), v82);
        let v84 = v42 * kc::<V, HALF>(k, 12);
        let v85 = v45.mul_adde(kc::<V, HALF>(k, 9), v84);
        let v86 = v39.mul_adde(kc::<V, HALF>(k, 14), v85);
        let v87 = v36.mul_adde(kc::<V, HALF>(k, 16), v86);
        let v88 = v33.nmul_adde(kc::<V, HALF>(k, 17), v87);
        let v89 = v30.nmul_adde(kc::<V, HALF>(k, 15), v88);
        let v90 = v27.nmul_adde(kc::<V, HALF>(k, 13), v89);
        let v91 = v24.nmul_adde(kc::<V, HALF>(k, 11), v90);
        let v92 = v21.nmul_adde(kc::<V, HALF>(k, 10), v91);
        let v93 = v83 + v92;
        let v94 = v83 - v92;
        let v95 = v43.mul_adde(kc::<V, HALF>(k, 2), v0);
        let v96 = v40.nmul_adde(kc::<V, HALF>(k, 5), v95);
        let v97 = v37.nmul_adde(kc::<V, HALF>(k, 8), v96);
        let v98 = v34.nmul_adde(kc::<V, HALF>(k, 6), v97);
        let v99 = v31.mul_adde(kc::<V, HALF>(k, 3), v98);
        let v100 = v28.mul_adde(kc::<V, HALF>(k, 0), v99);
        let v101 = v25.mul_adde(kc::<V, HALF>(k, 1), v100);
        let v102 = v22.nmul_adde(kc::<V, HALF>(k, 4), v101);
        let v103 = v19.nmul_adde(kc::<V, HALF>(k, 7), v102);
        let v104 = v42 * kc::<V, HALF>(k, 14);
        let v105 = v45.mul_adde(kc::<V, HALF>(k, 11), v104);
        let v106 = v39.mul_adde(kc::<V, HALF>(k, 17), v105);
        let v107 = v36.nmul_adde(kc::<V, HALF>(k, 15), v106);
        let v108 = v33.nmul_adde(kc::<V, HALF>(k, 12), v107);
        let v109 = v30.nmul_adde(kc::<V, HALF>(k, 10), v108);
        let v110 = v27.mul_adde(kc::<V, HALF>(k, 9), v109);
        let v111 = v24.mul_adde(kc::<V, HALF>(k, 13), v110);
        let v112 = v21.mul_adde(kc::<V, HALF>(k, 16), v111);
        let v113 = v103 + v112;
        let v114 = v103 - v112;
        let v115 = v43.mul_adde(kc::<V, HALF>(k, 3), v0);
        let v116 = v40.nmul_adde(kc::<V, HALF>(k, 7), v115);
        let v117 = v37.nmul_adde(kc::<V, HALF>(k, 6), v116);
        let v118 = v34.mul_adde(kc::<V, HALF>(k, 2), v117);
        let v119 = v31.mul_adde(kc::<V, HALF>(k, 0), v118);
        let v120 = v28.nmul_adde(kc::<V, HALF>(k, 4), v119);
        let v121 = v25.nmul_adde(kc::<V, HALF>(k, 8), v120);
        let v122 = v22.nmul_adde(kc::<V, HALF>(k, 5), v121);
        let v123 = v19.mul_adde(kc::<V, HALF>(k, 1), v122);
        let v124 = v42 * kc::<V, HALF>(k, 16);
        let v125 = v45.mul_adde(kc::<V, HALF>(k, 12), v124);
        let v126 = v39.nmul_adde(kc::<V, HALF>(k, 15), v125);
        let v127 = v36.nmul_adde(kc::<V, HALF>(k, 11), v126);
        let v128 = v33.mul_adde(kc::<V, HALF>(k, 10), v127);
        let v129 = v30.mul_adde(kc::<V, HALF>(k, 13), v128);
        let v130 = v27.mul_adde(kc::<V, HALF>(k, 17), v129);
        let v131 = v24.nmul_adde(kc::<V, HALF>(k, 14), v130);
        let v132 = v21.nmul_adde(kc::<V, HALF>(k, 9), v131);
        let v133 = v123 + v132;
        let v134 = v123 - v132;
        let v135 = v43.nmul_adde(kc::<V, HALF>(k, 4), v0);
        let v136 = v40.nmul_adde(kc::<V, HALF>(k, 8), v135);
        let v137 = v37.mul_adde(kc::<V, HALF>(k, 3), v136);
        let v138 = v34.mul_adde(kc::<V, HALF>(k, 0), v137);
        let v139 = v31.nmul_adde(kc::<V, HALF>(k, 5), v138);
        let v140 = v28.nmul_adde(kc::<V, HALF>(k, 7), v139);
        let v141 = v25.mul_adde(kc::<V, HALF>(k, 2), v140);
        let v142 = v22.mul_adde(kc::<V, HALF>(k, 1), v141);
        let v143 = v19.nmul_adde(kc::<V, HALF>(k, 6), v142);
        let v144 = v42 * kc::<V, HALF>(k, 17);
        let v145 = v45.mul_sube(kc::<V, HALF>(k, 13), v144);
        let v146 = v39.nmul_adde(kc::<V, HALF>(k, 12), v145);
        let v147 = v36.mul_adde(kc::<V, HALF>(k, 10), v146);
        let v148 = v33.mul_adde(kc::<V, HALF>(k, 14), v147);
        let v149 = v30.nmul_adde(kc::<V, HALF>(k, 16), v148);
        let v150 = v27.nmul_adde(kc::<V, HALF>(k, 11), v149);
        let v151 = v24.mul_adde(kc::<V, HALF>(k, 9), v150);
        let v152 = v21.mul_adde(kc::<V, HALF>(k, 15), v151);
        let v153 = v143 + v152;
        let v154 = v143 - v152;
        let v155 = v43.nmul_adde(kc::<V, HALF>(k, 5), v0);
        let v156 = v40.nmul_adde(kc::<V, HALF>(k, 6), v155);
        let v157 = v37.mul_adde(kc::<V, HALF>(k, 0), v156);
        let v158 = v34.nmul_adde(kc::<V, HALF>(k, 4), v157);
        let v159 = v31.nmul_adde(kc::<V, HALF>(k, 7), v158);
        let v160 = v28.mul_adde(kc::<V, HALF>(k, 1), v159);
        let v161 = v25.mul_adde(kc::<V, HALF>(k, 3), v160);
        let v162 = v22.nmul_adde(kc::<V, HALF>(k, 8), v161);
        let v163 = v19.mul_adde(kc::<V, HALF>(k, 2), v162);
        let v164 = v42 * kc::<V, HALF>(k, 15);
        let v165 = v45.mul_sube(kc::<V, HALF>(k, 14), v164);
        let v166 = v39.nmul_adde(kc::<V, HALF>(k, 10), v165);
        let v167 = v36.mul_adde(kc::<V, HALF>(k, 13), v166);
        let v168 = v33.nmul_adde(kc::<V, HALF>(k, 16), v167);
        let v169 = v30.nmul_adde(kc::<V, HALF>(k, 9), v168);
        let v170 = v27.mul_adde(kc::<V, HALF>(k, 12), v169);
        let v171 = v24.nmul_adde(kc::<V, HALF>(k, 17), v170);
        let v172 = v21.nmul_adde(kc::<V, HALF>(k, 11), v171);
        let v173 = v163 + v172;
        let v174 = v163 - v172;
        let v175 = v43.nmul_adde(kc::<V, HALF>(k, 6), v0);
        let v176 = v40.nmul_adde(kc::<V, HALF>(k, 4), v175);
        let v177 = v37.mul_adde(kc::<V, HALF>(k, 1), v176);
        let v178 = v34.nmul_adde(kc::<V, HALF>(k, 8), v177);
        let v179 = v31.mul_adde(kc::<V, HALF>(k, 2), v178);
        let v180 = v28.mul_adde(kc::<V, HALF>(k, 3), v179);
        let v181 = v25.nmul_adde(kc::<V, HALF>(k, 7), v180);
        let v182 = v22.mul_adde(kc::<V, HALF>(k, 0), v181);
        let v183 = v19.nmul_adde(kc::<V, HALF>(k, 5), v182);
        let v184 = v42 * kc::<V, HALF>(k, 13);
        let v185 = v45.mul_sube(kc::<V, HALF>(k, 15), v184);
        let v186 = v39.mul_adde(kc::<V, HALF>(k, 9), v185);
        let v187 = v36.mul_adde(kc::<V, HALF>(k, 17), v186);
        let v188 = v33.nmul_adde(kc::<V, HALF>(k, 11), v187);
        let v189 = v30.mul_adde(kc::<V, HALF>(k, 12), v188);
        let v190 = v27.nmul_adde(kc::<V, HALF>(k, 16), v189);
        let v191 = v24.nmul_adde(kc::<V, HALF>(k, 10), v190);
        let v192 = v21.mul_adde(kc::<V, HALF>(k, 14), v191);
        let v193 = v183 + v192;
        let v194 = v183 - v192;
        let v195 = v43.nmul_adde(kc::<V, HALF>(k, 7), v0);
        let v196 = v40.mul_adde(kc::<V, HALF>(k, 2), v195);
        let v197 = v37.nmul_adde(kc::<V, HALF>(k, 4), v196);
        let v198 = v34.nmul_adde(kc::<V, HALF>(k, 5), v197);
        let v199 = v31.mul_adde(kc::<V, HALF>(k, 1), v198);
        let v200 = v28.nmul_adde(kc::<V, HALF>(k, 8), v199);
        let v201 = v25.mul_adde(kc::<V, HALF>(k, 0), v200);
        let v202 = v22.nmul_adde(kc::<V, HALF>(k, 6), v201);
        let v203 = v19.mul_adde(kc::<V, HALF>(k, 3), v202);
        let v204 = v42 * kc::<V, HALF>(k, 11);
        let v205 = v45.mul_sube(kc::<V, HALF>(k, 16), v204);
        let v206 = v39.mul_adde(kc::<V, HALF>(k, 13), v205);
        let v207 = v36.nmul_adde(kc::<V, HALF>(k, 14), v206);
        let v208 = v33.mul_adde(kc::<V, HALF>(k, 9), v207);
        let v209 = v30.nmul_adde(kc::<V, HALF>(k, 17), v208);
        let v210 = v27.nmul_adde(kc::<V, HALF>(k, 10), v209);
        let v211 = v24.mul_adde(kc::<V, HALF>(k, 15), v210);
        let v212 = v21.nmul_adde(kc::<V, HALF>(k, 12), v211);
        let v213 = v203 + v212;
        let v214 = v203 - v212;
        let v215 = v43.nmul_adde(kc::<V, HALF>(k, 8), v0);
        let v216 = v40.mul_adde(kc::<V, HALF>(k, 0), v215);
        let v217 = v37.nmul_adde(kc::<V, HALF>(k, 7), v216);
        let v218 = v34.mul_adde(kc::<V, HALF>(k, 1), v217);
        let v219 = v31.nmul_adde(kc::<V, HALF>(k, 6), v218);
        let v220 = v28.mul_adde(kc::<V, HALF>(k, 2), v219);
        let v221 = v25.nmul_adde(kc::<V, HALF>(k, 5), v220);
        let v222 = v22.mul_adde(kc::<V, HALF>(k, 3), v221);
        let v223 = v19.nmul_adde(kc::<V, HALF>(k, 4), v222);
        let v224 = v42 * kc::<V, HALF>(k, 10);
        let v225 = v45.mul_sube(kc::<V, HALF>(k, 17), v224);
        let v226 = v39.mul_adde(kc::<V, HALF>(k, 16), v225);
        let v227 = v36.nmul_adde(kc::<V, HALF>(k, 9), v226);
        let v228 = v33.mul_adde(kc::<V, HALF>(k, 15), v227);
        let v229 = v30.nmul_adde(kc::<V, HALF>(k, 11), v228);
        let v230 = v27.mul_adde(kc::<V, HALF>(k, 14), v229);
        let v231 = v24.nmul_adde(kc::<V, HALF>(k, 12), v230);
        let v232 = v21.mul_adde(kc::<V, HALF>(k, 13), v231);
        let v233 = v223 + v232;
        let v234 = v223 - v232;
        [v54, v73, v93, v113, v133, v153, v173, v193, v213, v233, v234, v214, v194, v174, v154, v134, v114, v94, v74]
    }
}

/// `N = 20`: 130 ops, 5 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_table`]).
#[inline(always)]
pub unsafe fn dft20<V: Packed, const HALF: bool>(a: [V; 20], k: *const V::Element) -> [V; 20] {
    unsafe {
        let [v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19] = a;
        let v20 = v8 + v12;
        let v21 = v8 - v12;
        let v22 = swap_re_im(v21);
        let v23 = v22 * kc::<V, HALF>(k, 2);
        let v24 = v22 * kc::<V, HALF>(k, 3);
        let v25 = v4 + v16;
        let v26 = v4 - v16;
        let v27 = swap_re_im(v26);
        let v28 = v27.mul_adde(kc::<V, HALF>(k, 3), v23);
        let v29 = v27.mul_sube(kc::<V, HALF>(k, 2), v24);
        let v30 = v0 + v25;
        let v31 = v20 + v30;
        let v32 = v25.mul_adde(kc::<V, HALF>(k, 0), v0);
        let v33 = v25.nmul_adde(kc::<V, HALF>(k, 1), v0);
        let v34 = v20.mul_adde(kc::<V, HALF>(k, 0), v33);
        let v35 = v20.nmul_adde(kc::<V, HALF>(k, 1), v32);
        let v36 = v35 + v28;
        let v37 = v35 - v28;
        let v38 = v34 + v29;
        let v39 = v34 - v29;
        let v40 = v2 + v18;
        let v41 = v2 - v18;
        let v42 = swap_re_im(v41);
        let v43 = v42 * kc::<V, HALF>(k, 2);
        let v44 = v42 * kc::<V, HALF>(k, 3);
        let v45 = v6 + v14;
        let v46 = v6 - v14;
        let v47 = swap_re_im(v46);
        let v48 = v47.mul_adde(kc::<V, HALF>(k, 3), v43);
        let v49 = v47.mul_sube(kc::<V, HALF>(k, 2), v44);
        let v50 = v10 + v45;
        let v51 = v40 + v50;
        let v52 = v31 + v51;
        let v53 = v31 - v51;
        let v54 = v45.mul_adde(kc::<V, HALF>(k, 0), v10);
        let v55 = v45.nmul_adde(kc::<V, HALF>(k, 1), v10);
        let v56 = v40.mul_adde(kc::<V, HALF>(k, 0), v55);
        let v57 = v40.nmul_adde(kc::<V, HALF>(k, 1), v54);
        let v58 = v57 - v48;
        let v59 = v57 + v48;
        let v60 = v37 + v59;
        let v61 = v37 - v59;
        let v62 = v36 - v58;
        let v63 = v36 + v58;
        let v64 = v56 - v49;
        let v65 = v56 + v49;
        let v66 = v39 - v65;
        let v67 = v39 + v65;
        let v68 = v38 + v64;
        let v69 = v38 - v64;
        let v70 = v13 + v17;
        let v71 = v13 - v17;
        let v72 = swap_re_im(v71);
        let v73 = v72 * kc::<V, HALF>(k, 2);
        let v74 = v72 * kc::<V, HALF>(k, 3);
        let v75 = v1 + v9;
        let v76 = v1 - v9;
        let v77 = swap_re_im(v76);
        let v78 = v77.mul_sube(kc::<V, HALF>(k, 3), v73);
        let v79 = v77.mul_adde(kc::<V, HALF>(k, 2), v74);
        let v80 = v5 + v75;
        let v81 = v70 + v80;
        let v82 = v75.mul_adde(kc::<V, HALF>(k, 0), v5);
        let v83 = v75.nmul_adde(kc::<V, HALF>(k, 1), v5);
        let v84 = v70.mul_adde(kc::<V, HALF>(k, 0), v83);
        let v85 = v70.nmul_adde(kc::<V, HALF>(k, 1), v82);
        let v86 = v85 - v78;
        let v87 = v85 + v78;
        let v88 = v84 - v79;
        let v89 = v84 + v79;
        let v90 = v3 + v7;
        let v91 = v3 - v7;
        let v92 = swap_re_im(v91);
        let v93 = v92 * kc::<V, HALF>(k, 2);
        let v94 = v92 * kc::<V, HALF>(k, 3);
        let v95 = v11 + v19;
        let v96 = v11 - v19;
        let v97 = swap_re_im(v96);
        let v98 = v97.mul_sube(kc::<V, HALF>(k, 3), v93);
        let v99 = v97.mul_adde(kc::<V, HALF>(k, 2), v94);
        let v100 = v15 + v95;
        let v101 = v90 + v100;
        let v102 = v81 + v101;
        let v103 = v81 - v101;
        let v104 = swap_re_im(v103);
        let v105 = v104 ^ kc::<V, HALF>(k, 4);
        let v106 = v53 + v105;
        let v107 = v53 - v105;
        let v108 = v52 + v102;
        let v109 = v52 - v102;
        let v110 = v95.mul_adde(kc::<V, HALF>(k, 0), v15);
        let v111 = v95.nmul_adde(kc::<V, HALF>(k, 1), v15);
        let v112 = v90.mul_adde(kc::<V, HALF>(k, 0), v111);
        let v113 = v90.nmul_adde(kc::<V, HALF>(k, 1), v110);
        let v114 = v113 - v98;
        let v115 = v113 + v98;
        let v116 = v87 + v115;
        let v117 = v87 - v115;
        let v118 = swap_re_im(v117);
        let v119 = v118 ^ kc::<V, HALF>(k, 4);
        let v120 = v61 + v119;
        let v121 = v61 - v119;
        let v122 = v60 + v116;
        let v123 = v60 - v116;
        let v124 = v86 - v114;
        let v125 = v86 + v114;
        let v126 = v63 - v125;
        let v127 = v63 + v125;
        let v128 = swap_re_im(v124);
        let v129 = v128 ^ kc::<V, HALF>(k, 4);
        let v130 = v62 + v129;
        let v131 = v62 - v129;
        let v132 = v112 - v99;
        let v133 = v112 + v99;
        let v134 = v89 - v133;
        let v135 = v89 + v133;
        let v136 = v67 + v135;
        let v137 = v67 - v135;
        let v138 = swap_re_im(v134);
        let v139 = v138 ^ kc::<V, HALF>(k, 4);
        let v140 = v66 - v139;
        let v141 = v66 + v139;
        let v142 = v88 + v132;
        let v143 = v88 - v132;
        let v144 = swap_re_im(v143);
        let v145 = v144 ^ kc::<V, HALF>(k, 4);
        let v146 = v69 - v145;
        let v147 = v69 + v145;
        let v148 = v68 - v142;
        let v149 = v68 + v142;
        [v108, v130, v148, v140, v122, v106, v126, v146, v136, v120, v109, v131, v149, v141, v123, v107, v127, v147, v137, v121]
    }
}

/// `N = 21`: 157 ops, 8 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_table`]).
#[inline(always)]
pub unsafe fn dft21<V: Packed, const HALF: bool>(a: [V; 21], k: *const V::Element) -> [V; 21] {
    unsafe {
        let [v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20] = a;
        let v21 = v9 + v12;
        let v22 = v9 - v12;
        let v23 = swap_re_im(v22);
        let v24 = v6 + v15;
        let v25 = v6 - v15;
        let v26 = swap_re_im(v25);
        let v27 = v26 * kc::<V, HALF>(k, 3);
        let v28 = v26 * kc::<V, HALF>(k, 5);
        let v29 = v26 * kc::<V, HALF>(k, 4);
        let v30 = v3 + v18;
        let v31 = v3 - v18;
        let v32 = swap_re_im(v31);
        let v33 = v32.mul_adde(kc::<V, HALF>(k, 4), v27);
        let v34 = v23.mul_adde(kc::<V, HALF>(k, 5), v33);
        let v35 = v32.mul_sube(kc::<V, HALF>(k, 3), v28);
        let v36 = v32.mul_sube(kc::<V, HALF>(k, 5), v29);
        let v37 = v23.mul_adde(kc::<V, HALF>(k, 3), v36);
        let v38 = v23.nmul_adde(kc::<V, HALF>(k, 4), v35);
        let v39 = v0 + v30;
        let v40 = v24 + v39;
        let v41 = v21 + v40;
        let v42 = v30.mul_adde(kc::<V, HALF>(k, 0), v0);
        let v43 = v24.nmul_adde(kc::<V, HALF>(k, 1), v42);
        let v44 = v21.nmul_adde(kc::<V, HALF>(k, 2), v43);
        let v45 = v44 + v34;
        let v46 = v44 - v34;
        let v47 = v30.nmul_adde(kc::<V, HALF>(k, 1), v0);
        let v48 = v30.nmul_adde(kc::<V, HALF>(k, 2), v0);
        let v49 = v24.mul_adde(kc::<V, HALF>(k, 0), v48);
        let v50 = v24.nmul_adde(kc::<V, HALF>(k, 2), v47);
        let v51 = v21.mul_adde(kc::<V, HALF>(k, 0), v50);
        let v52 = v21.nmul_adde(kc::<V, HALF>(k, 1), v49);
        let v53 = v52 + v37;
        let v54 = v52 - v37;
        let v55 = v51 + v38;
        let v56 = v51 - v38;
        let v57 = v16 + v19;
        let v58 = v16 - v19;
        let v59 = swap_re_im(v58);
        let v60 = v1 + v13;
        let v61 = v1 - v13;
        let v62 = swap_re_im(v61);
        let v63 = v62 * kc::<V, HALF>(k, 3);
        let v64 = v62 * kc::<V, HALF>(k, 5);
        let v65 = v62 * kc::<V, HALF>(k, 4);
        let v66 = v4 + v10;
        let v67 = v4 - v10;
        let v68 = swap_re_im(v67);
        let v69 = v68.mul_adde(kc::<V, HALF>(k, 4), v63);
        let v70 = v59.nmul_adde(kc::<V, HALF>(k, 5), v69);
        let v71 = v68.mul_sube(kc::<V, HALF>(k, 3), v64);
        let v72 = v68.mul_sube(kc::<V, HALF>(k, 5), v65);
        let v73 = v59.nmul_adde(kc::<V, HALF>(k, 3), v72);
        let v74 = v59.mul_adde(kc::<V, HALF>(k, 4), v71);
        let v75 = v7 + v66;
        let v76 = v60 + v75;
        let v77 = v57 + v76;
        let v78 = v66.mul_adde(kc::<V, HALF>(k, 0), v7);
        let v79 = v60.nmul_adde(kc::<V, HALF>(k, 1), v78);
        let v80 = v57.nmul_adde(kc::<V, HALF>(k, 2), v79);
        let v81 = v80 - v70;
        let v82 = v80 + v70;
        let v83 = v66.nmul_adde(kc::<V, HALF>(k, 1), v7);
        let v84 = v66.nmul_adde(kc::<V, HALF>(k, 2), v7);
        let v85 = v60.mul_adde(kc::<V, HALF>(k, 0), v84);
        let v86 = v60.nmul_adde(kc::<V, HALF>(k, 2), v83);
        let v87 = v57.mul_adde(kc::<V, HALF>(k, 0), v86);
        let v88 = v57.nmul_adde(kc::<V, HALF>(k, 1), v85);
        let v89 = v88 - v73;
        let v90 = v88 + v73;
        let v91 = v87 - v74;
        let v92 = v87 + v74;
        let v93 = v2 + v5;
        let v94 = v2 - v5;
        let v95 = swap_re_im(v94);
        let v96 = v8 + v20;
        let v97 = v8 - v20;
        let v98 = swap_re_im(v97);
        let v99 = v98 * kc::<V, HALF>(k, 3);
        let v100 = v98 * kc::<V, HALF>(k, 5);
        let v101 = v98 * kc::<V, HALF>(k, 4);
        let v102 = v11 + v17;
        let v103 = v11 - v17;
        let v104 = swap_re_im(v103);
        let v105 = v104.mul_adde(kc::<V, HALF>(k, 4), v99);
        let v106 = v95.nmul_adde(kc::<V, HALF>(k, 5), v105);
        let v107 = v104.mul_sube(kc::<V, HALF>(k, 3), v100);
        let v108 = v104.mul_sube(kc::<V, HALF>(k, 5), v101);
        let v109 = v95.nmul_adde(kc::<V, HALF>(k, 3), v108);
        let v110 = v95.mul_adde(kc::<V, HALF>(k, 4), v107);
        let v111 = v14 + v102;
        let v112 = v96 + v111;
        let v113 = v93 + v112;
        let v114 = v77 + v113;
        let v115 = v77 - v113;
        let v116 = swap_re_im(v115);
        let v117 = v41 + v114;
        let v118 = v114.nmul_adde(kc::<V, HALF>(k, 6), v41);
        let v119 = v116.mul_adde(kc::<V, HALF>(k, 7), v118);
        let v120 = v116.nmul_adde(kc::<V, HALF>(k, 7), v118);
        let v121 = v102.mul_adde(kc::<V, HALF>(k, 0), v14);
        let v122 = v96.nmul_adde(kc::<V, HALF>(k, 1), v121);
        let v123 = v93.nmul_adde(kc::<V, HALF>(k, 2), v122);
        let v124 = v123 - v106;
        let v125 = v123 + v106;
        let v126 = v82 + v125;
        let v127 = v82 - v125;
        let v128 = swap_re_im(v127);
        let v129 = v46 + v126;
        let v130 = v126.nmul_adde(kc::<V, HALF>(k, 6), v46);
        let v131 = v128.mul_adde(kc::<V, HALF>(k, 7), v130);
        let v132 = v128.nmul_adde(kc::<V, HALF>(k, 7), v130);
        let v133 = v81 + v124;
        let v134 = v81 - v124;
        let v135 = swap_re_im(v134);
        let v136 = v45 + v133;
        let v137 = v133.nmul_adde(kc::<V, HALF>(k, 6), v45);
        let v138 = v135.mul_adde(kc::<V, HALF>(k, 7), v137);
        let v139 = v135.nmul_adde(kc::<V, HALF>(k, 7), v137);
        let v140 = v102.nmul_adde(kc::<V, HALF>(k, 1), v14);
        let v141 = v102.nmul_adde(kc::<V, HALF>(k, 2), v14);
        let v142 = v96.mul_adde(kc::<V, HALF>(k, 0), v141);
        let v143 = v96.nmul_adde(kc::<V, HALF>(k, 2), v140);
        let v144 = v93.mul_adde(kc::<V, HALF>(k, 0), v143);
        let v145 = v93.nmul_adde(kc::<V, HALF>(k, 1), v142);
        let v146 = v145 - v109;
        let v147 = v145 + v109;
        let v148 = v90 + v147;
        let v149 = v90 - v147;
        let v150 = swap_re_im(v149);
        let v151 = v54 + v148;
        let v152 = v148.nmul_adde(kc::<V, HALF>(k, 6), v54);
        let v153 = v150.mul_adde(kc::<V, HALF>(k, 7), v152);
        let v154 = v150.nmul_adde(kc::<V, HALF>(k, 7), v152);
        let v155 = v89 + v146;
        let v156 = v89 - v146;
        let v157 = swap_re_im(v156);
        let v158 = v53 + v155;
        let v159 = v155.nmul_adde(kc::<V, HALF>(k, 6), v53);
        let v160 = v157.mul_adde(kc::<V, HALF>(k, 7), v159);
        let v161 = v157.nmul_adde(kc::<V, HALF>(k, 7), v159);
        let v162 = v144 - v110;
        let v163 = v144 + v110;
        let v164 = v92 + v163;
        let v165 = v92 - v163;
        let v166 = swap_re_im(v165);
        let v167 = v56 + v164;
        let v168 = v164.nmul_adde(kc::<V, HALF>(k, 6), v56);
        let v169 = v166.nmul_adde(kc::<V, HALF>(k, 7), v168);
        let v170 = v166.mul_adde(kc::<V, HALF>(k, 7), v168);
        let v171 = v91 + v162;
        let v172 = v91 - v162;
        let v173 = swap_re_im(v172);
        let v174 = v55 + v171;
        let v175 = v171.nmul_adde(kc::<V, HALF>(k, 6), v55);
        let v176 = v173.nmul_adde(kc::<V, HALF>(k, 7), v175);
        let v177 = v173.mul_adde(kc::<V, HALF>(k, 7), v175);
        [v117, v138, v176, v158, v153, v169, v129, v119, v139, v174, v160, v154, v167, v131, v120, v136, v177, v161, v151, v170, v132]
    }
}

/// `N = 22`: 182 ops, 10 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_table`]).
#[inline(always)]
pub unsafe fn dft22<V: Packed, const HALF: bool>(a: [V; 22], k: *const V::Element) -> [V; 22] {
    unsafe {
        let [v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21] = a;
        let v22 = v10 + v12;
        let v23 = v10 - v12;
        let v24 = swap_re_im(v23);
        let v25 = v8 + v14;
        let v26 = v8 - v14;
        let v27 = swap_re_im(v26);
        let v28 = v6 + v16;
        let v29 = v6 - v16;
        let v30 = swap_re_im(v29);
        let v31 = v4 + v18;
        let v32 = v4 - v18;
        let v33 = swap_re_im(v32);
        let v34 = v33 * kc::<V, HALF>(k, 5);
        let v35 = v33 * kc::<V, HALF>(k, 8);
        let v36 = v33 * kc::<V, HALF>(k, 9);
        let v37 = v33 * kc::<V, HALF>(k, 7);
        let v38 = v33 * kc::<V, HALF>(k, 6);
        let v39 = v2 + v20;
        let v40 = v2 - v20;
        let v41 = swap_re_im(v40);
        let v42 = v41.mul_adde(kc::<V, HALF>(k, 6), v34);
        let v43 = v30.mul_adde(kc::<V, HALF>(k, 7), v42);
        let v44 = v27.mul_adde(kc::<V, HALF>(k, 8), v43);
        let v45 = v24.mul_adde(kc::<V, HALF>(k, 9), v44);
        let v46 = v41.mul_adde(kc::<V, HALF>(k, 5), v35);
        let v47 = v30.nmul_adde(kc::<V, HALF>(k, 9), v46);
        let v48 = v27.nmul_adde(kc::<V, HALF>(k, 7), v47);
        let v49 = v24.nmul_adde(kc::<V, HALF>(k, 6), v48);
        let v50 = v41.mul_sube(kc::<V, HALF>(k, 7), v36);
        let v51 = v30.nmul_adde(kc::<V, HALF>(k, 5), v50);
        let v52 = v27.mul_adde(kc::<V, HALF>(k, 6), v51);
        let v53 = v24.mul_adde(kc::<V, HALF>(k, 8), v52);
        let v54 = v41.mul_sube(kc::<V, HALF>(k, 8), v37);
        let v55 = v41.mul_sube(kc::<V, HALF>(k, 9), v38);
        let v56 = v30.mul_adde(kc::<V, HALF>(k, 8), v55);
        let v57 = v30.mul_adde(kc::<V, HALF>(k, 6), v54);
        let v58 = v27.mul_adde(kc::<V, HALF>(k, 9), v57);
        let v59 = v27.nmul_adde(kc::<V, HALF>(k, 5), v56);
        let v60 = v24.mul_adde(kc::<V, HALF>(k, 7), v59);
        let v61 = v24.nmul_adde(kc::<V, HALF>(k, 5), v58);
        let v62 = v0 + v39;
        let v63 = v31 + v62;
        let v64 = v28 + v63;
        let v65 = v25 + v64;
        let v66 = v22 + v65;
        let v67 = v39.mul_adde(kc::<V, HALF>(k, 0), v0);
        let v68 = v31.mul_adde(kc::<V, HALF>(k, 1), v67);
        let v69 = v28.nmul_adde(kc::<V, HALF>(k, 2), v68);
        let v70 = v25.nmul_adde(kc::<V, HALF>(k, 3), v69);
        let v71 = v22.nmul_adde(kc::<V, HALF>(k, 4), v70);
        let v72 = v71 + v45;
        let v73 = v71 - v45;
        let v74 = v39.mul_adde(kc::<V, HALF>(k, 1), v0);
        let v75 = v31.nmul_adde(kc::<V, HALF>(k, 3), v74);
        let v76 = v28.nmul_adde(kc::<V, HALF>(k, 4), v75);
        let v77 = v25.nmul_adde(kc::<V, HALF>(k, 2), v76);
        let v78 = v22.mul_adde(kc::<V, HALF>(k, 0), v77);
        let v79 = v78 + v49;
        let v80 = v78 - v49;
        let v81 = v39.nmul_adde(kc::<V, HALF>(k, 2), v0);
        let v82 = v31.nmul_adde(kc::<V, HALF>(k, 4), v81);
        let v83 = v28.mul_adde(kc::<V, HALF>(k, 1), v82);
        let v84 = v25.mul_adde(kc::<V, HALF>(k, 0), v83);
        let v85 = v22.nmul_adde(kc::<V, HALF>(k, 3), v84);
        let v86 = v85 + v53;
        let v87 = v85 - v53;
        let v88 = v39.nmul_adde(kc::<V, HALF>(k, 3), v0);
        let v89 = v39.nmul_adde(kc::<V, HALF>(k, 4), v0);
        let v90 = v31.mul_adde(kc::<V, HALF>(k, 0), v89);
        let v91 = v31.nmul_adde(kc::<V, HALF>(k, 2), v88);
        let v92 = v28.mul_adde(kc::<V, HALF>(k, 0), v91);
        let v93 = v28.nmul_adde(kc::<V, HALF>(k, 3), v90);
        let v94 = v25.mul_adde(kc::<V, HALF>(k, 1), v93);
        let v95 = v25.nmul_adde(kc::<V, HALF>(k, 4), v92);
        let v96 = v22.mul_adde(kc::<V, HALF>(k, 1), v95);
        let v97 = v22.nmul_adde(kc::<V, HALF>(k, 2), v94);
        let v98 = v97 + v60;
        let v99 = v97 - v60;
        let v100 = v96 + v61;
        let v101 = v96 - v61;
        let v102 = v1 + v21;
        let v103 = v1 - v21;
        let v104 = swap_re_im(v103);
        let v105 = v3 + v19;
        let v106 = v3 - v19;
        let v107 = swap_re_im(v106);
        let v108 = v5 + v17;
        let v109 = v5 - v17;
        let v110 = swap_re_im(v109);
        let v111 = v7 + v15;
        let v112 = v7 - v15;
        let v113 = swap_re_im(v112);
        let v114 = v113 * kc::<V, HALF>(k, 5);
        let v115 = v113 * kc::<V, HALF>(k, 8);
        let v116 = v113 * kc::<V, HALF>(k, 9);
        let v117 = v113 * kc::<V, HALF>(k, 7);
        let v118 = v113 * kc::<V, HALF>(k, 6);
        let v119 = v9 + v13;
        let v120 = v9 - v13;
        let v121 = swap_re_im(v120);
        let v122 = v121.mul_adde(kc::<V, HALF>(k, 6), v114);
        let v123 = v110.mul_adde(kc::<V, HALF>(k, 7), v122);
        let v124 = v107.mul_adde(kc::<V, HALF>(k, 8), v123);
        let v125 = v104.mul_adde(kc::<V, HALF>(k, 9), v124);
        let v126 = v121.mul_adde(kc::<V, HALF>(k, 5), v115);
        let v127 = v110.nmul_adde(kc::<V, HALF>(k, 9), v126);
        let v128 = v107.nmul_adde(kc::<V, HALF>(k, 7), v127);
        let v129 = v104.nmul_adde(kc::<V, HALF>(k, 6), v128);
        let v130 = v121.mul_sube(kc::<V, HALF>(k, 7), v116);
        let v131 = v110.nmul_adde(kc::<V, HALF>(k, 5), v130);
        let v132 = v107.mul_adde(kc::<V, HALF>(k, 6), v131);
        let v133 = v104.mul_adde(kc::<V, HALF>(k, 8), v132);
        let v134 = v121.mul_sube(kc::<V, HALF>(k, 8), v117);
        let v135 = v121.mul_sube(kc::<V, HALF>(k, 9), v118);
        let v136 = v110.mul_adde(kc::<V, HALF>(k, 8), v135);
        let v137 = v110.mul_adde(kc::<V, HALF>(k, 6), v134);
        let v138 = v107.mul_adde(kc::<V, HALF>(k, 9), v137);
        let v139 = v107.nmul_adde(kc::<V, HALF>(k, 5), v136);
        let v140 = v104.mul_adde(kc::<V, HALF>(k, 7), v139);
        let v141 = v104.nmul_adde(kc::<V, HALF>(k, 5), v138);
        let v142 = v11 + v119;
        let v143 = v111 + v142;
        let v144 = v108 + v143;
        let v145 = v105 + v144;
        let v146 = v102 + v145;
        let v147 = v66 + v146;
        let v148 = v66 - v146;
        let v149 = v119.mul_adde(kc::<V, HALF>(k, 0), v11);
        let v150 = v111.mul_adde(kc::<V, HALF>(k, 1), v149);
        let v151 = v108.nmul_adde(kc::<V, HALF>(k, 2), v150);
        let v152 = v105.nmul_adde(kc::<V, HALF>(k, 3), v151);
        let v153 = v102.nmul_adde(kc::<V, HALF>(k, 4), v152);
        let v154 = v153 - v125;
        let v155 = v153 + v125;
        let v156 = v73 + v155;
        let v157 = v73 - v155;
        let v158 = v72 - v154;
        let v159 = v72 + v154;
        let v160 = v119.mul_adde(kc::<V, HALF>(k, 1), v11);
        let v161 = v111.nmul_adde(kc::<V, HALF>(k, 3), v160);
        let v162 = v108.nmul_adde(kc::<V, HALF>(k, 4), v161);
        let v163 = v105.nmul_adde(kc::<V, HALF>(k, 2), v162);
        let v164 = v102.mul_adde(kc::<V, HALF>(k, 0), v163);
        let v165 = v164 - v129;
        let v166 = v164 + v129;
        let v167 = v80 - v166;
        let v168 = v80 + v166;
        let v169 = v79 + v165;
        let v170 = v79 - v165;
        let v171 = v119.nmul_adde(kc::<V, HALF>(k, 2), v11);
        let v172 = v111.nmul_adde(kc::<V, HALF>(k, 4), v171);
        let v173 = v108.mul_adde(kc::<V, HALF>(k, 1), v172);
        let v174 = v105.mul_adde(kc::<V, HALF>(k, 0), v173);
        let v175 = v102.nmul_adde(kc::<V, HALF>(k, 3), v174);
        let v176 = v175 - v133;
        let v177 = v175 + v133;
        let v178 = v87 + v177;
        let v179 = v87 - v177;
        let v180 = v86 - v176;
        let v181 = v86 + v176;
        let v182 = v119.nmul_adde(kc::<V, HALF>(k, 3), v11);
        let v183 = v119.nmul_adde(kc::<V, HALF>(k, 4), v11);
        let v184 = v111.mul_adde(kc::<V, HALF>(k, 0), v183);
        let v185 = v111.nmul_adde(kc::<V, HALF>(k, 2), v182);
        let v186 = v108.mul_adde(kc::<V, HALF>(k, 0), v185);
        let v187 = v108.nmul_adde(kc::<V, HALF>(k, 3), v184);
        let v188 = v105.mul_adde(kc::<V, HALF>(k, 1), v187);
        let v189 = v105.nmul_adde(kc::<V, HALF>(k, 4), v186);
        let v190 = v102.mul_adde(kc::<V, HALF>(k, 1), v189);
        let v191 = v102.nmul_adde(kc::<V, HALF>(k, 2), v188);
        let v192 = v191 - v140;
        let v193 = v191 + v140;
        let v194 = v99 + v193;
        let v195 = v99 - v193;
        let v196 = v98 - v192;
        let v197 = v98 + v192;
        let v198 = v190 - v141;
        let v199 = v190 + v141;
        let v200 = v101 - v199;
        let v201 = v101 + v199;
        let v202 = v100 + v198;
        let v203 = v100 - v198;
        [v147, v158, v169, v180, v202, v196, v194, v200, v178, v167, v156, v148, v159, v170, v181, v203, v197, v195, v201, v179, v168, v157]
    }
}

/// `N = 23`: 308 ops, 22 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_table`]).
#[inline(always)]
pub unsafe fn dft23<V: Packed, const HALF: bool>(a: [V; 23], k: *const V::Element) -> [V; 23] {
    unsafe {
        let [v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22] = a;
        let v23 = v11 + v12;
        let v24 = v11 - v12;
        let v25 = swap_re_im(v24);
        let v26 = v10 + v13;
        let v27 = v10 - v13;
        let v28 = swap_re_im(v27);
        let v29 = v9 + v14;
        let v30 = v9 - v14;
        let v31 = swap_re_im(v30);
        let v32 = v8 + v15;
        let v33 = v8 - v15;
        let v34 = swap_re_im(v33);
        let v35 = v7 + v16;
        let v36 = v7 - v16;
        let v37 = swap_re_im(v36);
        let v38 = v6 + v17;
        let v39 = v6 - v17;
        let v40 = swap_re_im(v39);
        let v41 = v5 + v18;
        let v42 = v5 - v18;
        let v43 = swap_re_im(v42);
        let v44 = v4 + v19;
        let v45 = v4 - v19;
        let v46 = swap_re_im(v45);
        let v47 = v3 + v20;
        let v48 = v3 - v20;
        let v49 = swap_re_im(v48);
        let v50 = v2 + v21;
        let v51 = v2 - v21;
        let v52 = swap_re_im(v51);
        let v53 = v1 + v22;
        let v54 = v1 - v22;
        let v55 = swap_re_im(v54);
        let v56 = v0 + v53;
        let v57 = v50 + v56;
        let v58 = v47 + v57;
        let v59 = v44 + v58;
        let v60 = v41 + v59;
        let v61 = v38 + v60;
        let v62 = v35 + v61;
        let v63 = v32 + v62;
        let v64 = v29 + v63;
        let v65 = v26 + v64;
        let v66 = v23 + v65;
        let v67 = v53.mul_adde(kc::<V, HALF>(k, 0), v0);
        let v68 = v50.mul_adde(kc::<V, HALF>(k, 1), v67);
        let v69 = v47.mul_adde(kc::<V, HALF>(k, 2), v68);
        let v70 = v44.mul_adde(kc::<V, HALF>(k, 3), v69);
        let v71 = v41.mul_adde(kc::<V, HALF>(k, 4), v70);
        let v72 = v38.nmul_adde(kc::<V, HALF>(k, 5), v71);
        let v73 = v35.nmul_adde(kc::<V, HALF>(k, 6), v72);
        let v74 = v32.nmul_adde(kc::<V, HALF>(k, 7), v73);
        let v75 = v29.nmul_adde(kc::<V, HALF>(k, 8), v74);
        let v76 = v26.nmul_adde(kc::<V, HALF>(k, 9), v75);
        let v77 = v23.nmul_adde(kc::<V, HALF>(k, 10), v76);
        let v78 = v52 * kc::<V, HALF>(k, 11);
        let v79 = v55.mul_adde(kc::<V, HALF>(k, 12), v78);
        let v80 = v49.mul_adde(kc::<V, HALF>(k, 13), v79);
        let v81 = v46.mul_adde(kc::<V, HALF>(k, 14), v80);
        let v82 = v43.mul_adde(kc::<V, HALF>(k, 15), v81);
        let v83 = v40.mul_adde(kc::<V, HALF>(k, 16), v82);
        let v84 = v37.mul_adde(kc::<V, HALF>(k, 17), v83);
        let v85 = v34.mul_adde(kc::<V, HALF>(k, 18), v84);
        let v86 = v31.mul_adde(kc::<V, HALF>(k, 19), v85);
        let v87 = v28.mul_adde(kc::<V, HALF>(k, 20), v86);
        let v88 = v25.mul_adde(kc::<V, HALF>(k, 21), v87);
        let v89 = v77 + v88;
        let v90 = v77 - v88;
        let v91 = v53.mul_adde(kc::<V, HALF>(k, 1), v0);
        let v92 = v50.mul_adde(kc::<V, HALF>(k, 3), v91);
        let v93 = v47.nmul_adde(kc::<V, HALF>(k, 5), v92);
        let v94 = v44.nmul_adde(kc::<V, HALF>(k, 7), v93);
        let v95 = v41.nmul_adde(kc::<V, HALF>(k, 9), v94);
        let v96 = v38.nmul_adde(kc::<V, HALF>(k, 10), v95);
        let v97 = v35.nmul_adde(kc::<V, HALF>(k, 8), v96);
        let v98 = v32.nmul_adde(kc::<V, HALF>(k, 6), v97);
        let v99 = v29.mul_adde(kc::<V, HALF>(k, 4), v98);
        let v100 = v26.mul_adde(kc::<V, HALF>(k, 2), v99);
        let v101 = v23.mul_adde(kc::<V, HALF>(k, 0), v100);
        let v102 = v52 * kc::<V, HALF>(k, 14);
        let v103 = v55.mul_adde(kc::<V, HALF>(k, 11), v102);
        let v104 = v49.mul_adde(kc::<V, HALF>(k, 16), v103);
        let v105 = v46.mul_adde(kc::<V, HALF>(k, 18), v104);
        let v106 = v43.mul_adde(kc::<V, HALF>(k, 20), v105);
        let v107 = v40.nmul_adde(kc::<V, HALF>(k, 21), v106);
        let v108 = v37.nmul_adde(kc::<V, HALF>(k, 19), v107);
        let v109 = v34.nmul_adde(kc::<V, HALF>(k, 17), v108);
        let v110 = v31.nmul_adde(kc::<V, HALF>(k, 15), v109);
        let v111 = v28.nmul_adde(kc::<V, HALF>(k, 13), v110);
        let v112 = v25.nmul_adde(kc::<V, HALF>(k, 12), v111);
        let v113 = v101 + v112;
        let v114 = v101 - v112;
        let v115 = v53.mul_adde(kc::<V, HALF>(k, 2), v0);
        let v116 = v50.nmul_adde(kc::<V, HALF>(k, 5), v115);
        let v117 = v47.nmul_adde(kc::<V, HALF>(k, 8), v116);
        let v118 = v44.nmul_adde(kc::<V, HALF>(k, 10), v117);
        let v119 = v41.nmul_adde(kc::<V, HALF>(k, 7), v118);
        let v120 = v38.mul_adde(kc::<V, HALF>(k, 4), v119);
        let v121 = v35.mul_adde(kc::<V, HALF>(k, 1), v120);
        let v122 = v32.mul_adde(kc::<V, HALF>(k, 0), v121);
        let v123 = v29.mul_adde(kc::<V, HALF>(k, 3), v122);
        let v124 = v26.nmul_adde(kc::<V, HALF>(k, 6), v123);
        let v125 = v23.nmul_adde(kc::<V, HALF>(k, 9), v124);
        let v126 = v52 * kc::<V, HALF>(k, 16);
        let v127 = v55.mul_adde(kc::<V, HALF>(k, 13), v126);
        let v128 = v49.mul_adde(kc::<V, HALF>(k, 19), v127);
        let v129 = v46.nmul_adde(kc::<V, HALF>(k, 21), v128);
        let v130 = v43.nmul_adde(kc::<V, HALF>(k, 18), v129);
        let v131 = v40.nmul_adde(kc::<V, HALF>(k, 15), v130);
        let v132 = v37.nmul_adde(kc::<V, HALF>(k, 11), v131);
        let v133 = v34.mul_adde(kc::<V, HALF>(k, 12), v132);
        let v134 = v31.mul_adde(kc::<V, HALF>(k, 14), v133);
        let v135 = v28.mul_adde(kc::<V, HALF>(k, 17), v134);
        let v136 = v25.mul_adde(kc::<V, HALF>(k, 20), v135);
        let v137 = v125 + v136;
        let v138 = v125 - v136;
        let v139 = v53.mul_adde(kc::<V, HALF>(k, 3), v0);
        let v140 = v50.nmul_adde(kc::<V, HALF>(k, 7), v139);
        let v141 = v47.nmul_adde(kc::<V, HALF>(k, 10), v140);
        let v142 = v44.nmul_adde(kc::<V, HALF>(k, 6), v141);
        let v143 = v41.mul_adde(kc::<V, HALF>(k, 2), v142);
        let v144 = v38.mul_adde(kc::<V, HALF>(k, 0), v143);
        let v145 = v35.mul_adde(kc::<V, HALF>(k, 4), v144);
        let v146 = v32.nmul_adde(kc::<V, HALF>(k, 8), v145);
        let v147 = v29.nmul_adde(kc::<V, HALF>(k, 9), v146);
        let v148 = v26.nmul_adde(kc::<V, HALF>(k, 5), v147);
        let v149 = v23.mul_adde(kc::<V, HALF>(k, 1), v148);
        let v150 = v52 * kc::<V, HALF>(k, 18);
        let v151 = v55.mul_adde(kc::<V, HALF>(k, 14), v150);
        let v152 = v49.nmul_adde(kc::<V, HALF>(k, 21), v151);
        let v153 = v46.nmul_adde(kc::<V, HALF>(k, 17), v152);
        let v154 = v43.nmul_adde(kc::<V, HALF>(k, 13), v153);
        let v155 = v40.mul_adde(kc::<V, HALF>(k, 12), v154);
        let v156 = v37.mul_adde(kc::<V, HALF>(k, 15), v155);
        let v157 = v34.mul_adde(kc::<V, HALF>(k, 19), v156);
        let v158 = v31.nmul_adde(kc::<V, HALF>(k, 20), v157);
        let v159 = v28.nmul_adde(kc::<V, HALF>(k, 16), v158);
        let v160 = v25.nmul_adde(kc::<V, HALF>(k, 11), v159);
        let v161 = v149 + v160;
        let v162 = v149 - v160;
        let v163 = v53.mul_adde(kc::<V, HALF>(k, 4), v0);
        let v164 = v50.nmul_adde(kc::<V, HALF>(k, 9), v163);
        let v165 = v47.nmul_adde(kc::<V, HALF>(k, 7), v164);
        let v166 = v44.mul_adde(kc::<V, HALF>(k, 2), v165);
        let v167 = v41.mul_adde(kc::<V, HALF>(k, 1), v166);
        let v168 = v38.nmul_adde(kc::<V, HALF>(k, 6), v167);
        let v169 = v35.nmul_adde(kc::<V, HALF>(k, 10), v168);
        let v170 = v32.nmul_adde(kc::<V, HALF>(k, 5), v169);
        let v171 = v29.mul_adde(kc::<V, HALF>(k, 0), v170);
        let v172 = v26.mul_adde(kc::<V, HALF>(k, 3), v171);
        let v173 = v23.nmul_adde(kc::<V, HALF>(k, 8), v172);
        let v174 = v52 * kc::<V, HALF>(k, 20);
        let v175 = v55.mul_adde(kc::<V, HALF>(k, 15), v174);
        let v176 = v49.nmul_adde(kc::<V, HALF>(k, 18), v175);
        let v177 = v46.nmul_adde(kc::<V, HALF>(k, 13), v176);
        let v178 = v43.mul_adde(kc::<V, HALF>(k, 11), v177);
        let v179 = v40.mul_adde(kc::<V, HALF>(k, 17), v178);
        let v180 = v37.nmul_adde(kc::<V, HALF>(k, 21), v179);
        let v181 = v34.nmul_adde(kc::<V, HALF>(k, 16), v180);
        let v182 = v31.nmul_adde(kc::<V, HALF>(k, 12), v181);
        let v183 = v28.mul_adde(kc::<V, HALF>(k, 14), v182);
        let v184 = v25.mul_adde(kc::<V, HALF>(k, 19), v183);
        let v185 = v173 + v184;
        let v186 = v173 - v184;
        let v187 = v53.nmul_adde(kc::<V, HALF>(k, 5), v0);
        let v188 = v50.nmul_adde(kc::<V, HALF>(k, 10), v187);
        let v189 = v47.mul_adde(kc::<V, HALF>(k, 4), v188);
        let v190 = v44.mul_adde(kc::<V, HALF>(k, 0), v189);
        let v191 = v41.nmul_adde(kc::<V, HALF>(k, 6), v190);
        let v192 = v38.nmul_adde(kc::<V, HALF>(k, 9), v191);
        let v193 = v35.mul_adde(kc::<V, HALF>(k, 3), v192);
        let v194 = v32.mul_adde(kc::<V, HALF>(k, 1), v193);
        let v195 = v29.nmul_adde(kc::<V, HALF>(k, 7), v194);
        let v196 = v26.nmul_adde(kc::<V, HALF>(k, 8), v195);
        let v197 = v23.mul_adde(kc::<V, HALF>(k, 2), v196);
        let v198 = v52 * kc::<V, HALF>(k, 21);
        let v199 = v55.mul_sube(kc::<V, HALF>(k, 16), v198);
        let v200 = v49.nmul_adde(kc::<V, HALF>(k, 15), v199);
        let v201 = v46.mul_adde(kc::<V, HALF>(k, 12), v200);
        let v202 = v43.mul_adde(kc::<V, HALF>(k, 17), v201);
        let v203 = v40.nmul_adde(kc::<V, HALF>(k, 20), v202);
        let v204 = v37.nmul_adde(kc::<V, HALF>(k, 14), v203);
        let v205 = v34.mul_adde(kc::<V, HALF>(k, 11), v204);
        let v206 = v31.mul_adde(kc::<V, HALF>(k, 18), v205);
        let v207 = v28.nmul_adde(kc::<V, HALF>(k, 19), v206);
        let v208 = v25.nmul_adde(kc::<V, HALF>(k, 13), v207);
        let v209 = v197 + v208;
        let v210 = v197 - v208;
        let v211 = v53.nmul_adde(kc::<V, HALF>(k, 6), v0);
        let v212 = v50.nmul_adde(kc::<V, HALF>(k, 8), v211);
        let v213 = v47.mul_adde(kc::<V, HALF>(k, 1), v212);
        let v214 = v44.mul_adde(kc::<V, HALF>(k, 4), v213);
        let v215 = v41.nmul_adde(kc::<V, HALF>(k, 10), v214);
        let v216 = v38.mul_adde(kc::<V, HALF>(k, 3), v215);
        let v217 = v35.mul_adde(kc::<V, HALF>(k, 2), v216);
        let v218 = v32.nmul_adde(kc::<V, HALF>(k, 9), v217);
        let v219 = v29.nmul_adde(kc::<V, HALF>(k, 5), v218);
        let v220 = v26.mul_adde(kc::<V, HALF>(k, 0), v219);
        let v221 = v23.nmul_adde(kc::<V, HALF>(k, 7), v220);
        let v222 = v52 * kc::<V, HALF>(k, 19);
        let v223 = v55.mul_sube(kc::<V, HALF>(k, 17), v222);
        let v224 = v49.nmul_adde(kc::<V, HALF>(k, 11), v223);
        let v225 = v46.mul_adde(kc::<V, HALF>(k, 15), v224);
        let v226 = v43.nmul_adde(kc::<V, HALF>(k, 21), v225);
        let v227 = v40.nmul_adde(kc::<V, HALF>(k, 14), v226);
        let v228 = v37.mul_adde(kc::<V, HALF>(k, 13), v227);
        let v229 = v34.mul_adde(kc::<V, HALF>(k, 20), v228);
        let v230 = v31.nmul_adde(kc::<V, HALF>(k, 16), v229);
        let v231 = v28.mul_adde(kc::<V, HALF>(k, 12), v230);
        let v232 = v25.mul_adde(kc::<V, HALF>(k, 18), v231);
        let v233 = v221 + v232;
        let v234 = v221 - v232;
        let v235 = v53.nmul_adde(kc::<V, HALF>(k, 7), v0);
        let v236 = v50.nmul_adde(kc::<V, HALF>(k, 6), v235);
        let v237 = v47.mul_adde(kc::<V, HALF>(k, 0), v236);
        let v238 = v44.nmul_adde(kc::<V, HALF>(k, 8), v237);
        let v239 = v41.nmul_adde(kc::<V, HALF>(k, 5), v238);
        let v240 = v38.mul_adde(kc::<V, HALF>(k, 1), v239);
        let v241 = v35.nmul_adde(kc::<V, HALF>(k, 9), v240);
        let v242 = v32.mul_adde(kc::<V, HALF>(k, 4), v241);
        let v243 = v29.mul_adde(kc::<V, HALF>(k, 2), v242);
        let v244 = v26.nmul_adde(kc::<V, HALF>(k, 10), v243);
        let v245 = v23.mul_adde(kc::<V, HALF>(k, 3), v244);
        let v246 = v52 * kc::<V, HALF>(k, 17);
        let v247 = v55.mul_sube(kc::<V, HALF>(k, 18), v246);
        let v248 = v49.mul_adde(kc::<V, HALF>(k, 12), v247);
        let v249 = v46.mul_adde(kc::<V, HALF>(k, 19), v248);
        let v250 = v43.nmul_adde(kc::<V, HALF>(k, 16), v249);
        let v251 = v40.mul_adde(kc::<V, HALF>(k, 11), v250);
        let v252 = v37.mul_adde(kc::<V, HALF>(k, 20), v251);
        let v253 = v34.nmul_adde(kc::<V, HALF>(k, 15), v252);
        let v254 = v31.mul_adde(kc::<V, HALF>(k, 13), v253);
        let v255 = v28.mul_adde(kc::<V, HALF>(k, 21), v254);
        let v256 = v25.nmul_adde(kc::<V, HALF>(k, 14), v255);
        let v257 = v245 + v256;
        let v258 = v245 - v256;
        let v259 = v53.nmul_adde(kc::<V, HALF>(k, 8), v0);
        let v260 = v50.mul_adde(kc::<V, HALF>(k, 4), v259);
        let v261 = v47.mul_adde(kc::<V, HALF>(k, 3), v260);
        let v262 = v44.nmul_adde(kc::<V, HALF>(k, 9), v261);
        let v263 = v41.mul_adde(kc::<V, HALF>(k, 0), v262);
        let v264 = v38.nmul_adde(kc::<V, HALF>(k, 7), v263);
        let v265 = v35.nmul_adde(kc::<V, HALF>(k, 5), v264);
        let v266 = v32.mul_adde(kc::<V, HALF>(k, 2), v265);
        let v267 = v29.nmul_adde(kc::<V, HALF>(k, 10), v266);
        let v268 = v26.mul_adde(kc::<V, HALF>(k, 1), v267);
        let v269 = v23.nmul_adde(kc::<V, HALF>(k, 6), v268);
        let v270 = v52 * kc::<V, HALF>(k, 15);
        let v271 = v55.mul_sube(kc::<V, HALF>(k, 19), v270);
        let v272 = v49.mul_adde(kc::<V, HALF>(k, 14), v271);
        let v273 = v46.nmul_adde(kc::<V, HALF>(k, 20), v272);
        let v274 = v43.nmul_adde(kc::<V, HALF>(k, 12), v273);
        let v275 = v40.mul_adde(kc::<V, HALF>(k, 18), v274);
        let v276 = v37.nmul_adde(kc::<V, HALF>(k, 16), v275);
        let v277 = v34.mul_adde(kc::<V, HALF>(k, 13), v276);
        let v278 = v31.nmul_adde(kc::<V, HALF>(k, 21), v277);
        let v279 = v28.nmul_adde(kc::<V, HALF>(k, 11), v278);
        let v280 = v25.mul_adde(kc::<V, HALF>(k, 17), v279);
        let v281 = v269 + v280;
        let v282 = v269 - v280;
        let v283 = v53.nmul_adde(kc::<V, HALF>(k, 9), v0);
        let v284 = v50.mul_adde(kc::<V, HALF>(k, 2), v283);
        let v285 = v47.nmul_adde(kc::<V, HALF>(k, 6), v284);
        let v286 = v44.nmul_adde(kc::<V, HALF>(k, 5), v285);
        let v287 = v41.mul_adde(kc::<V, HALF>(k, 3), v286);
        let v288 = v38.nmul_adde(kc::<V, HALF>(k, 8), v287);
        let v289 = v35.mul_adde(kc::<V, HALF>(k, 0), v288);
        let v290 = v32.nmul_adde(kc::<V, HALF>(k, 10), v289);
        let v291 = v29.mul_adde(kc::<V, HALF>(k, 1), v290);
        let v292 = v26.nmul_adde(kc::<V, HALF>(k, 7), v291);
        let v293 = v23.mul_adde(kc::<V, HALF>(k, 4), v292);
        let v294 = v52 * kc::<V, HALF>(k, 13);
        let v295 = v55.mul_sube(kc::<V, HALF>(k, 20), v294);
        let v296 = v49.mul_adde(kc::<V, HALF>(k, 17), v295);
        let v297 = v46.nmul_adde(kc::<V, HALF>(k, 16), v296);
        let v298 = v43.mul_adde(kc::<V, HALF>(k, 14), v297);
        let v299 = v40.nmul_adde(kc::<V, HALF>(k, 19), v298);
        let v300 = v37.mul_adde(kc::<V, HALF>(k, 12), v299);
        let v301 = v34.mul_adde(kc::<V, HALF>(k, 21), v300);
        let v302 = v31.nmul_adde(kc::<V, HALF>(k, 11), v301);
        let v303 = v28.mul_adde(kc::<V, HALF>(k, 18), v302);
        let v304 = v25.nmul_adde(kc::<V, HALF>(k, 15), v303);
        let v305 = v293 + v304;
        let v306 = v293 - v304;
        let v307 = v53.nmul_adde(kc::<V, HALF>(k, 10), v0);
        let v308 = v50.mul_adde(kc::<V, HALF>(k, 0), v307);
        let v309 = v47.nmul_adde(kc::<V, HALF>(k, 9), v308);
        let v310 = v44.mul_adde(kc::<V, HALF>(k, 1), v309);
        let v311 = v41.nmul_adde(kc::<V, HALF>(k, 8), v310);
        let v312 = v38.mul_adde(kc::<V, HALF>(k, 2), v311);
        let v313 = v35.nmul_adde(kc::<V, HALF>(k, 7), v312);
        let v314 = v32.mul_adde(kc::<V, HALF>(k, 3), v313);
        let v315 = v29.nmul_adde(kc::<V, HALF>(k, 6), v314);
        let v316 = v26.mul_adde(kc::<V, HALF>(k, 4), v315);
        let v317 = v23.nmul_adde(kc::<V, HALF>(k, 5), v316);
        let v318 = v52 * kc::<V, HALF>(k, 12);
        let v319 = v55.mul_sube(kc::<V, HALF>(k, 21), v318);
        let v320 = v49.mul_adde(kc::<V, HALF>(k, 20), v319);
        let v321 = v46.nmul_adde(kc::<V, HALF>(k, 11), v320);
        let v322 = v43.mul_adde(kc::<V, HALF>(k, 19), v321);
        let v323 = v40.nmul_adde(kc::<V, HALF>(k, 13), v322);
        let v324 = v37.mul_adde(kc::<V, HALF>(k, 18), v323);
        let v325 = v34.nmul_adde(kc::<V, HALF>(k, 14), v324);
        let v326 = v31.mul_adde(kc::<V, HALF>(k, 17), v325);
        let v327 = v28.nmul_adde(kc::<V, HALF>(k, 15), v326);
        let v328 = v25.mul_adde(kc::<V, HALF>(k, 16), v327);
        let v329 = v317 + v328;
        let v330 = v317 - v328;
        [v66, v89, v113, v137, v161, v185, v209, v233, v257, v281, v305, v329, v330, v306, v282, v258, v234, v210, v186, v162, v138, v114, v90]
    }
}

/// `N = 26`: 242 ops, 12 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_table`]).
#[inline(always)]
pub unsafe fn dft26<V: Packed, const HALF: bool>(a: [V; 26], k: *const V::Element) -> [V; 26] {
    unsafe {
        let [v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25] = a;
        let v26 = v9 + v17;
        let v27 = v9 - v17;
        let v28 = swap_re_im(v27);
        let v29 = v28 * kc::<V, HALF>(k, 7);
        let v30 = v28 * kc::<V, HALF>(k, 11);
        let v31 = v28 * kc::<V, HALF>(k, 6);
        let v32 = v28 * kc::<V, HALF>(k, 10);
        let v33 = v28 * kc::<V, HALF>(k, 8);
        let v34 = v28 * kc::<V, HALF>(k, 9);
        let v35 = v8 - v18;
        let v36 = v8 + v18;
        let v37 = swap_re_im(v35);
        let v38 = v12 + v14;
        let v39 = v12 - v14;
        let v40 = swap_re_im(v39);
        let v41 = v6 + v20;
        let v42 = v6 - v20;
        let v43 = swap_re_im(v42);
        let v44 = v2 + v24;
        let v45 = v2 - v24;
        let v46 = swap_re_im(v45);
        let v47 = v44.mul_adde(kc::<V, HALF>(k, 2), v0);
        let v48 = v44.nmul_adde(kc::<V, HALF>(k, 5), v0);
        let v49 = v44.mul_adde(kc::<V, HALF>(k, 1), v0);
        let v50 = v44.nmul_adde(kc::<V, HALF>(k, 4), v0);
        let v51 = v0 + v44;
        let v52 = v44.nmul_adde(kc::<V, HALF>(k, 3), v0);
        let v53 = v44.mul_adde(kc::<V, HALF>(k, 0), v0);
        let v54 = v5 + v21;
        let v55 = v5 - v21;
        let v56 = swap_re_im(v55);
        let v57 = v10 + v16;
        let v58 = v10 - v16;
        let v59 = swap_re_im(v58);
        let v60 = v7 - v19;
        let v61 = v7 + v19;
        let v62 = swap_re_im(v60);
        let v63 = v4 + v22;
        let v64 = v4 - v22;
        let v65 = v63.nmul_adde(kc::<V, HALF>(k, 5), v47);
        let v66 = v41.nmul_adde(kc::<V, HALF>(k, 3), v65);
        let v67 = v63.nmul_adde(kc::<V, HALF>(k, 3), v49);
        let v68 = v63.mul_adde(kc::<V, HALF>(k, 0), v48);
        let v69 = v63.nmul_adde(kc::<V, HALF>(k, 4), v52);
        let v70 = v41.nmul_adde(kc::<V, HALF>(k, 5), v67);
        let v71 = v36.mul_adde(kc::<V, HALF>(k, 0), v66);
        let v72 = v63.mul_adde(kc::<V, HALF>(k, 1), v53);
        let v73 = v63.mul_adde(kc::<V, HALF>(k, 2), v50);
        let v74 = v63 + v51;
        let v75 = v41.mul_adde(kc::<V, HALF>(k, 1), v73);
        let v76 = v41 + v74;
        let v77 = v36 + v76;
        let v78 = v41.mul_adde(kc::<V, HALF>(k, 2), v72);
        let v79 = swap_re_im(v64);
        let v80 = v57.mul_adde(kc::<V, HALF>(k, 1), v71);
        let v81 = v57 + v77;
        let v82 = v36.nmul_adde(kc::<V, HALF>(k, 5), v75);
        let v83 = v57.mul_adde(kc::<V, HALF>(k, 0), v82);
        let v84 = v41.mul_adde(kc::<V, HALF>(k, 0), v69);
        let v85 = v41.nmul_adde(kc::<V, HALF>(k, 4), v68);
        let v86 = v36.mul_adde(kc::<V, HALF>(k, 1), v85);
        let v87 = v38 + v81;
        let v88 = v36.nmul_adde(kc::<V, HALF>(k, 3), v78);
        let v89 = v38.nmul_adde(kc::<V, HALF>(k, 3), v83);
        let v90 = v38.nmul_adde(kc::<V, HALF>(k, 4), v80);
        let v91 = v36.nmul_adde(kc::<V, HALF>(k, 4), v70);
        let v92 = v36.mul_adde(kc::<V, HALF>(k, 2), v84);
        let v93 = v57.nmul_adde(kc::<V, HALF>(k, 4), v88);
        let v94 = v38.nmul_adde(kc::<V, HALF>(k, 5), v93);
        let v95 = v57.mul_adde(kc::<V, HALF>(k, 2), v91);
        let v96 = v38.mul_adde(kc::<V, HALF>(k, 0), v95);
        let v97 = v57.nmul_adde(kc::<V, HALF>(k, 3), v86);
        let v98 = v57.nmul_adde(kc::<V, HALF>(k, 5), v92);
        let v99 = v38.mul_adde(kc::<V, HALF>(k, 2), v97);
        let v100 = v38.mul_adde(kc::<V, HALF>(k, 1), v98);
        let v101 = v79 * kc::<V, HALF>(k, 9);
        let v102 = v46.mul_adde(kc::<V, HALF>(k, 6), v101);
        let v103 = v43.mul_adde(kc::<V, HALF>(k, 11), v102);
        let v104 = v37.nmul_adde(kc::<V, HALF>(k, 10), v103);
        let v105 = v59.nmul_adde(kc::<V, HALF>(k, 8), v104);
        let v106 = v40.nmul_adde(kc::<V, HALF>(k, 7), v105);
        let v107 = v79 * kc::<V, HALF>(k, 8);
        let v108 = v46.mul_sube(kc::<V, HALF>(k, 10), v107);
        let v109 = v43.mul_adde(kc::<V, HALF>(k, 6), v108);
        let v110 = v37.nmul_adde(kc::<V, HALF>(k, 11), v109);
        let v111 = v59.nmul_adde(kc::<V, HALF>(k, 7), v110);
        let v112 = v40.mul_adde(kc::<V, HALF>(k, 9), v111);
        let v113 = v79 * kc::<V, HALF>(k, 6);
        let v114 = v46.mul_adde(kc::<V, HALF>(k, 7), v113);
        let v115 = v43.mul_adde(kc::<V, HALF>(k, 8), v114);
        let v116 = v37.mul_adde(kc::<V, HALF>(k, 9), v115);
        let v117 = v59.mul_adde(kc::<V, HALF>(k, 10), v116);
        let v118 = v40.mul_adde(kc::<V, HALF>(k, 11), v117);
        let v119 = v89 - v112;
        let v120 = v89 + v112;
        let v121 = v94 + v118;
        let v122 = v94 - v118;
        let v123 = v79 * kc::<V, HALF>(k, 7);
        let v124 = v46.mul_sube(kc::<V, HALF>(k, 11), v123);
        let v125 = v43.mul_adde(kc::<V, HALF>(k, 10), v124);
        let v126 = v37.nmul_adde(kc::<V, HALF>(k, 6), v125);
        let v127 = v59.mul_adde(kc::<V, HALF>(k, 9), v126);
        let v128 = v40.nmul_adde(kc::<V, HALF>(k, 8), v127);
        let v129 = v79 * kc::<V, HALF>(k, 11);
        let v130 = v46.mul_adde(kc::<V, HALF>(k, 8), v129);
        let v131 = v43.nmul_adde(kc::<V, HALF>(k, 9), v130);
        let v132 = v79 * kc::<V, HALF>(k, 10);
        let v133 = v46.mul_sube(kc::<V, HALF>(k, 9), v132);
        let v134 = v43.nmul_adde(kc::<V, HALF>(k, 7), v133);
        let v135 = v37.mul_adde(kc::<V, HALF>(k, 8), v134);
        let v136 = v37.nmul_adde(kc::<V, HALF>(k, 7), v131);
        let v137 = v59.mul_adde(kc::<V, HALF>(k, 6), v136);
        let v138 = v59.nmul_adde(kc::<V, HALF>(k, 11), v135);
        let v139 = v40.nmul_adde(kc::<V, HALF>(k, 6), v138);
        let v140 = v40.mul_adde(kc::<V, HALF>(k, 10), v137);
        let v141 = v99 - v128;
        let v142 = v99 + v128;
        let v143 = v90 + v140;
        let v144 = v90 - v140;
        let v145 = v96 + v106;
        let v146 = v96 - v106;
        let v147 = v100 - v139;
        let v148 = v100 + v139;
        let v149 = v11 - v15;
        let v150 = v11 + v15;
        let v151 = swap_re_im(v149);
        let v152 = v151.mul_sube(kc::<V, HALF>(k, 9), v32);
        let v153 = v151.mul_sube(kc::<V, HALF>(k, 10), v33);
        let v154 = v62.nmul_adde(kc::<V, HALF>(k, 7), v152);
        let v155 = v56.mul_adde(kc::<V, HALF>(k, 8), v154);
        let v156 = v151.mul_adde(kc::<V, HALF>(k, 7), v31);
        let v157 = v151.mul_sube(kc::<V, HALF>(k, 11), v29);
        let v158 = v151.mul_adde(kc::<V, HALF>(k, 8), v30);
        let v159 = v151.mul_adde(kc::<V, HALF>(k, 6), v34);
        let v160 = v62.mul_adde(kc::<V, HALF>(k, 10), v157);
        let v161 = v56.nmul_adde(kc::<V, HALF>(k, 6), v160);
        let v162 = v62.nmul_adde(kc::<V, HALF>(k, 9), v158);
        let v163 = v62.mul_adde(kc::<V, HALF>(k, 11), v159);
        let v164 = v56.nmul_adde(kc::<V, HALF>(k, 10), v163);
        let v165 = v62.mul_adde(kc::<V, HALF>(k, 6), v153);
        let v166 = v62.mul_adde(kc::<V, HALF>(k, 8), v156);
        let v167 = v56.nmul_adde(kc::<V, HALF>(k, 11), v165);
        let v168 = v56.mul_adde(kc::<V, HALF>(k, 9), v166);
        let v169 = v56.nmul_adde(kc::<V, HALF>(k, 7), v162);
        let v170 = v150.nmul_adde(kc::<V, HALF>(k, 3), v13);
        let v171 = v26.nmul_adde(kc::<V, HALF>(k, 4), v170);
        let v172 = v61.mul_adde(kc::<V, HALF>(k, 0), v171);
        let v173 = v54.mul_adde(kc::<V, HALF>(k, 2), v172);
        let v174 = v150.nmul_adde(kc::<V, HALF>(k, 4), v13);
        let v175 = v26.mul_adde(kc::<V, HALF>(k, 2), v174);
        let v176 = v61.mul_adde(kc::<V, HALF>(k, 1), v175);
        let v177 = v54.nmul_adde(kc::<V, HALF>(k, 5), v176);
        let v178 = v13 + v150;
        let v179 = v26 + v178;
        let v180 = v61 + v179;
        let v181 = v54 + v180;
        let v182 = v150.mul_adde(kc::<V, HALF>(k, 2), v13);
        let v183 = v26.nmul_adde(kc::<V, HALF>(k, 5), v182);
        let v184 = v61.nmul_adde(kc::<V, HALF>(k, 3), v183);
        let v185 = v54.mul_adde(kc::<V, HALF>(k, 0), v184);
        let v186 = v150.nmul_adde(kc::<V, HALF>(k, 5), v13);
        let v187 = v26.mul_adde(kc::<V, HALF>(k, 0), v186);
        let v188 = v61.nmul_adde(kc::<V, HALF>(k, 4), v187);
        let v189 = v54.mul_adde(kc::<V, HALF>(k, 1), v188);
        let v190 = v150.mul_adde(kc::<V, HALF>(k, 0), v13);
        let v191 = v150.mul_adde(kc::<V, HALF>(k, 1), v13);
        let v192 = v26.mul_adde(kc::<V, HALF>(k, 1), v190);
        let v193 = v26.nmul_adde(kc::<V, HALF>(k, 3), v191);
        let v194 = v61.nmul_adde(kc::<V, HALF>(k, 5), v193);
        let v195 = v61.mul_adde(kc::<V, HALF>(k, 2), v192);
        let v196 = v54.nmul_adde(kc::<V, HALF>(k, 4), v194);
        let v197 = v54.nmul_adde(kc::<V, HALF>(k, 3), v195);
        let v198 = v3 + v23;
        let v199 = v3 - v23;
        let v200 = v198.mul_adde(kc::<V, HALF>(k, 2), v196);
        let v201 = v198 + v181;
        let v202 = v198.nmul_adde(kc::<V, HALF>(k, 5), v173);
        let v203 = v198.mul_adde(kc::<V, HALF>(k, 0), v177);
        let v204 = swap_re_im(v199);
        let v205 = v204.mul_adde(kc::<V, HALF>(k, 10), v168);
        let v206 = v204.nmul_adde(kc::<V, HALF>(k, 7), v167);
        let v207 = v204.nmul_adde(kc::<V, HALF>(k, 8), v164);
        let v208 = v198.mul_adde(kc::<V, HALF>(k, 1), v185);
        let v209 = v198.nmul_adde(kc::<V, HALF>(k, 4), v197);
        let v210 = v198.nmul_adde(kc::<V, HALF>(k, 3), v189);
        let v211 = v204.nmul_adde(kc::<V, HALF>(k, 11), v155);
        let v212 = v204.mul_adde(kc::<V, HALF>(k, 6), v169);
        let v213 = v204.mul_adde(kc::<V, HALF>(k, 9), v161);
        let v214 = v1 - v25;
        let v215 = v1 + v25;
        let v216 = v215.mul_adde(kc::<V, HALF>(k, 0), v200);
        let v217 = v215 + v201;
        let v218 = v215.nmul_adde(kc::<V, HALF>(k, 5), v209);
        let v219 = v87 + v217;
        let v220 = v87 - v217;
        let v221 = swap_re_im(v214);
        let v222 = v221.nmul_adde(kc::<V, HALF>(k, 8), v213);
        let v223 = v221.nmul_adde(kc::<V, HALF>(k, 7), v207);
        let v224 = v215.mul_adde(kc::<V, HALF>(k, 1), v202);
        let v225 = v221.nmul_adde(kc::<V, HALF>(k, 6), v211);
        let v226 = v221.mul_adde(kc::<V, HALF>(k, 11), v205);
        let v227 = v221.mul_adde(kc::<V, HALF>(k, 9), v206);
        let v228 = v221.mul_adde(kc::<V, HALF>(k, 10), v212);
        let v229 = v215.mul_adde(kc::<V, HALF>(k, 2), v210);
        let v230 = v215.nmul_adde(kc::<V, HALF>(k, 3), v203);
        let v231 = v215.nmul_adde(kc::<V, HALF>(k, 4), v208);
        let v232 = v231 - v228;
        let v233 = v231 + v228;
        let v234 = v143 - v232;
        let v235 = v143 + v232;
        let v236 = v144 + v233;
        let v237 = v144 - v233;
        let v238 = v230 + v227;
        let v239 = v230 - v227;
        let v240 = v119 - v238;
        let v241 = v119 + v238;
        let v242 = v120 + v239;
        let v243 = v120 - v239;
        let v244 = v218 + v226;
        let v245 = v218 - v226;
        let v246 = v121 + v245;
        let v247 = v121 - v245;
        let v248 = v122 + v244;
        let v249 = v122 - v244;
        let v250 = v224 - v225;
        let v251 = v224 + v225;
        let v252 = v147 - v251;
        let v253 = v147 + v251;
        let v254 = v148 + v250;
        let v255 = v148 - v250;
        let v256 = v229 + v222;
        let v257 = v229 - v222;
        let v258 = v142 - v257;
        let v259 = v142 + v257;
        let v260 = v141 + v256;
        let v261 = v141 - v256;
        let v262 = v216 + v223;
        let v263 = v216 - v223;
        let v264 = v145 + v263;
        let v265 = v145 - v263;
        let v266 = v146 - v262;
        let v267 = v146 + v262;
        [v219, v247, v264, v234, v254, v243, v259, v261, v241, v252, v236, v266, v248, v220, v246, v265, v235, v255, v242, v258, v260, v240, v253, v237, v267, v249]
    }
}

/// `N = 27`: 273 ops, 26 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_table`]).
#[inline(always)]
pub unsafe fn dft27<V: Packed, const HALF: bool>(a: [V; 27], k: *const V::Element) -> [V; 27] {
    unsafe {
        let [v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26] = a;
        let v27 = v9 + v18;
        let v28 = v9 - v18;
        let v29 = swap_re_im(v28);
        let v30 = v0 + v27;
        let v31 = v27.nmul_adde(kc::<V, HALF>(k, 0), v0);
        let v32 = v29.mul_adde(kc::<V, HALF>(k, 1), v31);
        let v33 = v29.nmul_adde(kc::<V, HALF>(k, 1), v31);
        let v34 = v12 + v21;
        let v35 = v12 - v21;
        let v36 = swap_re_im(v35);
        let v37 = v3 + v34;
        let v38 = v34.nmul_adde(kc::<V, HALF>(k, 0), v3);
        let v39 = v36.mul_adde(kc::<V, HALF>(k, 1), v38);
        let v40 = v36.nmul_adde(kc::<V, HALF>(k, 1), v38);
        let v41 = swap_re_im(v40);
        let v42 = v41 * kc::<V, HALF>(k, 4);
        let v43 = v40.mul_adde(kc::<V, HALF>(k, 5), v42);
        let v44 = swap_re_im(v39);
        let v45 = v44 * kc::<V, HALF>(k, 2);
        let v46 = v39.mul_adde(kc::<V, HALF>(k, 3), v45);
        let v47 = v15 + v24;
        let v48 = v15 - v24;
        let v49 = swap_re_im(v48);
        let v50 = v6 + v47;
        let v51 = v47.nmul_adde(kc::<V, HALF>(k, 0), v6);
        let v52 = v49.mul_adde(kc::<V, HALF>(k, 1), v51);
        let v53 = v49.nmul_adde(kc::<V, HALF>(k, 1), v51);
        let v54 = swap_re_im(v53);
        let v55 = v54 * kc::<V, HALF>(k, 18);
        let v56 = v53.mul_sube(kc::<V, HALF>(k, 19), v55);
        let v57 = v43 - v56;
        let v58 = v43 + v56;
        let v59 = swap_re_im(v58);
        let v60 = v33 + v57;
        let v61 = v57.nmul_adde(kc::<V, HALF>(k, 0), v33);
        let v62 = v59.mul_adde(kc::<V, HALF>(k, 1), v61);
        let v63 = v59.nmul_adde(kc::<V, HALF>(k, 1), v61);
        let v64 = swap_re_im(v52);
        let v65 = v64 * kc::<V, HALF>(k, 4);
        let v66 = v52.mul_adde(kc::<V, HALF>(k, 5), v65);
        let v67 = v46 + v66;
        let v68 = v46 - v66;
        let v69 = swap_re_im(v68);
        let v70 = v32 + v67;
        let v71 = v67.nmul_adde(kc::<V, HALF>(k, 0), v32);
        let v72 = v69.mul_adde(kc::<V, HALF>(k, 1), v71);
        let v73 = v69.nmul_adde(kc::<V, HALF>(k, 1), v71);
        let v74 = v37 + v50;
        let v75 = v37 - v50;
        let v76 = swap_re_im(v75);
        let v77 = v30 + v74;
        let v78 = v74.nmul_adde(kc::<V, HALF>(k, 0), v30);
        let v79 = v76.mul_adde(kc::<V, HALF>(k, 1), v78);
        let v80 = v76.nmul_adde(kc::<V, HALF>(k, 1), v78);
        let v81 = v10 + v19;
        let v82 = v10 - v19;
        let v83 = swap_re_im(v82);
        let v84 = v1 + v81;
        let v85 = v81.nmul_adde(kc::<V, HALF>(k, 0), v1);
        let v86 = v83.mul_adde(kc::<V, HALF>(k, 1), v85);
        let v87 = v83.nmul_adde(kc::<V, HALF>(k, 1), v85);
        let v88 = swap_re_im(v87);
        let v89 = v88 * kc::<V, HALF>(k, 12);
        let v90 = v87.mul_adde(kc::<V, HALF>(k, 13), v89);
        let v91 = swap_re_im(v86);
        let v92 = v91 * kc::<V, HALF>(k, 6);
        let v93 = v86.mul_adde(kc::<V, HALF>(k, 7), v92);
        let v94 = v13 + v22;
        let v95 = v13 - v22;
        let v96 = swap_re_im(v95);
        let v97 = v4 + v94;
        let v98 = v94.nmul_adde(kc::<V, HALF>(k, 0), v4);
        let v99 = v96.mul_adde(kc::<V, HALF>(k, 1), v98);
        let v100 = v96.nmul_adde(kc::<V, HALF>(k, 1), v98);
        let v101 = swap_re_im(v100);
        let v102 = v101 * kc::<V, HALF>(k, 16);
        let v103 = v100.mul_sube(kc::<V, HALF>(k, 17), v102);
        let v104 = swap_re_im(v99);
        let v105 = v104 * kc::<V, HALF>(k, 8);
        let v106 = v99.mul_adde(kc::<V, HALF>(k, 9), v105);
        let v107 = v16 + v25;
        let v108 = v16 - v25;
        let v109 = swap_re_im(v108);
        let v110 = v7 + v107;
        let v111 = v107.nmul_adde(kc::<V, HALF>(k, 0), v7);
        let v112 = v109.mul_adde(kc::<V, HALF>(k, 1), v111);
        let v113 = v109.nmul_adde(kc::<V, HALF>(k, 1), v111);
        let v114 = swap_re_im(v113);
        let v115 = v114 * kc::<V, HALF>(k, 20);
        let v116 = v113.mul_adde(kc::<V, HALF>(k, 21), v115);
        let v117 = v103 + v116;
        let v118 = v103 - v116;
        let v119 = swap_re_im(v118);
        let v120 = v90 - v117;
        let v121 = v117.mul_adde(kc::<V, HALF>(k, 0), v90);
        let v122 = v119.nmul_adde(kc::<V, HALF>(k, 1), v121);
        let v123 = v119.mul_adde(kc::<V, HALF>(k, 1), v121);
        let v124 = swap_re_im(v123);
        let v125 = v124 * kc::<V, HALF>(k, 4);
        let v126 = v123.mul_adde(kc::<V, HALF>(k, 5), v125);
        let v127 = swap_re_im(v122);
        let v128 = v127 * kc::<V, HALF>(k, 2);
        let v129 = v122.mul_adde(kc::<V, HALF>(k, 3), v128);
        let v130 = swap_re_im(v112);
        let v131 = v130 * kc::<V, HALF>(k, 10);
        let v132 = v112.mul_sube(kc::<V, HALF>(k, 11), v131);
        let v133 = v106 - v132;
        let v134 = v106 + v132;
        let v135 = swap_re_im(v134);
        let v136 = v93 + v133;
        let v137 = v133.nmul_adde(kc::<V, HALF>(k, 0), v93);
        let v138 = v135.mul_adde(kc::<V, HALF>(k, 1), v137);
        let v139 = v135.nmul_adde(kc::<V, HALF>(k, 1), v137);
        let v140 = swap_re_im(v139);
        let v141 = v140 * kc::<V, HALF>(k, 4);
        let v142 = v139.mul_adde(kc::<V, HALF>(k, 5), v141);
        let v143 = swap_re_im(v138);
        let v144 = v143 * kc::<V, HALF>(k, 2);
        let v145 = v138.mul_adde(kc::<V, HALF>(k, 3), v144);
        let v146 = v97 + v110;
        let v147 = v97 - v110;
        let v148 = swap_re_im(v147);
        let v149 = v84 + v146;
        let v150 = v146.nmul_adde(kc::<V, HALF>(k, 0), v84);
        let v151 = v148.mul_adde(kc::<V, HALF>(k, 1), v150);
        let v152 = v148.nmul_adde(kc::<V, HALF>(k, 1), v150);
        let v153 = swap_re_im(v152);
        let v154 = v153 * kc::<V, HALF>(k, 4);
        let v155 = v152.mul_adde(kc::<V, HALF>(k, 5), v154);
        let v156 = swap_re_im(v151);
        let v157 = v156 * kc::<V, HALF>(k, 2);
        let v158 = v151.mul_adde(kc::<V, HALF>(k, 3), v157);
        let v159 = v11 + v20;
        let v160 = v11 - v20;
        let v161 = swap_re_im(v160);
        let v162 = v2 + v159;
        let v163 = v159.nmul_adde(kc::<V, HALF>(k, 0), v2);
        let v164 = v161.mul_adde(kc::<V, HALF>(k, 1), v163);
        let v165 = v161.nmul_adde(kc::<V, HALF>(k, 1), v163);
        let v166 = swap_re_im(v165);
        let v167 = v166 * kc::<V, HALF>(k, 8);
        let v168 = v165.mul_adde(kc::<V, HALF>(k, 9), v167);
        let v169 = swap_re_im(v164);
        let v170 = v169 * kc::<V, HALF>(k, 12);
        let v171 = v164.mul_adde(kc::<V, HALF>(k, 13), v170);
        let v172 = v14 + v23;
        let v173 = v14 - v23;
        let v174 = swap_re_im(v173);
        let v175 = v5 + v172;
        let v176 = v172.nmul_adde(kc::<V, HALF>(k, 0), v5);
        let v177 = v174.mul_adde(kc::<V, HALF>(k, 1), v176);
        let v178 = v174.nmul_adde(kc::<V, HALF>(k, 1), v176);
        let v179 = swap_re_im(v178);
        let v180 = v179 * kc::<V, HALF>(k, 22);
        let v181 = v178.mul_sube(kc::<V, HALF>(k, 23), v180);
        let v182 = swap_re_im(v177);
        let v183 = v182 * kc::<V, HALF>(k, 14);
        let v184 = v177.mul_adde(kc::<V, HALF>(k, 15), v183);
        let v185 = v17 + v26;
        let v186 = v17 - v26;
        let v187 = swap_re_im(v186);
        let v188 = v8 + v185;
        let v189 = v185.nmul_adde(kc::<V, HALF>(k, 0), v8);
        let v190 = v187.mul_adde(kc::<V, HALF>(k, 1), v189);
        let v191 = v187.nmul_adde(kc::<V, HALF>(k, 1), v189);
        let v192 = swap_re_im(v191);
        let v193 = v192 * kc::<V, HALF>(k, 24);
        let v194 = v191.mul_adde(kc::<V, HALF>(k, 25), v193);
        let v195 = v181 + v194;
        let v196 = v181 - v194;
        let v197 = swap_re_im(v196);
        let v198 = v168 - v195;
        let v199 = v195.mul_adde(kc::<V, HALF>(k, 0), v168);
        let v200 = v197.nmul_adde(kc::<V, HALF>(k, 1), v199);
        let v201 = v197.mul_adde(kc::<V, HALF>(k, 1), v199);
        let v202 = swap_re_im(v201);
        let v203 = v202 * kc::<V, HALF>(k, 18);
        let v204 = v201.mul_sube(kc::<V, HALF>(k, 19), v203);
        let v205 = v126 - v204;
        let v206 = v126 + v204;
        let v207 = swap_re_im(v206);
        let v208 = v63 + v205;
        let v209 = v205.nmul_adde(kc::<V, HALF>(k, 0), v63);
        let v210 = v207.mul_adde(kc::<V, HALF>(k, 1), v209);
        let v211 = v207.nmul_adde(kc::<V, HALF>(k, 1), v209);
        let v212 = swap_re_im(v200);
        let v213 = v212 * kc::<V, HALF>(k, 4);
        let v214 = v200.mul_adde(kc::<V, HALF>(k, 5), v213);
        let v215 = v129 + v214;
        let v216 = v129 - v214;
        let v217 = swap_re_im(v216);
        let v218 = v62 + v215;
        let v219 = v215.nmul_adde(kc::<V, HALF>(k, 0), v62);
        let v220 = v217.mul_adde(kc::<V, HALF>(k, 1), v219);
        let v221 = v217.nmul_adde(kc::<V, HALF>(k, 1), v219);
        let v222 = v120 + v198;
        let v223 = v120 - v198;
        let v224 = swap_re_im(v223);
        let v225 = v60 + v222;
        let v226 = v222.nmul_adde(kc::<V, HALF>(k, 0), v60);
        let v227 = v224.mul_adde(kc::<V, HALF>(k, 1), v226);
        let v228 = v224.nmul_adde(kc::<V, HALF>(k, 1), v226);
        let v229 = swap_re_im(v190);
        let v230 = v229 * kc::<V, HALF>(k, 16);
        let v231 = v190.mul_sube(kc::<V, HALF>(k, 17), v230);
        let v232 = v184 - v231;
        let v233 = v184 + v231;
        let v234 = swap_re_im(v233);
        let v235 = v171 + v232;
        let v236 = v232.nmul_adde(kc::<V, HALF>(k, 0), v171);
        let v237 = v234.mul_adde(kc::<V, HALF>(k, 1), v236);
        let v238 = v234.nmul_adde(kc::<V, HALF>(k, 1), v236);
        let v239 = swap_re_im(v238);
        let v240 = v239 * kc::<V, HALF>(k, 18);
        let v241 = v238.mul_sube(kc::<V, HALF>(k, 19), v240);
        let v242 = v142 - v241;
        let v243 = v142 + v241;
        let v244 = swap_re_im(v243);
        let v245 = v73 + v242;
        let v246 = v242.nmul_adde(kc::<V, HALF>(k, 0), v73);
        let v247 = v244.mul_adde(kc::<V, HALF>(k, 1), v246);
        let v248 = v244.nmul_adde(kc::<V, HALF>(k, 1), v246);
        let v249 = swap_re_im(v237);
        let v250 = v249 * kc::<V, HALF>(k, 4);
        let v251 = v237.mul_adde(kc::<V, HALF>(k, 5), v250);
        let v252 = v145 + v251;
        let v253 = v145 - v251;
        let v254 = swap_re_im(v253);
        let v255 = v72 + v252;
        let v256 = v252.nmul_adde(kc::<V, HALF>(k, 0), v72);
        let v257 = v254.mul_adde(kc::<V, HALF>(k, 1), v256);
        let v258 = v254.nmul_adde(kc::<V, HALF>(k, 1), v256);
        let v259 = v136 + v235;
        let v260 = v136 - v235;
        let v261 = swap_re_im(v260);
        let v262 = v70 + v259;
        let v263 = v259.nmul_adde(kc::<V, HALF>(k, 0), v70);
        let v264 = v261.mul_adde(kc::<V, HALF>(k, 1), v263);
        let v265 = v261.nmul_adde(kc::<V, HALF>(k, 1), v263);
        let v266 = v175 + v188;
        let v267 = v175 - v188;
        let v268 = swap_re_im(v267);
        let v269 = v162 + v266;
        let v270 = v266.nmul_adde(kc::<V, HALF>(k, 0), v162);
        let v271 = v268.mul_adde(kc::<V, HALF>(k, 1), v270);
        let v272 = v268.nmul_adde(kc::<V, HALF>(k, 1), v270);
        let v273 = swap_re_im(v272);
        let v274 = v273 * kc::<V, HALF>(k, 18);
        let v275 = v272.mul_sube(kc::<V, HALF>(k, 19), v274);
        let v276 = v155 - v275;
        let v277 = v155 + v275;
        let v278 = swap_re_im(v277);
        let v279 = v80 + v276;
        let v280 = v276.nmul_adde(kc::<V, HALF>(k, 0), v80);
        let v281 = v278.mul_adde(kc::<V, HALF>(k, 1), v280);
        let v282 = v278.nmul_adde(kc::<V, HALF>(k, 1), v280);
        let v283 = swap_re_im(v271);
        let v284 = v283 * kc::<V, HALF>(k, 4);
        let v285 = v271.mul_adde(kc::<V, HALF>(k, 5), v284);
        let v286 = v158 + v285;
        let v287 = v158 - v285;
        let v288 = swap_re_im(v287);
        let v289 = v79 + v286;
        let v290 = v286.nmul_adde(kc::<V, HALF>(k, 0), v79);
        let v291 = v288.mul_adde(kc::<V, HALF>(k, 1), v290);
        let v292 = v288.nmul_adde(kc::<V, HALF>(k, 1), v290);
        let v293 = v149 + v269;
        let v294 = v149 - v269;
        let v295 = swap_re_im(v294);
        let v296 = v77 + v293;
        let v297 = v293.nmul_adde(kc::<V, HALF>(k, 0), v77);
        let v298 = v295.mul_adde(kc::<V, HALF>(k, 1), v297);
        let v299 = v295.nmul_adde(kc::<V, HALF>(k, 1), v297);
        [v296, v262, v225, v289, v255, v218, v279, v245, v208, v298, v264, v227, v291, v257, v220, v281, v247, v210, v299, v265, v228, v292, v258, v221, v282, v248, v211]
    }
}

/// `N = 29`: 476 ops, 28 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_table`]).
#[inline(always)]
pub unsafe fn dft29<V: Packed, const HALF: bool>(a: [V; 29], k: *const V::Element) -> [V; 29] {
    unsafe {
        let [v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28] = a;
        let v29 = v14 + v15;
        let v30 = v14 - v15;
        let v31 = swap_re_im(v30);
        let v32 = v13 + v16;
        let v33 = v13 - v16;
        let v34 = swap_re_im(v33);
        let v35 = v12 + v17;
        let v36 = v12 - v17;
        let v37 = swap_re_im(v36);
        let v38 = v11 + v18;
        let v39 = v11 - v18;
        let v40 = swap_re_im(v39);
        let v41 = v10 + v19;
        let v42 = v10 - v19;
        let v43 = swap_re_im(v42);
        let v44 = v9 + v20;
        let v45 = v9 - v20;
        let v46 = swap_re_im(v45);
        let v47 = v8 + v21;
        let v48 = v8 - v21;
        let v49 = swap_re_im(v48);
        let v50 = v7 + v22;
        let v51 = v7 - v22;
        let v52 = swap_re_im(v51);
        let v53 = v6 + v23;
        let v54 = v6 - v23;
        let v55 = swap_re_im(v54);
        let v56 = v5 + v24;
        let v57 = v5 - v24;
        let v58 = swap_re_im(v57);
        let v59 = v4 + v25;
        let v60 = v4 - v25;
        let v61 = swap_re_im(v60);
        let v62 = v3 + v26;
        let v63 = v3 - v26;
        let v64 = swap_re_im(v63);
        let v65 = v2 + v27;
        let v66 = v2 - v27;
        let v67 = swap_re_im(v66);
        let v68 = v1 + v28;
        let v69 = v1 - v28;
        let v70 = swap_re_im(v69);
        let v71 = v0 + v68;
        let v72 = v65 + v71;
        let v73 = v62 + v72;
        let v74 = v59 + v73;
        let v75 = v56 + v74;
        let v76 = v53 + v75;
        let v77 = v50 + v76;
        let v78 = v47 + v77;
        let v79 = v44 + v78;
        let v80 = v41 + v79;
        let v81 = v38 + v80;
        let v82 = v35 + v81;
        let v83 = v32 + v82;
        let v84 = v29 + v83;
        let v85 = v68.mul_adde(kc::<V, HALF>(k, 0), v0);
        let v86 = v65.mul_adde(kc::<V, HALF>(k, 1), v85);
        let v87 = v62.mul_adde(kc::<V, HALF>(k, 2), v86);
        let v88 = v59.mul_adde(kc::<V, HALF>(k, 3), v87);
        let v89 = v56.mul_adde(kc::<V, HALF>(k, 4), v88);
        let v90 = v53.mul_adde(kc::<V, HALF>(k, 5), v89);
        let v91 = v50.mul_adde(kc::<V, HALF>(k, 6), v90);
        let v92 = v47.nmul_adde(kc::<V, HALF>(k, 7), v91);
        let v93 = v44.nmul_adde(kc::<V, HALF>(k, 8), v92);
        let v94 = v41.nmul_adde(kc::<V, HALF>(k, 9), v93);
        let v95 = v38.nmul_adde(kc::<V, HALF>(k, 10), v94);
        let v96 = v35.nmul_adde(kc::<V, HALF>(k, 11), v95);
        let v97 = v32.nmul_adde(kc::<V, HALF>(k, 12), v96);
        let v98 = v29.nmul_adde(kc::<V, HALF>(k, 13), v97);
        let v99 = v67 * kc::<V, HALF>(k, 14);
        let v100 = v70.mul_adde(kc::<V, HALF>(k, 15), v99);
        let v101 = v64.mul_adde(kc::<V, HALF>(k, 16), v100);
        let v102 = v61.mul_adde(kc::<V, HALF>(k, 17), v101);
        let v103 = v58.mul_adde(kc::<V, HALF>(k, 18), v102);
        let v104 = v55.mul_adde(kc::<V, HALF>(k, 19), v103);
        let v105 = v52.mul_adde(kc::<V, HALF>(k, 20), v104);
        let v106 = v49.mul_adde(kc::<V, HALF>(k, 21), v105);
        let v107 = v46.mul_adde(kc::<V, HALF>(k, 22), v106);
        let v108 = v43.mul_adde(kc::<V, HALF>(k, 23), v107);
        let v109 = v40.mul_adde(kc::<V, HALF>(k, 24), v108);
        let v110 = v37.mul_adde(kc::<V, HALF>(k, 25), v109);
        let v111 = v34.mul_adde(kc::<V, HALF>(k, 26), v110);
        let v112 = v31.mul_adde(kc::<V, HALF>(k, 27), v111);
        let v113 = v98 + v112;
        let v114 = v98 - v112;
        let v115 = v68.mul_adde(kc::<V, HALF>(k, 1), v0);
        let v116 = v65.mul_adde(kc::<V, HALF>(k, 3), v115);
        let v117 = v62.mul_adde(kc::<V, HALF>(k, 5), v116);
        let v118 = v59.nmul_adde(kc::<V, HALF>(k, 7), v117);
        let v119 = v56.nmul_adde(kc::<V, HALF>(k, 9), v118);
        let v120 = v53.nmul_adde(kc::<V, HALF>(k, 11), v119);
        let v121 = v50.nmul_adde(kc::<V, HALF>(k, 13), v120);
        let v122 = v47.nmul_adde(kc::<V, HALF>(k, 12), v121);
        let v123 = v44.nmul_adde(kc::<V, HALF>(k, 10), v122);
        let v124 = v41.nmul_adde(kc::<V, HALF>(k, 8), v123);
        let v125 = v38.mul_adde(kc::<V, HALF>(k, 6), v124);
        let v126 = v35.mul_adde(kc::<V, HALF>(k, 4), v125);
        let v127 = v32.mul_adde(kc::<V, HALF>(k, 2), v126);
        let v128 = v29.mul_adde(kc::<V, HALF>(k, 0), v127);
        let v129 = v67 * kc::<V, HALF>(k, 17);
        let v130 = v70.mul_adde(kc::<V, HALF>(k, 14), v129);
        let v131 = v64.mul_adde(kc::<V, HALF>(k, 19), v130);
        let v132 = v61.mul_adde(kc::<V, HALF>(k, 21), v131);
        let v133 = v58.mul_adde(kc::<V, HALF>(k, 23), v132);
        let v134 = v55.mul_adde(kc::<V, HALF>(k, 25), v133);
        let v135 = v52.mul_adde(kc::<V, HALF>(k, 27), v134);
        let v136 = v49.nmul_adde(kc::<V, HALF>(k, 26), v135);
        let v137 = v46.nmul_adde(kc::<V, HALF>(k, 24), v136);
        let v138 = v43.nmul_adde(kc::<V, HALF>(k, 22), v137);
        let v139 = v40.nmul_adde(kc::<V, HALF>(k, 20), v138);
        let v140 = v37.nmul_adde(kc::<V, HALF>(k, 18), v139);
        let v141 = v34.nmul_adde(kc::<V, HALF>(k, 16), v140);
        let v142 = v31.nmul_adde(kc::<V, HALF>(k, 15), v141);
        let v143 = v128 + v142;
        let v144 = v128 - v142;
        let v145 = v68.mul_adde(kc::<V, HALF>(k, 2), v0);
        let v146 = v65.mul_adde(kc::<V, HALF>(k, 5), v145);
        let v147 = v62.nmul_adde(kc::<V, HALF>(k, 8), v146);
        let v148 = v59.nmul_adde(kc::<V, HALF>(k, 11), v147);
        let v149 = v56.nmul_adde(kc::<V, HALF>(k, 13), v148);
        let v150 = v53.nmul_adde(kc::<V, HALF>(k, 10), v149);
        let v151 = v50.nmul_adde(kc::<V, HALF>(k, 7), v150);
        let v152 = v47.mul_adde(kc::<V, HALF>(k, 4), v151);
        let v153 = v44.mul_adde(kc::<V, HALF>(k, 1), v152);
        let v154 = v41.mul_adde(kc::<V, HALF>(k, 0), v153);
        let v155 = v38.mul_adde(kc::<V, HALF>(k, 3), v154);
        let v156 = v35.mul_adde(kc::<V, HALF>(k, 6), v155);
        let v157 = v32.nmul_adde(kc::<V, HALF>(k, 9), v156);
        let v158 = v29.nmul_adde(kc::<V, HALF>(k, 12), v157);
        let v159 = v67 * kc::<V, HALF>(k, 19);
        let v160 = v70.mul_adde(kc::<V, HALF>(k, 16), v159);
        let v161 = v64.mul_adde(kc::<V, HALF>(k, 22), v160);
        let v162 = v61.mul_adde(kc::<V, HALF>(k, 25), v161);
        let v163 = v58.nmul_adde(kc::<V, HALF>(k, 27), v162);
        let v164 = v55.nmul_adde(kc::<V, HALF>(k, 24), v163);
        let v165 = v52.nmul_adde(kc::<V, HALF>(k, 21), v164);
        let v166 = v49.nmul_adde(kc::<V, HALF>(k, 18), v165);
        let v167 = v46.nmul_adde(kc::<V, HALF>(k, 14), v166);
        let v168 = v43.mul_adde(kc::<V, HALF>(k, 15), v167);
        let v169 = v40.mul_adde(kc::<V, HALF>(k, 17), v168);
        let v170 = v37.mul_adde(kc::<V, HALF>(k, 20), v169);
        let v171 = v34.mul_adde(kc::<V, HALF>(k, 23), v170);
        let v172 = v31.mul_adde(kc::<V, HALF>(k, 26), v171);
        let v173 = v158 + v172;
        let v174 = v158 - v172;
        let v175 = v68.mul_adde(kc::<V, HALF>(k, 3), v0);
        let v176 = v65.nmul_adde(kc::<V, HALF>(k, 7), v175);
        let v177 = v62.nmul_adde(kc::<V, HALF>(k, 11), v176);
        let v178 = v59.nmul_adde(kc::<V, HALF>(k, 12), v177);
        let v179 = v56.nmul_adde(kc::<V, HALF>(k, 8), v178);
        let v180 = v53.mul_adde(kc::<V, HALF>(k, 4), v179);
        let v181 = v50.mul_adde(kc::<V, HALF>(k, 0), v180);
        let v182 = v47.mul_adde(kc::<V, HALF>(k, 2), v181);
        let v183 = v44.mul_adde(kc::<V, HALF>(k, 6), v182);
        let v184 = v41.nmul_adde(kc::<V, HALF>(k, 10), v183);
        let v185 = v38.nmul_adde(kc::<V, HALF>(k, 13), v184);
        let v186 = v35.nmul_adde(kc::<V, HALF>(k, 9), v185);
        let v187 = v32.mul_adde(kc::<V, HALF>(k, 5), v186);
        let v188 = v29.mul_adde(kc::<V, HALF>(k, 1), v187);
        let v189 = v67 * kc::<V, HALF>(k, 21);
        let v190 = v70.mul_adde(kc::<V, HALF>(k, 17), v189);
        let v191 = v64.mul_adde(kc::<V, HALF>(k, 25), v190);
        let v192 = v61.nmul_adde(kc::<V, HALF>(k, 26), v191);
        let v193 = v58.nmul_adde(kc::<V, HALF>(k, 22), v192);
        let v194 = v55.nmul_adde(kc::<V, HALF>(k, 18), v193);
        let v195 = v52.nmul_adde(kc::<V, HALF>(k, 15), v194);
        let v196 = v49.mul_adde(kc::<V, HALF>(k, 16), v195);
        let v197 = v46.mul_adde(kc::<V, HALF>(k, 20), v196);
        let v198 = v43.mul_adde(kc::<V, HALF>(k, 24), v197);
        let v199 = v40.nmul_adde(kc::<V, HALF>(k, 27), v198);
        let v200 = v37.nmul_adde(kc::<V, HALF>(k, 23), v199);
        let v201 = v34.nmul_adde(kc::<V, HALF>(k, 19), v200);
        let v202 = v31.nmul_adde(kc::<V, HALF>(k, 14), v201);
        let v203 = v188 + v202;
        let v204 = v188 - v202;
        let v205 = v68.mul_adde(kc::<V, HALF>(k, 4), v0);
        let v206 = v65.nmul_adde(kc::<V, HALF>(k, 9), v205);
        let v207 = v62.nmul_adde(kc::<V, HALF>(k, 13), v206);
        let v208 = v59.nmul_adde(kc::<V, HALF>(k, 8), v207);
        let v209 = v56.mul_adde(kc::<V, HALF>(k, 3), v208);
        let v210 = v53.mul_adde(kc::<V, HALF>(k, 0), v209);
        let v211 = v50.mul_adde(kc::<V, HALF>(k, 5), v210);
        let v212 = v47.nmul_adde(kc::<V, HALF>(k, 10), v211);
        let v213 = v44.nmul_adde(kc::<V, HALF>(k, 12), v212);
        let v214 = v41.nmul_adde(kc::<V, HALF>(k, 7), v213);
        let v215 = v38.mul_adde(kc::<V, HALF>(k, 2), v214);
        let v216 = v35.mul_adde(kc::<V, HALF>(k, 1), v215);
        let v217 = v32.mul_adde(kc::<V, HALF>(k, 6), v216);
        let v218 = v29.nmul_adde(kc::<V, HALF>(k, 11), v217);
        let v219 = v67 * kc::<V, HALF>(k, 23);
        let v220 = v70.mul_adde(kc::<V, HALF>(k, 18), v219);
        let v221 = v64.nmul_adde(kc::<V, HALF>(k, 27), v220);
        let v222 = v61.nmul_adde(kc::<V, HALF>(k, 22), v221);
        let v223 = v58.nmul_adde(kc::<V, HALF>(k, 17), v222);
        let v224 = v55.mul_adde(kc::<V, HALF>(k, 15), v223);
        let v225 = v52.mul_adde(kc::<V, HALF>(k, 19), v224);
        let v226 = v49.mul_adde(kc::<V, HALF>(k, 24), v225);
        let v227 = v46.nmul_adde(kc::<V, HALF>(k, 26), v226);
        let v228 = v43.nmul_adde(kc::<V, HALF>(k, 21), v227);
        let v229 = v40.nmul_adde(kc::<V, HALF>(k, 16), v228);
        let v230 = v37.mul_adde(kc::<V, HALF>(k, 14), v229);
        let v231 = v34.mul_adde(kc::<V, HALF>(k, 20), v230);
        let v232 = v31.mul_adde(kc::<V, HALF>(k, 25), v231);
        let v233 = v218 + v232;
        let v234 = v218 - v232;
        let v235 = v68.mul_adde(kc::<V, HALF>(k, 5), v0);
        let v236 = v65.nmul_adde(kc::<V, HALF>(k, 11), v235);
        let v237 = v62.nmul_adde(kc::<V, HALF>(k, 10), v236);
        let v238 = v59.mul_adde(kc::<V, HALF>(k, 4), v237);
        let v239 = v56.mul_adde(kc::<V, HALF>(k, 0), v238);
        let v240 = v53.mul_adde(kc::<V, HALF>(k, 6), v239);
        let v241 = v50.nmul_adde(kc::<V, HALF>(k, 12), v240);
        let v242 = v47.nmul_adde(kc::<V, HALF>(k, 9), v241);
        let v243 = v44.mul_adde(kc::<V, HALF>(k, 3), v242);
        let v244 = v41.mul_adde(kc::<V, HALF>(k, 1), v243);
        let v245 = v38.nmul_adde(kc::<V, HALF>(k, 7), v244);
        let v246 = v35.nmul_adde(kc::<V, HALF>(k, 13), v245);
        let v247 = v32.nmul_adde(kc::<V, HALF>(k, 8), v246);
        let v248 = v29.mul_adde(kc::<V, HALF>(k, 2), v247);
        let v249 = v67 * kc::<V, HALF>(k, 25);
        let v250 = v70.mul_adde(kc::<V, HALF>(k, 19), v249);
        let v251 = v64.nmul_adde(kc::<V, HALF>(k, 24), v250);
        let v252 = v61.nmul_adde(kc::<V, HALF>(k, 18), v251);
        let v253 = v58.mul_adde(kc::<V, HALF>(k, 15), v252);
        let v254 = v55.mul_adde(kc::<V, HALF>(k, 20), v253);
        let v255 = v52.mul_adde(kc::<V, HALF>(k, 26), v254);
        let v256 = v49.nmul_adde(kc::<V, HALF>(k, 23), v255);
        let v257 = v46.nmul_adde(kc::<V, HALF>(k, 17), v256);
        let v258 = v43.mul_adde(kc::<V, HALF>(k, 14), v257);
        let v259 = v40.mul_adde(kc::<V, HALF>(k, 21), v258);
        let v260 = v37.mul_adde(kc::<V, HALF>(k, 27), v259);
        let v261 = v34.nmul_adde(kc::<V, HALF>(k, 22), v260);
        let v262 = v31.nmul_adde(kc::<V, HALF>(k, 16), v261);
        let v263 = v248 + v262;
        let v264 = v248 - v262;
        let v265 = v68.mul_adde(kc::<V, HALF>(k, 6), v0);
        let v266 = v65.nmul_adde(kc::<V, HALF>(k, 13), v265);
        let v267 = v62.nmul_adde(kc::<V, HALF>(k, 7), v266);
        let v268 = v59.mul_adde(kc::<V, HALF>(k, 0), v267);
        let v269 = v56.mul_adde(kc::<V, HALF>(k, 5), v268);
        let v270 = v53.nmul_adde(kc::<V, HALF>(k, 12), v269);
        let v271 = v50.nmul_adde(kc::<V, HALF>(k, 8), v270);
        let v272 = v47.mul_adde(kc::<V, HALF>(k, 1), v271);
        let v273 = v44.mul_adde(kc::<V, HALF>(k, 4), v272);
        let v274 = v41.nmul_adde(kc::<V, HALF>(k, 11), v273);
        let v275 = v38.nmul_adde(kc::<V, HALF>(k, 9), v274);
        let v276 = v35.mul_adde(kc::<V, HALF>(k, 2), v275);
        let v277 = v32.mul_adde(kc::<V, HALF>(k, 3), v276);
        let v278 = v29.nmul_adde(kc::<V, HALF>(k, 10), v277);
        let v279 = v67 * kc::<V, HALF>(k, 27);
        let v280 = v70.mul_adde(kc::<V, HALF>(k, 20), v279);
        let v281 = v64.nmul_adde(kc::<V, HALF>(k, 21), v280);
        let v282 = v61.nmul_adde(kc::<V, HALF>(k, 15), v281);
        let v283 = v58.mul_adde(kc::<V, HALF>(k, 19), v282);
        let v284 = v55.mul_adde(kc::<V, HALF>(k, 26), v283);
        let v285 = v52.nmul_adde(kc::<V, HALF>(k, 22), v284);
        let v286 = v49.nmul_adde(kc::<V, HALF>(k, 14), v285);
        let v287 = v46.mul_adde(kc::<V, HALF>(k, 18), v286);
        let v288 = v43.mul_adde(kc::<V, HALF>(k, 25), v287);
        let v289 = v40.nmul_adde(kc::<V, HALF>(k, 23), v288);
        let v290 = v37.nmul_adde(kc::<V, HALF>(k, 16), v289);
        let v291 = v34.mul_adde(kc::<V, HALF>(k, 17), v290);
        let v292 = v31.mul_adde(kc::<V, HALF>(k, 24), v291);
        let v293 = v278 + v292;
        let v294 = v278 - v292;
        let v295 = v68.nmul_adde(kc::<V, HALF>(k, 7), v0);
        let v296 = v65.nmul_adde(kc::<V, HALF>(k, 12), v295);
        let v297 = v62.mul_adde(kc::<V, HALF>(k, 4), v296);
        let v298 = v59.mul_adde(kc::<V, HALF>(k, 2), v297);
        let v299 = v56.nmul_adde(kc::<V, HALF>(k, 10), v298);
        let v300 = v53.nmul_adde(kc::<V, HALF>(k, 9), v299);
        let v301 = v50.mul_adde(kc::<V, HALF>(k, 1), v300);
        let v302 = v47.mul_adde(kc::<V, HALF>(k, 5), v301);
        let v303 = v44.nmul_adde(kc::<V, HALF>(k, 13), v302);
        let v304 = v41.mul_adde(kc::<V, HALF>(k, 6), v303);
        let v305 = v38.mul_adde(kc::<V, HALF>(k, 0), v304);
        let v306 = v35.nmul_adde(kc::<V, HALF>(k, 8), v305);
        let v307 = v32.nmul_adde(kc::<V, HALF>(k, 11), v306);
        let v308 = v29.mul_adde(kc::<V, HALF>(k, 3), v307);
        let v309 = v67 * kc::<V, HALF>(k, 26);
        let v310 = v70.mul_sube(kc::<V, HALF>(k, 21), v309);
        let v311 = v64.nmul_adde(kc::<V, HALF>(k, 18), v310);
        let v312 = v61.mul_adde(kc::<V, HALF>(k, 16), v311);
        let v313 = v58.mul_adde(kc::<V, HALF>(k, 24), v312);
        let v314 = v55.nmul_adde(kc::<V, HALF>(k, 23), v313);
        let v315 = v52.nmul_adde(kc::<V, HALF>(k, 14), v314);
        let v316 = v49.mul_adde(kc::<V, HALF>(k, 19), v315);
        let v317 = v46.mul_adde(kc::<V, HALF>(k, 27), v316);
        let v318 = v43.nmul_adde(kc::<V, HALF>(k, 20), v317);
        let v319 = v40.mul_adde(kc::<V, HALF>(k, 15), v318);
        let v320 = v37.mul_adde(kc::<V, HALF>(k, 22), v319);
        let v321 = v34.nmul_adde(kc::<V, HALF>(k, 25), v320);
        let v322 = v31.nmul_adde(kc::<V, HALF>(k, 17), v321);
        let v323 = v308 + v322;
        let v324 = v308 - v322;
        let v325 = v68.nmul_adde(kc::<V, HALF>(k, 8), v0);
        let v326 = v65.nmul_adde(kc::<V, HALF>(k, 10), v325);
        let v327 = v62.mul_adde(kc::<V, HALF>(k, 1), v326);
        let v328 = v59.mul_adde(kc::<V, HALF>(k, 6), v327);
        let v329 = v56.nmul_adde(kc::<V, HALF>(k, 12), v328);
        let v330 = v53.mul_adde(kc::<V, HALF>(k, 3), v329);
        let v331 = v50.mul_adde(kc::<V, HALF>(k, 4), v330);
        let v332 = v47.nmul_adde(kc::<V, HALF>(k, 13), v331);
        let v333 = v44.mul_adde(kc::<V, HALF>(k, 5), v332);
        let v334 = v41.mul_adde(kc::<V, HALF>(k, 2), v333);
        let v335 = v38.nmul_adde(kc::<V, HALF>(k, 11), v334);
        let v336 = v35.nmul_adde(kc::<V, HALF>(k, 7), v335);
        let v337 = v32.mul_adde(kc::<V, HALF>(k, 0), v336);
        let v338 = v29.nmul_adde(kc::<V, HALF>(k, 9), v337);
        let v339 = v67 * kc::<V, HALF>(k, 24);
        let v340 = v70.mul_sube(kc::<V, HALF>(k, 22), v339);
        let v341 = v64.nmul_adde(kc::<V, HALF>(k, 14), v340);
        let v342 = v61.mul_adde(kc::<V, HALF>(k, 20), v341);
        let v343 = v58.nmul_adde(kc::<V, HALF>(k, 26), v342);
        let v344 = v55.nmul_adde(kc::<V, HALF>(k, 17), v343);
        let v345 = v52.mul_adde(kc::<V, HALF>(k, 18), v344);
        let v346 = v49.mul_adde(kc::<V, HALF>(k, 27), v345);
        let v347 = v46.nmul_adde(kc::<V, HALF>(k, 19), v346);
        let v348 = v43.mul_adde(kc::<V, HALF>(k, 16), v347);
        let v349 = v40.mul_adde(kc::<V, HALF>(k, 25), v348);
        let v350 = v37.nmul_adde(kc::<V, HALF>(k, 21), v349);
        let v351 = v34.mul_adde(kc::<V, HALF>(k, 15), v350);
        let v352 = v31.mul_adde(kc::<V, HALF>(k, 23), v351);
        let v353 = v338 + v352;
        let v354 = v338 - v352;
        let v355 = v68.nmul_adde(kc::<V, HALF>(k, 9), v0);
        let v356 = v65.nmul_adde(kc::<V, HALF>(k, 8), v355);
        let v357 = v62.mul_adde(kc::<V, HALF>(k, 0), v356);
        let v358 = v59.nmul_adde(kc::<V, HALF>(k, 10), v357);
        let v359 = v56.nmul_adde(kc::<V, HALF>(k, 7), v358);
        let v360 = v53.mul_adde(kc::<V, HALF>(k, 1), v359);
        let v361 = v50.nmul_adde(kc::<V, HALF>(k, 11), v360);
        let v362 = v47.mul_adde(kc::<V, HALF>(k, 6), v361);
        let v363 = v44.mul_adde(kc::<V, HALF>(k, 2), v362);
        let v364 = v41.nmul_adde(kc::<V, HALF>(k, 12), v363);
        let v365 = v38.mul_adde(kc::<V, HALF>(k, 5), v364);
        let v366 = v35.mul_adde(kc::<V, HALF>(k, 3), v365);
        let v367 = v32.nmul_adde(kc::<V, HALF>(k, 13), v366);
        let v368 = v29.mul_adde(kc::<V, HALF>(k, 4), v367);
        let v369 = v67 * kc::<V, HALF>(k, 22);
        let v370 = v70.mul_sube(kc::<V, HALF>(k, 23), v369);
        let v371 = v64.mul_adde(kc::<V, HALF>(k, 15), v370);
        let v372 = v61.mul_adde(kc::<V, HALF>(k, 24), v371);
        let v373 = v58.nmul_adde(kc::<V, HALF>(k, 21), v372);
        let v374 = v55.mul_adde(kc::<V, HALF>(k, 14), v373);
        let v375 = v52.mul_adde(kc::<V, HALF>(k, 25), v374);
        let v376 = v49.nmul_adde(kc::<V, HALF>(k, 20), v375);
        let v377 = v46.mul_adde(kc::<V, HALF>(k, 16), v376);
        let v378 = v43.mul_adde(kc::<V, HALF>(k, 26), v377);
        let v379 = v40.nmul_adde(kc::<V, HALF>(k, 19), v378);
        let v380 = v37.mul_adde(kc::<V, HALF>(k, 17), v379);
        let v381 = v34.mul_adde(kc::<V, HALF>(k, 27), v380);
        let v382 = v31.nmul_adde(kc::<V, HALF>(k, 18), v381);
        let v383 = v368 + v382;
        let v384 = v368 - v382;
        let v385 = v68.nmul_adde(kc::<V, HALF>(k, 10), v0);
        let v386 = v65.mul_adde(kc::<V, HALF>(k, 6), v385);
        let v387 = v62.mul_adde(kc::<V, HALF>(k, 3), v386);
        let v388 = v59.nmul_adde(kc::<V, HALF>(k, 13), v387);
        let v389 = v56.mul_adde(kc::<V, HALF>(k, 2), v388);
        let v390 = v53.nmul_adde(kc::<V, HALF>(k, 7), v389);
        let v391 = v50.nmul_adde(kc::<V, HALF>(k, 9), v390);
        let v392 = v47.mul_adde(kc::<V, HALF>(k, 0), v391);
        let v393 = v44.nmul_adde(kc::<V, HALF>(k, 11), v392);
        let v394 = v41.mul_adde(kc::<V, HALF>(k, 5), v393);
        let v395 = v38.mul_adde(kc::<V, HALF>(k, 4), v394);
        let v396 = v35.nmul_adde(kc::<V, HALF>(k, 12), v395);
        let v397 = v32.mul_adde(kc::<V, HALF>(k, 1), v396);
        let v398 = v29.nmul_adde(kc::<V, HALF>(k, 8), v397);
        let v399 = v67 * kc::<V, HALF>(k, 20);
        let v400 = v70.mul_sube(kc::<V, HALF>(k, 24), v399);
        let v401 = v64.mul_adde(kc::<V, HALF>(k, 17), v400);
        let v402 = v61.nmul_adde(kc::<V, HALF>(k, 27), v401);
        let v403 = v58.nmul_adde(kc::<V, HALF>(k, 16), v402);
        let v404 = v55.mul_adde(kc::<V, HALF>(k, 21), v403);
        let v405 = v52.nmul_adde(kc::<V, HALF>(k, 23), v404);
        let v406 = v49.mul_adde(kc::<V, HALF>(k, 15), v405);
        let v407 = v46.mul_adde(kc::<V, HALF>(k, 25), v406);
        let v408 = v43.nmul_adde(kc::<V, HALF>(k, 19), v407);
        let v409 = v40.mul_adde(kc::<V, HALF>(k, 18), v408);
        let v410 = v37.nmul_adde(kc::<V, HALF>(k, 26), v409);
        let v411 = v34.nmul_adde(kc::<V, HALF>(k, 14), v410);
        let v412 = v31.mul_adde(kc::<V, HALF>(k, 22), v411);
        let v413 = v398 + v412;
        let v414 = v398 - v412;
        let v415 = v68.nmul_adde(kc::<V, HALF>(k, 11), v0);
        let v416 = v65.mul_adde(kc::<V, HALF>(k, 4), v415);
        let v417 = v62.mul_adde(kc::<V, HALF>(k, 6), v416);
        let v418 = v59.nmul_adde(kc::<V, HALF>(k, 9), v417);
        let v419 = v56.mul_adde(kc::<V, HALF>(k, 1), v418);
        let v420 = v53.nmul_adde(kc::<V, HALF>(k, 13), v419);
        let v421 = v50.mul_adde(kc::<V, HALF>(k, 2), v420);
        let v422 = v47.nmul_adde(kc::<V, HALF>(k, 8), v421);
        let v423 = v44.nmul_adde(kc::<V, HALF>(k, 7), v422);
        let v424 = v41.mul_adde(kc::<V, HALF>(k, 3), v423);
        let v425 = v38.nmul_adde(kc::<V, HALF>(k, 12), v424);
        let v426 = v35.mul_adde(kc::<V, HALF>(k, 0), v425);
        let v427 = v32.nmul_adde(kc::<V, HALF>(k, 10), v426);
        let v428 = v29.mul_adde(kc::<V, HALF>(k, 5), v427);
        let v429 = v67 * kc::<V, HALF>(k, 18);
        let v430 = v70.mul_sube(kc::<V, HALF>(k, 25), v429);
        let v431 = v64.mul_adde(kc::<V, HALF>(k, 20), v430);
        let v432 = v61.nmul_adde(kc::<V, HALF>(k, 23), v431);
        let v433 = v58.mul_adde(kc::<V, HALF>(k, 14), v432);
        let v434 = v55.mul_adde(kc::<V, HALF>(k, 27), v433);
        let v435 = v52.nmul_adde(kc::<V, HALF>(k, 16), v434);
        let v436 = v49.mul_adde(kc::<V, HALF>(k, 22), v435);
        let v437 = v46.nmul_adde(kc::<V, HALF>(k, 21), v436);
        let v438 = v43.mul_adde(kc::<V, HALF>(k, 17), v437);
        let v439 = v40.nmul_adde(kc::<V, HALF>(k, 26), v438);
        let v440 = v37.nmul_adde(kc::<V, HALF>(k, 15), v439);
        let v441 = v34.mul_adde(kc::<V, HALF>(k, 24), v440);
        let v442 = v31.nmul_adde(kc::<V, HALF>(k, 19), v441);
        let v443 = v428 + v442;
        let v444 = v428 - v442;
        let v445 = v68.nmul_adde(kc::<V, HALF>(k, 12), v0);
        let v446 = v65.mul_adde(kc::<V, HALF>(k, 2), v445);
        let v447 = v62.nmul_adde(kc::<V, HALF>(k, 9), v446);
        let v448 = v59.mul_adde(kc::<V, HALF>(k, 5), v447);
        let v449 = v56.mul_adde(kc::<V, HALF>(k, 6), v448);
        let v450 = v53.nmul_adde(kc::<V, HALF>(k, 8), v449);
        let v451 = v50.mul_adde(kc::<V, HALF>(k, 3), v450);
        let v452 = v47.nmul_adde(kc::<V, HALF>(k, 11), v451);
        let v453 = v44.mul_adde(kc::<V, HALF>(k, 0), v452);
        let v454 = v41.nmul_adde(kc::<V, HALF>(k, 13), v453);
        let v455 = v38.mul_adde(kc::<V, HALF>(k, 1), v454);
        let v456 = v35.nmul_adde(kc::<V, HALF>(k, 10), v455);
        let v457 = v32.mul_adde(kc::<V, HALF>(k, 4), v456);
        let v458 = v29.nmul_adde(kc::<V, HALF>(k, 7), v457);
        let v459 = v67 * kc::<V, HALF>(k, 16);
        let v460 = v70.mul_sube(kc::<V, HALF>(k, 26), v459);
        let v461 = v64.mul_adde(kc::<V, HALF>(k, 23), v460);
        let v462 = v61.nmul_adde(kc::<V, HALF>(k, 19), v461);
        let v463 = v58.mul_adde(kc::<V, HALF>(k, 20), v462);
        let v464 = v55.nmul_adde(kc::<V, HALF>(k, 22), v463);
        let v465 = v52.mul_adde(kc::<V, HALF>(k, 17), v464);
        let v466 = v49.nmul_adde(kc::<V, HALF>(k, 25), v465);
        let v467 = v46.mul_adde(kc::<V, HALF>(k, 15), v466);
        let v468 = v43.mul_adde(kc::<V, HALF>(k, 27), v467);
        let v469 = v40.nmul_adde(kc::<V, HALF>(k, 14), v468);
        let v470 = v37.mul_adde(kc::<V, HALF>(k, 24), v469);
        let v471 = v34.nmul_adde(kc::<V, HALF>(k, 18), v470);
        let v472 = v31.mul_adde(kc::<V, HALF>(k, 21), v471);
        let v473 = v458 + v472;
        let v474 = v458 - v472;
        let v475 = v68.nmul_adde(kc::<V, HALF>(k, 13), v0);
        let v476 = v65.mul_adde(kc::<V, HALF>(k, 0), v475);
        let v477 = v62.nmul_adde(kc::<V, HALF>(k, 12), v476);
        let v478 = v59.mul_adde(kc::<V, HALF>(k, 1), v477);
        let v479 = v56.nmul_adde(kc::<V, HALF>(k, 11), v478);
        let v480 = v53.mul_adde(kc::<V, HALF>(k, 2), v479);
        let v481 = v50.nmul_adde(kc::<V, HALF>(k, 10), v480);
        let v482 = v47.mul_adde(kc::<V, HALF>(k, 3), v481);
        let v483 = v44.nmul_adde(kc::<V, HALF>(k, 9), v482);
        let v484 = v41.mul_adde(kc::<V, HALF>(k, 4), v483);
        let v485 = v38.nmul_adde(kc::<V, HALF>(k, 8), v484);
        let v486 = v35.mul_adde(kc::<V, HALF>(k, 5), v485);
        let v487 = v32.nmul_adde(kc::<V, HALF>(k, 7), v486);
        let v488 = v29.mul_adde(kc::<V, HALF>(k, 6), v487);
        let v489 = v67 * kc::<V, HALF>(k, 15);
        let v490 = v70.mul_sube(kc::<V, HALF>(k, 27), v489);
        let v491 = v64.mul_adde(kc::<V, HALF>(k, 26), v490);
        let v492 = v61.nmul_adde(kc::<V, HALF>(k, 14), v491);
        let v493 = v58.mul_adde(kc::<V, HALF>(k, 25), v492);
        let v494 = v55.nmul_adde(kc::<V, HALF>(k, 16), v493);
        let v495 = v52.mul_adde(kc::<V, HALF>(k, 24), v494);
        let v496 = v49.nmul_adde(kc::<V, HALF>(k, 17), v495);
        let v497 = v46.mul_adde(kc::<V, HALF>(k, 23), v496);
        let v498 = v43.nmul_adde(kc::<V, HALF>(k, 18), v497);
        let v499 = v40.mul_adde(kc::<V, HALF>(k, 22), v498);
        let v500 = v37.nmul_adde(kc::<V, HALF>(k, 19), v499);
        let v501 = v34.mul_adde(kc::<V, HALF>(k, 21), v500);
        let v502 = v31.nmul_adde(kc::<V, HALF>(k, 20), v501);
        let v503 = v488 + v502;
        let v504 = v488 - v502;
        [v84, v113, v143, v173, v203, v233, v263, v293, v323, v353, v383, v413, v443, v473, v503, v504, v474, v444, v414, v384, v354, v324, v294, v264, v234, v204, v174, v144, v114]
    }
}

/// `N = 31`: 540 ops, 30 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_table`]).
#[inline(always)]
pub unsafe fn dft31<V: Packed, const HALF: bool>(a: [V; 31], k: *const V::Element) -> [V; 31] {
    unsafe {
        let [v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30] = a;
        let v31 = v15 + v16;
        let v32 = v15 - v16;
        let v33 = swap_re_im(v32);
        let v34 = v14 + v17;
        let v35 = v14 - v17;
        let v36 = swap_re_im(v35);
        let v37 = v13 + v18;
        let v38 = v13 - v18;
        let v39 = swap_re_im(v38);
        let v40 = v12 + v19;
        let v41 = v12 - v19;
        let v42 = swap_re_im(v41);
        let v43 = v11 + v20;
        let v44 = v11 - v20;
        let v45 = swap_re_im(v44);
        let v46 = v10 + v21;
        let v47 = v10 - v21;
        let v48 = swap_re_im(v47);
        let v49 = v9 + v22;
        let v50 = v9 - v22;
        let v51 = swap_re_im(v50);
        let v52 = v8 + v23;
        let v53 = v8 - v23;
        let v54 = swap_re_im(v53);
        let v55 = v7 + v24;
        let v56 = v7 - v24;
        let v57 = swap_re_im(v56);
        let v58 = v6 + v25;
        let v59 = v6 - v25;
        let v60 = swap_re_im(v59);
        let v61 = v5 + v26;
        let v62 = v5 - v26;
        let v63 = swap_re_im(v62);
        let v64 = v4 + v27;
        let v65 = v4 - v27;
        let v66 = swap_re_im(v65);
        let v67 = v3 + v28;
        let v68 = v3 - v28;
        let v69 = swap_re_im(v68);
        let v70 = v2 + v29;
        let v71 = v2 - v29;
        let v72 = swap_re_im(v71);
        let v73 = v1 + v30;
        let v74 = v1 - v30;
        let v75 = swap_re_im(v74);
        let v76 = v0 + v73;
        let v77 = v70 + v76;
        let v78 = v67 + v77;
        let v79 = v64 + v78;
        let v80 = v61 + v79;
        let v81 = v58 + v80;
        let v82 = v55 + v81;
        let v83 = v52 + v82;
        let v84 = v49 + v83;
        let v85 = v46 + v84;
        let v86 = v43 + v85;
        let v87 = v40 + v86;
        let v88 = v37 + v87;
        let v89 = v34 + v88;
        let v90 = v31 + v89;
        let v91 = v73.mul_adde(kc::<V, HALF>(k, 0), v0);
        let v92 = v70.mul_adde(kc::<V, HALF>(k, 1), v91);
        let v93 = v67.mul_adde(kc::<V, HALF>(k, 2), v92);
        let v94 = v64.mul_adde(kc::<V, HALF>(k, 3), v93);
        let v95 = v61.mul_adde(kc::<V, HALF>(k, 4), v94);
        let v96 = v58.mul_adde(kc::<V, HALF>(k, 5), v95);
        let v97 = v55.mul_adde(kc::<V, HALF>(k, 6), v96);
        let v98 = v52.nmul_adde(kc::<V, HALF>(k, 7), v97);
        let v99 = v49.nmul_adde(kc::<V, HALF>(k, 8), v98);
        let v100 = v46.nmul_adde(kc::<V, HALF>(k, 9), v99);
        let v101 = v43.nmul_adde(kc::<V, HALF>(k, 10), v100);
        let v102 = v40.nmul_adde(kc::<V, HALF>(k, 11), v101);
        let v103 = v37.nmul_adde(kc::<V, HALF>(k, 12), v102);
        let v104 = v34.nmul_adde(kc::<V, HALF>(k, 13), v103);
        let v105 = v31.nmul_adde(kc::<V, HALF>(k, 14), v104);
        let v106 = v72 * kc::<V, HALF>(k, 15);
        let v107 = v75.mul_adde(kc::<V, HALF>(k, 16), v106);
        let v108 = v69.mul_adde(kc::<V, HALF>(k, 17), v107);
        let v109 = v66.mul_adde(kc::<V, HALF>(k, 18), v108);
        let v110 = v63.mul_adde(kc::<V, HALF>(k, 19), v109);
        let v111 = v60.mul_adde(kc::<V, HALF>(k, 20), v110);
        let v112 = v57.mul_adde(kc::<V, HALF>(k, 21), v111);
        let v113 = v54.mul_adde(kc::<V, HALF>(k, 22), v112);
        let v114 = v51.mul_adde(kc::<V, HALF>(k, 23), v113);
        let v115 = v48.mul_adde(kc::<V, HALF>(k, 24), v114);
        let v116 = v45.mul_adde(kc::<V, HALF>(k, 25), v115);
        let v117 = v42.mul_adde(kc::<V, HALF>(k, 26), v116);
        let v118 = v39.mul_adde(kc::<V, HALF>(k, 27), v117);
        let v119 = v36.mul_adde(kc::<V, HALF>(k, 28), v118);
        let v120 = v33.mul_adde(kc::<V, HALF>(k, 29), v119);
        let v121 = v105 + v120;
        let v122 = v105 - v120;
        let v123 = v73.mul_adde(kc::<V, HALF>(k, 1), v0);
        let v124 = v70.mul_adde(kc::<V, HALF>(k, 3), v123);
        let v125 = v67.mul_adde(kc::<V, HALF>(k, 5), v124);
        let v126 = v64.nmul_adde(kc::<V, HALF>(k, 7), v125);
        let v127 = v61.nmul_adde(kc::<V, HALF>(k, 9), v126);
        let v128 = v58.nmul_adde(kc::<V, HALF>(k, 11), v127);
        let v129 = v55.nmul_adde(kc::<V, HALF>(k, 13), v128);
        let v130 = v52.nmul_adde(kc::<V, HALF>(k, 14), v129);
        let v131 = v49.nmul_adde(kc::<V, HALF>(k, 12), v130);
        let v132 = v46.nmul_adde(kc::<V, HALF>(k, 10), v131);
        let v133 = v43.nmul_adde(kc::<V, HALF>(k, 8), v132);
        let v134 = v40.mul_adde(kc::<V, HALF>(k, 6), v133);
        let v135 = v37.mul_adde(kc::<V, HALF>(k, 4), v134);
        let v136 = v34.mul_adde(kc::<V, HALF>(k, 2), v135);
        let v137 = v31.mul_adde(kc::<V, HALF>(k, 0), v136);
        let v138 = v72 * kc::<V, HALF>(k, 18);
        let v139 = v75.mul_adde(kc::<V, HALF>(k, 15), v138);
        let v140 = v69.mul_adde(kc::<V, HALF>(k, 20), v139);
        let v141 = v66.mul_adde(kc::<V, HALF>(k, 22), v140);
        let v142 = v63.mul_adde(kc::<V, HALF>(k, 24), v141);
        let v143 = v60.mul_adde(kc::<V, HALF>(k, 26), v142);
        let v144 = v57.mul_adde(kc::<V, HALF>(k, 28), v143);
        let v145 = v54.nmul_adde(kc::<V, HALF>(k, 29), v144);
        let v146 = v51.nmul_adde(kc::<V, HALF>(k, 27), v145);
        let v147 = v48.nmul_adde(kc::<V, HALF>(k, 25), v146);
        let v148 = v45.nmul_adde(kc::<V, HALF>(k, 23), v147);
        let v149 = v42.nmul_adde(kc::<V, HALF>(k, 21), v148);
        let v150 = v39.nmul_adde(kc::<V, HALF>(k, 19), v149);
        let v151 = v36.nmul_adde(kc::<V, HALF>(k, 17), v150);
        let v152 = v33.nmul_adde(kc::<V, HALF>(k, 16), v151);
        let v153 = v137 + v152;
        let v154 = v137 - v152;
        let v155 = v73.mul_adde(kc::<V, HALF>(k, 2), v0);
        let v156 = v70.mul_adde(kc::<V, HALF>(k, 5), v155);
        let v157 = v67.nmul_adde(kc::<V, HALF>(k, 8), v156);
        let v158 = v64.nmul_adde(kc::<V, HALF>(k, 11), v157);
        let v159 = v61.nmul_adde(kc::<V, HALF>(k, 14), v158);
        let v160 = v58.nmul_adde(kc::<V, HALF>(k, 12), v159);
        let v161 = v55.nmul_adde(kc::<V, HALF>(k, 9), v160);
        let v162 = v52.mul_adde(kc::<V, HALF>(k, 6), v161);
        let v163 = v49.mul_adde(kc::<V, HALF>(k, 3), v162);
        let v164 = v46.mul_adde(kc::<V, HALF>(k, 0), v163);
        let v165 = v43.mul_adde(kc::<V, HALF>(k, 1), v164);
        let v166 = v40.mul_adde(kc::<V, HALF>(k, 4), v165);
        let v167 = v37.nmul_adde(kc::<V, HALF>(k, 7), v166);
        let v168 = v34.nmul_adde(kc::<V, HALF>(k, 10), v167);
        let v169 = v31.nmul_adde(kc::<V, HALF>(k, 13), v168);
        let v170 = v72 * kc::<V, HALF>(k, 20);
        let v171 = v75.mul_adde(kc::<V, HALF>(k, 17), v170);
        let v172 = v69.mul_adde(kc::<V, HALF>(k, 23), v171);
        let v173 = v66.mul_adde(kc::<V, HALF>(k, 26), v172);
        let v174 = v63.mul_adde(kc::<V, HALF>(k, 29), v173);
        let v175 = v60.nmul_adde(kc::<V, HALF>(k, 27), v174);
        let v176 = v57.nmul_adde(kc::<V, HALF>(k, 24), v175);
        let v177 = v54.nmul_adde(kc::<V, HALF>(k, 21), v176);
        let v178 = v51.nmul_adde(kc::<V, HALF>(k, 18), v177);
        let v179 = v48.nmul_adde(kc::<V, HALF>(k, 16), v178);
        let v180 = v45.mul_adde(kc::<V, HALF>(k, 15), v179);
        let v181 = v42.mul_adde(kc::<V, HALF>(k, 19), v180);
        let v182 = v39.mul_adde(kc::<V, HALF>(k, 22), v181);
        let v183 = v36.mul_adde(kc::<V, HALF>(k, 25), v182);
        let v184 = v33.mul_adde(kc::<V, HALF>(k, 28), v183);
        let v185 = v169 + v184;
        let v186 = v169 - v184;
        let v187 = v73.mul_adde(kc::<V, HALF>(k, 3), v0);
        let v188 = v70.nmul_adde(kc::<V, HALF>(k, 7), v187);
        let v189 = v67.nmul_adde(kc::<V, HALF>(k, 11), v188);
        let v190 = v64.nmul_adde(kc::<V, HALF>(k, 14), v189);
        let v191 = v61.nmul_adde(kc::<V, HALF>(k, 10), v190);
        let v192 = v58.mul_adde(kc::<V, HALF>(k, 6), v191);
        let v193 = v55.mul_adde(kc::<V, HALF>(k, 2), v192);
        let v194 = v52.mul_adde(kc::<V, HALF>(k, 0), v193);
        let v195 = v49.mul_adde(kc::<V, HALF>(k, 4), v194);
        let v196 = v46.nmul_adde(kc::<V, HALF>(k, 8), v195);
        let v197 = v43.nmul_adde(kc::<V, HALF>(k, 12), v196);
        let v198 = v40.nmul_adde(kc::<V, HALF>(k, 13), v197);
        let v199 = v37.nmul_adde(kc::<V, HALF>(k, 9), v198);
        let v200 = v34.mul_adde(kc::<V, HALF>(k, 5), v199);
        let v201 = v31.mul_adde(kc::<V, HALF>(k, 1), v200);
        let v202 = v72 * kc::<V, HALF>(k, 22);
        let v203 = v75.mul_adde(kc::<V, HALF>(k, 18), v202);
        let v204 = v69.mul_adde(kc::<V, HALF>(k, 26), v203);
        let v205 = v66.nmul_adde(kc::<V, HALF>(k, 29), v204);
        let v206 = v63.nmul_adde(kc::<V, HALF>(k, 25), v205);
        let v207 = v60.nmul_adde(kc::<V, HALF>(k, 21), v206);
        let v208 = v57.nmul_adde(kc::<V, HALF>(k, 17), v207);
        let v209 = v54.mul_adde(kc::<V, HALF>(k, 16), v208);
        let v210 = v51.mul_adde(kc::<V, HALF>(k, 19), v209);
        let v211 = v48.mul_adde(kc::<V, HALF>(k, 23), v210);
        let v212 = v45.mul_adde(kc::<V, HALF>(k, 27), v211);
        let v213 = v42.nmul_adde(kc::<V, HALF>(k, 28), v212);
        let v214 = v39.nmul_adde(kc::<V, HALF>(k, 24), v213);
        let v215 = v36.nmul_adde(kc::<V, HALF>(k, 20), v214);
        let v216 = v33.nmul_adde(kc::<V, HALF>(k, 15), v215);
        let v217 = v201 + v216;
        let v218 = v201 - v216;
        let v219 = v73.mul_adde(kc::<V, HALF>(k, 4), v0);
        let v220 = v70.nmul_adde(kc::<V, HALF>(k, 9), v219);
        let v221 = v67.nmul_adde(kc::<V, HALF>(k, 14), v220);
        let v222 = v64.nmul_adde(kc::<V, HALF>(k, 10), v221);
        let v223 = v61.mul_adde(kc::<V, HALF>(k, 5), v222);
        let v224 = v58.mul_adde(kc::<V, HALF>(k, 0), v223);
        let v225 = v55.mul_adde(kc::<V, HALF>(k, 3), v224);
        let v226 = v52.nmul_adde(kc::<V, HALF>(k, 8), v225);
        let v227 = v49.nmul_adde(kc::<V, HALF>(k, 13), v226);
        let v228 = v46.nmul_adde(kc::<V, HALF>(k, 11), v227);
        let v229 = v43.mul_adde(kc::<V, HALF>(k, 6), v228);
        let v230 = v40.mul_adde(kc::<V, HALF>(k, 1), v229);
        let v231 = v37.mul_adde(kc::<V, HALF>(k, 2), v230);
        let v232 = v34.nmul_adde(kc::<V, HALF>(k, 7), v231);
        let v233 = v31.nmul_adde(kc::<V, HALF>(k, 12), v232);
        let v234 = v72 * kc::<V, HALF>(k, 24);
        let v235 = v75.mul_adde(kc::<V, HALF>(k, 19), v234);
        let v236 = v69.mul_adde(kc::<V, HALF>(k, 29), v235);
        let v237 = v66.nmul_adde(kc::<V, HALF>(k, 25), v236);
        let v238 = v63.nmul_adde(kc::<V, HALF>(k, 20), v237);
        let v239 = v60.nmul_adde(kc::<V, HALF>(k, 16), v238);
        let v240 = v57.mul_adde(kc::<V, HALF>(k, 18), v239);
        let v241 = v54.mul_adde(kc::<V, HALF>(k, 23), v240);
        let v242 = v51.mul_adde(kc::<V, HALF>(k, 28), v241);
        let v243 = v48.nmul_adde(kc::<V, HALF>(k, 26), v242);
        let v244 = v45.nmul_adde(kc::<V, HALF>(k, 21), v243);
        let v245 = v42.nmul_adde(kc::<V, HALF>(k, 15), v244);
        let v246 = v39.mul_adde(kc::<V, HALF>(k, 17), v245);
        let v247 = v36.mul_adde(kc::<V, HALF>(k, 22), v246);
        let v248 = v33.mul_adde(kc::<V, HALF>(k, 27), v247);
        let v249 = v233 + v248;
        let v250 = v233 - v248;
        let v251 = v73.mul_adde(kc::<V, HALF>(k, 5), v0);
        let v252 = v70.nmul_adde(kc::<V, HALF>(k, 11), v251);
        let v253 = v67.nmul_adde(kc::<V, HALF>(k, 12), v252);
        let v254 = v64.mul_adde(kc::<V, HALF>(k, 6), v253);
        let v255 = v61.mul_adde(kc::<V, HALF>(k, 0), v254);
        let v256 = v58.mul_adde(kc::<V, HALF>(k, 4), v255);
        let v257 = v55.nmul_adde(kc::<V, HALF>(k, 10), v256);
        let v258 = v52.nmul_adde(kc::<V, HALF>(k, 13), v257);
        let v259 = v49.nmul_adde(kc::<V, HALF>(k, 7), v258);
        let v260 = v46.mul_adde(kc::<V, HALF>(k, 1), v259);
        let v261 = v43.mul_adde(kc::<V, HALF>(k, 3), v260);
        let v262 = v40.nmul_adde(kc::<V, HALF>(k, 9), v261);
        let v263 = v37.nmul_adde(kc::<V, HALF>(k, 14), v262);
        let v264 = v34.nmul_adde(kc::<V, HALF>(k, 8), v263);
        let v265 = v31.mul_adde(kc::<V, HALF>(k, 2), v264);
        let v266 = v72 * kc::<V, HALF>(k, 26);
        let v267 = v75.mul_adde(kc::<V, HALF>(k, 20), v266);
        let v268 = v69.nmul_adde(kc::<V, HALF>(k, 27), v267);
        let v269 = v66.nmul_adde(kc::<V, HALF>(k, 21), v268);
        let v270 = v63.nmul_adde(kc::<V, HALF>(k, 16), v269);
        let v271 = v60.mul_adde(kc::<V, HALF>(k, 19), v270);
        let v272 = v57.mul_adde(kc::<V, HALF>(k, 25), v271);
        let v273 = v54.nmul_adde(kc::<V, HALF>(k, 28), v272);
        let v274 = v51.nmul_adde(kc::<V, HALF>(k, 22), v273);
        let v275 = v48.nmul_adde(kc::<V, HALF>(k, 15), v274);
        let v276 = v45.mul_adde(kc::<V, HALF>(k, 18), v275);
        let v277 = v42.mul_adde(kc::<V, HALF>(k, 24), v276);
        let v278 = v39.nmul_adde(kc::<V, HALF>(k, 29), v277);
        let v279 = v36.nmul_adde(kc::<V, HALF>(k, 23), v278);
        let v280 = v33.nmul_adde(kc::<V, HALF>(k, 17), v279);
        let v281 = v265 + v280;
        let v282 = v265 - v280;
        let v283 = v73.mul_adde(kc::<V, HALF>(k, 6), v0);
        let v284 = v70.nmul_adde(kc::<V, HALF>(k, 13), v283);
        let v285 = v67.nmul_adde(kc::<V, HALF>(k, 9), v284);
        let v286 = v64.mul_adde(kc::<V, HALF>(k, 2), v285);
        let v287 = v61.mul_adde(kc::<V, HALF>(k, 3), v286);
        let v288 = v58.nmul_adde(kc::<V, HALF>(k, 10), v287);
        let v289 = v55.nmul_adde(kc::<V, HALF>(k, 12), v288);
        let v290 = v52.mul_adde(kc::<V, HALF>(k, 5), v289);
        let v291 = v49.mul_adde(kc::<V, HALF>(k, 0), v290);
        let v292 = v46.nmul_adde(kc::<V, HALF>(k, 7), v291);
        let v293 = v43.nmul_adde(kc::<V, HALF>(k, 14), v292);
        let v294 = v40.nmul_adde(kc::<V, HALF>(k, 8), v293);
        let v295 = v37.mul_adde(kc::<V, HALF>(k, 1), v294);
        let v296 = v34.mul_adde(kc::<V, HALF>(k, 4), v295);
        let v297 = v31.nmul_adde(kc::<V, HALF>(k, 11), v296);
        let v298 = v72 * kc::<V, HALF>(k, 28);
        let v299 = v75.mul_adde(kc::<V, HALF>(k, 21), v298);
        let v300 = v69.nmul_adde(kc::<V, HALF>(k, 24), v299);
        let v301 = v66.nmul_adde(kc::<V, HALF>(k, 17), v300);
        let v302 = v63.mul_adde(kc::<V, HALF>(k, 18), v301);
        let v303 = v60.mul_adde(kc::<V, HALF>(k, 25), v302);
        let v304 = v57.nmul_adde(kc::<V, HALF>(k, 27), v303);
        let v305 = v54.nmul_adde(kc::<V, HALF>(k, 20), v304);
        let v306 = v51.mul_adde(kc::<V, HALF>(k, 16), v305);
        let v307 = v48.mul_adde(kc::<V, HALF>(k, 22), v306);
        let v308 = v45.mul_adde(kc::<V, HALF>(k, 29), v307);
        let v309 = v42.nmul_adde(kc::<V, HALF>(k, 23), v308);
        let v310 = v39.nmul_adde(kc::<V, HALF>(k, 15), v309);
        let v311 = v36.mul_adde(kc::<V, HALF>(k, 19), v310);
        let v312 = v33.mul_adde(kc::<V, HALF>(k, 26), v311);
        let v313 = v297 + v312;
        let v314 = v297 - v312;
        let v315 = v73.nmul_adde(kc::<V, HALF>(k, 7), v0);
        let v316 = v70.nmul_adde(kc::<V, HALF>(k, 14), v315);
        let v317 = v67.mul_adde(kc::<V, HALF>(k, 6), v316);
        let v318 = v64.mul_adde(kc::<V, HALF>(k, 0), v317);
        let v319 = v61.nmul_adde(kc::<V, HALF>(k, 8), v318);
        let v320 = v58.nmul_adde(kc::<V, HALF>(k, 13), v319);
        let v321 = v55.mul_adde(kc::<V, HALF>(k, 5), v320);
        let v322 = v52.mul_adde(kc::<V, HALF>(k, 1), v321);
        let v323 = v49.nmul_adde(kc::<V, HALF>(k, 9), v322);
        let v324 = v46.nmul_adde(kc::<V, HALF>(k, 12), v323);
        let v325 = v43.mul_adde(kc::<V, HALF>(k, 4), v324);
        let v326 = v40.mul_adde(kc::<V, HALF>(k, 2), v325);
        let v327 = v37.nmul_adde(kc::<V, HALF>(k, 10), v326);
        let v328 = v34.nmul_adde(kc::<V, HALF>(k, 11), v327);
        let v329 = v31.mul_adde(kc::<V, HALF>(k, 3), v328);
        let v330 = v72 * kc::<V, HALF>(k, 29);
        let v331 = v75.mul_sube(kc::<V, HALF>(k, 22), v330);
        let v332 = v69.nmul_adde(kc::<V, HALF>(k, 21), v331);
        let v333 = v66.mul_adde(kc::<V, HALF>(k, 16), v332);
        let v334 = v63.mul_adde(kc::<V, HALF>(k, 23), v333);
        let v335 = v60.nmul_adde(kc::<V, HALF>(k, 28), v334);
        let v336 = v57.nmul_adde(kc::<V, HALF>(k, 20), v335);
        let v337 = v54.mul_adde(kc::<V, HALF>(k, 15), v336);
        let v338 = v51.mul_adde(kc::<V, HALF>(k, 24), v337);
        let v339 = v48.nmul_adde(kc::<V, HALF>(k, 27), v338);
        let v340 = v45.nmul_adde(kc::<V, HALF>(k, 19), v339);
        let v341 = v42.mul_adde(kc::<V, HALF>(k, 17), v340);
        let v342 = v39.mul_adde(kc::<V, HALF>(k, 25), v341);
        let v343 = v36.nmul_adde(kc::<V, HALF>(k, 26), v342);
        let v344 = v33.nmul_adde(kc::<V, HALF>(k, 18), v343);
        let v345 = v329 + v344;
        let v346 = v329 - v344;
        let v347 = v73.nmul_adde(kc::<V, HALF>(k, 8), v0);
        let v348 = v70.nmul_adde(kc::<V, HALF>(k, 12), v347);
        let v349 = v67.mul_adde(kc::<V, HALF>(k, 3), v348);
        let v350 = v64.mul_adde(kc::<V, HALF>(k, 4), v349);
        let v351 = v61.nmul_adde(kc::<V, HALF>(k, 13), v350);
        let v352 = v58.nmul_adde(kc::<V, HALF>(k, 7), v351);
        let v353 = v55.mul_adde(kc::<V, HALF>(k, 0), v352);
        let v354 = v52.nmul_adde(kc::<V, HALF>(k, 9), v353);
        let v355 = v49.nmul_adde(kc::<V, HALF>(k, 11), v354);
        let v356 = v46.mul_adde(kc::<V, HALF>(k, 2), v355);
        let v357 = v43.mul_adde(kc::<V, HALF>(k, 5), v356);
        let v358 = v40.nmul_adde(kc::<V, HALF>(k, 14), v357);
        let v359 = v37.mul_adde(kc::<V, HALF>(k, 6), v358);
        let v360 = v34.mul_adde(kc::<V, HALF>(k, 1), v359);
        let v361 = v31.nmul_adde(kc::<V, HALF>(k, 10), v360);
        let v362 = v72 * kc::<V, HALF>(k, 27);
        let v363 = v75.mul_sube(kc::<V, HALF>(k, 23), v362);
        let v364 = v69.nmul_adde(kc::<V, HALF>(k, 18), v363);
        let v365 = v66.mul_adde(kc::<V, HALF>(k, 19), v364);
        let v366 = v63.mul_adde(kc::<V, HALF>(k, 28), v365);
        let v367 = v60.nmul_adde(kc::<V, HALF>(k, 22), v366);
        let v368 = v57.mul_adde(kc::<V, HALF>(k, 16), v367);
        let v369 = v54.mul_adde(kc::<V, HALF>(k, 24), v368);
        let v370 = v51.nmul_adde(kc::<V, HALF>(k, 26), v369);
        let v371 = v48.nmul_adde(kc::<V, HALF>(k, 17), v370);
        let v372 = v45.mul_adde(kc::<V, HALF>(k, 20), v371);
        let v373 = v42.mul_adde(kc::<V, HALF>(k, 29), v372);
        let v374 = v39.nmul_adde(kc::<V, HALF>(k, 21), v373);
        let v375 = v36.mul_adde(kc::<V, HALF>(k, 15), v374);
        let v376 = v33.mul_adde(kc::<V, HALF>(k, 25), v375);
        let v377 = v361 + v376;
        let v378 = v361 - v376;
        let v379 = v73.nmul_adde(kc::<V, HALF>(k, 9), v0);
        let v380 = v70.nmul_adde(kc::<V, HALF>(k, 10), v379);
        let v381 = v67.mul_adde(kc::<V, HALF>(k, 0), v380);
        let v382 = v64.nmul_adde(kc::<V, HALF>(k, 8), v381);
        let v383 = v61.nmul_adde(kc::<V, HALF>(k, 11), v382);
        let v384 = v58.mul_adde(kc::<V, HALF>(k, 1), v383);
        let v385 = v55.nmul_adde(kc::<V, HALF>(k, 7), v384);
        let v386 = v52.nmul_adde(kc::<V, HALF>(k, 12), v385);
        let v387 = v49.mul_adde(kc::<V, HALF>(k, 2), v386);
        let v388 = v46.mul_adde(kc::<V, HALF>(k, 6), v387);
        let v389 = v43.nmul_adde(kc::<V, HALF>(k, 13), v388);
        let v390 = v40.mul_adde(kc::<V, HALF>(k, 3), v389);
        let v391 = v37.mul_adde(kc::<V, HALF>(k, 5), v390);
        let v392 = v34.nmul_adde(kc::<V, HALF>(k, 14), v391);
        let v393 = v31.mul_adde(kc::<V, HALF>(k, 4), v392);
        let v394 = v72 * kc::<V, HALF>(k, 25);
        let v395 = v75.mul_sube(kc::<V, HALF>(k, 24), v394);
        let v396 = v69.nmul_adde(kc::<V, HALF>(k, 16), v395);
        let v397 = v66.mul_adde(kc::<V, HALF>(k, 23), v396);
        let v398 = v63.nmul_adde(kc::<V, HALF>(k, 26), v397);
        let v399 = v60.nmul_adde(kc::<V, HALF>(k, 15), v398);
        let v400 = v57.mul_adde(kc::<V, HALF>(k, 22), v399);
        let v401 = v54.nmul_adde(kc::<V, HALF>(k, 27), v400);
        let v402 = v51.nmul_adde(kc::<V, HALF>(k, 17), v401);
        let v403 = v48.mul_adde(kc::<V, HALF>(k, 21), v402);
        let v404 = v45.nmul_adde(kc::<V, HALF>(k, 28), v403);
        let v405 = v42.nmul_adde(kc::<V, HALF>(k, 18), v404);
        let v406 = v39.mul_adde(kc::<V, HALF>(k, 20), v405);
        let v407 = v36.nmul_adde(kc::<V, HALF>(k, 29), v406);
        let v408 = v33.nmul_adde(kc::<V, HALF>(k, 19), v407);
        let v409 = v393 + v408;
        let v410 = v393 - v408;
        let v411 = v73.nmul_adde(kc::<V, HALF>(k, 10), v0);
        let v412 = v70.nmul_adde(kc::<V, HALF>(k, 8), v411);
        let v413 = v67.mul_adde(kc::<V, HALF>(k, 1), v412);
        let v414 = v64.nmul_adde(kc::<V, HALF>(k, 12), v413);
        let v415 = v61.mul_adde(kc::<V, HALF>(k, 6), v414);
        let v416 = v58.mul_adde(kc::<V, HALF>(k, 3), v415);
        let v417 = v55.nmul_adde(kc::<V, HALF>(k, 14), v416);
        let v418 = v52.mul_adde(kc::<V, HALF>(k, 4), v417);
        let v419 = v49.mul_adde(kc::<V, HALF>(k, 5), v418);
        let v420 = v46.nmul_adde(kc::<V, HALF>(k, 13), v419);
        let v421 = v43.mul_adde(kc::<V, HALF>(k, 2), v420);
        let v422 = v40.nmul_adde(kc::<V, HALF>(k, 7), v421);
        let v423 = v37.nmul_adde(kc::<V, HALF>(k, 11), v422);
        let v424 = v34.mul_adde(kc::<V, HALF>(k, 0), v423);
        let v425 = v31.nmul_adde(kc::<V, HALF>(k, 9), v424);
        let v426 = v72 * kc::<V, HALF>(k, 23);
        let v427 = v75.mul_sube(kc::<V, HALF>(k, 25), v426);
        let v428 = v69.mul_adde(kc::<V, HALF>(k, 15), v427);
        let v429 = v66.mul_adde(kc::<V, HALF>(k, 27), v428);
        let v430 = v63.nmul_adde(kc::<V, HALF>(k, 21), v429);
        let v431 = v60.mul_adde(kc::<V, HALF>(k, 18), v430);
        let v432 = v57.mul_adde(kc::<V, HALF>(k, 29), v431);
        let v433 = v54.nmul_adde(kc::<V, HALF>(k, 19), v432);
        let v434 = v51.mul_adde(kc::<V, HALF>(k, 20), v433);
        let v435 = v48.nmul_adde(kc::<V, HALF>(k, 28), v434);
        let v436 = v45.nmul_adde(kc::<V, HALF>(k, 17), v435);
        let v437 = v42.mul_adde(kc::<V, HALF>(k, 22), v436);
        let v438 = v39.nmul_adde(kc::<V, HALF>(k, 26), v437);
        let v439 = v36.nmul_adde(kc::<V, HALF>(k, 16), v438);
        let v440 = v33.mul_adde(kc::<V, HALF>(k, 24), v439);
        let v441 = v425 + v440;
        let v442 = v425 - v440;
        let v443 = v73.nmul_adde(kc::<V, HALF>(k, 11), v0);
        let v444 = v70.mul_adde(kc::<V, HALF>(k, 6), v443);
        let v445 = v67.mul_adde(kc::<V, HALF>(k, 4), v444);
        let v446 = v64.nmul_adde(kc::<V, HALF>(k, 13), v445);
        let v447 = v61.mul_adde(kc::<V, HALF>(k, 1), v446);
        let v448 = v58.nmul_adde(kc::<V, HALF>(k, 9), v447);
        let v449 = v55.nmul_adde(kc::<V, HALF>(k, 8), v448);
        let v450 = v52.mul_adde(kc::<V, HALF>(k, 2), v449);
        let v451 = v49.nmul_adde(kc::<V, HALF>(k, 14), v450);
        let v452 = v46.mul_adde(kc::<V, HALF>(k, 3), v451);
        let v453 = v43.nmul_adde(kc::<V, HALF>(k, 7), v452);
        let v454 = v40.nmul_adde(kc::<V, HALF>(k, 10), v453);
        let v455 = v37.mul_adde(kc::<V, HALF>(k, 0), v454);
        let v456 = v34.nmul_adde(kc::<V, HALF>(k, 12), v455);
        let v457 = v31.mul_adde(kc::<V, HALF>(k, 5), v456);
        let v458 = v72 * kc::<V, HALF>(k, 21);
        let v459 = v75.mul_sube(kc::<V, HALF>(k, 26), v458);
        let v460 = v69.mul_adde(kc::<V, HALF>(k, 19), v459);
        let v461 = v66.nmul_adde(kc::<V, HALF>(k, 28), v460);
        let v462 = v63.nmul_adde(kc::<V, HALF>(k, 15), v461);
        let v463 = v60.mul_adde(kc::<V, HALF>(k, 24), v462);
        let v464 = v57.nmul_adde(kc::<V, HALF>(k, 23), v463);
        let v465 = v54.mul_adde(kc::<V, HALF>(k, 17), v464);
        let v466 = v51.mul_adde(kc::<V, HALF>(k, 29), v465);
        let v467 = v48.nmul_adde(kc::<V, HALF>(k, 18), v466);
        let v468 = v45.mul_adde(kc::<V, HALF>(k, 22), v467);
        let v469 = v42.nmul_adde(kc::<V, HALF>(k, 25), v468);
        let v470 = v39.mul_adde(kc::<V, HALF>(k, 16), v469);
        let v471 = v36.mul_adde(kc::<V, HALF>(k, 27), v470);
        let v472 = v33.nmul_adde(kc::<V, HALF>(k, 20), v471);
        let v473 = v457 + v472;
        let v474 = v457 - v472;
        let v475 = v73.nmul_adde(kc::<V, HALF>(k, 12), v0);
        let v476 = v70.mul_adde(kc::<V, HALF>(k, 4), v475);
        let v477 = v67.nmul_adde(kc::<V, HALF>(k, 7), v476);
        let v478 = v64.nmul_adde(kc::<V, HALF>(k, 9), v477);
        let v479 = v61.mul_adde(kc::<V, HALF>(k, 2), v478);
        let v480 = v58.nmul_adde(kc::<V, HALF>(k, 14), v479);
        let v481 = v55.mul_adde(kc::<V, HALF>(k, 1), v480);
        let v482 = v52.nmul_adde(kc::<V, HALF>(k, 10), v481);
        let v483 = v49.mul_adde(kc::<V, HALF>(k, 6), v482);
        let v484 = v46.mul_adde(kc::<V, HALF>(k, 5), v483);
        let v485 = v43.nmul_adde(kc::<V, HALF>(k, 11), v484);
        let v486 = v40.mul_adde(kc::<V, HALF>(k, 0), v485);
        let v487 = v37.nmul_adde(kc::<V, HALF>(k, 13), v486);
        let v488 = v34.mul_adde(kc::<V, HALF>(k, 3), v487);
        let v489 = v31.nmul_adde(kc::<V, HALF>(k, 8), v488);
        let v490 = v72 * kc::<V, HALF>(k, 19);
        let v491 = v75.mul_sube(kc::<V, HALF>(k, 27), v490);
        let v492 = v69.mul_adde(kc::<V, HALF>(k, 22), v491);
        let v493 = v66.nmul_adde(kc::<V, HALF>(k, 24), v492);
        let v494 = v63.mul_adde(kc::<V, HALF>(k, 17), v493);
        let v495 = v60.nmul_adde(kc::<V, HALF>(k, 29), v494);
        let v496 = v57.nmul_adde(kc::<V, HALF>(k, 15), v495);
        let v497 = v54.mul_adde(kc::<V, HALF>(k, 25), v496);
        let v498 = v51.nmul_adde(kc::<V, HALF>(k, 21), v497);
        let v499 = v48.mul_adde(kc::<V, HALF>(k, 20), v498);
        let v500 = v45.nmul_adde(kc::<V, HALF>(k, 26), v499);
        let v501 = v42.mul_adde(kc::<V, HALF>(k, 16), v500);
        let v502 = v39.mul_adde(kc::<V, HALF>(k, 28), v501);
        let v503 = v36.nmul_adde(kc::<V, HALF>(k, 18), v502);
        let v504 = v33.mul_adde(kc::<V, HALF>(k, 23), v503);
        let v505 = v489 + v504;
        let v506 = v489 - v504;
        let v507 = v73.nmul_adde(kc::<V, HALF>(k, 13), v0);
        let v508 = v70.mul_adde(kc::<V, HALF>(k, 2), v507);
        let v509 = v67.nmul_adde(kc::<V, HALF>(k, 10), v508);
        let v510 = v64.mul_adde(kc::<V, HALF>(k, 5), v509);
        let v511 = v61.nmul_adde(kc::<V, HALF>(k, 7), v510);
        let v512 = v58.nmul_adde(kc::<V, HALF>(k, 8), v511);
        let v513 = v55.mul_adde(kc::<V, HALF>(k, 4), v512);
        let v514 = v52.nmul_adde(kc::<V, HALF>(k, 11), v513);
        let v515 = v49.mul_adde(kc::<V, HALF>(k, 1), v514);
        let v516 = v46.nmul_adde(kc::<V, HALF>(k, 14), v515);
        let v517 = v43.mul_adde(kc::<V, HALF>(k, 0), v516);
        let v518 = v40.nmul_adde(kc::<V, HALF>(k, 12), v517);
        let v519 = v37.mul_adde(kc::<V, HALF>(k, 3), v518);
        let v520 = v34.nmul_adde(kc::<V, HALF>(k, 9), v519);
        let v521 = v31.mul_adde(kc::<V, HALF>(k, 6), v520);
        let v522 = v72 * kc::<V, HALF>(k, 17);
        let v523 = v75.mul_sube(kc::<V, HALF>(k, 28), v522);
        let v524 = v69.mul_adde(kc::<V, HALF>(k, 25), v523);
        let v525 = v66.nmul_adde(kc::<V, HALF>(k, 20), v524);
        let v526 = v63.mul_adde(kc::<V, HALF>(k, 22), v525);
        let v527 = v60.nmul_adde(kc::<V, HALF>(k, 23), v526);
        let v528 = v57.mul_adde(kc::<V, HALF>(k, 19), v527);
        let v529 = v54.nmul_adde(kc::<V, HALF>(k, 26), v528);
        let v530 = v51.mul_adde(kc::<V, HALF>(k, 15), v529);
        let v531 = v48.nmul_adde(kc::<V, HALF>(k, 29), v530);
        let v532 = v45.nmul_adde(kc::<V, HALF>(k, 16), v531);
        let v533 = v42.mul_adde(kc::<V, HALF>(k, 27), v532);
        let v534 = v39.nmul_adde(kc::<V, HALF>(k, 18), v533);
        let v535 = v36.mul_adde(kc::<V, HALF>(k, 24), v534);
        let v536 = v33.nmul_adde(kc::<V, HALF>(k, 21), v535);
        let v537 = v521 + v536;
        let v538 = v521 - v536;
        let v539 = v73.nmul_adde(kc::<V, HALF>(k, 14), v0);
        let v540 = v70.mul_adde(kc::<V, HALF>(k, 0), v539);
        let v541 = v67.nmul_adde(kc::<V, HALF>(k, 13), v540);
        let v542 = v64.mul_adde(kc::<V, HALF>(k, 1), v541);
        let v543 = v61.nmul_adde(kc::<V, HALF>(k, 12), v542);
        let v544 = v58.mul_adde(kc::<V, HALF>(k, 2), v543);
        let v545 = v55.nmul_adde(kc::<V, HALF>(k, 11), v544);
        let v546 = v52.mul_adde(kc::<V, HALF>(k, 3), v545);
        let v547 = v49.nmul_adde(kc::<V, HALF>(k, 10), v546);
        let v548 = v46.mul_adde(kc::<V, HALF>(k, 4), v547);
        let v549 = v43.nmul_adde(kc::<V, HALF>(k, 9), v548);
        let v550 = v40.mul_adde(kc::<V, HALF>(k, 5), v549);
        let v551 = v37.nmul_adde(kc::<V, HALF>(k, 8), v550);
        let v552 = v34.mul_adde(kc::<V, HALF>(k, 6), v551);
        let v553 = v31.nmul_adde(kc::<V, HALF>(k, 7), v552);
        let v554 = v72 * kc::<V, HALF>(k, 16);
        let v555 = v75.mul_sube(kc::<V, HALF>(k, 29), v554);
        let v556 = v69.mul_adde(kc::<V, HALF>(k, 28), v555);
        let v557 = v66.nmul_adde(kc::<V, HALF>(k, 15), v556);
        let v558 = v63.mul_adde(kc::<V, HALF>(k, 27), v557);
        let v559 = v60.nmul_adde(kc::<V, HALF>(k, 17), v558);
        let v560 = v57.mul_adde(kc::<V, HALF>(k, 26), v559);
        let v561 = v54.nmul_adde(kc::<V, HALF>(k, 18), v560);
        let v562 = v51.mul_adde(kc::<V, HALF>(k, 25), v561);
        let v563 = v48.nmul_adde(kc::<V, HALF>(k, 19), v562);
        let v564 = v45.mul_adde(kc::<V, HALF>(k, 24), v563);
        let v565 = v42.nmul_adde(kc::<V, HALF>(k, 20), v564);
        let v566 = v39.mul_adde(kc::<V, HALF>(k, 23), v565);
        let v567 = v36.nmul_adde(kc::<V, HALF>(k, 21), v566);
        let v568 = v33.mul_adde(kc::<V, HALF>(k, 22), v567);
        let v569 = v553 + v568;
        let v570 = v553 - v568;
        [v90, v121, v153, v185, v217, v249, v281, v313, v345, v377, v409, v441, v473, v505, v537, v569, v570, v538, v506, v474, v442, v410, v378, v346, v314, v282, v250, v218, v186, v154, v122]
    }
}

/// `N = 33`: 317 ops, 12 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_table`]).
#[inline(always)]
pub unsafe fn dft33<V: Packed, const HALF: bool>(a: [V; 33], k: *const V::Element) -> [V; 33] {
    unsafe {
        let [v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32] = a;
        let v33 = v15 + v18;
        let v34 = v15 - v18;
        let v35 = swap_re_im(v34);
        let v36 = v12 + v21;
        let v37 = v12 - v21;
        let v38 = swap_re_im(v37);
        let v39 = v9 + v24;
        let v40 = v9 - v24;
        let v41 = swap_re_im(v40);
        let v42 = v6 + v27;
        let v43 = v6 - v27;
        let v44 = swap_re_im(v43);
        let v45 = v44 * kc::<V, HALF>(k, 5);
        let v46 = v44 * kc::<V, HALF>(k, 8);
        let v47 = v44 * kc::<V, HALF>(k, 9);
        let v48 = v44 * kc::<V, HALF>(k, 7);
        let v49 = v44 * kc::<V, HALF>(k, 6);
        let v50 = v3 + v30;
        let v51 = v3 - v30;
        let v52 = swap_re_im(v51);
        let v53 = v52.mul_adde(kc::<V, HALF>(k, 6), v45);
        let v54 = v41.mul_adde(kc::<V, HALF>(k, 7), v53);
        let v55 = v38.mul_adde(kc::<V, HALF>(k, 8), v54);
        let v56 = v35.mul_adde(kc::<V, HALF>(k, 9), v55);
        let v57 = v52.mul_adde(kc::<V, HALF>(k, 5), v46);
        let v58 = v41.nmul_adde(kc::<V, HALF>(k, 9), v57);
        let v59 = v38.nmul_adde(kc::<V, HALF>(k, 7), v58);
        let v60 = v35.nmul_adde(kc::<V, HALF>(k, 6), v59);
        let v61 = v52.mul_sube(kc::<V, HALF>(k, 7), v47);
        let v62 = v41.nmul_adde(kc::<V, HALF>(k, 5), v61);
        let v63 = v38.mul_adde(kc::<V, HALF>(k, 6), v62);
        let v64 = v35.mul_adde(kc::<V, HALF>(k, 8), v63);
        let v65 = v52.mul_sube(kc::<V, HALF>(k, 8), v48);
        let v66 = v52.mul_sube(kc::<V, HALF>(k, 9), v49);
        let v67 = v41.mul_adde(kc::<V, HALF>(k, 8), v66);
        let v68 = v41.mul_adde(kc::<V, HALF>(k, 6), v65);
        let v69 = v38.mul_adde(kc::<V, HALF>(k, 9), v68);
        let v70 = v38.nmul_adde(kc::<V, HALF>(k, 5), v67);
        let v71 = v35.mul_adde(kc::<V, HALF>(k, 7), v70);
        let v72 = v35.nmul_adde(kc::<V, HALF>(k, 5), v69);
        let v73 = v0 + v50;
        let v74 = v42 + v73;
        let v75 = v39 + v74;
        let v76 = v36 + v75;
        let v77 = v33 + v76;
        let v78 = v50.mul_adde(kc::<V, HALF>(k, 0), v0);
        let v79 = v42.mul_adde(kc::<V, HALF>(k, 1), v78);
        let v80 = v39.nmul_adde(kc::<V, HALF>(k, 2), v79);
        let v81 = v36.nmul_adde(kc::<V, HALF>(k, 3), v80);
        let v82 = v33.nmul_adde(kc::<V, HALF>(k, 4), v81);
        let v83 = v82 + v56;
        let v84 = v82 - v56;
        let v85 = v50.mul_adde(kc::<V, HALF>(k, 1), v0);
        let v86 = v42.nmul_adde(kc::<V, HALF>(k, 3), v85);
        let v87 = v39.nmul_adde(kc::<V, HALF>(k, 4), v86);
        let v88 = v36.nmul_adde(kc::<V, HALF>(k, 2), v87);
        let v89 = v33.mul_adde(kc::<V, HALF>(k, 0), v88);
        let v90 = v89 + v60;
        let v91 = v89 - v60;
        let v92 = v50.nmul_adde(kc::<V, HALF>(k, 2), v0);
        let v93 = v42.nmul_adde(kc::<V, HALF>(k, 4), v92);
        let v94 = v39.mul_adde(kc::<V, HALF>(k, 1), v93);
        let v95 = v36.mul_adde(kc::<V, HALF>(k, 0), v94);
        let v96 = v33.nmul_adde(kc::<V, HALF>(k, 3), v95);
        let v97 = v96 + v64;
        let v98 = v96 - v64;
        let v99 = v50.nmul_adde(kc::<V, HALF>(k, 3), v0);
        let v100 = v50.nmul_adde(kc::<V, HALF>(k, 4), v0);
        let v101 = v42.mul_adde(kc::<V, HALF>(k, 0), v100);
        let v102 = v42.nmul_adde(kc::<V, HALF>(k, 2), v99);
        let v103 = v39.mul_adde(kc::<V, HALF>(k, 0), v102);
        let v104 = v39.nmul_adde(kc::<V, HALF>(k, 3), v101);
        let v105 = v36.mul_adde(kc::<V, HALF>(k, 1), v104);
        let v106 = v36.nmul_adde(kc::<V, HALF>(k, 4), v103);
        let v107 = v33.mul_adde(kc::<V, HALF>(k, 1), v106);
        let v108 = v33.nmul_adde(kc::<V, HALF>(k, 2), v105);
        let v109 = v108 + v71;
        let v110 = v108 - v71;
        let v111 = v107 + v72;
        let v112 = v107 - v72;
        let v113 = v26 + v29;
        let v114 = v26 - v29;
        let v115 = swap_re_im(v114);
        let v116 = v23 + v32;
        let v117 = v23 - v32;
        let v118 = swap_re_im(v117);
        let v119 = v2 + v20;
        let v120 = v2 - v20;
        let v121 = swap_re_im(v120);
        let v122 = v5 + v17;
        let v123 = v5 - v17;
        let v124 = swap_re_im(v123);
        let v125 = v124 * kc::<V, HALF>(k, 5);
        let v126 = v124 * kc::<V, HALF>(k, 8);
        let v127 = v124 * kc::<V, HALF>(k, 9);
        let v128 = v124 * kc::<V, HALF>(k, 7);
        let v129 = v124 * kc::<V, HALF>(k, 6);
        let v130 = v8 + v14;
        let v131 = v8 - v14;
        let v132 = swap_re_im(v131);
        let v133 = v132.mul_adde(kc::<V, HALF>(k, 6), v125);
        let v134 = v121.mul_adde(kc::<V, HALF>(k, 7), v133);
        let v135 = v118.nmul_adde(kc::<V, HALF>(k, 8), v134);
        let v136 = v115.nmul_adde(kc::<V, HALF>(k, 9), v135);
        let v137 = v132.mul_adde(kc::<V, HALF>(k, 5), v126);
        let v138 = v121.nmul_adde(kc::<V, HALF>(k, 9), v137);
        let v139 = v118.mul_adde(kc::<V, HALF>(k, 7), v138);
        let v140 = v115.mul_adde(kc::<V, HALF>(k, 6), v139);
        let v141 = v132.mul_sube(kc::<V, HALF>(k, 7), v127);
        let v142 = v121.nmul_adde(kc::<V, HALF>(k, 5), v141);
        let v143 = v118.nmul_adde(kc::<V, HALF>(k, 6), v142);
        let v144 = v115.nmul_adde(kc::<V, HALF>(k, 8), v143);
        let v145 = v132.mul_sube(kc::<V, HALF>(k, 8), v128);
        let v146 = v132.mul_sube(kc::<V, HALF>(k, 9), v129);
        let v147 = v121.mul_adde(kc::<V, HALF>(k, 8), v146);
        let v148 = v121.mul_adde(kc::<V, HALF>(k, 6), v145);
        let v149 = v118.nmul_adde(kc::<V, HALF>(k, 9), v148);
        let v150 = v118.mul_adde(kc::<V, HALF>(k, 5), v147);
        let v151 = v115.nmul_adde(kc::<V, HALF>(k, 7), v150);
        let v152 = v115.mul_adde(kc::<V, HALF>(k, 5), v149);
        let v153 = v11 + v130;
        let v154 = v122 + v153;
        let v155 = v119 + v154;
        let v156 = v116 + v155;
        let v157 = v113 + v156;
        let v158 = v130.mul_adde(kc::<V, HALF>(k, 0), v11);
        let v159 = v122.mul_adde(kc::<V, HALF>(k, 1), v158);
        let v160 = v119.nmul_adde(kc::<V, HALF>(k, 2), v159);
        let v161 = v116.nmul_adde(kc::<V, HALF>(k, 3), v160);
        let v162 = v113.nmul_adde(kc::<V, HALF>(k, 4), v161);
        let v163 = v162 - v136;
        let v164 = v162 + v136;
        let v165 = v130.mul_adde(kc::<V, HALF>(k, 1), v11);
        let v166 = v122.nmul_adde(kc::<V, HALF>(k, 3), v165);
        let v167 = v119.nmul_adde(kc::<V, HALF>(k, 4), v166);
        let v168 = v116.nmul_adde(kc::<V, HALF>(k, 2), v167);
        let v169 = v113.mul_adde(kc::<V, HALF>(k, 0), v168);
        let v170 = v169 - v140;
        let v171 = v169 + v140;
        let v172 = v130.nmul_adde(kc::<V, HALF>(k, 2), v11);
        let v173 = v122.nmul_adde(kc::<V, HALF>(k, 4), v172);
        let v174 = v119.mul_adde(kc::<V, HALF>(k, 1), v173);
        let v175 = v116.mul_adde(kc::<V, HALF>(k, 0), v174);
        let v176 = v113.nmul_adde(kc::<V, HALF>(k, 3), v175);
        let v177 = v176 - v144;
        let v178 = v176 + v144;
        let v179 = v130.nmul_adde(kc::<V, HALF>(k, 3), v11);
        let v180 = v130.nmul_adde(kc::<V, HALF>(k, 4), v11);
        let v181 = v122.mul_adde(kc::<V, HALF>(k, 0), v180);
        let v182 = v122.nmul_adde(kc::<V, HALF>(k, 2), v179);
        let v183 = v119.mul_adde(kc::<V, HALF>(k, 0), v182);
        let v184 = v119.nmul_adde(kc::<V, HALF>(k, 3), v181);
        let v185 = v116.mul_adde(kc::<V, HALF>(k, 1), v184);
        let v186 = v116.nmul_adde(kc::<V, HALF>(k, 4), v183);
        let v187 = v113.mul_adde(kc::<V, HALF>(k, 1), v186);
        let v188 = v113.nmul_adde(kc::<V, HALF>(k, 2), v185);
        let v189 = v188 - v151;
        let v190 = v188 + v151;
        let v191 = v187 - v152;
        let v192 = v187 + v152;
        let v193 = v4 + v7;
        let v194 = v4 - v7;
        let v195 = swap_re_im(v194);
        let v196 = v1 + v10;
        let v197 = v1 - v10;
        let v198 = swap_re_im(v197);
        let v199 = v13 + v31;
        let v200 = v13 - v31;
        let v201 = swap_re_im(v200);
        let v202 = v16 + v28;
        let v203 = v16 - v28;
        let v204 = swap_re_im(v203);
        let v205 = v204 * kc::<V, HALF>(k, 5);
        let v206 = v204 * kc::<V, HALF>(k, 8);
        let v207 = v204 * kc::<V, HALF>(k, 9);
        let v208 = v204 * kc::<V, HALF>(k, 7);
        let v209 = v204 * kc::<V, HALF>(k, 6);
        let v210 = v19 + v25;
        let v211 = v19 - v25;
        let v212 = swap_re_im(v211);
        let v213 = v212.mul_adde(kc::<V, HALF>(k, 6), v205);
        let v214 = v201.mul_adde(kc::<V, HALF>(k, 7), v213);
        let v215 = v198.nmul_adde(kc::<V, HALF>(k, 8), v214);
        let v216 = v195.nmul_adde(kc::<V, HALF>(k, 9), v215);
        let v217 = v212.mul_adde(kc::<V, HALF>(k, 5), v206);
        let v218 = v201.nmul_adde(kc::<V, HALF>(k, 9), v217);
        let v219 = v198.mul_adde(kc::<V, HALF>(k, 7), v218);
        let v220 = v195.mul_adde(kc::<V, HALF>(k, 6), v219);
        let v221 = v212.mul_sube(kc::<V, HALF>(k, 7), v207);
        let v222 = v201.nmul_adde(kc::<V, HALF>(k, 5), v221);
        let v223 = v198.nmul_adde(kc::<V, HALF>(k, 6), v222);
        let v224 = v195.nmul_adde(kc::<V, HALF>(k, 8), v223);
        let v225 = v212.mul_sube(kc::<V, HALF>(k, 8), v208);
        let v226 = v212.mul_sube(kc::<V, HALF>(k, 9), v209);
        let v227 = v201.mul_adde(kc::<V, HALF>(k, 8), v226);
        let v228 = v201.mul_adde(kc::<V, HALF>(k, 6), v225);
        let v229 = v198.nmul_adde(kc::<V, HALF>(k, 9), v228);
        let v230 = v198.mul_adde(kc::<V, HALF>(k, 5), v227);
        let v231 = v195.nmul_adde(kc::<V, HALF>(k, 7), v230);
        let v232 = v195.mul_adde(kc::<V, HALF>(k, 5), v229);
        let v233 = v22 + v210;
        let v234 = v202 + v233;
        let v235 = v199 + v234;
        let v236 = v196 + v235;
        let v237 = v193 + v236;
        let v238 = v157 + v237;
        let v239 = v157 - v237;
        let v240 = swap_re_im(v239);
        let v241 = v77 + v238;
        let v242 = v238.nmul_adde(kc::<V, HALF>(k, 10), v77);
        let v243 = v240.nmul_adde(kc::<V, HALF>(k, 11), v242);
        let v244 = v240.mul_adde(kc::<V, HALF>(k, 11), v242);
        let v245 = v210.mul_adde(kc::<V, HALF>(k, 0), v22);
        let v246 = v202.mul_adde(kc::<V, HALF>(k, 1), v245);
        let v247 = v199.nmul_adde(kc::<V, HALF>(k, 2), v246);
        let v248 = v196.nmul_adde(kc::<V, HALF>(k, 3), v247);
        let v249 = v193.nmul_adde(kc::<V, HALF>(k, 4), v248);
        let v250 = v249 - v216;
        let v251 = v249 + v216;
        let v252 = v164 + v251;
        let v253 = v164 - v251;
        let v254 = swap_re_im(v253);
        let v255 = v84 + v252;
        let v256 = v252.nmul_adde(kc::<V, HALF>(k, 10), v84);
        let v257 = v254.mul_adde(kc::<V, HALF>(k, 11), v256);
        let v258 = v254.nmul_adde(kc::<V, HALF>(k, 11), v256);
        let v259 = v163 + v250;
        let v260 = v163 - v250;
        let v261 = swap_re_im(v260);
        let v262 = v83 + v259;
        let v263 = v259.nmul_adde(kc::<V, HALF>(k, 10), v83);
        let v264 = v261.mul_adde(kc::<V, HALF>(k, 11), v263);
        let v265 = v261.nmul_adde(kc::<V, HALF>(k, 11), v263);
        let v266 = v210.mul_adde(kc::<V, HALF>(k, 1), v22);
        let v267 = v202.nmul_adde(kc::<V, HALF>(k, 3), v266);
        let v268 = v199.nmul_adde(kc::<V, HALF>(k, 4), v267);
        let v269 = v196.nmul_adde(kc::<V, HALF>(k, 2), v268);
        let v270 = v193.mul_adde(kc::<V, HALF>(k, 0), v269);
        let v271 = v270 - v220;
        let v272 = v270 + v220;
        let v273 = v171 + v272;
        let v274 = v171 - v272;
        let v275 = swap_re_im(v274);
        let v276 = v91 + v273;
        let v277 = v273.nmul_adde(kc::<V, HALF>(k, 10), v91);
        let v278 = v275.nmul_adde(kc::<V, HALF>(k, 11), v277);
        let v279 = v275.mul_adde(kc::<V, HALF>(k, 11), v277);
        let v280 = v170 + v271;
        let v281 = v170 - v271;
        let v282 = swap_re_im(v281);
        let v283 = v90 + v280;
        let v284 = v280.nmul_adde(kc::<V, HALF>(k, 10), v90);
        let v285 = v282.nmul_adde(kc::<V, HALF>(k, 11), v284);
        let v286 = v282.mul_adde(kc::<V, HALF>(k, 11), v284);
        let v287 = v210.nmul_adde(kc::<V, HALF>(k, 2), v22);
        let v288 = v202.nmul_adde(kc::<V, HALF>(k, 4), v287);
        let v289 = v199.mul_adde(kc::<V, HALF>(k, 1), v288);
        let v290 = v196.mul_adde(kc::<V, HALF>(k, 0), v289);
        let v291 = v193.nmul_adde(kc::<V, HALF>(k, 3), v290);
        let v292 = v291 - v224;
        let v293 = v291 + v224;
        let v294 = v178 + v293;
        let v295 = v178 - v293;
        let v296 = swap_re_im(v295);
        let v297 = v98 + v294;
        let v298 = v294.nmul_adde(kc::<V, HALF>(k, 10), v98);
        let v299 = v296.nmul_adde(kc::<V, HALF>(k, 11), v298);
        let v300 = v296.mul_adde(kc::<V, HALF>(k, 11), v298);
        let v301 = v177 + v292;
        let v302 = v177 - v292;
        let v303 = swap_re_im(v302);
        let v304 = v97 + v301;
        let v305 = v301.nmul_adde(kc::<V, HALF>(k, 10), v97);
        let v306 = v303.nmul_adde(kc::<V, HALF>(k, 11), v305);
        let v307 = v303.mul_adde(kc::<V, HALF>(k, 11), v305);
        let v308 = v210.nmul_adde(kc::<V, HALF>(k, 3), v22);
        let v309 = v210.nmul_adde(kc::<V, HALF>(k, 4), v22);
        let v310 = v202.mul_adde(kc::<V, HALF>(k, 0), v309);
        let v311 = v202.nmul_adde(kc::<V, HALF>(k, 2), v308);
        let v312 = v199.mul_adde(kc::<V, HALF>(k, 0), v311);
        let v313 = v199.nmul_adde(kc::<V, HALF>(k, 3), v310);
        let v314 = v196.mul_adde(kc::<V, HALF>(k, 1), v313);
        let v315 = v196.nmul_adde(kc::<V, HALF>(k, 4), v312);
        let v316 = v193.mul_adde(kc::<V, HALF>(k, 1), v315);
        let v317 = v193.nmul_adde(kc::<V, HALF>(k, 2), v314);
        let v318 = v317 - v231;
        let v319 = v317 + v231;
        let v320 = v190 + v319;
        let v321 = v190 - v319;
        let v322 = swap_re_im(v321);
        let v323 = v110 + v320;
        let v324 = v320.nmul_adde(kc::<V, HALF>(k, 10), v110);
        let v325 = v322.nmul_adde(kc::<V, HALF>(k, 11), v324);
        let v326 = v322.mul_adde(kc::<V, HALF>(k, 11), v324);
        let v327 = v189 + v318;
        let v328 = v189 - v318;
        let v329 = swap_re_im(v328);
        let v330 = v109 + v327;
        let v331 = v327.nmul_adde(kc::<V, HALF>(k, 10), v109);
        let v332 = v329.nmul_adde(kc::<V, HALF>(k, 11), v331);
        let v333 = v329.mul_adde(kc::<V, HALF>(k, 11), v331);
        let v334 = v316 - v232;
        let v335 = v316 + v232;
        let v336 = v192 + v335;
        let v337 = v192 - v335;
        let v338 = swap_re_im(v337);
        let v339 = v112 + v336;
        let v340 = v336.nmul_adde(kc::<V, HALF>(k, 10), v112);
        let v341 = v338.mul_adde(kc::<V, HALF>(k, 11), v340);
        let v342 = v338.nmul_adde(kc::<V, HALF>(k, 11), v340);
        let v343 = v191 + v334;
        let v344 = v191 - v334;
        let v345 = swap_re_im(v344);
        let v346 = v111 + v343;
        let v347 = v343.nmul_adde(kc::<V, HALF>(k, 10), v111);
        let v348 = v345.mul_adde(kc::<V, HALF>(k, 11), v347);
        let v349 = v345.nmul_adde(kc::<V, HALF>(k, 11), v347);
        [v241, v264, v285, v304, v348, v332, v323, v341, v299, v276, v257, v243, v262, v286, v306, v346, v333, v325, v339, v300, v278, v255, v244, v265, v283, v307, v349, v330, v326, v342, v297, v279, v258]
    }
}

/// `N = 34`: 386 ops, 16 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_table`]).
#[inline(always)]
pub unsafe fn dft34<V: Packed, const HALF: bool>(a: [V; 34], k: *const V::Element) -> [V; 34] {
    unsafe {
        let [v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33] = a;
        let v34 = v5 - v29;
        let v35 = v5 + v29;
        let v36 = swap_re_im(v34);
        let v37 = v7 - v27;
        let v38 = v7 + v27;
        let v39 = swap_re_im(v37);
        let v40 = v15 + v19;
        let v41 = v15 - v19;
        let v42 = swap_re_im(v41);
        let v43 = v40.nmul_adde(kc::<V, HALF>(k, 4), v17);
        let v44 = v40.mul_adde(kc::<V, HALF>(k, 3), v17);
        let v45 = v17 + v40;
        let v46 = v40.nmul_adde(kc::<V, HALF>(k, 5), v17);
        let v47 = v40.mul_adde(kc::<V, HALF>(k, 0), v17);
        let v48 = v40.mul_adde(kc::<V, HALF>(k, 1), v17);
        let v49 = v40.mul_adde(kc::<V, HALF>(k, 2), v17);
        let v50 = v40.nmul_adde(kc::<V, HALF>(k, 6), v17);
        let v51 = v40.nmul_adde(kc::<V, HALF>(k, 7), v17);
        let v52 = v8 + v26;
        let v53 = v8 - v26;
        let v54 = swap_re_im(v53);
        let v55 = v6 + v28;
        let v56 = v6 - v28;
        let v57 = swap_re_im(v56);
        let v58 = v2 - v32;
        let v59 = v2 + v32;
        let v60 = swap_re_im(v58);
        let v61 = v59.nmul_adde(kc::<V, HALF>(k, 5), v0);
        let v62 = v59.nmul_adde(kc::<V, HALF>(k, 4), v0);
        let v63 = v59.mul_adde(kc::<V, HALF>(k, 3), v0);
        let v64 = v59.mul_adde(kc::<V, HALF>(k, 1), v0);
        let v65 = v0 + v59;
        let v66 = v59.mul_adde(kc::<V, HALF>(k, 0), v0);
        let v67 = v59.nmul_adde(kc::<V, HALF>(k, 7), v0);
        let v68 = v59.nmul_adde(kc::<V, HALF>(k, 6), v0);
        let v69 = v59.mul_adde(kc::<V, HALF>(k, 2), v0);
        let v70 = v13 - v21;
        let v71 = v13 + v21;
        let v72 = v71.mul_adde(kc::<V, HALF>(k, 2), v50);
        let v73 = v71.nmul_adde(kc::<V, HALF>(k, 7), v44);
        let v74 = swap_re_im(v70);
        let v75 = v71.nmul_adde(kc::<V, HALF>(k, 5), v49);
        let v76 = v71.mul_adde(kc::<V, HALF>(k, 0), v51);
        let v77 = v71 + v45;
        let v78 = v71.nmul_adde(kc::<V, HALF>(k, 6), v43);
        let v79 = v71.mul_adde(kc::<V, HALF>(k, 1), v47);
        let v80 = v71.mul_adde(kc::<V, HALF>(k, 3), v48);
        let v81 = v71.nmul_adde(kc::<V, HALF>(k, 4), v46);
        let v82 = v74 * kc::<V, HALF>(k, 9);
        let v83 = v42.mul_sube(kc::<V, HALF>(k, 15), v82);
        let v84 = v74 * kc::<V, HALF>(k, 12);
        let v85 = v42.mul_sube(kc::<V, HALF>(k, 13), v84);
        let v86 = v74 * kc::<V, HALF>(k, 13);
        let v87 = v42.mul_adde(kc::<V, HALF>(k, 10), v86);
        let v88 = v74 * kc::<V, HALF>(k, 8);
        let v89 = v42.mul_adde(kc::<V, HALF>(k, 9), v88);
        let v90 = v74 * kc::<V, HALF>(k, 11);
        let v91 = v42.mul_adde(kc::<V, HALF>(k, 8), v90);
        let v92 = v74 * kc::<V, HALF>(k, 10);
        let v93 = v42.mul_sube(kc::<V, HALF>(k, 14), v92);
        let v94 = v74 * kc::<V, HALF>(k, 14);
        let v95 = v74 * kc::<V, HALF>(k, 15);
        let v96 = v42.mul_adde(kc::<V, HALF>(k, 11), v95);
        let v97 = v42.mul_sube(kc::<V, HALF>(k, 12), v94);
        let v98 = v9 + v25;
        let v99 = v9 - v25;
        let v100 = swap_re_im(v99);
        let v101 = v11 - v23;
        let v102 = v11 + v23;
        let v103 = swap_re_im(v101);
        let v104 = v103.mul_adde(kc::<V, HALF>(k, 11), v93);
        let v105 = v103.mul_adde(kc::<V, HALF>(k, 14), v83);
        let v106 = v102.nmul_adde(kc::<V, HALF>(k, 4), v73);
        let v107 = v102.nmul_adde(kc::<V, HALF>(k, 6), v76);
        let v108 = v102.mul_adde(kc::<V, HALF>(k, 3), v72);
        let v109 = v98.mul_adde(kc::<V, HALF>(k, 1), v107);
        let v110 = v102 + v77;
        let v111 = v102.nmul_adde(kc::<V, HALF>(k, 7), v75);
        let v112 = v102.mul_adde(kc::<V, HALF>(k, 0), v81);
        let v113 = v102.nmul_adde(kc::<V, HALF>(k, 5), v80);
        let v114 = v98.nmul_adde(kc::<V, HALF>(k, 5), v108);
        let v115 = v103.nmul_adde(kc::<V, HALF>(k, 8), v97);
        let v116 = v103.mul_adde(kc::<V, HALF>(k, 9), v85);
        let v117 = v38.mul_adde(kc::<V, HALF>(k, 0), v114);
        let v118 = v100.mul_adde(kc::<V, HALF>(k, 10), v115);
        let v119 = v98.nmul_adde(kc::<V, HALF>(k, 4), v111);
        let v120 = v100.mul_adde(kc::<V, HALF>(k, 14), v116);
        let v121 = v38.nmul_adde(kc::<V, HALF>(k, 5), v109);
        let v122 = v39.nmul_adde(kc::<V, HALF>(k, 11), v120);
        let v123 = v35.mul_adde(kc::<V, HALF>(k, 2), v121);
        let v124 = v102.mul_adde(kc::<V, HALF>(k, 1), v78);
        let v125 = v102.mul_adde(kc::<V, HALF>(k, 2), v79);
        let v126 = v103.nmul_adde(kc::<V, HALF>(k, 12), v96);
        let v127 = v38.mul_adde(kc::<V, HALF>(k, 1), v119);
        let v128 = v98 + v110;
        let v129 = v39.mul_adde(kc::<V, HALF>(k, 15), v118);
        let v130 = v35.mul_adde(kc::<V, HALF>(k, 0), v127);
        let v131 = v36.nmul_adde(kc::<V, HALF>(k, 11), v129);
        let v132 = v100.nmul_adde(kc::<V, HALF>(k, 9), v126);
        let v133 = v103.mul_adde(kc::<V, HALF>(k, 10), v89);
        let v134 = v36.mul_adde(kc::<V, HALF>(k, 8), v122);
        let v135 = v98.mul_adde(kc::<V, HALF>(k, 0), v106);
        let v136 = v39.mul_adde(kc::<V, HALF>(k, 10), v132);
        let v137 = v98.nmul_adde(kc::<V, HALF>(k, 6), v112);
        let v138 = v36.mul_adde(kc::<V, HALF>(k, 14), v136);
        let v139 = v98.mul_adde(kc::<V, HALF>(k, 3), v125);
        let v140 = v38.mul_adde(kc::<V, HALF>(k, 3), v137);
        let v141 = v98.mul_adde(kc::<V, HALF>(k, 2), v124);
        let v142 = v98.nmul_adde(kc::<V, HALF>(k, 7), v113);
        let v143 = v38 + v128;
        let v144 = v103.nmul_adde(kc::<V, HALF>(k, 15), v87);
        let v145 = v103.mul_adde(kc::<V, HALF>(k, 13), v91);
        let v146 = v100.mul_adde(kc::<V, HALF>(k, 15), v145);
        let v147 = v100.mul_adde(kc::<V, HALF>(k, 11), v133);
        let v148 = v100.nmul_adde(kc::<V, HALF>(k, 13), v104);
        let v149 = v39.nmul_adde(kc::<V, HALF>(k, 14), v146);
        let v150 = v100.nmul_adde(kc::<V, HALF>(k, 8), v105);
        let v151 = v100.nmul_adde(kc::<V, HALF>(k, 12), v144);
        let v152 = v35 + v143;
        let v153 = v38.nmul_adde(kc::<V, HALF>(k, 4), v139);
        let v154 = v38.nmul_adde(kc::<V, HALF>(k, 7), v141);
        let v155 = v35.mul_adde(kc::<V, HALF>(k, 3), v154);
        let v156 = v38.nmul_adde(kc::<V, HALF>(k, 6), v142);
        let v157 = v38.mul_adde(kc::<V, HALF>(k, 2), v135);
        let v158 = v35.nmul_adde(kc::<V, HALF>(k, 7), v117);
        let v159 = v36.nmul_adde(kc::<V, HALF>(k, 12), v149);
        let v160 = v35.nmul_adde(kc::<V, HALF>(k, 4), v156);
        let v161 = v35.nmul_adde(kc::<V, HALF>(k, 6), v157);
        let v162 = v39.mul_adde(kc::<V, HALF>(k, 13), v150);
        let v163 = v39.mul_adde(kc::<V, HALF>(k, 12), v147);
        let v164 = v39.mul_adde(kc::<V, HALF>(k, 9), v148);
        let v165 = v39.nmul_adde(kc::<V, HALF>(k, 8), v151);
        let v166 = v35.mul_adde(kc::<V, HALF>(k, 1), v140);
        let v167 = v35.nmul_adde(kc::<V, HALF>(k, 5), v153);
        let v168 = v36.mul_adde(kc::<V, HALF>(k, 15), v164);
        let v169 = v36.mul_adde(kc::<V, HALF>(k, 9), v165);
        let v170 = v36.nmul_adde(kc::<V, HALF>(k, 10), v162);
        let v171 = v36.mul_adde(kc::<V, HALF>(k, 13), v163);
        let v172 = v1 - v33;
        let v173 = v1 + v33;
        let v174 = swap_re_im(v172);
        let v175 = v3 + v31;
        let v176 = v3 - v31;
        let v177 = v175.mul_adde(kc::<V, HALF>(k, 2), v160);
        let v178 = v175.nmul_adde(kc::<V, HALF>(k, 4), v123);
        let v179 = v175.mul_adde(kc::<V, HALF>(k, 1), v158);
        let v180 = v175.nmul_adde(kc::<V, HALF>(k, 6), v167);
        let v181 = v173.nmul_adde(kc::<V, HALF>(k, 4), v179);
        let v182 = v175.nmul_adde(kc::<V, HALF>(k, 5), v161);
        let v183 = v175.mul_adde(kc::<V, HALF>(k, 3), v130);
        let v184 = v173.mul_adde(kc::<V, HALF>(k, 1), v182);
        let v185 = v175.mul_adde(kc::<V, HALF>(k, 0), v155);
        let v186 = v175.nmul_adde(kc::<V, HALF>(k, 7), v166);
        let v187 = v175 + v152;
        let v188 = v173.mul_adde(kc::<V, HALF>(k, 3), v178);
        let v189 = v173.nmul_adde(kc::<V, HALF>(k, 5), v185);
        let v190 = swap_re_im(v176);
        let v191 = v190.nmul_adde(kc::<V, HALF>(k, 13), v138);
        let v192 = v173.mul_adde(kc::<V, HALF>(k, 0), v177);
        let v193 = v173 + v187;
        let v194 = v173.mul_adde(kc::<V, HALF>(k, 2), v186);
        let v195 = v174.nmul_adde(kc::<V, HALF>(k, 8), v191);
        let v196 = v190.mul_adde(kc::<V, HALF>(k, 9), v131);
        let v197 = v173.nmul_adde(kc::<V, HALF>(k, 6), v183);
        let v198 = v173.nmul_adde(kc::<V, HALF>(k, 7), v180);
        let v199 = v190.mul_adde(kc::<V, HALF>(k, 15), v134);
        let v200 = v190.mul_adde(kc::<V, HALF>(k, 14), v171);
        let v201 = v174.mul_adde(kc::<V, HALF>(k, 13), v196);
        let v202 = v190.mul_adde(kc::<V, HALF>(k, 11), v169);
        let v203 = v190.nmul_adde(kc::<V, HALF>(k, 10), v159);
        let v204 = v190.nmul_adde(kc::<V, HALF>(k, 8), v168);
        let v205 = v190.mul_adde(kc::<V, HALF>(k, 12), v170);
        let v206 = v174.nmul_adde(kc::<V, HALF>(k, 11), v205);
        let v207 = v174.mul_adde(kc::<V, HALF>(k, 12), v204);
        let v208 = v174.nmul_adde(kc::<V, HALF>(k, 10), v199);
        let v209 = v174.mul_adde(kc::<V, HALF>(k, 14), v202);
        let v210 = v174.mul_adde(kc::<V, HALF>(k, 15), v200);
        let v211 = v174.nmul_adde(kc::<V, HALF>(k, 9), v203);
        let v212 = v192 + v211;
        let v213 = v192 - v211;
        let v214 = v188 - v206;
        let v215 = v188 + v206;
        let v216 = v181 - v207;
        let v217 = v181 + v207;
        let v218 = v198 + v210;
        let v219 = v198 - v210;
        let v220 = v184 - v195;
        let v221 = v184 + v195;
        let v222 = v189 + v201;
        let v223 = v189 - v201;
        let v224 = v194 - v208;
        let v225 = v194 + v208;
        let v226 = v197 - v209;
        let v227 = v197 + v209;
        let v228 = v10 + v24;
        let v229 = v10 - v24;
        let v230 = swap_re_im(v229);
        let v231 = v12 - v22;
        let v232 = v12 + v22;
        let v233 = swap_re_im(v231);
        let v234 = v4 - v30;
        let v235 = v4 + v30;
        let v236 = v235.nmul_adde(kc::<V, HALF>(k, 4), v61);
        let v237 = v235.mul_adde(kc::<V, HALF>(k, 3), v64);
        let v238 = v235.mul_adde(kc::<V, HALF>(k, 1), v66);
        let v239 = v55.mul_adde(kc::<V, HALF>(k, 0), v236);
        let v240 = v235.mul_adde(kc::<V, HALF>(k, 0), v67);
        let v241 = v55.nmul_adde(kc::<V, HALF>(k, 5), v237);
        let v242 = v235.mul_adde(kc::<V, HALF>(k, 2), v68);
        let v243 = swap_re_im(v234);
        let v244 = v52.nmul_adde(kc::<V, HALF>(k, 7), v241);
        let v245 = v235 + v65;
        let v246 = v55.mul_adde(kc::<V, HALF>(k, 2), v238);
        let v247 = v228.nmul_adde(kc::<V, HALF>(k, 6), v244);
        let v248 = v235.nmul_adde(kc::<V, HALF>(k, 7), v63);
        let v249 = v55 + v245;
        let v250 = v55.nmul_adde(kc::<V, HALF>(k, 4), v248);
        let v251 = v52 + v249;
        let v252 = v52.mul_adde(kc::<V, HALF>(k, 3), v246);
        let v253 = v228.nmul_adde(kc::<V, HALF>(k, 4), v252);
        let v254 = v55.mul_adde(kc::<V, HALF>(k, 3), v242);
        let v255 = v52.nmul_adde(kc::<V, HALF>(k, 6), v239);
        let v256 = v52.nmul_adde(kc::<V, HALF>(k, 5), v254);
        let v257 = v55.nmul_adde(kc::<V, HALF>(k, 6), v240);
        let v258 = v235.nmul_adde(kc::<V, HALF>(k, 6), v62);
        let v259 = v235.nmul_adde(kc::<V, HALF>(k, 5), v69);
        let v260 = v55.mul_adde(kc::<V, HALF>(k, 1), v258);
        let v261 = v55.nmul_adde(kc::<V, HALF>(k, 7), v259);
        let v262 = v52.nmul_adde(kc::<V, HALF>(k, 4), v261);
        let v263 = v228 + v251;
        let v264 = v232 + v263;
        let v265 = v52.mul_adde(kc::<V, HALF>(k, 1), v257);
        let v266 = v228.mul_adde(kc::<V, HALF>(k, 1), v262);
        let v267 = v232.nmul_adde(kc::<V, HALF>(k, 4), v247);
        let v268 = v232.mul_adde(kc::<V, HALF>(k, 0), v266);
        let v269 = v228.mul_adde(kc::<V, HALF>(k, 0), v256);
        let v270 = v228.mul_adde(kc::<V, HALF>(k, 3), v255);
        let v271 = v232.mul_adde(kc::<V, HALF>(k, 1), v270);
        let v272 = v52.mul_adde(kc::<V, HALF>(k, 2), v260);
        let v273 = v52.mul_adde(kc::<V, HALF>(k, 0), v250);
        let v274 = v232.nmul_adde(kc::<V, HALF>(k, 5), v253);
        let v275 = v232.nmul_adde(kc::<V, HALF>(k, 7), v269);
        let v276 = v228.nmul_adde(kc::<V, HALF>(k, 5), v265);
        let v277 = v228.nmul_adde(kc::<V, HALF>(k, 7), v272);
        let v278 = v228.mul_adde(kc::<V, HALF>(k, 2), v273);
        let v279 = v232.mul_adde(kc::<V, HALF>(k, 2), v276);
        let v280 = v232.nmul_adde(kc::<V, HALF>(k, 6), v278);
        let v281 = v232.mul_adde(kc::<V, HALF>(k, 3), v277);
        let v282 = v243 * kc::<V, HALF>(k, 12);
        let v283 = v60.mul_sube(kc::<V, HALF>(k, 13), v282);
        let v284 = v57.mul_adde(kc::<V, HALF>(k, 9), v283);
        let v285 = v54.mul_adde(kc::<V, HALF>(k, 14), v284);
        let v286 = v230.nmul_adde(kc::<V, HALF>(k, 11), v285);
        let v287 = v233.mul_adde(kc::<V, HALF>(k, 8), v286);
        let v288 = v243 * kc::<V, HALF>(k, 10);
        let v289 = v60.mul_sube(kc::<V, HALF>(k, 14), v288);
        let v290 = v57.mul_adde(kc::<V, HALF>(k, 11), v289);
        let v291 = v54.nmul_adde(kc::<V, HALF>(k, 13), v290);
        let v292 = v230.mul_adde(kc::<V, HALF>(k, 9), v291);
        let v293 = v233.mul_adde(kc::<V, HALF>(k, 15), v292);
        let v294 = v243 * kc::<V, HALF>(k, 11);
        let v295 = v60.mul_adde(kc::<V, HALF>(k, 8), v294);
        let v296 = v57.mul_adde(kc::<V, HALF>(k, 13), v295);
        let v297 = v54.mul_adde(kc::<V, HALF>(k, 15), v296);
        let v298 = v230.nmul_adde(kc::<V, HALF>(k, 14), v297);
        let v299 = v233.nmul_adde(kc::<V, HALF>(k, 12), v298);
        let v300 = v243 * kc::<V, HALF>(k, 13);
        let v301 = v60.mul_adde(kc::<V, HALF>(k, 10), v300);
        let v302 = v57.nmul_adde(kc::<V, HALF>(k, 15), v301);
        let v303 = v54.nmul_adde(kc::<V, HALF>(k, 12), v302);
        let v304 = v230.nmul_adde(kc::<V, HALF>(k, 8), v303);
        let v305 = v233.mul_adde(kc::<V, HALF>(k, 9), v304);
        let v306 = v243 * kc::<V, HALF>(k, 14);
        let v307 = v60.mul_sube(kc::<V, HALF>(k, 12), v306);
        let v308 = v57.nmul_adde(kc::<V, HALF>(k, 8), v307);
        let v309 = v54.mul_adde(kc::<V, HALF>(k, 10), v308);
        let v310 = v230.mul_adde(kc::<V, HALF>(k, 15), v309);
        let v311 = v233.nmul_adde(kc::<V, HALF>(k, 11), v310);
        let v312 = v243 * kc::<V, HALF>(k, 9);
        let v313 = v60.mul_sube(kc::<V, HALF>(k, 15), v312);
        let v314 = v57.mul_adde(kc::<V, HALF>(k, 14), v313);
        let v315 = v54.nmul_adde(kc::<V, HALF>(k, 8), v314);
        let v316 = v230.mul_adde(kc::<V, HALF>(k, 13), v315);
        let v317 = v233.nmul_adde(kc::<V, HALF>(k, 10), v316);
        let v318 = v243 * kc::<V, HALF>(k, 8);
        let v319 = v60.mul_adde(kc::<V, HALF>(k, 9), v318);
        let v320 = v57.mul_adde(kc::<V, HALF>(k, 10), v319);
        let v321 = v54.mul_adde(kc::<V, HALF>(k, 11), v320);
        let v322 = v243 * kc::<V, HALF>(k, 15);
        let v323 = v60.mul_adde(kc::<V, HALF>(k, 11), v322);
        let v324 = v57.nmul_adde(kc::<V, HALF>(k, 12), v323);
        let v325 = v54.nmul_adde(kc::<V, HALF>(k, 9), v324);
        let v326 = v230.mul_adde(kc::<V, HALF>(k, 12), v321);
        let v327 = v230.mul_adde(kc::<V, HALF>(k, 10), v325);
        let v328 = v233.mul_adde(kc::<V, HALF>(k, 14), v327);
        let v329 = v233.mul_adde(kc::<V, HALF>(k, 13), v326);
        let v330 = v14 - v20;
        let v331 = v14 + v20;
        let v332 = v331.nmul_adde(kc::<V, HALF>(k, 4), v279);
        let v333 = v331.nmul_adde(kc::<V, HALF>(k, 5), v280);
        let v334 = swap_re_im(v330);
        let v335 = v331.mul_adde(kc::<V, HALF>(k, 0), v281);
        let v336 = v334.mul_adde(kc::<V, HALF>(k, 15), v287);
        let v337 = v334.nmul_adde(kc::<V, HALF>(k, 13), v328);
        let v338 = v331.mul_adde(kc::<V, HALF>(k, 2), v267);
        let v339 = v331.nmul_adde(kc::<V, HALF>(k, 6), v274);
        let v340 = v334.mul_adde(kc::<V, HALF>(k, 11), v305);
        let v341 = v334.nmul_adde(kc::<V, HALF>(k, 10), v299);
        let v342 = v331.mul_adde(kc::<V, HALF>(k, 1), v275);
        let v343 = v334.nmul_adde(kc::<V, HALF>(k, 8), v293);
        let v344 = v334.mul_adde(kc::<V, HALF>(k, 12), v317);
        let v345 = v334.mul_adde(kc::<V, HALF>(k, 9), v311);
        let v346 = v334.mul_adde(kc::<V, HALF>(k, 14), v329);
        let v347 = v331 + v264;
        let v348 = v331.nmul_adde(kc::<V, HALF>(k, 7), v271);
        let v349 = v331.mul_adde(kc::<V, HALF>(k, 3), v268);
        let v350 = v16 - v18;
        let v351 = v16 + v18;
        let v352 = v351.mul_adde(kc::<V, HALF>(k, 3), v332);
        let v353 = v351.nmul_adde(kc::<V, HALF>(k, 7), v339);
        let v354 = v351.mul_adde(kc::<V, HALF>(k, 2), v348);
        let v355 = v351 + v347;
        let v356 = swap_re_im(v350);
        let v357 = v351.nmul_adde(kc::<V, HALF>(k, 6), v349);
        let v358 = v351.nmul_adde(kc::<V, HALF>(k, 5), v335);
        let v359 = v351.mul_adde(kc::<V, HALF>(k, 1), v333);
        let v360 = v355 - v193;
        let v361 = v355 + v193;
        let v362 = v356.nmul_adde(kc::<V, HALF>(k, 10), v336);
        let v363 = v351.nmul_adde(kc::<V, HALF>(k, 4), v342);
        let v364 = v351.mul_adde(kc::<V, HALF>(k, 0), v338);
        let v365 = v356.nmul_adde(kc::<V, HALF>(k, 8), v337);
        let v366 = v356.mul_adde(kc::<V, HALF>(k, 14), v340);
        let v367 = v356.nmul_adde(kc::<V, HALF>(k, 11), v344);
        let v368 = v356.mul_adde(kc::<V, HALF>(k, 13), v345);
        let v369 = v356.mul_adde(kc::<V, HALF>(k, 12), v343);
        let v370 = v356.nmul_adde(kc::<V, HALF>(k, 9), v341);
        let v371 = v356.mul_adde(kc::<V, HALF>(k, 15), v346);
        let v372 = v354 - v362;
        let v373 = v354 + v362;
        let v374 = v372 - v225;
        let v375 = v372 + v225;
        let v376 = v373 - v224;
        let v377 = v373 + v224;
        let v378 = v353 + v371;
        let v379 = v353 - v371;
        let v380 = v379 + v218;
        let v381 = v379 - v218;
        let v382 = v378 + v219;
        let v383 = v378 - v219;
        let v384 = v358 - v368;
        let v385 = v358 + v368;
        let v386 = v384 - v222;
        let v387 = v384 + v222;
        let v388 = v385 + v223;
        let v389 = v385 - v223;
        let v390 = v359 + v365;
        let v391 = v359 - v365;
        let v392 = v390 + v220;
        let v393 = v390 - v220;
        let v394 = v391 - v221;
        let v395 = v391 + v221;
        let v396 = v364 - v370;
        let v397 = v364 + v370;
        let v398 = v397 - v213;
        let v399 = v397 + v213;
        let v400 = v396 - v212;
        let v401 = v396 + v212;
        let v402 = v357 + v366;
        let v403 = v357 - v366;
        let v404 = v402 - v226;
        let v405 = v402 + v226;
        let v406 = v403 - v227;
        let v407 = v403 + v227;
        let v408 = v363 - v369;
        let v409 = v363 + v369;
        let v410 = v408 - v217;
        let v411 = v408 + v217;
        let v412 = v409 - v216;
        let v413 = v409 + v216;
        let v414 = v352 - v367;
        let v415 = v352 + v367;
        let v416 = v414 - v215;
        let v417 = v414 + v215;
        let v418 = v415 - v214;
        let v419 = v415 + v214;
        [v361, v383, v399, v404, v392, v389, v377, v412, v419, v416, v411, v374, v387, v394, v407, v400, v380, v360, v382, v398, v405, v393, v388, v376, v413, v418, v417, v410, v375, v386, v395, v406, v401, v381]
    }
}

/// `N = 38`: 470 ops, 18 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_table`]).
#[inline(always)]
pub unsafe fn dft38<V: Packed, const HALF: bool>(a: [V; 38], k: *const V::Element) -> [V; 38] {
    unsafe {
        let [v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34, v35, v36, v37] = a;
        let v38 = v18 + v20;
        let v39 = v18 - v20;
        let v40 = swap_re_im(v39);
        let v41 = v16 + v22;
        let v42 = v16 - v22;
        let v43 = swap_re_im(v42);
        let v44 = v14 + v24;
        let v45 = v14 - v24;
        let v46 = swap_re_im(v45);
        let v47 = v12 + v26;
        let v48 = v12 - v26;
        let v49 = swap_re_im(v48);
        let v50 = v10 + v28;
        let v51 = v10 - v28;
        let v52 = swap_re_im(v51);
        let v53 = v8 + v30;
        let v54 = v8 - v30;
        let v55 = swap_re_im(v54);
        let v56 = v6 + v32;
        let v57 = v6 - v32;
        let v58 = swap_re_im(v57);
        let v59 = v4 + v34;
        let v60 = v4 - v34;
        let v61 = swap_re_im(v60);
        let v62 = v2 + v36;
        let v63 = v2 - v36;
        let v64 = swap_re_im(v63);
        let v65 = v1 + v37;
        let v66 = v1 - v37;
        let v67 = swap_re_im(v66);
        let v68 = v3 + v35;
        let v69 = v3 - v35;
        let v70 = swap_re_im(v69);
        let v71 = v5 + v33;
        let v72 = v5 - v33;
        let v73 = swap_re_im(v72);
        let v74 = v7 + v31;
        let v75 = v7 - v31;
        let v76 = swap_re_im(v75);
        let v77 = v9 + v29;
        let v78 = v9 - v29;
        let v79 = swap_re_im(v78);
        let v80 = v11 + v27;
        let v81 = v11 - v27;
        let v82 = swap_re_im(v81);
        let v83 = v13 + v25;
        let v84 = v13 - v25;
        let v85 = swap_re_im(v84);
        let v86 = v15 + v23;
        let v87 = v15 - v23;
        let v88 = swap_re_im(v87);
        let v89 = v17 + v21;
        let v90 = v17 - v21;
        let v91 = swap_re_im(v90);
        let v92 = v0 + v62;
        let v93 = v59 + v92;
        let v94 = v56 + v93;
        let v95 = v53 + v94;
        let v96 = v50 + v95;
        let v97 = v47 + v96;
        let v98 = v44 + v97;
        let v99 = v41 + v98;
        let v100 = v38 + v99;
        let v101 = v19 + v89;
        let v102 = v86 + v101;
        let v103 = v83 + v102;
        let v104 = v80 + v103;
        let v105 = v77 + v104;
        let v106 = v74 + v105;
        let v107 = v71 + v106;
        let v108 = v68 + v107;
        let v109 = v65 + v108;
        let v110 = v100 + v109;
        let v111 = v100 - v109;
        let v112 = v62.mul_adde(kc::<V, HALF>(k, 0), v0);
        let v113 = v59.mul_adde(kc::<V, HALF>(k, 1), v112);
        let v114 = v56.mul_adde(kc::<V, HALF>(k, 2), v113);
        let v115 = v53.mul_adde(kc::<V, HALF>(k, 3), v114);
        let v116 = v50.nmul_adde(kc::<V, HALF>(k, 4), v115);
        let v117 = v47.nmul_adde(kc::<V, HALF>(k, 5), v116);
        let v118 = v44.nmul_adde(kc::<V, HALF>(k, 6), v117);
        let v119 = v41.nmul_adde(kc::<V, HALF>(k, 7), v118);
        let v120 = v38.nmul_adde(kc::<V, HALF>(k, 8), v119);
        let v121 = v61 * kc::<V, HALF>(k, 9);
        let v122 = v64.mul_adde(kc::<V, HALF>(k, 10), v121);
        let v123 = v58.mul_adde(kc::<V, HALF>(k, 11), v122);
        let v124 = v55.mul_adde(kc::<V, HALF>(k, 12), v123);
        let v125 = v52.mul_adde(kc::<V, HALF>(k, 13), v124);
        let v126 = v49.mul_adde(kc::<V, HALF>(k, 14), v125);
        let v127 = v46.mul_adde(kc::<V, HALF>(k, 15), v126);
        let v128 = v43.mul_adde(kc::<V, HALF>(k, 16), v127);
        let v129 = v40.mul_adde(kc::<V, HALF>(k, 17), v128);
        let v130 = v120 + v129;
        let v131 = v89.mul_adde(kc::<V, HALF>(k, 0), v19);
        let v132 = v86.mul_adde(kc::<V, HALF>(k, 1), v131);
        let v133 = v83.mul_adde(kc::<V, HALF>(k, 2), v132);
        let v134 = v80.mul_adde(kc::<V, HALF>(k, 3), v133);
        let v135 = v77.nmul_adde(kc::<V, HALF>(k, 4), v134);
        let v136 = v74.nmul_adde(kc::<V, HALF>(k, 5), v135);
        let v137 = v71.nmul_adde(kc::<V, HALF>(k, 6), v136);
        let v138 = v68.nmul_adde(kc::<V, HALF>(k, 7), v137);
        let v139 = v65.nmul_adde(kc::<V, HALF>(k, 8), v138);
        let v140 = v88 * kc::<V, HALF>(k, 9);
        let v141 = v91.mul_adde(kc::<V, HALF>(k, 10), v140);
        let v142 = v85.mul_adde(kc::<V, HALF>(k, 11), v141);
        let v143 = v82.mul_adde(kc::<V, HALF>(k, 12), v142);
        let v144 = v79.mul_adde(kc::<V, HALF>(k, 13), v143);
        let v145 = v76.mul_adde(kc::<V, HALF>(k, 14), v144);
        let v146 = v73.mul_adde(kc::<V, HALF>(k, 15), v145);
        let v147 = v70.mul_adde(kc::<V, HALF>(k, 16), v146);
        let v148 = v67.mul_adde(kc::<V, HALF>(k, 17), v147);
        let v149 = v139 - v148;
        let v150 = v130 - v149;
        let v151 = v130 + v149;
        let v152 = v120 - v129;
        let v153 = v139 + v148;
        let v154 = v152 + v153;
        let v155 = v152 - v153;
        let v156 = v62.mul_adde(kc::<V, HALF>(k, 1), v0);
        let v157 = v59.mul_adde(kc::<V, HALF>(k, 3), v156);
        let v158 = v56.nmul_adde(kc::<V, HALF>(k, 5), v157);
        let v159 = v53.nmul_adde(kc::<V, HALF>(k, 7), v158);
        let v160 = v50.nmul_adde(kc::<V, HALF>(k, 8), v159);
        let v161 = v47.nmul_adde(kc::<V, HALF>(k, 6), v160);
        let v162 = v44.nmul_adde(kc::<V, HALF>(k, 4), v161);
        let v163 = v41.mul_adde(kc::<V, HALF>(k, 2), v162);
        let v164 = v38.mul_adde(kc::<V, HALF>(k, 0), v163);
        let v165 = v61 * kc::<V, HALF>(k, 12);
        let v166 = v64.mul_adde(kc::<V, HALF>(k, 9), v165);
        let v167 = v58.mul_adde(kc::<V, HALF>(k, 14), v166);
        let v168 = v55.mul_adde(kc::<V, HALF>(k, 16), v167);
        let v169 = v52.nmul_adde(kc::<V, HALF>(k, 17), v168);
        let v170 = v49.nmul_adde(kc::<V, HALF>(k, 15), v169);
        let v171 = v46.nmul_adde(kc::<V, HALF>(k, 13), v170);
        let v172 = v43.nmul_adde(kc::<V, HALF>(k, 11), v171);
        let v173 = v40.nmul_adde(kc::<V, HALF>(k, 10), v172);
        let v174 = v164 + v173;
        let v175 = v89.mul_adde(kc::<V, HALF>(k, 1), v19);
        let v176 = v86.mul_adde(kc::<V, HALF>(k, 3), v175);
        let v177 = v83.nmul_adde(kc::<V, HALF>(k, 5), v176);
        let v178 = v80.nmul_adde(kc::<V, HALF>(k, 7), v177);
        let v179 = v77.nmul_adde(kc::<V, HALF>(k, 8), v178);
        let v180 = v74.nmul_adde(kc::<V, HALF>(k, 6), v179);
        let v181 = v71.nmul_adde(kc::<V, HALF>(k, 4), v180);
        let v182 = v68.mul_adde(kc::<V, HALF>(k, 2), v181);
        let v183 = v65.mul_adde(kc::<V, HALF>(k, 0), v182);
        let v184 = v88 * kc::<V, HALF>(k, 12);
        let v185 = v91.mul_adde(kc::<V, HALF>(k, 9), v184);
        let v186 = v85.mul_adde(kc::<V, HALF>(k, 14), v185);
        let v187 = v82.mul_adde(kc::<V, HALF>(k, 16), v186);
        let v188 = v79.nmul_adde(kc::<V, HALF>(k, 17), v187);
        let v189 = v76.nmul_adde(kc::<V, HALF>(k, 15), v188);
        let v190 = v73.nmul_adde(kc::<V, HALF>(k, 13), v189);
        let v191 = v70.nmul_adde(kc::<V, HALF>(k, 11), v190);
        let v192 = v67.nmul_adde(kc::<V, HALF>(k, 10), v191);
        let v193 = v183 - v192;
        let v194 = v174 + v193;
        let v195 = v174 - v193;
        let v196 = v164 - v173;
        let v197 = v183 + v192;
        let v198 = v196 - v197;
        let v199 = v196 + v197;
        let v200 = v62.mul_adde(kc::<V, HALF>(k, 2), v0);
        let v201 = v59.nmul_adde(kc::<V, HALF>(k, 5), v200);
        let v202 = v56.nmul_adde(kc::<V, HALF>(k, 8), v201);
        let v203 = v53.nmul_adde(kc::<V, HALF>(k, 6), v202);
        let v204 = v50.mul_adde(kc::<V, HALF>(k, 3), v203);
        let v205 = v47.mul_adde(kc::<V, HALF>(k, 0), v204);
        let v206 = v44.mul_adde(kc::<V, HALF>(k, 1), v205);
        let v207 = v41.nmul_adde(kc::<V, HALF>(k, 4), v206);
        let v208 = v38.nmul_adde(kc::<V, HALF>(k, 7), v207);
        let v209 = v61 * kc::<V, HALF>(k, 14);
        let v210 = v64.mul_adde(kc::<V, HALF>(k, 11), v209);
        let v211 = v58.mul_adde(kc::<V, HALF>(k, 17), v210);
        let v212 = v55.nmul_adde(kc::<V, HALF>(k, 15), v211);
        let v213 = v52.nmul_adde(kc::<V, HALF>(k, 12), v212);
        let v214 = v49.nmul_adde(kc::<V, HALF>(k, 10), v213);
        let v215 = v46.mul_adde(kc::<V, HALF>(k, 9), v214);
        let v216 = v43.mul_adde(kc::<V, HALF>(k, 13), v215);
        let v217 = v40.mul_adde(kc::<V, HALF>(k, 16), v216);
        let v218 = v208 + v217;
        let v219 = v89.mul_adde(kc::<V, HALF>(k, 2), v19);
        let v220 = v86.nmul_adde(kc::<V, HALF>(k, 5), v219);
        let v221 = v83.nmul_adde(kc::<V, HALF>(k, 8), v220);
        let v222 = v80.nmul_adde(kc::<V, HALF>(k, 6), v221);
        let v223 = v77.mul_adde(kc::<V, HALF>(k, 3), v222);
        let v224 = v74.mul_adde(kc::<V, HALF>(k, 0), v223);
        let v225 = v71.mul_adde(kc::<V, HALF>(k, 1), v224);
        let v226 = v68.nmul_adde(kc::<V, HALF>(k, 4), v225);
        let v227 = v65.nmul_adde(kc::<V, HALF>(k, 7), v226);
        let v228 = v88 * kc::<V, HALF>(k, 14);
        let v229 = v91.mul_adde(kc::<V, HALF>(k, 11), v228);
        let v230 = v85.mul_adde(kc::<V, HALF>(k, 17), v229);
        let v231 = v82.nmul_adde(kc::<V, HALF>(k, 15), v230);
        let v232 = v79.nmul_adde(kc::<V, HALF>(k, 12), v231);
        let v233 = v76.nmul_adde(kc::<V, HALF>(k, 10), v232);
        let v234 = v73.mul_adde(kc::<V, HALF>(k, 9), v233);
        let v235 = v70.mul_adde(kc::<V, HALF>(k, 13), v234);
        let v236 = v67.mul_adde(kc::<V, HALF>(k, 16), v235);
        let v237 = v227 - v236;
        let v238 = v218 - v237;
        let v239 = v218 + v237;
        let v240 = v208 - v217;
        let v241 = v227 + v236;
        let v242 = v240 + v241;
        let v243 = v240 - v241;
        let v244 = v62.mul_adde(kc::<V, HALF>(k, 3), v0);
        let v245 = v59.nmul_adde(kc::<V, HALF>(k, 7), v244);
        let v246 = v56.nmul_adde(kc::<V, HALF>(k, 6), v245);
        let v247 = v53.mul_adde(kc::<V, HALF>(k, 2), v246);
        let v248 = v50.mul_adde(kc::<V, HALF>(k, 0), v247);
        let v249 = v47.nmul_adde(kc::<V, HALF>(k, 4), v248);
        let v250 = v44.nmul_adde(kc::<V, HALF>(k, 8), v249);
        let v251 = v41.nmul_adde(kc::<V, HALF>(k, 5), v250);
        let v252 = v38.mul_adde(kc::<V, HALF>(k, 1), v251);
        let v253 = v61 * kc::<V, HALF>(k, 16);
        let v254 = v64.mul_adde(kc::<V, HALF>(k, 12), v253);
        let v255 = v58.nmul_adde(kc::<V, HALF>(k, 15), v254);
        let v256 = v55.nmul_adde(kc::<V, HALF>(k, 11), v255);
        let v257 = v52.mul_adde(kc::<V, HALF>(k, 10), v256);
        let v258 = v49.mul_adde(kc::<V, HALF>(k, 13), v257);
        let v259 = v46.mul_adde(kc::<V, HALF>(k, 17), v258);
        let v260 = v43.nmul_adde(kc::<V, HALF>(k, 14), v259);
        let v261 = v40.nmul_adde(kc::<V, HALF>(k, 9), v260);
        let v262 = v252 + v261;
        let v263 = v89.mul_adde(kc::<V, HALF>(k, 3), v19);
        let v264 = v86.nmul_adde(kc::<V, HALF>(k, 7), v263);
        let v265 = v83.nmul_adde(kc::<V, HALF>(k, 6), v264);
        let v266 = v80.mul_adde(kc::<V, HALF>(k, 2), v265);
        let v267 = v77.mul_adde(kc::<V, HALF>(k, 0), v266);
        let v268 = v74.nmul_adde(kc::<V, HALF>(k, 4), v267);
        let v269 = v71.nmul_adde(kc::<V, HALF>(k, 8), v268);
        let v270 = v68.nmul_adde(kc::<V, HALF>(k, 5), v269);
        let v271 = v65.mul_adde(kc::<V, HALF>(k, 1), v270);
        let v272 = v88 * kc::<V, HALF>(k, 16);
        let v273 = v91.mul_adde(kc::<V, HALF>(k, 12), v272);
        let v274 = v85.nmul_adde(kc::<V, HALF>(k, 15), v273);
        let v275 = v82.nmul_adde(kc::<V, HALF>(k, 11), v274);
        let v276 = v79.mul_adde(kc::<V, HALF>(k, 10), v275);
        let v277 = v76.mul_adde(kc::<V, HALF>(k, 13), v276);
        let v278 = v73.mul_adde(kc::<V, HALF>(k, 17), v277);
        let v279 = v70.nmul_adde(kc::<V, HALF>(k, 14), v278);
        let v280 = v67.nmul_adde(kc::<V, HALF>(k, 9), v279);
        let v281 = v271 - v280;
        let v282 = v262 + v281;
        let v283 = v262 - v281;
        let v284 = v252 - v261;
        let v285 = v271 + v280;
        let v286 = v284 - v285;
        let v287 = v284 + v285;
        let v288 = v62.nmul_adde(kc::<V, HALF>(k, 4), v0);
        let v289 = v59.nmul_adde(kc::<V, HALF>(k, 8), v288);
        let v290 = v56.mul_adde(kc::<V, HALF>(k, 3), v289);
        let v291 = v53.mul_adde(kc::<V, HALF>(k, 0), v290);
        let v292 = v50.nmul_adde(kc::<V, HALF>(k, 5), v291);
        let v293 = v47.nmul_adde(kc::<V, HALF>(k, 7), v292);
        let v294 = v44.mul_adde(kc::<V, HALF>(k, 2), v293);
        let v295 = v41.mul_adde(kc::<V, HALF>(k, 1), v294);
        let v296 = v38.nmul_adde(kc::<V, HALF>(k, 6), v295);
        let v297 = v61 * kc::<V, HALF>(k, 17);
        let v298 = v64.mul_sube(kc::<V, HALF>(k, 13), v297);
        let v299 = v58.nmul_adde(kc::<V, HALF>(k, 12), v298);
        let v300 = v55.mul_adde(kc::<V, HALF>(k, 10), v299);
        let v301 = v52.mul_adde(kc::<V, HALF>(k, 14), v300);
        let v302 = v49.nmul_adde(kc::<V, HALF>(k, 16), v301);
        let v303 = v46.nmul_adde(kc::<V, HALF>(k, 11), v302);
        let v304 = v43.mul_adde(kc::<V, HALF>(k, 9), v303);
        let v305 = v40.mul_adde(kc::<V, HALF>(k, 15), v304);
        let v306 = v296 + v305;
        let v307 = v89.nmul_adde(kc::<V, HALF>(k, 4), v19);
        let v308 = v86.nmul_adde(kc::<V, HALF>(k, 8), v307);
        let v309 = v83.mul_adde(kc::<V, HALF>(k, 3), v308);
        let v310 = v80.mul_adde(kc::<V, HALF>(k, 0), v309);
        let v311 = v77.nmul_adde(kc::<V, HALF>(k, 5), v310);
        let v312 = v74.nmul_adde(kc::<V, HALF>(k, 7), v311);
        let v313 = v71.mul_adde(kc::<V, HALF>(k, 2), v312);
        let v314 = v68.mul_adde(kc::<V, HALF>(k, 1), v313);
        let v315 = v65.nmul_adde(kc::<V, HALF>(k, 6), v314);
        let v316 = v88 * kc::<V, HALF>(k, 17);
        let v317 = v91.mul_sube(kc::<V, HALF>(k, 13), v316);
        let v318 = v85.nmul_adde(kc::<V, HALF>(k, 12), v317);
        let v319 = v82.mul_adde(kc::<V, HALF>(k, 10), v318);
        let v320 = v79.mul_adde(kc::<V, HALF>(k, 14), v319);
        let v321 = v76.nmul_adde(kc::<V, HALF>(k, 16), v320);
        let v322 = v73.nmul_adde(kc::<V, HALF>(k, 11), v321);
        let v323 = v70.mul_adde(kc::<V, HALF>(k, 9), v322);
        let v324 = v67.mul_adde(kc::<V, HALF>(k, 15), v323);
        let v325 = v315 - v324;
        let v326 = v306 - v325;
        let v327 = v306 + v325;
        let v328 = v296 - v305;
        let v329 = v315 + v324;
        let v330 = v328 + v329;
        let v331 = v328 - v329;
        let v332 = v62.nmul_adde(kc::<V, HALF>(k, 5), v0);
        let v333 = v59.nmul_adde(kc::<V, HALF>(k, 6), v332);
        let v334 = v56.mul_adde(kc::<V, HALF>(k, 0), v333);
        let v335 = v53.nmul_adde(kc::<V, HALF>(k, 4), v334);
        let v336 = v50.nmul_adde(kc::<V, HALF>(k, 7), v335);
        let v337 = v47.mul_adde(kc::<V, HALF>(k, 1), v336);
        let v338 = v44.mul_adde(kc::<V, HALF>(k, 3), v337);
        let v339 = v41.nmul_adde(kc::<V, HALF>(k, 8), v338);
        let v340 = v38.mul_adde(kc::<V, HALF>(k, 2), v339);
        let v341 = v61 * kc::<V, HALF>(k, 15);
        let v342 = v64.mul_sube(kc::<V, HALF>(k, 14), v341);
        let v343 = v58.nmul_adde(kc::<V, HALF>(k, 10), v342);
        let v344 = v55.mul_adde(kc::<V, HALF>(k, 13), v343);
        let v345 = v52.nmul_adde(kc::<V, HALF>(k, 16), v344);
        let v346 = v49.nmul_adde(kc::<V, HALF>(k, 9), v345);
        let v347 = v46.mul_adde(kc::<V, HALF>(k, 12), v346);
        let v348 = v43.nmul_adde(kc::<V, HALF>(k, 17), v347);
        let v349 = v40.nmul_adde(kc::<V, HALF>(k, 11), v348);
        let v350 = v340 + v349;
        let v351 = v89.nmul_adde(kc::<V, HALF>(k, 5), v19);
        let v352 = v86.nmul_adde(kc::<V, HALF>(k, 6), v351);
        let v353 = v83.mul_adde(kc::<V, HALF>(k, 0), v352);
        let v354 = v80.nmul_adde(kc::<V, HALF>(k, 4), v353);
        let v355 = v77.nmul_adde(kc::<V, HALF>(k, 7), v354);
        let v356 = v74.mul_adde(kc::<V, HALF>(k, 1), v355);
        let v357 = v71.mul_adde(kc::<V, HALF>(k, 3), v356);
        let v358 = v68.nmul_adde(kc::<V, HALF>(k, 8), v357);
        let v359 = v65.mul_adde(kc::<V, HALF>(k, 2), v358);
        let v360 = v88 * kc::<V, HALF>(k, 15);
        let v361 = v91.mul_sube(kc::<V, HALF>(k, 14), v360);
        let v362 = v85.nmul_adde(kc::<V, HALF>(k, 10), v361);
        let v363 = v82.mul_adde(kc::<V, HALF>(k, 13), v362);
        let v364 = v79.nmul_adde(kc::<V, HALF>(k, 16), v363);
        let v365 = v76.nmul_adde(kc::<V, HALF>(k, 9), v364);
        let v366 = v73.mul_adde(kc::<V, HALF>(k, 12), v365);
        let v367 = v70.nmul_adde(kc::<V, HALF>(k, 17), v366);
        let v368 = v67.nmul_adde(kc::<V, HALF>(k, 11), v367);
        let v369 = v359 - v368;
        let v370 = v350 + v369;
        let v371 = v350 - v369;
        let v372 = v340 - v349;
        let v373 = v359 + v368;
        let v374 = v372 - v373;
        let v375 = v372 + v373;
        let v376 = v62.nmul_adde(kc::<V, HALF>(k, 6), v0);
        let v377 = v59.nmul_adde(kc::<V, HALF>(k, 4), v376);
        let v378 = v56.mul_adde(kc::<V, HALF>(k, 1), v377);
        let v379 = v53.nmul_adde(kc::<V, HALF>(k, 8), v378);
        let v380 = v50.mul_adde(kc::<V, HALF>(k, 2), v379);
        let v381 = v47.mul_adde(kc::<V, HALF>(k, 3), v380);
        let v382 = v44.nmul_adde(kc::<V, HALF>(k, 7), v381);
        let v383 = v41.mul_adde(kc::<V, HALF>(k, 0), v382);
        let v384 = v38.nmul_adde(kc::<V, HALF>(k, 5), v383);
        let v385 = v61 * kc::<V, HALF>(k, 13);
        let v386 = v64.mul_sube(kc::<V, HALF>(k, 15), v385);
        let v387 = v58.mul_adde(kc::<V, HALF>(k, 9), v386);
        let v388 = v55.mul_adde(kc::<V, HALF>(k, 17), v387);
        let v389 = v52.nmul_adde(kc::<V, HALF>(k, 11), v388);
        let v390 = v49.mul_adde(kc::<V, HALF>(k, 12), v389);
        let v391 = v46.nmul_adde(kc::<V, HALF>(k, 16), v390);
        let v392 = v43.nmul_adde(kc::<V, HALF>(k, 10), v391);
        let v393 = v40.mul_adde(kc::<V, HALF>(k, 14), v392);
        let v394 = v384 + v393;
        let v395 = v89.nmul_adde(kc::<V, HALF>(k, 6), v19);
        let v396 = v86.nmul_adde(kc::<V, HALF>(k, 4), v395);
        let v397 = v83.mul_adde(kc::<V, HALF>(k, 1), v396);
        let v398 = v80.nmul_adde(kc::<V, HALF>(k, 8), v397);
        let v399 = v77.mul_adde(kc::<V, HALF>(k, 2), v398);
        let v400 = v74.mul_adde(kc::<V, HALF>(k, 3), v399);
        let v401 = v71.nmul_adde(kc::<V, HALF>(k, 7), v400);
        let v402 = v68.mul_adde(kc::<V, HALF>(k, 0), v401);
        let v403 = v65.nmul_adde(kc::<V, HALF>(k, 5), v402);
        let v404 = v88 * kc::<V, HALF>(k, 13);
        let v405 = v91.mul_sube(kc::<V, HALF>(k, 15), v404);
        let v406 = v85.mul_adde(kc::<V, HALF>(k, 9), v405);
        let v407 = v82.mul_adde(kc::<V, HALF>(k, 17), v406);
        let v408 = v79.nmul_adde(kc::<V, HALF>(k, 11), v407);
        let v409 = v76.mul_adde(kc::<V, HALF>(k, 12), v408);
        let v410 = v73.nmul_adde(kc::<V, HALF>(k, 16), v409);
        let v411 = v70.nmul_adde(kc::<V, HALF>(k, 10), v410);
        let v412 = v67.mul_adde(kc::<V, HALF>(k, 14), v411);
        let v413 = v403 - v412;
        let v414 = v394 - v413;
        let v415 = v394 + v413;
        let v416 = v384 - v393;
        let v417 = v403 + v412;
        let v418 = v416 + v417;
        let v419 = v416 - v417;
        let v420 = v62.nmul_adde(kc::<V, HALF>(k, 7), v0);
        let v421 = v59.mul_adde(kc::<V, HALF>(k, 2), v420);
        let v422 = v56.nmul_adde(kc::<V, HALF>(k, 4), v421);
        let v423 = v53.nmul_adde(kc::<V, HALF>(k, 5), v422);
        let v424 = v50.mul_adde(kc::<V, HALF>(k, 1), v423);
        let v425 = v47.nmul_adde(kc::<V, HALF>(k, 8), v424);
        let v426 = v44.mul_adde(kc::<V, HALF>(k, 0), v425);
        let v427 = v41.nmul_adde(kc::<V, HALF>(k, 6), v426);
        let v428 = v38.mul_adde(kc::<V, HALF>(k, 3), v427);
        let v429 = v61 * kc::<V, HALF>(k, 11);
        let v430 = v64.mul_sube(kc::<V, HALF>(k, 16), v429);
        let v431 = v58.mul_adde(kc::<V, HALF>(k, 13), v430);
        let v432 = v55.nmul_adde(kc::<V, HALF>(k, 14), v431);
        let v433 = v52.mul_adde(kc::<V, HALF>(k, 9), v432);
        let v434 = v49.nmul_adde(kc::<V, HALF>(k, 17), v433);
        let v435 = v46.nmul_adde(kc::<V, HALF>(k, 10), v434);
        let v436 = v43.mul_adde(kc::<V, HALF>(k, 15), v435);
        let v437 = v40.nmul_adde(kc::<V, HALF>(k, 12), v436);
        let v438 = v428 - v437;
        let v439 = v428 + v437;
        let v440 = v89.nmul_adde(kc::<V, HALF>(k, 7), v19);
        let v441 = v86.mul_adde(kc::<V, HALF>(k, 2), v440);
        let v442 = v83.nmul_adde(kc::<V, HALF>(k, 4), v441);
        let v443 = v80.nmul_adde(kc::<V, HALF>(k, 5), v442);
        let v444 = v77.mul_adde(kc::<V, HALF>(k, 1), v443);
        let v445 = v74.nmul_adde(kc::<V, HALF>(k, 8), v444);
        let v446 = v71.mul_adde(kc::<V, HALF>(k, 0), v445);
        let v447 = v68.nmul_adde(kc::<V, HALF>(k, 6), v446);
        let v448 = v65.mul_adde(kc::<V, HALF>(k, 3), v447);
        let v449 = v88 * kc::<V, HALF>(k, 11);
        let v450 = v91.mul_sube(kc::<V, HALF>(k, 16), v449);
        let v451 = v85.mul_adde(kc::<V, HALF>(k, 13), v450);
        let v452 = v82.nmul_adde(kc::<V, HALF>(k, 14), v451);
        let v453 = v79.mul_adde(kc::<V, HALF>(k, 9), v452);
        let v454 = v76.nmul_adde(kc::<V, HALF>(k, 17), v453);
        let v455 = v73.nmul_adde(kc::<V, HALF>(k, 10), v454);
        let v456 = v70.mul_adde(kc::<V, HALF>(k, 15), v455);
        let v457 = v67.nmul_adde(kc::<V, HALF>(k, 12), v456);
        let v458 = v448 + v457;
        let v459 = v448 - v457;
        let v460 = v439 + v459;
        let v461 = v439 - v459;
        let v462 = v438 - v458;
        let v463 = v438 + v458;
        let v464 = v62.nmul_adde(kc::<V, HALF>(k, 8), v0);
        let v465 = v59.mul_adde(kc::<V, HALF>(k, 0), v464);
        let v466 = v56.nmul_adde(kc::<V, HALF>(k, 7), v465);
        let v467 = v53.mul_adde(kc::<V, HALF>(k, 1), v466);
        let v468 = v50.nmul_adde(kc::<V, HALF>(k, 6), v467);
        let v469 = v47.mul_adde(kc::<V, HALF>(k, 2), v468);
        let v470 = v44.nmul_adde(kc::<V, HALF>(k, 5), v469);
        let v471 = v41.mul_adde(kc::<V, HALF>(k, 3), v470);
        let v472 = v38.nmul_adde(kc::<V, HALF>(k, 4), v471);
        let v473 = v61 * kc::<V, HALF>(k, 10);
        let v474 = v64.mul_sube(kc::<V, HALF>(k, 17), v473);
        let v475 = v58.mul_adde(kc::<V, HALF>(k, 16), v474);
        let v476 = v55.nmul_adde(kc::<V, HALF>(k, 9), v475);
        let v477 = v52.mul_adde(kc::<V, HALF>(k, 15), v476);
        let v478 = v49.nmul_adde(kc::<V, HALF>(k, 11), v477);
        let v479 = v46.mul_adde(kc::<V, HALF>(k, 14), v478);
        let v480 = v43.nmul_adde(kc::<V, HALF>(k, 12), v479);
        let v481 = v40.mul_adde(kc::<V, HALF>(k, 13), v480);
        let v482 = v472 + v481;
        let v483 = v89.nmul_adde(kc::<V, HALF>(k, 8), v19);
        let v484 = v86.mul_adde(kc::<V, HALF>(k, 0), v483);
        let v485 = v83.nmul_adde(kc::<V, HALF>(k, 7), v484);
        let v486 = v80.mul_adde(kc::<V, HALF>(k, 1), v485);
        let v487 = v77.nmul_adde(kc::<V, HALF>(k, 6), v486);
        let v488 = v74.mul_adde(kc::<V, HALF>(k, 2), v487);
        let v489 = v71.nmul_adde(kc::<V, HALF>(k, 5), v488);
        let v490 = v68.mul_adde(kc::<V, HALF>(k, 3), v489);
        let v491 = v65.nmul_adde(kc::<V, HALF>(k, 4), v490);
        let v492 = v88 * kc::<V, HALF>(k, 10);
        let v493 = v91.mul_sube(kc::<V, HALF>(k, 17), v492);
        let v494 = v85.mul_adde(kc::<V, HALF>(k, 16), v493);
        let v495 = v82.nmul_adde(kc::<V, HALF>(k, 9), v494);
        let v496 = v79.mul_adde(kc::<V, HALF>(k, 15), v495);
        let v497 = v76.nmul_adde(kc::<V, HALF>(k, 11), v496);
        let v498 = v73.mul_adde(kc::<V, HALF>(k, 14), v497);
        let v499 = v70.nmul_adde(kc::<V, HALF>(k, 12), v498);
        let v500 = v67.mul_adde(kc::<V, HALF>(k, 13), v499);
        let v501 = v491 - v500;
        let v502 = v482 - v501;
        let v503 = v482 + v501;
        let v504 = v472 - v481;
        let v505 = v491 + v500;
        let v506 = v504 + v505;
        let v507 = v504 - v505;
        [v110, v150, v194, v238, v282, v326, v370, v414, v460, v502, v506, v462, v418, v374, v330, v286, v242, v198, v154, v111, v151, v195, v239, v283, v327, v371, v415, v461, v503, v507, v463, v419, v375, v331, v287, v243, v199, v155]
    }
}

/// `N = 46`: 662 ops, 22 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_table`]).
#[inline(always)]
pub unsafe fn dft46<V: Packed, const HALF: bool>(a: [V; 46], k: *const V::Element) -> [V; 46] {
    unsafe {
        let [v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34, v35, v36, v37, v38, v39, v40, v41, v42, v43, v44, v45] = a;
        let v46 = v22 + v24;
        let v47 = v22 - v24;
        let v48 = swap_re_im(v47);
        let v49 = v20 + v26;
        let v50 = v20 - v26;
        let v51 = swap_re_im(v50);
        let v52 = v18 + v28;
        let v53 = v18 - v28;
        let v54 = swap_re_im(v53);
        let v55 = v16 + v30;
        let v56 = v16 - v30;
        let v57 = swap_re_im(v56);
        let v58 = v14 + v32;
        let v59 = v14 - v32;
        let v60 = swap_re_im(v59);
        let v61 = v12 + v34;
        let v62 = v12 - v34;
        let v63 = swap_re_im(v62);
        let v64 = v10 + v36;
        let v65 = v10 - v36;
        let v66 = swap_re_im(v65);
        let v67 = v8 + v38;
        let v68 = v8 - v38;
        let v69 = swap_re_im(v68);
        let v70 = v6 + v40;
        let v71 = v6 - v40;
        let v72 = swap_re_im(v71);
        let v73 = v4 + v42;
        let v74 = v4 - v42;
        let v75 = swap_re_im(v74);
        let v76 = v2 + v44;
        let v77 = v2 - v44;
        let v78 = swap_re_im(v77);
        let v79 = v1 + v45;
        let v80 = v1 - v45;
        let v81 = swap_re_im(v80);
        let v82 = v3 + v43;
        let v83 = v3 - v43;
        let v84 = swap_re_im(v83);
        let v85 = v5 + v41;
        let v86 = v5 - v41;
        let v87 = swap_re_im(v86);
        let v88 = v7 + v39;
        let v89 = v7 - v39;
        let v90 = swap_re_im(v89);
        let v91 = v9 + v37;
        let v92 = v9 - v37;
        let v93 = swap_re_im(v92);
        let v94 = v11 + v35;
        let v95 = v11 - v35;
        let v96 = swap_re_im(v95);
        let v97 = v13 + v33;
        let v98 = v13 - v33;
        let v99 = swap_re_im(v98);
        let v100 = v15 + v31;
        let v101 = v15 - v31;
        let v102 = swap_re_im(v101);
        let v103 = v17 + v29;
        let v104 = v17 - v29;
        let v105 = swap_re_im(v104);
        let v106 = v19 + v27;
        let v107 = v19 - v27;
        let v108 = swap_re_im(v107);
        let v109 = v21 + v25;
        let v110 = v21 - v25;
        let v111 = swap_re_im(v110);
        let v112 = v0 + v76;
        let v113 = v73 + v112;
        let v114 = v70 + v113;
        let v115 = v67 + v114;
        let v116 = v64 + v115;
        let v117 = v61 + v116;
        let v118 = v58 + v117;
        let v119 = v55 + v118;
        let v120 = v52 + v119;
        let v121 = v49 + v120;
        let v122 = v46 + v121;
        let v123 = v23 + v109;
        let v124 = v106 + v123;
        let v125 = v103 + v124;
        let v126 = v100 + v125;
        let v127 = v97 + v126;
        let v128 = v94 + v127;
        let v129 = v91 + v128;
        let v130 = v88 + v129;
        let v131 = v85 + v130;
        let v132 = v82 + v131;
        let v133 = v79 + v132;
        let v134 = v122 + v133;
        let v135 = v122 - v133;
        let v136 = v76.mul_adde(kc::<V, HALF>(k, 0), v0);
        let v137 = v73.mul_adde(kc::<V, HALF>(k, 1), v136);
        let v138 = v70.mul_adde(kc::<V, HALF>(k, 2), v137);
        let v139 = v67.mul_adde(kc::<V, HALF>(k, 3), v138);
        let v140 = v64.mul_adde(kc::<V, HALF>(k, 4), v139);
        let v141 = v61.nmul_adde(kc::<V, HALF>(k, 5), v140);
        let v142 = v58.nmul_adde(kc::<V, HALF>(k, 6), v141);
        let v143 = v55.nmul_adde(kc::<V, HALF>(k, 7), v142);
        let v144 = v52.nmul_adde(kc::<V, HALF>(k, 8), v143);
        let v145 = v49.nmul_adde(kc::<V, HALF>(k, 9), v144);
        let v146 = v46.nmul_adde(kc::<V, HALF>(k, 10), v145);
        let v147 = v75 * kc::<V, HALF>(k, 11);
        let v148 = v78.mul_adde(kc::<V, HALF>(k, 12), v147);
        let v149 = v72.mul_adde(kc::<V, HALF>(k, 13), v148);
        let v150 = v69.mul_adde(kc::<V, HALF>(k, 14), v149);
        let v151 = v66.mul_adde(kc::<V, HALF>(k, 15), v150);
        let v152 = v63.mul_adde(kc::<V, HALF>(k, 16), v151);
        let v153 = v60.mul_adde(kc::<V, HALF>(k, 17), v152);
        let v154 = v57.mul_adde(kc::<V, HALF>(k, 18), v153);
        let v155 = v54.mul_adde(kc::<V, HALF>(k, 19), v154);
        let v156 = v51.mul_adde(kc::<V, HALF>(k, 20), v155);
        let v157 = v48.mul_adde(kc::<V, HALF>(k, 21), v156);
        let v158 = v146 + v157;
        let v159 = v109.mul_adde(kc::<V, HALF>(k, 0), v23);
        let v160 = v106.mul_adde(kc::<V, HALF>(k, 1), v159);
        let v161 = v103.mul_adde(kc::<V, HALF>(k, 2), v160);
        let v162 = v100.mul_adde(kc::<V, HALF>(k, 3), v161);
        let v163 = v97.mul_adde(kc::<V, HALF>(k, 4), v162);
        let v164 = v94.nmul_adde(kc::<V, HALF>(k, 5), v163);
        let v165 = v91.nmul_adde(kc::<V, HALF>(k, 6), v164);
        let v166 = v88.nmul_adde(kc::<V, HALF>(k, 7), v165);
        let v167 = v85.nmul_adde(kc::<V, HALF>(k, 8), v166);
        let v168 = v82.nmul_adde(kc::<V, HALF>(k, 9), v167);
        let v169 = v79.nmul_adde(kc::<V, HALF>(k, 10), v168);
        let v170 = v108 * kc::<V, HALF>(k, 11);
        let v171 = v111.mul_adde(kc::<V, HALF>(k, 12), v170);
        let v172 = v105.mul_adde(kc::<V, HALF>(k, 13), v171);
        let v173 = v102.mul_adde(kc::<V, HALF>(k, 14), v172);
        let v174 = v99.mul_adde(kc::<V, HALF>(k, 15), v173);
        let v175 = v96.mul_adde(kc::<V, HALF>(k, 16), v174);
        let v176 = v93.mul_adde(kc::<V, HALF>(k, 17), v175);
        let v177 = v90.mul_adde(kc::<V, HALF>(k, 18), v176);
        let v178 = v87.mul_adde(kc::<V, HALF>(k, 19), v177);
        let v179 = v84.mul_adde(kc::<V, HALF>(k, 20), v178);
        let v180 = v81.mul_adde(kc::<V, HALF>(k, 21), v179);
        let v181 = v169 - v180;
        let v182 = v158 - v181;
        let v183 = v158 + v181;
        let v184 = v146 - v157;
        let v185 = v169 + v180;
        let v186 = v184 + v185;
        let v187 = v184 - v185;
        let v188 = v76.mul_adde(kc::<V, HALF>(k, 1), v0);
        let v189 = v73.mul_adde(kc::<V, HALF>(k, 3), v188);
        let v190 = v70.nmul_adde(kc::<V, HALF>(k, 5), v189);
        let v191 = v67.nmul_adde(kc::<V, HALF>(k, 7), v190);
        let v192 = v64.nmul_adde(kc::<V, HALF>(k, 9), v191);
        let v193 = v61.nmul_adde(kc::<V, HALF>(k, 10), v192);
        let v194 = v58.nmul_adde(kc::<V, HALF>(k, 8), v193);
        let v195 = v55.nmul_adde(kc::<V, HALF>(k, 6), v194);
        let v196 = v52.mul_adde(kc::<V, HALF>(k, 4), v195);
        let v197 = v49.mul_adde(kc::<V, HALF>(k, 2), v196);
        let v198 = v46.mul_adde(kc::<V, HALF>(k, 0), v197);
        let v199 = v75 * kc::<V, HALF>(k, 14);
        let v200 = v78.mul_adde(kc::<V, HALF>(k, 11), v199);
        let v201 = v72.mul_adde(kc::<V, HALF>(k, 16), v200);
        let v202 = v69.mul_adde(kc::<V, HALF>(k, 18), v201);
        let v203 = v66.mul_adde(kc::<V, HALF>(k, 20), v202);
        let v204 = v63.nmul_adde(kc::<V, HALF>(k, 21), v203);
        let v205 = v60.nmul_adde(kc::<V, HALF>(k, 19), v204);
        let v206 = v57.nmul_adde(kc::<V, HALF>(k, 17), v205);
        let v207 = v54.nmul_adde(kc::<V, HALF>(k, 15), v206);
        let v208 = v51.nmul_adde(kc::<V, HALF>(k, 13), v207);
        let v209 = v48.nmul_adde(kc::<V, HALF>(k, 12), v208);
        let v210 = v198 + v209;
        let v211 = v109.mul_adde(kc::<V, HALF>(k, 1), v23);
        let v212 = v106.mul_adde(kc::<V, HALF>(k, 3), v211);
        let v213 = v103.nmul_adde(kc::<V, HALF>(k, 5), v212);
        let v214 = v100.nmul_adde(kc::<V, HALF>(k, 7), v213);
        let v215 = v97.nmul_adde(kc::<V, HALF>(k, 9), v214);
        let v216 = v94.nmul_adde(kc::<V, HALF>(k, 10), v215);
        let v217 = v91.nmul_adde(kc::<V, HALF>(k, 8), v216);
        let v218 = v88.nmul_adde(kc::<V, HALF>(k, 6), v217);
        let v219 = v85.mul_adde(kc::<V, HALF>(k, 4), v218);
        let v220 = v82.mul_adde(kc::<V, HALF>(k, 2), v219);
        let v221 = v79.mul_adde(kc::<V, HALF>(k, 0), v220);
        let v222 = v108 * kc::<V, HALF>(k, 14);
        let v223 = v111.mul_adde(kc::<V, HALF>(k, 11), v222);
        let v224 = v105.mul_adde(kc::<V, HALF>(k, 16), v223);
        let v225 = v102.mul_adde(kc::<V, HALF>(k, 18), v224);
        let v226 = v99.mul_adde(kc::<V, HALF>(k, 20), v225);
        let v227 = v96.nmul_adde(kc::<V, HALF>(k, 21), v226);
        let v228 = v93.nmul_adde(kc::<V, HALF>(k, 19), v227);
        let v229 = v90.nmul_adde(kc::<V, HALF>(k, 17), v228);
        let v230 = v87.nmul_adde(kc::<V, HALF>(k, 15), v229);
        let v231 = v84.nmul_adde(kc::<V, HALF>(k, 13), v230);
        let v232 = v81.nmul_adde(kc::<V, HALF>(k, 12), v231);
        let v233 = v221 - v232;
        let v234 = v210 + v233;
        let v235 = v210 - v233;
        let v236 = v198 - v209;
        let v237 = v221 + v232;
        let v238 = v236 - v237;
        let v239 = v236 + v237;
        let v240 = v76.mul_adde(kc::<V, HALF>(k, 2), v0);
        let v241 = v73.nmul_adde(kc::<V, HALF>(k, 5), v240);
        let v242 = v70.nmul_adde(kc::<V, HALF>(k, 8), v241);
        let v243 = v67.nmul_adde(kc::<V, HALF>(k, 10), v242);
        let v244 = v64.nmul_adde(kc::<V, HALF>(k, 7), v243);
        let v245 = v61.mul_adde(kc::<V, HALF>(k, 4), v244);
        let v246 = v58.mul_adde(kc::<V, HALF>(k, 1), v245);
        let v247 = v55.mul_adde(kc::<V, HALF>(k, 0), v246);
        let v248 = v52.mul_adde(kc::<V, HALF>(k, 3), v247);
        let v249 = v49.nmul_adde(kc::<V, HALF>(k, 6), v248);
        let v250 = v46.nmul_adde(kc::<V, HALF>(k, 9), v249);
        let v251 = v75 * kc::<V, HALF>(k, 16);
        let v252 = v78.mul_adde(kc::<V, HALF>(k, 13), v251);
        let v253 = v72.mul_adde(kc::<V, HALF>(k, 19), v252);
        let v254 = v69.nmul_adde(kc::<V, HALF>(k, 21), v253);
        let v255 = v66.nmul_adde(kc::<V, HALF>(k, 18), v254);
        let v256 = v63.nmul_adde(kc::<V, HALF>(k, 15), v255);
        let v257 = v60.nmul_adde(kc::<V, HALF>(k, 11), v256);
        let v258 = v57.mul_adde(kc::<V, HALF>(k, 12), v257);
        let v259 = v54.mul_adde(kc::<V, HALF>(k, 14), v258);
        let v260 = v51.mul_adde(kc::<V, HALF>(k, 17), v259);
        let v261 = v48.mul_adde(kc::<V, HALF>(k, 20), v260);
        let v262 = v250 + v261;
        let v263 = v109.mul_adde(kc::<V, HALF>(k, 2), v23);
        let v264 = v106.nmul_adde(kc::<V, HALF>(k, 5), v263);
        let v265 = v103.nmul_adde(kc::<V, HALF>(k, 8), v264);
        let v266 = v100.nmul_adde(kc::<V, HALF>(k, 10), v265);
        let v267 = v97.nmul_adde(kc::<V, HALF>(k, 7), v266);
        let v268 = v94.mul_adde(kc::<V, HALF>(k, 4), v267);
        let v269 = v91.mul_adde(kc::<V, HALF>(k, 1), v268);
        let v270 = v88.mul_adde(kc::<V, HALF>(k, 0), v269);
        let v271 = v85.mul_adde(kc::<V, HALF>(k, 3), v270);
        let v272 = v82.nmul_adde(kc::<V, HALF>(k, 6), v271);
        let v273 = v79.nmul_adde(kc::<V, HALF>(k, 9), v272);
        let v274 = v108 * kc::<V, HALF>(k, 16);
        let v275 = v111.mul_adde(kc::<V, HALF>(k, 13), v274);
        let v276 = v105.mul_adde(kc::<V, HALF>(k, 19), v275);
        let v277 = v102.nmul_adde(kc::<V, HALF>(k, 21), v276);
        let v278 = v99.nmul_adde(kc::<V, HALF>(k, 18), v277);
        let v279 = v96.nmul_adde(kc::<V, HALF>(k, 15), v278);
        let v280 = v93.nmul_adde(kc::<V, HALF>(k, 11), v279);
        let v281 = v90.mul_adde(kc::<V, HALF>(k, 12), v280);
        let v282 = v87.mul_adde(kc::<V, HALF>(k, 14), v281);
        let v283 = v84.mul_adde(kc::<V, HALF>(k, 17), v282);
        let v284 = v81.mul_adde(kc::<V, HALF>(k, 20), v283);
        let v285 = v273 - v284;
        let v286 = v262 - v285;
        let v287 = v262 + v285;
        let v288 = v250 - v261;
        let v289 = v273 + v284;
        let v290 = v288 + v289;
        let v291 = v288 - v289;
        let v292 = v76.mul_adde(kc::<V, HALF>(k, 3), v0);
        let v293 = v73.nmul_adde(kc::<V, HALF>(k, 7), v292);
        let v294 = v70.nmul_adde(kc::<V, HALF>(k, 10), v293);
        let v295 = v67.nmul_adde(kc::<V, HALF>(k, 6), v294);
        let v296 = v64.mul_adde(kc::<V, HALF>(k, 2), v295);
        let v297 = v61.mul_adde(kc::<V, HALF>(k, 0), v296);
        let v298 = v58.mul_adde(kc::<V, HALF>(k, 4), v297);
        let v299 = v55.nmul_adde(kc::<V, HALF>(k, 8), v298);
        let v300 = v52.nmul_adde(kc::<V, HALF>(k, 9), v299);
        let v301 = v49.nmul_adde(kc::<V, HALF>(k, 5), v300);
        let v302 = v46.mul_adde(kc::<V, HALF>(k, 1), v301);
        let v303 = v75 * kc::<V, HALF>(k, 18);
        let v304 = v78.mul_adde(kc::<V, HALF>(k, 14), v303);
        let v305 = v72.nmul_adde(kc::<V, HALF>(k, 21), v304);
        let v306 = v69.nmul_adde(kc::<V, HALF>(k, 17), v305);
        let v307 = v66.nmul_adde(kc::<V, HALF>(k, 13), v306);
        let v308 = v63.mul_adde(kc::<V, HALF>(k, 12), v307);
        let v309 = v60.mul_adde(kc::<V, HALF>(k, 15), v308);
        let v310 = v57.mul_adde(kc::<V, HALF>(k, 19), v309);
        let v311 = v54.nmul_adde(kc::<V, HALF>(k, 20), v310);
        let v312 = v51.nmul_adde(kc::<V, HALF>(k, 16), v311);
        let v313 = v48.nmul_adde(kc::<V, HALF>(k, 11), v312);
        let v314 = v302 + v313;
        let v315 = v109.mul_adde(kc::<V, HALF>(k, 3), v23);
        let v316 = v106.nmul_adde(kc::<V, HALF>(k, 7), v315);
        let v317 = v103.nmul_adde(kc::<V, HALF>(k, 10), v316);
        let v318 = v100.nmul_adde(kc::<V, HALF>(k, 6), v317);
        let v319 = v97.mul_adde(kc::<V, HALF>(k, 2), v318);
        let v320 = v94.mul_adde(kc::<V, HALF>(k, 0), v319);
        let v321 = v91.mul_adde(kc::<V, HALF>(k, 4), v320);
        let v322 = v88.nmul_adde(kc::<V, HALF>(k, 8), v321);
        let v323 = v85.nmul_adde(kc::<V, HALF>(k, 9), v322);
        let v324 = v82.nmul_adde(kc::<V, HALF>(k, 5), v323);
        let v325 = v79.mul_adde(kc::<V, HALF>(k, 1), v324);
        let v326 = v108 * kc::<V, HALF>(k, 18);
        let v327 = v111.mul_adde(kc::<V, HALF>(k, 14), v326);
        let v328 = v105.nmul_adde(kc::<V, HALF>(k, 21), v327);
        let v329 = v102.nmul_adde(kc::<V, HALF>(k, 17), v328);
        let v330 = v99.nmul_adde(kc::<V, HALF>(k, 13), v329);
        let v331 = v96.mul_adde(kc::<V, HALF>(k, 12), v330);
        let v332 = v93.mul_adde(kc::<V, HALF>(k, 15), v331);
        let v333 = v90.mul_adde(kc::<V, HALF>(k, 19), v332);
        let v334 = v87.nmul_adde(kc::<V, HALF>(k, 20), v333);
        let v335 = v84.nmul_adde(kc::<V, HALF>(k, 16), v334);
        let v336 = v81.nmul_adde(kc::<V, HALF>(k, 11), v335);
        let v337 = v325 - v336;
        let v338 = v314 + v337;
        let v339 = v314 - v337;
        let v340 = v302 - v313;
        let v341 = v325 + v336;
        let v342 = v340 - v341;
        let v343 = v340 + v341;
        let v344 = v76.mul_adde(kc::<V, HALF>(k, 4), v0);
        let v345 = v73.nmul_adde(kc::<V, HALF>(k, 9), v344);
        let v346 = v70.nmul_adde(kc::<V, HALF>(k, 7), v345);
        let v347 = v67.mul_adde(kc::<V, HALF>(k, 2), v346);
        let v348 = v64.mul_adde(kc::<V, HALF>(k, 1), v347);
        let v349 = v61.nmul_adde(kc::<V, HALF>(k, 6), v348);
        let v350 = v58.nmul_adde(kc::<V, HALF>(k, 10), v349);
        let v351 = v55.nmul_adde(kc::<V, HALF>(k, 5), v350);
        let v352 = v52.mul_adde(kc::<V, HALF>(k, 0), v351);
        let v353 = v49.mul_adde(kc::<V, HALF>(k, 3), v352);
        let v354 = v46.nmul_adde(kc::<V, HALF>(k, 8), v353);
        let v355 = v75 * kc::<V, HALF>(k, 20);
        let v356 = v78.mul_adde(kc::<V, HALF>(k, 15), v355);
        let v357 = v72.nmul_adde(kc::<V, HALF>(k, 18), v356);
        let v358 = v69.nmul_adde(kc::<V, HALF>(k, 13), v357);
        let v359 = v66.mul_adde(kc::<V, HALF>(k, 11), v358);
        let v360 = v63.mul_adde(kc::<V, HALF>(k, 17), v359);
        let v361 = v60.nmul_adde(kc::<V, HALF>(k, 21), v360);
        let v362 = v57.nmul_adde(kc::<V, HALF>(k, 16), v361);
        let v363 = v54.nmul_adde(kc::<V, HALF>(k, 12), v362);
        let v364 = v51.mul_adde(kc::<V, HALF>(k, 14), v363);
        let v365 = v48.mul_adde(kc::<V, HALF>(k, 19), v364);
        let v366 = v354 + v365;
        let v367 = v109.mul_adde(kc::<V, HALF>(k, 4), v23);
        let v368 = v106.nmul_adde(kc::<V, HALF>(k, 9), v367);
        let v369 = v103.nmul_adde(kc::<V, HALF>(k, 7), v368);
        let v370 = v100.mul_adde(kc::<V, HALF>(k, 2), v369);
        let v371 = v97.mul_adde(kc::<V, HALF>(k, 1), v370);
        let v372 = v94.nmul_adde(kc::<V, HALF>(k, 6), v371);
        let v373 = v91.nmul_adde(kc::<V, HALF>(k, 10), v372);
        let v374 = v88.nmul_adde(kc::<V, HALF>(k, 5), v373);
        let v375 = v85.mul_adde(kc::<V, HALF>(k, 0), v374);
        let v376 = v82.mul_adde(kc::<V, HALF>(k, 3), v375);
        let v377 = v79.nmul_adde(kc::<V, HALF>(k, 8), v376);
        let v378 = v108 * kc::<V, HALF>(k, 20);
        let v379 = v111.mul_adde(kc::<V, HALF>(k, 15), v378);
        let v380 = v105.nmul_adde(kc::<V, HALF>(k, 18), v379);
        let v381 = v102.nmul_adde(kc::<V, HALF>(k, 13), v380);
        let v382 = v99.mul_adde(kc::<V, HALF>(k, 11), v381);
        let v383 = v96.mul_adde(kc::<V, HALF>(k, 17), v382);
        let v384 = v93.nmul_adde(kc::<V, HALF>(k, 21), v383);
        let v385 = v90.nmul_adde(kc::<V, HALF>(k, 16), v384);
        let v386 = v87.nmul_adde(kc::<V, HALF>(k, 12), v385);
        let v387 = v84.mul_adde(kc::<V, HALF>(k, 14), v386);
        let v388 = v81.mul_adde(kc::<V, HALF>(k, 19), v387);
        let v389 = v377 - v388;
        let v390 = v366 - v389;
        let v391 = v366 + v389;
        let v392 = v354 - v365;
        let v393 = v377 + v388;
        let v394 = v392 + v393;
        let v395 = v392 - v393;
        let v396 = v76.nmul_adde(kc::<V, HALF>(k, 5), v0);
        let v397 = v73.nmul_adde(kc::<V, HALF>(k, 10), v396);
        let v398 = v70.mul_adde(kc::<V, HALF>(k, 4), v397);
        let v399 = v67.mul_adde(kc::<V, HALF>(k, 0), v398);
        let v400 = v64.nmul_adde(kc::<V, HALF>(k, 6), v399);
        let v401 = v61.nmul_adde(kc::<V, HALF>(k, 9), v400);
        let v402 = v58.mul_adde(kc::<V, HALF>(k, 3), v401);
        let v403 = v55.mul_adde(kc::<V, HALF>(k, 1), v402);
        let v404 = v52.nmul_adde(kc::<V, HALF>(k, 7), v403);
        let v405 = v49.nmul_adde(kc::<V, HALF>(k, 8), v404);
        let v406 = v46.mul_adde(kc::<V, HALF>(k, 2), v405);
        let v407 = v75 * kc::<V, HALF>(k, 21);
        let v408 = v78.mul_sube(kc::<V, HALF>(k, 16), v407);
        let v409 = v72.nmul_adde(kc::<V, HALF>(k, 15), v408);
        let v410 = v69.mul_adde(kc::<V, HALF>(k, 12), v409);
        let v411 = v66.mul_adde(kc::<V, HALF>(k, 17), v410);
        let v412 = v63.nmul_adde(kc::<V, HALF>(k, 20), v411);
        let v413 = v60.nmul_adde(kc::<V, HALF>(k, 14), v412);
        let v414 = v57.mul_adde(kc::<V, HALF>(k, 11), v413);
        let v415 = v54.mul_adde(kc::<V, HALF>(k, 18), v414);
        let v416 = v51.nmul_adde(kc::<V, HALF>(k, 19), v415);
        let v417 = v48.nmul_adde(kc::<V, HALF>(k, 13), v416);
        let v418 = v406 + v417;
        let v419 = v109.nmul_adde(kc::<V, HALF>(k, 5), v23);
        let v420 = v106.nmul_adde(kc::<V, HALF>(k, 10), v419);
        let v421 = v103.mul_adde(kc::<V, HALF>(k, 4), v420);
        let v422 = v100.mul_adde(kc::<V, HALF>(k, 0), v421);
        let v423 = v97.nmul_adde(kc::<V, HALF>(k, 6), v422);
        let v424 = v94.nmul_adde(kc::<V, HALF>(k, 9), v423);
        let v425 = v91.mul_adde(kc::<V, HALF>(k, 3), v424);
        let v426 = v88.mul_adde(kc::<V, HALF>(k, 1), v425);
        let v427 = v85.nmul_adde(kc::<V, HALF>(k, 7), v426);
        let v428 = v82.nmul_adde(kc::<V, HALF>(k, 8), v427);
        let v429 = v79.mul_adde(kc::<V, HALF>(k, 2), v428);
        let v430 = v108 * kc::<V, HALF>(k, 21);
        let v431 = v111.mul_sube(kc::<V, HALF>(k, 16), v430);
        let v432 = v105.nmul_adde(kc::<V, HALF>(k, 15), v431);
        let v433 = v102.mul_adde(kc::<V, HALF>(k, 12), v432);
        let v434 = v99.mul_adde(kc::<V, HALF>(k, 17), v433);
        let v435 = v96.nmul_adde(kc::<V, HALF>(k, 20), v434);
        let v436 = v93.nmul_adde(kc::<V, HALF>(k, 14), v435);
        let v437 = v90.mul_adde(kc::<V, HALF>(k, 11), v436);
        let v438 = v87.mul_adde(kc::<V, HALF>(k, 18), v437);
        let v439 = v84.nmul_adde(kc::<V, HALF>(k, 19), v438);
        let v440 = v81.nmul_adde(kc::<V, HALF>(k, 13), v439);
        let v441 = v429 - v440;
        let v442 = v418 + v441;
        let v443 = v418 - v441;
        let v444 = v406 - v417;
        let v445 = v429 + v440;
        let v446 = v444 - v445;
        let v447 = v444 + v445;
        let v448 = v76.nmul_adde(kc::<V, HALF>(k, 6), v0);
        let v449 = v73.nmul_adde(kc::<V, HALF>(k, 8), v448);
        let v450 = v70.mul_adde(kc::<V, HALF>(k, 1), v449);
        let v451 = v67.mul_adde(kc::<V, HALF>(k, 4), v450);
        let v452 = v64.nmul_adde(kc::<V, HALF>(k, 10), v451);
        let v453 = v61.mul_adde(kc::<V, HALF>(k, 3), v452);
        let v454 = v58.mul_adde(kc::<V, HALF>(k, 2), v453);
        let v455 = v55.nmul_adde(kc::<V, HALF>(k, 9), v454);
        let v456 = v52.nmul_adde(kc::<V, HALF>(k, 5), v455);
        let v457 = v49.mul_adde(kc::<V, HALF>(k, 0), v456);
        let v458 = v46.nmul_adde(kc::<V, HALF>(k, 7), v457);
        let v459 = v75 * kc::<V, HALF>(k, 19);
        let v460 = v78.mul_sube(kc::<V, HALF>(k, 17), v459);
        let v461 = v72.nmul_adde(kc::<V, HALF>(k, 11), v460);
        let v462 = v69.mul_adde(kc::<V, HALF>(k, 15), v461);
        let v463 = v66.nmul_adde(kc::<V, HALF>(k, 21), v462);
        let v464 = v63.nmul_adde(kc::<V, HALF>(k, 14), v463);
        let v465 = v60.mul_adde(kc::<V, HALF>(k, 13), v464);
        let v466 = v57.mul_adde(kc::<V, HALF>(k, 20), v465);
        let v467 = v54.nmul_adde(kc::<V, HALF>(k, 16), v466);
        let v468 = v51.mul_adde(kc::<V, HALF>(k, 12), v467);
        let v469 = v48.mul_adde(kc::<V, HALF>(k, 18), v468);
        let v470 = v458 + v469;
        let v471 = v109.nmul_adde(kc::<V, HALF>(k, 6), v23);
        let v472 = v106.nmul_adde(kc::<V, HALF>(k, 8), v471);
        let v473 = v103.mul_adde(kc::<V, HALF>(k, 1), v472);
        let v474 = v100.mul_adde(kc::<V, HALF>(k, 4), v473);
        let v475 = v97.nmul_adde(kc::<V, HALF>(k, 10), v474);
        let v476 = v94.mul_adde(kc::<V, HALF>(k, 3), v475);
        let v477 = v91.mul_adde(kc::<V, HALF>(k, 2), v476);
        let v478 = v88.nmul_adde(kc::<V, HALF>(k, 9), v477);
        let v479 = v85.nmul_adde(kc::<V, HALF>(k, 5), v478);
        let v480 = v82.mul_adde(kc::<V, HALF>(k, 0), v479);
        let v481 = v79.nmul_adde(kc::<V, HALF>(k, 7), v480);
        let v482 = v108 * kc::<V, HALF>(k, 19);
        let v483 = v111.mul_sube(kc::<V, HALF>(k, 17), v482);
        let v484 = v105.nmul_adde(kc::<V, HALF>(k, 11), v483);
        let v485 = v102.mul_adde(kc::<V, HALF>(k, 15), v484);
        let v486 = v99.nmul_adde(kc::<V, HALF>(k, 21), v485);
        let v487 = v96.nmul_adde(kc::<V, HALF>(k, 14), v486);
        let v488 = v93.mul_adde(kc::<V, HALF>(k, 13), v487);
        let v489 = v90.mul_adde(kc::<V, HALF>(k, 20), v488);
        let v490 = v87.nmul_adde(kc::<V, HALF>(k, 16), v489);
        let v491 = v84.mul_adde(kc::<V, HALF>(k, 12), v490);
        let v492 = v81.mul_adde(kc::<V, HALF>(k, 18), v491);
        let v493 = v481 - v492;
        let v494 = v470 - v493;
        let v495 = v470 + v493;
        let v496 = v458 - v469;
        let v497 = v481 + v492;
        let v498 = v496 + v497;
        let v499 = v496 - v497;
        let v500 = v76.nmul_adde(kc::<V, HALF>(k, 7), v0);
        let v501 = v73.nmul_adde(kc::<V, HALF>(k, 6), v500);
        let v502 = v70.mul_adde(kc::<V, HALF>(k, 0), v501);
        let v503 = v67.nmul_adde(kc::<V, HALF>(k, 8), v502);
        let v504 = v64.nmul_adde(kc::<V, HALF>(k, 5), v503);
        let v505 = v61.mul_adde(kc::<V, HALF>(k, 1), v504);
        let v506 = v58.nmul_adde(kc::<V, HALF>(k, 9), v505);
        let v507 = v55.mul_adde(kc::<V, HALF>(k, 4), v506);
        let v508 = v52.mul_adde(kc::<V, HALF>(k, 2), v507);
        let v509 = v49.nmul_adde(kc::<V, HALF>(k, 10), v508);
        let v510 = v46.mul_adde(kc::<V, HALF>(k, 3), v509);
        let v511 = v75 * kc::<V, HALF>(k, 17);
        let v512 = v78.mul_sube(kc::<V, HALF>(k, 18), v511);
        let v513 = v72.mul_adde(kc::<V, HALF>(k, 12), v512);
        let v514 = v69.mul_adde(kc::<V, HALF>(k, 19), v513);
        let v515 = v66.nmul_adde(kc::<V, HALF>(k, 16), v514);
        let v516 = v63.mul_adde(kc::<V, HALF>(k, 11), v515);
        let v517 = v60.mul_adde(kc::<V, HALF>(k, 20), v516);
        let v518 = v57.nmul_adde(kc::<V, HALF>(k, 15), v517);
        let v519 = v54.mul_adde(kc::<V, HALF>(k, 13), v518);
        let v520 = v51.mul_adde(kc::<V, HALF>(k, 21), v519);
        let v521 = v48.nmul_adde(kc::<V, HALF>(k, 14), v520);
        let v522 = v510 + v521;
        let v523 = v109.nmul_adde(kc::<V, HALF>(k, 7), v23);
        let v524 = v106.nmul_adde(kc::<V, HALF>(k, 6), v523);
        let v525 = v103.mul_adde(kc::<V, HALF>(k, 0), v524);
        let v526 = v100.nmul_adde(kc::<V, HALF>(k, 8), v525);
        let v527 = v97.nmul_adde(kc::<V, HALF>(k, 5), v526);
        let v528 = v94.mul_adde(kc::<V, HALF>(k, 1), v527);
        let v529 = v91.nmul_adde(kc::<V, HALF>(k, 9), v528);
        let v530 = v88.mul_adde(kc::<V, HALF>(k, 4), v529);
        let v531 = v85.mul_adde(kc::<V, HALF>(k, 2), v530);
        let v532 = v82.nmul_adde(kc::<V, HALF>(k, 10), v531);
        let v533 = v79.mul_adde(kc::<V, HALF>(k, 3), v532);
        let v534 = v108 * kc::<V, HALF>(k, 17);
        let v535 = v111.mul_sube(kc::<V, HALF>(k, 18), v534);
        let v536 = v105.mul_adde(kc::<V, HALF>(k, 12), v535);
        let v537 = v102.mul_adde(kc::<V, HALF>(k, 19), v536);
        let v538 = v99.nmul_adde(kc::<V, HALF>(k, 16), v537);
        let v539 = v96.mul_adde(kc::<V, HALF>(k, 11), v538);
        let v540 = v93.mul_adde(kc::<V, HALF>(k, 20), v539);
        let v541 = v90.nmul_adde(kc::<V, HALF>(k, 15), v540);
        let v542 = v87.mul_adde(kc::<V, HALF>(k, 13), v541);
        let v543 = v84.mul_adde(kc::<V, HALF>(k, 21), v542);
        let v544 = v81.nmul_adde(kc::<V, HALF>(k, 14), v543);
        let v545 = v533 - v544;
        let v546 = v522 + v545;
        let v547 = v522 - v545;
        let v548 = v510 - v521;
        let v549 = v533 + v544;
        let v550 = v548 - v549;
        let v551 = v548 + v549;
        let v552 = v76.nmul_adde(kc::<V, HALF>(k, 8), v0);
        let v553 = v73.mul_adde(kc::<V, HALF>(k, 4), v552);
        let v554 = v70.mul_adde(kc::<V, HALF>(k, 3), v553);
        let v555 = v67.nmul_adde(kc::<V, HALF>(k, 9), v554);
        let v556 = v64.mul_adde(kc::<V, HALF>(k, 0), v555);
        let v557 = v61.nmul_adde(kc::<V, HALF>(k, 7), v556);
        let v558 = v58.nmul_adde(kc::<V, HALF>(k, 5), v557);
        let v559 = v55.mul_adde(kc::<V, HALF>(k, 2), v558);
        let v560 = v52.nmul_adde(kc::<V, HALF>(k, 10), v559);
        let v561 = v49.mul_adde(kc::<V, HALF>(k, 1), v560);
        let v562 = v46.nmul_adde(kc::<V, HALF>(k, 6), v561);
        let v563 = v75 * kc::<V, HALF>(k, 15);
        let v564 = v78.mul_sube(kc::<V, HALF>(k, 19), v563);
        let v565 = v72.mul_adde(kc::<V, HALF>(k, 14), v564);
        let v566 = v69.nmul_adde(kc::<V, HALF>(k, 20), v565);
        let v567 = v66.nmul_adde(kc::<V, HALF>(k, 12), v566);
        let v568 = v63.mul_adde(kc::<V, HALF>(k, 18), v567);
        let v569 = v60.nmul_adde(kc::<V, HALF>(k, 16), v568);
        let v570 = v57.mul_adde(kc::<V, HALF>(k, 13), v569);
        let v571 = v54.nmul_adde(kc::<V, HALF>(k, 21), v570);
        let v572 = v51.nmul_adde(kc::<V, HALF>(k, 11), v571);
        let v573 = v48.mul_adde(kc::<V, HALF>(k, 17), v572);
        let v574 = v562 + v573;
        let v575 = v109.nmul_adde(kc::<V, HALF>(k, 8), v23);
        let v576 = v106.mul_adde(kc::<V, HALF>(k, 4), v575);
        let v577 = v103.mul_adde(kc::<V, HALF>(k, 3), v576);
        let v578 = v100.nmul_adde(kc::<V, HALF>(k, 9), v577);
        let v579 = v97.mul_adde(kc::<V, HALF>(k, 0), v578);
        let v580 = v94.nmul_adde(kc::<V, HALF>(k, 7), v579);
        let v581 = v91.nmul_adde(kc::<V, HALF>(k, 5), v580);
        let v582 = v88.mul_adde(kc::<V, HALF>(k, 2), v581);
        let v583 = v85.nmul_adde(kc::<V, HALF>(k, 10), v582);
        let v584 = v82.mul_adde(kc::<V, HALF>(k, 1), v583);
        let v585 = v79.nmul_adde(kc::<V, HALF>(k, 6), v584);
        let v586 = v108 * kc::<V, HALF>(k, 15);
        let v587 = v111.mul_sube(kc::<V, HALF>(k, 19), v586);
        let v588 = v105.mul_adde(kc::<V, HALF>(k, 14), v587);
        let v589 = v102.nmul_adde(kc::<V, HALF>(k, 20), v588);
        let v590 = v99.nmul_adde(kc::<V, HALF>(k, 12), v589);
        let v591 = v96.mul_adde(kc::<V, HALF>(k, 18), v590);
        let v592 = v93.nmul_adde(kc::<V, HALF>(k, 16), v591);
        let v593 = v90.mul_adde(kc::<V, HALF>(k, 13), v592);
        let v594 = v87.nmul_adde(kc::<V, HALF>(k, 21), v593);
        let v595 = v84.nmul_adde(kc::<V, HALF>(k, 11), v594);
        let v596 = v81.mul_adde(kc::<V, HALF>(k, 17), v595);
        let v597 = v585 - v596;
        let v598 = v574 - v597;
        let v599 = v574 + v597;
        let v600 = v562 - v573;
        let v601 = v585 + v596;
        let v602 = v600 + v601;
        let v603 = v600 - v601;
        let v604 = v76.nmul_adde(kc::<V, HALF>(k, 9), v0);
        let v605 = v73.mul_adde(kc::<V, HALF>(k, 2), v604);
        let v606 = v70.nmul_adde(kc::<V, HALF>(k, 6), v605);
        let v607 = v67.nmul_adde(kc::<V, HALF>(k, 5), v606);
        let v608 = v64.mul_adde(kc::<V, HALF>(k, 3), v607);
        let v609 = v61.nmul_adde(kc::<V, HALF>(k, 8), v608);
        let v610 = v58.mul_adde(kc::<V, HALF>(k, 0), v609);
        let v611 = v55.nmul_adde(kc::<V, HALF>(k, 10), v610);
        let v612 = v52.mul_adde(kc::<V, HALF>(k, 1), v611);
        let v613 = v49.nmul_adde(kc::<V, HALF>(k, 7), v612);
        let v614 = v46.mul_adde(kc::<V, HALF>(k, 4), v613);
        let v615 = v75 * kc::<V, HALF>(k, 13);
        let v616 = v78.mul_sube(kc::<V, HALF>(k, 20), v615);
        let v617 = v72.mul_adde(kc::<V, HALF>(k, 17), v616);
        let v618 = v69.nmul_adde(kc::<V, HALF>(k, 16), v617);
        let v619 = v66.mul_adde(kc::<V, HALF>(k, 14), v618);
        let v620 = v63.nmul_adde(kc::<V, HALF>(k, 19), v619);
        let v621 = v60.mul_adde(kc::<V, HALF>(k, 12), v620);
        let v622 = v57.mul_adde(kc::<V, HALF>(k, 21), v621);
        let v623 = v54.nmul_adde(kc::<V, HALF>(k, 11), v622);
        let v624 = v51.mul_adde(kc::<V, HALF>(k, 18), v623);
        let v625 = v48.nmul_adde(kc::<V, HALF>(k, 15), v624);
        let v626 = v614 - v625;
        let v627 = v614 + v625;
        let v628 = v109.nmul_adde(kc::<V, HALF>(k, 9), v23);
        let v629 = v106.mul_adde(kc::<V, HALF>(k, 2), v628);
        let v630 = v103.nmul_adde(kc::<V, HALF>(k, 6), v629);
        let v631 = v100.nmul_adde(kc::<V, HALF>(k, 5), v630);
        let v632 = v97.mul_adde(kc::<V, HALF>(k, 3), v631);
        let v633 = v94.nmul_adde(kc::<V, HALF>(k, 8), v632);
        let v634 = v91.mul_adde(kc::<V, HALF>(k, 0), v633);
        let v635 = v88.nmul_adde(kc::<V, HALF>(k, 10), v634);
        let v636 = v85.mul_adde(kc::<V, HALF>(k, 1), v635);
        let v637 = v82.nmul_adde(kc::<V, HALF>(k, 7), v636);
        let v638 = v79.mul_adde(kc::<V, HALF>(k, 4), v637);
        let v639 = v108 * kc::<V, HALF>(k, 13);
        let v640 = v111.mul_sube(kc::<V, HALF>(k, 20), v639);
        let v641 = v105.mul_adde(kc::<V, HALF>(k, 17), v640);
        let v642 = v102.nmul_adde(kc::<V, HALF>(k, 16), v641);
        let v643 = v99.mul_adde(kc::<V, HALF>(k, 14), v642);
        let v644 = v96.nmul_adde(kc::<V, HALF>(k, 19), v643);
        let v645 = v93.mul_adde(kc::<V, HALF>(k, 12), v644);
        let v646 = v90.mul_adde(kc::<V, HALF>(k, 21), v645);
        let v647 = v87.nmul_adde(kc::<V, HALF>(k, 11), v646);
        let v648 = v84.mul_adde(kc::<V, HALF>(k, 18), v647);
        let v649 = v81.nmul_adde(kc::<V, HALF>(k, 15), v648);
        let v650 = v638 + v649;
        let v651 = v638 - v649;
        let v652 = v627 + v651;
        let v653 = v627 - v651;
        let v654 = v626 - v650;
        let v655 = v626 + v650;
        let v656 = v76.nmul_adde(kc::<V, HALF>(k, 10), v0);
        let v657 = v73.mul_adde(kc::<V, HALF>(k, 0), v656);
        let v658 = v70.nmul_adde(kc::<V, HALF>(k, 9), v657);
        let v659 = v67.mul_adde(kc::<V, HALF>(k, 1), v658);
        let v660 = v64.nmul_adde(kc::<V, HALF>(k, 8), v659);
        let v661 = v61.mul_adde(kc::<V, HALF>(k, 2), v660);
        let v662 = v58.nmul_adde(kc::<V, HALF>(k, 7), v661);
        let v663 = v55.mul_adde(kc::<V, HALF>(k, 3), v662);
        let v664 = v52.nmul_adde(kc::<V, HALF>(k, 6), v663);
        let v665 = v49.mul_adde(kc::<V, HALF>(k, 4), v664);
        let v666 = v46.nmul_adde(kc::<V, HALF>(k, 5), v665);
        let v667 = v75 * kc::<V, HALF>(k, 12);
        let v668 = v78.mul_sube(kc::<V, HALF>(k, 21), v667);
        let v669 = v72.mul_adde(kc::<V, HALF>(k, 20), v668);
        let v670 = v69.nmul_adde(kc::<V, HALF>(k, 11), v669);
        let v671 = v66.mul_adde(kc::<V, HALF>(k, 19), v670);
        let v672 = v63.nmul_adde(kc::<V, HALF>(k, 13), v671);
        let v673 = v60.mul_adde(kc::<V, HALF>(k, 18), v672);
        let v674 = v57.nmul_adde(kc::<V, HALF>(k, 14), v673);
        let v675 = v54.mul_adde(kc::<V, HALF>(k, 17), v674);
        let v676 = v51.nmul_adde(kc::<V, HALF>(k, 15), v675);
        let v677 = v48.mul_adde(kc::<V, HALF>(k, 16), v676);
        let v678 = v666 + v677;
        let v679 = v109.nmul_adde(kc::<V, HALF>(k, 10), v23);
        let v680 = v106.mul_adde(kc::<V, HALF>(k, 0), v679);
        let v681 = v103.nmul_adde(kc::<V, HALF>(k, 9), v680);
        let v682 = v100.mul_adde(kc::<V, HALF>(k, 1), v681);
        let v683 = v97.nmul_adde(kc::<V, HALF>(k, 8), v682);
        let v684 = v94.mul_adde(kc::<V, HALF>(k, 2), v683);
        let v685 = v91.nmul_adde(kc::<V, HALF>(k, 7), v684);
        let v686 = v88.mul_adde(kc::<V, HALF>(k, 3), v685);
        let v687 = v85.nmul_adde(kc::<V, HALF>(k, 6), v686);
        let v688 = v82.mul_adde(kc::<V, HALF>(k, 4), v687);
        let v689 = v79.nmul_adde(kc::<V, HALF>(k, 5), v688);
        let v690 = v108 * kc::<V, HALF>(k, 12);
        let v691 = v111.mul_sube(kc::<V, HALF>(k, 21), v690);
        let v692 = v105.mul_adde(kc::<V, HALF>(k, 20), v691);
        let v693 = v102.nmul_adde(kc::<V, HALF>(k, 11), v692);
        let v694 = v99.mul_adde(kc::<V, HALF>(k, 19), v693);
        let v695 = v96.nmul_adde(kc::<V, HALF>(k, 13), v694);
        let v696 = v93.mul_adde(kc::<V, HALF>(k, 18), v695);
        let v697 = v90.nmul_adde(kc::<V, HALF>(k, 14), v696);
        let v698 = v87.mul_adde(kc::<V, HALF>(k, 17), v697);
        let v699 = v84.nmul_adde(kc::<V, HALF>(k, 15), v698);
        let v700 = v81.mul_adde(kc::<V, HALF>(k, 16), v699);
        let v701 = v689 - v700;
        let v702 = v678 - v701;
        let v703 = v678 + v701;
        let v704 = v666 - v677;
        let v705 = v689 + v700;
        let v706 = v704 + v705;
        let v707 = v704 - v705;
        [v134, v182, v234, v286, v338, v390, v442, v494, v546, v598, v652, v702, v706, v654, v602, v550, v498, v446, v394, v342, v290, v238, v186, v135, v183, v235, v287, v339, v391, v443, v495, v547, v599, v653, v703, v707, v655, v603, v551, v499, v447, v395, v343, v291, v239, v187]
    }
}

/// Whether `n` has the multi-complex odd-prime bodies ([`run_pair`]).
#[must_use]
pub const fn pair_covers(n: usize) -> bool {
    matches!(n, 11 | 13 | 17 | 19 | 23 | 29 | 31)
}

/// The constant table layout of the size-`n` body with `c` complexes per register: each entry is
/// one register, `c` constant pairs.
pub(crate) const fn pair_table(n: usize, c: usize) -> &'static [PK] {
    match (n, c) {
        (11, 2) => PAIR11.as_flattened(),
        (11, 4) => QUAD11.as_flattened(),
        (11, 8) => OCT11.as_flattened(),
        (13, 2) => PAIR13.as_flattened(),
        (13, 4) => QUAD13.as_flattened(),
        (13, 8) => OCT13.as_flattened(),
        (17, 2) => PAIR17.as_flattened(),
        (17, 4) => QUAD17.as_flattened(),
        (17, 8) => OCT17.as_flattened(),
        (19, 2) => PAIR19.as_flattened(),
        (19, 4) => QUAD19.as_flattened(),
        (19, 8) => OCT19.as_flattened(),
        (23, 2) => PAIR23.as_flattened(),
        (23, 4) => QUAD23.as_flattened(),
        (23, 8) => OCT23.as_flattened(),
        (29, 2) => PAIR29.as_flattened(),
        (29, 4) => QUAD29.as_flattened(),
        (29, 8) => OCT29.as_flattened(),
        (31, 2) => PAIR31.as_flattened(),
        (31, 4) => QUAD31.as_flattened(),
        (31, 8) => OCT31.as_flattened(),
        _ => panic!("no multi-complex DFT for N"),
    }
}

/// Run the size-`N` two-complex body (4-lane `V`, [`pair_table`]`(N, 2)`) from the AoS signal
/// at `x` to `y`.
///
/// # Safety
///
/// [`pair_covers`]`(N)`; `x` and `y` are each valid for `2 N` scalars and equal or disjoint,
/// and `k` holds the table.
#[inline(always)]
pub(crate) unsafe fn run_pair2_body<V: Packed, const N: usize>(x: *const V::Element, y: *mut V::Element, k: *const V::Element) {
    unsafe {
        thermite::const_match! { N;
            11 => pair11::<V>(x, y, k),
            13 => pair13::<V>(x, y, k),
            17 => pair17::<V>(x, y, k),
            19 => pair19::<V>(x, y, k),
            23 => pair23::<V>(x, y, k),
            29 => pair29::<V>(x, y, k),
            31 => pair31::<V>(x, y, k),
            _ => unreachable!(),
        }
    }
}

/// Run the size-`N` four-complex body (8-lane `V`, [`pair_table`]`(N, 4)`) from the AoS signal
/// at `x` to `y`.
///
/// # Safety
///
/// [`pair_covers`]`(N)`; `x` and `y` are each valid for `2 N` scalars and equal or disjoint,
/// and `k` holds the table.
#[inline(always)]
pub(crate) unsafe fn run_pair4_body<V: Packed + BlockVector, const N: usize>(
    x: *const V::Element,
    y: *mut V::Element,
    k: *const V::Element,
) {
    unsafe {
        thermite::const_match! { N;
            11 => quad11::<V>(x, y, k),
            13 => quad13::<V>(x, y, k),
            17 => quad17::<V>(x, y, k),
            19 => quad19::<V>(x, y, k),
            23 => quad23::<V>(x, y, k),
            29 => quad29::<V>(x, y, k),
            31 => quad31::<V>(x, y, k),
            _ => unreachable!(),
        }
    }
}

/// Run the size-`N` eight-complex body (16-lane `f32` `V`, [`pair_table`]`(N, 8)`) from the AoS
/// signal at `x` to `y`.
///
/// # Safety
///
/// [`pair_covers`]`(N)`; `x` and `y` are each valid for `2 N` scalars and equal or disjoint,
/// and `k` holds the table.
#[inline(always)]
pub(crate) unsafe fn run_pair8_body<V: Packed + BlockVector, const N: usize>(
    x: *const V::Element,
    y: *mut V::Element,
    k: *const V::Element,
) {
    unsafe {
        thermite::const_match! { N;
            11 => oct11::<V>(x, y, k),
            13 => oct13::<V>(x, y, k),
            17 => oct17::<V>(x, y, k),
            19 => oct19::<V>(x, y, k),
            23 => oct23::<V>(x, y, k),
            29 => oct29::<V>(x, y, k),
            31 => oct31::<V>(x, y, k),
            _ => unreachable!(),
        }
    }
}

macro_rules! lane_idx {
    ($name:ident, $n:literal = $($i:literal),*) => {
        /// A lane-index table for the swizzles in the bodies below.
        #[doc(hidden)]
        pub struct $name;
        impl<N: ArrayLength> SwizzleIndices<N> for $name {
            const INDICES: GenericArray<u32, N> = const {
                assert!(N::USIZE == $n, "lane pattern width mismatch");
                // SAFETY: an array of `u32`, for which all-zero bits are a valid value.
                let mut idxs: GenericArray<u32, N> = unsafe { core::mem::zeroed() };
                let ptr = &mut idxs as *mut GenericArray<u32, N> as *mut u32;
                let v = [$($i),*];
                let mut i = 0;
                while i < $n {
                    // SAFETY: `i` is below the array's length.
                    unsafe { *ptr.add(i) = v[i] };
                    i += 1;
                }
                idxs
            };
        }
    };
}
/// A table for one arm of a two-arm helper (`f32` in-block, `f64` whole-block): rustc evaluates the
/// tables of the untaken `if const` arm too, so at any other width it is the identity.
macro_rules! arm_idx {
    ($name:ident, $n:literal = $($i:literal),*) => {
        /// A lane-index table for the swizzles in the bodies below.
        #[doc(hidden)]
        pub struct $name;
        impl<N: ArrayLength> SwizzleIndices<N> for $name {
            const INDICES: GenericArray<u32, N> = const {
                // SAFETY: an array of `u32`, for which all-zero bits are a valid value.
                let mut idxs: GenericArray<u32, N> = unsafe { core::mem::zeroed() };
                let ptr = &mut idxs as *mut GenericArray<u32, N> as *mut u32;
                let v: [u32; $n] = [$($i),*];
                let mut i = 0;
                while i < N::USIZE {
                    // SAFETY: `i` is below the array's length.
                    unsafe { *ptr.add(i) = if N::USIZE == $n { v[i] } else { i as u32 } };
                    i += 1;
                }
                idxs
            };
        }
    };
}
lane_idx!(Rev2, 4 = 2, 3, 0, 1);
lane_idx!(Lo2, 4 = 0, 1, 4, 5);
lane_idx!(Hi2, 4 = 2, 3, 6, 7);
lane_idx!(Blend2, 4 = 0, 1, 6, 7);
lane_idx!(Rev4, 8 = 6, 7, 4, 5, 2, 3, 0, 1);
lane_idx!(P0231, 8 = 0, 1, 4, 5, 6, 7, 2, 3);
lane_idx!(Rev8, 16 = 14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1);
arm_idx!(BSwp, 4 = 2, 3, 0, 1);
arm_idx!(BUnlo, 4 = 0, 1, 4, 5);
arm_idx!(BUnhi, 4 = 2, 3, 6, 7);
arm_idx!(BOdd, 4 = 0, 1, 6, 7);
arm_idx!(Swp4, 8 = 2, 3, 0, 1, 6, 7, 4, 5);
arm_idx!(Unlo4, 8 = 0, 1, 8, 9, 4, 5, 12, 13);
arm_idx!(Unhi4, 8 = 2, 3, 10, 11, 6, 7, 14, 15);

/// `[x.c1, x.c0]`.
#[inline(always)]
fn rev2<V: Packed>(x: V) -> V { x.permutev_const::<Rev2>() }
/// `[x.c0, y.c0]`.
#[inline(always)]
fn lo2<V: Packed>(x: V, y: V) -> V { x.swizzle_const::<Lo2>(y) }
/// `[x.c1, y.c1]`.
#[inline(always)]
fn hi2<V: Packed>(x: V, y: V) -> V { x.swizzle_const::<Hi2>(y) }
/// `[x.c0, y.c1]`.
#[inline(always)]
fn blend2<V: Packed>(x: V, y: V) -> V { x.swizzle_const::<Blend2>(y) }
/// `[x.c3, x.c2, x.c1, x.c0]`.
#[inline(always)]
fn rev4<V: Packed>(x: V) -> V { x.permutev_const::<Rev4>() }
/// `[x.c7, .., x.c0]`.
#[inline(always)]
fn rev8<V: Packed>(x: V) -> V { x.permutev_const::<Rev8>() }
/// `[x.c0, x.c2 | x.c3, x.c1]`.
#[inline(always)]
fn p0231<V: Packed>(x: V) -> V { x.permutev_const::<P0231>() }

// The multi-complex layout pairs complexes `(2 i, 2 i + 1)`. For `f32` such a pair is one 128-bit
// block, so the pair ops below are in-block ops at any width. For `f64` each complex is a block and
// they are whole-block moves (8 lanes only).

/// `[x.c1, x.c0 | x.c3, x.c2 | ..]`.
#[inline(always)]
fn swp<V: Packed + BlockVector>(x: V) -> V {
    if const { V::BLOCK_LANES == 4 } { x.permute_in_blocks_const::<BSwp>() } else { x.permutev_const::<Swp4>() }
}
/// `[x.c0, y.c0 | x.c2, y.c2 | ..]`.
#[inline(always)]
fn unlo<V: Packed + BlockVector>(x: V, y: V) -> V {
    if const { V::BLOCK_LANES == 4 } { x.shuffle_in_blocks_const::<BUnlo>(y) } else { x.swizzle_const::<Unlo4>(y) }
}
/// `[x.c1, y.c1 | x.c3, y.c3 | ..]`.
#[inline(always)]
fn unhi<V: Packed + BlockVector>(x: V, y: V) -> V {
    if const { V::BLOCK_LANES == 4 } { x.shuffle_in_blocks_const::<BUnhi>(y) } else { x.swizzle_const::<Unhi4>(y) }
}
/// `[x.c0, y.c1 | x.c2, y.c3 | ..]`.
#[inline(always)]
fn bodd<V: Packed + BlockVector>(x: V, y: V) -> V {
    if const { V::BLOCK_LANES == 4 } { x.shuffle_in_blocks_const::<BOdd>(y) } else { x.select_blocks::<0b1010_1010>(y) }
}

/// The two complexes at `p` in every pair slot of `V`.
#[inline(always)]
unsafe fn bc2<V: Packed + BlockVector>(p: *const V::Element) -> V {
    unsafe {
        let lo = V::broadcast_block(V::Block::load_unaligned(p));
        if const { V::BLOCK_LANES == 4 } {
            lo
        } else {
            lo.select_blocks::<0b1010_1010>(V::broadcast_block(V::Block::load_unaligned(p.add(V::BLOCK_LANES))))
        }
    }
}

/// Store the low (or, `HI`, high) pair slot of an 8-lane `x` at `p`.
#[inline(always)]
unsafe fn store_half<V: Packed + BlockVector, const HI: bool>(x: V, p: *mut V::Element) {
    unsafe {
        if const { V::BLOCK_LANES == 4 } {
            if const { HI } { x.extract_block::<1>() } else { x.extract_block::<0>() }.store_unaligned(p);
        } else if const { HI } {
            x.extract_block::<2>().store_unaligned(p);
            x.extract_block::<3>().store_unaligned(p.add(V::BLOCK_LANES));
        } else {
            x.extract_block::<0>().store_unaligned(p);
            x.extract_block::<1>().store_unaligned(p.add(V::BLOCK_LANES));
        }
    }
}

/// Store `x.c0` (two scalars) at `p`.
#[inline(always)]
unsafe fn store1<V: Packed>(x: V, p: *mut V::Element) {
    unsafe {
        *p = x.extract::<0>();
        *p.add(1) = x.extract::<1>();
    }
}

const PAIR11: &[[PK; 2]] = &[[PK::Cos(1, 11, false), PK::Sin(1, 11, false)], [PK::Cos(5, 22, true), PK::Sin(5, 22, false)], [PK::Cos(1, 22, true), PK::Sin(1, 22, true)], [PK::Cos(2, 11, false), PK::Sin(2, 11, false)], [PK::Cos(3, 22, true), PK::Sin(3, 22, false)], [PK::Cos(5, 22, true), PK::Sin(5, 22, true)], [PK::Cos(2, 11, false), PK::Sin(2, 11, true)], [PK::Cos(3, 22, true), PK::Sin(3, 22, true)], [PK::Cos(1, 22, true), PK::Sin(1, 22, false)], [PK::Cos(1, 11, false), PK::Sin(1, 11, true)]];
const QUAD11: &[[PK; 4]] = &[[PK::Cos(1, 11, false), PK::Sin(1, 11, false), PK::Cos(5, 22, true), PK::Sin(5, 22, false)], [PK::Cos(5, 22, true), PK::Sin(5, 22, false), PK::Cos(2, 11, false), PK::Sin(2, 11, true)], [PK::Cos(1, 22, true), PK::Sin(1, 22, false), PK::Cos(3, 22, true), PK::Sin(3, 22, false)], [PK::Cos(2, 11, false), PK::Sin(2, 11, false), PK::Cos(1, 22, true), PK::Sin(1, 22, true)], [PK::Cos(3, 22, true), PK::Sin(3, 22, false), PK::Cos(1, 11, false), PK::Sin(1, 11, false)], [PK::Cos(2, 11, false), PK::Sin(2, 11, false), PK::Cos(3, 22, true), PK::Sin(3, 22, false)], [PK::Cos(1, 22, true), PK::Sin(1, 22, true), PK::Cos(1, 11, false), PK::Sin(1, 11, false)], [PK::Cos(1, 11, false), PK::Sin(1, 11, true), PK::Cos(2, 11, false), PK::Sin(2, 11, true)], [PK::Cos(3, 22, true), PK::Sin(3, 22, false), PK::Cos(5, 22, true), PK::Sin(5, 22, true)], [PK::Cos(5, 22, true), PK::Sin(5, 22, true), PK::Cos(1, 22, true), PK::Sin(1, 22, false)], [PK::Cos(1, 22, true), PK::Sin(1, 22, false), PK::Cos(1, 22, true), PK::Sin(1, 22, false)], [PK::Cos(3, 22, true), PK::Sin(3, 22, false), PK::Cos(3, 22, true), PK::Sin(3, 22, false)], [PK::Cos(5, 22, true), PK::Sin(5, 22, false), PK::Cos(5, 22, true), PK::Sin(5, 22, false)], [PK::Cos(1, 11, false), PK::Sin(1, 11, true), PK::Cos(1, 11, false), PK::Sin(1, 11, true)], [PK::Cos(2, 11, false), PK::Sin(2, 11, true), PK::Cos(2, 11, false), PK::Sin(2, 11, true)]];
const OCT11: &[[PK; 8]] = &[[PK::Cos(1, 11, false), PK::Sin(1, 11, false), PK::Cos(5, 22, true), PK::Sin(5, 22, false), PK::Cos(1, 22, true), PK::Sin(1, 22, false), PK::Cos(3, 22, true), PK::Sin(3, 22, true)], [PK::Cos(5, 22, true), PK::Sin(5, 22, false), PK::Cos(2, 11, false), PK::Sin(2, 11, true), PK::Cos(3, 22, true), PK::Sin(3, 22, false), PK::Cos(1, 11, false), PK::Sin(1, 11, true)], [PK::Cos(1, 22, true), PK::Sin(1, 22, false), PK::Cos(3, 22, true), PK::Sin(3, 22, false), PK::Cos(5, 22, true), PK::Sin(5, 22, false), PK::Cos(2, 11, false), PK::Sin(2, 11, false)], [PK::Cos(2, 11, false), PK::Sin(2, 11, false), PK::Cos(1, 22, true), PK::Sin(1, 22, true), PK::Cos(1, 11, false), PK::Sin(1, 11, true), PK::Cos(5, 22, true), PK::Sin(5, 22, false)], [PK::Cos(3, 22, true), PK::Sin(3, 22, false), PK::Cos(1, 11, false), PK::Sin(1, 11, false), PK::Cos(2, 11, false), PK::Sin(2, 11, true), PK::Cos(1, 22, true), PK::Sin(1, 22, true)], [PK::Cos(2, 11, false), PK::Sin(2, 11, false), PK::Cos(3, 22, true), PK::Sin(3, 22, false), PK::Cos(1, 22, true), PK::Sin(1, 22, true), PK::Cos(5, 22, true), PK::Sin(5, 22, true)], [PK::Cos(1, 22, true), PK::Sin(1, 22, true), PK::Cos(1, 11, false), PK::Sin(1, 11, false), PK::Cos(3, 22, true), PK::Sin(3, 22, true), PK::Cos(2, 11, false), PK::Sin(2, 11, false)], [PK::Cos(1, 11, false), PK::Sin(1, 11, true), PK::Cos(2, 11, false), PK::Sin(2, 11, true), PK::Cos(5, 22, true), PK::Sin(5, 22, true), PK::Cos(3, 22, true), PK::Sin(3, 22, true)], [PK::Cos(3, 22, true), PK::Sin(3, 22, false), PK::Cos(5, 22, true), PK::Sin(5, 22, true), PK::Cos(1, 11, false), PK::Sin(1, 11, false), PK::Cos(1, 22, true), PK::Sin(1, 22, false)], [PK::Cos(5, 22, true), PK::Sin(5, 22, true), PK::Cos(1, 22, true), PK::Sin(1, 22, false), PK::Cos(2, 11, false), PK::Sin(2, 11, false), PK::Cos(1, 11, false), PK::Sin(1, 11, true)]];
const PAIR13: &[[PK; 2]] = &[[PK::Cos(1, 13, false), PK::Sin(1, 13, false)], [PK::Cos(3, 13, false), PK::Sin(3, 13, false)], [PK::Cos(3, 26, true), PK::Sin(3, 26, false)], [PK::Cos(2, 13, false), PK::Sin(2, 13, false)], [PK::Cos(5, 26, true), PK::Sin(5, 26, false)], [PK::Cos(1, 26, true), PK::Sin(1, 26, false)], [PK::Cos(3, 13, false), PK::Sin(3, 13, true)], [PK::Cos(3, 26, true), PK::Sin(3, 26, true)], [PK::Cos(1, 13, false), PK::Sin(1, 13, true)], [PK::Cos(5, 26, true), PK::Sin(5, 26, true)], [PK::Cos(1, 26, true), PK::Sin(1, 26, true)], [PK::Cos(2, 13, false), PK::Sin(2, 13, true)]];
const QUAD13: &[[PK; 4]] = &[[PK::Cos(1, 13, false), PK::Sin(1, 13, false), PK::Cos(3, 13, false), PK::Sin(3, 13, false)], [PK::Cos(2, 13, false), PK::Sin(2, 13, false), PK::Cos(1, 26, true), PK::Sin(1, 26, false)], [PK::Cos(3, 13, false), PK::Sin(3, 13, false), PK::Cos(5, 26, true), PK::Sin(5, 26, true)], [PK::Cos(5, 26, true), PK::Sin(5, 26, false), PK::Cos(1, 13, false), PK::Sin(1, 13, true)], [PK::Cos(3, 26, true), PK::Sin(3, 26, false), PK::Cos(2, 13, false), PK::Sin(2, 13, false)], [PK::Cos(1, 26, true), PK::Sin(1, 26, false), PK::Cos(3, 26, true), PK::Sin(3, 26, false)], [PK::Cos(2, 13, false), PK::Sin(2, 13, false), PK::Cos(5, 26, true), PK::Sin(5, 26, false)], [PK::Cos(5, 26, true), PK::Sin(5, 26, false), PK::Cos(3, 26, true), PK::Sin(3, 26, true)], [PK::Cos(1, 26, true), PK::Sin(1, 26, false), PK::Cos(1, 13, false), PK::Sin(1, 13, true)], [PK::Cos(3, 26, true), PK::Sin(3, 26, true), PK::Cos(3, 13, false), PK::Sin(3, 13, false)], [PK::Cos(3, 13, false), PK::Sin(3, 13, true), PK::Cos(1, 26, true), PK::Sin(1, 26, true)], [PK::Cos(1, 13, false), PK::Sin(1, 13, true), PK::Cos(2, 13, false), PK::Sin(2, 13, true)], [PK::Cos(3, 26, true), PK::Sin(3, 26, false), PK::Cos(1, 26, true), PK::Sin(1, 26, false)], [PK::Cos(3, 13, false), PK::Sin(3, 13, true), PK::Cos(1, 13, false), PK::Sin(1, 13, true)], [PK::Cos(2, 13, false), PK::Sin(2, 13, false), PK::Cos(3, 26, true), PK::Sin(3, 26, false)], [PK::Cos(1, 26, true), PK::Sin(1, 26, true), PK::Cos(2, 13, false), PK::Sin(2, 13, true)], [PK::Cos(1, 13, false), PK::Sin(1, 13, true), PK::Cos(5, 26, true), PK::Sin(5, 26, false)], [PK::Cos(5, 26, true), PK::Sin(5, 26, false), PK::Cos(3, 13, false), PK::Sin(3, 13, true)]];
const OCT13: &[[PK; 8]] = &[[PK::Cos(1, 13, false), PK::Sin(1, 13, false), PK::Cos(3, 13, false), PK::Sin(3, 13, false), PK::Cos(3, 26, true), PK::Sin(3, 26, false), PK::Cos(1, 26, true), PK::Sin(1, 26, true)], [PK::Cos(3, 13, false), PK::Sin(3, 13, false), PK::Cos(5, 26, true), PK::Sin(5, 26, true), PK::Cos(2, 13, false), PK::Sin(2, 13, false), PK::Cos(3, 26, true), PK::Sin(3, 26, true)], [PK::Cos(3, 26, true), PK::Sin(3, 26, false), PK::Cos(2, 13, false), PK::Sin(2, 13, false), PK::Cos(1, 13, false), PK::Sin(1, 13, true), PK::Cos(5, 26, true), PK::Sin(5, 26, true)], [PK::Cos(2, 13, false), PK::Sin(2, 13, false), PK::Cos(1, 26, true), PK::Sin(1, 26, false), PK::Cos(3, 13, false), PK::Sin(3, 13, true), PK::Cos(1, 13, false), PK::Sin(1, 13, false)], [PK::Cos(5, 26, true), PK::Sin(5, 26, false), PK::Cos(1, 13, false), PK::Sin(1, 13, true), PK::Cos(1, 26, true), PK::Sin(1, 26, true), PK::Cos(2, 13, false), PK::Sin(2, 13, false)], [PK::Cos(1, 26, true), PK::Sin(1, 26, false), PK::Cos(3, 26, true), PK::Sin(3, 26, false), PK::Cos(5, 26, true), PK::Sin(5, 26, false), PK::Cos(3, 13, false), PK::Sin(3, 13, false)], [PK::Cos(2, 13, false), PK::Sin(2, 13, false), PK::Cos(5, 26, true), PK::Sin(5, 26, false), PK::Cos(1, 26, true), PK::Sin(1, 26, false), PK::Cos(3, 26, true), PK::Sin(3, 26, true)], [PK::Cos(1, 26, true), PK::Sin(1, 26, false), PK::Cos(1, 13, false), PK::Sin(1, 13, true), PK::Cos(3, 26, true), PK::Sin(3, 26, false), PK::Cos(2, 13, false), PK::Sin(2, 13, true)], [PK::Cos(3, 13, false), PK::Sin(3, 13, true), PK::Cos(1, 26, true), PK::Sin(1, 26, true), PK::Cos(5, 26, true), PK::Sin(5, 26, false), PK::Cos(1, 13, false), PK::Sin(1, 13, false)], [PK::Cos(5, 26, true), PK::Sin(5, 26, false), PK::Cos(3, 26, true), PK::Sin(3, 26, true), PK::Cos(1, 13, false), PK::Sin(1, 13, true), PK::Cos(3, 13, false), PK::Sin(3, 13, false)], [PK::Cos(3, 26, true), PK::Sin(3, 26, true), PK::Cos(3, 13, false), PK::Sin(3, 13, false), PK::Cos(2, 13, false), PK::Sin(2, 13, true), PK::Cos(1, 26, true), PK::Sin(1, 26, false)], [PK::Cos(1, 13, false), PK::Sin(1, 13, true), PK::Cos(2, 13, false), PK::Sin(2, 13, true), PK::Cos(3, 13, false), PK::Sin(3, 13, true), PK::Cos(5, 26, true), PK::Sin(5, 26, true)]];
const PAIR17: &[[PK; 2]] = &[[PK::Cos(1, 17, false), PK::Sin(1, 17, false)], [PK::Cos(3, 17, false), PK::Sin(3, 17, false)], [PK::Cos(7, 34, true), PK::Sin(7, 34, false)], [PK::Cos(3, 34, true), PK::Sin(3, 34, false)], [PK::Cos(2, 17, false), PK::Sin(2, 17, false)], [PK::Cos(4, 17, false), PK::Sin(4, 17, false)], [PK::Cos(5, 34, true), PK::Sin(5, 34, false)], [PK::Cos(1, 34, true), PK::Sin(1, 34, false)], [PK::Cos(3, 34, true), PK::Sin(3, 34, true)], [PK::Cos(3, 17, false), PK::Sin(3, 17, true)], [PK::Cos(7, 34, true), PK::Sin(7, 34, true)], [PK::Cos(1, 17, false), PK::Sin(1, 17, true)], [PK::Cos(1, 34, true), PK::Sin(1, 34, true)], [PK::Cos(2, 17, false), PK::Sin(2, 17, true)], [PK::Cos(5, 34, true), PK::Sin(5, 34, true)], [PK::Cos(4, 17, false), PK::Sin(4, 17, true)]];
const QUAD17: &[[PK; 4]] = &[[PK::Cos(1, 17, false), PK::Sin(1, 17, false), PK::Cos(3, 17, false), PK::Sin(3, 17, false)], [PK::Cos(3, 17, false), PK::Sin(3, 17, false), PK::Cos(1, 34, true), PK::Sin(1, 34, true)], [PK::Cos(7, 34, true), PK::Sin(7, 34, false), PK::Cos(2, 17, false), PK::Sin(2, 17, true)], [PK::Cos(3, 34, true), PK::Sin(3, 34, false), PK::Cos(4, 17, false), PK::Sin(4, 17, false)], [PK::Cos(2, 17, false), PK::Sin(2, 17, false), PK::Cos(5, 34, true), PK::Sin(5, 34, false)], [PK::Cos(4, 17, false), PK::Sin(4, 17, false), PK::Cos(7, 34, true), PK::Sin(7, 34, true)], [PK::Cos(5, 34, true), PK::Sin(5, 34, false), PK::Cos(1, 17, false), PK::Sin(1, 17, false)], [PK::Cos(1, 34, true), PK::Sin(1, 34, false), PK::Cos(3, 34, true), PK::Sin(3, 34, false)], [PK::Cos(2, 17, false), PK::Sin(2, 17, false), PK::Cos(4, 17, false), PK::Sin(4, 17, false)], [PK::Cos(5, 34, true), PK::Sin(5, 34, false), PK::Cos(7, 34, true), PK::Sin(7, 34, true)], [PK::Cos(3, 34, true), PK::Sin(3, 34, true), PK::Cos(3, 17, false), PK::Sin(3, 17, false)], [PK::Cos(3, 17, false), PK::Sin(3, 17, true), PK::Cos(5, 34, true), PK::Sin(5, 34, true)], [PK::Cos(4, 17, false), PK::Sin(4, 17, false), PK::Cos(1, 34, true), PK::Sin(1, 34, false)], [PK::Cos(1, 34, true), PK::Sin(1, 34, false), PK::Cos(1, 17, false), PK::Sin(1, 17, true)], [PK::Cos(7, 34, true), PK::Sin(7, 34, true), PK::Cos(3, 34, true), PK::Sin(3, 34, false)], [PK::Cos(1, 17, false), PK::Sin(1, 17, true), PK::Cos(2, 17, false), PK::Sin(2, 17, true)], [PK::Cos(7, 34, true), PK::Sin(7, 34, false), PK::Cos(3, 34, true), PK::Sin(3, 34, false)], [PK::Cos(2, 17, false), PK::Sin(2, 17, true), PK::Cos(4, 17, false), PK::Sin(4, 17, false)], [PK::Cos(1, 34, true), PK::Sin(1, 34, false), PK::Cos(1, 17, false), PK::Sin(1, 17, false)], [PK::Cos(1, 17, false), PK::Sin(1, 17, false), PK::Cos(2, 17, false), PK::Sin(2, 17, true)], [PK::Cos(3, 34, true), PK::Sin(3, 34, true), PK::Cos(3, 17, false), PK::Sin(3, 17, true)], [PK::Cos(3, 17, false), PK::Sin(3, 17, false), PK::Cos(5, 34, true), PK::Sin(5, 34, true)], [PK::Cos(4, 17, false), PK::Sin(4, 17, true), PK::Cos(1, 34, true), PK::Sin(1, 34, false)], [PK::Cos(5, 34, true), PK::Sin(5, 34, false), PK::Cos(7, 34, true), PK::Sin(7, 34, false)], [PK::Cos(5, 34, true), PK::Sin(5, 34, false), PK::Cos(1, 34, true), PK::Sin(1, 34, false)], [PK::Cos(1, 17, false), PK::Sin(1, 17, false), PK::Cos(3, 34, true), PK::Sin(3, 34, false)], [PK::Cos(4, 17, false), PK::Sin(4, 17, true), PK::Cos(5, 34, true), PK::Sin(5, 34, false)], [PK::Cos(1, 34, true), PK::Sin(1, 34, false), PK::Cos(7, 34, true), PK::Sin(7, 34, false)], [PK::Cos(7, 34, true), PK::Sin(7, 34, true), PK::Cos(1, 17, false), PK::Sin(1, 17, true)], [PK::Cos(3, 34, true), PK::Sin(3, 34, false), PK::Cos(2, 17, false), PK::Sin(2, 17, true)], [PK::Cos(2, 17, false), PK::Sin(2, 17, false), PK::Cos(3, 17, false), PK::Sin(3, 17, true)], [PK::Cos(3, 17, false), PK::Sin(3, 17, true), PK::Cos(4, 17, false), PK::Sin(4, 17, true)]];
const OCT17: &[[PK; 8]] = &[[PK::Cos(1, 17, false), PK::Sin(1, 17, false), PK::Cos(3, 17, false), PK::Sin(3, 17, false), PK::Cos(7, 34, true), PK::Sin(7, 34, false), PK::Cos(3, 34, true), PK::Sin(3, 34, false)], [PK::Cos(3, 17, false), PK::Sin(3, 17, false), PK::Cos(1, 34, true), PK::Sin(1, 34, true), PK::Cos(2, 17, false), PK::Sin(2, 17, true), PK::Cos(4, 17, false), PK::Sin(4, 17, false)], [PK::Cos(7, 34, true), PK::Sin(7, 34, false), PK::Cos(2, 17, false), PK::Sin(2, 17, true), PK::Cos(1, 34, true), PK::Sin(1, 34, false), PK::Cos(1, 17, false), PK::Sin(1, 17, false)], [PK::Cos(3, 34, true), PK::Sin(3, 34, false), PK::Cos(4, 17, false), PK::Sin(4, 17, false), PK::Cos(1, 17, false), PK::Sin(1, 17, false), PK::Cos(2, 17, false), PK::Sin(2, 17, true)], [PK::Cos(2, 17, false), PK::Sin(2, 17, false), PK::Cos(5, 34, true), PK::Sin(5, 34, false), PK::Cos(3, 34, true), PK::Sin(3, 34, true), PK::Cos(3, 17, false), PK::Sin(3, 17, true)], [PK::Cos(4, 17, false), PK::Sin(4, 17, false), PK::Cos(7, 34, true), PK::Sin(7, 34, true), PK::Cos(3, 17, false), PK::Sin(3, 17, false), PK::Cos(5, 34, true), PK::Sin(5, 34, true)], [PK::Cos(5, 34, true), PK::Sin(5, 34, false), PK::Cos(1, 17, false), PK::Sin(1, 17, false), PK::Cos(4, 17, false), PK::Sin(4, 17, true), PK::Cos(1, 34, true), PK::Sin(1, 34, false)], [PK::Cos(1, 34, true), PK::Sin(1, 34, false), PK::Cos(3, 34, true), PK::Sin(3, 34, false), PK::Cos(5, 34, true), PK::Sin(5, 34, false), PK::Cos(7, 34, true), PK::Sin(7, 34, false)], [PK::Cos(2, 17, false), PK::Sin(2, 17, false), PK::Cos(4, 17, false), PK::Sin(4, 17, false), PK::Cos(5, 34, true), PK::Sin(5, 34, false), PK::Cos(1, 34, true), PK::Sin(1, 34, false)], [PK::Cos(5, 34, true), PK::Sin(5, 34, false), PK::Cos(7, 34, true), PK::Sin(7, 34, true), PK::Cos(1, 17, false), PK::Sin(1, 17, false), PK::Cos(3, 34, true), PK::Sin(3, 34, false)], [PK::Cos(3, 34, true), PK::Sin(3, 34, true), PK::Cos(3, 17, false), PK::Sin(3, 17, false), PK::Cos(4, 17, false), PK::Sin(4, 17, true), PK::Cos(5, 34, true), PK::Sin(5, 34, false)], [PK::Cos(3, 17, false), PK::Sin(3, 17, true), PK::Cos(5, 34, true), PK::Sin(5, 34, true), PK::Cos(1, 34, true), PK::Sin(1, 34, false), PK::Cos(7, 34, true), PK::Sin(7, 34, false)], [PK::Cos(4, 17, false), PK::Sin(4, 17, false), PK::Cos(1, 34, true), PK::Sin(1, 34, false), PK::Cos(7, 34, true), PK::Sin(7, 34, true), PK::Cos(1, 17, false), PK::Sin(1, 17, true)], [PK::Cos(1, 34, true), PK::Sin(1, 34, false), PK::Cos(1, 17, false), PK::Sin(1, 17, true), PK::Cos(3, 34, true), PK::Sin(3, 34, false), PK::Cos(2, 17, false), PK::Sin(2, 17, true)], [PK::Cos(7, 34, true), PK::Sin(7, 34, true), PK::Cos(3, 34, true), PK::Sin(3, 34, false), PK::Cos(2, 17, false), PK::Sin(2, 17, false), PK::Cos(3, 17, false), PK::Sin(3, 17, true)], [PK::Cos(1, 17, false), PK::Sin(1, 17, true), PK::Cos(2, 17, false), PK::Sin(2, 17, true), PK::Cos(3, 17, false), PK::Sin(3, 17, true), PK::Cos(4, 17, false), PK::Sin(4, 17, true)]];
const PAIR19: &[[PK; 2]] = &[[PK::Cos(1, 19, false), PK::Sin(1, 19, false)], [PK::Cos(3, 19, false), PK::Sin(3, 19, false)], [PK::Cos(9, 38, true), PK::Sin(9, 38, false)], [PK::Cos(5, 38, true), PK::Sin(5, 38, false)], [PK::Cos(1, 38, true), PK::Sin(1, 38, true)], [PK::Cos(2, 19, false), PK::Sin(2, 19, false)], [PK::Cos(4, 19, false), PK::Sin(4, 19, false)], [PK::Cos(7, 38, true), PK::Sin(7, 38, false)], [PK::Cos(3, 38, true), PK::Sin(3, 38, false)], [PK::Cos(9, 38, true), PK::Sin(9, 38, true)], [PK::Cos(5, 38, true), PK::Sin(5, 38, true)], [PK::Cos(3, 19, false), PK::Sin(3, 19, true)], [PK::Cos(1, 38, true), PK::Sin(1, 38, false)], [PK::Cos(4, 19, false), PK::Sin(4, 19, true)], [PK::Cos(3, 38, true), PK::Sin(3, 38, true)], [PK::Cos(1, 19, false), PK::Sin(1, 19, true)], [PK::Cos(7, 38, true), PK::Sin(7, 38, true)], [PK::Cos(2, 19, false), PK::Sin(2, 19, true)]];
const QUAD19: &[[PK; 4]] = &[[PK::Cos(1, 19, false), PK::Sin(1, 19, false), PK::Cos(3, 19, false), PK::Sin(3, 19, false)], [PK::Cos(3, 19, false), PK::Sin(3, 19, false), PK::Cos(1, 38, true), PK::Sin(1, 38, false)], [PK::Cos(9, 38, true), PK::Sin(9, 38, false), PK::Cos(4, 19, false), PK::Sin(4, 19, true)], [PK::Cos(5, 38, true), PK::Sin(5, 38, false), PK::Cos(2, 19, false), PK::Sin(2, 19, false)], [PK::Cos(1, 38, true), PK::Sin(1, 38, false), PK::Cos(3, 38, true), PK::Sin(3, 38, false)], [PK::Cos(2, 19, false), PK::Sin(2, 19, false), PK::Cos(7, 38, true), PK::Sin(7, 38, false)], [PK::Cos(4, 19, false), PK::Sin(4, 19, false), PK::Cos(5, 38, true), PK::Sin(5, 38, true)], [PK::Cos(7, 38, true), PK::Sin(7, 38, false), PK::Cos(1, 19, false), PK::Sin(1, 19, true)], [PK::Cos(3, 38, true), PK::Sin(3, 38, false), PK::Cos(9, 38, true), PK::Sin(9, 38, false)], [PK::Cos(2, 19, false), PK::Sin(2, 19, false), PK::Cos(4, 19, false), PK::Sin(4, 19, false)], [PK::Cos(7, 38, true), PK::Sin(7, 38, false), PK::Cos(5, 38, true), PK::Sin(5, 38, true)], [PK::Cos(1, 38, true), PK::Sin(1, 38, true), PK::Cos(1, 19, false), PK::Sin(1, 19, false)], [PK::Cos(9, 38, true), PK::Sin(9, 38, true), PK::Cos(1, 38, true), PK::Sin(1, 38, false)], [PK::Cos(1, 19, false), PK::Sin(1, 19, true), PK::Cos(2, 19, false), PK::Sin(2, 19, true)], [PK::Cos(4, 19, false), PK::Sin(4, 19, false), PK::Cos(3, 38, true), PK::Sin(3, 38, false)], [PK::Cos(3, 38, true), PK::Sin(3, 38, false), PK::Cos(3, 19, false), PK::Sin(3, 19, true)], [PK::Cos(5, 38, true), PK::Sin(5, 38, true), PK::Cos(9, 38, true), PK::Sin(9, 38, false)], [PK::Cos(3, 19, false), PK::Sin(3, 19, true), PK::Cos(7, 38, true), PK::Sin(7, 38, true)], [PK::Cos(9, 38, true), PK::Sin(9, 38, false), PK::Cos(5, 38, true), PK::Sin(5, 38, false)], [PK::Cos(4, 19, false), PK::Sin(4, 19, true), PK::Cos(2, 19, false), PK::Sin(2, 19, false)], [PK::Cos(7, 38, true), PK::Sin(7, 38, false), PK::Cos(3, 19, false), PK::Sin(3, 19, true)], [PK::Cos(3, 19, false), PK::Sin(3, 19, true), PK::Cos(3, 38, true), PK::Sin(3, 38, true)], [PK::Cos(5, 38, true), PK::Sin(5, 38, false), PK::Cos(7, 38, true), PK::Sin(7, 38, false)], [PK::Cos(1, 38, true), PK::Sin(1, 38, true), PK::Cos(9, 38, true), PK::Sin(9, 38, true)], [PK::Cos(1, 19, false), PK::Sin(1, 19, false), PK::Cos(1, 38, true), PK::Sin(1, 38, false)], [PK::Cos(3, 38, true), PK::Sin(3, 38, true), PK::Cos(4, 19, false), PK::Sin(4, 19, false)], [PK::Cos(2, 19, false), PK::Sin(2, 19, false), PK::Cos(1, 19, false), PK::Sin(1, 19, true)], [PK::Cos(7, 38, true), PK::Sin(7, 38, false), PK::Cos(3, 38, true), PK::Sin(3, 38, false)], [PK::Cos(1, 19, false), PK::Sin(1, 19, true), PK::Cos(9, 38, true), PK::Sin(9, 38, false)], [PK::Cos(3, 38, true), PK::Sin(3, 38, true), PK::Cos(2, 19, false), PK::Sin(2, 19, false)], [PK::Cos(4, 19, false), PK::Sin(4, 19, false), PK::Cos(1, 19, false), PK::Sin(1, 19, true)], [PK::Cos(3, 19, false), PK::Sin(3, 19, true), PK::Cos(4, 19, false), PK::Sin(4, 19, true)], [PK::Cos(5, 38, true), PK::Sin(5, 38, true), PK::Cos(3, 19, false), PK::Sin(3, 19, true)], [PK::Cos(9, 38, true), PK::Sin(9, 38, false), PK::Cos(7, 38, true), PK::Sin(7, 38, true)], [PK::Cos(2, 19, false), PK::Sin(2, 19, true), PK::Cos(1, 38, true), PK::Sin(1, 38, true)], [PK::Cos(1, 38, true), PK::Sin(1, 38, true), PK::Cos(5, 38, true), PK::Sin(5, 38, false)], [PK::Cos(1, 38, true), PK::Sin(1, 38, false), PK::Cos(1, 38, true), PK::Sin(1, 38, false)], [PK::Cos(3, 38, true), PK::Sin(3, 38, false), PK::Cos(3, 38, true), PK::Sin(3, 38, false)], [PK::Cos(5, 38, true), PK::Sin(5, 38, false), PK::Cos(5, 38, true), PK::Sin(5, 38, false)], [PK::Cos(7, 38, true), PK::Sin(7, 38, false), PK::Cos(7, 38, true), PK::Sin(7, 38, false)], [PK::Cos(9, 38, true), PK::Sin(9, 38, false), PK::Cos(9, 38, true), PK::Sin(9, 38, false)], [PK::Cos(1, 19, false), PK::Sin(1, 19, true), PK::Cos(1, 19, false), PK::Sin(1, 19, true)], [PK::Cos(2, 19, false), PK::Sin(2, 19, true), PK::Cos(2, 19, false), PK::Sin(2, 19, true)], [PK::Cos(3, 19, false), PK::Sin(3, 19, true), PK::Cos(3, 19, false), PK::Sin(3, 19, true)], [PK::Cos(4, 19, false), PK::Sin(4, 19, true), PK::Cos(4, 19, false), PK::Sin(4, 19, true)]];
const OCT19: &[[PK; 8]] = &[[PK::Cos(1, 19, false), PK::Sin(1, 19, false), PK::Cos(3, 19, false), PK::Sin(3, 19, false), PK::Cos(9, 38, true), PK::Sin(9, 38, false), PK::Cos(5, 38, true), PK::Sin(5, 38, false)], [PK::Cos(3, 19, false), PK::Sin(3, 19, false), PK::Cos(1, 38, true), PK::Sin(1, 38, false), PK::Cos(4, 19, false), PK::Sin(4, 19, true), PK::Cos(2, 19, false), PK::Sin(2, 19, false)], [PK::Cos(9, 38, true), PK::Sin(9, 38, false), PK::Cos(4, 19, false), PK::Sin(4, 19, true), PK::Cos(7, 38, true), PK::Sin(7, 38, false), PK::Cos(3, 19, false), PK::Sin(3, 19, true)], [PK::Cos(5, 38, true), PK::Sin(5, 38, false), PK::Cos(2, 19, false), PK::Sin(2, 19, false), PK::Cos(3, 19, false), PK::Sin(3, 19, true), PK::Cos(3, 38, true), PK::Sin(3, 38, true)], [PK::Cos(1, 38, true), PK::Sin(1, 38, false), PK::Cos(3, 38, true), PK::Sin(3, 38, false), PK::Cos(5, 38, true), PK::Sin(5, 38, false), PK::Cos(7, 38, true), PK::Sin(7, 38, false)], [PK::Cos(2, 19, false), PK::Sin(2, 19, false), PK::Cos(7, 38, true), PK::Sin(7, 38, false), PK::Cos(1, 38, true), PK::Sin(1, 38, true), PK::Cos(9, 38, true), PK::Sin(9, 38, true)], [PK::Cos(4, 19, false), PK::Sin(4, 19, false), PK::Cos(5, 38, true), PK::Sin(5, 38, true), PK::Cos(1, 19, false), PK::Sin(1, 19, false), PK::Cos(1, 38, true), PK::Sin(1, 38, false)], [PK::Cos(7, 38, true), PK::Sin(7, 38, false), PK::Cos(1, 19, false), PK::Sin(1, 19, true), PK::Cos(3, 38, true), PK::Sin(3, 38, true), PK::Cos(4, 19, false), PK::Sin(4, 19, false)], [PK::Cos(3, 38, true), PK::Sin(3, 38, false), PK::Cos(9, 38, true), PK::Sin(9, 38, false), PK::Cos(2, 19, false), PK::Sin(2, 19, false), PK::Cos(1, 19, false), PK::Sin(1, 19, true)], [PK::Cos(2, 19, false), PK::Sin(2, 19, false), PK::Cos(4, 19, false), PK::Sin(4, 19, false), PK::Cos(7, 38, true), PK::Sin(7, 38, false), PK::Cos(3, 38, true), PK::Sin(3, 38, false)], [PK::Cos(7, 38, true), PK::Sin(7, 38, false), PK::Cos(5, 38, true), PK::Sin(5, 38, true), PK::Cos(1, 19, false), PK::Sin(1, 19, true), PK::Cos(9, 38, true), PK::Sin(9, 38, false)], [PK::Cos(1, 38, true), PK::Sin(1, 38, true), PK::Cos(1, 19, false), PK::Sin(1, 19, false), PK::Cos(3, 38, true), PK::Sin(3, 38, true), PK::Cos(2, 19, false), PK::Sin(2, 19, false)], [PK::Cos(9, 38, true), PK::Sin(9, 38, true), PK::Cos(1, 38, true), PK::Sin(1, 38, false), PK::Cos(4, 19, false), PK::Sin(4, 19, false), PK::Cos(1, 19, false), PK::Sin(1, 19, true)], [PK::Cos(1, 19, false), PK::Sin(1, 19, true), PK::Cos(2, 19, false), PK::Sin(2, 19, true), PK::Cos(3, 19, false), PK::Sin(3, 19, true), PK::Cos(4, 19, false), PK::Sin(4, 19, true)], [PK::Cos(4, 19, false), PK::Sin(4, 19, false), PK::Cos(3, 38, true), PK::Sin(3, 38, false), PK::Cos(5, 38, true), PK::Sin(5, 38, true), PK::Cos(3, 19, false), PK::Sin(3, 19, true)], [PK::Cos(3, 38, true), PK::Sin(3, 38, false), PK::Cos(3, 19, false), PK::Sin(3, 19, true), PK::Cos(9, 38, true), PK::Sin(9, 38, false), PK::Cos(7, 38, true), PK::Sin(7, 38, true)], [PK::Cos(5, 38, true), PK::Sin(5, 38, true), PK::Cos(9, 38, true), PK::Sin(9, 38, false), PK::Cos(2, 19, false), PK::Sin(2, 19, true), PK::Cos(1, 38, true), PK::Sin(1, 38, true)], [PK::Cos(3, 19, false), PK::Sin(3, 19, true), PK::Cos(7, 38, true), PK::Sin(7, 38, true), PK::Cos(1, 38, true), PK::Sin(1, 38, true), PK::Cos(5, 38, true), PK::Sin(5, 38, false)], [PK::Cos(1, 38, true), PK::Sin(1, 38, false), PK::Cos(3, 38, true), PK::Sin(3, 38, true), PK::Cos(7, 38, true), PK::Sin(7, 38, true), PK::Cos(4, 19, false), PK::Sin(4, 19, true)], [PK::Cos(3, 38, true), PK::Sin(3, 38, false), PK::Cos(9, 38, true), PK::Sin(9, 38, true), PK::Cos(1, 19, false), PK::Sin(1, 19, false), PK::Cos(5, 38, true), PK::Sin(5, 38, false)], [PK::Cos(5, 38, true), PK::Sin(5, 38, false), PK::Cos(2, 19, false), PK::Sin(2, 19, true), PK::Cos(3, 38, true), PK::Sin(3, 38, false), PK::Cos(1, 19, false), PK::Sin(1, 19, true)], [PK::Cos(7, 38, true), PK::Sin(7, 38, false), PK::Cos(1, 19, false), PK::Sin(1, 19, false), PK::Cos(4, 19, false), PK::Sin(4, 19, true), PK::Cos(1, 38, true), PK::Sin(1, 38, true)], [PK::Cos(9, 38, true), PK::Sin(9, 38, false), PK::Cos(4, 19, false), PK::Sin(4, 19, false), PK::Cos(3, 19, false), PK::Sin(3, 19, false), PK::Cos(2, 19, false), PK::Sin(2, 19, false)], [PK::Cos(1, 19, false), PK::Sin(1, 19, true), PK::Cos(3, 19, false), PK::Sin(3, 19, false), PK::Cos(5, 38, true), PK::Sin(5, 38, false), PK::Cos(3, 38, true), PK::Sin(3, 38, true)], [PK::Cos(2, 19, false), PK::Sin(2, 19, true), PK::Cos(7, 38, true), PK::Sin(7, 38, false), PK::Cos(9, 38, true), PK::Sin(9, 38, true), PK::Cos(3, 19, false), PK::Sin(3, 19, false)], [PK::Cos(3, 19, false), PK::Sin(3, 19, true), PK::Cos(1, 38, true), PK::Sin(1, 38, false), PK::Cos(2, 19, false), PK::Sin(2, 19, false), PK::Cos(9, 38, true), PK::Sin(9, 38, true)], [PK::Cos(4, 19, false), PK::Sin(4, 19, true), PK::Cos(5, 38, true), PK::Sin(5, 38, true), PK::Cos(1, 38, true), PK::Sin(1, 38, false), PK::Cos(7, 38, true), PK::Sin(7, 38, false)], [PK::Cos(1, 38, true), PK::Sin(1, 38, true), PK::Cos(5, 38, true), PK::Sin(5, 38, true), PK::Cos(9, 38, true), PK::Sin(9, 38, true), PK::Cos(3, 19, false), PK::Sin(3, 19, true)], [PK::Cos(3, 38, true), PK::Sin(3, 38, true), PK::Cos(2, 19, false), PK::Sin(2, 19, true), PK::Cos(4, 19, false), PK::Sin(4, 19, false), PK::Cos(1, 38, true), PK::Sin(1, 38, true)], [PK::Cos(5, 38, true), PK::Sin(5, 38, true), PK::Cos(3, 19, false), PK::Sin(3, 19, false), PK::Cos(7, 38, true), PK::Sin(7, 38, true), PK::Cos(4, 19, false), PK::Sin(4, 19, false)], [PK::Cos(7, 38, true), PK::Sin(7, 38, true), PK::Cos(3, 38, true), PK::Sin(3, 38, false), PK::Cos(3, 19, false), PK::Sin(3, 19, false), PK::Cos(2, 19, false), PK::Sin(2, 19, true)], [PK::Cos(9, 38, true), PK::Sin(9, 38, true), PK::Cos(7, 38, true), PK::Sin(7, 38, true), PK::Cos(5, 38, true), PK::Sin(5, 38, true), PK::Cos(3, 38, true), PK::Sin(3, 38, true)], [PK::Cos(1, 19, false), PK::Sin(1, 19, false), PK::Cos(9, 38, true), PK::Sin(9, 38, false), PK::Cos(1, 38, true), PK::Sin(1, 38, false), PK::Cos(7, 38, true), PK::Sin(7, 38, true)], [PK::Cos(2, 19, false), PK::Sin(2, 19, false), PK::Cos(1, 38, true), PK::Sin(1, 38, true), PK::Cos(1, 19, false), PK::Sin(1, 19, true), PK::Cos(5, 38, true), PK::Sin(5, 38, false)], [PK::Cos(3, 19, false), PK::Sin(3, 19, false), PK::Cos(4, 19, false), PK::Sin(4, 19, true), PK::Cos(3, 38, true), PK::Sin(3, 38, false), PK::Cos(1, 19, false), PK::Sin(1, 19, false)], [PK::Cos(4, 19, false), PK::Sin(4, 19, false), PK::Cos(1, 19, false), PK::Sin(1, 19, false), PK::Cos(2, 19, false), PK::Sin(2, 19, true), PK::Cos(9, 38, true), PK::Sin(9, 38, true)]];
const PAIR23: &[[PK; 2]] = &[[PK::Cos(1, 23, false), PK::Sin(1, 23, false)], [PK::Cos(3, 23, false), PK::Sin(3, 23, false)], [PK::Cos(5, 23, false), PK::Sin(5, 23, false)], [PK::Cos(9, 46, true), PK::Sin(9, 46, false)], [PK::Cos(5, 46, true), PK::Sin(5, 46, false)], [PK::Cos(1, 46, true), PK::Sin(1, 46, true)], [PK::Cos(2, 23, false), PK::Sin(2, 23, false)], [PK::Cos(4, 23, false), PK::Sin(4, 23, false)], [PK::Cos(11, 46, true), PK::Sin(11, 46, false)], [PK::Cos(7, 46, true), PK::Sin(7, 46, false)], [PK::Cos(3, 46, true), PK::Sin(3, 46, false)], [PK::Cos(5, 46, true), PK::Sin(5, 46, true)], [PK::Cos(5, 23, false), PK::Sin(5, 23, true)], [PK::Cos(9, 46, true), PK::Sin(9, 46, true)], [PK::Cos(3, 23, false), PK::Sin(3, 23, true)], [PK::Cos(7, 46, true), PK::Sin(7, 46, true)], [PK::Cos(2, 23, false), PK::Sin(2, 23, true)], [PK::Cos(3, 46, true), PK::Sin(3, 46, true)], [PK::Cos(11, 46, true), PK::Sin(11, 46, true)], [PK::Cos(1, 23, false), PK::Sin(1, 23, true)], [PK::Cos(4, 23, false), PK::Sin(4, 23, true)], [PK::Cos(1, 46, true), PK::Sin(1, 46, false)]];
const QUAD23: &[[PK; 4]] = &[[PK::Cos(1, 23, false), PK::Sin(1, 23, false), PK::Cos(3, 23, false), PK::Sin(3, 23, false)], [PK::Cos(3, 23, false), PK::Sin(3, 23, false), PK::Cos(5, 46, true), PK::Sin(5, 46, false)], [PK::Cos(5, 23, false), PK::Sin(5, 23, false), PK::Cos(7, 46, true), PK::Sin(7, 46, true)], [PK::Cos(9, 46, true), PK::Sin(9, 46, false), PK::Cos(2, 23, false), PK::Sin(2, 23, true)], [PK::Cos(5, 46, true), PK::Sin(5, 46, false), PK::Cos(4, 23, false), PK::Sin(4, 23, false)], [PK::Cos(1, 46, true), PK::Sin(1, 46, false), PK::Cos(3, 46, true), PK::Sin(3, 46, false)], [PK::Cos(2, 23, false), PK::Sin(2, 23, false), PK::Cos(11, 46, true), PK::Sin(11, 46, false)], [PK::Cos(4, 23, false), PK::Sin(4, 23, false), PK::Cos(1, 46, true), PK::Sin(1, 46, true)], [PK::Cos(11, 46, true), PK::Sin(11, 46, false), PK::Cos(5, 23, false), PK::Sin(5, 23, true)], [PK::Cos(7, 46, true), PK::Sin(7, 46, false), PK::Cos(1, 23, false), PK::Sin(1, 23, false)], [PK::Cos(3, 46, true), PK::Sin(3, 46, false), PK::Cos(9, 46, true), PK::Sin(9, 46, false)], [PK::Cos(2, 23, false), PK::Sin(2, 23, false), PK::Cos(4, 23, false), PK::Sin(4, 23, false)], [PK::Cos(11, 46, true), PK::Sin(11, 46, false), PK::Cos(1, 46, true), PK::Sin(1, 46, true)], [PK::Cos(3, 46, true), PK::Sin(3, 46, false), PK::Cos(3, 23, false), PK::Sin(3, 23, true)], [PK::Cos(5, 46, true), PK::Sin(5, 46, true), PK::Cos(5, 23, false), PK::Sin(5, 23, false)], [PK::Cos(5, 23, false), PK::Sin(5, 23, true), PK::Cos(3, 46, true), PK::Sin(3, 46, true)], [PK::Cos(1, 23, false), PK::Sin(1, 23, true), PK::Cos(2, 23, false), PK::Sin(2, 23, true)], [PK::Cos(4, 23, false), PK::Sin(4, 23, false), PK::Cos(7, 46, true), PK::Sin(7, 46, false)], [PK::Cos(7, 46, true), PK::Sin(7, 46, false), PK::Cos(9, 46, true), PK::Sin(9, 46, true)], [PK::Cos(1, 46, true), PK::Sin(1, 46, true), PK::Cos(1, 23, false), PK::Sin(1, 23, false)], [PK::Cos(9, 46, true), PK::Sin(9, 46, true), PK::Cos(5, 46, true), PK::Sin(5, 46, false)], [PK::Cos(3, 23, false), PK::Sin(3, 23, true), PK::Cos(11, 46, true), PK::Sin(11, 46, true)], [PK::Cos(5, 23, false), PK::Sin(5, 23, false), PK::Cos(9, 46, true), PK::Sin(9, 46, false)], [PK::Cos(7, 46, true), PK::Sin(7, 46, true), PK::Cos(2, 23, false), PK::Sin(2, 23, true)], [PK::Cos(2, 23, false), PK::Sin(2, 23, false), PK::Cos(1, 46, true), PK::Sin(1, 46, true)], [PK::Cos(1, 46, true), PK::Sin(1, 46, true), PK::Cos(3, 23, false), PK::Sin(3, 23, false)], [PK::Cos(1, 23, false), PK::Sin(1, 23, true), PK::Cos(11, 46, true), PK::Sin(11, 46, true)], [PK::Cos(5, 46, true), PK::Sin(5, 46, false), PK::Cos(7, 46, true), PK::Sin(7, 46, false)], [PK::Cos(3, 46, true), PK::Sin(3, 46, false), PK::Cos(5, 46, true), PK::Sin(5, 46, true)], [PK::Cos(3, 23, false), PK::Sin(3, 23, true), PK::Cos(5, 23, false), PK::Sin(5, 23, false)], [PK::Cos(9, 46, true), PK::Sin(9, 46, false), PK::Cos(4, 23, false), PK::Sin(4, 23, true)], [PK::Cos(11, 46, true), PK::Sin(11, 46, true), PK::Cos(3, 46, true), PK::Sin(3, 46, false)], [PK::Cos(4, 23, false), PK::Sin(4, 23, false), PK::Cos(1, 23, false), PK::Sin(1, 23, false)], [PK::Cos(11, 46, true), PK::Sin(11, 46, false), PK::Cos(7, 46, true), PK::Sin(7, 46, false)], [PK::Cos(5, 23, false), PK::Sin(5, 23, true), PK::Cos(1, 23, false), PK::Sin(1, 23, false)], [PK::Cos(9, 46, true), PK::Sin(9, 46, false), PK::Cos(11, 46, true), PK::Sin(11, 46, true)], [PK::Cos(4, 23, false), PK::Sin(4, 23, true), PK::Cos(3, 46, true), PK::Sin(3, 46, false)], [PK::Cos(7, 46, true), PK::Sin(7, 46, false), PK::Cos(3, 23, false), PK::Sin(3, 23, false)], [PK::Cos(3, 23, false), PK::Sin(3, 23, true), PK::Cos(4, 23, false), PK::Sin(4, 23, true)], [PK::Cos(1, 46, true), PK::Sin(1, 46, true), PK::Cos(9, 46, true), PK::Sin(9, 46, true)], [PK::Cos(1, 23, false), PK::Sin(1, 23, false), PK::Cos(5, 46, true), PK::Sin(5, 46, false)], [PK::Cos(3, 46, true), PK::Sin(3, 46, true), PK::Cos(2, 23, false), PK::Sin(2, 23, false)], [PK::Cos(2, 23, false), PK::Sin(2, 23, false), PK::Cos(5, 23, false), PK::Sin(5, 23, true)], [PK::Cos(5, 46, true), PK::Sin(5, 46, true), PK::Cos(1, 46, true), PK::Sin(1, 46, false)], [PK::Cos(5, 46, true), PK::Sin(5, 46, false), PK::Cos(1, 46, true), PK::Sin(1, 46, false)], [PK::Cos(4, 23, false), PK::Sin(4, 23, false), PK::Cos(3, 46, true), PK::Sin(3, 46, false)], [PK::Cos(1, 23, false), PK::Sin(1, 23, true), PK::Cos(5, 46, true), PK::Sin(5, 46, false)], [PK::Cos(11, 46, true), PK::Sin(11, 46, true), PK::Cos(7, 46, true), PK::Sin(7, 46, false)], [PK::Cos(1, 46, true), PK::Sin(1, 46, true), PK::Cos(9, 46, true), PK::Sin(9, 46, false)], [PK::Cos(9, 46, true), PK::Sin(9, 46, false), PK::Cos(11, 46, true), PK::Sin(11, 46, false)], [PK::Cos(5, 23, false), PK::Sin(5, 23, true), PK::Cos(1, 23, false), PK::Sin(1, 23, true)], [PK::Cos(3, 46, true), PK::Sin(3, 46, true), PK::Cos(2, 23, false), PK::Sin(2, 23, true)], [PK::Cos(7, 46, true), PK::Sin(7, 46, false), PK::Cos(3, 23, false), PK::Sin(3, 23, true)], [PK::Cos(3, 23, false), PK::Sin(3, 23, false), PK::Cos(4, 23, false), PK::Sin(4, 23, true)], [PK::Cos(2, 23, false), PK::Sin(2, 23, true), PK::Cos(5, 23, false), PK::Sin(5, 23, true)], [PK::Cos(3, 46, true), PK::Sin(3, 46, false), PK::Cos(1, 46, true), PK::Sin(1, 46, true)], [PK::Cos(9, 46, true), PK::Sin(9, 46, false), PK::Cos(3, 46, true), PK::Sin(3, 46, true)], [PK::Cos(4, 23, false), PK::Sin(4, 23, false), PK::Cos(5, 46, true), PK::Sin(5, 46, true)], [PK::Cos(1, 23, false), PK::Sin(1, 23, false), PK::Cos(7, 46, true), PK::Sin(7, 46, true)], [PK::Cos(2, 23, false), PK::Sin(2, 23, true), PK::Cos(9, 46, true), PK::Sin(9, 46, true)], [PK::Cos(5, 23, false), PK::Sin(5, 23, true), PK::Cos(11, 46, true), PK::Sin(11, 46, true)], [PK::Cos(3, 23, false), PK::Sin(3, 23, true), PK::Cos(1, 23, false), PK::Sin(1, 23, false)], [PK::Cos(11, 46, true), PK::Sin(11, 46, true), PK::Cos(2, 23, false), PK::Sin(2, 23, false)], [PK::Cos(5, 46, true), PK::Sin(5, 46, true), PK::Cos(3, 23, false), PK::Sin(3, 23, false)], [PK::Cos(1, 46, true), PK::Sin(1, 46, false), PK::Cos(4, 23, false), PK::Sin(4, 23, false)], [PK::Cos(7, 46, true), PK::Sin(7, 46, false), PK::Cos(5, 23, false), PK::Sin(5, 23, false)]];
const OCT23: &[[PK; 8]] = &[[PK::Cos(1, 23, false), PK::Sin(1, 23, false), PK::Cos(3, 23, false), PK::Sin(3, 23, false), PK::Cos(5, 23, false), PK::Sin(5, 23, false), PK::Cos(9, 46, true), PK::Sin(9, 46, false)], [PK::Cos(3, 23, false), PK::Sin(3, 23, false), PK::Cos(5, 46, true), PK::Sin(5, 46, false), PK::Cos(7, 46, true), PK::Sin(7, 46, true), PK::Cos(2, 23, false), PK::Sin(2, 23, true)], [PK::Cos(5, 23, false), PK::Sin(5, 23, false), PK::Cos(7, 46, true), PK::Sin(7, 46, true), PK::Cos(2, 23, false), PK::Sin(2, 23, false), PK::Cos(1, 46, true), PK::Sin(1, 46, true)], [PK::Cos(9, 46, true), PK::Sin(9, 46, false), PK::Cos(2, 23, false), PK::Sin(2, 23, true), PK::Cos(1, 46, true), PK::Sin(1, 46, true), PK::Cos(3, 23, false), PK::Sin(3, 23, false)], [PK::Cos(5, 46, true), PK::Sin(5, 46, false), PK::Cos(4, 23, false), PK::Sin(4, 23, false), PK::Cos(1, 23, false), PK::Sin(1, 23, true), PK::Cos(11, 46, true), PK::Sin(11, 46, true)], [PK::Cos(1, 46, true), PK::Sin(1, 46, false), PK::Cos(3, 46, true), PK::Sin(3, 46, false), PK::Cos(5, 46, true), PK::Sin(5, 46, false), PK::Cos(7, 46, true), PK::Sin(7, 46, false)], [PK::Cos(2, 23, false), PK::Sin(2, 23, false), PK::Cos(11, 46, true), PK::Sin(11, 46, false), PK::Cos(3, 46, true), PK::Sin(3, 46, false), PK::Cos(5, 46, true), PK::Sin(5, 46, true)], [PK::Cos(4, 23, false), PK::Sin(4, 23, false), PK::Cos(1, 46, true), PK::Sin(1, 46, true), PK::Cos(3, 23, false), PK::Sin(3, 23, true), PK::Cos(5, 23, false), PK::Sin(5, 23, false)], [PK::Cos(11, 46, true), PK::Sin(11, 46, false), PK::Cos(5, 23, false), PK::Sin(5, 23, true), PK::Cos(9, 46, true), PK::Sin(9, 46, false), PK::Cos(4, 23, false), PK::Sin(4, 23, true)], [PK::Cos(7, 46, true), PK::Sin(7, 46, false), PK::Cos(1, 23, false), PK::Sin(1, 23, false), PK::Cos(11, 46, true), PK::Sin(11, 46, true), PK::Cos(3, 46, true), PK::Sin(3, 46, false)], [PK::Cos(3, 46, true), PK::Sin(3, 46, false), PK::Cos(9, 46, true), PK::Sin(9, 46, false), PK::Cos(4, 23, false), PK::Sin(4, 23, false), PK::Cos(1, 23, false), PK::Sin(1, 23, false)], [PK::Cos(2, 23, false), PK::Sin(2, 23, false), PK::Cos(4, 23, false), PK::Sin(4, 23, false), PK::Cos(11, 46, true), PK::Sin(11, 46, false), PK::Cos(7, 46, true), PK::Sin(7, 46, false)], [PK::Cos(11, 46, true), PK::Sin(11, 46, false), PK::Cos(1, 46, true), PK::Sin(1, 46, true), PK::Cos(5, 23, false), PK::Sin(5, 23, true), PK::Cos(1, 23, false), PK::Sin(1, 23, false)], [PK::Cos(3, 46, true), PK::Sin(3, 46, false), PK::Cos(3, 23, false), PK::Sin(3, 23, true), PK::Cos(9, 46, true), PK::Sin(9, 46, false), PK::Cos(11, 46, true), PK::Sin(11, 46, true)], [PK::Cos(5, 46, true), PK::Sin(5, 46, true), PK::Cos(5, 23, false), PK::Sin(5, 23, false), PK::Cos(4, 23, false), PK::Sin(4, 23, true), PK::Cos(3, 46, true), PK::Sin(3, 46, false)], [PK::Cos(5, 23, false), PK::Sin(5, 23, true), PK::Cos(3, 46, true), PK::Sin(3, 46, true), PK::Cos(7, 46, true), PK::Sin(7, 46, false), PK::Cos(3, 23, false), PK::Sin(3, 23, false)], [PK::Cos(1, 23, false), PK::Sin(1, 23, true), PK::Cos(2, 23, false), PK::Sin(2, 23, true), PK::Cos(3, 23, false), PK::Sin(3, 23, true), PK::Cos(4, 23, false), PK::Sin(4, 23, true)], [PK::Cos(4, 23, false), PK::Sin(4, 23, false), PK::Cos(7, 46, true), PK::Sin(7, 46, false), PK::Cos(1, 46, true), PK::Sin(1, 46, true), PK::Cos(9, 46, true), PK::Sin(9, 46, true)], [PK::Cos(7, 46, true), PK::Sin(7, 46, false), PK::Cos(9, 46, true), PK::Sin(9, 46, true), PK::Cos(1, 23, false), PK::Sin(1, 23, false), PK::Cos(5, 46, true), PK::Sin(5, 46, false)], [PK::Cos(1, 46, true), PK::Sin(1, 46, true), PK::Cos(1, 23, false), PK::Sin(1, 23, false), PK::Cos(3, 46, true), PK::Sin(3, 46, true), PK::Cos(2, 23, false), PK::Sin(2, 23, false)], [PK::Cos(9, 46, true), PK::Sin(9, 46, true), PK::Cos(5, 46, true), PK::Sin(5, 46, false), PK::Cos(2, 23, false), PK::Sin(2, 23, false), PK::Cos(5, 23, false), PK::Sin(5, 23, true)], [PK::Cos(3, 23, false), PK::Sin(3, 23, true), PK::Cos(11, 46, true), PK::Sin(11, 46, true), PK::Cos(5, 46, true), PK::Sin(5, 46, true), PK::Cos(1, 46, true), PK::Sin(1, 46, false)], [PK::Cos(5, 46, true), PK::Sin(5, 46, false), PK::Cos(1, 46, true), PK::Sin(1, 46, false), PK::Cos(3, 46, true), PK::Sin(3, 46, true), PK::Cos(7, 46, true), PK::Sin(7, 46, true)], [PK::Cos(4, 23, false), PK::Sin(4, 23, false), PK::Cos(3, 46, true), PK::Sin(3, 46, false), PK::Cos(9, 46, true), PK::Sin(9, 46, true), PK::Cos(1, 23, false), PK::Sin(1, 23, true)], [PK::Cos(1, 23, false), PK::Sin(1, 23, true), PK::Cos(5, 46, true), PK::Sin(5, 46, false), PK::Cos(4, 23, false), PK::Sin(4, 23, true), PK::Cos(11, 46, true), PK::Sin(11, 46, false)], [PK::Cos(11, 46, true), PK::Sin(11, 46, true), PK::Cos(7, 46, true), PK::Sin(7, 46, false), PK::Cos(1, 23, false), PK::Sin(1, 23, true), PK::Cos(3, 46, true), PK::Sin(3, 46, true)], [PK::Cos(1, 46, true), PK::Sin(1, 46, true), PK::Cos(9, 46, true), PK::Sin(9, 46, false), PK::Cos(2, 23, false), PK::Sin(2, 23, false), PK::Cos(3, 23, false), PK::Sin(3, 23, true)], [PK::Cos(9, 46, true), PK::Sin(9, 46, false), PK::Cos(11, 46, true), PK::Sin(11, 46, false), PK::Cos(5, 23, false), PK::Sin(5, 23, false), PK::Cos(4, 23, false), PK::Sin(4, 23, false)], [PK::Cos(5, 23, false), PK::Sin(5, 23, true), PK::Cos(1, 23, false), PK::Sin(1, 23, true), PK::Cos(3, 23, false), PK::Sin(3, 23, false), PK::Cos(9, 46, true), PK::Sin(9, 46, false)], [PK::Cos(3, 46, true), PK::Sin(3, 46, true), PK::Cos(2, 23, false), PK::Sin(2, 23, true), PK::Cos(11, 46, true), PK::Sin(11, 46, false), PK::Cos(5, 46, true), PK::Sin(5, 46, true)], [PK::Cos(7, 46, true), PK::Sin(7, 46, false), PK::Cos(3, 23, false), PK::Sin(3, 23, true), PK::Cos(5, 46, true), PK::Sin(5, 46, false), PK::Cos(2, 23, false), PK::Sin(2, 23, true)], [PK::Cos(3, 23, false), PK::Sin(3, 23, false), PK::Cos(4, 23, false), PK::Sin(4, 23, true), PK::Cos(1, 46, true), PK::Sin(1, 46, true), PK::Cos(5, 23, false), PK::Sin(5, 23, false)], [PK::Cos(2, 23, false), PK::Sin(2, 23, true), PK::Cos(5, 23, false), PK::Sin(5, 23, true), PK::Cos(7, 46, true), PK::Sin(7, 46, true), PK::Cos(1, 46, true), PK::Sin(1, 46, true)], [PK::Cos(3, 46, true), PK::Sin(3, 46, false), PK::Cos(1, 46, true), PK::Sin(1, 46, true), PK::Cos(5, 46, true), PK::Sin(5, 46, true), PK::Cos(9, 46, true), PK::Sin(9, 46, true)], [PK::Cos(9, 46, true), PK::Sin(9, 46, false), PK::Cos(3, 46, true), PK::Sin(3, 46, true), PK::Cos(4, 23, false), PK::Sin(4, 23, true), PK::Cos(2, 23, false), PK::Sin(2, 23, false)], [PK::Cos(4, 23, false), PK::Sin(4, 23, false), PK::Cos(5, 46, true), PK::Sin(5, 46, true), PK::Cos(1, 23, false), PK::Sin(1, 23, false), PK::Cos(1, 46, true), PK::Sin(1, 46, false)], [PK::Cos(1, 23, false), PK::Sin(1, 23, false), PK::Cos(7, 46, true), PK::Sin(7, 46, true), PK::Cos(11, 46, true), PK::Sin(11, 46, false), PK::Cos(3, 23, false), PK::Sin(3, 23, true)], [PK::Cos(2, 23, false), PK::Sin(2, 23, true), PK::Cos(9, 46, true), PK::Sin(9, 46, true), PK::Cos(1, 46, true), PK::Sin(1, 46, false), PK::Cos(11, 46, true), PK::Sin(11, 46, false)], [PK::Cos(5, 23, false), PK::Sin(5, 23, true), PK::Cos(11, 46, true), PK::Sin(11, 46, true), PK::Cos(9, 46, true), PK::Sin(9, 46, true), PK::Cos(7, 46, true), PK::Sin(7, 46, true)], [PK::Cos(3, 23, false), PK::Sin(3, 23, true), PK::Cos(1, 23, false), PK::Sin(1, 23, false), PK::Cos(5, 23, false), PK::Sin(5, 23, false), PK::Cos(5, 46, true), PK::Sin(5, 46, false)], [PK::Cos(11, 46, true), PK::Sin(11, 46, true), PK::Cos(2, 23, false), PK::Sin(2, 23, false), PK::Cos(3, 46, true), PK::Sin(3, 46, false), PK::Cos(5, 23, false), PK::Sin(5, 23, true)], [PK::Cos(5, 46, true), PK::Sin(5, 46, true), PK::Cos(3, 23, false), PK::Sin(3, 23, false), PK::Cos(7, 46, true), PK::Sin(7, 46, true), PK::Cos(4, 23, false), PK::Sin(4, 23, false)], [PK::Cos(1, 46, true), PK::Sin(1, 46, false), PK::Cos(4, 23, false), PK::Sin(4, 23, false), PK::Cos(3, 23, false), PK::Sin(3, 23, true), PK::Cos(3, 46, true), PK::Sin(3, 46, true)], [PK::Cos(7, 46, true), PK::Sin(7, 46, false), PK::Cos(5, 23, false), PK::Sin(5, 23, false), PK::Cos(2, 23, false), PK::Sin(2, 23, false), PK::Cos(1, 23, false), PK::Sin(1, 23, true)]];
const PAIR29: &[[PK; 2]] = &[[PK::Cos(1, 29, false), PK::Sin(1, 29, false)], [PK::Cos(3, 29, false), PK::Sin(3, 29, false)], [PK::Cos(5, 29, false), PK::Sin(5, 29, false)], [PK::Cos(7, 29, false), PK::Sin(7, 29, false)], [PK::Cos(11, 58, true), PK::Sin(11, 58, false)], [PK::Cos(7, 58, true), PK::Sin(7, 58, false)], [PK::Cos(3, 58, true), PK::Sin(3, 58, false)], [PK::Cos(2, 29, false), PK::Sin(2, 29, false)], [PK::Cos(4, 29, false), PK::Sin(4, 29, false)], [PK::Cos(6, 29, false), PK::Sin(6, 29, false)], [PK::Cos(13, 58, true), PK::Sin(13, 58, false)], [PK::Cos(9, 58, true), PK::Sin(9, 58, false)], [PK::Cos(5, 58, true), PK::Sin(5, 58, false)], [PK::Cos(1, 58, true), PK::Sin(1, 58, false)], [PK::Cos(7, 58, true), PK::Sin(7, 58, true)], [PK::Cos(7, 29, false), PK::Sin(7, 29, true)], [PK::Cos(3, 29, false), PK::Sin(3, 29, true)], [PK::Cos(3, 58, true), PK::Sin(3, 58, true)], [PK::Cos(11, 58, true), PK::Sin(11, 58, true)], [PK::Cos(5, 29, false), PK::Sin(5, 29, true)], [PK::Cos(1, 29, false), PK::Sin(1, 29, true)], [PK::Cos(1, 58, true), PK::Sin(1, 58, true)], [PK::Cos(13, 58, true), PK::Sin(13, 58, true)], [PK::Cos(2, 29, false), PK::Sin(2, 29, true)], [PK::Cos(6, 29, false), PK::Sin(6, 29, true)], [PK::Cos(9, 58, true), PK::Sin(9, 58, true)], [PK::Cos(4, 29, false), PK::Sin(4, 29, true)], [PK::Cos(5, 58, true), PK::Sin(5, 58, true)]];
const QUAD29: &[[PK; 4]] = &[[PK::Cos(1, 29, false), PK::Sin(1, 29, false), PK::Cos(3, 29, false), PK::Sin(3, 29, false)], [PK::Cos(3, 29, false), PK::Sin(3, 29, false), PK::Cos(11, 58, true), PK::Sin(11, 58, false)], [PK::Cos(5, 29, false), PK::Sin(5, 29, false), PK::Cos(1, 58, true), PK::Sin(1, 58, true)], [PK::Cos(7, 29, false), PK::Sin(7, 29, false), PK::Cos(13, 58, true), PK::Sin(13, 58, true)], [PK::Cos(11, 58, true), PK::Sin(11, 58, false), PK::Cos(2, 29, false), PK::Sin(2, 29, true)], [PK::Cos(7, 58, true), PK::Sin(7, 58, false), PK::Cos(4, 29, false), PK::Sin(4, 29, false)], [PK::Cos(3, 58, true), PK::Sin(3, 58, false), PK::Cos(9, 58, true), PK::Sin(9, 58, false)], [PK::Cos(2, 29, false), PK::Sin(2, 29, false), PK::Cos(6, 29, false), PK::Sin(6, 29, false)], [PK::Cos(4, 29, false), PK::Sin(4, 29, false), PK::Cos(5, 58, true), PK::Sin(5, 58, false)], [PK::Cos(6, 29, false), PK::Sin(6, 29, false), PK::Cos(7, 58, true), PK::Sin(7, 58, true)], [PK::Cos(13, 58, true), PK::Sin(13, 58, false), PK::Cos(5, 29, false), PK::Sin(5, 29, true)], [PK::Cos(9, 58, true), PK::Sin(9, 58, false), PK::Cos(1, 29, false), PK::Sin(1, 29, false)], [PK::Cos(5, 58, true), PK::Sin(5, 58, false), PK::Cos(7, 29, false), PK::Sin(7, 29, false)], [PK::Cos(1, 58, true), PK::Sin(1, 58, false), PK::Cos(3, 58, true), PK::Sin(3, 58, false)], [PK::Cos(2, 29, false), PK::Sin(2, 29, false), PK::Cos(4, 29, false), PK::Sin(4, 29, false)], [PK::Cos(6, 29, false), PK::Sin(6, 29, false), PK::Cos(5, 58, true), PK::Sin(5, 58, false)], [PK::Cos(9, 58, true), PK::Sin(9, 58, false), PK::Cos(11, 58, true), PK::Sin(11, 58, true)], [PK::Cos(1, 58, true), PK::Sin(1, 58, false), PK::Cos(1, 29, false), PK::Sin(1, 29, true)], [PK::Cos(7, 58, true), PK::Sin(7, 58, true), PK::Cos(7, 29, false), PK::Sin(7, 29, false)], [PK::Cos(7, 29, false), PK::Sin(7, 29, true), PK::Cos(1, 58, true), PK::Sin(1, 58, true)], [PK::Cos(3, 29, false), PK::Sin(3, 29, true), PK::Cos(6, 29, false), PK::Sin(6, 29, true)], [PK::Cos(4, 29, false), PK::Sin(4, 29, false), PK::Cos(13, 58, true), PK::Sin(13, 58, false)], [PK::Cos(13, 58, true), PK::Sin(13, 58, false), PK::Cos(3, 58, true), PK::Sin(3, 58, true)], [PK::Cos(5, 58, true), PK::Sin(5, 58, false), PK::Cos(5, 29, false), PK::Sin(5, 29, true)], [PK::Cos(3, 58, true), PK::Sin(3, 58, true), PK::Cos(3, 29, false), PK::Sin(3, 29, false)], [PK::Cos(11, 58, true), PK::Sin(11, 58, true), PK::Cos(7, 58, true), PK::Sin(7, 58, false)], [PK::Cos(5, 29, false), PK::Sin(5, 29, true), PK::Cos(9, 58, true), PK::Sin(9, 58, true)], [PK::Cos(1, 29, false), PK::Sin(1, 29, true), PK::Cos(2, 29, false), PK::Sin(2, 29, true)], [PK::Cos(5, 29, false), PK::Sin(5, 29, false), PK::Cos(7, 29, false), PK::Sin(7, 29, false)], [PK::Cos(1, 58, true), PK::Sin(1, 58, true), PK::Cos(13, 58, true), PK::Sin(13, 58, true)], [PK::Cos(4, 29, false), PK::Sin(4, 29, true), PK::Cos(6, 29, false), PK::Sin(6, 29, false)], [PK::Cos(6, 29, false), PK::Sin(6, 29, false), PK::Cos(11, 58, true), PK::Sin(11, 58, true)], [PK::Cos(3, 58, true), PK::Sin(3, 58, true), PK::Cos(5, 29, false), PK::Sin(5, 29, false)], [PK::Cos(3, 29, false), PK::Sin(3, 29, true), PK::Cos(9, 58, true), PK::Sin(9, 58, true)], [PK::Cos(7, 29, false), PK::Sin(7, 29, false), PK::Cos(4, 29, false), PK::Sin(4, 29, false)], [PK::Cos(9, 58, true), PK::Sin(9, 58, false), PK::Cos(1, 58, true), PK::Sin(1, 58, false)], [PK::Cos(11, 58, true), PK::Sin(11, 58, true), PK::Cos(1, 29, false), PK::Sin(1, 29, true)], [PK::Cos(1, 29, false), PK::Sin(1, 29, false), PK::Cos(3, 58, true), PK::Sin(3, 58, false)], [PK::Cos(7, 58, true), PK::Sin(7, 58, false), PK::Cos(2, 29, false), PK::Sin(2, 29, true)], [PK::Cos(13, 58, true), PK::Sin(13, 58, true), PK::Cos(5, 58, true), PK::Sin(5, 58, false)], [PK::Cos(2, 29, false), PK::Sin(2, 29, false), PK::Cos(3, 29, false), PK::Sin(3, 29, true)], [PK::Cos(5, 58, true), PK::Sin(5, 58, false), PK::Cos(7, 58, true), PK::Sin(7, 58, false)], [PK::Cos(6, 29, false), PK::Sin(6, 29, false), PK::Cos(13, 58, true), PK::Sin(13, 58, false)], [PK::Cos(7, 58, true), PK::Sin(7, 58, true), PK::Cos(5, 29, false), PK::Sin(5, 29, true)], [PK::Cos(1, 29, false), PK::Sin(1, 29, false), PK::Cos(7, 58, true), PK::Sin(7, 58, false)], [PK::Cos(3, 58, true), PK::Sin(3, 58, false), PK::Cos(2, 29, false), PK::Sin(2, 29, true)], [PK::Cos(4, 29, false), PK::Sin(4, 29, true), PK::Cos(1, 58, true), PK::Sin(1, 58, false)], [PK::Cos(13, 58, true), PK::Sin(13, 58, false), PK::Cos(1, 29, false), PK::Sin(1, 29, false)], [PK::Cos(11, 58, true), PK::Sin(11, 58, true), PK::Cos(5, 58, true), PK::Sin(5, 58, true)], [PK::Cos(5, 58, true), PK::Sin(5, 58, false), PK::Cos(3, 58, true), PK::Sin(3, 58, true)], [PK::Cos(5, 29, false), PK::Sin(5, 29, true), PK::Cos(3, 29, false), PK::Sin(3, 29, false)], [PK::Cos(7, 29, false), PK::Sin(7, 29, false), PK::Cos(9, 58, true), PK::Sin(9, 58, true)], [PK::Cos(9, 58, true), PK::Sin(9, 58, true), PK::Cos(6, 29, false), PK::Sin(6, 29, false)], [PK::Cos(2, 29, false), PK::Sin(2, 29, false), PK::Cos(7, 29, false), PK::Sin(7, 29, true)], [PK::Cos(1, 58, true), PK::Sin(1, 58, false), PK::Cos(11, 58, true), PK::Sin(11, 58, false)], [PK::Cos(3, 29, false), PK::Sin(3, 29, true), PK::Cos(4, 29, false), PK::Sin(4, 29, true)], [PK::Cos(11, 58, true), PK::Sin(11, 58, false), PK::Cos(7, 58, true), PK::Sin(7, 58, false)], [PK::Cos(2, 29, false), PK::Sin(2, 29, true), PK::Cos(4, 29, false), PK::Sin(4, 29, false)], [PK::Cos(3, 58, true), PK::Sin(3, 58, true), PK::Cos(3, 29, false), PK::Sin(3, 29, true)], [PK::Cos(5, 29, false), PK::Sin(5, 29, false), PK::Cos(9, 58, true), PK::Sin(9, 58, true)], [PK::Cos(6, 29, false), PK::Sin(6, 29, true), PK::Cos(5, 58, true), PK::Sin(5, 58, false)], [PK::Cos(5, 58, true), PK::Sin(5, 58, false), PK::Cos(5, 29, false), PK::Sin(5, 29, false)], [PK::Cos(1, 29, false), PK::Sin(1, 29, false), PK::Cos(2, 29, false), PK::Sin(2, 29, true)], [PK::Cos(7, 58, true), PK::Sin(7, 58, true), PK::Cos(7, 29, false), PK::Sin(7, 29, true)], [PK::Cos(7, 29, false), PK::Sin(7, 29, false), PK::Cos(1, 58, true), PK::Sin(1, 58, true)], [PK::Cos(4, 29, false), PK::Sin(4, 29, true), PK::Cos(13, 58, true), PK::Sin(13, 58, false)], [PK::Cos(1, 58, true), PK::Sin(1, 58, false), PK::Cos(1, 29, false), PK::Sin(1, 29, false)], [PK::Cos(3, 29, false), PK::Sin(3, 29, false), PK::Cos(6, 29, false), PK::Sin(6, 29, true)], [PK::Cos(13, 58, true), PK::Sin(13, 58, true), PK::Cos(3, 58, true), PK::Sin(3, 58, true)], [PK::Cos(9, 58, true), PK::Sin(9, 58, false), PK::Cos(11, 58, true), PK::Sin(11, 58, false)], [PK::Cos(9, 58, true), PK::Sin(9, 58, false), PK::Cos(5, 58, true), PK::Sin(5, 58, false)], [PK::Cos(1, 29, false), PK::Sin(1, 29, false), PK::Cos(7, 29, false), PK::Sin(7, 29, false)], [PK::Cos(13, 58, true), PK::Sin(13, 58, true), PK::Cos(2, 29, false), PK::Sin(2, 29, false)], [PK::Cos(5, 58, true), PK::Sin(5, 58, false), PK::Cos(3, 29, false), PK::Sin(3, 29, true)], [PK::Cos(3, 29, false), PK::Sin(3, 29, false), PK::Cos(13, 58, true), PK::Sin(13, 58, true)], [PK::Cos(6, 29, false), PK::Sin(6, 29, true), PK::Cos(3, 58, true), PK::Sin(3, 58, true)], [PK::Cos(1, 58, true), PK::Sin(1, 58, false), PK::Cos(7, 58, true), PK::Sin(7, 58, false)], [PK::Cos(11, 58, true), PK::Sin(11, 58, true), PK::Cos(5, 29, false), PK::Sin(5, 29, true)], [PK::Cos(7, 58, true), PK::Sin(7, 58, false), PK::Cos(9, 58, true), PK::Sin(9, 58, true)], [PK::Cos(2, 29, false), PK::Sin(2, 29, false), PK::Cos(1, 58, true), PK::Sin(1, 58, false)], [PK::Cos(7, 29, false), PK::Sin(7, 29, true), PK::Cos(11, 58, true), PK::Sin(11, 58, false)], [PK::Cos(3, 58, true), PK::Sin(3, 58, false), PK::Cos(4, 29, false), PK::Sin(4, 29, false)], [PK::Cos(4, 29, false), PK::Sin(4, 29, false), PK::Cos(1, 29, false), PK::Sin(1, 29, true)], [PK::Cos(5, 29, false), PK::Sin(5, 29, true), PK::Cos(6, 29, false), PK::Sin(6, 29, true)], [PK::Cos(3, 58, true), PK::Sin(3, 58, false), PK::Cos(1, 58, true), PK::Sin(1, 58, false)], [PK::Cos(9, 58, true), PK::Sin(9, 58, false), PK::Cos(3, 58, true), PK::Sin(3, 58, false)], [PK::Cos(7, 29, false), PK::Sin(7, 29, false), PK::Cos(5, 58, true), PK::Sin(5, 58, false)], [PK::Cos(4, 29, false), PK::Sin(4, 29, false), PK::Cos(7, 58, true), PK::Sin(7, 58, false)], [PK::Cos(1, 29, false), PK::Sin(1, 29, false), PK::Cos(9, 58, true), PK::Sin(9, 58, false)], [PK::Cos(2, 29, false), PK::Sin(2, 29, true), PK::Cos(11, 58, true), PK::Sin(11, 58, false)], [PK::Cos(5, 29, false), PK::Sin(5, 29, true), PK::Cos(13, 58, true), PK::Sin(13, 58, false)], [PK::Cos(3, 29, false), PK::Sin(3, 29, true), PK::Cos(1, 29, false), PK::Sin(1, 29, true)], [PK::Cos(6, 29, false), PK::Sin(6, 29, true), PK::Cos(2, 29, false), PK::Sin(2, 29, true)], [PK::Cos(11, 58, true), PK::Sin(11, 58, true), PK::Cos(3, 29, false), PK::Sin(3, 29, true)], [PK::Cos(5, 58, true), PK::Sin(5, 58, true), PK::Cos(4, 29, false), PK::Sin(4, 29, true)], [PK::Cos(1, 58, true), PK::Sin(1, 58, false), PK::Cos(5, 29, false), PK::Sin(5, 29, true)], [PK::Cos(7, 58, true), PK::Sin(7, 58, false), PK::Cos(6, 29, false), PK::Sin(6, 29, true)], [PK::Cos(13, 58, true), PK::Sin(13, 58, false), PK::Cos(7, 29, false), PK::Sin(7, 29, true)]];
const OCT29: &[[PK; 8]] = &[[PK::Cos(1, 29, false), PK::Sin(1, 29, false), PK::Cos(3, 29, false), PK::Sin(3, 29, false), PK::Cos(5, 29, false), PK::Sin(5, 29, false), PK::Cos(7, 29, false), PK::Sin(7, 29, false)], [PK::Cos(3, 29, false), PK::Sin(3, 29, false), PK::Cos(11, 58, true), PK::Sin(11, 58, false), PK::Cos(1, 58, true), PK::Sin(1, 58, true), PK::Cos(13, 58, true), PK::Sin(13, 58, true)], [PK::Cos(5, 29, false), PK::Sin(5, 29, false), PK::Cos(1, 58, true), PK::Sin(1, 58, true), PK::Cos(4, 29, false), PK::Sin(4, 29, true), PK::Cos(6, 29, false), PK::Sin(6, 29, false)], [PK::Cos(7, 29, false), PK::Sin(7, 29, false), PK::Cos(13, 58, true), PK::Sin(13, 58, true), PK::Cos(6, 29, false), PK::Sin(6, 29, false), PK::Cos(11, 58, true), PK::Sin(11, 58, true)], [PK::Cos(11, 58, true), PK::Sin(11, 58, false), PK::Cos(2, 29, false), PK::Sin(2, 29, true), PK::Cos(3, 58, true), PK::Sin(3, 58, true), PK::Cos(5, 29, false), PK::Sin(5, 29, false)], [PK::Cos(7, 58, true), PK::Sin(7, 58, false), PK::Cos(4, 29, false), PK::Sin(4, 29, false), PK::Cos(3, 29, false), PK::Sin(3, 29, true), PK::Cos(9, 58, true), PK::Sin(9, 58, true)], [PK::Cos(3, 58, true), PK::Sin(3, 58, false), PK::Cos(9, 58, true), PK::Sin(9, 58, false), PK::Cos(7, 29, false), PK::Sin(7, 29, false), PK::Cos(4, 29, false), PK::Sin(4, 29, false)], [PK::Cos(2, 29, false), PK::Sin(2, 29, false), PK::Cos(6, 29, false), PK::Sin(6, 29, false), PK::Cos(9, 58, true), PK::Sin(9, 58, false), PK::Cos(1, 58, true), PK::Sin(1, 58, false)], [PK::Cos(4, 29, false), PK::Sin(4, 29, false), PK::Cos(5, 58, true), PK::Sin(5, 58, false), PK::Cos(11, 58, true), PK::Sin(11, 58, true), PK::Cos(1, 29, false), PK::Sin(1, 29, true)], [PK::Cos(6, 29, false), PK::Sin(6, 29, false), PK::Cos(7, 58, true), PK::Sin(7, 58, true), PK::Cos(1, 29, false), PK::Sin(1, 29, false), PK::Cos(3, 58, true), PK::Sin(3, 58, false)], [PK::Cos(13, 58, true), PK::Sin(13, 58, false), PK::Cos(5, 29, false), PK::Sin(5, 29, true), PK::Cos(7, 58, true), PK::Sin(7, 58, false), PK::Cos(2, 29, false), PK::Sin(2, 29, true)], [PK::Cos(9, 58, true), PK::Sin(9, 58, false), PK::Cos(1, 29, false), PK::Sin(1, 29, false), PK::Cos(13, 58, true), PK::Sin(13, 58, true), PK::Cos(5, 58, true), PK::Sin(5, 58, false)], [PK::Cos(5, 58, true), PK::Sin(5, 58, false), PK::Cos(7, 29, false), PK::Sin(7, 29, false), PK::Cos(2, 29, false), PK::Sin(2, 29, false), PK::Cos(3, 29, false), PK::Sin(3, 29, true)], [PK::Cos(1, 58, true), PK::Sin(1, 58, false), PK::Cos(3, 58, true), PK::Sin(3, 58, false), PK::Cos(5, 58, true), PK::Sin(5, 58, false), PK::Cos(7, 58, true), PK::Sin(7, 58, false)], [PK::Cos(2, 29, false), PK::Sin(2, 29, false), PK::Cos(4, 29, false), PK::Sin(4, 29, false), PK::Cos(6, 29, false), PK::Sin(6, 29, false), PK::Cos(13, 58, true), PK::Sin(13, 58, false)], [PK::Cos(6, 29, false), PK::Sin(6, 29, false), PK::Cos(5, 58, true), PK::Sin(5, 58, false), PK::Cos(7, 58, true), PK::Sin(7, 58, true), PK::Cos(5, 29, false), PK::Sin(5, 29, true)], [PK::Cos(9, 58, true), PK::Sin(9, 58, false), PK::Cos(11, 58, true), PK::Sin(11, 58, true), PK::Cos(1, 29, false), PK::Sin(1, 29, false), PK::Cos(7, 58, true), PK::Sin(7, 58, false)], [PK::Cos(1, 58, true), PK::Sin(1, 58, false), PK::Cos(1, 29, false), PK::Sin(1, 29, true), PK::Cos(3, 58, true), PK::Sin(3, 58, false), PK::Cos(2, 29, false), PK::Sin(2, 29, true)], [PK::Cos(7, 58, true), PK::Sin(7, 58, true), PK::Cos(7, 29, false), PK::Sin(7, 29, false), PK::Cos(4, 29, false), PK::Sin(4, 29, true), PK::Cos(1, 58, true), PK::Sin(1, 58, false)], [PK::Cos(7, 29, false), PK::Sin(7, 29, true), PK::Cos(1, 58, true), PK::Sin(1, 58, true), PK::Cos(13, 58, true), PK::Sin(13, 58, false), PK::Cos(1, 29, false), PK::Sin(1, 29, false)], [PK::Cos(3, 29, false), PK::Sin(3, 29, true), PK::Cos(6, 29, false), PK::Sin(6, 29, true), PK::Cos(11, 58, true), PK::Sin(11, 58, true), PK::Cos(5, 58, true), PK::Sin(5, 58, true)], [PK::Cos(4, 29, false), PK::Sin(4, 29, false), PK::Cos(13, 58, true), PK::Sin(13, 58, false), PK::Cos(5, 58, true), PK::Sin(5, 58, false), PK::Cos(3, 58, true), PK::Sin(3, 58, true)], [PK::Cos(13, 58, true), PK::Sin(13, 58, false), PK::Cos(3, 58, true), PK::Sin(3, 58, true), PK::Cos(5, 29, false), PK::Sin(5, 29, true), PK::Cos(3, 29, false), PK::Sin(3, 29, false)], [PK::Cos(5, 58, true), PK::Sin(5, 58, false), PK::Cos(5, 29, false), PK::Sin(5, 29, true), PK::Cos(7, 29, false), PK::Sin(7, 29, false), PK::Cos(9, 58, true), PK::Sin(9, 58, true)], [PK::Cos(3, 58, true), PK::Sin(3, 58, true), PK::Cos(3, 29, false), PK::Sin(3, 29, false), PK::Cos(9, 58, true), PK::Sin(9, 58, true), PK::Cos(6, 29, false), PK::Sin(6, 29, false)], [PK::Cos(11, 58, true), PK::Sin(11, 58, true), PK::Cos(7, 58, true), PK::Sin(7, 58, false), PK::Cos(2, 29, false), PK::Sin(2, 29, false), PK::Cos(7, 29, false), PK::Sin(7, 29, true)], [PK::Cos(5, 29, false), PK::Sin(5, 29, true), PK::Cos(9, 58, true), PK::Sin(9, 58, true), PK::Cos(1, 58, true), PK::Sin(1, 58, false), PK::Cos(11, 58, true), PK::Sin(11, 58, false)], [PK::Cos(1, 29, false), PK::Sin(1, 29, true), PK::Cos(2, 29, false), PK::Sin(2, 29, true), PK::Cos(3, 29, false), PK::Sin(3, 29, true), PK::Cos(4, 29, false), PK::Sin(4, 29, true)], [PK::Cos(11, 58, true), PK::Sin(11, 58, false), PK::Cos(7, 58, true), PK::Sin(7, 58, false), PK::Cos(3, 58, true), PK::Sin(3, 58, false), PK::Cos(1, 58, true), PK::Sin(1, 58, true)], [PK::Cos(2, 29, false), PK::Sin(2, 29, true), PK::Cos(4, 29, false), PK::Sin(4, 29, false), PK::Cos(9, 58, true), PK::Sin(9, 58, false), PK::Cos(3, 58, true), PK::Sin(3, 58, true)], [PK::Cos(3, 58, true), PK::Sin(3, 58, true), PK::Cos(3, 29, false), PK::Sin(3, 29, true), PK::Cos(7, 29, false), PK::Sin(7, 29, false), PK::Cos(5, 58, true), PK::Sin(5, 58, true)], [PK::Cos(5, 29, false), PK::Sin(5, 29, false), PK::Cos(9, 58, true), PK::Sin(9, 58, true), PK::Cos(4, 29, false), PK::Sin(4, 29, false), PK::Cos(7, 58, true), PK::Sin(7, 58, true)], [PK::Cos(6, 29, false), PK::Sin(6, 29, true), PK::Cos(5, 58, true), PK::Sin(5, 58, false), PK::Cos(1, 29, false), PK::Sin(1, 29, false), PK::Cos(9, 58, true), PK::Sin(9, 58, true)], [PK::Cos(5, 58, true), PK::Sin(5, 58, false), PK::Cos(5, 29, false), PK::Sin(5, 29, false), PK::Cos(2, 29, false), PK::Sin(2, 29, true), PK::Cos(11, 58, true), PK::Sin(11, 58, true)], [PK::Cos(1, 29, false), PK::Sin(1, 29, false), PK::Cos(2, 29, false), PK::Sin(2, 29, true), PK::Cos(5, 29, false), PK::Sin(5, 29, true), PK::Cos(13, 58, true), PK::Sin(13, 58, true)], [PK::Cos(7, 58, true), PK::Sin(7, 58, true), PK::Cos(7, 29, false), PK::Sin(7, 29, true), PK::Cos(3, 29, false), PK::Sin(3, 29, true), PK::Cos(1, 29, false), PK::Sin(1, 29, false)], [PK::Cos(7, 29, false), PK::Sin(7, 29, false), PK::Cos(1, 58, true), PK::Sin(1, 58, true), PK::Cos(6, 29, false), PK::Sin(6, 29, true), PK::Cos(2, 29, false), PK::Sin(2, 29, false)], [PK::Cos(4, 29, false), PK::Sin(4, 29, true), PK::Cos(13, 58, true), PK::Sin(13, 58, false), PK::Cos(11, 58, true), PK::Sin(11, 58, true), PK::Cos(3, 29, false), PK::Sin(3, 29, false)], [PK::Cos(1, 58, true), PK::Sin(1, 58, false), PK::Cos(1, 29, false), PK::Sin(1, 29, false), PK::Cos(5, 58, true), PK::Sin(5, 58, true), PK::Cos(4, 29, false), PK::Sin(4, 29, false)], [PK::Cos(3, 29, false), PK::Sin(3, 29, false), PK::Cos(6, 29, false), PK::Sin(6, 29, true), PK::Cos(1, 58, true), PK::Sin(1, 58, false), PK::Cos(5, 29, false), PK::Sin(5, 29, false)], [PK::Cos(13, 58, true), PK::Sin(13, 58, true), PK::Cos(3, 58, true), PK::Sin(3, 58, true), PK::Cos(7, 58, true), PK::Sin(7, 58, false), PK::Cos(6, 29, false), PK::Sin(6, 29, false)], [PK::Cos(9, 58, true), PK::Sin(9, 58, false), PK::Cos(11, 58, true), PK::Sin(11, 58, false), PK::Cos(13, 58, true), PK::Sin(13, 58, false), PK::Cos(7, 29, false), PK::Sin(7, 29, false)], [PK::Cos(9, 58, true), PK::Sin(9, 58, false), PK::Cos(5, 58, true), PK::Sin(5, 58, false), PK::Cos(1, 58, true), PK::Sin(1, 58, false), PK::Cos(3, 58, true), PK::Sin(3, 58, true)], [PK::Cos(1, 29, false), PK::Sin(1, 29, false), PK::Cos(7, 29, false), PK::Sin(7, 29, false), PK::Cos(3, 58, true), PK::Sin(3, 58, false), PK::Cos(9, 58, true), PK::Sin(9, 58, true)], [PK::Cos(13, 58, true), PK::Sin(13, 58, true), PK::Cos(2, 29, false), PK::Sin(2, 29, false), PK::Cos(5, 58, true), PK::Sin(5, 58, false), PK::Cos(7, 29, false), PK::Sin(7, 29, true)], [PK::Cos(5, 58, true), PK::Sin(5, 58, false), PK::Cos(3, 29, false), PK::Sin(3, 29, true), PK::Cos(7, 58, true), PK::Sin(7, 58, false), PK::Cos(4, 29, false), PK::Sin(4, 29, true)], [PK::Cos(3, 29, false), PK::Sin(3, 29, false), PK::Cos(13, 58, true), PK::Sin(13, 58, true), PK::Cos(9, 58, true), PK::Sin(9, 58, false), PK::Cos(1, 29, false), PK::Sin(1, 29, true)], [PK::Cos(6, 29, false), PK::Sin(6, 29, true), PK::Cos(3, 58, true), PK::Sin(3, 58, true), PK::Cos(11, 58, true), PK::Sin(11, 58, false), PK::Cos(2, 29, false), PK::Sin(2, 29, false)], [PK::Cos(1, 58, true), PK::Sin(1, 58, false), PK::Cos(7, 58, true), PK::Sin(7, 58, false), PK::Cos(13, 58, true), PK::Sin(13, 58, false), PK::Cos(5, 29, false), PK::Sin(5, 29, false)], [PK::Cos(11, 58, true), PK::Sin(11, 58, true), PK::Cos(5, 29, false), PK::Sin(5, 29, true), PK::Cos(1, 29, false), PK::Sin(1, 29, true), PK::Cos(3, 29, false), PK::Sin(3, 29, false)], [PK::Cos(7, 58, true), PK::Sin(7, 58, false), PK::Cos(9, 58, true), PK::Sin(9, 58, true), PK::Cos(2, 29, false), PK::Sin(2, 29, true), PK::Cos(6, 29, false), PK::Sin(6, 29, false)], [PK::Cos(2, 29, false), PK::Sin(2, 29, false), PK::Cos(1, 58, true), PK::Sin(1, 58, false), PK::Cos(3, 29, false), PK::Sin(3, 29, true), PK::Cos(11, 58, true), PK::Sin(11, 58, false)], [PK::Cos(7, 29, false), PK::Sin(7, 29, true), PK::Cos(11, 58, true), PK::Sin(11, 58, false), PK::Cos(4, 29, false), PK::Sin(4, 29, true), PK::Cos(5, 58, true), PK::Sin(5, 58, false)], [PK::Cos(3, 58, true), PK::Sin(3, 58, false), PK::Cos(4, 29, false), PK::Sin(4, 29, false), PK::Cos(5, 29, false), PK::Sin(5, 29, true), PK::Cos(1, 58, true), PK::Sin(1, 58, true)], [PK::Cos(4, 29, false), PK::Sin(4, 29, false), PK::Cos(1, 29, false), PK::Sin(1, 29, true), PK::Cos(6, 29, false), PK::Sin(6, 29, true), PK::Cos(7, 58, true), PK::Sin(7, 58, true)], [PK::Cos(5, 29, false), PK::Sin(5, 29, true), PK::Cos(6, 29, false), PK::Sin(6, 29, true), PK::Cos(7, 29, false), PK::Sin(7, 29, true), PK::Cos(13, 58, true), PK::Sin(13, 58, true)]];
const PAIR31: &[[PK; 2]] = &[[PK::Cos(1, 31, false), PK::Sin(1, 31, false)], [PK::Cos(3, 31, false), PK::Sin(3, 31, false)], [PK::Cos(5, 31, false), PK::Sin(5, 31, false)], [PK::Cos(7, 31, false), PK::Sin(7, 31, false)], [PK::Cos(13, 62, true), PK::Sin(13, 62, false)], [PK::Cos(9, 62, true), PK::Sin(9, 62, false)], [PK::Cos(5, 62, true), PK::Sin(5, 62, false)], [PK::Cos(1, 62, true), PK::Sin(1, 62, true)], [PK::Cos(2, 31, false), PK::Sin(2, 31, false)], [PK::Cos(4, 31, false), PK::Sin(4, 31, false)], [PK::Cos(6, 31, false), PK::Sin(6, 31, false)], [PK::Cos(15, 62, true), PK::Sin(15, 62, false)], [PK::Cos(11, 62, true), PK::Sin(11, 62, false)], [PK::Cos(7, 62, true), PK::Sin(7, 62, false)], [PK::Cos(3, 62, true), PK::Sin(3, 62, false)], [PK::Cos(5, 62, true), PK::Sin(5, 62, true)], [PK::Cos(13, 62, true), PK::Sin(13, 62, true)], [PK::Cos(5, 31, false), PK::Sin(5, 31, true)], [PK::Cos(9, 62, true), PK::Sin(9, 62, true)], [PK::Cos(7, 31, false), PK::Sin(7, 31, true)], [PK::Cos(3, 31, false), PK::Sin(3, 31, true)], [PK::Cos(1, 62, true), PK::Sin(1, 62, false)], [PK::Cos(11, 62, true), PK::Sin(11, 62, true)], [PK::Cos(4, 31, false), PK::Sin(4, 31, true)], [PK::Cos(3, 62, true), PK::Sin(3, 62, true)], [PK::Cos(1, 31, false), PK::Sin(1, 31, true)], [PK::Cos(6, 31, false), PK::Sin(6, 31, true)], [PK::Cos(7, 62, true), PK::Sin(7, 62, true)], [PK::Cos(2, 31, false), PK::Sin(2, 31, true)], [PK::Cos(15, 62, true), PK::Sin(15, 62, true)]];
const QUAD31: &[[PK; 4]] = &[[PK::Cos(1, 31, false), PK::Sin(1, 31, false), PK::Cos(3, 31, false), PK::Sin(3, 31, false)], [PK::Cos(3, 31, false), PK::Sin(3, 31, false), PK::Cos(13, 62, true), PK::Sin(13, 62, false)], [PK::Cos(5, 31, false), PK::Sin(5, 31, false), PK::Cos(1, 62, true), PK::Sin(1, 62, false)], [PK::Cos(7, 31, false), PK::Sin(7, 31, false), PK::Cos(11, 62, true), PK::Sin(11, 62, true)], [PK::Cos(13, 62, true), PK::Sin(13, 62, false), PK::Cos(4, 31, false), PK::Sin(4, 31, true)], [PK::Cos(9, 62, true), PK::Sin(9, 62, false), PK::Cos(2, 31, false), PK::Sin(2, 31, false)], [PK::Cos(5, 62, true), PK::Sin(5, 62, false), PK::Cos(15, 62, true), PK::Sin(15, 62, false)], [PK::Cos(1, 62, true), PK::Sin(1, 62, false), PK::Cos(3, 62, true), PK::Sin(3, 62, false)], [PK::Cos(2, 31, false), PK::Sin(2, 31, false), PK::Cos(6, 31, false), PK::Sin(6, 31, false)], [PK::Cos(4, 31, false), PK::Sin(4, 31, false), PK::Cos(7, 62, true), PK::Sin(7, 62, false)], [PK::Cos(6, 31, false), PK::Sin(6, 31, false), PK::Cos(5, 62, true), PK::Sin(5, 62, true)], [PK::Cos(15, 62, true), PK::Sin(15, 62, false), PK::Cos(7, 31, false), PK::Sin(7, 31, true)], [PK::Cos(11, 62, true), PK::Sin(11, 62, false), PK::Cos(1, 31, false), PK::Sin(1, 31, true)], [PK::Cos(7, 62, true), PK::Sin(7, 62, false), PK::Cos(5, 31, false), PK::Sin(5, 31, false)], [PK::Cos(3, 62, true), PK::Sin(3, 62, false), PK::Cos(9, 62, true), PK::Sin(9, 62, false)], [PK::Cos(2, 31, false), PK::Sin(2, 31, false), PK::Cos(4, 31, false), PK::Sin(4, 31, false)], [PK::Cos(6, 31, false), PK::Sin(6, 31, false), PK::Cos(7, 62, true), PK::Sin(7, 62, false)], [PK::Cos(11, 62, true), PK::Sin(11, 62, false), PK::Cos(9, 62, true), PK::Sin(9, 62, true)], [PK::Cos(3, 62, true), PK::Sin(3, 62, false), PK::Cos(3, 31, false), PK::Sin(3, 31, true)], [PK::Cos(5, 62, true), PK::Sin(5, 62, true), PK::Cos(5, 31, false), PK::Sin(5, 31, false)], [PK::Cos(13, 62, true), PK::Sin(13, 62, true), PK::Cos(5, 62, true), PK::Sin(5, 62, false)], [PK::Cos(5, 31, false), PK::Sin(5, 31, true), PK::Cos(11, 62, true), PK::Sin(11, 62, true)], [PK::Cos(1, 31, false), PK::Sin(1, 31, true), PK::Cos(2, 31, false), PK::Sin(2, 31, true)], [PK::Cos(4, 31, false), PK::Sin(4, 31, false), PK::Cos(15, 62, true), PK::Sin(15, 62, false)], [PK::Cos(15, 62, true), PK::Sin(15, 62, false), PK::Cos(1, 62, true), PK::Sin(1, 62, true)], [PK::Cos(7, 62, true), PK::Sin(7, 62, false), PK::Cos(7, 31, false), PK::Sin(7, 31, true)], [PK::Cos(1, 62, true), PK::Sin(1, 62, true), PK::Cos(1, 31, false), PK::Sin(1, 31, false)], [PK::Cos(9, 62, true), PK::Sin(9, 62, true), PK::Cos(13, 62, true), PK::Sin(13, 62, false)], [PK::Cos(7, 31, false), PK::Sin(7, 31, true), PK::Cos(3, 62, true), PK::Sin(3, 62, true)], [PK::Cos(3, 31, false), PK::Sin(3, 31, true), PK::Cos(6, 31, false), PK::Sin(6, 31, true)], [PK::Cos(5, 31, false), PK::Sin(5, 31, false), PK::Cos(7, 31, false), PK::Sin(7, 31, false)], [PK::Cos(1, 62, true), PK::Sin(1, 62, false), PK::Cos(11, 62, true), PK::Sin(11, 62, true)], [PK::Cos(6, 31, false), PK::Sin(6, 31, true), PK::Cos(4, 31, false), PK::Sin(4, 31, false)], [PK::Cos(4, 31, false), PK::Sin(4, 31, false), PK::Cos(5, 62, true), PK::Sin(5, 62, true)], [PK::Cos(3, 62, true), PK::Sin(3, 62, false), PK::Cos(1, 31, false), PK::Sin(1, 31, false)], [PK::Cos(7, 31, false), PK::Sin(7, 31, true), PK::Cos(1, 62, true), PK::Sin(1, 62, false)], [PK::Cos(3, 31, false), PK::Sin(3, 31, false), PK::Cos(2, 31, false), PK::Sin(2, 31, true)], [PK::Cos(5, 62, true), PK::Sin(5, 62, false), PK::Cos(7, 62, true), PK::Sin(7, 62, false)], [PK::Cos(11, 62, true), PK::Sin(11, 62, false), PK::Cos(3, 62, true), PK::Sin(3, 62, false)], [PK::Cos(9, 62, true), PK::Sin(9, 62, true), PK::Cos(3, 31, false), PK::Sin(3, 31, true)], [PK::Cos(1, 31, false), PK::Sin(1, 31, true), PK::Cos(9, 62, true), PK::Sin(9, 62, false)], [PK::Cos(13, 62, true), PK::Sin(13, 62, false), PK::Cos(6, 31, false), PK::Sin(6, 31, true)], [PK::Cos(7, 62, true), PK::Sin(7, 62, true), PK::Cos(15, 62, true), PK::Sin(15, 62, false)], [PK::Cos(2, 31, false), PK::Sin(2, 31, true), PK::Cos(13, 62, true), PK::Sin(13, 62, true)], [PK::Cos(15, 62, true), PK::Sin(15, 62, false), PK::Cos(5, 31, false), PK::Sin(5, 31, false)], [PK::Cos(6, 31, false), PK::Sin(6, 31, false), PK::Cos(15, 62, true), PK::Sin(15, 62, false)], [PK::Cos(5, 62, true), PK::Sin(5, 62, true), PK::Cos(7, 31, false), PK::Sin(7, 31, true)], [PK::Cos(1, 31, false), PK::Sin(1, 31, true), PK::Cos(13, 62, true), PK::Sin(13, 62, false)], [PK::Cos(9, 62, true), PK::Sin(9, 62, false), PK::Cos(6, 31, false), PK::Sin(6, 31, true)], [PK::Cos(15, 62, true), PK::Sin(15, 62, true), PK::Cos(11, 62, true), PK::Sin(11, 62, false)], [PK::Cos(4, 31, false), PK::Sin(4, 31, false), PK::Cos(5, 31, false), PK::Sin(5, 31, true)], [PK::Cos(1, 62, true), PK::Sin(1, 62, true), PK::Cos(9, 62, true), PK::Sin(9, 62, false)], [PK::Cos(3, 31, false), PK::Sin(3, 31, true), PK::Cos(4, 31, false), PK::Sin(4, 31, true)], [PK::Cos(7, 62, true), PK::Sin(7, 62, false), PK::Cos(1, 62, true), PK::Sin(1, 62, true)], [PK::Cos(7, 31, false), PK::Sin(7, 31, true), PK::Cos(1, 31, false), PK::Sin(1, 31, false)], [PK::Cos(5, 31, false), PK::Sin(5, 31, false), PK::Cos(3, 62, true), PK::Sin(3, 62, true)], [PK::Cos(3, 62, true), PK::Sin(3, 62, true), PK::Cos(2, 31, false), PK::Sin(2, 31, false)], [PK::Cos(2, 31, false), PK::Sin(2, 31, true), PK::Cos(5, 62, true), PK::Sin(5, 62, true)], [PK::Cos(11, 62, true), PK::Sin(11, 62, false), PK::Cos(3, 31, false), PK::Sin(3, 31, false)], [PK::Cos(13, 62, true), PK::Sin(13, 62, true), PK::Cos(7, 62, true), PK::Sin(7, 62, true)], [PK::Cos(13, 62, true), PK::Sin(13, 62, false), PK::Cos(9, 62, true), PK::Sin(9, 62, false)], [PK::Cos(4, 31, false), PK::Sin(4, 31, true), PK::Cos(2, 31, false), PK::Sin(2, 31, false)], [PK::Cos(3, 62, true), PK::Sin(3, 62, false), PK::Cos(7, 31, false), PK::Sin(7, 31, true)], [PK::Cos(1, 31, false), PK::Sin(1, 31, false), PK::Cos(1, 62, true), PK::Sin(1, 62, false)], [PK::Cos(7, 62, true), PK::Sin(7, 62, true), PK::Cos(6, 31, false), PK::Sin(6, 31, false)], [PK::Cos(6, 31, false), PK::Sin(6, 31, false), PK::Cos(3, 31, false), PK::Sin(3, 31, true)], [PK::Cos(7, 31, false), PK::Sin(7, 31, true), PK::Cos(7, 62, true), PK::Sin(7, 62, true)], [PK::Cos(9, 62, true), PK::Sin(9, 62, false), PK::Cos(11, 62, true), PK::Sin(11, 62, false)], [PK::Cos(5, 62, true), PK::Sin(5, 62, true), PK::Cos(13, 62, true), PK::Sin(13, 62, true)], [PK::Cos(5, 31, false), PK::Sin(5, 31, false), PK::Cos(5, 62, true), PK::Sin(5, 62, false)], [PK::Cos(15, 62, true), PK::Sin(15, 62, true), PK::Cos(4, 31, false), PK::Sin(4, 31, false)], [PK::Cos(11, 62, true), PK::Sin(11, 62, false), PK::Cos(5, 31, false), PK::Sin(5, 31, true)], [PK::Cos(3, 31, false), PK::Sin(3, 31, true), PK::Cos(3, 62, true), PK::Sin(3, 62, true)], [PK::Cos(1, 62, true), PK::Sin(1, 62, false), PK::Cos(15, 62, true), PK::Sin(15, 62, false)], [PK::Cos(2, 31, false), PK::Sin(2, 31, false), PK::Cos(1, 31, false), PK::Sin(1, 31, true)], [PK::Cos(11, 62, true), PK::Sin(11, 62, false), PK::Cos(7, 62, true), PK::Sin(7, 62, false)], [PK::Cos(1, 31, false), PK::Sin(1, 31, true), PK::Cos(5, 31, false), PK::Sin(5, 31, false)], [PK::Cos(7, 62, true), PK::Sin(7, 62, true), PK::Cos(2, 31, false), PK::Sin(2, 31, true)], [PK::Cos(15, 62, true), PK::Sin(15, 62, false), PK::Cos(13, 62, true), PK::Sin(13, 62, true)], [PK::Cos(3, 31, false), PK::Sin(3, 31, true), PK::Cos(1, 62, true), PK::Sin(1, 62, false)], [PK::Cos(3, 62, true), PK::Sin(3, 62, true), PK::Cos(15, 62, true), PK::Sin(15, 62, false)], [PK::Cos(6, 31, false), PK::Sin(6, 31, false), PK::Cos(1, 31, false), PK::Sin(1, 31, false)], [PK::Cos(5, 31, false), PK::Sin(5, 31, true), PK::Cos(6, 31, false), PK::Sin(6, 31, true)], [PK::Cos(9, 62, true), PK::Sin(9, 62, true), PK::Cos(7, 31, false), PK::Sin(7, 31, true)], [PK::Cos(13, 62, true), PK::Sin(13, 62, false), PK::Cos(3, 62, true), PK::Sin(3, 62, true)], [PK::Cos(2, 31, false), PK::Sin(2, 31, true), PK::Cos(11, 62, true), PK::Sin(11, 62, false)], [PK::Cos(5, 62, true), PK::Sin(5, 62, true), PK::Cos(3, 31, false), PK::Sin(3, 31, false)], [PK::Cos(7, 31, false), PK::Sin(7, 31, false), PK::Cos(4, 31, false), PK::Sin(4, 31, true)], [PK::Cos(4, 31, false), PK::Sin(4, 31, true), PK::Cos(9, 62, true), PK::Sin(9, 62, true)], [PK::Cos(1, 62, true), PK::Sin(1, 62, true), PK::Cos(5, 62, true), PK::Sin(5, 62, false)], [PK::Cos(5, 62, true), PK::Sin(5, 62, false), PK::Cos(1, 62, true), PK::Sin(1, 62, false)], [PK::Cos(15, 62, true), PK::Sin(15, 62, false), PK::Cos(3, 62, true), PK::Sin(3, 62, false)], [PK::Cos(3, 31, false), PK::Sin(3, 31, false), PK::Cos(5, 62, true), PK::Sin(5, 62, false)], [PK::Cos(2, 31, false), PK::Sin(2, 31, true), PK::Cos(7, 62, true), PK::Sin(7, 62, false)], [PK::Cos(7, 31, false), PK::Sin(7, 31, true), PK::Cos(9, 62, true), PK::Sin(9, 62, false)], [PK::Cos(7, 62, true), PK::Sin(7, 62, true), PK::Cos(11, 62, true), PK::Sin(11, 62, false)], [PK::Cos(3, 62, true), PK::Sin(3, 62, false), PK::Cos(13, 62, true), PK::Sin(13, 62, false)], [PK::Cos(13, 62, true), PK::Sin(13, 62, false), PK::Cos(15, 62, true), PK::Sin(15, 62, false)], [PK::Cos(5, 31, false), PK::Sin(5, 31, true), PK::Cos(1, 31, false), PK::Sin(1, 31, true)], [PK::Cos(11, 62, true), PK::Sin(11, 62, true), PK::Cos(2, 31, false), PK::Sin(2, 31, true)], [PK::Cos(1, 62, true), PK::Sin(1, 62, true), PK::Cos(3, 31, false), PK::Sin(3, 31, true)], [PK::Cos(9, 62, true), PK::Sin(9, 62, false), PK::Cos(4, 31, false), PK::Sin(4, 31, true)], [PK::Cos(6, 31, false), PK::Sin(6, 31, false), PK::Cos(5, 31, false), PK::Sin(5, 31, true)], [PK::Cos(1, 31, false), PK::Sin(1, 31, false), PK::Cos(6, 31, false), PK::Sin(6, 31, true)], [PK::Cos(4, 31, false), PK::Sin(4, 31, true), PK::Cos(7, 31, false), PK::Sin(7, 31, true)], [PK::Cos(3, 62, true), PK::Sin(3, 62, false), PK::Cos(1, 62, true), PK::Sin(1, 62, true)], [PK::Cos(9, 62, true), PK::Sin(9, 62, false), PK::Cos(3, 62, true), PK::Sin(3, 62, true)], [PK::Cos(15, 62, true), PK::Sin(15, 62, false), PK::Cos(5, 62, true), PK::Sin(5, 62, true)], [PK::Cos(5, 31, false), PK::Sin(5, 31, false), PK::Cos(7, 62, true), PK::Sin(7, 62, true)], [PK::Cos(2, 31, false), PK::Sin(2, 31, false), PK::Cos(9, 62, true), PK::Sin(9, 62, true)], [PK::Cos(1, 31, false), PK::Sin(1, 31, true), PK::Cos(11, 62, true), PK::Sin(11, 62, true)], [PK::Cos(4, 31, false), PK::Sin(4, 31, true), PK::Cos(13, 62, true), PK::Sin(13, 62, true)], [PK::Cos(7, 31, false), PK::Sin(7, 31, true), PK::Cos(15, 62, true), PK::Sin(15, 62, true)], [PK::Cos(3, 31, false), PK::Sin(3, 31, true), PK::Cos(1, 31, false), PK::Sin(1, 31, false)], [PK::Cos(6, 31, false), PK::Sin(6, 31, true), PK::Cos(2, 31, false), PK::Sin(2, 31, false)], [PK::Cos(13, 62, true), PK::Sin(13, 62, true), PK::Cos(3, 31, false), PK::Sin(3, 31, false)], [PK::Cos(7, 62, true), PK::Sin(7, 62, true), PK::Cos(4, 31, false), PK::Sin(4, 31, false)], [PK::Cos(1, 62, true), PK::Sin(1, 62, true), PK::Cos(5, 31, false), PK::Sin(5, 31, false)], [PK::Cos(5, 62, true), PK::Sin(5, 62, false), PK::Cos(6, 31, false), PK::Sin(6, 31, false)], [PK::Cos(11, 62, true), PK::Sin(11, 62, false), PK::Cos(7, 31, false), PK::Sin(7, 31, false)]];
const OCT31: &[[PK; 8]] = &[[PK::Cos(1, 31, false), PK::Sin(1, 31, false), PK::Cos(3, 31, false), PK::Sin(3, 31, false), PK::Cos(5, 31, false), PK::Sin(5, 31, false), PK::Cos(7, 31, false), PK::Sin(7, 31, false)], [PK::Cos(3, 31, false), PK::Sin(3, 31, false), PK::Cos(13, 62, true), PK::Sin(13, 62, false), PK::Cos(1, 62, true), PK::Sin(1, 62, false), PK::Cos(11, 62, true), PK::Sin(11, 62, true)], [PK::Cos(5, 31, false), PK::Sin(5, 31, false), PK::Cos(1, 62, true), PK::Sin(1, 62, false), PK::Cos(6, 31, false), PK::Sin(6, 31, true), PK::Cos(4, 31, false), PK::Sin(4, 31, false)], [PK::Cos(7, 31, false), PK::Sin(7, 31, false), PK::Cos(11, 62, true), PK::Sin(11, 62, true), PK::Cos(4, 31, false), PK::Sin(4, 31, false), PK::Cos(5, 62, true), PK::Sin(5, 62, true)], [PK::Cos(13, 62, true), PK::Sin(13, 62, false), PK::Cos(4, 31, false), PK::Sin(4, 31, true), PK::Cos(3, 62, true), PK::Sin(3, 62, false), PK::Cos(1, 31, false), PK::Sin(1, 31, false)], [PK::Cos(9, 62, true), PK::Sin(9, 62, false), PK::Cos(2, 31, false), PK::Sin(2, 31, false), PK::Cos(7, 31, false), PK::Sin(7, 31, true), PK::Cos(1, 62, true), PK::Sin(1, 62, false)], [PK::Cos(5, 62, true), PK::Sin(5, 62, false), PK::Cos(15, 62, true), PK::Sin(15, 62, false), PK::Cos(3, 31, false), PK::Sin(3, 31, false), PK::Cos(2, 31, false), PK::Sin(2, 31, true)], [PK::Cos(1, 62, true), PK::Sin(1, 62, false), PK::Cos(3, 62, true), PK::Sin(3, 62, false), PK::Cos(5, 62, true), PK::Sin(5, 62, false), PK::Cos(7, 62, true), PK::Sin(7, 62, false)], [PK::Cos(2, 31, false), PK::Sin(2, 31, false), PK::Cos(6, 31, false), PK::Sin(6, 31, false), PK::Cos(11, 62, true), PK::Sin(11, 62, false), PK::Cos(3, 62, true), PK::Sin(3, 62, false)], [PK::Cos(4, 31, false), PK::Sin(4, 31, false), PK::Cos(7, 62, true), PK::Sin(7, 62, false), PK::Cos(9, 62, true), PK::Sin(9, 62, true), PK::Cos(3, 31, false), PK::Sin(3, 31, true)], [PK::Cos(6, 31, false), PK::Sin(6, 31, false), PK::Cos(5, 62, true), PK::Sin(5, 62, true), PK::Cos(1, 31, false), PK::Sin(1, 31, true), PK::Cos(9, 62, true), PK::Sin(9, 62, false)], [PK::Cos(15, 62, true), PK::Sin(15, 62, false), PK::Cos(7, 31, false), PK::Sin(7, 31, true), PK::Cos(13, 62, true), PK::Sin(13, 62, false), PK::Cos(6, 31, false), PK::Sin(6, 31, true)], [PK::Cos(11, 62, true), PK::Sin(11, 62, false), PK::Cos(1, 31, false), PK::Sin(1, 31, true), PK::Cos(7, 62, true), PK::Sin(7, 62, true), PK::Cos(15, 62, true), PK::Sin(15, 62, false)], [PK::Cos(7, 62, true), PK::Sin(7, 62, false), PK::Cos(5, 31, false), PK::Sin(5, 31, false), PK::Cos(2, 31, false), PK::Sin(2, 31, true), PK::Cos(13, 62, true), PK::Sin(13, 62, true)], [PK::Cos(3, 62, true), PK::Sin(3, 62, false), PK::Cos(9, 62, true), PK::Sin(9, 62, false), PK::Cos(15, 62, true), PK::Sin(15, 62, false), PK::Cos(5, 31, false), PK::Sin(5, 31, false)], [PK::Cos(2, 31, false), PK::Sin(2, 31, false), PK::Cos(4, 31, false), PK::Sin(4, 31, false), PK::Cos(6, 31, false), PK::Sin(6, 31, false), PK::Cos(15, 62, true), PK::Sin(15, 62, false)], [PK::Cos(6, 31, false), PK::Sin(6, 31, false), PK::Cos(7, 62, true), PK::Sin(7, 62, false), PK::Cos(5, 62, true), PK::Sin(5, 62, true), PK::Cos(7, 31, false), PK::Sin(7, 31, true)], [PK::Cos(11, 62, true), PK::Sin(11, 62, false), PK::Cos(9, 62, true), PK::Sin(9, 62, true), PK::Cos(1, 31, false), PK::Sin(1, 31, true), PK::Cos(13, 62, true), PK::Sin(13, 62, false)], [PK::Cos(3, 62, true), PK::Sin(3, 62, false), PK::Cos(3, 31, false), PK::Sin(3, 31, true), PK::Cos(9, 62, true), PK::Sin(9, 62, false), PK::Cos(6, 31, false), PK::Sin(6, 31, true)], [PK::Cos(5, 62, true), PK::Sin(5, 62, true), PK::Cos(5, 31, false), PK::Sin(5, 31, false), PK::Cos(15, 62, true), PK::Sin(15, 62, true), PK::Cos(11, 62, true), PK::Sin(11, 62, false)], [PK::Cos(13, 62, true), PK::Sin(13, 62, true), PK::Cos(5, 62, true), PK::Sin(5, 62, false), PK::Cos(4, 31, false), PK::Sin(4, 31, false), PK::Cos(5, 31, false), PK::Sin(5, 31, true)], [PK::Cos(5, 31, false), PK::Sin(5, 31, true), PK::Cos(11, 62, true), PK::Sin(11, 62, true), PK::Cos(1, 62, true), PK::Sin(1, 62, true), PK::Cos(9, 62, true), PK::Sin(9, 62, false)], [PK::Cos(1, 31, false), PK::Sin(1, 31, true), PK::Cos(2, 31, false), PK::Sin(2, 31, true), PK::Cos(3, 31, false), PK::Sin(3, 31, true), PK::Cos(4, 31, false), PK::Sin(4, 31, true)], [PK::Cos(4, 31, false), PK::Sin(4, 31, false), PK::Cos(15, 62, true), PK::Sin(15, 62, false), PK::Cos(7, 62, true), PK::Sin(7, 62, false), PK::Cos(1, 62, true), PK::Sin(1, 62, true)], [PK::Cos(15, 62, true), PK::Sin(15, 62, false), PK::Cos(1, 62, true), PK::Sin(1, 62, true), PK::Cos(7, 31, false), PK::Sin(7, 31, true), PK::Cos(1, 31, false), PK::Sin(1, 31, false)], [PK::Cos(7, 62, true), PK::Sin(7, 62, false), PK::Cos(7, 31, false), PK::Sin(7, 31, true), PK::Cos(5, 31, false), PK::Sin(5, 31, false), PK::Cos(3, 62, true), PK::Sin(3, 62, true)], [PK::Cos(1, 62, true), PK::Sin(1, 62, true), PK::Cos(1, 31, false), PK::Sin(1, 31, false), PK::Cos(3, 62, true), PK::Sin(3, 62, true), PK::Cos(2, 31, false), PK::Sin(2, 31, false)], [PK::Cos(9, 62, true), PK::Sin(9, 62, true), PK::Cos(13, 62, true), PK::Sin(13, 62, false), PK::Cos(2, 31, false), PK::Sin(2, 31, true), PK::Cos(5, 62, true), PK::Sin(5, 62, true)], [PK::Cos(7, 31, false), PK::Sin(7, 31, true), PK::Cos(3, 62, true), PK::Sin(3, 62, true), PK::Cos(11, 62, true), PK::Sin(11, 62, false), PK::Cos(3, 31, false), PK::Sin(3, 31, false)], [PK::Cos(3, 31, false), PK::Sin(3, 31, true), PK::Cos(6, 31, false), PK::Sin(6, 31, true), PK::Cos(13, 62, true), PK::Sin(13, 62, true), PK::Cos(7, 62, true), PK::Sin(7, 62, true)], [PK::Cos(13, 62, true), PK::Sin(13, 62, false), PK::Cos(9, 62, true), PK::Sin(9, 62, false), PK::Cos(5, 62, true), PK::Sin(5, 62, false), PK::Cos(1, 62, true), PK::Sin(1, 62, false)], [PK::Cos(4, 31, false), PK::Sin(4, 31, true), PK::Cos(2, 31, false), PK::Sin(2, 31, false), PK::Cos(15, 62, true), PK::Sin(15, 62, false), PK::Cos(3, 62, true), PK::Sin(3, 62, false)], [PK::Cos(3, 62, true), PK::Sin(3, 62, false), PK::Cos(7, 31, false), PK::Sin(7, 31, true), PK::Cos(3, 31, false), PK::Sin(3, 31, false), PK::Cos(5, 62, true), PK::Sin(5, 62, false)], [PK::Cos(1, 31, false), PK::Sin(1, 31, false), PK::Cos(1, 62, true), PK::Sin(1, 62, false), PK::Cos(2, 31, false), PK::Sin(2, 31, true), PK::Cos(7, 62, true), PK::Sin(7, 62, false)], [PK::Cos(7, 62, true), PK::Sin(7, 62, true), PK::Cos(6, 31, false), PK::Sin(6, 31, false), PK::Cos(7, 31, false), PK::Sin(7, 31, true), PK::Cos(9, 62, true), PK::Sin(9, 62, false)], [PK::Cos(6, 31, false), PK::Sin(6, 31, false), PK::Cos(3, 31, false), PK::Sin(3, 31, true), PK::Cos(7, 62, true), PK::Sin(7, 62, true), PK::Cos(11, 62, true), PK::Sin(11, 62, false)], [PK::Cos(7, 31, false), PK::Sin(7, 31, true), PK::Cos(7, 62, true), PK::Sin(7, 62, true), PK::Cos(3, 62, true), PK::Sin(3, 62, false), PK::Cos(13, 62, true), PK::Sin(13, 62, false)], [PK::Cos(9, 62, true), PK::Sin(9, 62, false), PK::Cos(11, 62, true), PK::Sin(11, 62, false), PK::Cos(13, 62, true), PK::Sin(13, 62, false), PK::Cos(15, 62, true), PK::Sin(15, 62, false)], [PK::Cos(5, 62, true), PK::Sin(5, 62, true), PK::Cos(13, 62, true), PK::Sin(13, 62, true), PK::Cos(5, 31, false), PK::Sin(5, 31, true), PK::Cos(1, 31, false), PK::Sin(1, 31, true)], [PK::Cos(5, 31, false), PK::Sin(5, 31, false), PK::Cos(5, 62, true), PK::Sin(5, 62, false), PK::Cos(11, 62, true), PK::Sin(11, 62, true), PK::Cos(2, 31, false), PK::Sin(2, 31, true)], [PK::Cos(15, 62, true), PK::Sin(15, 62, true), PK::Cos(4, 31, false), PK::Sin(4, 31, false), PK::Cos(1, 62, true), PK::Sin(1, 62, true), PK::Cos(3, 31, false), PK::Sin(3, 31, true)], [PK::Cos(11, 62, true), PK::Sin(11, 62, false), PK::Cos(5, 31, false), PK::Sin(5, 31, true), PK::Cos(9, 62, true), PK::Sin(9, 62, false), PK::Cos(4, 31, false), PK::Sin(4, 31, true)], [PK::Cos(3, 31, false), PK::Sin(3, 31, true), PK::Cos(3, 62, true), PK::Sin(3, 62, true), PK::Cos(6, 31, false), PK::Sin(6, 31, false), PK::Cos(5, 31, false), PK::Sin(5, 31, true)], [PK::Cos(1, 62, true), PK::Sin(1, 62, false), PK::Cos(15, 62, true), PK::Sin(15, 62, false), PK::Cos(1, 31, false), PK::Sin(1, 31, false), PK::Cos(6, 31, false), PK::Sin(6, 31, true)], [PK::Cos(2, 31, false), PK::Sin(2, 31, false), PK::Cos(1, 31, false), PK::Sin(1, 31, true), PK::Cos(4, 31, false), PK::Sin(4, 31, true), PK::Cos(7, 31, false), PK::Sin(7, 31, true)], [PK::Cos(11, 62, true), PK::Sin(11, 62, false), PK::Cos(7, 62, true), PK::Sin(7, 62, false), PK::Cos(3, 62, true), PK::Sin(3, 62, false), PK::Cos(1, 62, true), PK::Sin(1, 62, true)], [PK::Cos(1, 31, false), PK::Sin(1, 31, true), PK::Cos(5, 31, false), PK::Sin(5, 31, false), PK::Cos(9, 62, true), PK::Sin(9, 62, false), PK::Cos(3, 62, true), PK::Sin(3, 62, true)], [PK::Cos(7, 62, true), PK::Sin(7, 62, true), PK::Cos(2, 31, false), PK::Sin(2, 31, true), PK::Cos(15, 62, true), PK::Sin(15, 62, false), PK::Cos(5, 62, true), PK::Sin(5, 62, true)], [PK::Cos(15, 62, true), PK::Sin(15, 62, false), PK::Cos(13, 62, true), PK::Sin(13, 62, true), PK::Cos(5, 31, false), PK::Sin(5, 31, false), PK::Cos(7, 62, true), PK::Sin(7, 62, true)], [PK::Cos(3, 31, false), PK::Sin(3, 31, true), PK::Cos(1, 62, true), PK::Sin(1, 62, false), PK::Cos(2, 31, false), PK::Sin(2, 31, false), PK::Cos(9, 62, true), PK::Sin(9, 62, true)], [PK::Cos(3, 62, true), PK::Sin(3, 62, true), PK::Cos(15, 62, true), PK::Sin(15, 62, false), PK::Cos(1, 31, false), PK::Sin(1, 31, true), PK::Cos(11, 62, true), PK::Sin(11, 62, true)], [PK::Cos(6, 31, false), PK::Sin(6, 31, false), PK::Cos(1, 31, false), PK::Sin(1, 31, false), PK::Cos(4, 31, false), PK::Sin(4, 31, true), PK::Cos(13, 62, true), PK::Sin(13, 62, true)], [PK::Cos(5, 31, false), PK::Sin(5, 31, true), PK::Cos(6, 31, false), PK::Sin(6, 31, true), PK::Cos(7, 31, false), PK::Sin(7, 31, true), PK::Cos(15, 62, true), PK::Sin(15, 62, true)], [PK::Cos(9, 62, true), PK::Sin(9, 62, true), PK::Cos(7, 31, false), PK::Sin(7, 31, true), PK::Cos(3, 31, false), PK::Sin(3, 31, true), PK::Cos(1, 31, false), PK::Sin(1, 31, false)], [PK::Cos(13, 62, true), PK::Sin(13, 62, false), PK::Cos(3, 62, true), PK::Sin(3, 62, true), PK::Cos(6, 31, false), PK::Sin(6, 31, true), PK::Cos(2, 31, false), PK::Sin(2, 31, false)], [PK::Cos(2, 31, false), PK::Sin(2, 31, true), PK::Cos(11, 62, true), PK::Sin(11, 62, false), PK::Cos(13, 62, true), PK::Sin(13, 62, true), PK::Cos(3, 31, false), PK::Sin(3, 31, false)], [PK::Cos(5, 62, true), PK::Sin(5, 62, true), PK::Cos(3, 31, false), PK::Sin(3, 31, false), PK::Cos(7, 62, true), PK::Sin(7, 62, true), PK::Cos(4, 31, false), PK::Sin(4, 31, false)], [PK::Cos(7, 31, false), PK::Sin(7, 31, false), PK::Cos(4, 31, false), PK::Sin(4, 31, true), PK::Cos(1, 62, true), PK::Sin(1, 62, true), PK::Cos(5, 31, false), PK::Sin(5, 31, false)], [PK::Cos(4, 31, false), PK::Sin(4, 31, true), PK::Cos(9, 62, true), PK::Sin(9, 62, true), PK::Cos(5, 62, true), PK::Sin(5, 62, false), PK::Cos(6, 31, false), PK::Sin(6, 31, false)], [PK::Cos(1, 62, true), PK::Sin(1, 62, true), PK::Cos(5, 62, true), PK::Sin(5, 62, false), PK::Cos(11, 62, true), PK::Sin(11, 62, false), PK::Cos(7, 31, false), PK::Sin(7, 31, false)]];

/// `N = 11`, 2 complexes per register: 67 ops, 10 constants.
///
/// # Safety
///
/// `x` and `y` each hold `2 * 11` scalars and are equal or disjoint, and `k` holds
/// [`pair_table`]`(11, 2)` (see [`build_pair_table`]).
#[inline(always)]
unsafe fn pair11<V: Packed>(x: *const V::Element, y: *mut V::Element, k: *const V::Element) {
    unsafe {
        let v0 = V::load_unaligned(x.add(2));
        let v1 = V::load_unaligned(x.add(18));
        let v2 = rev2(v1);
        let v3 = v0 + v2;
        let v4 = v0 - v2;
        let v5 = swap_re_im(v4);
        let v6 = lo2(v3, v5);
        let v7 = hi2(v3, v5);
        let v8 = V::load_unaligned(x.add(6));
        let v9 = V::load_unaligned(x.add(14));
        let v10 = rev2(v9);
        let v11 = v8 + v10;
        let v12 = v8 - v10;
        let v13 = swap_re_im(v12);
        let v14 = lo2(v11, v13);
        let v15 = hi2(v11, v13);
        let v16 = V::load_unaligned(x.add(10));
        let v17 = rev2(v16);
        let v18 = v16 + v17;
        let v19 = v16 - v17;
        let v20 = swap_re_im(v19);
        let v21 = blend2(v18, v20);
        let v22 = V::load_unaligned(x.add(0));
        let v23 = blend2(v22, V::ZERO);
        let v24 = v3 + v11;
        let v25 = rev2(v24);
        let v26 = v24 + v25;
        let v27 = v26 + v18;
        let v28 = v22 + v27;
        store1(v28, y.add(0));
        let v30 = v6.mul_adde(kc::<V, false>(k, 0), v23);
        let v31 = v14.mul_adde(kc::<V, false>(k, 1), v30);
        let v32 = v21.mul_adde(kc::<V, false>(k, 2), v31);
        let v33 = v7 * kc::<V, false>(k, 3);
        let v34 = v15.mul_adde(kc::<V, false>(k, 4), v33);
        let v35 = v32 + v34;
        let v36 = v6.mul_adde(kc::<V, false>(k, 3), v23);
        let v37 = v14.mul_adde(kc::<V, false>(k, 2), v36);
        let v38 = v21.mul_adde(kc::<V, false>(k, 0), v37);
        let v39 = v7 * kc::<V, false>(k, 4);
        let v40 = v15.mul_adde(kc::<V, false>(k, 5), v39);
        let v41 = v38 + v40;
        let v42 = v6.mul_adde(kc::<V, false>(k, 1), v23);
        let v43 = v14.mul_adde(kc::<V, false>(k, 6), v42);
        let v44 = v21.mul_adde(kc::<V, false>(k, 7), v43);
        let v45 = v7 * kc::<V, false>(k, 2);
        let v46 = v15.mul_adde(kc::<V, false>(k, 0), v45);
        let v47 = v44 + v46;
        let v48 = v6.mul_adde(kc::<V, false>(k, 4), v23);
        let v49 = v14.mul_adde(kc::<V, false>(k, 0), v48);
        let v50 = v21.mul_adde(kc::<V, false>(k, 3), v49);
        let v51 = v7 * kc::<V, false>(k, 5);
        let v52 = v15.mul_adde(kc::<V, false>(k, 8), v51);
        let v53 = v50 + v52;
        let v54 = v6.mul_adde(kc::<V, false>(k, 8), v23);
        let v55 = v14.mul_adde(kc::<V, false>(k, 4), v54);
        let v56 = v21.mul_adde(kc::<V, false>(k, 5), v55);
        let v57 = v7 * kc::<V, false>(k, 9);
        let v58 = v15.mul_adde(kc::<V, false>(k, 6), v57);
        let v59 = v56 + v58;
        let v60 = lo2(v35, v41);
        let v61 = hi2(v35, v41);
        let v62 = v60 + v61;
        v62.store_unaligned(y.add(2));
        let v64 = v60 - v61;
        let v65 = rev2(v64);
        v65.store_unaligned(y.add(18));
        let v67 = lo2(v47, v53);
        let v68 = hi2(v47, v53);
        let v69 = v67 + v68;
        v69.store_unaligned(y.add(6));
        let v71 = v67 - v68;
        let v72 = rev2(v71);
        v72.store_unaligned(y.add(14));
        let v74 = rev2(v59);
        let v75 = v59 + v74;
        let v76 = v74 - v59;
        let v77 = blend2(v75, v76);
        v77.store_unaligned(y.add(10));
    }
}

/// `N = 11`, 4 complexes per register: 50 ops, 15 constants.
///
/// # Safety
///
/// `x` and `y` each hold `2 * 11` scalars and are equal or disjoint, and `k` holds
/// [`pair_table`]`(11, 4)` (see [`build_pair_table`]).
#[inline(always)]
unsafe fn quad11<V: Packed + BlockVector>(x: *const V::Element, y: *mut V::Element, k: *const V::Element) {
    unsafe {
        let v0 = bc2::<V>(x.add(2));
        let v1 = bc2::<V>(x.add(18));
        let v2 = swp(v1);
        let v3 = v0 + v2;
        let v4 = v0 - v2;
        let v5 = swap_re_im(v4);
        let v6 = unlo(v3, v5);
        let v7 = unhi(v3, v5);
        let v8 = bc2::<V>(x.add(6));
        let v9 = bc2::<V>(x.add(14));
        let v10 = swp(v9);
        let v11 = v8 + v10;
        let v12 = v8 - v10;
        let v13 = swap_re_im(v12);
        let v14 = unlo(v11, v13);
        let v15 = unhi(v11, v13);
        let v16 = bc2::<V>(x.add(10));
        let v17 = swp(v16);
        let v18 = v16 + v17;
        let v19 = v16 - v17;
        let v20 = swap_re_im(v19);
        let v21 = unlo(v18, v20);
        let v22 = bc2::<V>(x.add(0));
        let v23 = bodd(v22, V::ZERO);
        let v24 = v3 + v11;
        let v25 = swp(v24);
        let v26 = v24 + v25;
        let v27 = v26 + v18;
        let v28 = v23 + v27;
        store1(v28, y.add(0));
        let v30 = v6.mul_adde(kc::<V, false>(k, 0), v23);
        let v31 = v14.mul_adde(kc::<V, false>(k, 1), v30);
        let v32 = v21.mul_adde(kc::<V, false>(k, 2), v31);
        let v33 = v7 * kc::<V, false>(k, 3);
        let v34 = v15.mul_adde(kc::<V, false>(k, 4), v33);
        let v35 = v32 + v34;
        let v36 = v6.mul_adde(kc::<V, false>(k, 5), v23);
        let v37 = v14.mul_adde(kc::<V, false>(k, 6), v36);
        let v38 = v21.mul_adde(kc::<V, false>(k, 7), v37);
        let v39 = v7 * kc::<V, false>(k, 8);
        let v40 = v15.mul_adde(kc::<V, false>(k, 9), v39);
        let v41 = v38 + v40;
        let v42 = unlo(v35, v41);
        let v43 = unhi(v35, v41);
        let v44 = v42 + v43;
        v44.store_unaligned(y.add(2));
        let v46 = v42 - v43;
        let v47 = rev4(v46);
        v47.store_unaligned(y.add(14));
        let v49 = v6.mul_adde(kc::<V, false>(k, 10), v23);
        let v50 = v14.mul_adde(kc::<V, false>(k, 11), v49);
        let v51 = v21.mul_adde(kc::<V, false>(k, 12), v50);
        let v52 = v7 * kc::<V, false>(k, 13);
        let v53 = v15.mul_adde(kc::<V, false>(k, 14), v52);
        let v54 = v51 + v53;
        let v55 = swp(v54);
        let v56 = v54 + v55;
        let v57 = v55 - v54;
        let v58 = bodd(v56, v57);
        store_half::<V, false>(v58, y.add(10));
    }
}

/// `N = 11`, 8 complexes per register: 40 ops, 10 constants.
///
/// # Safety
///
/// `x` and `y` each hold `2 * 11` scalars and are equal or disjoint, and `k` holds
/// [`pair_table`]`(11, 8)` (see [`build_pair_table`]).
#[inline(always)]
unsafe fn oct11<V: Packed + BlockVector>(x: *const V::Element, y: *mut V::Element, k: *const V::Element) {
    unsafe {
        let v0 = bc2::<V>(x.add(2));
        let v1 = bc2::<V>(x.add(18));
        let v2 = swp(v1);
        let v3 = v0 + v2;
        let v4 = v0 - v2;
        let v5 = swap_re_im(v4);
        let v6 = unlo(v3, v5);
        let v7 = unhi(v3, v5);
        let v8 = bc2::<V>(x.add(6));
        let v9 = bc2::<V>(x.add(14));
        let v10 = swp(v9);
        let v11 = v8 + v10;
        let v12 = v8 - v10;
        let v13 = swap_re_im(v12);
        let v14 = unlo(v11, v13);
        let v15 = unhi(v11, v13);
        let v16 = bc2::<V>(x.add(10));
        let v17 = swp(v16);
        let v18 = v16 + v17;
        let v19 = v16 - v17;
        let v20 = swap_re_im(v19);
        let v21 = unlo(v18, v20);
        let v22 = bc2::<V>(x.add(0));
        let v23 = bodd(v22, V::ZERO);
        let v24 = v3 + v11;
        let v25 = swp(v24);
        let v26 = v24 + v25;
        let v27 = v26 + v18;
        let v28 = v23 + v27;
        store1(v28, y.add(0));
        let v30 = v6.mul_adde(kc::<V, false>(k, 0), v23);
        let v31 = v14.mul_adde(kc::<V, false>(k, 1), v30);
        let v32 = v21.mul_adde(kc::<V, false>(k, 2), v31);
        let v33 = v7 * kc::<V, false>(k, 3);
        let v34 = v15.mul_adde(kc::<V, false>(k, 4), v33);
        let v35 = v32 + v34;
        let v36 = v6.mul_adde(kc::<V, false>(k, 5), v23);
        let v37 = v14.mul_adde(kc::<V, false>(k, 6), v36);
        let v38 = v21.mul_adde(kc::<V, false>(k, 7), v37);
        let v39 = v7 * kc::<V, false>(k, 8);
        let v40 = v15.mul_adde(kc::<V, false>(k, 9), v39);
        let v41 = v38 + v40;
        let v42 = unlo(v35, v41);
        let v43 = unhi(v35, v41);
        let v44 = v42 + v43;
        v44.store_unaligned(y.add(2));
        let v46 = v42 - v43;
        let v47 = rev8(v46);
        v47.store_unaligned(y.add(6));
    }
}

/// `N = 13`, 2 complexes per register: 81 ops, 12 constants.
///
/// # Safety
///
/// `x` and `y` each hold `2 * 13` scalars and are equal or disjoint, and `k` holds
/// [`pair_table`]`(13, 2)` (see [`build_pair_table`]).
#[inline(always)]
unsafe fn pair13<V: Packed>(x: *const V::Element, y: *mut V::Element, k: *const V::Element) {
    unsafe {
        let v0 = V::load_unaligned(x.add(2));
        let v1 = V::load_unaligned(x.add(22));
        let v2 = rev2(v1);
        let v3 = v0 + v2;
        let v4 = v0 - v2;
        let v5 = swap_re_im(v4);
        let v6 = lo2(v3, v5);
        let v7 = hi2(v3, v5);
        let v8 = V::load_unaligned(x.add(6));
        let v9 = V::load_unaligned(x.add(18));
        let v10 = rev2(v9);
        let v11 = v8 + v10;
        let v12 = v8 - v10;
        let v13 = swap_re_im(v12);
        let v14 = lo2(v11, v13);
        let v15 = hi2(v11, v13);
        let v16 = V::load_unaligned(x.add(10));
        let v17 = V::load_unaligned(x.add(14));
        let v18 = rev2(v17);
        let v19 = v16 + v18;
        let v20 = v16 - v18;
        let v21 = swap_re_im(v20);
        let v22 = lo2(v19, v21);
        let v23 = hi2(v19, v21);
        let v24 = V::load_unaligned(x.add(0));
        let v25 = blend2(v24, V::ZERO);
        let v26 = v3 + v11;
        let v27 = v26 + v19;
        let v28 = rev2(v27);
        let v29 = v27 + v28;
        let v30 = v24 + v29;
        store1(v30, y.add(0));
        let v32 = v6.mul_adde(kc::<V, false>(k, 0), v25);
        let v33 = v14.mul_adde(kc::<V, false>(k, 1), v32);
        let v34 = v22.mul_adde(kc::<V, false>(k, 2), v33);
        let v35 = v7 * kc::<V, false>(k, 3);
        let v36 = v15.mul_adde(kc::<V, false>(k, 4), v35);
        let v37 = v23.mul_adde(kc::<V, false>(k, 5), v36);
        let v38 = v34 + v37;
        let v39 = v6.mul_adde(kc::<V, false>(k, 3), v25);
        let v40 = v14.mul_adde(kc::<V, false>(k, 5), v39);
        let v41 = v22.mul_adde(kc::<V, false>(k, 6), v40);
        let v42 = v7 * kc::<V, false>(k, 4);
        let v43 = v15.mul_adde(kc::<V, false>(k, 7), v42);
        let v44 = v23.mul_adde(kc::<V, false>(k, 8), v43);
        let v45 = v41 + v44;
        let v46 = v6.mul_adde(kc::<V, false>(k, 1), v25);
        let v47 = v14.mul_adde(kc::<V, false>(k, 9), v46);
        let v48 = v22.mul_adde(kc::<V, false>(k, 3), v47);
        let v49 = v7 * kc::<V, false>(k, 5);
        let v50 = v15.mul_adde(kc::<V, false>(k, 8), v49);
        let v51 = v23.mul_adde(kc::<V, false>(k, 2), v50);
        let v52 = v48 + v51;
        let v53 = v6.mul_adde(kc::<V, false>(k, 4), v25);
        let v54 = v14.mul_adde(kc::<V, false>(k, 8), v53);
        let v55 = v22.mul_adde(kc::<V, false>(k, 10), v54);
        let v56 = v7 * kc::<V, false>(k, 7);
        let v57 = v15.mul_adde(kc::<V, false>(k, 1), v56);
        let v58 = v23.mul_adde(kc::<V, false>(k, 11), v57);
        let v59 = v55 + v58;
        let v60 = v6.mul_adde(kc::<V, false>(k, 2), v25);
        let v61 = v14.mul_adde(kc::<V, false>(k, 3), v60);
        let v62 = v22.mul_adde(kc::<V, false>(k, 8), v61);
        let v63 = v7 * kc::<V, false>(k, 6);
        let v64 = v15.mul_adde(kc::<V, false>(k, 10), v63);
        let v65 = v23.mul_adde(kc::<V, false>(k, 4), v64);
        let v66 = v62 + v65;
        let v67 = v6.mul_adde(kc::<V, false>(k, 5), v25);
        let v68 = v14.mul_adde(kc::<V, false>(k, 2), v67);
        let v69 = v22.mul_adde(kc::<V, false>(k, 4), v68);
        let v70 = v7 * kc::<V, false>(k, 8);
        let v71 = v15.mul_adde(kc::<V, false>(k, 11), v70);
        let v72 = v23.mul_adde(kc::<V, false>(k, 6), v71);
        let v73 = v69 + v72;
        let v74 = lo2(v38, v45);
        let v75 = hi2(v38, v45);
        let v76 = v74 + v75;
        v76.store_unaligned(y.add(2));
        let v78 = v74 - v75;
        let v79 = rev2(v78);
        v79.store_unaligned(y.add(22));
        let v81 = lo2(v52, v59);
        let v82 = hi2(v52, v59);
        let v83 = v81 + v82;
        v83.store_unaligned(y.add(6));
        let v85 = v81 - v82;
        let v86 = rev2(v85);
        v86.store_unaligned(y.add(18));
        let v88 = lo2(v66, v73);
        let v89 = hi2(v66, v73);
        let v90 = v88 + v89;
        v90.store_unaligned(y.add(10));
        let v92 = v88 - v89;
        let v93 = rev2(v92);
        v93.store_unaligned(y.add(14));
    }
}

/// `N = 13`, 4 complexes per register: 52 ops, 18 constants.
///
/// # Safety
///
/// `x` and `y` each hold `2 * 13` scalars and are equal or disjoint, and `k` holds
/// [`pair_table`]`(13, 4)` (see [`build_pair_table`]).
#[inline(always)]
unsafe fn quad13<V: Packed + BlockVector>(x: *const V::Element, y: *mut V::Element, k: *const V::Element) {
    unsafe {
        let v0 = bc2::<V>(x.add(2));
        let v1 = bc2::<V>(x.add(22));
        let v2 = swp(v1);
        let v3 = v0 + v2;
        let v4 = v0 - v2;
        let v5 = swap_re_im(v4);
        let v6 = unlo(v3, v5);
        let v7 = unhi(v3, v5);
        let v8 = bc2::<V>(x.add(6));
        let v9 = bc2::<V>(x.add(18));
        let v10 = swp(v9);
        let v11 = v8 + v10;
        let v12 = v8 - v10;
        let v13 = swap_re_im(v12);
        let v14 = unlo(v11, v13);
        let v15 = unhi(v11, v13);
        let v16 = bc2::<V>(x.add(10));
        let v17 = bc2::<V>(x.add(14));
        let v18 = swp(v17);
        let v19 = v16 + v18;
        let v20 = v16 - v18;
        let v21 = swap_re_im(v20);
        let v22 = unlo(v19, v21);
        let v23 = unhi(v19, v21);
        let v24 = bc2::<V>(x.add(0));
        let v25 = bodd(v24, V::ZERO);
        let v26 = v3 + v11;
        let v27 = v26 + v19;
        let v28 = swp(v27);
        let v29 = v27 + v28;
        let v30 = v25 + v29;
        store1(v30, y.add(0));
        let v32 = v6.mul_adde(kc::<V, false>(k, 0), v25);
        let v33 = v7.mul_adde(kc::<V, false>(k, 1), v32);
        let v34 = v14.mul_adde(kc::<V, false>(k, 2), v33);
        let v35 = v15.mul_adde(kc::<V, false>(k, 3), v34);
        let v36 = v22.mul_adde(kc::<V, false>(k, 4), v35);
        let v37 = v23.mul_adde(kc::<V, false>(k, 5), v36);
        let v38 = v6.mul_adde(kc::<V, false>(k, 6), v25);
        let v39 = v7.mul_adde(kc::<V, false>(k, 7), v38);
        let v40 = v14.mul_adde(kc::<V, false>(k, 8), v39);
        let v41 = v15.mul_adde(kc::<V, false>(k, 9), v40);
        let v42 = v22.mul_adde(kc::<V, false>(k, 10), v41);
        let v43 = v23.mul_adde(kc::<V, false>(k, 11), v42);
        let v44 = unlo(v37, v43);
        let v45 = unhi(v37, v43);
        let v46 = v44 + v45;
        v46.store_unaligned(y.add(2));
        let v48 = v44 - v45;
        let v49 = rev4(v48);
        v49.store_unaligned(y.add(18));
        let v51 = v6.mul_adde(kc::<V, false>(k, 12), v25);
        let v52 = v7.mul_adde(kc::<V, false>(k, 13), v51);
        let v53 = v14.mul_adde(kc::<V, false>(k, 14), v52);
        let v54 = v15.mul_adde(kc::<V, false>(k, 15), v53);
        let v55 = v22.mul_adde(kc::<V, false>(k, 16), v54);
        let v56 = v23.mul_adde(kc::<V, false>(k, 17), v55);
        let v57 = swp(v56);
        let v58 = v56 + v57;
        let v59 = v57 - v56;
        let v60 = bodd(v58, v59);
        let v61 = p0231(v60);
        store_half::<V, false>(v61, y.add(10));
        store_half::<V, true>(v61, y.add(14));
    }
}

/// `N = 13`, 8 complexes per register: 43 ops, 12 constants.
///
/// # Safety
///
/// `x` and `y` each hold `2 * 13` scalars and are equal or disjoint, and `k` holds
/// [`pair_table`]`(13, 8)` (see [`build_pair_table`]).
#[inline(always)]
unsafe fn oct13<V: Packed + BlockVector>(x: *const V::Element, y: *mut V::Element, k: *const V::Element) {
    unsafe {
        let v0 = bc2::<V>(x.add(2));
        let v1 = bc2::<V>(x.add(22));
        let v2 = swp(v1);
        let v3 = v0 + v2;
        let v4 = v0 - v2;
        let v5 = swap_re_im(v4);
        let v6 = unlo(v3, v5);
        let v7 = unhi(v3, v5);
        let v8 = bc2::<V>(x.add(6));
        let v9 = bc2::<V>(x.add(18));
        let v10 = swp(v9);
        let v11 = v8 + v10;
        let v12 = v8 - v10;
        let v13 = swap_re_im(v12);
        let v14 = unlo(v11, v13);
        let v15 = unhi(v11, v13);
        let v16 = bc2::<V>(x.add(10));
        let v17 = bc2::<V>(x.add(14));
        let v18 = swp(v17);
        let v19 = v16 + v18;
        let v20 = v16 - v18;
        let v21 = swap_re_im(v20);
        let v22 = unlo(v19, v21);
        let v23 = unhi(v19, v21);
        let v24 = bc2::<V>(x.add(0));
        let v25 = bodd(v24, V::ZERO);
        let v26 = v3 + v11;
        let v27 = v26 + v19;
        let v28 = swp(v27);
        let v29 = v27 + v28;
        let v30 = v25 + v29;
        store1(v30, y.add(0));
        let v32 = v6.mul_adde(kc::<V, false>(k, 0), v25);
        let v33 = v14.mul_adde(kc::<V, false>(k, 1), v32);
        let v34 = v22.mul_adde(kc::<V, false>(k, 2), v33);
        let v35 = v7 * kc::<V, false>(k, 3);
        let v36 = v15.mul_adde(kc::<V, false>(k, 4), v35);
        let v37 = v23.mul_adde(kc::<V, false>(k, 5), v36);
        let v38 = v34 + v37;
        let v39 = v6.mul_adde(kc::<V, false>(k, 6), v25);
        let v40 = v14.mul_adde(kc::<V, false>(k, 7), v39);
        let v41 = v22.mul_adde(kc::<V, false>(k, 8), v40);
        let v42 = v7 * kc::<V, false>(k, 9);
        let v43 = v15.mul_adde(kc::<V, false>(k, 10), v42);
        let v44 = v23.mul_adde(kc::<V, false>(k, 11), v43);
        let v45 = v41 + v44;
        let v46 = unlo(v38, v45);
        let v47 = unhi(v38, v45);
        let v48 = v46 + v47;
        v48.store_unaligned(y.add(2));
        let v50 = v46 - v47;
        let v51 = rev8(v50);
        v51.store_unaligned(y.add(10));
    }
}

/// `N = 17`, 2 complexes per register: 123 ops, 16 constants.
///
/// # Safety
///
/// `x` and `y` each hold `2 * 17` scalars and are equal or disjoint, and `k` holds
/// [`pair_table`]`(17, 2)` (see [`build_pair_table`]).
#[inline(always)]
unsafe fn pair17<V: Packed>(x: *const V::Element, y: *mut V::Element, k: *const V::Element) {
    unsafe {
        let v0 = V::load_unaligned(x.add(2));
        let v1 = V::load_unaligned(x.add(30));
        let v2 = rev2(v1);
        let v3 = v0 + v2;
        let v4 = v0 - v2;
        let v5 = swap_re_im(v4);
        let v6 = lo2(v3, v5);
        let v7 = hi2(v3, v5);
        let v8 = V::load_unaligned(x.add(6));
        let v9 = V::load_unaligned(x.add(26));
        let v10 = rev2(v9);
        let v11 = v8 + v10;
        let v12 = v8 - v10;
        let v13 = swap_re_im(v12);
        let v14 = lo2(v11, v13);
        let v15 = hi2(v11, v13);
        let v16 = V::load_unaligned(x.add(10));
        let v17 = V::load_unaligned(x.add(22));
        let v18 = rev2(v17);
        let v19 = v16 + v18;
        let v20 = v16 - v18;
        let v21 = swap_re_im(v20);
        let v22 = lo2(v19, v21);
        let v23 = hi2(v19, v21);
        let v24 = V::load_unaligned(x.add(14));
        let v25 = V::load_unaligned(x.add(18));
        let v26 = rev2(v25);
        let v27 = v24 + v26;
        let v28 = v24 - v26;
        let v29 = swap_re_im(v28);
        let v30 = lo2(v27, v29);
        let v31 = hi2(v27, v29);
        let v32 = V::load_unaligned(x.add(0));
        let v33 = blend2(v32, V::ZERO);
        let v34 = v3 + v11;
        let v35 = v34 + v19;
        let v36 = v35 + v27;
        let v37 = rev2(v36);
        let v38 = v36 + v37;
        let v39 = v32 + v38;
        store1(v39, y.add(0));
        let v41 = v6.mul_adde(kc::<V, false>(k, 0), v33);
        let v42 = v14.mul_adde(kc::<V, false>(k, 1), v41);
        let v43 = v22.mul_adde(kc::<V, false>(k, 2), v42);
        let v44 = v30.mul_adde(kc::<V, false>(k, 3), v43);
        let v45 = v7 * kc::<V, false>(k, 4);
        let v46 = v15.mul_adde(kc::<V, false>(k, 5), v45);
        let v47 = v23.mul_adde(kc::<V, false>(k, 6), v46);
        let v48 = v31.mul_adde(kc::<V, false>(k, 7), v47);
        let v49 = v44 + v48;
        let v50 = v6.mul_adde(kc::<V, false>(k, 4), v33);
        let v51 = v14.mul_adde(kc::<V, false>(k, 6), v50);
        let v52 = v22.mul_adde(kc::<V, false>(k, 8), v51);
        let v53 = v30.mul_adde(kc::<V, false>(k, 9), v52);
        let v54 = v7 * kc::<V, false>(k, 5);
        let v55 = v15.mul_adde(kc::<V, false>(k, 7), v54);
        let v56 = v23.mul_adde(kc::<V, false>(k, 10), v55);
        let v57 = v31.mul_adde(kc::<V, false>(k, 11), v56);
        let v58 = v53 + v57;
        let v59 = v6.mul_adde(kc::<V, false>(k, 1), v33);
        let v60 = v14.mul_adde(kc::<V, false>(k, 12), v59);
        let v61 = v22.mul_adde(kc::<V, false>(k, 13), v60);
        let v62 = v30.mul_adde(kc::<V, false>(k, 5), v61);
        let v63 = v7 * kc::<V, false>(k, 6);
        let v64 = v15.mul_adde(kc::<V, false>(k, 10), v63);
        let v65 = v23.mul_adde(kc::<V, false>(k, 0), v64);
        let v66 = v31.mul_adde(kc::<V, false>(k, 3), v65);
        let v67 = v62 + v66;
        let v68 = v6.mul_adde(kc::<V, false>(k, 5), v33);
        let v69 = v14.mul_adde(kc::<V, false>(k, 10), v68);
        let v70 = v22.mul_adde(kc::<V, false>(k, 1), v69);
        let v71 = v30.mul_adde(kc::<V, false>(k, 14), v70);
        let v72 = v7 * kc::<V, false>(k, 7);
        let v73 = v15.mul_adde(kc::<V, false>(k, 11), v72);
        let v74 = v23.mul_adde(kc::<V, false>(k, 3), v73);
        let v75 = v31.mul_adde(kc::<V, false>(k, 13), v74);
        let v76 = v71 + v75;
        let v77 = v6.mul_adde(kc::<V, false>(k, 2), v33);
        let v78 = v14.mul_adde(kc::<V, false>(k, 13), v77);
        let v79 = v22.mul_adde(kc::<V, false>(k, 7), v78);
        let v80 = v30.mul_adde(kc::<V, false>(k, 0), v79);
        let v81 = v7 * kc::<V, false>(k, 8);
        let v82 = v15.mul_adde(kc::<V, false>(k, 1), v81);
        let v83 = v23.mul_adde(kc::<V, false>(k, 15), v82);
        let v84 = v31.mul_adde(kc::<V, false>(k, 6), v83);
        let v85 = v80 + v84;
        let v86 = v6.mul_adde(kc::<V, false>(k, 6), v33);
        let v87 = v14.mul_adde(kc::<V, false>(k, 0), v86);
        let v88 = v22.mul_adde(kc::<V, false>(k, 15), v87);
        let v89 = v30.mul_adde(kc::<V, false>(k, 7), v88);
        let v90 = v7 * kc::<V, false>(k, 10);
        let v91 = v15.mul_adde(kc::<V, false>(k, 3), v90);
        let v92 = v23.mul_adde(kc::<V, false>(k, 4), v91);
        let v93 = v31.mul_adde(kc::<V, false>(k, 9), v92);
        let v94 = v89 + v93;
        let v95 = v6.mul_adde(kc::<V, false>(k, 3), v33);
        let v96 = v14.mul_adde(kc::<V, false>(k, 5), v95);
        let v97 = v22.mul_adde(kc::<V, false>(k, 0), v96);
        let v98 = v30.mul_adde(kc::<V, false>(k, 13), v97);
        let v99 = v7 * kc::<V, false>(k, 9);
        let v100 = v15.mul_adde(kc::<V, false>(k, 14), v99);
        let v101 = v23.mul_adde(kc::<V, false>(k, 7), v100);
        let v102 = v31.mul_adde(kc::<V, false>(k, 2), v101);
        let v103 = v98 + v102;
        let v104 = v6.mul_adde(kc::<V, false>(k, 7), v33);
        let v105 = v14.mul_adde(kc::<V, false>(k, 3), v104);
        let v106 = v22.mul_adde(kc::<V, false>(k, 6), v105);
        let v107 = v30.mul_adde(kc::<V, false>(k, 2), v106);
        let v108 = v7 * kc::<V, false>(k, 11);
        let v109 = v15.mul_adde(kc::<V, false>(k, 13), v108);
        let v110 = v23.mul_adde(kc::<V, false>(k, 9), v109);
        let v111 = v31.mul_adde(kc::<V, false>(k, 15), v110);
        let v112 = v107 + v111;
        let v113 = lo2(v49, v58);
        let v114 = hi2(v49, v58);
        let v115 = v113 + v114;
        v115.store_unaligned(y.add(2));
        let v117 = v113 - v114;
        let v118 = rev2(v117);
        v118.store_unaligned(y.add(30));
        let v120 = lo2(v67, v76);
        let v121 = hi2(v67, v76);
        let v122 = v120 + v121;
        v122.store_unaligned(y.add(6));
        let v124 = v120 - v121;
        let v125 = rev2(v124);
        v125.store_unaligned(y.add(26));
        let v127 = lo2(v85, v94);
        let v128 = hi2(v85, v94);
        let v129 = v127 + v128;
        v129.store_unaligned(y.add(10));
        let v131 = v127 - v128;
        let v132 = rev2(v131);
        v132.store_unaligned(y.add(22));
        let v134 = lo2(v103, v112);
        let v135 = hi2(v103, v112);
        let v136 = v134 + v135;
        v136.store_unaligned(y.add(14));
        let v138 = v134 - v135;
        let v139 = rev2(v138);
        v139.store_unaligned(y.add(18));
    }
}

/// `N = 17`, 4 complexes per register: 77 ops, 32 constants.
///
/// # Safety
///
/// `x` and `y` each hold `2 * 17` scalars and are equal or disjoint, and `k` holds
/// [`pair_table`]`(17, 4)` (see [`build_pair_table`]).
#[inline(always)]
unsafe fn quad17<V: Packed + BlockVector>(x: *const V::Element, y: *mut V::Element, k: *const V::Element) {
    unsafe {
        let v0 = bc2::<V>(x.add(2));
        let v1 = bc2::<V>(x.add(30));
        let v2 = swp(v1);
        let v3 = v0 + v2;
        let v4 = v0 - v2;
        let v5 = swap_re_im(v4);
        let v6 = unlo(v3, v5);
        let v7 = unhi(v3, v5);
        let v8 = bc2::<V>(x.add(6));
        let v9 = bc2::<V>(x.add(26));
        let v10 = swp(v9);
        let v11 = v8 + v10;
        let v12 = v8 - v10;
        let v13 = swap_re_im(v12);
        let v14 = unlo(v11, v13);
        let v15 = unhi(v11, v13);
        let v16 = bc2::<V>(x.add(10));
        let v17 = bc2::<V>(x.add(22));
        let v18 = swp(v17);
        let v19 = v16 + v18;
        let v20 = v16 - v18;
        let v21 = swap_re_im(v20);
        let v22 = unlo(v19, v21);
        let v23 = unhi(v19, v21);
        let v24 = bc2::<V>(x.add(14));
        let v25 = bc2::<V>(x.add(18));
        let v26 = swp(v25);
        let v27 = v24 + v26;
        let v28 = v24 - v26;
        let v29 = swap_re_im(v28);
        let v30 = unlo(v27, v29);
        let v31 = unhi(v27, v29);
        let v32 = bc2::<V>(x.add(0));
        let v33 = bodd(v32, V::ZERO);
        let v34 = v3 + v11;
        let v35 = v34 + v19;
        let v36 = v35 + v27;
        let v37 = swp(v36);
        let v38 = v36 + v37;
        let v39 = v33 + v38;
        store1(v39, y.add(0));
        let v41 = v6.mul_adde(kc::<V, false>(k, 0), v33);
        let v42 = v14.mul_adde(kc::<V, false>(k, 1), v41);
        let v43 = v22.mul_adde(kc::<V, false>(k, 2), v42);
        let v44 = v30.mul_adde(kc::<V, false>(k, 3), v43);
        let v45 = v7 * kc::<V, false>(k, 4);
        let v46 = v15.mul_adde(kc::<V, false>(k, 5), v45);
        let v47 = v23.mul_adde(kc::<V, false>(k, 6), v46);
        let v48 = v31.mul_adde(kc::<V, false>(k, 7), v47);
        let v49 = v44 + v48;
        let v50 = v6.mul_adde(kc::<V, false>(k, 8), v33);
        let v51 = v14.mul_adde(kc::<V, false>(k, 9), v50);
        let v52 = v22.mul_adde(kc::<V, false>(k, 10), v51);
        let v53 = v30.mul_adde(kc::<V, false>(k, 11), v52);
        let v54 = v7 * kc::<V, false>(k, 12);
        let v55 = v15.mul_adde(kc::<V, false>(k, 13), v54);
        let v56 = v23.mul_adde(kc::<V, false>(k, 14), v55);
        let v57 = v31.mul_adde(kc::<V, false>(k, 15), v56);
        let v58 = v53 + v57;
        let v59 = unlo(v49, v58);
        let v60 = unhi(v49, v58);
        let v61 = v59 + v60;
        v61.store_unaligned(y.add(2));
        let v63 = v59 - v60;
        let v64 = rev4(v63);
        v64.store_unaligned(y.add(26));
        let v66 = v6.mul_adde(kc::<V, false>(k, 16), v33);
        let v67 = v14.mul_adde(kc::<V, false>(k, 17), v66);
        let v68 = v22.mul_adde(kc::<V, false>(k, 18), v67);
        let v69 = v30.mul_adde(kc::<V, false>(k, 19), v68);
        let v70 = v7 * kc::<V, false>(k, 20);
        let v71 = v15.mul_adde(kc::<V, false>(k, 21), v70);
        let v72 = v23.mul_adde(kc::<V, false>(k, 22), v71);
        let v73 = v31.mul_adde(kc::<V, false>(k, 23), v72);
        let v74 = v69 + v73;
        let v75 = v6.mul_adde(kc::<V, false>(k, 24), v33);
        let v76 = v14.mul_adde(kc::<V, false>(k, 25), v75);
        let v77 = v22.mul_adde(kc::<V, false>(k, 26), v76);
        let v78 = v30.mul_adde(kc::<V, false>(k, 27), v77);
        let v79 = v7 * kc::<V, false>(k, 28);
        let v80 = v15.mul_adde(kc::<V, false>(k, 29), v79);
        let v81 = v23.mul_adde(kc::<V, false>(k, 30), v80);
        let v82 = v31.mul_adde(kc::<V, false>(k, 31), v81);
        let v83 = v78 + v82;
        let v84 = unlo(v74, v83);
        let v85 = unhi(v74, v83);
        let v86 = v84 + v85;
        v86.store_unaligned(y.add(10));
        let v88 = v84 - v85;
        let v89 = rev4(v88);
        v89.store_unaligned(y.add(18));
    }
}

/// `N = 17`, 8 complexes per register: 54 ops, 16 constants.
///
/// # Safety
///
/// `x` and `y` each hold `2 * 17` scalars and are equal or disjoint, and `k` holds
/// [`pair_table`]`(17, 8)` (see [`build_pair_table`]).
#[inline(always)]
unsafe fn oct17<V: Packed + BlockVector>(x: *const V::Element, y: *mut V::Element, k: *const V::Element) {
    unsafe {
        let v0 = bc2::<V>(x.add(2));
        let v1 = bc2::<V>(x.add(30));
        let v2 = swp(v1);
        let v3 = v0 + v2;
        let v4 = v0 - v2;
        let v5 = swap_re_im(v4);
        let v6 = unlo(v3, v5);
        let v7 = unhi(v3, v5);
        let v8 = bc2::<V>(x.add(6));
        let v9 = bc2::<V>(x.add(26));
        let v10 = swp(v9);
        let v11 = v8 + v10;
        let v12 = v8 - v10;
        let v13 = swap_re_im(v12);
        let v14 = unlo(v11, v13);
        let v15 = unhi(v11, v13);
        let v16 = bc2::<V>(x.add(10));
        let v17 = bc2::<V>(x.add(22));
        let v18 = swp(v17);
        let v19 = v16 + v18;
        let v20 = v16 - v18;
        let v21 = swap_re_im(v20);
        let v22 = unlo(v19, v21);
        let v23 = unhi(v19, v21);
        let v24 = bc2::<V>(x.add(14));
        let v25 = bc2::<V>(x.add(18));
        let v26 = swp(v25);
        let v27 = v24 + v26;
        let v28 = v24 - v26;
        let v29 = swap_re_im(v28);
        let v30 = unlo(v27, v29);
        let v31 = unhi(v27, v29);
        let v32 = bc2::<V>(x.add(0));
        let v33 = bodd(v32, V::ZERO);
        let v34 = v3 + v11;
        let v35 = v34 + v19;
        let v36 = v35 + v27;
        let v37 = swp(v36);
        let v38 = v36 + v37;
        let v39 = v33 + v38;
        store1(v39, y.add(0));
        let v41 = v6.mul_adde(kc::<V, false>(k, 0), v33);
        let v42 = v14.mul_adde(kc::<V, false>(k, 1), v41);
        let v43 = v22.mul_adde(kc::<V, false>(k, 2), v42);
        let v44 = v30.mul_adde(kc::<V, false>(k, 3), v43);
        let v45 = v7 * kc::<V, false>(k, 4);
        let v46 = v15.mul_adde(kc::<V, false>(k, 5), v45);
        let v47 = v23.mul_adde(kc::<V, false>(k, 6), v46);
        let v48 = v31.mul_adde(kc::<V, false>(k, 7), v47);
        let v49 = v44 + v48;
        let v50 = v6.mul_adde(kc::<V, false>(k, 8), v33);
        let v51 = v14.mul_adde(kc::<V, false>(k, 9), v50);
        let v52 = v22.mul_adde(kc::<V, false>(k, 10), v51);
        let v53 = v30.mul_adde(kc::<V, false>(k, 11), v52);
        let v54 = v7 * kc::<V, false>(k, 12);
        let v55 = v15.mul_adde(kc::<V, false>(k, 13), v54);
        let v56 = v23.mul_adde(kc::<V, false>(k, 14), v55);
        let v57 = v31.mul_adde(kc::<V, false>(k, 15), v56);
        let v58 = v53 + v57;
        let v59 = unlo(v49, v58);
        let v60 = unhi(v49, v58);
        let v61 = v59 + v60;
        v61.store_unaligned(y.add(2));
        let v63 = v59 - v60;
        let v64 = rev8(v63);
        v64.store_unaligned(y.add(18));
    }
}

/// `N = 19`, 2 complexes per register: 151 ops, 18 constants.
///
/// # Safety
///
/// `x` and `y` each hold `2 * 19` scalars and are equal or disjoint, and `k` holds
/// [`pair_table`]`(19, 2)` (see [`build_pair_table`]).
#[inline(always)]
unsafe fn pair19<V: Packed>(x: *const V::Element, y: *mut V::Element, k: *const V::Element) {
    unsafe {
        let v0 = V::load_unaligned(x.add(2));
        let v1 = V::load_unaligned(x.add(34));
        let v2 = rev2(v1);
        let v3 = v0 + v2;
        let v4 = v0 - v2;
        let v5 = swap_re_im(v4);
        let v6 = lo2(v3, v5);
        let v7 = hi2(v3, v5);
        let v8 = V::load_unaligned(x.add(6));
        let v9 = V::load_unaligned(x.add(30));
        let v10 = rev2(v9);
        let v11 = v8 + v10;
        let v12 = v8 - v10;
        let v13 = swap_re_im(v12);
        let v14 = lo2(v11, v13);
        let v15 = hi2(v11, v13);
        let v16 = V::load_unaligned(x.add(10));
        let v17 = V::load_unaligned(x.add(26));
        let v18 = rev2(v17);
        let v19 = v16 + v18;
        let v20 = v16 - v18;
        let v21 = swap_re_im(v20);
        let v22 = lo2(v19, v21);
        let v23 = hi2(v19, v21);
        let v24 = V::load_unaligned(x.add(14));
        let v25 = V::load_unaligned(x.add(22));
        let v26 = rev2(v25);
        let v27 = v24 + v26;
        let v28 = v24 - v26;
        let v29 = swap_re_im(v28);
        let v30 = lo2(v27, v29);
        let v31 = hi2(v27, v29);
        let v32 = V::load_unaligned(x.add(18));
        let v33 = rev2(v32);
        let v34 = v32 + v33;
        let v35 = v32 - v33;
        let v36 = swap_re_im(v35);
        let v37 = blend2(v34, v36);
        let v38 = V::load_unaligned(x.add(0));
        let v39 = blend2(v38, V::ZERO);
        let v40 = v3 + v11;
        let v41 = v40 + v19;
        let v42 = v41 + v27;
        let v43 = rev2(v42);
        let v44 = v42 + v43;
        let v45 = v44 + v34;
        let v46 = v38 + v45;
        store1(v46, y.add(0));
        let v48 = v6.mul_adde(kc::<V, false>(k, 0), v39);
        let v49 = v14.mul_adde(kc::<V, false>(k, 1), v48);
        let v50 = v22.mul_adde(kc::<V, false>(k, 2), v49);
        let v51 = v30.mul_adde(kc::<V, false>(k, 3), v50);
        let v52 = v37.mul_adde(kc::<V, false>(k, 4), v51);
        let v53 = v7 * kc::<V, false>(k, 5);
        let v54 = v15.mul_adde(kc::<V, false>(k, 6), v53);
        let v55 = v23.mul_adde(kc::<V, false>(k, 7), v54);
        let v56 = v31.mul_adde(kc::<V, false>(k, 8), v55);
        let v57 = v52 + v56;
        let v58 = v6.mul_adde(kc::<V, false>(k, 5), v39);
        let v59 = v14.mul_adde(kc::<V, false>(k, 7), v58);
        let v60 = v22.mul_adde(kc::<V, false>(k, 4), v59);
        let v61 = v30.mul_adde(kc::<V, false>(k, 9), v60);
        let v62 = v37.mul_adde(kc::<V, false>(k, 0), v61);
        let v63 = v7 * kc::<V, false>(k, 6);
        let v64 = v15.mul_adde(kc::<V, false>(k, 8), v63);
        let v65 = v23.mul_adde(kc::<V, false>(k, 10), v64);
        let v66 = v31.mul_adde(kc::<V, false>(k, 11), v65);
        let v67 = v62 + v66;
        let v68 = v6.mul_adde(kc::<V, false>(k, 1), v39);
        let v69 = v14.mul_adde(kc::<V, false>(k, 12), v68);
        let v70 = v22.mul_adde(kc::<V, false>(k, 13), v69);
        let v71 = v30.mul_adde(kc::<V, false>(k, 5), v70);
        let v72 = v37.mul_adde(kc::<V, false>(k, 14), v71);
        let v73 = v7 * kc::<V, false>(k, 7);
        let v74 = v15.mul_adde(kc::<V, false>(k, 10), v73);
        let v75 = v23.mul_adde(kc::<V, false>(k, 15), v74);
        let v76 = v31.mul_adde(kc::<V, false>(k, 2), v75);
        let v77 = v72 + v76;
        let v78 = v6.mul_adde(kc::<V, false>(k, 6), v39);
        let v79 = v14.mul_adde(kc::<V, false>(k, 10), v78);
        let v80 = v22.mul_adde(kc::<V, false>(k, 0), v79);
        let v81 = v30.mul_adde(kc::<V, false>(k, 12), v80);
        let v82 = v37.mul_adde(kc::<V, false>(k, 5), v81);
        let v83 = v7 * kc::<V, false>(k, 8);
        let v84 = v15.mul_adde(kc::<V, false>(k, 11), v83);
        let v85 = v23.mul_adde(kc::<V, false>(k, 2), v84);
        let v86 = v31.mul_adde(kc::<V, false>(k, 16), v85);
        let v87 = v82 + v86;
        let v88 = v6.mul_adde(kc::<V, false>(k, 2), v39);
        let v89 = v14.mul_adde(kc::<V, false>(k, 13), v88);
        let v90 = v22.mul_adde(kc::<V, false>(k, 7), v89);
        let v91 = v30.mul_adde(kc::<V, false>(k, 11), v90);
        let v92 = v37.mul_adde(kc::<V, false>(k, 10), v91);
        let v93 = v7 * kc::<V, false>(k, 4);
        let v94 = v15.mul_adde(kc::<V, false>(k, 0), v93);
        let v95 = v23.mul_adde(kc::<V, false>(k, 14), v94);
        let v96 = v31.mul_adde(kc::<V, false>(k, 5), v95);
        let v97 = v92 + v96;
        let v98 = v6.mul_adde(kc::<V, false>(k, 7), v39);
        let v99 = v14.mul_adde(kc::<V, false>(k, 15), v98);
        let v100 = v22.mul_adde(kc::<V, false>(k, 14), v99);
        let v101 = v30.mul_adde(kc::<V, false>(k, 6), v100);
        let v102 = v37.mul_adde(kc::<V, false>(k, 1), v101);
        let v103 = v7 * kc::<V, false>(k, 10);
        let v104 = v15.mul_adde(kc::<V, false>(k, 2), v103);
        let v105 = v23.mul_adde(kc::<V, false>(k, 17), v104);
        let v106 = v31.mul_adde(kc::<V, false>(k, 4), v105);
        let v107 = v102 + v106;
        let v108 = v6.mul_adde(kc::<V, false>(k, 3), v39);
        let v109 = v14.mul_adde(kc::<V, false>(k, 5), v108);
        let v110 = v22.mul_adde(kc::<V, false>(k, 11), v109);
        let v111 = v30.mul_adde(kc::<V, false>(k, 14), v110);
        let v112 = v37.mul_adde(kc::<V, false>(k, 16), v111);
        let v113 = v7 * kc::<V, false>(k, 9);
        let v114 = v15.mul_adde(kc::<V, false>(k, 12), v113);
        let v115 = v23.mul_adde(kc::<V, false>(k, 6), v114);
        let v116 = v31.mul_adde(kc::<V, false>(k, 15), v115);
        let v117 = v112 + v116;
        let v118 = v6.mul_adde(kc::<V, false>(k, 8), v39);
        let v119 = v14.mul_adde(kc::<V, false>(k, 2), v118);
        let v120 = v22.mul_adde(kc::<V, false>(k, 5), v119);
        let v121 = v30.mul_adde(kc::<V, false>(k, 15), v120);
        let v122 = v37.mul_adde(kc::<V, false>(k, 6), v121);
        let v123 = v7 * kc::<V, false>(k, 11);
        let v124 = v15.mul_adde(kc::<V, false>(k, 16), v123);
        let v125 = v23.mul_adde(kc::<V, false>(k, 4), v124);
        let v126 = v31.mul_adde(kc::<V, false>(k, 3), v125);
        let v127 = v122 + v126;
        let v128 = v6.mul_adde(kc::<V, false>(k, 12), v39);
        let v129 = v14.mul_adde(kc::<V, false>(k, 8), v128);
        let v130 = v22.mul_adde(kc::<V, false>(k, 3), v129);
        let v131 = v30.mul_adde(kc::<V, false>(k, 7), v130);
        let v132 = v37.mul_adde(kc::<V, false>(k, 9), v131);
        let v133 = v7 * kc::<V, false>(k, 15);
        let v134 = v15.mul_adde(kc::<V, false>(k, 17), v133);
        let v135 = v23.mul_adde(kc::<V, false>(k, 11), v134);
        let v136 = v31.mul_adde(kc::<V, false>(k, 13), v135);
        let v137 = v132 + v136;
        let v138 = lo2(v57, v67);
        let v139 = hi2(v57, v67);
        let v140 = v138 + v139;
        v140.store_unaligned(y.add(2));
        let v142 = v138 - v139;
        let v143 = rev2(v142);
        v143.store_unaligned(y.add(34));
        let v145 = lo2(v77, v87);
        let v146 = hi2(v77, v87);
        let v147 = v145 + v146;
        v147.store_unaligned(y.add(6));
        let v149 = v145 - v146;
        let v150 = rev2(v149);
        v150.store_unaligned(y.add(30));
        let v152 = lo2(v97, v107);
        let v153 = hi2(v97, v107);
        let v154 = v152 + v153;
        v154.store_unaligned(y.add(10));
        let v156 = v152 - v153;
        let v157 = rev2(v156);
        v157.store_unaligned(y.add(26));
        let v159 = lo2(v117, v127);
        let v160 = hi2(v117, v127);
        let v161 = v159 + v160;
        v161.store_unaligned(y.add(14));
        let v163 = v159 - v160;
        let v164 = rev2(v163);
        v164.store_unaligned(y.add(22));
        let v166 = rev2(v137);
        let v167 = v137 + v166;
        let v168 = v166 - v137;
        let v169 = blend2(v167, v168);
        v169.store_unaligned(y.add(18));
    }
}

/// `N = 19`, 4 complexes per register: 101 ops, 45 constants.
///
/// # Safety
///
/// `x` and `y` each hold `2 * 19` scalars and are equal or disjoint, and `k` holds
/// [`pair_table`]`(19, 4)` (see [`build_pair_table`]).
#[inline(always)]
unsafe fn quad19<V: Packed + BlockVector>(x: *const V::Element, y: *mut V::Element, k: *const V::Element) {
    unsafe {
        let v0 = bc2::<V>(x.add(2));
        let v1 = bc2::<V>(x.add(34));
        let v2 = swp(v1);
        let v3 = v0 + v2;
        let v4 = v0 - v2;
        let v5 = swap_re_im(v4);
        let v6 = unlo(v3, v5);
        let v7 = unhi(v3, v5);
        let v8 = bc2::<V>(x.add(6));
        let v9 = bc2::<V>(x.add(30));
        let v10 = swp(v9);
        let v11 = v8 + v10;
        let v12 = v8 - v10;
        let v13 = swap_re_im(v12);
        let v14 = unlo(v11, v13);
        let v15 = unhi(v11, v13);
        let v16 = bc2::<V>(x.add(10));
        let v17 = bc2::<V>(x.add(26));
        let v18 = swp(v17);
        let v19 = v16 + v18;
        let v20 = v16 - v18;
        let v21 = swap_re_im(v20);
        let v22 = unlo(v19, v21);
        let v23 = unhi(v19, v21);
        let v24 = bc2::<V>(x.add(14));
        let v25 = bc2::<V>(x.add(22));
        let v26 = swp(v25);
        let v27 = v24 + v26;
        let v28 = v24 - v26;
        let v29 = swap_re_im(v28);
        let v30 = unlo(v27, v29);
        let v31 = unhi(v27, v29);
        let v32 = bc2::<V>(x.add(18));
        let v33 = swp(v32);
        let v34 = v32 + v33;
        let v35 = v32 - v33;
        let v36 = swap_re_im(v35);
        let v37 = unlo(v34, v36);
        let v38 = bc2::<V>(x.add(0));
        let v39 = bodd(v38, V::ZERO);
        let v40 = v3 + v11;
        let v41 = v40 + v19;
        let v42 = v41 + v27;
        let v43 = swp(v42);
        let v44 = v42 + v43;
        let v45 = v44 + v34;
        let v46 = v39 + v45;
        store1(v46, y.add(0));
        let v48 = v6.mul_adde(kc::<V, false>(k, 0), v39);
        let v49 = v14.mul_adde(kc::<V, false>(k, 1), v48);
        let v50 = v22.mul_adde(kc::<V, false>(k, 2), v49);
        let v51 = v30.mul_adde(kc::<V, false>(k, 3), v50);
        let v52 = v37.mul_adde(kc::<V, false>(k, 4), v51);
        let v53 = v7 * kc::<V, false>(k, 5);
        let v54 = v15.mul_adde(kc::<V, false>(k, 6), v53);
        let v55 = v23.mul_adde(kc::<V, false>(k, 7), v54);
        let v56 = v31.mul_adde(kc::<V, false>(k, 8), v55);
        let v57 = v52 + v56;
        let v58 = v6.mul_adde(kc::<V, false>(k, 9), v39);
        let v59 = v14.mul_adde(kc::<V, false>(k, 10), v58);
        let v60 = v22.mul_adde(kc::<V, false>(k, 11), v59);
        let v61 = v30.mul_adde(kc::<V, false>(k, 12), v60);
        let v62 = v37.mul_adde(kc::<V, false>(k, 13), v61);
        let v63 = v7 * kc::<V, false>(k, 14);
        let v64 = v15.mul_adde(kc::<V, false>(k, 15), v63);
        let v65 = v23.mul_adde(kc::<V, false>(k, 16), v64);
        let v66 = v31.mul_adde(kc::<V, false>(k, 17), v65);
        let v67 = v62 + v66;
        let v68 = unlo(v57, v67);
        let v69 = unhi(v57, v67);
        let v70 = v68 + v69;
        v70.store_unaligned(y.add(2));
        let v72 = v68 - v69;
        let v73 = rev4(v72);
        v73.store_unaligned(y.add(30));
        let v75 = v6.mul_adde(kc::<V, false>(k, 18), v39);
        let v76 = v14.mul_adde(kc::<V, false>(k, 19), v75);
        let v77 = v22.mul_adde(kc::<V, false>(k, 20), v76);
        let v78 = v30.mul_adde(kc::<V, false>(k, 21), v77);
        let v79 = v37.mul_adde(kc::<V, false>(k, 22), v78);
        let v80 = v7 * kc::<V, false>(k, 23);
        let v81 = v15.mul_adde(kc::<V, false>(k, 24), v80);
        let v82 = v23.mul_adde(kc::<V, false>(k, 25), v81);
        let v83 = v31.mul_adde(kc::<V, false>(k, 26), v82);
        let v84 = v79 + v83;
        let v85 = v6.mul_adde(kc::<V, false>(k, 27), v39);
        let v86 = v14.mul_adde(kc::<V, false>(k, 28), v85);
        let v87 = v22.mul_adde(kc::<V, false>(k, 29), v86);
        let v88 = v30.mul_adde(kc::<V, false>(k, 30), v87);
        let v89 = v37.mul_adde(kc::<V, false>(k, 31), v88);
        let v90 = v7 * kc::<V, false>(k, 32);
        let v91 = v15.mul_adde(kc::<V, false>(k, 33), v90);
        let v92 = v23.mul_adde(kc::<V, false>(k, 34), v91);
        let v93 = v31.mul_adde(kc::<V, false>(k, 35), v92);
        let v94 = v89 + v93;
        let v95 = unlo(v84, v94);
        let v96 = unhi(v84, v94);
        let v97 = v95 + v96;
        v97.store_unaligned(y.add(10));
        let v99 = v95 - v96;
        let v100 = rev4(v99);
        v100.store_unaligned(y.add(22));
        let v102 = v6.mul_adde(kc::<V, false>(k, 36), v39);
        let v103 = v14.mul_adde(kc::<V, false>(k, 37), v102);
        let v104 = v22.mul_adde(kc::<V, false>(k, 38), v103);
        let v105 = v30.mul_adde(kc::<V, false>(k, 39), v104);
        let v106 = v37.mul_adde(kc::<V, false>(k, 40), v105);
        let v107 = v7 * kc::<V, false>(k, 41);
        let v108 = v15.mul_adde(kc::<V, false>(k, 42), v107);
        let v109 = v23.mul_adde(kc::<V, false>(k, 43), v108);
        let v110 = v31.mul_adde(kc::<V, false>(k, 44), v109);
        let v111 = v106 + v110;
        let v112 = swp(v111);
        let v113 = v111 + v112;
        let v114 = v112 - v111;
        let v115 = bodd(v113, v114);
        store_half::<V, false>(v115, y.add(18));
    }
}

/// `N = 19`, 8 complexes per register: 87 ops, 36 constants.
///
/// # Safety
///
/// `x` and `y` each hold `2 * 19` scalars and are equal or disjoint, and `k` holds
/// [`pair_table`]`(19, 8)` (see [`build_pair_table`]).
#[inline(always)]
unsafe fn oct19<V: Packed + BlockVector>(x: *const V::Element, y: *mut V::Element, k: *const V::Element) {
    unsafe {
        let v0 = bc2::<V>(x.add(2));
        let v1 = bc2::<V>(x.add(34));
        let v2 = swp(v1);
        let v3 = v0 + v2;
        let v4 = v0 - v2;
        let v5 = swap_re_im(v4);
        let v6 = unlo(v3, v5);
        let v7 = unhi(v3, v5);
        let v8 = bc2::<V>(x.add(6));
        let v9 = bc2::<V>(x.add(30));
        let v10 = swp(v9);
        let v11 = v8 + v10;
        let v12 = v8 - v10;
        let v13 = swap_re_im(v12);
        let v14 = unlo(v11, v13);
        let v15 = unhi(v11, v13);
        let v16 = bc2::<V>(x.add(10));
        let v17 = bc2::<V>(x.add(26));
        let v18 = swp(v17);
        let v19 = v16 + v18;
        let v20 = v16 - v18;
        let v21 = swap_re_im(v20);
        let v22 = unlo(v19, v21);
        let v23 = unhi(v19, v21);
        let v24 = bc2::<V>(x.add(14));
        let v25 = bc2::<V>(x.add(22));
        let v26 = swp(v25);
        let v27 = v24 + v26;
        let v28 = v24 - v26;
        let v29 = swap_re_im(v28);
        let v30 = unlo(v27, v29);
        let v31 = unhi(v27, v29);
        let v32 = bc2::<V>(x.add(18));
        let v33 = swp(v32);
        let v34 = v32 + v33;
        let v35 = v32 - v33;
        let v36 = swap_re_im(v35);
        let v37 = unlo(v34, v36);
        let v38 = bc2::<V>(x.add(0));
        let v39 = bodd(v38, V::ZERO);
        let v40 = v3 + v11;
        let v41 = v40 + v19;
        let v42 = v41 + v27;
        let v43 = swp(v42);
        let v44 = v42 + v43;
        let v45 = v44 + v34;
        let v46 = v39 + v45;
        store1(v46, y.add(0));
        let v48 = v6.mul_adde(kc::<V, false>(k, 0), v39);
        let v49 = v14.mul_adde(kc::<V, false>(k, 1), v48);
        let v50 = v22.mul_adde(kc::<V, false>(k, 2), v49);
        let v51 = v30.mul_adde(kc::<V, false>(k, 3), v50);
        let v52 = v37.mul_adde(kc::<V, false>(k, 4), v51);
        let v53 = v7 * kc::<V, false>(k, 5);
        let v54 = v15.mul_adde(kc::<V, false>(k, 6), v53);
        let v55 = v23.mul_adde(kc::<V, false>(k, 7), v54);
        let v56 = v31.mul_adde(kc::<V, false>(k, 8), v55);
        let v57 = v52 + v56;
        let v58 = v6.mul_adde(kc::<V, false>(k, 9), v39);
        let v59 = v14.mul_adde(kc::<V, false>(k, 10), v58);
        let v60 = v22.mul_adde(kc::<V, false>(k, 11), v59);
        let v61 = v30.mul_adde(kc::<V, false>(k, 12), v60);
        let v62 = v37.mul_adde(kc::<V, false>(k, 13), v61);
        let v63 = v7 * kc::<V, false>(k, 14);
        let v64 = v15.mul_adde(kc::<V, false>(k, 15), v63);
        let v65 = v23.mul_adde(kc::<V, false>(k, 16), v64);
        let v66 = v31.mul_adde(kc::<V, false>(k, 17), v65);
        let v67 = v62 + v66;
        let v68 = unlo(v57, v67);
        let v69 = unhi(v57, v67);
        let v70 = v68 + v69;
        v70.store_unaligned(y.add(2));
        let v72 = v68 - v69;
        let v73 = rev8(v72);
        v73.store_unaligned(y.add(22));
        let v75 = v6.mul_adde(kc::<V, false>(k, 18), v39);
        let v76 = v14.mul_adde(kc::<V, false>(k, 19), v75);
        let v77 = v22.mul_adde(kc::<V, false>(k, 20), v76);
        let v78 = v30.mul_adde(kc::<V, false>(k, 21), v77);
        let v79 = v37.mul_adde(kc::<V, false>(k, 22), v78);
        let v80 = v7 * kc::<V, false>(k, 23);
        let v81 = v15.mul_adde(kc::<V, false>(k, 24), v80);
        let v82 = v23.mul_adde(kc::<V, false>(k, 25), v81);
        let v83 = v31.mul_adde(kc::<V, false>(k, 26), v82);
        let v84 = v79 + v83;
        let v85 = v6.mul_adde(kc::<V, false>(k, 27), v39);
        let v86 = v14.mul_adde(kc::<V, false>(k, 28), v85);
        let v87 = v22.mul_adde(kc::<V, false>(k, 29), v86);
        let v88 = v30.mul_adde(kc::<V, false>(k, 30), v87);
        let v89 = v37.mul_adde(kc::<V, false>(k, 31), v88);
        let v90 = v7 * kc::<V, false>(k, 32);
        let v91 = v15.mul_adde(kc::<V, false>(k, 33), v90);
        let v92 = v23.mul_adde(kc::<V, false>(k, 34), v91);
        let v93 = v31.mul_adde(kc::<V, false>(k, 35), v92);
        let v94 = v89 + v93;
        let v95 = unlo(v84, v94);
        let v96 = unhi(v84, v94);
        let v97 = v95 + v96;
        v97.store_unaligned(y.add(18));
        let v99 = v95 - v96;
        let v100 = rev8(v99);
        v100.store_unaligned(y.add(6));
    }
}

/// `N = 23`, 2 complexes per register: 205 ops, 22 constants.
///
/// # Safety
///
/// `x` and `y` each hold `2 * 23` scalars and are equal or disjoint, and `k` holds
/// [`pair_table`]`(23, 2)` (see [`build_pair_table`]).
#[inline(always)]
unsafe fn pair23<V: Packed>(x: *const V::Element, y: *mut V::Element, k: *const V::Element) {
    unsafe {
        let v0 = V::load_unaligned(x.add(2));
        let v1 = V::load_unaligned(x.add(42));
        let v2 = rev2(v1);
        let v3 = v0 + v2;
        let v4 = v0 - v2;
        let v5 = swap_re_im(v4);
        let v6 = lo2(v3, v5);
        let v7 = hi2(v3, v5);
        let v8 = V::load_unaligned(x.add(6));
        let v9 = V::load_unaligned(x.add(38));
        let v10 = rev2(v9);
        let v11 = v8 + v10;
        let v12 = v8 - v10;
        let v13 = swap_re_im(v12);
        let v14 = lo2(v11, v13);
        let v15 = hi2(v11, v13);
        let v16 = V::load_unaligned(x.add(10));
        let v17 = V::load_unaligned(x.add(34));
        let v18 = rev2(v17);
        let v19 = v16 + v18;
        let v20 = v16 - v18;
        let v21 = swap_re_im(v20);
        let v22 = lo2(v19, v21);
        let v23 = hi2(v19, v21);
        let v24 = V::load_unaligned(x.add(14));
        let v25 = V::load_unaligned(x.add(30));
        let v26 = rev2(v25);
        let v27 = v24 + v26;
        let v28 = v24 - v26;
        let v29 = swap_re_im(v28);
        let v30 = lo2(v27, v29);
        let v31 = hi2(v27, v29);
        let v32 = V::load_unaligned(x.add(18));
        let v33 = V::load_unaligned(x.add(26));
        let v34 = rev2(v33);
        let v35 = v32 + v34;
        let v36 = v32 - v34;
        let v37 = swap_re_im(v36);
        let v38 = lo2(v35, v37);
        let v39 = hi2(v35, v37);
        let v40 = V::load_unaligned(x.add(22));
        let v41 = rev2(v40);
        let v42 = v40 + v41;
        let v43 = v40 - v41;
        let v44 = swap_re_im(v43);
        let v45 = blend2(v42, v44);
        let v46 = V::load_unaligned(x.add(0));
        let v47 = blend2(v46, V::ZERO);
        let v48 = v3 + v11;
        let v49 = v48 + v19;
        let v50 = v49 + v27;
        let v51 = v50 + v35;
        let v52 = rev2(v51);
        let v53 = v51 + v52;
        let v54 = v53 + v42;
        let v55 = v46 + v54;
        store1(v55, y.add(0));
        let v57 = v6.mul_adde(kc::<V, false>(k, 0), v47);
        let v58 = v14.mul_adde(kc::<V, false>(k, 1), v57);
        let v59 = v22.mul_adde(kc::<V, false>(k, 2), v58);
        let v60 = v30.mul_adde(kc::<V, false>(k, 3), v59);
        let v61 = v38.mul_adde(kc::<V, false>(k, 4), v60);
        let v62 = v45.mul_adde(kc::<V, false>(k, 5), v61);
        let v63 = v7 * kc::<V, false>(k, 6);
        let v64 = v15.mul_adde(kc::<V, false>(k, 7), v63);
        let v65 = v23.mul_adde(kc::<V, false>(k, 8), v64);
        let v66 = v31.mul_adde(kc::<V, false>(k, 9), v65);
        let v67 = v39.mul_adde(kc::<V, false>(k, 10), v66);
        let v68 = v62 + v67;
        let v69 = v6.mul_adde(kc::<V, false>(k, 6), v47);
        let v70 = v14.mul_adde(kc::<V, false>(k, 8), v69);
        let v71 = v22.mul_adde(kc::<V, false>(k, 10), v70);
        let v72 = v30.mul_adde(kc::<V, false>(k, 11), v71);
        let v73 = v38.mul_adde(kc::<V, false>(k, 12), v72);
        let v74 = v45.mul_adde(kc::<V, false>(k, 0), v73);
        let v75 = v7 * kc::<V, false>(k, 7);
        let v76 = v15.mul_adde(kc::<V, false>(k, 9), v75);
        let v77 = v23.mul_adde(kc::<V, false>(k, 5), v76);
        let v78 = v31.mul_adde(kc::<V, false>(k, 13), v77);
        let v79 = v39.mul_adde(kc::<V, false>(k, 14), v78);
        let v80 = v74 + v79;
        let v81 = v6.mul_adde(kc::<V, false>(k, 1), v47);
        let v82 = v14.mul_adde(kc::<V, false>(k, 4), v81);
        let v83 = v22.mul_adde(kc::<V, false>(k, 15), v82);
        let v84 = v30.mul_adde(kc::<V, false>(k, 16), v83);
        let v85 = v38.mul_adde(kc::<V, false>(k, 7), v84);
        let v86 = v45.mul_adde(kc::<V, false>(k, 17), v85);
        let v87 = v7 * kc::<V, false>(k, 8);
        let v88 = v15.mul_adde(kc::<V, false>(k, 5), v87);
        let v89 = v23.mul_adde(kc::<V, false>(k, 12), v88);
        let v90 = v31.mul_adde(kc::<V, false>(k, 0), v89);
        let v91 = v39.mul_adde(kc::<V, false>(k, 3), v90);
        let v92 = v86 + v91;
        let v93 = v6.mul_adde(kc::<V, false>(k, 7), v47);
        let v94 = v14.mul_adde(kc::<V, false>(k, 5), v93);
        let v95 = v22.mul_adde(kc::<V, false>(k, 14), v94);
        let v96 = v30.mul_adde(kc::<V, false>(k, 2), v95);
        let v97 = v38.mul_adde(kc::<V, false>(k, 17), v96);
        let v98 = v45.mul_adde(kc::<V, false>(k, 6), v97);
        let v99 = v7 * kc::<V, false>(k, 9);
        let v100 = v15.mul_adde(kc::<V, false>(k, 13), v99);
        let v101 = v23.mul_adde(kc::<V, false>(k, 0), v100);
        let v102 = v31.mul_adde(kc::<V, false>(k, 4), v101);
        let v103 = v39.mul_adde(kc::<V, false>(k, 18), v102);
        let v104 = v98 + v103;
        let v105 = v6.mul_adde(kc::<V, false>(k, 2), v47);
        let v106 = v14.mul_adde(kc::<V, false>(k, 15), v105);
        let v107 = v22.mul_adde(kc::<V, false>(k, 6), v106);
        let v108 = v30.mul_adde(kc::<V, false>(k, 5), v107);
        let v109 = v38.mul_adde(kc::<V, false>(k, 19), v108);
        let v110 = v45.mul_adde(kc::<V, false>(k, 11), v109);
        let v111 = v7 * kc::<V, false>(k, 10);
        let v112 = v15.mul_adde(kc::<V, false>(k, 14), v111);
        let v113 = v23.mul_adde(kc::<V, false>(k, 3), v112);
        let v114 = v31.mul_adde(kc::<V, false>(k, 18), v113);
        let v115 = v39.mul_adde(kc::<V, false>(k, 7), v114);
        let v116 = v110 + v115;
        let v117 = v6.mul_adde(kc::<V, false>(k, 8), v47);
        let v118 = v14.mul_adde(kc::<V, false>(k, 12), v117);
        let v119 = v22.mul_adde(kc::<V, false>(k, 3), v118);
        let v120 = v30.mul_adde(kc::<V, false>(k, 20), v119);
        let v121 = v38.mul_adde(kc::<V, false>(k, 9), v120);
        let v122 = v45.mul_adde(kc::<V, false>(k, 1), v121);
        let v123 = v7 * kc::<V, false>(k, 5);
        let v124 = v15.mul_adde(kc::<V, false>(k, 0), v123);
        let v125 = v23.mul_adde(kc::<V, false>(k, 17), v124);
        let v126 = v31.mul_adde(kc::<V, false>(k, 6), v125);
        let v127 = v39.mul_adde(kc::<V, false>(k, 11), v126);
        let v128 = v122 + v127;
        let v129 = v6.mul_adde(kc::<V, false>(k, 3), v47);
        let v130 = v14.mul_adde(kc::<V, false>(k, 16), v129);
        let v131 = v22.mul_adde(kc::<V, false>(k, 5), v130);
        let v132 = v30.mul_adde(kc::<V, false>(k, 1), v131);
        let v133 = v38.mul_adde(kc::<V, false>(k, 18), v132);
        let v134 = v45.mul_adde(kc::<V, false>(k, 15), v133);
        let v135 = v7 * kc::<V, false>(k, 11);
        let v136 = v15.mul_adde(kc::<V, false>(k, 2), v135);
        let v137 = v23.mul_adde(kc::<V, false>(k, 20), v136);
        let v138 = v31.mul_adde(kc::<V, false>(k, 10), v137);
        let v139 = v39.mul_adde(kc::<V, false>(k, 0), v138);
        let v140 = v134 + v139;
        let v141 = v6.mul_adde(kc::<V, false>(k, 9), v47);
        let v142 = v14.mul_adde(kc::<V, false>(k, 0), v141);
        let v143 = v22.mul_adde(kc::<V, false>(k, 18), v142);
        let v144 = v30.mul_adde(kc::<V, false>(k, 10), v143);
        let v145 = v38.mul_adde(kc::<V, false>(k, 1), v144);
        let v146 = v45.mul_adde(kc::<V, false>(k, 7), v145);
        let v147 = v7 * kc::<V, false>(k, 13);
        let v148 = v15.mul_adde(kc::<V, false>(k, 4), v147);
        let v149 = v23.mul_adde(kc::<V, false>(k, 6), v148);
        let v150 = v31.mul_adde(kc::<V, false>(k, 12), v149);
        let v151 = v39.mul_adde(kc::<V, false>(k, 21), v150);
        let v152 = v146 + v151;
        let v153 = v6.mul_adde(kc::<V, false>(k, 4), v47);
        let v154 = v14.mul_adde(kc::<V, false>(k, 7), v153);
        let v155 = v22.mul_adde(kc::<V, false>(k, 19), v154);
        let v156 = v30.mul_adde(kc::<V, false>(k, 18), v155);
        let v157 = v38.mul_adde(kc::<V, false>(k, 5), v156);
        let v158 = v45.mul_adde(kc::<V, false>(k, 13), v157);
        let v159 = v7 * kc::<V, false>(k, 12);
        let v160 = v15.mul_adde(kc::<V, false>(k, 17), v159);
        let v161 = v23.mul_adde(kc::<V, false>(k, 9), v160);
        let v162 = v31.mul_adde(kc::<V, false>(k, 1), v161);
        let v163 = v39.mul_adde(kc::<V, false>(k, 16), v162);
        let v164 = v158 + v163;
        let v165 = v6.mul_adde(kc::<V, false>(k, 10), v47);
        let v166 = v14.mul_adde(kc::<V, false>(k, 3), v165);
        let v167 = v22.mul_adde(kc::<V, false>(k, 7), v166);
        let v168 = v30.mul_adde(kc::<V, false>(k, 0), v167);
        let v169 = v38.mul_adde(kc::<V, false>(k, 16), v168);
        let v170 = v45.mul_adde(kc::<V, false>(k, 2), v169);
        let v171 = v7 * kc::<V, false>(k, 14);
        let v172 = v15.mul_adde(kc::<V, false>(k, 18), v171);
        let v173 = v23.mul_adde(kc::<V, false>(k, 11), v172);
        let v174 = v31.mul_adde(kc::<V, false>(k, 21), v173);
        let v175 = v39.mul_adde(kc::<V, false>(k, 9), v174);
        let v176 = v170 + v175;
        let v177 = v6.mul_adde(kc::<V, false>(k, 21), v47);
        let v178 = v14.mul_adde(kc::<V, false>(k, 10), v177);
        let v179 = v22.mul_adde(kc::<V, false>(k, 4), v178);
        let v180 = v30.mul_adde(kc::<V, false>(k, 9), v179);
        let v181 = v38.mul_adde(kc::<V, false>(k, 3), v180);
        let v182 = v45.mul_adde(kc::<V, false>(k, 18), v181);
        let v183 = v7 * kc::<V, false>(k, 19);
        let v184 = v15.mul_adde(kc::<V, false>(k, 16), v183);
        let v185 = v23.mul_adde(kc::<V, false>(k, 14), v184);
        let v186 = v31.mul_adde(kc::<V, false>(k, 20), v185);
        let v187 = v39.mul_adde(kc::<V, false>(k, 12), v186);
        let v188 = v182 + v187;
        let v189 = lo2(v68, v80);
        let v190 = hi2(v68, v80);
        let v191 = v189 + v190;
        v191.store_unaligned(y.add(2));
        let v193 = v189 - v190;
        let v194 = rev2(v193);
        v194.store_unaligned(y.add(42));
        let v196 = lo2(v92, v104);
        let v197 = hi2(v92, v104);
        let v198 = v196 + v197;
        v198.store_unaligned(y.add(6));
        let v200 = v196 - v197;
        let v201 = rev2(v200);
        v201.store_unaligned(y.add(38));
        let v203 = lo2(v116, v128);
        let v204 = hi2(v116, v128);
        let v205 = v203 + v204;
        v205.store_unaligned(y.add(10));
        let v207 = v203 - v204;
        let v208 = rev2(v207);
        v208.store_unaligned(y.add(34));
        let v210 = lo2(v140, v152);
        let v211 = hi2(v140, v152);
        let v212 = v210 + v211;
        v212.store_unaligned(y.add(14));
        let v214 = v210 - v211;
        let v215 = rev2(v214);
        v215.store_unaligned(y.add(30));
        let v217 = lo2(v164, v176);
        let v218 = hi2(v164, v176);
        let v219 = v217 + v218;
        v219.store_unaligned(y.add(18));
        let v221 = v217 - v218;
        let v222 = rev2(v221);
        v222.store_unaligned(y.add(26));
        let v224 = rev2(v188);
        let v225 = v188 + v224;
        let v226 = v224 - v188;
        let v227 = blend2(v225, v226);
        v227.store_unaligned(y.add(22));
    }
}

/// `N = 23`, 4 complexes per register: 131 ops, 66 constants.
///
/// # Safety
///
/// `x` and `y` each hold `2 * 23` scalars and are equal or disjoint, and `k` holds
/// [`pair_table`]`(23, 4)` (see [`build_pair_table`]).
#[inline(always)]
unsafe fn quad23<V: Packed + BlockVector>(x: *const V::Element, y: *mut V::Element, k: *const V::Element) {
    unsafe {
        let v0 = bc2::<V>(x.add(2));
        let v1 = bc2::<V>(x.add(42));
        let v2 = swp(v1);
        let v3 = v0 + v2;
        let v4 = v0 - v2;
        let v5 = swap_re_im(v4);
        let v6 = unlo(v3, v5);
        let v7 = unhi(v3, v5);
        let v8 = bc2::<V>(x.add(6));
        let v9 = bc2::<V>(x.add(38));
        let v10 = swp(v9);
        let v11 = v8 + v10;
        let v12 = v8 - v10;
        let v13 = swap_re_im(v12);
        let v14 = unlo(v11, v13);
        let v15 = unhi(v11, v13);
        let v16 = bc2::<V>(x.add(10));
        let v17 = bc2::<V>(x.add(34));
        let v18 = swp(v17);
        let v19 = v16 + v18;
        let v20 = v16 - v18;
        let v21 = swap_re_im(v20);
        let v22 = unlo(v19, v21);
        let v23 = unhi(v19, v21);
        let v24 = bc2::<V>(x.add(14));
        let v25 = bc2::<V>(x.add(30));
        let v26 = swp(v25);
        let v27 = v24 + v26;
        let v28 = v24 - v26;
        let v29 = swap_re_im(v28);
        let v30 = unlo(v27, v29);
        let v31 = unhi(v27, v29);
        let v32 = bc2::<V>(x.add(18));
        let v33 = bc2::<V>(x.add(26));
        let v34 = swp(v33);
        let v35 = v32 + v34;
        let v36 = v32 - v34;
        let v37 = swap_re_im(v36);
        let v38 = unlo(v35, v37);
        let v39 = unhi(v35, v37);
        let v40 = bc2::<V>(x.add(22));
        let v41 = swp(v40);
        let v42 = v40 + v41;
        let v43 = v40 - v41;
        let v44 = swap_re_im(v43);
        let v45 = unlo(v42, v44);
        let v46 = bc2::<V>(x.add(0));
        let v47 = bodd(v46, V::ZERO);
        let v48 = v3 + v11;
        let v49 = v48 + v19;
        let v50 = v49 + v27;
        let v51 = v50 + v35;
        let v52 = swp(v51);
        let v53 = v51 + v52;
        let v54 = v53 + v42;
        let v55 = v47 + v54;
        store1(v55, y.add(0));
        let v57 = v6.mul_adde(kc::<V, false>(k, 0), v47);
        let v58 = v14.mul_adde(kc::<V, false>(k, 1), v57);
        let v59 = v22.mul_adde(kc::<V, false>(k, 2), v58);
        let v60 = v30.mul_adde(kc::<V, false>(k, 3), v59);
        let v61 = v38.mul_adde(kc::<V, false>(k, 4), v60);
        let v62 = v45.mul_adde(kc::<V, false>(k, 5), v61);
        let v63 = v7 * kc::<V, false>(k, 6);
        let v64 = v15.mul_adde(kc::<V, false>(k, 7), v63);
        let v65 = v23.mul_adde(kc::<V, false>(k, 8), v64);
        let v66 = v31.mul_adde(kc::<V, false>(k, 9), v65);
        let v67 = v39.mul_adde(kc::<V, false>(k, 10), v66);
        let v68 = v62 + v67;
        let v69 = v6.mul_adde(kc::<V, false>(k, 11), v47);
        let v70 = v14.mul_adde(kc::<V, false>(k, 12), v69);
        let v71 = v22.mul_adde(kc::<V, false>(k, 13), v70);
        let v72 = v30.mul_adde(kc::<V, false>(k, 14), v71);
        let v73 = v38.mul_adde(kc::<V, false>(k, 15), v72);
        let v74 = v45.mul_adde(kc::<V, false>(k, 16), v73);
        let v75 = v7 * kc::<V, false>(k, 17);
        let v76 = v15.mul_adde(kc::<V, false>(k, 18), v75);
        let v77 = v23.mul_adde(kc::<V, false>(k, 19), v76);
        let v78 = v31.mul_adde(kc::<V, false>(k, 20), v77);
        let v79 = v39.mul_adde(kc::<V, false>(k, 21), v78);
        let v80 = v74 + v79;
        let v81 = unlo(v68, v80);
        let v82 = unhi(v68, v80);
        let v83 = v81 + v82;
        v83.store_unaligned(y.add(2));
        let v85 = v81 - v82;
        let v86 = rev4(v85);
        v86.store_unaligned(y.add(38));
        let v88 = v6.mul_adde(kc::<V, false>(k, 22), v47);
        let v89 = v14.mul_adde(kc::<V, false>(k, 23), v88);
        let v90 = v22.mul_adde(kc::<V, false>(k, 24), v89);
        let v91 = v30.mul_adde(kc::<V, false>(k, 25), v90);
        let v92 = v38.mul_adde(kc::<V, false>(k, 26), v91);
        let v93 = v45.mul_adde(kc::<V, false>(k, 27), v92);
        let v94 = v7 * kc::<V, false>(k, 28);
        let v95 = v15.mul_adde(kc::<V, false>(k, 29), v94);
        let v96 = v23.mul_adde(kc::<V, false>(k, 30), v95);
        let v97 = v31.mul_adde(kc::<V, false>(k, 31), v96);
        let v98 = v39.mul_adde(kc::<V, false>(k, 32), v97);
        let v99 = v93 + v98;
        let v100 = v6.mul_adde(kc::<V, false>(k, 33), v47);
        let v101 = v14.mul_adde(kc::<V, false>(k, 34), v100);
        let v102 = v22.mul_adde(kc::<V, false>(k, 35), v101);
        let v103 = v30.mul_adde(kc::<V, false>(k, 36), v102);
        let v104 = v38.mul_adde(kc::<V, false>(k, 37), v103);
        let v105 = v45.mul_adde(kc::<V, false>(k, 38), v104);
        let v106 = v7 * kc::<V, false>(k, 39);
        let v107 = v15.mul_adde(kc::<V, false>(k, 40), v106);
        let v108 = v23.mul_adde(kc::<V, false>(k, 41), v107);
        let v109 = v31.mul_adde(kc::<V, false>(k, 42), v108);
        let v110 = v39.mul_adde(kc::<V, false>(k, 43), v109);
        let v111 = v105 + v110;
        let v112 = unlo(v99, v111);
        let v113 = unhi(v99, v111);
        let v114 = v112 + v113;
        v114.store_unaligned(y.add(10));
        let v116 = v112 - v113;
        let v117 = rev4(v116);
        v117.store_unaligned(y.add(30));
        let v119 = v6.mul_adde(kc::<V, false>(k, 44), v47);
        let v120 = v14.mul_adde(kc::<V, false>(k, 45), v119);
        let v121 = v22.mul_adde(kc::<V, false>(k, 46), v120);
        let v122 = v30.mul_adde(kc::<V, false>(k, 47), v121);
        let v123 = v38.mul_adde(kc::<V, false>(k, 48), v122);
        let v124 = v45.mul_adde(kc::<V, false>(k, 49), v123);
        let v125 = v7 * kc::<V, false>(k, 50);
        let v126 = v15.mul_adde(kc::<V, false>(k, 51), v125);
        let v127 = v23.mul_adde(kc::<V, false>(k, 52), v126);
        let v128 = v31.mul_adde(kc::<V, false>(k, 53), v127);
        let v129 = v39.mul_adde(kc::<V, false>(k, 54), v128);
        let v130 = v124 + v129;
        let v131 = v6.mul_adde(kc::<V, false>(k, 55), v47);
        let v132 = v14.mul_adde(kc::<V, false>(k, 56), v131);
        let v133 = v22.mul_adde(kc::<V, false>(k, 57), v132);
        let v134 = v30.mul_adde(kc::<V, false>(k, 58), v133);
        let v135 = v38.mul_adde(kc::<V, false>(k, 59), v134);
        let v136 = v45.mul_adde(kc::<V, false>(k, 60), v135);
        let v137 = v7 * kc::<V, false>(k, 61);
        let v138 = v15.mul_adde(kc::<V, false>(k, 62), v137);
        let v139 = v23.mul_adde(kc::<V, false>(k, 63), v138);
        let v140 = v31.mul_adde(kc::<V, false>(k, 64), v139);
        let v141 = v39.mul_adde(kc::<V, false>(k, 65), v140);
        let v142 = v136 + v141;
        let v143 = unlo(v130, v142);
        let v144 = unhi(v130, v142);
        let v145 = v143 + v144;
        v145.store_unaligned(y.add(18));
        let v147 = v143 - v144;
        let v148 = rev4(v147);
        v148.store_unaligned(y.add(22));
    }
}

/// `N = 23`, 8 complexes per register: 102 ops, 44 constants.
///
/// # Safety
///
/// `x` and `y` each hold `2 * 23` scalars and are equal or disjoint, and `k` holds
/// [`pair_table`]`(23, 8)` (see [`build_pair_table`]).
#[inline(always)]
unsafe fn oct23<V: Packed + BlockVector>(x: *const V::Element, y: *mut V::Element, k: *const V::Element) {
    unsafe {
        let v0 = bc2::<V>(x.add(2));
        let v1 = bc2::<V>(x.add(42));
        let v2 = swp(v1);
        let v3 = v0 + v2;
        let v4 = v0 - v2;
        let v5 = swap_re_im(v4);
        let v6 = unlo(v3, v5);
        let v7 = unhi(v3, v5);
        let v8 = bc2::<V>(x.add(6));
        let v9 = bc2::<V>(x.add(38));
        let v10 = swp(v9);
        let v11 = v8 + v10;
        let v12 = v8 - v10;
        let v13 = swap_re_im(v12);
        let v14 = unlo(v11, v13);
        let v15 = unhi(v11, v13);
        let v16 = bc2::<V>(x.add(10));
        let v17 = bc2::<V>(x.add(34));
        let v18 = swp(v17);
        let v19 = v16 + v18;
        let v20 = v16 - v18;
        let v21 = swap_re_im(v20);
        let v22 = unlo(v19, v21);
        let v23 = unhi(v19, v21);
        let v24 = bc2::<V>(x.add(14));
        let v25 = bc2::<V>(x.add(30));
        let v26 = swp(v25);
        let v27 = v24 + v26;
        let v28 = v24 - v26;
        let v29 = swap_re_im(v28);
        let v30 = unlo(v27, v29);
        let v31 = unhi(v27, v29);
        let v32 = bc2::<V>(x.add(18));
        let v33 = bc2::<V>(x.add(26));
        let v34 = swp(v33);
        let v35 = v32 + v34;
        let v36 = v32 - v34;
        let v37 = swap_re_im(v36);
        let v38 = unlo(v35, v37);
        let v39 = unhi(v35, v37);
        let v40 = bc2::<V>(x.add(22));
        let v41 = swp(v40);
        let v42 = v40 + v41;
        let v43 = v40 - v41;
        let v44 = swap_re_im(v43);
        let v45 = unlo(v42, v44);
        let v46 = bc2::<V>(x.add(0));
        let v47 = bodd(v46, V::ZERO);
        let v48 = v3 + v11;
        let v49 = v48 + v19;
        let v50 = v49 + v27;
        let v51 = v50 + v35;
        let v52 = swp(v51);
        let v53 = v51 + v52;
        let v54 = v53 + v42;
        let v55 = v47 + v54;
        store1(v55, y.add(0));
        let v57 = v6.mul_adde(kc::<V, false>(k, 0), v47);
        let v58 = v14.mul_adde(kc::<V, false>(k, 1), v57);
        let v59 = v22.mul_adde(kc::<V, false>(k, 2), v58);
        let v60 = v30.mul_adde(kc::<V, false>(k, 3), v59);
        let v61 = v38.mul_adde(kc::<V, false>(k, 4), v60);
        let v62 = v45.mul_adde(kc::<V, false>(k, 5), v61);
        let v63 = v7 * kc::<V, false>(k, 6);
        let v64 = v15.mul_adde(kc::<V, false>(k, 7), v63);
        let v65 = v23.mul_adde(kc::<V, false>(k, 8), v64);
        let v66 = v31.mul_adde(kc::<V, false>(k, 9), v65);
        let v67 = v39.mul_adde(kc::<V, false>(k, 10), v66);
        let v68 = v62 + v67;
        let v69 = v6.mul_adde(kc::<V, false>(k, 11), v47);
        let v70 = v14.mul_adde(kc::<V, false>(k, 12), v69);
        let v71 = v22.mul_adde(kc::<V, false>(k, 13), v70);
        let v72 = v30.mul_adde(kc::<V, false>(k, 14), v71);
        let v73 = v38.mul_adde(kc::<V, false>(k, 15), v72);
        let v74 = v45.mul_adde(kc::<V, false>(k, 16), v73);
        let v75 = v7 * kc::<V, false>(k, 17);
        let v76 = v15.mul_adde(kc::<V, false>(k, 18), v75);
        let v77 = v23.mul_adde(kc::<V, false>(k, 19), v76);
        let v78 = v31.mul_adde(kc::<V, false>(k, 20), v77);
        let v79 = v39.mul_adde(kc::<V, false>(k, 21), v78);
        let v80 = v74 + v79;
        let v81 = unlo(v68, v80);
        let v82 = unhi(v68, v80);
        let v83 = v81 + v82;
        v83.store_unaligned(y.add(2));
        let v85 = v81 - v82;
        let v86 = rev8(v85);
        v86.store_unaligned(y.add(30));
        let v88 = v6.mul_adde(kc::<V, false>(k, 22), v47);
        let v89 = v14.mul_adde(kc::<V, false>(k, 23), v88);
        let v90 = v22.mul_adde(kc::<V, false>(k, 24), v89);
        let v91 = v30.mul_adde(kc::<V, false>(k, 25), v90);
        let v92 = v38.mul_adde(kc::<V, false>(k, 26), v91);
        let v93 = v45.mul_adde(kc::<V, false>(k, 27), v92);
        let v94 = v7 * kc::<V, false>(k, 28);
        let v95 = v15.mul_adde(kc::<V, false>(k, 29), v94);
        let v96 = v23.mul_adde(kc::<V, false>(k, 30), v95);
        let v97 = v31.mul_adde(kc::<V, false>(k, 31), v96);
        let v98 = v39.mul_adde(kc::<V, false>(k, 32), v97);
        let v99 = v93 + v98;
        let v100 = v6.mul_adde(kc::<V, false>(k, 33), v47);
        let v101 = v14.mul_adde(kc::<V, false>(k, 34), v100);
        let v102 = v22.mul_adde(kc::<V, false>(k, 35), v101);
        let v103 = v30.mul_adde(kc::<V, false>(k, 36), v102);
        let v104 = v38.mul_adde(kc::<V, false>(k, 37), v103);
        let v105 = v45.mul_adde(kc::<V, false>(k, 38), v104);
        let v106 = v7 * kc::<V, false>(k, 39);
        let v107 = v15.mul_adde(kc::<V, false>(k, 40), v106);
        let v108 = v23.mul_adde(kc::<V, false>(k, 41), v107);
        let v109 = v31.mul_adde(kc::<V, false>(k, 42), v108);
        let v110 = v39.mul_adde(kc::<V, false>(k, 43), v109);
        let v111 = v105 + v110;
        let v112 = unlo(v99, v111);
        let v113 = unhi(v99, v111);
        let v114 = v112 + v113;
        v114.store_unaligned(y.add(18));
        let v116 = v112 - v113;
        let v117 = rev8(v116);
        v117.store_unaligned(y.add(14));
    }
}

/// `N = 29`, 2 complexes per register: 297 ops, 28 constants.
///
/// # Safety
///
/// `x` and `y` each hold `2 * 29` scalars and are equal or disjoint, and `k` holds
/// [`pair_table`]`(29, 2)` (see [`build_pair_table`]).
#[inline(always)]
unsafe fn pair29<V: Packed>(x: *const V::Element, y: *mut V::Element, k: *const V::Element) {
    unsafe {
        let v0 = V::load_unaligned(x.add(2));
        let v1 = V::load_unaligned(x.add(54));
        let v2 = rev2(v1);
        let v3 = v0 + v2;
        let v4 = v0 - v2;
        let v5 = swap_re_im(v4);
        let v6 = lo2(v3, v5);
        let v7 = hi2(v3, v5);
        let v8 = V::load_unaligned(x.add(6));
        let v9 = V::load_unaligned(x.add(50));
        let v10 = rev2(v9);
        let v11 = v8 + v10;
        let v12 = v8 - v10;
        let v13 = swap_re_im(v12);
        let v14 = lo2(v11, v13);
        let v15 = hi2(v11, v13);
        let v16 = V::load_unaligned(x.add(10));
        let v17 = V::load_unaligned(x.add(46));
        let v18 = rev2(v17);
        let v19 = v16 + v18;
        let v20 = v16 - v18;
        let v21 = swap_re_im(v20);
        let v22 = lo2(v19, v21);
        let v23 = hi2(v19, v21);
        let v24 = V::load_unaligned(x.add(14));
        let v25 = V::load_unaligned(x.add(42));
        let v26 = rev2(v25);
        let v27 = v24 + v26;
        let v28 = v24 - v26;
        let v29 = swap_re_im(v28);
        let v30 = lo2(v27, v29);
        let v31 = hi2(v27, v29);
        let v32 = V::load_unaligned(x.add(18));
        let v33 = V::load_unaligned(x.add(38));
        let v34 = rev2(v33);
        let v35 = v32 + v34;
        let v36 = v32 - v34;
        let v37 = swap_re_im(v36);
        let v38 = lo2(v35, v37);
        let v39 = hi2(v35, v37);
        let v40 = V::load_unaligned(x.add(22));
        let v41 = V::load_unaligned(x.add(34));
        let v42 = rev2(v41);
        let v43 = v40 + v42;
        let v44 = v40 - v42;
        let v45 = swap_re_im(v44);
        let v46 = lo2(v43, v45);
        let v47 = hi2(v43, v45);
        let v48 = V::load_unaligned(x.add(26));
        let v49 = V::load_unaligned(x.add(30));
        let v50 = rev2(v49);
        let v51 = v48 + v50;
        let v52 = v48 - v50;
        let v53 = swap_re_im(v52);
        let v54 = lo2(v51, v53);
        let v55 = hi2(v51, v53);
        let v56 = V::load_unaligned(x.add(0));
        let v57 = blend2(v56, V::ZERO);
        let v58 = v3 + v11;
        let v59 = v58 + v19;
        let v60 = v59 + v27;
        let v61 = v60 + v35;
        let v62 = v61 + v43;
        let v63 = v62 + v51;
        let v64 = rev2(v63);
        let v65 = v63 + v64;
        let v66 = v56 + v65;
        store1(v66, y.add(0));
        let v68 = v6.mul_adde(kc::<V, false>(k, 0), v57);
        let v69 = v14.mul_adde(kc::<V, false>(k, 1), v68);
        let v70 = v22.mul_adde(kc::<V, false>(k, 2), v69);
        let v71 = v30.mul_adde(kc::<V, false>(k, 3), v70);
        let v72 = v38.mul_adde(kc::<V, false>(k, 4), v71);
        let v73 = v46.mul_adde(kc::<V, false>(k, 5), v72);
        let v74 = v54.mul_adde(kc::<V, false>(k, 6), v73);
        let v75 = v7 * kc::<V, false>(k, 7);
        let v76 = v15.mul_adde(kc::<V, false>(k, 8), v75);
        let v77 = v23.mul_adde(kc::<V, false>(k, 9), v76);
        let v78 = v31.mul_adde(kc::<V, false>(k, 10), v77);
        let v79 = v39.mul_adde(kc::<V, false>(k, 11), v78);
        let v80 = v47.mul_adde(kc::<V, false>(k, 12), v79);
        let v81 = v55.mul_adde(kc::<V, false>(k, 13), v80);
        let v82 = v74 + v81;
        let v83 = v6.mul_adde(kc::<V, false>(k, 7), v57);
        let v84 = v14.mul_adde(kc::<V, false>(k, 9), v83);
        let v85 = v22.mul_adde(kc::<V, false>(k, 11), v84);
        let v86 = v30.mul_adde(kc::<V, false>(k, 13), v85);
        let v87 = v38.mul_adde(kc::<V, false>(k, 14), v86);
        let v88 = v46.mul_adde(kc::<V, false>(k, 15), v87);
        let v89 = v54.mul_adde(kc::<V, false>(k, 16), v88);
        let v90 = v7 * kc::<V, false>(k, 8);
        let v91 = v15.mul_adde(kc::<V, false>(k, 10), v90);
        let v92 = v23.mul_adde(kc::<V, false>(k, 12), v91);
        let v93 = v31.mul_adde(kc::<V, false>(k, 17), v92);
        let v94 = v39.mul_adde(kc::<V, false>(k, 18), v93);
        let v95 = v47.mul_adde(kc::<V, false>(k, 19), v94);
        let v96 = v55.mul_adde(kc::<V, false>(k, 20), v95);
        let v97 = v89 + v96;
        let v98 = v6.mul_adde(kc::<V, false>(k, 1), v57);
        let v99 = v14.mul_adde(kc::<V, false>(k, 4), v98);
        let v100 = v22.mul_adde(kc::<V, false>(k, 21), v99);
        let v101 = v30.mul_adde(kc::<V, false>(k, 22), v100);
        let v102 = v38.mul_adde(kc::<V, false>(k, 23), v101);
        let v103 = v46.mul_adde(kc::<V, false>(k, 8), v102);
        let v104 = v54.mul_adde(kc::<V, false>(k, 11), v103);
        let v105 = v7 * kc::<V, false>(k, 9);
        let v106 = v15.mul_adde(kc::<V, false>(k, 12), v105);
        let v107 = v23.mul_adde(kc::<V, false>(k, 14), v106);
        let v108 = v31.mul_adde(kc::<V, false>(k, 19), v107);
        let v109 = v39.mul_adde(kc::<V, false>(k, 0), v108);
        let v110 = v47.mul_adde(kc::<V, false>(k, 3), v109);
        let v111 = v55.mul_adde(kc::<V, false>(k, 6), v110);
        let v112 = v104 + v111;
        let v113 = v6.mul_adde(kc::<V, false>(k, 8), v57);
        let v114 = v14.mul_adde(kc::<V, false>(k, 12), v113);
        let v115 = v22.mul_adde(kc::<V, false>(k, 18), v114);
        let v116 = v30.mul_adde(kc::<V, false>(k, 20), v115);
        let v117 = v38.mul_adde(kc::<V, false>(k, 3), v116);
        let v118 = v46.mul_adde(kc::<V, false>(k, 21), v117);
        let v119 = v54.mul_adde(kc::<V, false>(k, 24), v118);
        let v120 = v7 * kc::<V, false>(k, 10);
        let v121 = v15.mul_adde(kc::<V, false>(k, 17), v120);
        let v122 = v23.mul_adde(kc::<V, false>(k, 19), v121);
        let v123 = v31.mul_adde(kc::<V, false>(k, 1), v122);
        let v124 = v39.mul_adde(kc::<V, false>(k, 5), v123);
        let v125 = v47.mul_adde(kc::<V, false>(k, 25), v124);
        let v126 = v55.mul_adde(kc::<V, false>(k, 23), v125);
        let v127 = v119 + v126;
        let v128 = v6.mul_adde(kc::<V, false>(k, 2), v57);
        let v129 = v14.mul_adde(kc::<V, false>(k, 21), v128);
        let v130 = v22.mul_adde(kc::<V, false>(k, 26), v129);
        let v131 = v30.mul_adde(kc::<V, false>(k, 9), v130);
        let v132 = v38.mul_adde(kc::<V, false>(k, 17), v131);
        let v133 = v46.mul_adde(kc::<V, false>(k, 16), v132);
        let v134 = v54.mul_adde(kc::<V, false>(k, 3), v133);
        let v135 = v7 * kc::<V, false>(k, 11);
        let v136 = v15.mul_adde(kc::<V, false>(k, 18), v135);
        let v137 = v23.mul_adde(kc::<V, false>(k, 0), v136);
        let v138 = v31.mul_adde(kc::<V, false>(k, 5), v137);
        let v139 = v39.mul_adde(kc::<V, false>(k, 22), v138);
        let v140 = v47.mul_adde(kc::<V, false>(k, 7), v139);
        let v141 = v55.mul_adde(kc::<V, false>(k, 12), v140);
        let v142 = v134 + v141;
        let v143 = v6.mul_adde(kc::<V, false>(k, 9), v57);
        let v144 = v14.mul_adde(kc::<V, false>(k, 14), v143);
        let v145 = v22.mul_adde(kc::<V, false>(k, 0), v144);
        let v146 = v30.mul_adde(kc::<V, false>(k, 6), v145);
        let v147 = v38.mul_adde(kc::<V, false>(k, 26), v146);
        let v148 = v46.mul_adde(kc::<V, false>(k, 10), v147);
        let v149 = v54.mul_adde(kc::<V, false>(k, 18), v148);
        let v150 = v7 * kc::<V, false>(k, 12);
        let v151 = v15.mul_adde(kc::<V, false>(k, 19), v150);
        let v152 = v23.mul_adde(kc::<V, false>(k, 3), v151);
        let v153 = v31.mul_adde(kc::<V, false>(k, 25), v152);
        let v154 = v39.mul_adde(kc::<V, false>(k, 7), v153);
        let v155 = v47.mul_adde(kc::<V, false>(k, 13), v154);
        let v156 = v55.mul_adde(kc::<V, false>(k, 16), v155);
        let v157 = v149 + v156;
        let v158 = v6.mul_adde(kc::<V, false>(k, 3), v57);
        let v159 = v14.mul_adde(kc::<V, false>(k, 22), v158);
        let v160 = v22.mul_adde(kc::<V, false>(k, 9), v159);
        let v161 = v30.mul_adde(kc::<V, false>(k, 18), v160);
        let v162 = v38.mul_adde(kc::<V, false>(k, 2), v161);
        let v163 = v46.mul_adde(kc::<V, false>(k, 25), v162);
        let v164 = v54.mul_adde(kc::<V, false>(k, 8), v163);
        let v165 = v7 * kc::<V, false>(k, 13);
        let v166 = v15.mul_adde(kc::<V, false>(k, 20), v165);
        let v167 = v23.mul_adde(kc::<V, false>(k, 6), v166);
        let v168 = v31.mul_adde(kc::<V, false>(k, 23), v167);
        let v169 = v39.mul_adde(kc::<V, false>(k, 12), v168);
        let v170 = v47.mul_adde(kc::<V, false>(k, 16), v169);
        let v171 = v55.mul_adde(kc::<V, false>(k, 5), v170);
        let v172 = v164 + v171;
        let v173 = v6.mul_adde(kc::<V, false>(k, 10), v57);
        let v174 = v14.mul_adde(kc::<V, false>(k, 19), v173);
        let v175 = v22.mul_adde(kc::<V, false>(k, 5), v174);
        let v176 = v30.mul_adde(kc::<V, false>(k, 23), v175);
        let v177 = v38.mul_adde(kc::<V, false>(k, 13), v176);
        let v178 = v46.mul_adde(kc::<V, false>(k, 0), v177);
        let v179 = v54.mul_adde(kc::<V, false>(k, 27), v178);
        let v180 = v7 * kc::<V, false>(k, 17);
        let v181 = v15.mul_adde(kc::<V, false>(k, 1), v180);
        let v182 = v23.mul_adde(kc::<V, false>(k, 25), v181);
        let v183 = v31.mul_adde(kc::<V, false>(k, 9), v182);
        let v184 = v39.mul_adde(kc::<V, false>(k, 15), v183);
        let v185 = v47.mul_adde(kc::<V, false>(k, 4), v184);
        let v186 = v55.mul_adde(kc::<V, false>(k, 26), v185);
        let v187 = v179 + v186;
        let v188 = v6.mul_adde(kc::<V, false>(k, 4), v57);
        let v189 = v14.mul_adde(kc::<V, false>(k, 23), v188);
        let v190 = v22.mul_adde(kc::<V, false>(k, 17), v189);
        let v191 = v30.mul_adde(kc::<V, false>(k, 2), v190);
        let v192 = v38.mul_adde(kc::<V, false>(k, 24), v191);
        let v193 = v46.mul_adde(kc::<V, false>(k, 12), v192);
        let v194 = v54.mul_adde(kc::<V, false>(k, 0), v193);
        let v195 = v7 * kc::<V, false>(k, 14);
        let v196 = v15.mul_adde(kc::<V, false>(k, 3), v195);
        let v197 = v23.mul_adde(kc::<V, false>(k, 26), v196);
        let v198 = v31.mul_adde(kc::<V, false>(k, 13), v197);
        let v199 = v39.mul_adde(kc::<V, false>(k, 1), v198);
        let v200 = v47.mul_adde(kc::<V, false>(k, 22), v199);
        let v201 = v55.mul_adde(kc::<V, false>(k, 11), v200);
        let v202 = v194 + v201;
        let v203 = v6.mul_adde(kc::<V, false>(k, 11), v57);
        let v204 = v14.mul_adde(kc::<V, false>(k, 0), v203);
        let v205 = v22.mul_adde(kc::<V, false>(k, 22), v204);
        let v206 = v30.mul_adde(kc::<V, false>(k, 12), v205);
        let v207 = v38.mul_adde(kc::<V, false>(k, 1), v206);
        let v208 = v46.mul_adde(kc::<V, false>(k, 24), v207);
        let v209 = v54.mul_adde(kc::<V, false>(k, 13), v208);
        let v210 = v7 * kc::<V, false>(k, 18);
        let v211 = v15.mul_adde(kc::<V, false>(k, 5), v210);
        let v212 = v23.mul_adde(kc::<V, false>(k, 7), v211);
        let v213 = v31.mul_adde(kc::<V, false>(k, 15), v212);
        let v214 = v39.mul_adde(kc::<V, false>(k, 6), v213);
        let v215 = v47.mul_adde(kc::<V, false>(k, 8), v214);
        let v216 = v55.mul_adde(kc::<V, false>(k, 19), v215);
        let v217 = v209 + v216;
        let v218 = v6.mul_adde(kc::<V, false>(k, 5), v57);
        let v219 = v14.mul_adde(kc::<V, false>(k, 8), v218);
        let v220 = v22.mul_adde(kc::<V, false>(k, 16), v219);
        let v221 = v30.mul_adde(kc::<V, false>(k, 25), v220);
        let v222 = v38.mul_adde(kc::<V, false>(k, 12), v221);
        let v223 = v46.mul_adde(kc::<V, false>(k, 2), v222);
        let v224 = v54.mul_adde(kc::<V, false>(k, 23), v223);
        let v225 = v7 * kc::<V, false>(k, 15);
        let v226 = v15.mul_adde(kc::<V, false>(k, 21), v225);
        let v227 = v23.mul_adde(kc::<V, false>(k, 10), v226);
        let v228 = v31.mul_adde(kc::<V, false>(k, 0), v227);
        let v229 = v39.mul_adde(kc::<V, false>(k, 24), v228);
        let v230 = v47.mul_adde(kc::<V, false>(k, 17), v229);
        let v231 = v55.mul_adde(kc::<V, false>(k, 4), v230);
        let v232 = v224 + v231;
        let v233 = v6.mul_adde(kc::<V, false>(k, 12), v57);
        let v234 = v14.mul_adde(kc::<V, false>(k, 3), v233);
        let v235 = v22.mul_adde(kc::<V, false>(k, 7), v234);
        let v236 = v30.mul_adde(kc::<V, false>(k, 16), v235);
        let v237 = v38.mul_adde(kc::<V, false>(k, 22), v236);
        let v238 = v46.mul_adde(kc::<V, false>(k, 17), v237);
        let v239 = v54.mul_adde(kc::<V, false>(k, 5), v238);
        let v240 = v7 * kc::<V, false>(k, 19);
        let v241 = v15.mul_adde(kc::<V, false>(k, 25), v240);
        let v242 = v23.mul_adde(kc::<V, false>(k, 13), v241);
        let v243 = v31.mul_adde(kc::<V, false>(k, 4), v242);
        let v244 = v39.mul_adde(kc::<V, false>(k, 8), v243);
        let v245 = v47.mul_adde(kc::<V, false>(k, 20), v244);
        let v246 = v55.mul_adde(kc::<V, false>(k, 24), v245);
        let v247 = v239 + v246;
        let v248 = v6.mul_adde(kc::<V, false>(k, 6), v57);
        let v249 = v14.mul_adde(kc::<V, false>(k, 11), v248);
        let v250 = v22.mul_adde(kc::<V, false>(k, 3), v249);
        let v251 = v30.mul_adde(kc::<V, false>(k, 8), v250);
        let v252 = v38.mul_adde(kc::<V, false>(k, 0), v251);
        let v253 = v46.mul_adde(kc::<V, false>(k, 23), v252);
        let v254 = v54.mul_adde(kc::<V, false>(k, 19), v253);
        let v255 = v7 * kc::<V, false>(k, 16);
        let v256 = v15.mul_adde(kc::<V, false>(k, 24), v255);
        let v257 = v23.mul_adde(kc::<V, false>(k, 18), v256);
        let v258 = v31.mul_adde(kc::<V, false>(k, 27), v257);
        let v259 = v39.mul_adde(kc::<V, false>(k, 13), v258);
        let v260 = v47.mul_adde(kc::<V, false>(k, 5), v259);
        let v261 = v55.mul_adde(kc::<V, false>(k, 10), v260);
        let v262 = v254 + v261;
        let v263 = v6.mul_adde(kc::<V, false>(k, 13), v57);
        let v264 = v14.mul_adde(kc::<V, false>(k, 6), v263);
        let v265 = v22.mul_adde(kc::<V, false>(k, 12), v264);
        let v266 = v30.mul_adde(kc::<V, false>(k, 5), v265);
        let v267 = v38.mul_adde(kc::<V, false>(k, 11), v266);
        let v268 = v46.mul_adde(kc::<V, false>(k, 4), v267);
        let v269 = v54.mul_adde(kc::<V, false>(k, 10), v268);
        let v270 = v7 * kc::<V, false>(k, 20);
        let v271 = v15.mul_adde(kc::<V, false>(k, 23), v270);
        let v272 = v23.mul_adde(kc::<V, false>(k, 16), v271);
        let v273 = v31.mul_adde(kc::<V, false>(k, 26), v272);
        let v274 = v39.mul_adde(kc::<V, false>(k, 19), v273);
        let v275 = v47.mul_adde(kc::<V, false>(k, 24), v274);
        let v276 = v55.mul_adde(kc::<V, false>(k, 15), v275);
        let v277 = v269 + v276;
        let v278 = lo2(v82, v97);
        let v279 = hi2(v82, v97);
        let v280 = v278 + v279;
        v280.store_unaligned(y.add(2));
        let v282 = v278 - v279;
        let v283 = rev2(v282);
        v283.store_unaligned(y.add(54));
        let v285 = lo2(v112, v127);
        let v286 = hi2(v112, v127);
        let v287 = v285 + v286;
        v287.store_unaligned(y.add(6));
        let v289 = v285 - v286;
        let v290 = rev2(v289);
        v290.store_unaligned(y.add(50));
        let v292 = lo2(v142, v157);
        let v293 = hi2(v142, v157);
        let v294 = v292 + v293;
        v294.store_unaligned(y.add(10));
        let v296 = v292 - v293;
        let v297 = rev2(v296);
        v297.store_unaligned(y.add(46));
        let v299 = lo2(v172, v187);
        let v300 = hi2(v172, v187);
        let v301 = v299 + v300;
        v301.store_unaligned(y.add(14));
        let v303 = v299 - v300;
        let v304 = rev2(v303);
        v304.store_unaligned(y.add(42));
        let v306 = lo2(v202, v217);
        let v307 = hi2(v202, v217);
        let v308 = v306 + v307;
        v308.store_unaligned(y.add(18));
        let v310 = v306 - v307;
        let v311 = rev2(v310);
        v311.store_unaligned(y.add(38));
        let v313 = lo2(v232, v247);
        let v314 = hi2(v232, v247);
        let v315 = v313 + v314;
        v315.store_unaligned(y.add(22));
        let v317 = v313 - v314;
        let v318 = rev2(v317);
        v318.store_unaligned(y.add(34));
        let v320 = lo2(v262, v277);
        let v321 = hi2(v262, v277);
        let v322 = v320 + v321;
        v322.store_unaligned(y.add(26));
        let v324 = v320 - v321;
        let v325 = rev2(v324);
        v325.store_unaligned(y.add(30));
    }
}

/// `N = 29`, 4 complexes per register: 177 ops, 98 constants.
///
/// # Safety
///
/// `x` and `y` each hold `2 * 29` scalars and are equal or disjoint, and `k` holds
/// [`pair_table`]`(29, 4)` (see [`build_pair_table`]).
#[inline(always)]
unsafe fn quad29<V: Packed + BlockVector>(x: *const V::Element, y: *mut V::Element, k: *const V::Element) {
    unsafe {
        let v0 = bc2::<V>(x.add(2));
        let v1 = bc2::<V>(x.add(54));
        let v2 = swp(v1);
        let v3 = v0 + v2;
        let v4 = v0 - v2;
        let v5 = swap_re_im(v4);
        let v6 = unlo(v3, v5);
        let v7 = unhi(v3, v5);
        let v8 = bc2::<V>(x.add(6));
        let v9 = bc2::<V>(x.add(50));
        let v10 = swp(v9);
        let v11 = v8 + v10;
        let v12 = v8 - v10;
        let v13 = swap_re_im(v12);
        let v14 = unlo(v11, v13);
        let v15 = unhi(v11, v13);
        let v16 = bc2::<V>(x.add(10));
        let v17 = bc2::<V>(x.add(46));
        let v18 = swp(v17);
        let v19 = v16 + v18;
        let v20 = v16 - v18;
        let v21 = swap_re_im(v20);
        let v22 = unlo(v19, v21);
        let v23 = unhi(v19, v21);
        let v24 = bc2::<V>(x.add(14));
        let v25 = bc2::<V>(x.add(42));
        let v26 = swp(v25);
        let v27 = v24 + v26;
        let v28 = v24 - v26;
        let v29 = swap_re_im(v28);
        let v30 = unlo(v27, v29);
        let v31 = unhi(v27, v29);
        let v32 = bc2::<V>(x.add(18));
        let v33 = bc2::<V>(x.add(38));
        let v34 = swp(v33);
        let v35 = v32 + v34;
        let v36 = v32 - v34;
        let v37 = swap_re_im(v36);
        let v38 = unlo(v35, v37);
        let v39 = unhi(v35, v37);
        let v40 = bc2::<V>(x.add(22));
        let v41 = bc2::<V>(x.add(34));
        let v42 = swp(v41);
        let v43 = v40 + v42;
        let v44 = v40 - v42;
        let v45 = swap_re_im(v44);
        let v46 = unlo(v43, v45);
        let v47 = unhi(v43, v45);
        let v48 = bc2::<V>(x.add(26));
        let v49 = bc2::<V>(x.add(30));
        let v50 = swp(v49);
        let v51 = v48 + v50;
        let v52 = v48 - v50;
        let v53 = swap_re_im(v52);
        let v54 = unlo(v51, v53);
        let v55 = unhi(v51, v53);
        let v56 = bc2::<V>(x.add(0));
        let v57 = bodd(v56, V::ZERO);
        let v58 = v3 + v11;
        let v59 = v58 + v19;
        let v60 = v59 + v27;
        let v61 = v60 + v35;
        let v62 = v61 + v43;
        let v63 = v62 + v51;
        let v64 = swp(v63);
        let v65 = v63 + v64;
        let v66 = v57 + v65;
        store1(v66, y.add(0));
        let v68 = v6.mul_adde(kc::<V, false>(k, 0), v57);
        let v69 = v14.mul_adde(kc::<V, false>(k, 1), v68);
        let v70 = v22.mul_adde(kc::<V, false>(k, 2), v69);
        let v71 = v30.mul_adde(kc::<V, false>(k, 3), v70);
        let v72 = v38.mul_adde(kc::<V, false>(k, 4), v71);
        let v73 = v46.mul_adde(kc::<V, false>(k, 5), v72);
        let v74 = v54.mul_adde(kc::<V, false>(k, 6), v73);
        let v75 = v7 * kc::<V, false>(k, 7);
        let v76 = v15.mul_adde(kc::<V, false>(k, 8), v75);
        let v77 = v23.mul_adde(kc::<V, false>(k, 9), v76);
        let v78 = v31.mul_adde(kc::<V, false>(k, 10), v77);
        let v79 = v39.mul_adde(kc::<V, false>(k, 11), v78);
        let v80 = v47.mul_adde(kc::<V, false>(k, 12), v79);
        let v81 = v55.mul_adde(kc::<V, false>(k, 13), v80);
        let v82 = v74 + v81;
        let v83 = v6.mul_adde(kc::<V, false>(k, 14), v57);
        let v84 = v14.mul_adde(kc::<V, false>(k, 15), v83);
        let v85 = v22.mul_adde(kc::<V, false>(k, 16), v84);
        let v86 = v30.mul_adde(kc::<V, false>(k, 17), v85);
        let v87 = v38.mul_adde(kc::<V, false>(k, 18), v86);
        let v88 = v46.mul_adde(kc::<V, false>(k, 19), v87);
        let v89 = v54.mul_adde(kc::<V, false>(k, 20), v88);
        let v90 = v7 * kc::<V, false>(k, 21);
        let v91 = v15.mul_adde(kc::<V, false>(k, 22), v90);
        let v92 = v23.mul_adde(kc::<V, false>(k, 23), v91);
        let v93 = v31.mul_adde(kc::<V, false>(k, 24), v92);
        let v94 = v39.mul_adde(kc::<V, false>(k, 25), v93);
        let v95 = v47.mul_adde(kc::<V, false>(k, 26), v94);
        let v96 = v55.mul_adde(kc::<V, false>(k, 27), v95);
        let v97 = v89 + v96;
        let v98 = unlo(v82, v97);
        let v99 = unhi(v82, v97);
        let v100 = v98 + v99;
        v100.store_unaligned(y.add(2));
        let v102 = v98 - v99;
        let v103 = rev4(v102);
        v103.store_unaligned(y.add(50));
        let v105 = v6.mul_adde(kc::<V, false>(k, 28), v57);
        let v106 = v14.mul_adde(kc::<V, false>(k, 29), v105);
        let v107 = v22.mul_adde(kc::<V, false>(k, 30), v106);
        let v108 = v30.mul_adde(kc::<V, false>(k, 31), v107);
        let v109 = v38.mul_adde(kc::<V, false>(k, 32), v108);
        let v110 = v46.mul_adde(kc::<V, false>(k, 33), v109);
        let v111 = v54.mul_adde(kc::<V, false>(k, 34), v110);
        let v112 = v7 * kc::<V, false>(k, 35);
        let v113 = v15.mul_adde(kc::<V, false>(k, 36), v112);
        let v114 = v23.mul_adde(kc::<V, false>(k, 37), v113);
        let v115 = v31.mul_adde(kc::<V, false>(k, 38), v114);
        let v116 = v39.mul_adde(kc::<V, false>(k, 39), v115);
        let v117 = v47.mul_adde(kc::<V, false>(k, 40), v116);
        let v118 = v55.mul_adde(kc::<V, false>(k, 41), v117);
        let v119 = v111 + v118;
        let v120 = v6.mul_adde(kc::<V, false>(k, 42), v57);
        let v121 = v14.mul_adde(kc::<V, false>(k, 43), v120);
        let v122 = v22.mul_adde(kc::<V, false>(k, 44), v121);
        let v123 = v30.mul_adde(kc::<V, false>(k, 45), v122);
        let v124 = v38.mul_adde(kc::<V, false>(k, 46), v123);
        let v125 = v46.mul_adde(kc::<V, false>(k, 47), v124);
        let v126 = v54.mul_adde(kc::<V, false>(k, 48), v125);
        let v127 = v7 * kc::<V, false>(k, 49);
        let v128 = v15.mul_adde(kc::<V, false>(k, 50), v127);
        let v129 = v23.mul_adde(kc::<V, false>(k, 51), v128);
        let v130 = v31.mul_adde(kc::<V, false>(k, 52), v129);
        let v131 = v39.mul_adde(kc::<V, false>(k, 53), v130);
        let v132 = v47.mul_adde(kc::<V, false>(k, 54), v131);
        let v133 = v55.mul_adde(kc::<V, false>(k, 55), v132);
        let v134 = v126 + v133;
        let v135 = unlo(v119, v134);
        let v136 = unhi(v119, v134);
        let v137 = v135 + v136;
        v137.store_unaligned(y.add(10));
        let v139 = v135 - v136;
        let v140 = rev4(v139);
        v140.store_unaligned(y.add(42));
        let v142 = v6.mul_adde(kc::<V, false>(k, 56), v57);
        let v143 = v14.mul_adde(kc::<V, false>(k, 57), v142);
        let v144 = v22.mul_adde(kc::<V, false>(k, 58), v143);
        let v145 = v30.mul_adde(kc::<V, false>(k, 59), v144);
        let v146 = v38.mul_adde(kc::<V, false>(k, 60), v145);
        let v147 = v46.mul_adde(kc::<V, false>(k, 61), v146);
        let v148 = v54.mul_adde(kc::<V, false>(k, 62), v147);
        let v149 = v7 * kc::<V, false>(k, 63);
        let v150 = v15.mul_adde(kc::<V, false>(k, 64), v149);
        let v151 = v23.mul_adde(kc::<V, false>(k, 65), v150);
        let v152 = v31.mul_adde(kc::<V, false>(k, 66), v151);
        let v153 = v39.mul_adde(kc::<V, false>(k, 67), v152);
        let v154 = v47.mul_adde(kc::<V, false>(k, 68), v153);
        let v155 = v55.mul_adde(kc::<V, false>(k, 69), v154);
        let v156 = v148 + v155;
        let v157 = v6.mul_adde(kc::<V, false>(k, 70), v57);
        let v158 = v14.mul_adde(kc::<V, false>(k, 71), v157);
        let v159 = v22.mul_adde(kc::<V, false>(k, 72), v158);
        let v160 = v30.mul_adde(kc::<V, false>(k, 73), v159);
        let v161 = v38.mul_adde(kc::<V, false>(k, 74), v160);
        let v162 = v46.mul_adde(kc::<V, false>(k, 75), v161);
        let v163 = v54.mul_adde(kc::<V, false>(k, 76), v162);
        let v164 = v7 * kc::<V, false>(k, 77);
        let v165 = v15.mul_adde(kc::<V, false>(k, 78), v164);
        let v166 = v23.mul_adde(kc::<V, false>(k, 79), v165);
        let v167 = v31.mul_adde(kc::<V, false>(k, 80), v166);
        let v168 = v39.mul_adde(kc::<V, false>(k, 81), v167);
        let v169 = v47.mul_adde(kc::<V, false>(k, 82), v168);
        let v170 = v55.mul_adde(kc::<V, false>(k, 83), v169);
        let v171 = v163 + v170;
        let v172 = unlo(v156, v171);
        let v173 = unhi(v156, v171);
        let v174 = v172 + v173;
        v174.store_unaligned(y.add(18));
        let v176 = v172 - v173;
        let v177 = rev4(v176);
        v177.store_unaligned(y.add(34));
        let v179 = v6.mul_adde(kc::<V, false>(k, 84), v57);
        let v180 = v14.mul_adde(kc::<V, false>(k, 85), v179);
        let v181 = v22.mul_adde(kc::<V, false>(k, 86), v180);
        let v182 = v30.mul_adde(kc::<V, false>(k, 87), v181);
        let v183 = v38.mul_adde(kc::<V, false>(k, 88), v182);
        let v184 = v46.mul_adde(kc::<V, false>(k, 89), v183);
        let v185 = v54.mul_adde(kc::<V, false>(k, 90), v184);
        let v186 = v7 * kc::<V, false>(k, 91);
        let v187 = v15.mul_adde(kc::<V, false>(k, 92), v186);
        let v188 = v23.mul_adde(kc::<V, false>(k, 93), v187);
        let v189 = v31.mul_adde(kc::<V, false>(k, 94), v188);
        let v190 = v39.mul_adde(kc::<V, false>(k, 95), v189);
        let v191 = v47.mul_adde(kc::<V, false>(k, 96), v190);
        let v192 = v55.mul_adde(kc::<V, false>(k, 97), v191);
        let v193 = v185 + v192;
        let v194 = swp(v193);
        let v195 = v193 + v194;
        let v196 = v194 - v193;
        let v197 = bodd(v195, v196);
        let v198 = p0231(v197);
        store_half::<V, false>(v198, y.add(26));
        store_half::<V, true>(v198, y.add(30));
    }
}

/// `N = 29`, 8 complexes per register: 122 ops, 56 constants.
///
/// # Safety
///
/// `x` and `y` each hold `2 * 29` scalars and are equal or disjoint, and `k` holds
/// [`pair_table`]`(29, 8)` (see [`build_pair_table`]).
#[inline(always)]
unsafe fn oct29<V: Packed + BlockVector>(x: *const V::Element, y: *mut V::Element, k: *const V::Element) {
    unsafe {
        let v0 = bc2::<V>(x.add(2));
        let v1 = bc2::<V>(x.add(54));
        let v2 = swp(v1);
        let v3 = v0 + v2;
        let v4 = v0 - v2;
        let v5 = swap_re_im(v4);
        let v6 = unlo(v3, v5);
        let v7 = unhi(v3, v5);
        let v8 = bc2::<V>(x.add(6));
        let v9 = bc2::<V>(x.add(50));
        let v10 = swp(v9);
        let v11 = v8 + v10;
        let v12 = v8 - v10;
        let v13 = swap_re_im(v12);
        let v14 = unlo(v11, v13);
        let v15 = unhi(v11, v13);
        let v16 = bc2::<V>(x.add(10));
        let v17 = bc2::<V>(x.add(46));
        let v18 = swp(v17);
        let v19 = v16 + v18;
        let v20 = v16 - v18;
        let v21 = swap_re_im(v20);
        let v22 = unlo(v19, v21);
        let v23 = unhi(v19, v21);
        let v24 = bc2::<V>(x.add(14));
        let v25 = bc2::<V>(x.add(42));
        let v26 = swp(v25);
        let v27 = v24 + v26;
        let v28 = v24 - v26;
        let v29 = swap_re_im(v28);
        let v30 = unlo(v27, v29);
        let v31 = unhi(v27, v29);
        let v32 = bc2::<V>(x.add(18));
        let v33 = bc2::<V>(x.add(38));
        let v34 = swp(v33);
        let v35 = v32 + v34;
        let v36 = v32 - v34;
        let v37 = swap_re_im(v36);
        let v38 = unlo(v35, v37);
        let v39 = unhi(v35, v37);
        let v40 = bc2::<V>(x.add(22));
        let v41 = bc2::<V>(x.add(34));
        let v42 = swp(v41);
        let v43 = v40 + v42;
        let v44 = v40 - v42;
        let v45 = swap_re_im(v44);
        let v46 = unlo(v43, v45);
        let v47 = unhi(v43, v45);
        let v48 = bc2::<V>(x.add(26));
        let v49 = bc2::<V>(x.add(30));
        let v50 = swp(v49);
        let v51 = v48 + v50;
        let v52 = v48 - v50;
        let v53 = swap_re_im(v52);
        let v54 = unlo(v51, v53);
        let v55 = unhi(v51, v53);
        let v56 = bc2::<V>(x.add(0));
        let v57 = bodd(v56, V::ZERO);
        let v58 = v3 + v11;
        let v59 = v58 + v19;
        let v60 = v59 + v27;
        let v61 = v60 + v35;
        let v62 = v61 + v43;
        let v63 = v62 + v51;
        let v64 = swp(v63);
        let v65 = v63 + v64;
        let v66 = v57 + v65;
        store1(v66, y.add(0));
        let v68 = v6.mul_adde(kc::<V, false>(k, 0), v57);
        let v69 = v14.mul_adde(kc::<V, false>(k, 1), v68);
        let v70 = v22.mul_adde(kc::<V, false>(k, 2), v69);
        let v71 = v30.mul_adde(kc::<V, false>(k, 3), v70);
        let v72 = v38.mul_adde(kc::<V, false>(k, 4), v71);
        let v73 = v46.mul_adde(kc::<V, false>(k, 5), v72);
        let v74 = v54.mul_adde(kc::<V, false>(k, 6), v73);
        let v75 = v7 * kc::<V, false>(k, 7);
        let v76 = v15.mul_adde(kc::<V, false>(k, 8), v75);
        let v77 = v23.mul_adde(kc::<V, false>(k, 9), v76);
        let v78 = v31.mul_adde(kc::<V, false>(k, 10), v77);
        let v79 = v39.mul_adde(kc::<V, false>(k, 11), v78);
        let v80 = v47.mul_adde(kc::<V, false>(k, 12), v79);
        let v81 = v55.mul_adde(kc::<V, false>(k, 13), v80);
        let v82 = v74 + v81;
        let v83 = v6.mul_adde(kc::<V, false>(k, 14), v57);
        let v84 = v14.mul_adde(kc::<V, false>(k, 15), v83);
        let v85 = v22.mul_adde(kc::<V, false>(k, 16), v84);
        let v86 = v30.mul_adde(kc::<V, false>(k, 17), v85);
        let v87 = v38.mul_adde(kc::<V, false>(k, 18), v86);
        let v88 = v46.mul_adde(kc::<V, false>(k, 19), v87);
        let v89 = v54.mul_adde(kc::<V, false>(k, 20), v88);
        let v90 = v7 * kc::<V, false>(k, 21);
        let v91 = v15.mul_adde(kc::<V, false>(k, 22), v90);
        let v92 = v23.mul_adde(kc::<V, false>(k, 23), v91);
        let v93 = v31.mul_adde(kc::<V, false>(k, 24), v92);
        let v94 = v39.mul_adde(kc::<V, false>(k, 25), v93);
        let v95 = v47.mul_adde(kc::<V, false>(k, 26), v94);
        let v96 = v55.mul_adde(kc::<V, false>(k, 27), v95);
        let v97 = v89 + v96;
        let v98 = unlo(v82, v97);
        let v99 = unhi(v82, v97);
        let v100 = v98 + v99;
        v100.store_unaligned(y.add(2));
        let v102 = v98 - v99;
        let v103 = rev8(v102);
        v103.store_unaligned(y.add(42));
        let v105 = v6.mul_adde(kc::<V, false>(k, 28), v57);
        let v106 = v14.mul_adde(kc::<V, false>(k, 29), v105);
        let v107 = v22.mul_adde(kc::<V, false>(k, 30), v106);
        let v108 = v30.mul_adde(kc::<V, false>(k, 31), v107);
        let v109 = v38.mul_adde(kc::<V, false>(k, 32), v108);
        let v110 = v46.mul_adde(kc::<V, false>(k, 33), v109);
        let v111 = v54.mul_adde(kc::<V, false>(k, 34), v110);
        let v112 = v7 * kc::<V, false>(k, 35);
        let v113 = v15.mul_adde(kc::<V, false>(k, 36), v112);
        let v114 = v23.mul_adde(kc::<V, false>(k, 37), v113);
        let v115 = v31.mul_adde(kc::<V, false>(k, 38), v114);
        let v116 = v39.mul_adde(kc::<V, false>(k, 39), v115);
        let v117 = v47.mul_adde(kc::<V, false>(k, 40), v116);
        let v118 = v55.mul_adde(kc::<V, false>(k, 41), v117);
        let v119 = v111 + v118;
        let v120 = v6.mul_adde(kc::<V, false>(k, 42), v57);
        let v121 = v14.mul_adde(kc::<V, false>(k, 43), v120);
        let v122 = v22.mul_adde(kc::<V, false>(k, 44), v121);
        let v123 = v30.mul_adde(kc::<V, false>(k, 45), v122);
        let v124 = v38.mul_adde(kc::<V, false>(k, 46), v123);
        let v125 = v46.mul_adde(kc::<V, false>(k, 47), v124);
        let v126 = v54.mul_adde(kc::<V, false>(k, 48), v125);
        let v127 = v7 * kc::<V, false>(k, 49);
        let v128 = v15.mul_adde(kc::<V, false>(k, 50), v127);
        let v129 = v23.mul_adde(kc::<V, false>(k, 51), v128);
        let v130 = v31.mul_adde(kc::<V, false>(k, 52), v129);
        let v131 = v39.mul_adde(kc::<V, false>(k, 53), v130);
        let v132 = v47.mul_adde(kc::<V, false>(k, 54), v131);
        let v133 = v55.mul_adde(kc::<V, false>(k, 55), v132);
        let v134 = v126 + v133;
        let v135 = unlo(v119, v134);
        let v136 = unhi(v119, v134);
        let v137 = v135 + v136;
        v137.store_unaligned(y.add(18));
        let v139 = v135 - v136;
        let v140 = rev8(v139);
        v140.store_unaligned(y.add(26));
    }
}

/// `N = 31`, 2 complexes per register: 337 ops, 30 constants.
///
/// # Safety
///
/// `x` and `y` each hold `2 * 31` scalars and are equal or disjoint, and `k` holds
/// [`pair_table`]`(31, 2)` (see [`build_pair_table`]).
#[inline(always)]
unsafe fn pair31<V: Packed>(x: *const V::Element, y: *mut V::Element, k: *const V::Element) {
    unsafe {
        let v0 = V::load_unaligned(x.add(2));
        let v1 = V::load_unaligned(x.add(58));
        let v2 = rev2(v1);
        let v3 = v0 + v2;
        let v4 = v0 - v2;
        let v5 = swap_re_im(v4);
        let v6 = lo2(v3, v5);
        let v7 = hi2(v3, v5);
        let v8 = V::load_unaligned(x.add(6));
        let v9 = V::load_unaligned(x.add(54));
        let v10 = rev2(v9);
        let v11 = v8 + v10;
        let v12 = v8 - v10;
        let v13 = swap_re_im(v12);
        let v14 = lo2(v11, v13);
        let v15 = hi2(v11, v13);
        let v16 = V::load_unaligned(x.add(10));
        let v17 = V::load_unaligned(x.add(50));
        let v18 = rev2(v17);
        let v19 = v16 + v18;
        let v20 = v16 - v18;
        let v21 = swap_re_im(v20);
        let v22 = lo2(v19, v21);
        let v23 = hi2(v19, v21);
        let v24 = V::load_unaligned(x.add(14));
        let v25 = V::load_unaligned(x.add(46));
        let v26 = rev2(v25);
        let v27 = v24 + v26;
        let v28 = v24 - v26;
        let v29 = swap_re_im(v28);
        let v30 = lo2(v27, v29);
        let v31 = hi2(v27, v29);
        let v32 = V::load_unaligned(x.add(18));
        let v33 = V::load_unaligned(x.add(42));
        let v34 = rev2(v33);
        let v35 = v32 + v34;
        let v36 = v32 - v34;
        let v37 = swap_re_im(v36);
        let v38 = lo2(v35, v37);
        let v39 = hi2(v35, v37);
        let v40 = V::load_unaligned(x.add(22));
        let v41 = V::load_unaligned(x.add(38));
        let v42 = rev2(v41);
        let v43 = v40 + v42;
        let v44 = v40 - v42;
        let v45 = swap_re_im(v44);
        let v46 = lo2(v43, v45);
        let v47 = hi2(v43, v45);
        let v48 = V::load_unaligned(x.add(26));
        let v49 = V::load_unaligned(x.add(34));
        let v50 = rev2(v49);
        let v51 = v48 + v50;
        let v52 = v48 - v50;
        let v53 = swap_re_im(v52);
        let v54 = lo2(v51, v53);
        let v55 = hi2(v51, v53);
        let v56 = V::load_unaligned(x.add(30));
        let v57 = rev2(v56);
        let v58 = v56 + v57;
        let v59 = v56 - v57;
        let v60 = swap_re_im(v59);
        let v61 = blend2(v58, v60);
        let v62 = V::load_unaligned(x.add(0));
        let v63 = blend2(v62, V::ZERO);
        let v64 = v3 + v11;
        let v65 = v64 + v19;
        let v66 = v65 + v27;
        let v67 = v66 + v35;
        let v68 = v67 + v43;
        let v69 = v68 + v51;
        let v70 = rev2(v69);
        let v71 = v69 + v70;
        let v72 = v71 + v58;
        let v73 = v62 + v72;
        store1(v73, y.add(0));
        let v75 = v6.mul_adde(kc::<V, false>(k, 0), v63);
        let v76 = v14.mul_adde(kc::<V, false>(k, 1), v75);
        let v77 = v22.mul_adde(kc::<V, false>(k, 2), v76);
        let v78 = v30.mul_adde(kc::<V, false>(k, 3), v77);
        let v79 = v38.mul_adde(kc::<V, false>(k, 4), v78);
        let v80 = v46.mul_adde(kc::<V, false>(k, 5), v79);
        let v81 = v54.mul_adde(kc::<V, false>(k, 6), v80);
        let v82 = v61.mul_adde(kc::<V, false>(k, 7), v81);
        let v83 = v7 * kc::<V, false>(k, 8);
        let v84 = v15.mul_adde(kc::<V, false>(k, 9), v83);
        let v85 = v23.mul_adde(kc::<V, false>(k, 10), v84);
        let v86 = v31.mul_adde(kc::<V, false>(k, 11), v85);
        let v87 = v39.mul_adde(kc::<V, false>(k, 12), v86);
        let v88 = v47.mul_adde(kc::<V, false>(k, 13), v87);
        let v89 = v55.mul_adde(kc::<V, false>(k, 14), v88);
        let v90 = v82 + v89;
        let v91 = v6.mul_adde(kc::<V, false>(k, 8), v63);
        let v92 = v14.mul_adde(kc::<V, false>(k, 10), v91);
        let v93 = v22.mul_adde(kc::<V, false>(k, 12), v92);
        let v94 = v30.mul_adde(kc::<V, false>(k, 14), v93);
        let v95 = v38.mul_adde(kc::<V, false>(k, 15), v94);
        let v96 = v46.mul_adde(kc::<V, false>(k, 16), v95);
        let v97 = v54.mul_adde(kc::<V, false>(k, 17), v96);
        let v98 = v61.mul_adde(kc::<V, false>(k, 0), v97);
        let v99 = v7 * kc::<V, false>(k, 9);
        let v100 = v15.mul_adde(kc::<V, false>(k, 11), v99);
        let v101 = v23.mul_adde(kc::<V, false>(k, 13), v100);
        let v102 = v31.mul_adde(kc::<V, false>(k, 7), v101);
        let v103 = v39.mul_adde(kc::<V, false>(k, 18), v102);
        let v104 = v47.mul_adde(kc::<V, false>(k, 19), v103);
        let v105 = v55.mul_adde(kc::<V, false>(k, 20), v104);
        let v106 = v98 + v105;
        let v107 = v6.mul_adde(kc::<V, false>(k, 1), v63);
        let v108 = v14.mul_adde(kc::<V, false>(k, 4), v107);
        let v109 = v22.mul_adde(kc::<V, false>(k, 21), v108);
        let v110 = v30.mul_adde(kc::<V, false>(k, 22), v109);
        let v111 = v38.mul_adde(kc::<V, false>(k, 23), v110);
        let v112 = v46.mul_adde(kc::<V, false>(k, 8), v111);
        let v113 = v54.mul_adde(kc::<V, false>(k, 11), v112);
        let v114 = v61.mul_adde(kc::<V, false>(k, 24), v113);
        let v115 = v7 * kc::<V, false>(k, 10);
        let v116 = v15.mul_adde(kc::<V, false>(k, 13), v115);
        let v117 = v23.mul_adde(kc::<V, false>(k, 15), v116);
        let v118 = v31.mul_adde(kc::<V, false>(k, 19), v117);
        let v119 = v39.mul_adde(kc::<V, false>(k, 25), v118);
        let v120 = v47.mul_adde(kc::<V, false>(k, 2), v119);
        let v121 = v55.mul_adde(kc::<V, false>(k, 5), v120);
        let v122 = v114 + v121;
        let v123 = v6.mul_adde(kc::<V, false>(k, 9), v63);
        let v124 = v14.mul_adde(kc::<V, false>(k, 13), v123);
        let v125 = v22.mul_adde(kc::<V, false>(k, 18), v124);
        let v126 = v30.mul_adde(kc::<V, false>(k, 20), v125);
        let v127 = v38.mul_adde(kc::<V, false>(k, 2), v126);
        let v128 = v46.mul_adde(kc::<V, false>(k, 6), v127);
        let v129 = v54.mul_adde(kc::<V, false>(k, 22), v128);
        let v130 = v61.mul_adde(kc::<V, false>(k, 8), v129);
        let v131 = v7 * kc::<V, false>(k, 11);
        let v132 = v15.mul_adde(kc::<V, false>(k, 7), v131);
        let v133 = v23.mul_adde(kc::<V, false>(k, 19), v132);
        let v134 = v31.mul_adde(kc::<V, false>(k, 0), v133);
        let v135 = v39.mul_adde(kc::<V, false>(k, 4), v134);
        let v136 = v47.mul_adde(kc::<V, false>(k, 24), v135);
        let v137 = v55.mul_adde(kc::<V, false>(k, 26), v136);
        let v138 = v130 + v137;
        let v139 = v6.mul_adde(kc::<V, false>(k, 2), v63);
        let v140 = v14.mul_adde(kc::<V, false>(k, 21), v139);
        let v141 = v22.mul_adde(kc::<V, false>(k, 26), v140);
        let v142 = v30.mul_adde(kc::<V, false>(k, 9), v141);
        let v143 = v38.mul_adde(kc::<V, false>(k, 14), v142);
        let v144 = v46.mul_adde(kc::<V, false>(k, 19), v143);
        let v145 = v54.mul_adde(kc::<V, false>(k, 1), v144);
        let v146 = v61.mul_adde(kc::<V, false>(k, 15), v145);
        let v147 = v7 * kc::<V, false>(k, 12);
        let v148 = v15.mul_adde(kc::<V, false>(k, 18), v147);
        let v149 = v23.mul_adde(kc::<V, false>(k, 25), v148);
        let v150 = v31.mul_adde(kc::<V, false>(k, 4), v149);
        let v151 = v39.mul_adde(kc::<V, false>(k, 27), v150);
        let v152 = v47.mul_adde(kc::<V, false>(k, 28), v151);
        let v153 = v55.mul_adde(kc::<V, false>(k, 11), v152);
        let v154 = v146 + v153;
        let v155 = v6.mul_adde(kc::<V, false>(k, 10), v63);
        let v156 = v14.mul_adde(kc::<V, false>(k, 15), v155);
        let v157 = v22.mul_adde(kc::<V, false>(k, 25), v156);
        let v158 = v30.mul_adde(kc::<V, false>(k, 5), v157);
        let v159 = v38.mul_adde(kc::<V, false>(k, 29), v158);
        let v160 = v46.mul_adde(kc::<V, false>(k, 9), v159);
        let v161 = v54.mul_adde(kc::<V, false>(k, 7), v160);
        let v162 = v61.mul_adde(kc::<V, false>(k, 1), v161);
        let v163 = v7 * kc::<V, false>(k, 13);
        let v164 = v15.mul_adde(kc::<V, false>(k, 19), v163);
        let v165 = v23.mul_adde(kc::<V, false>(k, 2), v164);
        let v166 = v31.mul_adde(kc::<V, false>(k, 24), v165);
        let v167 = v39.mul_adde(kc::<V, false>(k, 28), v166);
        let v168 = v47.mul_adde(kc::<V, false>(k, 12), v167);
        let v169 = v55.mul_adde(kc::<V, false>(k, 16), v168);
        let v170 = v162 + v169;
        let v171 = v6.mul_adde(kc::<V, false>(k, 3), v63);
        let v172 = v14.mul_adde(kc::<V, false>(k, 22), v171);
        let v173 = v22.mul_adde(kc::<V, false>(k, 9), v172);
        let v174 = v30.mul_adde(kc::<V, false>(k, 15), v173);
        let v175 = v38.mul_adde(kc::<V, false>(k, 0), v174);
        let v176 = v46.mul_adde(kc::<V, false>(k, 21), v175);
        let v177 = v54.mul_adde(kc::<V, false>(k, 28), v176);
        let v178 = v61.mul_adde(kc::<V, false>(k, 27), v177);
        let v179 = v7 * kc::<V, false>(k, 14);
        let v180 = v15.mul_adde(kc::<V, false>(k, 20), v179);
        let v181 = v23.mul_adde(kc::<V, false>(k, 5), v180);
        let v182 = v31.mul_adde(kc::<V, false>(k, 26), v181);
        let v183 = v39.mul_adde(kc::<V, false>(k, 11), v182);
        let v184 = v47.mul_adde(kc::<V, false>(k, 16), v183);
        let v185 = v55.mul_adde(kc::<V, false>(k, 2), v184);
        let v186 = v178 + v185;
        let v187 = v6.mul_adde(kc::<V, false>(k, 11), v63);
        let v188 = v14.mul_adde(kc::<V, false>(k, 19), v187);
        let v189 = v22.mul_adde(kc::<V, false>(k, 4), v188);
        let v190 = v30.mul_adde(kc::<V, false>(k, 26), v189);
        let v191 = v38.mul_adde(kc::<V, false>(k, 12), v190);
        let v192 = v46.mul_adde(kc::<V, false>(k, 17), v191);
        let v193 = v54.mul_adde(kc::<V, false>(k, 5), v192);
        let v194 = v61.mul_adde(kc::<V, false>(k, 9), v193);
        let v195 = v7 * kc::<V, false>(k, 7);
        let v196 = v15.mul_adde(kc::<V, false>(k, 0), v195);
        let v197 = v23.mul_adde(kc::<V, false>(k, 24), v196);
        let v198 = v31.mul_adde(kc::<V, false>(k, 8), v197);
        let v199 = v39.mul_adde(kc::<V, false>(k, 15), v198);
        let v200 = v47.mul_adde(kc::<V, false>(k, 1), v199);
        let v201 = v55.mul_adde(kc::<V, false>(k, 27), v200);
        let v202 = v194 + v201;
        let v203 = v6.mul_adde(kc::<V, false>(k, 4), v63);
        let v204 = v14.mul_adde(kc::<V, false>(k, 23), v203);
        let v205 = v22.mul_adde(kc::<V, false>(k, 14), v204);
        let v206 = v30.mul_adde(kc::<V, false>(k, 0), v205);
        let v207 = v38.mul_adde(kc::<V, false>(k, 27), v206);
        let v208 = v46.mul_adde(kc::<V, false>(k, 10), v207);
        let v209 = v54.mul_adde(kc::<V, false>(k, 19), v208);
        let v210 = v61.mul_adde(kc::<V, false>(k, 18), v209);
        let v211 = v7 * kc::<V, false>(k, 15);
        let v212 = v15.mul_adde(kc::<V, false>(k, 2), v211);
        let v213 = v23.mul_adde(kc::<V, false>(k, 29), v212);
        let v214 = v31.mul_adde(kc::<V, false>(k, 12), v213);
        let v215 = v39.mul_adde(kc::<V, false>(k, 20), v214);
        let v216 = v47.mul_adde(kc::<V, false>(k, 21), v215);
        let v217 = v55.mul_adde(kc::<V, false>(k, 8), v216);
        let v218 = v210 + v217;
        let v219 = v6.mul_adde(kc::<V, false>(k, 12), v63);
        let v220 = v14.mul_adde(kc::<V, false>(k, 25), v219);
        let v221 = v22.mul_adde(kc::<V, false>(k, 27), v220);
        let v222 = v30.mul_adde(kc::<V, false>(k, 11), v221);
        let v223 = v38.mul_adde(kc::<V, false>(k, 20), v222);
        let v224 = v46.mul_adde(kc::<V, false>(k, 24), v223);
        let v225 = v54.mul_adde(kc::<V, false>(k, 10), v224);
        let v226 = v61.mul_adde(kc::<V, false>(k, 2), v225);
        let v227 = v7 * kc::<V, false>(k, 18);
        let v228 = v15.mul_adde(kc::<V, false>(k, 4), v227);
        let v229 = v23.mul_adde(kc::<V, false>(k, 28), v228);
        let v230 = v31.mul_adde(kc::<V, false>(k, 15), v229);
        let v231 = v39.mul_adde(kc::<V, false>(k, 3), v230);
        let v232 = v47.mul_adde(kc::<V, false>(k, 23), v231);
        let v233 = v55.mul_adde(kc::<V, false>(k, 7), v232);
        let v234 = v226 + v233;
        let v235 = v6.mul_adde(kc::<V, false>(k, 5), v63);
        let v236 = v14.mul_adde(kc::<V, false>(k, 8), v235);
        let v237 = v22.mul_adde(kc::<V, false>(k, 19), v236);
        let v238 = v30.mul_adde(kc::<V, false>(k, 21), v237);
        let v239 = v38.mul_adde(kc::<V, false>(k, 10), v238);
        let v240 = v46.mul_adde(kc::<V, false>(k, 20), v239);
        let v241 = v54.mul_adde(kc::<V, false>(k, 27), v240);
        let v242 = v61.mul_adde(kc::<V, false>(k, 22), v241);
        let v243 = v7 * kc::<V, false>(k, 16);
        let v244 = v15.mul_adde(kc::<V, false>(k, 6), v243);
        let v245 = v23.mul_adde(kc::<V, false>(k, 9), v244);
        let v246 = v31.mul_adde(kc::<V, false>(k, 17), v245);
        let v247 = v39.mul_adde(kc::<V, false>(k, 24), v246);
        let v248 = v47.mul_adde(kc::<V, false>(k, 11), v247);
        let v249 = v55.mul_adde(kc::<V, false>(k, 25), v248);
        let v250 = v242 + v249;
        let v251 = v6.mul_adde(kc::<V, false>(k, 13), v63);
        let v252 = v14.mul_adde(kc::<V, false>(k, 2), v251);
        let v253 = v22.mul_adde(kc::<V, false>(k, 28), v252);
        let v254 = v30.mul_adde(kc::<V, false>(k, 16), v253);
        let v255 = v38.mul_adde(kc::<V, false>(k, 21), v254);
        let v256 = v46.mul_adde(kc::<V, false>(k, 11), v255);
        let v257 = v54.mul_adde(kc::<V, false>(k, 0), v256);
        let v258 = v61.mul_adde(kc::<V, false>(k, 10), v257);
        let v259 = v7 * kc::<V, false>(k, 19);
        let v260 = v15.mul_adde(kc::<V, false>(k, 24), v259);
        let v261 = v23.mul_adde(kc::<V, false>(k, 12), v260);
        let v262 = v31.mul_adde(kc::<V, false>(k, 1), v261);
        let v263 = v39.mul_adde(kc::<V, false>(k, 23), v262);
        let v264 = v47.mul_adde(kc::<V, false>(k, 18), v263);
        let v265 = v55.mul_adde(kc::<V, false>(k, 6), v264);
        let v266 = v258 + v265;
        let v267 = v6.mul_adde(kc::<V, false>(k, 6), v63);
        let v268 = v14.mul_adde(kc::<V, false>(k, 11), v267);
        let v269 = v22.mul_adde(kc::<V, false>(k, 1), v268);
        let v270 = v30.mul_adde(kc::<V, false>(k, 28), v269);
        let v271 = v38.mul_adde(kc::<V, false>(k, 19), v270);
        let v272 = v46.mul_adde(kc::<V, false>(k, 27), v271);
        let v273 = v54.mul_adde(kc::<V, false>(k, 14), v272);
        let v274 = v61.mul_adde(kc::<V, false>(k, 16), v273);
        let v275 = v7 * kc::<V, false>(k, 17);
        let v276 = v15.mul_adde(kc::<V, false>(k, 22), v275);
        let v277 = v23.mul_adde(kc::<V, false>(k, 7), v276);
        let v278 = v31.mul_adde(kc::<V, false>(k, 5), v277);
        let v279 = v39.mul_adde(kc::<V, false>(k, 10), v278);
        let v280 = v47.mul_adde(kc::<V, false>(k, 0), v279);
        let v281 = v55.mul_adde(kc::<V, false>(k, 23), v280);
        let v282 = v274 + v281;
        let v283 = v6.mul_adde(kc::<V, false>(k, 14), v63);
        let v284 = v14.mul_adde(kc::<V, false>(k, 5), v283);
        let v285 = v22.mul_adde(kc::<V, false>(k, 11), v284);
        let v286 = v30.mul_adde(kc::<V, false>(k, 2), v285);
        let v287 = v38.mul_adde(kc::<V, false>(k, 8), v286);
        let v288 = v46.mul_adde(kc::<V, false>(k, 25), v287);
        let v289 = v54.mul_adde(kc::<V, false>(k, 23), v288);
        let v290 = v61.mul_adde(kc::<V, false>(k, 3), v289);
        let v291 = v7 * kc::<V, false>(k, 20);
        let v292 = v15.mul_adde(kc::<V, false>(k, 26), v291);
        let v293 = v23.mul_adde(kc::<V, false>(k, 16), v292);
        let v294 = v31.mul_adde(kc::<V, false>(k, 27), v293);
        let v295 = v39.mul_adde(kc::<V, false>(k, 7), v294);
        let v296 = v47.mul_adde(kc::<V, false>(k, 6), v295);
        let v297 = v55.mul_adde(kc::<V, false>(k, 12), v296);
        let v298 = v290 + v297;
        let v299 = v6.mul_adde(kc::<V, false>(k, 21), v63);
        let v300 = v14.mul_adde(kc::<V, false>(k, 14), v299);
        let v301 = v22.mul_adde(kc::<V, false>(k, 6), v300);
        let v302 = v30.mul_adde(kc::<V, false>(k, 13), v301);
        let v303 = v38.mul_adde(kc::<V, false>(k, 5), v302);
        let v304 = v46.mul_adde(kc::<V, false>(k, 12), v303);
        let v305 = v54.mul_adde(kc::<V, false>(k, 4), v304);
        let v306 = v61.mul_adde(kc::<V, false>(k, 29), v305);
        let v307 = v7 * kc::<V, false>(k, 25);
        let v308 = v15.mul_adde(kc::<V, false>(k, 28), v307);
        let v309 = v23.mul_adde(kc::<V, false>(k, 20), v308);
        let v310 = v31.mul_adde(kc::<V, false>(k, 23), v309);
        let v311 = v39.mul_adde(kc::<V, false>(k, 17), v310);
        let v312 = v47.mul_adde(kc::<V, false>(k, 26), v311);
        let v313 = v55.mul_adde(kc::<V, false>(k, 19), v312);
        let v314 = v306 + v313;
        let v315 = lo2(v90, v106);
        let v316 = hi2(v90, v106);
        let v317 = v315 + v316;
        v317.store_unaligned(y.add(2));
        let v319 = v315 - v316;
        let v320 = rev2(v319);
        v320.store_unaligned(y.add(58));
        let v322 = lo2(v122, v138);
        let v323 = hi2(v122, v138);
        let v324 = v322 + v323;
        v324.store_unaligned(y.add(6));
        let v326 = v322 - v323;
        let v327 = rev2(v326);
        v327.store_unaligned(y.add(54));
        let v329 = lo2(v154, v170);
        let v330 = hi2(v154, v170);
        let v331 = v329 + v330;
        v331.store_unaligned(y.add(10));
        let v333 = v329 - v330;
        let v334 = rev2(v333);
        v334.store_unaligned(y.add(50));
        let v336 = lo2(v186, v202);
        let v337 = hi2(v186, v202);
        let v338 = v336 + v337;
        v338.store_unaligned(y.add(14));
        let v340 = v336 - v337;
        let v341 = rev2(v340);
        v341.store_unaligned(y.add(46));
        let v343 = lo2(v218, v234);
        let v344 = hi2(v218, v234);
        let v345 = v343 + v344;
        v345.store_unaligned(y.add(18));
        let v347 = v343 - v344;
        let v348 = rev2(v347);
        v348.store_unaligned(y.add(42));
        let v350 = lo2(v250, v266);
        let v351 = hi2(v250, v266);
        let v352 = v350 + v351;
        v352.store_unaligned(y.add(22));
        let v354 = v350 - v351;
        let v355 = rev2(v354);
        v355.store_unaligned(y.add(38));
        let v357 = lo2(v282, v298);
        let v358 = hi2(v282, v298);
        let v359 = v357 + v358;
        v359.store_unaligned(y.add(26));
        let v361 = v357 - v358;
        let v362 = rev2(v361);
        v362.store_unaligned(y.add(34));
        let v364 = rev2(v314);
        let v365 = v314 + v364;
        let v366 = v364 - v314;
        let v367 = blend2(v365, v366);
        v367.store_unaligned(y.add(30));
    }
}

/// `N = 31`, 4 complexes per register: 206 ops, 120 constants.
///
/// # Safety
///
/// `x` and `y` each hold `2 * 31` scalars and are equal or disjoint, and `k` holds
/// [`pair_table`]`(31, 4)` (see [`build_pair_table`]).
#[inline(always)]
unsafe fn quad31<V: Packed + BlockVector>(x: *const V::Element, y: *mut V::Element, k: *const V::Element) {
    unsafe {
        let v0 = bc2::<V>(x.add(2));
        let v1 = bc2::<V>(x.add(58));
        let v2 = swp(v1);
        let v3 = v0 + v2;
        let v4 = v0 - v2;
        let v5 = swap_re_im(v4);
        let v6 = unlo(v3, v5);
        let v7 = unhi(v3, v5);
        let v8 = bc2::<V>(x.add(6));
        let v9 = bc2::<V>(x.add(54));
        let v10 = swp(v9);
        let v11 = v8 + v10;
        let v12 = v8 - v10;
        let v13 = swap_re_im(v12);
        let v14 = unlo(v11, v13);
        let v15 = unhi(v11, v13);
        let v16 = bc2::<V>(x.add(10));
        let v17 = bc2::<V>(x.add(50));
        let v18 = swp(v17);
        let v19 = v16 + v18;
        let v20 = v16 - v18;
        let v21 = swap_re_im(v20);
        let v22 = unlo(v19, v21);
        let v23 = unhi(v19, v21);
        let v24 = bc2::<V>(x.add(14));
        let v25 = bc2::<V>(x.add(46));
        let v26 = swp(v25);
        let v27 = v24 + v26;
        let v28 = v24 - v26;
        let v29 = swap_re_im(v28);
        let v30 = unlo(v27, v29);
        let v31 = unhi(v27, v29);
        let v32 = bc2::<V>(x.add(18));
        let v33 = bc2::<V>(x.add(42));
        let v34 = swp(v33);
        let v35 = v32 + v34;
        let v36 = v32 - v34;
        let v37 = swap_re_im(v36);
        let v38 = unlo(v35, v37);
        let v39 = unhi(v35, v37);
        let v40 = bc2::<V>(x.add(22));
        let v41 = bc2::<V>(x.add(38));
        let v42 = swp(v41);
        let v43 = v40 + v42;
        let v44 = v40 - v42;
        let v45 = swap_re_im(v44);
        let v46 = unlo(v43, v45);
        let v47 = unhi(v43, v45);
        let v48 = bc2::<V>(x.add(26));
        let v49 = bc2::<V>(x.add(34));
        let v50 = swp(v49);
        let v51 = v48 + v50;
        let v52 = v48 - v50;
        let v53 = swap_re_im(v52);
        let v54 = unlo(v51, v53);
        let v55 = unhi(v51, v53);
        let v56 = bc2::<V>(x.add(30));
        let v57 = swp(v56);
        let v58 = v56 + v57;
        let v59 = v56 - v57;
        let v60 = swap_re_im(v59);
        let v61 = unlo(v58, v60);
        let v62 = bc2::<V>(x.add(0));
        let v63 = bodd(v62, V::ZERO);
        let v64 = v3 + v11;
        let v65 = v64 + v19;
        let v66 = v65 + v27;
        let v67 = v66 + v35;
        let v68 = v67 + v43;
        let v69 = v68 + v51;
        let v70 = swp(v69);
        let v71 = v69 + v70;
        let v72 = v71 + v58;
        let v73 = v63 + v72;
        store1(v73, y.add(0));
        let v75 = v6.mul_adde(kc::<V, false>(k, 0), v63);
        let v76 = v14.mul_adde(kc::<V, false>(k, 1), v75);
        let v77 = v22.mul_adde(kc::<V, false>(k, 2), v76);
        let v78 = v30.mul_adde(kc::<V, false>(k, 3), v77);
        let v79 = v38.mul_adde(kc::<V, false>(k, 4), v78);
        let v80 = v46.mul_adde(kc::<V, false>(k, 5), v79);
        let v81 = v54.mul_adde(kc::<V, false>(k, 6), v80);
        let v82 = v61.mul_adde(kc::<V, false>(k, 7), v81);
        let v83 = v7 * kc::<V, false>(k, 8);
        let v84 = v15.mul_adde(kc::<V, false>(k, 9), v83);
        let v85 = v23.mul_adde(kc::<V, false>(k, 10), v84);
        let v86 = v31.mul_adde(kc::<V, false>(k, 11), v85);
        let v87 = v39.mul_adde(kc::<V, false>(k, 12), v86);
        let v88 = v47.mul_adde(kc::<V, false>(k, 13), v87);
        let v89 = v55.mul_adde(kc::<V, false>(k, 14), v88);
        let v90 = v82 + v89;
        let v91 = v6.mul_adde(kc::<V, false>(k, 15), v63);
        let v92 = v14.mul_adde(kc::<V, false>(k, 16), v91);
        let v93 = v22.mul_adde(kc::<V, false>(k, 17), v92);
        let v94 = v30.mul_adde(kc::<V, false>(k, 18), v93);
        let v95 = v38.mul_adde(kc::<V, false>(k, 19), v94);
        let v96 = v46.mul_adde(kc::<V, false>(k, 20), v95);
        let v97 = v54.mul_adde(kc::<V, false>(k, 21), v96);
        let v98 = v61.mul_adde(kc::<V, false>(k, 22), v97);
        let v99 = v7 * kc::<V, false>(k, 23);
        let v100 = v15.mul_adde(kc::<V, false>(k, 24), v99);
        let v101 = v23.mul_adde(kc::<V, false>(k, 25), v100);
        let v102 = v31.mul_adde(kc::<V, false>(k, 26), v101);
        let v103 = v39.mul_adde(kc::<V, false>(k, 27), v102);
        let v104 = v47.mul_adde(kc::<V, false>(k, 28), v103);
        let v105 = v55.mul_adde(kc::<V, false>(k, 29), v104);
        let v106 = v98 + v105;
        let v107 = unlo(v90, v106);
        let v108 = unhi(v90, v106);
        let v109 = v107 + v108;
        v109.store_unaligned(y.add(2));
        let v111 = v107 - v108;
        let v112 = rev4(v111);
        v112.store_unaligned(y.add(54));
        let v114 = v6.mul_adde(kc::<V, false>(k, 30), v63);
        let v115 = v14.mul_adde(kc::<V, false>(k, 31), v114);
        let v116 = v22.mul_adde(kc::<V, false>(k, 32), v115);
        let v117 = v30.mul_adde(kc::<V, false>(k, 33), v116);
        let v118 = v38.mul_adde(kc::<V, false>(k, 34), v117);
        let v119 = v46.mul_adde(kc::<V, false>(k, 35), v118);
        let v120 = v54.mul_adde(kc::<V, false>(k, 36), v119);
        let v121 = v61.mul_adde(kc::<V, false>(k, 37), v120);
        let v122 = v7 * kc::<V, false>(k, 38);
        let v123 = v15.mul_adde(kc::<V, false>(k, 39), v122);
        let v124 = v23.mul_adde(kc::<V, false>(k, 40), v123);
        let v125 = v31.mul_adde(kc::<V, false>(k, 41), v124);
        let v126 = v39.mul_adde(kc::<V, false>(k, 42), v125);
        let v127 = v47.mul_adde(kc::<V, false>(k, 43), v126);
        let v128 = v55.mul_adde(kc::<V, false>(k, 44), v127);
        let v129 = v121 + v128;
        let v130 = v6.mul_adde(kc::<V, false>(k, 45), v63);
        let v131 = v14.mul_adde(kc::<V, false>(k, 46), v130);
        let v132 = v22.mul_adde(kc::<V, false>(k, 47), v131);
        let v133 = v30.mul_adde(kc::<V, false>(k, 48), v132);
        let v134 = v38.mul_adde(kc::<V, false>(k, 49), v133);
        let v135 = v46.mul_adde(kc::<V, false>(k, 50), v134);
        let v136 = v54.mul_adde(kc::<V, false>(k, 51), v135);
        let v137 = v61.mul_adde(kc::<V, false>(k, 52), v136);
        let v138 = v7 * kc::<V, false>(k, 53);
        let v139 = v15.mul_adde(kc::<V, false>(k, 54), v138);
        let v140 = v23.mul_adde(kc::<V, false>(k, 55), v139);
        let v141 = v31.mul_adde(kc::<V, false>(k, 56), v140);
        let v142 = v39.mul_adde(kc::<V, false>(k, 57), v141);
        let v143 = v47.mul_adde(kc::<V, false>(k, 58), v142);
        let v144 = v55.mul_adde(kc::<V, false>(k, 59), v143);
        let v145 = v137 + v144;
        let v146 = unlo(v129, v145);
        let v147 = unhi(v129, v145);
        let v148 = v146 + v147;
        v148.store_unaligned(y.add(10));
        let v150 = v146 - v147;
        let v151 = rev4(v150);
        v151.store_unaligned(y.add(46));
        let v153 = v6.mul_adde(kc::<V, false>(k, 60), v63);
        let v154 = v14.mul_adde(kc::<V, false>(k, 61), v153);
        let v155 = v22.mul_adde(kc::<V, false>(k, 62), v154);
        let v156 = v30.mul_adde(kc::<V, false>(k, 63), v155);
        let v157 = v38.mul_adde(kc::<V, false>(k, 64), v156);
        let v158 = v46.mul_adde(kc::<V, false>(k, 65), v157);
        let v159 = v54.mul_adde(kc::<V, false>(k, 66), v158);
        let v160 = v61.mul_adde(kc::<V, false>(k, 67), v159);
        let v161 = v7 * kc::<V, false>(k, 68);
        let v162 = v15.mul_adde(kc::<V, false>(k, 69), v161);
        let v163 = v23.mul_adde(kc::<V, false>(k, 70), v162);
        let v164 = v31.mul_adde(kc::<V, false>(k, 71), v163);
        let v165 = v39.mul_adde(kc::<V, false>(k, 72), v164);
        let v166 = v47.mul_adde(kc::<V, false>(k, 73), v165);
        let v167 = v55.mul_adde(kc::<V, false>(k, 74), v166);
        let v168 = v160 + v167;
        let v169 = v6.mul_adde(kc::<V, false>(k, 75), v63);
        let v170 = v14.mul_adde(kc::<V, false>(k, 76), v169);
        let v171 = v22.mul_adde(kc::<V, false>(k, 77), v170);
        let v172 = v30.mul_adde(kc::<V, false>(k, 78), v171);
        let v173 = v38.mul_adde(kc::<V, false>(k, 79), v172);
        let v174 = v46.mul_adde(kc::<V, false>(k, 80), v173);
        let v175 = v54.mul_adde(kc::<V, false>(k, 81), v174);
        let v176 = v61.mul_adde(kc::<V, false>(k, 82), v175);
        let v177 = v7 * kc::<V, false>(k, 83);
        let v178 = v15.mul_adde(kc::<V, false>(k, 84), v177);
        let v179 = v23.mul_adde(kc::<V, false>(k, 85), v178);
        let v180 = v31.mul_adde(kc::<V, false>(k, 86), v179);
        let v181 = v39.mul_adde(kc::<V, false>(k, 87), v180);
        let v182 = v47.mul_adde(kc::<V, false>(k, 88), v181);
        let v183 = v55.mul_adde(kc::<V, false>(k, 89), v182);
        let v184 = v176 + v183;
        let v185 = unlo(v168, v184);
        let v186 = unhi(v168, v184);
        let v187 = v185 + v186;
        v187.store_unaligned(y.add(18));
        let v189 = v185 - v186;
        let v190 = rev4(v189);
        v190.store_unaligned(y.add(38));
        let v192 = v6.mul_adde(kc::<V, false>(k, 90), v63);
        let v193 = v14.mul_adde(kc::<V, false>(k, 91), v192);
        let v194 = v22.mul_adde(kc::<V, false>(k, 92), v193);
        let v195 = v30.mul_adde(kc::<V, false>(k, 93), v194);
        let v196 = v38.mul_adde(kc::<V, false>(k, 94), v195);
        let v197 = v46.mul_adde(kc::<V, false>(k, 95), v196);
        let v198 = v54.mul_adde(kc::<V, false>(k, 96), v197);
        let v199 = v61.mul_adde(kc::<V, false>(k, 97), v198);
        let v200 = v7 * kc::<V, false>(k, 98);
        let v201 = v15.mul_adde(kc::<V, false>(k, 99), v200);
        let v202 = v23.mul_adde(kc::<V, false>(k, 100), v201);
        let v203 = v31.mul_adde(kc::<V, false>(k, 101), v202);
        let v204 = v39.mul_adde(kc::<V, false>(k, 102), v203);
        let v205 = v47.mul_adde(kc::<V, false>(k, 103), v204);
        let v206 = v55.mul_adde(kc::<V, false>(k, 104), v205);
        let v207 = v199 + v206;
        let v208 = v6.mul_adde(kc::<V, false>(k, 105), v63);
        let v209 = v14.mul_adde(kc::<V, false>(k, 106), v208);
        let v210 = v22.mul_adde(kc::<V, false>(k, 107), v209);
        let v211 = v30.mul_adde(kc::<V, false>(k, 108), v210);
        let v212 = v38.mul_adde(kc::<V, false>(k, 109), v211);
        let v213 = v46.mul_adde(kc::<V, false>(k, 110), v212);
        let v214 = v54.mul_adde(kc::<V, false>(k, 111), v213);
        let v215 = v61.mul_adde(kc::<V, false>(k, 112), v214);
        let v216 = v7 * kc::<V, false>(k, 113);
        let v217 = v15.mul_adde(kc::<V, false>(k, 114), v216);
        let v218 = v23.mul_adde(kc::<V, false>(k, 115), v217);
        let v219 = v31.mul_adde(kc::<V, false>(k, 116), v218);
        let v220 = v39.mul_adde(kc::<V, false>(k, 117), v219);
        let v221 = v47.mul_adde(kc::<V, false>(k, 118), v220);
        let v222 = v55.mul_adde(kc::<V, false>(k, 119), v221);
        let v223 = v215 + v222;
        let v224 = unlo(v207, v223);
        let v225 = unhi(v207, v223);
        let v226 = v224 + v225;
        v226.store_unaligned(y.add(26));
        let v228 = v224 - v225;
        let v229 = rev4(v228);
        v229.store_unaligned(y.add(30));
    }
}

/// `N = 31`, 8 complexes per register: 132 ops, 60 constants.
///
/// # Safety
///
/// `x` and `y` each hold `2 * 31` scalars and are equal or disjoint, and `k` holds
/// [`pair_table`]`(31, 8)` (see [`build_pair_table`]).
#[inline(always)]
unsafe fn oct31<V: Packed + BlockVector>(x: *const V::Element, y: *mut V::Element, k: *const V::Element) {
    unsafe {
        let v0 = bc2::<V>(x.add(2));
        let v1 = bc2::<V>(x.add(58));
        let v2 = swp(v1);
        let v3 = v0 + v2;
        let v4 = v0 - v2;
        let v5 = swap_re_im(v4);
        let v6 = unlo(v3, v5);
        let v7 = unhi(v3, v5);
        let v8 = bc2::<V>(x.add(6));
        let v9 = bc2::<V>(x.add(54));
        let v10 = swp(v9);
        let v11 = v8 + v10;
        let v12 = v8 - v10;
        let v13 = swap_re_im(v12);
        let v14 = unlo(v11, v13);
        let v15 = unhi(v11, v13);
        let v16 = bc2::<V>(x.add(10));
        let v17 = bc2::<V>(x.add(50));
        let v18 = swp(v17);
        let v19 = v16 + v18;
        let v20 = v16 - v18;
        let v21 = swap_re_im(v20);
        let v22 = unlo(v19, v21);
        let v23 = unhi(v19, v21);
        let v24 = bc2::<V>(x.add(14));
        let v25 = bc2::<V>(x.add(46));
        let v26 = swp(v25);
        let v27 = v24 + v26;
        let v28 = v24 - v26;
        let v29 = swap_re_im(v28);
        let v30 = unlo(v27, v29);
        let v31 = unhi(v27, v29);
        let v32 = bc2::<V>(x.add(18));
        let v33 = bc2::<V>(x.add(42));
        let v34 = swp(v33);
        let v35 = v32 + v34;
        let v36 = v32 - v34;
        let v37 = swap_re_im(v36);
        let v38 = unlo(v35, v37);
        let v39 = unhi(v35, v37);
        let v40 = bc2::<V>(x.add(22));
        let v41 = bc2::<V>(x.add(38));
        let v42 = swp(v41);
        let v43 = v40 + v42;
        let v44 = v40 - v42;
        let v45 = swap_re_im(v44);
        let v46 = unlo(v43, v45);
        let v47 = unhi(v43, v45);
        let v48 = bc2::<V>(x.add(26));
        let v49 = bc2::<V>(x.add(34));
        let v50 = swp(v49);
        let v51 = v48 + v50;
        let v52 = v48 - v50;
        let v53 = swap_re_im(v52);
        let v54 = unlo(v51, v53);
        let v55 = unhi(v51, v53);
        let v56 = bc2::<V>(x.add(30));
        let v57 = swp(v56);
        let v58 = v56 + v57;
        let v59 = v56 - v57;
        let v60 = swap_re_im(v59);
        let v61 = unlo(v58, v60);
        let v62 = bc2::<V>(x.add(0));
        let v63 = bodd(v62, V::ZERO);
        let v64 = v3 + v11;
        let v65 = v64 + v19;
        let v66 = v65 + v27;
        let v67 = v66 + v35;
        let v68 = v67 + v43;
        let v69 = v68 + v51;
        let v70 = swp(v69);
        let v71 = v69 + v70;
        let v72 = v71 + v58;
        let v73 = v63 + v72;
        store1(v73, y.add(0));
        let v75 = v6.mul_adde(kc::<V, false>(k, 0), v63);
        let v76 = v14.mul_adde(kc::<V, false>(k, 1), v75);
        let v77 = v22.mul_adde(kc::<V, false>(k, 2), v76);
        let v78 = v30.mul_adde(kc::<V, false>(k, 3), v77);
        let v79 = v38.mul_adde(kc::<V, false>(k, 4), v78);
        let v80 = v46.mul_adde(kc::<V, false>(k, 5), v79);
        let v81 = v54.mul_adde(kc::<V, false>(k, 6), v80);
        let v82 = v61.mul_adde(kc::<V, false>(k, 7), v81);
        let v83 = v7 * kc::<V, false>(k, 8);
        let v84 = v15.mul_adde(kc::<V, false>(k, 9), v83);
        let v85 = v23.mul_adde(kc::<V, false>(k, 10), v84);
        let v86 = v31.mul_adde(kc::<V, false>(k, 11), v85);
        let v87 = v39.mul_adde(kc::<V, false>(k, 12), v86);
        let v88 = v47.mul_adde(kc::<V, false>(k, 13), v87);
        let v89 = v55.mul_adde(kc::<V, false>(k, 14), v88);
        let v90 = v82 + v89;
        let v91 = v6.mul_adde(kc::<V, false>(k, 15), v63);
        let v92 = v14.mul_adde(kc::<V, false>(k, 16), v91);
        let v93 = v22.mul_adde(kc::<V, false>(k, 17), v92);
        let v94 = v30.mul_adde(kc::<V, false>(k, 18), v93);
        let v95 = v38.mul_adde(kc::<V, false>(k, 19), v94);
        let v96 = v46.mul_adde(kc::<V, false>(k, 20), v95);
        let v97 = v54.mul_adde(kc::<V, false>(k, 21), v96);
        let v98 = v61.mul_adde(kc::<V, false>(k, 22), v97);
        let v99 = v7 * kc::<V, false>(k, 23);
        let v100 = v15.mul_adde(kc::<V, false>(k, 24), v99);
        let v101 = v23.mul_adde(kc::<V, false>(k, 25), v100);
        let v102 = v31.mul_adde(kc::<V, false>(k, 26), v101);
        let v103 = v39.mul_adde(kc::<V, false>(k, 27), v102);
        let v104 = v47.mul_adde(kc::<V, false>(k, 28), v103);
        let v105 = v55.mul_adde(kc::<V, false>(k, 29), v104);
        let v106 = v98 + v105;
        let v107 = unlo(v90, v106);
        let v108 = unhi(v90, v106);
        let v109 = v107 + v108;
        v109.store_unaligned(y.add(2));
        let v111 = v107 - v108;
        let v112 = rev8(v111);
        v112.store_unaligned(y.add(46));
        let v114 = v6.mul_adde(kc::<V, false>(k, 30), v63);
        let v115 = v14.mul_adde(kc::<V, false>(k, 31), v114);
        let v116 = v22.mul_adde(kc::<V, false>(k, 32), v115);
        let v117 = v30.mul_adde(kc::<V, false>(k, 33), v116);
        let v118 = v38.mul_adde(kc::<V, false>(k, 34), v117);
        let v119 = v46.mul_adde(kc::<V, false>(k, 35), v118);
        let v120 = v54.mul_adde(kc::<V, false>(k, 36), v119);
        let v121 = v61.mul_adde(kc::<V, false>(k, 37), v120);
        let v122 = v7 * kc::<V, false>(k, 38);
        let v123 = v15.mul_adde(kc::<V, false>(k, 39), v122);
        let v124 = v23.mul_adde(kc::<V, false>(k, 40), v123);
        let v125 = v31.mul_adde(kc::<V, false>(k, 41), v124);
        let v126 = v39.mul_adde(kc::<V, false>(k, 42), v125);
        let v127 = v47.mul_adde(kc::<V, false>(k, 43), v126);
        let v128 = v55.mul_adde(kc::<V, false>(k, 44), v127);
        let v129 = v121 + v128;
        let v130 = v6.mul_adde(kc::<V, false>(k, 45), v63);
        let v131 = v14.mul_adde(kc::<V, false>(k, 46), v130);
        let v132 = v22.mul_adde(kc::<V, false>(k, 47), v131);
        let v133 = v30.mul_adde(kc::<V, false>(k, 48), v132);
        let v134 = v38.mul_adde(kc::<V, false>(k, 49), v133);
        let v135 = v46.mul_adde(kc::<V, false>(k, 50), v134);
        let v136 = v54.mul_adde(kc::<V, false>(k, 51), v135);
        let v137 = v61.mul_adde(kc::<V, false>(k, 52), v136);
        let v138 = v7 * kc::<V, false>(k, 53);
        let v139 = v15.mul_adde(kc::<V, false>(k, 54), v138);
        let v140 = v23.mul_adde(kc::<V, false>(k, 55), v139);
        let v141 = v31.mul_adde(kc::<V, false>(k, 56), v140);
        let v142 = v39.mul_adde(kc::<V, false>(k, 57), v141);
        let v143 = v47.mul_adde(kc::<V, false>(k, 58), v142);
        let v144 = v55.mul_adde(kc::<V, false>(k, 59), v143);
        let v145 = v137 + v144;
        let v146 = unlo(v129, v145);
        let v147 = unhi(v129, v145);
        let v148 = v146 + v147;
        v148.store_unaligned(y.add(18));
        let v150 = v146 - v147;
        let v151 = rev8(v150);
        v151.store_unaligned(y.add(30));
    }
}
