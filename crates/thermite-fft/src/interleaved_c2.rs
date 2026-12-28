//! Interleaved-complex codelets for **4-lane** registers: two complex per register (`C = 2`).
//!
//! The 4-lane sibling of [`crate::interleaved`]'s `C = 4` family. It serves f64 on AVX2
//! (`f64x4`) and f32 on the 4-lane backends (SSE, NEON, WASM `f32x4`), built on the generic
//! primitives [`column_butterfly2`]/[`column_butterfly4`]/[`column_butterfly8`], [`cmul`],
//! and the 2x2 complex transpose `interleave_by::<2>` (one `vperm2f128` pair on AVX2,
//! `unpcklpd`/`unpckhpd`-class on 128-bit backends).
//!
//! Every size is a mixed-radix `N = R1 x R2`. Input `x[n1 * R2 + n2]`, `n1` the row, `n2` the
//! column. A register holds two adjacent columns of one row.
//!
//! 1. A size-`R1` DFT down the rows of each column pair (vertical, no shuffles).
//! 2. Twiddle row `k1` by `W_N^{k1 * n2}` (per-lane, from the plan-time table).
//! 3. 2x2 complex transposes turn "two columns of row `k1`" into "rows `k1, k1+1` of one column".
//! 4. A size-`R2` DFT across the columns, giving `X[k1 + R1 * k2]` for a pair of `k1`, stored
//!    contiguously so the output is in natural order with no separate permutation.
//!
//! Sizes 8, 16 and 32 keep everything in registers. 64, 128 and 256 are `8 x M` and run in two
//! phases through a scratch buffer (column butterflies with a transpose, then row
//! butterflies): 32 live registers do not fit a 16-register file.

use alloc::boxed::Box;

use thermite::prelude::*;
use thermite::swizzle::Swizzle;

use crate::interleaved::{cmul, column_butterfly2, column_butterfly4, column_butterfly8, vertical16, vertical32};
use crate::{Direction, FftReal};

/// Scalars per register (and per twiddle slot) for this family.
pub const C2_LANES: usize = 4;

/// The `(R1, R2)` factorization of each covered size.
pub(crate) const fn factors(n: usize) -> (usize, usize) {
    match n {
        8 => (2, 4),
        16 => (4, 4),
        32 => (4, 8),
        64 => (8, 8),
        128 => (8, 16),
        256 => (8, 32),
        512 => (16, 32),
        _ => panic!("no C=2 codelet for N"),
    }
}

/// Which sizes the `C == 2` codelets cover.
#[must_use]
pub fn covers(n: usize) -> bool {
    matches!(n, 8 | 16 | 32 | 64 | 128 | 256 | 512)
}

/// Whether the size-`n` codelet runs in two phases through a scratch buffer.
#[must_use]
pub fn needs_scratch(n: usize) -> bool {
    n >= 64
}

/// Column twiddle slots: one per (column pair, row `k1 >= 1`).
pub(crate) const fn column_slots(n: usize) -> usize {
    let (r1, r2) = factors(n);
    (r2 / 2) * (r1 - 1)
}

/// Total slots: the column slots, then (for a vertical 16/32-point phase 2) `R2` splatted
/// `W_R2^e` row slots, then (for a vertical 16-point phase 1) 16 splatted `W_16^e` row slots.
pub(crate) const fn slots(n: usize) -> usize {
    let (r1, r2) = factors(n);
    column_slots(n) + if r2 >= 16 { r2 } else { 0 } + if r1 == 16 { 16 } else { 0 }
}

/// Plan-time twiddles, flat and pre-duplicated (each complex twiddle on both of its lanes) so the
/// executor needs one plain load per slot. Slot `cs * (R1 - 1) + (k1 - 1)` holds
/// `W_N^{k1 * (2 cs + j)}` on complex lane `j`. Returns `(re, im)`, each `slots * 4` scalars.
///
/// # Panics
///
/// Panics unless [`covers`]`(n)`.
#[must_use]
pub fn build_twiddles_flat<E: FftReal>(n: usize, dir: Direction) -> (Box<[E]>, Box<[E]>) {
    assert!(covers(n), "no C=2 codelet for N={n}");

    let (r1, r2) = factors(n);
    let total = slots(n);
    let zero = E::from_f64(0.0);
    let mut re = alloc::vec![zero; total * C2_LANES];
    let mut im = alloc::vec![zero; total * C2_LANES];

    for cs in 0..r2 / 2 {
        for k1 in 1..r1 {
            let slot = cs * (r1 - 1) + (k1 - 1);
            for l in 0..C2_LANES {
                let w = E::twiddle(k1 * (2 * cs + l / 2), n, dir);
                re[slot * C2_LANES + l] = w.re;
                im[slot * C2_LANES + l] = w.im;
            }
        }
    }

    let mut base = column_slots(n);
    for m in [r2, r1] {
        if m < 16 {
            continue;
        }
        for e in 0..m {
            let w = E::twiddle(e, m, dir);
            for l in 0..C2_LANES {
                re[(base + e) * C2_LANES + l] = w.re;
                im[(base + e) * C2_LANES + l] = w.im;
            }
        }
        base += m;
    }

    (re.into_boxed_slice(), im.into_boxed_slice())
}

/// 2x2 complex transpose: `([a0, a1], [b0, b1]) -> ([a0, b0], [a1, b1])`.
#[inline(always)]
fn transpose2<V: FloatVector>(a: V, b: V) -> (V, V) {
    a.interleave_by::<2>(b)
}

/// The `+/-i` rotation sign mask (`-0.0` on the odd lanes forward, the even lanes inverse),
/// built from two splats and an element interleave LLVM folds to a constant.
#[inline(always)]
fn rotation<V>(dir: Direction) -> V
where
    V: FloatVector,
    V::Element: FftReal,
{
    let zero = V::splat(<V::Element as FftReal>::from_f64(0.0));
    let neg = V::splat(<V::Element as FftReal>::from_f64(-0.0));

    match dir {
        Direction::Forward => zero.interleave(neg).0,
        Direction::Inverse => neg.interleave(zero).0,
    }
}

/// `sqrt(1/2)` splat.
#[inline(always)]
fn half_root2<V>() -> V
where
    V: FloatVector,
    V::Element: FftReal,
{
    V::splat(<V::Element as FftReal>::from_f64(core::f64::consts::FRAC_1_SQRT_2))
}

/// Size 8 as `2 x 4`.
///
/// # Safety
///
/// `x` and `y` each hold 16 scalars and are equal or disjoint, and `wr`/`wi` hold 2 slots.
#[inline(always)]
unsafe fn codelet8<V>(x: *const V::Element, y: *mut V::Element, wr: *const V::Element, wi: *const V::Element, rot: V)
where
    V: FloatVector + BitwiseVector + Swizzle<<V as GenericVector>::Lanes>,
{
    unsafe {
        let (m0, m2) = column_butterfly2(V::load(x), V::load(x.add(8)));
        let (m1, m3) = column_butterfly2(V::load(x.add(4)), V::load(x.add(12)));

        let m2 = cmul(m2, V::load(wr), V::load(wi));
        let m3 = cmul(m3, V::load(wr.add(4)), V::load(wi.add(4)));

        let (t0, t1) = transpose2(m0, m2);
        let (t2, t3) = transpose2(m1, m3);
        let o = column_butterfly4([t0, t1, t2, t3], rot);

        o[0].store(y);
        o[1].store(y.add(4));
        o[2].store(y.add(8));
        o[3].store(y.add(12));
    }
}

/// Size 16 as `4 x 4`.
///
/// # Safety
///
/// `x` and `y` each hold 32 scalars and are equal or disjoint, and `wr`/`wi` hold 6 slots.
#[inline(always)]
unsafe fn codelet16<V>(x: *const V::Element, y: *mut V::Element, wr: *const V::Element, wi: *const V::Element, rot: V)
where
    V: FloatVector + BitwiseVector + Swizzle<<V as GenericVector>::Lanes>,
{
    unsafe {
        // Complex `c` is at scalar `2c`, slot `s` at scalar `4s`.
        macro_rules! ld {
            ($c:expr) => {
                V::load(x.add(2 * ($c)))
            };
        }
        macro_rules! tw {
            ($v:expr, $s:expr) => {
                cmul($v, V::load(wr.add(4 * ($s))), V::load(wi.add(4 * ($s))))
            };
        }

        let a = column_butterfly4([ld!(0), ld!(4), ld!(8), ld!(12)], rot);
        let a = [a[0], tw!(a[1], 0), tw!(a[2], 1), tw!(a[3], 2)];
        let b = column_butterfly4([ld!(2), ld!(6), ld!(10), ld!(14)], rot);
        let b = [b[0], tw!(b[1], 3), tw!(b[2], 4), tw!(b[3], 5)];

        // Rows k1 = 2*j2, 2*j2+1 across the four columns, then the size-4 column DFT.
        macro_rules! out {
            ($($j2:literal),*) => {$(
                let (c0, c1) = transpose2(a[2 * $j2], a[2 * $j2 + 1]);
                let (c2, c3) = transpose2(b[2 * $j2], b[2 * $j2 + 1]);
                let o = column_butterfly4([c0, c1, c2, c3], rot);
                o[0].store(y.add(2 * (2 * $j2)));
                o[1].store(y.add(2 * (4 + 2 * $j2)));
                o[2].store(y.add(2 * (8 + 2 * $j2)));
                o[3].store(y.add(2 * (12 + 2 * $j2)));
            )*};
        }

        out!(0, 1);
    }
}

/// Size 32 as `4 x 8`. The column pairs are computed half at a
/// time and the two output halves stored one after the other, so spills land as coherent blocks.
///
/// # Safety
///
/// `x` and `y` each hold 64 scalars and are equal or disjoint, and `wr`/`wi` hold 12 slots.
#[inline(always)]
unsafe fn codelet32<V>(x: *const V::Element, y: *mut V::Element, wr: *const V::Element, wi: *const V::Element, rot: V, hr2: V)
where
    V: FloatVector + BitwiseVector + Swizzle<<V as GenericVector>::Lanes>,
{
    unsafe {
        macro_rules! ld {
            ($c:expr) => {
                V::load(x.add(2 * ($c)))
            };
        }
        macro_rules! tw {
            ($v:expr, $s:expr) => {
                cmul($v, V::load(wr.add(4 * ($s))), V::load(wi.add(4 * ($s))))
            };
        }
        // Column pair `cs`: rows at complex `8 r + 2 cs`, twiddle slots `3 cs + k1 - 1`.
        macro_rules! cols {
            ($cs:literal) => {{
                let m = column_butterfly4([ld!(2 * $cs), ld!(8 + 2 * $cs), ld!(16 + 2 * $cs), ld!(24 + 2 * $cs)], rot);
                [m[0], tw!(m[1], 3 * $cs), tw!(m[2], 3 * $cs + 1), tw!(m[3], 3 * $cs + 2)]
            }};
        }

        let m0 = cols!(0);
        let m1 = cols!(1);
        let m2 = cols!(2);
        let m3 = cols!(3);

        macro_rules! out {
            ($($j2:literal),*) => {$(
                let (c0, c1) = transpose2(m0[2 * $j2], m0[2 * $j2 + 1]);
                let (c2, c3) = transpose2(m1[2 * $j2], m1[2 * $j2 + 1]);
                let (c4, c5) = transpose2(m2[2 * $j2], m2[2 * $j2 + 1]);
                let (c6, c7) = transpose2(m3[2 * $j2], m3[2 * $j2 + 1]);
                let o = column_butterfly8([c0, c1, c2, c3, c4, c5, c6, c7], rot, hr2);
                o[0].store(y.add(2 * (2 * $j2)));
                o[1].store(y.add(2 * (4 + 2 * $j2)));
                o[2].store(y.add(2 * (8 + 2 * $j2)));
                o[3].store(y.add(2 * (12 + 2 * $j2)));
                o[4].store(y.add(2 * (16 + 2 * $j2)));
                o[5].store(y.add(2 * (20 + 2 * $j2)));
                o[6].store(y.add(2 * (24 + 2 * $j2)));
                o[7].store(y.add(2 * (28 + 2 * $j2)));
            )*};
        }

        out!(0, 1);
    }
}

/// An 8-point FFT down 8 rows (`src/dst + i * stride` scalars), in place or not.
///
/// # Safety
///
/// Every `src`/`dst + i * stride`, `i < 8`, is valid for `V::LANES` scalars.
#[inline(always)]
unsafe fn vertical8<V>(src: *const V::Element, dst: *mut V::Element, stride: usize, rot: V, hr2: V)
where
    V: FloatVector + BitwiseVector + Swizzle<<V as GenericVector>::Lanes>,
{
    unsafe {
        let rows = [
            V::load(src),
            V::load(src.add(stride)),
            V::load(src.add(2 * stride)),
            V::load(src.add(3 * stride)),
            V::load(src.add(4 * stride)),
            V::load(src.add(5 * stride)),
            V::load(src.add(6 * stride)),
            V::load(src.add(7 * stride)),
        ];
        let o = column_butterfly8(rows, rot, hr2);
        o[0].store(dst);
        o[1].store(dst.add(stride));
        o[2].store(dst.add(2 * stride));
        o[3].store(dst.add(3 * stride));
        o[4].store(dst.add(4 * stride));
        o[5].store(dst.add(5 * stride));
        o[6].store(dst.add(6 * stride));
        o[7].store(dst.add(7 * stride));
    }
}

/// `N = 8 x M` (`M` in {8, 16, 32}) in two phases.
///
/// Phase 1, per column pair `cs`: load the 8 rows `x[M r + 2 cs ..]`, [`column_butterfly8`],
/// twiddle, 2x2-transpose into `k1` pairs, and store so that `scratch[8 n2 + k1] = Y[k1, n2]`.
/// Phase 2, per `k1` pair: a vertical `M`-point FFT down `scratch` (rows of 8 complex = 16
/// scalars apart), writing `X[k1 + 8 k2]` straight to `y` (`x` itself in place).
///
/// # Safety
///
/// `x`, `y` and `scratch` each hold `16 M` scalars, `x` and `y` equal or disjoint, `scratch`
/// distinct from both, and `wr`/`wi` hold [`slots`]`(8 M)` slots.
#[inline(always)]
unsafe fn mixed8<V, const M: usize>(
    x: *const V::Element,
    y: *mut V::Element,
    scratch: *mut V::Element,
    wr: *const V::Element,
    wi: *const V::Element,
    rot: V,
    hr2: V,
) where
    V: FloatVector + BitwiseVector + Swizzle<<V as GenericVector>::Lanes>,
{
    unsafe {
        let mut cs = 0;
        while cs < M / 2 {
            let p = x.add(4 * cs);
            let rows = [
                V::load(p),
                V::load(p.add(2 * M)),
                V::load(p.add(4 * M)),
                V::load(p.add(6 * M)),
                V::load(p.add(8 * M)),
                V::load(p.add(10 * M)),
                V::load(p.add(12 * M)),
                V::load(p.add(14 * M)),
            ];
            let mid = column_butterfly8(rows, rot, hr2);

            let (r, i) = (wr.add(28 * cs), wi.add(28 * cs));
            let mid = [
                mid[0],
                cmul(mid[1], V::load(r), V::load(i)),
                cmul(mid[2], V::load(r.add(4)), V::load(i.add(4))),
                cmul(mid[3], V::load(r.add(8)), V::load(i.add(8))),
                cmul(mid[4], V::load(r.add(12)), V::load(i.add(12))),
                cmul(mid[5], V::load(r.add(16)), V::load(i.add(16))),
                cmul(mid[6], V::load(r.add(20)), V::load(i.add(20))),
                cmul(mid[7], V::load(r.add(24)), V::load(i.add(24))),
            ];

            // Column 2cs starts at complex 16 cs, column 2cs+1 at 16 cs + 8, k1 pair j2 at +2 j2.
            let base = scratch.add(32 * cs);
            let (a, b) = transpose2(mid[0], mid[1]);
            a.store(base);
            b.store(base.add(16));
            let (a, b) = transpose2(mid[2], mid[3]);
            a.store(base.add(4));
            b.store(base.add(20));
            let (a, b) = transpose2(mid[4], mid[5]);
            a.store(base.add(8));
            b.store(base.add(24));
            let (a, b) = transpose2(mid[6], mid[7]);
            a.store(base.add(12));
            b.store(base.add(28));

            cs += 1;
        }

        // The splatted `W_M^e` row slots follow the column slots.
        let (rw, iw) = (wr.add(28 * (M / 2)), wi.add(28 * (M / 2)));

        let mut j2 = 0;
        while j2 < 4 {
            let src = scratch.add(4 * j2).cast_const();
            let dst = y.add(4 * j2);

            thermite::const_match! { M;
                8 => vertical8(src, dst, 16, rot, hr2),
                16 => vertical16(src, dst, 16, rot, hr2, rw, iw),
                _ => vertical32(src, dst, 16, rot, hr2, rw, iw),
            }

            j2 += 1;
        }
    }
}

/// `N = 512 = 16 x 32` in two phases.
///
/// Phase 1, per column pair `cs`: a vertical 16-point FFT down the 16 rows `x[32 r + 2 cs ..]`
/// into the same slots of `y` (staging), then twiddle, 2x2-transpose into `k1` pairs, and
/// store so that `scratch[16 n2 + k1] = Y[k1, n2]`. Phase 2, per `k1` pair: a vertical
/// 32-point FFT down `scratch` (rows of 16 complex = 32 scalars apart) into `y`.
///
/// # Safety
///
/// `x`, `y` and `scratch` each hold 1024 scalars, `x` and `y` equal or disjoint, `scratch`
/// distinct from both, and `wr`/`wi` hold [`slots`]`(512)` slots.
#[inline(always)]
unsafe fn mixed16x32<V>(
    x: *const V::Element,
    y: *mut V::Element,
    scratch: *mut V::Element,
    wr: *const V::Element,
    wi: *const V::Element,
    rot: V,
    hr2: V,
) where
    V: FloatVector + BitwiseVector + Swizzle<<V as GenericVector>::Lanes>,
{
    // 16 x 15 column slots, then 32 `W_32^e` rows, then 16 `W_16^e` rows.
    const COL: usize = 16 * 15;

    unsafe {
        let (r32, i32_) = (wr.add(4 * COL), wi.add(4 * COL));
        let (r16, i16_) = (wr.add(4 * (COL + 32)), wi.add(4 * (COL + 32)));

        let mut cs = 0;
        while cs < 16 {
            // Column pair `cs` owns its 16 row slots of `y` (phase 2 overwrites them), read
            // back just below.
            let stage = y.add(4 * cs);
            vertical16(x.add(4 * cs), stage, 64, rot, hr2, r16, i16_);

            let (r, i) = (wr.add(60 * cs), wi.add(60 * cs));
            let base = scratch.add(64 * cs);

            // Rows 2 j2 and 2 j2 + 1 (twiddle slot `k1 - 1`, row 0 is untwiddled).
            macro_rules! pair {
                ($($j2:literal),*) => {$(
                    let lo = if $j2 == 0 {
                        V::load(stage)
                    } else {
                        // Slot `2 j2 - 1`. `wrapping_sub` only so the dead `j2 == 0` arm compiles.
                        let t = (8usize * $j2).wrapping_sub(4);
                        cmul(V::load(stage.add(128 * $j2)), V::load(r.add(t)), V::load(i.add(t)))
                    };
                    let hi = cmul(V::load(stage.add(128 * $j2 + 64)), V::load(r.add(8 * $j2)), V::load(i.add(8 * $j2)));
                    let (a, b) = transpose2(lo, hi);
                    a.store(base.add(4 * $j2));
                    b.store(base.add(32 + 4 * $j2));
                )*};
            }

            pair!(0, 1, 2, 3, 4, 5, 6, 7);

            cs += 1;
        }

        let mut j2 = 0;
        while j2 < 8 {
            vertical32(scratch.add(4 * j2).cast_const(), y.add(4 * j2), 32, rot, hr2, r32, i32_);
            j2 += 1;
        }
    }
}

/// Run the size-`n` in-register codelet (`n` in {8, 16, 32}) on `scalars` in place.
/// **Only valid when `V::LANES == 4`.**
///
/// # Panics
///
/// Panics if the lane count, `n`, or a buffer length does not match.
#[inline(always)]
pub fn run_codelet<V>(n: usize, scalars: &mut [V::Element], tw_r: &[V::Element], tw_i: &[V::Element], dir: Direction)
where
    V: FloatVector + BitwiseVector + Swizzle<<V as GenericVector>::Lanes>,
    V::Element: FftReal,
{
    match n {
        8 => run_codelet_n::<V, 8>(scalars, tw_r, tw_i, dir),
        16 => run_codelet_n::<V, 16>(scalars, tw_r, tw_i, dir),
        32 => run_codelet_n::<V, 32>(scalars, tw_r, tw_i, dir),
        _ => panic!("no in-register C=2 codelet of this length"),
    }
}

/// [`run_codelet`] at a compile-time size: each instantiation carries only its own codelet.
///
/// # Panics
///
/// Panics if the lane count, `N`, or a buffer length does not match.
#[inline(always)]
pub fn run_codelet_n<V, const N: usize>(scalars: &mut [V::Element], tw_r: &[V::Element], tw_i: &[V::Element], dir: Direction)
where
    V: FloatVector + BitwiseVector + Swizzle<<V as GenericVector>::Lanes>,
    V::Element: FftReal,
{
    assert!(scalars.len() >= 2 * N, "C=2 codelet buffers do not match N={N}");
    let x = scalars.as_mut_ptr();
    // SAFETY: in place over the checked buffer.
    unsafe { run_codelet_n_to::<V, N>(x, x, tw_r, tw_i, dir) }
}

/// [`run_codelet_n`] from the AoS signal at `x` to `y`.
///
/// # Safety
///
/// `x` and `y` are each valid for `2 N` scalars and equal or disjoint.
///
/// # Panics
///
/// Panics if the lane count, `N`, or a table length does not match.
#[inline(always)]
pub unsafe fn run_codelet_n_to<V, const N: usize>(
    x: *const V::Element,
    y: *mut V::Element,
    tw_r: &[V::Element],
    tw_i: &[V::Element],
    dir: Direction,
) where
    V: FloatVector + BitwiseVector + Swizzle<<V as GenericVector>::Lanes>,
    V::Element: FftReal,
{
    assert!(
        V::LANES == C2_LANES
            && covers(N)
            && !needs_scratch(N)
            && tw_r.len() >= slots(N) * C2_LANES
            && tw_i.len() >= slots(N) * C2_LANES,
        "C=2 codelet buffers do not match N={N}"
    );

    let rot = rotation::<V>(dir);
    let (r, i) = (tw_r.as_ptr(), tw_i.as_ptr());

    // SAFETY: the lane count and the tables are checked just above, `x`/`y` per the contract.
    unsafe {
        thermite::const_match! { N;
            8 => codelet8::<V>(x, y, r, i, rot),
            16 => codelet16::<V>(x, y, r, i, rot),
            32 => codelet32::<V>(x, y, r, i, rot, half_root2::<V>()),
            _ => unreachable!(),
        }
    }
}

/// Run the two-phase size-`n` codelet (`n` in {64, 128, 256, 512}), which needs `scratch`
/// (`2 * n` scalars). **Only valid when `V::LANES == 4`.**
///
/// # Panics
///
/// Panics if the lane count, `n`, or a buffer length does not match.
#[inline(always)]
pub fn run_mixed<V>(
    n: usize,
    scalars: &mut [V::Element],
    scratch: &mut [V::Element],
    tw_r: &[V::Element],
    tw_i: &[V::Element],
    dir: Direction,
) where
    V: FloatVector + BitwiseVector + Swizzle<<V as GenericVector>::Lanes>,
    V::Element: FftReal,
{
    match n {
        64 => run_mixed_n::<V, 64>(scalars, scratch, tw_r, tw_i, dir),
        128 => run_mixed_n::<V, 128>(scalars, scratch, tw_r, tw_i, dir),
        256 => run_mixed_n::<V, 256>(scalars, scratch, tw_r, tw_i, dir),
        512 => run_mixed_n::<V, 512>(scalars, scratch, tw_r, tw_i, dir),
        _ => panic!("no mixed-radix C=2 codelet of this length"),
    }
}

/// [`run_mixed`] at a compile-time size: each instantiation carries only its own codelet.
///
/// # Panics
///
/// Panics if the lane count, `N`, or a buffer length does not match.
#[inline(always)]
pub fn run_mixed_n<V, const N: usize>(
    scalars: &mut [V::Element],
    scratch: &mut [V::Element],
    tw_r: &[V::Element],
    tw_i: &[V::Element],
    dir: Direction,
) where
    V: FloatVector + BitwiseVector + Swizzle<<V as GenericVector>::Lanes>,
    V::Element: FftReal,
{
    assert!(scalars.len() >= 2 * N, "C=2 mixed-radix codelet buffers do not match N={N}");
    let x = scalars.as_mut_ptr();
    // SAFETY: in place over the checked buffer.
    unsafe { run_mixed_n_to::<V, N>(x, x, scratch, tw_r, tw_i, dir) }
}

/// [`run_mixed_n`] from the AoS signal at `x` to `y`.
///
/// # Safety
///
/// `x` and `y` are each valid for `2 N` scalars and equal or disjoint, and distinct from
/// `scratch`.
///
/// # Panics
///
/// Panics if the lane count, `N`, `scratch` or a table length does not match.
#[inline(always)]
pub unsafe fn run_mixed_n_to<V, const N: usize>(
    x: *const V::Element,
    y: *mut V::Element,
    scratch: &mut [V::Element],
    tw_r: &[V::Element],
    tw_i: &[V::Element],
    dir: Direction,
) where
    V: FloatVector + BitwiseVector + Swizzle<<V as GenericVector>::Lanes>,
    V::Element: FftReal,
{
    assert!(
        V::LANES == C2_LANES
            && covers(N)
            && needs_scratch(N)
            && scratch.len() >= 2 * N
            && tw_r.len() >= slots(N) * C2_LANES
            && tw_i.len() >= slots(N) * C2_LANES,
        "C=2 mixed-radix codelet buffers do not match N={N}"
    );

    let rot = rotation::<V>(dir);
    let hr2 = half_root2::<V>();
    let (s, r, i) = (scratch.as_mut_ptr(), tw_r.as_ptr(), tw_i.as_ptr());

    // SAFETY: the lane count, `scratch` and the tables are checked just above, `x`/`y` per the
    // contract.
    unsafe {
        thermite::const_match! { N;
            64 => mixed8::<V, 8>(x, y, s, r, i, rot, hr2),
            128 => mixed8::<V, 16>(x, y, s, r, i, rot, hr2),
            256 => mixed8::<V, 32>(x, y, s, r, i, rot, hr2),
            512 => mixed16x32::<V>(x, y, s, r, i, rot, hr2),
            _ => unreachable!(),
        }
    }
}
