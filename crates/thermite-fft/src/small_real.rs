//! Straight-line real-input bodies (r2c / c2r) with the split / merge folded in, for small even
//! `N`: one call goes from the signal to the spectrum (or back) with no `N/2` complex plan, no copy
//! and no separate split or merge pass.
//!
//! Layout as [`crate::algorithm::real`]: the `N` reals are `h = N/2` values
//! `z_n = x_{2n} + i x_{2n+1}` (a free view of the signal), the spectrum is `X_0 ..= X_h`. A body
//! maps `h` values to `h` values: r2c takes `z` and returns `[X_0 + i X_h, X_1, .., X_{h-1}]`
//! (DC and Nyquist are real, so they share one value, and the store spreads them with zero
//! imaginary parts). c2r takes `[Re X_0 + i Re X_h, X_1, .., X_{h-1}]` (the DC / Nyquist imaginary
//! parts are ignored, as everywhere) and returns `z`, unnormalized (`c2r(r2c(x)) = N x`).
//!
//! Two forms: planar `Complex<V>` blocks ([`run_real_planar`], the lane-batched `RealPlan`) and
//! interleaved packed registers ([`r2c_single`] / [`c2r_single`], `RealSinglePlan`, one complex per
//! register as [`crate::small::run`]). Each body serves one direction, so its table is built for
//! that direction (forward for r2c, inverse for c2r) and a conjugate costs nothing in planar form.
//!
//! Written by `python gen_dag.py write-real` (`python/fft_small/`), every program checked against
//! an mpmath DFT of the real signal. Regenerate rather than hand-edit.

use alloc::boxed::Box;
use alloc::vec::Vec;

use thermite::prelude::*;
use thermite_complex::prelude::ComplexVector;

use crate::algorithm::stockham::RealElement;
use crate::interleaved::swap_re_im;
use crate::small::{K, Packed, build_table_from, kc, ld, st};
use crate::{Direction, FftReal};

/// Whether packed (single-signal) real bodies exist for length `n`.
#[must_use]
pub const fn real_covers(n: usize) -> bool {
    matches!(n, 4 | 6 | 8 | 10 | 12 | 14 | 16 | 18 | 20 | 22 | 24)
}

/// Whether a planar (lane-batched) real body exists for length `n`, r2c (`fwd`) or c2r: the
/// lengths where it beats the complex plan plus split / merge pass.
#[must_use]
pub const fn real_planar_covers(n: usize, fwd: bool) -> bool {
    matches!((n, fwd), (4, true) | (4, false) | (6, true) | (6, false) | (8, true) | (8, false) | (10, true) | (10, false) | (12, true) | (12, false) | (14, true) | (14, false) | (16, true) | (16, false) | (18, true) | (20, true) | (20, false))
}

/// The planar table of length `n` for `dir` (forward = r2c, inverse = c2r): one splat-ready
/// scalar per constant, `Cos(p, q)` = cos, `Sin(p, q)` = `sigma sin`.
///
/// # Panics
///
/// Panics unless [`real_planar_covers`]`(n, dir == Forward)`.
#[must_use]
pub fn build_real_planar_table<E: FftReal>(n: usize, dir: Direction) -> Box<[E]> {
    let zero = E::from_f64(0.0);
    planar_table(n, matches!(dir, Direction::Forward))
        .iter()
        .map(|k| match *k {
            K::Cos(p, q) => E::twiddle(p, q, Direction::Forward).re,
            K::Sin(p, q) => zero - E::twiddle(p, q, dir).im,
            K::Rot | K::NegRot => unreachable!("planar tables hold no sign masks"),
        })
        .collect::<Vec<_>>()
        .into_boxed_slice()
}

/// The packed table of length `n` for `dir` at two lanes ([`crate::small::build_table`]'s
/// layout), for [`r2c_single`] / [`c2r_single`].
///
/// # Panics
///
/// Panics unless [`real_covers`]`(n)`.
#[must_use]
pub fn build_real_packed_table<E: FftReal>(n: usize, dir: Direction) -> Box<[E]> {
    build_table_from(packed_table(n, matches!(dir, Direction::Forward)), dir, 2)
}

/// The lane-batched real transform of length `n` from `src` to `dst`: r2c (`fwd`, `n/2` signal
/// blocks to `n/2 + 1` spectrum blocks) or c2r (the reverse), every output times `scale` when
/// given. `k` is [`build_real_planar_table`]`(n, ..)` for the same direction.
///
/// # Panics
///
/// Panics unless [`real_planar_covers`]`(n, fwd)` and the buffers and table match.
#[thermite::dispatch(C, outline)]
pub(crate) fn run_real_planar<C: ComplexVector>(
    n: usize,
    fwd: bool,
    src: &[C],
    dst: &mut [C],
    k: &[RealElement<C>],
    scale: Option<C::Real>,
) where
    RealElement<C>: FftReal,
{
    let h = n / 2;
    let (ns, nd) = if fwd { (h, h + 1) } else { (h + 1, h) };
    assert!(
        real_planar_covers(n, fwd) && src.len() == ns && dst.len() == nd && k.len() == planar_table(n, fwd).len(),
        "real body buffers do not match N={n}"
    );

    let (s, d) = (src.as_ptr(), dst.as_mut_ptr());
    // SAFETY: the lengths are checked just above.
    unsafe {
        match (n, fwd) {
            (4, true) => run_r2c4::<C>(s, d, k, scale),
            (4, false) => run_c2r4::<C>(s, d, k, scale),
            (6, true) => run_r2c6::<C>(s, d, k, scale),
            (6, false) => run_c2r6::<C>(s, d, k, scale),
            (8, true) => run_r2c8::<C>(s, d, k, scale),
            (8, false) => run_c2r8::<C>(s, d, k, scale),
            (10, true) => run_r2c10::<C>(s, d, k, scale),
            (10, false) => run_c2r10::<C>(s, d, k, scale),
            (12, true) => run_r2c12::<C>(s, d, k, scale),
            (12, false) => run_c2r12::<C>(s, d, k, scale),
            (14, true) => run_r2c14::<C>(s, d, k, scale),
            (14, false) => run_c2r14::<C>(s, d, k, scale),
            (16, true) => run_r2c16::<C>(s, d, k, scale),
            (16, false) => run_c2r16::<C>(s, d, k, scale),
            (18, true) => run_r2c18::<C>(s, d, k, scale),
            (20, true) => run_r2c20::<C>(s, d, k, scale),
            (20, false) => run_c2r20::<C>(s, d, k, scale),
            _ => unreachable!(),
        }
    }
}

const fn planar_table(n: usize, fwd: bool) -> &'static [K] {
    match (n, fwd) {
        (4, true) => RTABLE_R2C4,
        (4, false) => RTABLE_C2R4,
        (6, true) => RTABLE_R2C6,
        (6, false) => RTABLE_C2R6,
        (8, true) => RTABLE_R2C8,
        (8, false) => RTABLE_C2R8,
        (10, true) => RTABLE_R2C10,
        (10, false) => RTABLE_C2R10,
        (12, true) => RTABLE_R2C12,
        (12, false) => RTABLE_C2R12,
        (14, true) => RTABLE_R2C14,
        (14, false) => RTABLE_C2R14,
        (16, true) => RTABLE_R2C16,
        (16, false) => RTABLE_C2R16,
        (18, true) => RTABLE_R2C18,
        (20, true) => RTABLE_R2C20,
        (20, false) => RTABLE_C2R20,
        _ => panic!("no real body for N"),
    }
}

const fn packed_table(n: usize, fwd: bool) -> &'static [K] {
    match (n, fwd) {
        (4, true) => RTABLE_PR2C4,
        (4, false) => RTABLE_PC2R4,
        (6, true) => RTABLE_PR2C6,
        (6, false) => RTABLE_PC2R6,
        (8, true) => RTABLE_PR2C8,
        (8, false) => RTABLE_PC2R8,
        (10, true) => RTABLE_PR2C10,
        (10, false) => RTABLE_PC2R10,
        (12, true) => RTABLE_PR2C12,
        (12, false) => RTABLE_PC2R12,
        (14, true) => RTABLE_PR2C14,
        (14, false) => RTABLE_PC2R14,
        (16, true) => RTABLE_PR2C16,
        (16, false) => RTABLE_PC2R16,
        (18, true) => RTABLE_PR2C18,
        (18, false) => RTABLE_PC2R18,
        (20, true) => RTABLE_PR2C20,
        (20, false) => RTABLE_PC2R20,
        (22, true) => RTABLE_PR2C22,
        (22, false) => RTABLE_PC2R22,
        (24, true) => RTABLE_PR2C24,
        (24, false) => RTABLE_PC2R24,
        _ => panic!("no real body for N"),
    }
}

/// One r2c of length `N` on packed registers: `N` reals at `x` to `N/2 + 1` interleaved
/// complexes at `out`, each times `scale` when given. `HALF` as [`crate::small::run`].
///
/// # Safety
///
/// [`real_covers`]`(N)`, `x` holds `N` reals and `out` `N + 2`, `k` is
/// [`build_real_packed_table`]`(N, Forward)`, and `V` has two lanes unless `HALF`.
#[inline(always)]
pub(crate) unsafe fn r2c_single<V: Packed, const HALF: bool, const N: usize>(
    x: *const V::Element,
    out: *mut V::Element,
    k: *const V::Element,
    scale: Option<V>,
    zero: V::Element,
) {
    unsafe {
        thermite::const_match! { N;
            4 => {
                let y = pr2c4::<V, HALF>([ld::<V, HALF>(x.add(0)), ld::<V, HALF>(x.add(2))], k);
                let y = match scale { Some(s) => [y[0] * s, y[1] * s], None => y };
                store_dc_ny::<V, HALF>(out, 2, y[0], zero);
                st::<V, HALF>(out.add(2), y[1]);
            },
            6 => {
                let y = pr2c6::<V, HALF>([ld::<V, HALF>(x.add(0)), ld::<V, HALF>(x.add(2)), ld::<V, HALF>(x.add(4))], k);
                let y = match scale { Some(s) => [y[0] * s, y[1] * s, y[2] * s], None => y };
                store_dc_ny::<V, HALF>(out, 3, y[0], zero);
                st::<V, HALF>(out.add(2), y[1]);
                st::<V, HALF>(out.add(4), y[2]);
            },
            8 => {
                let y = pr2c8::<V, HALF>([ld::<V, HALF>(x.add(0)), ld::<V, HALF>(x.add(2)), ld::<V, HALF>(x.add(4)), ld::<V, HALF>(x.add(6))], k);
                let y = match scale { Some(s) => [y[0] * s, y[1] * s, y[2] * s, y[3] * s], None => y };
                store_dc_ny::<V, HALF>(out, 4, y[0], zero);
                st::<V, HALF>(out.add(2), y[1]);
                st::<V, HALF>(out.add(4), y[2]);
                st::<V, HALF>(out.add(6), y[3]);
            },
            10 => {
                let y = pr2c10::<V, HALF>([ld::<V, HALF>(x.add(0)), ld::<V, HALF>(x.add(2)), ld::<V, HALF>(x.add(4)), ld::<V, HALF>(x.add(6)), ld::<V, HALF>(x.add(8))], k);
                let y = match scale { Some(s) => [y[0] * s, y[1] * s, y[2] * s, y[3] * s, y[4] * s], None => y };
                store_dc_ny::<V, HALF>(out, 5, y[0], zero);
                st::<V, HALF>(out.add(2), y[1]);
                st::<V, HALF>(out.add(4), y[2]);
                st::<V, HALF>(out.add(6), y[3]);
                st::<V, HALF>(out.add(8), y[4]);
            },
            12 => {
                let y = pr2c12::<V, HALF>([ld::<V, HALF>(x.add(0)), ld::<V, HALF>(x.add(2)), ld::<V, HALF>(x.add(4)), ld::<V, HALF>(x.add(6)), ld::<V, HALF>(x.add(8)), ld::<V, HALF>(x.add(10))], k);
                let y = match scale { Some(s) => [y[0] * s, y[1] * s, y[2] * s, y[3] * s, y[4] * s, y[5] * s], None => y };
                store_dc_ny::<V, HALF>(out, 6, y[0], zero);
                st::<V, HALF>(out.add(2), y[1]);
                st::<V, HALF>(out.add(4), y[2]);
                st::<V, HALF>(out.add(6), y[3]);
                st::<V, HALF>(out.add(8), y[4]);
                st::<V, HALF>(out.add(10), y[5]);
            },
            14 => {
                let y = pr2c14::<V, HALF>([ld::<V, HALF>(x.add(0)), ld::<V, HALF>(x.add(2)), ld::<V, HALF>(x.add(4)), ld::<V, HALF>(x.add(6)), ld::<V, HALF>(x.add(8)), ld::<V, HALF>(x.add(10)), ld::<V, HALF>(x.add(12))], k);
                let y = match scale { Some(s) => [y[0] * s, y[1] * s, y[2] * s, y[3] * s, y[4] * s, y[5] * s, y[6] * s], None => y };
                store_dc_ny::<V, HALF>(out, 7, y[0], zero);
                st::<V, HALF>(out.add(2), y[1]);
                st::<V, HALF>(out.add(4), y[2]);
                st::<V, HALF>(out.add(6), y[3]);
                st::<V, HALF>(out.add(8), y[4]);
                st::<V, HALF>(out.add(10), y[5]);
                st::<V, HALF>(out.add(12), y[6]);
            },
            16 => {
                let y = pr2c16::<V, HALF>([ld::<V, HALF>(x.add(0)), ld::<V, HALF>(x.add(2)), ld::<V, HALF>(x.add(4)), ld::<V, HALF>(x.add(6)), ld::<V, HALF>(x.add(8)), ld::<V, HALF>(x.add(10)), ld::<V, HALF>(x.add(12)), ld::<V, HALF>(x.add(14))], k);
                let y = match scale { Some(s) => [y[0] * s, y[1] * s, y[2] * s, y[3] * s, y[4] * s, y[5] * s, y[6] * s, y[7] * s], None => y };
                store_dc_ny::<V, HALF>(out, 8, y[0], zero);
                st::<V, HALF>(out.add(2), y[1]);
                st::<V, HALF>(out.add(4), y[2]);
                st::<V, HALF>(out.add(6), y[3]);
                st::<V, HALF>(out.add(8), y[4]);
                st::<V, HALF>(out.add(10), y[5]);
                st::<V, HALF>(out.add(12), y[6]);
                st::<V, HALF>(out.add(14), y[7]);
            },
            18 => {
                let y = pr2c18::<V, HALF>([ld::<V, HALF>(x.add(0)), ld::<V, HALF>(x.add(2)), ld::<V, HALF>(x.add(4)), ld::<V, HALF>(x.add(6)), ld::<V, HALF>(x.add(8)), ld::<V, HALF>(x.add(10)), ld::<V, HALF>(x.add(12)), ld::<V, HALF>(x.add(14)), ld::<V, HALF>(x.add(16))], k);
                let y = match scale { Some(s) => [y[0] * s, y[1] * s, y[2] * s, y[3] * s, y[4] * s, y[5] * s, y[6] * s, y[7] * s, y[8] * s], None => y };
                store_dc_ny::<V, HALF>(out, 9, y[0], zero);
                st::<V, HALF>(out.add(2), y[1]);
                st::<V, HALF>(out.add(4), y[2]);
                st::<V, HALF>(out.add(6), y[3]);
                st::<V, HALF>(out.add(8), y[4]);
                st::<V, HALF>(out.add(10), y[5]);
                st::<V, HALF>(out.add(12), y[6]);
                st::<V, HALF>(out.add(14), y[7]);
                st::<V, HALF>(out.add(16), y[8]);
            },
            20 => {
                let y = pr2c20::<V, HALF>([ld::<V, HALF>(x.add(0)), ld::<V, HALF>(x.add(2)), ld::<V, HALF>(x.add(4)), ld::<V, HALF>(x.add(6)), ld::<V, HALF>(x.add(8)), ld::<V, HALF>(x.add(10)), ld::<V, HALF>(x.add(12)), ld::<V, HALF>(x.add(14)), ld::<V, HALF>(x.add(16)), ld::<V, HALF>(x.add(18))], k);
                let y = match scale { Some(s) => [y[0] * s, y[1] * s, y[2] * s, y[3] * s, y[4] * s, y[5] * s, y[6] * s, y[7] * s, y[8] * s, y[9] * s], None => y };
                store_dc_ny::<V, HALF>(out, 10, y[0], zero);
                st::<V, HALF>(out.add(2), y[1]);
                st::<V, HALF>(out.add(4), y[2]);
                st::<V, HALF>(out.add(6), y[3]);
                st::<V, HALF>(out.add(8), y[4]);
                st::<V, HALF>(out.add(10), y[5]);
                st::<V, HALF>(out.add(12), y[6]);
                st::<V, HALF>(out.add(14), y[7]);
                st::<V, HALF>(out.add(16), y[8]);
                st::<V, HALF>(out.add(18), y[9]);
            },
            22 => {
                let y = pr2c22::<V, HALF>([ld::<V, HALF>(x.add(0)), ld::<V, HALF>(x.add(2)), ld::<V, HALF>(x.add(4)), ld::<V, HALF>(x.add(6)), ld::<V, HALF>(x.add(8)), ld::<V, HALF>(x.add(10)), ld::<V, HALF>(x.add(12)), ld::<V, HALF>(x.add(14)), ld::<V, HALF>(x.add(16)), ld::<V, HALF>(x.add(18)), ld::<V, HALF>(x.add(20))], k);
                let y = match scale { Some(s) => [y[0] * s, y[1] * s, y[2] * s, y[3] * s, y[4] * s, y[5] * s, y[6] * s, y[7] * s, y[8] * s, y[9] * s, y[10] * s], None => y };
                store_dc_ny::<V, HALF>(out, 11, y[0], zero);
                st::<V, HALF>(out.add(2), y[1]);
                st::<V, HALF>(out.add(4), y[2]);
                st::<V, HALF>(out.add(6), y[3]);
                st::<V, HALF>(out.add(8), y[4]);
                st::<V, HALF>(out.add(10), y[5]);
                st::<V, HALF>(out.add(12), y[6]);
                st::<V, HALF>(out.add(14), y[7]);
                st::<V, HALF>(out.add(16), y[8]);
                st::<V, HALF>(out.add(18), y[9]);
                st::<V, HALF>(out.add(20), y[10]);
            },
            24 => {
                let y = pr2c24::<V, HALF>([ld::<V, HALF>(x.add(0)), ld::<V, HALF>(x.add(2)), ld::<V, HALF>(x.add(4)), ld::<V, HALF>(x.add(6)), ld::<V, HALF>(x.add(8)), ld::<V, HALF>(x.add(10)), ld::<V, HALF>(x.add(12)), ld::<V, HALF>(x.add(14)), ld::<V, HALF>(x.add(16)), ld::<V, HALF>(x.add(18)), ld::<V, HALF>(x.add(20)), ld::<V, HALF>(x.add(22))], k);
                let y = match scale { Some(s) => [y[0] * s, y[1] * s, y[2] * s, y[3] * s, y[4] * s, y[5] * s, y[6] * s, y[7] * s, y[8] * s, y[9] * s, y[10] * s, y[11] * s], None => y };
                store_dc_ny::<V, HALF>(out, 12, y[0], zero);
                st::<V, HALF>(out.add(2), y[1]);
                st::<V, HALF>(out.add(4), y[2]);
                st::<V, HALF>(out.add(6), y[3]);
                st::<V, HALF>(out.add(8), y[4]);
                st::<V, HALF>(out.add(10), y[5]);
                st::<V, HALF>(out.add(12), y[6]);
                st::<V, HALF>(out.add(14), y[7]);
                st::<V, HALF>(out.add(16), y[8]);
                st::<V, HALF>(out.add(18), y[9]);
                st::<V, HALF>(out.add(20), y[10]);
                st::<V, HALF>(out.add(22), y[11]);
            },
            _ => {
                unreachable!("no real body for N")
            },
        }
    }
}

/// One c2r of length `N` on packed registers: `N/2 + 1` interleaved complexes at `inp` to `N`
/// reals at `out`, each times `scale` when given.
///
/// # Safety
///
/// As [`r2c_single`], with `inp` holding `N + 2` reals and `k` the inverse table.
#[inline(always)]
pub(crate) unsafe fn c2r_single<V: Packed, const HALF: bool, const N: usize>(
    inp: *const V::Element,
    out: *mut V::Element,
    k: *const V::Element,
    scale: Option<V>,
    zero: V::Element,
) {
    unsafe {
        thermite::const_match! { N;
            4 => {
                let y = pc2r4::<V, HALF>([load_dc_ny::<V, HALF>(inp, 2), ld::<V, HALF>(inp.add(2))], k);
                let y = match scale { Some(s) => [y[0] * s, y[1] * s], None => y };
                let _ = zero;
                st::<V, HALF>(out.add(0), y[0]);
                st::<V, HALF>(out.add(2), y[1]);
            },
            6 => {
                let y = pc2r6::<V, HALF>([load_dc_ny::<V, HALF>(inp, 3), ld::<V, HALF>(inp.add(2)), ld::<V, HALF>(inp.add(4))], k);
                let y = match scale { Some(s) => [y[0] * s, y[1] * s, y[2] * s], None => y };
                let _ = zero;
                st::<V, HALF>(out.add(0), y[0]);
                st::<V, HALF>(out.add(2), y[1]);
                st::<V, HALF>(out.add(4), y[2]);
            },
            8 => {
                let y = pc2r8::<V, HALF>([load_dc_ny::<V, HALF>(inp, 4), ld::<V, HALF>(inp.add(2)), ld::<V, HALF>(inp.add(4)), ld::<V, HALF>(inp.add(6))], k);
                let y = match scale { Some(s) => [y[0] * s, y[1] * s, y[2] * s, y[3] * s], None => y };
                let _ = zero;
                st::<V, HALF>(out.add(0), y[0]);
                st::<V, HALF>(out.add(2), y[1]);
                st::<V, HALF>(out.add(4), y[2]);
                st::<V, HALF>(out.add(6), y[3]);
            },
            10 => {
                let y = pc2r10::<V, HALF>([load_dc_ny::<V, HALF>(inp, 5), ld::<V, HALF>(inp.add(2)), ld::<V, HALF>(inp.add(4)), ld::<V, HALF>(inp.add(6)), ld::<V, HALF>(inp.add(8))], k);
                let y = match scale { Some(s) => [y[0] * s, y[1] * s, y[2] * s, y[3] * s, y[4] * s], None => y };
                let _ = zero;
                st::<V, HALF>(out.add(0), y[0]);
                st::<V, HALF>(out.add(2), y[1]);
                st::<V, HALF>(out.add(4), y[2]);
                st::<V, HALF>(out.add(6), y[3]);
                st::<V, HALF>(out.add(8), y[4]);
            },
            12 => {
                let y = pc2r12::<V, HALF>([load_dc_ny::<V, HALF>(inp, 6), ld::<V, HALF>(inp.add(2)), ld::<V, HALF>(inp.add(4)), ld::<V, HALF>(inp.add(6)), ld::<V, HALF>(inp.add(8)), ld::<V, HALF>(inp.add(10))], k);
                let y = match scale { Some(s) => [y[0] * s, y[1] * s, y[2] * s, y[3] * s, y[4] * s, y[5] * s], None => y };
                let _ = zero;
                st::<V, HALF>(out.add(0), y[0]);
                st::<V, HALF>(out.add(2), y[1]);
                st::<V, HALF>(out.add(4), y[2]);
                st::<V, HALF>(out.add(6), y[3]);
                st::<V, HALF>(out.add(8), y[4]);
                st::<V, HALF>(out.add(10), y[5]);
            },
            14 => {
                let y = pc2r14::<V, HALF>([load_dc_ny::<V, HALF>(inp, 7), ld::<V, HALF>(inp.add(2)), ld::<V, HALF>(inp.add(4)), ld::<V, HALF>(inp.add(6)), ld::<V, HALF>(inp.add(8)), ld::<V, HALF>(inp.add(10)), ld::<V, HALF>(inp.add(12))], k);
                let y = match scale { Some(s) => [y[0] * s, y[1] * s, y[2] * s, y[3] * s, y[4] * s, y[5] * s, y[6] * s], None => y };
                let _ = zero;
                st::<V, HALF>(out.add(0), y[0]);
                st::<V, HALF>(out.add(2), y[1]);
                st::<V, HALF>(out.add(4), y[2]);
                st::<V, HALF>(out.add(6), y[3]);
                st::<V, HALF>(out.add(8), y[4]);
                st::<V, HALF>(out.add(10), y[5]);
                st::<V, HALF>(out.add(12), y[6]);
            },
            16 => {
                let y = pc2r16::<V, HALF>([load_dc_ny::<V, HALF>(inp, 8), ld::<V, HALF>(inp.add(2)), ld::<V, HALF>(inp.add(4)), ld::<V, HALF>(inp.add(6)), ld::<V, HALF>(inp.add(8)), ld::<V, HALF>(inp.add(10)), ld::<V, HALF>(inp.add(12)), ld::<V, HALF>(inp.add(14))], k);
                let y = match scale { Some(s) => [y[0] * s, y[1] * s, y[2] * s, y[3] * s, y[4] * s, y[5] * s, y[6] * s, y[7] * s], None => y };
                let _ = zero;
                st::<V, HALF>(out.add(0), y[0]);
                st::<V, HALF>(out.add(2), y[1]);
                st::<V, HALF>(out.add(4), y[2]);
                st::<V, HALF>(out.add(6), y[3]);
                st::<V, HALF>(out.add(8), y[4]);
                st::<V, HALF>(out.add(10), y[5]);
                st::<V, HALF>(out.add(12), y[6]);
                st::<V, HALF>(out.add(14), y[7]);
            },
            18 => {
                let y = pc2r18::<V, HALF>([load_dc_ny::<V, HALF>(inp, 9), ld::<V, HALF>(inp.add(2)), ld::<V, HALF>(inp.add(4)), ld::<V, HALF>(inp.add(6)), ld::<V, HALF>(inp.add(8)), ld::<V, HALF>(inp.add(10)), ld::<V, HALF>(inp.add(12)), ld::<V, HALF>(inp.add(14)), ld::<V, HALF>(inp.add(16))], k);
                let y = match scale { Some(s) => [y[0] * s, y[1] * s, y[2] * s, y[3] * s, y[4] * s, y[5] * s, y[6] * s, y[7] * s, y[8] * s], None => y };
                let _ = zero;
                st::<V, HALF>(out.add(0), y[0]);
                st::<V, HALF>(out.add(2), y[1]);
                st::<V, HALF>(out.add(4), y[2]);
                st::<V, HALF>(out.add(6), y[3]);
                st::<V, HALF>(out.add(8), y[4]);
                st::<V, HALF>(out.add(10), y[5]);
                st::<V, HALF>(out.add(12), y[6]);
                st::<V, HALF>(out.add(14), y[7]);
                st::<V, HALF>(out.add(16), y[8]);
            },
            20 => {
                let y = pc2r20::<V, HALF>([load_dc_ny::<V, HALF>(inp, 10), ld::<V, HALF>(inp.add(2)), ld::<V, HALF>(inp.add(4)), ld::<V, HALF>(inp.add(6)), ld::<V, HALF>(inp.add(8)), ld::<V, HALF>(inp.add(10)), ld::<V, HALF>(inp.add(12)), ld::<V, HALF>(inp.add(14)), ld::<V, HALF>(inp.add(16)), ld::<V, HALF>(inp.add(18))], k);
                let y = match scale { Some(s) => [y[0] * s, y[1] * s, y[2] * s, y[3] * s, y[4] * s, y[5] * s, y[6] * s, y[7] * s, y[8] * s, y[9] * s], None => y };
                let _ = zero;
                st::<V, HALF>(out.add(0), y[0]);
                st::<V, HALF>(out.add(2), y[1]);
                st::<V, HALF>(out.add(4), y[2]);
                st::<V, HALF>(out.add(6), y[3]);
                st::<V, HALF>(out.add(8), y[4]);
                st::<V, HALF>(out.add(10), y[5]);
                st::<V, HALF>(out.add(12), y[6]);
                st::<V, HALF>(out.add(14), y[7]);
                st::<V, HALF>(out.add(16), y[8]);
                st::<V, HALF>(out.add(18), y[9]);
            },
            22 => {
                let y = pc2r22::<V, HALF>([load_dc_ny::<V, HALF>(inp, 11), ld::<V, HALF>(inp.add(2)), ld::<V, HALF>(inp.add(4)), ld::<V, HALF>(inp.add(6)), ld::<V, HALF>(inp.add(8)), ld::<V, HALF>(inp.add(10)), ld::<V, HALF>(inp.add(12)), ld::<V, HALF>(inp.add(14)), ld::<V, HALF>(inp.add(16)), ld::<V, HALF>(inp.add(18)), ld::<V, HALF>(inp.add(20))], k);
                let y = match scale { Some(s) => [y[0] * s, y[1] * s, y[2] * s, y[3] * s, y[4] * s, y[5] * s, y[6] * s, y[7] * s, y[8] * s, y[9] * s, y[10] * s], None => y };
                let _ = zero;
                st::<V, HALF>(out.add(0), y[0]);
                st::<V, HALF>(out.add(2), y[1]);
                st::<V, HALF>(out.add(4), y[2]);
                st::<V, HALF>(out.add(6), y[3]);
                st::<V, HALF>(out.add(8), y[4]);
                st::<V, HALF>(out.add(10), y[5]);
                st::<V, HALF>(out.add(12), y[6]);
                st::<V, HALF>(out.add(14), y[7]);
                st::<V, HALF>(out.add(16), y[8]);
                st::<V, HALF>(out.add(18), y[9]);
                st::<V, HALF>(out.add(20), y[10]);
            },
            24 => {
                let y = pc2r24::<V, HALF>([load_dc_ny::<V, HALF>(inp, 12), ld::<V, HALF>(inp.add(2)), ld::<V, HALF>(inp.add(4)), ld::<V, HALF>(inp.add(6)), ld::<V, HALF>(inp.add(8)), ld::<V, HALF>(inp.add(10)), ld::<V, HALF>(inp.add(12)), ld::<V, HALF>(inp.add(14)), ld::<V, HALF>(inp.add(16)), ld::<V, HALF>(inp.add(18)), ld::<V, HALF>(inp.add(20)), ld::<V, HALF>(inp.add(22))], k);
                let y = match scale { Some(s) => [y[0] * s, y[1] * s, y[2] * s, y[3] * s, y[4] * s, y[5] * s, y[6] * s, y[7] * s, y[8] * s, y[9] * s, y[10] * s, y[11] * s], None => y };
                let _ = zero;
                st::<V, HALF>(out.add(0), y[0]);
                st::<V, HALF>(out.add(2), y[1]);
                st::<V, HALF>(out.add(4), y[2]);
                st::<V, HALF>(out.add(6), y[3]);
                st::<V, HALF>(out.add(8), y[4]);
                st::<V, HALF>(out.add(10), y[5]);
                st::<V, HALF>(out.add(12), y[6]);
                st::<V, HALF>(out.add(14), y[7]);
                st::<V, HALF>(out.add(16), y[8]);
                st::<V, HALF>(out.add(18), y[9]);
                st::<V, HALF>(out.add(20), y[10]);
                st::<V, HALF>(out.add(22), y[11]);
            },
            _ => {
                unreachable!("no real body for N")
            },
        }
    }
}

/// Spreads an r2c body's first output `[X_0, X_h]` to bins 0 and `h` (`out`, `out + 2h`) with
/// zero imaginary parts.
#[inline(always)]
unsafe fn store_dc_ny<V: Packed, const HALF: bool>(out: *mut V::Element, h: usize, v: V, zero: V::Element) {
    unsafe {
        let mut t = core::mem::MaybeUninit::<[V::Element; 2]>::uninit();
        st::<V, true>(t.as_mut_ptr().cast(), v);
        let t = t.assume_init();
        *out = t[0];
        *out.add(1) = zero;
        *out.add(2 * h) = t[1];
        *out.add(2 * h + 1) = zero;
    }
}

/// `[Re X_0, Re X_h]` from bins 0 and `h` at `inp`, as a c2r body's first input.
#[inline(always)]
unsafe fn load_dc_ny<V: Packed, const HALF: bool>(inp: *const V::Element, h: usize) -> V {
    unsafe {
        let t = [*inp, *inp.add(2 * h)];
        ld::<V, true>(t.as_ptr())
    }
}

const RTABLE_R2C4: &[K] = &[];
const RTABLE_PR2C4: &[K] = &[K::Rot];
const RTABLE_C2R4: &[K] = &[];
const RTABLE_PC2R4: &[K] = &[K::Rot, K::Cos(1, 2)];
const RTABLE_R2C6: &[K] = &[K::Cos(1, 6), K::Sin(1, 6), K::Sin(1, 12)];
const RTABLE_PR2C6: &[K] = &[K::Rot, K::Cos(1, 6), K::Sin(1, 6), K::Sin(1, 12)];
const RTABLE_C2R6: &[K] = &[K::Sin(1, 6), K::Cos(1, 6)];
const RTABLE_PC2R6: &[K] = &[K::Rot, K::Sin(1, 6), K::Cos(1, 6), K::Cos(1, 2)];
const RTABLE_R2C8: &[K] = &[K::Sin(1, 12), K::Sin(1, 8), K::Cos(1, 8), K::Cos(1, 6)];
const RTABLE_PR2C8: &[K] = &[K::Rot, K::Sin(1, 12), K::Sin(1, 8), K::Cos(1, 8), K::Cos(1, 6)];
const RTABLE_C2R8: &[K] = &[K::Sin(1, 8), K::Cos(1, 8)];
const RTABLE_PC2R8: &[K] = &[K::Rot, K::Sin(1, 8), K::Cos(1, 8), K::Cos(1, 2)];
const RTABLE_R2C10: &[K] = &[K::Cos(1, 5), K::Cos(1, 10), K::Sin(1, 10), K::Sin(1, 5), K::Sin(1, 12), K::Cos(1, 6)];
const RTABLE_PR2C10: &[K] = &[K::Rot, K::Cos(1, 5), K::Cos(1, 10), K::Sin(1, 10), K::Sin(1, 5), K::Sin(1, 12), K::Cos(1, 6)];
const RTABLE_C2R10: &[K] = &[K::Sin(1, 5), K::Cos(1, 5), K::Sin(1, 10), K::Cos(1, 10)];
const RTABLE_PC2R10: &[K] = &[K::Rot, K::Sin(1, 5), K::Cos(1, 5), K::Sin(1, 10), K::Cos(1, 10), K::Cos(1, 2)];
const RTABLE_R2C12: &[K] = &[K::Cos(1, 6), K::Sin(1, 6), K::Sin(1, 12), K::Cos(1, 12)];
const RTABLE_PR2C12: &[K] = &[K::Rot, K::Cos(1, 6), K::Sin(1, 6), K::Sin(1, 12), K::Cos(1, 12)];
const RTABLE_C2R12: &[K] = &[K::Sin(1, 6), K::Cos(1, 6), K::Sin(1, 12), K::Cos(1, 12)];
const RTABLE_PC2R12: &[K] = &[K::Rot, K::Sin(1, 6), K::Cos(1, 6), K::Sin(1, 12), K::Cos(1, 12), K::Cos(1, 2)];
const RTABLE_R2C14: &[K] = &[K::Cos(1, 7), K::Cos(3, 14), K::Cos(1, 14), K::Sin(3, 14), K::Sin(1, 7), K::Sin(1, 14), K::Sin(1, 12), K::Cos(1, 6)];
const RTABLE_PR2C14: &[K] = &[K::Rot, K::Cos(1, 7), K::Cos(3, 14), K::Cos(1, 14), K::Sin(3, 14), K::Sin(1, 7), K::Sin(1, 14), K::Sin(1, 12), K::Cos(1, 6)];
const RTABLE_C2R14: &[K] = &[K::Sin(3, 14), K::Cos(3, 14), K::Sin(1, 7), K::Cos(1, 7), K::Sin(1, 14), K::Cos(1, 14)];
const RTABLE_PC2R14: &[K] = &[K::Rot, K::Sin(3, 14), K::Cos(3, 14), K::Sin(1, 7), K::Cos(1, 7), K::Sin(1, 14), K::Cos(1, 14), K::Cos(1, 2)];
const RTABLE_R2C16: &[K] = &[K::Sin(1, 8), K::Cos(1, 8), K::Sin(1, 12), K::Sin(1, 16), K::Cos(1, 16), K::Cos(1, 6), K::Sin(3, 16), K::Cos(3, 16)];
const RTABLE_PR2C16: &[K] = &[K::Rot, K::Sin(1, 8), K::Cos(1, 8), K::Sin(1, 12), K::Sin(1, 16), K::Cos(1, 16), K::Cos(1, 6), K::Sin(3, 16), K::Cos(3, 16)];
const RTABLE_C2R16: &[K] = &[K::Sin(1, 8), K::Cos(1, 8), K::Sin(1, 16), K::Cos(1, 16), K::Sin(3, 16), K::Cos(3, 16)];
const RTABLE_PC2R16: &[K] = &[K::Rot, K::Sin(1, 8), K::Cos(1, 8), K::Sin(1, 16), K::Cos(1, 16), K::Sin(3, 16), K::Cos(3, 16), K::Cos(1, 2)];
const RTABLE_R2C18: &[K] = &[K::Cos(1, 6), K::Sin(1, 6), K::Sin(1, 9), K::Cos(1, 9), K::Sin(2, 9), K::Cos(2, 9), K::Sin(1, 18), K::Cos(1, 18), K::Sin(1, 12)];
const RTABLE_PR2C18: &[K] = &[K::Rot, K::Cos(1, 6), K::Sin(1, 6), K::Sin(1, 9), K::Cos(1, 9), K::Sin(2, 9), K::Cos(2, 9), K::Sin(1, 18), K::Cos(1, 18), K::Sin(1, 12)];
const RTABLE_PC2R18: &[K] = &[K::Rot, K::Sin(1, 6), K::Cos(1, 6), K::Sin(1, 18), K::Cos(1, 18), K::Sin(1, 9), K::Cos(1, 9), K::Sin(2, 9), K::Cos(2, 9), K::Cos(1, 2)];
const RTABLE_R2C20: &[K] = &[K::Cos(1, 5), K::Cos(1, 10), K::Sin(1, 10), K::Sin(1, 5), K::Sin(1, 12), K::Sin(1, 20), K::Cos(1, 20), K::Cos(1, 6), K::Sin(3, 20), K::Cos(3, 20)];
const RTABLE_PR2C20: &[K] = &[K::Rot, K::Cos(1, 5), K::Cos(1, 10), K::Sin(1, 10), K::Sin(1, 5), K::Sin(1, 12), K::Sin(1, 20), K::Cos(1, 20), K::Cos(1, 6), K::Sin(3, 20), K::Cos(3, 20)];
const RTABLE_C2R20: &[K] = &[K::Sin(1, 5), K::Cos(1, 5), K::Sin(1, 10), K::Cos(1, 10), K::Sin(1, 20), K::Cos(1, 20), K::Sin(3, 20), K::Cos(3, 20)];
const RTABLE_PC2R20: &[K] = &[K::Rot, K::Sin(1, 5), K::Cos(1, 5), K::Sin(1, 10), K::Cos(1, 10), K::Sin(1, 20), K::Cos(1, 20), K::Sin(3, 20), K::Cos(3, 20), K::Cos(1, 2)];
const RTABLE_PR2C22: &[K] = &[K::Rot, K::Cos(1, 11), K::Cos(2, 11), K::Cos(5, 22), K::Cos(3, 22), K::Cos(1, 22), K::Sin(2, 11), K::Sin(1, 11), K::Sin(5, 22), K::Sin(3, 22), K::Sin(1, 22), K::Sin(1, 12), K::Cos(1, 6)];
const RTABLE_PC2R22: &[K] = &[K::Rot, K::Sin(5, 22), K::Cos(5, 22), K::Sin(2, 11), K::Cos(2, 11), K::Sin(3, 22), K::Cos(3, 22), K::Sin(1, 11), K::Cos(1, 11), K::Sin(1, 22), K::Cos(1, 22), K::Cos(1, 2)];
const RTABLE_PR2C24: &[K] = &[K::Rot, K::Cos(1, 6), K::Sin(1, 6), K::Sin(1, 12), K::Sin(1, 24), K::Cos(1, 24), K::Cos(1, 12), K::Sin(1, 8), K::Cos(1, 8), K::Sin(5, 24), K::Cos(5, 24)];
const RTABLE_PC2R24: &[K] = &[K::Rot, K::Sin(1, 8), K::Cos(1, 8), K::Sin(1, 12), K::Cos(1, 12), K::Sin(1, 6), K::Cos(1, 6), K::Sin(1, 24), K::Cos(1, 24), K::Sin(5, 24), K::Cos(5, 24), K::Cos(1, 2)];

/// Planar r2c N = 4: 7 real-vector ops, 0 constants (`RTABLE_R2C4`, forward table).
#[inline(always)]
pub fn r2c4<C: ComplexVector>(a: [C; 2], _k: &[C::Real; 0]) -> [C; 2] {
    let [a0, a1] = a;
    let v0 = a0.re();
    let v1 = a0.im();
    let v2 = a1.re();
    let v3 = a1.im();
    let v4 = v0 + v2;
    let v5 = v0 - v2;
    let v6 = v1 + v3;
    let v7 = v1 - v3;
    let v8 = v4 + v6;
    let v9 = v4 - v6;
    let v10 = -v7;
    [C::from_parts(v8, v9), C::from_parts(v5, v10)]
}

/// [`r2c4`] from `s` to `d`.
///
/// # Safety
///
/// `s` and `d` hold the signal and spectrum blocks of N = 4, and `k` the table.
#[inline(always)]
unsafe fn run_r2c4<C: ComplexVector>(s: *const C, d: *mut C, _k: &[RealElement<C>], scale: Option<C::Real>) {
    let k: [C::Real; 0] = [];
    unsafe {
        let y = r2c4::<C>([*s, *s.add(1)], &k);
        let z = <C::Real as NumericVector>::ZERO;
        if let Some(sc) = scale {
            *d = C::from_parts(y[0].re() * sc, z);
            *d.add(1) = y[1] * sc;
            *d.add(2) = C::from_parts(y[0].im() * sc, z);
        } else {
            *d = C::from_parts(y[0].re(), z);
            *d.add(1) = y[1];
            *d.add(2) = C::from_parts(y[0].im(), z);
        }
    }
}

/// Packed pr2c4 (h = 2 values each way, forward table): 6 ops, 1 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_real_packed_table`]).
#[inline(always)]
pub unsafe fn pr2c4<V: Packed, const HALF: bool>(a: [V; 2], k: *const V::Element) -> [V; 2] {
    unsafe {
        let [v0, v1] = a;
        let v2 = v0 - v1;
        let v3 = v2 ^ kc::<V, HALF>(k, 0);
        let v4 = v0 + v1;
        let v5 = v4 ^ kc::<V, HALF>(k, 0);
        let v6 = swap_re_im(v4);
        let v7 = v5 + v6;
        [v7, v3]
    }
}

/// Planar c2r N = 4: 11 real-vector ops, 0 constants (`RTABLE_C2R4`, inverse table).
#[inline(always)]
pub fn c2r4<C: ComplexVector>(a: [C; 2], _k: &[C::Real; 0]) -> [C; 2] {
    let [a0, a1] = a;
    let v0 = a0.re();
    let v1 = a0.im();
    let v2 = a1.re();
    let v3 = a1.im();
    let v4 = v0 + v1;
    let v5 = v1 - v0;
    let v6 = v2 + v2;
    let v7 = v4 + v6;
    let v8 = v6 - v4;
    let v9 = -v8;
    let v10 = v3 + v3;
    let v11 = v5 + v10;
    let v12 = -v11;
    let v13 = v5 - v10;
    let v14 = -v13;
    [C::from_parts(v7, v12), C::from_parts(v9, v14)]
}

/// [`c2r4`] from `s` to `d`.
///
/// # Safety
///
/// `s` and `d` hold the spectrum and signal blocks of N = 4, and `k` the table.
#[inline(always)]
unsafe fn run_c2r4<C: ComplexVector>(s: *const C, d: *mut C, _k: &[RealElement<C>], scale: Option<C::Real>) {
    let k: [C::Real; 0] = [];
    unsafe {
        let y = c2r4::<C>([C::from_parts((*s).re(), (*s.add(2)).re()), *s.add(1)], &k);
        if let Some(sc) = scale {
            *d = y[0] * sc;
            *d.add(1) = y[1] * sc;
        } else {
            *d = y[0];
            *d.add(1) = y[1];
        }
    }
}

/// Packed pc2r4 (h = 2 values each way, inverse table): 9 ops, 2 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_real_packed_table`]).
#[inline(always)]
pub unsafe fn pc2r4<V: Packed, const HALF: bool>(a: [V; 2], k: *const V::Element) -> [V; 2] {
    unsafe {
        let [v0, v1] = a;
        let v2 = v0 ^ kc::<V, HALF>(k, 0);
        let v3 = swap_re_im(v0);
        let v4 = v2 - v3;
        let v5 = v1 ^ kc::<V, HALF>(k, 0);
        let v6 = v5 + v5;
        let v7 = v4 + v6;
        let v8 = v7 * kc::<V, HALF>(k, 1);
        let v9 = v4 - v6;
        let v10 = v9 * kc::<V, HALF>(k, 1);
        [v8, v10]
    }
}

/// Planar r2c N = 6: 31 real-vector ops, 3 constants (`RTABLE_R2C6`, forward table).
#[inline(always)]
pub fn r2c6<C: ComplexVector>(a: [C; 3], k: &[C::Real; 3]) -> [C; 3] {
    let [a0, a1, a2] = a;
    let v0 = a0.re();
    let v1 = a0.im();
    let v2 = a1.re();
    let v3 = a1.im();
    let v4 = a2.re();
    let v5 = a2.im();
    let v6 = v2 + v4;
    let v7 = v2 - v4;
    let v8 = v3 + v5;
    let v9 = v3 - v5;
    let v10 = v8.nmul_adde(k[0], v1);
    let v11 = v1 + v8;
    let v12 = v6.nmul_adde(k[0], v0);
    let v13 = v0 + v6;
    let v14 = v13 + v11;
    let v15 = v13 - v11;
    let v16 = v9.mul_adde(k[1], v12);
    let v17 = v9.nmul_adde(k[1], v12);
    let v18 = v7.nmul_adde(k[1], v10);
    let v19 = v7.mul_adde(k[1], v10);
    let v20 = v16 + v17;
    let v21 = v16 - v17;
    let v22 = v21 * k[2];
    let v23 = v22 * k[1];
    let v24 = v21 * k[2];
    let v25 = v18 - v19;
    let v26 = v18 + v19;
    let v27 = v26 * k[2];
    let v28 = v27.mul_sube(k[0], v23);
    let v29 = v20.mul_adde(k[0], v28);
    let v30 = v20.mul_sube(k[0], v28);
    let v31 = v26 * k[2];
    let v32 = v31 * k[1];
    let v33 = v24.nmul_sube(k[0], v32);
    let v34 = v25.mul_adde(k[0], v33);
    let v35 = v25.mul_sube(k[0], v33);
    let v36 = -v35;
    [C::from_parts(v14, v15), C::from_parts(v29, v34), C::from_parts(v30, v36)]
}

/// [`r2c6`] from `s` to `d`.
///
/// # Safety
///
/// `s` and `d` hold the signal and spectrum blocks of N = 6, and `k` the table.
#[inline(always)]
unsafe fn run_r2c6<C: ComplexVector>(s: *const C, d: *mut C, k: &[RealElement<C>], scale: Option<C::Real>) {
    let k: [C::Real; 3] = [C::Real::splat(k[0]), C::Real::splat(k[1]), C::Real::splat(k[2])];
    unsafe {
        let y = r2c6::<C>([*s, *s.add(1), *s.add(2)], &k);
        let z = <C::Real as NumericVector>::ZERO;
        if let Some(sc) = scale {
            *d = C::from_parts(y[0].re() * sc, z);
            *d.add(1) = y[1] * sc;
            *d.add(2) = y[2] * sc;
            *d.add(3) = C::from_parts(y[0].im() * sc, z);
        } else {
            *d = C::from_parts(y[0].re(), z);
            *d.add(1) = y[1];
            *d.add(2) = y[2];
            *d.add(3) = C::from_parts(y[0].im(), z);
        }
    }
}

/// Packed pr2c6 (h = 3 values each way, forward table): 21 ops, 4 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_real_packed_table`]).
#[inline(always)]
pub unsafe fn pr2c6<V: Packed, const HALF: bool>(a: [V; 3], k: *const V::Element) -> [V; 3] {
    unsafe {
        let [v0, v1, v2] = a;
        let v3 = v1 + v2;
        let v4 = v1 - v2;
        let v5 = swap_re_im(v4);
        let v6 = v0 + v3;
        let v7 = v3.nmul_adde(kc::<V, HALF>(k, 1), v0);
        let v8 = v5.mul_adde(kc::<V, HALF>(k, 2), v7);
        let v9 = v5.nmul_adde(kc::<V, HALF>(k, 2), v7);
        let v10 = v9 ^ kc::<V, HALF>(k, 0);
        let v11 = v8 - v10;
        let v12 = v8 + v10;
        let v13 = v11 * kc::<V, HALF>(k, 3);
        let v14 = v13 * kc::<V, HALF>(k, 2);
        let v15 = swap_re_im(v11);
        let v16 = v15 * kc::<V, HALF>(k, 3);
        let v17 = v16.mul_sube(kc::<V, HALF>(k, 1), v14);
        let v18 = v12.mul_adde(kc::<V, HALF>(k, 1), v17);
        let v19 = v12.mul_sube(kc::<V, HALF>(k, 1), v17);
        let v20 = v19 ^ kc::<V, HALF>(k, 0);
        let v21 = v6 ^ kc::<V, HALF>(k, 0);
        let v22 = swap_re_im(v6);
        let v23 = v21 + v22;
        [v23, v18, v20]
    }
}

/// Planar c2r N = 6: 31 real-vector ops, 2 constants (`RTABLE_C2R6`, inverse table).
#[inline(always)]
pub fn c2r6<C: ComplexVector>(a: [C; 3], k: &[C::Real; 2]) -> [C; 3] {
    let [a0, a1, a2] = a;
    let v0 = a0.re();
    let v1 = a0.im();
    let v2 = a1.re();
    let v3 = a1.im();
    let v4 = a2.re();
    let v5 = a2.im();
    let v6 = v0 + v1;
    let v7 = v1 - v0;
    let v8 = v2 + v4;
    let v9 = v2 - v4;
    let v10 = v3 - v5;
    let v11 = v3 + v5;
    let v12 = v11 * k[0];
    let v13 = v9.mul_adde(k[1], v12);
    let v14 = v9 * k[0];
    let v15 = v11.mul_sube(k[1], v14);
    let v16 = v8 - v15;
    let v17 = v8 + v15;
    let v18 = v16 + v17;
    let v19 = v16 - v17;
    let v20 = v6 + v18;
    let v21 = v18.mul_sube(k[1], v6);
    let v22 = v10 + v13;
    let v23 = v10 - v13;
    let v24 = v22 - v23;
    let v25 = v22 + v23;
    let v26 = v25.nmul_adde(k[0], v21);
    let v27 = -v26;
    let v28 = v25.mul_adde(k[0], v21);
    let v29 = -v28;
    let v30 = v7 - v24;
    let v31 = -v30;
    let v32 = v24.mul_adde(k[1], v7);
    let v33 = v19.mul_adde(k[0], v32);
    let v34 = -v33;
    let v35 = v19.nmul_adde(k[0], v32);
    let v36 = -v35;
    [C::from_parts(v20, v31), C::from_parts(v27, v34), C::from_parts(v29, v36)]
}

/// [`c2r6`] from `s` to `d`.
///
/// # Safety
///
/// `s` and `d` hold the spectrum and signal blocks of N = 6, and `k` the table.
#[inline(always)]
unsafe fn run_c2r6<C: ComplexVector>(s: *const C, d: *mut C, k: &[RealElement<C>], scale: Option<C::Real>) {
    let k: [C::Real; 2] = [C::Real::splat(k[0]), C::Real::splat(k[1])];
    unsafe {
        let y = c2r6::<C>([C::from_parts((*s).re(), (*s.add(3)).re()), *s.add(1), *s.add(2)], &k);
        if let Some(sc) = scale {
            *d = y[0] * sc;
            *d.add(1) = y[1] * sc;
            *d.add(2) = y[2] * sc;
        } else {
            *d = y[0];
            *d.add(1) = y[1];
            *d.add(2) = y[2];
        }
    }
}

/// Packed pc2r6 (h = 3 values each way, inverse table): 24 ops, 4 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_real_packed_table`]).
#[inline(always)]
pub unsafe fn pc2r6<V: Packed, const HALF: bool>(a: [V; 3], k: *const V::Element) -> [V; 3] {
    unsafe {
        let [v0, v1, v2] = a;
        let v3 = v2 ^ kc::<V, HALF>(k, 0);
        let v4 = v1 - v3;
        let v5 = v1 + v3;
        let v6 = swap_re_im(v5);
        let v7 = v6 * kc::<V, HALF>(k, 1);
        let v8 = v5.mul_adde(kc::<V, HALF>(k, 2), v7);
        let v9 = swap_re_im(v8);
        let v10 = v9 ^ kc::<V, HALF>(k, 0);
        let v11 = v4 + v10;
        let v12 = v4 - v10;
        let v13 = v12 ^ kc::<V, HALF>(k, 0);
        let v14 = v11 - v13;
        let v15 = v11 + v13;
        let v16 = swap_re_im(v15);
        let v17 = v0 ^ kc::<V, HALF>(k, 0);
        let v18 = swap_re_im(v0);
        let v19 = v17 - v18;
        let v20 = v19 - v14;
        let v21 = v20 * kc::<V, HALF>(k, 3);
        let v22 = v14.mul_adde(kc::<V, HALF>(k, 2), v19);
        let v23 = v16.nmul_adde(kc::<V, HALF>(k, 1), v22);
        let v24 = v23 * kc::<V, HALF>(k, 3);
        let v25 = v16.mul_adde(kc::<V, HALF>(k, 1), v22);
        let v26 = v25 * kc::<V, HALF>(k, 3);
        [v21, v24, v26]
    }
}

/// Planar r2c N = 8: 36 real-vector ops, 4 constants (`RTABLE_R2C8`, forward table).
#[inline(always)]
pub fn r2c8<C: ComplexVector>(a: [C; 4], k: &[C::Real; 4]) -> [C; 4] {
    let [a0, a1, a2, a3] = a;
    let v0 = a0.re();
    let v1 = a0.im();
    let v2 = a1.re();
    let v3 = a1.im();
    let v4 = a2.re();
    let v5 = a2.im();
    let v6 = a3.re();
    let v7 = a3.im();
    let v8 = v1 + v5;
    let v9 = v1 - v5;
    let v10 = v0 + v4;
    let v11 = v0 - v4;
    let v12 = v2 + v6;
    let v13 = v2 - v6;
    let v14 = v10 - v12;
    let v15 = v10 + v12;
    let v16 = v3 - v7;
    let v17 = v3 + v7;
    let v18 = v11 - v16;
    let v19 = v11 + v16;
    let v20 = v19 + v18;
    let v21 = v19 - v18;
    let v22 = v8 + v17;
    let v23 = v8 - v17;
    let v24 = -v23;
    let v25 = v15 + v22;
    let v26 = v15 - v22;
    let v27 = v21 * k[0];
    let v28 = v21 * k[0];
    let v29 = v27 * k[1];
    let v30 = v9 - v13;
    let v31 = v9 + v13;
    let v32 = v30 - v31;
    let v33 = v30 + v31;
    let v34 = v33 * k[0];
    let v35 = v34.mul_sube(k[2], v29);
    let v36 = v20.mul_sube(k[3], v35);
    let v37 = v20.mul_adde(k[3], v35);
    let v38 = v33 * k[0];
    let v39 = v38 * k[1];
    let v40 = v28.nmul_sube(k[2], v39);
    let v41 = v32.mul_adde(k[3], v40);
    let v42 = v32.mul_sube(k[3], v40);
    let v43 = -v42;
    [C::from_parts(v25, v26), C::from_parts(v37, v41), C::from_parts(v14, v24), C::from_parts(v36, v43)]
}

/// [`r2c8`] from `s` to `d`.
///
/// # Safety
///
/// `s` and `d` hold the signal and spectrum blocks of N = 8, and `k` the table.
#[inline(always)]
unsafe fn run_r2c8<C: ComplexVector>(s: *const C, d: *mut C, k: &[RealElement<C>], scale: Option<C::Real>) {
    let k: [C::Real; 4] = [C::Real::splat(k[0]), C::Real::splat(k[1]), C::Real::splat(k[2]), C::Real::splat(k[3])];
    unsafe {
        let y = r2c8::<C>([*s, *s.add(1), *s.add(2), *s.add(3)], &k);
        let z = <C::Real as NumericVector>::ZERO;
        if let Some(sc) = scale {
            *d = C::from_parts(y[0].re() * sc, z);
            *d.add(1) = y[1] * sc;
            *d.add(2) = y[2] * sc;
            *d.add(3) = y[3] * sc;
            *d.add(4) = C::from_parts(y[0].im() * sc, z);
        } else {
            *d = C::from_parts(y[0].re(), z);
            *d.add(1) = y[1];
            *d.add(2) = y[2];
            *d.add(3) = y[3];
            *d.add(4) = C::from_parts(y[0].im(), z);
        }
    }
}

/// Packed pr2c8 (h = 4 values each way, forward table): 25 ops, 5 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_real_packed_table`]).
#[inline(always)]
pub unsafe fn pr2c8<V: Packed, const HALF: bool>(a: [V; 4], k: *const V::Element) -> [V; 4] {
    unsafe {
        let [v0, v1, v2, v3] = a;
        let v4 = v0 + v2;
        let v5 = v0 - v2;
        let v6 = v1 + v3;
        let v7 = v1 - v3;
        let v8 = swap_re_im(v7);
        let v9 = v8 ^ kc::<V, HALF>(k, 0);
        let v10 = v5 + v9;
        let v11 = v5 - v9;
        let v12 = v11 ^ kc::<V, HALF>(k, 0);
        let v13 = v10 - v12;
        let v14 = v10 + v12;
        let v15 = v13 * kc::<V, HALF>(k, 1);
        let v16 = v15 * kc::<V, HALF>(k, 2);
        let v17 = swap_re_im(v13);
        let v18 = v17 * kc::<V, HALF>(k, 1);
        let v19 = v18.mul_sube(kc::<V, HALF>(k, 3), v16);
        let v20 = v14.mul_adde(kc::<V, HALF>(k, 4), v19);
        let v21 = v14.mul_sube(kc::<V, HALF>(k, 4), v19);
        let v22 = v21 ^ kc::<V, HALF>(k, 0);
        let v23 = v4 + v6;
        let v24 = v4 - v6;
        let v25 = v24 ^ kc::<V, HALF>(k, 0);
        let v26 = v23 ^ kc::<V, HALF>(k, 0);
        let v27 = swap_re_im(v23);
        let v28 = v26 + v27;
        [v28, v20, v25, v22]
    }
}

/// Planar c2r N = 8: 39 real-vector ops, 2 constants (`RTABLE_C2R8`, inverse table).
#[inline(always)]
pub fn c2r8<C: ComplexVector>(a: [C; 4], k: &[C::Real; 2]) -> [C; 4] {
    let [a0, a1, a2, a3] = a;
    let v0 = a0.re();
    let v1 = a0.im();
    let v2 = a1.re();
    let v3 = a1.im();
    let v4 = a2.re();
    let v5 = a2.im();
    let v6 = a3.re();
    let v7 = a3.im();
    let v8 = v0 + v1;
    let v9 = v1 - v0;
    let v10 = v5 + v5;
    let v11 = v2 + v6;
    let v12 = v2 - v6;
    let v13 = v3 - v7;
    let v14 = v3 + v7;
    let v15 = v14 * k[0];
    let v16 = v12.mul_adde(k[1], v15);
    let v17 = v12 * k[0];
    let v18 = v14.mul_sube(k[1], v17);
    let v19 = v11 - v18;
    let v20 = v11 + v18;
    let v21 = v19 + v20;
    let v22 = v19 - v20;
    let v23 = v13 + v16;
    let v24 = v13 - v16;
    let v25 = v23 - v24;
    let v26 = v23 + v24;
    let v27 = v9 + v10;
    let v28 = v9 - v10;
    let v29 = v28 - v22;
    let v30 = -v29;
    let v31 = v28 + v22;
    let v32 = -v31;
    let v33 = v27 - v25;
    let v34 = -v33;
    let v35 = v27 + v25;
    let v36 = -v35;
    let v37 = v4 + v4;
    let v38 = v8 + v37;
    let v39 = v37 - v8;
    let v40 = v38 + v21;
    let v41 = v21 - v38;
    let v42 = -v41;
    let v43 = v39 + v26;
    let v44 = -v43;
    let v45 = v39 - v26;
    let v46 = -v45;
    [C::from_parts(v40, v34), C::from_parts(v44, v30), C::from_parts(v42, v36), C::from_parts(v46, v32)]
}

/// [`c2r8`] from `s` to `d`.
///
/// # Safety
///
/// `s` and `d` hold the spectrum and signal blocks of N = 8, and `k` the table.
#[inline(always)]
unsafe fn run_c2r8<C: ComplexVector>(s: *const C, d: *mut C, k: &[RealElement<C>], scale: Option<C::Real>) {
    let k: [C::Real; 2] = [C::Real::splat(k[0]), C::Real::splat(k[1])];
    unsafe {
        let y = c2r8::<C>([C::from_parts((*s).re(), (*s.add(4)).re()), *s.add(1), *s.add(2), *s.add(3)], &k);
        if let Some(sc) = scale {
            *d = y[0] * sc;
            *d.add(1) = y[1] * sc;
            *d.add(2) = y[2] * sc;
            *d.add(3) = y[3] * sc;
        } else {
            *d = y[0];
            *d.add(1) = y[1];
            *d.add(2) = y[2];
            *d.add(3) = y[3];
        }
    }
}

/// Packed pc2r8 (h = 4 values each way, inverse table): 30 ops, 4 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_real_packed_table`]).
#[inline(always)]
pub unsafe fn pc2r8<V: Packed, const HALF: bool>(a: [V; 4], k: *const V::Element) -> [V; 4] {
    unsafe {
        let [v0, v1, v2, v3] = a;
        let v4 = v2 ^ kc::<V, HALF>(k, 0);
        let v5 = v4 + v4;
        let v6 = v3 ^ kc::<V, HALF>(k, 0);
        let v7 = v1 - v6;
        let v8 = v1 + v6;
        let v9 = swap_re_im(v8);
        let v10 = v9 * kc::<V, HALF>(k, 1);
        let v11 = v8.mul_adde(kc::<V, HALF>(k, 2), v10);
        let v12 = swap_re_im(v11);
        let v13 = v12 ^ kc::<V, HALF>(k, 0);
        let v14 = v7 + v13;
        let v15 = v7 - v13;
        let v16 = v15 ^ kc::<V, HALF>(k, 0);
        let v17 = v14 - v16;
        let v18 = v14 + v16;
        let v19 = swap_re_im(v18);
        let v20 = v19 ^ kc::<V, HALF>(k, 0);
        let v21 = v0 ^ kc::<V, HALF>(k, 0);
        let v22 = swap_re_im(v0);
        let v23 = v21 - v22;
        let v24 = v23 + v5;
        let v25 = v23 - v5;
        let v26 = v25 - v20;
        let v27 = v26 * kc::<V, HALF>(k, 3);
        let v28 = v25 + v20;
        let v29 = v28 * kc::<V, HALF>(k, 3);
        let v30 = v24 - v17;
        let v31 = v30 * kc::<V, HALF>(k, 3);
        let v32 = v24 + v17;
        let v33 = v32 * kc::<V, HALF>(k, 3);
        [v31, v27, v33, v29]
    }
}

/// Planar r2c N = 10: 72 real-vector ops, 6 constants (`RTABLE_R2C10`, forward table).
#[inline(always)]
pub fn r2c10<C: ComplexVector>(a: [C; 5], k: &[C::Real; 6]) -> [C; 5] {
    let [a0, a1, a2, a3, a4] = a;
    let v0 = a0.re();
    let v1 = a0.im();
    let v2 = a1.re();
    let v3 = a1.im();
    let v4 = a2.re();
    let v5 = a2.im();
    let v6 = a3.re();
    let v7 = a3.im();
    let v8 = a4.re();
    let v9 = a4.im();
    let v10 = v5 + v7;
    let v11 = v5 - v7;
    let v12 = v4 + v6;
    let v13 = v4 - v6;
    let v14 = v3 - v9;
    let v15 = v3 + v9;
    let v16 = v11 * k[3];
    let v17 = v11 * k[2];
    let v18 = v14.mul_adde(k[3], v17);
    let v19 = v14.mul_sube(k[2], v16);
    let v20 = v2 - v8;
    let v21 = v2 + v8;
    let v22 = v1 + v15;
    let v23 = v10 + v22;
    let v24 = v15.nmul_adde(k[1], v1);
    let v25 = v15.mul_adde(k[0], v1);
    let v26 = v10.mul_adde(k[0], v24);
    let v27 = v10.nmul_adde(k[1], v25);
    let v28 = v13 * k[3];
    let v29 = v13 * k[2];
    let v30 = v20.nmul_adde(k[2], v28);
    let v31 = v20.nmul_sube(k[3], v29);
    let v32 = v26 - v30;
    let v33 = v26 + v30;
    let v34 = v27 - v31;
    let v35 = v27 + v31;
    let v36 = v0 + v21;
    let v37 = v12 + v36;
    let v38 = v37 - v23;
    let v39 = v37 + v23;
    let v40 = v35 + v34;
    let v41 = v35 - v34;
    let v42 = v21.nmul_adde(k[1], v0);
    let v43 = v21.mul_adde(k[0], v0);
    let v44 = v12.nmul_adde(k[1], v43);
    let v45 = v12.mul_adde(k[0], v42);
    let v46 = v40 * k[4];
    let v47 = v46 * k[2];
    let v48 = v40 * k[4];
    let v49 = v44 + v18;
    let v50 = v44 - v18;
    let v51 = v33 + v32;
    let v52 = v33 - v32;
    let v53 = v49 - v50;
    let v54 = v49 + v50;
    let v55 = v53 * k[4];
    let v56 = v53 * k[4];
    let v57 = v56.nmul_sube(k[1], v47);
    let v58 = v41.mul_adde(k[5], v57);
    let v59 = v41.mul_sube(k[5], v57);
    let v60 = -v59;
    let v61 = v55 * k[2];
    let v62 = v48.mul_sube(k[1], v61);
    let v63 = v54.mul_adde(k[5], v62);
    let v64 = v54.mul_sube(k[5], v62);
    let v65 = v51 * k[4];
    let v66 = v65 * k[3];
    let v67 = v51 * k[4];
    let v68 = v45 - v19;
    let v69 = v45 + v19;
    let v70 = v69 + v68;
    let v71 = v69 - v68;
    let v72 = v71 * k[4];
    let v73 = v72.nmul_sube(k[0], v66);
    let v74 = v71 * k[4];
    let v75 = v52.mul_adde(k[5], v73);
    let v76 = v52.mul_sube(k[5], v73);
    let v77 = -v76;
    let v78 = v74 * k[3];
    let v79 = v67.mul_sube(k[0], v78);
    let v80 = v70.mul_sube(k[5], v79);
    let v81 = v70.mul_adde(k[5], v79);
    [C::from_parts(v39, v38), C::from_parts(v63, v58), C::from_parts(v81, v75), C::from_parts(v80, v77), C::from_parts(v64, v60)]
}

/// [`r2c10`] from `s` to `d`.
///
/// # Safety
///
/// `s` and `d` hold the signal and spectrum blocks of N = 10, and `k` the table.
#[inline(always)]
unsafe fn run_r2c10<C: ComplexVector>(s: *const C, d: *mut C, k: &[RealElement<C>], scale: Option<C::Real>) {
    let k: [C::Real; 6] = [C::Real::splat(k[0]), C::Real::splat(k[1]), C::Real::splat(k[2]), C::Real::splat(k[3]), C::Real::splat(k[4]), C::Real::splat(k[5])];
    unsafe {
        let y = r2c10::<C>([*s, *s.add(1), *s.add(2), *s.add(3), *s.add(4)], &k);
        let z = <C::Real as NumericVector>::ZERO;
        if let Some(sc) = scale {
            *d = C::from_parts(y[0].re() * sc, z);
            *d.add(1) = y[1] * sc;
            *d.add(2) = y[2] * sc;
            *d.add(3) = y[3] * sc;
            *d.add(4) = y[4] * sc;
            *d.add(5) = C::from_parts(y[0].im() * sc, z);
        } else {
            *d = C::from_parts(y[0].re(), z);
            *d.add(1) = y[1];
            *d.add(2) = y[2];
            *d.add(3) = y[3];
            *d.add(4) = y[4];
            *d.add(5) = C::from_parts(y[0].im(), z);
        }
    }
}

/// Packed pr2c10 (h = 5 values each way, forward table): 45 ops, 7 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_real_packed_table`]).
#[inline(always)]
pub unsafe fn pr2c10<V: Packed, const HALF: bool>(a: [V; 5], k: *const V::Element) -> [V; 5] {
    unsafe {
        let [v0, v1, v2, v3, v4] = a;
        let v5 = v2 + v3;
        let v6 = v2 - v3;
        let v7 = swap_re_im(v6);
        let v8 = v7 * kc::<V, HALF>(k, 3);
        let v9 = v7 * kc::<V, HALF>(k, 4);
        let v10 = v1 + v4;
        let v11 = v1 - v4;
        let v12 = swap_re_im(v11);
        let v13 = v12.mul_adde(kc::<V, HALF>(k, 4), v8);
        let v14 = v12.mul_sube(kc::<V, HALF>(k, 3), v9);
        let v15 = v0 + v10;
        let v16 = v5 + v15;
        let v17 = v16 ^ kc::<V, HALF>(k, 0);
        let v18 = swap_re_im(v16);
        let v19 = v17 + v18;
        let v20 = v10.mul_adde(kc::<V, HALF>(k, 1), v0);
        let v21 = v10.nmul_adde(kc::<V, HALF>(k, 2), v0);
        let v22 = v5.mul_adde(kc::<V, HALF>(k, 1), v21);
        let v23 = v5.nmul_adde(kc::<V, HALF>(k, 2), v20);
        let v24 = v23 + v13;
        let v25 = v23 - v13;
        let v26 = v25 ^ kc::<V, HALF>(k, 0);
        let v27 = v24 - v26;
        let v28 = v24 + v26;
        let v29 = v27 * kc::<V, HALF>(k, 5);
        let v30 = v29 * kc::<V, HALF>(k, 3);
        let v31 = swap_re_im(v27);
        let v32 = v31 * kc::<V, HALF>(k, 5);
        let v33 = v32.mul_sube(kc::<V, HALF>(k, 2), v30);
        let v34 = v28.mul_adde(kc::<V, HALF>(k, 6), v33);
        let v35 = v28.mul_sube(kc::<V, HALF>(k, 6), v33);
        let v36 = v35 ^ kc::<V, HALF>(k, 0);
        let v37 = v22 + v14;
        let v38 = v22 - v14;
        let v39 = v38 ^ kc::<V, HALF>(k, 0);
        let v40 = v37 - v39;
        let v41 = v37 + v39;
        let v42 = v40 * kc::<V, HALF>(k, 5);
        let v43 = v42 * kc::<V, HALF>(k, 4);
        let v44 = swap_re_im(v40);
        let v45 = v44 * kc::<V, HALF>(k, 5);
        let v46 = v45.mul_sube(kc::<V, HALF>(k, 1), v43);
        let v47 = v41.mul_adde(kc::<V, HALF>(k, 6), v46);
        let v48 = v41.mul_sube(kc::<V, HALF>(k, 6), v46);
        let v49 = v48 ^ kc::<V, HALF>(k, 0);
        [v19, v34, v47, v49, v36]
    }
}

/// Planar c2r N = 10: 70 real-vector ops, 4 constants (`RTABLE_C2R10`, inverse table).
#[inline(always)]
pub fn c2r10<C: ComplexVector>(a: [C; 5], k: &[C::Real; 4]) -> [C; 5] {
    let [a0, a1, a2, a3, a4] = a;
    let v0 = a0.re();
    let v1 = a0.im();
    let v2 = a1.re();
    let v3 = a1.im();
    let v4 = a2.re();
    let v5 = a2.im();
    let v6 = a3.re();
    let v7 = a3.im();
    let v8 = a4.re();
    let v9 = a4.im();
    let v10 = v4 + v6;
    let v11 = v4 - v6;
    let v12 = v5 - v7;
    let v13 = v5 + v7;
    let v14 = v0 + v1;
    let v15 = v1 - v0;
    let v16 = v2 + v8;
    let v17 = v2 - v8;
    let v18 = v3 - v9;
    let v19 = v3 + v9;
    let v20 = v13 * k[0];
    let v21 = v11.mul_adde(k[1], v20);
    let v22 = v11 * k[0];
    let v23 = v13.mul_sube(k[1], v22);
    let v24 = v12 - v21;
    let v25 = v12 + v21;
    let v26 = v25 - v24;
    let v27 = v25 + v24;
    let v28 = v10 + v23;
    let v29 = v10 - v23;
    let v30 = v27 * k[0];
    let v31 = v27 * k[2];
    let v32 = v17 * k[2];
    let v33 = v19.mul_sube(k[3], v32);
    let v34 = v19 * k[2];
    let v35 = v17.mul_adde(k[3], v34);
    let v36 = v18 - v35;
    let v37 = v18 + v35;
    let v38 = v37 + v36;
    let v39 = v37 - v36;
    let v40 = v38.mul_adde(k[0], v31);
    let v41 = v38.mul_sube(k[2], v30);
    let v42 = v16 + v33;
    let v43 = v16 - v33;
    let v44 = v39.nmul_adde(k[1], v15);
    let v45 = v26.mul_adde(k[3], v44);
    let v46 = v39.mul_adde(k[3], v15);
    let v47 = v15 - v39;
    let v48 = v26 - v47;
    let v49 = v26.nmul_adde(k[1], v46);
    let v50 = v29 + v28;
    let v51 = v29 - v28;
    let v52 = v43 - v42;
    let v53 = v43 + v42;
    let v54 = v53.mul_sube(k[3], v14);
    let v55 = v50.nmul_adde(k[1], v54);
    let v56 = v55 + v41;
    let v57 = v55 - v41;
    let v58 = -v57;
    let v59 = -v56;
    let v60 = v51 * k[0];
    let v61 = v52.nmul_adde(k[2], v60);
    let v62 = v51 * k[2];
    let v63 = v52.nmul_sube(k[0], v62);
    let v64 = v45 + v63;
    let v65 = v45 - v63;
    let v66 = -v64;
    let v67 = -v65;
    let v68 = v14 + v53;
    let v69 = v50 + v68;
    let v70 = v53.nmul_sube(k[1], v14);
    let v71 = v50.mul_adde(k[3], v70);
    let v72 = v71 - v40;
    let v73 = -v72;
    let v74 = v71 + v40;
    let v75 = -v74;
    let v76 = v49 - v61;
    let v77 = -v76;
    let v78 = v49 + v61;
    let v79 = -v78;
    [C::from_parts(v69, v48), C::from_parts(v73, v67), C::from_parts(v58, v77), C::from_parts(v59, v79), C::from_parts(v75, v66)]
}

/// [`c2r10`] from `s` to `d`.
///
/// # Safety
///
/// `s` and `d` hold the spectrum and signal blocks of N = 10, and `k` the table.
#[inline(always)]
unsafe fn run_c2r10<C: ComplexVector>(s: *const C, d: *mut C, k: &[RealElement<C>], scale: Option<C::Real>) {
    let k: [C::Real; 4] = [C::Real::splat(k[0]), C::Real::splat(k[1]), C::Real::splat(k[2]), C::Real::splat(k[3])];
    unsafe {
        let y = c2r10::<C>([C::from_parts((*s).re(), (*s.add(5)).re()), *s.add(1), *s.add(2), *s.add(3), *s.add(4)], &k);
        if let Some(sc) = scale {
            *d = y[0] * sc;
            *d.add(1) = y[1] * sc;
            *d.add(2) = y[2] * sc;
            *d.add(3) = y[3] * sc;
            *d.add(4) = y[4] * sc;
        } else {
            *d = y[0];
            *d.add(1) = y[1];
            *d.add(2) = y[2];
            *d.add(3) = y[3];
            *d.add(4) = y[4];
        }
    }
}

/// Packed pc2r10 (h = 5 values each way, inverse table): 49 ops, 6 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_real_packed_table`]).
#[inline(always)]
pub unsafe fn pc2r10<V: Packed, const HALF: bool>(a: [V; 5], k: *const V::Element) -> [V; 5] {
    unsafe {
        let [v0, v1, v2, v3, v4] = a;
        let v5 = v3 ^ kc::<V, HALF>(k, 0);
        let v6 = v4 ^ kc::<V, HALF>(k, 0);
        let v7 = v1 - v6;
        let v8 = v1 + v6;
        let v9 = swap_re_im(v8);
        let v10 = v9 * kc::<V, HALF>(k, 3);
        let v11 = v8.mul_adde(kc::<V, HALF>(k, 4), v10);
        let v12 = swap_re_im(v11);
        let v13 = v12 ^ kc::<V, HALF>(k, 0);
        let v14 = v7 + v13;
        let v15 = v7 - v13;
        let v16 = v15 ^ kc::<V, HALF>(k, 0);
        let v17 = v14 - v16;
        let v18 = v14 + v16;
        let v19 = swap_re_im(v18);
        let v20 = v2 - v5;
        let v21 = v2 + v5;
        let v22 = swap_re_im(v21);
        let v23 = v22 * kc::<V, HALF>(k, 1);
        let v24 = v21.mul_adde(kc::<V, HALF>(k, 2), v23);
        let v25 = swap_re_im(v24);
        let v26 = v25 ^ kc::<V, HALF>(k, 0);
        let v27 = v20 + v26;
        let v28 = v20 - v26;
        let v29 = v28 ^ kc::<V, HALF>(k, 0);
        let v30 = v27 - v29;
        let v31 = v27 + v29;
        let v32 = swap_re_im(v31);
        let v33 = v32 * kc::<V, HALF>(k, 3);
        let v34 = v19.mul_adde(kc::<V, HALF>(k, 1), v33);
        let v35 = v32 * kc::<V, HALF>(k, 1);
        let v36 = v19.mul_sube(kc::<V, HALF>(k, 3), v35);
        let v37 = v0 ^ kc::<V, HALF>(k, 0);
        let v38 = swap_re_im(v0);
        let v39 = v37 - v38;
        let v40 = v39 - v17;
        let v41 = v30 - v40;
        let v42 = v17.nmul_adde(kc::<V, HALF>(k, 2), v39);
        let v43 = v17.mul_adde(kc::<V, HALF>(k, 4), v39);
        let v44 = v30.nmul_adde(kc::<V, HALF>(k, 2), v43);
        let v45 = v30.mul_adde(kc::<V, HALF>(k, 4), v42);
        let v46 = v45 - v34;
        let v47 = v46 * kc::<V, HALF>(k, 5);
        let v48 = v45 + v34;
        let v49 = v48 * kc::<V, HALF>(k, 5);
        let v50 = v44 - v36;
        let v51 = v50 * kc::<V, HALF>(k, 5);
        let v52 = v44 + v36;
        let v53 = v52 * kc::<V, HALF>(k, 5);
        [v41, v47, v51, v53, v49]
    }
}

/// Planar r2c N = 12: 73 real-vector ops, 4 constants (`RTABLE_R2C12`, forward table).
#[inline(always)]
pub fn r2c12<C: ComplexVector>(a: [C; 6], k: &[C::Real; 4]) -> [C; 6] {
    let [a0, a1, a2, a3, a4, a5] = a;
    let v0 = a0.re();
    let v1 = a0.im();
    let v2 = a1.re();
    let v3 = a1.im();
    let v4 = a2.re();
    let v5 = a2.im();
    let v6 = a3.re();
    let v7 = a3.im();
    let v8 = a4.re();
    let v9 = a4.im();
    let v10 = a5.re();
    let v11 = a5.im();
    let v12 = v4 + v8;
    let v13 = v4 - v8;
    let v14 = v5 + v9;
    let v15 = v5 - v9;
    let v16 = v2 + v10;
    let v17 = v2 - v10;
    let v18 = v3 + v11;
    let v19 = v3 - v11;
    let v20 = v1 + v14;
    let v21 = v14.nmul_adde(k[0], v1);
    let v22 = v13.mul_adde(k[1], v21);
    let v23 = v13.nmul_adde(k[1], v21);
    let v24 = v7 + v18;
    let v25 = v18.nmul_adde(k[0], v7);
    let v26 = v0 + v12;
    let v27 = v12.nmul_adde(k[0], v0);
    let v28 = v15.nmul_adde(k[1], v27);
    let v29 = v15.mul_adde(k[1], v27);
    let v30 = v20 + v24;
    let v31 = v20 - v24;
    let v32 = -v31;
    let v33 = v16.nmul_adde(k[0], v6);
    let v34 = v6 + v16;
    let v35 = v26 - v34;
    let v36 = v26 + v34;
    let v37 = v36 - v30;
    let v38 = v36 + v30;
    let v39 = v19.nmul_adde(k[1], v33);
    let v40 = v19.mul_adde(k[1], v33);
    let v41 = v28 - v40;
    let v42 = v28 + v40;
    let v43 = v17.mul_adde(k[1], v25);
    let v44 = v17.nmul_adde(k[1], v25);
    let v45 = v22 + v44;
    let v46 = v22 - v44;
    let v47 = v23 + v43;
    let v48 = v23 - v43;
    let v49 = v29 - v39;
    let v50 = v29 + v39;
    let v51 = v48 + v46;
    let v52 = v48 - v46;
    let v53 = v49 + v41;
    let v54 = v49 - v41;
    let v55 = v54 * k[2];
    let v56 = v54 * k[2];
    let v57 = v56 * k[2];
    let v58 = v51 * k[2];
    let v59 = v58 * k[2];
    let v60 = v55.nmul_sube(k[3], v59);
    let v61 = v52.mul_adde(k[0], v60);
    let v62 = v52.mul_sube(k[0], v60);
    let v63 = -v62;
    let v64 = v51 * k[2];
    let v65 = v64.mul_sube(k[3], v57);
    let v66 = v53.mul_adde(k[0], v65);
    let v67 = v53.mul_sube(k[0], v65);
    let v68 = v42 + v50;
    let v69 = v42 - v50;
    let v70 = v69 * k[2];
    let v71 = v69 * k[2];
    let v72 = v71 * k[1];
    let v73 = v45 - v47;
    let v74 = v45 + v47;
    let v75 = v74 * k[2];
    let v76 = v75.mul_sube(k[0], v72);
    let v77 = v68.mul_adde(k[0], v76);
    let v78 = v68.mul_sube(k[0], v76);
    let v79 = v74 * k[2];
    let v80 = v79 * k[1];
    let v81 = v70.nmul_sube(k[0], v80);
    let v82 = v73.mul_adde(k[0], v81);
    let v83 = v73.mul_sube(k[0], v81);
    let v84 = -v83;
    [C::from_parts(v38, v37), C::from_parts(v66, v61), C::from_parts(v77, v82), C::from_parts(v35, v32), C::from_parts(v78, v84), C::from_parts(v67, v63)]
}

/// [`r2c12`] from `s` to `d`.
///
/// # Safety
///
/// `s` and `d` hold the signal and spectrum blocks of N = 12, and `k` the table.
#[inline(always)]
unsafe fn run_r2c12<C: ComplexVector>(s: *const C, d: *mut C, k: &[RealElement<C>], scale: Option<C::Real>) {
    let k: [C::Real; 4] = [C::Real::splat(k[0]), C::Real::splat(k[1]), C::Real::splat(k[2]), C::Real::splat(k[3])];
    unsafe {
        let y = r2c12::<C>([*s, *s.add(1), *s.add(2), *s.add(3), *s.add(4), *s.add(5)], &k);
        let z = <C::Real as NumericVector>::ZERO;
        if let Some(sc) = scale {
            *d = C::from_parts(y[0].re() * sc, z);
            *d.add(1) = y[1] * sc;
            *d.add(2) = y[2] * sc;
            *d.add(3) = y[3] * sc;
            *d.add(4) = y[4] * sc;
            *d.add(5) = y[5] * sc;
            *d.add(6) = C::from_parts(y[0].im() * sc, z);
        } else {
            *d = C::from_parts(y[0].re(), z);
            *d.add(1) = y[1];
            *d.add(2) = y[2];
            *d.add(3) = y[3];
            *d.add(4) = y[4];
            *d.add(5) = y[5];
            *d.add(6) = C::from_parts(y[0].im(), z);
        }
    }
}

/// Packed pr2c12 (h = 6 values each way, forward table): 46 ops, 5 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_real_packed_table`]).
#[inline(always)]
pub unsafe fn pr2c12<V: Packed, const HALF: bool>(a: [V; 6], k: *const V::Element) -> [V; 6] {
    unsafe {
        let [v0, v1, v2, v3, v4, v5] = a;
        let v6 = v2 + v4;
        let v7 = v2 - v4;
        let v8 = swap_re_im(v7);
        let v9 = v0 + v6;
        let v10 = v6.nmul_adde(kc::<V, HALF>(k, 1), v0);
        let v11 = v8.mul_adde(kc::<V, HALF>(k, 2), v10);
        let v12 = v8.nmul_adde(kc::<V, HALF>(k, 2), v10);
        let v13 = v1 + v5;
        let v14 = v1 - v5;
        let v15 = swap_re_im(v14);
        let v16 = v3 + v13;
        let v17 = v13.nmul_adde(kc::<V, HALF>(k, 1), v3);
        let v18 = v15.nmul_adde(kc::<V, HALF>(k, 2), v17);
        let v19 = v15.mul_adde(kc::<V, HALF>(k, 2), v17);
        let v20 = v12 - v19;
        let v21 = v12 + v19;
        let v22 = v20 ^ kc::<V, HALF>(k, 0);
        let v23 = v11 - v18;
        let v24 = v11 + v18;
        let v25 = v24 ^ kc::<V, HALF>(k, 0);
        let v26 = v21 - v25;
        let v27 = v21 + v25;
        let v28 = v26 * kc::<V, HALF>(k, 3);
        let v29 = v28 * kc::<V, HALF>(k, 2);
        let v30 = swap_re_im(v26);
        let v31 = v30 * kc::<V, HALF>(k, 3);
        let v32 = v31.mul_sube(kc::<V, HALF>(k, 1), v29);
        let v33 = v27.mul_adde(kc::<V, HALF>(k, 1), v32);
        let v34 = v27.mul_sube(kc::<V, HALF>(k, 1), v32);
        let v35 = v34 ^ kc::<V, HALF>(k, 0);
        let v36 = v23 - v22;
        let v37 = v23 + v22;
        let v38 = v36 * kc::<V, HALF>(k, 3);
        let v39 = v38 * kc::<V, HALF>(k, 3);
        let v40 = swap_re_im(v36);
        let v41 = v40 * kc::<V, HALF>(k, 3);
        let v42 = v41.mul_sube(kc::<V, HALF>(k, 4), v39);
        let v43 = v37.mul_adde(kc::<V, HALF>(k, 1), v42);
        let v44 = v37.mul_sube(kc::<V, HALF>(k, 1), v42);
        let v45 = v44 ^ kc::<V, HALF>(k, 0);
        let v46 = v9 + v16;
        let v47 = v9 - v16;
        let v48 = v47 ^ kc::<V, HALF>(k, 0);
        let v49 = v46 ^ kc::<V, HALF>(k, 0);
        let v50 = swap_re_im(v46);
        let v51 = v49 + v50;
        [v51, v43, v33, v48, v35, v45]
    }
}

/// Planar c2r N = 12: 75 real-vector ops, 4 constants (`RTABLE_C2R12`, inverse table).
#[inline(always)]
pub fn c2r12<C: ComplexVector>(a: [C; 6], k: &[C::Real; 4]) -> [C; 6] {
    let [a0, a1, a2, a3, a4, a5] = a;
    let v0 = a0.re();
    let v1 = a0.im();
    let v2 = a1.re();
    let v3 = a1.im();
    let v4 = a2.re();
    let v5 = a2.im();
    let v6 = a3.re();
    let v7 = a3.im();
    let v8 = a4.re();
    let v9 = a4.im();
    let v10 = a5.re();
    let v11 = a5.im();
    let v12 = v0 + v1;
    let v13 = v1 - v0;
    let v14 = v4 + v8;
    let v15 = v4 - v8;
    let v16 = v5 - v9;
    let v17 = v5 + v9;
    let v18 = v6 + v6;
    let v19 = v2 + v10;
    let v20 = v2 - v10;
    let v21 = v3 - v11;
    let v22 = v3 + v11;
    let v23 = v15 * k[0];
    let v24 = v17.mul_sube(k[1], v23);
    let v25 = v17 * k[0];
    let v26 = v15.mul_adde(k[1], v25);
    let v27 = v16 - v26;
    let v28 = v16 + v26;
    let v29 = v14 - v24;
    let v30 = v14 + v24;
    let v31 = v28 + v27;
    let v32 = v28 - v27;
    let v33 = v29 + v30;
    let v34 = v29 - v30;
    let v35 = v20 * k[2];
    let v36 = v22.mul_sube(k[3], v35);
    let v37 = v22 * k[2];
    let v38 = v20.mul_adde(k[3], v37);
    let v39 = v12 + v33;
    let v40 = v33.mul_sube(k[1], v12);
    let v41 = v31.nmul_adde(k[0], v40);
    let v42 = v31.mul_adde(k[0], v40);
    let v43 = v19 + v36;
    let v44 = v19 - v36;
    let v45 = v21 + v38;
    let v46 = v21 - v38;
    let v47 = v45 - v46;
    let v48 = v45 + v46;
    let v49 = v32.mul_adde(k[1], v13);
    let v50 = v13 - v32;
    let v51 = v44 + v43;
    let v52 = v44 - v43;
    let v53 = v34.nmul_adde(k[0], v49);
    let v54 = v34.mul_adde(k[0], v49);
    let v55 = v51.mul_sube(k[1], v18);
    let v56 = v18 + v51;
    let v57 = v39 + v56;
    let v58 = v56 - v39;
    let v59 = -v58;
    let v60 = v48.mul_adde(k[0], v55);
    let v61 = v48.nmul_adde(k[0], v55);
    let v62 = v7 + v7;
    let v63 = v47.mul_adde(k[1], v62);
    let v64 = v62 - v47;
    let v65 = v42 - v61;
    let v66 = -v65;
    let v67 = v42 + v61;
    let v68 = -v67;
    let v69 = v41 + v60;
    let v70 = -v69;
    let v71 = v41 - v60;
    let v72 = -v71;
    let v73 = v50 + v64;
    let v74 = -v73;
    let v75 = v50 - v64;
    let v76 = -v75;
    let v77 = v52.nmul_adde(k[0], v63);
    let v78 = v52.mul_adde(k[0], v63);
    let v79 = v54 + v77;
    let v80 = v54 - v77;
    let v81 = -v80;
    let v82 = -v79;
    let v83 = v53 + v78;
    let v84 = -v83;
    let v85 = v53 - v78;
    let v86 = -v85;
    [C::from_parts(v57, v74), C::from_parts(v72, v81), C::from_parts(v68, v84), C::from_parts(v59, v76), C::from_parts(v70, v82), C::from_parts(v66, v86)]
}

/// [`c2r12`] from `s` to `d`.
///
/// # Safety
///
/// `s` and `d` hold the spectrum and signal blocks of N = 12, and `k` the table.
#[inline(always)]
unsafe fn run_c2r12<C: ComplexVector>(s: *const C, d: *mut C, k: &[RealElement<C>], scale: Option<C::Real>) {
    let k: [C::Real; 4] = [C::Real::splat(k[0]), C::Real::splat(k[1]), C::Real::splat(k[2]), C::Real::splat(k[3])];
    unsafe {
        let y = c2r12::<C>([C::from_parts((*s).re(), (*s.add(6)).re()), *s.add(1), *s.add(2), *s.add(3), *s.add(4), *s.add(5)], &k);
        if let Some(sc) = scale {
            *d = y[0] * sc;
            *d.add(1) = y[1] * sc;
            *d.add(2) = y[2] * sc;
            *d.add(3) = y[3] * sc;
            *d.add(4) = y[4] * sc;
            *d.add(5) = y[5] * sc;
        } else {
            *d = y[0];
            *d.add(1) = y[1];
            *d.add(2) = y[2];
            *d.add(3) = y[3];
            *d.add(4) = y[4];
            *d.add(5) = y[5];
        }
    }
}

/// Packed pc2r12 (h = 6 values each way, inverse table): 53 ops, 6 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_real_packed_table`]).
#[inline(always)]
pub unsafe fn pc2r12<V: Packed, const HALF: bool>(a: [V; 6], k: *const V::Element) -> [V; 6] {
    unsafe {
        let [v0, v1, v2, v3, v4, v5] = a;
        let v6 = v4 ^ kc::<V, HALF>(k, 0);
        let v7 = v3 ^ kc::<V, HALF>(k, 0);
        let v8 = v7 + v7;
        let v9 = v5 ^ kc::<V, HALF>(k, 0);
        let v10 = v1 - v9;
        let v11 = v1 + v9;
        let v12 = swap_re_im(v11);
        let v13 = v12 * kc::<V, HALF>(k, 3);
        let v14 = v11.mul_adde(kc::<V, HALF>(k, 4), v13);
        let v15 = swap_re_im(v14);
        let v16 = v15 ^ kc::<V, HALF>(k, 0);
        let v17 = v10 + v16;
        let v18 = v10 - v16;
        let v19 = v18 ^ kc::<V, HALF>(k, 0);
        let v20 = v17 - v19;
        let v21 = v17 + v19;
        let v22 = swap_re_im(v21);
        let v23 = v8 - v20;
        let v24 = v20.mul_adde(kc::<V, HALF>(k, 2), v8);
        let v25 = v22.mul_adde(kc::<V, HALF>(k, 1), v24);
        let v26 = v22.nmul_adde(kc::<V, HALF>(k, 1), v24);
        let v27 = v2 - v6;
        let v28 = v2 + v6;
        let v29 = swap_re_im(v28);
        let v30 = v29 * kc::<V, HALF>(k, 1);
        let v31 = v28.mul_adde(kc::<V, HALF>(k, 2), v30);
        let v32 = swap_re_im(v31);
        let v33 = v32 ^ kc::<V, HALF>(k, 0);
        let v34 = v27 + v33;
        let v35 = v27 - v33;
        let v36 = v35 ^ kc::<V, HALF>(k, 0);
        let v37 = v34 - v36;
        let v38 = v34 + v36;
        let v39 = swap_re_im(v38);
        let v40 = v0 ^ kc::<V, HALF>(k, 0);
        let v41 = swap_re_im(v0);
        let v42 = v40 - v41;
        let v43 = v42 - v37;
        let v44 = v37.mul_adde(kc::<V, HALF>(k, 2), v42);
        let v45 = v39.nmul_adde(kc::<V, HALF>(k, 1), v44);
        let v46 = v39.mul_adde(kc::<V, HALF>(k, 1), v44);
        let v47 = v46 + v26;
        let v48 = v47 * kc::<V, HALF>(k, 5);
        let v49 = v46 - v26;
        let v50 = v49 * kc::<V, HALF>(k, 5);
        let v51 = v45 - v25;
        let v52 = v51 * kc::<V, HALF>(k, 5);
        let v53 = v45 + v25;
        let v54 = v53 * kc::<V, HALF>(k, 5);
        let v55 = v43 + v23;
        let v56 = v55 * kc::<V, HALF>(k, 5);
        let v57 = v43 - v23;
        let v58 = v57 * kc::<V, HALF>(k, 5);
        [v56, v52, v48, v58, v54, v50]
    }
}

/// Planar r2c N = 14: 119 real-vector ops, 8 constants (`RTABLE_R2C14`, forward table).
#[inline(always)]
pub fn r2c14<C: ComplexVector>(a: [C; 7], k: &[C::Real; 8]) -> [C; 7] {
    let [a0, a1, a2, a3, a4, a5, a6] = a;
    let v0 = a0.re();
    let v1 = a0.im();
    let v2 = a1.re();
    let v3 = a1.im();
    let v4 = a2.re();
    let v5 = a2.im();
    let v6 = a3.re();
    let v7 = a3.im();
    let v8 = a4.re();
    let v9 = a4.im();
    let v10 = a5.re();
    let v11 = a5.im();
    let v12 = a6.re();
    let v13 = a6.im();
    let v14 = v6 + v8;
    let v15 = v6 - v8;
    let v16 = v5 - v11;
    let v17 = v5 + v11;
    let v18 = v16 * k[3];
    let v19 = v7 + v9;
    let v20 = v7 - v9;
    let v21 = v3 + v13;
    let v22 = v3 - v13;
    let v23 = v22.mul_adde(k[4], v18);
    let v24 = v20.mul_adde(k[5], v23);
    let v25 = v21.nmul_adde(k[1], v1);
    let v26 = v17.nmul_adde(k[2], v25);
    let v27 = v19.mul_adde(k[0], v26);
    let v28 = v16 * k[5];
    let v29 = v16 * k[4];
    let v30 = v22.mul_sube(k[5], v29);
    let v31 = v22.mul_sube(k[3], v28);
    let v32 = v20.nmul_adde(k[4], v31);
    let v33 = v20.mul_adde(k[3], v30);
    let v34 = v21.mul_adde(k[0], v1);
    let v35 = v17.nmul_adde(k[1], v34);
    let v36 = v19.nmul_adde(k[2], v35);
    let v37 = v4 + v10;
    let v38 = v4 - v10;
    let v39 = v38 * k[3];
    let v40 = v38 * k[4];
    let v41 = v38 * k[5];
    let v42 = v21.nmul_adde(k[2], v1);
    let v43 = v1 + v21;
    let v44 = v17.mul_adde(k[0], v42);
    let v45 = v17 + v43;
    let v46 = v19 + v45;
    let v47 = v19.nmul_adde(k[1], v44);
    let v48 = v2 - v12;
    let v49 = v2 + v12;
    let v50 = v48.nmul_adde(k[3], v41);
    let v51 = v48.nmul_sube(k[4], v39);
    let v52 = v48.nmul_adde(k[5], v40);
    let v53 = v15.mul_adde(k[4], v50);
    let v54 = v15.nmul_adde(k[3], v52);
    let v55 = v15.nmul_adde(k[5], v51);
    let v56 = v36 - v55;
    let v57 = v36 + v55;
    let v58 = v0 + v49;
    let v59 = v37 + v58;
    let v60 = v14 + v59;
    let v61 = v60 - v46;
    let v62 = v60 + v46;
    let v63 = v57 - v56;
    let v64 = v57 + v56;
    let v65 = v49.nmul_adde(k[1], v0);
    let v66 = v37.nmul_adde(k[2], v65);
    let v67 = v14.mul_adde(k[0], v66);
    let v68 = v67 + v32;
    let v69 = v67 - v32;
    let v70 = v27 + v53;
    let v71 = v27 - v53;
    let v72 = v68 - v69;
    let v73 = v68 + v69;
    let v74 = v49.mul_adde(k[0], v0);
    let v75 = v49.nmul_adde(k[2], v0);
    let v76 = v37.mul_adde(k[0], v75);
    let v77 = v37.nmul_adde(k[1], v74);
    let v78 = v14.nmul_adde(k[1], v76);
    let v79 = v14.nmul_adde(k[2], v77);
    let v80 = v70 - v71;
    let v81 = v70 + v71;
    let v82 = v64 * k[6];
    let v83 = v64 * k[6];
    let v84 = v83 * k[5];
    let v85 = v81 * k[6];
    let v86 = v81 * k[6];
    let v87 = v86 * k[4];
    let v88 = v72 * k[6];
    let v89 = v88.nmul_sube(k[0], v87);
    let v90 = v80.mul_adde(k[7], v89);
    let v91 = v80.mul_sube(k[7], v89);
    let v92 = -v91;
    let v93 = v72 * k[6];
    let v94 = v93 * k[4];
    let v95 = v85.mul_sube(k[0], v94);
    let v96 = v73.mul_sube(k[7], v95);
    let v97 = v73.mul_adde(k[7], v95);
    let v98 = v47 + v54;
    let v99 = v47 - v54;
    let v100 = v79 + v24;
    let v101 = v79 - v24;
    let v102 = v100 - v101;
    let v103 = v100 + v101;
    let v104 = v98 + v99;
    let v105 = v98 - v99;
    let v106 = v104 * k[6];
    let v107 = v104 * k[6];
    let v108 = v107 * k[3];
    let v109 = v102 * k[6];
    let v110 = v109.nmul_sube(k[2], v84);
    let v111 = v63.mul_adde(k[7], v110);
    let v112 = v63.mul_sube(k[7], v110);
    let v113 = -v112;
    let v114 = v102 * k[6];
    let v115 = v114 * k[5];
    let v116 = v82.mul_sube(k[2], v115);
    let v117 = v103.mul_adde(k[7], v116);
    let v118 = v103.mul_sube(k[7], v116);
    let v119 = v78 + v33;
    let v120 = v78 - v33;
    let v121 = v119 + v120;
    let v122 = v119 - v120;
    let v123 = v122 * k[6];
    let v124 = v122 * k[6];
    let v125 = v124.nmul_sube(k[1], v108);
    let v126 = v105.mul_adde(k[7], v125);
    let v127 = v105.mul_sube(k[7], v125);
    let v128 = -v127;
    let v129 = v123 * k[3];
    let v130 = v106.mul_sube(k[1], v129);
    let v131 = v121.mul_sube(k[7], v130);
    let v132 = v121.mul_adde(k[7], v130);
    [C::from_parts(v62, v61), C::from_parts(v117, v111), C::from_parts(v97, v90), C::from_parts(v132, v126), C::from_parts(v131, v128), C::from_parts(v96, v92), C::from_parts(v118, v113)]
}

/// [`r2c14`] from `s` to `d`.
///
/// # Safety
///
/// `s` and `d` hold the signal and spectrum blocks of N = 14, and `k` the table.
#[inline(always)]
unsafe fn run_r2c14<C: ComplexVector>(s: *const C, d: *mut C, k: &[RealElement<C>], scale: Option<C::Real>) {
    let k: [C::Real; 8] = [C::Real::splat(k[0]), C::Real::splat(k[1]), C::Real::splat(k[2]), C::Real::splat(k[3]), C::Real::splat(k[4]), C::Real::splat(k[5]), C::Real::splat(k[6]), C::Real::splat(k[7])];
    unsafe {
        let y = r2c14::<C>([*s, *s.add(1), *s.add(2), *s.add(3), *s.add(4), *s.add(5), *s.add(6)], &k);
        let z = <C::Real as NumericVector>::ZERO;
        if let Some(sc) = scale {
            *d = C::from_parts(y[0].re() * sc, z);
            *d.add(1) = y[1] * sc;
            *d.add(2) = y[2] * sc;
            *d.add(3) = y[3] * sc;
            *d.add(4) = y[4] * sc;
            *d.add(5) = y[5] * sc;
            *d.add(6) = y[6] * sc;
            *d.add(7) = C::from_parts(y[0].im() * sc, z);
        } else {
            *d = C::from_parts(y[0].re(), z);
            *d.add(1) = y[1];
            *d.add(2) = y[2];
            *d.add(3) = y[3];
            *d.add(4) = y[4];
            *d.add(5) = y[5];
            *d.add(6) = y[6];
            *d.add(7) = C::from_parts(y[0].im(), z);
        }
    }
}

/// Packed pr2c14 (h = 7 values each way, forward table): 72 ops, 9 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_real_packed_table`]).
#[inline(always)]
pub unsafe fn pr2c14<V: Packed, const HALF: bool>(a: [V; 7], k: *const V::Element) -> [V; 7] {
    unsafe {
        let [v0, v1, v2, v3, v4, v5, v6] = a;
        let v7 = v3 + v4;
        let v8 = v3 - v4;
        let v9 = swap_re_im(v8);
        let v10 = v2 + v5;
        let v11 = v2 - v5;
        let v12 = swap_re_im(v11);
        let v13 = v12 * kc::<V, HALF>(k, 4);
        let v14 = v12 * kc::<V, HALF>(k, 6);
        let v15 = v12 * kc::<V, HALF>(k, 5);
        let v16 = v1 + v6;
        let v17 = v1 - v6;
        let v18 = swap_re_im(v17);
        let v19 = v18.mul_adde(kc::<V, HALF>(k, 5), v13);
        let v20 = v9.mul_adde(kc::<V, HALF>(k, 6), v19);
        let v21 = v18.mul_sube(kc::<V, HALF>(k, 4), v14);
        let v22 = v18.mul_sube(kc::<V, HALF>(k, 6), v15);
        let v23 = v9.mul_adde(kc::<V, HALF>(k, 4), v22);
        let v24 = v9.nmul_adde(kc::<V, HALF>(k, 5), v21);
        let v25 = v0 + v16;
        let v26 = v10 + v25;
        let v27 = v7 + v26;
        let v28 = v27 ^ kc::<V, HALF>(k, 0);
        let v29 = swap_re_im(v27);
        let v30 = v28 + v29;
        let v31 = v16.mul_adde(kc::<V, HALF>(k, 1), v0);
        let v32 = v10.nmul_adde(kc::<V, HALF>(k, 2), v31);
        let v33 = v7.nmul_adde(kc::<V, HALF>(k, 3), v32);
        let v34 = v33 + v20;
        let v35 = v33 - v20;
        let v36 = v35 ^ kc::<V, HALF>(k, 0);
        let v37 = v34 - v36;
        let v38 = v34 + v36;
        let v39 = v37 * kc::<V, HALF>(k, 7);
        let v40 = v39 * kc::<V, HALF>(k, 6);
        let v41 = swap_re_im(v37);
        let v42 = v41 * kc::<V, HALF>(k, 7);
        let v43 = v42.mul_sube(kc::<V, HALF>(k, 3), v40);
        let v44 = v38.mul_adde(kc::<V, HALF>(k, 8), v43);
        let v45 = v38.mul_sube(kc::<V, HALF>(k, 8), v43);
        let v46 = v45 ^ kc::<V, HALF>(k, 0);
        let v47 = v16.nmul_adde(kc::<V, HALF>(k, 2), v0);
        let v48 = v16.nmul_adde(kc::<V, HALF>(k, 3), v0);
        let v49 = v10.mul_adde(kc::<V, HALF>(k, 1), v48);
        let v50 = v10.nmul_adde(kc::<V, HALF>(k, 3), v47);
        let v51 = v7.mul_adde(kc::<V, HALF>(k, 1), v50);
        let v52 = v7.nmul_adde(kc::<V, HALF>(k, 2), v49);
        let v53 = v52 + v23;
        let v54 = v52 - v23;
        let v55 = v54 ^ kc::<V, HALF>(k, 0);
        let v56 = v53 - v55;
        let v57 = v53 + v55;
        let v58 = v56 * kc::<V, HALF>(k, 7);
        let v59 = v58 * kc::<V, HALF>(k, 4);
        let v60 = swap_re_im(v56);
        let v61 = v60 * kc::<V, HALF>(k, 7);
        let v62 = v61.mul_sube(kc::<V, HALF>(k, 2), v59);
        let v63 = v57.mul_adde(kc::<V, HALF>(k, 8), v62);
        let v64 = v57.mul_sube(kc::<V, HALF>(k, 8), v62);
        let v65 = v64 ^ kc::<V, HALF>(k, 0);
        let v66 = v51 + v24;
        let v67 = v51 - v24;
        let v68 = v67 ^ kc::<V, HALF>(k, 0);
        let v69 = v66 - v68;
        let v70 = v66 + v68;
        let v71 = v69 * kc::<V, HALF>(k, 7);
        let v72 = v71 * kc::<V, HALF>(k, 5);
        let v73 = swap_re_im(v69);
        let v74 = v73 * kc::<V, HALF>(k, 7);
        let v75 = v74.mul_sube(kc::<V, HALF>(k, 1), v72);
        let v76 = v70.mul_adde(kc::<V, HALF>(k, 8), v75);
        let v77 = v70.mul_sube(kc::<V, HALF>(k, 8), v75);
        let v78 = v77 ^ kc::<V, HALF>(k, 0);
        [v30, v44, v76, v63, v65, v78, v46]
    }
}

/// Planar c2r N = 14: 116 real-vector ops, 6 constants (`RTABLE_C2R14`, inverse table).
#[inline(always)]
pub fn c2r14<C: ComplexVector>(a: [C; 7], k: &[C::Real; 6]) -> [C; 7] {
    let [a0, a1, a2, a3, a4, a5, a6] = a;
    let v0 = a0.re();
    let v1 = a0.im();
    let v2 = a1.re();
    let v3 = a1.im();
    let v4 = a2.re();
    let v5 = a2.im();
    let v6 = a3.re();
    let v7 = a3.im();
    let v8 = a4.re();
    let v9 = a4.im();
    let v10 = a5.re();
    let v11 = a5.im();
    let v12 = a6.re();
    let v13 = a6.im();
    let v14 = v6 + v8;
    let v15 = v6 - v8;
    let v16 = v7 - v9;
    let v17 = v7 + v9;
    let v18 = v4 + v10;
    let v19 = v4 - v10;
    let v20 = v5 - v11;
    let v21 = v5 + v11;
    let v22 = v0 + v1;
    let v23 = v1 - v0;
    let v24 = v2 + v12;
    let v25 = v2 - v12;
    let v26 = v3 - v13;
    let v27 = v3 + v13;
    let v28 = v21 * k[2];
    let v29 = v19.mul_adde(k[3], v28);
    let v30 = v19 * k[2];
    let v31 = v21.mul_sube(k[3], v30);
    let v32 = v15 * k[0];
    let v33 = v17.mul_sube(k[1], v32);
    let v34 = v17 * k[0];
    let v35 = v15.mul_adde(k[1], v34);
    let v36 = v14 - v33;
    let v37 = v14 + v33;
    let v38 = v36 + v37;
    let v39 = v36 - v37;
    let v40 = v27 * k[4];
    let v41 = v25.mul_adde(k[5], v40);
    let v42 = v25 * k[4];
    let v43 = v27.mul_sube(k[5], v42);
    let v44 = v18 + v31;
    let v45 = v18 - v31;
    let v46 = v45 + v44;
    let v47 = v45 - v44;
    let v48 = v20 - v29;
    let v49 = v20 + v29;
    let v50 = v24 - v43;
    let v51 = v24 + v43;
    let v52 = v50 - v51;
    let v53 = v50 + v51;
    let v54 = v22 + v53;
    let v55 = v46 + v54;
    let v56 = v38 + v55;
    let v57 = v53.mul_sube(k[1], v22);
    let v58 = v46.mul_adde(k[5], v57);
    let v59 = v38.nmul_adde(k[3], v58);
    let v60 = v26 + v41;
    let v61 = v26 - v41;
    let v62 = v16 - v35;
    let v63 = v16 + v35;
    let v64 = v63 - v62;
    let v65 = v63 + v62;
    let v66 = v60 - v61;
    let v67 = v60 + v61;
    let v68 = v47 * k[2];
    let v69 = v52.nmul_adde(k[4], v68);
    let v70 = v39.nmul_adde(k[0], v69);
    let v71 = v49 - v48;
    let v72 = v49 + v48;
    let v73 = v47 * k[0];
    let v74 = v47 * k[4];
    let v75 = v52.nmul_adde(k[0], v74);
    let v76 = v52.nmul_sube(k[2], v73);
    let v77 = v39.nmul_adde(k[4], v76);
    let v78 = v39.mul_adde(k[2], v75);
    let v79 = v72 * k[2];
    let v80 = v67.mul_sube(k[4], v79);
    let v81 = v65.mul_adde(k[0], v80);
    let v82 = v53.mul_sube(k[5], v22);
    let v83 = v53.nmul_sube(k[3], v22);
    let v84 = v46.nmul_adde(k[3], v82);
    let v85 = v46.mul_adde(k[1], v83);
    let v86 = v38.mul_adde(k[1], v84);
    let v87 = v38.mul_adde(k[5], v85);
    let v88 = v66.mul_adde(k[1], v23);
    let v89 = v71.mul_adde(k[5], v88);
    let v90 = v64.nmul_adde(k[3], v89);
    let v91 = v90 - v78;
    let v92 = -v91;
    let v93 = v90 + v78;
    let v94 = -v93;
    let v95 = v72 * k[4];
    let v96 = v67.mul_sube(k[0], v95);
    let v97 = v65.nmul_adde(k[2], v96);
    let v98 = v72 * k[0];
    let v99 = v67.mul_adde(k[2], v98);
    let v100 = v65.mul_adde(k[4], v99);
    let v101 = v66.nmul_adde(k[3], v23);
    let v102 = v71.mul_adde(k[1], v101);
    let v103 = v64.mul_adde(k[5], v102);
    let v104 = v23 - v66;
    let v105 = v66.mul_adde(k[5], v23);
    let v106 = v71 - v104;
    let v107 = v64 + v106;
    let v108 = v71.nmul_adde(k[3], v105);
    let v109 = v64.mul_adde(k[1], v108);
    let v110 = v59 + v97;
    let v111 = v59 - v97;
    let v112 = -v110;
    let v113 = -v111;
    let v114 = v103 + v77;
    let v115 = -v114;
    let v116 = v103 - v77;
    let v117 = -v116;
    let v118 = v87 + v100;
    let v119 = v87 - v100;
    let v120 = -v119;
    let v121 = -v118;
    let v122 = v109 + v70;
    let v123 = v109 - v70;
    let v124 = -v123;
    let v125 = -v122;
    let v126 = v86 + v81;
    let v127 = v86 - v81;
    let v128 = -v126;
    let v129 = -v127;
    [C::from_parts(v56, v107), C::from_parts(v120, v117), C::from_parts(v113, v92), C::from_parts(v129, v124), C::from_parts(v128, v125), C::from_parts(v112, v94), C::from_parts(v121, v115)]
}

/// [`c2r14`] from `s` to `d`.
///
/// # Safety
///
/// `s` and `d` hold the spectrum and signal blocks of N = 14, and `k` the table.
#[inline(always)]
unsafe fn run_c2r14<C: ComplexVector>(s: *const C, d: *mut C, k: &[RealElement<C>], scale: Option<C::Real>) {
    let k: [C::Real; 6] = [C::Real::splat(k[0]), C::Real::splat(k[1]), C::Real::splat(k[2]), C::Real::splat(k[3]), C::Real::splat(k[4]), C::Real::splat(k[5])];
    unsafe {
        let y = c2r14::<C>([C::from_parts((*s).re(), (*s.add(7)).re()), *s.add(1), *s.add(2), *s.add(3), *s.add(4), *s.add(5), *s.add(6)], &k);
        if let Some(sc) = scale {
            *d = y[0] * sc;
            *d.add(1) = y[1] * sc;
            *d.add(2) = y[2] * sc;
            *d.add(3) = y[3] * sc;
            *d.add(4) = y[4] * sc;
            *d.add(5) = y[5] * sc;
            *d.add(6) = y[6] * sc;
        } else {
            *d = y[0];
            *d.add(1) = y[1];
            *d.add(2) = y[2];
            *d.add(3) = y[3];
            *d.add(4) = y[4];
            *d.add(5) = y[5];
            *d.add(6) = y[6];
        }
    }
}

/// Packed pc2r14 (h = 7 values each way, inverse table): 78 ops, 8 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_real_packed_table`]).
#[inline(always)]
pub unsafe fn pc2r14<V: Packed, const HALF: bool>(a: [V; 7], k: *const V::Element) -> [V; 7] {
    unsafe {
        let [v0, v1, v2, v3, v4, v5, v6] = a;
        let v7 = v4 ^ kc::<V, HALF>(k, 0);
        let v8 = v5 ^ kc::<V, HALF>(k, 0);
        let v9 = v6 ^ kc::<V, HALF>(k, 0);
        let v10 = v1 - v9;
        let v11 = v1 + v9;
        let v12 = swap_re_im(v11);
        let v13 = v12 * kc::<V, HALF>(k, 5);
        let v14 = v11.mul_adde(kc::<V, HALF>(k, 6), v13);
        let v15 = swap_re_im(v14);
        let v16 = v15 ^ kc::<V, HALF>(k, 0);
        let v17 = v10 + v16;
        let v18 = v10 - v16;
        let v19 = v18 ^ kc::<V, HALF>(k, 0);
        let v20 = v17 - v19;
        let v21 = v17 + v19;
        let v22 = swap_re_im(v21);
        let v23 = v2 - v8;
        let v24 = v2 + v8;
        let v25 = swap_re_im(v24);
        let v26 = v25 * kc::<V, HALF>(k, 3);
        let v27 = v24.mul_adde(kc::<V, HALF>(k, 4), v26);
        let v28 = swap_re_im(v27);
        let v29 = v28 ^ kc::<V, HALF>(k, 0);
        let v30 = v23 + v29;
        let v31 = v23 - v29;
        let v32 = v31 ^ kc::<V, HALF>(k, 0);
        let v33 = v30 - v32;
        let v34 = v30 + v32;
        let v35 = swap_re_im(v34);
        let v36 = v35 * kc::<V, HALF>(k, 1);
        let v37 = v22.mul_adde(kc::<V, HALF>(k, 3), v36);
        let v38 = v35 * kc::<V, HALF>(k, 5);
        let v39 = v22.mul_sube(kc::<V, HALF>(k, 1), v38);
        let v40 = v35 * kc::<V, HALF>(k, 3);
        let v41 = v22.mul_sube(kc::<V, HALF>(k, 5), v40);
        let v42 = v3 - v7;
        let v43 = v3 + v7;
        let v44 = swap_re_im(v43);
        let v45 = v44 * kc::<V, HALF>(k, 1);
        let v46 = v43.mul_adde(kc::<V, HALF>(k, 2), v45);
        let v47 = swap_re_im(v46);
        let v48 = v47 ^ kc::<V, HALF>(k, 0);
        let v49 = v42 + v48;
        let v50 = v42 - v48;
        let v51 = v50 ^ kc::<V, HALF>(k, 0);
        let v52 = v49 - v51;
        let v53 = v49 + v51;
        let v54 = swap_re_im(v53);
        let v55 = v54.mul_adde(kc::<V, HALF>(k, 5), v37);
        let v56 = v54.nmul_adde(kc::<V, HALF>(k, 3), v39);
        let v57 = v54.mul_adde(kc::<V, HALF>(k, 1), v41);
        let v58 = v0 ^ kc::<V, HALF>(k, 0);
        let v59 = swap_re_im(v0);
        let v60 = v58 - v59;
        let v61 = v60 - v20;
        let v62 = v33 - v61;
        let v63 = v52 + v62;
        let v64 = v20.nmul_adde(kc::<V, HALF>(k, 4), v60);
        let v65 = v33.mul_adde(kc::<V, HALF>(k, 2), v64);
        let v66 = v52.mul_adde(kc::<V, HALF>(k, 6), v65);
        let v67 = v66 - v55;
        let v68 = v67 * kc::<V, HALF>(k, 7);
        let v69 = v66 + v55;
        let v70 = v69 * kc::<V, HALF>(k, 7);
        let v71 = v20.mul_adde(kc::<V, HALF>(k, 2), v60);
        let v72 = v20.mul_adde(kc::<V, HALF>(k, 6), v60);
        let v73 = v33.nmul_adde(kc::<V, HALF>(k, 4), v72);
        let v74 = v33.mul_adde(kc::<V, HALF>(k, 6), v71);
        let v75 = v52.nmul_adde(kc::<V, HALF>(k, 4), v74);
        let v76 = v52.mul_adde(kc::<V, HALF>(k, 2), v73);
        let v77 = v76 - v57;
        let v78 = v77 * kc::<V, HALF>(k, 7);
        let v79 = v76 + v57;
        let v80 = v79 * kc::<V, HALF>(k, 7);
        let v81 = v75 - v56;
        let v82 = v81 * kc::<V, HALF>(k, 7);
        let v83 = v75 + v56;
        let v84 = v83 * kc::<V, HALF>(k, 7);
        [v63, v68, v82, v78, v80, v84, v70]
    }
}

/// Planar r2c N = 16: 110 real-vector ops, 8 constants (`RTABLE_R2C16`, forward table).
#[inline(always)]
pub fn r2c16<C: ComplexVector>(a: [C; 8], k: &[C::Real; 8]) -> [C; 8] {
    let [a0, a1, a2, a3, a4, a5, a6, a7] = a;
    let v0 = a0.re();
    let v1 = a0.im();
    let v2 = a1.re();
    let v3 = a1.im();
    let v4 = a2.re();
    let v5 = a2.im();
    let v6 = a3.re();
    let v7 = a3.im();
    let v8 = a4.re();
    let v9 = a4.im();
    let v10 = a5.re();
    let v11 = a5.im();
    let v12 = a6.re();
    let v13 = a6.im();
    let v14 = a7.re();
    let v15 = a7.im();
    let v16 = v5 - v13;
    let v17 = v5 + v13;
    let v18 = v1 + v9;
    let v19 = v1 - v9;
    let v20 = v2 + v10;
    let v21 = v2 - v10;
    let v22 = v18 + v17;
    let v23 = v18 - v17;
    let v24 = v3 - v11;
    let v25 = v3 + v11;
    let v26 = v4 + v12;
    let v27 = v4 - v12;
    let v28 = v0 + v8;
    let v29 = v0 - v8;
    let v30 = v19 + v27;
    let v31 = v19 - v27;
    let v32 = v28 + v26;
    let v33 = v28 - v26;
    let v34 = v7 + v15;
    let v35 = v7 - v15;
    let v36 = v29 - v16;
    let v37 = v29 + v16;
    let v38 = v25 + v34;
    let v39 = v25 - v34;
    let v40 = v24 * k[0];
    let v41 = v21.mul_adde(k[1], v40);
    let v42 = v21 * k[0];
    let v43 = v24.mul_sube(k[1], v42);
    let v44 = v22 - v38;
    let v45 = -v44;
    let v46 = v22 + v38;
    let v47 = v6 - v14;
    let v48 = v6 + v14;
    let v49 = v33 - v39;
    let v50 = v33 + v39;
    let v51 = v35 * k[0];
    let v52 = v47.mul_sube(k[1], v51);
    let v53 = v47 * k[0];
    let v54 = v35.mul_adde(k[1], v53);
    let v55 = v41 + v52;
    let v56 = v41 - v52;
    let v57 = v37 + v56;
    let v58 = v37 - v56;
    let v59 = v30 - v55;
    let v60 = v30 + v55;
    let v61 = v20 - v48;
    let v62 = v20 + v48;
    let v63 = v32 - v62;
    let v64 = v32 + v62;
    let v65 = v64 - v46;
    let v66 = v64 + v46;
    let v67 = v43 + v54;
    let v68 = v43 - v54;
    let v69 = v50 + v49;
    let v70 = v50 - v49;
    let v71 = v36 - v67;
    let v72 = v36 + v67;
    let v73 = v23 + v61;
    let v74 = v23 - v61;
    let v75 = v31 + v68;
    let v76 = v31 - v68;
    let v77 = v70 * k[2];
    let v78 = v70 * k[2];
    let v79 = v78 * k[0];
    let v80 = v72 + v58;
    let v81 = v72 - v58;
    let v82 = v74 + v73;
    let v83 = v74 - v73;
    let v84 = v59 + v76;
    let v85 = v59 - v76;
    let v86 = v57 + v71;
    let v87 = v57 - v71;
    let v88 = v75 + v60;
    let v89 = v75 - v60;
    let v90 = v82 * k[2];
    let v91 = v90.mul_sube(k[1], v79);
    let v92 = v69.mul_sube(k[5], v91);
    let v93 = v69.mul_adde(k[5], v91);
    let v94 = v82 * k[2];
    let v95 = v94 * k[0];
    let v96 = v77.nmul_sube(k[1], v95);
    let v97 = v83.mul_adde(k[5], v96);
    let v98 = v83.mul_sube(k[5], v96);
    let v99 = -v98;
    let v100 = v81 * k[2];
    let v101 = v81 * k[2];
    let v102 = v101 * k[6];
    let v103 = v84 * k[2];
    let v104 = v84 * k[2];
    let v105 = v104.mul_sube(k[7], v102);
    let v106 = v103 * k[6];
    let v107 = v100.nmul_sube(k[7], v106);
    let v108 = v80.mul_adde(k[5], v105);
    let v109 = v80.mul_sube(k[5], v105);
    let v110 = v85.mul_adde(k[5], v107);
    let v111 = v85.mul_sube(k[5], v107);
    let v112 = -v111;
    let v113 = v87 * k[2];
    let v114 = v113 * k[3];
    let v115 = v87 * k[2];
    let v116 = v88 * k[2];
    let v117 = v116.mul_sube(k[4], v114);
    let v118 = v86.mul_adde(k[5], v117);
    let v119 = v86.mul_sube(k[5], v117);
    let v120 = v88 * k[2];
    let v121 = v120 * k[3];
    let v122 = v115.nmul_sube(k[4], v121);
    let v123 = v89.mul_adde(k[5], v122);
    let v124 = v89.mul_sube(k[5], v122);
    let v125 = -v124;
    [C::from_parts(v66, v65), C::from_parts(v118, v123), C::from_parts(v93, v97), C::from_parts(v108, v110), C::from_parts(v63, v45), C::from_parts(v109, v112), C::from_parts(v92, v99), C::from_parts(v119, v125)]
}

/// [`r2c16`] from `s` to `d`.
///
/// # Safety
///
/// `s` and `d` hold the signal and spectrum blocks of N = 16, and `k` the table.
#[inline(always)]
unsafe fn run_r2c16<C: ComplexVector>(s: *const C, d: *mut C, k: &[RealElement<C>], scale: Option<C::Real>) {
    let k: [C::Real; 8] = [C::Real::splat(k[0]), C::Real::splat(k[1]), C::Real::splat(k[2]), C::Real::splat(k[3]), C::Real::splat(k[4]), C::Real::splat(k[5]), C::Real::splat(k[6]), C::Real::splat(k[7])];
    unsafe {
        let y = r2c16::<C>([*s, *s.add(1), *s.add(2), *s.add(3), *s.add(4), *s.add(5), *s.add(6), *s.add(7)], &k);
        let z = <C::Real as NumericVector>::ZERO;
        if let Some(sc) = scale {
            *d = C::from_parts(y[0].re() * sc, z);
            *d.add(1) = y[1] * sc;
            *d.add(2) = y[2] * sc;
            *d.add(3) = y[3] * sc;
            *d.add(4) = y[4] * sc;
            *d.add(5) = y[5] * sc;
            *d.add(6) = y[6] * sc;
            *d.add(7) = y[7] * sc;
            *d.add(8) = C::from_parts(y[0].im() * sc, z);
        } else {
            *d = C::from_parts(y[0].re(), z);
            *d.add(1) = y[1];
            *d.add(2) = y[2];
            *d.add(3) = y[3];
            *d.add(4) = y[4];
            *d.add(5) = y[5];
            *d.add(6) = y[6];
            *d.add(7) = y[7];
            *d.add(8) = C::from_parts(y[0].im(), z);
        }
    }
}

/// Packed pr2c16 (h = 8 values each way, forward table): 73 ops, 9 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_real_packed_table`]).
#[inline(always)]
pub unsafe fn pr2c16<V: Packed, const HALF: bool>(a: [V; 8], k: *const V::Element) -> [V; 8] {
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
        let v32 = v15 - v31;
        let v33 = v15 + v31;
        let v34 = v32 ^ kc::<V, HALF>(k, 0);
        let v35 = v14 + v28;
        let v36 = v14 - v28;
        let v37 = v36 ^ kc::<V, HALF>(k, 0);
        let v38 = v33 - v37;
        let v39 = v33 + v37;
        let v40 = v38 * kc::<V, HALF>(k, 3);
        let v41 = v40 * kc::<V, HALF>(k, 7);
        let v42 = swap_re_im(v38);
        let v43 = v42 * kc::<V, HALF>(k, 3);
        let v44 = v43.mul_sube(kc::<V, HALF>(k, 8), v41);
        let v45 = v39.mul_adde(kc::<V, HALF>(k, 6), v44);
        let v46 = v39.mul_sube(kc::<V, HALF>(k, 6), v44);
        let v47 = v46 ^ kc::<V, HALF>(k, 0);
        let v48 = v35 - v34;
        let v49 = v35 + v34;
        let v50 = v48 * kc::<V, HALF>(k, 3);
        let v51 = v50 * kc::<V, HALF>(k, 4);
        let v52 = swap_re_im(v48);
        let v53 = v52 * kc::<V, HALF>(k, 3);
        let v54 = v53.mul_sube(kc::<V, HALF>(k, 5), v51);
        let v55 = v49.mul_adde(kc::<V, HALF>(k, 6), v54);
        let v56 = v49.mul_sube(kc::<V, HALF>(k, 6), v54);
        let v57 = v56 ^ kc::<V, HALF>(k, 0);
        let v58 = v18 + v23;
        let v59 = v18 - v23;
        let v60 = swap_re_im(v59);
        let v61 = v60 ^ kc::<V, HALF>(k, 0);
        let v62 = v17 + v61;
        let v63 = v17 - v61;
        let v64 = v63 ^ kc::<V, HALF>(k, 0);
        let v65 = v62 - v64;
        let v66 = v62 + v64;
        let v67 = v65 * kc::<V, HALF>(k, 3);
        let v68 = v67 * kc::<V, HALF>(k, 1);
        let v69 = swap_re_im(v65);
        let v70 = v69 * kc::<V, HALF>(k, 3);
        let v71 = v70.mul_sube(kc::<V, HALF>(k, 2), v68);
        let v72 = v66.mul_adde(kc::<V, HALF>(k, 6), v71);
        let v73 = v66.mul_sube(kc::<V, HALF>(k, 6), v71);
        let v74 = v73 ^ kc::<V, HALF>(k, 0);
        let v75 = v16 + v58;
        let v76 = v16 - v58;
        let v77 = v76 ^ kc::<V, HALF>(k, 0);
        let v78 = v75 ^ kc::<V, HALF>(k, 0);
        let v79 = swap_re_im(v75);
        let v80 = v78 + v79;
        [v80, v55, v72, v45, v77, v47, v74, v57]
    }
}

/// Planar c2r N = 16: 111 real-vector ops, 6 constants (`RTABLE_C2R16`, inverse table).
#[inline(always)]
pub fn c2r16<C: ComplexVector>(a: [C; 8], k: &[C::Real; 6]) -> [C; 8] {
    let [a0, a1, a2, a3, a4, a5, a6, a7] = a;
    let v0 = a0.re();
    let v1 = a0.im();
    let v2 = a1.re();
    let v3 = a1.im();
    let v4 = a2.re();
    let v5 = a2.im();
    let v6 = a3.re();
    let v7 = a3.im();
    let v8 = a4.re();
    let v9 = a4.im();
    let v10 = a5.re();
    let v11 = a5.im();
    let v12 = a6.re();
    let v13 = a6.im();
    let v14 = a7.re();
    let v15 = a7.im();
    let v16 = v0 + v1;
    let v17 = v1 - v0;
    let v18 = v8 + v8;
    let v19 = v9 + v9;
    let v20 = v4 + v12;
    let v21 = v4 - v12;
    let v22 = v5 - v13;
    let v23 = v5 + v13;
    let v24 = v2 + v14;
    let v25 = v2 - v14;
    let v26 = v3 - v15;
    let v27 = v3 + v15;
    let v28 = v6 + v10;
    let v29 = v6 - v10;
    let v30 = v7 - v11;
    let v31 = v7 + v11;
    let v32 = v25 * k[2];
    let v33 = v27.mul_sube(k[3], v32);
    let v34 = v27 * k[2];
    let v35 = v25.mul_adde(k[3], v34);
    let v36 = v24 + v33;
    let v37 = v24 - v33;
    let v38 = v16 + v18;
    let v39 = v18 - v16;
    let v40 = v26 - v35;
    let v41 = v26 + v35;
    let v42 = v29 * k[4];
    let v43 = v31.mul_sube(k[5], v42);
    let v44 = v31 * k[4];
    let v45 = v29.mul_adde(k[5], v44);
    let v46 = v28 - v43;
    let v47 = v28 + v43;
    let v48 = v30 - v45;
    let v49 = v30 + v45;
    let v50 = v37 - v47;
    let v51 = v37 + v47;
    let v52 = v36 + v46;
    let v53 = v46 - v36;
    let v54 = v40 - v49;
    let v55 = v40 + v49;
    let v56 = v17 + v19;
    let v57 = v17 - v19;
    let v58 = v51 + v52;
    let v59 = v51 - v52;
    let v60 = v41 - v48;
    let v61 = v41 + v48;
    let v62 = v23 * k[0];
    let v63 = v21.mul_adde(k[1], v62);
    let v64 = v21 * k[0];
    let v65 = v23.mul_sube(k[1], v64);
    let v66 = v60 + v54;
    let v67 = v60 - v54;
    let v68 = v61 * k[0];
    let v69 = v50.mul_adde(k[1], v68);
    let v70 = v50 * k[0];
    let v71 = v61.mul_sube(k[1], v70);
    let v72 = v22 - v63;
    let v73 = v22 + v63;
    let v74 = v73 - v72;
    let v75 = v73 + v72;
    let v76 = v20 + v65;
    let v77 = v20 - v65;
    let v78 = v53 * k[0];
    let v79 = v55.mul_adde(k[1], v78);
    let v80 = v55 * k[0];
    let v81 = v53.mul_sube(k[1], v80);
    let v82 = v77 + v76;
    let v83 = v77 - v76;
    let v84 = v56 - v74;
    let v85 = v56 + v74;
    let v86 = v69 + v81;
    let v87 = v69 - v81;
    let v88 = v57 - v83;
    let v89 = v57 + v83;
    let v90 = v89 - v86;
    let v91 = v89 + v86;
    let v92 = -v90;
    let v93 = -v91;
    let v94 = v71 + v79;
    let v95 = v71 - v79;
    let v96 = v88 + v95;
    let v97 = -v96;
    let v98 = v88 - v95;
    let v99 = -v98;
    let v100 = v84 + v67;
    let v101 = -v100;
    let v102 = v84 - v67;
    let v103 = -v102;
    let v104 = v85 - v59;
    let v105 = v85 + v59;
    let v106 = -v105;
    let v107 = -v104;
    let v108 = v38 + v82;
    let v109 = v82 - v38;
    let v110 = v108 + v58;
    let v111 = v58 - v108;
    let v112 = -v111;
    let v113 = v39 - v75;
    let v114 = v39 + v75;
    let v115 = v109 - v66;
    let v116 = v109 + v66;
    let v117 = -v116;
    let v118 = -v115;
    let v119 = v113 - v94;
    let v120 = v113 + v94;
    let v121 = -v120;
    let v122 = -v119;
    let v123 = v114 - v87;
    let v124 = v114 + v87;
    let v125 = -v123;
    let v126 = -v124;
    [C::from_parts(v110, v103), C::from_parts(v125, v99), C::from_parts(v117, v107), C::from_parts(v121, v92), C::from_parts(v112, v101), C::from_parts(v126, v97), C::from_parts(v118, v106), C::from_parts(v122, v93)]
}

/// [`c2r16`] from `s` to `d`.
///
/// # Safety
///
/// `s` and `d` hold the spectrum and signal blocks of N = 16, and `k` the table.
#[inline(always)]
unsafe fn run_c2r16<C: ComplexVector>(s: *const C, d: *mut C, k: &[RealElement<C>], scale: Option<C::Real>) {
    let k: [C::Real; 6] = [C::Real::splat(k[0]), C::Real::splat(k[1]), C::Real::splat(k[2]), C::Real::splat(k[3]), C::Real::splat(k[4]), C::Real::splat(k[5])];
    unsafe {
        let y = c2r16::<C>([C::from_parts((*s).re(), (*s.add(8)).re()), *s.add(1), *s.add(2), *s.add(3), *s.add(4), *s.add(5), *s.add(6), *s.add(7)], &k);
        if let Some(sc) = scale {
            *d = y[0] * sc;
            *d.add(1) = y[1] * sc;
            *d.add(2) = y[2] * sc;
            *d.add(3) = y[3] * sc;
            *d.add(4) = y[4] * sc;
            *d.add(5) = y[5] * sc;
            *d.add(6) = y[6] * sc;
            *d.add(7) = y[7] * sc;
        } else {
            *d = y[0];
            *d.add(1) = y[1];
            *d.add(2) = y[2];
            *d.add(3) = y[3];
            *d.add(4) = y[4];
            *d.add(5) = y[5];
            *d.add(6) = y[6];
            *d.add(7) = y[7];
        }
    }
}

/// Packed pc2r16 (h = 8 values each way, inverse table): 82 ops, 8 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_real_packed_table`]).
#[inline(always)]
pub unsafe fn pc2r16<V: Packed, const HALF: bool>(a: [V; 8], k: *const V::Element) -> [V; 8] {
    unsafe {
        let [v0, v1, v2, v3, v4, v5, v6, v7] = a;
        let v8 = v4 ^ kc::<V, HALF>(k, 0);
        let v9 = v8 + v8;
        let v10 = v6 ^ kc::<V, HALF>(k, 0);
        let v11 = v7 ^ kc::<V, HALF>(k, 0);
        let v12 = v5 ^ kc::<V, HALF>(k, 0);
        let v13 = v3 - v12;
        let v14 = v3 + v12;
        let v15 = swap_re_im(v14);
        let v16 = v15 * kc::<V, HALF>(k, 5);
        let v17 = v14.mul_adde(kc::<V, HALF>(k, 6), v16);
        let v18 = swap_re_im(v17);
        let v19 = v18 ^ kc::<V, HALF>(k, 0);
        let v20 = v13 - v19;
        let v21 = v13 + v19;
        let v22 = v20 ^ kc::<V, HALF>(k, 0);
        let v23 = v1 - v11;
        let v24 = v1 + v11;
        let v25 = swap_re_im(v24);
        let v26 = v25 * kc::<V, HALF>(k, 3);
        let v27 = v24.mul_adde(kc::<V, HALF>(k, 4), v26);
        let v28 = swap_re_im(v27);
        let v29 = v28 ^ kc::<V, HALF>(k, 0);
        let v30 = v23 + v29;
        let v31 = v23 - v29;
        let v32 = v31 ^ kc::<V, HALF>(k, 0);
        let v33 = v32 - v21;
        let v34 = v32 + v21;
        let v35 = swap_re_im(v34);
        let v36 = v35 * kc::<V, HALF>(k, 1);
        let v37 = v34.mul_sube(kc::<V, HALF>(k, 2), v36);
        let v38 = v30 - v22;
        let v39 = v30 + v22;
        let v40 = swap_re_im(v39);
        let v41 = v40 * kc::<V, HALF>(k, 1);
        let v42 = v39.mul_adde(kc::<V, HALF>(k, 2), v41);
        let v43 = v42 - v37;
        let v44 = v42 + v37;
        let v45 = swap_re_im(v44);
        let v46 = v45 ^ kc::<V, HALF>(k, 0);
        let v47 = v38 - v33;
        let v48 = v38 + v33;
        let v49 = swap_re_im(v48);
        let v50 = v49 ^ kc::<V, HALF>(k, 0);
        let v51 = v2 - v10;
        let v52 = v2 + v10;
        let v53 = swap_re_im(v52);
        let v54 = v53 * kc::<V, HALF>(k, 1);
        let v55 = v52.mul_adde(kc::<V, HALF>(k, 2), v54);
        let v56 = swap_re_im(v55);
        let v57 = v56 ^ kc::<V, HALF>(k, 0);
        let v58 = v51 + v57;
        let v59 = v51 - v57;
        let v60 = v59 ^ kc::<V, HALF>(k, 0);
        let v61 = v58 - v60;
        let v62 = v58 + v60;
        let v63 = swap_re_im(v62);
        let v64 = v63 ^ kc::<V, HALF>(k, 0);
        let v65 = v0 ^ kc::<V, HALF>(k, 0);
        let v66 = swap_re_im(v0);
        let v67 = v65 - v66;
        let v68 = v67 + v9;
        let v69 = v67 - v9;
        let v70 = v69 - v64;
        let v71 = v69 + v64;
        let v72 = v71 - v46;
        let v73 = v72 * kc::<V, HALF>(k, 7);
        let v74 = v71 + v46;
        let v75 = v74 * kc::<V, HALF>(k, 7);
        let v76 = v70 - v43;
        let v77 = v76 * kc::<V, HALF>(k, 7);
        let v78 = v70 + v43;
        let v79 = v78 * kc::<V, HALF>(k, 7);
        let v80 = v68 - v61;
        let v81 = v68 + v61;
        let v82 = v81 - v50;
        let v83 = v82 * kc::<V, HALF>(k, 7);
        let v84 = v81 + v50;
        let v85 = v84 * kc::<V, HALF>(k, 7);
        let v86 = v80 - v47;
        let v87 = v86 * kc::<V, HALF>(k, 7);
        let v88 = v80 + v47;
        let v89 = v88 * kc::<V, HALF>(k, 7);
        [v87, v77, v83, v73, v89, v79, v85, v75]
    }
}

/// Planar r2c N = 18: 158 real-vector ops, 9 constants (`RTABLE_R2C18`, forward table).
#[inline(always)]
pub fn r2c18<C: ComplexVector>(a: [C; 9], k: &[C::Real; 9]) -> [C; 9] {
    let [a0, a1, a2, a3, a4, a5, a6, a7, a8] = a;
    let v0 = a0.re();
    let v1 = a0.im();
    let v2 = a1.re();
    let v3 = a1.im();
    let v4 = a2.re();
    let v5 = a2.im();
    let v6 = a3.re();
    let v7 = a3.im();
    let v8 = a4.re();
    let v9 = a4.im();
    let v10 = a5.re();
    let v11 = a5.im();
    let v12 = a6.re();
    let v13 = a6.im();
    let v14 = a7.re();
    let v15 = a7.im();
    let v16 = a8.re();
    let v17 = a8.im();
    let v18 = v8 - v14;
    let v19 = v8 + v14;
    let v20 = v2 + v19;
    let v21 = v19.nmul_adde(k[0], v2);
    let v22 = v9 + v15;
    let v23 = v9 - v15;
    let v24 = v23.nmul_adde(k[1], v21);
    let v25 = v23.mul_adde(k[1], v21);
    let v26 = v24 * k[4];
    let v27 = v25 * k[2];
    let v28 = v22.nmul_adde(k[0], v3);
    let v29 = v3 + v22;
    let v30 = v18.mul_adde(k[1], v28);
    let v31 = v18.nmul_adde(k[1], v28);
    let v32 = v30.mul_sube(k[5], v26);
    let v33 = v30 * k[4];
    let v34 = v24.mul_adde(k[5], v33);
    let v35 = v31.mul_sube(k[3], v27);
    let v36 = v31 * k[2];
    let v37 = v25.mul_adde(k[3], v36);
    let v38 = v10 - v16;
    let v39 = v10 + v16;
    let v40 = v39.nmul_adde(k[0], v4);
    let v41 = v4 + v39;
    let v42 = v20 - v41;
    let v43 = v20 + v41;
    let v44 = v7 + v13;
    let v45 = v7 - v13;
    let v46 = v44.nmul_adde(k[0], v1);
    let v47 = v1 + v44;
    let v48 = v6 - v12;
    let v49 = v6 + v12;
    let v50 = v48.nmul_adde(k[1], v46);
    let v51 = v48.mul_adde(k[1], v46);
    let v52 = v49.nmul_adde(k[0], v0);
    let v53 = v0 + v49;
    let v54 = v53 + v43;
    let v55 = v43.nmul_adde(k[0], v53);
    let v56 = v45.mul_adde(k[1], v52);
    let v57 = v45.nmul_adde(k[1], v52);
    let v58 = v11 + v17;
    let v59 = v11 - v17;
    let v60 = v59.mul_adde(k[1], v40);
    let v61 = v59.nmul_adde(k[1], v40);
    let v62 = v58.nmul_adde(k[0], v5);
    let v63 = v5 + v58;
    let v64 = v29 - v63;
    let v65 = v29 + v63;
    let v66 = v38.nmul_adde(k[1], v62);
    let v67 = v38.mul_adde(k[1], v62);
    let v68 = v47 + v65;
    let v69 = v65.nmul_adde(k[0], v47);
    let v70 = v54 - v68;
    let v71 = v54 + v68;
    let v72 = v64.nmul_adde(k[1], v55);
    let v73 = v64.mul_adde(k[1], v55);
    let v74 = v42.nmul_adde(k[1], v69);
    let v75 = v42.mul_adde(k[1], v69);
    let v76 = v60 * k[4];
    let v77 = v66.mul_sube(k[5], v76);
    let v78 = v66 * k[4];
    let v79 = v60.mul_adde(k[5], v78);
    let v80 = v73 + v72;
    let v81 = v73 - v72;
    let v82 = v35 - v77;
    let v83 = v35 + v77;
    let v84 = v74 + v75;
    let v85 = v74 - v75;
    let v86 = v84 * k[8];
    let v87 = v84 * k[8];
    let v88 = v87 * k[1];
    let v89 = v81 * k[8];
    let v90 = v89.nmul_sube(k[0], v88);
    let v91 = v85.mul_adde(k[0], v90);
    let v92 = v85.mul_sube(k[0], v90);
    let v93 = -v92;
    let v94 = v81 * k[8];
    let v95 = v94 * k[1];
    let v96 = v86.mul_sube(k[0], v95);
    let v97 = v80.mul_adde(k[0], v96);
    let v98 = v80.mul_sube(k[0], v96);
    let v99 = v37 - v79;
    let v100 = v37 + v79;
    let v101 = v61 * k[6];
    let v102 = v67.mul_adde(k[7], v101);
    let v103 = v67 * k[6];
    let v104 = v61.mul_sube(k[7], v103);
    let v105 = v100.nmul_adde(k[0], v56);
    let v106 = v56 + v100;
    let v107 = v34 + v104;
    let v108 = v34 - v104;
    let v109 = v57 + v108;
    let v110 = v108.nmul_adde(k[0], v57);
    let v111 = v32 + v102;
    let v112 = v32 - v102;
    let v113 = v50 + v83;
    let v114 = v83.nmul_adde(k[0], v50);
    let v115 = v82.nmul_adde(k[1], v105);
    let v116 = v82.mul_adde(k[1], v105);
    let v117 = v109 - v115;
    let v118 = v109 + v115;
    let v119 = v111.nmul_adde(k[1], v110);
    let v120 = v111.mul_adde(k[1], v110);
    let v121 = v116 + v120;
    let v122 = v116 - v120;
    let v123 = v117 * k[8];
    let v124 = v117 * k[8];
    let v125 = v124 * k[2];
    let v126 = v99.nmul_adde(k[1], v114);
    let v127 = v99.mul_adde(k[1], v114);
    let v128 = v122 * k[8];
    let v129 = v122 * k[8];
    let v130 = v128 * k[4];
    let v131 = v106 - v119;
    let v132 = v106 + v119;
    let v133 = v131 * k[8];
    let v134 = v131 * k[8];
    let v135 = v134 * k[6];
    let v136 = v112.nmul_adde(k[0], v51);
    let v137 = v51 + v112;
    let v138 = v107.mul_adde(k[1], v136);
    let v139 = v107.nmul_adde(k[1], v136);
    let v140 = v113 + v138;
    let v141 = v113 - v138;
    let v142 = v126 - v139;
    let v143 = v126 + v139;
    let v144 = v140 * k[8];
    let v145 = v144 * k[6];
    let v146 = v133.nmul_sube(k[7], v145);
    let v147 = v141.mul_adde(k[0], v146);
    let v148 = v141.mul_sube(k[0], v146);
    let v149 = -v148;
    let v150 = v140 * k[8];
    let v151 = v150.mul_sube(k[7], v135);
    let v152 = v132.mul_sube(k[0], v151);
    let v153 = v132.mul_adde(k[0], v151);
    let v154 = v143 * k[8];
    let v155 = v154.mul_sube(k[5], v130);
    let v156 = v121.mul_adde(k[0], v155);
    let v157 = v121.mul_sube(k[0], v155);
    let v158 = v143 * k[8];
    let v159 = v158 * k[4];
    let v160 = v129.nmul_sube(k[5], v159);
    let v161 = v142.mul_adde(k[0], v160);
    let v162 = v142.mul_sube(k[0], v160);
    let v163 = -v162;
    let v164 = v137 - v127;
    let v165 = v137 + v127;
    let v166 = v165 * k[8];
    let v167 = v165 * k[8];
    let v168 = v167.mul_sube(k[3], v125);
    let v169 = v118.mul_sube(k[0], v168);
    let v170 = v118.mul_adde(k[0], v168);
    let v171 = v166 * k[2];
    let v172 = v123.nmul_sube(k[3], v171);
    let v173 = v164.mul_adde(k[0], v172);
    let v174 = v164.mul_sube(k[0], v172);
    let v175 = -v174;
    [C::from_parts(v71, v70), C::from_parts(v153, v147), C::from_parts(v170, v173), C::from_parts(v97, v91), C::from_parts(v156, v161), C::from_parts(v157, v163), C::from_parts(v98, v93), C::from_parts(v169, v175), C::from_parts(v152, v149)]
}

/// [`r2c18`] from `s` to `d`.
///
/// # Safety
///
/// `s` and `d` hold the signal and spectrum blocks of N = 18, and `k` the table.
#[inline(always)]
unsafe fn run_r2c18<C: ComplexVector>(s: *const C, d: *mut C, k: &[RealElement<C>], scale: Option<C::Real>) {
    let k: [C::Real; 9] = [C::Real::splat(k[0]), C::Real::splat(k[1]), C::Real::splat(k[2]), C::Real::splat(k[3]), C::Real::splat(k[4]), C::Real::splat(k[5]), C::Real::splat(k[6]), C::Real::splat(k[7]), C::Real::splat(k[8])];
    unsafe {
        let y = r2c18::<C>([*s, *s.add(1), *s.add(2), *s.add(3), *s.add(4), *s.add(5), *s.add(6), *s.add(7), *s.add(8)], &k);
        let z = <C::Real as NumericVector>::ZERO;
        if let Some(sc) = scale {
            *d = C::from_parts(y[0].re() * sc, z);
            *d.add(1) = y[1] * sc;
            *d.add(2) = y[2] * sc;
            *d.add(3) = y[3] * sc;
            *d.add(4) = y[4] * sc;
            *d.add(5) = y[5] * sc;
            *d.add(6) = y[6] * sc;
            *d.add(7) = y[7] * sc;
            *d.add(8) = y[8] * sc;
            *d.add(9) = C::from_parts(y[0].im() * sc, z);
        } else {
            *d = C::from_parts(y[0].re(), z);
            *d.add(1) = y[1];
            *d.add(2) = y[2];
            *d.add(3) = y[3];
            *d.add(4) = y[4];
            *d.add(5) = y[5];
            *d.add(6) = y[6];
            *d.add(7) = y[7];
            *d.add(8) = y[8];
            *d.add(9) = C::from_parts(y[0].im(), z);
        }
    }
}

/// Packed pr2c18 (h = 9 values each way, forward table): 101 ops, 10 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_real_packed_table`]).
#[inline(always)]
pub unsafe fn pr2c18<V: Packed, const HALF: bool>(a: [V; 9], k: *const V::Element) -> [V; 9] {
    unsafe {
        let [v0, v1, v2, v3, v4, v5, v6, v7, v8] = a;
        let v9 = v3 + v6;
        let v10 = v3 - v6;
        let v11 = swap_re_im(v10);
        let v12 = v0 + v9;
        let v13 = v9.nmul_adde(kc::<V, HALF>(k, 1), v0);
        let v14 = v11.mul_adde(kc::<V, HALF>(k, 2), v13);
        let v15 = v11.nmul_adde(kc::<V, HALF>(k, 2), v13);
        let v16 = v4 + v7;
        let v17 = v4 - v7;
        let v18 = swap_re_im(v17);
        let v19 = v1 + v16;
        let v20 = v16.nmul_adde(kc::<V, HALF>(k, 1), v1);
        let v21 = v18.mul_adde(kc::<V, HALF>(k, 2), v20);
        let v22 = v18.nmul_adde(kc::<V, HALF>(k, 2), v20);
        let v23 = swap_re_im(v22);
        let v24 = v23 * kc::<V, HALF>(k, 5);
        let v25 = v22.mul_adde(kc::<V, HALF>(k, 6), v24);
        let v26 = swap_re_im(v21);
        let v27 = v26 * kc::<V, HALF>(k, 3);
        let v28 = v21.mul_adde(kc::<V, HALF>(k, 4), v27);
        let v29 = v5 + v8;
        let v30 = v5 - v8;
        let v31 = swap_re_im(v30);
        let v32 = v2 + v29;
        let v33 = v29.nmul_adde(kc::<V, HALF>(k, 1), v2);
        let v34 = v31.mul_adde(kc::<V, HALF>(k, 2), v33);
        let v35 = v31.nmul_adde(kc::<V, HALF>(k, 2), v33);
        let v36 = swap_re_im(v35);
        let v37 = v36 * kc::<V, HALF>(k, 7);
        let v38 = v35.mul_sube(kc::<V, HALF>(k, 8), v37);
        let v39 = v25 - v38;
        let v40 = v25 + v38;
        let v41 = swap_re_im(v40);
        let v42 = v39.nmul_adde(kc::<V, HALF>(k, 1), v15);
        let v43 = v15 + v39;
        let v44 = v41.nmul_adde(kc::<V, HALF>(k, 2), v42);
        let v45 = v41.mul_adde(kc::<V, HALF>(k, 2), v42);
        let v46 = v45 ^ kc::<V, HALF>(k, 0);
        let v47 = v44 ^ kc::<V, HALF>(k, 0);
        let v48 = swap_re_im(v34);
        let v49 = v48 * kc::<V, HALF>(k, 5);
        let v50 = v34.mul_adde(kc::<V, HALF>(k, 6), v49);
        let v51 = v28 + v50;
        let v52 = v28 - v50;
        let v53 = swap_re_im(v52);
        let v54 = v14 + v51;
        let v55 = v51.nmul_adde(kc::<V, HALF>(k, 1), v14);
        let v56 = v53.nmul_adde(kc::<V, HALF>(k, 2), v55);
        let v57 = v53.mul_adde(kc::<V, HALF>(k, 2), v55);
        let v58 = v56 ^ kc::<V, HALF>(k, 0);
        let v59 = v43 - v58;
        let v60 = v43 + v58;
        let v61 = v59 * kc::<V, HALF>(k, 9);
        let v62 = v61 * kc::<V, HALF>(k, 3);
        let v63 = swap_re_im(v59);
        let v64 = v63 * kc::<V, HALF>(k, 9);
        let v65 = v64.mul_sube(kc::<V, HALF>(k, 4), v62);
        let v66 = v60.mul_adde(kc::<V, HALF>(k, 1), v65);
        let v67 = v60.mul_sube(kc::<V, HALF>(k, 1), v65);
        let v68 = v67 ^ kc::<V, HALF>(k, 0);
        let v69 = v57 - v46;
        let v70 = v57 + v46;
        let v71 = v69 * kc::<V, HALF>(k, 9);
        let v72 = v71 * kc::<V, HALF>(k, 5);
        let v73 = swap_re_im(v69);
        let v74 = v73 * kc::<V, HALF>(k, 9);
        let v75 = v74.mul_sube(kc::<V, HALF>(k, 6), v72);
        let v76 = v70.mul_adde(kc::<V, HALF>(k, 1), v75);
        let v77 = v70.mul_sube(kc::<V, HALF>(k, 1), v75);
        let v78 = v77 ^ kc::<V, HALF>(k, 0);
        let v79 = v54 - v47;
        let v80 = v54 + v47;
        let v81 = v79 * kc::<V, HALF>(k, 9);
        let v82 = v81 * kc::<V, HALF>(k, 7);
        let v83 = swap_re_im(v79);
        let v84 = v83 * kc::<V, HALF>(k, 9);
        let v85 = v84.mul_sube(kc::<V, HALF>(k, 8), v82);
        let v86 = v80.mul_adde(kc::<V, HALF>(k, 1), v85);
        let v87 = v80.mul_sube(kc::<V, HALF>(k, 1), v85);
        let v88 = v87 ^ kc::<V, HALF>(k, 0);
        let v89 = v19 + v32;
        let v90 = v19 - v32;
        let v91 = swap_re_im(v90);
        let v92 = v12 + v89;
        let v93 = v89.nmul_adde(kc::<V, HALF>(k, 1), v12);
        let v94 = v91.mul_adde(kc::<V, HALF>(k, 2), v93);
        let v95 = v91.nmul_adde(kc::<V, HALF>(k, 2), v93);
        let v96 = v95 ^ kc::<V, HALF>(k, 0);
        let v97 = v94 - v96;
        let v98 = v94 + v96;
        let v99 = v97 * kc::<V, HALF>(k, 9);
        let v100 = v99 * kc::<V, HALF>(k, 2);
        let v101 = swap_re_im(v97);
        let v102 = v101 * kc::<V, HALF>(k, 9);
        let v103 = v102.mul_sube(kc::<V, HALF>(k, 1), v100);
        let v104 = v98.mul_adde(kc::<V, HALF>(k, 1), v103);
        let v105 = v98.mul_sube(kc::<V, HALF>(k, 1), v103);
        let v106 = v105 ^ kc::<V, HALF>(k, 0);
        let v107 = v92 ^ kc::<V, HALF>(k, 0);
        let v108 = swap_re_im(v92);
        let v109 = v107 + v108;
        [v109, v86, v66, v104, v76, v78, v106, v68, v88]
    }
}

/// Packed pc2r18 (h = 9 values each way, inverse table): 110 ops, 10 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_real_packed_table`]).
#[inline(always)]
pub unsafe fn pc2r18<V: Packed, const HALF: bool>(a: [V; 9], k: *const V::Element) -> [V; 9] {
    unsafe {
        let [v0, v1, v2, v3, v4, v5, v6, v7, v8] = a;
        let v9 = v6 ^ kc::<V, HALF>(k, 0);
        let v10 = v8 ^ kc::<V, HALF>(k, 0);
        let v11 = v7 ^ kc::<V, HALF>(k, 0);
        let v12 = v5 ^ kc::<V, HALF>(k, 0);
        let v13 = v4 - v12;
        let v14 = v4 + v12;
        let v15 = swap_re_im(v14);
        let v16 = v15 * kc::<V, HALF>(k, 7);
        let v17 = v14.mul_adde(kc::<V, HALF>(k, 8), v16);
        let v18 = swap_re_im(v17);
        let v19 = v18 ^ kc::<V, HALF>(k, 0);
        let v20 = v13 + v19;
        let v21 = v13 - v19;
        let v22 = v21 ^ kc::<V, HALF>(k, 0);
        let v23 = v2 - v11;
        let v24 = v2 + v11;
        let v25 = swap_re_im(v24);
        let v26 = v25 * kc::<V, HALF>(k, 5);
        let v27 = v24.mul_adde(kc::<V, HALF>(k, 6), v26);
        let v28 = swap_re_im(v27);
        let v29 = v28 ^ kc::<V, HALF>(k, 0);
        let v30 = v23 - v29;
        let v31 = v23 + v29;
        let v32 = v30 ^ kc::<V, HALF>(k, 0);
        let v33 = v32 - v20;
        let v34 = v32 + v20;
        let v35 = swap_re_im(v34);
        let v36 = v1 - v10;
        let v37 = v1 + v10;
        let v38 = swap_re_im(v37);
        let v39 = v38 * kc::<V, HALF>(k, 3);
        let v40 = v37.mul_adde(kc::<V, HALF>(k, 4), v39);
        let v41 = swap_re_im(v40);
        let v42 = v41 ^ kc::<V, HALF>(k, 0);
        let v43 = v36 + v42;
        let v44 = v36 - v42;
        let v45 = v44 ^ kc::<V, HALF>(k, 0);
        let v46 = v45 + v22;
        let v47 = v45 - v22;
        let v48 = swap_re_im(v47);
        let v49 = v31 - v46;
        let v50 = v46.mul_adde(kc::<V, HALF>(k, 2), v31);
        let v51 = v48.mul_adde(kc::<V, HALF>(k, 1), v50);
        let v52 = v48.nmul_adde(kc::<V, HALF>(k, 1), v50);
        let v53 = swap_re_im(v52);
        let v54 = v53 * kc::<V, HALF>(k, 3);
        let v55 = v52.mul_sube(kc::<V, HALF>(k, 4), v54);
        let v56 = swap_re_im(v51);
        let v57 = v56 * kc::<V, HALF>(k, 7);
        let v58 = v51.mul_adde(kc::<V, HALF>(k, 8), v57);
        let v59 = v43 - v33;
        let v60 = v33.mul_adde(kc::<V, HALF>(k, 2), v43);
        let v61 = v35.mul_adde(kc::<V, HALF>(k, 1), v60);
        let v62 = v35.nmul_adde(kc::<V, HALF>(k, 1), v60);
        let v63 = swap_re_im(v62);
        let v64 = v63 * kc::<V, HALF>(k, 7);
        let v65 = v62.mul_adde(kc::<V, HALF>(k, 8), v64);
        let v66 = v65 - v55;
        let v67 = v65 + v55;
        let v68 = swap_re_im(v67);
        let v69 = swap_re_im(v61);
        let v70 = v69 * kc::<V, HALF>(k, 5);
        let v71 = v61.mul_adde(kc::<V, HALF>(k, 6), v70);
        let v72 = v71 + v58;
        let v73 = v71 - v58;
        let v74 = swap_re_im(v73);
        let v75 = v59 + v49;
        let v76 = v59 - v49;
        let v77 = swap_re_im(v76);
        let v78 = v3 - v9;
        let v79 = v3 + v9;
        let v80 = swap_re_im(v79);
        let v81 = v80 * kc::<V, HALF>(k, 1);
        let v82 = v79.mul_adde(kc::<V, HALF>(k, 2), v81);
        let v83 = swap_re_im(v82);
        let v84 = v83 ^ kc::<V, HALF>(k, 0);
        let v85 = v78 + v84;
        let v86 = v78 - v84;
        let v87 = v86 ^ kc::<V, HALF>(k, 0);
        let v88 = v85 - v87;
        let v89 = v85 + v87;
        let v90 = swap_re_im(v89);
        let v91 = v0 ^ kc::<V, HALF>(k, 0);
        let v92 = swap_re_im(v0);
        let v93 = v91 - v92;
        let v94 = v93 - v88;
        let v95 = v88.mul_adde(kc::<V, HALF>(k, 2), v93);
        let v96 = v90.nmul_adde(kc::<V, HALF>(k, 1), v95);
        let v97 = v90.mul_adde(kc::<V, HALF>(k, 1), v95);
        let v98 = v97 - v66;
        let v99 = v98 * kc::<V, HALF>(k, 9);
        let v100 = v66.mul_adde(kc::<V, HALF>(k, 2), v97);
        let v101 = v68.nmul_adde(kc::<V, HALF>(k, 1), v100);
        let v102 = v101 * kc::<V, HALF>(k, 9);
        let v103 = v68.mul_adde(kc::<V, HALF>(k, 1), v100);
        let v104 = v103 * kc::<V, HALF>(k, 9);
        let v105 = v96 - v72;
        let v106 = v105 * kc::<V, HALF>(k, 9);
        let v107 = v72.mul_adde(kc::<V, HALF>(k, 2), v96);
        let v108 = v74.nmul_adde(kc::<V, HALF>(k, 1), v107);
        let v109 = v108 * kc::<V, HALF>(k, 9);
        let v110 = v74.mul_adde(kc::<V, HALF>(k, 1), v107);
        let v111 = v110 * kc::<V, HALF>(k, 9);
        let v112 = v94 - v75;
        let v113 = v112 * kc::<V, HALF>(k, 9);
        let v114 = v75.mul_adde(kc::<V, HALF>(k, 2), v94);
        let v115 = v77.nmul_adde(kc::<V, HALF>(k, 1), v114);
        let v116 = v115 * kc::<V, HALF>(k, 9);
        let v117 = v77.mul_adde(kc::<V, HALF>(k, 1), v114);
        let v118 = v117 * kc::<V, HALF>(k, 9);
        [v113, v106, v99, v116, v109, v102, v118, v111, v104]
    }
}

/// Planar r2c N = 20: 163 real-vector ops, 10 constants (`RTABLE_R2C20`, forward table).
#[inline(always)]
pub fn r2c20<C: ComplexVector>(a: [C; 10], k: &[C::Real; 10]) -> [C; 10] {
    let [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9] = a;
    let v0 = a0.re();
    let v1 = a0.im();
    let v2 = a1.re();
    let v3 = a1.im();
    let v4 = a2.re();
    let v5 = a2.im();
    let v6 = a3.re();
    let v7 = a3.im();
    let v8 = a4.re();
    let v9 = a4.im();
    let v10 = a5.re();
    let v11 = a5.im();
    let v12 = a6.re();
    let v13 = a6.im();
    let v14 = a7.re();
    let v15 = a7.im();
    let v16 = a8.re();
    let v17 = a8.im();
    let v18 = a9.re();
    let v19 = a9.im();
    let v20 = v6 + v14;
    let v21 = v6 - v14;
    let v22 = v9 - v13;
    let v23 = v9 + v13;
    let v24 = v20.nmul_adde(k[1], v10);
    let v25 = v10 + v20;
    let v26 = v20.mul_adde(k[0], v10);
    let v27 = v3 + v19;
    let v28 = v3 - v19;
    let v29 = v7 - v15;
    let v30 = v7 + v15;
    let v31 = v28 * k[3];
    let v32 = v29.mul_sube(k[2], v31);
    let v33 = v28 * k[2];
    let v34 = v29.mul_adde(k[3], v33);
    let v35 = v30.mul_adde(k[0], v11);
    let v36 = v27.nmul_adde(k[1], v35);
    let v37 = v2 + v18;
    let v38 = v2 - v18;
    let v39 = v37 + v25;
    let v40 = v37.nmul_adde(k[1], v26);
    let v41 = v37.mul_adde(k[0], v24);
    let v42 = v5 + v17;
    let v43 = v5 - v17;
    let v44 = v11 + v30;
    let v45 = v30.nmul_adde(k[1], v11);
    let v46 = v27.mul_adde(k[0], v45);
    let v47 = v27 + v44;
    let v48 = v8 - v12;
    let v49 = v8 + v12;
    let v50 = v41 - v32;
    let v51 = v41 + v32;
    let v52 = v48 * k[2];
    let v53 = v48 * k[3];
    let v54 = v42.mul_adde(k[0], v1);
    let v55 = v23.nmul_adde(k[1], v54);
    let v56 = v22 * k[3];
    let v57 = v43.mul_sube(k[2], v56);
    let v58 = v22 * k[2];
    let v59 = v43.mul_adde(k[3], v58);
    let v60 = v42.nmul_adde(k[1], v1);
    let v61 = v1 + v42;
    let v62 = v23 + v61;
    let v63 = v23.mul_adde(k[0], v60);
    let v64 = v40 - v34;
    let v65 = v40 + v34;
    let v66 = v62 - v47;
    let v67 = v62 + v47;
    let v68 = -v66;
    let v69 = v38 * k[3];
    let v70 = v21.nmul_adde(k[2], v69);
    let v71 = v38 * k[2];
    let v72 = v21.nmul_sube(k[3], v71);
    let v73 = v4 - v16;
    let v74 = v4 + v16;
    let v75 = v73.nmul_sube(k[3], v52);
    let v76 = v73.nmul_adde(k[2], v53);
    let v77 = v55 - v75;
    let v78 = v55 + v75;
    let v79 = v46 + v70;
    let v80 = v46 - v70;
    let v81 = v63 + v76;
    let v82 = v63 - v76;
    let v83 = v82 - v79;
    let v84 = v82 + v79;
    let v85 = v0 + v74;
    let v86 = v49 + v85;
    let v87 = v86 - v39;
    let v88 = v86 + v39;
    let v89 = v88 + v67;
    let v90 = v88 - v67;
    let v91 = v81 - v80;
    let v92 = v81 + v80;
    let v93 = v74.nmul_adde(k[1], v0);
    let v94 = v74.mul_adde(k[0], v0);
    let v95 = v49.nmul_adde(k[1], v94);
    let v96 = v49.mul_adde(k[0], v93);
    let v97 = v96 - v57;
    let v98 = v96 + v57;
    let v99 = v97 - v51;
    let v100 = v97 + v51;
    let v101 = v36 + v72;
    let v102 = v36 - v72;
    let v103 = v98 + v50;
    let v104 = v98 - v50;
    let v105 = v92 + v84;
    let v106 = v92 - v84;
    let v107 = v78 + v102;
    let v108 = v78 - v102;
    let v109 = v99 - v104;
    let v110 = v99 + v104;
    let v111 = v83 + v91;
    let v112 = v83 - v91;
    let v113 = v95 + v59;
    let v114 = v95 - v59;
    let v115 = v103 - v100;
    let v116 = v103 + v100;
    let v117 = v105 * k[4];
    let v118 = v105 * k[4];
    let v119 = v118 * k[2];
    let v120 = v114 - v65;
    let v121 = v114 + v65;
    let v122 = v111 * k[4];
    let v123 = v122 * k[8];
    let v124 = v111 * k[4];
    let v125 = v109 * k[4];
    let v126 = v125.nmul_sube(k[9], v123);
    let v127 = v109 * k[4];
    let v128 = v127 * k[8];
    let v129 = v124.mul_sube(k[9], v128);
    let v130 = v112.mul_adde(k[7], v126);
    let v131 = v112.mul_sube(k[7], v126);
    let v132 = -v131;
    let v133 = v110.mul_sube(k[7], v129);
    let v134 = v110.mul_adde(k[7], v129);
    let v135 = v115 * k[4];
    let v136 = v135.nmul_sube(k[1], v119);
    let v137 = v106.mul_adde(k[7], v136);
    let v138 = v106.mul_sube(k[7], v136);
    let v139 = -v138;
    let v140 = v115 * k[4];
    let v141 = v140 * k[2];
    let v142 = v117.mul_sube(k[1], v141);
    let v143 = v116.mul_sube(k[7], v142);
    let v144 = v116.mul_adde(k[7], v142);
    let v145 = v77 - v101;
    let v146 = v77 + v101;
    let v147 = v113 - v64;
    let v148 = v113 + v64;
    let v149 = v147 - v120;
    let v150 = v147 + v120;
    let v151 = v108 + v145;
    let v152 = v108 - v145;
    let v153 = v149 * k[4];
    let v154 = v149 * k[4];
    let v155 = v154 * k[5];
    let v156 = v151 * k[4];
    let v157 = v151 * k[4];
    let v158 = v157.mul_sube(k[6], v155);
    let v159 = v150.mul_adde(k[7], v158);
    let v160 = v150.mul_sube(k[7], v158);
    let v161 = v156 * k[5];
    let v162 = v153.nmul_sube(k[6], v161);
    let v163 = v152.mul_adde(k[7], v162);
    let v164 = v152.mul_sube(k[7], v162);
    let v165 = -v164;
    let v166 = v146 - v107;
    let v167 = v146 + v107;
    let v168 = v167 * k[4];
    let v169 = v168 * k[3];
    let v170 = v167 * k[4];
    let v171 = v121 - v148;
    let v172 = v121 + v148;
    let v173 = v171 * k[4];
    let v174 = v173.nmul_sube(k[0], v169);
    let v175 = v171 * k[4];
    let v176 = v166.mul_adde(k[7], v174);
    let v177 = v166.mul_sube(k[7], v174);
    let v178 = -v177;
    let v179 = v175 * k[3];
    let v180 = v170.mul_sube(k[0], v179);
    let v181 = v172.mul_adde(k[7], v180);
    let v182 = v172.mul_sube(k[7], v180);
    [C::from_parts(v89, v90), C::from_parts(v159, v163), C::from_parts(v144, v137), C::from_parts(v134, v130), C::from_parts(v181, v176), C::from_parts(v87, v68), C::from_parts(v182, v178), C::from_parts(v133, v132), C::from_parts(v143, v139), C::from_parts(v160, v165)]
}

/// [`r2c20`] from `s` to `d`.
///
/// # Safety
///
/// `s` and `d` hold the signal and spectrum blocks of N = 20, and `k` the table.
#[inline(always)]
unsafe fn run_r2c20<C: ComplexVector>(s: *const C, d: *mut C, k: &[RealElement<C>], scale: Option<C::Real>) {
    let k: [C::Real; 10] = [C::Real::splat(k[0]), C::Real::splat(k[1]), C::Real::splat(k[2]), C::Real::splat(k[3]), C::Real::splat(k[4]), C::Real::splat(k[5]), C::Real::splat(k[6]), C::Real::splat(k[7]), C::Real::splat(k[8]), C::Real::splat(k[9])];
    unsafe {
        let y = r2c20::<C>([*s, *s.add(1), *s.add(2), *s.add(3), *s.add(4), *s.add(5), *s.add(6), *s.add(7), *s.add(8), *s.add(9)], &k);
        let z = <C::Real as NumericVector>::ZERO;
        if let Some(sc) = scale {
            *d = C::from_parts(y[0].re() * sc, z);
            *d.add(1) = y[1] * sc;
            *d.add(2) = y[2] * sc;
            *d.add(3) = y[3] * sc;
            *d.add(4) = y[4] * sc;
            *d.add(5) = y[5] * sc;
            *d.add(6) = y[6] * sc;
            *d.add(7) = y[7] * sc;
            *d.add(8) = y[8] * sc;
            *d.add(9) = y[9] * sc;
            *d.add(10) = C::from_parts(y[0].im() * sc, z);
        } else {
            *d = C::from_parts(y[0].re(), z);
            *d.add(1) = y[1];
            *d.add(2) = y[2];
            *d.add(3) = y[3];
            *d.add(4) = y[4];
            *d.add(5) = y[5];
            *d.add(6) = y[6];
            *d.add(7) = y[7];
            *d.add(8) = y[8];
            *d.add(9) = y[9];
            *d.add(10) = C::from_parts(y[0].im(), z);
        }
    }
}

/// Packed pr2c20 (h = 10 values each way, forward table): 98 ops, 11 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_real_packed_table`]).
#[inline(always)]
pub unsafe fn pr2c20<V: Packed, const HALF: bool>(a: [V; 10], k: *const V::Element) -> [V; 10] {
    unsafe {
        let [v0, v1, v2, v3, v4, v5, v6, v7, v8, v9] = a;
        let v10 = v4 + v6;
        let v11 = v4 - v6;
        let v12 = swap_re_im(v11);
        let v13 = v12 * kc::<V, HALF>(k, 3);
        let v14 = v12 * kc::<V, HALF>(k, 4);
        let v15 = v2 + v8;
        let v16 = v2 - v8;
        let v17 = swap_re_im(v16);
        let v18 = v17.mul_adde(kc::<V, HALF>(k, 4), v13);
        let v19 = v17.mul_sube(kc::<V, HALF>(k, 3), v14);
        let v20 = v0 + v15;
        let v21 = v10 + v20;
        let v22 = v15.mul_adde(kc::<V, HALF>(k, 1), v0);
        let v23 = v15.nmul_adde(kc::<V, HALF>(k, 2), v0);
        let v24 = v10.mul_adde(kc::<V, HALF>(k, 1), v23);
        let v25 = v10.nmul_adde(kc::<V, HALF>(k, 2), v22);
        let v26 = v25 + v18;
        let v27 = v25 - v18;
        let v28 = v24 + v19;
        let v29 = v24 - v19;
        let v30 = v1 + v9;
        let v31 = v1 - v9;
        let v32 = swap_re_im(v31);
        let v33 = v32 * kc::<V, HALF>(k, 3);
        let v34 = v32 * kc::<V, HALF>(k, 4);
        let v35 = v3 + v7;
        let v36 = v3 - v7;
        let v37 = swap_re_im(v36);
        let v38 = v37.mul_adde(kc::<V, HALF>(k, 4), v33);
        let v39 = v37.mul_sube(kc::<V, HALF>(k, 3), v34);
        let v40 = v5 + v35;
        let v41 = v30 + v40;
        let v42 = v21 + v41;
        let v43 = v21 - v41;
        let v44 = v43 ^ kc::<V, HALF>(k, 0);
        let v45 = v42 ^ kc::<V, HALF>(k, 0);
        let v46 = swap_re_im(v42);
        let v47 = v45 + v46;
        let v48 = v35.mul_adde(kc::<V, HALF>(k, 1), v5);
        let v49 = v35.nmul_adde(kc::<V, HALF>(k, 2), v5);
        let v50 = v30.mul_adde(kc::<V, HALF>(k, 1), v49);
        let v51 = v30.nmul_adde(kc::<V, HALF>(k, 2), v48);
        let v52 = v51 - v38;
        let v53 = v51 + v38;
        let v54 = v27 - v53;
        let v55 = v27 + v53;
        let v56 = v54 ^ kc::<V, HALF>(k, 0);
        let v57 = v26 - v52;
        let v58 = v26 + v52;
        let v59 = v58 ^ kc::<V, HALF>(k, 0);
        let v60 = v55 - v59;
        let v61 = v55 + v59;
        let v62 = v60 * kc::<V, HALF>(k, 5);
        let v63 = v62 * kc::<V, HALF>(k, 4);
        let v64 = swap_re_im(v60);
        let v65 = v64 * kc::<V, HALF>(k, 5);
        let v66 = v65.mul_sube(kc::<V, HALF>(k, 1), v63);
        let v67 = v61.mul_adde(kc::<V, HALF>(k, 8), v66);
        let v68 = v61.mul_sube(kc::<V, HALF>(k, 8), v66);
        let v69 = v68 ^ kc::<V, HALF>(k, 0);
        let v70 = v57 - v56;
        let v71 = v57 + v56;
        let v72 = v70 * kc::<V, HALF>(k, 5);
        let v73 = v72 * kc::<V, HALF>(k, 6);
        let v74 = swap_re_im(v70);
        let v75 = v74 * kc::<V, HALF>(k, 5);
        let v76 = v75.mul_sube(kc::<V, HALF>(k, 7), v73);
        let v77 = v71.mul_adde(kc::<V, HALF>(k, 8), v76);
        let v78 = v71.mul_sube(kc::<V, HALF>(k, 8), v76);
        let v79 = v78 ^ kc::<V, HALF>(k, 0);
        let v80 = v50 - v39;
        let v81 = v50 + v39;
        let v82 = v29 + v81;
        let v83 = v29 - v81;
        let v84 = v82 ^ kc::<V, HALF>(k, 0);
        let v85 = v28 + v80;
        let v86 = v28 - v80;
        let v87 = v86 ^ kc::<V, HALF>(k, 0);
        let v88 = v83 - v87;
        let v89 = v83 + v87;
        let v90 = v88 * kc::<V, HALF>(k, 5);
        let v91 = v90 * kc::<V, HALF>(k, 9);
        let v92 = swap_re_im(v88);
        let v93 = v92 * kc::<V, HALF>(k, 5);
        let v94 = v93.mul_sube(kc::<V, HALF>(k, 10), v91);
        let v95 = v89.mul_adde(kc::<V, HALF>(k, 8), v94);
        let v96 = v89.mul_sube(kc::<V, HALF>(k, 8), v94);
        let v97 = v96 ^ kc::<V, HALF>(k, 0);
        let v98 = v85 - v84;
        let v99 = v85 + v84;
        let v100 = v98 * kc::<V, HALF>(k, 5);
        let v101 = v100 * kc::<V, HALF>(k, 3);
        let v102 = swap_re_im(v98);
        let v103 = v102 * kc::<V, HALF>(k, 5);
        let v104 = v103.mul_sube(kc::<V, HALF>(k, 2), v101);
        let v105 = v99.mul_adde(kc::<V, HALF>(k, 8), v104);
        let v106 = v99.mul_sube(kc::<V, HALF>(k, 8), v104);
        let v107 = v106 ^ kc::<V, HALF>(k, 0);
        [v47, v77, v105, v95, v67, v44, v69, v97, v107, v79]
    }
}

/// Planar c2r N = 20: 160 real-vector ops, 8 constants (`RTABLE_C2R20`, inverse table).
#[inline(always)]
pub fn c2r20<C: ComplexVector>(a: [C; 10], k: &[C::Real; 8]) -> [C; 10] {
    let [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9] = a;
    let v0 = a0.re();
    let v1 = a0.im();
    let v2 = a1.re();
    let v3 = a1.im();
    let v4 = a2.re();
    let v5 = a2.im();
    let v6 = a3.re();
    let v7 = a3.im();
    let v8 = a4.re();
    let v9 = a4.im();
    let v10 = a5.re();
    let v11 = a5.im();
    let v12 = a6.re();
    let v13 = a6.im();
    let v14 = a7.re();
    let v15 = a7.im();
    let v16 = a8.re();
    let v17 = a8.im();
    let v18 = a9.re();
    let v19 = a9.im();
    let v20 = v10 + v10;
    let v21 = v11 + v11;
    let v22 = v3 + v19;
    let v23 = v3 - v19;
    let v24 = v22 * k[4];
    let v25 = v2 + v18;
    let v26 = v2 - v18;
    let v27 = v26.mul_adde(k[5], v24);
    let v28 = v26 * k[4];
    let v29 = v22.mul_sube(k[5], v28);
    let v30 = v25 + v29;
    let v31 = v25 - v29;
    let v32 = v31 + v30;
    let v33 = v31 - v30;
    let v34 = v33 * k[2];
    let v35 = v33 * k[0];
    let v36 = v23 + v27;
    let v37 = v23 - v27;
    let v38 = v36 - v37;
    let v39 = v36 + v37;
    let v40 = v39 * k[0];
    let v41 = v39 * k[2];
    let v42 = v8 + v12;
    let v43 = v8 - v12;
    let v44 = v6 - v14;
    let v45 = v6 + v14;
    let v46 = v4 - v16;
    let v47 = v4 + v16;
    let v48 = v7 + v15;
    let v49 = v7 - v15;
    let v50 = v44 * k[6];
    let v51 = v48.mul_sube(k[7], v50);
    let v52 = v48 * k[6];
    let v53 = v44.mul_adde(k[7], v52);
    let v54 = v49 - v53;
    let v55 = v49 + v53;
    let v56 = v45 + v51;
    let v57 = v45 - v51;
    let v58 = v57 - v56;
    let v59 = v57 + v56;
    let v60 = v58.nmul_sube(k[0], v34);
    let v61 = v58.nmul_adde(k[2], v35);
    let v62 = v55 - v54;
    let v63 = v55 + v54;
    let v64 = v63.mul_adde(k[0], v41);
    let v65 = v63.mul_sube(k[2], v40);
    let v66 = v20 + v59;
    let v67 = v32 + v66;
    let v68 = v21 - v62;
    let v69 = v38 - v68;
    let v70 = v62.mul_adde(k[3], v21);
    let v71 = v62.nmul_adde(k[1], v21);
    let v72 = v38.mul_adde(k[3], v71);
    let v73 = v38.nmul_adde(k[1], v70);
    let v74 = v73 - v61;
    let v75 = v73 + v61;
    let v76 = v72 - v60;
    let v77 = v72 + v60;
    let v78 = v59.mul_sube(k[3], v20);
    let v79 = v59.nmul_sube(k[1], v20);
    let v80 = v32.mul_adde(k[3], v79);
    let v81 = v32.nmul_adde(k[1], v78);
    let v82 = v81 - v65;
    let v83 = v81 + v65;
    let v84 = v80 + v64;
    let v85 = v80 - v64;
    let v86 = v9 - v13;
    let v87 = v9 + v13;
    let v88 = v43 * k[0];
    let v89 = v87.mul_sube(k[1], v88);
    let v90 = v87 * k[0];
    let v91 = v43.mul_adde(k[1], v90);
    let v92 = v86 - v91;
    let v93 = v86 + v91;
    let v94 = v42 - v89;
    let v95 = v42 + v89;
    let v96 = v94 - v95;
    let v97 = v94 + v95;
    let v98 = v96 * k[2];
    let v99 = v96 * k[0];
    let v100 = v93 - v92;
    let v101 = v93 + v92;
    let v102 = v101 * k[0];
    let v103 = v101 * k[2];
    let v104 = v5 - v17;
    let v105 = v5 + v17;
    let v106 = v46 * k[2];
    let v107 = v105.mul_sube(k[3], v106);
    let v108 = v105 * k[2];
    let v109 = v46.mul_adde(k[3], v108);
    let v110 = v104 - v109;
    let v111 = v104 + v109;
    let v112 = v47 + v107;
    let v113 = v47 - v107;
    let v114 = v113 - v112;
    let v115 = v113 + v112;
    let v116 = v114.nmul_sube(k[0], v98);
    let v117 = v114.nmul_adde(k[2], v99);
    let v118 = v111 + v110;
    let v119 = v111 - v110;
    let v120 = v118.mul_sube(k[2], v102);
    let v121 = v118.mul_adde(k[0], v103);
    let v122 = v0 + v1;
    let v123 = v1 - v0;
    let v124 = v122 + v115;
    let v125 = v97 + v124;
    let v126 = v125 - v67;
    let v127 = v125 + v67;
    let v128 = v115.mul_sube(k[3], v122);
    let v129 = v115.nmul_sube(k[1], v122);
    let v130 = v97.mul_adde(k[3], v129);
    let v131 = v97.nmul_adde(k[1], v128);
    let v132 = v119.nmul_adde(k[1], v123);
    let v133 = v100.mul_adde(k[3], v132);
    let v134 = v133 - v116;
    let v135 = v133 + v116;
    let v136 = v131 + v120;
    let v137 = v131 - v120;
    let v138 = v134 - v77;
    let v139 = v134 + v77;
    let v140 = -v139;
    let v141 = -v138;
    let v142 = v137 - v83;
    let v143 = v137 + v83;
    let v144 = -v143;
    let v145 = -v142;
    let v146 = v135 - v76;
    let v147 = -v146;
    let v148 = v135 + v76;
    let v149 = -v148;
    let v150 = v136 - v82;
    let v151 = -v150;
    let v152 = v136 + v82;
    let v153 = -v152;
    let v154 = v123 - v119;
    let v155 = v119.mul_adde(k[3], v123);
    let v156 = v100 - v154;
    let v157 = v100.nmul_adde(k[1], v155);
    let v158 = v156 - v69;
    let v159 = v156 + v69;
    let v160 = v157 + v117;
    let v161 = v157 - v117;
    let v162 = v160 - v74;
    let v163 = v160 + v74;
    let v164 = -v163;
    let v165 = -v162;
    let v166 = v130 - v121;
    let v167 = v130 + v121;
    let v168 = v166 - v84;
    let v169 = -v168;
    let v170 = v166 + v84;
    let v171 = -v170;
    let v172 = v167 + v85;
    let v173 = v167 - v85;
    let v174 = -v173;
    let v175 = -v172;
    let v176 = v161 - v75;
    let v177 = v161 + v75;
    let v178 = -v177;
    let v179 = -v176;
    [C::from_parts(v127, v159), C::from_parts(v169, v141), C::from_parts(v144, v178), C::from_parts(v151, v165), C::from_parts(v175, v149), C::from_parts(v126, v158), C::from_parts(v171, v140), C::from_parts(v145, v179), C::from_parts(v153, v164), C::from_parts(v174, v147)]
}

/// [`c2r20`] from `s` to `d`.
///
/// # Safety
///
/// `s` and `d` hold the spectrum and signal blocks of N = 20, and `k` the table.
#[inline(always)]
unsafe fn run_c2r20<C: ComplexVector>(s: *const C, d: *mut C, k: &[RealElement<C>], scale: Option<C::Real>) {
    let k: [C::Real; 8] = [C::Real::splat(k[0]), C::Real::splat(k[1]), C::Real::splat(k[2]), C::Real::splat(k[3]), C::Real::splat(k[4]), C::Real::splat(k[5]), C::Real::splat(k[6]), C::Real::splat(k[7])];
    unsafe {
        let y = c2r20::<C>([C::from_parts((*s).re(), (*s.add(10)).re()), *s.add(1), *s.add(2), *s.add(3), *s.add(4), *s.add(5), *s.add(6), *s.add(7), *s.add(8), *s.add(9)], &k);
        if let Some(sc) = scale {
            *d = y[0] * sc;
            *d.add(1) = y[1] * sc;
            *d.add(2) = y[2] * sc;
            *d.add(3) = y[3] * sc;
            *d.add(4) = y[4] * sc;
            *d.add(5) = y[5] * sc;
            *d.add(6) = y[6] * sc;
            *d.add(7) = y[7] * sc;
            *d.add(8) = y[8] * sc;
            *d.add(9) = y[9] * sc;
        } else {
            *d = y[0];
            *d.add(1) = y[1];
            *d.add(2) = y[2];
            *d.add(3) = y[3];
            *d.add(4) = y[4];
            *d.add(5) = y[5];
            *d.add(6) = y[6];
            *d.add(7) = y[7];
            *d.add(8) = y[8];
            *d.add(9) = y[9];
        }
    }
}

/// Packed pc2r20 (h = 10 values each way, inverse table): 107 ops, 10 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_real_packed_table`]).
#[inline(always)]
pub unsafe fn pc2r20<V: Packed, const HALF: bool>(a: [V; 10], k: *const V::Element) -> [V; 10] {
    unsafe {
        let [v0, v1, v2, v3, v4, v5, v6, v7, v8, v9] = a;
        let v10 = v6 ^ kc::<V, HALF>(k, 0);
        let v11 = v8 ^ kc::<V, HALF>(k, 0);
        let v12 = v9 ^ kc::<V, HALF>(k, 0);
        let v13 = v5 ^ kc::<V, HALF>(k, 0);
        let v14 = v13 + v13;
        let v15 = v7 ^ kc::<V, HALF>(k, 0);
        let v16 = v3 - v15;
        let v17 = v3 + v15;
        let v18 = swap_re_im(v17);
        let v19 = v18 * kc::<V, HALF>(k, 7);
        let v20 = v17.mul_adde(kc::<V, HALF>(k, 8), v19);
        let v21 = swap_re_im(v20);
        let v22 = v21 ^ kc::<V, HALF>(k, 0);
        let v23 = v16 + v22;
        let v24 = v16 - v22;
        let v25 = v24 ^ kc::<V, HALF>(k, 0);
        let v26 = v23 - v25;
        let v27 = v23 + v25;
        let v28 = swap_re_im(v27);
        let v29 = v14 - v26;
        let v30 = v26.nmul_adde(kc::<V, HALF>(k, 2), v14);
        let v31 = v26.mul_adde(kc::<V, HALF>(k, 4), v14);
        let v32 = v1 - v12;
        let v33 = v1 + v12;
        let v34 = swap_re_im(v33);
        let v35 = v34 * kc::<V, HALF>(k, 5);
        let v36 = v33.mul_adde(kc::<V, HALF>(k, 6), v35);
        let v37 = swap_re_im(v36);
        let v38 = v37 ^ kc::<V, HALF>(k, 0);
        let v39 = v32 + v38;
        let v40 = v32 - v38;
        let v41 = v40 ^ kc::<V, HALF>(k, 0);
        let v42 = v39 - v41;
        let v43 = v39 + v41;
        let v44 = swap_re_im(v43);
        let v45 = v42 - v29;
        let v46 = v42.mul_adde(kc::<V, HALF>(k, 4), v30);
        let v47 = v42.nmul_adde(kc::<V, HALF>(k, 2), v31);
        let v48 = v44 * kc::<V, HALF>(k, 3);
        let v49 = v28.mul_adde(kc::<V, HALF>(k, 1), v48);
        let v50 = v44 * kc::<V, HALF>(k, 1);
        let v51 = v28.mul_sube(kc::<V, HALF>(k, 3), v50);
        let v52 = v47 + v51;
        let v53 = v47 - v51;
        let v54 = v46 + v49;
        let v55 = v46 - v49;
        let v56 = v2 - v11;
        let v57 = v2 + v11;
        let v58 = swap_re_im(v57);
        let v59 = v58 * kc::<V, HALF>(k, 3);
        let v60 = v57.mul_adde(kc::<V, HALF>(k, 4), v59);
        let v61 = swap_re_im(v60);
        let v62 = v61 ^ kc::<V, HALF>(k, 0);
        let v63 = v56 + v62;
        let v64 = v56 - v62;
        let v65 = v64 ^ kc::<V, HALF>(k, 0);
        let v66 = v63 - v65;
        let v67 = v63 + v65;
        let v68 = swap_re_im(v67);
        let v69 = v4 - v10;
        let v70 = v4 + v10;
        let v71 = swap_re_im(v70);
        let v72 = v71 * kc::<V, HALF>(k, 1);
        let v73 = v70.mul_adde(kc::<V, HALF>(k, 2), v72);
        let v74 = swap_re_im(v73);
        let v75 = v74 ^ kc::<V, HALF>(k, 0);
        let v76 = v69 + v75;
        let v77 = v69 - v75;
        let v78 = v77 ^ kc::<V, HALF>(k, 0);
        let v79 = v76 - v78;
        let v80 = v76 + v78;
        let v81 = swap_re_im(v80);
        let v82 = v81 * kc::<V, HALF>(k, 3);
        let v83 = v68.mul_adde(kc::<V, HALF>(k, 1), v82);
        let v84 = v81 * kc::<V, HALF>(k, 1);
        let v85 = v68.mul_sube(kc::<V, HALF>(k, 3), v84);
        let v86 = v0 ^ kc::<V, HALF>(k, 0);
        let v87 = swap_re_im(v0);
        let v88 = v86 - v87;
        let v89 = v88 - v66;
        let v90 = v79 - v89;
        let v91 = v90 + v45;
        let v92 = v90 - v45;
        let v93 = v66.nmul_adde(kc::<V, HALF>(k, 2), v88);
        let v94 = v66.mul_adde(kc::<V, HALF>(k, 4), v88);
        let v95 = v79.nmul_adde(kc::<V, HALF>(k, 2), v94);
        let v96 = v79.mul_adde(kc::<V, HALF>(k, 4), v93);
        let v97 = v96 - v83;
        let v98 = v96 + v83;
        let v99 = v98 + v55;
        let v100 = v99 * kc::<V, HALF>(k, 9);
        let v101 = v98 - v55;
        let v102 = v101 * kc::<V, HALF>(k, 9);
        let v103 = v97 - v54;
        let v104 = v103 * kc::<V, HALF>(k, 9);
        let v105 = v97 + v54;
        let v106 = v105 * kc::<V, HALF>(k, 9);
        let v107 = v95 - v85;
        let v108 = v95 + v85;
        let v109 = v108 - v53;
        let v110 = v109 * kc::<V, HALF>(k, 9);
        let v111 = v108 + v53;
        let v112 = v111 * kc::<V, HALF>(k, 9);
        let v113 = v107 + v52;
        let v114 = v113 * kc::<V, HALF>(k, 9);
        let v115 = v107 - v52;
        let v116 = v115 * kc::<V, HALF>(k, 9);
        [v91, v104, v114, v110, v100, v92, v106, v116, v112, v102]
    }
}

/// Packed pr2c22 (h = 11 values each way, forward table): 138 ops, 13 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_real_packed_table`]).
#[inline(always)]
pub unsafe fn pr2c22<V: Packed, const HALF: bool>(a: [V; 11], k: *const V::Element) -> [V; 11] {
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
        let v26 = v22 * kc::<V, HALF>(k, 6);
        let v27 = v25.mul_adde(kc::<V, HALF>(k, 7), v26);
        let v28 = v19.mul_adde(kc::<V, HALF>(k, 8), v27);
        let v29 = v16.mul_adde(kc::<V, HALF>(k, 9), v28);
        let v30 = v13.mul_adde(kc::<V, HALF>(k, 10), v29);
        let v31 = v22 * kc::<V, HALF>(k, 9);
        let v32 = v25.mul_adde(kc::<V, HALF>(k, 6), v31);
        let v33 = v19.nmul_adde(kc::<V, HALF>(k, 10), v32);
        let v34 = v16.nmul_adde(kc::<V, HALF>(k, 8), v33);
        let v35 = v13.nmul_adde(kc::<V, HALF>(k, 7), v34);
        let v36 = v22 * kc::<V, HALF>(k, 10);
        let v37 = v25.mul_sube(kc::<V, HALF>(k, 8), v36);
        let v38 = v19.nmul_adde(kc::<V, HALF>(k, 6), v37);
        let v39 = v16.mul_adde(kc::<V, HALF>(k, 7), v38);
        let v40 = v13.mul_adde(kc::<V, HALF>(k, 9), v39);
        let v41 = v22 * kc::<V, HALF>(k, 8);
        let v42 = v25.mul_sube(kc::<V, HALF>(k, 9), v41);
        let v43 = v19.mul_adde(kc::<V, HALF>(k, 7), v42);
        let v44 = v16.mul_adde(kc::<V, HALF>(k, 10), v43);
        let v45 = v13.nmul_adde(kc::<V, HALF>(k, 6), v44);
        let v46 = v22 * kc::<V, HALF>(k, 7);
        let v47 = v25.mul_sube(kc::<V, HALF>(k, 10), v46);
        let v48 = v19.mul_adde(kc::<V, HALF>(k, 9), v47);
        let v49 = v16.nmul_adde(kc::<V, HALF>(k, 6), v48);
        let v50 = v13.mul_adde(kc::<V, HALF>(k, 8), v49);
        let v51 = v0 + v23;
        let v52 = v20 + v51;
        let v53 = v17 + v52;
        let v54 = v14 + v53;
        let v55 = v11 + v54;
        let v56 = v55 ^ kc::<V, HALF>(k, 0);
        let v57 = swap_re_im(v55);
        let v58 = v56 + v57;
        let v59 = v23.mul_adde(kc::<V, HALF>(k, 1), v0);
        let v60 = v20.mul_adde(kc::<V, HALF>(k, 2), v59);
        let v61 = v17.nmul_adde(kc::<V, HALF>(k, 3), v60);
        let v62 = v14.nmul_adde(kc::<V, HALF>(k, 4), v61);
        let v63 = v11.nmul_adde(kc::<V, HALF>(k, 5), v62);
        let v64 = v63 + v30;
        let v65 = v63 - v30;
        let v66 = v65 ^ kc::<V, HALF>(k, 0);
        let v67 = v64 - v66;
        let v68 = v64 + v66;
        let v69 = v67 * kc::<V, HALF>(k, 11);
        let v70 = v69 * kc::<V, HALF>(k, 10);
        let v71 = swap_re_im(v67);
        let v72 = v71 * kc::<V, HALF>(k, 11);
        let v73 = v72.mul_sube(kc::<V, HALF>(k, 5), v70);
        let v74 = v68.mul_adde(kc::<V, HALF>(k, 12), v73);
        let v75 = v68.mul_sube(kc::<V, HALF>(k, 12), v73);
        let v76 = v75 ^ kc::<V, HALF>(k, 0);
        let v77 = v23.mul_adde(kc::<V, HALF>(k, 2), v0);
        let v78 = v20.nmul_adde(kc::<V, HALF>(k, 4), v77);
        let v79 = v17.nmul_adde(kc::<V, HALF>(k, 5), v78);
        let v80 = v14.nmul_adde(kc::<V, HALF>(k, 3), v79);
        let v81 = v11.mul_adde(kc::<V, HALF>(k, 1), v80);
        let v82 = v81 + v35;
        let v83 = v81 - v35;
        let v84 = v83 ^ kc::<V, HALF>(k, 0);
        let v85 = v82 - v84;
        let v86 = v82 + v84;
        let v87 = v85 * kc::<V, HALF>(k, 11);
        let v88 = v87 * kc::<V, HALF>(k, 7);
        let v89 = swap_re_im(v85);
        let v90 = v89 * kc::<V, HALF>(k, 11);
        let v91 = v90.mul_sube(kc::<V, HALF>(k, 1), v88);
        let v92 = v86.mul_adde(kc::<V, HALF>(k, 12), v91);
        let v93 = v86.mul_sube(kc::<V, HALF>(k, 12), v91);
        let v94 = v93 ^ kc::<V, HALF>(k, 0);
        let v95 = v23.nmul_adde(kc::<V, HALF>(k, 3), v0);
        let v96 = v20.nmul_adde(kc::<V, HALF>(k, 5), v95);
        let v97 = v17.mul_adde(kc::<V, HALF>(k, 2), v96);
        let v98 = v14.mul_adde(kc::<V, HALF>(k, 1), v97);
        let v99 = v11.nmul_adde(kc::<V, HALF>(k, 4), v98);
        let v100 = v99 + v40;
        let v101 = v99 - v40;
        let v102 = v101 ^ kc::<V, HALF>(k, 0);
        let v103 = v100 - v102;
        let v104 = v100 + v102;
        let v105 = v103 * kc::<V, HALF>(k, 11);
        let v106 = v105 * kc::<V, HALF>(k, 9);
        let v107 = swap_re_im(v103);
        let v108 = v107 * kc::<V, HALF>(k, 11);
        let v109 = v108.mul_sube(kc::<V, HALF>(k, 4), v106);
        let v110 = v104.mul_adde(kc::<V, HALF>(k, 12), v109);
        let v111 = v104.mul_sube(kc::<V, HALF>(k, 12), v109);
        let v112 = v111 ^ kc::<V, HALF>(k, 0);
        let v113 = v23.nmul_adde(kc::<V, HALF>(k, 4), v0);
        let v114 = v23.nmul_adde(kc::<V, HALF>(k, 5), v0);
        let v115 = v20.mul_adde(kc::<V, HALF>(k, 1), v114);
        let v116 = v20.nmul_adde(kc::<V, HALF>(k, 3), v113);
        let v117 = v17.mul_adde(kc::<V, HALF>(k, 1), v116);
        let v118 = v17.nmul_adde(kc::<V, HALF>(k, 4), v115);
        let v119 = v14.mul_adde(kc::<V, HALF>(k, 2), v118);
        let v120 = v14.nmul_adde(kc::<V, HALF>(k, 5), v117);
        let v121 = v11.mul_adde(kc::<V, HALF>(k, 2), v120);
        let v122 = v11.nmul_adde(kc::<V, HALF>(k, 3), v119);
        let v123 = v122 + v50;
        let v124 = v122 - v50;
        let v125 = v124 ^ kc::<V, HALF>(k, 0);
        let v126 = v123 - v125;
        let v127 = v123 + v125;
        let v128 = v126 * kc::<V, HALF>(k, 11);
        let v129 = v128 * kc::<V, HALF>(k, 8);
        let v130 = swap_re_im(v126);
        let v131 = v130 * kc::<V, HALF>(k, 11);
        let v132 = v131.mul_sube(kc::<V, HALF>(k, 3), v129);
        let v133 = v127.mul_adde(kc::<V, HALF>(k, 12), v132);
        let v134 = v127.mul_sube(kc::<V, HALF>(k, 12), v132);
        let v135 = v134 ^ kc::<V, HALF>(k, 0);
        let v136 = v121 + v45;
        let v137 = v121 - v45;
        let v138 = v137 ^ kc::<V, HALF>(k, 0);
        let v139 = v136 - v138;
        let v140 = v136 + v138;
        let v141 = v139 * kc::<V, HALF>(k, 11);
        let v142 = v141 * kc::<V, HALF>(k, 6);
        let v143 = swap_re_im(v139);
        let v144 = v143 * kc::<V, HALF>(k, 11);
        let v145 = v144.mul_sube(kc::<V, HALF>(k, 2), v142);
        let v146 = v140.mul_adde(kc::<V, HALF>(k, 12), v145);
        let v147 = v140.mul_sube(kc::<V, HALF>(k, 12), v145);
        let v148 = v147 ^ kc::<V, HALF>(k, 0);
        [v58, v74, v92, v110, v146, v133, v135, v148, v112, v94, v76]
    }
}

/// Packed pc2r22 (h = 11 values each way, inverse table): 148 ops, 12 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_real_packed_table`]).
#[inline(always)]
pub unsafe fn pc2r22<V: Packed, const HALF: bool>(a: [V; 11], k: *const V::Element) -> [V; 11] {
    unsafe {
        let [v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10] = a;
        let v11 = v6 ^ kc::<V, HALF>(k, 0);
        let v12 = v7 ^ kc::<V, HALF>(k, 0);
        let v13 = v8 ^ kc::<V, HALF>(k, 0);
        let v14 = v9 ^ kc::<V, HALF>(k, 0);
        let v15 = v10 ^ kc::<V, HALF>(k, 0);
        let v16 = v1 - v15;
        let v17 = v1 + v15;
        let v18 = swap_re_im(v17);
        let v19 = v18 * kc::<V, HALF>(k, 9);
        let v20 = v17.mul_adde(kc::<V, HALF>(k, 10), v19);
        let v21 = swap_re_im(v20);
        let v22 = v21 ^ kc::<V, HALF>(k, 0);
        let v23 = v16 + v22;
        let v24 = v16 - v22;
        let v25 = v24 ^ kc::<V, HALF>(k, 0);
        let v26 = v23 - v25;
        let v27 = v23 + v25;
        let v28 = swap_re_im(v27);
        let v29 = v2 - v14;
        let v30 = v2 + v14;
        let v31 = swap_re_im(v30);
        let v32 = v31 * kc::<V, HALF>(k, 7);
        let v33 = v30.mul_adde(kc::<V, HALF>(k, 8), v32);
        let v34 = swap_re_im(v33);
        let v35 = v34 ^ kc::<V, HALF>(k, 0);
        let v36 = v29 + v35;
        let v37 = v29 - v35;
        let v38 = v37 ^ kc::<V, HALF>(k, 0);
        let v39 = v36 - v38;
        let v40 = v36 + v38;
        let v41 = swap_re_im(v40);
        let v42 = v41 * kc::<V, HALF>(k, 3);
        let v43 = v28.mul_adde(kc::<V, HALF>(k, 7), v42);
        let v44 = v41 * kc::<V, HALF>(k, 5);
        let v45 = v28.mul_adde(kc::<V, HALF>(k, 3), v44);
        let v46 = v41 * kc::<V, HALF>(k, 9);
        let v47 = v28.mul_sube(kc::<V, HALF>(k, 1), v46);
        let v48 = v41 * kc::<V, HALF>(k, 1);
        let v49 = v28.mul_sube(kc::<V, HALF>(k, 5), v48);
        let v50 = v41 * kc::<V, HALF>(k, 7);
        let v51 = v28.mul_sube(kc::<V, HALF>(k, 9), v50);
        let v52 = v3 - v13;
        let v53 = v3 + v13;
        let v54 = swap_re_im(v53);
        let v55 = v54 * kc::<V, HALF>(k, 5);
        let v56 = v53.mul_adde(kc::<V, HALF>(k, 6), v55);
        let v57 = swap_re_im(v56);
        let v58 = v57 ^ kc::<V, HALF>(k, 0);
        let v59 = v52 + v58;
        let v60 = v52 - v58;
        let v61 = v60 ^ kc::<V, HALF>(k, 0);
        let v62 = v59 - v61;
        let v63 = v59 + v61;
        let v64 = swap_re_im(v63);
        let v65 = v64.mul_adde(kc::<V, HALF>(k, 1), v43);
        let v66 = v64.nmul_adde(kc::<V, HALF>(k, 9), v45);
        let v67 = v64.nmul_adde(kc::<V, HALF>(k, 3), v47);
        let v68 = v64.mul_adde(kc::<V, HALF>(k, 7), v49);
        let v69 = v64.mul_adde(kc::<V, HALF>(k, 5), v51);
        let v70 = v4 - v12;
        let v71 = v4 + v12;
        let v72 = swap_re_im(v71);
        let v73 = v72 * kc::<V, HALF>(k, 3);
        let v74 = v71.mul_adde(kc::<V, HALF>(k, 4), v73);
        let v75 = swap_re_im(v74);
        let v76 = v75 ^ kc::<V, HALF>(k, 0);
        let v77 = v70 + v76;
        let v78 = v70 - v76;
        let v79 = v78 ^ kc::<V, HALF>(k, 0);
        let v80 = v77 - v79;
        let v81 = v77 + v79;
        let v82 = swap_re_im(v81);
        let v83 = v82.mul_adde(kc::<V, HALF>(k, 5), v65);
        let v84 = v82.nmul_adde(kc::<V, HALF>(k, 1), v66);
        let v85 = v82.mul_adde(kc::<V, HALF>(k, 7), v67);
        let v86 = v82.mul_adde(kc::<V, HALF>(k, 9), v68);
        let v87 = v82.nmul_adde(kc::<V, HALF>(k, 3), v69);
        let v88 = v5 - v11;
        let v89 = v5 + v11;
        let v90 = swap_re_im(v89);
        let v91 = v90 * kc::<V, HALF>(k, 1);
        let v92 = v89.mul_adde(kc::<V, HALF>(k, 2), v91);
        let v93 = swap_re_im(v92);
        let v94 = v93 ^ kc::<V, HALF>(k, 0);
        let v95 = v88 + v94;
        let v96 = v88 - v94;
        let v97 = v96 ^ kc::<V, HALF>(k, 0);
        let v98 = v95 - v97;
        let v99 = v95 + v97;
        let v100 = swap_re_im(v99);
        let v101 = v100.mul_adde(kc::<V, HALF>(k, 9), v83);
        let v102 = v100.nmul_adde(kc::<V, HALF>(k, 7), v84);
        let v103 = v100.mul_adde(kc::<V, HALF>(k, 5), v85);
        let v104 = v100.nmul_adde(kc::<V, HALF>(k, 3), v86);
        let v105 = v100.mul_adde(kc::<V, HALF>(k, 1), v87);
        let v106 = v0 ^ kc::<V, HALF>(k, 0);
        let v107 = swap_re_im(v0);
        let v108 = v106 - v107;
        let v109 = v108 - v26;
        let v110 = v39 - v109;
        let v111 = v62 + v110;
        let v112 = v80 + v111;
        let v113 = v98 + v112;
        let v114 = v26.nmul_adde(kc::<V, HALF>(k, 8), v108);
        let v115 = v39.nmul_adde(kc::<V, HALF>(k, 4), v114);
        let v116 = v62.mul_adde(kc::<V, HALF>(k, 2), v115);
        let v117 = v80.mul_adde(kc::<V, HALF>(k, 6), v116);
        let v118 = v98.mul_adde(kc::<V, HALF>(k, 10), v117);
        let v119 = v118 - v101;
        let v120 = v119 * kc::<V, HALF>(k, 11);
        let v121 = v118 + v101;
        let v122 = v121 * kc::<V, HALF>(k, 11);
        let v123 = v26.nmul_adde(kc::<V, HALF>(k, 4), v108);
        let v124 = v39.mul_adde(kc::<V, HALF>(k, 6), v123);
        let v125 = v62.mul_adde(kc::<V, HALF>(k, 10), v124);
        let v126 = v80.mul_adde(kc::<V, HALF>(k, 2), v125);
        let v127 = v98.nmul_adde(kc::<V, HALF>(k, 8), v126);
        let v128 = v127 - v102;
        let v129 = v128 * kc::<V, HALF>(k, 11);
        let v130 = v127 + v102;
        let v131 = v130 * kc::<V, HALF>(k, 11);
        let v132 = v26.mul_adde(kc::<V, HALF>(k, 2), v108);
        let v133 = v39.mul_adde(kc::<V, HALF>(k, 10), v132);
        let v134 = v62.nmul_adde(kc::<V, HALF>(k, 4), v133);
        let v135 = v80.nmul_adde(kc::<V, HALF>(k, 8), v134);
        let v136 = v98.mul_adde(kc::<V, HALF>(k, 6), v135);
        let v137 = v136 - v103;
        let v138 = v137 * kc::<V, HALF>(k, 11);
        let v139 = v136 + v103;
        let v140 = v139 * kc::<V, HALF>(k, 11);
        let v141 = v26.mul_adde(kc::<V, HALF>(k, 6), v108);
        let v142 = v26.mul_adde(kc::<V, HALF>(k, 10), v108);
        let v143 = v39.nmul_adde(kc::<V, HALF>(k, 8), v142);
        let v144 = v39.mul_adde(kc::<V, HALF>(k, 2), v141);
        let v145 = v62.nmul_adde(kc::<V, HALF>(k, 8), v144);
        let v146 = v62.mul_adde(kc::<V, HALF>(k, 6), v143);
        let v147 = v80.nmul_adde(kc::<V, HALF>(k, 4), v146);
        let v148 = v80.mul_adde(kc::<V, HALF>(k, 10), v145);
        let v149 = v98.nmul_adde(kc::<V, HALF>(k, 4), v148);
        let v150 = v98.mul_adde(kc::<V, HALF>(k, 2), v147);
        let v151 = v150 - v105;
        let v152 = v151 * kc::<V, HALF>(k, 11);
        let v153 = v150 + v105;
        let v154 = v153 * kc::<V, HALF>(k, 11);
        let v155 = v149 - v104;
        let v156 = v155 * kc::<V, HALF>(k, 11);
        let v157 = v149 + v104;
        let v158 = v157 * kc::<V, HALF>(k, 11);
        [v113, v120, v129, v138, v156, v152, v154, v158, v140, v131, v122]
    }
}

/// Packed pr2c24 (h = 12 values each way, forward table): 117 ops, 11 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_real_packed_table`]).
#[inline(always)]
pub unsafe fn pr2c24<V: Packed, const HALF: bool>(a: [V; 12], k: *const V::Element) -> [V; 12] {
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
        let v43 = v40.nmul_adde(kc::<V, HALF>(k, 1), v19);
        let v44 = v19 + v40;
        let v45 = v42.nmul_adde(kc::<V, HALF>(k, 2), v43);
        let v46 = v42.mul_adde(kc::<V, HALF>(k, 2), v43);
        let v47 = v46 ^ kc::<V, HALF>(k, 0);
        let v48 = v45 ^ kc::<V, HALF>(k, 0);
        let v49 = v28 - v38;
        let v50 = v28 + v38;
        let v51 = swap_re_im(v50);
        let v52 = v49.nmul_adde(kc::<V, HALF>(k, 1), v18);
        let v53 = v18 + v49;
        let v54 = v53 ^ kc::<V, HALF>(k, 0);
        let v55 = v44 - v54;
        let v56 = v44 + v54;
        let v57 = v55 * kc::<V, HALF>(k, 3);
        let v58 = v57 * kc::<V, HALF>(k, 7);
        let v59 = swap_re_im(v55);
        let v60 = v59 * kc::<V, HALF>(k, 3);
        let v61 = v60.mul_sube(kc::<V, HALF>(k, 8), v58);
        let v62 = v56.mul_adde(kc::<V, HALF>(k, 1), v61);
        let v63 = v56.mul_sube(kc::<V, HALF>(k, 1), v61);
        let v64 = v63 ^ kc::<V, HALF>(k, 0);
        let v65 = v51.mul_adde(kc::<V, HALF>(k, 2), v52);
        let v66 = v51.nmul_adde(kc::<V, HALF>(k, 2), v52);
        let v67 = v66 - v47;
        let v68 = v66 + v47;
        let v69 = v67 * kc::<V, HALF>(k, 3);
        let v70 = v69 * kc::<V, HALF>(k, 9);
        let v71 = swap_re_im(v67);
        let v72 = v71 * kc::<V, HALF>(k, 3);
        let v73 = v72.mul_sube(kc::<V, HALF>(k, 10), v70);
        let v74 = v68.mul_adde(kc::<V, HALF>(k, 1), v73);
        let v75 = v68.mul_sube(kc::<V, HALF>(k, 1), v73);
        let v76 = v75 ^ kc::<V, HALF>(k, 0);
        let v77 = v65 - v48;
        let v78 = v65 + v48;
        let v79 = v77 * kc::<V, HALF>(k, 3);
        let v80 = v79 * kc::<V, HALF>(k, 4);
        let v81 = swap_re_im(v77);
        let v82 = v81 * kc::<V, HALF>(k, 3);
        let v83 = v82.mul_sube(kc::<V, HALF>(k, 5), v80);
        let v84 = v78.mul_adde(kc::<V, HALF>(k, 1), v83);
        let v85 = v78.mul_sube(kc::<V, HALF>(k, 1), v83);
        let v86 = v85 ^ kc::<V, HALF>(k, 0);
        let v87 = v32 + v34;
        let v88 = v32 - v34;
        let v89 = v31 + v88;
        let v90 = v31 - v88;
        let v91 = swap_re_im(v90);
        let v92 = v89.nmul_adde(kc::<V, HALF>(k, 1), v21);
        let v93 = v21 + v89;
        let v94 = v93 ^ kc::<V, HALF>(k, 0);
        let v95 = v91.nmul_adde(kc::<V, HALF>(k, 2), v92);
        let v96 = v91.mul_adde(kc::<V, HALF>(k, 2), v92);
        let v97 = v96 ^ kc::<V, HALF>(k, 0);
        let v98 = v95 - v97;
        let v99 = v95 + v97;
        let v100 = v98 * kc::<V, HALF>(k, 3);
        let v101 = v100 * kc::<V, HALF>(k, 3);
        let v102 = swap_re_im(v98);
        let v103 = v102 * kc::<V, HALF>(k, 3);
        let v104 = v103.mul_sube(kc::<V, HALF>(k, 6), v101);
        let v105 = v99.mul_adde(kc::<V, HALF>(k, 1), v104);
        let v106 = v99.mul_sube(kc::<V, HALF>(k, 1), v104);
        let v107 = v106 ^ kc::<V, HALF>(k, 0);
        let v108 = v30 + v87;
        let v109 = v30 - v87;
        let v110 = swap_re_im(v109);
        let v111 = v20 + v108;
        let v112 = v108.nmul_adde(kc::<V, HALF>(k, 1), v20);
        let v113 = v110.mul_adde(kc::<V, HALF>(k, 2), v112);
        let v114 = v110.nmul_adde(kc::<V, HALF>(k, 2), v112);
        let v115 = v114 ^ kc::<V, HALF>(k, 0);
        let v116 = v113 - v115;
        let v117 = v113 + v115;
        let v118 = v116 * kc::<V, HALF>(k, 3);
        let v119 = v118 * kc::<V, HALF>(k, 2);
        let v120 = swap_re_im(v116);
        let v121 = v120 * kc::<V, HALF>(k, 3);
        let v122 = v121.mul_sube(kc::<V, HALF>(k, 1), v119);
        let v123 = v117.mul_adde(kc::<V, HALF>(k, 1), v122);
        let v124 = v117.mul_sube(kc::<V, HALF>(k, 1), v122);
        let v125 = v124 ^ kc::<V, HALF>(k, 0);
        let v126 = v111 ^ kc::<V, HALF>(k, 0);
        let v127 = swap_re_im(v111);
        let v128 = v126 + v127;
        [v128, v84, v105, v62, v123, v74, v94, v76, v125, v64, v107, v86]
    }
}

/// Packed pc2r24 (h = 12 values each way, inverse table): 130 ops, 12 constants.
///
/// # Safety
///
/// `k` holds this size's table at `V::LANES`, or at two lanes when `HALF` (see [`build_real_packed_table`]).
#[inline(always)]
pub unsafe fn pc2r24<V: Packed, const HALF: bool>(a: [V; 12], k: *const V::Element) -> [V; 12] {
    unsafe {
        let [v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11] = a;
        let v12 = v6 ^ kc::<V, HALF>(k, 0);
        let v13 = v12 + v12;
        let v14 = v9 ^ kc::<V, HALF>(k, 0);
        let v15 = v10 ^ kc::<V, HALF>(k, 0);
        let v16 = v8 ^ kc::<V, HALF>(k, 0);
        let v17 = v11 ^ kc::<V, HALF>(k, 0);
        let v18 = v7 ^ kc::<V, HALF>(k, 0);
        let v19 = v5 - v18;
        let v20 = v5 + v18;
        let v21 = swap_re_im(v20);
        let v22 = v21 * kc::<V, HALF>(k, 9);
        let v23 = v20.mul_adde(kc::<V, HALF>(k, 10), v22);
        let v24 = swap_re_im(v23);
        let v25 = v24 ^ kc::<V, HALF>(k, 0);
        let v26 = v19 - v25;
        let v27 = v19 + v25;
        let v28 = v26 ^ kc::<V, HALF>(k, 0);
        let v29 = v1 - v17;
        let v30 = v1 + v17;
        let v31 = swap_re_im(v30);
        let v32 = v31 * kc::<V, HALF>(k, 7);
        let v33 = v30.mul_adde(kc::<V, HALF>(k, 8), v32);
        let v34 = swap_re_im(v33);
        let v35 = v34 ^ kc::<V, HALF>(k, 0);
        let v36 = v29 + v35;
        let v37 = v29 - v35;
        let v38 = v37 ^ kc::<V, HALF>(k, 0);
        let v39 = v38 - v27;
        let v40 = v38 + v27;
        let v41 = swap_re_im(v40);
        let v42 = v41 ^ kc::<V, HALF>(k, 0);
        let v43 = v36 - v28;
        let v44 = v36 + v28;
        let v45 = swap_re_im(v44);
        let v46 = v45 ^ kc::<V, HALF>(k, 0);
        let v47 = v4 - v16;
        let v48 = v4 + v16;
        let v49 = swap_re_im(v48);
        let v50 = v49 * kc::<V, HALF>(k, 5);
        let v51 = v48.mul_adde(kc::<V, HALF>(k, 6), v50);
        let v52 = swap_re_im(v51);
        let v53 = v52 ^ kc::<V, HALF>(k, 0);
        let v54 = v47 + v53;
        let v55 = v47 - v53;
        let v56 = v55 ^ kc::<V, HALF>(k, 0);
        let v57 = v2 - v15;
        let v58 = v2 + v15;
        let v59 = swap_re_im(v58);
        let v60 = v59 * kc::<V, HALF>(k, 3);
        let v61 = v58.mul_adde(kc::<V, HALF>(k, 4), v60);
        let v62 = swap_re_im(v61);
        let v63 = v62 ^ kc::<V, HALF>(k, 0);
        let v64 = v57 - v63;
        let v65 = v57 + v63;
        let v66 = v64 ^ kc::<V, HALF>(k, 0);
        let v67 = v66 - v54;
        let v68 = v66 + v54;
        let v69 = v68 - v46;
        let v70 = v68 + v46;
        let v71 = v67 - v43;
        let v72 = v67 + v43;
        let v73 = v65 - v56;
        let v74 = v65 + v56;
        let v75 = v74 + v42;
        let v76 = v74 - v42;
        let v77 = v70 - v76;
        let v78 = v70 + v76;
        let v79 = swap_re_im(v78);
        let v80 = v69 - v75;
        let v81 = v69 + v75;
        let v82 = swap_re_im(v81);
        let v83 = v73 - v39;
        let v84 = v73 + v39;
        let v85 = v72 - v84;
        let v86 = v72 + v84;
        let v87 = swap_re_im(v86);
        let v88 = v71 - v83;
        let v89 = v71 + v83;
        let v90 = swap_re_im(v89);
        let v91 = v3 - v14;
        let v92 = v3 + v14;
        let v93 = swap_re_im(v92);
        let v94 = v93 * kc::<V, HALF>(k, 1);
        let v95 = v92.mul_adde(kc::<V, HALF>(k, 2), v94);
        let v96 = swap_re_im(v95);
        let v97 = v96 ^ kc::<V, HALF>(k, 0);
        let v98 = v91 + v97;
        let v99 = v91 - v97;
        let v100 = v99 ^ kc::<V, HALF>(k, 0);
        let v101 = v98 - v100;
        let v102 = v98 + v100;
        let v103 = swap_re_im(v102);
        let v104 = v103 ^ kc::<V, HALF>(k, 0);
        let v105 = v0 ^ kc::<V, HALF>(k, 0);
        let v106 = swap_re_im(v0);
        let v107 = v105 - v106;
        let v108 = v107 + v13;
        let v109 = v107 - v13;
        let v110 = v109 - v104;
        let v111 = v109 + v104;
        let v112 = v111 - v77;
        let v113 = v112 * kc::<V, HALF>(k, 11);
        let v114 = v77.mul_adde(kc::<V, HALF>(k, 6), v111);
        let v115 = v79.nmul_adde(kc::<V, HALF>(k, 5), v114);
        let v116 = v115 * kc::<V, HALF>(k, 11);
        let v117 = v79.mul_adde(kc::<V, HALF>(k, 5), v114);
        let v118 = v117 * kc::<V, HALF>(k, 11);
        let v119 = v80.mul_adde(kc::<V, HALF>(k, 6), v110);
        let v120 = v110 - v80;
        let v121 = v120 * kc::<V, HALF>(k, 11);
        let v122 = v82.nmul_adde(kc::<V, HALF>(k, 5), v119);
        let v123 = v122 * kc::<V, HALF>(k, 11);
        let v124 = v82.mul_adde(kc::<V, HALF>(k, 5), v119);
        let v125 = v124 * kc::<V, HALF>(k, 11);
        let v126 = v108 - v101;
        let v127 = v108 + v101;
        let v128 = v85.nmul_adde(kc::<V, HALF>(k, 6), v127);
        let v129 = v127 + v85;
        let v130 = v129 * kc::<V, HALF>(k, 11);
        let v131 = v87.nmul_adde(kc::<V, HALF>(k, 5), v128);
        let v132 = v131 * kc::<V, HALF>(k, 11);
        let v133 = v87.mul_adde(kc::<V, HALF>(k, 5), v128);
        let v134 = v133 * kc::<V, HALF>(k, 11);
        let v135 = v126 + v88;
        let v136 = v135 * kc::<V, HALF>(k, 11);
        let v137 = v88.nmul_adde(kc::<V, HALF>(k, 6), v126);
        let v138 = v90.mul_adde(kc::<V, HALF>(k, 5), v137);
        let v139 = v138 * kc::<V, HALF>(k, 11);
        let v140 = v90.nmul_adde(kc::<V, HALF>(k, 5), v137);
        let v141 = v140 * kc::<V, HALF>(k, 11);
        [v136, v123, v132, v113, v139, v125, v130, v116, v141, v121, v134, v118]
    }
}
