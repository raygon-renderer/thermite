//! Six-step (four-step / Bailey) cache-blocked decomposition for large transforms.
//!
//! A flat Stockham chain does `log_r(N)` ping-pong passes, each sweeping the _whole_
//! buffer. Once the buffer exceeds L2/L3 every pass streams from DRAM, so the cost
//! collapses.
//!
//! The fix: factor the transform length `L = L1 * L2`
//! (both ~ sqrt(L), so each sub-FFT fits L2) and compute it as a 2D transform. Only the
//! three transposes and the twiddle pass touch the full buffer (~4 O(L) passes vs
//! `log_r(L)`), and the sub-FFTs are cache-resident. This runs on the block type `[C]`
//! (`C = Complex<Vector>`), so the transposes move whole blocks (no lane shuffles) and
//! the twiddle is a splat, the same for every lane of a batched set.
//!
//! # The six steps (Cooley-Tukey DIT, natural I/O)
//!
//! With `L = L1 * L2`, view the input as an `L1 x L2` block matrix `A[n1][n2]`:
//!
//! ```text
//! 1. transpose  A (L1xL2) -> T (L2xL1)          T[n2][n1] = A[n1][n2]
//! 2. FFT-L1     on each of the L2 rows of T     (each row is L1 contiguous blocks)
//! 3. twiddle    T[n2][k1] *= W_L^{n2*k1}
//! 4. transpose  T (L2xL1) -> B (L1xL2)
//! 5. FFT-L2     on each of the L1 rows of B
//! 6. transpose  B (L1xL2) -> X (L2xL1)          X[k2*L1 + k1] = C[k1][k2] = bin N1*k2+k1
//! ```
//!
//! Step 6 lands natural order: output bin `N1*k2 + k1` is at `X[k2*L1 + k1]`.

use thermite_complex::Complex;
use thermite_complex::prelude::ComplexVector;

use crate::Direction;
use crate::algorithm::stockham::{RealElement, splat_twiddle, stockham_u};
use crate::common::Radix;

/// Whether a length-`m` interior transform should use the six-step decomposition: from
/// [`crate::tuning::min_blocks`] blocks. Below it the flat Stockham chain is faster (fewer
/// full-buffer passes while the data is mostly cache-resident). Above it the flat chain
/// streams from DRAM every stage and the six-step pulls ahead.
#[must_use]
pub fn applies(m: usize) -> bool {
    m >= crate::tuning::min_blocks() && m.is_power_of_two()
}

/// Balanced power-of-two factorization `m = l1 * l2` with `l1 <= l2`, both ~ sqrt(m).
#[must_use]
pub fn factor(m: usize) -> (usize, usize) {
    debug_assert!(m.is_power_of_two());
    let l1 = 1usize << (m.trailing_zeros() / 2);
    (l1, m / l1)
}

/// Cache-blocked transpose of a `rows x cols` row-major block array into `dst` (`cols x rows`):
/// `dst[c*rows + r] = src[r*cols + c]`. Whole blocks move as a unit (each `C` is `Copy`), so
/// there is no lane-level shuffle.
///
/// The naive nested loop makes every `dst` write a stride-`rows` cache+TLB miss. At large `N`
/// that alone is several times slower than the flat Stockham it replaces. Loop-blocking into
/// `TILE x TILE` sub-blocks keeps each tile's `src` and `dst` footprints (~`TILE^2` blocks) in L1
/// across the inner loops, so the strided writes hit cache. `src`/`dst` distinct, both `rows*cols`.
#[inline(always)]
fn transpose_blocks<C: ComplexVector>(src: &[C], dst: &mut [C], rows: usize, cols: usize) {
    debug_assert_eq!(src.len(), rows * cols);
    debug_assert_eq!(dst.len(), rows * cols);

    // Two-level cache blocking. An outer `SUPER x SUPER` super-tile keeps the strided-write
    // side's page working set inside the TLB. A single-level tile sweeps `dst`'s base `c*rows`
    // across the _whole_ buffer per row-band and thrashes the TLB, which costs the largest
    // sizes much of their bandwidth. The inner `TILE x TILE` tile bounds
    // each burst's L1 footprint. Iterative (not recursive) so it stays `#[inline(always)]` and
    // inherits the caller's `target_feature`. A recursive split falls out of that context and
    // lowers the 64-byte block copies to scalar moves (measured slower).
    const SUPER: usize = 128;
    const TILE: usize = 16;

    // Non-temporal stores skip the read-for-ownership that strided full-line writes waste, but
    // forfeit cache reuse, so they only win once the destination clearly exceeds LLC. Gate on the
    // block-buffer size. Below the threshold a plain store is faster.
    let nt = rows.saturating_mul(cols).saturating_mul(core::mem::size_of::<C>()) >= crate::tuning::nt_bytes();

    let dst_ptr = dst.as_mut_ptr();
    let mut sr = 0;
    while sr < rows {
        let sr_end = (sr + SUPER).min(rows);
        let mut sc = 0;
        while sc < cols {
            let sc_end = (sc + SUPER).min(cols);
            // Inner 16x16 tiles, processed fully within this super-tile before advancing.
            let mut i0 = sr;
            while i0 < sr_end {
                let i_end = (i0 + TILE).min(sr_end);
                let mut j0 = sc;
                while j0 < sc_end {
                    let j_end = (j0 + TILE).min(sc_end);
                    // `c` outer, `r` inner: the store `dst[c*rows + r]` is contiguous in `r`, so the
                    // strided access falls on the cheaper `src` _read_ side.
                    let mut c = j0;
                    while c < j_end {
                        let dbase = c * rows;
                        let mut r = i0;
                        while r < i_end {
                            // SAFETY: r < rows and c < cols, so `dbase + r < cols*rows = dst.len()`
                            // and `r*cols + c < rows*cols = src.len()`. `dst_ptr.add(dbase+r)` is a
                            // distinct `[C]` slot (src/dst don't alias). get_unchecked elides the
                            // slice_index_fail bounds checks that otherwise sit in this hottest loop.
                            unsafe {
                                let block = *src.get_unchecked(r * cols + c);
                                if nt {
                                    block.store_streaming_block(dst_ptr.add(dbase + r));
                                } else {
                                    dst_ptr.add(dbase + r).write(block);
                                }
                            }
                            r += 1;
                        }
                        c += 1;
                    }
                    j0 += TILE;
                }
                i0 += TILE;
            }
            sc += SUPER;
        }
        sr += SUPER;
    }

    // Non-temporal stores are weakly ordered. Fence so they are visible to the next step's loads.
    if nt {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `_mm_sfence` is always sound, and it is required after the NT stores above.
        unsafe {
            core::arch::x86_64::_mm_sfence()
        };
    }
}

/// Run one length-`sub` batched FFT on each contiguous `sub`-block row of `buf`, in place,
/// with `tmp` (same length) as per-row ping-pong scratch.
///
/// When `cross_tw` is `Some`, the cross twiddle (step 3 of [`run`]) is **fused** into this
/// sweep: immediately after a row's FFT, while its `sub` result blocks are still L1/L2-hot, each
/// block is multiplied in place by `cross_tw[row*sub + k]` (the table is laid out exactly like
/// the buffer, so row `r`'s slice is `cross_tw[r*sub .. r*sub+sub]` with local index `k = k1`).
/// This replaces a separate full-buffer DRAM read+write pass with cache-resident per-row traffic.
#[inline(always)]fn fft_rows<C: ComplexVector, const U: bool>(
    buf: &mut [C],
    tmp: &mut [C],
    sub: usize,
    schedule: &[Radix],
    twiddles: &[Complex<RealElement<C>>],
    cross_tw: Option<&[Complex<RealElement<C>>]>,
    dir: Direction,
) {
    let rows = buf.len() / sub;
    let mut r = 0;
    while r < rows {
        let lo = r * sub;
        let hi = lo + sub;
        // SAFETY: r < rows = buf.len()/sub, so hi = (r+1)*sub <= buf.len() == tmp.len().
        let src = unsafe { buf.get_unchecked_mut(lo..hi) };
        let scratch = unsafe { tmp.get_unchecked_mut(lo..hi) };
        stockham_u::<C, U>(src, scratch, schedule, twiddles, dir);

        // Fused cross twiddle: the block at local index `k` is bin `k1 = k` of row `r` and
        // is scaled by `W_L^{r*k}` = `fs[lo + k]`. The row is cache-hot from the sweep that just
        // wrote it, so this read+write stays out of DRAM.
        if let Some(fs) = cross_tw {
            let out: &mut [C] = src;
            // SAFETY: fs.len() >= buf.len() (checked in `run`), so fs[lo..hi] is in bounds and
            // index-aligned with `out` (both length `sub`).
            let ftw = unsafe { fs.get_unchecked(lo..hi) };
            let mut k = 0;
            while k < sub {
                // SAFETY: k < sub == out.len() == ftw.len().
                unsafe {
                    let v = *out.get_unchecked(k) * splat_twiddle::<C>(*ftw.get_unchecked(k));
                    *out.get_unchecked_mut(k) = v;
                }
                k += 1;
            }
        }
        r += 1;
    }
}

/// The six-step decomposition of a length-`L1*L2` transform over `[C]` blocks.
///
/// `data` holds the input (`L1*L2` blocks) and `scratch` is equal-length space. **The
/// natural-order result lands in `scratch`**: the three transposes each move the data to the
/// other buffer, and the row FFTs in between work in place.
///
/// `cross_twiddles[n2*L1 + k1] == W_L^{n2*k1}` (`n2 in 0..L2`, `k1 in 0..L1`), scalar,
/// splatted per lane at execute. `sched_l1`/`tw_l1` plan a length-`L1` batched transform,
/// `sched_l2`/`tw_l2` a length-`L2` one (ordinary Stockham tables).
#[inline(always)]
pub(crate) fn run<C: ComplexVector, const U: bool>(
    data: &mut [C],
    scratch: &mut [C],
    l1: usize,
    l2: usize,
    sched_l1: &[Radix],
    tw_l1: &[Complex<RealElement<C>>],
    sched_l2: &[Radix],
    tw_l2: &[Complex<RealElement<C>>],
    cross_twiddles: &[Complex<RealElement<C>>],
    dir: Direction,
) {
    debug_assert_eq!(data.len(), l1 * l2);
    debug_assert_eq!(scratch.len(), l1 * l2);
    debug_assert!(cross_twiddles.len() >= data.len());

    // 1. transpose A (L1 x L2) -> T (L2 x L1), into `scratch`.
    transpose_blocks(data, scratch, l1, l2);

    // 2 + 3. FFT-L1 down the L2 rows of T (each row L1 contiguous blocks), fusing the cross
    // twiddle `T[n2*L1 + k1] *= W_L^{n2*k1}` into the sweep so it stays cache-resident (no separate
    // full-buffer DRAM pass). `data` is free, so it is the rows' ping-pong space.
    fft_rows::<C, U>(scratch, data, l1, sched_l1, tw_l1, Some(cross_twiddles), dir);

    // 4. transpose T (L2 x L1) -> B (L1 x L2), into `data`.
    transpose_blocks(scratch, data, l2, l1);

    // 5. FFT-L2 down the L1 rows of B (no cross twiddle here, it is fused into step 2).
    fft_rows::<C, U>(data, scratch, l2, sched_l2, tw_l2, None, dir);

    // 6. transpose B (L1 x L2) -> natural order, into `scratch`.
    transpose_blocks(data, scratch, l1, l2);
}

/// Monomorphic asm probe: the block transpose on the AVX2 backend. `cargo asm` should show
/// `vmovaps`-class block copies and **no `slice_index_fail`** (bounds-check panic calls).
#[cfg(target_arch = "x86_64")]
#[doc(hidden)]
#[inline(never)]
pub fn __asm_probe_transpose(
    src: &[Complex<thermite::Vector<<thermite::backend::x86_v3::X86V3 as thermite::simd::Simd>::f32x8>>],
    dst: &mut [Complex<thermite::Vector<<thermite::backend::x86_v3::X86V3 as thermite::simd::Simd>::f32x8>>],
    rows: usize,
    cols: usize,
) {
    #[target_feature(enable = "avx2,fma")]
    fn inner(
        src: &[Complex<thermite::Vector<<thermite::backend::x86_v3::X86V3 as thermite::simd::Simd>::f32x8>>],
        dst: &mut [Complex<thermite::Vector<<thermite::backend::x86_v3::X86V3 as thermite::simd::Simd>::f32x8>>],
        rows: usize,
        cols: usize,
    ) {
        transpose_blocks(src, dst, rows, cols);
    }
    // SAFETY: AVX2 host, probe only.
    unsafe { inner(src, dst, rows, cols) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;
    use thermite::backend::scalar::Scalar;
    use thermite::prelude::*;
    use thermite::simd::Simd;

    use crate::FftReal;
    use crate::algorithm::stockham::schedule_pow2;
    use crate::twiddles::build_stockham;

    /// The non-temporal block store (`store_streaming_block` on `Complex<V>`, the transpose's
    /// large-N write path) must round-trip: NT-store a block, `sfence`, read it back unchanged.
    /// Native AVX2 width, where the store is a real `_mm256_stream_ps` (not the plain-store
    /// default). Guards the `re`/`im` field offsets and the fence.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn store_streaming_block_roundtrip() {
        #[target_feature(enable = "avx2,fma")]
        fn inner() {
            type V = Vector<<thermite::backend::x86_v3::X86V3 as thermite::simd::Simd>::f32x8>;
            type C = Complex<V>;

            // Vec<C> is `align_of::<V>()`-aligned (32B), so every 64B slot is 32B-aligned, as
            // `_mm256_stream_ps` needs. Slot 2's `re` is at +0, `im` at +32, both aligned.
            let mut buf: Vec<C> = alloc::vec![C::from_parts(V::splat(0.0), V::splat(0.0)); 4];
            let block = C::from_parts(
                V::new([1., 2., 3., 4., 5., 6., 7., 8.]),
                V::new([-1., -2., -3., -4., -5., -6., -7., -8.]),
            );

            unsafe {
                block.store_streaming_block(buf.as_mut_ptr().add(2));
                core::arch::x86_64::_mm_sfence();
            }

            let got = buf[2];
            assert_eq!(
                got.re().into_array().as_slice(),
                block.re().into_array().as_slice(),
                "re"
            );
            assert_eq!(
                got.im().into_array().as_slice(),
                block.im().into_array().as_slice(),
                "im"
            );
            // The other slots must be untouched.
            assert_eq!(buf[1].re().into_array().as_slice(), &[0.0f32; 8], "slot 1 untouched");
        }
        // SAFETY: the test host runs the whole suite on x86_v3 (AVX2).
        unsafe { inner() }
    }

    /// Scalar-backend (LANES == 1) correctness: the six-step must match a naive DFT. At one
    /// lane each block is one complex, so this exercises the transposes / twiddle / ping-pong
    /// of the algorithm itself, independent of any SIMD width.
    #[test]
    fn sixstep_matches_naive_dft() {
        type C = Complex<Vector<<Scalar as Simd>::f32x4>>;

        for (l1, l2) in [(8usize, 8usize), (4, 16), (16, 4), (32, 8), (8, 64)] {
            let len = l1 * l2;
            for dir in [Direction::Forward, Direction::Inverse] {
                let sign = if matches!(dir, Direction::Forward) {
                    -1.0f64
                } else {
                    1.0
                };

                // Distinct deterministic input.
                let x: Vec<(f64, f64)> = (0..len)
                    .map(|n| {
                        (
                            (n as f64 * 0.13).sin() + 0.3 * (n as f64 * 0.7).cos(),
                            (n as f64 * 0.21).cos() - 0.2 * (n as f64 * 1.1).sin(),
                        )
                    })
                    .collect();

                let mut data: Vec<C> = x
                    .iter()
                    .map(|&(re, im)| C::from_parts(Vector::splat(re as f32), Vector::splat(im as f32)))
                    .collect();
                let mut scratch = data.clone();

                let s1 = schedule_pow2(l1);
                let t1 = build_stockham::<f32>(l1, &s1, dir);
                let s2 = schedule_pow2(l2);
                let t2 = build_stockham::<f32>(l2, &s2, dir);

                // W_len^{n2*k1}, n2 in 0..l2, k1 in 0..l1.
                let mut fstw = alloc::vec![Complex::<f32>::new(0.0, 0.0); len];
                for n2 in 0..l2 {
                    for k1 in 0..l1 {
                        fstw[n2 * l1 + k1] = f32::twiddle(n2 * k1, len, dir);
                    }
                }

                run::<C, true>(&mut data, &mut scratch, l1, l2, &s1, &t1, &s2, &t2, &fstw, dir);
                let out = &scratch;

                for (k, &got) in out[..len].iter().enumerate() {
                    let (mut re, mut im) = (0.0f64, 0.0);
                    for (n, &(xr, xi)) in x.iter().enumerate() {
                        let ang = sign * core::f64::consts::TAU * (n * k) as f64 / len as f64;
                        let (s, c) = ang.sin_cos();
                        re += xr * c - xi * s;
                        im += xr * s + xi * c;
                    }
                    let (gr, gi) = (got.re().extract::<0>() as f64, got.im().extract::<0>() as f64);
                    assert!(
                        (gr - re).abs() < 2e-2,
                        "L={len} {l1}x{l2} {dir:?} X{k} re: {gr} vs {re}"
                    );
                    assert!(
                        (gi - im).abs() < 2e-2,
                        "L={len} {l1}x{l2} {dir:?} X{k} im: {gi} vs {im}"
                    );
                }
            }
        }
    }
}
