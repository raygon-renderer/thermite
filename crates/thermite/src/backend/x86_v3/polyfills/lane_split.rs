//! Power-of-two `(N, 1)` (de)interleave for 256-bit integer registers with 8-, 16- or
//! 32-bit elements, by splitting into independent 128-bit problems.
//!
//! The staged radix-2 engine crosses the 128-bit halves in every round. A cheaper
//! route crosses them once. With `E` elements per 128-bit half, number the halves of
//! the inputs `h[m]` (`m = 2 * reg + half`). For `N <= E`, output stream `s` takes its
//! low half from `h[0..N]` and its high half from `h[N..2N]`, so one
//! `vperm2i128` round builds `A[m] = [h[m], h[m + N]]` (registers `m / 2` and
//! `m / 2 + N / 2`). Each 128-bit half of the `A`s is then an independent `N`-way
//! problem: one `pshufb` per register gathers each stream's `G = E / N` elements into
//! a contiguous unit, and an `N x N` transpose of those units (plain in-lane unpacks)
//! finishes it. For `N == 2 * E` the same `vperm2i128` round splits the problem into
//! two independent `E x E` transposes, one per source half.
//!
//! Cost: `N` permutes, `N` byte shuffles when `G > 1`, `N * log2(min(N, E))` unpacks.
//! Interleave runs the inverse: for `N <= E`, `log2(N)` in-lane perfect-shuffle rounds
//! (element-granular unpacks, no byte shuffle), for `N == 2 * E` the same transposes
//! (self-inverse), then the same `vperm2i128` round (also self-inverse).

use super::*;

/// Whether [`lane_split_radix_si`] handles `(n, 1)` for `elem_bytes`-wide elements.
pub const fn lane_split_viable(n: usize, elem_bytes: usize) -> bool {
    if elem_bytes == 0 || elem_bytes > 4 || !elem_bytes.is_power_of_two() {
        return false;
    }
    let e = 16 / elem_bytes;
    n.is_power_of_two() && n >= 4 && (n <= e || n == 2 * e)
}

/// Registers per transpose block: the whole input for `N <= E`, else one per half.
#[inline(always)]
const fn block_regs(n: usize, elem_bytes: usize) -> usize {
    let e = 16 / elem_bytes;
    if n <= e { n } else { e }
}

/// Buffer slot of `[reg i half L, reg i + N/2 half L]` after the permute round.
#[inline(always)]
const fn split_slot(n: usize, elem_bytes: usize, i: usize, half: usize) -> usize {
    if n <= 16 / elem_bytes {
        2 * i + half
    } else {
        half * (n / 2) + i
    }
}

/// In-lane `pshufb` control gathering each of `n` streams' `G = E / n` elements into
/// one unit: slot `s * G + u` takes element `s + n * u`. Repeated for four 128-bit
/// lanes (256-bit callers read the first 32 bytes).
pub(crate) const fn group_mask(n: usize, elem_bytes: usize) -> [u8; 64] {
    let mut m = [0u8; 64];
    // Also evaluated for shapes the engine never runs (pruned `if const` arms).
    if elem_bytes == 0 || elem_bytes > 16 || n == 0 || n > 16 / elem_bytes {
        return m;
    }
    let g = 16 / elem_bytes / n;
    let mut p = 0;
    while p < 16 {
        let d = p / elem_bytes;
        let src = (d / g) + n * (d % g);
        let byte = (src * elem_bytes + p % elem_bytes) as u8;
        let mut l = 0;
        while l < 4 {
            m[p + 16 * l] = byte;
            l += 1;
        }
        p += 1;
    }
    m
}

#[inline(always)]
unsafe fn unpack_lane(unit_bytes: usize, a: __m256i, b: __m256i) -> (__m256i, __m256i) {
    match unit_bytes {
        1 => (_mm256_unpacklo_epi8(a, b), _mm256_unpackhi_epi8(a, b)),
        2 => (_mm256_unpacklo_epi16(a, b), _mm256_unpackhi_epi16(a, b)),
        4 => (_mm256_unpacklo_epi32(a, b), _mm256_unpackhi_epi32(a, b)),
        _ => (_mm256_unpacklo_epi64(a, b), _mm256_unpackhi_epi64(a, b)),
    }
}

/// In-lane transposes over consecutive blocks of `bs` registers, each a `bs x bs`
/// grid of `16 / bs`-byte units per 128-bit half. Round `r` pairs registers `d = 2^r`
/// apart and doubles the unit, and the result lands in natural order. Self-inverse.
#[inline(always)]
unsafe fn lane_transpose<const N: usize>(buf: &mut [__m256i; N], bs: usize) {
    macro_rules! round {
        ($r:literal) => {
            if (1usize << $r) < bs {
                let d = 1usize << $r;
                let unit = (16 / bs) << $r;
                let tmp = *buf;
                crate::__unroll_small!(const for k < (N / 2) {
                    let base = (k / d) * 2 * d;
                    let i = k % d;
                    // SAFETY: base + 2d <= N (blocks of `bs` registers tile `N`).
                    unsafe {
                        let (lo, hi) = unpack_lane(unit, *tmp.get_unchecked(base + i), *tmp.get_unchecked(base + i + d));
                        *buf.get_unchecked_mut(base + 2 * i) = lo;
                        *buf.get_unchecked_mut(base + 2 * i + 1) = hi;
                    }
                });
            }
        };
    }
    round!(0);
    round!(1);
    round!(2);
    round!(3);
}

/// In-lane `N`-way interleave for `N <= E`: `log2(N)` perfect-shuffle rounds, each
/// pairing registers `N / 2` apart at element granularity. Undoes the `pshufb` and the
/// transpose of the deinterleave direction together, with no byte shuffle (LLVM merges a
/// trailing `pshufb` into the unpacks as `pshufb` pairs plus blends).
#[inline(always)]
unsafe fn lane_shuffle<const N: usize>(buf: &mut [__m256i; N], elem_bytes: usize) {
    macro_rules! round {
        ($r:literal) => {
            if (1usize << $r) < N {
                let tmp = *buf;
                crate::__unroll_small!(const for i < (N / 2) {
                    // SAFETY: i + N/2 < N and 2i + 1 < N.
                    unsafe {
                        let (lo, hi) = unpack_lane(elem_bytes, *tmp.get_unchecked(i), *tmp.get_unchecked(i + N / 2));
                        *buf.get_unchecked_mut(2 * i) = lo;
                        *buf.get_unchecked_mut(2 * i + 1) = hi;
                    }
                });
            }
        };
    }
    round!(0);
    round!(1);
    round!(2);
    round!(3);
}

/// `(de)interleave_radix_by::<N, 1>` for a 256-bit register of `EB`-byte elements.
/// `DEINT` picks the direction. Caller guarantees [`lane_split_viable`]`(N, EB)`.
#[inline(always)]
pub unsafe fn lane_split_radix_si<const N: usize, const EB: usize, const DEINT: bool>(
    inputs: [__m256i; N],
) -> [__m256i; N] {
    debug_assert!(lane_split_viable(N, EB));
    let bs = block_regs(N, EB);
    let grouped = N < 16 / EB;
    let mut buf = inputs;

    if const { DEINT } {
        crate::__unroll_small!(const for i < (N / 2) {
            // SAFETY: i + N/2 < N and both slots are < N.
            unsafe {
                let (a, b) = (*inputs.get_unchecked(i), *inputs.get_unchecked(i + N / 2));
                *buf.get_unchecked_mut(split_slot(N, EB, i, 0)) = _mm256_permute2x128_si256::<0x20>(a, b);
                *buf.get_unchecked_mut(split_slot(N, EB, i, 1)) = _mm256_permute2x128_si256::<0x31>(a, b);
            }
        });
        if grouped {
            let m = const { group_mask(N, EB) };
            let m = _mm256_loadu_si256(m.as_ptr() as *const __m256i);
            crate::__unroll_small!(const for i < N { buf[i] = _mm256_shuffle_epi8(buf[i], m); });
        }
        lane_transpose::<N>(&mut buf, bs);
        buf
    } else {
        if N * EB <= 16 {
            lane_shuffle::<N>(&mut buf, EB);
        } else {
            lane_transpose::<N>(&mut buf, bs);
        }
        let mut out = buf;
        crate::__unroll_small!(const for i < (N / 2) {
            // SAFETY: as above.
            unsafe {
                let a = *buf.get_unchecked(split_slot(N, EB, i, 0));
                let b = *buf.get_unchecked(split_slot(N, EB, i, 1));
                *out.get_unchecked_mut(i) = _mm256_permute2x128_si256::<0x20>(a, b);
                *out.get_unchecked_mut(i + N / 2) = _mm256_permute2x128_si256::<0x31>(a, b);
            }
        });
        out
    }
}

/// [`lane_split_radix_si`] for `f32` registers (free casts both ways).
#[inline(always)]
pub unsafe fn lane_split_radix_ps<const N: usize, const DEINT: bool>(inputs: [__m256; N]) -> [__m256; N] {
    let mut si = [_mm256_setzero_si256(); N];
    crate::__unroll_small!(const for k < N { si[k] = _mm256_castps_si256(inputs[k]); });
    let si = lane_split_radix_si::<N, 4, DEINT>(si);
    let mut out = inputs;
    crate::__unroll_small!(const for k < N { out[k] = _mm256_castsi256_ps(si[k]); });
    out
}
