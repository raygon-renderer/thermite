//! Power-of-two `(N, 1)` (de)interleave for 512-bit integer registers with 8-, 16- or
//! 32-bit elements, `4 <= N <= E` (`E` elements per 128-bit lane): the four-lane form
//! of `x86_v3::polyfills::lane_split`.
//!
//! Number the 128-bit lanes of the inputs `h[m]` (`m = 4 * reg + lane`). Output stream
//! `s` takes its lane `l` from `h[l * N .. (l + 1) * N]`, so `A[m] = [h[m], h[m + N],
//! h[m + 2N], h[m + 3N]]` makes every 128-bit lane an independent `N`-way problem. The
//! `A`s are 4x4 lane transposes of the register quadruples `{i, i + N/4, i + N/2,
//! i + 3N/4}` (8 `vshufi64x2` per quadruple). Each lane then takes the same `pshufb`
//! grouping and in-lane unpack transpose as the 256-bit engine, and interleave runs the
//! in-lane perfect-shuffle rounds and the same (self-inverse) lane transposes.

#![allow(unsafe_op_in_unsafe_fn)]

use crate::backend::x86::avx512f::avx512bw::*;
use crate::backend::x86::avx512f::*;
use crate::backend::x86_v3::polyfills::lane_split::group_mask;

/// Whether [`lane_split_radix_si512`] handles `(n, 1)` for `elem_bytes`-wide elements.
pub const fn lane_split_viable512(n: usize, elem_bytes: usize) -> bool {
    if elem_bytes == 0 || elem_bytes > 4 || !elem_bytes.is_power_of_two() {
        return false;
    }
    n.is_power_of_two() && n >= 4 && n <= 16 / elem_bytes
}

/// The shapes where the 256-bit engine (`x86_v3::polyfills::lane_split`) beats what
/// LLVM makes of the default under AVX-512: with `vpermt2w`/`vpmovdw` available, the
/// 16-bit default is already as short below the square `(16, 1)`, and the 8-bit
/// square `(32, 1)` spills.
pub const fn lane_split_viable_v4(n: usize, elem_bytes: usize) -> bool {
    match elem_bytes {
        1 => n.is_power_of_two() && n >= 4 && n <= 16,
        2 => n == 16,
        _ => false,
    }
}

#[inline(always)]
unsafe fn unpack_lane512(unit_bytes: usize, a: __m512i, b: __m512i) -> (__m512i, __m512i) {
    match unit_bytes {
        1 => (_mm512_unpacklo_epi8(a, b), _mm512_unpackhi_epi8(a, b)),
        2 => (_mm512_unpacklo_epi16(a, b), _mm512_unpackhi_epi16(a, b)),
        4 => (_mm512_unpacklo_epi32(a, b), _mm512_unpackhi_epi32(a, b)),
        _ => (_mm512_unpacklo_epi64(a, b), _mm512_unpackhi_epi64(a, b)),
    }
}

/// 4x4 transpose of 128-bit lanes: `y[L]` lane `l` = `x[l]` lane `L`. Self-inverse.
#[inline(always)]
unsafe fn lane_transpose4(x: [__m512i; 4]) -> [__m512i; 4] {
    let t0 = _mm512_shuffle_i64x2::<0x44>(x[0], x[1]);
    let t1 = _mm512_shuffle_i64x2::<0xEE>(x[0], x[1]);
    let t2 = _mm512_shuffle_i64x2::<0x44>(x[2], x[3]);
    let t3 = _mm512_shuffle_i64x2::<0xEE>(x[2], x[3]);
    [
        _mm512_shuffle_i64x2::<0x88>(t0, t2),
        _mm512_shuffle_i64x2::<0xDD>(t0, t2),
        _mm512_shuffle_i64x2::<0x88>(t1, t3),
        _mm512_shuffle_i64x2::<0xDD>(t1, t3),
    ]
}

/// `(de)interleave_radix_by::<N, 1>` for a 512-bit register of `EB`-byte elements.
/// `DEINT` picks the direction. Caller guarantees [`lane_split_viable512`]`(N, EB)`.
#[inline(always)]
pub unsafe fn lane_split_radix_si512<const N: usize, const EB: usize, const DEINT: bool>(
    inputs: [__m512i; N],
) -> [__m512i; N] {
    debug_assert!(lane_split_viable512(N, EB));
    let q = N / 4;
    let mut buf = inputs;

    if const { DEINT } {
        crate::__unroll_small!(const for i < (N / 4) {
            // SAFETY: i + 3q < N and 4i + 3 < N.
            unsafe {
                let y = lane_transpose4([
                    *inputs.get_unchecked(i),
                    *inputs.get_unchecked(i + q),
                    *inputs.get_unchecked(i + 2 * q),
                    *inputs.get_unchecked(i + 3 * q),
                ]);
                *buf.get_unchecked_mut(4 * i) = y[0];
                *buf.get_unchecked_mut(4 * i + 1) = y[1];
                *buf.get_unchecked_mut(4 * i + 2) = y[2];
                *buf.get_unchecked_mut(4 * i + 3) = y[3];
            }
        });
        if N < 16 / EB {
            let m = const { group_mask(N, EB) };
            let m = _mm512_loadu_si512(m.as_ptr() as *const _);
            crate::__unroll_small!(const for i < N { buf[i] = _mm512_shuffle_epi8(buf[i], m); });
        }
        // In-lane N x N transpose of `16 / N`-byte units, unit doubling per round.
        macro_rules! round {
            ($r:literal) => {
                if (1usize << $r) < N {
                    let d = 1usize << $r;
                    let unit = (16 / N) << $r;
                    let tmp = buf;
                    crate::__unroll_small!(const for k < (N / 2) {
                        let base = (k / d) * 2 * d;
                        let i = k % d;
                        // SAFETY: base + 2d <= N.
                        unsafe {
                            let (lo, hi) =
                                unpack_lane512(unit, *tmp.get_unchecked(base + i), *tmp.get_unchecked(base + i + d));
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
        buf
    } else {
        // In-lane perfect-shuffle rounds at element granularity.
        macro_rules! round {
            ($r:literal) => {
                if (1usize << $r) < N {
                    let tmp = buf;
                    crate::__unroll_small!(const for i < (N / 2) {
                        // SAFETY: i + N/2 < N and 2i + 1 < N.
                        unsafe {
                            let (lo, hi) = unpack_lane512(EB, *tmp.get_unchecked(i), *tmp.get_unchecked(i + N / 2));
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
        let mut out = buf;
        crate::__unroll_small!(const for i < (N / 4) {
            // SAFETY: as above.
            unsafe {
                let y = lane_transpose4([
                    *buf.get_unchecked(4 * i),
                    *buf.get_unchecked(4 * i + 1),
                    *buf.get_unchecked(4 * i + 2),
                    *buf.get_unchecked(4 * i + 3),
                ]);
                *out.get_unchecked_mut(i) = y[0];
                *out.get_unchecked_mut(i + q) = y[1];
                *out.get_unchecked_mut(i + 2 * q) = y[2];
                *out.get_unchecked_mut(i + 3 * q) = y[3];
            }
        });
        out
    }
}
