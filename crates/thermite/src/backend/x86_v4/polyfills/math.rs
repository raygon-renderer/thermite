//! 512-bit float step functions (`next_up`/`next_down`). The algorithm is the
//! generic `FloatRegister` default's, with the blendv chains replaced by
//! k-mask embedded-mask ops: start from the "negative" branch, `mask_add` the
//! positive lanes, then two `mask_mov` fixups (zero and unchanged classes).
//! `is_nan` is `_CMP_UNORD_Q`, so NaN inputs classify correctly and pass
//! through.

use crate::backend::x86::avx512f::avx512bw::{_mm512_abs_epi8, _mm512_mask_sub_epi8, _mm512_movepi8_mask};
use crate::backend::x86::avx512f::*;

#[inline(always)]
pub unsafe fn _mm512_nextupps_v4(value: __m512) -> __m512 {
    unsafe {
        let bits = _mm512_castps_si512(value);
        let abs = _mm512_andnot_si512(_mm512_set1_epi32(0x8000_0000u32 as i32), bits);

        let is_nan = _mm512_cmp_ps_mask(value, value, _CMP_UNORD_Q);
        let is_infinity = _mm512_cmpeq_epi32_mask(bits, _mm512_set1_epi32(0x7F80_0000));
        let unchanged = is_nan | is_infinity;

        let is_positive = _mm512_cmpeq_epi32_mask(abs, bits);
        let is_zero = _mm512_cmpeq_epi32_mask(abs, _mm512_setzero_si512());

        let one = _mm512_set1_epi32(1);
        // negative: bits - 1. Positive lanes overwritten with bits + 1.
        let next = _mm512_sub_epi32(bits, one);
        let next = _mm512_mask_add_epi32(next, is_positive, bits, one);
        // +/-0.0 -> smallest positive subnormal.
        let next = _mm512_mask_mov_epi32(next, is_zero, one);

        _mm512_castsi512_ps(_mm512_mask_mov_epi32(next, unchanged, bits))
    }
}

#[inline(always)]
pub unsafe fn _mm512_nextdownps_v4(value: __m512) -> __m512 {
    unsafe {
        let bits = _mm512_castps_si512(value);
        let abs = _mm512_andnot_si512(_mm512_set1_epi32(0x8000_0000u32 as i32), bits);

        let is_nan = _mm512_cmp_ps_mask(value, value, _CMP_UNORD_Q);
        let is_neg_infinity = _mm512_cmpeq_epi32_mask(bits, _mm512_set1_epi32(0xFF80_0000u32 as i32));
        let unchanged = is_nan | is_neg_infinity;

        let is_positive = _mm512_cmpeq_epi32_mask(abs, bits);
        let is_zero = _mm512_cmpeq_epi32_mask(abs, _mm512_setzero_si512());

        let one = _mm512_set1_epi32(1);
        // negative: bits + 1 (magnitude grows). Positive lanes get bits - 1.
        let next = _mm512_add_epi32(bits, one);
        let next = _mm512_mask_sub_epi32(next, is_positive, bits, one);
        // +/-0.0 -> smallest negative subnormal.
        let next = _mm512_mask_mov_epi32(next, is_zero, _mm512_set1_epi32(0x8000_0001u32 as i32));

        _mm512_castsi512_ps(_mm512_mask_mov_epi32(next, unchanged, bits))
    }
}

#[inline(always)]
pub unsafe fn _mm512_nextuppd_v4(value: __m512d) -> __m512d {
    unsafe {
        let bits = _mm512_castpd_si512(value);
        let abs = _mm512_andnot_si512(_mm512_set1_epi64(0x8000_0000_0000_0000u64 as i64), bits);

        let is_nan = _mm512_cmp_pd_mask(value, value, _CMP_UNORD_Q);
        let is_infinity = _mm512_cmpeq_epi64_mask(bits, _mm512_set1_epi64(0x7FF0_0000_0000_0000));
        let unchanged = is_nan | is_infinity;

        let is_positive = _mm512_cmpeq_epi64_mask(abs, bits);
        let is_zero = _mm512_cmpeq_epi64_mask(abs, _mm512_setzero_si512());

        let one = _mm512_set1_epi64(1);
        let next = _mm512_sub_epi64(bits, one);
        let next = _mm512_mask_add_epi64(next, is_positive, bits, one);
        let next = _mm512_mask_mov_epi64(next, is_zero, one);

        _mm512_castsi512_pd(_mm512_mask_mov_epi64(next, unchanged, bits))
    }
}

#[inline(always)]
pub unsafe fn _mm512_nextdownpd_v4(value: __m512d) -> __m512d {
    unsafe {
        let bits = _mm512_castpd_si512(value);
        let abs = _mm512_andnot_si512(_mm512_set1_epi64(0x8000_0000_0000_0000u64 as i64), bits);

        let is_nan = _mm512_cmp_pd_mask(value, value, _CMP_UNORD_Q);
        let is_neg_infinity = _mm512_cmpeq_epi64_mask(bits, _mm512_set1_epi64(0xFFF0_0000_0000_0000u64 as i64));
        let unchanged = is_nan | is_neg_infinity;

        let is_positive = _mm512_cmpeq_epi64_mask(abs, bits);
        let is_zero = _mm512_cmpeq_epi64_mask(abs, _mm512_setzero_si512());

        let one = _mm512_set1_epi64(1);
        let next = _mm512_add_epi64(bits, one);
        let next = _mm512_mask_sub_epi64(next, is_positive, bits, one);
        let next = _mm512_mask_mov_epi64(next, is_zero, _mm512_set1_epi64(0x8000_0000_0000_0001u64 as i64));

        _mm512_castsi512_pd(_mm512_mask_mov_epi64(next, unchanged, bits))
    }
}

// --- 256-bit and 128-bit forms (VL) -----------------------------------------
//
// Same bodies at ymm/xmm width. The v3 blendv polyfills at these widths are
// not reused: the k-mask forms are shorter and carry the `_CMP_UNORD_Q` NaN
// classification the v3 bodies lack.

macro_rules! nextupdown_vl {
    ($($nextup:ident, $nextdown:ident: $v:ty;
       $castps_si:ident, $castsi_ps:ident, $andnot:ident, $set1:ident, $setzero:ident,
       $cmp_mask:ident, $cmpeq_mask:ident, $add:ident, $sub:ident, $mask_add:ident, $mask_sub:ident, $mask_mov:ident;
       $sign:expr, $pos_inf:expr, $neg_inf:expr, $neg_min:expr;)*) => {$(
        #[inline(always)]
        pub unsafe fn $nextup(value: $v) -> $v {
            unsafe {
                let bits = $castps_si(value);
                let abs = $andnot($set1($sign), bits);

                let is_nan = $cmp_mask(value, value, _CMP_UNORD_Q);
                let is_infinity = $cmpeq_mask(bits, $set1($pos_inf));
                let unchanged = is_nan | is_infinity;

                let is_positive = $cmpeq_mask(abs, bits);
                let is_zero = $cmpeq_mask(abs, $setzero());

                let one = $set1(1);
                let next = $sub(bits, one);
                let next = $mask_add(next, is_positive, bits, one);
                let next = $mask_mov(next, is_zero, one);

                $castsi_ps($mask_mov(next, unchanged, bits))
            }
        }

        #[inline(always)]
        pub unsafe fn $nextdown(value: $v) -> $v {
            unsafe {
                let bits = $castps_si(value);
                let abs = $andnot($set1($sign), bits);

                let is_nan = $cmp_mask(value, value, _CMP_UNORD_Q);
                let is_neg_infinity = $cmpeq_mask(bits, $set1($neg_inf));
                let unchanged = is_nan | is_neg_infinity;

                let is_positive = $cmpeq_mask(abs, bits);
                let is_zero = $cmpeq_mask(abs, $setzero());

                let one = $set1(1);
                let next = $add(bits, one);
                let next = $mask_sub(next, is_positive, bits, one);
                let next = $mask_mov(next, is_zero, $set1($neg_min));

                $castsi_ps($mask_mov(next, unchanged, bits))
            }
        }
    )*};
}

nextupdown_vl! {
    _mm256_nextupps_v4, _mm256_nextdownps_v4: __m256;
        _mm256_castps_si256, _mm256_castsi256_ps, _mm256_andnot_si256, _mm256_set1_epi32, _mm256_setzero_si256,
        _mm256_cmp_ps_mask, _mm256_cmpeq_epi32_mask, _mm256_add_epi32, _mm256_sub_epi32, _mm256_mask_add_epi32, _mm256_mask_sub_epi32, _mm256_mask_mov_epi32;
        0x8000_0000u32 as i32, 0x7F80_0000, 0xFF80_0000u32 as i32, 0x8000_0001u32 as i32;
    _mm256_nextuppd_v4, _mm256_nextdownpd_v4: __m256d;
        _mm256_castpd_si256, _mm256_castsi256_pd, _mm256_andnot_si256, _mm256_set1_epi64x, _mm256_setzero_si256,
        _mm256_cmp_pd_mask, _mm256_cmpeq_epi64_mask, _mm256_add_epi64, _mm256_sub_epi64, _mm256_mask_add_epi64, _mm256_mask_sub_epi64, _mm256_mask_mov_epi64;
        0x8000_0000_0000_0000u64 as i64, 0x7FF0_0000_0000_0000, 0xFFF0_0000_0000_0000u64 as i64, 0x8000_0000_0000_0001u64 as i64;
    _mm_nextupps_v4, _mm_nextdownps_v4: __m128;
        _mm_castps_si128, _mm_castsi128_ps, _mm_andnot_si128, _mm_set1_epi32, _mm_setzero_si128,
        _mm_cmp_ps_mask, _mm_cmpeq_epi32_mask, _mm_add_epi32, _mm_sub_epi32, _mm_mask_add_epi32, _mm_mask_sub_epi32, _mm_mask_mov_epi32;
        0x8000_0000u32 as i32, 0x7F80_0000, 0xFF80_0000u32 as i32, 0x8000_0001u32 as i32;
    _mm_nextuppd_v4, _mm_nextdownpd_v4: __m128d;
        _mm_castpd_si128, _mm_castsi128_pd, _mm_andnot_si128, _mm_set1_epi64x, _mm_setzero_si128,
        _mm_cmp_pd_mask, _mm_cmpeq_epi64_mask, _mm_add_epi64, _mm_sub_epi64, _mm_mask_add_epi64, _mm_mask_sub_epi64, _mm_mask_mov_epi64;
        0x8000_0000_0000_0000u64 as i64, 0x7FF0_0000_0000_0000, 0xFFF0_0000_0000_0000u64 as i64, 0x8000_0000_0000_0001u64 as i64;
}

// --- 8-bit unsigned division by reciprocal -----------------------------------
//
// `trunc((a + 0.5) * rcp14(b))`, exact by the `_mm_div_epu8x_v1` argument with
// the tighter `2^-14` bound. `vpmovdb` truncates the dwords straight to bytes,
// so no packs are needed. `rcp(0)`'s `0x80000000` truncates to 0 (`x / 0 == 0`).

macro_rules! div_epu8_chunk_v4 {
    ($a:expr, $b:expr, $half:expr) => {
        _mm512_cvtepi32_epi8(_mm512_cvttps_epi32(_mm512_mul_ps(
            _mm512_add_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32($a)), $half),
            _mm512_rcp14_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32($b))),
        )))
    };
}

/// 16 `u8` lanes in one 16-wide `f32` chunk.
#[inline(always)]
pub unsafe fn _mm_div_epu8x_v4(a: __m128i, b: __m128i) -> __m128i {
    unsafe { div_epu8_chunk_v4!(a, b, _mm512_set1_ps(0.5)) }
}

/// 32 `u8` lanes as two 16-wide `f32` chunks.
#[inline(always)]
pub unsafe fn _mm256_div_epu8x_v4(a: __m256i, b: __m256i) -> __m256i {
    unsafe {
        let half = _mm512_set1_ps(0.5);
        let lo = div_epu8_chunk_v4!(_mm256_castsi256_si128(a), _mm256_castsi256_si128(b), half);
        let hi = div_epu8_chunk_v4!(_mm256_extracti128_si256::<1>(a), _mm256_extracti128_si256::<1>(b), half);
        _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi)
    }
}

/// 64 `u8` lanes as four 16-wide `f32` chunks.
#[inline(always)]
pub unsafe fn _mm512_div_epu8x_v4(a: __m512i, b: __m512i) -> __m512i {
    unsafe {
        let half = _mm512_set1_ps(0.5);
        let q0 = div_epu8_chunk_v4!(_mm512_castsi512_si128(a), _mm512_castsi512_si128(b), half);
        let q1 = div_epu8_chunk_v4!(
            _mm512_extracti32x4_epi32::<1>(a),
            _mm512_extracti32x4_epi32::<1>(b),
            half
        );
        let q2 = div_epu8_chunk_v4!(
            _mm512_extracti32x4_epi32::<2>(a),
            _mm512_extracti32x4_epi32::<2>(b),
            half
        );
        let q3 = div_epu8_chunk_v4!(
            _mm512_extracti32x4_epi32::<3>(a),
            _mm512_extracti32x4_epi32::<3>(b),
            half
        );
        let q = _mm512_inserti32x4::<1>(_mm512_castsi128_si512(q0), q1);
        let q = _mm512_inserti32x4::<2>(q, q2);
        _mm512_inserti32x4::<3>(q, q3)
    }
}

// --- 8-bit signed division by reciprocal -------------------------------------
//
// `trunc((a + copysign(0.5, a)) * rcp14(b))`: truncation is sign-symmetric, and
// the offset follows the dividend's sign while `b`'s sign rides in `rcp14(b)`, so
// the `_mm_div_epu8x_v1` argument holds on magnitudes: `128.5 * 2^-14 < 0.5`.
// `MIN / -1` gives 128, which `vpmovdb` truncates to `0x80`, the wrapped `MIN`. A
// zero divisor's `0x80000000` truncates to 0 (`x / 0 == 0`).

macro_rules! div_epi8_chunk_v4 {
    ($a:expr, $b:expr) => {{
        let fa = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32($a));
        // (fa & -0.0) | 0.5
        let off = _mm512_ternarylogic_epi32::<{ crate::ternlog_imm!(A & B | C) }>(
            _mm512_castps_si512(fa),
            _mm512_set1_epi32(i32::MIN),
            _mm512_set1_epi32(0x3F00_0000),
        );
        _mm512_cvtepi32_epi8(_mm512_cvttps_epi32(_mm512_mul_ps(
            _mm512_add_ps(fa, _mm512_castsi512_ps(off)),
            _mm512_rcp14_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32($b))),
        )))
    }};
}

/// 16 `i8` lanes in one 16-wide `f32` chunk.
#[inline(always)]
pub unsafe fn _mm_div_epi8x_v4(a: __m128i, b: __m128i) -> __m128i {
    unsafe { div_epi8_chunk_v4!(a, b) }
}

/// 32 `i8` lanes as two 16-wide `f32` chunks.
#[inline(always)]
pub unsafe fn _mm256_div_epi8x_v4(a: __m256i, b: __m256i) -> __m256i {
    unsafe {
        let lo = div_epi8_chunk_v4!(_mm256_castsi256_si128(a), _mm256_castsi256_si128(b));
        let hi = div_epi8_chunk_v4!(_mm256_extracti128_si256::<1>(a), _mm256_extracti128_si256::<1>(b));
        _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi)
    }
}

/// 64 `i8` lanes on magnitudes, bytes split by position in each dword as in
/// `_mm_div_epu8x_v1` (no widening shuffles): byte `k` is the value times
/// `2^8k`, with the offset scaled to match, and `128.5 * 2^-14 < 0.5`. The sign is
/// restored by an opmask negate where `a ^ b < 0`. `vpabsb` maps `-128` to `0x80`, so
/// `MIN / -1` keeps `0x80`, the wrapped `MIN`. A zero divisor's `0x80000000` keeps
/// 0 in its byte (`x / 0 == 0`).
#[inline(always)]
pub unsafe fn _mm512_div_epi8x_v4(a: __m512i, b: __m512i) -> __m512i {
    unsafe {
        let (ma, mb) = (_mm512_abs_epi8(a), _mm512_abs_epi8(b));
        let m0 = _mm512_set1_epi32(0xFF);
        let m1 = _mm512_set1_epi32(0xFF00);
        let m2 = _mm512_set1_epi32(0xFF_0000);
        let half = _mm512_set1_ps(0.5);
        macro_rules! chunk {
            ($a:expr, $b:expr, $half:expr) => {
                _mm512_cvttps_epi32(_mm512_mul_ps(
                    _mm512_add_ps(_mm512_cvtepi32_ps($a), $half),
                    _mm512_rcp14_ps(_mm512_cvtepi32_ps($b)),
                ))
            };
        }

        let q0 = chunk!(_mm512_and_si512(ma, m0), _mm512_and_si512(mb, m0), half);
        let q1 = chunk!(
            _mm512_and_si512(ma, m1),
            _mm512_and_si512(mb, m1),
            _mm512_set1_ps(128.0)
        );
        let q2 = chunk!(
            _mm512_and_si512(ma, m2),
            _mm512_and_si512(mb, m2),
            _mm512_set1_ps(32768.0)
        );
        let q3 = chunk!(_mm512_srli_epi32::<24>(ma), _mm512_srli_epi32::<24>(mb), half);
        let q = _mm512_or_si512(
            _mm512_or_si512(_mm512_and_si512(q0, m0), _mm512_slli_epi32::<8>(q1)),
            _mm512_or_si512(_mm512_slli_epi32::<16>(q2), _mm512_slli_epi32::<24>(q3)),
        );
        let neg = _mm512_movepi8_mask(_mm512_xor_si512(a, b));
        _mm512_mask_sub_epi8(q, neg, _mm512_setzero_si512(), q)
    }
}

// --- 16-bit integer division through f32 -------------------------------------
//
// Exact for every pair: a non-integer quotient is at least `1 / |b|` from an
// integer, and one f32 rounding moves it at most `2^-7 / |b|`. The low half of
// each dword quotient is the result: signed `MIN / -1` (`32768`) keeps `0x8000`,
// the wrapped `MIN`, and a zero divisor's `0x80000000` keeps 0 (`x / 0 == 0`).
// The 16-lane registers use `_mm256_div_ep{i,u}16x_v3`.

/// 32 `i16` lanes as even and odd halves, as `_mm_div_epi16x_v1`: `x << 16` and
/// `x & 0xFFFF0000` are both the value times `2^16`, and the scale cancels.
#[inline(always)]
pub unsafe fn _mm512_div_epi16x_v4(a: __m512i, b: __m512i) -> __m512i {
    unsafe {
        let hi = _mm512_set1_epi32(0xFFFF_0000u32 as i32);
        let even = _mm512_cvttps_epi32(_mm512_div_ps(
            _mm512_cvtepi32_ps(_mm512_slli_epi32::<16>(a)),
            _mm512_cvtepi32_ps(_mm512_slli_epi32::<16>(b)),
        ));
        let odd = _mm512_cvttps_epi32(_mm512_div_ps(
            _mm512_cvtepi32_ps(_mm512_and_si512(a, hi)),
            _mm512_cvtepi32_ps(_mm512_and_si512(b, hi)),
        ));
        // hi ? (odd << 16) : even
        _mm512_ternarylogic_epi32::<{ crate::ternlog_imm!(A & B | !A & C) }>(hi, _mm512_slli_epi32::<16>(odd), even)
    }
}

/// 32 `u16` lanes as even (`x & 0xFFFF`) and odd (`x >> 16`) halves.
#[inline(always)]
pub unsafe fn _mm512_div_epu16x_v4(a: __m512i, b: __m512i) -> __m512i {
    unsafe {
        let lo = _mm512_set1_epi32(0xFFFF);
        let even = _mm512_cvttps_epi32(_mm512_div_ps(
            _mm512_cvtepi32_ps(_mm512_and_si512(a, lo)),
            _mm512_cvtepi32_ps(_mm512_and_si512(b, lo)),
        ));
        let odd = _mm512_cvttps_epi32(_mm512_div_ps(
            _mm512_cvtepi32_ps(_mm512_srli_epi32::<16>(a)),
            _mm512_cvtepi32_ps(_mm512_srli_epi32::<16>(b)),
        ));
        // lo ? even : (odd << 16)
        _mm512_ternarylogic_epi32::<{ crate::ternlog_imm!(A & B | !A & C) }>(lo, even, _mm512_slli_epi32::<16>(odd))
    }
}

/// 8 `i16` lanes widened into one `vdivps ymm`, narrowed by the truncating `vpmovdw`.
#[inline(always)]
pub unsafe fn _mm_div_epi16x_v4(a: __m128i, b: __m128i) -> __m128i {
    unsafe {
        _mm256_cvtepi32_epi16(_mm256_cvttps_epi32(_mm256_div_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(a)),
            _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(b)),
        )))
    }
}

/// 8 `u16` lanes widened into one `vdivps ymm`, narrowed by the truncating `vpmovdw`.
#[inline(always)]
pub unsafe fn _mm_div_epu16x_v4(a: __m128i, b: __m128i) -> __m128i {
    unsafe {
        _mm256_cvtepi32_epi16(_mm256_cvttps_epi32(_mm256_div_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(a)),
            _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(b)),
        )))
    }
}

// --- 32-bit integer division through f64 -------------------------------------
//
// Exact for every pair: a non-integer quotient is at least `1 / |b|` from an
// integer, and one f64 rounding moves it at most `2^-20 / |b|`. AVX-512 converts
// unsigned dwords directly, so neither signedness needs a bias. Signed `MIN / -1`
// (`2^31`) converts to `0x80000000`, the wrapped `MIN`. A zero divisor's infinity
// or NaN converts to an indefinite value, and the opmask zeroes those lanes
// (`x / 0 == 0`).

macro_rules! div_epi32_v4 {
    ($($name:ident, $cvt_in:ident, $cvt_out:ident;)*) => {$(
        /// 16 lanes as two 8-lane `vdivpd zmm`.
        #[inline(always)]
        pub unsafe fn $name(a: __m512i, b: __m512i) -> __m512i {
            unsafe {
                let lo = $cvt_out(_mm512_div_pd(
                    $cvt_in(_mm512_castsi512_si256(a)),
                    $cvt_in(_mm512_castsi512_si256(b)),
                ));
                let hi = $cvt_out(_mm512_div_pd(
                    $cvt_in(_mm512_extracti64x4_epi64::<1>(a)),
                    $cvt_in(_mm512_extracti64x4_epi64::<1>(b)),
                ));
                let q = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi);
                _mm512_maskz_mov_epi32(_mm512_test_epi32_mask(b, b), q)
            }
        }
    )*};
}

div_epi32_v4! {
    _mm512_div_epi32x_v4, _mm512_cvtepi32_pd, _mm512_cvttpd_epi32;
    _mm512_div_epu32x_v4, _mm512_cvtepu32_pd, _mm512_cvttpd_epu32;
}

/// 8 `i32` lanes in one `vdivpd zmm`.
#[inline(always)]
pub unsafe fn _mm256_div_epi32x_v4(a: __m256i, b: __m256i) -> __m256i {
    unsafe {
        let q = _mm512_cvttpd_epi32(_mm512_div_pd(_mm512_cvtepi32_pd(a), _mm512_cvtepi32_pd(b)));
        _mm256_maskz_mov_epi32(_mm256_test_epi32_mask(b, b), q)
    }
}

/// 8 `u32` lanes in one `vdivpd zmm`.
#[inline(always)]
pub unsafe fn _mm256_div_epu32x_v4(a: __m256i, b: __m256i) -> __m256i {
    unsafe {
        let q = _mm512_cvttpd_epu32(_mm512_div_pd(_mm512_cvtepu32_pd(a), _mm512_cvtepu32_pd(b)));
        _mm256_maskz_mov_epi32(_mm256_test_epi32_mask(b, b), q)
    }
}

/// 4 `i32` lanes in one `vdivpd ymm`.
#[inline(always)]
pub unsafe fn _mm_div_epi32x_v4(a: __m128i, b: __m128i) -> __m128i {
    unsafe {
        let q = _mm256_cvttpd_epi32(_mm256_div_pd(_mm256_cvtepi32_pd(a), _mm256_cvtepi32_pd(b)));
        _mm_maskz_mov_epi32(_mm_test_epi32_mask(b, b), q)
    }
}

/// 4 `u32` lanes in one `vdivpd ymm`.
#[inline(always)]
pub unsafe fn _mm_div_epu32x_v4(a: __m128i, b: __m128i) -> __m128i {
    unsafe {
        let q = _mm256_cvttpd_epu32(_mm256_div_pd(_mm256_cvtepu32_pd(a), _mm256_cvtepu32_pd(b)));
        _mm_maskz_mov_epi32(_mm_test_epi32_mask(b, b), q)
    }
}
