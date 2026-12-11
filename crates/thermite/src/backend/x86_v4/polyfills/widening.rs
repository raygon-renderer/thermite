//! Widening multiply on 512-bit registers, AVX-512F/BW (see the x86-v1 module for the
//! layouts). Same shapes as the AVX2 forms. The lane-ordered `u16` fixup regroups four
//! 128-bit blocks, so it takes `vpermt2q` instead of `vperm2i128`.

#![allow(unsafe_op_in_unsafe_fn)]

use crate::backend::x86::avx512f::avx512bw::*;
use crate::backend::x86::avx512f::*;

#[inline(always)]
unsafe fn lo256(a: __m512i) -> __m256i {
    _mm512_castsi512_si256(a)
}

#[inline(always)]
unsafe fn hi256(a: __m512i) -> __m256i {
    _mm512_extracti64x4_epi64::<1>(a)
}

#[inline(always)]
pub unsafe fn _mm512_wmul_evenodd_epu32x_v4(a: __m512i, b: __m512i) -> (__m512i, __m512i) {
    (
        _mm512_mul_epu32(a, b),
        _mm512_mul_epu32(_mm512_srli_epi64::<32>(a), _mm512_srli_epi64::<32>(b)),
    )
}

#[inline(always)]
pub unsafe fn _mm512_wmul_lohi_epu32x_v4(a: __m512i, b: __m512i) -> (__m512i, __m512i) {
    (
        _mm512_mul_epu32(_mm512_cvtepu32_epi64(lo256(a)), _mm512_cvtepu32_epi64(lo256(b))),
        _mm512_mul_epu32(_mm512_cvtepu32_epi64(hi256(a)), _mm512_cvtepu32_epi64(hi256(b))),
    )
}

#[inline(always)]
pub unsafe fn _mm512_wmul_evenodd_epi32x_v4(a: __m512i, b: __m512i) -> (__m512i, __m512i) {
    (
        _mm512_mul_epi32(a, b),
        _mm512_mul_epi32(_mm512_srli_epi64::<32>(a), _mm512_srli_epi64::<32>(b)),
    )
}

#[inline(always)]
pub unsafe fn _mm512_wmul_lohi_epi32x_v4(a: __m512i, b: __m512i) -> (__m512i, __m512i) {
    (
        _mm512_mul_epi32(_mm512_cvtepu32_epi64(lo256(a)), _mm512_cvtepu32_epi64(lo256(b))),
        _mm512_mul_epi32(_mm512_cvtepu32_epi64(hi256(a)), _mm512_cvtepu32_epi64(hi256(b))),
    )
}

/// Lane-preserving `mul_low_halves` on `i32` lanes (see the x86-v1 module).
#[inline(always)]
pub unsafe fn _mm512_mul_low_halves_epi32x_v4(a: __m512i, b: __m512i) -> __m512i {
    _mm512_madd_epi16(a, _mm512_and_si512(b, _mm512_set1_epi32(0xffff)))
}

#[inline(always)]
pub unsafe fn _mm512_mul_low_halves_epu32x_v4(a: __m512i, b: __m512i) -> __m512i {
    let low = _mm512_set1_epi32(0xffff);
    _mm512_mullo_epi32(_mm512_and_si512(a, low), _mm512_and_si512(b, low))
}

#[inline(always)]
pub unsafe fn _mm512_mul_low_halves_epu16x_v4(a: __m512i, b: __m512i) -> __m512i {
    let low = _mm512_set1_epi16(0xff);
    _mm512_mullo_epi16(_mm512_and_si512(a, low), _mm512_and_si512(b, low))
}

#[inline(always)]
pub unsafe fn _mm512_mul_low_halves_epi16x_v4(a: __m512i, b: __m512i) -> __m512i {
    _mm512_mullo_epi16(
        _mm512_srai_epi16::<8>(_mm512_slli_epi16::<8>(a)),
        _mm512_srai_epi16::<8>(_mm512_slli_epi16::<8>(b)),
    )
}

#[inline(always)]
pub unsafe fn _mm512_wmul_evenodd_epi16x_v4(a: __m512i, b: __m512i) -> (__m512i, __m512i) {
    (
        _mm512_mul_low_halves_epi32x_v4(a, b),
        _mm512_madd_epi16(a, _mm512_andnot_si512(_mm512_set1_epi32(0xffff), b)),
    )
}

#[inline(always)]
pub unsafe fn _mm512_wmul_evenodd_epu16x_v4(a: __m512i, b: __m512i) -> (__m512i, __m512i) {
    (
        _mm512_mul_low_halves_epu32x_v4(a, b),
        _mm512_mullo_epi32(_mm512_srli_epi32::<16>(a), _mm512_srli_epi32::<16>(b)),
    )
}

/// In-block unpacks give products `[0..4 | 8..12 | 16..20 | 24..28]` and the `+4` set.
/// `vpermt2q` interleaves the 128-bit blocks back into lane order.
#[inline(always)]
unsafe fn lohi_from_words(lo: __m512i, hi: __m512i) -> (__m512i, __m512i) {
    let (p, q) = (_mm512_unpacklo_epi16(lo, hi), _mm512_unpackhi_epi16(lo, hi));
    (
        _mm512_permutex2var_epi64(p, _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0), q),
        _mm512_permutex2var_epi64(p, _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4), q),
    )
}

#[inline(always)]
pub unsafe fn _mm512_wmul_lohi_epi16x_v4(a: __m512i, b: __m512i) -> (__m512i, __m512i) {
    lohi_from_words(_mm512_mullo_epi16(a, b), _mm512_mulhi_epi16(a, b))
}

#[inline(always)]
pub unsafe fn _mm512_wmul_lohi_epu16x_v4(a: __m512i, b: __m512i) -> (__m512i, __m512i) {
    lohi_from_words(_mm512_mullo_epi16(a, b), _mm512_mulhi_epu16(a, b))
}

#[inline(always)]
pub unsafe fn _mm512_wmul_evenodd_epu8x_v4(a: __m512i, b: __m512i) -> (__m512i, __m512i) {
    (
        _mm512_mul_low_halves_epu16x_v4(a, b),
        _mm512_mullo_epi16(_mm512_srli_epi16::<8>(a), _mm512_srli_epi16::<8>(b)),
    )
}

#[inline(always)]
pub unsafe fn _mm512_wmul_evenodd_epi8x_v4(a: __m512i, b: __m512i) -> (__m512i, __m512i) {
    (
        _mm512_mul_low_halves_epi16x_v4(a, b),
        _mm512_mullo_epi16(_mm512_srai_epi16::<8>(a), _mm512_srai_epi16::<8>(b)),
    )
}

#[inline(always)]
pub unsafe fn _mm512_wmul_lohi_epu8x_v4(a: __m512i, b: __m512i) -> (__m512i, __m512i) {
    (
        _mm512_mullo_epi16(_mm512_cvtepu8_epi16(lo256(a)), _mm512_cvtepu8_epi16(lo256(b))),
        _mm512_mullo_epi16(_mm512_cvtepu8_epi16(hi256(a)), _mm512_cvtepu8_epi16(hi256(b))),
    )
}

/// 256-bit bytes: one widen to zmm and one `vpmullw`. The zmm halves are the lane-ordered
/// low and high products.
#[inline(always)]
pub unsafe fn _mm256_wmul_lohi_epu8x_v4(a: __m256i, b: __m256i) -> (__m256i, __m256i) {
    let p = _mm512_mullo_epi16(_mm512_cvtepu8_epi16(a), _mm512_cvtepu8_epi16(b));
    (lo256(p), hi256(p))
}

#[inline(always)]
pub unsafe fn _mm256_wmul_lohi_epi8x_v4(a: __m256i, b: __m256i) -> (__m256i, __m256i) {
    let p = _mm512_mullo_epi16(_mm512_cvtepi8_epi16(a), _mm512_cvtepi8_epi16(b));
    (lo256(p), hi256(p))
}

#[inline(always)]
pub unsafe fn _mm512_wmul_lohi_epi8x_v4(a: __m512i, b: __m512i) -> (__m512i, __m512i) {
    (
        _mm512_mullo_epi16(_mm512_cvtepi8_epi16(lo256(a)), _mm512_cvtepi8_epi16(lo256(b))),
        _mm512_mullo_epi16(_mm512_cvtepi8_epi16(hi256(a)), _mm512_cvtepi8_epi16(hi256(b))),
    )
}
