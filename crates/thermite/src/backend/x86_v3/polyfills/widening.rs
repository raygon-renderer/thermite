//! Widening multiply on 256-bit registers, AVX2 (see the x86-v1 module for the layouts).
//!
//! Even/odd stays inside each 128-bit half, as the x86 multiplies do. The lane-ordered
//! layout crosses halves: the `u32`/`u8` forms zero/sign-extend each 128-bit half with
//! `vpmovzx`/`vpmovsx` (the low half straight from the cast, the high one after
//! `vextracti128`), and the `u16` forms fix up the in-half unpacks with `vperm2i128`.

use super::*;

#[inline(always)]
unsafe fn lo128(a: __m256i) -> __m128i {
    _mm256_castsi256_si128(a)
}

#[inline(always)]
unsafe fn hi128(a: __m256i) -> __m128i {
    _mm256_extracti128_si256::<1>(a)
}

#[inline(always)]
pub unsafe fn _mm256_wmul_evenodd_epu32x_v3(a: __m256i, b: __m256i) -> (__m256i, __m256i) {
    (
        _mm256_mul_epu32(a, b),
        _mm256_mul_epu32(_mm256_srli_epi64::<32>(a), _mm256_srli_epi64::<32>(b)),
    )
}

/// The multiplies read only the low 32 bits of each 64-bit lane, so zero extension serves
/// both signednesses.
#[inline(always)]
pub unsafe fn _mm256_wmul_lohi_epu32x_v3(a: __m256i, b: __m256i) -> (__m256i, __m256i) {
    (
        _mm256_mul_epu32(_mm256_cvtepu32_epi64(lo128(a)), _mm256_cvtepu32_epi64(lo128(b))),
        _mm256_mul_epu32(_mm256_cvtepu32_epi64(hi128(a)), _mm256_cvtepu32_epi64(hi128(b))),
    )
}

#[inline(always)]
pub unsafe fn _mm256_wmul_evenodd_epi32x_v3(a: __m256i, b: __m256i) -> (__m256i, __m256i) {
    (
        _mm256_mul_epi32(a, b),
        _mm256_mul_epi32(_mm256_srli_epi64::<32>(a), _mm256_srli_epi64::<32>(b)),
    )
}

#[inline(always)]
pub unsafe fn _mm256_wmul_lohi_epi32x_v3(a: __m256i, b: __m256i) -> (__m256i, __m256i) {
    (
        _mm256_mul_epi32(_mm256_cvtepu32_epi64(lo128(a)), _mm256_cvtepu32_epi64(lo128(b))),
        _mm256_mul_epi32(_mm256_cvtepu32_epi64(hi128(a)), _mm256_cvtepu32_epi64(hi128(b))),
    )
}

/// Lane-preserving `mul_low_halves` on `i32` lanes (see the x86-v1 module).
#[inline(always)]
pub unsafe fn _mm256_mul_low_halves_epi32x_v3(a: __m256i, b: __m256i) -> __m256i {
    _mm256_madd_epi16(a, _mm256_and_si256(b, _mm256_set1_epi32(0xffff)))
}

#[inline(always)]
pub unsafe fn _mm256_mul_low_halves_epu32x_v3(a: __m256i, b: __m256i) -> __m256i {
    let low = _mm256_set1_epi32(0xffff);
    _mm256_mullo_epi32(_mm256_and_si256(a, low), _mm256_and_si256(b, low))
}

#[inline(always)]
pub unsafe fn _mm256_mul_low_halves_epu16x_v3(a: __m256i, b: __m256i) -> __m256i {
    let low = _mm256_set1_epi16(0xff);
    _mm256_mullo_epi16(_mm256_and_si256(a, low), _mm256_and_si256(b, low))
}

#[inline(always)]
pub unsafe fn _mm256_mul_low_halves_epi16x_v3(a: __m256i, b: __m256i) -> __m256i {
    _mm256_mullo_epi16(
        _mm256_srai_epi16::<8>(_mm256_slli_epi16::<8>(a)),
        _mm256_srai_epi16::<8>(_mm256_slli_epi16::<8>(b)),
    )
}

#[inline(always)]
pub unsafe fn _mm256_wmul_evenodd_epi16x_v3(a: __m256i, b: __m256i) -> (__m256i, __m256i) {
    (
        _mm256_mul_low_halves_epi32x_v3(a, b),
        _mm256_madd_epi16(a, _mm256_andnot_si256(_mm256_set1_epi32(0xffff), b)),
    )
}

#[inline(always)]
pub unsafe fn _mm256_wmul_evenodd_epu16x_v3(a: __m256i, b: __m256i) -> (__m256i, __m256i) {
    (
        _mm256_mul_low_halves_epu32x_v3(a, b),
        _mm256_mullo_epi32(_mm256_srli_epi32::<16>(a), _mm256_srli_epi32::<16>(b)),
    )
}

/// In-half unpacks give products `[0..4 | 8..12]` and `[4..8 | 12..16]`; `vperm2i128`
/// regroups them into lane order.
#[inline(always)]
unsafe fn lohi_from_words(lo: __m256i, hi: __m256i) -> (__m256i, __m256i) {
    let (p, q) = (_mm256_unpacklo_epi16(lo, hi), _mm256_unpackhi_epi16(lo, hi));
    (
        _mm256_permute2x128_si256::<0x20>(p, q),
        _mm256_permute2x128_si256::<0x31>(p, q),
    )
}

#[inline(always)]
pub unsafe fn _mm256_wmul_lohi_epi16x_v3(a: __m256i, b: __m256i) -> (__m256i, __m256i) {
    lohi_from_words(_mm256_mullo_epi16(a, b), _mm256_mulhi_epi16(a, b))
}

#[inline(always)]
pub unsafe fn _mm256_wmul_lohi_epu16x_v3(a: __m256i, b: __m256i) -> (__m256i, __m256i) {
    lohi_from_words(_mm256_mullo_epi16(a, b), _mm256_mulhi_epu16(a, b))
}

#[inline(always)]
pub unsafe fn _mm256_wmul_evenodd_epu8x_v3(a: __m256i, b: __m256i) -> (__m256i, __m256i) {
    (
        _mm256_mul_low_halves_epu16x_v3(a, b),
        _mm256_mullo_epi16(_mm256_srli_epi16::<8>(a), _mm256_srli_epi16::<8>(b)),
    )
}

#[inline(always)]
pub unsafe fn _mm256_wmul_evenodd_epi8x_v3(a: __m256i, b: __m256i) -> (__m256i, __m256i) {
    (
        _mm256_mul_low_halves_epi16x_v3(a, b),
        _mm256_mullo_epi16(_mm256_srai_epi16::<8>(a), _mm256_srai_epi16::<8>(b)),
    )
}

#[inline(always)]
pub unsafe fn _mm256_wmul_lohi_epu8x_v3(a: __m256i, b: __m256i) -> (__m256i, __m256i) {
    (
        _mm256_mullo_epi16(_mm256_cvtepu8_epi16(lo128(a)), _mm256_cvtepu8_epi16(lo128(b))),
        _mm256_mullo_epi16(_mm256_cvtepu8_epi16(hi128(a)), _mm256_cvtepu8_epi16(hi128(b))),
    )
}

#[inline(always)]
pub unsafe fn _mm256_wmul_lohi_epi8x_v3(a: __m256i, b: __m256i) -> (__m256i, __m256i) {
    (
        _mm256_mullo_epi16(_mm256_cvtepi8_epi16(lo128(a)), _mm256_cvtepi8_epi16(lo128(b))),
        _mm256_mullo_epi16(_mm256_cvtepi8_epi16(hi128(a)), _mm256_cvtepi8_epi16(hi128(b))),
    )
}
