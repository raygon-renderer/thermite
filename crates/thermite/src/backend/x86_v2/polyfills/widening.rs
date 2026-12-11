//! Widening multiply on 128-bit registers, SSE4.1 forms (see the x86-v1 module for the
//! layouts and the SSE2 forms these replace).

use super::*;

#[inline(always)]
pub unsafe fn _mm_wmul_evenodd_epi32x_v2(a: __m128i, b: __m128i) -> (__m128i, __m128i) {
    (
        _mm_mul_epi32(a, b),
        _mm_mul_epi32(_mm_srli_epi64::<32>(a), _mm_srli_epi64::<32>(b)),
    )
}

/// `pmuldq` reads only the low `i32` of each `i64` lane, so an unpack suffices.
#[inline(always)]
pub unsafe fn _mm_wmul_lohi_epi32x_v2(a: __m128i, b: __m128i) -> (__m128i, __m128i) {
    (
        _mm_mul_epi32(_mm_unpacklo_epi32(a, a), _mm_unpacklo_epi32(b, b)),
        _mm_mul_epi32(_mm_unpackhi_epi32(a, a), _mm_unpackhi_epi32(b, b)),
    )
}

/// `u32` lanes: mask both low words and multiply with `pmulld`.
#[inline(always)]
pub unsafe fn _mm_mul_low_halves_epu32x_v2(a: __m128i, b: __m128i) -> __m128i {
    let low = _mm_set1_epi32(0xffff);
    _mm_mullo_epi32(_mm_and_si128(a, low), _mm_and_si128(b, low))
}

/// Isolate the even/odd words as `u32` lanes and multiply with `pmulld`. The halves share
/// nothing.
#[inline(always)]
pub unsafe fn _mm_wmul_evenodd_epu16x_v2(a: __m128i, b: __m128i) -> (__m128i, __m128i) {
    (
        _mm_mul_low_halves_epu32x_v2(a, b),
        _mm_mullo_epi32(_mm_srli_epi32::<16>(a), _mm_srli_epi32::<16>(b)),
    )
}

/// `pmovsxbw` sign-extends the low half in one instruction.
#[inline(always)]
pub unsafe fn _mm_wmul_lohi_epi8x_v2(a: __m128i, b: __m128i) -> (__m128i, __m128i) {
    (
        _mm_mullo_epi16(_mm_cvtepi8_epi16(a), _mm_cvtepi8_epi16(b)),
        _mm_mullo_epi16(
            _mm_srai_epi16::<8>(_mm_unpackhi_epi8(a, a)),
            _mm_srai_epi16::<8>(_mm_unpackhi_epi8(b, b)),
        ),
    )
}
