//! Relaxed byte-quad dot-accumulate on 128-bit registers, SSSE3 (see the x86-v1 module for
//! the naming and the exact forms).

use super::*;

/// POLYFILL: byte quads through `pmaddubsw`, whose adjacent-pair `i16` sums saturate: exact
/// while every pair sum fits `i16`, which holds when both operands lie in `[-127, 127]`
/// (the signed side of a mixed pair may also be `-128`). `pmaddubsw` takes one unsigned
/// operand, and `i8 x i8` moves the sign onto the other with `psignb`.
#[inline(always)]
pub unsafe fn _mm_dpb_relaxed_epi32x_v2<const SA: bool, const SB: bool>(
    src: __m128i,
    a: __m128i,
    b: __m128i,
) -> __m128i {
    let pairs = if const { !SA } {
        _mm_maddubs_epi16(a, b)
    } else if const { !SB } {
        _mm_maddubs_epi16(b, a)
    } else {
        _mm_maddubs_epi16(_mm_abs_epi8(a), _mm_sign_epi8(b, a))
    };
    _mm_add_epi32(src, _mm_madd_epi16(pairs, _mm_set1_epi16(1)))
}
