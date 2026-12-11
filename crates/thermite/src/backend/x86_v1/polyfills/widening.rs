//! Widening multiply on 128-bit registers, SSE2. The `wmul` functions return the two product
//! registers of one layout (`evenodd`: even lanes, odd lanes; `lohi`: low half, high half
//! in lane order). Where possible the two halves share nothing, so a caller that drops
//! one pays only for the other.
//!
//! The `mul_low_halves` functions are the lane-preserving form (named by the wide lane):
//! each lane's low half times the other's, at full width. The even half of `evenodd` is
//! exactly that, so the pair functions build on them.

use super::*;

/// `i32` lanes: `pmaddwd` sums the products of adjacent `i16` pairs, so zeroing the high word
/// of `b` leaves exactly the low-word product.
#[inline(always)]
pub unsafe fn _mm_mul_low_halves_epi32x_v1(a: __m128i, b: __m128i) -> __m128i {
    _mm_madd_epi16(a, _mm_and_si128(b, _mm_set1_epi32(0xffff)))
}

/// `u32` lanes without `pmulld`: the low and high product words of the low halves.
#[inline(always)]
pub unsafe fn _mm_mul_low_halves_epu32x_v1(a: __m128i, b: __m128i) -> __m128i {
    let (lo, hi) = (_mm_mullo_epi16(a, b), _mm_mulhi_epu16(a, b));
    _mm_or_si128(_mm_and_si128(lo, _mm_set1_epi32(0xffff)), _mm_slli_epi32::<16>(hi))
}

/// `u16` lanes: the low 16 bits of the product of two zero-extended bytes are the whole
/// product.
#[inline(always)]
pub unsafe fn _mm_mul_low_halves_epu16x_v1(a: __m128i, b: __m128i) -> __m128i {
    let low = _mm_set1_epi16(0xff);
    _mm_mullo_epi16(_mm_and_si128(a, low), _mm_and_si128(b, low))
}

#[inline(always)]
pub unsafe fn _mm_mul_low_halves_epi16x_v1(a: __m128i, b: __m128i) -> __m128i {
    _mm_mullo_epi16(
        _mm_srai_epi16::<8>(_mm_slli_epi16::<8>(a)),
        _mm_srai_epi16::<8>(_mm_slli_epi16::<8>(b)),
    )
}

/// `pmuludq` on even `u32` lanes, then on the odd lanes shifted down.
#[inline(always)]
pub unsafe fn _mm_wmul_evenodd_epu32x_v1(a: __m128i, b: __m128i) -> (__m128i, __m128i) {
    (
        _mm_mul_epu32(a, b),
        _mm_mul_epu32(_mm_srli_epi64::<32>(a), _mm_srli_epi64::<32>(b)),
    )
}

/// `pmuludq` reads only the low `u32` of each `u64` lane, so duplicating each lane with an
/// unpack moves lanes `0, 1` (`2, 3`) under it.
#[inline(always)]
pub unsafe fn _mm_wmul_lohi_epu32x_v1(a: __m128i, b: __m128i) -> (__m128i, __m128i) {
    (
        _mm_mul_epu32(_mm_unpacklo_epi32(a, a), _mm_unpacklo_epi32(b, b)),
        _mm_mul_epu32(_mm_unpackhi_epi32(a, a), _mm_unpackhi_epi32(b, b)),
    )
}

/// POLYFILL: SSE4.1 `pmuldq` (signed even-lane `i32 x i32 -> i64`) from `pmuludq`.
///
/// With `sa`/`sb` the operand signs, `ua * ub = a * b + 2^32 * (sa * ub + sb * ua)` modulo
/// `2^64`, so the signed product is the unsigned one minus that correction shifted up.
#[inline(always)]
pub unsafe fn _mm_mul_epi32x_v1(a: __m128i, b: __m128i) -> __m128i {
    let corr = _mm_add_epi32(
        _mm_and_si128(_mm_srai_epi32::<31>(a), b),
        _mm_and_si128(_mm_srai_epi32::<31>(b), a),
    );
    _mm_sub_epi64(_mm_mul_epu32(a, b), _mm_slli_epi64::<32>(corr))
}

#[inline(always)]
pub unsafe fn _mm_wmul_evenodd_epi32x_v1(a: __m128i, b: __m128i) -> (__m128i, __m128i) {
    (
        _mm_mul_epi32x_v1(a, b),
        _mm_mul_epi32x_v1(_mm_srli_epi64::<32>(a), _mm_srli_epi64::<32>(b)),
    )
}

#[inline(always)]
pub unsafe fn _mm_wmul_lohi_epi32x_v1(a: __m128i, b: __m128i) -> (__m128i, __m128i) {
    (
        _mm_mul_epi32x_v1(_mm_unpacklo_epi32(a, a), _mm_unpacklo_epi32(b, b)),
        _mm_mul_epi32x_v1(_mm_unpackhi_epi32(a, a), _mm_unpackhi_epi32(b, b)),
    )
}

/// `pmaddwd` sums the products of adjacent `i16` pairs, so zeroing one lane of each pair in
/// `b` leaves exactly one product per `i32` lane.
#[inline(always)]
pub unsafe fn _mm_wmul_evenodd_epi16x_v1(a: __m128i, b: __m128i) -> (__m128i, __m128i) {
    (
        _mm_mul_low_halves_epi32x_v1(a, b),
        _mm_madd_epi16(a, _mm_andnot_si128(_mm_set1_epi32(0xffff), b)),
    )
}

/// Low and high product words, interleaved back into `i32` lanes in lane order.
#[inline(always)]
pub unsafe fn _mm_wmul_lohi_epi16x_v1(a: __m128i, b: __m128i) -> (__m128i, __m128i) {
    let (lo, hi) = (_mm_mullo_epi16(a, b), _mm_mulhi_epi16(a, b));
    (_mm_unpacklo_epi16(lo, hi), _mm_unpackhi_epi16(lo, hi))
}

#[inline(always)]
pub unsafe fn _mm_wmul_lohi_epu16x_v1(a: __m128i, b: __m128i) -> (__m128i, __m128i) {
    let (lo, hi) = (_mm_mullo_epi16(a, b), _mm_mulhi_epu16(a, b));
    (_mm_unpacklo_epi16(lo, hi), _mm_unpackhi_epi16(lo, hi))
}

/// No `pmulld` on SSE2: build each `u32` product from its low and high words.
#[inline(always)]
pub unsafe fn _mm_wmul_evenodd_epu16x_v1(a: __m128i, b: __m128i) -> (__m128i, __m128i) {
    let (lo, hi) = (_mm_mullo_epi16(a, b), _mm_mulhi_epu16(a, b));
    let low = _mm_set1_epi32(0xffff);
    (
        _mm_or_si128(_mm_and_si128(lo, low), _mm_slli_epi32::<16>(hi)),
        _mm_or_si128(_mm_srli_epi32::<16>(lo), _mm_andnot_si128(low, hi)),
    )
}

/// Even bytes by mask, odd bytes by shift, then `pmullw`: the low 16 bits of the product
/// of two zero-extended bytes are the whole product.
#[inline(always)]
pub unsafe fn _mm_wmul_evenodd_epu8x_v1(a: __m128i, b: __m128i) -> (__m128i, __m128i) {
    (
        _mm_mul_low_halves_epu16x_v1(a, b),
        _mm_mullo_epi16(_mm_srli_epi16::<8>(a), _mm_srli_epi16::<8>(b)),
    )
}

#[inline(always)]
pub unsafe fn _mm_wmul_evenodd_epi8x_v1(a: __m128i, b: __m128i) -> (__m128i, __m128i) {
    (
        _mm_mul_low_halves_epi16x_v1(a, b),
        _mm_mullo_epi16(_mm_srai_epi16::<8>(a), _mm_srai_epi16::<8>(b)),
    )
}

#[inline(always)]
pub unsafe fn _mm_wmul_lohi_epu8x_v1(a: __m128i, b: __m128i) -> (__m128i, __m128i) {
    let z = _mm_setzero_si128();
    (
        _mm_mullo_epi16(_mm_unpacklo_epi8(a, z), _mm_unpacklo_epi8(b, z)),
        _mm_mullo_epi16(_mm_unpackhi_epi8(a, z), _mm_unpackhi_epi8(b, z)),
    )
}

/// Unpacking a register with itself puts each byte in the high half of a word, and an
/// arithmetic shift then sign-extends it.
#[inline(always)]
pub unsafe fn _mm_wmul_lohi_epi8x_v1(a: __m128i, b: __m128i) -> (__m128i, __m128i) {
    (
        _mm_mullo_epi16(
            _mm_srai_epi16::<8>(_mm_unpacklo_epi8(a, a)),
            _mm_srai_epi16::<8>(_mm_unpacklo_epi8(b, b)),
        ),
        _mm_mullo_epi16(
            _mm_srai_epi16::<8>(_mm_unpackhi_epi8(a, a)),
            _mm_srai_epi16::<8>(_mm_unpackhi_epi8(b, b)),
        ),
    )
}
