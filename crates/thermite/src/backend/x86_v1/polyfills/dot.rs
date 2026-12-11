//! Widening dot-accumulate on 128-bit registers, SSE2. Named after the VNNI instructions
//! they stand in for (`vpdpb**d`: byte quads, `vpdpw**d`: word pairs, into `i32` lanes),
//! with the operands' signedness as const parameters (`SA`, `SB`: `true` = signed).
//! Every form is `src + group sum`, wrapping; pass a zero `src` to get the bare sum.

use super::*;

/// The even (`ODD = false`) or odd byte of each `i16` lane, zero- or sign-extended.
#[inline(always)]
unsafe fn bytes_epi16<const S: bool, const ODD: bool>(x: __m128i) -> __m128i {
    if const { S && ODD } {
        _mm_srai_epi16::<8>(x)
    } else if const { S } {
        _mm_srai_epi16::<8>(_mm_slli_epi16::<8>(x))
    } else if const { ODD } {
        _mm_srli_epi16::<8>(x)
    } else {
        _mm_and_si128(x, _mm_set1_epi16(0x00ff))
    }
}

/// POLYFILL: byte quads, exact for every signedness. Both operands widen to `i16` halves,
/// so each `pmaddwd` pair sum (at most `2 * 255^2`) is exact.
#[inline(always)]
pub unsafe fn _mm_dpb_epi32x_v1<const SA: bool, const SB: bool>(src: __m128i, a: __m128i, b: __m128i) -> __m128i {
    let even = _mm_madd_epi16(bytes_epi16::<SA, false>(a), bytes_epi16::<SB, false>(b));
    let odd = _mm_madd_epi16(bytes_epi16::<SA, true>(a), bytes_epi16::<SB, true>(b));
    _mm_add_epi32(src, _mm_add_epi32(even, odd))
}

/// Saturating byte quads: `None`, there is no native form before VNNI.
#[inline(always)]
pub unsafe fn _mm_dpbs_epi32x_v1<const SA: bool, const SB: bool>(
    _: __m128i,
    _: __m128i,
    _: __m128i,
) -> Option<__m128i> {
    None
}

/// Saturating word pairs: `None`, there is no native form before VNNI.
#[inline(always)]
pub unsafe fn _mm_dpws_epi32x_v1<const SA: bool, const SB: bool>(
    _: __m128i,
    _: __m128i,
    _: __m128i,
) -> Option<__m128i> {
    None
}

/// POLYFILL: word pairs, wrapping. `pmaddwd` reads both words as signed, which is already
/// exact mod `2^32` for `i16 x i16` (only `2 * (-2^15)^2` overflows, and it wraps to the
/// right bits). An unsigned word `x` reads as `x - 2^16 h_x`, so add back `2^16 h_x y`
/// summed over the pair: the other operand masked by `x`'s sign, summed with `pmaddwd`.
#[inline(always)]
pub unsafe fn _mm_dpw_epi32x_v1<const SA: bool, const SB: bool>(src: __m128i, a: __m128i, b: __m128i) -> __m128i {
    let ones = _mm_set1_epi16(1);
    let mut p = _mm_madd_epi16(a, b);
    if const { !SA } {
        let fix = _mm_madd_epi16(_mm_and_si128(b, _mm_srai_epi16::<15>(a)), ones);
        p = _mm_add_epi32(p, _mm_slli_epi32::<16>(fix));
    }
    if const { !SB } {
        let fix = _mm_madd_epi16(_mm_and_si128(a, _mm_srai_epi16::<15>(b)), ones);
        p = _mm_add_epi32(p, _mm_slli_epi32::<16>(fix));
    }
    _mm_add_epi32(src, p)
}
