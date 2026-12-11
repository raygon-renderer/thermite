use super::*;

/// Truncating `u32` division through f64 with SSE4.1 `roundpd`: the two-constant
/// form of `_mm256_div_epu32x_v3`, two lanes per `divpd`. The output is
/// `r = cvtt(2^31 - trunc(q))`, then `q = 2^31 - r` in wrapping integers. `q = 0` and
/// a zero divisor's `-inf`/NaN both convert to `0x80000000` and come back as 0.
#[inline(always)]
pub unsafe fn _mm_div_epu32x_v2(a: __m128i, b: __m128i) -> __m128i {
    const TRUNC: i32 = _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC;

    let sign = _mm_set1_epi32(i32::MIN);
    let two31 = _mm_set1_pd(2147483648.0);
    let a = _mm_xor_si128(a, sign);
    let b = _mm_xor_si128(b, sign);

    let lo = _mm_div_pd(
        _mm_add_pd(_mm_cvtepi32_pd(a), two31),
        _mm_add_pd(_mm_cvtepi32_pd(b), two31),
    );
    let lo = _mm_cvttpd_epi32(_mm_sub_pd(two31, _mm_round_pd::<TRUNC>(lo)));

    let hi = _mm_div_pd(
        _mm_add_pd(_mm_cvtepi32_pd(_mm_shuffle_epi32::<0b11_10_11_10>(a)), two31),
        _mm_add_pd(_mm_cvtepi32_pd(_mm_shuffle_epi32::<0b11_10_11_10>(b)), two31),
    );
    let hi = _mm_cvttpd_epi32(_mm_sub_pd(two31, _mm_round_pd::<TRUNC>(hi)));

    _mm_sub_epi32(sign, _mm_unpacklo_epi64(lo, hi))
}

/// `_mm_div_epi8x_v1` with SSSE3 `pabsb`/`psignb`: `|a|`, `|b|` through
/// `_mm_div_epu8x_v1` (exact, `128.5 * 1.5 * 2^-12 < 0.5`), then
/// `psignb(psignb(q, a), b)` restores the sign. `pabsb` maps `-128` to `0x80`, so
/// `MIN / -1` keeps `0x80`, the wrapped `MIN`. A zero divisor's quotient is 0, and
/// `psignb` by a zero `b` zeroes it again (`x / 0 == 0`).
#[inline(always)]
pub unsafe fn _mm_div_epi8x_v2(a: __m128i, b: __m128i) -> __m128i {
    let q = _mm_div_epu8x_v1(_mm_abs_epi8(a), _mm_abs_epi8(b));
    _mm_sign_epi8(_mm_sign_epi8(q, a), b)
}

// NOTE: Saturated add/sub use the "sign bit" as the select bit,
// so when porting to SSE2 it'll need to use the `signbits` methods to properly select with `_mm_blendv_epi8x`

// NOTE: `_mm_blendv_epi8` selects per **byte** using each byte's high bit, so
// every value used as a select mask must be sign-broadcast across the whole
// lane (all bytes equal). A raw operand or result has arbitrary high bits in its
// low bytes, so only some bytes of a lane would saturate. The `signbits` helpers
// do that broadcast, and `_mm_cmpgt_*` results are already lane-uniform. The
// boolean logic itself is unchanged.

#[inline(always)]
pub unsafe fn _mm_adds_epi64x_v2(lhs: __m128i, rhs: __m128i) -> __m128i {
    let res = _mm_add_epi64(lhs, rhs);

    _mm_blendv_epi8(
        res,
        _mm_blendv_epi8(
            _mm_set1_epi64x(i64::MIN),
            _mm_set1_epi64x(i64::MAX),
            _mm_signbits_epi64x_v1(res),
        ),
        _mm_xor_si128(_mm_signbits_epi64x_v1(rhs), _mm_cmpgt_epi64(lhs, res)),
    )
}

#[inline(always)]
pub unsafe fn _mm_adds_epi32x_v2(lhs: __m128i, rhs: __m128i) -> __m128i {
    let res = _mm_add_epi32(lhs, rhs);

    _mm_blendv_epi8(
        res,
        _mm_blendv_epi8(
            _mm_set1_epi32(i32::MIN),
            _mm_set1_epi32(i32::MAX),
            _mm_signbits_epi32x_v1(res),
        ),
        _mm_xor_si128(_mm_signbits_epi32x_v1(rhs), _mm_cmpgt_epi32(lhs, res)),
    )
}

#[inline(always)]
pub unsafe fn _mm_subs_epi32x_v2(lhs: __m128i, rhs: __m128i) -> __m128i {
    let res = _mm_sub_epi32(lhs, rhs);

    _mm_blendv_epi8(
        res,
        _mm_blendv_epi8(
            _mm_set1_epi32(i32::MIN),
            _mm_set1_epi32(i32::MAX),
            _mm_signbits_epi32x_v1(res),
        ),
        _mm_xor_si128(_mm_cmpgt_epi32(rhs, _mm_setzero_si128()), _mm_cmpgt_epi32(lhs, res)),
    )
}

#[inline(always)]
pub unsafe fn _mm_subs_epi64x_v2(lhs: __m128i, rhs: __m128i) -> __m128i {
    let res = _mm_sub_epi64(lhs, rhs);

    _mm_blendv_epi8(
        res,
        _mm_blendv_epi8(
            _mm_set1_epi64x(i64::MIN),
            _mm_set1_epi64x(i64::MAX),
            _mm_signbits_epi64x_v1(res),
        ),
        _mm_xor_si128(_mm_cmpgt_epi64(rhs, _mm_setzero_si128()), _mm_cmpgt_epi64(lhs, res)),
    )
}

#[inline(always)]
pub unsafe fn zero4_v2(value: __m128) -> __m128 {
    // NOTE: Compiler may choose to replace the set1 with `xorps xmm, xmm`
    // this may be better than the SSE2 version that uses `andps` with a mask
    // for the last lane, simply because xorps can be paired with other instructions.
    unsafe { _mm_blend_ps(value, _mm_set1_ps(0.0), 0b1000) }
}

#[inline(always)]
pub unsafe fn one4_v2(value: __m128) -> __m128 {
    unsafe { _mm_blend_ps(value, _mm_set1_ps(1.0), 0b1000) }
}

// https://stackoverflow.com/a/76436268/2083075
#[inline(always)]
pub unsafe fn _mm_mullo_epi64x_v2(lhs: __m128i, rhs: __m128i) -> __m128i {
    let bswap = _mm_shuffle_epi32(rhs, 0xB1);
    let prodlh = _mm_mullo_epi32(lhs, bswap);

    let prodlh2 = _mm_srli_epi64(prodlh, 32);
    let prodlh3 = _mm_add_epi32(prodlh2, prodlh);
    let prodlh4 = _mm_and_si128(prodlh3, _mm_set1_epi64x(0x00000000FFFFFFFF));

    let prodll = _mm_mul_epu32(lhs, rhs);
    // The cross term (a_lo*b_hi + a_hi*b_lo) occupies bits 32..63, so it must
    // be shifted left by 32 before being added to the low product. The mask
    // above zeroes its high dword so the shift can't bleed garbage in.
    let prod = _mm_add_epi64(prodll, _mm_slli_epi64(prodlh4, 32));

    prod
}

#[inline(always)]
pub unsafe fn _mm_copysign_epi64x_v2(lhs: __m128i, rhs: __m128i) -> __m128i {
    let change_sign = _mm_xor_si128(
        _mm_cmpgt_epi64(rhs, _mm_set1_epi64x(-1)), // rhs > -1 = rhs >= 0
        _mm_cmpgt_epi64(lhs, _mm_set1_epi64x(-1)), // lhs > -1 = lhs >= 0
    );

    _mm_add_epi64(
        _mm_xor_si128(lhs, change_sign), // invert lhs if change_sign is true
        _mm_srli_epi64(change_sign, 63), // 1 if true, 0 if false, to correct for two's complement
    )
}
