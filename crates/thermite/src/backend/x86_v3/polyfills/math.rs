use super::*;

/// Truncating `i32` division through f64, exact for every pair. A non-integer
/// quotient `a / b` lies at least `1 / |b|` from the nearest integer, while one f64
/// rounding moves it at most `ulp(a / b) <= 2^-21 / |b|`, under any rounding mode, so
/// truncating the f64 quotient never crosses an integer.
///
/// `MIN / -1` is `2^31`, out of range, and `vcvttpd2dq` returns `0x80000000`: the
/// wrapped `MIN`. A zero divisor gives an infinity or NaN, also `0x80000000`, which
/// is masked to the `x / 0 == 0` contract. The halves run one after the other to
/// keep few registers live.
#[inline(always)]
pub unsafe fn _mm256_div_epi32x_v3(a: __m256i, b: __m256i) -> __m256i {
    let lo = _mm256_cvttpd_epi32(_mm256_div_pd(
        _mm256_cvtepi32_pd(_mm256_castsi256_si128(a)),
        _mm256_cvtepi32_pd(_mm256_castsi256_si128(b)),
    ));
    let hi = _mm256_cvttpd_epi32(_mm256_div_pd(
        _mm256_cvtepi32_pd(_mm256_extracti128_si256::<1>(a)),
        _mm256_cvtepi32_pd(_mm256_extracti128_si256::<1>(b)),
    ));
    let q = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi);
    _mm256_andnot_si256(_mm256_cmpeq_epi32(b, _mm256_setzero_si256()), q)
}

/// Truncating `u32` division through f64, exact for every pair by the same bound as
/// [`_mm256_div_epi32x_v3`] (`ulp(a / b) <= 2^-20 / b`). AVX2 converts only signed
/// dwords, so both ends are biased, with only two constants:
///
/// - in: `x ^ 2^31` converted signed, `+ 2^31`.
/// - out: `r = cvtt(2^31 - trunc(q))`, then `q = 2^31 - r` in wrapping integers.
///   `2^31 - trunc(q)` is in `(-2^31, 2^31]`. Its one out-of-range value (`q = 0`)
///   and a zero divisor's `-inf`/NaN both convert to `0x80000000`, which comes back
///   as 0, so `x / 0 == 0` needs no mask.
#[inline(always)]
pub unsafe fn _mm256_div_epu32x_v3(a: __m256i, b: __m256i) -> __m256i {
    const TRUNC: i32 = _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC;

    let sign = _mm256_set1_epi32(i32::MIN);
    let two31 = _mm256_set1_pd(2147483648.0);
    let a = _mm256_xor_si256(a, sign);
    let b = _mm256_xor_si256(b, sign);

    let lo = _mm256_div_pd(
        _mm256_add_pd(_mm256_cvtepi32_pd(_mm256_castsi256_si128(a)), two31),
        _mm256_add_pd(_mm256_cvtepi32_pd(_mm256_castsi256_si128(b)), two31),
    );
    let lo = _mm256_cvttpd_epi32(_mm256_sub_pd(two31, _mm256_round_pd::<TRUNC>(lo)));

    let hi = _mm256_div_pd(
        _mm256_add_pd(_mm256_cvtepi32_pd(_mm256_extracti128_si256::<1>(a)), two31),
        _mm256_add_pd(_mm256_cvtepi32_pd(_mm256_extracti128_si256::<1>(b)), two31),
    );
    let hi = _mm256_cvttpd_epi32(_mm256_sub_pd(two31, _mm256_round_pd::<TRUNC>(hi)));

    _mm256_sub_epi32(sign, _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi))
}

/// `i32x4` form of [`_mm256_div_epi32x_v3`]: all four lanes in one `vdivpd ymm`.
#[inline(always)]
pub unsafe fn _mm_div_epi32x_v3(a: __m128i, b: __m128i) -> __m128i {
    let q = _mm256_cvttpd_epi32(_mm256_div_pd(_mm256_cvtepi32_pd(a), _mm256_cvtepi32_pd(b)));
    _mm_andnot_si128(_mm_cmpeq_epi32(b, _mm_setzero_si128()), q)
}

/// `u32x4` form of [`_mm256_div_epu32x_v3`]: all four lanes in one `vdivpd ymm`.
#[inline(always)]
pub unsafe fn _mm_div_epu32x_v3(a: __m128i, b: __m128i) -> __m128i {
    const TRUNC: i32 = _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC;

    let sign = _mm_set1_epi32(i32::MIN);
    let two31 = _mm256_set1_pd(2147483648.0);
    let q = _mm256_div_pd(
        _mm256_add_pd(_mm256_cvtepi32_pd(_mm_xor_si128(a, sign)), two31),
        _mm256_add_pd(_mm256_cvtepi32_pd(_mm_xor_si128(b, sign)), two31),
    );
    _mm_sub_epi32(
        sign,
        _mm256_cvttpd_epi32(_mm256_sub_pd(two31, _mm256_round_pd::<TRUNC>(q))),
    )
}

/// 32-lane form of `_mm_div_epu8x_v1`: bytes split by position in each dword, same
/// reciprocal bound (`255.5 * 1.5 * 2^-12 < 0.5`). The shift/OR narrow has no packs,
/// so LLVM inserts no clamps. `x / 0 == 0` as in the 16-lane form.
#[inline(always)]
pub unsafe fn _mm256_div_epu8x_v3(a: __m256i, b: __m256i) -> __m256i {
    let m0 = _mm256_set1_epi32(0xFF);
    let m1 = _mm256_set1_epi32(0xFF00);
    let m2 = _mm256_set1_epi32(0xFF_0000);
    let half = _mm256_set1_ps(0.5);
    macro_rules! chunk {
        ($a:expr, $b:expr, $half:expr) => {
            _mm256_cvttps_epi32(_mm256_mul_ps(
                _mm256_add_ps(_mm256_cvtepi32_ps($a), $half),
                _mm256_rcp_ps(_mm256_cvtepi32_ps($b)),
            ))
        };
    }

    let q0 = chunk!(_mm256_and_si256(a, m0), _mm256_and_si256(b, m0), half);
    let q1 = chunk!(_mm256_and_si256(a, m1), _mm256_and_si256(b, m1), _mm256_set1_ps(128.0));
    let q2 = chunk!(
        _mm256_and_si256(a, m2),
        _mm256_and_si256(b, m2),
        _mm256_set1_ps(32768.0)
    );
    let q3 = chunk!(_mm256_srli_epi32::<24>(a), _mm256_srli_epi32::<24>(b), half);
    _mm256_or_si256(
        _mm256_or_si256(_mm256_and_si256(q0, m0), _mm256_slli_epi32::<8>(q1)),
        _mm256_or_si256(_mm256_slli_epi32::<16>(q2), _mm256_slli_epi32::<24>(q3)),
    )
}

/// 32-lane form of `_mm_div_epi8x_v2`: magnitudes through [`_mm256_div_epu8x_v3`]
/// (exact, `128.5 * 1.5 * 2^-12 < 0.5`), sign restored by `vpsignb`. `MIN / -1`
/// keeps `0x80`, the wrapped `MIN`; `x / 0 == 0` as in the 16-lane form.
#[inline(always)]
pub unsafe fn _mm256_div_epi8x_v3(a: __m256i, b: __m256i) -> __m256i {
    let q = _mm256_div_epu8x_v3(_mm256_abs_epi8(a), _mm256_abs_epi8(b));
    _mm256_sign_epi8(_mm256_sign_epi8(q, a), b)
}

/// 16-lane `u8` division in two `ymm` chunks, same bound as
/// [`_mm256_div_epu8x_v3`]. The inputs are broadcast to both halves: the low half
/// takes bytes 0 and 2 (`x & 0xFF`), the high half bytes 1 and 3 (`x & 0xFF00`,
/// scaled by `2^8` with the offset to match). `vpsllvd` moves each quotient byte
/// back into place, and the two halves are ORed. `x / 0 == 0`.
#[inline(always)]
pub unsafe fn _mm_div_epu8x_v3(a: __m128i, b: __m128i) -> __m128i {
    let ma = _mm256_broadcastsi128_si256(a);
    let mb = _mm256_broadcastsi128_si256(b);
    let m = _mm256_setr_epi32(0xFF, 0xFF, 0xFF, 0xFF, 0xFF00, 0xFF00, 0xFF00, 0xFF00);
    let half = _mm256_setr_ps(0.5, 0.5, 0.5, 0.5, 128.0, 128.0, 128.0, 128.0);
    macro_rules! chunk {
        ($a:expr, $b:expr) => {
            _mm256_cvttps_epi32(_mm256_mul_ps(
                _mm256_add_ps(_mm256_cvtepi32_ps(_mm256_and_si256($a, m)), half),
                _mm256_rcp_ps(_mm256_cvtepi32_ps(_mm256_and_si256($b, m))),
            ))
        };
    }

    // Bytes [0 | 1] and [2 | 3]. A zero divisor's `0x80000000` must not reach byte 3,
    // so byte 0 is masked, and the shifts drop it everywhere else.
    let q01 = chunk!(ma, mb);
    let q23 = chunk!(_mm256_srli_epi32::<16>(ma), _mm256_srli_epi32::<16>(mb));
    let keep = _mm256_setr_epi32(0xFF, 0xFF, 0xFF, 0xFF, -1, -1, -1, -1);
    let q = _mm256_or_si256(
        _mm256_sllv_epi32(_mm256_and_si256(q01, keep), _mm256_setr_epi32(0, 0, 0, 0, 8, 8, 8, 8)),
        _mm256_sllv_epi32(q23, _mm256_setr_epi32(16, 16, 16, 16, 24, 24, 24, 24)),
    );
    _mm_or_si128(_mm256_castsi256_si128(q), _mm256_extracti128_si256::<1>(q))
}

/// 16-lane `i8` division: magnitudes through [`_mm_div_epu8x_v3`], sign restored by
/// `psignb` as in [`_mm256_div_epi8x_v3`] (same exactness and edge cases).
#[inline(always)]
pub unsafe fn _mm_div_epi8x_v3(a: __m128i, b: __m128i) -> __m128i {
    let q = _mm_div_epu8x_v3(_mm_abs_epi8(a), _mm_abs_epi8(b));
    _mm_sign_epi8(_mm_sign_epi8(q, a), b)
}

/// 16-lane form of `_mm_div_epi16x_v1` (same exactness and edge cases).
#[inline(always)]
pub unsafe fn _mm256_div_epi16x_v3(a: __m256i, b: __m256i) -> __m256i {
    let hi = _mm256_set1_epi32(0xFFFF_0000u32 as i32);
    let even = _mm256_cvttps_epi32(_mm256_div_ps(
        _mm256_cvtepi32_ps(_mm256_slli_epi32::<16>(a)),
        _mm256_cvtepi32_ps(_mm256_slli_epi32::<16>(b)),
    ));
    let odd = _mm256_cvttps_epi32(_mm256_div_ps(
        _mm256_cvtepi32_ps(_mm256_and_si256(a, hi)),
        _mm256_cvtepi32_ps(_mm256_and_si256(b, hi)),
    ));
    _mm256_blend_epi16::<0b1010_1010>(even, _mm256_slli_epi32::<16>(odd))
}

/// 16-lane form of `_mm_div_epu16x_v1` (same exactness and edge cases).
#[inline(always)]
pub unsafe fn _mm256_div_epu16x_v3(a: __m256i, b: __m256i) -> __m256i {
    let lo = _mm256_set1_epi32(0xFFFF);
    let even = _mm256_cvttps_epi32(_mm256_div_ps(
        _mm256_cvtepi32_ps(_mm256_and_si256(a, lo)),
        _mm256_cvtepi32_ps(_mm256_and_si256(b, lo)),
    ));
    let odd = _mm256_cvttps_epi32(_mm256_div_ps(
        _mm256_cvtepi32_ps(_mm256_srli_epi32::<16>(a)),
        _mm256_cvtepi32_ps(_mm256_srli_epi32::<16>(b)),
    ));
    _mm256_blend_epi16::<0b1010_1010>(even, _mm256_slli_epi32::<16>(odd))
}

#[inline(always)]
pub unsafe fn _mm256_adds_epi32x_v3(lhs: __m256i, rhs: __m256i) -> __m256i {
    let res = _mm256_add_epi32(lhs, rhs);

    _mm256_blendv_epi32x_v3(
        res,
        _mm256_blendv_epi32x_v3(_mm256_set1_epi32(i32::MIN), _mm256_set1_epi32(i32::MAX), res),
        _mm256_xor_si256(rhs, _mm256_cmpgt_epi32(lhs, res)),
    )
}

#[inline(always)]
pub unsafe fn _mm256_adds_epi64x_v3(lhs: __m256i, rhs: __m256i) -> __m256i {
    let res = _mm256_add_epi64(lhs, rhs);

    _mm256_blendv_epi64x_v3(
        res,
        _mm256_blendv_epi64x_v3(_mm256_set1_epi64x(i64::MIN), _mm256_set1_epi64x(i64::MAX), res),
        _mm256_xor_si256(rhs, _mm256_cmpgt_epi64(lhs, res)),
    )
}

#[inline(always)]
pub unsafe fn _mm256_subs_epi32x_v3(lhs: __m256i, rhs: __m256i) -> __m256i {
    let res = _mm256_sub_epi32(lhs, rhs);

    _mm256_blendv_epi32x_v3(
        res,
        _mm256_blendv_epi32x_v3(_mm256_set1_epi32(i32::MIN), _mm256_set1_epi32(i32::MAX), res),
        _mm256_xor_si256(
            _mm256_cmpgt_epi32(rhs, _mm256_setzero_si256()),
            _mm256_cmpgt_epi32(lhs, res),
        ),
    )
}

#[inline(always)]
pub unsafe fn _mm256_subs_epi64x_v3(lhs: __m256i, rhs: __m256i) -> __m256i {
    let res = _mm256_sub_epi64(lhs, rhs);

    _mm256_blendv_epi64x_v3(
        res,
        _mm256_blendv_epi64x_v3(_mm256_set1_epi64x(i64::MIN), _mm256_set1_epi64x(i64::MAX), res),
        _mm256_xor_si256(
            _mm256_cmpgt_epi64(rhs, _mm256_setzero_si256()),
            _mm256_cmpgt_epi64(lhs, res),
        ),
    )
}

#[inline(always)]
pub unsafe fn _mm256_signbits_epi64x_v3(v: __m256i) -> __m256i {
    _mm256_srai_epi32(_mm256_shuffle_epi32::<{ MM_SHUFFLE!(3, 3, 1, 1) }>(v), 31)
}

// #[inline(always)]
// pub unsafe fn _mm256_mullo_epi64x_v3(ymm0: __m256i, ymm1: __m256i) -> __m256i {
//     let ymm2 = _mm256_srli_epi64(ymm1, 32);
//     let ymm3 = _mm256_srli_epi64(ymm0, 32);
//     let ymm2 = _mm256_mul_epu32(ymm2, ymm0);
//     let ymm3 = _mm256_mul_epu32(ymm1, ymm3);
//     let ymm2 = _mm256_add_epi64(ymm3, ymm2);
//     let ymm2 = _mm256_slli_epi64(ymm2, 32);
//     let ymm0 = _mm256_mul_epu32(ymm1, ymm0);
//     let ymm0 = _mm256_add_epi64(ymm0, ymm2);
//     ymm0
// }

// https://stackoverflow.com/a/76436268/2083075
#[inline(always)]
pub unsafe fn _mm256_mullo_epi64x_v3(lhs: __m256i, rhs: __m256i) -> __m256i {
    let bswap = _mm256_shuffle_epi32(rhs, 0xB1);
    let prodlh = _mm256_mullo_epi32(lhs, bswap);

    let prodlh2 = _mm256_srli_epi64(prodlh, 32);
    let prodlh3 = _mm256_add_epi32(prodlh2, prodlh);
    let prodlh4 = _mm256_and_si256(prodlh3, _mm256_set1_epi64x(0x00000000FFFFFFFF));

    let prodll = _mm256_mul_epu32(lhs, rhs);
    // The cross term (a_lo*b_hi + a_hi*b_lo) occupies bits 32..63, so it must
    // be shifted left by 32 before being added to the low product. The mask
    // above zeroes its high dword so the shift can't bleed garbage in.
    let prod = _mm256_add_epi64(prodll, _mm256_slli_epi64(prodlh4, 32));

    prod
}

/// POLYFILL: true `copysign` for `i32` lanes, i.e. the magnitude of `lhs` with the
/// sign of `rhs` (negates `lhs` exactly where the signs differ).
///
/// Note `vpsignd` is *not* copysign: it negates `lhs` whenever `rhs` is
/// negative regardless of `lhs`'s own sign, which is wrong for negative `lhs`.
#[inline(always)]
pub unsafe fn _mm256_copysign_epi32x_v3(lhs: __m256i, rhs: __m256i) -> __m256i {
    let change_sign = _mm256_xor_si256(_mm256_srai_epi32(lhs, 31), _mm256_srai_epi32(rhs, 31));
    _mm256_sub_epi32(_mm256_xor_si256(lhs, change_sign), change_sign)
}

#[inline(always)]
pub unsafe fn _mm256_copysign_epi64x_v3(lhs: __m256i, rhs: __m256i) -> __m256i {
    let change_sign = _mm256_xor_si256(
        _mm256_cmpgt_epi64(rhs, _mm256_set1_epi64x(-1)), // rhs > -1 = rhs >= 0
        _mm256_cmpgt_epi64(lhs, _mm256_set1_epi64x(-1)), // lhs > -1 = lhs >= 0
    );

    _mm256_add_epi64(
        _mm256_xor_si256(lhs, change_sign), // invert lhs if change_sign is true
        _mm256_srli_epi64(change_sign, 63), // 1 if true, 0 if false, to correct for two's complement
    )
}
