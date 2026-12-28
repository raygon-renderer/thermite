use super::*;

use crate::backend::x86_v1::registers::{F32x4V1, F64x2V1};

/// Float `min`/`max` steps for the horizontal reductions, with the lane-wise NaN and
/// signed-zero rules under `strict_ieee754`. The `ssx`/`sdx` forms only define lane 0.
macro_rules! decl_reduce_min_max {
    ($($reg:ty: $vec:ty => $fix:ident, $packed:ident as $packed_name:ident, $single:ident as $single_name:ident;)*) => {$(
        #[inline(always)]
        pub unsafe fn $packed_name(lhs: $vec, rhs: $vec) -> $vec {
            unsafe { $fix::<$reg>(lhs, rhs, $packed(lhs, rhs)) }
        }

        #[inline(always)]
        pub unsafe fn $single_name(lhs: $vec, rhs: $vec) -> $vec {
            #[cfg(feature = "strict_ieee754")]
            unsafe {
                $packed_name(lhs, rhs)
            }
            #[cfg(not(feature = "strict_ieee754"))]
            unsafe {
                $single(lhs, rhs)
            }
        }
    )*};
}

decl_reduce_min_max! {
    F32x4V1: __m128 => fix_min, _mm_min_ps as _mm_fmin_psx_v1, _mm_min_ss as _mm_fmin_ssx_v1;
    F32x4V1: __m128 => fix_max, _mm_max_ps as _mm_fmax_psx_v1, _mm_max_ss as _mm_fmax_ssx_v1;
    F64x2V1: __m128d => fix_min, _mm_min_pd as _mm_fmin_pdx_v1, _mm_min_sd as _mm_fmin_sdx_v1;
    F64x2V1: __m128d => fix_max, _mm_max_pd as _mm_fmax_pdx_v1, _mm_max_sd as _mm_fmax_sdx_v1;
}

// NOTE: The blendv polyfill is a full bitwise select, so every mask must be
// lane-uniform (all-ones/all-zeros). Raw operands are sign-broadcast with the
// `signbits` helpers; comparison results are already lane-uniform.

// SSE2 Version
#[inline(always)]
pub unsafe fn _mm_adds_epi32x_v1(lhs: __m128i, rhs: __m128i) -> __m128i {
    let res = _mm_add_epi32(lhs, rhs);

    _mm_blendv_epi8x_v1(
        res,
        _mm_blendv_epi8x_v1(
            _mm_set1_epi32(i32::MIN),
            _mm_set1_epi32(i32::MAX),
            _mm_signbits_epi32x_v1(res),
        ),
        _mm_xor_si128(_mm_signbits_epi32x_v1(rhs), _mm_cmpgt_epi32(lhs, res)),
    )
}

// SSE2 Version
#[inline(always)]
pub unsafe fn _mm_subs_epi32x_v1(lhs: __m128i, rhs: __m128i) -> __m128i {
    let res = _mm_sub_epi32(lhs, rhs);

    _mm_blendv_epi8x_v1(
        res,
        _mm_blendv_epi8x_v1(
            _mm_set1_epi32(i32::MIN),
            _mm_set1_epi32(i32::MAX),
            _mm_signbits_epi32x_v1(res),
        ),
        _mm_xor_si128(_mm_cmpgt_epi32(rhs, _mm_setzero_si128()), _mm_cmpgt_epi32(lhs, res)),
    )
}

#[inline(always)]
pub unsafe fn _mm_adds_epi64x_v1(lhs: __m128i, rhs: __m128i) -> __m128i {
    let res = _mm_add_epi64(lhs, rhs);

    _mm_blendv_epi8x_v1(
        res,
        _mm_blendv_epi8x_v1(
            _mm_set1_epi64x(i64::MIN),
            _mm_set1_epi64x(i64::MAX),
            _mm_signbits_epi64x_v1(res),
        ),
        _mm_xor_si128(_mm_signbits_epi64x_v1(rhs), _mm_cmpgt_epi64x_v1(lhs, res)),
    )
}

#[inline(always)]
pub unsafe fn _mm_subs_epi64x_v1(lhs: __m128i, rhs: __m128i) -> __m128i {
    let res = _mm_sub_epi64(lhs, rhs);

    _mm_blendv_epi8x_v1(
        res,
        _mm_blendv_epi8x_v1(
            _mm_set1_epi64x(i64::MIN),
            _mm_set1_epi64x(i64::MAX),
            _mm_signbits_epi64x_v1(res),
        ),
        _mm_xor_si128(
            _mm_cmpgt_epi64x_v1(rhs, _mm_setzero_si128()),
            _mm_cmpgt_epi64x_v1(lhs, res),
        ),
    )
}

// ---------------------------------------------------------------------------
// Rounding (SSE4.1 `roundps`/`roundpd` polyfills)
//
// All of these use the classic "magic number" trick: adding and subtracting
// 2^23 (f32) / 2^52 (f64) forces the FPU to round to an integer in the
// current rounding mode (assumed round-to-nearest-even, the Rust default).
// Values with |x| >= 2^23 / 2^52 are already integral and are passed through,
// which also handles NaN and infinity (the `cmplt` is false for NaN).
// ---------------------------------------------------------------------------

/// POLYFILL: `_mm_round_ps(v, _MM_FROUND_TO_NEAREST_INT)`, rounding half to even.
#[inline(always)]
pub unsafe fn _mm_round_psx_v1(value: __m128) -> __m128 {
    let neg_zero = _mm_set1_ps(-0.0);
    let magic = _mm_set1_ps(8388608.0); // 2^23

    let sign = _mm_and_ps(value, neg_zero);
    let abs = _mm_andnot_ps(neg_zero, value);

    // round |v|, then restore the sign (also turns -0.4 into -0.0, not +0.0)
    let rounded = _mm_sub_ps(_mm_add_ps(abs, magic), magic);
    let rounded = _mm_or_ps(rounded, sign);

    // |v| < 2^23: rounded, else (already integral, inf, NaN): passthrough
    _mm_blendv_psx_v1(value, rounded, _mm_cmplt_ps(abs, magic))
}

/// POLYFILL: `_mm_floor_ps`
#[inline(always)]
pub unsafe fn _mm_floor_psx_v1(value: __m128) -> __m128 {
    let rounded = _mm_round_psx_v1(value);
    // subtract 1 where we rounded up
    _mm_sub_ps(rounded, _mm_and_ps(_mm_cmpgt_ps(rounded, value), _mm_set1_ps(1.0)))
}

/// POLYFILL: `_mm_ceil_ps`
///
/// Implemented as `-floor(-v)` rather than `round + 1` correction: the additive
/// form computes `-0.0 + 0.0` for inputs in `[-0.5, -0.0]` and loses the sign
/// of zero (IEEE: `ceil(-0.5)` is `-0.0`).
#[inline(always)]
pub unsafe fn _mm_ceil_psx_v1(value: __m128) -> __m128 {
    let neg_zero = _mm_set1_ps(-0.0);
    _mm_xor_ps(_mm_floor_psx_v1(_mm_xor_ps(value, neg_zero)), neg_zero)
}

/// POLYFILL: `_mm_round_ps(v, _MM_FROUND_TO_ZERO)`. Truncates via `floor(|v|)` with the sign restored.
#[inline(always)]
pub unsafe fn _mm_trunc_psx_v1(value: __m128) -> __m128 {
    let neg_zero = _mm_set1_ps(-0.0);
    let magic = _mm_set1_ps(8388608.0); // 2^23

    let sign = _mm_and_ps(value, neg_zero);
    let abs = _mm_andnot_ps(neg_zero, value);

    let rounded = _mm_sub_ps(_mm_add_ps(abs, magic), magic);
    let rounded = _mm_blendv_psx_v1(abs, rounded, _mm_cmplt_ps(abs, magic));

    // floor(|v|): subtract 1 where we rounded up
    let trunced = _mm_sub_ps(rounded, _mm_and_ps(_mm_cmpgt_ps(rounded, abs), _mm_set1_ps(1.0)));

    _mm_or_ps(trunced, sign)
}

/// POLYFILL: `_mm_round_pd(v, _MM_FROUND_TO_NEAREST_INT)`, rounding half to even.
#[inline(always)]
pub unsafe fn _mm_round_pdx_v1(value: __m128d) -> __m128d {
    let neg_zero = _mm_set1_pd(-0.0);
    let magic = _mm_set1_pd(4503599627370496.0); // 2^52

    let sign = _mm_and_pd(value, neg_zero);
    let abs = _mm_andnot_pd(neg_zero, value);

    let rounded = _mm_sub_pd(_mm_add_pd(abs, magic), magic);
    let rounded = _mm_or_pd(rounded, sign);

    _mm_blendv_pdx_v1(value, rounded, _mm_cmplt_pd(abs, magic))
}

/// POLYFILL: `_mm_floor_pd`
#[inline(always)]
pub unsafe fn _mm_floor_pdx_v1(value: __m128d) -> __m128d {
    let rounded = _mm_round_pdx_v1(value);
    _mm_sub_pd(rounded, _mm_and_pd(_mm_cmpgt_pd(rounded, value), _mm_set1_pd(1.0)))
}

/// POLYFILL: `_mm_ceil_pd`. See [`_mm_ceil_psx_v1`] for why this is `-floor(-v)`.
#[inline(always)]
pub unsafe fn _mm_ceil_pdx_v1(value: __m128d) -> __m128d {
    let neg_zero = _mm_set1_pd(-0.0);
    _mm_xor_pd(_mm_floor_pdx_v1(_mm_xor_pd(value, neg_zero)), neg_zero)
}

/// POLYFILL: `_mm_round_pd(v, _MM_FROUND_TO_ZERO)`. Truncates via `floor(|v|)` with the sign restored.
#[inline(always)]
pub unsafe fn _mm_trunc_pdx_v1(value: __m128d) -> __m128d {
    let neg_zero = _mm_set1_pd(-0.0);
    let magic = _mm_set1_pd(4503599627370496.0); // 2^52

    let sign = _mm_and_pd(value, neg_zero);
    let abs = _mm_andnot_pd(neg_zero, value);

    let rounded = _mm_sub_pd(_mm_add_pd(abs, magic), magic);
    let rounded = _mm_blendv_pdx_v1(abs, rounded, _mm_cmplt_pd(abs, magic));

    let trunced = _mm_sub_pd(rounded, _mm_and_pd(_mm_cmpgt_pd(rounded, abs), _mm_set1_pd(1.0)));

    _mm_or_pd(trunced, sign)
}

// ---------------------------------------------------------------------------
// 32-bit integer division through f64, two lanes per `divpd`
// ---------------------------------------------------------------------------

/// Truncating `i32` division through f64, exact for every pair: a non-integer
/// quotient is at least `1 / |b|` from an integer, and one f64 rounding moves it at
/// most `2^-21 / |b|`. `MIN / -1` (`2^31`) converts to `0x80000000`, the wrapped
/// `MIN`. A zero divisor's infinity or NaN is masked to `x / 0 == 0`.
#[inline(always)]
pub unsafe fn _mm_div_epi32x_v1(a: __m128i, b: __m128i) -> __m128i {
    let lo = _mm_cvttpd_epi32(_mm_div_pd(_mm_cvtepi32_pd(a), _mm_cvtepi32_pd(b)));
    let hi = _mm_cvttpd_epi32(_mm_div_pd(
        _mm_cvtepi32_pd(_mm_shuffle_epi32::<0b11_10_11_10>(a)),
        _mm_cvtepi32_pd(_mm_shuffle_epi32::<0b11_10_11_10>(b)),
    ));
    _mm_andnot_si128(_mm_cmpeq_epi32(b, _mm_setzero_si128()), _mm_unpacklo_epi64(lo, hi))
}

/// Truncating `u32` division through f64 on SSE2, exact by the same bound
/// (`2^-20 / b`). Inputs are biased in (`x ^ 2^31` converted signed, `+ 2^31`).
///
/// SSE2 has no `roundpd`, but none is needed: a quotient reaches `2^31` only when
/// `b == 1`, where it is an integer, so subtracting `2^32` there makes a plain
/// truncating convert exact on every lane. A zero divisor is masked to 0.
#[inline(always)]
pub unsafe fn _mm_div_epu32x_v1(a: __m128i, b: __m128i) -> __m128i {
    let sign = _mm_set1_epi32(i32::MIN);
    let two31 = _mm_set1_pd(2147483648.0);
    let two32 = _mm_set1_pd(4294967296.0);
    let ab = _mm_xor_si128(a, sign);
    let bb = _mm_xor_si128(b, sign);

    let lo = _mm_div_pd(
        _mm_add_pd(_mm_cvtepi32_pd(ab), two31),
        _mm_add_pd(_mm_cvtepi32_pd(bb), two31),
    );
    let lo = _mm_cvttpd_epi32(_mm_sub_pd(lo, _mm_and_pd(_mm_cmpge_pd(lo, two31), two32)));

    let hi = _mm_div_pd(
        _mm_add_pd(_mm_cvtepi32_pd(_mm_shuffle_epi32::<0b11_10_11_10>(ab)), two31),
        _mm_add_pd(_mm_cvtepi32_pd(_mm_shuffle_epi32::<0b11_10_11_10>(bb)), two31),
    );
    let hi = _mm_cvttpd_epi32(_mm_sub_pd(hi, _mm_and_pd(_mm_cmpge_pd(hi, two31), two32)));

    _mm_andnot_si128(_mm_cmpeq_epi32(b, _mm_setzero_si128()), _mm_unpacklo_epi64(lo, hi))
}

// ---------------------------------------------------------------------------
// 8-bit division by reciprocal, bytes split by position in the dword
// ---------------------------------------------------------------------------

/// Truncating `u8` division as `trunc((a + 0.5) * rcpps(b))`, exact for every pair.
/// Write `a = n * b + r`. Then `(a + 0.5) / b` lies in `[n + 0.5 / b, n + 1 - 0.5 / b]`,
/// and `rcpps` (relative error `<= 1.5 * 2^-12`) moves the product at most `0.094 / b`.
///
/// The four bytes of each dword are split by position instead of widened. Byte `k`
/// enters as `x & (0xFF << 8k)` (byte 3 as `x >> 24`): the value times `2^8k`, exact
/// in f32, with the half offset scaled to match, so the scale cancels in the quotient
/// and the relative `rcpps` bound is unchanged. The low byte of each quotient is
/// shifted back into place with no packs. A zero divisor's `0x80000000` keeps 0 in
/// that byte (`x / 0 == 0`).
#[inline(always)]
pub unsafe fn _mm_div_epu8x_v1(a: __m128i, b: __m128i) -> __m128i {
    let m0 = _mm_set1_epi32(0xFF);
    let m1 = _mm_set1_epi32(0xFF00);
    let m2 = _mm_set1_epi32(0xFF_0000);
    let half = _mm_set1_ps(0.5);
    macro_rules! chunk {
        ($a:expr, $b:expr, $half:expr) => {
            _mm_cvttps_epi32(_mm_mul_ps(
                _mm_add_ps(_mm_cvtepi32_ps($a), $half),
                _mm_rcp_ps(_mm_cvtepi32_ps($b)),
            ))
        };
    }

    let q0 = chunk!(_mm_and_si128(a, m0), _mm_and_si128(b, m0), half);
    let q1 = chunk!(_mm_and_si128(a, m1), _mm_and_si128(b, m1), _mm_set1_ps(128.0));
    let q2 = chunk!(_mm_and_si128(a, m2), _mm_and_si128(b, m2), _mm_set1_ps(32768.0));
    let q3 = chunk!(_mm_srli_epi32::<24>(a), _mm_srli_epi32::<24>(b), half);
    _mm_or_si128(
        _mm_or_si128(_mm_and_si128(q0, m0), _mm_slli_epi32::<8>(q1)),
        _mm_or_si128(_mm_slli_epi32::<16>(q2), _mm_slli_epi32::<24>(q3)),
    )
}

/// Truncating `i8` division on magnitudes through [`_mm_div_epu8x_v1`]:
/// `|x| = min_epu8(x, -x)` maps `-128` to `0x80`, the right magnitude as unsigned,
/// and `(q ^ s) - s` with `s = (a ^ b) < 0` restores the sign. `128.5 * 1.5 * 2^-12`
/// is well under the `0.5` margin, so every pair is exact.
///
/// `MIN / -1` gives the magnitude `0x80` with no negation: the wrapped `MIN`. A
/// zero divisor's quotient is 0 and stays 0 through the negation (`x / 0 == 0`).
#[inline(always)]
pub unsafe fn _mm_div_epi8x_v1(a: __m128i, b: __m128i) -> __m128i {
    let z = _mm_setzero_si128();
    let q = _mm_div_epu8x_v1(_mm_min_epu8(a, _mm_sub_epi8(z, a)), _mm_min_epu8(b, _mm_sub_epi8(z, b)));
    let s = _mm_cmpgt_epi8(z, _mm_xor_si128(a, b));
    _mm_sub_epi8(_mm_xor_si128(q, s), s)
}

// ---------------------------------------------------------------------------
// 16-bit integer division through f32, even and odd lanes apart
// ---------------------------------------------------------------------------

/// Truncating `i16` division through f32, exact for every pair: a non-integer
/// quotient is at least `1 / |b|` from an integer, and one f32 rounding moves it at
/// most `2^-8 / |b|`. Even lanes enter as `x << 16`, odd lanes as `x & 0xFFFF0000`:
/// both are the value times `2^16`, exact in f32, and the scale cancels.
///
/// The low half of each dword quotient is the result. `MIN / -1` (`32768`) keeps
/// `0x8000`, the wrapped `MIN`; a zero divisor's `0x80000000` keeps 0 (`x / 0 == 0`).
#[inline(always)]
pub unsafe fn _mm_div_epi16x_v1(a: __m128i, b: __m128i) -> __m128i {
    let hi = _mm_set1_epi32(0xFFFF_0000u32 as i32);
    let even = _mm_cvttps_epi32(_mm_div_ps(
        _mm_cvtepi32_ps(_mm_slli_epi32::<16>(a)),
        _mm_cvtepi32_ps(_mm_slli_epi32::<16>(b)),
    ));
    let odd = _mm_cvttps_epi32(_mm_div_ps(
        _mm_cvtepi32_ps(_mm_and_si128(a, hi)),
        _mm_cvtepi32_ps(_mm_and_si128(b, hi)),
    ));
    _mm_or_si128(_mm_andnot_si128(hi, even), _mm_slli_epi32::<16>(odd))
}

/// Truncating `u16` division through f32, exact as [`_mm_div_epi16x_v1`]
/// (`2^-7 / b`). Even lanes enter as `x & 0xFFFF`, odd lanes as `x >> 16`. A zero
/// divisor's `0x80000000` keeps 0 in the low half (`x / 0 == 0`).
#[inline(always)]
pub unsafe fn _mm_div_epu16x_v1(a: __m128i, b: __m128i) -> __m128i {
    let lo = _mm_set1_epi32(0xFFFF);
    let even = _mm_cvttps_epi32(_mm_div_ps(
        _mm_cvtepi32_ps(_mm_and_si128(a, lo)),
        _mm_cvtepi32_ps(_mm_and_si128(b, lo)),
    ));
    let odd = _mm_cvttps_epi32(_mm_div_ps(
        _mm_cvtepi32_ps(_mm_srli_epi32::<16>(a)),
        _mm_cvtepi32_ps(_mm_srli_epi32::<16>(b)),
    ));
    _mm_or_si128(_mm_and_si128(even, lo), _mm_slli_epi32::<16>(odd))
}

// ---------------------------------------------------------------------------
// 32-bit signed helpers (SSSE3 `pabsd`/`psignd` replacements)
// ---------------------------------------------------------------------------

/// POLYFILL: `_mm_abs_epi32`
#[inline(always)]
pub unsafe fn _mm_abs_epi32x_v1(value: __m128i) -> __m128i {
    let m = _mm_srai_epi32(value, 31);
    _mm_sub_epi32(_mm_xor_si128(value, m), m)
}

/// POLYFILL: true `copysign` for `i32` lanes, the magnitude of `lhs` with the
/// sign of `rhs` (negates `lhs` exactly where the signs differ).
#[inline(always)]
pub unsafe fn _mm_copysign_epi32x_v1(lhs: __m128i, rhs: __m128i) -> __m128i {
    let change_sign = _mm_xor_si128(_mm_srai_epi32(lhs, 31), _mm_srai_epi32(rhs, 31));
    _mm_sub_epi32(_mm_xor_si128(lhs, change_sign), change_sign)
}

/// POLYFILL: three-valued signum for `i32` lanes (-1 / 0 / +1), matching Rust `i32::signum`.
#[inline(always)]
pub unsafe fn _mm_signum_epi32x_v1(value: __m128i) -> __m128i {
    let zero = _mm_setzero_si128();
    let lt = _mm_cmpgt_epi32(zero, value); // -1 where value < 0
    let gt = _mm_cmpgt_epi32(value, zero); // -1 where value > 0
    _mm_sub_epi32(lt, gt)
}

#[inline(always)]
pub unsafe fn zero4_v1(value: __m128) -> __m128 {
    // Mask: [0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0x00000000]
    // value & mask -> clears the top lane
    let mask = _mm_castsi128_ps(_mm_setr_epu32x(!0, !0, !0, 0));

    _mm_and_ps(value, mask)
}

#[inline(always)]
pub unsafe fn one4_v1(value: __m128) -> __m128 {
    let mask = _mm_castsi128_ps(_mm_setr_epu32x(!0, !0, !0, 0));
    let top_one = _mm_setr_ps(0.0, 0.0, 0.0, 1.0);
    _mm_or_ps(_mm_and_ps(value, mask), top_one)
}

/// Borrowed from glam
#[inline(always)]
pub unsafe fn dot3_v1(lhs: __m128, rhs: __m128) -> f32 {
    let x2_y2_z2_w2 = _mm_mul_ps(lhs, rhs);
    let y2_0_0_0 = _mm_shuffle_ps(x2_y2_z2_w2, x2_y2_z2_w2, 0b00_00_00_01);
    let z2_0_0_0 = _mm_shuffle_ps(x2_y2_z2_w2, x2_y2_z2_w2, 0b00_00_00_10);
    let x2y2_0_0_0 = _mm_add_ss(x2_y2_z2_w2, y2_0_0_0);
    _mm_cvtss_f32(_mm_add_ss(x2y2_0_0_0, z2_0_0_0))
}

// // https://stackoverflow.com/a/76436268/2083075
// #[inline(always)]
// pub unsafe fn _mm_mullo_epi64x_v1(lhs: __m128i, rhs: __m128i) -> __m128i {
//     let bswap = _mm_shuffle_epi32(rhs, 0xB1);
//     let prodlh = _mm_mullo_epi32x_v1(lhs, bswap);

//     let prodlh2 = _mm_srli_epi64(prodlh, 32);
//     let prodlh3 = _mm_add_epi32(prodlh2, prodlh);
//     let prodlh4 = _mm_and_si128(prodlh3, _mm_set1_epi64x(0x00000000FFFFFFFF));

//     let prodll = _mm_mul_epu32(lhs, rhs);
//     let prod = _mm_add_epi64(prodll, prodlh4);

//     prod
// }

// derived from LLVM output
#[inline(always)]
pub unsafe fn _mm_mullo_epi64x_v1(xmm0: __m128i, xmm1: __m128i) -> __m128i {
    let xmm2 = _mm_srli_epi64(xmm1, 32);
    let xmm3 = _mm_srli_epi64(xmm0, 32);

    let xmm2 = _mm_mul_epu32(xmm2, xmm0);
    let xmm3 = _mm_mul_epu32(xmm1, xmm3);

    let xmm2 = _mm_add_epi64(xmm3, xmm2);
    let xmm2 = _mm_slli_epi64(xmm2, 32);

    let xmm0 = _mm_mul_epu32(xmm1, xmm0);
    let xmm0 = _mm_add_epi64(xmm0, xmm2);

    xmm0
}

// https://stackoverflow.com/a/17268337/2083075
#[inline(always)]
pub unsafe fn _mm_mullo_epi32x_v1(xmm0: __m128i, xmm1: __m128i) -> __m128i {
    let a13 = _mm_shuffle_epi32(xmm0, 0xF5); // (-,a3,-,a1)
    let b13 = _mm_shuffle_epi32(xmm1, 0xF5); // (-,b3,-,b1)
    let prod02 = _mm_mul_epu32(xmm0, xmm1); // (-,a2*b2,-,a0*b0)
    let prod13 = _mm_mul_epu32(a13, b13); // (-,a3*b3,-,a1*b1)
    let prod01 = _mm_unpacklo_epi32(prod02, prod13); // (-,-,a1*b1,a0*b0)
    let prod23 = _mm_unpackhi_epi32(prod02, prod13); // (-,-,a3*b3,a2*b2)
    let prod = _mm_unpacklo_epi64(prod01, prod23); // (ab3,ab2,ab1,ab0)

    prod
}

#[inline(always)]
pub unsafe fn _mm_mul_epi32_v1(a: __m128i, b: __m128i) -> __m128i {
    // 1. Perform the unsigned multiplication
    // Result contains: [ (u64)a[2]*b[2], (u64)a[0]*b[0] ]
    let prod = _mm_mul_epu32(a, b);

    // 2. Generate sign masks (0xFFFFFFFF if negative, 0x00000000 if positive)
    // We use srai to smear the sign bit across the lane
    let a_sign = _mm_srai_epi32(a, 31);
    let b_sign = _mm_srai_epi32(b, 31);

    // 3. Mask the operands
    // If a is negative, we capture b. If b is negative, we capture a.
    let a_correction = _mm_and_si128(a_sign, b);
    let b_correction = _mm_and_si128(b_sign, a);

    // 4. Sum the corrections
    let correction = _mm_add_epi32(a_correction, b_correction);

    // 5. Apply the shift factor (<< 32)
    // We need to subtract (corr * 2^32).
    // _mm_slli_epi64 shifts the 64-bit elements.
    // This moves the correction terms for indices 0 and 2 into the
    // upper 32 bits of the 64-bit result slots, matching the formula.
    // (Data in indices 1 and 3 is shifted out/overwritten, which is desired).
    // 6. Subtract correction from the unsigned product
    _mm_sub_epi64(prod, _mm_slli_epi64(correction, 32))
}

#[inline(always)]
pub unsafe fn _mm_copysign_epi64x_v1(lhs: __m128i, rhs: __m128i) -> __m128i {
    let change_sign = _mm_xor_si128(
        _mm_cmpgt_epi64x_v1(rhs, _mm_set1_epi64x(-1)), // rhs > -1 = rhs >= 0
        _mm_cmpgt_epi64x_v1(lhs, _mm_set1_epi64x(-1)), // lhs > -1 = lhs >= 0
    );

    _mm_add_epi64(
        _mm_xor_si128(lhs, change_sign), // invert lhs if change_sign is true
        _mm_srli_epi64(change_sign, 63), // 1 if true, 0 if false, to correct for two's complement
    )
}
