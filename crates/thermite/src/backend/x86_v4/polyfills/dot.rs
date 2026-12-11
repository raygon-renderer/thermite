//! Widening dot-accumulate on AVX-512 (see the x86-v1 module for the naming). With
//! AVX512-VNNI in the compiled tier, `u8 x i8` / `i8 x u8` quads are `vpdpbusd(s)` and
//! `i16 x i16` pairs `vpdpwssd(s)`, at every width (VL). The other mixes keep the
//! polyfills. 512-bit polyfills are the AVX2 forms at full width.

#![allow(unsafe_op_in_unsafe_fn)]

use crate::backend::x86::avx512f::avx512bw::*;
use crate::backend::x86::avx512f::avx512vnni::*;
use crate::backend::x86::avx512f::*;
use crate::backend::x86_v3::polyfills::{
    _mm_dpb_epi32x_v3, _mm_dpb_relaxed_epi32x_v3, _mm_dpbs_epi32x_v3, _mm_dpw_epi32x_v3, _mm_dpws_epi32x_v3,
    _mm256_dpb_epi32x_v3, _mm256_dpb_relaxed_epi32x_v3, _mm256_dpbs_epi32x_v3, _mm256_dpw_epi32x_v3,
    _mm256_dpws_epi32x_v3,
};
use crate::backend::x86_v4::{Avx512Features, DefaultAvx512 as F};

const VNNI: bool = <F as Avx512Features>::AVX512VNNI;

// 128/256-bit: VNNI where it covers the mix, else the v3 forms (which add AVX-VNNI-INT8/16
// when those are compiled in).
macro_rules! vl_forms {
    ($t:ty, $dpb:ident, $dpbs:ident, $rel:ident, $dpw:ident, $dpws:ident;
     $busd:ident, $busds:ident, $wssd:ident, $wssds:ident;
     $v3_dpb:ident, $v3_dpbs:ident, $v3_rel:ident, $v3_dpw:ident, $v3_dpws:ident) => {
        #[inline(always)]
        pub unsafe fn $dpb<const SA: bool, const SB: bool>(src: $t, a: $t, b: $t) -> $t {
            if const { VNNI && !SA && SB } {
                $busd(src, a, b)
            } else if const { VNNI && SA && !SB } {
                $busd(src, b, a)
            } else {
                $v3_dpb::<SA, SB>(src, a, b)
            }
        }

        #[inline(always)]
        pub unsafe fn $dpbs<const SA: bool, const SB: bool>(src: $t, a: $t, b: $t) -> Option<$t> {
            if const { VNNI && !SA && SB } {
                Some($busds(src, a, b))
            } else if const { VNNI && SA && !SB } {
                Some($busds(src, b, a))
            } else {
                $v3_dpbs::<SA, SB>(src, a, b)
            }
        }

        #[inline(always)]
        pub unsafe fn $rel<const SA: bool, const SB: bool>(src: $t, a: $t, b: $t) -> $t {
            if const { VNNI && SA != SB } {
                $dpb::<SA, SB>(src, a, b)
            } else {
                $v3_rel::<SA, SB>(src, a, b)
            }
        }

        #[inline(always)]
        pub unsafe fn $dpw<const SA: bool, const SB: bool>(src: $t, a: $t, b: $t) -> $t {
            if const { VNNI && SA && SB } {
                $wssd(src, a, b)
            } else {
                $v3_dpw::<SA, SB>(src, a, b)
            }
        }

        #[inline(always)]
        pub unsafe fn $dpws<const SA: bool, const SB: bool>(src: $t, a: $t, b: $t) -> Option<$t> {
            if const { VNNI && SA && SB } {
                Some($wssds(src, a, b))
            } else {
                $v3_dpws::<SA, SB>(src, a, b)
            }
        }
    };
}

vl_forms!(__m128i, _mm_dpb_epi32x_v4, _mm_dpbs_epi32x_v4, _mm_dpb_relaxed_epi32x_v4, _mm_dpw_epi32x_v4, _mm_dpws_epi32x_v4;
    _mm_dpbusd_epi32, _mm_dpbusds_epi32, _mm_dpwssd_epi32, _mm_dpwssds_epi32;
    _mm_dpb_epi32x_v3, _mm_dpbs_epi32x_v3, _mm_dpb_relaxed_epi32x_v3, _mm_dpw_epi32x_v3, _mm_dpws_epi32x_v3);

vl_forms!(__m256i, _mm256_dpb_epi32x_v4, _mm256_dpbs_epi32x_v4, _mm256_dpb_relaxed_epi32x_v4, _mm256_dpw_epi32x_v4, _mm256_dpws_epi32x_v4;
    _mm256_dpbusd_epi32, _mm256_dpbusds_epi32, _mm256_dpwssd_epi32, _mm256_dpwssds_epi32;
    _mm256_dpb_epi32x_v3, _mm256_dpbs_epi32x_v3, _mm256_dpb_relaxed_epi32x_v3, _mm256_dpw_epi32x_v3, _mm256_dpws_epi32x_v3);

/// The even (`ODD = false`) or odd byte of each `i16` lane, zero- or sign-extended.
#[inline(always)]
unsafe fn bytes_epi16<const S: bool, const ODD: bool>(x: __m512i) -> __m512i {
    if const { S && ODD } {
        _mm512_srai_epi16::<8>(x)
    } else if const { S } {
        _mm512_srai_epi16::<8>(_mm512_slli_epi16::<8>(x))
    } else if const { ODD } {
        _mm512_srli_epi16::<8>(x)
    } else {
        _mm512_and_si512(x, _mm512_set1_epi16(0x00ff))
    }
}

/// Byte quads, exact.
#[inline(always)]
pub unsafe fn _mm512_dpb_epi32x_v4<const SA: bool, const SB: bool>(src: __m512i, a: __m512i, b: __m512i) -> __m512i {
    if const { VNNI && !SA && SB } {
        _mm512_dpbusd_epi32(src, a, b)
    } else if const { VNNI && SA && !SB } {
        _mm512_dpbusd_epi32(src, b, a)
    } else {
        let even = _mm512_madd_epi16(bytes_epi16::<SA, false>(a), bytes_epi16::<SB, false>(b));
        let odd = _mm512_madd_epi16(bytes_epi16::<SA, true>(a), bytes_epi16::<SB, true>(b));
        _mm512_add_epi32(src, _mm512_add_epi32(even, odd))
    }
}

/// Byte quads, saturating. `None` when VNNI does not cover the mix.
#[inline(always)]
pub unsafe fn _mm512_dpbs_epi32x_v4<const SA: bool, const SB: bool>(
    src: __m512i,
    a: __m512i,
    b: __m512i,
) -> Option<__m512i> {
    if const { VNNI && !SA && SB } {
        Some(_mm512_dpbusds_epi32(src, a, b))
    } else if const { VNNI && SA && !SB } {
        Some(_mm512_dpbusds_epi32(src, b, a))
    } else {
        None
    }
}

/// Relaxed byte quads through `vpmaddubsw` (see `_mm_dpb_relaxed_epi32x_v2`). There is no
/// 512-bit `vpsignb`, so `i8 x i8` takes the exact form.
#[inline(always)]
pub unsafe fn _mm512_dpb_relaxed_epi32x_v4<const SA: bool, const SB: bool>(
    src: __m512i,
    a: __m512i,
    b: __m512i,
) -> __m512i {
    if const { (VNNI && SA != SB) || (SA && SB) } {
        return _mm512_dpb_epi32x_v4::<SA, SB>(src, a, b);
    }
    let pairs = if const { !SA } {
        _mm512_maddubs_epi16(a, b)
    } else {
        _mm512_maddubs_epi16(b, a)
    };
    _mm512_add_epi32(src, _mm512_madd_epi16(pairs, _mm512_set1_epi16(1)))
}

/// Word pairs, wrapping (see `_mm_dpw_epi32x_v1`).
#[inline(always)]
pub unsafe fn _mm512_dpw_epi32x_v4<const SA: bool, const SB: bool>(src: __m512i, a: __m512i, b: __m512i) -> __m512i {
    if const { VNNI && SA && SB } {
        return _mm512_dpwssd_epi32(src, a, b);
    }
    let ones = _mm512_set1_epi16(1);
    let mut p = _mm512_madd_epi16(a, b);
    if const { !SA } {
        let fix = _mm512_madd_epi16(_mm512_and_si512(b, _mm512_srai_epi16::<15>(a)), ones);
        p = _mm512_add_epi32(p, _mm512_slli_epi32::<16>(fix));
    }
    if const { !SB } {
        let fix = _mm512_madd_epi16(_mm512_and_si512(a, _mm512_srai_epi16::<15>(b)), ones);
        p = _mm512_add_epi32(p, _mm512_slli_epi32::<16>(fix));
    }
    _mm512_add_epi32(src, p)
}

/// Word pairs, saturating. `None` when VNNI does not cover the mix.
#[inline(always)]
pub unsafe fn _mm512_dpws_epi32x_v4<const SA: bool, const SB: bool>(
    src: __m512i,
    a: __m512i,
    b: __m512i,
) -> Option<__m512i> {
    if const { VNNI && SA && SB } {
        Some(_mm512_dpwssds_epi32(src, a, b))
    } else {
        None
    }
}
