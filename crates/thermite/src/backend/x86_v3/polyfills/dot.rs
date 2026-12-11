//! Widening dot-accumulate on 256-bit registers, AVX2: the 256-bit forms of the x86-v1
//! exact and x86-v2 relaxed functions (see those modules for the derivations).
//!
//! With `avxvnni` (and `avxvnniint8` / `avxvnniint16` for the other signedness mixes)
//! enabled at compile time, the matching single VEX instruction replaces the polyfill.

use super::*;

#[cfg(target_arch = "x86")]
use core::arch::x86 as cx;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64 as cx;

/// Byte quads, exact: the single VEX instruction where enabled, else `_mm_dpb_epi32x_v1`.
#[inline(always)]
pub unsafe fn _mm_dpb_epi32x_v3<const SA: bool, const SB: bool>(src: __m128i, a: __m128i, b: __m128i) -> __m128i {
    #[cfg(target_feature = "avxvnni")]
    if const { !SA && SB } {
        return cx::_mm_dpbusd_avx_epi32(src, a, b);
    } else if const { SA && !SB } {
        return cx::_mm_dpbusd_avx_epi32(src, b, a);
    }
    #[cfg(target_feature = "avxvnniint8")]
    if const { SA && SB } {
        return cx::_mm_dpbssd_epi32(src, a, b);
    } else if const { !SA && !SB } {
        return cx::_mm_dpbuud_epi32(src, a, b);
    }
    _mm_dpb_epi32x_v1::<SA, SB>(src, a, b)
}

/// Saturating byte quads (128-bit `_mm256_dpbs_epi32x_v3`).
#[inline(always)]
pub unsafe fn _mm_dpbs_epi32x_v3<const SA: bool, const SB: bool>(
    src: __m128i,
    a: __m128i,
    b: __m128i,
) -> Option<__m128i> {
    #[cfg(target_feature = "avxvnni")]
    if const { !SA && SB } {
        return Some(cx::_mm_dpbusds_avx_epi32(src, a, b));
    } else if const { SA && !SB } {
        return Some(cx::_mm_dpbusds_avx_epi32(src, b, a));
    }
    #[cfg(target_feature = "avxvnniint8")]
    if const { SA && SB } {
        return Some(cx::_mm_dpbssds_epi32(src, a, b));
    } else if const { !SA && !SB } {
        return Some(cx::_mm_dpbuuds_epi32(src, a, b));
    }
    let _ = (src, a, b);
    None
}

/// Relaxed byte quads: the exact form when it is one instruction, else `pmaddubsw`.
#[inline(always)]
pub unsafe fn _mm_dpb_relaxed_epi32x_v3<const SA: bool, const SB: bool>(
    src: __m128i,
    a: __m128i,
    b: __m128i,
) -> __m128i {
    if const { cfg!(target_feature = "avxvnni") && SA != SB }
        || const { cfg!(target_feature = "avxvnniint8") && SA == SB }
    {
        return _mm_dpb_epi32x_v3::<SA, SB>(src, a, b);
    }
    _mm_dpb_relaxed_epi32x_v2::<SA, SB>(src, a, b)
}

/// Word pairs, wrapping: the single VEX instruction where enabled, else `_mm_dpw_epi32x_v1`.
#[inline(always)]
pub unsafe fn _mm_dpw_epi32x_v3<const SA: bool, const SB: bool>(src: __m128i, a: __m128i, b: __m128i) -> __m128i {
    #[cfg(target_feature = "avxvnni")]
    if const { SA && SB } {
        return cx::_mm_dpwssd_avx_epi32(src, a, b);
    }
    #[cfg(target_feature = "avxvnniint16")]
    if const { !SA && SB } {
        return cx::_mm_dpwusd_epi32(src, a, b);
    } else if const { SA && !SB } {
        return cx::_mm_dpwsud_epi32(src, a, b);
    } else if const { !SA && !SB } {
        return cx::_mm_dpwuud_epi32(src, a, b);
    }
    _mm_dpw_epi32x_v1::<SA, SB>(src, a, b)
}

/// Saturating word pairs (128-bit `_mm256_dpws_epi32x_v3`).
#[inline(always)]
pub unsafe fn _mm_dpws_epi32x_v3<const SA: bool, const SB: bool>(
    src: __m128i,
    a: __m128i,
    b: __m128i,
) -> Option<__m128i> {
    #[cfg(target_feature = "avxvnni")]
    if const { SA && SB } {
        return Some(cx::_mm_dpwssds_avx_epi32(src, a, b));
    }
    #[cfg(target_feature = "avxvnniint16")]
    if const { !SA && SB } {
        return Some(cx::_mm_dpwusds_epi32(src, a, b));
    } else if const { SA && !SB } {
        return Some(cx::_mm_dpwsuds_epi32(src, a, b));
    } else if const { !SA && !SB } {
        return Some(cx::_mm_dpwuuds_epi32(src, a, b));
    }
    let _ = (src, a, b);
    None
}

/// The even (`ODD = false`) or odd byte of each `i16` lane, zero- or sign-extended.
#[inline(always)]
unsafe fn bytes_epi16<const S: bool, const ODD: bool>(x: __m256i) -> __m256i {
    if const { S && ODD } {
        _mm256_srai_epi16::<8>(x)
    } else if const { S } {
        _mm256_srai_epi16::<8>(_mm256_slli_epi16::<8>(x))
    } else if const { ODD } {
        _mm256_srli_epi16::<8>(x)
    } else {
        _mm256_and_si256(x, _mm256_set1_epi16(0x00ff))
    }
}

/// Byte quads, exact for every signedness (256-bit `_mm_dpb_epi32x_v1`).
#[inline(always)]
pub unsafe fn _mm256_dpb_epi32x_v3<const SA: bool, const SB: bool>(src: __m256i, a: __m256i, b: __m256i) -> __m256i {
    #[cfg(target_feature = "avxvnni")]
    if const { !SA && SB } {
        return cx::_mm256_dpbusd_avx_epi32(src, a, b);
    } else if const { SA && !SB } {
        return cx::_mm256_dpbusd_avx_epi32(src, b, a);
    }
    #[cfg(target_feature = "avxvnniint8")]
    if const { SA && SB } {
        return cx::_mm256_dpbssd_epi32(src, a, b);
    } else if const { !SA && !SB } {
        return cx::_mm256_dpbuud_epi32(src, a, b);
    }

    let even = _mm256_madd_epi16(bytes_epi16::<SA, false>(a), bytes_epi16::<SB, false>(b));
    let odd = _mm256_madd_epi16(bytes_epi16::<SA, true>(a), bytes_epi16::<SB, true>(b));
    _mm256_add_epi32(src, _mm256_add_epi32(even, odd))
}

/// Byte quads, saturating `src + exact sum` to the accumulator's range (`i32` when either
/// operand is signed, else `u32`). `None` when no native instruction covers the mix.
#[inline(always)]
pub unsafe fn _mm256_dpbs_epi32x_v3<const SA: bool, const SB: bool>(
    src: __m256i,
    a: __m256i,
    b: __m256i,
) -> Option<__m256i> {
    #[cfg(target_feature = "avxvnni")]
    if const { !SA && SB } {
        return Some(cx::_mm256_dpbusds_avx_epi32(src, a, b));
    } else if const { SA && !SB } {
        return Some(cx::_mm256_dpbusds_avx_epi32(src, b, a));
    }
    #[cfg(target_feature = "avxvnniint8")]
    if const { SA && SB } {
        return Some(cx::_mm256_dpbssds_epi32(src, a, b));
    } else if const { !SA && !SB } {
        return Some(cx::_mm256_dpbuuds_epi32(src, a, b));
    }
    let _ = (src, a, b);
    None
}

/// Byte quads through `vpmaddubsw` (256-bit `_mm_dpb_relaxed_epi32x_v2`). The exact form
/// when it is a single VNNI instruction.
#[inline(always)]
pub unsafe fn _mm256_dpb_relaxed_epi32x_v3<const SA: bool, const SB: bool>(
    src: __m256i,
    a: __m256i,
    b: __m256i,
) -> __m256i {
    if const { cfg!(target_feature = "avxvnni") && SA != SB }
        || const { cfg!(target_feature = "avxvnniint8") && SA == SB }
    {
        return _mm256_dpb_epi32x_v3::<SA, SB>(src, a, b);
    }

    let pairs = if const { !SA } {
        _mm256_maddubs_epi16(a, b)
    } else if const { !SB } {
        _mm256_maddubs_epi16(b, a)
    } else {
        _mm256_maddubs_epi16(_mm256_abs_epi8(a), _mm256_sign_epi8(b, a))
    };
    _mm256_add_epi32(src, _mm256_madd_epi16(pairs, _mm256_set1_epi16(1)))
}

/// Word pairs, wrapping (256-bit `_mm_dpw_epi32x_v1`).
#[inline(always)]
pub unsafe fn _mm256_dpw_epi32x_v3<const SA: bool, const SB: bool>(src: __m256i, a: __m256i, b: __m256i) -> __m256i {
    #[cfg(target_feature = "avxvnni")]
    if const { SA && SB } {
        return cx::_mm256_dpwssd_avx_epi32(src, a, b);
    }
    #[cfg(target_feature = "avxvnniint16")]
    if const { !SA && SB } {
        return cx::_mm256_dpwusd_epi32(src, a, b);
    } else if const { SA && !SB } {
        return cx::_mm256_dpwsud_epi32(src, a, b);
    } else if const { !SA && !SB } {
        return cx::_mm256_dpwuud_epi32(src, a, b);
    }

    let ones = _mm256_set1_epi16(1);
    let mut p = _mm256_madd_epi16(a, b);
    if const { !SA } {
        let fix = _mm256_madd_epi16(_mm256_and_si256(b, _mm256_srai_epi16::<15>(a)), ones);
        p = _mm256_add_epi32(p, _mm256_slli_epi32::<16>(fix));
    }
    if const { !SB } {
        let fix = _mm256_madd_epi16(_mm256_and_si256(a, _mm256_srai_epi16::<15>(b)), ones);
        p = _mm256_add_epi32(p, _mm256_slli_epi32::<16>(fix));
    }
    _mm256_add_epi32(src, p)
}

/// Word pairs, saturating. `None` when no native instruction covers the mix.
#[inline(always)]
pub unsafe fn _mm256_dpws_epi32x_v3<const SA: bool, const SB: bool>(
    src: __m256i,
    a: __m256i,
    b: __m256i,
) -> Option<__m256i> {
    #[cfg(target_feature = "avxvnni")]
    if const { SA && SB } {
        return Some(cx::_mm256_dpwssds_avx_epi32(src, a, b));
    }
    #[cfg(target_feature = "avxvnniint16")]
    if const { !SA && SB } {
        return Some(cx::_mm256_dpwusds_epi32(src, a, b));
    } else if const { SA && !SB } {
        return Some(cx::_mm256_dpwsuds_epi32(src, a, b));
    } else if const { !SA && !SB } {
        return Some(cx::_mm256_dpwuuds_epi32(src, a, b));
    }
    let _ = (src, a, b);
    None
}
