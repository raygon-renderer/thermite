//! 512-bit twin of the `u32` gather/scatter index rebase. See
//! `backend/x86_v3/polyfills/gather.rs` for the derivation and soundness.

use crate::backend::x86::avx512f::avx512bw::*;
use crate::backend::x86::avx512f::*;
use crate::backend::x86_v3::polyfills::gather::{REBASE_U32_INDICES, rebase_bytes};

/// Identity stand-in for `rebase_u32_indices_*`, for index registers VSIB
/// already reads correctly: signed 32/64-bit offsets, and `u64` indices
/// (which only diverge at 2^63, beyond any allocation).
#[inline(always)]
pub fn direct_indices<T, I>(ptr: *const T, idx: I) -> (*const T, I) {
    (ptr, idx)
}

/// Rebase a `u32`-index gather/scatter (512-bit index register).
#[inline(always)]
pub unsafe fn rebase_u32_indices_512<T>(ptr: *const T, idx: __m512i) -> (*const T, __m512i) {
    if !REBASE_U32_INDICES {
        return (ptr, idx);
    }
    unsafe {
        (
            ptr.wrapping_byte_add(rebase_bytes::<T>()),
            _mm512_xor_si512(idx, _mm512_set1_epi32(i32::MIN)),
        )
    }
}

/// 512-bit twin of `_mm256_lookup_gather_epi8x_v3`. See it for the clamp and the
/// `& 3` that keeps `vpsrlvd` unguarded.
///
/// # Safety
///
/// `values` is readable for `len >= 4` bytes and every index is `< len`.
#[inline(always)]
pub unsafe fn _mm512_lookup_gather_epi8x_v4(values: *const u8, len: usize, idx: __m512i) -> __m512i {
    #[inline(always)]
    unsafe fn phase<const R: u32>(base: *const i32, clamp: __m512i, idx: __m512i) -> __m512i {
        unsafe {
            let i = _mm512_and_si512(_mm512_srli_epi32::<R>(idx), _mm512_set1_epi32(0xFF));
            let c = _mm512_min_epu32(i, clamp);
            let g = _mm512_i32gather_epi32::<1>(c, base);
            let s = _mm512_slli_epi32::<3>(_mm512_and_si512(_mm512_sub_epi32(i, c), _mm512_set1_epi32(3)));
            _mm512_and_si512(_mm512_srlv_epi32(g, s), _mm512_set1_epi32(0xFF))
        }
    }

    debug_assert!(len >= 4);
    let base = values as *const i32;

    unsafe {
        let clamp = _mm512_set1_epi32((len.min(256) - 4) as i32);
        let b0 = phase::<0>(base, clamp, idx);
        let b1 = phase::<8>(base, clamp, idx);
        let b2 = phase::<16>(base, clamp, idx);
        let b3 = phase::<24>(base, clamp, idx);
        _mm512_or_si512(
            _mm512_or_si512(b0, _mm512_slli_epi32::<8>(b1)),
            _mm512_or_si512(_mm512_slli_epi32::<16>(b2), _mm512_slli_epi32::<24>(b3)),
        )
    }
}

/// 512-bit twin of `_mm256_lookup_gather_epi16x_v3` (see it for the clamp), with
/// opmask blends and `vprold` for the word swap.
///
/// # Safety
///
/// `values` is readable for `len >= 2` elements and every index is `< len`.
#[inline(always)]
pub unsafe fn _mm512_lookup_gather_epi16x_v4(values: *const i16, len: usize, idx: __m512i) -> __m512i {
    const ODD_WORDS: __mmask32 = 0xAAAA_AAAA;

    debug_assert!(len >= 2);
    let n = len.min(1 << 16);
    let base = values as *const i32;

    unsafe {
        let e = _mm512_min_epu16(idx, _mm512_set1_epi16((n - 2) as u16 as i16));
        let o = _mm512_subs_epu16(idx, _mm512_set1_epi16(1));
        let ge = _mm512_i32gather_epi32::<2>(_mm512_and_si512(e, _mm512_set1_epi32(0xFFFF)), base);
        let go = _mm512_i32gather_epi32::<2>(_mm512_srli_epi32::<16>(o), base);

        let main = _mm512_mask_blend_epi16(ODD_WORDS, ge, go);
        let other = _mm512_ror_epi32::<16>(_mm512_mask_blend_epi16(ODD_WORDS, go, ge));

        let fix = _mm512_cmpeq_epi16_mask(idx, _mm512_set1_epi32((n - 1) as u16 as i32));
        _mm512_mask_blend_epi16(fix, main, other)
    }
}
