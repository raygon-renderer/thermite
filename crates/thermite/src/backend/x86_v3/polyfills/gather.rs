//! Unsigned 32-bit gather/scatter indices on x86's signed-index instructions.
//!
//! VSIB addressing sign-extends 32-bit indices (`base + sext(idx) * scale`), so
//! a `u32` index at or above 2^31 would address memory before the pointer.
//! Flipping bit 31 maps `[0, 2^32)` onto `[-2^31, 2^31)`, and moving the base
//! up by `2^31` elements cancels the shift:
//!
//! `(ptr + 2^31 * s) + (idx - 2^31) * s == ptr + idx * s` for every `u32` index.
//!
//! Soundness: the shifted base is only an instruction operand and is never
//! dereferenced by Rust. `wrapping_byte_add` is defined for any offset and
//! keeps provenance (it lowers to a non-`inbounds` GEP, so LLVM still sees the
//! access as based on `ptr`). The hardware computes addresses mod 2^64 (mod
//! 2^32 on i686), matching the wrapping add, and only the final, in-bounds
//! addresses are accessed. Never replace this with `ptr.add`/`ptr.byte_add`:
//! those are UB when the result leaves the allocation.
//!
//! `T` must be the gathered element type, i.e. the instruction's scale must be
//! `size_of::<T>()`.

use super::*;

/// Rebase `u32` gather/scatter indices so the full `[0, 2^32)` range is
/// addressable. Setting this to `false` passes indices through unchanged
/// (plain signed-index semantics, correct only below 2^31).
pub const REBASE_U32_INDICES: bool = true;

/// Bytes the base moves up by: `2^31` elements of `T`, wrapping on 32-bit
/// targets (the result is still correct mod 2^32).
#[inline(always)]
pub(crate) const fn rebase_bytes<T>() -> usize {
    (1usize << 31).wrapping_mul(size_of::<T>())
}

/// Rebase a `u32`-index gather/scatter (128-bit index register).
#[inline(always)]
pub unsafe fn rebase_u32_indices_128<T>(ptr: *const T, idx: __m128i) -> (*const T, __m128i) {
    if !REBASE_U32_INDICES {
        return (ptr, idx);
    }
    (
        ptr.wrapping_byte_add(rebase_bytes::<T>()),
        _mm_xor_si128(idx, _mm_set1_epi32(i32::MIN)),
    )
}

/// Rebase a `u32`-index gather/scatter (256-bit index register).
#[inline(always)]
pub unsafe fn rebase_u32_indices_256<T>(ptr: *const T, idx: __m256i) -> (*const T, __m256i) {
    if !REBASE_U32_INDICES {
        return (ptr, idx);
    }
    (
        ptr.wrapping_byte_add(rebase_bytes::<T>()),
        _mm256_xor_si256(idx, _mm256_set1_epi32(i32::MIN)),
    )
}

/// Word-table lookup from two dword gathers at scale 2: `result[i] = values[idx[i]]`
/// (the pairing from Agner Fog's VCL 2.02.04 `lookup<n>` for `Vec32s`, since x86 has no
/// word gather).
///
/// Each lane reads the dword holding its word plus a neighbour. Even lanes gather
/// at `e = min(i, n - 2)` and keep the low word, odd lanes at `o = max(i, 1) - 1`
/// and keep the high word, so every dword lies inside the table. (VCL gathers at
/// `i` and so reads 2 bytes past the end for `i == n - 1`.) The clamp lands on the
/// wrong word exactly when `i == n - 1` in an even lane or `i == 0` in an odd lane,
/// and the right word is then the other half of the same dword, so those lanes
/// take the word-swapped blend.
///
/// Tables past `2^16` entries behave as their first `2^16`, which is every entry a
/// `u16` index reaches.
///
/// # Safety
///
/// `values` is readable for `len >= 2` elements and every index is `< len`.
#[inline(always)]
pub unsafe fn _mm256_lookup_gather_epi16x_v3(values: *const i16, len: usize, idx: __m256i) -> __m256i {
    debug_assert!(len >= 2);
    let n = len.min(1 << 16);
    let base = values as *const i32;

    let e = _mm256_min_epu16(idx, _mm256_set1_epi16((n - 2) as u16 as i16));
    let o = _mm256_subs_epu16(idx, _mm256_set1_epi16(1));
    let ge = _mm256_i32gather_epi32::<2>(base, _mm256_and_si256(e, _mm256_set1_epi32(0xFFFF)));
    let go = _mm256_i32gather_epi32::<2>(base, _mm256_srli_epi32::<16>(o));

    // even words: low half of `ge` (t[e]), odd words: high half of `go` (t[o + 1])
    let main = _mm256_blend_epi16::<0xAA>(ge, go);
    // the other halves, t[e + 1] and t[o], swapped into place
    let other = _mm256_blend_epi16::<0xAA>(go, ge);
    let other = _mm256_shufflehi_epi16::<0b10_11_00_01>(_mm256_shufflelo_epi16::<0b10_11_00_01>(other));

    // even words compare against n - 1, odd words against 0
    let fix = _mm256_cmpeq_epi16(idx, _mm256_set1_epi32((n - 1) as u16 as i32));
    _mm256_blendv_epi8(main, other, fix)
}

/// Byte-table lookup from four dword gathers at scale 1, `result[i] = values[idx[i]]`,
/// for tables past the shuffle range.
///
/// Phase `R` (a bit offset, `0/8/16/24`) serves byte `R / 8` of every dword lane:
/// it gathers the dword at `c = min(i, n - 4)`, which lies inside the table, and
/// `vpsrlvd` brings the wanted byte (offset `i - c`, `0..=3`) down to byte 0. The
/// `& 3` on that offset is a no-op that lets LLVM prove the count is under 32.
/// Without it each phase grows a `vpminud`/`vpcmpeqd`/`vpand` guard for
/// `vpsrlvd`'s out-of-range semantics. Tables past 256 entries behave as their
/// first 256, which is every entry a `u8` index reaches.
///
/// # Safety
///
/// `values` is readable for `len >= 4` bytes and every index is `< len`.
#[inline(always)]
pub unsafe fn _mm256_lookup_gather_epi8x_v3(values: *const u8, len: usize, idx: __m256i) -> __m256i {
    #[inline(always)]
    unsafe fn phase<const R: i32>(base: *const i32, clamp: __m256i, idx: __m256i) -> __m256i {
        let i = _mm256_and_si256(_mm256_srli_epi32::<R>(idx), _mm256_set1_epi32(0xFF));
        let c = _mm256_min_epu32(i, clamp);
        let g = _mm256_i32gather_epi32::<1>(base, c);
        let s = _mm256_slli_epi32::<3>(_mm256_and_si256(_mm256_sub_epi32(i, c), _mm256_set1_epi32(3)));
        _mm256_and_si256(_mm256_srlv_epi32(g, s), _mm256_set1_epi32(0xFF))
    }

    debug_assert!(len >= 4);
    let base = values as *const i32;
    let clamp = _mm256_set1_epi32((len.min(256) - 4) as i32);

    let b0 = phase::<0>(base, clamp, idx);
    let b1 = phase::<8>(base, clamp, idx);
    let b2 = phase::<16>(base, clamp, idx);
    let b3 = phase::<24>(base, clamp, idx);
    _mm256_or_si256(
        _mm256_or_si256(b0, _mm256_slli_epi32::<8>(b1)),
        _mm256_or_si256(_mm256_slli_epi32::<16>(b2), _mm256_slli_epi32::<24>(b3)),
    )
}

/// 128-bit form of [`_mm256_lookup_gather_epi8x_v3`].
///
/// # Safety
///
/// As [`_mm256_lookup_gather_epi8x_v3`].
#[inline(always)]
pub unsafe fn _mm_lookup_gather_epi8x_v3(values: *const u8, len: usize, idx: __m128i) -> __m128i {
    #[inline(always)]
    unsafe fn phase<const R: i32>(base: *const i32, clamp: __m128i, idx: __m128i) -> __m128i {
        let i = _mm_and_si128(_mm_srli_epi32::<R>(idx), _mm_set1_epi32(0xFF));
        let c = _mm_min_epu32(i, clamp);
        let g = _mm_i32gather_epi32::<1>(base, c);
        let s = _mm_slli_epi32::<3>(_mm_and_si128(_mm_sub_epi32(i, c), _mm_set1_epi32(3)));
        _mm_and_si128(_mm_srlv_epi32(g, s), _mm_set1_epi32(0xFF))
    }

    debug_assert!(len >= 4);
    let base = values as *const i32;
    let clamp = _mm_set1_epi32((len.min(256) - 4) as i32);

    let b0 = phase::<0>(base, clamp, idx);
    let b1 = phase::<8>(base, clamp, idx);
    let b2 = phase::<16>(base, clamp, idx);
    let b3 = phase::<24>(base, clamp, idx);
    _mm_or_si128(
        _mm_or_si128(b0, _mm_slli_epi32::<8>(b1)),
        _mm_or_si128(_mm_slli_epi32::<16>(b2), _mm_slli_epi32::<24>(b3)),
    )
}

/// 128-bit form of [`_mm256_lookup_gather_epi16x_v3`].
///
/// # Safety
///
/// As [`_mm256_lookup_gather_epi16x_v3`].
#[inline(always)]
pub unsafe fn _mm_lookup_gather_epi16x_v3(values: *const i16, len: usize, idx: __m128i) -> __m128i {
    debug_assert!(len >= 2);
    let n = len.min(1 << 16);
    let base = values as *const i32;

    let e = _mm_min_epu16(idx, _mm_set1_epi16((n - 2) as u16 as i16));
    let o = _mm_subs_epu16(idx, _mm_set1_epi16(1));
    let ge = _mm_i32gather_epi32::<2>(base, _mm_and_si128(e, _mm_set1_epi32(0xFFFF)));
    let go = _mm_i32gather_epi32::<2>(base, _mm_srli_epi32::<16>(o));

    let main = _mm_blend_epi16::<0xAA>(ge, go);
    let other = _mm_blend_epi16::<0xAA>(go, ge);
    let other = _mm_shufflehi_epi16::<0b10_11_00_01>(_mm_shufflelo_epi16::<0b10_11_00_01>(other));

    let fix = _mm_cmpeq_epi16(idx, _mm_set1_epi32((n - 1) as u16 as i32));
    _mm_blendv_epi8(main, other, fix)
}
