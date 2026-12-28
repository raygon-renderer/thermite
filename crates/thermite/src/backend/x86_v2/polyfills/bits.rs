use super::*;

#[inline(always)]
pub unsafe fn _mm_popcnt_epi8x_v2(v: __m128i) -> __m128i {
    let lookup = _mm_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
    let low_mask = _mm_set1_epi8(0x0f);
    let lo = _mm_and_si128(v, low_mask);
    let hi = _mm_and_si128(_mm_srli_epi16(v, 4), low_mask);
    let cnt1 = _mm_shuffle_epi8(lookup, lo);
    let cnt2 = _mm_shuffle_epi8(lookup, hi);
    _mm_add_epi8(cnt1, cnt2)
}

// ---------------------------------------------------------------------------
// 8-bit bit counts from two `pshufb` nibble tables. Each table covers one
// nibble with the other nibble's contribution folded in, so a `min` (or `max`)
// of the two lookups is the answer with no zero-nibble select:
//
// - leading zeros: high table maps 0 to 8, low table is offset by 4.
// - trailing zeros: low table maps 0 to 8, high table is offset by 4.
// - ilog2p1: high table offset by 4 (0 stays 0), combined with `max`.
// ---------------------------------------------------------------------------

pub(crate) const LZ8_HI: [i8; 16] = [8, 3, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0];
pub(crate) const LZ8_LO: [i8; 16] = [8, 7, 6, 6, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4];
pub(crate) const TZ8_HI: [i8; 16] = [8, 4, 5, 4, 6, 4, 5, 4, 7, 4, 5, 4, 6, 4, 5, 4];
pub(crate) const TZ8_LO: [i8; 16] = [8, 0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0];
pub(crate) const IL8_HI: [i8; 16] = [0, 5, 6, 6, 7, 7, 7, 7, 8, 8, 8, 8, 8, 8, 8, 8];
pub(crate) const IL8_LO: [i8; 16] = [0, 1, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4];

/// `(table_hi[v >> 4], table_lo[v & 15])` per byte.
#[inline(always)]
unsafe fn nibble_lookups(v: __m128i, hi: [i8; 16], lo: [i8; 16]) -> (__m128i, __m128i) {
    let m = _mm_set1_epi8(0x0F);
    let th = _mm_loadu_si128(hi.as_ptr().cast());
    let tl = _mm_loadu_si128(lo.as_ptr().cast());
    (
        _mm_shuffle_epi8(th, _mm_and_si128(_mm_srli_epi16(v, 4), m)),
        _mm_shuffle_epi8(tl, _mm_and_si128(v, m)),
    )
}

/// POLYFILL: per-byte `leading_zeros`.
#[inline(always)]
pub unsafe fn _mm_lzcnt_epi8x_v2(v: __m128i) -> __m128i {
    let (h, l) = nibble_lookups(v, LZ8_HI, LZ8_LO);
    _mm_min_epu8(h, l)
}

/// POLYFILL: per-byte `trailing_zeros`.
#[inline(always)]
pub unsafe fn _mm_tzcnt_epi8x_v2(v: __m128i) -> __m128i {
    let (h, l) = nibble_lookups(v, TZ8_HI, TZ8_LO);
    _mm_min_epu8(h, l)
}

/// POLYFILL: per-byte `ilog2p1`.
#[inline(always)]
pub unsafe fn _mm_ilog2p1_epi8x_v2(v: __m128i) -> __m128i {
    let (h, l) = nibble_lookups(v, IL8_HI, IL8_LO);
    _mm_max_epu8(h, l)
}

/// POLYFILL: per-16-bit-lane `leading_zeros` from the byte counts: the high
/// byte's count, plus the low byte's when the high byte is zero (count 8).
#[inline(always)]
pub unsafe fn _mm_lzcnt_epi16x_v2(v: __m128i) -> __m128i {
    let b = _mm_lzcnt_epi8x_v2(v);
    let hi = _mm_srli_epi16(b, 8);
    let lo = _mm_and_si128(b, _mm_set1_epi16(0x00FF));
    _mm_add_epi16(hi, _mm_and_si128(lo, _mm_cmpeq_epi16(hi, _mm_set1_epi16(8))))
}

#[inline(always)]
pub unsafe fn _mm_popcnt_epi16x_v2(v: __m128i) -> __m128i {
    // Per-byte popcount, then sum adjacent byte pairs into 16-bit lanes via maddubs.
    _mm_maddubs_epi16(_mm_popcnt_epi8x_v2(v), _mm_set1_epi8(1))
}

#[inline(always)]
pub unsafe fn _mm_popcnt_epi32x_v2(v: __m128i) -> __m128i {
    // https://stackoverflow.com/a/51106873/2083075
    _mm_madd_epi16(
        _mm_maddubs_epi16(_mm_popcnt_epi8x_v2(v), _mm_set1_epi8(1)),
        _mm_set1_epi16(1),
    )
}

#[inline(always)]
pub unsafe fn _mm_popcnt_epi64x_v2(v: __m128i) -> __m128i {
    _mm_sad_epu8(_mm_popcnt_epi8x_v2(v), _mm_setzero_si128())
}

// ---------------------------------------------------------------------------
// 16/64-bit `trailing_zeros` as the popcount of `(x - 1) & !x`, with the
// inverted nibble table from
// <https://purplesyringa.moe/blog/vectorized-clz-and-ctz/>.
//
// The table holds `4 - popcount(nibble)`. Every byte of the mask has the form
// `2^k - 1` (the mask is contiguous from bit 0 of the lane), so an index byte
// with bit 7 set belongs to a 0xFF byte, whose nibbles both want 0: exactly
// what `pshufb` returns for it. That drops the `& 0x0F` from both lookups. The
// high-nibble index of a low byte picks up the next byte's low nibble in bits
// 4..7. Bits 4..6 are ignored, and bit 7 is only set when this byte is 0xFF.
// Each byte ends up holding `8 - popcount(byte)`, and the per-lane sum undoes
// the inversion.
// ---------------------------------------------------------------------------

pub(crate) const INV_POPCNT4: [i8; 16] = [4, 3, 3, 2, 3, 2, 2, 1, 3, 2, 2, 1, 2, 1, 1, 0];

/// `8 - popcount(byte)` for each byte of a `2^k - 1`-shaped mask.
#[inline(always)]
unsafe fn inv_popcnt_lowmask_epi8(m: __m128i) -> __m128i {
    let t = _mm_loadu_si128(INV_POPCNT4.as_ptr().cast());
    _mm_add_epi8(_mm_shuffle_epi8(t, m), _mm_shuffle_epi8(t, _mm_srli_epi16(m, 4)))
}

/// POLYFILL: per-16-bit-lane `trailing_zeros`. `pmaddubsw` sums `16 - tz`.
#[inline(always)]
pub unsafe fn _mm_tzcnt_epi16x_v2(v: __m128i) -> __m128i {
    let m = _mm_andnot_si128(v, _mm_add_epi16(v, _mm_set1_epi16(-1)));
    let s = _mm_maddubs_epi16(inv_popcnt_lowmask_epi8(m), _mm_set1_epi8(1));
    _mm_sub_epi16(_mm_set1_epi16(16), s)
}

/// POLYFILL: per-64-bit-lane `trailing_zeros`. `psadbw` against 8 sums
/// `|(8 - popcount) - 8|`, the popcount itself.
#[inline(always)]
pub unsafe fn _mm_tzcnt_epi64x_v2(v: __m128i) -> __m128i {
    let m = _mm_andnot_si128(v, _mm_add_epi64(v, _mm_set1_epi64x(-1)));
    _mm_sad_epu8(inv_popcnt_lowmask_epi8(m), _mm_set1_epi8(8))
}

/// `v`'s low dwords under the high dword of 2^52 (see `top_bit_exponent_epi64`).
#[inline(always)]
unsafe fn low_half_bits_epi64_v2(v: __m128i) -> __m128i {
    _mm_blend_epi16::<0b1100_1100>(v, _mm_set1_epi64x(0x4330_0000_0000_0000))
}

/// POLYFILL: per-64-bit-lane `leading_zeros`; [`_mm_lzcnt_epi64x_v1`] with a blend.
#[inline(always)]
pub unsafe fn _mm_lzcnt_epi64x_v2(v: __m128i) -> __m128i {
    let e = top_bit_exponent_epi64(v, low_half_bits_epi64_v2(v));
    _mm_min_epi16(_mm_subs_epu16(_mm_set1_epi64x(1086), e), _mm_set1_epi64x(64))
}

/// POLYFILL: per-64-bit-lane `ilog2p1`; [`_mm_ilog2p1_epi64x_v1`] with a blend.
#[inline(always)]
pub unsafe fn _mm_ilog2p1_epi64x_v2(v: __m128i) -> __m128i {
    _mm_subs_epu16(
        top_bit_exponent_epi64(v, low_half_bits_epi64_v2(v)),
        _mm_set1_epi64x(1022),
    )
}

// This kind of sucked, but I'll leave it here for later.
//
// #[inline(always)]
// pub unsafe fn _mm_log2_epu32x_v2(mut v: __m128i) -> __m128i {
//     #[inline(always)]
//     unsafe fn masked_gt(lhs: __m128i, rhs: __m128i) -> __m128i {
//         _mm_and_si128(_mm_cmpgt_epi32(lhs, rhs), _mm_set1_epi32(1))
//     }

//     let mut r;

//     let mut shift = _mm_slli_epi32::<4>(masked_gt(v, _mm_set1_epi32(0xFFFF)));
//     v = _mm_srlv_epi32(v, shift);
//     r = shift; // r = _mm_or_si128(r, shift); where r is 0 here

//     shift = _mm_slli_epi32::<3>(masked_gt(v, _mm_set1_epi32(0xFF)));
//     v = _mm_srlv_epi32(v, shift);
//     r = _mm_or_si128(r, shift);

//     shift = _mm_slli_epi32::<2>(masked_gt(v, _mm_set1_epi32(0xF)));
//     v = _mm_srlv_epi32(v, shift);
//     r = _mm_or_si128(r, shift);

//     shift = _mm_slli_epi32::<1>(masked_gt(v, _mm_set1_epi32(0x3)));
//     v = _mm_srlv_epi32(v, shift);
//     r = _mm_or_si128(r, shift);

//     r = _mm_or_si128(r, _mm_srli_epi32(v, 1));

//     r
// }

#[inline(always)]
pub unsafe fn _mm_bswap_epi16x_v2(value: __m128i) -> __m128i {
    // Mask: 1 0 | 3 2 | 5 4 | 7 6 | 9 8 | 11 10 | 13 12 | 15 14
    _mm_shuffle_epi8(
        value,
        _mm_setr_epi8(1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14),
    )
}

#[inline(always)]
pub unsafe fn _mm_bswap_epi32x_v2(x: __m128i) -> __m128i {
    // Mask: 3 2 1 0 | 7 6 5 4 | 11 10 9 8 | 15 14 13 12
    _mm_shuffle_epi8(x, _mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12))
}

#[inline(always)]
pub unsafe fn _mm_bswap_epi64x_v2(x: __m128i) -> __m128i {
    // Mask: 7 6 5 4 3 2 1 0 | 15 14 13 12 11 10 9 8
    _mm_shuffle_epi8(x, _mm_setr_epi8(7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8))
}

#[inline(always)]
pub unsafe fn _mm_bswap_psx_v2(x: __m128) -> __m128 {
    _mm_castsi128_ps(_mm_bswap_epi32x_v2(_mm_castps_si128(x)))
}

#[inline(always)]
pub unsafe fn _mm_bswap_pdx_v2(x: __m128d) -> __m128d {
    _mm_castsi128_pd(_mm_bswap_epi64x_v2(_mm_castpd_si128(x)))
}

// ===========================================================================
// PSHUFB-based 2D Morton (Z-order) encode.
//
// `pshufb` acts as a 16-entry LUT indexed by each byte's low nibble. The LUT
// below maps a 4-bit nibble `b3 b2 b1 b0` to its bit-spread-by-1 byte
// `0 b3 0 b2 0 b1 0 b0` (bit `i` -> bit `2i`), so one `pshufb` performs the
// within-byte 2D spread of every nibble at once. The only per-lane work is
// first isolating each of a coordinate's nibbles into its own byte, which takes
// a short shift/mask cascade (cheaper than the full per-bit spread). This beats
// the generic cascade for the common 2D widths. The same LUT is reused at v3
// (256).
// ===========================================================================

/// Spread the low 8 bits of each 16-bit lane by one (2D Morton), via the nibble LUT.
#[inline(always)]
pub unsafe fn _mm_morton2_spread_epu16x_v2(v: __m128i) -> __m128i {
    let lut = _mm_setr_epi8(
        0x00, 0x01, 0x04, 0x05, 0x10, 0x11, 0x14, 0x15, 0x40, 0x41, 0x44, 0x45, 0x50, 0x51, 0x54, 0x55,
    );
    // isolate the two nibbles of the low byte into separate bytes, then LUT-spread
    let c = _mm_and_si128(v, _mm_set1_epi16(0x00FF));
    let n = _mm_and_si128(_mm_or_si128(c, _mm_slli_epi16(c, 4)), _mm_set1_epi16(0x0F0F));
    _mm_shuffle_epi8(lut, n)
}

/// Spread the low 16 bits of each 32-bit lane by one (2D Morton), via the nibble LUT.
#[inline(always)]
pub unsafe fn _mm_morton2_spread_epu32x_v2(v: __m128i) -> __m128i {
    let lut = _mm_setr_epi8(
        0x00, 0x01, 0x04, 0x05, 0x10, 0x11, 0x14, 0x15, 0x40, 0x41, 0x44, 0x45, 0x50, 0x51, 0x54, 0x55,
    );
    // isolate the four nibbles of the low 16 bits into separate bytes, then LUT-spread
    let c = _mm_and_si128(v, _mm_set1_epi32(0x0000_FFFF));
    let c = _mm_and_si128(_mm_or_si128(c, _mm_slli_epi32(c, 8)), _mm_set1_epi32(0x00FF_00FF));
    let n = _mm_and_si128(_mm_or_si128(c, _mm_slli_epi32(c, 4)), _mm_set1_epi32(0x0F0F_0F0F));
    _mm_shuffle_epi8(lut, n)
}

/// Per-16-bit-lane 2D Morton encode (two 8-bit coords -> one 16-bit code per
/// lane): interleave the low 8 bits of `x` (even output bits) with the low 8
/// bits of `y` (odd output bits).
#[inline(always)]
pub unsafe fn _mm_morton2_epu16x_v2(x: __m128i, y: __m128i) -> __m128i {
    _mm_or_si128(
        _mm_morton2_spread_epu16x_v2(x),
        _mm_slli_epi16(_mm_morton2_spread_epu16x_v2(y), 1),
    )
}

/// Per-32-bit-lane 2D Morton encode (two 16-bit coords -> one 32-bit code per
/// lane): interleave the low 16 bits of `x` (even output bits) with the low 16
/// bits of `y` (odd output bits).
#[inline(always)]
pub unsafe fn _mm_morton2_epu32x_v2(x: __m128i, y: __m128i) -> __m128i {
    _mm_or_si128(
        _mm_morton2_spread_epu32x_v2(x),
        _mm_slli_epi32(_mm_morton2_spread_epu32x_v2(y), 1),
    )
}

// ---------------------------------------------------------------------------
// PSHUFB-based 2D Morton DECODE (the inverse spread / "compress").
//
// `reverse_morton::<2>` gathers one axis's bits (the even bit positions of the
// code, after the caller shifts the odd axis down by 1) back to a contiguous low
// half. Unlike encode, a single `pshufb` recovers only two of a byte's four even
// bits (the low nibble holds bits 0 and 2). The compress therefore does _two_
// lookups per byte (low nibble + high nibble) into the compress LUT, then packs
// the resulting per-byte nibbles. (CLMUL has no decode analogue, so the u64 path
// stays on the cascade. Only the pshufb widths get a decode fast path.)
// ---------------------------------------------------------------------------

// Byte -> 2-bit compress LUT: gather bits 0 and 2 of each byte's low nibble
// (`i -> bit0(i) | bit2(i) << 1`). The masked code's even bits land at `{0,2}`
// within a nibble, so this recovers a coordinate's bit pair per LUT lookup. The
// same 16 bytes are reused (replicated) by the v3 256-bit decode helpers.

/// Compress the even bits of each 16-bit lane (positions 0,2,...) back into a
/// contiguous low 8 bits. This is the inverse of [`_mm_morton2_spread_epu16x_v2`].
#[inline(always)]
pub unsafe fn _mm_morton2_compress_epu16x_v2(v: __m128i) -> __m128i {
    let lut = _mm_setr_epi8(0, 1, 0, 1, 2, 3, 2, 3, 0, 1, 0, 1, 2, 3, 2, 3);
    let e = _mm_and_si128(v, _mm_set1_epi16(0x5555)); // this axis's bits, at even positions
    // per byte: gather its four even bits into a nibble (low- then high-nibble LUT)
    let lo = _mm_shuffle_epi8(lut, e);
    let hi = _mm_shuffle_epi8(lut, _mm_srli_epi16(e, 4));
    let n = _mm_and_si128(_mm_or_si128(lo, _mm_slli_epi16(hi, 2)), _mm_set1_epi16(0x0F0F));
    // pack the two per-byte nibbles back into the low byte
    _mm_and_si128(_mm_or_si128(n, _mm_srli_epi16(n, 4)), _mm_set1_epi16(0x00FF))
}

/// Compress the even bits of each 32-bit lane (positions 0,2,...) back into a
/// contiguous low 16 bits, inverting [`_mm_morton2_spread_epu32x_v2`].
#[inline(always)]
pub unsafe fn _mm_morton2_compress_epu32x_v2(v: __m128i) -> __m128i {
    let lut = _mm_setr_epi8(0, 1, 0, 1, 2, 3, 2, 3, 0, 1, 0, 1, 2, 3, 2, 3);
    let e = _mm_and_si128(v, _mm_set1_epi32(0x5555_5555));
    let lo = _mm_shuffle_epi8(lut, e);
    let hi = _mm_shuffle_epi8(lut, _mm_srli_epi32(e, 4));
    let n = _mm_and_si128(_mm_or_si128(lo, _mm_slli_epi32(hi, 2)), _mm_set1_epi32(0x0F0F_0F0F));
    // pack the four per-byte nibbles back into the low 16 bits
    let c = _mm_and_si128(_mm_or_si128(n, _mm_srli_epi32(n, 4)), _mm_set1_epi32(0x00FF_00FF));
    _mm_and_si128(_mm_or_si128(c, _mm_srli_epi32(c, 8)), _mm_set1_epi32(0x0000_FFFF))
}

// ---------------------------------------------------------------------------
// PSHUFB byte-table lookup (`Register::lookup` on the 128-bit byte registers).
// ---------------------------------------------------------------------------

/// Scalar fallback for [`_mm_lookup_epi8x_v2`]: unchecked outside debug builds, same
/// as the `Register::lookup` trait default.
#[inline(always)]
unsafe fn _mm_lookup_scalar_epi8x_v2(values: *const u8, len: usize, idxs: __m128i) -> __m128i {
    let table = core::slice::from_raw_parts(values, len);

    let mut sel = [0u8; 16];
    _mm_storeu_si128(sel.as_mut_ptr() as *mut __m128i, idxs);

    let mut out = [0u8; 16];
    let mut i = 0;
    while i < 16 {
        debug_assert!((sel[i] as usize) < len, "lookup index out of bounds");
        out[i] = *table.get_unchecked(sel[i] as usize);
        i += 1;
    }

    _mm_loadu_si128(out.as_ptr() as *const __m128i)
}

/// Byte-table lookup: `result[i] = values[idx[i]]`, for tables of 1 to 64
/// entries (one `pshufb` per 16-entry block plus a select tree).
///
/// `pshufb` reads `block[ctrl & 15]` and zeroes any lane whose control byte has
/// bit 7 set. `Register::lookup`'s safety contract already requires every index
/// to be in range, so bit 7 is always clear and `idx & 15` is exactly the
/// within-block offset. Indices are deliberately NOT clamped or masked here.
/// (Divergence note, same as the NEON `vqtbl` overrides: an out-of-range index
/// yields a shuffle result rather than the scalar default's panic, which the
/// `unsafe fn` contract permits.)
///
/// The last block is the 16 bytes ending at `len`, so a length that is not a
/// multiple of 16 needs no copy and reads nothing past the table. Its control is
/// the index relative to the block start. Lanes that do not select it may see a
/// negative (zeroing) control, which is discarded. Only tables under 16 entries
/// are copied into a padded block.
///
/// Which block a lane wants is bit 4 and bit 5 of the index.
/// `_mm_slli_epi16::<3>` / `::<2>` move those into each byte's MSB, the only bit
/// `pblendvb` inspects. The bits that cross the byte boundary land below bit 7
/// of the neighbour and are therefore harmless.
///
/// Longer tables fall back to the scalar bounds-checked loop.
#[inline(always)]
pub unsafe fn _mm_lookup_epi8x_v2(values: *const u8, len: usize, idxs: __m128i) -> __m128i {
    if len == 0 || len > 64 {
        return _mm_lookup_scalar_epi8x_v2(values, len, idxs);
    }

    if len < 16 {
        let mut padded = [0u8; 16];
        core::ptr::copy_nonoverlapping(values, padded.as_mut_ptr(), len);
        return _mm_shuffle_epi8(_mm_loadu_si128(padded.as_ptr() as *const __m128i), idxs);
    }

    let p = values as *const __m128i;
    let tail_at = len - 16;
    let tail_ctrl = if len.is_multiple_of(16) {
        idxs
    } else {
        _mm_sub_epi8(idxs, _mm_set1_epi8(tail_at as i8))
    };
    let tail = _mm_shuffle_epi8(_mm_loadu_si128(values.add(tail_at) as *const __m128i), tail_ctrl);

    // full blocks before the tail
    match (len - 1) / 16 {
        0 => tail,
        1 => {
            let t0 = _mm_shuffle_epi8(_mm_loadu_si128(p), idxs);
            _mm_blendv_epi8(t0, tail, _mm_slli_epi16::<3>(idxs))
        }
        2 => {
            let t0 = _mm_shuffle_epi8(_mm_loadu_si128(p), idxs);
            let t1 = _mm_shuffle_epi8(_mm_loadu_si128(p.add(1)), idxs);
            let lo = _mm_blendv_epi8(t0, t1, _mm_slli_epi16::<3>(idxs));
            _mm_blendv_epi8(lo, tail, _mm_slli_epi16::<2>(idxs))
        }
        _ => {
            let bit4 = _mm_slli_epi16::<3>(idxs);
            let t0 = _mm_shuffle_epi8(_mm_loadu_si128(p), idxs);
            let t1 = _mm_shuffle_epi8(_mm_loadu_si128(p.add(1)), idxs);
            let t2 = _mm_shuffle_epi8(_mm_loadu_si128(p.add(2)), idxs);
            let lo = _mm_blendv_epi8(t0, t1, bit4);
            let hi = _mm_blendv_epi8(t2, tail, bit4);
            _mm_blendv_epi8(lo, hi, _mm_slli_epi16::<2>(idxs))
        }
    }
}

/// Word indices to the byte indices `[2w, 2w + 1]` of each word (`w * 0x0202 + 0x0100`).
#[inline(always)]
pub unsafe fn _mm_word_byte_indices_epi16x_v2(widx: __m128i) -> __m128i {
    _mm_add_epi16(_mm_mullo_epi16(widx, _mm_set1_epi16(0x0202)), _mm_set1_epi16(0x0100))
}

/// Dword indices to the byte indices `[4d, 4d + 3]` of each dword. As
/// `_mm_permutevarx_epi32x_v2`, a `pshufb` broadcast of `4d` rather than a
/// `pmulld`, minus its `& 3`: table indices reach 15.
#[inline(always)]
pub unsafe fn _mm_dword_byte_indices_epi32x_v2(didx: __m128i) -> __m128i {
    let bases = _mm_shuffle_epi8(
        _mm_slli_epi32::<2>(didx),
        _mm_set_epi32(0x0C0C0C0C, 0x08080808, 0x04040404, 0x00000000),
    );
    _mm_add_epi8(bases, _mm_set1_epi32(0x03020100))
}

/// Qword indices to the byte indices `[8q, 8q + 7]` of each qword (indices reach 7).
#[inline(always)]
pub unsafe fn _mm_qword_byte_indices_epi64x_v2(qidx: __m128i) -> __m128i {
    let bases = _mm_shuffle_epi8(_mm_slli_epi64::<3>(qidx), _mm_set_epi64x(0x0808080808080808, 0));
    _mm_add_epi8(bases, _mm_set1_epi64x(0x0706050403020100))
}

/// Word-table lookup for tables of 1 to 32 entries, as the byte lookup
/// [`_mm_lookup_epi8x_v2`] over the table's bytes. Longer tables take a scalar loop,
/// unchecked outside debug builds, same as the `Register::lookup` trait default.
#[inline(always)]
pub unsafe fn _mm_lookup_epi16x_v2(values: *const i16, len: usize, widx: __m128i) -> __m128i {
    if len <= 32 {
        _mm_lookup_epi8x_v2(values as *const u8, len * 2, _mm_word_byte_indices_epi16x_v2(widx))
    } else {
        let table = core::slice::from_raw_parts(values, len);

        let mut sel = [0u16; 8];
        _mm_storeu_si128(sel.as_mut_ptr() as *mut __m128i, widx);

        let mut out = [0i16; 8];
        let mut i = 0;
        while i < 8 {
            debug_assert!((sel[i] as usize) < len, "lookup index out of bounds");
            out[i] = *table.get_unchecked(sel[i] as usize);
            i += 1;
        }

        _mm_loadu_si128(out.as_ptr() as *const __m128i)
    }
}
