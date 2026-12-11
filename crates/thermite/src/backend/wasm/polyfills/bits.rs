use super::*;

use crate::register::ZeroUpper;

/// All-ones in the low `Z::N` lanes of `SIZE`-byte elements, zero above.
#[inline(always)]
pub fn wasm_zeroupper_mask_bytes<Z: ZeroUpper, const SIZE: usize>() -> v128 {
    unsafe {
        core::mem::transmute(
            const {
                let mut m = [0u8; 16];
                let mut i = 0;
                while i < 16 {
                    if i / SIZE < Z::N {
                        m[i] = 0xFF;
                    }
                    i += 1;
                }
                m
            },
        )
    }
}

/// Shift the entire 128-bit register left by `IMM8` bytes, filling vacated
/// low bytes with zeros. Equivalent to x86 `PSLLDQ` / `_mm_bslli_si128`.
///
/// Since `IMM8` is a const generic, `const_match!` keeps one arm at monomorphization
/// time and the compiler emits a single `i8x16.shuffle` instruction.
#[rustfmt::skip]
#[inline(always)]
pub fn wasm_bshli<const IMM8: i32>(value: v128) -> v128 {
    let z = i8x16_splat(0);
    // a=zeros, b=value; indices 0-15 select from zeros, 16-31 from value.
    // Result byte i: i < IMM8 -> zero, else value[i - IMM8].
    crate::const_match! { IMM8;
        0  => value,
        1  => i8x16_shuffle::<0,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30>(z, value),
        2  => i8x16_shuffle::<0, 0,16,17,18,19,20,21,22,23,24,25,26,27,28,29>(z, value),
        3  => i8x16_shuffle::<0, 0, 0,16,17,18,19,20,21,22,23,24,25,26,27,28>(z, value),
        4  => i8x16_shuffle::<0, 0, 0, 0,16,17,18,19,20,21,22,23,24,25,26,27>(z, value),
        5  => i8x16_shuffle::<0, 0, 0, 0, 0,16,17,18,19,20,21,22,23,24,25,26>(z, value),
        6  => i8x16_shuffle::<0, 0, 0, 0, 0, 0,16,17,18,19,20,21,22,23,24,25>(z, value),
        7  => i8x16_shuffle::<0, 0, 0, 0, 0, 0, 0,16,17,18,19,20,21,22,23,24>(z, value),
        8  => i8x16_shuffle::<0, 0, 0, 0, 0, 0, 0, 0,16,17,18,19,20,21,22,23>(z, value),
        9  => i8x16_shuffle::<0, 0, 0, 0, 0, 0, 0, 0, 0,16,17,18,19,20,21,22>(z, value),
        10 => i8x16_shuffle::<0, 0, 0, 0, 0, 0, 0, 0, 0, 0,16,17,18,19,20,21>(z, value),
        11 => i8x16_shuffle::<0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,16,17,18,19,20>(z, value),
        12 => i8x16_shuffle::<0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,16,17,18,19>(z, value),
        13 => i8x16_shuffle::<0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,16,17,18>(z, value),
        14 => i8x16_shuffle::<0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,16,17>(z, value),
        15 => i8x16_shuffle::<0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,16>(z, value),
        _  => i8x16_splat(0), // IMM8 >= 16: all bytes shifted out
    }
}

/// Shift the entire 128-bit register right by `IMM8` bytes, filling vacated
/// high bytes with zeros. Equivalent to x86 `PSRLDQ` / `_mm_bsrli_si128`.
///
/// Since `IMM8` is a const generic, `const_match!` keeps one arm at monomorphization
/// time and the compiler emits a single `i8x16.shuffle` instruction.
#[rustfmt::skip]
#[inline(always)]
pub fn wasm_bshri<const IMM8: i32>(value: v128) -> v128 {
    let z = i8x16_splat(0);
    // a=value, b=zeros; indices 0-15 select from value, 16-31 from zeros.
    // Result byte i: i + IMM8 < 16 -> value[i + IMM8], else zero.
    crate::const_match! { IMM8;
        0  => value,
        1  => i8x16_shuffle::< 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16>(value, z),
        2  => i8x16_shuffle::< 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,16>(value, z),
        3  => i8x16_shuffle::< 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,16,16>(value, z),
        4  => i8x16_shuffle::< 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,16,16,16>(value, z),
        5  => i8x16_shuffle::< 5, 6, 7, 8, 9,10,11,12,13,14,15,16,16,16,16,16>(value, z),
        6  => i8x16_shuffle::< 6, 7, 8, 9,10,11,12,13,14,15,16,16,16,16,16,16>(value, z),
        7  => i8x16_shuffle::< 7, 8, 9,10,11,12,13,14,15,16,16,16,16,16,16,16>(value, z),
        8  => i8x16_shuffle::< 8, 9,10,11,12,13,14,15,16,16,16,16,16,16,16,16>(value, z),
        9  => i8x16_shuffle::< 9,10,11,12,13,14,15,16,16,16,16,16,16,16,16,16>(value, z),
        10 => i8x16_shuffle::<10,11,12,13,14,15,16,16,16,16,16,16,16,16,16,16>(value, z),
        11 => i8x16_shuffle::<11,12,13,14,15,16,16,16,16,16,16,16,16,16,16,16>(value, z),
        12 => i8x16_shuffle::<12,13,14,15,16,16,16,16,16,16,16,16,16,16,16,16>(value, z),
        13 => i8x16_shuffle::<13,14,15,16,16,16,16,16,16,16,16,16,16,16,16,16>(value, z),
        14 => i8x16_shuffle::<14,15,16,16,16,16,16,16,16,16,16,16,16,16,16,16>(value, z),
        15 => i8x16_shuffle::<15,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16>(value, z),
        _  => i8x16_splat(0), // IMM8 >= 16: all bytes shifted out
    }
}

// ===========================================================================
// 2D Morton (Z-order) encode/decode via `i8x16.swizzle` as a nibble LUT, the
// SIMD128 analogue of the x86 `pshufb` path (see backend/x86_v2/polyfills/bits.rs
// for the method and bit-algebra). Two differences from `pshufb`: `swizzle`
// indexes by the *whole* byte and zeroes any lane whose index is >= 16 (pshufb
// masks to the low nibble), so every decode LUT index is masked to a nibble
// first; and there is no SIMD128 carry-less multiply, so the u64 2D path and all
// N != 2 stay on the generic cascade.
// ===========================================================================

/// Nibble -> spread-by-1 byte LUT (`b3 b2 b1 b0 -> 0 b3 0 b2 0 b1 0 b0`).
const MORTON2_SPREAD_LUT: v128 = u8x16(
    0x00, 0x01, 0x04, 0x05, 0x10, 0x11, 0x14, 0x15, 0x40, 0x41, 0x44, 0x45, 0x50, 0x51, 0x54, 0x55,
);
/// Nibble -> 2-bit compress LUT (gather bits 0 and 2: `i -> bit0(i) | bit2(i)<<1`).
const MORTON2_COMPRESS_LUT: v128 = u8x16(0, 1, 0, 1, 2, 3, 2, 3, 0, 1, 0, 1, 2, 3, 2, 3);

/// Spread the low 8 bits of each 16-bit lane by one (2D Morton).
#[inline(always)]
pub fn wasm_morton2_spread_epu16x(v: v128) -> v128 {
    let c = v128_and(v, u16x8_splat(0x00FF));
    let n = v128_and(v128_or(c, i16x8_shl(c, 4)), u16x8_splat(0x0F0F));
    i8x16_swizzle(MORTON2_SPREAD_LUT, n) // n bytes are already in 0..=15
}

/// Spread the low 16 bits of each 32-bit lane by one (2D Morton).
#[inline(always)]
pub fn wasm_morton2_spread_epu32x(v: v128) -> v128 {
    let c = v128_and(v, u32x4_splat(0x0000_FFFF));
    let c = v128_and(v128_or(c, i32x4_shl(c, 8)), u32x4_splat(0x00FF_00FF));
    let n = v128_and(v128_or(c, i32x4_shl(c, 4)), u32x4_splat(0x0F0F_0F0F));
    i8x16_swizzle(MORTON2_SPREAD_LUT, n)
}

/// Per-16-bit-lane 2D Morton encode: low 8 bits of `x` (even) with `y` (odd).
#[inline(always)]
pub fn wasm_morton2_epu16x(x: v128, y: v128) -> v128 {
    v128_or(
        wasm_morton2_spread_epu16x(x),
        i16x8_shl(wasm_morton2_spread_epu16x(y), 1),
    )
}

/// Per-32-bit-lane 2D Morton encode: low 16 bits of `x` (even) with `y` (odd).
#[inline(always)]
pub fn wasm_morton2_epu32x(x: v128, y: v128) -> v128 {
    v128_or(
        wasm_morton2_spread_epu32x(x),
        i32x4_shl(wasm_morton2_spread_epu32x(y), 1),
    )
}

/// Compress the even bits of each 16-bit lane back to a contiguous low 8 bits,
/// the inverse of [`wasm_morton2_spread_epu16x`].
#[inline(always)]
pub fn wasm_morton2_compress_epu16x(v: v128) -> v128 {
    let nib = u16x8_splat(0x0F0F);
    let e = v128_and(v, u16x8_splat(0x5555));
    // indices masked to a nibble (`swizzle` zeroes lanes whose index is >= 16)
    let lo = i8x16_swizzle(MORTON2_COMPRESS_LUT, v128_and(e, nib));
    let hi = i8x16_swizzle(MORTON2_COMPRESS_LUT, v128_and(u16x8_shr(e, 4), nib));
    let n = v128_and(v128_or(lo, i16x8_shl(hi, 2)), nib);
    v128_and(v128_or(n, u16x8_shr(n, 4)), u16x8_splat(0x00FF))
}

/// Compress the even bits of each 32-bit lane back to a contiguous low 16 bits,
/// the inverse of [`wasm_morton2_spread_epu32x`].
#[inline(always)]
pub fn wasm_morton2_compress_epu32x(v: v128) -> v128 {
    let nib = u32x4_splat(0x0F0F_0F0F);
    let e = v128_and(v, u32x4_splat(0x5555_5555));
    let lo = i8x16_swizzle(MORTON2_COMPRESS_LUT, v128_and(e, nib));
    let hi = i8x16_swizzle(MORTON2_COMPRESS_LUT, v128_and(u32x4_shr(e, 4), nib));
    let n = v128_and(v128_or(lo, i32x4_shl(hi, 2)), nib);
    let c = v128_and(v128_or(n, u32x4_shr(n, 4)), u32x4_splat(0x00FF_00FF));
    v128_and(v128_or(c, u32x4_shr(c, 8)), u32x4_splat(0x0000_FFFF))
}

// ---------------------------------------------------------------------------
// Per-lane variable shifts for 8- and 16-bit lanes.
//
// SIMD128 has no variable shift at any width (`i16x8.shl` and friends take a
// single scalar count for the whole vector), so these walk the low bits of the
// per-lane count and conditionally apply a constant shift for each. Cheaper
// here than the x86 equivalents on two counts: wasm has real 8-bit uniform
// shifts (no widen-and-mask), and `v128.bitselect` blends in one instruction.
//
// Only bits `0..log2(width)` of the count are examined, so a count of `s`
// behaves as `s & (width - 1)`, matching the scalar oracle (Rust's `<<`/`>>`
// mask the shift amount).
// ---------------------------------------------------------------------------

macro_rules! wasm_varshift_step {
    ($x:ident, $shifts:ident, $splat:ident, $eq:ident, $bit:expr, $shifted:expr) => {{
        let sel = $splat($bit);
        let m = $eq(v128_and($shifts, sel), sel);
        $x = v128_bitselect($shifted, $x, m);
    }};
}

/// POLYFILL: per-lane variable logical left shift of 16-bit lanes.
#[inline(always)]
pub fn wasm_shlv_i16x8(value: v128, shifts: v128) -> v128 {
    let mut x = value;
    wasm_varshift_step!(x, shifts, i16x8_splat, i16x8_eq, 1, i16x8_shl(x, 1));
    wasm_varshift_step!(x, shifts, i16x8_splat, i16x8_eq, 2, i16x8_shl(x, 2));
    wasm_varshift_step!(x, shifts, i16x8_splat, i16x8_eq, 4, i16x8_shl(x, 4));
    wasm_varshift_step!(x, shifts, i16x8_splat, i16x8_eq, 8, i16x8_shl(x, 8));
    x
}

/// POLYFILL: per-lane variable logical right shift of 16-bit lanes.
#[inline(always)]
pub fn wasm_shrv_u16x8(value: v128, shifts: v128) -> v128 {
    let mut x = value;
    wasm_varshift_step!(x, shifts, i16x8_splat, i16x8_eq, 1, u16x8_shr(x, 1));
    wasm_varshift_step!(x, shifts, i16x8_splat, i16x8_eq, 2, u16x8_shr(x, 2));
    wasm_varshift_step!(x, shifts, i16x8_splat, i16x8_eq, 4, u16x8_shr(x, 4));
    wasm_varshift_step!(x, shifts, i16x8_splat, i16x8_eq, 8, u16x8_shr(x, 8));
    x
}

/// POLYFILL: per-lane variable arithmetic right shift of `i16` lanes.
#[inline(always)]
pub fn wasm_shrv_i16x8(value: v128, shifts: v128) -> v128 {
    let mut x = value;
    wasm_varshift_step!(x, shifts, i16x8_splat, i16x8_eq, 1, i16x8_shr(x, 1));
    wasm_varshift_step!(x, shifts, i16x8_splat, i16x8_eq, 2, i16x8_shr(x, 2));
    wasm_varshift_step!(x, shifts, i16x8_splat, i16x8_eq, 4, i16x8_shr(x, 4));
    wasm_varshift_step!(x, shifts, i16x8_splat, i16x8_eq, 8, i16x8_shr(x, 8));
    x
}

/// POLYFILL: per-lane variable logical left shift of byte lanes.
#[inline(always)]
pub fn wasm_shlv_i8x16(value: v128, shifts: v128) -> v128 {
    let mut x = value;
    wasm_varshift_step!(x, shifts, i8x16_splat, i8x16_eq, 1, i8x16_shl(x, 1));
    wasm_varshift_step!(x, shifts, i8x16_splat, i8x16_eq, 2, i8x16_shl(x, 2));
    wasm_varshift_step!(x, shifts, i8x16_splat, i8x16_eq, 4, i8x16_shl(x, 4));
    x
}

/// POLYFILL: per-lane variable logical right shift of byte lanes.
#[inline(always)]
pub fn wasm_shrv_u8x16(value: v128, shifts: v128) -> v128 {
    let mut x = value;
    wasm_varshift_step!(x, shifts, i8x16_splat, i8x16_eq, 1, u8x16_shr(x, 1));
    wasm_varshift_step!(x, shifts, i8x16_splat, i8x16_eq, 2, u8x16_shr(x, 2));
    wasm_varshift_step!(x, shifts, i8x16_splat, i8x16_eq, 4, u8x16_shr(x, 4));
    x
}

/// POLYFILL: per-lane variable arithmetic right shift of `i8` lanes.
#[inline(always)]
pub fn wasm_shrv_i8x16(value: v128, shifts: v128) -> v128 {
    let mut x = value;
    wasm_varshift_step!(x, shifts, i8x16_splat, i8x16_eq, 1, i8x16_shr(x, 1));
    wasm_varshift_step!(x, shifts, i8x16_splat, i8x16_eq, 2, i8x16_shr(x, 2));
    wasm_varshift_step!(x, shifts, i8x16_splat, i8x16_eq, 4, i8x16_shr(x, 4));
    x
}

// ---------------------------------------------------------------------------
// Bit counts.
//
// Trailing zeros is `popcnt(!x & (x - 1))`: the mask of the trailing zeros,
// counted by the native byte popcount. Leading zeros at 8/16-bit comes from
// two `swizzle` nibble tables, at 32-bit from the f32 exponent, as in the x86
// `_mm_lzcnt_epi32x_v1`.
// ---------------------------------------------------------------------------

/// Mask of each lane's trailing zeros (`!x & (x - 1)`), 8-bit lanes.
#[inline(always)]
fn trailing_zero_mask_i8x16(v: v128) -> v128 {
    v128_andnot(i8x16_sub(v, i8x16_splat(1)), v)
}

/// POLYFILL: per-byte `trailing_zeros`.
#[inline(always)]
pub fn wasm_tzcnt_u8x16(v: v128) -> v128 {
    i8x16_popcnt(trailing_zero_mask_i8x16(v))
}

/// POLYFILL: per-16-bit-lane `trailing_zeros`.
#[inline(always)]
pub fn wasm_tzcnt_u16x8(v: v128) -> v128 {
    let m = v128_andnot(i16x8_sub(v, i16x8_splat(1)), v);
    i16x8_extadd_pairwise_u8x16(i8x16_popcnt(m))
}

/// POLYFILL: per-32-bit-lane `trailing_zeros`.
#[inline(always)]
pub fn wasm_tzcnt_u32x4(v: v128) -> v128 {
    let m = v128_andnot(i32x4_sub(v, i32x4_splat(1)), v);
    i32x4_extadd_pairwise_u16x8(i16x8_extadd_pairwise_u8x16(i8x16_popcnt(m)))
}

/// POLYFILL: per-byte `leading_zeros`. The high-nibble table maps 0 to 8 and
/// the low-nibble table is offset by 4, so a `min` of the two needs no
/// zero-nibble select.
#[inline(always)]
pub fn wasm_lzcnt_u8x16(v: v128) -> v128 {
    const HI: v128 = u8x16(8, 3, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0);
    const LO: v128 = u8x16(8, 7, 6, 6, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4);
    let hi = i8x16_swizzle(HI, u8x16_shr(v, 4));
    let lo = i8x16_swizzle(LO, v128_and(v, u8x16_splat(0x0F)));
    u8x16_min(hi, lo)
}

/// POLYFILL: per-byte `ilog2p1`, as the `max` of two nibble tables.
#[inline(always)]
pub fn wasm_ilog2p1_u8x16(v: v128) -> v128 {
    const HI: v128 = u8x16(0, 5, 6, 6, 7, 7, 7, 7, 8, 8, 8, 8, 8, 8, 8, 8);
    const LO: v128 = u8x16(0, 1, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4);
    let hi = i8x16_swizzle(HI, u8x16_shr(v, 4));
    let lo = i8x16_swizzle(LO, v128_and(v, u8x16_splat(0x0F)));
    u8x16_max(hi, lo)
}

/// POLYFILL: per-16-bit-lane `leading_zeros`: the high byte's count, plus the
/// low byte's count when the high byte is zero (its count is 8).
#[inline(always)]
pub fn wasm_lzcnt_u16x8(v: v128) -> v128 {
    let b = wasm_lzcnt_u8x16(v);
    let hi = u16x8_shr(b, 8);
    let lo = v128_and(b, u16x8_splat(0x00FF));
    i16x8_add(hi, v128_and(lo, i16x8_eq(hi, u16x8_splat(8))))
}

/// Biased f32 exponent of `x & !(x >> 1)`; see `_mm_lzcnt_epi32x_v1`.
#[inline(always)]
fn top_bit_exponent_u32x4(v: v128) -> v128 {
    let y = v128_andnot(v, u32x4_shr(v, 1));
    u32x4_shr(f32x4_convert_i32x4(y), 23)
}

/// POLYFILL: per-32-bit-lane `leading_zeros`.
#[inline(always)]
pub fn wasm_lzcnt_u32x4(v: v128) -> v128 {
    let e = top_bit_exponent_u32x4(v);
    u16x8_min(u16x8_sub_sat(u32x4_splat(158), e), u32x4_splat(32))
}

/// POLYFILL: per-32-bit-lane `ilog2p1`.
#[inline(always)]
pub fn wasm_ilog2p1_u32x4(v: v128) -> v128 {
    let e = top_bit_exponent_u32x4(v);
    u16x8_min(u16x8_sub_sat(e, u32x4_splat(126)), u32x4_splat(32))
}

/// Biased f64 exponent of the top set bit per 64-bit lane, from the two 32-bit
/// halves as exact doubles, see `top_bit_exponent_epi64` (x86 v1). Neither
/// operand of `f64x2_pmax` can be NaN or negative, so its select matches `max`.
#[inline(always)]
fn top_bit_exponent_u64x2(v: v128) -> v128 {
    const TWO84: v128 = u64x2(0x4530_0000_0000_0000, 0x4530_0000_0000_0000);
    const TWO52: v128 = u64x2(0x4330_0000_0000_0000, 0x4330_0000_0000_0000);
    let hi = f64x2_sub(v128_or(u64x2_shr(v, 32), TWO84), TWO84);
    let lo = f64x2_sub(v128_or(v128_and(v, u64x2_splat(0xFFFF_FFFF)), TWO52), TWO52);
    u64x2_shr(f64x2_pmax(hi, lo), 52)
}

/// POLYFILL: per-64-bit-lane `leading_zeros`.
#[inline(always)]
pub fn wasm_lzcnt_u64x2(v: v128) -> v128 {
    let e = top_bit_exponent_u64x2(v);
    u16x8_min(u16x8_sub_sat(u64x2_splat(1086), e), u64x2_splat(64))
}

/// POLYFILL: per-64-bit-lane `ilog2p1`.
#[inline(always)]
pub fn wasm_ilog2p1_u64x2(v: v128) -> v128 {
    u16x8_sub_sat(top_bit_exponent_u64x2(v), u64x2_splat(1022))
}

/// POLYFILL: per-64-bit-lane population count. The dword sums are added in
/// place (the high dword's count lands on the low one) and the high dword is
/// masked off, with no shuffle.
#[inline(always)]
pub fn wasm_popcnt_u64x2(v: v128) -> v128 {
    let s = i32x4_extadd_pairwise_u16x8(i16x8_extadd_pairwise_u8x16(i8x16_popcnt(v)));
    v128_and(i64x2_add(s, u64x2_shr(s, 32)), u64x2_splat(0xFF))
}

/// POLYFILL: per-64-bit-lane `trailing_zeros`, the popcount of `(x - 1) & !x`.
#[inline(always)]
pub fn wasm_tzcnt_u64x2(v: v128) -> v128 {
    wasm_popcnt_u64x2(v128_andnot(i64x2_sub(v, i64x2_splat(1)), v))
}

/// Largest table, in bytes, [`wasm_lookup_bytes`] serves. Past it, one
/// `swizzle` + `sub` + `or` per 16-byte block stops beating the 16-lane scalar loop.
pub const WASM_LOOKUP_MAX_BYTES: usize = 128;

/// Byte-table lookup, `result[i] = values[ctrl[i]]`, for tables of 1 to
/// [`WASM_LOOKUP_MAX_BYTES`] bytes. `ctrl` holds byte indices, so wider elements
/// pass the `wasm_ctrl_x*` expansion of their lane indices.
///
/// `u8x16.swizzle` zeroes every lane whose control is 16 or more, so block `k`
/// sees `ctrl - 16k` (wrapping), returns zero outside the block, and the blocks
/// merge with a plain OR. A length that is not a multiple of 16 ends on a block
/// at `len - 16` that overlaps its predecessor rather than reading past the
/// table. Lanes inside both read the same entry twice, which the OR keeps.
/// Tables under 16 bytes are copied into a padded block. Plain `swizzle`, never
/// the relaxed form: its out-of-range lanes are not guaranteed zero.
///
/// # Safety
///
/// `values` is readable for `len` bytes, `1 <= len <= WASM_LOOKUP_MAX_BYTES`,
/// and every control byte is `< len`.
#[inline(always)]
pub unsafe fn wasm_lookup_bytes(values: *const u8, len: usize, ctrl: v128) -> v128 {
    debug_assert!(len >= 1 && len <= WASM_LOOKUP_MAX_BYTES);

    if len < 16 {
        let mut padded = [0u8; 16];
        core::ptr::copy_nonoverlapping(values, padded.as_mut_ptr(), len);
        return u8x16_swizzle(v128_load(padded.as_ptr() as *const v128), ctrl);
    }

    let mut acc = u8x16_swizzle(v128_load(values as *const v128), ctrl);

    let mut k = 1;
    while k < len / 16 {
        let block = u8x16_swizzle(
            v128_load(values.add(16 * k) as *const v128),
            u8x16_sub(ctrl, u8x16_splat(16 * k as u8)),
        );
        acc = v128_or(acc, block);
        k += 1;
    }

    if len % 16 != 0 {
        let at = len - 16;
        let tail = u8x16_swizzle(
            v128_load(values.add(at) as *const v128),
            u8x16_sub(ctrl, u8x16_splat(at as u8)),
        );
        acc = v128_or(acc, tail);
    }

    acc
}
