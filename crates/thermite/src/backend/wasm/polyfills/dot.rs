//! Widening dot-accumulate, wasm SIMD128 (see the x86-v1 module for the naming and the
//! derivations). `i32x4.dot_i16x8_s` is x86 `pmaddwd`, so the exact forms are the SSE2
//! ones. The relaxed byte form is `i32x4.relaxed_dot_i8x16_i7x16_add_s`.

use super::*;

/// The even (`ODD = false`) or odd byte of each `i16` lane, zero- or sign-extended.
#[inline(always)]
fn bytes_i16<const S: bool, const ODD: bool>(x: v128) -> v128 {
    if const { S && ODD } {
        i16x8_shr(x, 8)
    } else if const { S } {
        i16x8_shr(i16x8_shl(x, 8), 8)
    } else if const { ODD } {
        u16x8_shr(x, 8)
    } else {
        v128_and(x, i16x8_splat(0x00ff))
    }
}

/// Byte quads, exact: both operands widen to `i16` halves, two `dot_i16x8`.
#[inline(always)]
pub unsafe fn wasm_dpb_i32<const SA: bool, const SB: bool>(src: v128, a: v128, b: v128) -> v128 {
    let even = i32x4_dot_i16x8(bytes_i16::<SA, false>(a), bytes_i16::<SB, false>(b));
    let odd = i32x4_dot_i16x8(bytes_i16::<SA, true>(a), bytes_i16::<SB, true>(b));
    i32x4_add(src, i32x4_add(even, odd))
}

/// Relaxed byte quads: `relaxed_dot_i8x16_i7x16_add` takes one signed operand and one
/// whose lanes must be `<= 127`. With both operands signed the precondition does not fit
/// it, so `i8 x i8` takes the exact form.
#[inline(always)]
pub unsafe fn wasm_dpb_relaxed_i32<const SA: bool, const SB: bool>(src: v128, a: v128, b: v128) -> v128 {
    if const { SA && SB } {
        wasm_dpb_i32::<SA, SB>(src, a, b)
    } else if const { SA } {
        i32x4_relaxed_dot_i8x16_i7x16_add(a, b, src)
    } else {
        i32x4_relaxed_dot_i8x16_i7x16_add(b, a, src)
    }
}

/// Word pairs, wrapping: `dot_i16x8` plus the unsigned-word fixups.
#[inline(always)]
pub unsafe fn wasm_dpw_i32<const SA: bool, const SB: bool>(src: v128, a: v128, b: v128) -> v128 {
    let ones = i16x8_splat(1);
    let mut p = i32x4_dot_i16x8(a, b);
    if const { !SA } {
        p = i32x4_add(p, i32x4_shl(i32x4_dot_i16x8(v128_and(b, i16x8_shr(a, 15)), ones), 16));
    }
    if const { !SB } {
        p = i32x4_add(p, i32x4_shl(i32x4_dot_i16x8(v128_and(a, i16x8_shr(b, 15)), ones), 16));
    }
    i32x4_add(src, p)
}

/// No native saturating forms: the macro falls back to the exact sum or the generic path.
#[inline(always)]
pub unsafe fn wasm_dps_none<const SA: bool, const SB: bool>(_: v128, _: v128, _: v128) -> Option<v128> {
    None
}
