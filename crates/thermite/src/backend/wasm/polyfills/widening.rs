//! Widening multiply, SIMD128. `extmul_low`/`extmul_high` multiply the low/high half of the
//! lanes into double-width products, so the lane-ordered layout is native. Even/odd first
//! gathers each operand's even lanes into the low half and odd lanes into the high half
//! with one shuffle, then runs the same pair.

use super::*;

#[inline(always)]
fn deinterleave32(a: v128) -> v128 {
    i32x4_shuffle::<0, 2, 1, 3>(a, a)
}

#[inline(always)]
fn deinterleave16(a: v128) -> v128 {
    i16x8_shuffle::<0, 2, 4, 6, 1, 3, 5, 7>(a, a)
}

#[inline(always)]
fn deinterleave8(a: v128) -> v128 {
    i8x16_shuffle::<0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15>(a, a)
}

// `$low_halves` (named by the wide lane) is the lane-preserving form: the even narrow
// lanes are each wide lane's low half, so it is the `extmul_low` half of `$evenodd`.
macro_rules! wasm_wmul {
    ($($evenodd:ident, $lohi:ident, $low_halves:ident: $deint:ident, $low:ident, $high:ident;)*) => {$(
        #[inline(always)]
        pub unsafe fn $lohi(a: v128, b: v128) -> (v128, v128) {
            ($low(a, b), $high(a, b))
        }

        #[inline(always)]
        pub unsafe fn $evenodd(a: v128, b: v128) -> (v128, v128) {
            $lohi($deint(a), $deint(b))
        }

        #[inline(always)]
        pub unsafe fn $low_halves(a: v128, b: v128) -> v128 {
            $low($deint(a), $deint(b))
        }
    )*};
}

wasm_wmul! {
    wasm_wmul_evenodd_u8, wasm_wmul_lohi_u8, wasm_mul_low_halves_u16:
        deinterleave8, u16x8_extmul_low_u8x16, u16x8_extmul_high_u8x16;
    wasm_wmul_evenodd_i8, wasm_wmul_lohi_i8, wasm_mul_low_halves_i16:
        deinterleave8, i16x8_extmul_low_i8x16, i16x8_extmul_high_i8x16;
    wasm_wmul_evenodd_u16, wasm_wmul_lohi_u16, wasm_mul_low_halves_u32:
        deinterleave16, u32x4_extmul_low_u16x8, u32x4_extmul_high_u16x8;
    wasm_wmul_evenodd_i16, wasm_wmul_lohi_i16, wasm_mul_low_halves_i32:
        deinterleave16, i32x4_extmul_low_i16x8, i32x4_extmul_high_i16x8;
    wasm_wmul_evenodd_u32, wasm_wmul_lohi_u32, wasm_mul_low_halves_u64:
        deinterleave32, u64x2_extmul_low_u32x4, u64x2_extmul_high_u32x4;
    wasm_wmul_evenodd_i32, wasm_wmul_lohi_i32, wasm_mul_low_halves_i64:
        deinterleave32, i64x2_extmul_low_i32x4, i64x2_extmul_high_i32x4;
}
