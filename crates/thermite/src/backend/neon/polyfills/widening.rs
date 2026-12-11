//! Widening multiply, NEON. `vmull`/`vmull_high` multiply the low/high half of the lanes
//! into a full register of double-width products, so the lane-ordered layout is native.
//! Even/odd first narrows each operand: `vmovn` keeps the low (even) element of each
//! double-width lane, `vshrn` the high (odd) one.
//!
//! `neon_mul_low_halves_*` (named by the wide lane) is the lane-preserving form: `vmovn`
//! each wide operand to its low halves, then `vmull` them back to full width. It is also
//! the even half of the even/odd pair.

use super::*;

macro_rules! neon_wmul {
    ($(
        $evenodd:ident, $lohi:ident, $low_halves:ident: $nt:ty => $wt:ty,
        $reint:ident, $movn:ident, $shrn:ident::<$shift:literal>, $get_low:ident, $mull:ident, $mull_high:ident;
    )*) => {$(
        #[inline(always)]
        pub unsafe fn $low_halves(a: $wt, b: $wt) -> $wt {
            $mull($movn(a), $movn(b))
        }

        #[inline(always)]
        pub unsafe fn $evenodd(a: $nt, b: $nt) -> ($wt, $wt) {
            let (a, b) = ($reint(a), $reint(b));
            ($low_halves(a, b), $mull($shrn::<$shift>(a), $shrn::<$shift>(b)))
        }

        #[inline(always)]
        pub unsafe fn $lohi(a: $nt, b: $nt) -> ($wt, $wt) {
            ($mull($get_low(a), $get_low(b)), $mull_high(a, b))
        }
    )*};
}

/// 8-bit lanes multiply their low nibbles. NEON has a native byte multiply.
#[inline(always)]
pub unsafe fn neon_mul_low_halves_u8(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
    let low = vdupq_n_u8(0x0f);
    vmulq_u8(vandq_u8(a, low), vandq_u8(b, low))
}

#[inline(always)]
pub unsafe fn neon_mul_low_halves_s8(a: int8x16_t, b: int8x16_t) -> int8x16_t {
    vmulq_s8(vshrq_n_s8::<4>(vshlq_n_s8::<4>(a)), vshrq_n_s8::<4>(vshlq_n_s8::<4>(b)))
}

neon_wmul! {
    neon_wmul_evenodd_u8, neon_wmul_lohi_u8, neon_mul_low_halves_u16: uint8x16_t => uint16x8_t,
        vreinterpretq_u16_u8, vmovn_u16, vshrn_n_u16::<8>, vget_low_u8, vmull_u8, vmull_high_u8;
    neon_wmul_evenodd_s8, neon_wmul_lohi_s8, neon_mul_low_halves_s16: int8x16_t => int16x8_t,
        vreinterpretq_s16_s8, vmovn_s16, vshrn_n_s16::<8>, vget_low_s8, vmull_s8, vmull_high_s8;
    neon_wmul_evenodd_u16, neon_wmul_lohi_u16, neon_mul_low_halves_u32: uint16x8_t => uint32x4_t,
        vreinterpretq_u32_u16, vmovn_u32, vshrn_n_u32::<16>, vget_low_u16, vmull_u16, vmull_high_u16;
    neon_wmul_evenodd_s16, neon_wmul_lohi_s16, neon_mul_low_halves_s32: int16x8_t => int32x4_t,
        vreinterpretq_s32_s16, vmovn_s32, vshrn_n_s32::<16>, vget_low_s16, vmull_s16, vmull_high_s16;
    neon_wmul_evenodd_u32, neon_wmul_lohi_u32, neon_mul_low_halves_u64: uint32x4_t => uint64x2_t,
        vreinterpretq_u64_u32, vmovn_u64, vshrn_n_u64::<32>, vget_low_u32, vmull_u32, vmull_high_u32;
    neon_wmul_evenodd_s32, neon_wmul_lohi_s32, neon_mul_low_halves_s64: int32x4_t => int64x2_t,
        vreinterpretq_s64_s32, vmovn_s64, vshrn_n_s64::<32>, vget_low_s32, vmull_s32, vmull_high_s32;
}
