//! Widening dot-accumulate, NEON (see the x86-v1 module for the naming). Operands arrive
//! as unsigned storage and the accumulator as its unsigned view, with the operands'
//! signedness as `<SA, SB>`. Same-signed operands multiply with `vmull` straight into
//! double-width products. Mixed ones widen first, since `vmull` has no mixed form. The
//! products are exact (or exact mod `2^lane` for the wrapping forms), then pairwise adds
//! group them.
//!
//! `sdot`/`udot` (`dotprod`) and `usdot` (`i8mm`, nightly) replace the byte form when
//! enabled at compile time.

use super::*;

// No native saturating forms: the macro falls back to the exact sum or the generic path.
macro_rules! no_sat {
    ($($name:ident: $acc:ty, $op:ty;)*) => {$(
        #[inline(always)]
        pub unsafe fn $name<const SA: bool, const SB: bool>(_: $acc, _: $op, _: $op) -> Option<$acc> {
            None
        }
    )*};
}

no_sat! {
    neon_dpbs_u32: uint32x4_t, uint8x16_t;
    neon_dpws_u32: uint32x4_t, uint16x8_t;
    neon_dpw4s_u64: uint64x2_t, uint16x8_t;
    neon_dpds_u64: uint64x2_t, uint32x4_t;
}

/// Byte quads into `u32` lanes, exact.
#[inline(always)]
pub unsafe fn neon_dpb_u32<const SA: bool, const SB: bool>(
    src: uint32x4_t,
    a: uint8x16_t,
    b: uint8x16_t,
) -> uint32x4_t {
    #[cfg(target_feature = "dotprod")]
    if const { SA && SB } {
        let s = vreinterpretq_s32_u32(src);
        return vreinterpretq_u32_s32(vdotq_s32(s, vreinterpretq_s8_u8(a), vreinterpretq_s8_u8(b)));
    } else if const { !SA && !SB } {
        return vdotq_u32(src, a, b);
    }
    #[cfg(all(feature = "nightly", target_feature = "i8mm"))]
    if const { !SA && SB } {
        return vreinterpretq_u32_s32(vusdotq_s32(vreinterpretq_s32_u32(src), a, vreinterpretq_s8_u8(b)));
    } else if const { SA && !SB } {
        return vreinterpretq_u32_s32(vusdotq_s32(vreinterpretq_s32_u32(src), b, vreinterpretq_s8_u8(a)));
    }

    // Byte products as 16-bit words: exact as `u16` for `u8 x u8`, as `i16` otherwise.
    let (p0, p1) = if const { SA && SB } {
        let (a, b) = (vreinterpretq_s8_u8(a), vreinterpretq_s8_u8(b));
        (
            vreinterpretq_u16_s16(vmull_s8(vget_low_s8(a), vget_low_s8(b))),
            vreinterpretq_u16_s16(vmull_high_s8(a, b)),
        )
    } else if const { !SA && !SB } {
        (vmull_u8(vget_low_u8(a), vget_low_u8(b)), vmull_high_u8(a, b))
    } else {
        let (u, s) = if SA {
            (b, vreinterpretq_s8_u8(a))
        } else {
            (a, vreinterpretq_s8_u8(b))
        };
        let (u0, u1) = (
            vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(u))),
            vreinterpretq_s16_u16(vmovl_high_u8(u)),
        );
        let (s0, s1) = (vmovl_s8(vget_low_s8(s)), vmovl_high_s8(s));
        (
            vreinterpretq_u16_s16(vmulq_s16(u0, s0)),
            vreinterpretq_u16_s16(vmulq_s16(u1, s1)),
        )
    };
    let (q0, q1) = if const { SA || SB } {
        let (p0, p1) = (vreinterpretq_s16_u16(p0), vreinterpretq_s16_u16(p1));
        (
            vreinterpretq_u32_s32(vpaddlq_s16(p0)),
            vreinterpretq_u32_s32(vpaddlq_s16(p1)),
        )
    } else {
        (vpaddlq_u16(p0), vpaddlq_u16(p1))
    };
    vaddq_u32(src, vpaddq_u32(q0, q1))
}

/// Word products of lanes `0..4` and `4..8` as 32-bit lanes: exact as `u32` for
/// `u16 x u16`, as `i32` otherwise.
#[inline(always)]
unsafe fn word_products<const SA: bool, const SB: bool>(a: uint16x8_t, b: uint16x8_t) -> (uint32x4_t, uint32x4_t) {
    if const { SA && SB } {
        let (a, b) = (vreinterpretq_s16_u16(a), vreinterpretq_s16_u16(b));
        (
            vreinterpretq_u32_s32(vmull_s16(vget_low_s16(a), vget_low_s16(b))),
            vreinterpretq_u32_s32(vmull_high_s16(a, b)),
        )
    } else if const { !SA && !SB } {
        (vmull_u16(vget_low_u16(a), vget_low_u16(b)), vmull_high_u16(a, b))
    } else {
        let (u, s) = if SA {
            (b, vreinterpretq_s16_u16(a))
        } else {
            (a, vreinterpretq_s16_u16(b))
        };
        let (u0, u1) = (
            vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(u))),
            vreinterpretq_s32_u32(vmovl_high_u16(u)),
        );
        let (s0, s1) = (vmovl_s16(vget_low_s16(s)), vmovl_high_s16(s));
        (
            vreinterpretq_u32_s32(vmulq_s32(u0, s0)),
            vreinterpretq_u32_s32(vmulq_s32(u1, s1)),
        )
    }
}

/// Word pairs into `u32` lanes, wrapping.
#[inline(always)]
pub unsafe fn neon_dpw_u32<const SA: bool, const SB: bool>(
    src: uint32x4_t,
    a: uint16x8_t,
    b: uint16x8_t,
) -> uint32x4_t {
    let (p0, p1) = word_products::<SA, SB>(a, b);
    vaddq_u32(src, vpaddq_u32(p0, p1))
}

/// Word quads into `u64` lanes: the products widen exactly, so this is exact.
#[inline(always)]
pub unsafe fn neon_dpw4_u64<const SA: bool, const SB: bool>(
    src: uint64x2_t,
    a: uint16x8_t,
    b: uint16x8_t,
) -> uint64x2_t {
    let (p0, p1) = word_products::<SA, SB>(a, b);
    let (q0, q1) = if const { SA || SB } {
        (
            vreinterpretq_u64_s64(vpaddlq_s32(vreinterpretq_s32_u32(p0))),
            vreinterpretq_u64_s64(vpaddlq_s32(vreinterpretq_s32_u32(p1))),
        )
    } else {
        (vpaddlq_u32(p0), vpaddlq_u32(p1))
    };
    vaddq_u64(src, vpaddq_u64(q0, q1))
}

/// Dword pairs into `u64` lanes, wrapping. A mixed pair multiplies as signed and adds back
/// `2^32 h_u s` for each unsigned lane `u` with its top bit `h_u` set (only the low 32 bits
/// of `s` matter mod `2^64`).
#[inline(always)]
pub unsafe fn neon_dpd_u64<const SA: bool, const SB: bool>(
    src: uint64x2_t,
    a: uint32x4_t,
    b: uint32x4_t,
) -> uint64x2_t {
    let (p0, p1) = if const { !SA && !SB } {
        (vmull_u32(vget_low_u32(a), vget_low_u32(b)), vmull_high_u32(a, b))
    } else {
        let (sa, sb) = (vreinterpretq_s32_u32(a), vreinterpretq_s32_u32(b));
        let mut p0 = vreinterpretq_u64_s64(vmull_s32(vget_low_s32(sa), vget_low_s32(sb)));
        let mut p1 = vreinterpretq_u64_s64(vmull_high_s32(sa, sb));
        if const { SA != SB } {
            // `u`: the unsigned operand's lanes, `s`: the signed operand's bits.
            let (u, s) = if SA { (sb, a) } else { (sa, b) };
            let h = vshrq_n_s32::<31>(u);
            let (h0, h1) = (
                vreinterpretq_u64_s64(vmovl_s32(vget_low_s32(h))),
                vreinterpretq_u64_s64(vmovl_high_s32(h)),
            );
            p0 = vaddq_u64(p0, vandq_u64(h0, vshll_n_u32::<32>(vget_low_u32(s))));
            p1 = vaddq_u64(p1, vandq_u64(h1, vshll_high_n_u32::<32>(s)));
        }
        (p0, p1)
    };
    vaddq_u64(src, vpaddq_u64(p0, p1))
}
