use super::*;

// ---------------------------------------------------------------------------
// Approximate reciprocal / reciprocal-sqrt.
//
// `vrecpeq`/`vrsqrteq` are only ~8-bit estimates, coarser than the ~12-bit
// x86 `rcpps`/`rsqrtps` that Thermite's policy kernels calibrate their
// refinement around. One fused Newton step (`vrecpsq`/`vrsqrtsq`, a single
// instruction each) lifts them to ~16 bits, above the x86 estimates, so
// `FloatRegister::rcp`/`rsqrt` on NEON includes that step.
// ---------------------------------------------------------------------------

/// ~16-bit reciprocal estimate: `vrecpe` + one `vrecps` Newton step.
#[inline(always)]
pub fn neon_rcp_f32(v: float32x4_t) -> float32x4_t {
    unsafe {
        let e = vrecpeq_f32(v);
        vmulq_f32(e, vrecpsq_f32(v, e))
    }
}

/// ~16-bit reciprocal estimate for `f64` lanes.
#[inline(always)]
pub fn neon_rcp_f64(v: float64x2_t) -> float64x2_t {
    unsafe {
        let e = vrecpeq_f64(v);
        vmulq_f64(e, vrecpsq_f64(v, e))
    }
}

/// ~16-bit reciprocal-sqrt estimate: `vrsqrte` + one `vrsqrts` Newton step.
///
/// Edge-case divergence from x86 `rsqrtps`: `rsqrt(0)` is `NaN` here (the
/// refinement computes `0 * inf`), where x86 returns `inf`. This is the same
/// acknowledged-unfixable divergence sse2neon documents (DLTcollab/sse2neon
/// issue #526); approximate ops are compared with relative tolerance and the
/// math kernels guard specials behind policy checks, so it is tolerated
/// rather than patched (masking it would cost 2+ ops on every call).
#[inline(always)]
pub fn neon_rsqrt_f32(v: float32x4_t) -> float32x4_t {
    unsafe {
        let e = vrsqrteq_f32(v);
        vmulq_f32(e, vrsqrtsq_f32(vmulq_f32(v, e), e))
    }
}

/// ~16-bit reciprocal-sqrt estimate for `f64` lanes.
#[inline(always)]
pub fn neon_rsqrt_f64(v: float64x2_t) -> float64x2_t {
    unsafe {
        let e = vrsqrteq_f64(v);
        vmulq_f64(e, vrsqrtsq_f64(vmulq_f64(v, e), e))
    }
}

// ---------------------------------------------------------------------------
// 8/16-bit integer division through f32 reciprocals.
//
// Lanes are widened to u32, and the quotient is `trunc((a + 0.5) * r)` with
// `r ~ 1 / b`. Writing `a = n * b + rem`, `(a + 0.5) / b` sits at least
// `0.5 / b` from every integer, so truncation is exact when
// `(a + 0.5) * e < 0.5` (`e` = relative error of the product). `frecpe` is
// bit-exactly specified by the Arm ARM. Its worst relative error over every
// f32 in [1, 4) is 2.85e-3 (2^-8.45), one `frecps` step brings it to 8.3e-6
// (2^-16.9), a second to 1.15e-7 (2^-23.06).
//
// Signed division runs on magnitudes: `abs(MIN)` wraps to `2^(w-1)`, which is
// the right magnitude read as unsigned, and `(q ^ s) - s` with `s = (a ^ b) >> (w-1)`
// restores the sign, so `MIN / -1` wraps to `MIN`. A zero divisor gives an
// infinite product that `fcvtzu` saturates. Those lanes are cleared, so
// `x / 0 == 0`.
// ---------------------------------------------------------------------------

/// `trunc((a + 0.5) * r)` in u32 lanes, `r` = `frecpe(b)` plus `STEPS` Newton steps.
#[inline(always)]
fn neon_div_offset_u32<const STEPS: usize>(a: uint32x4_t, b: uint32x4_t) -> uint32x4_t {
    unsafe {
        let bf = vcvtq_f32_u32(b);
        let mut r = vrecpeq_f32(bf);
        if const { STEPS >= 1 } {
            r = vmulq_f32(r, vrecpsq_f32(bf, r));
        }
        if const { STEPS >= 2 } {
            r = vmulq_f32(r, vrecpsq_f32(bf, r));
        }
        vcvtq_u32_f32(vmulq_f32(vaddq_f32(vcvtq_f32_u32(a), vdupq_n_f32(0.5)), r))
    }
}

/// Unsigned 8-bit division via `neon_div_offset_u32`, zero divisors cleared.
#[inline(always)]
fn neon_div_u8_rcp<const STEPS: usize>(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
    unsafe {
        let (al, ah) = (vmovl_u8(vget_low_u8(a)), vmovl_high_u8(a));
        let (bl, bh) = (vmovl_u8(vget_low_u8(b)), vmovl_high_u8(b));
        let q0 = neon_div_offset_u32::<STEPS>(vmovl_u16(vget_low_u16(al)), vmovl_u16(vget_low_u16(bl)));
        let q1 = neon_div_offset_u32::<STEPS>(vmovl_high_u16(al), vmovl_high_u16(bl));
        let q2 = neon_div_offset_u32::<STEPS>(vmovl_u16(vget_low_u16(ah)), vmovl_u16(vget_low_u16(bh)));
        let q3 = neon_div_offset_u32::<STEPS>(vmovl_high_u16(ah), vmovl_high_u16(bh));
        let lo = vuzp1q_u16(vreinterpretq_u16_u32(q0), vreinterpretq_u16_u32(q1));
        let hi = vuzp1q_u16(vreinterpretq_u16_u32(q2), vreinterpretq_u16_u32(q3));
        vbicq_u8(
            vuzp1q_u8(vreinterpretq_u8_u16(lo), vreinterpretq_u8_u16(hi)),
            vceqzq_u8(b),
        )
    }
}

/// Unsigned 16-bit division via `neon_div_offset_u32`, zero divisors cleared.
#[inline(always)]
fn neon_div_u16_rcp<const STEPS: usize>(a: uint16x8_t, b: uint16x8_t) -> uint16x8_t {
    unsafe {
        let q0 = neon_div_offset_u32::<STEPS>(vmovl_u16(vget_low_u16(a)), vmovl_u16(vget_low_u16(b)));
        let q1 = neon_div_offset_u32::<STEPS>(vmovl_high_u16(a), vmovl_high_u16(b));
        vbicq_u16(
            vuzp1q_u16(vreinterpretq_u16_u32(q0), vreinterpretq_u16_u32(q1)),
            vceqzq_u16(b),
        )
    }
}

/// `u8` division, one Newton step: `255.5 * 2^-16.9 < 0.01`, exact.
#[inline(always)]
pub fn neon_div_u8(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
    neon_div_u8_rcp::<1>(a, b)
}

/// `i8` division on magnitudes `<= 128` with the raw `frecpe`:
/// `128.5 * 2^-8.45 < 0.37`, exact (also verified over all 65,536 pairs).
#[inline(always)]
pub fn neon_div_s8(a: int8x16_t, b: int8x16_t) -> int8x16_t {
    unsafe {
        let q = neon_div_u8_rcp::<0>(vreinterpretq_u8_s8(vabsq_s8(a)), vreinterpretq_u8_s8(vabsq_s8(b)));
        let s = vshrq_n_s8::<7>(veorq_s8(a, b));
        vsubq_s8(veorq_s8(vreinterpretq_s8_u8(q), s), s)
    }
}

/// `u16` division, two Newton steps: `65535.5 * 2^-23.06 < 0.01`, exact
/// (one step would give `65535.5 * 2^-16.9 > 0.5`).
#[inline(always)]
pub fn neon_div_u16(a: uint16x8_t, b: uint16x8_t) -> uint16x8_t {
    neon_div_u16_rcp::<2>(a, b)
}

/// `i16` division on magnitudes `<= 2^15`, one Newton step:
/// `32768.5 * 2^-16.9 < 0.28`, exact.
#[inline(always)]
pub fn neon_div_s16(a: int16x8_t, b: int16x8_t) -> int16x8_t {
    unsafe {
        let q = neon_div_u16_rcp::<1>(vreinterpretq_u16_s16(vabsq_s16(a)), vreinterpretq_u16_s16(vabsq_s16(b)));
        let s = vshrq_n_s16::<15>(veorq_s16(a, b));
        vsubq_s16(veorq_s16(vreinterpretq_s16_u16(q), s), s)
    }
}

// ---------------------------------------------------------------------------
// 32/64-bit integer division: one A64 `sdiv`/`udiv` per lane.
//
// The Arm ARM (DDI 0487 / DDI 0602, SDIV and UDIV "Operation") defines the
// result as `if divisor == 0 then result = 0`, otherwise the exact quotient
// rounded toward zero, written back as `result[datasize-1:0]`. So `x / 0 == 0`,
// and `MIN / -1 = 2^(w-1)` truncates to `MIN`: the contract, with no traps.
// `wrapping_div` must still guard both cases (LLVM `sdiv`/`udiv` treat them as
// UB), so the scalar instruction is issued through `asm!` instead.
// ---------------------------------------------------------------------------

macro_rules! stamp_scalar_div {
    ($($name:ident: $e:ty, $insn:literal, $mod:literal);* $(;)?) => {$(
        #[inline(always)]
        fn $name(a: $e, b: $e) -> $e {
            let q: $e;
            // SAFETY: register-only arithmetic, never traps.
            unsafe {
                core::arch::asm!(
                    concat!($insn, " {q:", $mod, "}, {a:", $mod, "}, {b:", $mod, "}"),
                    q = lateout(reg) q,
                    a = in(reg) a,
                    b = in(reg) b,
                    options(pure, nomem, nostack, preserves_flags),
                );
            }
            q
        }
    )*};
}

stamp_scalar_div! {
    sdiv_w: i32, "sdiv", "w";
    udiv_w: u32, "udiv", "w";
    sdiv_x: i64, "sdiv", "x";
    udiv_x: u64, "udiv", "x";
}

macro_rules! stamp_lane_div {
    ($($name:ident: $ty:ty, $e:ty, $f:ident, $get:ident, $ld:ident; $($i:literal),+);* $(;)?) => {$(
        /// Per-lane hardware divide: `x / 0 == 0`, signed `MIN / -1 == MIN`.
        #[inline(always)]
        pub fn $name(a: $ty, b: $ty) -> $ty {
            unsafe {
                let q: [$e; _] = [$($f($get::<$i>(a), $get::<$i>(b))),+];
                $ld(q.as_ptr())
            }
        }
    )*};
}

stamp_lane_div! {
    neon_div_s32: int32x4_t, i32, sdiv_w, vgetq_lane_s32, vld1q_s32; 0, 1, 2, 3;
    neon_div_u32: uint32x4_t, u32, udiv_w, vgetq_lane_u32, vld1q_u32; 0, 1, 2, 3;
    neon_div_s64: int64x2_t, i64, sdiv_x, vgetq_lane_s64, vld1q_s64; 0, 1;
    neon_div_u64: uint64x2_t, u64, udiv_x, vgetq_lane_u64, vld1q_u64; 0, 1;
}

// ---------------------------------------------------------------------------
// Widening-multiply high halves (x86 `pmulh`-style). NEON has no direct
// "high half of product" instruction; `vmull`/`vmull_high` produce the full
// double-width products and `vuzp2` collects the high halves.
// ---------------------------------------------------------------------------

macro_rules! stamp_mulhi {
    ($($name:ident: $s:ident/$w:ident, $ty:ty, $get_lo:ident, $uzp:ident, $re:ident);* $(;)?) => {$(paste::paste! {
        #[inline(always)]
        pub fn $name(a: $ty, b: $ty) -> $ty {
            unsafe {
                let lo = [<vmull_ $s>]($get_lo(a), $get_lo(b));
                let hi = [<vmull_high_ $s>](a, b);
                $uzp($re(lo), $re(hi))
            }
        }
    })*};
}

stamp_mulhi! {
    neon_mulhi_s8:  s8/s16,  int8x16_t,  vget_low_s8,  vuzp2q_s8,  vreinterpretq_s8_s16;
    neon_mulhi_s16: s16/s32, int16x8_t,  vget_low_s16, vuzp2q_s16, vreinterpretq_s16_s32;
    neon_mulhi_s32: s32/s64, int32x4_t,  vget_low_s32, vuzp2q_s32, vreinterpretq_s32_s64;
    neon_mulhi_u8:  u8/u16,  uint8x16_t, vget_low_u8,  vuzp2q_u8,  vreinterpretq_u8_u16;
    neon_mulhi_u16: u16/u32, uint16x8_t, vget_low_u16, vuzp2q_u16, vreinterpretq_u16_u32;
    neon_mulhi_u32: u32/u64, uint32x4_t, vget_low_u32, vuzp2q_u32, vreinterpretq_u32_u64;
}

// ---------------------------------------------------------------------------
// 64-bit lane integer multiply: no `vmulq_s64`/`vmulq_u64` exists. This is the
// canonical 7-instruction decomposition (the one LLVM/v8 emit for wasm
// `i64x2.mul`; see https://blog.ngzhian.com/i64x2mul.html): swap the 32-bit
// halves of one operand, a plain 32-bit multiply then pairwise-add-long forms
// the cross-term sum, and a widening multiply-accumulate adds `lo * lo`.
// Truncating each cross term to 32 bits is harmless, because the discarded
// bits would be shifted past bit 63 anyway. Sign-agnostic, so it serves both
// signed and unsigned lanes.
// ---------------------------------------------------------------------------

#[inline(always)]
pub fn neon_mullo_u64(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
    unsafe {
        let a32 = vreinterpretq_u32_u64(a);
        let b32 = vreinterpretq_u32_u64(b);

        // per 64-bit lane: [a_lo * b_hi, a_hi * b_lo] (each mod 2^32)
        let cross = vmulq_u32(a32, vrev64q_u32(b32));
        // (a_lo * b_hi + a_hi * b_lo) mod 2^32, widened per lane, shifted into place
        let cross = vshlq_n_u64::<32>(vpaddlq_u32(cross));
        // + full 64-bit a_lo * b_lo
        vmlal_u32(cross, vmovn_u64(a), vmovn_u64(b))
    }
}
