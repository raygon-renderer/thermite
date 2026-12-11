//! Reduced (sub-native-width) 16-bit registers for x86-v2 and the cast/concat glue that
//! bridges the 2- and 4-lane reduced halves, the native 128-bit `I16x8V2`/`U16x8V2`, and the
//! 32-bit registers they widen into. Mirrors the 32-bit `half.rs` structure.

use generic_array::typenum::{U4, U6};

use super::arch;

use crate::register::{
    CastRegister, ConcatRegister, CoreRegister, ExtendRegister, IndexableRegister, NumericRegister, Register,
    Storage, array::ArrayRegister, reduced::ReducedRegister,
};

// Clamp + truncating narrow for the pack-less `i64 -> i16` pairs (no SSE 64-bit pack).
macro_rules! sat_clamp_narrow16 {
    ($from:ty, $fe:ty, $ie:ty) => {
        #[inline(always)]
        fn saturating_cast_from(value: Storage<$from>) -> Storage<Self> {
            let lo = <$from as Register>::splat(<$ie>::MIN as $fe);
            let hi = <$from as Register>::splat(<$ie>::MAX as $fe);
            // No native unsigned 64-bit `min` before AVX-512, so the OR clamp is cheaper.
            let clamped = if const { <$fe>::MIN == 0 && size_of::<$fe>() == 8 } {
                crate::backend::generic::polyfills::saturate_low_bits::<$from>(value, hi)
            } else {
                <$from as NumericRegister>::min(<$from as NumericRegister>::max(value, lo), hi)
            };
            <Self as CastRegister<$from>>::cast_from(clamped)
        }
    };
}

/// 2-lane signed 16-bit register, backed by the low 2 lanes of a 128-bit `I16x8V2`.
pub type I16x2V2 = ReducedRegister<super::I16x8V2, U6>;
/// 2-lane unsigned 16-bit register, backed by the low 2 lanes of a 128-bit `U16x8V2`.
pub type U16x2V2 = ReducedRegister<super::U16x8V2, U6>;
/// 4-lane signed 16-bit register, backed by the low 4 lanes of a 128-bit `I16x8V2`.
pub type I16x4V2 = ReducedRegister<super::I16x8V2, U4>;
/// 4-lane unsigned 16-bit register, backed by the low 4 lanes of a 128-bit `U16x8V2`.
pub type U16x4V2 = ReducedRegister<super::U16x8V2, U4>;

// ---------------------------------------------------------------------------------------
// x2 <- two bare scalars (one `movd` each way). `ExtendRegister<i16>` comes from the
// extend-from-scalar blanket in `register/reduced.rs`.
// ---------------------------------------------------------------------------------------

macro_rules! impl_concat_x2_from_scalar {
    ($red:ty, $elem:ty) => {
        #[thermite_macros::inline_always]
        impl ConcatRegister<$elem> for $red {
            fn concat(lo: Storage<$elem>, hi: Storage<$elem>) -> Storage<Self> {
                let packed = (lo as u16 as u32) | ((hi as u16 as u32) << 16);
                ReducedRegister::new(unsafe { arch::_mm_cvtsi32_si128(packed as i32) })
            }

            fn split(value: Storage<Self>) -> (Storage<$elem>, Storage<$elem>) {
                let packed = unsafe { arch::_mm_cvtsi128_si32(value.0) } as u32;
                (packed as u16 as $elem, (packed >> 16) as u16 as $elem)
            }
        }
    };
}

impl_concat_x2_from_scalar!(I16x2V2, i16);
impl_concat_x2_from_scalar!(U16x2V2, u16);

// ---------------------------------------------------------------------------------------
// x4 <- x2 (both reduced over the same native register, masks included).
// ---------------------------------------------------------------------------------------

macro_rules! impl_concat_x4_from_x2 {
    ($x4:ty, $x2:ty) => {
        #[thermite_macros::inline_always]
        impl ExtendRegister<$x2> for $x4 {
            fn extend(value: Storage<$x2>) -> Storage<Self> {
                ReducedRegister::new(<$x2 as CoreRegister>::zeroupper(value).0)
            }
            fn extend_unspecified(value: Storage<$x2>) -> Storage<Self> {
                ReducedRegister::new(value.0)
            }
            fn narrow(value: Storage<Self>) -> Storage<$x2> {
                ReducedRegister::new(value.0)
            }
        }

        #[thermite_macros::inline_always]
        impl ConcatRegister<$x2> for $x4 {
            fn concat(lo: Storage<$x2>, hi: Storage<$x2>) -> Storage<Self> {
                ReducedRegister::new(unsafe { arch::_mm_unpacklo_epi32(lo.0, hi.0) })
            }
            fn split(value: Storage<Self>) -> (Storage<$x2>, Storage<$x2>) {
                (
                    ReducedRegister::new(value.0),
                    ReducedRegister::new(unsafe { arch::_mm_srli_si128(value.0, 4) }),
                )
            }
        }
    };
}

impl_concat_x4_from_x2!(I16x4V2, I16x2V2);
impl_concat_x4_from_x2!(U16x4V2, U16x2V2);

// ---------------------------------------------------------------------------------------
// x8 <- x4 : build the native 8-lane register from two 4-lane reduced halves.
// ---------------------------------------------------------------------------------------

#[thermite_macros::inline_always]
impl ConcatRegister<I16x4V2> for super::I16x8V2 {
    fn concat(lo: Storage<I16x4V2>, hi: Storage<I16x4V2>) -> Storage<Self> {
        // low 4 lanes of `lo` and low 4 lanes of `hi` -> 8 lanes. Both live in the low 64
        // bits of their __m128i, so a 64-bit unpack interleaves the halves correctly.
        unsafe { arch::_mm_unpacklo_epi64(lo.0, hi.0) }
    }

    fn split(value: Storage<Self>) -> (Storage<I16x4V2>, Storage<I16x4V2>) {
        (
            ReducedRegister::new(value),
            ReducedRegister::new(unsafe { arch::_mm_unpackhi_epi64(value, value) }),
        )
    }
}

// NOTE: `ExtendRegister<I16x4V2> for I16x8V2` is provided by the ReducedRegister blanket
// (the reduced register shares storage with its inner I16x8V2), so it is not written here.

#[thermite_macros::inline_always]
impl ConcatRegister<U16x4V2> for super::U16x8V2 {
    fn concat(lo: Storage<U16x4V2>, hi: Storage<U16x4V2>) -> Storage<Self> {
        unsafe { arch::_mm_unpacklo_epi64(lo.0, hi.0) }
    }

    fn split(value: Storage<Self>) -> (Storage<U16x4V2>, Storage<U16x4V2>) {
        (
            ReducedRegister::new(value),
            ReducedRegister::new(unsafe { arch::_mm_unpackhi_epi64(value, value) }),
        )
    }
}

// NOTE: `ExtendRegister<U16x4V2> for U16x8V2` is provided by the ReducedRegister blanket.

// ---------------------------------------------------------------------------------------
// Widen casts to 32-bit (CastRegister = numeric widen/narrow).
//
// x4: I16x4V2 <-> I32x4V2 (native 4-lane).  x2: I16x2V2 <-> I32x2V2 (both reduced).
// ---------------------------------------------------------------------------------------

// --- x4 widen i16 -> i32 ---
#[thermite_macros::inline_always]
impl CastRegister<I16x4V2> for super::I32x4V2 {
    fn cast_from(value: Storage<I16x4V2>) -> Storage<Self> {
        unsafe { arch::_mm_cvtepi16_epi32(value.0) }
    }
}

#[thermite_macros::inline_always]
impl CastRegister<U16x4V2> for super::U32x4V2 {
    fn cast_from(value: Storage<U16x4V2>) -> Storage<Self> {
        unsafe { arch::_mm_cvtepu16_epi32(value.0) }
    }
}

#[thermite_macros::inline_always]
impl CastRegister<super::I32x4V2> for I16x4V2 {
    // --- x4 narrow i32 -> i16 (truncate low 16 bits per lane, wrapping like `as`) ---
    fn cast_from(value: Storage<super::I32x4V2>) -> Storage<Self> {
        // Gather the low 2 bytes of each 32-bit lane into the low 8 bytes.
        ReducedRegister::new(unsafe {
            arch::_mm_shuffle_epi8(
                value,
                arch::_mm_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1),
            )
        })
    }

    // i32x4 -> i16x4 via `packssdw`.
    fn saturating_cast_from(value: Storage<super::I32x4V2>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_packs_epi32(value, value) })
    }
}

#[thermite_macros::inline_always]
impl CastRegister<super::U32x4V2> for U16x4V2 {
    fn cast_from(value: Storage<super::U32x4V2>) -> Storage<Self> {
        ReducedRegister::new(unsafe {
            arch::_mm_shuffle_epi8(
                value,
                arch::_mm_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1),
            )
        })
    }

    // u32x4 -> u16x4: clamp the high end (`pminud`) then `packusdw`.
    fn saturating_cast_from(value: Storage<super::U32x4V2>) -> Storage<Self> {
        let clamped = unsafe { arch::_mm_min_epu32(value, arch::_mm_set1_epi32(0xFFFF)) };
        ReducedRegister::new(unsafe { arch::_mm_packus_epi32(clamped, clamped) })
    }
}

// --- x2: I16x2V2 <-> I32x2V2 (both reduced, data in the low lanes) ---
#[thermite_macros::inline_always]
impl CastRegister<I16x2V2> for super::half::I32x2V2 {
    fn cast_from(value: Storage<I16x2V2>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_cvtepi16_epi32(value.0) })
    }
}

#[thermite_macros::inline_always]
impl CastRegister<U16x2V2> for super::half::U32x2V2 {
    fn cast_from(value: Storage<U16x2V2>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_cvtepu16_epi32(value.0) })
    }
}

#[thermite_macros::inline_always]
impl CastRegister<super::half::I32x2V2> for I16x2V2 {
    // Words 0 and 2 (the low word of each dword) into lanes 0 and 1.
    fn cast_from(value: Storage<super::half::I32x2V2>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_shufflelo_epi16(value.0, 0b10_00) })
    }

    fn saturating_cast_from(value: Storage<super::half::I32x2V2>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_packs_epi32(value.0, value.0) })
    }
}

#[thermite_macros::inline_always]
impl CastRegister<super::half::U32x2V2> for U16x2V2 {
    fn cast_from(value: Storage<super::half::U32x2V2>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_shufflelo_epi16(value.0, 0b10_00) })
    }

    // Clamp the high end (`pminud`) then `packusdw`.
    fn saturating_cast_from(value: Storage<super::half::U32x2V2>) -> Storage<Self> {
        let clamped = unsafe { arch::_mm_min_epu32(value.0, arch::_mm_set1_epi32(0xFFFF)) };
        ReducedRegister::new(unsafe { arch::_mm_packus_epi32(clamped, clamped) })
    }
}

// ---------------------------------------------------------------------------------------
// Widen/narrow casts to 64-bit (CastRegister = numeric widen / `as`-style narrow).
//
//   widen 16 -> 64 via `cvtepi16_epi64`/`cvtepu16_epi64` (low 2 words -> 2x i64 per call).
//   narrow 64 -> 16 via `pshufb` gathering bytes 0,1 of each i64 lane, then combining lanes.
//   x2:  I16x2V2 <-> I64x2V2 (native 2-lane).
//   x4:  I16x4V2 <-> ArrayRegister<I64x2V2, 2> (the v2 i64x4).
//   x8:  I16x8V2 <-> ArrayRegister<I64x2V2, 4> (the v2 i64x8).
//   x16: ArrayRegister<I16x8V2, 2> <-> ArrayRegister<I64x2V2, 8> (i16x16 / i64x16).
// ---------------------------------------------------------------------------------------

// --- x2 widen / narrow (I16x2V2 <-> I64x2V2 native) ---
#[thermite_macros::inline_always]
impl CastRegister<I16x2V2> for super::I64x2V2 {
    fn cast_from(value: Storage<I16x2V2>) -> Storage<Self> {
        unsafe { arch::_mm_cvtepi16_epi64(value.0) }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<U16x2V2> for super::U64x2V2 {
    fn cast_from(value: Storage<U16x2V2>) -> Storage<Self> {
        unsafe { arch::_mm_cvtepu16_epi64(value.0) }
    }
}

// Word 0 of each qword (bytes 0,1 and 8,9) into lanes 0 and 1.
#[inline(always)]
unsafe fn narrow_qword_to_word(value: arch::__m128i) -> arch::__m128i {
    unsafe {
        arch::_mm_shuffle_epi8(
            value,
            arch::_mm_setr_epi8(0, 1, 8, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1),
        )
    }
}

#[thermite_macros::inline_always]
impl CastRegister<super::I64x2V2> for I16x2V2 {
    fn cast_from(value: Storage<super::I64x2V2>) -> Storage<Self> {
        ReducedRegister::new(unsafe { narrow_qword_to_word(value) })
    }

    sat_clamp_narrow16!(super::I64x2V2, i64, i16);
}
#[thermite_macros::inline_always]
impl CastRegister<super::U64x2V2> for U16x2V2 {
    fn cast_from(value: Storage<super::U64x2V2>) -> Storage<Self> {
        ReducedRegister::new(unsafe { narrow_qword_to_word(value) })
    }

    sat_clamp_narrow16!(super::U64x2V2, u64, u16);
}

// --- x4 widen i16 -> i64 (low 4 words -> two 2x i64 lanes) ---
#[thermite_macros::inline_always]
impl CastRegister<I16x4V2> for ArrayRegister<super::I64x2V2, 2> {
    fn cast_from(value: Storage<I16x4V2>) -> Storage<Self> {
        unsafe {
            ArrayRegister([
                arch::_mm_cvtepi16_epi64(value.0),
                arch::_mm_cvtepi16_epi64(arch::_mm_srli_si128(value.0, 4)),
            ])
        }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<U16x4V2> for ArrayRegister<super::U64x2V2, 2> {
    fn cast_from(value: Storage<U16x4V2>) -> Storage<Self> {
        unsafe {
            ArrayRegister([
                arch::_mm_cvtepu16_epi64(value.0),
                arch::_mm_cvtepu16_epi64(arch::_mm_srli_si128(value.0, 4)),
            ])
        }
    }
}

// --- x4 narrow i64 -> i16 (word 0 of each of 4 lanes -> low 4 words) ---
#[thermite_macros::inline_always]
impl CastRegister<ArrayRegister<super::I64x2V2, 2>> for I16x4V2 {
    fn cast_from(value: Storage<ArrayRegister<super::I64x2V2, 2>>) -> Storage<Self> {
        unsafe {
            let mask = arch::_mm_narrow_qword_to_word_maskx_v2();
            let lo = arch::_mm_shuffle_epi8(value.0[0], mask); // 4 bytes (2 words) in low 32 bits
            let hi = arch::_mm_shuffle_epi8(value.0[1], mask);
            ReducedRegister::new(arch::_mm_unpacklo_epi32(lo, hi))
        }
    }

    sat_clamp_narrow16!(ArrayRegister<super::I64x2V2, 2>, i64, i16);
}
#[thermite_macros::inline_always]
impl CastRegister<ArrayRegister<super::U64x2V2, 2>> for U16x4V2 {
    fn cast_from(value: Storage<ArrayRegister<super::U64x2V2, 2>>) -> Storage<Self> {
        unsafe {
            let mask = arch::_mm_narrow_qword_to_word_maskx_v2();
            let lo = arch::_mm_shuffle_epi8(value.0[0], mask);
            let hi = arch::_mm_shuffle_epi8(value.0[1], mask);
            ReducedRegister::new(arch::_mm_unpacklo_epi32(lo, hi))
        }
    }

    sat_clamp_narrow16!(ArrayRegister<super::U64x2V2, 2>, u64, u16);
}

// --- x8 widen i16 -> i64 (8 words -> four 2x i64 lanes) ---
#[thermite_macros::inline_always]
impl CastRegister<super::I16x8V2> for ArrayRegister<super::I64x2V2, 4> {
    fn cast_from(value: Storage<super::I16x8V2>) -> Storage<Self> {
        unsafe {
            ArrayRegister([
                arch::_mm_cvtepi16_epi64(value),
                arch::_mm_cvtepi16_epi64(arch::_mm_srli_si128(value, 4)),
                arch::_mm_cvtepi16_epi64(arch::_mm_srli_si128(value, 8)),
                arch::_mm_cvtepi16_epi64(arch::_mm_srli_si128(value, 12)),
            ])
        }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<super::U16x8V2> for ArrayRegister<super::U64x2V2, 4> {
    fn cast_from(value: Storage<super::U16x8V2>) -> Storage<Self> {
        unsafe {
            ArrayRegister([
                arch::_mm_cvtepu16_epi64(value),
                arch::_mm_cvtepu16_epi64(arch::_mm_srli_si128(value, 4)),
                arch::_mm_cvtepu16_epi64(arch::_mm_srli_si128(value, 8)),
                arch::_mm_cvtepu16_epi64(arch::_mm_srli_si128(value, 12)),
            ])
        }
    }
}

// --- x16 widen i16 -> i64 (ArrayRegister<I16x8V2, 2> -> ArrayRegister<I64x2V2, 8>) ---
#[thermite_macros::inline_always]
impl CastRegister<ArrayRegister<super::I16x8V2, 2>> for ArrayRegister<super::I64x2V2, 8> {
    fn cast_from(value: Storage<ArrayRegister<super::I16x8V2, 2>>) -> Storage<Self> {
        let (lo, hi) = unsafe {
            (
                arch::_mm_cvtepi16_4epi64x_v2(value.0[0]),
                arch::_mm_cvtepi16_4epi64x_v2(value.0[1]),
            )
        };
        ArrayRegister([lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]])
    }
}
#[thermite_macros::inline_always]
impl CastRegister<ArrayRegister<super::U16x8V2, 2>> for ArrayRegister<super::U64x2V2, 8> {
    fn cast_from(value: Storage<ArrayRegister<super::U16x8V2, 2>>) -> Storage<Self> {
        let (lo, hi) = unsafe {
            (
                arch::_mm_cvtepu16_4epi64x_v2(value.0[0]),
                arch::_mm_cvtepu16_4epi64x_v2(value.0[1]),
            )
        };
        ArrayRegister([lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]])
    }
}

// --- x16 narrow i64 -> i16 (ArrayRegister<I64x2V2, 8> -> ArrayRegister<I16x8V2, 2>) ---
#[thermite_macros::inline_always]
impl CastRegister<ArrayRegister<super::I64x2V2, 8>> for ArrayRegister<super::I16x8V2, 2> {
    fn cast_from(value: Storage<ArrayRegister<super::I64x2V2, 8>>) -> Storage<Self> {
        let v = value.0;
        unsafe {
            ArrayRegister([
                arch::_mm_cvt4epi64_epi16x_v2([v[0], v[1], v[2], v[3]]),
                arch::_mm_cvt4epi64_epi16x_v2([v[4], v[5], v[6], v[7]]),
            ])
        }
    }

    sat_clamp_narrow16!(ArrayRegister<super::I64x2V2, 8>, i64, i16);
}
#[thermite_macros::inline_always]
impl CastRegister<ArrayRegister<super::U64x2V2, 8>> for ArrayRegister<super::U16x8V2, 2> {
    fn cast_from(value: Storage<ArrayRegister<super::U64x2V2, 8>>) -> Storage<Self> {
        let v = value.0;
        unsafe {
            ArrayRegister([
                arch::_mm_cvt4epi64_epi16x_v2([v[0], v[1], v[2], v[3]]),
                arch::_mm_cvt4epi64_epi16x_v2([v[4], v[5], v[6], v[7]]),
            ])
        }
    }

    sat_clamp_narrow16!(ArrayRegister<super::U64x2V2, 8>, u64, u16);
}

// ---------------------------------------------------------------------------------------
// 16-bit <-> f32 / f64 direct casts.
//
// Single inline intrinsic sequence routed through a 32-bit integer intermediate of the SAME
// lane count (where the hardware int<->float converts live):
//   widen  i16/u16 -> f32 = (int widen i16/u16 -> i32, exactly the 16->32 widen above) then
//                            (i32 -> f32 via `_mm_cvtepi32_ps`). Value-preserving / exact.
//   narrow f32     -> i16 = (f32 -> i32 truncating via `_mm_cvttps_epi32`) then the existing
//                            i32 -> word narrow (pshufb gathering bytes 0,1 of each dword).
//   f64 has half the lanes per native register, so the i32 intermediate fans out across two
//   `_mm_cvtepi32_pd` / `_mm_cvttpd_epi32` calls (mirroring f32x4 <-> ArrayRegister<F64x2,2>).
// Unsigned sources zero-extend to i32 (`_mm_cvtepu16_epi32`); the widened value is a positive
// i32 so the signed `_mm_cvtepi32_ps`/`_mm_cvtepi32_pd` convert is still exact. For the float
// -> unsigned narrow the low word is identical signed or unsigned, so the signed narrow is reused.
//
// 16-bit x16 <-> f32 is provided by the ArrayRegister 2<->4 reshape cast blanket (array.rs),
// so it is omitted here. Only the 16-bit x16 <-> f64 pair needs explicit impls.
// ---------------------------------------------------------------------------------------

// pshufb mask gathering bytes 0,1 (word 0) of each of 4 i32 lanes into the low 8 bytes.
// --- f64 fan-out helpers (i32 <-> f64 across the 2-lane native f64 register) ---

// Widen the low 4 i32 lanes of a __m128i into two F64x2 registers (4 f64).
// Narrow two F64x2 registers (4 f64) into the low 4 i32 lanes of a __m128i (truncating).
// --- x2 16 -> f32 / f64: widen the low words to i32, then the signed convert (exact for u16) ---
#[thermite_macros::inline_always]
impl CastRegister<I16x2V2> for super::half::F32x2V2 {
    fn cast_from(value: Storage<I16x2V2>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_cvtepi32_ps(arch::_mm_cvtepi16_epi32(value.0)) })
    }
}
#[thermite_macros::inline_always]
impl CastRegister<U16x2V2> for super::half::F32x2V2 {
    fn cast_from(value: Storage<U16x2V2>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_cvtepi32_ps(arch::_mm_cvtepu16_epi32(value.0)) })
    }
}
#[thermite_macros::inline_always]
impl CastRegister<I16x2V2> for super::F64x2V2 {
    fn cast_from(value: Storage<I16x2V2>) -> Storage<Self> {
        unsafe { arch::_mm_cvtepi32_pd(arch::_mm_cvtepi16_epi32(value.0)) }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<U16x2V2> for super::F64x2V2 {
    fn cast_from(value: Storage<U16x2V2>) -> Storage<Self> {
        unsafe { arch::_mm_cvtepi32_pd(arch::_mm_cvtepu16_epi32(value.0)) }
    }
}

// --- x4 16 <-> f32 (I16x4V2 reduced <-> F32x4V2 native) ---
#[thermite_macros::inline_always]
impl CastRegister<I16x4V2> for super::F32x4V2 {
    fn cast_from(value: Storage<I16x4V2>) -> Storage<Self> {
        unsafe { arch::_mm_cvtepi32_ps(arch::_mm_cvtepi16_epi32(value.0)) }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<U16x4V2> for super::F32x4V2 {
    fn cast_from(value: Storage<U16x4V2>) -> Storage<Self> {
        unsafe { arch::_mm_cvtepi32_ps(arch::_mm_cvtepu16_epi32(value.0)) }
    }
}

// --- x4 16 <-> f64 (I16x4V2 reduced <-> ArrayRegister<F64x2V2, 2>) ---
#[thermite_macros::inline_always]
impl CastRegister<I16x4V2> for ArrayRegister<super::F64x2V2, 2> {
    fn cast_from(value: Storage<I16x4V2>) -> Storage<Self> {
        ArrayRegister(unsafe { arch::_mm_cvtepi32_2pdx_v2(arch::_mm_cvtepi16_epi32(value.0)) })
    }
}
#[thermite_macros::inline_always]
impl CastRegister<U16x4V2> for ArrayRegister<super::F64x2V2, 2> {
    fn cast_from(value: Storage<U16x4V2>) -> Storage<Self> {
        ArrayRegister(unsafe { arch::_mm_cvtepi32_2pdx_v2(arch::_mm_cvtepu16_epi32(value.0)) })
    }
}

// --- x8 16 <-> f32 (I16x8V2 native <-> ArrayRegister<F32x4V2, 2>) ---
#[thermite_macros::inline_always]
impl CastRegister<super::I16x8V2> for ArrayRegister<super::F32x4V2, 2> {
    fn cast_from(value: Storage<super::I16x8V2>) -> Storage<Self> {
        unsafe {
            let lo = arch::_mm_cvtepi32_ps(arch::_mm_cvtepi16_epi32(value));
            let hi = arch::_mm_cvtepi32_ps(arch::_mm_cvtepi16_epi32(arch::_mm_srli_si128(value, 8)));
            ArrayRegister([lo, hi])
        }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<super::U16x8V2> for ArrayRegister<super::F32x4V2, 2> {
    fn cast_from(value: Storage<super::U16x8V2>) -> Storage<Self> {
        unsafe {
            let lo = arch::_mm_cvtepi32_ps(arch::_mm_cvtepu16_epi32(value));
            let hi = arch::_mm_cvtepi32_ps(arch::_mm_cvtepu16_epi32(arch::_mm_srli_si128(value, 8)));
            ArrayRegister([lo, hi])
        }
    }
}

// --- x8 16 <-> f64 (I16x8V2 native <-> ArrayRegister<F64x2V2, 4>) ---
#[thermite_macros::inline_always]
impl CastRegister<super::I16x8V2> for ArrayRegister<super::F64x2V2, 4> {
    fn cast_from(value: Storage<super::I16x8V2>) -> Storage<Self> {
        unsafe {
            let lo = arch::_mm_cvtepi32_2pdx_v2(arch::_mm_cvtepi16_epi32(value));
            let hi = arch::_mm_cvtepi32_2pdx_v2(arch::_mm_cvtepi16_epi32(arch::_mm_srli_si128(value, 8)));
            ArrayRegister([lo[0], lo[1], hi[0], hi[1]])
        }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<super::U16x8V2> for ArrayRegister<super::F64x2V2, 4> {
    fn cast_from(value: Storage<super::U16x8V2>) -> Storage<Self> {
        unsafe {
            let lo = arch::_mm_cvtepi32_2pdx_v2(arch::_mm_cvtepu16_epi32(value));
            let hi = arch::_mm_cvtepi32_2pdx_v2(arch::_mm_cvtepu16_epi32(arch::_mm_srli_si128(value, 8)));
            ArrayRegister([lo[0], lo[1], hi[0], hi[1]])
        }
    }
}

// --- x16 16 <-> f64 (ArrayRegister<I16x8V2, 2> <-> ArrayRegister<F64x2V2, 8>) ---
#[thermite_macros::inline_always]
impl CastRegister<ArrayRegister<super::I16x8V2, 2>> for ArrayRegister<super::F64x2V2, 8> {
    fn cast_from(value: Storage<ArrayRegister<super::I16x8V2, 2>>) -> Storage<Self> {
        unsafe {
            let v0 = value.0[0];
            let v1 = value.0[1];
            let a = arch::_mm_cvtepi32_2pdx_v2(arch::_mm_cvtepi16_epi32(v0));
            let b = arch::_mm_cvtepi32_2pdx_v2(arch::_mm_cvtepi16_epi32(arch::_mm_srli_si128(v0, 8)));
            let c = arch::_mm_cvtepi32_2pdx_v2(arch::_mm_cvtepi16_epi32(v1));
            let d = arch::_mm_cvtepi32_2pdx_v2(arch::_mm_cvtepi16_epi32(arch::_mm_srli_si128(v1, 8)));
            ArrayRegister([a[0], a[1], b[0], b[1], c[0], c[1], d[0], d[1]])
        }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<ArrayRegister<super::U16x8V2, 2>> for ArrayRegister<super::F64x2V2, 8> {
    fn cast_from(value: Storage<ArrayRegister<super::U16x8V2, 2>>) -> Storage<Self> {
        unsafe {
            let v0 = value.0[0];
            let v1 = value.0[1];
            let a = arch::_mm_cvtepi32_2pdx_v2(arch::_mm_cvtepu16_epi32(v0));
            let b = arch::_mm_cvtepi32_2pdx_v2(arch::_mm_cvtepu16_epi32(arch::_mm_srli_si128(v0, 8)));
            let c = arch::_mm_cvtepi32_2pdx_v2(arch::_mm_cvtepu16_epi32(v1));
            let d = arch::_mm_cvtepi32_2pdx_v2(arch::_mm_cvtepu16_epi32(arch::_mm_srli_si128(v1, 8)));
            ArrayRegister([a[0], a[1], b[0], b[1], c[0], c[1], d[0], d[1]])
        }
    }
}

// Gather/scatter for the reduced 16-bit registers (indexed by the native 4-lane index
// types) falls back to scalar. The reduced register inherits same-type `IndexableRegister`
// from its inner register's blanket, so only the cross-type index markers are needed.
impl IndexableRegister<<super::super::X86V2 as crate::simd::Simd>::u32x4> for I16x4V2 {}
impl IndexableRegister<<super::super::X86V2 as crate::simd::Simd>::u32x4> for U16x4V2 {}
impl IndexableRegister<<super::super::X86V2 as crate::simd::Simd>::u64x4> for I16x4V2 {}
impl IndexableRegister<<super::super::X86V2 as crate::simd::Simd>::u64x4> for U16x4V2 {}
impl IndexableRegister<<super::super::X86V2 as crate::simd::Simd>::i32x4> for I16x4V2 {}
impl IndexableRegister<<super::super::X86V2 as crate::simd::Simd>::i32x4> for U16x4V2 {}
impl IndexableRegister<<super::super::X86V2 as crate::simd::Simd>::i64x4> for I16x4V2 {}
impl IndexableRegister<<super::super::X86V2 as crate::simd::Simd>::i64x4> for U16x4V2 {}
