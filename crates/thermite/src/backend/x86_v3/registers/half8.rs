//! Reduced (sub-native-width) 8-bit registers for x86-v3. Mirrors `half16.rs` one element size
//! down; the only structural difference from the v2 `half8.rs` is the x8 widen/narrow, which goes
//! to the *native* 256-bit `I32x8V3` via `_mm256_cvtepi8_epi32`.

use generic_array::typenum::{U8, U12, U14};

use super::arch;

use crate::register::{
    CastRegister, ConcatRegister, CoreRegister, ExtendRegister, IndexableRegister, NumericRegister, Register,
    Storage, array::ArrayRegister, reduced::ReducedRegister,
};

// Saturating narrow via clamp + the truncating narrow, for the pack-less `i64 -> i8` pairs
// (no AVX2 64-bit pack). See `half16.rs` for the rationale.
macro_rules! sat_clamp_narrow8 {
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

// `ReducedRegister<R, N>` removes `N` lanes (lane count = R::Lanes - N). x4/x8 reduce over the
// native 128-bit `U8x16V3` (v3's `u8x16` is native 128-bit; x16 stays native, not reduced).
/// 2-lane signed 8-bit register, backed by the low 2 lanes of a 128-bit `I8x16V3`.
pub type I8x2V3 = ReducedRegister<super::I8x16V3, U14>;
/// 2-lane unsigned 8-bit register.
pub type U8x2V3 = ReducedRegister<super::U8x16V3, U14>;
/// 4-lane signed 8-bit register, backed by the low 4 lanes of a 128-bit `I8x16V3`.
pub type I8x4V3 = ReducedRegister<super::I8x16V3, U12>;
/// 4-lane unsigned 8-bit register.
pub type U8x4V3 = ReducedRegister<super::U8x16V3, U12>;
/// 8-lane signed 8-bit register, backed by the low 8 lanes of a 128-bit `I8x16V3`.
pub type I8x8V3 = ReducedRegister<super::I8x16V3, U8>;
/// 8-lane unsigned 8-bit register.
pub type U8x8V3 = ReducedRegister<super::U8x16V3, U8>;

// ===========================================================================================
// x2 <- two bare scalars (one `movd` each way). `ExtendRegister<i8>` comes from the
// extend-from-scalar blanket in `register/reduced.rs`.
// ===========================================================================================

macro_rules! impl_concat_x2_from_scalar {
    ($red:ty, $elem:ty) => {
        #[thermite_macros::inline_always]
        impl ConcatRegister<$elem> for $red {
            fn concat(lo: Storage<$elem>, hi: Storage<$elem>) -> Storage<Self> {
                let packed = (lo as u8 as u32) | ((hi as u8 as u32) << 8);
                ReducedRegister::new(unsafe { arch::_mm_cvtsi32_si128(packed as i32) })
            }
            fn split(value: Storage<Self>) -> (Storage<$elem>, Storage<$elem>) {
                let packed = unsafe { arch::_mm_cvtsi128_si32(value.0) } as u32;
                (packed as u8 as $elem, (packed >> 8) as u8 as $elem)
            }
        }
    };
}

impl_concat_x2_from_scalar!(I8x2V3, i8);
impl_concat_x2_from_scalar!(U8x2V3, u8);

// ===========================================================================================
// x4 <- x2 (both reduced over the same native register, masks included).
// ===========================================================================================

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
                ReducedRegister::new(unsafe { arch::_mm_unpacklo_epi16(lo.0, hi.0) })
            }
            fn split(value: Storage<Self>) -> (Storage<$x2>, Storage<$x2>) {
                (
                    ReducedRegister::new(value.0),
                    ReducedRegister::new(unsafe { arch::_mm_srli_si128(value.0, 2) }),
                )
            }
        }
    };
}

impl_concat_x4_from_x2!(I8x4V3, I8x2V3);
impl_concat_x4_from_x2!(U8x4V3, U8x2V3);

// ===========================================================================================
// x8 <- x4 (both reduced over the same native register; relate them explicitly).
// ===========================================================================================

macro_rules! impl_concat_x8_from_x4 {
    ($x8:ty, $x4:ty) => {
        #[thermite_macros::inline_always]
        impl ExtendRegister<$x4> for $x8 {
            fn extend(value: Storage<$x4>) -> Storage<Self> {
                ReducedRegister::new(<$x4 as CoreRegister>::zeroupper(value).0)
            }
            fn extend_unspecified(value: Storage<$x4>) -> Storage<Self> {
                ReducedRegister::new(value.0)
            }
            fn narrow(value: Storage<Self>) -> Storage<$x4> {
                ReducedRegister::new(value.0)
            }
        }

        #[thermite_macros::inline_always]
        impl ConcatRegister<$x4> for $x8 {
            fn concat(lo: Storage<$x4>, hi: Storage<$x4>) -> Storage<Self> {
                ReducedRegister::new(unsafe { arch::_mm_unpacklo_epi32(lo.0, hi.0) })
            }
            fn split(value: Storage<Self>) -> (Storage<$x4>, Storage<$x4>) {
                (
                    ReducedRegister::new(value.0),
                    ReducedRegister::new(unsafe { arch::_mm_srli_si128(value.0, 4) }),
                )
            }
        }
    };
}

impl_concat_x8_from_x4!(I8x8V3, I8x4V3);
impl_concat_x8_from_x4!(U8x8V3, U8x4V3);

// ===========================================================================================
// x16 (native) <- x8 (reduced).
// ===========================================================================================

macro_rules! impl_concat_x16_from_x8 {
    ($native:ty, $x8:ty) => {
        #[thermite_macros::inline_always]
        impl ConcatRegister<$x8> for $native {
            fn concat(lo: Storage<$x8>, hi: Storage<$x8>) -> Storage<Self> {
                unsafe { arch::_mm_unpacklo_epi64(lo.0, hi.0) }
            }
            fn split(value: Storage<Self>) -> (Storage<$x8>, Storage<$x8>) {
                (
                    ReducedRegister::new(value),
                    ReducedRegister::new(unsafe { arch::_mm_unpackhi_epi64(value, value) }),
                )
            }
        }
    };
}

impl_concat_x16_from_x8!(super::I8x16V3, I8x8V3);
impl_concat_x16_from_x8!(super::U8x16V3, U8x8V3);

// ===========================================================================================
// 8 <-> 16 widen/narrow casts.
//   widen 8 -> 16 via `cvtepi8_epi16`/`cvtepu8_epi16`.
//   narrow 16 -> 8 via `pshufb` gathering the low byte of each i16 (even byte positions).
//   x4:  I8x4V3 <-> half16::I16x4V3 (both reduced, data in low lanes).
//   x8:  I8x8V3 <-> I16x8V3 (native 128-bit 8-lane, same as v2).
//   x16: I8x16V3 (native 128-bit) <-> I16x16V3 (native 256-bit) via 256-bit cvt + dual pshufb.
// ===========================================================================================

// --- x4 (both reduced) ---
#[thermite_macros::inline_always]
impl CastRegister<I8x4V3> for super::half16::I16x4V3 {
    fn cast_from(value: Storage<I8x4V3>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_cvtepi8_epi16(value.0) })
    }
}
#[thermite_macros::inline_always]
impl CastRegister<U8x4V3> for super::half16::U16x4V3 {
    fn cast_from(value: Storage<U8x4V3>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_cvtepu8_epi16(value.0) })
    }
}
#[thermite_macros::inline_always]
impl CastRegister<super::half16::I16x4V3> for I8x4V3 {
    fn cast_from(value: Storage<super::half16::I16x4V3>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_shuffle_epi8(value.0, arch::_mm_narrow_word_to_byte_maskx_v2()) })
    }

    // i16x4 -> i8x4 via `vpacksswb` (the 4 valid words sit in the reduced source's low half).
    fn saturating_cast_from(value: Storage<super::half16::I16x4V3>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_packs_epi16(value.0, value.0) })
    }
}
#[thermite_macros::inline_always]
impl CastRegister<super::half16::U16x4V3> for U8x4V3 {
    fn cast_from(value: Storage<super::half16::U16x4V3>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_shuffle_epi8(value.0, arch::_mm_narrow_word_to_byte_maskx_v2()) })
    }

    // u16x4 -> u8x4: clamp the high end (`vpminuw`) then `vpackuswb`.
    fn saturating_cast_from(value: Storage<super::half16::U16x4V3>) -> Storage<Self> {
        let clamped = unsafe { arch::_mm_min_epu16(value.0, arch::_mm_set1_epi16(0xFF)) };
        ReducedRegister::new(unsafe { arch::_mm_packus_epi16(clamped, clamped) })
    }
}

// --- x2 (both reduced, same bodies as x4, only the low lanes are live) ---
#[thermite_macros::inline_always]
impl CastRegister<I8x2V3> for super::half16::I16x2V3 {
    fn cast_from(value: Storage<I8x2V3>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_cvtepi8_epi16(value.0) })
    }
}
#[thermite_macros::inline_always]
impl CastRegister<U8x2V3> for super::half16::U16x2V3 {
    fn cast_from(value: Storage<U8x2V3>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_cvtepu8_epi16(value.0) })
    }
}
#[thermite_macros::inline_always]
impl CastRegister<super::half16::I16x2V3> for I8x2V3 {
    fn cast_from(value: Storage<super::half16::I16x2V3>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_shuffle_epi8(value.0, arch::_mm_narrow_word_to_byte_maskx_v2()) })
    }

    fn saturating_cast_from(value: Storage<super::half16::I16x2V3>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_packs_epi16(value.0, value.0) })
    }
}
#[thermite_macros::inline_always]
impl CastRegister<super::half16::U16x2V3> for U8x2V3 {
    fn cast_from(value: Storage<super::half16::U16x2V3>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_shuffle_epi8(value.0, arch::_mm_narrow_word_to_byte_maskx_v2()) })
    }

    fn saturating_cast_from(value: Storage<super::half16::U16x2V3>) -> Storage<Self> {
        let clamped = unsafe { arch::_mm_min_epu16(value.0, arch::_mm_set1_epi16(0xFF)) };
        ReducedRegister::new(unsafe { arch::_mm_packus_epi16(clamped, clamped) })
    }
}

// --- x8 (i16x8 is native 128-bit) ---
#[thermite_macros::inline_always]
impl CastRegister<I8x8V3> for super::I16x8V3 {
    fn cast_from(value: Storage<I8x8V3>) -> Storage<Self> {
        unsafe { arch::_mm_cvtepi8_epi16(value.0) }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<U8x8V3> for super::U16x8V3 {
    fn cast_from(value: Storage<U8x8V3>) -> Storage<Self> {
        unsafe { arch::_mm_cvtepu8_epi16(value.0) }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<super::I16x8V3> for I8x8V3 {
    fn cast_from(value: Storage<super::I16x8V3>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_shuffle_epi8(value, arch::_mm_narrow_word_to_byte_maskx_v2()) })
    }

    // i16x8 -> i8x8 via `vpacksswb` (saturates to [i8::MIN, i8::MAX]).
    fn saturating_cast_from(value: Storage<super::I16x8V3>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_packs_epi16(value, value) })
    }
}
#[thermite_macros::inline_always]
impl CastRegister<super::U16x8V3> for U8x8V3 {
    fn cast_from(value: Storage<super::U16x8V3>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_shuffle_epi8(value, arch::_mm_narrow_word_to_byte_maskx_v2()) })
    }

    // u16x8 -> u8x8: clamp the high end (`vpminuw`) then `vpackuswb` (signed-source pack).
    fn saturating_cast_from(value: Storage<super::U16x8V3>) -> Storage<Self> {
        let clamped = unsafe { arch::_mm_min_epu16(value, arch::_mm_set1_epi16(0xFF)) };
        ReducedRegister::new(unsafe { arch::_mm_packus_epi16(clamped, clamped) })
    }
}

// --- skip-level 32 -> 8: compose the 32 -> 16 and 16 -> 8 saturating packs. Saturation is
// idempotent across nested ranges, so clamping to i16 then i8 equals clamping straight to i8. ---

#[thermite_macros::inline_always]
impl CastRegister<super::I32x4V3> for I8x4V3 {
    fn saturating_cast_from(value: Storage<super::I32x4V3>) -> Storage<Self> {
        let words = <super::half16::I16x4V3 as CastRegister<super::I32x4V3>>::saturating_cast_from(value);
        <Self as CastRegister<super::half16::I16x4V3>>::saturating_cast_from(words)
    }

    fn cast_from(value: Storage<super::I32x4V3>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_shuffle_epi8(value, arch::_mm_narrow_dword_to_byte_maskx_v2()) })
    }
}

#[thermite_macros::inline_always]
impl CastRegister<super::U32x4V3> for U8x4V3 {
    fn saturating_cast_from(value: Storage<super::U32x4V3>) -> Storage<Self> {
        let words = <super::half16::U16x4V3 as CastRegister<super::U32x4V3>>::saturating_cast_from(value);
        <Self as CastRegister<super::half16::U16x4V3>>::saturating_cast_from(words)
    }

    fn cast_from(value: Storage<super::U32x4V3>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_shuffle_epi8(value, arch::_mm_narrow_dword_to_byte_maskx_v2()) })
    }
}

#[thermite_macros::inline_always]
impl CastRegister<super::I32x8V3> for I8x8V3 {
    fn saturating_cast_from(value: Storage<super::I32x8V3>) -> Storage<Self> {
        let words = <super::I16x8V3 as CastRegister<super::I32x8V3>>::saturating_cast_from(value);
        <Self as CastRegister<super::I16x8V3>>::saturating_cast_from(words)
    }

    // --- x8 narrow i32 -> i8 (low byte of each of 8 i32 lanes -> low 8 bytes of a __m128i) ---
    // See `arch::_mm256_cvtepi32_epi8x_v3`.
    fn cast_from(value: Storage<super::I32x8V3>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm256_cvtepi32_epi8x_v3(value) })
    }
}

#[thermite_macros::inline_always]
impl CastRegister<super::U32x8V3> for U8x8V3 {
    // Clamp once to 0xFF, then two packs that see only in-range values.
    fn saturating_cast_from(value: Storage<super::U32x8V3>) -> Storage<Self> {
        unsafe {
            let c = arch::_mm256_min_epu32(value, arch::_mm256_set1_epi32(0xFF));
            let w = arch::_mm_packus_epi32(arch::_mm256_castsi256_si128(c), arch::_mm256_extracti128_si256(c, 1));
            ReducedRegister::new(arch::_mm_packus_epi16(w, w))
        }
    }

    fn cast_from(value: Storage<super::U32x8V3>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm256_cvtepi32_epi8x_v3(value) })
    }
}

// --- x16 (i8x16 native 128-bit <-> i16x16 native 256-bit) ---
// widen: 16 bytes (__m128i) -> 16x i16 (__m256i) in a single AVX2 sign/zero-extend.
#[thermite_macros::inline_always]
impl CastRegister<super::I8x16V3> for super::I16x16V3 {
    fn cast_from(value: Storage<super::I8x16V3>) -> Storage<Self> {
        unsafe { arch::_mm256_cvtepi8_epi16(value) }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<super::U8x16V3> for super::U16x16V3 {
    fn cast_from(value: Storage<super::U8x16V3>) -> Storage<Self> {
        unsafe { arch::_mm256_cvtepu8_epi16(value) }
    }
}

// ===========================================================================================
// Widen casts to 32-bit.
//   x4: I8x4V3 <-> I32x4V3 (native 4-lane).
//   x8: I8x8V3 <-> I32x8V3 (native 256-bit, 8-lane).
//   x2: I8x2V3 <-> I32x2V3 (both reduced).
// ===========================================================================================

// --- x4 widen / narrow ---
#[thermite_macros::inline_always]
impl CastRegister<I8x4V3> for super::I32x4V3 {
    fn cast_from(value: Storage<I8x4V3>) -> Storage<Self> {
        unsafe { arch::_mm_cvtepi8_epi32(value.0) }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<U8x4V3> for super::U32x4V3 {
    fn cast_from(value: Storage<U8x4V3>) -> Storage<Self> {
        unsafe { arch::_mm_cvtepu8_epi32(value.0) }
    }
}

// --- x8 widen i8 -> i32 (low 8 bytes of a __m128i -> 8x i32 in a __m256i) ---
#[thermite_macros::inline_always]
impl CastRegister<I8x8V3> for super::I32x8V3 {
    fn cast_from(value: Storage<I8x8V3>) -> Storage<Self> {
        unsafe { arch::_mm256_cvtepi8_epi32(value.0) }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<U8x8V3> for super::U32x8V3 {
    fn cast_from(value: Storage<U8x8V3>) -> Storage<Self> {
        unsafe { arch::_mm256_cvtepu8_epi32(value.0) }
    }
}

// --- x16 widen i8 -> i32 (native 16 bytes -> ArrayRegister<I32x8V3, 2>, two 256-bit widens) ---
#[thermite_macros::inline_always]
impl CastRegister<super::I8x16V3> for ArrayRegister<super::I32x8V3, 2> {
    fn cast_from(value: Storage<super::I8x16V3>) -> Storage<Self> {
        unsafe {
            ArrayRegister([
                arch::_mm256_cvtepi8_epi32(value),                          // low 8 bytes -> 8x i32
                arch::_mm256_cvtepi8_epi32(arch::_mm_srli_si128(value, 8)), // high 8 bytes
            ])
        }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<super::U8x16V3> for ArrayRegister<super::U32x8V3, 2> {
    fn cast_from(value: Storage<super::U8x16V3>) -> Storage<Self> {
        unsafe {
            ArrayRegister([
                arch::_mm256_cvtepu8_epi32(value),
                arch::_mm256_cvtepu8_epi32(arch::_mm_srli_si128(value, 8)),
            ])
        }
    }
}

// --- x2 widen / narrow (I8x2V3 <-> I32x2V3, both reduced) ---
#[thermite_macros::inline_always]
impl CastRegister<I8x2V3> for super::half::I32x2V3 {
    fn cast_from(value: Storage<I8x2V3>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_cvtepi8_epi32(value.0) })
    }
}
#[thermite_macros::inline_always]
impl CastRegister<U8x2V3> for super::half::U32x2V3 {
    fn cast_from(value: Storage<U8x2V3>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_cvtepu8_epi32(value.0) })
    }
}
// Saturating composes the 32 -> 16 and 16 -> 8 packs, as at x4.
#[thermite_macros::inline_always]
impl CastRegister<super::half::I32x2V3> for I8x2V3 {
    fn cast_from(value: Storage<super::half::I32x2V3>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_shuffle_epi8(value.0, arch::_mm_narrow_dword_to_byte_maskx_v2()) })
    }

    fn saturating_cast_from(value: Storage<super::half::I32x2V3>) -> Storage<Self> {
        let words = <super::half16::I16x2V3 as CastRegister<super::half::I32x2V3>>::saturating_cast_from(value);
        <Self as CastRegister<super::half16::I16x2V3>>::saturating_cast_from(words)
    }
}
#[thermite_macros::inline_always]
impl CastRegister<super::half::U32x2V3> for U8x2V3 {
    fn cast_from(value: Storage<super::half::U32x2V3>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_shuffle_epi8(value.0, arch::_mm_narrow_dword_to_byte_maskx_v2()) })
    }

    fn saturating_cast_from(value: Storage<super::half::U32x2V3>) -> Storage<Self> {
        let words = <super::half16::U16x2V3 as CastRegister<super::half::U32x2V3>>::saturating_cast_from(value);
        <Self as CastRegister<super::half16::U16x2V3>>::saturating_cast_from(words)
    }
}

// ===========================================================================================
// Widen/narrow casts to 64-bit.
//   widen 8 -> 64 via `_mm256_cvtepi8_epi64` (low 4 bytes -> 4x i64 in a __m256i).
//   narrow 64 -> 8 by extracting the two 128-bit halves of each I64x4V3 and pshufb-gathering
//   byte 0 of each i64 lane.
//   x2:  I8x2V3 <-> I64x2V3 (native 128-bit, 2-lane).
//   x4:  I8x4V3 <-> I64x4V3 (native 256-bit, 4-lane).
//   x8:  I8x8V3 <-> ArrayRegister<I64x4V3, 2> (the v3 i64x8).
//   x16: I8x16V3 <-> ArrayRegister<I64x4V3, 4> (the v3 i64x16).
// ===========================================================================================

// --- x2 widen / narrow (I8x2V3 <-> I64x2V3 native 128-bit) ---
#[thermite_macros::inline_always]
impl CastRegister<I8x2V3> for super::I64x2V3 {
    fn cast_from(value: Storage<I8x2V3>) -> Storage<Self> {
        unsafe { arch::_mm_cvtepi8_epi64(value.0) }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<U8x2V3> for super::U64x2V3 {
    fn cast_from(value: Storage<U8x2V3>) -> Storage<Self> {
        unsafe { arch::_mm_cvtepu8_epi64(value.0) }
    }
}

// Byte 0 of each qword into lanes 0 and 1.
#[inline(always)]
unsafe fn narrow_qword_to_byte(value: arch::__m128i) -> arch::__m128i {
    unsafe {
        arch::_mm_shuffle_epi8(
            value,
            arch::_mm_setr_epi8(0, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1),
        )
    }
}

#[thermite_macros::inline_always]
impl CastRegister<super::I64x2V3> for I8x2V3 {
    fn cast_from(value: Storage<super::I64x2V3>) -> Storage<Self> {
        ReducedRegister::new(unsafe { narrow_qword_to_byte(value) })
    }

    sat_clamp_narrow8!(super::I64x2V3, i64, i8);
}
#[thermite_macros::inline_always]
impl CastRegister<super::U64x2V3> for U8x2V3 {
    fn cast_from(value: Storage<super::U64x2V3>) -> Storage<Self> {
        ReducedRegister::new(unsafe { narrow_qword_to_byte(value) })
    }

    sat_clamp_narrow8!(super::U64x2V3, u64, u8);
}

// --- x4 widen i8 -> i64 (low 4 bytes -> 4x i64 in a __m256i) ---
#[thermite_macros::inline_always]
impl CastRegister<I8x4V3> for super::I64x4V3 {
    fn cast_from(value: Storage<I8x4V3>) -> Storage<Self> {
        unsafe { arch::_mm256_cvtepi8_epi64(value.0) }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<U8x4V3> for super::U64x4V3 {
    fn cast_from(value: Storage<U8x4V3>) -> Storage<Self> {
        unsafe { arch::_mm256_cvtepu8_epi64(value.0) }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<super::I64x4V3> for I8x4V3 {
    fn cast_from(value: Storage<super::I64x4V3>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm256_cvtepi64_epi8x_v3(value) })
    }

    sat_clamp_narrow8!(super::I64x4V3, i64, i8);
}
#[thermite_macros::inline_always]
impl CastRegister<super::U64x4V3> for U8x4V3 {
    fn cast_from(value: Storage<super::U64x4V3>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm256_cvtepi64_epi8x_v3(value) })
    }

    sat_clamp_narrow8!(super::U64x4V3, u64, u8);
}

// --- x8 widen i8 -> i64 (low 8 bytes -> two 4x i64 __m256i lanes) ---
#[thermite_macros::inline_always]
impl CastRegister<I8x8V3> for ArrayRegister<super::I64x4V3, 2> {
    fn cast_from(value: Storage<I8x8V3>) -> Storage<Self> {
        unsafe {
            ArrayRegister([
                arch::_mm256_cvtepi8_epi64(value.0),                          // low 4 bytes -> 4x i64
                arch::_mm256_cvtepi8_epi64(arch::_mm_srli_si128(value.0, 4)), // next 4 bytes
            ])
        }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<U8x8V3> for ArrayRegister<super::U64x4V3, 2> {
    fn cast_from(value: Storage<U8x8V3>) -> Storage<Self> {
        unsafe {
            ArrayRegister([
                arch::_mm256_cvtepu8_epi64(value.0),
                arch::_mm256_cvtepu8_epi64(arch::_mm_srli_si128(value.0, 4)),
            ])
        }
    }
}

#[thermite_macros::inline_always]
impl CastRegister<ArrayRegister<super::I64x4V3, 2>> for I8x8V3 {
    // --- x8 narrow i64 -> i8 (two 4x i64 lanes -> low 8 bytes) ---
    // See `arch::_mm_cvt2epi64x4_epi8x_v3`.
    fn cast_from(value: Storage<ArrayRegister<super::I64x4V3, 2>>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_cvt2epi64x4_epi8x_v3(value.0) })
    }

    // i64x8 -> i8x8 / u64x8 -> u8x8: clamp down to 16-bit (no 64-bit pack), then `vpack*` to bytes.
    fn saturating_cast_from(value: Storage<ArrayRegister<super::I64x4V3, 2>>) -> Storage<Self> {
        let words = <super::I16x8V3 as CastRegister<ArrayRegister<super::I64x4V3, 2>>>::saturating_cast_from(value);
        <Self as CastRegister<super::I16x8V3>>::saturating_cast_from(words)
    }
}
#[thermite_macros::inline_always]
impl CastRegister<ArrayRegister<super::U64x4V3, 2>> for U8x8V3 {
    fn cast_from(value: Storage<ArrayRegister<super::U64x4V3, 2>>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_cvt2epi64x4_epi8x_v3(value.0) })
    }

    fn saturating_cast_from(value: Storage<ArrayRegister<super::U64x4V3, 2>>) -> Storage<Self> {
        let words = <super::U16x8V3 as CastRegister<ArrayRegister<super::U64x4V3, 2>>>::saturating_cast_from(value);
        <Self as CastRegister<super::U16x8V3>>::saturating_cast_from(words)
    }
}

// --- x16 widen i8 -> i64 (native 16 bytes -> ArrayRegister<I64x4V3, 4>, four 256-bit widens) ---
#[thermite_macros::inline_always]
impl CastRegister<super::I8x16V3> for ArrayRegister<super::I64x4V3, 4> {
    fn cast_from(value: Storage<super::I8x16V3>) -> Storage<Self> {
        unsafe {
            ArrayRegister([
                arch::_mm256_cvtepi8_epi64(value),
                arch::_mm256_cvtepi8_epi64(arch::_mm_srli_si128(value, 4)),
                arch::_mm256_cvtepi8_epi64(arch::_mm_srli_si128(value, 8)),
                arch::_mm256_cvtepi8_epi64(arch::_mm_srli_si128(value, 12)),
            ])
        }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<super::U8x16V3> for ArrayRegister<super::U64x4V3, 4> {
    fn cast_from(value: Storage<super::U8x16V3>) -> Storage<Self> {
        unsafe {
            ArrayRegister([
                arch::_mm256_cvtepu8_epi64(value),
                arch::_mm256_cvtepu8_epi64(arch::_mm_srli_si128(value, 4)),
                arch::_mm256_cvtepu8_epi64(arch::_mm_srli_si128(value, 8)),
                arch::_mm256_cvtepu8_epi64(arch::_mm_srli_si128(value, 12)),
            ])
        }
    }
}

// ===========================================================================================
// 8 <-> f32/f64 direct casts.
//   widen i8/u8 -> f32/f64 = (int widen to i32, same lanes) then (i32 -> float convert).
//     unsigned widens zero-extend (`cvtepu8_epi32`); the widened value fits in positive i32,
//     so the signed `cvtepi32_ps`/`cvtepi32_pd` convert is exact.
//   narrow float -> i8/u8 = (float -> i32 truncating convert, like `as`) then (i32 -> byte
//     narrow). The low byte is identical signed vs unsigned, so the signed narrow is reused.
//   f32 native widths: f32x8 (256-bit), f32x4 (128-bit). f64 native widths: f64x4 (256-bit),
//     f64x2 (128-bit). The lane fan-out for f64 differs because each native f64 register holds
//     half as many lanes as the matching i32 register.
// ===========================================================================================

// --- x2 (I8x2V3 -> F32x2V3 / F64x2V3) ---
// widen the low bytes to i32 then the signed i32 -> float convert (exact for u8 too).
#[thermite_macros::inline_always]
impl CastRegister<I8x2V3> for super::half::F32x2V3 {
    fn cast_from(value: Storage<I8x2V3>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_cvtepi32_ps(arch::_mm_cvtepi8_epi32(value.0)) })
    }
}
#[thermite_macros::inline_always]
impl CastRegister<U8x2V3> for super::half::F32x2V3 {
    fn cast_from(value: Storage<U8x2V3>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_cvtepi32_ps(arch::_mm_cvtepu8_epi32(value.0)) })
    }
}
#[thermite_macros::inline_always]
impl CastRegister<I8x2V3> for super::F64x2V3 {
    fn cast_from(value: Storage<I8x2V3>) -> Storage<Self> {
        unsafe { arch::_mm_cvtepi32_pd(arch::_mm_cvtepi8_epi32(value.0)) }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<U8x2V3> for super::F64x2V3 {
    fn cast_from(value: Storage<U8x2V3>) -> Storage<Self> {
        unsafe { arch::_mm_cvtepi32_pd(arch::_mm_cvtepu8_epi32(value.0)) }
    }
}

// --- x4 (I8x4V3 <-> F32x4V3 native 128-bit / F64x4V3 native 256-bit) ---
// f32x4: widen low-4 i8 to i32x4 then `_mm_cvtepi32_ps`. f64x4: widen low-4 i8 to i32x4 then
// `_mm256_cvtepi32_pd` (i32x4 -> f64x4). narrow: float -> i32 truncating convert then pshufb
// the low byte of each dword into the low 4 bytes (`arch::_mm_narrow_dword_to_byte_maskx_v2()`).
#[thermite_macros::inline_always]
impl CastRegister<I8x4V3> for super::F32x4V3 {
    fn cast_from(value: Storage<I8x4V3>) -> Storage<Self> {
        unsafe {
            let widened = arch::_mm_cvtepi8_epi32(value.0);
            arch::_mm_cvtepi32_ps(widened)
        }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<U8x4V3> for super::F32x4V3 {
    fn cast_from(value: Storage<U8x4V3>) -> Storage<Self> {
        unsafe {
            let widened = arch::_mm_cvtepu8_epi32(value.0);
            arch::_mm_cvtepi32_ps(widened)
        }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<I8x4V3> for super::F64x4V3 {
    fn cast_from(value: Storage<I8x4V3>) -> Storage<Self> {
        unsafe {
            let widened = arch::_mm_cvtepi8_epi32(value.0); // low 4 bytes -> 4x i32 (128-bit)
            arch::_mm256_cvtepi32_pd(widened) // 4x i32 -> 4x f64 (256-bit)
        }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<U8x4V3> for super::F64x4V3 {
    fn cast_from(value: Storage<U8x4V3>) -> Storage<Self> {
        unsafe {
            let widened = arch::_mm_cvtepu8_epi32(value.0);
            arch::_mm256_cvtepi32_pd(widened)
        }
    }
}

// --- x8 (I8x8V3 <-> F32x8V3 native 256-bit / ArrayRegister<F64x4V3, 2>) ---
// f32x8: widen 8 bytes to one i32x8 (`_mm256_cvtepi8_epi32`) then `_mm256_cvtepi32_ps`. f64x8:
// widen low-4 and next-4 bytes to two i32x4 then `_mm256_cvtepi32_pd` each. narrow reverses,
// reusing `arch::_mm256_cvtepi32_epi8x_v3` for f32x8 and the pshufb dword->byte mask for f64.
#[thermite_macros::inline_always]
impl CastRegister<I8x8V3> for super::F32x8V3 {
    fn cast_from(value: Storage<I8x8V3>) -> Storage<Self> {
        unsafe {
            let widened = arch::_mm256_cvtepi8_epi32(value.0); // low 8 bytes -> 8x i32
            arch::_mm256_cvtepi32_ps(widened)
        }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<U8x8V3> for super::F32x8V3 {
    fn cast_from(value: Storage<U8x8V3>) -> Storage<Self> {
        unsafe {
            let widened = arch::_mm256_cvtepu8_epi32(value.0);
            arch::_mm256_cvtepi32_ps(widened)
        }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<I8x8V3> for ArrayRegister<super::F64x4V3, 2> {
    fn cast_from(value: Storage<I8x8V3>) -> Storage<Self> {
        unsafe {
            ArrayRegister([
                arch::_mm256_cvtepi32_pd(arch::_mm_cvtepi8_epi32(value.0)), // low 4 bytes -> f64x4
                arch::_mm256_cvtepi32_pd(arch::_mm_cvtepi8_epi32(arch::_mm_srli_si128(value.0, 4))), // next 4
            ])
        }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<U8x8V3> for ArrayRegister<super::F64x4V3, 2> {
    fn cast_from(value: Storage<U8x8V3>) -> Storage<Self> {
        unsafe {
            ArrayRegister([
                arch::_mm256_cvtepi32_pd(arch::_mm_cvtepu8_epi32(value.0)),
                arch::_mm256_cvtepi32_pd(arch::_mm_cvtepu8_epi32(arch::_mm_srli_si128(value.0, 4))),
            ])
        }
    }
}

// --- x16 (I8x16V3 native 128-bit <-> ArrayRegister<F32x8V3, 2> / ArrayRegister<F64x4V3, 4>) ---
// f32x16: widen 16 bytes to two i32x8 then `_mm256_cvtepi32_ps` each. f64x16: widen 16 bytes to
// four i32x4 then `_mm256_cvtepi32_pd` each. narrow reverses, reusing the existing dword->byte
// helpers.
#[thermite_macros::inline_always]
impl CastRegister<super::I8x16V3> for ArrayRegister<super::F32x8V3, 2> {
    fn cast_from(value: Storage<super::I8x16V3>) -> Storage<Self> {
        unsafe {
            ArrayRegister([
                arch::_mm256_cvtepi32_ps(arch::_mm256_cvtepi8_epi32(value)), // low 8 bytes
                arch::_mm256_cvtepi32_ps(arch::_mm256_cvtepi8_epi32(arch::_mm_srli_si128(value, 8))), // high 8
            ])
        }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<super::U8x16V3> for ArrayRegister<super::F32x8V3, 2> {
    fn cast_from(value: Storage<super::U8x16V3>) -> Storage<Self> {
        unsafe {
            ArrayRegister([
                arch::_mm256_cvtepi32_ps(arch::_mm256_cvtepu8_epi32(value)),
                arch::_mm256_cvtepi32_ps(arch::_mm256_cvtepu8_epi32(arch::_mm_srli_si128(value, 8))),
            ])
        }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<super::I8x16V3> for ArrayRegister<super::F64x4V3, 4> {
    fn cast_from(value: Storage<super::I8x16V3>) -> Storage<Self> {
        unsafe {
            ArrayRegister([
                arch::_mm256_cvtepi32_pd(arch::_mm_cvtepi8_epi32(value)),
                arch::_mm256_cvtepi32_pd(arch::_mm_cvtepi8_epi32(arch::_mm_srli_si128(value, 4))),
                arch::_mm256_cvtepi32_pd(arch::_mm_cvtepi8_epi32(arch::_mm_srli_si128(value, 8))),
                arch::_mm256_cvtepi32_pd(arch::_mm_cvtepi8_epi32(arch::_mm_srli_si128(value, 12))),
            ])
        }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<super::U8x16V3> for ArrayRegister<super::F64x4V3, 4> {
    fn cast_from(value: Storage<super::U8x16V3>) -> Storage<Self> {
        unsafe {
            ArrayRegister([
                arch::_mm256_cvtepi32_pd(arch::_mm_cvtepu8_epi32(value)),
                arch::_mm256_cvtepi32_pd(arch::_mm_cvtepu8_epi32(arch::_mm_srli_si128(value, 4))),
                arch::_mm256_cvtepi32_pd(arch::_mm_cvtepu8_epi32(arch::_mm_srli_si128(value, 8))),
                arch::_mm256_cvtepi32_pd(arch::_mm_cvtepu8_epi32(arch::_mm_srli_si128(value, 12))),
            ])
        }
    }
}

// ===========================================================================================
// Cross-type gather/scatter index markers (scalar fallback).
// ===========================================================================================

macro_rules! impl_indexable8 {
    // Each unsigned index type also brings its signed (offset) twin.
    ($idx:ty => $($ty:ty),* $(,)?) => {$(
        impl IndexableRegister<$idx> for $ty {}
        impl IndexableRegister<<$idx as crate::register::Register>::Signed> for $ty {}
    )*};
}

impl_indexable8!(<super::super::X86V3 as crate::simd::Simd>::u32x4 => I8x4V3, U8x4V3);
impl_indexable8!(<super::super::X86V3 as crate::simd::Simd>::u64x4 => I8x4V3, U8x4V3);
impl_indexable8!(<super::super::X86V3 as crate::simd::Simd>::u32x8 => I8x8V3, U8x8V3);
impl_indexable8!(<super::super::X86V3 as crate::simd::Simd>::u64x8 => I8x8V3, U8x8V3);
