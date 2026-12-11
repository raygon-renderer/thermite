//! Reduced (sub-native-width) 8-bit registers for x86-v2 and the cast/concat glue bridging the
//! reduced 2-/4-/8-lane registers, the native 128-bit `I8x16V2`/`U8x16V2`, and the 32-bit
//! registers they widen into. Mirrors `half16.rs`, one element size down (`_epi8`
//! intrinsics, byte-width shuffles).

use generic_array::typenum::{U8, U12, U14};

use super::arch;

use crate::register::{
    CastRegister, ConcatRegister, CoreRegister, ExtendRegister, IndexableRegister, NumericRegister, Register,
    Storage, array::ArrayRegister, reduced::ReducedRegister,
};

// Clamp + truncating narrow for the pack-less `i64 -> i8` pairs.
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

// `ReducedRegister<R, N>` removes `N` lanes (lane count = R::Lanes - N), so over the native
// 16-lane register the 4-lane form removes 12 and the 8-lane form removes 8.
/// 2-lane signed 8-bit register, backed by the low 2 lanes of a 128-bit `I8x16V2`.
pub type I8x2V2 = ReducedRegister<super::I8x16V2, U14>;
/// 2-lane unsigned 8-bit register.
pub type U8x2V2 = ReducedRegister<super::U8x16V2, U14>;
/// 4-lane signed 8-bit register, backed by the low 4 lanes of a 128-bit `I8x16V2`.
pub type I8x4V2 = ReducedRegister<super::I8x16V2, U12>;
/// 4-lane unsigned 8-bit register.
pub type U8x4V2 = ReducedRegister<super::U8x16V2, U12>;
/// 8-lane signed 8-bit register, backed by the low 8 lanes of a 128-bit `I8x16V2`.
pub type I8x8V2 = ReducedRegister<super::I8x16V2, U8>;
/// 8-lane unsigned 8-bit register.
pub type U8x8V2 = ReducedRegister<super::U8x16V2, U8>;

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

impl_concat_x2_from_scalar!(I8x2V2, i8);
impl_concat_x2_from_scalar!(U8x2V2, u8);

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

impl_concat_x4_from_x2!(I8x4V2, I8x2V2);
impl_concat_x4_from_x2!(U8x4V2, U8x2V2);

// ===========================================================================================
// x8 <- x4 : build an 8-lane reduced register from two 4-lane reduced halves.
// ===========================================================================================

macro_rules! impl_concat_x8_from_x4 {
    ($x8:ty, $x4:ty, $elem:ty) => {
        // Both x4 and x8 are ReducedRegister over the same native 16-lane register but with
        // different reduced widths, so the ReducedRegister blanket does not relate them. The
        // Extend (zero-extend low 4 lanes into 8) and Concat are written explicitly.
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
                // Each x4 holds its data in the low 4 bytes; interleave the low 32 bits of each.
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

impl_concat_x8_from_x4!(I8x8V2, I8x4V2, i8);
impl_concat_x8_from_x4!(U8x8V2, U8x4V2, u8);

// ===========================================================================================
// x16 (native) <- x8 (reduced) : two 8-lane halves into the native 128-bit register.
// ===========================================================================================

macro_rules! impl_concat_x16_from_x8 {
    ($native:ty, $x8:ty) => {
        #[thermite_macros::inline_always]
        impl ConcatRegister<$x8> for $native {
            fn concat(lo: Storage<$x8>, hi: Storage<$x8>) -> Storage<Self> {
                // Both 8-lane halves live in the low 64 bits; a 64-bit unpack interleaves them.
                unsafe { arch::_mm_unpacklo_epi64(lo.0, hi.0) }
            }

            fn split(value: Storage<Self>) -> (Storage<$x8>, Storage<$x8>) {
                (
                    ReducedRegister::new(value),
                    ReducedRegister::new(unsafe { arch::_mm_unpackhi_epi64(value, value) }),
                )
            }
        }
        // ExtendRegister<$x8> for $native comes free from the ReducedRegister blanket.
    };
}

impl_concat_x16_from_x8!(super::I8x16V2, I8x8V2);
impl_concat_x16_from_x8!(super::U8x16V2, U8x8V2);

// ===========================================================================================
// 8 <-> 16 widen/narrow casts.
//   widen 8 -> 16 via `cvtepi8_epi16`/`cvtepu8_epi16` (low 8 bytes -> 8x i16).
//   narrow 16 -> 8 via `pshufb` gathering the low byte of each i16 (even byte positions).
//   x4:  I8x4V2 <-> I16x4V2 (both reduced, data in low lanes).
//   x8:  I8x8V2 <-> I16x8V2 (native 8-lane).
//   x16: I8x16V2 <-> ArrayRegister<I16x8V2, 2> (the i16x16).
// ===========================================================================================

// pshufb mask gathering byte 0 of each of 8 i16 lanes (positions 0,2,4,...,14) into the low 8
// bytes (rest zeroed). Built with `setr` rather than a memory load.
// --- x4 ---
#[thermite_macros::inline_always]
impl CastRegister<I8x4V2> for super::half16::I16x4V2 {
    fn cast_from(value: Storage<I8x4V2>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_cvtepi8_epi16(value.0) })
    }
}
#[thermite_macros::inline_always]
impl CastRegister<U8x4V2> for super::half16::U16x4V2 {
    fn cast_from(value: Storage<U8x4V2>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_cvtepu8_epi16(value.0) })
    }
}
#[thermite_macros::inline_always]
impl CastRegister<super::half16::I16x4V2> for I8x4V2 {
    fn cast_from(value: Storage<super::half16::I16x4V2>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_shuffle_epi8(value.0, arch::_mm_narrow_word_to_byte_maskx_v2()) })
    }

    // i16x4 -> i8x4 via `packsswb` (4 valid words in the reduced source's low half).
    fn saturating_cast_from(value: Storage<super::half16::I16x4V2>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_packs_epi16(value.0, value.0) })
    }
}
#[thermite_macros::inline_always]
impl CastRegister<super::half16::U16x4V2> for U8x4V2 {
    fn cast_from(value: Storage<super::half16::U16x4V2>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_shuffle_epi8(value.0, arch::_mm_narrow_word_to_byte_maskx_v2()) })
    }

    // u16x4 -> u8x4: clamp the high end (`pminuw`) then `packuswb`.
    fn saturating_cast_from(value: Storage<super::half16::U16x4V2>) -> Storage<Self> {
        let clamped = unsafe { arch::_mm_min_epu16(value.0, arch::_mm_set1_epi16(0xFF)) };
        ReducedRegister::new(unsafe { arch::_mm_packus_epi16(clamped, clamped) })
    }
}

// --- x8 (i16x8 is native) ---
#[thermite_macros::inline_always]
impl CastRegister<I8x8V2> for super::I16x8V2 {
    fn cast_from(value: Storage<I8x8V2>) -> Storage<Self> {
        unsafe { arch::_mm_cvtepi8_epi16(value.0) }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<U8x8V2> for super::U16x8V2 {
    fn cast_from(value: Storage<U8x8V2>) -> Storage<Self> {
        unsafe { arch::_mm_cvtepu8_epi16(value.0) }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<super::I16x8V2> for I8x8V2 {
    fn cast_from(value: Storage<super::I16x8V2>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_shuffle_epi8(value, arch::_mm_narrow_word_to_byte_maskx_v2()) })
    }

    // i16x8 -> i8x8 via `packsswb`.
    fn saturating_cast_from(value: Storage<super::I16x8V2>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_packs_epi16(value, value) })
    }
}
#[thermite_macros::inline_always]
impl CastRegister<super::U16x8V2> for U8x8V2 {
    fn cast_from(value: Storage<super::U16x8V2>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_shuffle_epi8(value, arch::_mm_narrow_word_to_byte_maskx_v2()) })
    }

    // u16x8 -> u8x8: clamp the high end (`pminuw`) then `packuswb`.
    fn saturating_cast_from(value: Storage<super::U16x8V2>) -> Storage<Self> {
        let clamped = unsafe { arch::_mm_min_epu16(value, arch::_mm_set1_epi16(0xFF)) };
        ReducedRegister::new(unsafe { arch::_mm_packus_epi16(clamped, clamped) })
    }
}

// --- saturating narrows into 8-bit (low half holds the result) ---

#[thermite_macros::inline_always]
impl CastRegister<super::I32x4V2> for I8x4V2 {
    // --- skip-level 32 -> 8: compose the 32 -> 16 and 16 -> 8 saturating packs (idempotent). ---
    fn saturating_cast_from(value: Storage<super::I32x4V2>) -> Storage<Self> {
        let w = <super::half16::I16x4V2 as CastRegister<super::I32x4V2>>::saturating_cast_from(value);
        <Self as CastRegister<super::half16::I16x4V2>>::saturating_cast_from(w)
    }

    // --- x4 narrow i32 -> i8 (low byte of each 32-bit lane, gathered into the low 4 bytes) ---
    // pshufb mask gathering byte 0 of each of 4 i32 lanes (positions 0,4,8,12) into the low 4 bytes.
    fn cast_from(value: Storage<super::I32x4V2>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_shuffle_epi8(value, arch::_mm_narrow_dword_to_byte_maskx_v2()) })
    }
}
#[thermite_macros::inline_always]
impl CastRegister<super::U32x4V2> for U8x4V2 {
    fn saturating_cast_from(value: Storage<super::U32x4V2>) -> Storage<Self> {
        let w = <super::half16::U16x4V2 as CastRegister<super::U32x4V2>>::saturating_cast_from(value);
        <Self as CastRegister<super::half16::U16x4V2>>::saturating_cast_from(w)
    }

    fn cast_from(value: Storage<super::U32x4V2>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_shuffle_epi8(value, arch::_mm_narrow_dword_to_byte_maskx_v2()) })
    }
}
#[thermite_macros::inline_always]
impl CastRegister<ArrayRegister<super::I32x4V2, 2>> for I8x8V2 {
    fn saturating_cast_from(value: Storage<ArrayRegister<super::I32x4V2, 2>>) -> Storage<Self> {
        let w = <super::I16x8V2 as CastRegister<ArrayRegister<super::I32x4V2, 2>>>::saturating_cast_from(value);
        <Self as CastRegister<super::I16x8V2>>::saturating_cast_from(w)
    }

    // --- x8 narrow i32 -> i8 (low byte of each lane in both halves -> low 8 bytes) ---
    fn cast_from(value: Storage<ArrayRegister<super::I32x4V2, 2>>) -> Storage<Self> {
        unsafe {
            let mask = arch::_mm_narrow_dword_to_byte_maskx_v2();
            let lo = arch::_mm_shuffle_epi8(value.0[0], mask); // 4 bytes in low 32 bits
            let hi = arch::_mm_shuffle_epi8(value.0[1], mask);
            ReducedRegister::new(arch::_mm_unpacklo_epi32(lo, hi))
        }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<ArrayRegister<super::U32x4V2, 2>> for U8x8V2 {
    fn saturating_cast_from(value: Storage<ArrayRegister<super::U32x4V2, 2>>) -> Storage<Self> {
        let w = <super::U16x8V2 as CastRegister<ArrayRegister<super::U32x4V2, 2>>>::saturating_cast_from(value);
        <Self as CastRegister<super::U16x8V2>>::saturating_cast_from(w)
    }

    fn cast_from(value: Storage<ArrayRegister<super::U32x4V2, 2>>) -> Storage<Self> {
        unsafe {
            let mask = arch::_mm_narrow_dword_to_byte_maskx_v2();
            let lo = arch::_mm_shuffle_epi8(value.0[0], mask);
            let hi = arch::_mm_shuffle_epi8(value.0[1], mask);
            ReducedRegister::new(arch::_mm_unpacklo_epi32(lo, hi))
        }
    }
}

// --- x16 (i16x16 = ArrayRegister<I16x8V2, 2>) ---
#[thermite_macros::inline_always]
impl CastRegister<super::I8x16V2> for ArrayRegister<super::I16x8V2, 2> {
    fn cast_from(value: Storage<super::I8x16V2>) -> Storage<Self> {
        unsafe {
            ArrayRegister([
                arch::_mm_cvtepi8_epi16(value),
                arch::_mm_cvtepi8_epi16(arch::_mm_srli_si128(value, 8)),
            ])
        }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<super::U8x16V2> for ArrayRegister<super::U16x8V2, 2> {
    fn cast_from(value: Storage<super::U8x16V2>) -> Storage<Self> {
        unsafe {
            ArrayRegister([
                arch::_mm_cvtepu8_epi16(value),
                arch::_mm_cvtepu8_epi16(arch::_mm_srli_si128(value, 8)),
            ])
        }
    }
}

// ===========================================================================================
// Widen casts to 32-bit (CastRegister = numeric widen/narrow).
//
// x4: I8x4V2 <-> I32x4V2 (native 4-lane).
// x8: I8x8V2 <-> ArrayRegister<I32x4V2, 2> (the v2 i32x8).
// x2: I8x2V2 <-> I32x2V2 (both reduced).
// ===========================================================================================

// --- x4 widen i8 -> i32 (low 4 bytes -> 4x i32) ---
#[thermite_macros::inline_always]
impl CastRegister<I8x4V2> for super::I32x4V2 {
    fn cast_from(value: Storage<I8x4V2>) -> Storage<Self> {
        unsafe { arch::_mm_cvtepi8_epi32(value.0) }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<U8x4V2> for super::U32x4V2 {
    fn cast_from(value: Storage<U8x4V2>) -> Storage<Self> {
        unsafe { arch::_mm_cvtepu8_epi32(value.0) }
    }
}

// --- x8 widen i8 -> i32 (low 8 bytes -> two 4x i32 lanes) ---
#[thermite_macros::inline_always]
impl CastRegister<I8x8V2> for ArrayRegister<super::I32x4V2, 2> {
    fn cast_from(value: Storage<I8x8V2>) -> Storage<Self> {
        unsafe {
            let lo = arch::_mm_cvtepi8_epi32(value.0);
            let hi = arch::_mm_cvtepi8_epi32(arch::_mm_srli_si128(value.0, 4));
            ArrayRegister([lo, hi])
        }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<U8x8V2> for ArrayRegister<super::U32x4V2, 2> {
    fn cast_from(value: Storage<U8x8V2>) -> Storage<Self> {
        unsafe {
            let lo = arch::_mm_cvtepu8_epi32(value.0);
            let hi = arch::_mm_cvtepu8_epi32(arch::_mm_srli_si128(value.0, 4));
            ArrayRegister([lo, hi])
        }
    }
}

// --- x16 widen i8 -> i32 (native 16 bytes -> ArrayRegister<I32x4V2, 4>) ---
#[thermite_macros::inline_always]
impl CastRegister<super::I8x16V2> for ArrayRegister<super::I32x4V2, 4> {
    fn cast_from(value: Storage<super::I8x16V2>) -> Storage<Self> {
        unsafe {
            ArrayRegister([
                arch::_mm_cvtepi8_epi32(value),
                arch::_mm_cvtepi8_epi32(arch::_mm_srli_si128(value, 4)),
                arch::_mm_cvtepi8_epi32(arch::_mm_srli_si128(value, 8)),
                arch::_mm_cvtepi8_epi32(arch::_mm_srli_si128(value, 12)),
            ])
        }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<super::U8x16V2> for ArrayRegister<super::U32x4V2, 4> {
    fn cast_from(value: Storage<super::U8x16V2>) -> Storage<Self> {
        unsafe {
            ArrayRegister([
                arch::_mm_cvtepu8_epi32(value),
                arch::_mm_cvtepu8_epi32(arch::_mm_srli_si128(value, 4)),
                arch::_mm_cvtepu8_epi32(arch::_mm_srli_si128(value, 8)),
                arch::_mm_cvtepu8_epi32(arch::_mm_srli_si128(value, 12)),
            ])
        }
    }
}

// --- x2 8 <-> 16 (both reduced, same bodies as x4, only the low lanes are live) ---
#[thermite_macros::inline_always]
impl CastRegister<I8x2V2> for super::half16::I16x2V2 {
    fn cast_from(value: Storage<I8x2V2>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_cvtepi8_epi16(value.0) })
    }
}
#[thermite_macros::inline_always]
impl CastRegister<U8x2V2> for super::half16::U16x2V2 {
    fn cast_from(value: Storage<U8x2V2>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_cvtepu8_epi16(value.0) })
    }
}
#[thermite_macros::inline_always]
impl CastRegister<super::half16::I16x2V2> for I8x2V2 {
    fn cast_from(value: Storage<super::half16::I16x2V2>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_shuffle_epi8(value.0, arch::_mm_narrow_word_to_byte_maskx_v2()) })
    }

    fn saturating_cast_from(value: Storage<super::half16::I16x2V2>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_packs_epi16(value.0, value.0) })
    }
}
#[thermite_macros::inline_always]
impl CastRegister<super::half16::U16x2V2> for U8x2V2 {
    fn cast_from(value: Storage<super::half16::U16x2V2>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_shuffle_epi8(value.0, arch::_mm_narrow_word_to_byte_maskx_v2()) })
    }

    fn saturating_cast_from(value: Storage<super::half16::U16x2V2>) -> Storage<Self> {
        let clamped = unsafe { arch::_mm_min_epu16(value.0, arch::_mm_set1_epi16(0xFF)) };
        ReducedRegister::new(unsafe { arch::_mm_packus_epi16(clamped, clamped) })
    }
}

// --- x2 widen / narrow (I8x2V2 <-> I32x2V2, both reduced) ---
#[thermite_macros::inline_always]
impl CastRegister<I8x2V2> for super::half::I32x2V2 {
    fn cast_from(value: Storage<I8x2V2>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_cvtepi8_epi32(value.0) })
    }
}
#[thermite_macros::inline_always]
impl CastRegister<U8x2V2> for super::half::U32x2V2 {
    fn cast_from(value: Storage<U8x2V2>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_cvtepu8_epi32(value.0) })
    }
}
// Saturating composes the 32 -> 16 and 16 -> 8 packs, as at x4.
#[thermite_macros::inline_always]
impl CastRegister<super::half::I32x2V2> for I8x2V2 {
    fn cast_from(value: Storage<super::half::I32x2V2>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_shuffle_epi8(value.0, arch::_mm_narrow_dword_to_byte_maskx_v2()) })
    }

    fn saturating_cast_from(value: Storage<super::half::I32x2V2>) -> Storage<Self> {
        let words = <super::half16::I16x2V2 as CastRegister<super::half::I32x2V2>>::saturating_cast_from(value);
        <Self as CastRegister<super::half16::I16x2V2>>::saturating_cast_from(words)
    }
}
#[thermite_macros::inline_always]
impl CastRegister<super::half::U32x2V2> for U8x2V2 {
    fn cast_from(value: Storage<super::half::U32x2V2>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_shuffle_epi8(value.0, arch::_mm_narrow_dword_to_byte_maskx_v2()) })
    }

    fn saturating_cast_from(value: Storage<super::half::U32x2V2>) -> Storage<Self> {
        let words = <super::half16::U16x2V2 as CastRegister<super::half::U32x2V2>>::saturating_cast_from(value);
        <Self as CastRegister<super::half16::U16x2V2>>::saturating_cast_from(words)
    }
}

// ===========================================================================================
// Widen/narrow casts to 64-bit (CastRegister = numeric widen / `as`-style narrow).
//
//   widen 8 -> 64 via `cvtepi8_epi64`/`cvtepu8_epi64` (low 2 bytes -> 2x i64 per call).
//   narrow 64 -> 8 via `pshufb` gathering byte 0 of each i64 lane, then combining the array lanes.
//   x2:  I8x2V2 <-> I64x2V2 (native 2-lane).
//   x4:  I8x4V2 <-> ArrayRegister<I64x2V2, 2> (the v2 i64x4).
//   x8:  I8x8V2 <-> ArrayRegister<I64x2V2, 4> (the v2 i64x8).
//   x16: I8x16V2 <-> ArrayRegister<I64x2V2, 8> (the v2 i64x16).
// ===========================================================================================

// --- x2 widen / narrow (I8x2V2 <-> I64x2V2 native) ---
#[thermite_macros::inline_always]
impl CastRegister<I8x2V2> for super::I64x2V2 {
    fn cast_from(value: Storage<I8x2V2>) -> Storage<Self> {
        unsafe { arch::_mm_cvtepi8_epi64(value.0) }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<U8x2V2> for super::U64x2V2 {
    fn cast_from(value: Storage<U8x2V2>) -> Storage<Self> {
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
impl CastRegister<super::I64x2V2> for I8x2V2 {
    fn cast_from(value: Storage<super::I64x2V2>) -> Storage<Self> {
        ReducedRegister::new(unsafe { narrow_qword_to_byte(value) })
    }

    sat_clamp_narrow8!(super::I64x2V2, i64, i8);
}
#[thermite_macros::inline_always]
impl CastRegister<super::U64x2V2> for U8x2V2 {
    fn cast_from(value: Storage<super::U64x2V2>) -> Storage<Self> {
        ReducedRegister::new(unsafe { narrow_qword_to_byte(value) })
    }

    sat_clamp_narrow8!(super::U64x2V2, u64, u8);
}

// --- x4 widen i8 -> i64 (low 4 bytes -> two 2x i64 lanes) ---
#[thermite_macros::inline_always]
impl CastRegister<I8x4V2> for ArrayRegister<super::I64x2V2, 2> {
    fn cast_from(value: Storage<I8x4V2>) -> Storage<Self> {
        unsafe {
            ArrayRegister([
                arch::_mm_cvtepi8_epi64(value.0),
                arch::_mm_cvtepi8_epi64(arch::_mm_srli_si128(value.0, 2)),
            ])
        }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<U8x4V2> for ArrayRegister<super::U64x2V2, 2> {
    fn cast_from(value: Storage<U8x4V2>) -> Storage<Self> {
        unsafe {
            ArrayRegister([
                arch::_mm_cvtepu8_epi64(value.0),
                arch::_mm_cvtepu8_epi64(arch::_mm_srli_si128(value.0, 2)),
            ])
        }
    }
}

// --- x4 narrow i64 -> i8 (byte 0 of each of 4 lanes -> low 4 bytes) ---
#[thermite_macros::inline_always]
impl CastRegister<ArrayRegister<super::I64x2V2, 2>> for I8x4V2 {
    fn cast_from(value: Storage<ArrayRegister<super::I64x2V2, 2>>) -> Storage<Self> {
        unsafe {
            let mask = arch::_mm_narrow_qword_to_byte_maskx_v2();
            let lo = arch::_mm_shuffle_epi8(value.0[0], mask); // 2 bytes in low 16 bits
            let hi = arch::_mm_shuffle_epi8(value.0[1], mask);
            ReducedRegister::new(arch::_mm_unpacklo_epi16(lo, hi))
        }
    }

    sat_clamp_narrow8!(ArrayRegister<super::I64x2V2, 2>, i64, i8);
}
#[thermite_macros::inline_always]
impl CastRegister<ArrayRegister<super::U64x2V2, 2>> for U8x4V2 {
    fn cast_from(value: Storage<ArrayRegister<super::U64x2V2, 2>>) -> Storage<Self> {
        unsafe {
            let mask = arch::_mm_narrow_qword_to_byte_maskx_v2();
            let lo = arch::_mm_shuffle_epi8(value.0[0], mask);
            let hi = arch::_mm_shuffle_epi8(value.0[1], mask);
            ReducedRegister::new(arch::_mm_unpacklo_epi16(lo, hi))
        }
    }

    sat_clamp_narrow8!(ArrayRegister<super::U64x2V2, 2>, u64, u8);
}

// --- x8 widen i8 -> i64 (low 8 bytes -> four 2x i64 lanes) ---
#[thermite_macros::inline_always]
impl CastRegister<I8x8V2> for ArrayRegister<super::I64x2V2, 4> {
    fn cast_from(value: Storage<I8x8V2>) -> Storage<Self> {
        unsafe {
            ArrayRegister([
                arch::_mm_cvtepi8_epi64(value.0),
                arch::_mm_cvtepi8_epi64(arch::_mm_srli_si128(value.0, 2)),
                arch::_mm_cvtepi8_epi64(arch::_mm_srli_si128(value.0, 4)),
                arch::_mm_cvtepi8_epi64(arch::_mm_srli_si128(value.0, 6)),
            ])
        }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<U8x8V2> for ArrayRegister<super::U64x2V2, 4> {
    fn cast_from(value: Storage<U8x8V2>) -> Storage<Self> {
        unsafe {
            ArrayRegister([
                arch::_mm_cvtepu8_epi64(value.0),
                arch::_mm_cvtepu8_epi64(arch::_mm_srli_si128(value.0, 2)),
                arch::_mm_cvtepu8_epi64(arch::_mm_srli_si128(value.0, 4)),
                arch::_mm_cvtepu8_epi64(arch::_mm_srli_si128(value.0, 6)),
            ])
        }
    }
}

// --- x8 narrow i64 -> i8 (byte 0 of each of 8 lanes -> low 8 bytes) ---
#[thermite_macros::inline_always]
impl CastRegister<ArrayRegister<super::I64x2V2, 4>> for I8x8V2 {
    fn cast_from(value: Storage<ArrayRegister<super::I64x2V2, 4>>) -> Storage<Self> {
        unsafe { ReducedRegister::new(arch::_mm_cvt4epi64_epi8x_v2(value.0)) }
    }

    sat_clamp_narrow8!(ArrayRegister<super::I64x2V2, 4>, i64, i8);
}
#[thermite_macros::inline_always]
impl CastRegister<ArrayRegister<super::U64x2V2, 4>> for U8x8V2 {
    fn cast_from(value: Storage<ArrayRegister<super::U64x2V2, 4>>) -> Storage<Self> {
        unsafe { ReducedRegister::new(arch::_mm_cvt4epi64_epi8x_v2(value.0)) }
    }

    sat_clamp_narrow8!(ArrayRegister<super::U64x2V2, 4>, u64, u8);
}

// --- x16 widen i8 -> i64 (native 16 bytes -> ArrayRegister<I64x2V2, 8>) ---
#[thermite_macros::inline_always]
impl CastRegister<super::I8x16V2> for ArrayRegister<super::I64x2V2, 8> {
    fn cast_from(value: Storage<super::I8x16V2>) -> Storage<Self> {
        unsafe {
            ArrayRegister([
                arch::_mm_cvtepi8_epi64(value),
                arch::_mm_cvtepi8_epi64(arch::_mm_srli_si128(value, 2)),
                arch::_mm_cvtepi8_epi64(arch::_mm_srli_si128(value, 4)),
                arch::_mm_cvtepi8_epi64(arch::_mm_srli_si128(value, 6)),
                arch::_mm_cvtepi8_epi64(arch::_mm_srli_si128(value, 8)),
                arch::_mm_cvtepi8_epi64(arch::_mm_srli_si128(value, 10)),
                arch::_mm_cvtepi8_epi64(arch::_mm_srli_si128(value, 12)),
                arch::_mm_cvtepi8_epi64(arch::_mm_srli_si128(value, 14)),
            ])
        }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<super::U8x16V2> for ArrayRegister<super::U64x2V2, 8> {
    fn cast_from(value: Storage<super::U8x16V2>) -> Storage<Self> {
        unsafe {
            ArrayRegister([
                arch::_mm_cvtepu8_epi64(value),
                arch::_mm_cvtepu8_epi64(arch::_mm_srli_si128(value, 2)),
                arch::_mm_cvtepu8_epi64(arch::_mm_srli_si128(value, 4)),
                arch::_mm_cvtepu8_epi64(arch::_mm_srli_si128(value, 6)),
                arch::_mm_cvtepu8_epi64(arch::_mm_srli_si128(value, 8)),
                arch::_mm_cvtepu8_epi64(arch::_mm_srli_si128(value, 10)),
                arch::_mm_cvtepu8_epi64(arch::_mm_srli_si128(value, 12)),
                arch::_mm_cvtepu8_epi64(arch::_mm_srli_si128(value, 14)),
            ])
        }
    }
}

// ===========================================================================================
// 8-bit <-> f32 / f64 direct casts.
//
// There is no native i8->float instruction, so each body is a single inline intrinsic
// sequence routed through a 32-bit integer intermediate of the SAME lane count (where the
// hardware int<->float converts live):
//   widen  i8/u8 -> f32 = (int widen i8/u8 -> i32, exactly the 8->32 widen above) then
//                          (i32 -> f32 via `_mm_cvtepi32_ps`). Value-preserving / exact.
//   narrow f32   -> i8  = (f32 -> i32 truncating via `_mm_cvttps_epi32`) then the existing
//                          i32 -> byte narrow (`arch::_mm_narrow_dword_to_byte_maskx_v2()` pshufb / helpers).
//   f64 has half the lanes per native register, so the i32 intermediate fans out across two
//   `_mm_cvtepi32_pd` / `_mm_cvttpd_epi32` calls (mirroring f32x4 <-> ArrayRegister<F64x2,2>).
// Unsigned sources zero-extend to i32 (`_mm_cvtepu8_epi32`); the widened value is a positive
// i32 so the signed `_mm_cvtepi32_ps`/`_mm_cvtepi32_pd` convert is still exact. For the float
// -> unsigned narrow the low byte is identical signed or unsigned, so the signed narrow is reused.
// ===========================================================================================

// --- f64 fan-out helpers (i32 <-> f64 across the 2-lane native f64 register) ---

// Widen the low 4 i32 lanes of a __m128i into two F64x2 registers (4 f64).
// Narrow two F64x2 registers (4 f64) into the low 4 i32 lanes of a __m128i (truncating).
// --- x2 8 -> f32 / f64: widen the low bytes to i32, then the signed convert (exact for u8) ---
#[thermite_macros::inline_always]
impl CastRegister<I8x2V2> for super::half::F32x2V2 {
    fn cast_from(value: Storage<I8x2V2>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_cvtepi32_ps(arch::_mm_cvtepi8_epi32(value.0)) })
    }
}
#[thermite_macros::inline_always]
impl CastRegister<U8x2V2> for super::half::F32x2V2 {
    fn cast_from(value: Storage<U8x2V2>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_cvtepi32_ps(arch::_mm_cvtepu8_epi32(value.0)) })
    }
}
#[thermite_macros::inline_always]
impl CastRegister<I8x2V2> for super::F64x2V2 {
    fn cast_from(value: Storage<I8x2V2>) -> Storage<Self> {
        unsafe { arch::_mm_cvtepi32_pd(arch::_mm_cvtepi8_epi32(value.0)) }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<U8x2V2> for super::F64x2V2 {
    fn cast_from(value: Storage<U8x2V2>) -> Storage<Self> {
        unsafe { arch::_mm_cvtepi32_pd(arch::_mm_cvtepu8_epi32(value.0)) }
    }
}

// --- x4 8 <-> f32 (I8x4V2 reduced <-> F32x4V2 native) ---
#[thermite_macros::inline_always]
impl CastRegister<I8x4V2> for super::F32x4V2 {
    fn cast_from(value: Storage<I8x4V2>) -> Storage<Self> {
        unsafe { arch::_mm_cvtepi32_ps(arch::_mm_cvtepi8_epi32(value.0)) }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<U8x4V2> for super::F32x4V2 {
    fn cast_from(value: Storage<U8x4V2>) -> Storage<Self> {
        unsafe { arch::_mm_cvtepi32_ps(arch::_mm_cvtepu8_epi32(value.0)) }
    }
}

// --- x4 8 <-> f64 (I8x4V2 reduced <-> ArrayRegister<F64x2V2, 2>) ---
#[thermite_macros::inline_always]
impl CastRegister<I8x4V2> for ArrayRegister<super::F64x2V2, 2> {
    fn cast_from(value: Storage<I8x4V2>) -> Storage<Self> {
        ArrayRegister(unsafe { arch::_mm_cvtepi32_2pdx_v2(arch::_mm_cvtepi8_epi32(value.0)) })
    }
}
#[thermite_macros::inline_always]
impl CastRegister<U8x4V2> for ArrayRegister<super::F64x2V2, 2> {
    fn cast_from(value: Storage<U8x4V2>) -> Storage<Self> {
        ArrayRegister(unsafe { arch::_mm_cvtepi32_2pdx_v2(arch::_mm_cvtepu8_epi32(value.0)) })
    }
}

// --- x8 8 <-> f32 (I8x8V2 reduced <-> ArrayRegister<F32x4V2, 2>) ---
#[thermite_macros::inline_always]
impl CastRegister<I8x8V2> for ArrayRegister<super::F32x4V2, 2> {
    fn cast_from(value: Storage<I8x8V2>) -> Storage<Self> {
        unsafe {
            let lo = arch::_mm_cvtepi32_ps(arch::_mm_cvtepi8_epi32(value.0));
            let hi = arch::_mm_cvtepi32_ps(arch::_mm_cvtepi8_epi32(arch::_mm_srli_si128(value.0, 4)));
            ArrayRegister([lo, hi])
        }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<U8x8V2> for ArrayRegister<super::F32x4V2, 2> {
    fn cast_from(value: Storage<U8x8V2>) -> Storage<Self> {
        unsafe {
            let lo = arch::_mm_cvtepi32_ps(arch::_mm_cvtepu8_epi32(value.0));
            let hi = arch::_mm_cvtepi32_ps(arch::_mm_cvtepu8_epi32(arch::_mm_srli_si128(value.0, 4)));
            ArrayRegister([lo, hi])
        }
    }
}

// --- x8 8 <-> f64 (I8x8V2 reduced <-> ArrayRegister<F64x2V2, 4>) ---
#[thermite_macros::inline_always]
impl CastRegister<I8x8V2> for ArrayRegister<super::F64x2V2, 4> {
    fn cast_from(value: Storage<I8x8V2>) -> Storage<Self> {
        unsafe {
            let lo = arch::_mm_cvtepi32_2pdx_v2(arch::_mm_cvtepi8_epi32(value.0));
            let hi = arch::_mm_cvtepi32_2pdx_v2(arch::_mm_cvtepi8_epi32(arch::_mm_srli_si128(value.0, 4)));
            ArrayRegister([lo[0], lo[1], hi[0], hi[1]])
        }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<U8x8V2> for ArrayRegister<super::F64x2V2, 4> {
    fn cast_from(value: Storage<U8x8V2>) -> Storage<Self> {
        unsafe {
            let lo = arch::_mm_cvtepi32_2pdx_v2(arch::_mm_cvtepu8_epi32(value.0));
            let hi = arch::_mm_cvtepi32_2pdx_v2(arch::_mm_cvtepu8_epi32(arch::_mm_srli_si128(value.0, 4)));
            ArrayRegister([lo[0], lo[1], hi[0], hi[1]])
        }
    }
}

// --- x16 8 <-> f32 (I8x16V2 native <-> ArrayRegister<F32x4V2, 4>) ---
#[thermite_macros::inline_always]
impl CastRegister<super::I8x16V2> for ArrayRegister<super::F32x4V2, 4> {
    fn cast_from(value: Storage<super::I8x16V2>) -> Storage<Self> {
        unsafe {
            ArrayRegister([
                arch::_mm_cvtepi32_ps(arch::_mm_cvtepi8_epi32(value)),
                arch::_mm_cvtepi32_ps(arch::_mm_cvtepi8_epi32(arch::_mm_srli_si128(value, 4))),
                arch::_mm_cvtepi32_ps(arch::_mm_cvtepi8_epi32(arch::_mm_srli_si128(value, 8))),
                arch::_mm_cvtepi32_ps(arch::_mm_cvtepi8_epi32(arch::_mm_srli_si128(value, 12))),
            ])
        }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<super::U8x16V2> for ArrayRegister<super::F32x4V2, 4> {
    fn cast_from(value: Storage<super::U8x16V2>) -> Storage<Self> {
        unsafe {
            ArrayRegister([
                arch::_mm_cvtepi32_ps(arch::_mm_cvtepu8_epi32(value)),
                arch::_mm_cvtepi32_ps(arch::_mm_cvtepu8_epi32(arch::_mm_srli_si128(value, 4))),
                arch::_mm_cvtepi32_ps(arch::_mm_cvtepu8_epi32(arch::_mm_srli_si128(value, 8))),
                arch::_mm_cvtepi32_ps(arch::_mm_cvtepu8_epi32(arch::_mm_srli_si128(value, 12))),
            ])
        }
    }
}

// --- x16 8 <-> f64 (I8x16V2 native <-> ArrayRegister<F64x2V2, 8>) ---
#[thermite_macros::inline_always]
impl CastRegister<super::I8x16V2> for ArrayRegister<super::F64x2V2, 8> {
    fn cast_from(value: Storage<super::I8x16V2>) -> Storage<Self> {
        unsafe {
            let a = arch::_mm_cvtepi32_2pdx_v2(arch::_mm_cvtepi8_epi32(value));
            let b = arch::_mm_cvtepi32_2pdx_v2(arch::_mm_cvtepi8_epi32(arch::_mm_srli_si128(value, 4)));
            let c = arch::_mm_cvtepi32_2pdx_v2(arch::_mm_cvtepi8_epi32(arch::_mm_srli_si128(value, 8)));
            let d = arch::_mm_cvtepi32_2pdx_v2(arch::_mm_cvtepi8_epi32(arch::_mm_srli_si128(value, 12)));
            ArrayRegister([a[0], a[1], b[0], b[1], c[0], c[1], d[0], d[1]])
        }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<super::U8x16V2> for ArrayRegister<super::F64x2V2, 8> {
    fn cast_from(value: Storage<super::U8x16V2>) -> Storage<Self> {
        unsafe {
            let a = arch::_mm_cvtepi32_2pdx_v2(arch::_mm_cvtepu8_epi32(value));
            let b = arch::_mm_cvtepi32_2pdx_v2(arch::_mm_cvtepu8_epi32(arch::_mm_srli_si128(value, 4)));
            let c = arch::_mm_cvtepi32_2pdx_v2(arch::_mm_cvtepu8_epi32(arch::_mm_srli_si128(value, 8)));
            let d = arch::_mm_cvtepi32_2pdx_v2(arch::_mm_cvtepu8_epi32(arch::_mm_srli_si128(value, 12)));
            ArrayRegister([a[0], a[1], b[0], b[1], c[0], c[1], d[0], d[1]])
        }
    }
}

// The reduced registers are their own masks, so the x4<-x2 and x8<-x4 concats above already
// cover the mask side.

// ===========================================================================================
// Gather/scatter for the reduced 8-bit registers (indexed by the native 4-/8-lane index types)
// falls back to scalar. Same-type IndexableRegister comes from the inner register's blanket; add
// the cross-type index markers.
// ===========================================================================================

macro_rules! impl_indexable8 {
    // Each unsigned index type also brings its signed (offset) twin.
    ($idx:ty => $($ty:ty),* $(,)?) => {$(
        impl IndexableRegister<$idx> for $ty {}
        impl IndexableRegister<<$idx as crate::register::Register>::Signed> for $ty {}
    )*};
}

impl_indexable8!(<super::super::X86V2 as crate::simd::Simd>::u32x4 => I8x4V2, U8x4V2);
impl_indexable8!(<super::super::X86V2 as crate::simd::Simd>::u64x4 => I8x4V2, U8x4V2);
impl_indexable8!(<super::super::X86V2 as crate::simd::Simd>::u32x8 => I8x8V2, U8x8V2);
impl_indexable8!(<super::super::X86V2 as crate::simd::Simd>::u64x8 => I8x8V2, U8x8V2);
