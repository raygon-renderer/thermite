//! 2-lane 8/16-bit registers for x86-v4: the low two lanes of the 128-bit word/byte
//! registers, plus the concat/extend/cast glue the `ReducedRegister` blankets cannot
//! derive. Every widen is one `vpmov{s,z}x` and every narrow one `vpmov*`
//! (`vpmovs*`/`vpmovus*` for the saturating forms).
//!
//! The reduced masks (`ReducedRegister<KMask8, U6>` / `ReducedRegister<KMask16, U14>`)
//! are distinct types from the registers, so the mask side of the ladder (`bool` at the
//! bottom, the x4 opmask halves above) is written out here. Upper bits of a reduced
//! mask are don't-cares, so every read scrubs to the low two bits.

use generic_array::typenum::{U6, U14};

use super::arch;
use super::half8::{I8x4V4, KMask4Of16, U8x4V4};
use super::half16::{I16x4V4, KMask4Of8, U16x4V4};
use super::kmask::{KMask8, KMask16};

use crate::register::{CastRegister, ConcatRegister, ExtendRegister, IndexableRegister, Storage, reduced::ReducedRegister};

/// 2-lane signed 16-bit register, backed by the low 2 lanes of a 128-bit `I16x8V4`.
pub type I16x2V4 = ReducedRegister<super::I16x8V4, U6>;
/// 2-lane unsigned 16-bit register, backed by the low 2 lanes of a 128-bit `U16x8V4`.
pub type U16x2V4 = ReducedRegister<super::U16x8V4, U6>;
/// 2-lane signed 8-bit register, backed by the low 2 lanes of a 128-bit `I8x16V4`.
pub type I8x2V4 = ReducedRegister<super::I8x16V4, U14>;
/// 2-lane unsigned 8-bit register, backed by the low 2 lanes of a 128-bit `U8x16V4`.
pub type U8x2V4 = ReducedRegister<super::U8x16V4, U14>;
/// The opmask of the 2-lane 16-bit rungs: the low two bits of a `KMask8`.
pub type KMask2Of8 = ReducedRegister<KMask8, U6>;
/// The opmask of the 2-lane byte rungs: the low two bits of a `KMask16`.
pub type KMask2Of16 = ReducedRegister<KMask16, U14>;

// ===========================================================================================
// Mask ladder: bool pairs -> x2 opmask -> x4 opmask.
// ===========================================================================================

macro_rules! impl_mask_x2 {
    ($($x2:ty, $x4:ty, $bits:ty;)*) => {$(
        #[thermite_macros::inline_always]
        impl ConcatRegister<bool> for $x2 {
            fn concat(lo: Storage<bool>, hi: Storage<bool>) -> Storage<Self> {
                ReducedRegister::new((lo as $bits) | ((hi as $bits) << 1))
            }

            fn split(value: Storage<Self>) -> (Storage<bool>, Storage<bool>) {
                (value.0 & 0b01 != 0, value.0 & 0b10 != 0)
            }
        }

        #[thermite_macros::inline_always]
        impl ExtendRegister<bool> for $x2 {
            fn extend(value: Storage<bool>) -> Storage<Self> {
                ReducedRegister::new(value as $bits)
            }

            fn narrow(value: Storage<Self>) -> Storage<bool> {
                value.0 & 0b01 != 0
            }
        }

        #[thermite_macros::inline_always]
        impl ConcatRegister<$x2> for $x4 {
            fn concat(lo: Storage<$x2>, hi: Storage<$x2>) -> Storage<Self> {
                ReducedRegister::new((lo.0 & 0b11) | ((hi.0 & 0b11) << 2))
            }

            fn split(value: Storage<Self>) -> (Storage<$x2>, Storage<$x2>) {
                (ReducedRegister::new(value.0 & 0b11), ReducedRegister::new((value.0 >> 2) & 0b11))
            }
        }

        #[thermite_macros::inline_always]
        impl ExtendRegister<$x2> for $x4 {
            fn extend(value: Storage<$x2>) -> Storage<Self> {
                ReducedRegister::new(value.0 & 0b11)
            }
            fn extend_unspecified(value: Storage<$x2>) -> Storage<Self> {
                ReducedRegister::new(value.0)
            }

            fn narrow(value: Storage<Self>) -> Storage<$x2> {
                ReducedRegister::new(value.0 & 0b11)
            }
        }
    )*};
}

impl_mask_x2! {
    KMask2Of8, KMask4Of8, u8;
    KMask2Of16, KMask4Of16, u16;
}

// ===========================================================================================
// x2 <- two scalars (one `movd` each way). Extend-from-scalar is the reduced.rs blanket.
// ===========================================================================================

macro_rules! impl_concat_x2_from_scalar {
    ($($reg:ty, $elem:ty, $uns:ty, $shift:literal;)*) => {$(
        #[thermite_macros::inline_always]
        impl ConcatRegister<$elem> for $reg {
            fn concat(lo: Storage<$elem>, hi: Storage<$elem>) -> Storage<Self> {
                ReducedRegister::new(unsafe {
                    arch::_mm_cvtsi32_si128((lo as $uns as i32) | ((hi as $uns as i32) << $shift))
                })
            }

            fn split(value: Storage<Self>) -> (Storage<$elem>, Storage<$elem>) {
                let w = unsafe { arch::_mm_cvtsi128_si32(value.0) };
                (w as $elem, (w >> $shift) as $elem)
            }
        }
    )*};
}

impl_concat_x2_from_scalar! {
    I16x2V4, i16, u16, 16;
    U16x2V4, u16, u16, 16;
    I8x2V4, i8, u8, 8;
    U8x2V4, u8, u8, 8;
}

// ===========================================================================================
// x4 <- x2 (both reduced over the same native register).
// ===========================================================================================

macro_rules! impl_concat_x4_from_x2 {
    ($($x4:ty, $x2:ty => $unpack:ident, $shift:literal, $maskz:ident;)*) => {$(
        #[thermite_macros::inline_always]
        impl ExtendRegister<$x2> for $x4 {
            fn extend(value: Storage<$x2>) -> Storage<Self> {
                // x4's lanes 2..4 must read as zero, and x2's dead lanes may not be.
                ReducedRegister::new(unsafe { arch::$maskz(0b11, value.0) })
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
                ReducedRegister::new(unsafe { arch::$unpack(lo.0, hi.0) })
            }

            fn split(value: Storage<Self>) -> (Storage<$x2>, Storage<$x2>) {
                (
                    ReducedRegister::new(value.0),
                    ReducedRegister::new(unsafe { arch::_mm_bsrli_si128::<$shift>(value.0) }),
                )
            }
        }
    )*};
}

impl_concat_x4_from_x2! {
    I16x4V4, I16x2V4 => _mm_unpacklo_epi32, 4, _mm_maskz_mov_epi16;
    U16x4V4, U16x2V4 => _mm_unpacklo_epi32, 4, _mm_maskz_mov_epi16;
    I8x4V4, I8x2V4 => _mm_unpacklo_epi16, 2, _mm_maskz_mov_epi8;
    U8x4V4, U8x2V4 => _mm_unpacklo_epi16, 2, _mm_maskz_mov_epi8;
}

// ===========================================================================================
// Integer casts. The widens read the low lanes, the narrows write them. Dead lanes carry
// whatever the source's dead lanes produce, which a reduced register ignores.
// ===========================================================================================

macro_rules! impl_cast_x2 {
    // Wide side is a 2-lane reduced register.
    (@reduced $($narrow:ty, $wide:ty => $widen:ident, $trunc:ident, $sat:ident;)*) => {$(
        #[thermite_macros::inline_always]
        impl CastRegister<$narrow> for $wide {
            fn cast_from(value: Storage<$narrow>) -> Storage<Self> {
                ReducedRegister::new(unsafe { arch::$widen(value.0) })
            }
        }

        #[thermite_macros::inline_always]
        impl CastRegister<$wide> for $narrow {
            fn cast_from(value: Storage<$wide>) -> Storage<Self> {
                ReducedRegister::new(unsafe { arch::$trunc(value.0) })
            }

            fn saturating_cast_from(value: Storage<$wide>) -> Storage<Self> {
                ReducedRegister::new(unsafe { arch::$sat(value.0) })
            }
        }
    )*};
    // Wide side is the native 128-bit 64-bit register.
    (@native $($narrow:ty, $wide:ty => $widen:ident, $trunc:ident, $sat:ident;)*) => {$(
        #[thermite_macros::inline_always]
        impl CastRegister<$narrow> for $wide {
            fn cast_from(value: Storage<$narrow>) -> Storage<Self> {
                unsafe { arch::$widen(value.0) }
            }
        }

        #[thermite_macros::inline_always]
        impl CastRegister<$wide> for $narrow {
            fn cast_from(value: Storage<$wide>) -> Storage<Self> {
                ReducedRegister::new(unsafe { arch::$trunc(value) })
            }

            fn saturating_cast_from(value: Storage<$wide>) -> Storage<Self> {
                ReducedRegister::new(unsafe { arch::$sat(value) })
            }
        }
    )*};
}

impl_cast_x2! {
    @reduced
    I8x2V4, I16x2V4 => _mm_cvtepi8_epi16, _mm_cvtepi16_epi8, _mm_cvtsepi16_epi8;
    U8x2V4, U16x2V4 => _mm_cvtepu8_epi16, _mm_cvtepi16_epi8, _mm_cvtusepi16_epi8;
    I16x2V4, super::I32x2V4 => _mm_cvtepi16_epi32, _mm_cvtepi32_epi16, _mm_cvtsepi32_epi16;
    U16x2V4, super::U32x2V4 => _mm_cvtepu16_epi32, _mm_cvtepi32_epi16, _mm_cvtusepi32_epi16;
    I8x2V4, super::I32x2V4 => _mm_cvtepi8_epi32, _mm_cvtepi32_epi8, _mm_cvtsepi32_epi8;
    U8x2V4, super::U32x2V4 => _mm_cvtepu8_epi32, _mm_cvtepi32_epi8, _mm_cvtusepi32_epi8;
}

impl_cast_x2! {
    @native
    I16x2V4, super::I64x2V4 => _mm_cvtepi16_epi64, _mm_cvtepi64_epi16, _mm_cvtsepi64_epi16;
    U16x2V4, super::U64x2V4 => _mm_cvtepu16_epi64, _mm_cvtepi64_epi16, _mm_cvtusepi64_epi16;
    I8x2V4, super::I64x2V4 => _mm_cvtepi8_epi64, _mm_cvtepi64_epi8, _mm_cvtsepi64_epi8;
    U8x2V4, super::U64x2V4 => _mm_cvtepu8_epi64, _mm_cvtepi64_epi8, _mm_cvtusepi64_epi8;
}

// --- 8/16 -> f32 / f64 widens: the exact widen to 32 bits, then the native convert.
// Float -> 8/16 narrows are the `impl_cast_via!` rows in `registers/mod.rs`.
impl_cast_from_via! {
    I16x2V4 as super::F32x2V4 => via super::I32x2V4,
    U16x2V4 as super::F32x2V4 => via super::U32x2V4,
    I16x2V4 as super::F64x2V4 => via super::I32x2V4,
    U16x2V4 as super::F64x2V4 => via super::U32x2V4,
    I8x2V4 as super::F32x2V4 => via super::I32x2V4,
    U8x2V4 as super::F32x2V4 => via super::U32x2V4,
    I8x2V4 as super::F64x2V4 => via super::I32x2V4,
    U8x2V4 as super::F64x2V4 => via super::U32x2V4,
}

// --- gather/scatter index markers (no 8/16-bit gather, lane-wise defaults) ---
macro_rules! impl_indexable_x2 {
    ($($ty:ty),* $(,)?) => {$(
        impl IndexableRegister<super::U32x2V4> for $ty {}
        impl IndexableRegister<super::I32x2V4> for $ty {}
        impl IndexableRegister<super::U64x2V4> for $ty {}
        impl IndexableRegister<super::I64x2V4> for $ty {}
    )*};
}

impl_indexable_x2!(I16x2V4, U16x2V4, I8x2V4, U8x2V4);
