//! Reduced (sub-native-width) 4-lane 16-bit registers for x86-v4 and the concat/cast glue
//! bridging them, the native 128-bit `I16x8V4`/`U16x8V4`, and the 32/64-bit registers
//! they widen into. The 2-lane rung and its x4 concat live in [`half2`](super::half2).
//! Every narrow is a single `vpmov{d,q}w` (`vpmovs*`/`vpmovus*` for the saturating
//! forms) and every widen a single `vpmov{s,z}x`.
//!
//! The reduced register's mask is `ReducedRegister<KMask8, U4>`: a distinct type from
//! the register, so the mask side of the ladder up to `KMask8` is written out here.

use generic_array::typenum::U4;

use super::arch;
use super::kmask::KMask8;

use crate::register::{
    CastRegister, ConcatRegister, IndexableRegister, Storage, array::ArrayRegister, reduced::ReducedRegister,
};

/// 4-lane signed 16-bit register, backed by the low 4 lanes of a 128-bit `I16x8V4`.
pub type I16x4V4 = ReducedRegister<super::I16x8V4, U4>;
/// 4-lane unsigned 16-bit register, backed by the low 4 lanes of a 128-bit `U16x8V4`.
pub type U16x4V4 = ReducedRegister<super::U16x8V4, U4>;
/// The opmask of the 4-lane 16-bit rungs: the low four bits of a `KMask8`.
pub type KMask4Of8 = ReducedRegister<KMask8, U4>;

// --- x8 <- x4 (two 4-lane reduced halves into the native 8-lane register) ---
// `ExtendRegister<I16x4V4> for I16x8V4` is the `register/reduced.rs` blanket.

#[thermite_macros::inline_always]
impl ConcatRegister<I16x4V4> for super::I16x8V4 {
    fn concat(lo: Storage<I16x4V4>, hi: Storage<I16x4V4>) -> Storage<Self> {
        unsafe { arch::_mm_unpacklo_epi64(lo.0, hi.0) }
    }

    fn split(value: Storage<Self>) -> (Storage<I16x4V4>, Storage<I16x4V4>) {
        (
            ReducedRegister::new(value),
            ReducedRegister::new(unsafe { arch::_mm_unpackhi_epi64(value, value) }),
        )
    }
}

#[thermite_macros::inline_always]
impl ConcatRegister<U16x4V4> for super::U16x8V4 {
    fn concat(lo: Storage<U16x4V4>, hi: Storage<U16x4V4>) -> Storage<Self> {
        unsafe { arch::_mm_unpacklo_epi64(lo.0, hi.0) }
    }

    fn split(value: Storage<Self>) -> (Storage<U16x4V4>, Storage<U16x4V4>) {
        (
            ReducedRegister::new(value),
            ReducedRegister::new(unsafe { arch::_mm_unpackhi_epi64(value, value) }),
        )
    }
}

// --- mask side of the ladder ---
// The reduced mask's upper bits are don't-cares (`not` sets them), so every read scrubs.

// `ExtendRegister<KMask4Of8> for KMask8` is the reduced.rs blanket.
#[thermite_macros::inline_always]
impl ConcatRegister<KMask4Of8> for KMask8 {
    fn concat(lo: Storage<KMask4Of8>, hi: Storage<KMask4Of8>) -> Storage<Self> {
        (lo.0 & 0x0F) | ((hi.0 & 0x0F) << 4)
    }

    fn split(value: Storage<Self>) -> (Storage<KMask4Of8>, Storage<KMask4Of8>) {
        (ReducedRegister::new(value & 0x0F), ReducedRegister::new(value >> 4))
    }
}

// --- 16 <-> 32 ---
// x4: I16x4V4 <-> I32x4V4 (native). x2 lives in `half2.rs`.

#[thermite_macros::inline_always]
impl CastRegister<I16x4V4> for super::I32x4V4 {
    fn cast_from(value: Storage<I16x4V4>) -> Storage<Self> {
        unsafe { arch::_mm_cvtepi16_epi32(value.0) }
    }
}

#[thermite_macros::inline_always]
impl CastRegister<U16x4V4> for super::U32x4V4 {
    fn cast_from(value: Storage<U16x4V4>) -> Storage<Self> {
        unsafe { arch::_mm_cvtepu16_epi32(value.0) }
    }
}

#[thermite_macros::inline_always]
impl CastRegister<super::I32x4V4> for I16x4V4 {
    fn cast_from(value: Storage<super::I32x4V4>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_cvtepi32_epi16(value) })
    }

    fn saturating_cast_from(value: Storage<super::I32x4V4>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_cvtsepi32_epi16(value) })
    }
}

#[thermite_macros::inline_always]
impl CastRegister<super::U32x4V4> for U16x4V4 {
    fn cast_from(value: Storage<super::U32x4V4>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_cvtepi32_epi16(value) })
    }

    fn saturating_cast_from(value: Storage<super::U32x4V4>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm_cvtusepi32_epi16(value) })
    }
}

// --- 16 <-> 64 ---
// x4: I16x4V4 <-> I64x4V4. (x2 lives in `half2.rs`, x8/x16 in `i16x8.rs` / `i16x16.rs`.)

#[thermite_macros::inline_always]
impl CastRegister<I16x4V4> for super::I64x4V4 {
    fn cast_from(value: Storage<I16x4V4>) -> Storage<Self> {
        unsafe { arch::_mm256_cvtepi16_epi64(value.0) }
    }
}

#[thermite_macros::inline_always]
impl CastRegister<U16x4V4> for super::U64x4V4 {
    fn cast_from(value: Storage<U16x4V4>) -> Storage<Self> {
        unsafe { arch::_mm256_cvtepu16_epi64(value.0) }
    }
}

#[thermite_macros::inline_always]
impl CastRegister<super::I64x4V4> for I16x4V4 {
    fn cast_from(value: Storage<super::I64x4V4>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm256_cvtepi64_epi16(value) })
    }

    fn saturating_cast_from(value: Storage<super::I64x4V4>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm256_cvtsepi64_epi16(value) })
    }
}

#[thermite_macros::inline_always]
impl CastRegister<super::U64x4V4> for U16x4V4 {
    fn cast_from(value: Storage<super::U64x4V4>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm256_cvtepi64_epi16(value) })
    }

    fn saturating_cast_from(value: Storage<super::U64x4V4>) -> Storage<Self> {
        ReducedRegister::new(unsafe { arch::_mm256_cvtusepi64_epi16(value) })
    }
}

// --- 16 -> f32 / f64 widens: the 16 -> 32 widen above, then the native int -> float
// convert (exact: every i16/u16 fits an i32/u32). The float -> 16 narrows come from
// `impl_float_cast_matrix!` in `registers/mod.rs` (float -> i32/i64, then the vpmov narrow).
impl_cast_from_via! {
    I16x4V4 as super::F32x4V4 => via super::I32x4V4,
    U16x4V4 as super::F32x4V4 => via super::U32x4V4,
    I16x4V4 as super::F64x4V4 => via super::I32x4V4,
    U16x4V4 as super::F64x4V4 => via super::U32x4V4,
    super::I16x8V4 as super::F32x8V4 => via super::I32x8V4,
    super::U16x8V4 as super::F32x8V4 => via super::U32x8V4,
    super::I16x8V4 as super::F64x8V4 => via super::I32x8V4,
    super::U16x8V4 as super::F64x8V4 => via super::U32x8V4,
    super::I16x16V4 as super::F32x16V4 => via super::I32x16V4,
    super::U16x16V4 as super::F32x16V4 => via super::U32x16V4,
    super::I16x16V4 as ArrayRegister<super::F64x8V4, 2> => via super::I32x16V4,
    super::U16x16V4 as ArrayRegister<super::F64x8V4, 2> => via super::U32x16V4,
}

// --- gather/scatter index markers (no 16-bit gather, lane-wise defaults) ---
impl IndexableRegister<super::U32x4V4> for I16x4V4 {}
impl IndexableRegister<super::U32x4V4> for U16x4V4 {}
impl IndexableRegister<super::U64x4V4> for I16x4V4 {}
impl IndexableRegister<super::U64x4V4> for U16x4V4 {}
impl IndexableRegister<super::I32x4V4> for I16x4V4 {}
impl IndexableRegister<super::I32x4V4> for U16x4V4 {}
impl IndexableRegister<super::I64x4V4> for I16x4V4 {}
impl IndexableRegister<super::I64x4V4> for U16x4V4 {}
