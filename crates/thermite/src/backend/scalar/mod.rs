#![allow(clippy::useless_transmute, unnecessary_transmutes)]

use crate::{
    element::{ISize, USize},
    register::{ExtendRegister, Storage, array::ArrayRegister},
    simd::{NativeIsa, NativeSimd, Simd, Simd3},
};

cfg_if::cfg_if! {
    if #[cfg(all(feature = "spirv", target_arch = "spirv"))] {
        #[path = "spirv/mod.rs"]
        mod registers;
    } else {
        #[path = "cpu/mod.rs"]
        mod registers;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Scalar;

pub mod prelude {
    pub use super::Scalar;
    pub use super::aliases::*;
    pub use crate::prelude::*;
}

#[thermite_macros::inline_always]
impl NativeIsa for Scalar {
    type Registers = generic_array::typenum::U16;

    type Native32Width = generic_array::typenum::U1;
    type Native64Width = generic_array::typenum::U1;
    type Native16Width = generic_array::typenum::U1;
    type Native8Width = generic_array::typenum::U1;

    type NativeAlignment = ();

    // Prefetch is a memory hint, not a SIMD op: the scalar backend gets the host's
    // real instruction wherever one exists (x86, aarch64), not a no-op.
    const HAS_PREFETCH: bool = crate::backend::prefetch::HAS_PREFETCH;

    fn prefetch<const LOCALITY: u8, const WRITE: bool>(ptr: *const u8) {
        crate::backend::prefetch::prefetch::<LOCALITY, WRITE>(ptr);
    }

    #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse2"))]
    unsafe fn disable_denormals() -> Result<bool, crate::simd::UnsupportedError> {
        unsafe { Ok(crate::backend::x86::sse2::disable_denormals()) }
    }

    #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse2"))]
    #[allow(clippy::unit_arg)]
    unsafe fn enable_denormals() -> Result<(), crate::simd::UnsupportedError> {
        unsafe { Ok(crate::backend::x86::sse2::enable_denormals()) }
    }

    // FPCR covers scalar floating point too.
    #[cfg(target_arch = "aarch64")]
    unsafe fn disable_denormals() -> Result<bool, crate::simd::UnsupportedError> {
        unsafe { Ok(crate::backend::neon::arch::disable_denormals()) }
    }

    #[cfg(target_arch = "aarch64")]
    #[allow(clippy::unit_arg)]
    unsafe fn enable_denormals() -> Result<(), crate::simd::UnsupportedError> {
        unsafe { Ok(crate::backend::neon::arch::enable_denormals()) }
    }
}

impl NativeSimd for Scalar {
    type f32xN = f32;
    type i32xN = i32;
    type u32xN = u32;

    type f64xN = f64;
    type i64xN = i64;
    type u64xN = u64;

    type i16xN = i16;
    type u16xN = u16;

    type i8xN = i8;
    type u8xN = u8;
}

#[thermite_macros::simd_grid_impl]
impl Simd for Scalar {
    // Every multi-lane slot is an `ArrayRegister` over these.
    type f32x1 = f32;
    type i32x1 = i32;
    type u32x1 = u32;
    type f64x1 = f64;
    type i64x1 = i64;
    type u64x1 = u64;
}

// Same-width, different-lane-count reinterprets of the 16-byte scalar byte register, so
// it can be viewed as wider accumulator lanes (the SAD family). These are distinct
// `ArrayRegister` shapes rather than one shared intrinsic, so they transmute by value;
// the element-wise array bitcast only relates arrays of equal lane count.
impl_bit_casts_transmute! {
    ArrayRegister<u8, 16> as ArrayRegister<u16, 8>,
    ArrayRegister<u8, 16> as ArrayRegister<u32, 4>,
    ArrayRegister<u8, 16> as ArrayRegister<u64, 2>,
    // ... and the same-width pairs one and two element sizes up (the 2:1 and 4:1
    // array ratios already come from the generic impls in `register/array.rs`).
    ArrayRegister<u16, 8> as ArrayRegister<u64, 2>,
    ArrayRegister<u16, 2> as u32,
    ArrayRegister<u16, 4> as u64,
    ArrayRegister<u32, 2> as u64,
    // The 32-byte family.
    ArrayRegister<u8, 32> as ArrayRegister<u32, 8>,
    ArrayRegister<u8, 32> as ArrayRegister<u64, 4>,
}

impl_sad!(ArrayRegister<u8, 16> => (ArrayRegister<u16, 8>, ArrayRegister<u32, 4>, ArrayRegister<u64, 2>));
impl_sad!(ArrayRegister<u8, 32> => (ArrayRegister<u16, 16>, ArrayRegister<u32, 8>, ArrayRegister<u64, 4>));

// Sub-native byte ladder: lane-wise (see `impl_sad_scalar!`).
impl_sad_scalar! {
    ArrayRegister<u8, 8> => (ArrayRegister<u16, 4>, ArrayRegister<u32, 2>, u64),
    ArrayRegister<u8, 4> => (ArrayRegister<u16, 2>, u32, u64),
}

// Wider-element SAD. The scalar backend is the differential oracle, so every rung takes
// the plain lane-wise path rather than a reinterpret + SWAR cascade.
impl_sad_u16! {
    @scalar
    ArrayRegister<u16, 8> => (ArrayRegister<u32, 4>, ArrayRegister<u64, 2>),
    ArrayRegister<u16, 4> => (ArrayRegister<u32, 2>, u64),
}

impl_sad_u32! {
    @scalar
    ArrayRegister<u32, 4> => ArrayRegister<u64, 2>,
    ArrayRegister<u32, 2> => u64,
    ArrayRegister<u32, 8> => ArrayRegister<u64, 4>,
    ArrayRegister<u32, 16> => ArrayRegister<u64, 8>,
    ArrayRegister<u32, 32> => ArrayRegister<u64, 16>,
}

impl_sad_u16! {
    @scalar
    ArrayRegister<u16, 16> => (ArrayRegister<u32, 8>, ArrayRegister<u64, 4>),
    ArrayRegister<u16, 32> => (ArrayRegister<u32, 16>, ArrayRegister<u64, 8>),
}

// The scalar backend's `xN` slots are the bare 1-lane elements, so every grouping is
// partial there: one output lane summing the register's single value.
impl_sad_scalar!(u8 => (u16, u32, u64));

impl_sad_u16!(@scalar u16 => (u32, u64));
impl_sad_u32!(@scalar u32 => u64);

// Widening multiply. The oracle takes the lane-wise path on every rung. The 1-lane `xN`
// slots have no odd/high product, so that half is zero.
impl_widening_mul! {
    @lanes
    u8 => u16, i8 => i16, u16 => u32, i16 => i32, u32 => u64, i32 => i64,

    ArrayRegister<u8, 4> => ArrayRegister<u16, 2>,
    ArrayRegister<u8, 8> => ArrayRegister<u16, 4>,
    ArrayRegister<u8, 16> => ArrayRegister<u16, 8>,
    ArrayRegister<i8, 4> => ArrayRegister<i16, 2>,
    ArrayRegister<i8, 8> => ArrayRegister<i16, 4>,
    ArrayRegister<i8, 16> => ArrayRegister<i16, 8>,

    ArrayRegister<u16, 4> => ArrayRegister<u32, 2>,
    ArrayRegister<u16, 8> => ArrayRegister<u32, 4>,
    ArrayRegister<u16, 16> => ArrayRegister<u32, 8>,
    ArrayRegister<i16, 4> => ArrayRegister<i32, 2>,
    ArrayRegister<i16, 8> => ArrayRegister<i32, 4>,
    ArrayRegister<i16, 16> => ArrayRegister<i32, 8>,

    ArrayRegister<u32, 2> => u64,
    ArrayRegister<u32, 4> => ArrayRegister<u64, 2>,
    ArrayRegister<u32, 8> => ArrayRegister<u64, 4>,
    ArrayRegister<u32, 16> => ArrayRegister<u64, 8>,
    ArrayRegister<i32, 2> => i64,
    ArrayRegister<i32, 4> => ArrayRegister<i64, 2>,
    ArrayRegister<i32, 8> => ArrayRegister<i64, 4>,
    ArrayRegister<i32, 16> => ArrayRegister<i64, 8>,

    ArrayRegister<u8, 32> => ArrayRegister<u16, 16>,
    ArrayRegister<i8, 32> => ArrayRegister<i16, 16>,
    ArrayRegister<u16, 32> => ArrayRegister<u32, 16>,
    ArrayRegister<i16, 32> => ArrayRegister<i32, 16>,
    ArrayRegister<u32, 32> => ArrayRegister<u64, 16>,
    ArrayRegister<i32, 32> => ArrayRegister<i64, 16>,
}

// Dot-accumulate: the oracle takes the `i128` lane loop on every rung.
impl_dot_add! {
    @lanes
    u8, i8 => u32, i32;
    ArrayRegister<u8, 4>, ArrayRegister<i8, 4> => u32, i32;
    ArrayRegister<u8, 8>, ArrayRegister<i8, 8> => ArrayRegister<u32, 2>, ArrayRegister<i32, 2>;
    ArrayRegister<u8, 16>, ArrayRegister<i8, 16> => ArrayRegister<u32, 4>, ArrayRegister<i32, 4>;

    u16, i16 => u32, i32;
    ArrayRegister<u16, 2>, ArrayRegister<i16, 2> => u32, i32;
    ArrayRegister<u16, 4>, ArrayRegister<i16, 4> => ArrayRegister<u32, 2>, ArrayRegister<i32, 2>;
    ArrayRegister<u16, 8>, ArrayRegister<i16, 8> => ArrayRegister<u32, 4>, ArrayRegister<i32, 4>;
    ArrayRegister<u16, 16>, ArrayRegister<i16, 16> => ArrayRegister<u32, 8>, ArrayRegister<i32, 8>;

    u16, i16 => u64, i64;
    ArrayRegister<u16, 4>, ArrayRegister<i16, 4> => u64, i64;
    ArrayRegister<u16, 8>, ArrayRegister<i16, 8> => ArrayRegister<u64, 2>, ArrayRegister<i64, 2>;
    ArrayRegister<u16, 16>, ArrayRegister<i16, 16> => ArrayRegister<u64, 4>, ArrayRegister<i64, 4>;

    u32, i32 => u64, i64;
    ArrayRegister<u32, 2>, ArrayRegister<i32, 2> => u64, i64;
    ArrayRegister<u32, 4>, ArrayRegister<i32, 4> => ArrayRegister<u64, 2>, ArrayRegister<i64, 2>;
    ArrayRegister<u32, 8>, ArrayRegister<i32, 8> => ArrayRegister<u64, 4>, ArrayRegister<i64, 4>;
    ArrayRegister<u32, 16>, ArrayRegister<i32, 16> => ArrayRegister<u64, 8>, ArrayRegister<i64, 8>;

    ArrayRegister<u8, 32>, ArrayRegister<i8, 32> => ArrayRegister<u32, 8>, ArrayRegister<i32, 8>;
    ArrayRegister<u16, 32>, ArrayRegister<i16, 32> => ArrayRegister<u32, 16>, ArrayRegister<i32, 16>;
    ArrayRegister<u16, 32>, ArrayRegister<i16, 32> => ArrayRegister<u64, 8>, ArrayRegister<i64, 8>;
    ArrayRegister<u32, 32>, ArrayRegister<i32, 32> => ArrayRegister<u64, 16>, ArrayRegister<i64, 16>;
}

impl Simd3 for Scalar {
    type usizex3 = ArrayRegister<USize, 3>;
    type isizex3 = ArrayRegister<ISize, 3>;

    type f32x3 = ArrayRegister<f32, 3>;
    type i32x3 = ArrayRegister<i32, 3>;
    type u32x3 = ArrayRegister<u32, 3>;

    type f64x3 = ArrayRegister<f64, 3>;
    type i64x3 = ArrayRegister<i64, 3>;
    type u64x3 = ArrayRegister<u64, 3>;
}

decl_aliases!(Scalar);
pub use self::aliases::*;

macro_rules! impl_extends {
    ($($ty:ty),* $(,)?) => {$( impl ExtendRegister<$ty> for $ty {
        #[inline(always)]
        fn extend(value: Storage<$ty>) -> Storage<Self> {
            value
        }

        #[inline(always)]
        fn narrow(value: Storage<Self>) -> Storage<$ty> {
            value
        }
    })*};
}

impl_extends!(f32, i32, u32, f64, i64, u64, i8, i16, u8, u16);

impl_has_isa!(Scalar: f32, f64, i8, i16, i32, i64, u8, u16, u32, u64, bool);

impl_newregister!(f32, i32, u32, f64, i64, u64);

impl_newregister!(u8, u16, i8, i16); // extra integers

// The bare 1-lane `xN` registers are each one partial block.
impl_block_register_single!(@partial f32, f64, i8, i16, i32, i64, u8, u16, u32, u64);

// Arrays of bare scalars cannot take their blocks from the inner register (a
// partial block), so the 16-byte block is named directly: one block at
// exactly 16 bytes, `N / B` blocks of `ArrayRegister<E, B>` above that.
// Arrays under 16 bytes have no block structure, matching the `ReducedRegister`
// slots of the SIMD backends.
impl_block_register_single!(
    ArrayRegister<f32, 4>, ArrayRegister<i32, 4>, ArrayRegister<u32, 4>,
    ArrayRegister<f64, 2>, ArrayRegister<i64, 2>, ArrayRegister<u64, 2>,
    ArrayRegister<i16, 8>, ArrayRegister<u16, 8>,
    ArrayRegister<i8, 16>, ArrayRegister<u8, 16>,
);

// The block moves reinterpret the whole array by value: the slice-based
// defaults borrow the register, which pins it to a stack copy.
macro_rules! impl_block_register_scalar_array {
    ($($e:ty: $b:literal => [$($n:literal),*]);* $(;)?) => {$($(
        impl crate::register::BlockRegister for ArrayRegister<$e, $n> {
            type Block = ArrayRegister<$e, $b>;
            type Blocks = generic_array::typenum::U<{ $n / $b }>;

            #[inline(always)]
            fn extract_block<const K: usize>(value: Self) -> ArrayRegister<$e, $b> {
                // SAFETY: same size and element layout.
                let blocks: [ArrayRegister<$e, $b>; $n / $b] = unsafe { core::mem::transmute(value) };
                blocks[K % ($n / $b)]
            }

            #[inline(always)]
            fn insert_block<const K: usize>(value: Self, block: ArrayRegister<$e, $b>) -> Self {
                // SAFETY: same size and element layout.
                let mut blocks: [ArrayRegister<$e, $b>; $n / $b] = unsafe { core::mem::transmute(value) };
                blocks[K % ($n / $b)] = block;
                unsafe { core::mem::transmute(blocks) }
            }

            #[inline(always)]
            fn broadcast_block(block: ArrayRegister<$e, $b>) -> Self {
                // SAFETY: same size and element layout.
                unsafe { core::mem::transmute([block; $n / $b]) }
            }

            #[inline(always)]
            fn to_blocks(value: Self) -> generic_array::GenericArray<ArrayRegister<$e, $b>, Self::Blocks> {
                // SAFETY: same size and element layout.
                unsafe { core::mem::transmute(value) }
            }

            #[inline(always)]
            fn from_blocks(blocks: generic_array::GenericArray<ArrayRegister<$e, $b>, Self::Blocks>) -> Self {
                // SAFETY: same size and element layout.
                unsafe { core::mem::transmute(blocks) }
            }
        }

        impl crate::register::FullBlockRegister for ArrayRegister<$e, $n> {}
    )*)*};
}

impl_block_register_scalar_array! {
    f32: 4 => [8, 16, 32];
    i32: 4 => [8, 16, 32];
    u32: 4 => [8, 16, 32];
    f64: 2 => [4, 8, 16, 32];
    i64: 2 => [4, 8, 16, 32];
    u64: 2 => [4, 8, 16, 32];
    i16: 8 => [16, 32];
    u16: 8 => [16, 32];
    i8: 16 => [32];
    u8: 16 => [32];
}
