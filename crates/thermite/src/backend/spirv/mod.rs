pub mod arch;
pub mod registers;

use crate::{
    isa::InstructionSet,
    element::{ISize, USize},
    register::array::ArrayRegister,
    simd::{HasIsa, NativeIsa, NativeSimd, Simd},
};

/// The SPIRV backend. Each shader invocation is a single lane (SIMT model),
/// so the "native" width is 1 for all element types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SPIRV;

unsafe impl HasIsa for SPIRV {
    type Native = Self;

    const ISA: InstructionSet = InstructionSet::SPIRV;
}

impl NativeIsa for SPIRV {
    // One register per invocation in the SIMT model
    type Registers = generic_array::typenum::U1;
    type Native32Width = generic_array::typenum::U1;
    type Native64Width = generic_array::typenum::U1;
    type NativeAlignment = (); // no alignment requirement for scalar SPIRV
}

impl NativeSimd for SPIRV {
    type f32xN = f32;
    type i32xN = i32;
    type u32xN = u32;

    type f64xN = f64;
    type i64xN = i64;
    type u64xN = u64;
}

// Every slot is per-invocation scalar in the SIMT model, so the table is the
// scalar backend's: bare elements at one lane, `ArrayRegister` above.
#[thermite_macros::simd_grid_impl]
impl Simd for SPIRV {
    type usizex2 = ArrayRegister<USize, 2>;
    type usizex4 = ArrayRegister<USize, 4>;
    type usizex8 = ArrayRegister<USize, 8>;
    type usizex16 = ArrayRegister<USize, 16>;

    type isizex2 = ArrayRegister<ISize, 2>;
    type isizex4 = ArrayRegister<ISize, 4>;
    type isizex8 = ArrayRegister<ISize, 8>;
    type isizex16 = ArrayRegister<ISize, 16>;

    type f32x1 = f32;
    type i32x1 = i32;
    type u32x1 = u32;
    type f64x1 = f64;
    type i64x1 = i64;
    type u64x1 = u64;

    type f32x2 = ArrayRegister<f32, 2>;
    type i32x2 = ArrayRegister<i32, 2>;
    type u32x2 = ArrayRegister<u32, 2>;

    type f32x4 = ArrayRegister<f32, 4>;
    type i32x4 = ArrayRegister<i32, 4>;
    type u32x4 = ArrayRegister<u32, 4>;

    type f32x8 = ArrayRegister<f32, 8>;
    type i32x8 = ArrayRegister<i32, 8>;
    type u32x8 = ArrayRegister<u32, 8>;

    type f64x2 = ArrayRegister<f64, 2>;
    type i64x2 = ArrayRegister<i64, 2>;
    type u64x2 = ArrayRegister<u64, 2>;

    type f64x4 = ArrayRegister<f64, 4>;
    type i64x4 = ArrayRegister<i64, 4>;
    type u64x4 = ArrayRegister<u64, 4>;

    type f64x8 = ArrayRegister<f64, 8>;
    type i64x8 = ArrayRegister<i64, 8>;
    type u64x8 = ArrayRegister<u64, 8>;

    type f32x16 = ArrayRegister<f32, 16>;
    type i32x16 = ArrayRegister<i32, 16>;
    type u32x16 = ArrayRegister<u32, 16>;

    type f64x16 = ArrayRegister<f64, 16>;
    type i64x16 = ArrayRegister<i64, 16>;
    type u64x16 = ArrayRegister<u64, 16>;

    type i16x2 = ArrayRegister<i16, 2>;
    type u16x2 = ArrayRegister<u16, 2>;
    type i16x4 = ArrayRegister<i16, 4>;
    type u16x4 = ArrayRegister<u16, 4>;
    type i16x8 = ArrayRegister<i16, 8>;
    type u16x8 = ArrayRegister<u16, 8>;
    type i16x16 = ArrayRegister<i16, 16>;
    type u16x16 = ArrayRegister<u16, 16>;

    type i8x16 = ArrayRegister<i8, 16>;
    type u8x16 = ArrayRegister<u8, 16>;

    type i8x2 = ArrayRegister<i8, 2>;
    type u8x2 = ArrayRegister<u8, 2>;
    type i8x4 = ArrayRegister<i8, 4>;
    type u8x4 = ArrayRegister<u8, 4>;
    type i8x8 = ArrayRegister<i8, 8>;
    type u8x8 = ArrayRegister<u8, 8>;
}
