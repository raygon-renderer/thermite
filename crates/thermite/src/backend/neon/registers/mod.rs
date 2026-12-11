use super::arch;

pub mod f32x4;
pub mod i32x4;
pub mod u32x4;

pub mod f64x2;
pub mod i64x2;
pub mod u64x2;

pub mod i16x8;
pub mod u16x8;

pub mod i8x16;
pub mod u8x16;

pub mod half;
pub mod half16;
pub mod half8;
pub mod packed;

pub use f32x4::F32x4Neon;
pub use i32x4::I32x4Neon;
pub use u32x4::U32x4Neon;

pub use f64x2::F64x2Neon;
pub use i64x2::I64x2Neon;
pub use u64x2::U64x2Neon;

pub use i16x8::I16x8Neon;
pub use u16x8::U16x8Neon;

pub use i8x16::I8x16Neon;
pub use u8x16::U8x16Neon;

pub use half::{F32x2Neon, I32x2Neon, U32x2Neon};

use crate::{isa::InstructionSet, register::Storage, simd::HasIsa};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Neon;

impl_newregister!(
    F32x4Neon, I32x4Neon, U32x4Neon, F64x2Neon, I64x2Neon, U64x2Neon, I16x8Neon, U16x8Neon, I8x16Neon, U8x16Neon
);

impl_block_register_single!(
    F32x4Neon, I32x4Neon, U32x4Neon, F64x2Neon, I64x2Neon, U64x2Neon, I16x8Neon, U16x8Neon, I8x16Neon, U8x16Neon
);

unsafe impl HasIsa for Neon {
    type Native = Self;

    const ISA: InstructionSet = arch::ISA;
}

// Cross-type identity bit/mask casts (`vreinterpretq`, zero-cost).
macro_rules! impl_reinterpret_casts {
    ($($from:ty as $to:ty => $conv:ident),* $(,)?) => {
        const _: () = {$(
            impl $crate::register::BitCastRegister<$from> for $to {
                #[inline(always)]
                fn from_bits(value: Storage<$from>) -> Storage<Self> {
                    unsafe { arch::$conv(value) }
                }
            }

            impl $crate::register::CastMaskRegister<$from> for $to {
                #[inline(always)]
                fn mask_from(value: Storage<$from>) -> Storage<Self> {
                    unsafe { arch::$conv(value) }
                }
            }
        )*};
    };
}

impl_reinterpret_casts! {
    // 32-bit
    F32x4Neon as U32x4Neon => vreinterpretq_u32_f32,
    F32x4Neon as I32x4Neon => vreinterpretq_s32_f32,
    U32x4Neon as F32x4Neon => vreinterpretq_f32_u32,
    U32x4Neon as I32x4Neon => vreinterpretq_s32_u32,
    I32x4Neon as F32x4Neon => vreinterpretq_f32_s32,
    I32x4Neon as U32x4Neon => vreinterpretq_u32_s32,

    // 64-bit
    F64x2Neon as U64x2Neon => vreinterpretq_u64_f64,
    F64x2Neon as I64x2Neon => vreinterpretq_s64_f64,
    U64x2Neon as F64x2Neon => vreinterpretq_f64_u64,
    U64x2Neon as I64x2Neon => vreinterpretq_s64_u64,
    I64x2Neon as F64x2Neon => vreinterpretq_f64_s64,
    I64x2Neon as U64x2Neon => vreinterpretq_u64_s64,

    // 16-bit sibling
    I16x8Neon as U16x8Neon => vreinterpretq_u16_s16,
    U16x8Neon as I16x8Neon => vreinterpretq_s16_u16,

    // 8-bit sibling
    I8x16Neon as U8x16Neon => vreinterpretq_u8_s8,
    U8x16Neon as I8x16Neon => vreinterpretq_s8_u8,

    // identity casts (BitCastRegister<Self>; CastMaskRegister<Self> comes from neon_mask_core!)
}

macro_rules! impl_self_bitcasts {
    ($($ty:ty),* $(,)?) => {$(
        impl $crate::register::BitCastRegister<$ty> for $ty {
            #[inline(always)]
            fn from_bits(value: Storage<Self>) -> Storage<Self> {
                value
            }
        }
    )*};
}

impl_self_bitcasts!(
    F32x4Neon, I32x4Neon, U32x4Neon, F64x2Neon, I64x2Neon, U64x2Neon, I16x8Neon, U16x8Neon, I8x16Neon, U8x16Neon
);

// Numeric casts (`CastRegister`, Rust `as` semantics). NEON's `vcvt` float->int
// conversions truncate toward zero *and* saturate on overflow, which is
// exactly the `as` contract, so no fixup is needed (unlike x86). Same-width
// int<->int casts are bit reinterprets.
impl_type_casts! {
    // identity
    F32x4Neon as F32x4Neon => identity,
    F64x2Neon as F64x2Neon => identity,
    I32x4Neon as I32x4Neon => identity,
    U32x4Neon as U32x4Neon => identity,
    I64x2Neon as I64x2Neon => identity,
    U64x2Neon as U64x2Neon => identity,
    I16x8Neon as I16x8Neon => identity,
    U16x8Neon as U16x8Neon => identity,
    I8x16Neon as I8x16Neon => identity,
    U8x16Neon as U8x16Neon => identity,

    // same-width integer casts (reinterpret)
    I32x4Neon as U32x4Neon => vreinterpretq_u32_s32,
    U32x4Neon as I32x4Neon => vreinterpretq_s32_u32,
    I64x2Neon as U64x2Neon => vreinterpretq_u64_s64,
    U64x2Neon as I64x2Neon => vreinterpretq_s64_u64,
    I16x8Neon as U16x8Neon => vreinterpretq_u16_s16,
    U16x8Neon as I16x8Neon => vreinterpretq_s16_u16,
    I8x16Neon as U8x16Neon => vreinterpretq_u8_s8,
    U8x16Neon as I8x16Neon => vreinterpretq_s8_u8,

    // float <-> int, 32-bit
    F32x4Neon as I32x4Neon => vcvtq_s32_f32,
    F32x4Neon as U32x4Neon => vcvtq_u32_f32,
    I32x4Neon as F32x4Neon => vcvtq_f32_s32,
    U32x4Neon as F32x4Neon => vcvtq_f32_u32,

    // float <-> int, 64-bit
    F64x2Neon as I64x2Neon => vcvtq_s64_f64,
    F64x2Neon as U64x2Neon => vcvtq_u64_f64,
    I64x2Neon as F64x2Neon => vcvtq_f64_s64,
    U64x2Neon as F64x2Neon => vcvtq_f64_u64,
}

// Cross-width float -> int saturating casts, one row per Simd lane count
// (`[f32, f64, i32, u32, i64, u64, i16, u16, i8, u8]`), composed from the
// same-width saturating casts above and the integer-narrowing saturating matrix.
impl_float_cast_matrix! {
    [F32x2Neon, F64x2Neon, I32x2Neon, U32x2Neon, I64x2Neon, U64x2Neon,
        half16::I16x2Neon, half16::U16x2Neon, half8::I8x2Neon, half8::U8x2Neon],
    [F32x4Neon, ArrayRegister<F64x2Neon, 2>, I32x4Neon, U32x4Neon, ArrayRegister<I64x2Neon, 2>,
        ArrayRegister<U64x2Neon, 2>, half16::I16x4Neon, half16::U16x4Neon, half8::I8x4Neon, half8::U8x4Neon],
}

// Sign-changing integer casts. Same row layout and same "only the pairs the
// ArrayRegister ladder cannot bridge" split as the float matrix above. Every
// pair is a same-signedness width change plus a free reinterpret, so each lowers
// to exactly the instructions of its same-signedness twin.
impl_sign_cast_matrix! {
    [F32x2Neon, F64x2Neon, I32x2Neon, U32x2Neon, I64x2Neon, U64x2Neon,
        half16::I16x2Neon, half16::U16x2Neon, half8::I8x2Neon, half8::U8x2Neon],
    [F32x4Neon, ArrayRegister<F64x2Neon, 2>, I32x4Neon, U32x4Neon, ArrayRegister<I64x2Neon, 2>,
        ArrayRegister<U64x2Neon, 2>, half16::I16x4Neon, half16::U16x4Neon, half8::I8x4Neon, half8::U8x4Neon],
}

// The wide rows take only the 8/16 <-> 32/64 half: their 32- and 64-bit slots
// are `ArrayRegister`s a factor of two apart, so the ladder derives the
// 32 <-> 64 crossings and stamping them here would conflict. The 8/16-bit slots
// are native registers, which the ladder cannot reach.
impl_sign_cast_matrix_8_16_to_32_64! {
    [ArrayRegister<I32x4Neon, 2>, ArrayRegister<U32x4Neon, 2>, ArrayRegister<I64x2Neon, 4>, ArrayRegister<U64x2Neon, 4>,
        I16x8Neon, U16x8Neon, half8::I8x8Neon, half8::U8x8Neon],
}

// At x16 only the 8-bit slot is still a native register; the 16-bit slot has
// become an `ArrayRegister` too, so the ladder derives its crossings.
impl_sign_cast_matrix_8_to_32_64! {
    [ArrayRegister<I32x4Neon, 4>, ArrayRegister<U32x4Neon, 4>, ArrayRegister<I64x2Neon, 8>, ArrayRegister<U64x2Neon, 8>,
        I8x16Neon, U8x16Neon],
}

// The 16 <-> 64 crossings at x16, the one shape the ladder does not reach: the
// 16-bit slot is `ArrayRegister<_, 2>` against the 64-bit slot's
// `ArrayRegister<_, 8>`, a factor of four apart in one step.
impl_cast_from_via! {
    ArrayRegister<I16x8Neon, 2> as ArrayRegister<U64x2Neon, 8> => via ArrayRegister<I64x2Neon, 8>,
    ArrayRegister<U16x8Neon, 2> as ArrayRegister<I64x2Neon, 8> => via ArrayRegister<U64x2Neon, 8>,
    ArrayRegister<I64x2Neon, 8> as ArrayRegister<U16x8Neon, 2> => via ArrayRegister<I16x8Neon, 2>,
    ArrayRegister<U64x2Neon, 8> as ArrayRegister<I16x8Neon, 2> => via ArrayRegister<U16x8Neon, 2>,
}

// The 8 <-> 16 pairs.
impl_sign_cast_matrix_8_16! {
    [half16::I16x2Neon, half16::U16x2Neon, half8::I8x2Neon, half8::U8x2Neon],
    [half16::I16x4Neon, half16::U16x4Neon, half8::I8x4Neon, half8::U8x4Neon],
    [I16x8Neon, U16x8Neon, half8::I8x8Neon, half8::U8x8Neon],
    [ArrayRegister<I16x8Neon, 2>, ArrayRegister<U16x8Neon, 2>, I8x16Neon, U8x16Neon],
}

// 64-bit int -> f32, which NEON has no vector instruction for. Composed through
// f64 with the input rounded to odd first, so it rounds once like `as`.
impl_cast_int64_to_f32_via! {
    I64x2Neon as F32x2Neon => via F64x2Neon,
    U64x2Neon as F32x2Neon => via F64x2Neon,
    ArrayRegister<I64x2Neon, 2> as F32x4Neon => via ArrayRegister<F64x2Neon, 2>,
    ArrayRegister<U64x2Neon, 2> as F32x4Neon => via ArrayRegister<F64x2Neon, 2>,
}

// 32-bit int -> f64. NEON converts 64-bit integers to double natively
// (`vcvtq_f64_s64`/`vcvtq_f64_u64`, and unsigned as well as signed), so widening
// first and converting is two instructions, with nothing to hand-write. x86
// below AVX-512 has no unsigned convert and needs a magic-constant polyfill
// for it.
impl_cast_from_via! {
    I32x2Neon as F64x2Neon => via I64x2Neon,
    U32x2Neon as F64x2Neon => via U64x2Neon,
    I32x4Neon as ArrayRegister<F64x2Neon, 2> => via ArrayRegister<I64x2Neon, 2>,
    U32x4Neon as ArrayRegister<F64x2Neon, 2> => via ArrayRegister<U64x2Neon, 2>,
}

impl_cast_via! {
    // x8 (wide rows are partial: the ArrayRegister cast ladder bridges the
    // factor-of-two array<->array pairs from the x4 impls stamped above)
    ArrayRegister<F32x4Neon, 2> as I16x8Neon => via ArrayRegister<I32x4Neon, 2>,
    ArrayRegister<F32x4Neon, 2> as half8::I8x8Neon => via ArrayRegister<I32x4Neon, 2>,
    ArrayRegister<F32x4Neon, 2> as U16x8Neon => via ArrayRegister<U32x4Neon, 2>,
    ArrayRegister<F32x4Neon, 2> as half8::U8x8Neon => via ArrayRegister<U32x4Neon, 2>,
    ArrayRegister<F64x2Neon, 4> as I16x8Neon => via ArrayRegister<I64x2Neon, 4>,
    ArrayRegister<F64x2Neon, 4> as half8::I8x8Neon => via ArrayRegister<I64x2Neon, 4>,
    ArrayRegister<F64x2Neon, 4> as U16x8Neon => via ArrayRegister<U64x2Neon, 4>,
    ArrayRegister<F64x2Neon, 4> as half8::U8x8Neon => via ArrayRegister<U64x2Neon, 4>,
    // x16
    ArrayRegister<F32x4Neon, 4> as I8x16Neon => via ArrayRegister<I32x4Neon, 4>,
    ArrayRegister<F32x4Neon, 4> as U8x16Neon => via ArrayRegister<U32x4Neon, 4>,
    ArrayRegister<F64x2Neon, 8> as ArrayRegister<I16x8Neon, 2> => via ArrayRegister<I64x2Neon, 8>,
    ArrayRegister<F64x2Neon, 8> as ArrayRegister<U16x8Neon, 2> => via ArrayRegister<U64x2Neon, 8>,
    ArrayRegister<F64x2Neon, 8> as I8x16Neon => via ArrayRegister<I64x2Neon, 8>,
    ArrayRegister<F64x2Neon, 8> as U8x16Neon => via ArrayRegister<U64x2Neon, 8>,
}

use crate::{
    element::FindPointerSize,
    register::{IndexableRegister, array::ArrayRegister},
    simd::{NativeIsa, NativeSimd, Simd, Simd3, Simd3A},
};

#[thermite_macros::inline_always]
impl NativeIsa for Neon {
    type Registers = generic_array::typenum::U32; // 32 128-bit V registers on aarch64

    type Native32Width = generic_array::typenum::U4;
    type Native64Width = generic_array::typenum::U2;
    type Native16Width = generic_array::typenum::U8;
    type Native8Width = generic_array::typenum::U16;

    type NativeAlignment = crate::simd::Align16; // 128-bit vectors = 16 bytes

    const HAS_PREFETCH: bool = arch::HAS_PREFETCH; // `prfm` is baseline aarch64

    fn prefetch<const LOCALITY: u8, const WRITE: bool>(ptr: *const u8) {
        arch::prefetch::<LOCALITY, WRITE>(ptr);
    }

    unsafe fn disable_denormals() -> Result<bool, crate::simd::UnsupportedError> {
        unsafe { Ok(arch::disable_denormals()) }
    }

    #[allow(clippy::unit_arg)]
    unsafe fn enable_denormals() -> Result<(), crate::simd::UnsupportedError> {
        unsafe { Ok(arch::enable_denormals()) }
    }
}

#[thermite_macros::inline_always]
impl NativeSimd for Neon {
    type f32xN = F32x4Neon;
    type i32xN = I32x4Neon;
    type u32xN = U32x4Neon;

    type f64xN = F64x2Neon;
    type i64xN = I64x2Neon;
    type u64xN = U64x2Neon;

    type i16xN = I16x8Neon;
    type u16xN = U16x8Neon;

    type i8xN = I8x16Neon;
    type u8xN = U8x16Neon;
}

// NEON has no gather/scatter; scalar-fallback marker impls, exactly like wasm.
// Only the concrete index types: usizex* resolves via type alias to u64x* on
// aarch64, so explicit usizex* impls would duplicate and conflict.
macro_rules! impl_indexable {
    // Each unsigned index type also brings its signed (offset) twin.
    ($idx:ty => $($ty:ty),* $(,)?) => {$(
        impl IndexableRegister<$idx> for $ty {}
        impl IndexableRegister<<$idx as crate::register::Register>::Signed> for $ty {}
    )*};
}

// x2: 64-bit native types need u32x2 and u64x2 index support
impl_indexable!(<Neon as Simd>::u32x2 => F64x2Neon, I64x2Neon, U64x2Neon);
impl_indexable!(<Neon as Simd>::u64x2 => F64x2Neon, I64x2Neon, U64x2Neon);

// x4: 32-bit and wider types need u32x4 and u64x4 index support
impl_indexable!(<Neon as Simd>::u32x4 => F32x4Neon, I32x4Neon, U32x4Neon,
    <Neon as Simd>::f64x4, <Neon as Simd>::i64x4, <Neon as Simd>::u64x4);
impl_indexable!(<Neon as Simd>::u64x4 => F32x4Neon, I32x4Neon, U32x4Neon);

// 16-bit: same-width self-indexing plus wider index types (scalar-fallback markers).
impl_indexable!(U16x8Neon => I16x8Neon, U16x8Neon);
impl_indexable!(<Neon as Simd>::u32x8 => I16x8Neon, U16x8Neon);
impl_indexable!(<Neon as Simd>::u64x8 => I16x8Neon, U16x8Neon);
impl_indexable!(<Neon as Simd>::u32x2 => half16::I16x2Neon, half16::U16x2Neon, half8::I8x2Neon, half8::U8x2Neon);
impl_indexable!(<Neon as Simd>::u64x2 => half16::I16x2Neon, half16::U16x2Neon, half8::I8x2Neon, half8::U8x2Neon);
impl_indexable!(<Neon as Simd>::u64x16 => ArrayRegister<I16x8Neon, 2>, ArrayRegister<U16x8Neon, 2>);

// 8-bit: same-width self-indexing plus the 16-lane index trio.
impl_indexable!(U8x16Neon => I8x16Neon, U8x16Neon);
impl_indexable!(<Neon as Simd>::u32x16 => I8x16Neon, U8x16Neon);
impl_indexable!(<Neon as Simd>::u64x16 => I8x16Neon, U8x16Neon);

// 32-lane slots: the index pairs and casts whose chunk counts are more than 2x apart.
impl_indexable!(ArrayRegister<U32x4Neon, 8> => ArrayRegister<I8x16Neon, 2>, ArrayRegister<U8x16Neon, 2>);
impl_indexable!(ArrayRegister<U64x2Neon, 16> => ArrayRegister<I8x16Neon, 2>, ArrayRegister<U8x16Neon, 2>);
impl_indexable!(ArrayRegister<U64x2Neon, 16> => ArrayRegister<I16x8Neon, 4>, ArrayRegister<U16x8Neon, 4>);
impl_cast_array_2_8!(I8x16Neon, U8x16Neon => [F32x4Neon, I32x4Neon, U32x4Neon]);
impl_packed_fp8!(ArrayRegister<U8x16Neon, 2> => ArrayRegister<F32x4Neon, 8>);

// Same-width reinterprets of the 256-bit family, two 128-bit halves each.
impl_bit_casts_array_halves! {
    U8x16Neon as U16x8Neon,
    U8x16Neon as U32x4Neon,
    U8x16Neon as U64x2Neon,
    U16x8Neon as U32x4Neon,
    U16x8Neon as U64x2Neon,
    U32x4Neon as U64x2Neon,
}

#[thermite_macros::simd_grid_impl]
impl Simd for Neon {
    // aarch64 baseline already has `fmadd` and truthful scalar cfg, so the bare scalars suffice.
    type f32x1 = f32;
    type i32x1 = i32;
    type u32x1 = u32;
    type f64x1 = f64;
    type i64x1 = i64;
    type u64x1 = u64;

    type f32x2 = F32x2Neon;
    type i32x2 = I32x2Neon;
    type u32x2 = U32x2Neon;

    type f32x4 = F32x4Neon;
    type i32x4 = I32x4Neon;
    type u32x4 = U32x4Neon;

    type f64x2 = F64x2Neon;
    type i64x2 = I64x2Neon;
    type u64x2 = U64x2Neon;

    type i16x2 = half16::I16x2Neon;
    type u16x2 = half16::U16x2Neon;

    type i16x4 = half16::I16x4Neon;
    type u16x4 = half16::U16x4Neon;

    type i16x8 = I16x8Neon;
    type u16x8 = U16x8Neon;

    type i8x16 = I8x16Neon;
    type u8x16 = U8x16Neon;

    type i8x2 = half8::I8x2Neon;
    type u8x2 = half8::U8x2Neon;
    type i8x4 = half8::I8x4Neon;
    type u8x4 = half8::U8x4Neon;
    type i8x8 = half8::I8x8Neon;
    type u8x8 = half8::U8x8Neon;
}

// fp8 pack/unpack (generic branchless defaults) on the u8 ladder -> matching f32 widths.
impl_packed_fp8! {
    half8::U8x2Neon => F32x2Neon,
    half8::U8x4Neon => F32x4Neon,
    half8::U8x8Neon => ArrayRegister<F32x4Neon, 2>,
    U8x16Neon => ArrayRegister<F32x4Neon, 4>,
}

// Same-width, different-lane-count reinterprets of the byte register, so it can be viewed
// as wider accumulator lanes (the SAD family). Bit-casts only. Unlike the sibling
// reinterprets above, these relate different lane counts, so there is no meaningful
// `CastMaskRegister` counterpart.
impl_bit_casts! {
    U8x16Neon as U16x8Neon => vreinterpretq_u16_u8,
    U8x16Neon as U32x4Neon => vreinterpretq_u32_u8,
    U8x16Neon as U64x2Neon => vreinterpretq_u64_u8,
    // ... and one/two element sizes up. NEON's own SAD uses `vpaddlq` (whose types
    // already line up), so these exist purely to satisfy the same-width reinterpret
    // contract the `Simd` slots advertise to downstream generic code.
    U16x8Neon as U32x4Neon => vreinterpretq_u32_u16,
    U16x8Neon as U64x2Neon => vreinterpretq_u64_u16,
    U32x4Neon as U64x2Neon => vreinterpretq_u64_u32,
}

// Sub-native byte ladder: lane-wise (see `impl_sad_scalar!`).
impl_sad_scalar! {
    half8::U8x8Neon => (half16::U16x4Neon, U32x2Neon, u64),
    half8::U8x4Neon => (half16::U16x2Neon, u32, u64),
    half8::U8x2Neon => (u16, u32, u64),
}

// Wider-element SAD. `vabdq_u16`/`vabdq_u32` then widening pairwise adds. The register
// types line up exactly, so unlike the other backends NEON needs no reinterpret at all.
const _: () = {
    use crate::register::{Sad32Register, Sad64Register, UnsignedIntegerRegister};

    impl Sad32Register<U32x4Neon> for U16x8Neon {
        #[inline(always)]
        fn sad32(a: Storage<Self>, b: Storage<Self>) -> Storage<U32x4Neon> {
            unsafe { arch::vpaddlq_u16(Self::abs_diff(a, b)) }
        }
    }

    impl Sad64Register<U64x2Neon> for U16x8Neon {
        #[inline(always)]
        fn sad64(a: Storage<Self>, b: Storage<Self>) -> Storage<U64x2Neon> {
            unsafe { arch::vpaddlq_u32(arch::vpaddlq_u16(Self::abs_diff(a, b))) }
        }
    }

    impl Sad64Register<U64x2Neon> for U32x4Neon {
        #[inline(always)]
        fn sad64(a: Storage<Self>, b: Storage<Self>) -> Storage<U64x2Neon> {
            unsafe { arch::vpaddlq_u32(Self::abs_diff(a, b)) }
        }
    }
};

// Sub-native rungs: lane-wise.
impl_sad_u16!(@scalar half16::U16x4Neon => (U32x2Neon, u64), half16::U16x2Neon => (u32, u64));
impl_sad_u32!(@scalar U32x2Neon => u64);

// Widening multiply: `vmull`/`vmull_high`, lane order native.
impl_widening_mul! {
    @native LoHi:
    U8x16Neon => U16x8Neon: (neon_wmul_evenodd_u8, neon_wmul_lohi_u8),
    I8x16Neon => I16x8Neon: (neon_wmul_evenodd_s8, neon_wmul_lohi_s8),
    U16x8Neon => U32x4Neon: (neon_wmul_evenodd_u16, neon_wmul_lohi_u16),
    I16x8Neon => I32x4Neon: (neon_wmul_evenodd_s16, neon_wmul_lohi_s16),
    U32x4Neon => U64x2Neon: (neon_wmul_evenodd_u32, neon_wmul_lohi_u32),
    I32x4Neon => I64x2Neon: (neon_wmul_evenodd_s32, neon_wmul_lohi_s32),
}

impl_widening_mul! {
    @lanes
    half8::U8x8Neon => half16::U16x4Neon,
    half8::U8x4Neon => half16::U16x2Neon,
    half8::I8x8Neon => half16::I16x4Neon,
    half8::I8x4Neon => half16::I16x2Neon,
    half8::U8x2Neon => u16,
    half8::I8x2Neon => i16,
    half16::U16x4Neon => U32x2Neon,
    half16::I16x4Neon => I32x2Neon,
    half16::U16x2Neon => u32,
    half16::I16x2Neon => i32,
    U32x2Neon => u64,
    I32x2Neon => i64,
}

// Dot-accumulate. Sub-native rungs take the lane loop.
impl_dot_add! {
    @lanes
    half8::U8x4Neon, half8::I8x4Neon => u32, i32;
    half8::U8x8Neon, half8::I8x8Neon => U32x2Neon, I32x2Neon;
    half16::U16x2Neon, half16::I16x2Neon => u32, i32;
    half16::U16x4Neon, half16::I16x4Neon => U32x2Neon, I32x2Neon;
    half16::U16x4Neon, half16::I16x4Neon => u64, i64;
    U32x2Neon, I32x2Neon => u64, i64;
}

// `vmull` + pairwise adds (`sdot`/`udot`/`usdot` for bytes where enabled at compile time).
// No saturating dot exists, so saturation takes the macro's fallbacks.
impl_dot_add!(@native bytes U8x16Neon, I8x16Neon => U32x4Neon, I32x4Neon: (neon_dpb_u32, neon_dpbs_u32, neon_dpb_u32));
impl_dot_add! {
    @native words
    U16x8Neon, I16x8Neon => U32x4Neon, I32x4Neon: (neon_dpw_u32, neon_dpws_u32);
    U16x8Neon, I16x8Neon => U64x2Neon, I64x2Neon: (neon_dpw4_u64, neon_dpw4s_u64);
    U32x4Neon, I32x4Neon => U64x2Neon, I64x2Neon: (neon_dpd_u64, neon_dpds_u64);
}

// NEON does every SAD grouping natively: `vabdq_u8` for the absolute difference (already
// the `abs_diff` override), then a chain of widening pairwise adds. `vpaddlq_u8` sums
// adjacent `u8` lanes into `u16`, `vpaddlq_u16` into `u32`, `vpaddlq_u32` into `u64`.
// Those are exactly the 2/4/8-byte groupings, and the register types line up with no
// reinterpret.
// Same cascade the popcount polyfill uses. 2/3/4 instructions vs the SWAR default's ~7/11/15.
const _: () = {
    use crate::register::{Sad16Register, Sad32Register, Sad64Register, UnsignedIntegerRegister};

    impl Sad16Register<U16x8Neon> for U8x16Neon {
        #[inline(always)]
        fn sad16(a: Storage<Self>, b: Storage<Self>) -> Storage<U16x8Neon> {
            unsafe { arch::vpaddlq_u8(Self::abs_diff(a, b)) }
        }
    }

    impl Sad32Register<U32x4Neon> for U8x16Neon {
        #[inline(always)]
        fn sad32(a: Storage<Self>, b: Storage<Self>) -> Storage<U32x4Neon> {
            unsafe { arch::vpaddlq_u16(arch::vpaddlq_u8(Self::abs_diff(a, b))) }
        }
    }

    impl Sad64Register<U64x2Neon> for U8x16Neon {
        #[inline(always)]
        fn sad64(a: Storage<Self>, b: Storage<Self>) -> Storage<U64x2Neon> {
            unsafe { arch::vpaddlq_u32(arch::vpaddlq_u16(arch::vpaddlq_u8(Self::abs_diff(a, b)))) }
        }
    }
};

// No true 3-lane registers: every slot is the padded `Simd3A` one.
#[thermite_macros::simd_grid_impl]
impl Simd3 for Neon {}

impl_concat_bool_register2!(f32, F32x2Neon);
impl_concat_bool_register2!(u32, U32x2Neon);
impl_concat_bool_register2!(i32, I32x2Neon);

impl_concat_bool_register2!(f64, F64x2Neon);
impl_concat_bool_register2!(u64, U64x2Neon);
impl_concat_bool_register2!(i64, I64x2Neon);

impl_concat_bool_register2!(i16, half16::I16x2Neon);
impl_concat_bool_register2!(u16, half16::U16x2Neon);
impl_concat_bool_register2!(i8, half8::I8x2Neon);
impl_concat_bool_register2!(u8, half8::U8x2Neon);

macro_rules! impl_extend_same {
    ($($ty:ty),* $(,)?) => {$( impl crate::register::ExtendRegister<$ty> for $ty {
        #[inline(always)]
        fn extend(value: Storage<$ty>) -> Storage<Self> {
            value
        }

        #[inline(always)]
        fn narrow(value: Storage<Self>) -> Storage<$ty> {
            value
        }
    } )*};
}

impl_extend_same!(
    F32x4Neon, I32x4Neon, U32x4Neon, F64x2Neon, I64x2Neon, U64x2Neon, I16x8Neon, U16x8Neon, I8x16Neon, U8x16Neon
);
