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
pub mod half8; // sub-native 8-bit ReducedRegister ladder (i8x4/x8) + u8<->u32 casts
pub mod packed; // PackedFloatRegister (16-bit float) generic-default impls for native u16 regs

pub use f32x4::F32x4V2;
pub use i32x4::I32x4V2;
pub use u32x4::U32x4V2;

pub use f64x2::F64x2V2;
pub use i64x2::I64x2V2;
pub use u64x2::U64x2V2;

pub use i16x8::I16x8V2;
pub use u16x8::U16x8V2;

pub use i8x16::I8x16V2;
pub use u8x16::U8x16V2;

impl_newregister!(
    F32x4V2, I32x4V2, U32x4V2, F64x2V2, I64x2V2, U64x2V2, I16x8V2, U16x8V2, I8x16V2, U8x16V2
);

impl_has_isa!(
    X86V2: F32x4V2, I32x4V2, U32x4V2, F64x2V2, I64x2V2, U64x2V2, I16x8V2, U16x8V2, I8x16V2, U8x16V2
);

impl_block_register_single!(
    F32x4V2, I32x4V2, U32x4V2, F64x2V2, I64x2V2, U64x2V2, I16x8V2, U16x8V2, I8x16V2, U8x16V2
);

// 1-lane registers over the bare scalar, tagged X86V2.
pub mod f32x1;
pub mod f64x1;
pub mod i32x1;
pub mod i64x1;
pub mod u32x1;
pub mod u64x1;

pub use f32x1::F32x1V2;
pub use f64x1::F64x1V2;
pub use i32x1::I32x1V2;
pub use i64x1::I64x1V2;
pub use u32x1::U32x1V2;
pub use u64x1::U64x1V2;

impl_newregister!(F32x1V2, F64x1V2, I32x1V2, I64x1V2, U32x1V2, U64x1V2);

impl_has_isa!(X86V2: F32x1V2, F64x1V2, I32x1V2, I64x1V2, U32x1V2, U64x1V2);

impl_block_register_single!(@partial F32x1V2, F64x1V2, I32x1V2, I64x1V2, U32x1V2, U64x1V2);

/// Plain `as` / `transmute` casts between 1-lane registers, the same lowering as the
/// scalar oracle's (`Storage` is the bare element on both sides).
macro_rules! impl_x1_casts {
    (@bits $($from:ty => ($($to:ty),+)),* $(,)?) => {$($(
        impl crate::register::BitCastRegister<$from> for $to {
            #[inline(always)]
            fn from_bits(value: Storage<$from>) -> Storage<Self> {
                #[allow(clippy::useless_transmute, unnecessary_transmutes)]
                unsafe { core::mem::transmute(value) }
            }
        }
    )+)*};

    (@as $($from:ty => ($($to:ty),+)),* $(,)?) => {$($(
        impl crate::register::CastRegister<$from> for $to {
            #[inline(always)]
            fn cast_from(value: Storage<$from>) -> Storage<Self> {
                value as _
            }
        }
    )+)*};

    // Into the bare 8/16-bit scalars: the scalar backend's own cast from the element.
    (@narrow $($from:ty: $fe:ty => ($($to:ty),+)),* $(,)?) => {$($(
        impl crate::register::CastRegister<$from> for $to {
            #[inline(always)]
            fn cast_from(value: Storage<$from>) -> Storage<Self> {
                <$to as crate::register::CastRegister<$fe>>::cast_from(value)
            }

            #[inline(always)]
            fn saturating_cast_from(value: Storage<$from>) -> Storage<Self> {
                <$to as crate::register::CastRegister<$fe>>::saturating_cast_from(value)
            }
        }
    )+)*};

    // Same-signedness narrowing: `as` wraps, saturating clamps.
    (@sat $($from:ty: $fe:ty => $to:ty: $te:ty),* $(,)?) => {$(
        impl crate::register::CastRegister<$from> for $to {
            #[inline(always)]
            fn cast_from(value: Storage<$from>) -> Storage<Self> {
                value as $te
            }

            #[inline(always)]
            fn saturating_cast_from(value: Storage<$from>) -> Storage<Self> {
                value.clamp(<$te>::MIN as $fe, <$te>::MAX as $fe) as $te
            }
        }
    )*};
}

impl_x1_casts! {
    @bits
    F32x1V2 => (F32x1V2, I32x1V2, U32x1V2),
    I32x1V2 => (F32x1V2, I32x1V2, U32x1V2),
    U32x1V2 => (F32x1V2, I32x1V2, U32x1V2),
    F64x1V2 => (F64x1V2, I64x1V2, U64x1V2),
    I64x1V2 => (F64x1V2, I64x1V2, U64x1V2),
    U64x1V2 => (F64x1V2, I64x1V2, U64x1V2),
}

// Float -> int `as` is already the saturating form, which is what both strengths
// default to here.
impl_x1_casts! {
    @as
    F32x1V2 => (F32x1V2, I32x1V2, U32x1V2, F64x1V2, I64x1V2, U64x1V2),
    I32x1V2 => (F32x1V2, I32x1V2, U32x1V2, F64x1V2, I64x1V2, U64x1V2),
    U32x1V2 => (F32x1V2, I32x1V2, U32x1V2, F64x1V2, I64x1V2, U64x1V2),
    F64x1V2 => (F32x1V2, I32x1V2, U32x1V2, F64x1V2, I64x1V2, U64x1V2),
    I64x1V2 => (F32x1V2, U32x1V2, F64x1V2, I64x1V2, U64x1V2),
    U64x1V2 => (F32x1V2, I32x1V2, F64x1V2, I64x1V2, U64x1V2),
    i8 => (F32x1V2, I32x1V2, U32x1V2, F64x1V2, I64x1V2, U64x1V2),
    u8 => (F32x1V2, I32x1V2, U32x1V2, F64x1V2, I64x1V2, U64x1V2),
    i16 => (F32x1V2, I32x1V2, U32x1V2, F64x1V2, I64x1V2, U64x1V2),
    u16 => (F32x1V2, I32x1V2, U32x1V2, F64x1V2, I64x1V2, U64x1V2),
}

impl_x1_casts! {
    @sat
    I64x1V2: i64 => I32x1V2: i32,
    U64x1V2: u64 => U32x1V2: u32,
}

impl_x1_casts! {
    @narrow
    F32x1V2: f32 => (i8, u8, i16, u16),
    I32x1V2: i32 => (i8, u8, i16, u16),
    U32x1V2: u32 => (i8, u8, i16, u16),
    F64x1V2: f64 => (i8, u8, i16, u16),
    I64x1V2: i64 => (i8, u8, i16, u16),
    U64x1V2: u64 => (i8, u8, i16, u16),
}

macro_rules! impl_x1_extend {
    ($($r:ty),* $(,)?) => {$(
        impl crate::register::ExtendRegister<$r> for $r {
            #[inline(always)]
            fn extend(value: Storage<$r>) -> Storage<Self> {
                value
            }

            #[inline(always)]
            fn narrow(value: Storage<Self>) -> Storage<$r> {
                value
            }
        }
    )*};
}

impl_x1_extend!(F32x1V2, F64x1V2, I32x1V2, I64x1V2, U32x1V2, U64x1V2);

/// Concat/extend from the 1-lane registers into the x2 registers. `Storage` matches the
/// bare element's, so these forward to the existing element impls.
macro_rules! impl_x1_concat {
    ($($half:ty: $e:ty => $full:ty),* $(,)?) => {$(
        impl ConcatRegister<$half> for $full {
            #[inline(always)]
            fn concat(lo: Storage<$half>, hi: Storage<$half>) -> Storage<Self> {
                <Self as ConcatRegister<$e>>::concat(lo, hi)
            }

            #[inline(always)]
            fn split(value: Storage<Self>) -> (Storage<$half>, Storage<$half>) {
                <Self as ConcatRegister<$e>>::split(value)
            }
        }

        impl crate::register::ExtendRegister<$half> for $full {
            #[inline(always)]
            fn extend(value: Storage<$half>) -> Storage<Self> {
                <Self as crate::register::ExtendRegister<$e>>::extend(value)
            }

            #[inline(always)]
            fn narrow(value: Storage<Self>) -> Storage<$half> {
                <Self as crate::register::ExtendRegister<$e>>::narrow(value)
            }
        }
    )*};
}

impl_x1_concat! {
    F32x1V2: f32 => half::F32x2V2,
    I32x1V2: i32 => half::I32x2V2,
    U32x1V2: u32 => half::U32x2V2,
    F64x1V2: f64 => F64x2V2,
    I64x1V2: i64 => I64x2V2,
    U64x1V2: u64 => U64x2V2,
}

use crate::{
    element::FindPointerSize,
    isa::InstructionSet,
    register::{ConcatRegister, IndexableRegister, Storage, array::ArrayRegister},
    simd::{HasIsa, NativeIsa, NativeSimd, Simd, Simd3, Simd3A},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct X86V2;

unsafe impl HasIsa for X86V2 {
    type Native = Self;

    const ISA: InstructionSet = InstructionSet::X86V2;
}

#[thermite_macros::inline_always]
impl NativeIsa for X86V2 {
    type Registers = generic_array::typenum::U16;

    type Native32Width = generic_array::typenum::U4;
    type Native64Width = generic_array::typenum::U2;
    type Native16Width = generic_array::typenum::U8;
    type Native8Width = generic_array::typenum::U16;

    type NativeAlignment = crate::simd::Align16; // 128-bit vectors = 16 bytes

    const HAS_PREFETCH: bool = arch::HAS_PREFETCH;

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

impl NativeSimd for X86V2 {
    type f32xN = F32x4V2;
    type i32xN = I32x4V2;
    type u32xN = U32x4V2;

    type f64xN = F64x2V2;
    type i64xN = I64x2V2;
    type u64xN = U64x2V2;

    type i16xN = I16x8V2;
    type u16xN = U16x8V2;

    type i8xN = I8x16V2;
    type u8xN = U8x16V2;
}

// Scatter/Gather is not available in x86v2, so we must use fallback impls
macro_rules! impl_indexable {
    // Each unsigned index type also brings its signed (offset) twin.
    ($idx:ty => $($ty:ty),* $(,)?) => {$(
        impl IndexableRegister<$idx> for $ty {}
        impl IndexableRegister<<$idx as crate::register::Register>::Signed> for $ty {}
    )*};
}

impl_indexable!(<X86V2 as Simd>::u32x2 => F64x2V2, I64x2V2, U64x2V2);
impl_indexable!(<X86V2 as Simd>::u64x2 => F64x2V2, I64x2V2, U64x2V2);
impl_indexable!(<X86V2 as Simd>::u32x4 => F32x4V2, I32x4V2, U32x4V2, <X86V2 as Simd>::u64x4, <X86V2 as Simd>::i64x4, <X86V2 as Simd>::f64x4);
impl_indexable!(<X86V2 as Simd>::u64x4 => F32x4V2, I32x4V2, U32x4V2);

// 16-bit gather/scatter falls back to scalar (no hardware support on x86v2): marker impls only.
// Native 8-lane (i16x8/u16x8) indexed by same-width u16 and by the 8-lane u32/u64 index types.
impl_indexable!(U16x8V2 => I16x8V2, U16x8V2);
impl_indexable!(<X86V2 as Simd>::u32x8 => I16x8V2, U16x8V2);
impl_indexable!(<X86V2 as Simd>::u64x8 => I16x8V2, U16x8V2);
// 2-lane (ArrayRegister<_,2>) indexed by the 2-lane u32/u64 index types (the reduced/native
// u32x2 and U64x2V2). The 16-lane array forms inherit u32x16 indexing from the array blanket,
// but the 16-lane u64 index (ArrayRegister<U64x2V2, 8>) has a mismatched chunking, so mark it.
impl_indexable!(<X86V2 as Simd>::u32x2 => half16::I16x2V2, half16::U16x2V2, half8::I8x2V2, half8::U8x2V2);
impl_indexable!(<X86V2 as Simd>::u64x2 => half16::I16x2V2, half16::U16x2V2, half8::I8x2V2, half8::U8x2V2);
impl_indexable!(<X86V2 as Simd>::u64x16 => ArrayRegister<I16x8V2, 2>, ArrayRegister<U16x8V2, 2>);

// Native 8-bit (u8x16/i8x16) gather/scatter falls back to scalar: same-width self-indexing by
// u8x16, plus the 16-lane usize/u32/u64 index trio (scalar-fallback markers, matching the
// sub-native i8x8/i8x4 ladder). usizex16 aliases u32x16 or u64x16, so those two cover it.
impl_indexable!(U8x16V2 => I8x16V2, U8x16V2);
impl_indexable!(<X86V2 as Simd>::u32x16 => I8x16V2, U8x16V2);
impl_indexable!(<X86V2 as Simd>::u64x16 => I8x16V2, U8x16V2);

// 32-lane slots: the index pairs and casts whose chunk counts are more than 2x apart.
impl_indexable!(ArrayRegister<U32x4V2, 8> => ArrayRegister<I8x16V2, 2>, ArrayRegister<U8x16V2, 2>);
impl_indexable!(ArrayRegister<U64x2V2, 16> => ArrayRegister<I8x16V2, 2>, ArrayRegister<U8x16V2, 2>);
impl_indexable!(ArrayRegister<U64x2V2, 16> => ArrayRegister<I16x8V2, 4>, ArrayRegister<U16x8V2, 4>);
impl_cast_array_2_8!(I8x16V2, U8x16V2 => [F32x4V2, I32x4V2, U32x4V2]);
impl_packed_fp8!(ArrayRegister<U8x16V2, 2> => ArrayRegister<F32x4V2, 8>);

// Same-width reinterprets of the 256-bit family, two 128-bit halves each.
impl_bit_casts_array_halves! {
    U8x16V2 as U16x8V2,
    U8x16V2 as U32x4V2,
    U8x16V2 as U64x2V2,
    U16x8V2 as U32x4V2,
    U16x8V2 as U64x2V2,
    U32x4V2 as U64x2V2,
}

#[thermite_macros::simd_grid_impl]
impl Simd for X86V2 {
    type f32x1 = F32x1V2;
    type i32x1 = I32x1V2;
    type u32x1 = U32x1V2;
    type f64x1 = F64x1V2;
    type i64x1 = I64x1V2;
    type u64x1 = U64x1V2;

    type f32x2 = half::F32x2V2;
    type i32x2 = half::I32x2V2;
    type u32x2 = half::U32x2V2;

    type f32x4 = F32x4V2;
    type i32x4 = I32x4V2;
    type u32x4 = U32x4V2;

    type f64x2 = F64x2V2;
    type i64x2 = I64x2V2;
    type u64x2 = U64x2V2;

    type i16x2 = half16::I16x2V2;
    type u16x2 = half16::U16x2V2;

    type i16x4 = half16::I16x4V2;
    type u16x4 = half16::U16x4V2;

    type i16x8 = I16x8V2;
    type u16x8 = U16x8V2;

    type i8x16 = I8x16V2;
    type u8x16 = U8x16V2;

    type i8x2 = half8::I8x2V2;
    type u8x2 = half8::U8x2V2;
    type i8x4 = half8::I8x4V2;
    type u8x4 = half8::U8x4V2;
    type i8x8 = half8::I8x8V2;
    type u8x8 = half8::U8x8V2;
}

// No true 3-lane registers: every slot is the padded `Simd3A` one.
#[thermite_macros::simd_grid_impl]
impl Simd3 for X86V2 {}

// fp8 pack/unpack (generic branchless defaults) on the u8 ladder -> matching f32 widths.
impl_packed_fp8!(
    half8::U8x2V2 => half::F32x2V2,
    half8::U8x4V2 => F32x4V2,
    half8::U8x8V2 => ArrayRegister<F32x4V2, 2>,
    U8x16V2 => ArrayRegister<F32x4V2, 4>,
);

// Same-width, different-lane-count reinterprets of the 128-bit byte register (all
// `__m128i`, so identity), and the SAD family built on them.
impl_bit_casts_identity! {
    U8x16V2 as U16x8V2,
    U8x16V2 as U32x4V2,
    U8x16V2 as U64x2V2,
}

impl_sad_native_u64!(@ssse3 U8x16V2 => (U16x8V2, U32x4V2, U64x2V2) via _mm_sad_epu8);

// Sub-native byte ladder: lane-wise (see `impl_sad_scalar!`).
impl_sad_scalar! {
    half8::U8x8V2 => (half16::U16x4V2, half::U32x2V2, u64),
    half8::U8x4V2 => (half16::U16x2V2, u32, u64),
    half8::U8x2V2 => (u16, u32, u64),
}

// SAD on wider elements: `u16` pairs/quads -> `u32`/`u64`, `u32` pairs -> `u64`. Same
// same-width-reinterpret shape as the byte family (all `__m128i`, so identity casts).
impl_bit_casts_identity! {
    U16x8V2 as U32x4V2,
    U16x8V2 as U64x2V2,
    U32x4V2 as U64x2V2,
}

impl_sad_u16!(@swar U16x8V2 => (U32x4V2, U64x2V2));
impl_sad_u32!(@swar U32x4V2 => U64x2V2);

// Sub-native rungs: lane-wise.
impl_sad_u16!(@scalar half16::U16x4V2 => (half::U32x2V2, u64));
impl_sad_u16!(@scalar half16::U16x2V2 => (u32, u64));
impl_sad_u32!(@scalar half::U32x2V2 => u64);

// Widening multiply (see x86-v1). SSE4.1 adds `pmuldq`, `pmulld` and `pmovsx`.
impl_widening_mul! {
    @native EvenOdd:
    U8x16V2 => U16x8V2: (_mm_wmul_evenodd_epu8x_v1, _mm_wmul_lohi_epu8x_v1),
    I8x16V2 => I16x8V2: (_mm_wmul_evenodd_epi8x_v1, _mm_wmul_lohi_epi8x_v2),
    I16x8V2 => I32x4V2: (_mm_wmul_evenodd_epi16x_v1, _mm_wmul_lohi_epi16x_v1),
    U32x4V2 => U64x2V2: (_mm_wmul_evenodd_epu32x_v1, _mm_wmul_lohi_epu32x_v1),
    I32x4V2 => I64x2V2: (_mm_wmul_evenodd_epi32x_v2, _mm_wmul_lohi_epi32x_v2),
}
impl_widening_mul!(@native LoHi: U16x8V2 => U32x4V2: (_mm_wmul_evenodd_epu16x_v2, _mm_wmul_lohi_epu16x_v1));

impl_widening_mul! {
    @lanes
    half8::U8x8V2 => half16::U16x4V2,
    half8::U8x4V2 => half16::U16x2V2,
    half8::I8x8V2 => half16::I16x4V2,
    half8::I8x4V2 => half16::I16x2V2,
    half8::U8x2V2 => u16,
    half8::I8x2V2 => i16,
    half16::U16x2V2 => u32,
    half16::I16x2V2 => i32,
    half16::U16x4V2 => half::U32x2V2,
    half16::I16x4V2 => half::I32x2V2,
    half::U32x2V2 => u64,
    half::I32x2V2 => i64,
}

// Dot-accumulate. Sub-native rungs take the lane loop.
impl_dot_add! {
    @lanes
    half8::U8x4V2, half8::I8x4V2 => u32, i32;
    half8::U8x8V2, half8::I8x8V2 => half::U32x2V2, half::I32x2V2;
    half16::U16x2V2, half16::I16x2V2 => u32, i32;
    half16::U16x4V2, half16::I16x4V2 => half::U32x2V2, half::I32x2V2;
    half16::U16x4V2, half16::I16x4V2 => u64, i64;
    half::U32x2V2, half::I32x2V2 => u64, i64;
}

// Byte quads and word pairs on `pmaddwd`; relaxed byte quads on SSSE3 `pmaddubsw`.
impl_dot_add!(@native bytes U8x16V2, I8x16V2 => U32x4V2, I32x4V2: (_mm_dpb_epi32x_v1, _mm_dpbs_epi32x_v1, _mm_dpb_relaxed_epi32x_v2));
impl_dot_add!(@native words U16x8V2, I16x8V2 => U32x4V2, I32x4V2: (_mm_dpw_epi32x_v1, _mm_dpws_epi32x_v1));

impl_dot_add! {
    @generic
    U16x8V2, I16x8V2 => U64x2V2, I64x2V2;
    U32x4V2, I32x4V2 => U64x2V2, I64x2V2;
}

impl_concat_bool_register2!(f32, half::F32x2V2);
impl_concat_bool_register2!(u32, half::U32x2V2);
impl_concat_bool_register2!(i32, half::I32x2V2);

impl_concat_bool_register2!(f64, F64x2V2);
impl_concat_bool_register2!(u64, U64x2V2);
impl_concat_bool_register2!(i64, I64x2V2);

impl_concat_bool_register2!(i16, half16::I16x2V2);
impl_concat_bool_register2!(u16, half16::U16x2V2);
impl_concat_bool_register2!(i8, half8::I8x2V2);
impl_concat_bool_register2!(u8, half8::U8x2V2);

impl_bit_casts! {
    F64x2V2 as I64x2V2 => _mm_castpd_si128, // f64x2 -> i64x2
    F64x2V2 as U64x2V2 => _mm_castpd_si128, // f64x2 -> u64x2
    I64x2V2 as F64x2V2 => _mm_castsi128_pd, // i64x2 -> f64x2
    U64x2V2 as F64x2V2 => _mm_castsi128_pd, // u64x2 -> f64x2

    F32x4V2 as I32x4V2 => _mm_castps_si128, // f32x4 -> i32x4
    F32x4V2 as U32x4V2 => _mm_castps_si128, // f32x4 -> u32x4
    I32x4V2 as F32x4V2 => _mm_castsi128_ps, // i32x4 -> f32x4
    U32x4V2 as F32x4V2 => _mm_castsi128_ps, // u32x4 -> f32x4

    // integer casts use the same underlying storage, so identity casts
    U32x4V2 as I32x4V2 => identity, // u32x4 -> i32x4
    I32x4V2 as U32x4V2 => identity, // i32x4 -> u32x4
    U64x2V2 as I64x2V2 => identity, // u64x2 -> i64x2
    I64x2V2 as U64x2V2 => identity, // i64x2 -> u64x2

    // all the identity casts to self
    U32x4V2 as U32x4V2 => identity, // u32x4 -> u32x4
    I32x4V2 as I32x4V2 => identity, // i32x4 -> i32x4
    I64x2V2 as I64x2V2 => identity, // i64x2 -> i64x2
    F32x4V2 as F32x4V2 => identity, // f32x4 -> f32x4
    F64x2V2 as F64x2V2 => identity, // f64x2 -> f64x2
    U64x2V2 as U64x2V2 => identity, // u64x2 -> u64x2

    // 16-bit integer casts (same 128-bit storage)
    U16x8V2 as I16x8V2 => identity, // u16x8 -> i16x8
    I16x8V2 as U16x8V2 => identity, // i16x8 -> u16x8
    I16x8V2 as I16x8V2 => identity, // i16x8 -> i16x8
    U16x8V2 as U16x8V2 => identity, // u16x8 -> u16x8

    // 8-bit integer casts (same 128-bit storage)
    U8x16V2 as I8x16V2 => identity, // u8x16 -> i8x16
    I8x16V2 as U8x16V2 => identity, // i8x16 -> u8x16
    I8x16V2 as I8x16V2 => identity, // i8x16 -> i8x16
    U8x16V2 as U8x16V2 => identity, // u8x16 -> u8x16
}

impl_type_casts! {
    // self casts
    F32x4V2 as F32x4V2 => identity, // f32x4 -> f32x4
    F64x2V2 as F64x2V2 => identity, // f64x2 -> f64x2
    I32x4V2 as I32x4V2 => identity, // i32x4 -> i32x4
    I64x2V2 as I64x2V2 => identity, // i64x2 -> i64x2
    U32x4V2 as U32x4V2 => identity, // u32x4 -> u32x4
    U64x2V2 as U64x2V2 => identity, // u64x2 -> u64x2

    // int -> float casts (float -> int live in `impl_float_to_int_casts!` below)
    I32x4V2 as F32x4V2 => _mm_cvtepi32_ps, // i32x4 -> f32x4
    U32x4V2 as F32x4V2 => _mm_cvtepu32_psx_v2, // u32x4 -> f32x4
    I64x2V2 as F64x2V2 => _mm_cvtepi64_pdx_v2 | _mm_cvtepi64_pdx_limited_v1, // i64x2 -> f64x2
    U64x2V2 as F64x2V2 => _mm_cvtepu64_pdx_v2 | _mm_cvtepu64_pdx_limited_v1, // u64x2 -> f64x2

    // for integer casts we don't do anything, basically bit casting, same as Rust
    I32x4V2 as U32x4V2 => identity, // i32x4 -> u32x4
    U32x4V2 as I32x4V2 => identity, // u32x4 -> i32x4
    I64x2V2 as U64x2V2 => identity, // i64x2 -> u64x2
    U64x2V2 as I64x2V2 => identity, // u64x2 -> i64x2

    // 16-bit
    I16x8V2 as I16x8V2 => identity, // i16x8 -> i16x8
    U16x8V2 as U16x8V2 => identity, // u16x8 -> u16x8
    I16x8V2 as U16x8V2 => identity, // i16x8 -> u16x8
    U16x8V2 as I16x8V2 => identity, // u16x8 -> i16x8

    // 8-bit
    I8x16V2 as I8x16V2 => identity, // i8x16 -> i8x16
    U8x16V2 as U8x16V2 => identity, // u8x16 -> u8x16
    I8x16V2 as U8x16V2 => identity, // i8x16 -> u8x16
    U8x16V2 as I8x16V2 => identity, // u8x16 -> i8x16
}

impl_float_to_int_casts! {
    // truncate toward zero: `cast` is "like `as`" for in-range inputs.
    // `sat` = the `as`-exact saturating variant (also `cast` under strict_ieee754)
    F32x4V2 as I32x4V2 => _mm_cvttps_epi32 sat _mm_cvtps_epi32_satx_v1, // f32x4 -> i32x4
    F32x4V2 as U32x4V2 => _mm_cvtps_epu32x_v2 sat _mm_cvtps_epu32_satx_v1, // f32x4 -> u32x4
    F64x2V2 as I64x2V2 => _mm_cvtpd_epi64x_v2 sat _mm_cvtpd_epi64_satx_v1 | _mm_cvtpd_epi64x_limited_v1, // f64x2 -> i64x2
    F64x2V2 as U64x2V2 => _mm_cvtpd_epu64x_v1 sat _mm_cvtpd_epu64_satx_v1 | _mm_cvtpd_epu64x_limited_v1, // f64x2 -> u64x2
}

// Cross-width float -> int saturating casts (see the v1 table for the layout
// and why the wide rows are partial: the ArrayRegister cast ladder bridges the
// factor-of-two array<->array pairs from the x4 impls stamped here).
impl_float_cast_matrix! {
    @via_i32
    [half::F32x2V2, F64x2V2, half::I32x2V2, half::U32x2V2, I64x2V2, U64x2V2,
        half16::I16x2V2, half16::U16x2V2, half8::I8x2V2, half8::U8x2V2],
    [F32x4V2, ArrayRegister<F64x2V2, 2>, I32x4V2, U32x4V2, ArrayRegister<I64x2V2, 2>, ArrayRegister<U64x2V2, 2>,
        half16::I16x4V2, half16::U16x4V2, half8::I8x4V2, half8::U8x4V2],
}

// f64 -> i32 on `cvttpd2dq`, which the matrix above builds the narrower f64 rows on.
#[thermite_macros::inline_always]
impl crate::register::CastRegister<F64x2V2> for half::I32x2V2 {
    fn cast_from(value: Storage<F64x2V2>) -> Storage<Self> {
        crate::register::reduced::ReducedRegister::new(unsafe { arch::_mm_cvttpd_epi32(value) })
    }

    fn saturating_cast_from(value: Storage<F64x2V2>) -> Storage<Self> {
        crate::register::reduced::ReducedRegister::new(unsafe { arch::_mm_cvtpd_epi32_satx_v1(value) })
    }
}

#[thermite_macros::inline_always]
impl crate::register::CastRegister<ArrayRegister<F64x2V2, 2>> for I32x4V2 {
    fn cast_from(value: Storage<ArrayRegister<F64x2V2, 2>>) -> Storage<Self> {
        unsafe { arch::_mm_cvtt2pd_epi32x_v1(value.0) }
    }

    fn saturating_cast_from(value: Storage<ArrayRegister<F64x2V2, 2>>) -> Storage<Self> {
        unsafe { arch::_mm_cvt2pd_epi32_satx_v1(value.0) }
    }
}

#[thermite_macros::inline_always]
impl crate::register::CastRegister<F64x2V2> for half::U32x2V2 {
    fn cast_from(value: Storage<F64x2V2>) -> Storage<Self> {
        crate::register::reduced::ReducedRegister::new(unsafe { arch::_mm_cvtpd_epu32x_v2(value) })
    }

    fn saturating_cast_from(value: Storage<F64x2V2>) -> Storage<Self> {
        crate::register::reduced::ReducedRegister::new(unsafe { arch::_mm_cvtpd_epu32_satx_v2(value) })
    }
}

#[thermite_macros::inline_always]
impl crate::register::CastRegister<ArrayRegister<F64x2V2, 2>> for U32x4V2 {
    fn cast_from(value: Storage<ArrayRegister<F64x2V2, 2>>) -> Storage<Self> {
        let [lo, hi] = value.0;
        unsafe { arch::_mm_unpacklo_epi64(arch::_mm_cvtpd_epu32x_v2(lo), arch::_mm_cvtpd_epu32x_v2(hi)) }
    }

    fn saturating_cast_from(value: Storage<ArrayRegister<F64x2V2, 2>>) -> Storage<Self> {
        let [lo, hi] = value.0;
        unsafe { arch::_mm_unpacklo_epi64(arch::_mm_cvtpd_epu32_satx_v2(lo), arch::_mm_cvtpd_epu32_satx_v2(hi)) }
    }
}

// Sign-changing integer casts. Same row layout and same "only the pairs the
// ArrayRegister ladder cannot bridge" split as the float matrix above. Every
// pair is a same-signedness width change plus a free reinterpret, so each lowers
// to exactly the instructions of its same-signedness twin.
impl_sign_cast_matrix! {
    [half::F32x2V2, F64x2V2, half::I32x2V2, half::U32x2V2, I64x2V2, U64x2V2,
        half16::I16x2V2, half16::U16x2V2, half8::I8x2V2, half8::U8x2V2],
    [F32x4V2, ArrayRegister<F64x2V2, 2>, I32x4V2, U32x4V2, ArrayRegister<I64x2V2, 2>, ArrayRegister<U64x2V2, 2>,
        half16::I16x4V2, half16::U16x4V2, half8::I8x4V2, half8::U8x4V2],
}

// The wide rows take only the 8/16 <-> 32/64 half: their 32- and 64-bit slots
// are `ArrayRegister`s a factor of two apart, so the ladder derives the
// 32 <-> 64 crossings and stamping them here would conflict. The 8/16-bit slots
// are native registers, which the ladder cannot reach.
impl_sign_cast_matrix_8_16_to_32_64! {
    [ArrayRegister<I32x4V2, 2>, ArrayRegister<U32x4V2, 2>, ArrayRegister<I64x2V2, 4>, ArrayRegister<U64x2V2, 4>,
        I16x8V2, U16x8V2, half8::I8x8V2, half8::U8x8V2],
}

// The 16 <-> 64 crossings at x16, the one shape the ladder does not reach: the
// 16-bit slot is `ArrayRegister<_, 2>` against the 64-bit slot's
// `ArrayRegister<_, 8>`, a factor of four apart in one step.
impl_cast_from_via! {
    ArrayRegister<I16x8V2, 2> as ArrayRegister<U64x2V2, 8> => via ArrayRegister<I64x2V2, 8>,
    ArrayRegister<U16x8V2, 2> as ArrayRegister<I64x2V2, 8> => via ArrayRegister<U64x2V2, 8>,
    ArrayRegister<I64x2V2, 8> as ArrayRegister<U16x8V2, 2> => via ArrayRegister<I16x8V2, 2>,
    ArrayRegister<U64x2V2, 8> as ArrayRegister<I16x8V2, 2> => via ArrayRegister<U16x8V2, 2>,
}

// 64-bit int -> f32, which x86 has no instruction for below AVX-512. Composed
// through f64 with the input rounded to odd first, so it rounds once like `as`.
impl_cast_int64_to_f32_via! {
    I64x2V2 as half::F32x2V2 => via F64x2V2,
    U64x2V2 as half::F32x2V2 => via F64x2V2,
    ArrayRegister<I64x2V2, 2> as F32x4V2 => via ArrayRegister<F64x2V2, 2>,
    ArrayRegister<U64x2V2, 2> as F32x4V2 => via ArrayRegister<F64x2V2, 2>,
}

// 32-bit int -> f64. Both lowerings are pure SSE2, so they live in the v1
// polyfills and v2 inherits them unchanged. The wider rows come from the array
// ladder once these x4 rungs exist.
#[thermite_macros::inline_always]
impl crate::register::CastRegister<I32x4V2> for ArrayRegister<F64x2V2, 2> {
    fn cast_from(value: Storage<I32x4V2>) -> Storage<Self> {
        ArrayRegister(unsafe { arch::_mm_cvtepi32_2pdx_v1(value) })
    }
}

#[thermite_macros::inline_always]
impl crate::register::CastRegister<U32x4V2> for ArrayRegister<F64x2V2, 2> {
    fn cast_from(value: Storage<U32x4V2>) -> Storage<Self> {
        ArrayRegister(unsafe { arch::_mm_cvtepu32_2pdx_v1(value) })
    }
}

// At x16 only the 8-bit slot is still a native register; the 16-bit slot has
// become an `ArrayRegister` too, so the ladder derives its crossings.
impl_sign_cast_matrix_8_to_32_64! {
    [ArrayRegister<I32x4V2, 4>, ArrayRegister<U32x4V2, 4>, ArrayRegister<I64x2V2, 8>, ArrayRegister<U64x2V2, 8>,
        I8x16V2, U8x16V2],
}

// The 8 <-> 16 pairs.
impl_sign_cast_matrix_8_16! {
    [half16::I16x2V2, half16::U16x2V2, half8::I8x2V2, half8::U8x2V2],
    [half16::I16x4V2, half16::U16x4V2, half8::I8x4V2, half8::U8x4V2],
    [I16x8V2, U16x8V2, half8::I8x8V2, half8::U8x8V2],
    [ArrayRegister<I16x8V2, 2>, ArrayRegister<U16x8V2, 2>, I8x16V2, U8x16V2],
}

impl_cast_via! {
    // x8
    ArrayRegister<F32x4V2, 2> as I16x8V2 => via ArrayRegister<I32x4V2, 2>,
    ArrayRegister<F32x4V2, 2> as half8::I8x8V2 => via ArrayRegister<I32x4V2, 2>,
    ArrayRegister<F64x2V2, 4> as I16x8V2 => via ArrayRegister<I32x4V2, 2>,
    ArrayRegister<F64x2V2, 4> as half8::I8x8V2 => via ArrayRegister<I32x4V2, 2>,
    // x16
    ArrayRegister<F32x4V2, 4> as I8x16V2 => via ArrayRegister<I32x4V2, 4>,
    ArrayRegister<F64x2V2, 8> as ArrayRegister<I16x8V2, 2> => via ArrayRegister<I32x4V2, 4>,
    ArrayRegister<F64x2V2, 8> as I8x16V2 => via ArrayRegister<I32x4V2, 4>,
}

// float -> u16/u8 goes through i32: SSE has no f32 -> u32 conversion and f64 -> u64/i64
// is emulated.
impl_cast_via_signed! {
    // x8
    ArrayRegister<F32x4V2, 2> as U16x8V2 => via ArrayRegister<I32x4V2, 2> as ArrayRegister<U32x4V2, 2>,
    ArrayRegister<F32x4V2, 2> as half8::U8x8V2 => via ArrayRegister<I32x4V2, 2> as ArrayRegister<U32x4V2, 2>,
    ArrayRegister<F64x2V2, 4> as U16x8V2 => via ArrayRegister<I32x4V2, 2> as ArrayRegister<U32x4V2, 2>,
    ArrayRegister<F64x2V2, 4> as half8::U8x8V2 => via ArrayRegister<I32x4V2, 2> as ArrayRegister<U32x4V2, 2>,
    // x16
    ArrayRegister<F32x4V2, 4> as U8x16V2 => via ArrayRegister<I32x4V2, 4> as ArrayRegister<U32x4V2, 4>,
    ArrayRegister<F64x2V2, 8> as ArrayRegister<U16x8V2, 2> => via ArrayRegister<I32x4V2, 4> as ArrayRegister<U32x4V2, 4>,
    ArrayRegister<F64x2V2, 8> as U8x16V2 => via ArrayRegister<I32x4V2, 4> as ArrayRegister<U32x4V2, 4>,
}

impl_mask_casts! {
    // self casts
    I32x4V2 as I32x4V2 => identity, // i32x4 -> i32x4
    U32x4V2 as U32x4V2 => identity, // u32x4 -> u32x4
    I64x2V2 as I64x2V2 => identity, // i64x2 -> i64x2
    U64x2V2 as U64x2V2 => identity, // u64x2 -> u64x2
    F32x4V2 as F32x4V2 => identity, // f32x4 -> f32x4
    F64x2V2 as F64x2V2 => identity, // f64x2 -> f64x2

    // same-size integer casts
    I32x4V2 as U32x4V2 => identity, // i32x4 -> u32x4
    U32x4V2 as I32x4V2 => identity, // u32x4 -> i32x4
    I64x2V2 as U64x2V2 => identity, // i64x2 -> u64x2
    U64x2V2 as I64x2V2 => identity, // u64x2 -> i64x2
    I16x8V2 as I16x8V2 => identity, // i16x8 -> i16x8
    U16x8V2 as U16x8V2 => identity, // u16x8 -> u16x8
    I16x8V2 as U16x8V2 => identity, // i16x8 -> u16x8
    U16x8V2 as I16x8V2 => identity, // u16x8 -> i16x8
    I8x16V2 as I8x16V2 => identity, // i8x16 -> i8x16
    U8x16V2 as U8x16V2 => identity, // u8x16 -> u8x16
    I8x16V2 as U8x16V2 => identity, // i8x16 -> u8x16
    U8x16V2 as I8x16V2 => identity, // u8x16 -> i8x16

    // same-size float/integer casts
    I32x4V2 as F32x4V2 => _mm_castsi128_ps, // i32x4 -> f32x4
    U32x4V2 as F32x4V2 => _mm_castsi128_ps, // u32x4 -> f32x4
    I64x2V2 as F64x2V2 => _mm_castsi128_pd, // i64x2 -> f64x2
    U64x2V2 as F64x2V2 => _mm_castsi128_pd, // u64x2 -> f64x2
    F32x4V2 as I32x4V2 => _mm_castps_si128, // f32x4 -> i32x4
    F32x4V2 as U32x4V2 => _mm_castps_si128, // f32x4 -> u32x4
    F64x2V2 as I64x2V2 => _mm_castpd_si128, // f64x2 -> i64x2
    F64x2V2 as U64x2V2 => _mm_castpd_si128, // f64x2 -> u64x2
}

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
    F32x4V2, I32x4V2, U32x4V2, F64x2V2, I64x2V2, U64x2V2, I16x8V2, U16x8V2, I8x16V2, U8x16V2
);
