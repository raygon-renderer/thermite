//! Reduced (2- and 4-lane) 16-bit registers for the WASM backend and the cast/concat glue
//! bridging them, the native 128-bit `I16x8Wasm`/`U16x8Wasm`, and the 32-bit registers they
//! widen into. Mirrors the x86-v2 `half16.rs` structure with WASM intrinsics.

use generic_array::typenum::{U4, U6};

use super::arch;

use crate::register::{
    CastRegister, ConcatRegister, CoreRegister, ExtendRegister, IndexableRegister, NumericRegister, Register, Storage,
    array::ArrayRegister, reduced::ReducedRegister,
};

// --- saturating narrows into 16-bit ---

#[thermite_macros::inline_always]
impl CastRegister<super::I32x4Wasm> for I16x4Wasm {
    // i32x4 -> i16x4 via `i16x8.narrow_i32x4_s` (low half holds the result).
    fn saturating_cast_from(value: Storage<super::I32x4Wasm>) -> Storage<Self> {
        ReducedRegister::new(arch::i16x8_narrow_i32x4(value, value))
    }

    // --- x4 narrow i32 -> i16 (truncate low 16 bits per lane into the low 4 i16 lanes) ---
    #[rustfmt::skip]
    fn cast_from(value: Storage<super::I32x4Wasm>) -> Storage<Self> {
        ReducedRegister::new(arch::i8x16_shuffle::<
            0, 1, 4, 5, 8, 9, 12, 13, 0, 1, 2, 3, 4, 5, 6, 7,
        >(value, value))
    }
}
#[thermite_macros::inline_always]
impl CastRegister<super::U32x4Wasm> for U16x4Wasm {
    // u32x4 -> u16x4: clamp the high end, then take the low half of each lane.
    //
    // The direct lowering is `u16x8.narrow_i32x4_u`, but that reads its source
    // as _signed_, so it needs the unsigned clamp in front of it, and that pair
    // is miscompiled by LLVM as shipped in Rust 1.97.1. There, the intrinsic
    // lowers to `max_s(x, 0); min_s(x, 0xFFFF); narrow`, whose signed clamps
    // look redundant with our unsigned `min`; dropping the `min` leaves
    // `max_s(0xFFFF_FFFF, 0) == 0`, so `f32::MAX -> u8` came out `0` instead of
    // `255`. Nightly 1.99 emits the bare instruction and is unaffected.
    //
    // Truncating instead of saturating removes the hazard rather than working
    // around it: after the clamp every lane is within `[0, 0xFFFF]`, so the low
    // 16 bits ARE the saturated result, and no signed-source instruction is
    // involved for anything to fold against. It is also one instruction shorter.
    fn saturating_cast_from(value: Storage<super::U32x4Wasm>) -> Storage<Self> {
        <Self as CastRegister<super::U32x4Wasm>>::cast_from(arch::u32x4_min(value, arch::u32x4_splat(0xFFFF)))
    }

    #[rustfmt::skip]
    fn cast_from(value: Storage<super::U32x4Wasm>) -> Storage<Self> {
        ReducedRegister::new(arch::i8x16_shuffle::<
            0, 1, 4, 5, 8, 9, 12, 13, 0, 1, 2, 3, 4, 5, 6, 7,
        >(value, value))
    }
}

// WASM has no 64-bit narrow, so `i64 -> i16` clamps into range (register `min`/`max`) +
// truncating narrow.
macro_rules! sat_clamp_narrow16 {
    ($from:ty, $fe:ty, $ie:ty) => {
        #[inline(always)]
        fn saturating_cast_from(value: Storage<$from>) -> Storage<Self> {
            let lo = <$from as Register>::splat(<$ie>::MIN as $fe);
            let hi = <$from as Register>::splat(<$ie>::MAX as $fe);
            let clamped = <$from as NumericRegister>::min(<$from as NumericRegister>::max(value, lo), hi);
            <Self as CastRegister<$from>>::cast_from(clamped)
        }
    };
}

/// 2-lane signed 16-bit register, backed by the low 2 lanes of a 128-bit `I16x8Wasm`.
pub type I16x2Wasm = ReducedRegister<super::I16x8Wasm, U6>;
/// 2-lane unsigned 16-bit register, backed by the low 2 lanes of a 128-bit `U16x8Wasm`.
pub type U16x2Wasm = ReducedRegister<super::U16x8Wasm, U6>;
/// 4-lane signed 16-bit register, backed by the low 4 lanes of a 128-bit `I16x8Wasm`.
pub type I16x4Wasm = ReducedRegister<super::I16x8Wasm, U4>;
/// 4-lane unsigned 16-bit register, backed by the low 4 lanes of a 128-bit `U16x8Wasm`.
pub type U16x4Wasm = ReducedRegister<super::U16x8Wasm, U4>;

// ---------------------------------------------------------------------------------------
// x2 <- scalar, and x4 <- x2. The x2 halves keep their data in the low 32 bits. An i32x4
// shuffle merges two of them and moves the high pair down for `split`. The reduced
// registers are their own Mask, so the x4 <- x2 data concat also covers
// `FullConcatRegister`'s mask bound; the x2 <- bool rung is `impl_concat_bool_register2!`
// in `mod.rs`, and `ExtendRegister<i16> for I16x2Wasm` comes from the extend-from-scalar
// blanket in `register/reduced.rs`.
// ---------------------------------------------------------------------------------------

macro_rules! impl_x2_ladder16 {
    ($($e:ty: $x2:ty, $x4:ty, $full:ty, prefix: $p:ident),* $(,)?) => {$(paste::paste! {
        #[thermite_macros::inline_always]
        impl ConcatRegister<$e> for $x2 {
            fn concat(lo: Storage<$e>, hi: Storage<$e>) -> Storage<Self> {
                ReducedRegister::new(arch::[<$p _replace_lane>]::<1>(
                    arch::[<$p _replace_lane>]::<0>(<$full as CoreRegister>::EMPTY, lo),
                    hi,
                ))
            }

            fn split(value: Storage<Self>) -> (Storage<$e>, Storage<$e>) {
                (arch::[<$p _extract_lane>]::<0>(value.0), arch::[<$p _extract_lane>]::<1>(value.0))
            }
        }

        #[thermite_macros::inline_always]
        impl ConcatRegister<$x2> for $x4 {
            fn concat(lo: Storage<$x2>, hi: Storage<$x2>) -> Storage<Self> {
                ReducedRegister::new(arch::i32x4_shuffle::<0, 4, 1, 5>(lo.0, hi.0))
            }

            fn split(value: Storage<Self>) -> (Storage<$x2>, Storage<$x2>) {
                (
                    ReducedRegister::new(value.0),
                    ReducedRegister::new(arch::i32x4_shuffle::<1, 0, 0, 0>(value.0, value.0)),
                )
            }
        }

        #[thermite_macros::inline_always]
        impl ExtendRegister<$x2> for $x4 {
            fn extend(value: Storage<$x2>) -> Storage<Self> {
                // lanes 2.. of the source are dead, so clear them
                ReducedRegister::new(<$x2 as CoreRegister>::zeroupper(value).0)
            }
            fn extend_unspecified(value: Storage<$x2>) -> Storage<Self> {
                ReducedRegister::new(value.0)
            }

            fn narrow(value: Storage<Self>) -> Storage<$x2> {
                ReducedRegister::new(value.0)
            }
        }
    })*};
}

impl_x2_ladder16! {
    i16: I16x2Wasm, I16x4Wasm, super::I16x8Wasm, prefix: i16x8,
    u16: U16x2Wasm, U16x4Wasm, super::U16x8Wasm, prefix: u16x8,
}

// ---------------------------------------------------------------------------------------
// x8 <- x4 : build the native 8-lane register from two 4-lane reduced halves.
// Both halves live in the low 64 bits of their v128; an i64x2 shuffle merges them.
// ---------------------------------------------------------------------------------------

#[thermite_macros::inline_always]
impl ConcatRegister<I16x4Wasm> for super::I16x8Wasm {
    fn concat(lo: Storage<I16x4Wasm>, hi: Storage<I16x4Wasm>) -> Storage<Self> {
        arch::i64x2_shuffle::<0, 2>(lo.0, hi.0)
    }

    fn split(value: Storage<Self>) -> (Storage<I16x4Wasm>, Storage<I16x4Wasm>) {
        (
            ReducedRegister::new(value),
            ReducedRegister::new(arch::i64x2_shuffle::<1, 1>(value, value)),
        )
    }
}

// NOTE: `ExtendRegister<I16x4Wasm> for I16x8Wasm` is provided by the ReducedRegister blanket.

#[thermite_macros::inline_always]
impl ConcatRegister<U16x4Wasm> for super::U16x8Wasm {
    fn concat(lo: Storage<U16x4Wasm>, hi: Storage<U16x4Wasm>) -> Storage<Self> {
        arch::i64x2_shuffle::<0, 2>(lo.0, hi.0)
    }

    fn split(value: Storage<Self>) -> (Storage<U16x4Wasm>, Storage<U16x4Wasm>) {
        (
            ReducedRegister::new(value),
            ReducedRegister::new(arch::i64x2_shuffle::<1, 1>(value, value)),
        )
    }
}

// NOTE: `ExtendRegister<U16x4Wasm> for U16x8Wasm` is provided by the ReducedRegister blanket.

// ---------------------------------------------------------------------------------------
// Widen casts to 32-bit. x4: I16x4Wasm <-> I32x4Wasm.  x2: I16x2Wasm <-> I32x2Wasm.
// ---------------------------------------------------------------------------------------

// --- x4 widen i16 -> i32 (low 4 lanes of the reduced register) ---
#[thermite_macros::inline_always]
impl CastRegister<I16x4Wasm> for super::I32x4Wasm {
    fn cast_from(value: Storage<I16x4Wasm>) -> Storage<Self> {
        arch::i32x4_extend_low_i16x8(value.0)
    }
}

#[thermite_macros::inline_always]
impl CastRegister<U16x4Wasm> for super::U32x4Wasm {
    fn cast_from(value: Storage<U16x4Wasm>) -> Storage<Self> {
        arch::i32x4_extend_low_u16x8(value.0)
    }
}

// --- x2 widen i16 -> i32 (I16x2Wasm -> I32x2Wasm, both reduced) ---
#[thermite_macros::inline_always]
impl CastRegister<I16x2Wasm> for super::half::I32x2Wasm {
    fn cast_from(value: Storage<I16x2Wasm>) -> Storage<Self> {
        ReducedRegister::new(arch::i32x4_extend_low_i16x8(value.0))
    }
}

#[thermite_macros::inline_always]
impl CastRegister<U16x2Wasm> for super::half::U32x2Wasm {
    fn cast_from(value: Storage<U16x2Wasm>) -> Storage<Self> {
        ReducedRegister::new(arch::i32x4_extend_low_u16x8(value.0))
    }
}

// --- x2 narrow i32 -> i16 (I32x2Wasm -> I16x2Wasm): same lowering as the x4 pair ---
#[thermite_macros::inline_always]
impl CastRegister<super::half::I32x2Wasm> for I16x2Wasm {
    fn saturating_cast_from(value: Storage<super::half::I32x2Wasm>) -> Storage<Self> {
        ReducedRegister::new(arch::i16x8_narrow_i32x4(value.0, value.0))
    }

    #[rustfmt::skip]
    fn cast_from(value: Storage<super::half::I32x2Wasm>) -> Storage<Self> {
        ReducedRegister::new(arch::i8x16_shuffle::<
            0, 1, 4, 5, 8, 9, 12, 13, 0, 1, 2, 3, 4, 5, 6, 7,
        >(value.0, value.0))
    }
}

#[thermite_macros::inline_always]
impl CastRegister<super::half::U32x2Wasm> for U16x2Wasm {
    // Clamp then truncate. See `u32x4 -> u16x4` above for why not `u16x8.narrow_i32x4_u`.
    fn saturating_cast_from(value: Storage<super::half::U32x2Wasm>) -> Storage<Self> {
        <Self as CastRegister<super::half::U32x2Wasm>>::cast_from(ReducedRegister::new(arch::u32x4_min(
            value.0,
            arch::u32x4_splat(0xFFFF),
        )))
    }

    #[rustfmt::skip]
    fn cast_from(value: Storage<super::half::U32x2Wasm>) -> Storage<Self> {
        ReducedRegister::new(arch::i8x16_shuffle::<
            0, 1, 4, 5, 8, 9, 12, 13, 0, 1, 2, 3, 4, 5, 6, 7,
        >(value.0, value.0))
    }
}

// ---------------------------------------------------------------------------------------
// Widen/narrow casts to 64-bit (CastRegister = numeric widen / `as`-style narrow).
//
//   widen 16 -> 64: store the source words and rebuild each I64x2Wasm via `i64x2(a, b)`;
//     `as i64` sign-extends (signed source) or zero-extends (unsigned source).
//   narrow 64 -> 16: store each I64x2Wasm's lanes and rebuild via `i16x8(...)` truncating `as i16`.
//   x2:  I16x2Wasm <-> I64x2Wasm (native 2-lane, via `extend_low` / byte shuffle instead).
//   x4:  I16x4Wasm <-> ArrayRegister<I64x2Wasm, 2> (the wasm i64x4).
//   x8:  I16x8Wasm <-> ArrayRegister<I64x2Wasm, 4> (the wasm i64x8).
//   x16: ArrayRegister<I16x8Wasm, 2> <-> ArrayRegister<I64x2Wasm, 8> (i16x16 / i64x16).
// ---------------------------------------------------------------------------------------

#[inline(always)]
fn store_words(v: arch::v128) -> [i16; 8] {
    let mut arr = [0i16; 8];
    unsafe { arch::v128_store(arr.as_mut_ptr() as *mut _, v) };
    arr
}

#[inline(always)]
fn store_qwords(v: arch::v128) -> [i64; 2] {
    let mut arr = [0i64; 2];
    unsafe { arch::v128_store(arr.as_mut_ptr() as *mut _, v) };
    arr
}

// --- x2 widen i16 -> i64 (I16x2Wasm -> I64x2Wasm native, two chained `extend_low`) ---
#[thermite_macros::inline_always]
impl CastRegister<I16x2Wasm> for super::I64x2Wasm {
    fn cast_from(value: Storage<I16x2Wasm>) -> Storage<Self> {
        arch::i64x2_extend_low_i32x4(arch::i32x4_extend_low_i16x8(value.0))
    }
}
#[thermite_macros::inline_always]
impl CastRegister<U16x2Wasm> for super::U64x2Wasm {
    fn cast_from(value: Storage<U16x2Wasm>) -> Storage<Self> {
        arch::u64x2_extend_low_u32x4(arch::u32x4_extend_low_u16x8(value.0))
    }
}

// --- x2 narrow i64 -> i16 (I64x2Wasm native -> I16x2Wasm): gather the low word of each lane ---
#[thermite_macros::inline_always]
impl CastRegister<super::I64x2Wasm> for I16x2Wasm {
    #[rustfmt::skip]
    fn cast_from(value: Storage<super::I64x2Wasm>) -> Storage<Self> {
        ReducedRegister::new(arch::i8x16_shuffle::<
            0, 1, 8, 9, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
        >(value, value))
    }

    sat_clamp_narrow16!(super::I64x2Wasm, i64, i16);
}
#[thermite_macros::inline_always]
impl CastRegister<super::U64x2Wasm> for U16x2Wasm {
    #[rustfmt::skip]
    fn cast_from(value: Storage<super::U64x2Wasm>) -> Storage<Self> {
        ReducedRegister::new(arch::i8x16_shuffle::<
            0, 1, 8, 9, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
        >(value, value))
    }

    sat_clamp_narrow16!(super::U64x2Wasm, u64, u16);
}

// --- x4 widen i16 -> i64 (low 4 words -> two 2x i64 lanes) ---
#[thermite_macros::inline_always]
impl CastRegister<I16x4Wasm> for ArrayRegister<super::I64x2Wasm, 2> {
    fn cast_from(value: Storage<I16x4Wasm>) -> Storage<Self> {
        let a = store_words(value.0);
        ArrayRegister([
            arch::i64x2(a[0] as i64, a[1] as i64),
            arch::i64x2(a[2] as i64, a[3] as i64),
        ])
    }
}
#[thermite_macros::inline_always]
impl CastRegister<U16x4Wasm> for ArrayRegister<super::U64x2Wasm, 2> {
    fn cast_from(value: Storage<U16x4Wasm>) -> Storage<Self> {
        let a = store_words(value.0);
        ArrayRegister([
            arch::u64x2(a[0] as u16 as u64, a[1] as u16 as u64),
            arch::u64x2(a[2] as u16 as u64, a[3] as u16 as u64),
        ])
    }
}

// --- x4 narrow i64 -> i16 (word 0 of each of 4 lanes -> low 4 words) ---
#[thermite_macros::inline_always]
impl CastRegister<ArrayRegister<super::I64x2Wasm, 2>> for I16x4Wasm {
    fn cast_from(value: Storage<ArrayRegister<super::I64x2Wasm, 2>>) -> Storage<Self> {
        let a = store_qwords(value.0[0]);
        let b = store_qwords(value.0[1]);
        ReducedRegister::new(arch::i16x8(
            a[0] as i16,
            a[1] as i16,
            b[0] as i16,
            b[1] as i16,
            0,
            0,
            0,
            0,
        ))
    }

    sat_clamp_narrow16!(ArrayRegister<super::I64x2Wasm, 2>, i64, i16);
}
#[thermite_macros::inline_always]
impl CastRegister<ArrayRegister<super::U64x2Wasm, 2>> for U16x4Wasm {
    fn cast_from(value: Storage<ArrayRegister<super::U64x2Wasm, 2>>) -> Storage<Self> {
        let a = store_qwords(value.0[0]);
        let b = store_qwords(value.0[1]);
        ReducedRegister::new(arch::i16x8(
            a[0] as i16,
            a[1] as i16,
            b[0] as i16,
            b[1] as i16,
            0,
            0,
            0,
            0,
        ))
    }

    sat_clamp_narrow16!(ArrayRegister<super::U64x2Wasm, 2>, u64, u16);
}

// --- x8 widen i16 -> i64 (8 words -> four 2x i64 lanes) ---
#[thermite_macros::inline_always]
impl CastRegister<super::I16x8Wasm> for ArrayRegister<super::I64x2Wasm, 4> {
    fn cast_from(value: Storage<super::I16x8Wasm>) -> Storage<Self> {
        let a = store_words(value);
        ArrayRegister([
            arch::i64x2(a[0] as i64, a[1] as i64),
            arch::i64x2(a[2] as i64, a[3] as i64),
            arch::i64x2(a[4] as i64, a[5] as i64),
            arch::i64x2(a[6] as i64, a[7] as i64),
        ])
    }
}
#[thermite_macros::inline_always]
impl CastRegister<super::U16x8Wasm> for ArrayRegister<super::U64x2Wasm, 4> {
    fn cast_from(value: Storage<super::U16x8Wasm>) -> Storage<Self> {
        let a = store_words(value);
        ArrayRegister([
            arch::u64x2(a[0] as u16 as u64, a[1] as u16 as u64),
            arch::u64x2(a[2] as u16 as u64, a[3] as u16 as u64),
            arch::u64x2(a[4] as u16 as u64, a[5] as u16 as u64),
            arch::u64x2(a[6] as u16 as u64, a[7] as u16 as u64),
        ])
    }
}

// --- x16 widen i16 -> i64 (ArrayRegister<I16x8Wasm, 2> -> ArrayRegister<I64x2Wasm, 8>) ---
#[thermite_macros::inline_always]
impl CastRegister<ArrayRegister<super::I16x8Wasm, 2>> for ArrayRegister<super::I64x2Wasm, 8> {
    fn cast_from(value: Storage<ArrayRegister<super::I16x8Wasm, 2>>) -> Storage<Self> {
        unsafe {
            let lo = arch::widen_i16x8_to_4xi64x2(value.0[0]);
            let hi = arch::widen_i16x8_to_4xi64x2(value.0[1]);
            ArrayRegister([lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]])
        }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<ArrayRegister<super::U16x8Wasm, 2>> for ArrayRegister<super::U64x2Wasm, 8> {
    fn cast_from(value: Storage<ArrayRegister<super::U16x8Wasm, 2>>) -> Storage<Self> {
        unsafe {
            let lo = arch::widen_u16x8_to_4xu64x2(value.0[0]);
            let hi = arch::widen_u16x8_to_4xu64x2(value.0[1]);
            ArrayRegister([lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]])
        }
    }
}

// --- x16 narrow i64 -> i16 (ArrayRegister<I64x2Wasm, 8> -> ArrayRegister<I16x8Wasm, 2>) ---
#[thermite_macros::inline_always]
impl CastRegister<ArrayRegister<super::I64x2Wasm, 8>> for ArrayRegister<super::I16x8Wasm, 2> {
    fn cast_from(value: Storage<ArrayRegister<super::I64x2Wasm, 8>>) -> Storage<Self> {
        let v = value.0;
        unsafe {
            ArrayRegister([
                arch::narrow_4xi64x2_to_words([v[0], v[1], v[2], v[3]]),
                arch::narrow_4xi64x2_to_words([v[4], v[5], v[6], v[7]]),
            ])
        }
    }

    sat_clamp_narrow16!(ArrayRegister<super::I64x2Wasm, 8>, i64, i16);
}
#[thermite_macros::inline_always]
impl CastRegister<ArrayRegister<super::U64x2Wasm, 8>> for ArrayRegister<super::U16x8Wasm, 2> {
    fn cast_from(value: Storage<ArrayRegister<super::U64x2Wasm, 8>>) -> Storage<Self> {
        let v = value.0;
        unsafe {
            ArrayRegister([
                arch::narrow_4xi64x2_to_words([v[0], v[1], v[2], v[3]]),
                arch::narrow_4xi64x2_to_words([v[4], v[5], v[6], v[7]]),
            ])
        }
    }

    sat_clamp_narrow16!(ArrayRegister<super::U64x2Wasm, 8>, u64, u16);
}

// ---------------------------------------------------------------------------------------
// 16 <-> f32/f64 direct casts (widen low words to i32 then native i32<->float converts;
// narrow via truncating-saturating float -> i32 then the existing store-rebuild word narrows).
//   WIDEN  i16/u16 -> f32 = widen low 4 words to i32x4 then `f32x4_convert_i32x4` (exact).
//   NARROW f32 -> i16/u16 = `i32x4_trunc_sat_f32x4` (truncate-saturate) then rebuild low words.
//   WIDEN  i16/u16 -> f64 = widen to i32 then `f64x2_convert_low_i32x4` (2 lanes per F64x2, fan out).
//   NARROW f64 -> i16/u16 = `i32x4_trunc_sat_f64x2_zero` (truncate, low 2 lanes) then rebuild words.
// Unsigned 16-bit values fit in positive i32, so the signed i32->float convert is exact for them.
// The trunc_sat narrow matches the existing 32-bit wasm float->int cast path.
// ---------------------------------------------------------------------------------------

#[inline(always)]
fn store_dwords(v: arch::v128) -> [i32; 4] {
    let mut arr = [0i32; 4];
    unsafe { arch::v128_store(arr.as_mut_ptr() as *mut _, v) };
    arr
}
// --- x2 (I16x2Wasm <-> F32x2Wasm, both reduced) ---
#[thermite_macros::inline_always]
impl CastRegister<I16x2Wasm> for super::half::F32x2Wasm {
    fn cast_from(value: Storage<I16x2Wasm>) -> Storage<Self> {
        ReducedRegister::new(arch::f32x4_convert_i32x4(arch::i32x4_extend_low_i16x8(value.0)))
    }
}
#[thermite_macros::inline_always]
impl CastRegister<U16x2Wasm> for super::half::F32x2Wasm {
    fn cast_from(value: Storage<U16x2Wasm>) -> Storage<Self> {
        ReducedRegister::new(arch::f32x4_convert_i32x4(arch::i32x4_extend_low_u16x8(value.0)))
    }
}

// --- x2 (I16x2Wasm <-> F64x2Wasm native) ---
#[thermite_macros::inline_always]
impl CastRegister<I16x2Wasm> for super::F64x2Wasm {
    fn cast_from(value: Storage<I16x2Wasm>) -> Storage<Self> {
        arch::f64x2_convert_low_i32x4(arch::i32x4_extend_low_i16x8(value.0))
    }
}
#[thermite_macros::inline_always]
impl CastRegister<U16x2Wasm> for super::F64x2Wasm {
    fn cast_from(value: Storage<U16x2Wasm>) -> Storage<Self> {
        arch::f64x2_convert_low_i32x4(arch::i32x4_extend_low_u16x8(value.0))
    }
}

// --- x4 (I16x4Wasm <-> F32x4Wasm native) ---
#[thermite_macros::inline_always]
impl CastRegister<I16x4Wasm> for super::F32x4Wasm {
    fn cast_from(value: Storage<I16x4Wasm>) -> Storage<Self> {
        arch::f32x4_convert_i32x4(arch::i32x4_extend_low_i16x8(value.0))
    }
}
#[thermite_macros::inline_always]
impl CastRegister<U16x4Wasm> for super::F32x4Wasm {
    fn cast_from(value: Storage<U16x4Wasm>) -> Storage<Self> {
        arch::f32x4_convert_i32x4(arch::i32x4_extend_low_u16x8(value.0))
    }
}

// --- x4 (I16x4Wasm <-> ArrayRegister<F64x2Wasm, 2>) ---
#[thermite_macros::inline_always]
impl CastRegister<I16x4Wasm> for ArrayRegister<super::F64x2Wasm, 2> {
    fn cast_from(value: Storage<I16x4Wasm>) -> Storage<Self> {
        unsafe { ArrayRegister(arch::i32x4_to_2xf64x2(arch::i32x4_extend_low_i16x8(value.0))) }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<U16x4Wasm> for ArrayRegister<super::F64x2Wasm, 2> {
    fn cast_from(value: Storage<U16x4Wasm>) -> Storage<Self> {
        unsafe { ArrayRegister(arch::i32x4_to_2xf64x2(arch::i32x4_extend_low_u16x8(value.0))) }
    }
}

// --- x8 (I16x8Wasm native <-> ArrayRegister<F32x4Wasm, 2>) ---
#[thermite_macros::inline_always]
impl CastRegister<super::I16x8Wasm> for ArrayRegister<super::F32x4Wasm, 2> {
    fn cast_from(value: Storage<super::I16x8Wasm>) -> Storage<Self> {
        let lo = arch::i32x4_extend_low_i16x8(value);
        let hi = arch::i32x4_extend_low_i16x8(arch::i64x2_shuffle::<1, 1>(value, value));
        ArrayRegister([arch::f32x4_convert_i32x4(lo), arch::f32x4_convert_i32x4(hi)])
    }
}
#[thermite_macros::inline_always]
impl CastRegister<super::U16x8Wasm> for ArrayRegister<super::F32x4Wasm, 2> {
    fn cast_from(value: Storage<super::U16x8Wasm>) -> Storage<Self> {
        let lo = arch::i32x4_extend_low_u16x8(value);
        let hi = arch::i32x4_extend_low_u16x8(arch::i64x2_shuffle::<1, 1>(value, value));
        ArrayRegister([arch::f32x4_convert_i32x4(lo), arch::f32x4_convert_i32x4(hi)])
    }
}

// --- x8 (I16x8Wasm native <-> ArrayRegister<F64x2Wasm, 4>) ---
#[thermite_macros::inline_always]
impl CastRegister<super::I16x8Wasm> for ArrayRegister<super::F64x2Wasm, 4> {
    fn cast_from(value: Storage<super::I16x8Wasm>) -> Storage<Self> {
        unsafe {
            let lo = arch::i32x4_extend_low_i16x8(value);
            let hi = arch::i32x4_extend_low_i16x8(arch::i64x2_shuffle::<1, 1>(value, value));
            let a = arch::i32x4_to_2xf64x2(lo);
            let b = arch::i32x4_to_2xf64x2(hi);
            ArrayRegister([a[0], a[1], b[0], b[1]])
        }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<super::U16x8Wasm> for ArrayRegister<super::F64x2Wasm, 4> {
    fn cast_from(value: Storage<super::U16x8Wasm>) -> Storage<Self> {
        unsafe {
            let lo = arch::i32x4_extend_low_u16x8(value);
            let hi = arch::i32x4_extend_low_u16x8(arch::i64x2_shuffle::<1, 1>(value, value));
            let a = arch::i32x4_to_2xf64x2(lo);
            let b = arch::i32x4_to_2xf64x2(hi);
            ArrayRegister([a[0], a[1], b[0], b[1]])
        }
    }
}

// --- x16 16 <-> f32: ArrayRegister<I16x8Wasm, 2> <-> ArrayRegister<F32x4Wasm, 4> is provided
//     by the ArrayRegister 2<->4 reshape cast blanket (array.rs), so no explicit impl. ---

// --- x16 (ArrayRegister<I16x8Wasm, 2> <-> ArrayRegister<F64x2Wasm, 8>) ---
#[thermite_macros::inline_always]
impl CastRegister<ArrayRegister<super::I16x8Wasm, 2>> for ArrayRegister<super::F64x2Wasm, 8> {
    fn cast_from(value: Storage<ArrayRegister<super::I16x8Wasm, 2>>) -> Storage<Self> {
        let v = value.0;
        unsafe {
            let q0 = arch::i32x4_extend_low_i16x8(v[0]);
            let q1 = arch::i32x4_extend_low_i16x8(arch::i64x2_shuffle::<1, 1>(v[0], v[0]));
            let q2 = arch::i32x4_extend_low_i16x8(v[1]);
            let q3 = arch::i32x4_extend_low_i16x8(arch::i64x2_shuffle::<1, 1>(v[1], v[1]));
            let a = arch::i32x4_to_2xf64x2(q0);
            let b = arch::i32x4_to_2xf64x2(q1);
            let c = arch::i32x4_to_2xf64x2(q2);
            let d = arch::i32x4_to_2xf64x2(q3);
            ArrayRegister([a[0], a[1], b[0], b[1], c[0], c[1], d[0], d[1]])
        }
    }
}
#[thermite_macros::inline_always]
impl CastRegister<ArrayRegister<super::U16x8Wasm, 2>> for ArrayRegister<super::F64x2Wasm, 8> {
    fn cast_from(value: Storage<ArrayRegister<super::U16x8Wasm, 2>>) -> Storage<Self> {
        let v = value.0;
        unsafe {
            let q0 = arch::i32x4_extend_low_u16x8(v[0]);
            let q1 = arch::i32x4_extend_low_u16x8(arch::i64x2_shuffle::<1, 1>(v[0], v[0]));
            let q2 = arch::i32x4_extend_low_u16x8(v[1]);
            let q3 = arch::i32x4_extend_low_u16x8(arch::i64x2_shuffle::<1, 1>(v[1], v[1]));
            let a = arch::i32x4_to_2xf64x2(q0);
            let b = arch::i32x4_to_2xf64x2(q1);
            let c = arch::i32x4_to_2xf64x2(q2);
            let d = arch::i32x4_to_2xf64x2(q3);
            ArrayRegister([a[0], a[1], b[0], b[1], c[0], c[1], d[0], d[1]])
        }
    }
}

// Gather/scatter for the reduced 16-bit registers (indexed by the native 4-lane index types)
// falls back to scalar; only the cross-type index markers are needed.
impl IndexableRegister<<super::super::Wasm as crate::simd::Simd>::u32x4> for I16x4Wasm {}
impl IndexableRegister<<super::super::Wasm as crate::simd::Simd>::u32x4> for U16x4Wasm {}
impl IndexableRegister<<super::super::Wasm as crate::simd::Simd>::u64x4> for I16x4Wasm {}
impl IndexableRegister<<super::super::Wasm as crate::simd::Simd>::u64x4> for U16x4Wasm {}
impl IndexableRegister<<super::super::Wasm as crate::simd::Simd>::i32x4> for I16x4Wasm {}
impl IndexableRegister<<super::super::Wasm as crate::simd::Simd>::i32x4> for U16x4Wasm {}
impl IndexableRegister<<super::super::Wasm as crate::simd::Simd>::i64x4> for I16x4Wasm {}
impl IndexableRegister<<super::super::Wasm as crate::simd::Simd>::i64x4> for U16x4Wasm {}
