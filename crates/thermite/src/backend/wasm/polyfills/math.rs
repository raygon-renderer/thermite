use super::*;

/// IEEE `minNum`/`maxNum`: the wasm instruction (which orders the signed zeros but
/// propagates NaN), then the other operand wherever one is NaN.
macro_rules! decl_num_min_max {
    ($($name:ident => $op:ident, $ne:ident;)*) => {$(
        #[inline(always)]
        pub fn $name(a: v128, b: v128) -> v128 {
            let r = $op(a, b);
            let r = v128_bitselect(b, r, $ne(a, a));
            v128_bitselect(a, r, $ne(b, b))
        }
    )*};
}

decl_num_min_max! {
    wasm_minnum_f32x4 => f32x4_min, f32x4_ne;
    wasm_maxnum_f32x4 => f32x4_max, f32x4_ne;
    wasm_minnum_f64x2 => f64x2_min, f64x2_ne;
    wasm_maxnum_f64x2 => f64x2_max, f64x2_ne;
}

// ---------------------------------------------------------------------------
// 32-bit integer division through f64, two lanes per `f64x2.div`
// ---------------------------------------------------------------------------

/// Truncating `i32` division through f64, exact for every pair: a non-integer
/// quotient is at least `1 / |b|` from an integer, and one f64 rounding moves it at
/// most `2^-21 / |b|`. wasm's truncating convert saturates, so `MIN / -1` (`2^31`)
/// gives `MAX`; subtracting the all-ones overflow mask wraps it to `MIN`. A zero
/// divisor's infinity or NaN is masked to `x / 0 == 0`.
#[inline(always)]
pub fn wasm_div_i32x4(a: v128, b: v128) -> v128 {
    let lo = i32x4_trunc_sat_f64x2_zero(f64x2_div(f64x2_convert_low_i32x4(a), f64x2_convert_low_i32x4(b)));
    let hi = i32x4_trunc_sat_f64x2_zero(f64x2_div(
        f64x2_convert_low_i32x4(i32x4_shuffle::<2, 3, 2, 3>(a, a)),
        f64x2_convert_low_i32x4(i32x4_shuffle::<2, 3, 2, 3>(b, b)),
    ));
    let q = i64x2_shuffle::<0, 2>(lo, hi);
    let ovf = v128_and(i32x4_eq(a, i32x4_splat(i32::MIN)), i32x4_eq(b, i32x4_splat(-1)));
    v128_andnot(i32x4_sub(q, ovf), i32x4_eq(b, i32x4_splat(0)))
}

/// Truncating `u32` division through f64: wasm converts unsigned lanes directly,
/// and the quotient never leaves `[0, 2^32)`. A zero divisor's saturated `MAX`
/// (from `+inf`) or 0 (from NaN) is masked to `x / 0 == 0`.
#[inline(always)]
pub fn wasm_div_u32x4(a: v128, b: v128) -> v128 {
    let lo = u32x4_trunc_sat_f64x2_zero(f64x2_div(f64x2_convert_low_u32x4(a), f64x2_convert_low_u32x4(b)));
    let hi = u32x4_trunc_sat_f64x2_zero(f64x2_div(
        f64x2_convert_low_u32x4(i32x4_shuffle::<2, 3, 2, 3>(a, a)),
        f64x2_convert_low_u32x4(i32x4_shuffle::<2, 3, 2, 3>(b, b)),
    ));
    v128_andnot(i64x2_shuffle::<0, 2>(lo, hi), i32x4_eq(b, i32x4_splat(0)))
}

/// Truncating `u8` division through `f32x4.div`. wasm has no reciprocal estimate,
/// but f32 division of 8-bit integers is exact (one rounding moves `a / b` far less
/// than its `1 / b` gap to an integer). A zero divisor saturates to `MAX` through
/// the narrows, so it is masked to `x / 0 == 0`.
#[inline(always)]
pub fn wasm_div_u8x16(a: v128, b: v128) -> v128 {
    macro_rules! chunk {
        ($a:expr, $b:expr) => {
            i32x4_trunc_sat_f32x4(f32x4_div(f32x4_convert_i32x4($a), f32x4_convert_i32x4($b)))
        };
    }

    let (alo, blo) = (u16x8_extend_low_u8x16(a), u16x8_extend_low_u8x16(b));
    let q0 = i16x8_narrow_i32x4(
        chunk!(u32x4_extend_low_u16x8(alo), u32x4_extend_low_u16x8(blo)),
        chunk!(u32x4_extend_high_u16x8(alo), u32x4_extend_high_u16x8(blo)),
    );
    let (ahi, bhi) = (u16x8_extend_high_u8x16(a), u16x8_extend_high_u8x16(b));
    let q1 = i16x8_narrow_i32x4(
        chunk!(u32x4_extend_low_u16x8(ahi), u32x4_extend_low_u16x8(bhi)),
        chunk!(u32x4_extend_high_u16x8(ahi), u32x4_extend_high_u16x8(bhi)),
    );
    v128_andnot(u8x16_narrow_i16x8(q0, q1), i8x16_eq(b, i8x16_splat(0)))
}

/// Truncating `i8` division through `f32x4.div`, exact for every pair (as
/// [`wasm_div_u8x16`]), on sign-extended lanes. The quotient's low byte is the
/// result: the `i16` narrow is exact on `[-128, 128]`, `& 0xFF` keeps the low byte
/// and the unsigned narrow passes it through, so `MIN / -1` (`128`) keeps `0x80`,
/// the wrapped `MIN`. A zero divisor saturates (`+-inf` to `MAX`/`MIN`), so it is
/// masked to `x / 0 == 0`.
#[inline(always)]
pub fn wasm_div_i8x16(a: v128, b: v128) -> v128 {
    macro_rules! chunk {
        ($a:expr, $b:expr) => {
            i32x4_trunc_sat_f32x4(f32x4_div(f32x4_convert_i32x4($a), f32x4_convert_i32x4($b)))
        };
    }

    let lo8 = u16x8_splat(0xFF);
    let (alo, blo) = (i16x8_extend_low_i8x16(a), i16x8_extend_low_i8x16(b));
    let q0 = i16x8_narrow_i32x4(
        chunk!(i32x4_extend_low_i16x8(alo), i32x4_extend_low_i16x8(blo)),
        chunk!(i32x4_extend_high_i16x8(alo), i32x4_extend_high_i16x8(blo)),
    );
    let (ahi, bhi) = (i16x8_extend_high_i8x16(a), i16x8_extend_high_i8x16(b));
    let q1 = i16x8_narrow_i32x4(
        chunk!(i32x4_extend_low_i16x8(ahi), i32x4_extend_low_i16x8(bhi)),
        chunk!(i32x4_extend_high_i16x8(ahi), i32x4_extend_high_i16x8(bhi)),
    );
    let q = u8x16_narrow_i16x8(v128_and(q0, lo8), v128_and(q1, lo8));
    v128_andnot(q, i8x16_eq(b, i8x16_splat(0)))
}

/// Truncating `i16` division through `f32x4.div`, exact for every pair: a
/// non-integer quotient is at least `1 / |b|` from an integer, and one f32
/// rounding moves it at most `2^-8 / |b|`. Even lanes enter as `x << 16`, odd lanes
/// as `x & 0xFFFF0000`: both are the value times `2^16`, and the scale cancels.
///
/// The low half of each dword quotient is the result, so `MIN / -1` (`32768`)
/// keeps `0x8000`, the wrapped `MIN`. A zero divisor saturates (`+inf` to `MAX`),
/// so it is masked to `x / 0 == 0`.
#[inline(always)]
pub fn wasm_div_i16x8(a: v128, b: v128) -> v128 {
    let hi = u32x4_splat(0xFFFF_0000);
    let even = i32x4_trunc_sat_f32x4(f32x4_div(
        f32x4_convert_i32x4(i32x4_shl(a, 16)),
        f32x4_convert_i32x4(i32x4_shl(b, 16)),
    ));
    let odd = i32x4_trunc_sat_f32x4(f32x4_div(
        f32x4_convert_i32x4(v128_and(a, hi)),
        f32x4_convert_i32x4(v128_and(b, hi)),
    ));
    let q = i16x8_shuffle::<0, 9, 2, 11, 4, 13, 6, 15>(even, i32x4_shl(odd, 16));
    v128_andnot(q, i16x8_eq(b, i16x8_splat(0)))
}

/// Truncating `u16` division through `f32x4.div`, exact as [`wasm_div_i16x8`]
/// (`2^-7 / b`). Even lanes enter as `x & 0xFFFF`, odd lanes as `x >> 16`. A zero
/// divisor is masked to `x / 0 == 0`.
#[inline(always)]
pub fn wasm_div_u16x8(a: v128, b: v128) -> v128 {
    let lo = u32x4_splat(0xFFFF);
    let even = i32x4_trunc_sat_f32x4(f32x4_div(
        f32x4_convert_i32x4(v128_and(a, lo)),
        f32x4_convert_i32x4(v128_and(b, lo)),
    ));
    let odd = i32x4_trunc_sat_f32x4(f32x4_div(
        f32x4_convert_i32x4(u32x4_shr(a, 16)),
        f32x4_convert_i32x4(u32x4_shr(b, 16)),
    ));
    let q = i16x8_shuffle::<0, 9, 2, 11, 4, 13, 6, 15>(even, i32x4_shl(odd, 16));
    v128_andnot(q, i16x8_eq(b, i16x8_splat(0)))
}

// ---------------------------------------------------------------------------
// Runtime detection: are the relaxed madd instructions true fused FMAs?
//
// `f32x4/f64x2_relaxed_madd`/`_nmadd` are allowed to be either a fused
// multiply-add or a separate multiply-then-add, chosen by the engine. The
// relaxed-simd spec resolves that nondeterminism at module instantiation (the
// `fpenv` model): a given relaxed instruction behaves as one fixed function
// for the lifetime of the instance, so a one-time canary check is sound.
//
// When the engine fuses (any host whose CPU has hardware FMA, so the common
// case), a fused relaxed madd is simply a hardware FMA: `mul_add` can be a single
// instruction, bit-identical to the round-to-odd emulation. Both
// branches produce the same bits, so this dispatch trades only speed, never
// results or reproducibility.
//
// The canaries force runtime evaluation with `black_box` (a constant-folded
// relaxed op could resolve to either semantic at compile time) and also
// require subnormal inputs/outputs to survive, so an engine that flushes
// denormals in its relaxed ops is conservatively treated as unfused.
// ---------------------------------------------------------------------------

const RELAXED_CHECKED: u8 = 1;
const RELAXED_F64_MADD_FUSED: u8 = 2;
const RELAXED_F64_NMADD_FUSED: u8 = 4;
const RELAXED_F32_MADD_FUSED: u8 = 8;
const RELAXED_F32_NMADD_FUSED: u8 = 16;

/// Written exactly once, by [`detect_relaxed_fma`] from the pre-`main` ctor
/// (single-threaded by construction: wasm threads can only be spawned after
/// `_start`, so every read happens-after the sole write, no data race). A
/// plain (non-atomic) static because LICM refuses to hoist even relaxed
/// atomic loads out of loops, while the plain load is loop-invariant-hoistable.
static mut RELAXED_FMA: u8 = 0;

/// Pre-`main` initializer for the relaxed-FMA detection: the linker collects
/// `.init_array` entries into `__wasm_call_ctors`, which wasi-libc's
/// `_start`/`_initialize` runs before user code. Running the canaries here
/// (instead of lazily on first use) keeps the flag read path call-free, so the
/// load is loop-invariant and hoistable out of hot loops.
///
/// It lives beside `RELAXED_FMA` on purpose. The linker only keeps a `#[used]`
/// static if its object file is pulled in, and every flag read references
/// `RELAXED_FMA`, so sharing its module keeps the two in one object. Placed in
/// lib.rs, debug builds (many codegen units) dropped it and never detected FMA.
///
/// Embedders that never invoke `__wasm_call_ctors` leave the flags zeroed:
/// `mul_add` then takes the (bit-identical, slower) emulation on every call.
#[used]
#[unsafe(link_section = ".init_array")]
static INIT_RELAXED_FMA: extern "C" fn() = {
    extern "C" fn init() {
        detect_relaxed_fma();
    }
    init
};

/// Runs the canaries and caches the flags. Invoked from the `.init_array`
/// ctor above (before `main`, via `__wasm_call_ctors`), not lazily from
/// the read path: a detect call on the read path would sit inside callers'
/// loops and block LICM from hoisting the flag load (its store to
/// `RELAXED_FMA` defeats the aliasing analysis, measured on a Horner loop).
/// Embedders that skip `__wasm_call_ctors` leave the flags at 0 and take the
/// (bit-identical, slower) emulation on every call.
pub(crate) fn detect_relaxed_fma() -> u8 {
    use core::hint::black_box;

    // `2^e` for a normal result, exact at every opt level: `powi` needs `std`, and its unfolded
    // form takes the reciprocal of `2^-e`, which overflows for the subnormal powers.
    const fn exp2_64(e: i32) -> f64 {
        f64::from_bits(((f64::MAX_EXP - 1 + e) as u64) << (f64::MANTISSA_DIGITS - 1))
    }
    const fn exp2_32(e: i32) -> f32 {
        f32::from_bits(((f32::MAX_EXP - 1 + e) as u32) << (f32::MANTISSA_DIGITS - 1))
    }

    let mut flags = RELAXED_CHECKED;

    // f64: a * b = 1 - 2^-54 exactly, the midpoint between 1 - 2^-53 and 1.
    // Fused: (a*b) - 1 = -2^-54 exactly. Unfused: RN(a*b) = 1 (ties-even),
    // then 1 - 1 = 0.
    let a = black_box(f64x2_splat(1.0 + exp2_64(-27)));
    let b = black_box(f64x2_splat(1.0 - exp2_64(-27)));
    let fused_64 = f64x2_extract_lane::<0>(f64x2_relaxed_madd(a, b, f64x2_splat(-1.0))) == -exp2_64(-54);
    let nfused_64 = f64x2_extract_lane::<0>(f64x2_relaxed_nmadd(a, b, f64x2_splat(1.0))) == exp2_64(-54);

    // Subnormal guards: inputs must not be DAZed, subnormal results must not
    // be FTZed, or the "fused" answer is not a true FMA.
    let min_sub = black_box(f64x2_splat(f64::from_bits(1)));
    let tiny = black_box(f64x2_splat(exp2_64(-537)));
    let sub_in = f64x2_extract_lane::<0>(f64x2_relaxed_madd(
        min_sub,
        black_box(f64x2_splat(1.0)),
        f64x2_splat(0.0),
    )) == f64::from_bits(1);
    // 2^-537 * 2^-537 = 2^-1074, the smallest subnormal.
    let sub_out = f64x2_extract_lane::<0>(f64x2_relaxed_madd(tiny, tiny, f64x2_splat(0.0))) == f64::from_bits(1);
    let nsub_in = f64x2_extract_lane::<0>(f64x2_relaxed_nmadd(
        min_sub,
        black_box(f64x2_splat(-1.0)),
        f64x2_splat(0.0),
    )) == f64::from_bits(1);

    if fused_64 && sub_in && sub_out {
        flags |= RELAXED_F64_MADD_FUSED;
    }
    if nfused_64 && nsub_in && sub_out {
        flags |= RELAXED_F64_NMADD_FUSED;
    }

    // f32: a * b = (1 + 2^-12)^2 = 1 + 2^-11 + 2^-24 exactly, the midpoint between
    // 1 + 2^-11 and the next f32 up (ulp 2^-23). Fused: (a*b) - 1 = 2^-11 + 2^-24.
    // Unfused: RN(a*b) = 1 + 2^-11 (ties-even), then 2^-11. (The f64 pair's analogue,
    // 1 - 2^-24, is exactly representable in f32, so it cannot tell the two apart.)
    let a = black_box(f32x4_splat(1.0 + exp2_32(-12)));
    let residue = exp2_32(-11) + exp2_32(-24);
    let fused_32 = f32x4_extract_lane::<0>(f32x4_relaxed_madd(a, a, f32x4_splat(-1.0))) == residue;
    let nfused_32 = f32x4_extract_lane::<0>(f32x4_relaxed_nmadd(a, a, f32x4_splat(1.0))) == -residue;

    let min_sub = black_box(f32x4_splat(f32::from_bits(1)));
    let tiny_a = black_box(f32x4_splat(exp2_32(-75)));
    let tiny_b = black_box(f32x4_splat(exp2_32(-74)));
    let sub_in = f32x4_extract_lane::<0>(f32x4_relaxed_madd(
        min_sub,
        black_box(f32x4_splat(1.0)),
        f32x4_splat(0.0),
    )) == f32::from_bits(1);
    // 2^-75 * 2^-74 = 2^-149, the smallest subnormal.
    let sub_out = f32x4_extract_lane::<0>(f32x4_relaxed_madd(tiny_a, tiny_b, f32x4_splat(0.0))) == f32::from_bits(1);
    let nsub_in = f32x4_extract_lane::<0>(f32x4_relaxed_nmadd(
        min_sub,
        black_box(f32x4_splat(-1.0)),
        f32x4_splat(0.0),
    )) == f32::from_bits(1);

    if fused_32 && sub_in && sub_out {
        flags |= RELAXED_F32_MADD_FUSED;
    }
    if nfused_32 && nsub_in && sub_out {
        flags |= RELAXED_F32_NMADD_FUSED;
    }

    // SAFETY: sole write, pre-main, single-threaded (see RELAXED_FMA).
    unsafe { *(&raw mut RELAXED_FMA) = flags };
    flags
}

/// Cached relaxed-FMA capability flags, written once by the pre-main ctor.
/// Call-free and non-atomic by design so the load is loop-invariant and
/// hoistable (see `RELAXED_FMA`).
#[inline(always)]
fn relaxed_fma_flags() -> u8 {
    // SAFETY: read-only after the single pre-main write (see RELAXED_FMA).
    unsafe { *(&raw const RELAXED_FMA) }
}

/// Whether `f64x2_relaxed_nmadd` is a true fused FMA on this engine, for kernels that
/// pick a whole algorithm by it rather than one operation.
#[inline(always)]
pub fn f64x2_nmadd_is_fused() -> bool {
    relaxed_fma_flags() & RELAXED_F64_NMADD_FUSED != 0
}

/// Whether `f32x4_relaxed_nmadd` is a true fused FMA on this engine, see
/// [`f64x2_nmadd_is_fused`].
#[inline(always)]
pub fn f32x4_nmadd_is_fused() -> bool {
    relaxed_fma_flags() & RELAXED_F32_NMADD_FUSED != 0
}

// The emulation arms are outlined with `#[inline(never)]`. simd128 is baseline
// on this target, so an outlined fn loses no target_feature, and the usual
// `#[inline(always)]` rule does not apply. Inlined, they bloated a Horner loop
// to ~1000 wasm lines around what should be a load + branch + relaxed_madd
// body, which hurts the JIT.

#[inline(never)]
fn f64x2_fmadd_emulated(x: v128, m: v128, a: v128) -> v128 {
    crate::backend::generic::polyfills::fmadd_ro::<crate::backend::wasm::registers::F64x2Wasm>(x, m, a)
}

#[inline(never)]
fn f32x4_fmadd_emulated(x: v128, m: v128, a: v128) -> v128 {
    crate::backend::generic::polyfills::fmadd_widen_ro::<crate::backend::wasm::registers::F32x4Wasm>(x, m, a)
}

/// `x*m + a` with a true single rounding: the engine's relaxed madd when it is
/// a true fused FMA (single instruction), else the round-to-odd emulation.
/// Both branches are bit-identical for every input, so which one runs only
/// affects speed.
#[inline(always)]
pub fn f64x2_fmadd_auto(x: v128, m: v128, a: v128) -> v128 {
    if relaxed_fma_flags() & RELAXED_F64_MADD_FUSED != 0 {
        f64x2_relaxed_madd(x, m, a)
    } else {
        f64x2_fmadd_emulated(x, m, a)
    }
}

/// `-(x*m) + a`, single-rounded, see [`f64x2_fmadd_auto`].
#[inline(always)]
pub fn f64x2_fnmadd_auto(x: v128, m: v128, a: v128) -> v128 {
    if relaxed_fma_flags() & RELAXED_F64_NMADD_FUSED != 0 {
        f64x2_relaxed_nmadd(x, m, a)
    } else {
        f64x2_fmadd_emulated(f64x2_neg(x), m, a)
    }
}

/// `x*m + a` with a true single rounding, see [`f64x2_fmadd_auto`].
#[inline(always)]
pub fn f32x4_fmadd_auto(x: v128, m: v128, a: v128) -> v128 {
    if relaxed_fma_flags() & RELAXED_F32_MADD_FUSED != 0 {
        f32x4_relaxed_madd(x, m, a)
    } else {
        f32x4_fmadd_emulated(x, m, a)
    }
}

/// `-(x*m) + a`, single-rounded, see [`f64x2_fmadd_auto`].
#[inline(always)]
pub fn f32x4_fnmadd_auto(x: v128, m: v128, a: v128) -> v128 {
    if relaxed_fma_flags() & RELAXED_F32_NMADD_FUSED != 0 {
        f32x4_relaxed_nmadd(x, m, a)
    } else {
        f32x4_fmadd_emulated(f32x4_neg(x), m, a)
    }
}

#[inline(always)]
pub fn f32x4_maddx(x: v128, m: v128, a: v128) -> v128 {
    // 1. Split 128-bit packed float (4 lanes) into two sets of doubles (2 lanes each)

    // Low 2 floats -> doubles (Lanes 0, 1)
    // Equivalent to: _mm_cvtps_pd(x)
    let x_lo = f64x2_promote_low_f32x4(x);
    let m_lo = f64x2_promote_low_f32x4(m);
    let a_lo = f64x2_promote_low_f32x4(a);

    // High 2 floats -> doubles
    // We shuffle lanes 2,3 to positions 0,1, then promote.
    // Equivalent to: _mm_cvtps_pd(_mm_movehl_ps(x, x))
    let x_hi_src = i32x4_shuffle::<2, 3, 2, 3>(x, x);
    let m_hi_src = i32x4_shuffle::<2, 3, 2, 3>(m, m);
    let a_hi_src = i32x4_shuffle::<2, 3, 2, 3>(a, a);

    let x_hi = f64x2_promote_low_f32x4(x_hi_src);
    let m_hi = f64x2_promote_low_f32x4(m_hi_src);
    let a_hi = f64x2_promote_low_f32x4(a_hi_src);

    // 2. Perform operation in f64
    let res_lo = f64x2_add(f64x2_mul(x_lo, m_lo), a_lo);
    let res_hi = f64x2_add(f64x2_mul(x_hi, m_hi), a_hi);

    // 3. Convert back to f32.
    // f32x4_demote_f64x2_zero converts [f64; 2] to [f32; 2] and fills the upper 64 bits with zero.
    // Result format: [A, B, 0, 0]
    let out_lo = f32x4_demote_f64x2_zero(res_lo);
    let out_hi = f32x4_demote_f64x2_zero(res_hi);

    // 4. Shuffle high results back into the upper lanes
    // We take the lower 2 lanes from out_lo (indices 0, 1)
    // And the lower 2 lanes from out_hi (indices 4, 5 referring to the second arg)
    // Equivalent to: _mm_movelh_ps(out_lo, out_hi)
    i32x4_shuffle::<0, 1, 4, 5>(out_lo, out_hi)
}

#[inline(always)]
pub fn f64x2_maddx(x: v128, m: v128, a: v128) -> v128 {
    // Constants for Veltkamp's splitting (2^27 + 1)
    let splitter = f64x2_splat(134217729.0);

    // 1. Veltkamp's Split for 'x'
    let c_x = f64x2_mul(x, splitter);
    let x_h = f64x2_sub(c_x, f64x2_sub(c_x, x));
    let x_l = f64x2_sub(x, x_h);

    // 2. Veltkamp's Split for 'm'
    let c_m = f64x2_mul(m, splitter);
    let m_h = f64x2_sub(c_m, f64x2_sub(c_m, m));
    let m_l = f64x2_sub(m, m_h);

    // 3. Dekker's Exact Product
    // p = x * m
    let p = f64x2_mul(x, m);

    // Calculate error term 'e'
    let t1 = f64x2_mul(x_h, m_h);
    let t2 = f64x2_sub(t1, p);
    let t3 = f64x2_mul(x_h, m_l);
    let t4 = f64x2_mul(x_l, m_h);
    let t5 = f64x2_mul(x_l, m_l);

    let e = f64x2_add(f64x2_add(f64x2_add(t2, t3), t4), t5);

    // 4. Knuth's TwoSum (Adding 'a' to the exact product)
    let sum = f64x2_add(p, a);

    // Recover rounding error: sum = p + a + err
    let v = f64x2_sub(sum, p);
    let z = f64x2_sub(sum, v); // Virtual p
    let err_a = f64x2_sub(a, v);
    let err_p = f64x2_sub(p, z);
    let err_add = f64x2_add(err_p, err_a);

    // 5. Final Combination
    let total_error = f64x2_add(e, err_add);

    f64x2_add(sum, total_error)
}

#[inline(always)]
pub fn i32x4_saturating_add(a: v128, b: v128) -> v128 {
    // 1. Standard wrapping addition
    let sum = i32x4_add(a, b);

    // 2. Detect Overflow
    // Logic: ~(a ^ b) checks if signs are SAME
    //        (a ^ sum) checks if sign CHANGED
    //        Both true + Sign Bit set = Overflow
    let sign_bit = i32x4_splat(i32::MIN); // 0x80000000
    let sign_check = v128_and(
        v128_not(v128_xor(a, b)), // Inputs have same sign
        v128_xor(a, sum),         // Result has different sign than a
    );
    let overflow_bits = v128_and(sign_check, sign_bit);

    // Create a mask of 0xFFFFFFFF where overflow occurred, 0 otherwise
    let mask = i32x4_shr(overflow_bits, 31);

    // 3. Calculate Saturation Target
    // If a is positive (sign bit 0): Target is INT_MAX
    // If a is negative (sign bit 1): Target is INT_MIN
    // Formula: INT_MAX ^ (a >> 31)
    //   pos: 0x7FFFFFFF ^ 0x00000000 = 0x7FFFFFFF (MAX)
    //   neg: 0x7FFFFFFF ^ 0xFFFFFFFF = 0x80000000 (MIN)
    let max = i32x4_splat(i32::MAX);
    let a_sign_extended = i32x4_shr(a, 31);
    let sat_val = v128_xor(max, a_sign_extended);

    // 4. Select Result
    v128_bitselect(sat_val, sum, mask)
}

#[inline(always)]
pub fn i32x4_saturating_sub(a: v128, b: v128) -> v128 {
    // 1. Standard wrapping subtraction
    let diff = i32x4_sub(a, b);

    // 2. Detect Overflow
    // Logic: (a ^ b) checks if signs are DIFFERENT
    //        (a ^ diff) checks if sign CHANGED from a
    //        Both true + Sign Bit set = Overflow
    let sign_bit = i32x4_splat(i32::MIN);
    let sign_check = v128_and(
        v128_xor(a, b),    // Inputs have different signs
        v128_xor(a, diff), // Result has different sign than a
    );
    let overflow_bits = v128_and(sign_check, sign_bit);

    // Create mask
    let mask = i32x4_shr(overflow_bits, 31);

    // 3. Calculate Saturation Target (Same as add)
    let max = i32x4_splat(i32::MAX);
    let a_sign_extended = i32x4_shr(a, 31);
    let sat_val = v128_xor(max, a_sign_extended);

    // 4. Select Result
    v128_bitselect(sat_val, diff, mask)
}

#[inline(always)]
pub fn i64x2_saturating_add(a: v128, b: v128) -> v128 {
    // 1. Standard wrapping addition
    let sum = i64x2_add(a, b);

    // 2. Detect Overflow
    // Logic: ~(a ^ b) checks if signs are SAME
    //        (a ^ sum) checks if sign CHANGED
    //        Both true + Sign Bit set = Overflow
    let sign_bit = i64x2_splat(i64::MIN); // 0x80000000
    let sign_check = v128_and(
        v128_not(v128_xor(a, b)), // Inputs have same sign
        v128_xor(a, sum),         // Result has different sign than a
    );
    let overflow_bits = v128_and(sign_check, sign_bit);

    // Create a mask of all-ones where overflow occurred, 0 otherwise
    let mask = i64x2_shr(overflow_bits, 63);

    // 3. Calculate Saturation Target
    // If a is positive (sign bit 0): Target is INT_MAX
    // If a is negative (sign bit 1): Target is INT_MIN
    // Formula: INT_MAX ^ (a >> 63)
    //   pos: 0x7FFFFFFFFFFFFFFF ^ 0x0000000000000000 = INT_MAX
    //   neg: 0x7FFFFFFFFFFFFFFF ^ 0xFFFFFFFFFFFFFFFF = INT_MIN
    let max = i64x2_splat(i64::MAX);
    let a_sign_extended = i64x2_shr(a, 63);
    let sat_val = v128_xor(max, a_sign_extended);

    // 4. Select Result
    v128_bitselect(sat_val, sum, mask)
}

#[inline(always)]
pub fn i64x2_saturating_sub(a: v128, b: v128) -> v128 {
    // 1. Standard wrapping subtraction
    let diff = i64x2_sub(a, b);

    // 2. Detect Overflow
    // Logic: (a ^ b) checks if signs are DIFFERENT
    //        (a ^ diff) checks if sign CHANGED from a
    //        Both true + Sign Bit set = Overflow
    let sign_bit = i64x2_splat(i64::MIN);
    let sign_check = v128_and(
        v128_xor(a, b),    // Inputs have different signs
        v128_xor(a, diff), // Result has different sign than a
    );
    let overflow_bits = v128_and(sign_check, sign_bit);

    // Create mask
    let mask = i64x2_shr(overflow_bits, 63);

    // 3. Calculate Saturation Target (Same as add)
    let max = i64x2_splat(i64::MAX);
    let a_sign_extended = i64x2_shr(a, 63);
    let sat_val = v128_xor(max, a_sign_extended);

    // 4. Select Result
    v128_bitselect(sat_val, diff, mask)
}

#[inline(always)]
pub fn u32x4_saturating_add(a: v128, b: v128) -> v128 {
    // 1. Calculate remaining space until overflow
    // u32::MAX - a is equivalent to bitwise NOT (!a)
    let remaining = v128_not(a);

    // 2. Clamp b to the remaining space
    // If b > remaining, we add remaining (resulting in MAX)
    // If b <= remaining, we add b (normal behavior)
    let safe_b = u32x4_min(b, remaining);

    // 3. Standard wrapping addition
    u32x4_add(a, safe_b)
}

#[inline(always)]
pub fn u32x4_saturating_sub(a: v128, b: v128) -> v128 {
    // 1. Clamp b so it cannot exceed a
    // If b > a, we subtract a (resulting in 0)
    // If b <= a, we subtract b (normal behavior)
    let safe_b = u32x4_min(a, b);

    // 2. Standard wrapping subtraction
    u32x4_sub(a, safe_b)
}

#[inline(always)]
pub fn u64x2_saturating_add(a: v128, b: v128) -> v128 {
    // 1. Calculate remaining space until overflow
    // u64::MAX - a is equivalent to bitwise NOT (!a)
    let remaining = v128_not(a);

    // 2. Clamp b to the remaining space
    // If b > remaining, we add remaining (resulting in MAX)
    // If b <= remaining, we add b (normal behavior)
    let safe_b = u64x2_min(b, remaining);

    // 3. Standard wrapping addition
    u64x2_add(a, safe_b)
}

#[inline(always)]
pub fn u64x2_saturating_sub(a: v128, b: v128) -> v128 {
    // 1. Clamp b so it cannot exceed a
    // If b > a, we subtract a (resulting in 0)
    // If b <= a, we subtract b (normal behavior)
    let safe_b = u64x2_min(a, b);

    // 2. Standard wrapping subtraction
    u64x2_sub(a, safe_b)
}
