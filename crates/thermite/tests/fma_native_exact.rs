//! Backend-generic FMA exactness spot checks with precomputed expected bits, so
//! they run on targets with no hardware oracle, most importantly wasm under
//! wasmtime, where `mul_add` dispatches between the engine's relaxed madd (when
//! a one-time canary proves it fused) and the round-to-odd emulation. Every
//! case here has a hand-derivable single-rounding answer. A canary that wrongly
//! claims "fused" on a multiply-then-add engine fails the midpoint cases.
//!
//! (`fma_exact.rs` is the deep suite, bit-compared against the hardware FMA
//! instruction on x86.)
#![cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    target_arch = "wasm32",
    target_arch = "aarch64"
))]

mod harness;

use thermite::register::{FloatRegister, Register};
use thermite::simd::Simd;

// Every backend: hardware FMA where it exists, the correctly rounded emulation
// elsewhere. Both must be bit-exact, so the same assertions apply to all rows.
#[inline(always)]
fn fma64<S: Simd>(a: f64, b: f64, c: f64) -> f64 {
    <S::f64x2>::as_slice(&<S::f64x2>::mul_add(
        <S::f64x2>::splat(a),
        <S::f64x2>::splat(b),
        <S::f64x2>::splat(c),
    ))[0]
}

#[inline(always)]
fn fma32<S: Simd>(a: f32, b: f32, c: f32) -> f32 {
    <S::f32x4>::as_slice(&<S::f32x4>::mul_add(
        <S::f32x4>::splat(a),
        <S::f32x4>::splat(b),
        <S::f32x4>::splat(c),
    ))[0]
}

/// Fused forms by index: the four exact ones, then their estimating `_e` twins.
const FORMS: [&str; 8] = [
    "mul_add",
    "mul_sub",
    "nmul_add",
    "nmul_sub",
    "mul_adde",
    "mul_sube",
    "nmul_adde",
    "nmul_sube",
];

#[inline(always)]
fn fused64<S: Simd>(form: usize, a: f64, b: f64, c: f64) -> f64 {
    let (a, b, c) = (<S::f64x2>::splat(a), <S::f64x2>::splat(b), <S::f64x2>::splat(c));
    let r = match form {
        0 => <S::f64x2>::mul_add(a, b, c),
        1 => <S::f64x2>::mul_sub(a, b, c),
        2 => <S::f64x2>::nmul_add(a, b, c),
        3 => <S::f64x2>::nmul_sub(a, b, c),
        4 => <S::f64x2>::mul_adde(a, b, c),
        5 => <S::f64x2>::mul_sube(a, b, c),
        6 => <S::f64x2>::nmul_adde(a, b, c),
        _ => <S::f64x2>::nmul_sube(a, b, c),
    };
    <S::f64x2>::as_slice(&r)[0]
}

#[inline(always)]
fn fused32<S: Simd>(form: usize, a: f32, b: f32, c: f32) -> f32 {
    let (a, b, c) = (<S::f32x4>::splat(a), <S::f32x4>::splat(b), <S::f32x4>::splat(c));
    let r = match form {
        0 => <S::f32x4>::mul_add(a, b, c),
        1 => <S::f32x4>::mul_sub(a, b, c),
        2 => <S::f32x4>::nmul_add(a, b, c),
        3 => <S::f32x4>::nmul_sub(a, b, c),
        4 => <S::f32x4>::mul_adde(a, b, c),
        5 => <S::f32x4>::mul_sube(a, b, c),
        6 => <S::f32x4>::nmul_adde(a, b, c),
        _ => <S::f32x4>::nmul_sube(a, b, c),
    };
    <S::f32x4>::as_slice(&r)[0]
}

macro_rules! ctx {
    () => {
        #[allow(dead_code)]
        #[inline(always)]
        fn fused64(form: usize, a: f64, b: f64, c: f64) -> f64 {
            super::super::fused64::<S>(form, a, b, c)
        }
        #[allow(dead_code)]
        #[inline(always)]
        fn fused32(form: usize, a: f32, b: f32, c: f32) -> f32 {
            super::super::fused32::<S>(form, a, b, c)
        }
        // `#[inline(always)]`: these live inside a dispatched body, and a plain
        // fn here compiles featureless (`cargo thermite-audit` flags it).
        #[allow(dead_code)]
        #[inline(always)]
        fn fma64(a: f64, b: f64, c: f64) -> f64 {
            super::super::fma64::<S>(a, b, c)
        }
        #[allow(dead_code)]
        #[inline(always)]
        fn fma32(a: f32, b: f32, c: f32) -> f32 {
            super::super::fma32::<S>(a, b, c)
        }
    };
}

for_each_backend_concrete! {

/// The case that separates a fused multiply-add from multiply-then-add:
/// (1 + 2^-27)(1 - 2^-27) = 1 - 2^-54 exactly, the midpoint between
/// 1 - 2^-53 and 1. Fused: -2^-54. Unfused: 0. Every exact form, since the
/// negated ones take their own lowering (wasm's separate `nmadd` canary).
fn f64_midpoint() {
    ctx!();
    let a = 1.0 + 2.0_f64.powi(-27);
    let b = 1.0 - 2.0_f64.powi(-27);
    let d = 2.0_f64.powi(-54);
    for (form, c, want) in [(0, -1.0, -d), (1, 1.0, -d), (2, 1.0, d), (3, -1.0, d)] {
        let got = fused64(form, a, b, c);
        assert_eq!(got.to_bits(), want.to_bits(), "f64 {}: {got:e}", FORMS[form]);
    }
    assert_eq!(fma64(a, b, 1.0).to_bits(), 2.0_f64.to_bits()); // 2 - 2^-54 rounds to 2
}

/// The f32 midpoint: (1 + 2^-12)^2 = 1 + 2^-11 + 2^-24 exactly, half an ulp
/// (2^-23) above 1 + 2^-11. Fused: 2^-11 + 2^-24. Unfused: 2^-11 (ties-even).
/// (The f64 case's shape, (1 + 2^-12)(1 - 2^-12) = 1 - 2^-24, is exactly
/// representable in f32 and does not separate the two.)
fn f32_midpoint() {
    ctx!();
    let a = 1.0 + 2.0_f32.powi(-12);
    let d = 2.0_f32.powi(-11) + 2.0_f32.powi(-24);
    for (form, c, want) in [(0, -1.0, d), (1, 1.0, d), (2, 1.0, -d), (3, -1.0, -d)] {
        let got = fused32(form, a, a, c);
        assert_eq!(got.to_bits(), want.to_bits(), "f32 {}: {got:e}", FORMS[form]);
    }
}

/// Exact-zero signs per IEEE 754: -0 only when product and addend are both
/// negative zeros. Exact cancellation of nonzero values gives +0.
fn signed_zeros() {
    ctx!();
    assert_eq!(fma64(-0.0, 3.0, -0.0).to_bits(), (-0.0_f64).to_bits());
    assert_eq!(fma64(0.0, 3.0, -0.0).to_bits(), 0.0_f64.to_bits());
    assert_eq!(fma64(2.0, 3.0, -6.0).to_bits(), 0.0_f64.to_bits());
    assert_eq!(fma32(-0.0, 3.0, -0.0).to_bits(), (-0.0_f32).to_bits());
}

/// The same zero-sign rule in every fused form, fused and estimating: an exact
/// cancellation is +0, and only (-0) + (-0) is -0. Bit-compared, because `Ulp`
/// tolerance treats the two zeros as equal. NEON once built `a*b - c` as
/// `-(c - a*b)`, which turned the +0 cancellations into -0.
fn signed_zeros_all_forms() {
    ctx!();
    // (form, a, b, c, want) with forms [a*b + c, a*b - c, -(a*b) + c, -(a*b) - c].
    let cases: [(usize, f64, f64, f64, f64); 13] = [
        (0, 2.0, 3.0, -6.0, 0.0),
        (0, -0.0, 3.0, -0.0, -0.0),
        (0, 0.0, 3.0, -0.0, 0.0),
        (1, 2.0, 3.0, 6.0, 0.0),
        (1, 1.0, 1.0, 1.0, 0.0),
        (1, -0.0, 3.0, 0.0, -0.0),
        (1, 0.0, 3.0, 0.0, 0.0),
        (2, 2.0, 3.0, 6.0, 0.0),
        (2, 0.0, 3.0, -0.0, -0.0),
        (2, -0.0, 3.0, -0.0, 0.0),
        (3, 2.0, 3.0, -6.0, 0.0),
        (3, 0.0, 3.0, 0.0, -0.0),
        (3, -0.0, 3.0, 0.0, 0.0),
    ];
    for estimating in [0, 4] {
        for &(form, a, b, c, want) in &cases {
            let form = form + estimating;
            let name = FORMS[form];
            assert_eq!(fused64(form, a, b, c).to_bits(), want.to_bits(), "{name} f64 ({a}, {b}, {c})");
            let (a, b, c, want) = (a as f32, b as f32, c as f32, want as f32);
            assert_eq!(fused32(form, a, b, c).to_bits(), want.to_bits(), "{name} f32 ({a}, {b}, {c})");
        }
    }
}

/// Subnormal addend against an ordinary product must neither perturb nor trap.
fn subnormal_c() {
    ctx!();
    assert_eq!(fma64(1.5, 3.0, f64::from_bits(1)).to_bits(), 4.5_f64.to_bits());
}

/// Subnormal-range results, computed exactly (no flush-to-zero on this path).
#[cfg(not(feature = "ignore_denormals"))]
fn subnormal_results() {
    ctx!();
    // 2^-537 * 2^-538 = 2^-1075, exactly half the smallest subnormal: ties to 0.
    assert_eq!(
        fma64(2.0_f64.powi(-537), 2.0_f64.powi(-538), 0.0).to_bits(),
        0.0_f64.to_bits()
    );
    // MIN_POSITIVE * (1 - 2^-53) sits exactly on the top-subnormal/min-normal
    // midpoint: ties up (min-normal's mantissa is even).
    let b = 1.0 - 2.0_f64.powi(-53);
    assert_eq!(fma64(f64::MIN_POSITIVE, b, 0.0).to_bits(), f64::MIN_POSITIVE.to_bits());
    // f32: 2^-75 * 2^-74 = 2^-149, the smallest f32 subnormal, exactly.
    assert_eq!(
        fma32(2.0_f32.powi(-75), 2.0_f32.powi(-74), 0.0).to_bits(),
        2.0_f32.powi(-149).to_bits()
    );
}

/// Specials route correctly whatever the lowering.
fn specials() {
    ctx!();
    assert_eq!(fma64(f64::MAX, 2.0, -f64::MAX).to_bits(), f64::MAX.to_bits());
    assert!(fma64(f64::INFINITY, 0.0, 1.0).is_nan());
    assert_eq!(fma64(f64::MAX, 2.0, f64::NEG_INFINITY), f64::NEG_INFINITY);
    assert!(fma64(f64::NAN, 1.0, 2.0).is_nan());
}

}

/// The canaries must report what the engine actually does. Ground truth here is each
/// width's own midpoint through the raw relaxed `nmadd`, which differs only when fused.
/// Run once more with `THERMITE_WASM_NO_FMA=1` (the wasm runner then compiles without
/// FMA) to cover the unfused side.
#[cfg(all(target_arch = "wasm32", feature = "wasm"))]
#[test]
fn wasm_fma_canaries_match_engine() {
    use core::arch::wasm32::*;
    use core::hint::black_box;
    use thermite::backend::wasm::polyfills::math::{f32x4_nmadd_is_fused, f64x2_nmadd_is_fused};

    // 1 - (1 + 2^-27)(1 - 2^-27) = 2^-54 fused, 0 unfused.
    let a = black_box(f64x2_splat(1.0 + 2.0_f64.powi(-27)));
    let b = black_box(f64x2_splat(1.0 - 2.0_f64.powi(-27)));
    let engine_f64 = f64x2_extract_lane::<0>(f64x2_relaxed_nmadd(a, b, f64x2_splat(1.0))) != 0.0;
    // 1 - (1 + 2^-12)^2 = -(2^-11 + 2^-24) fused, -2^-11 unfused.
    let a = black_box(f32x4_splat(1.0 + 2.0_f32.powi(-12)));
    let engine_f32 = f32x4_extract_lane::<0>(f32x4_relaxed_nmadd(a, a, f32x4_splat(1.0))) != -(2.0_f32.powi(-11));

    let (flag_f64, flag_f32) = (f64x2_nmadd_is_fused(), f32x4_nmadd_is_fused());
    eprintln!("engine fuses: f64 {engine_f64}, f32 {engine_f32}; canary flags: f64 {flag_f64}, f32 {flag_f32}");
    assert_eq!(flag_f64, engine_f64, "f64 canary disagrees with the engine");
    assert_eq!(flag_f32, engine_f32, "f32 canary disagrees with the engine");
}
