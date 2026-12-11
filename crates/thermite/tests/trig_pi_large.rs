//! `sin_pi` / `cos_pi` at large arguments, where the answers are exact by definition.
//!
//! Every input is an integer, a half-integer, or `n + 1/4`, all exactly representable,
//! so the true values are `0`, `+-1` or `+-1/sqrt(2)` with the sign fixed by `n`'s parity.
//! The differential suite compares against `sin(pi * x)`, which is only meaningful for
//! small `x`, so these ranges had no coverage: the quadrant cast was out of range above
//! `2^51` (f64) and `2x` overflowed near `MAX`.
//!
//! Zeros compare with `==`, so this does not pin a sign-of-zero convention.
#![cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "wasm32"
))]

mod harness;

use thermite::prelude::*;
use thermite::simd::Simd;

const H64: f64 = core::f64::consts::FRAC_1_SQRT_2;
const H32: f32 = core::f32::consts::FRAC_1_SQRT_2;

/// Within `ulps` of `want`, or both NaN.
fn close64(got: f64, want: f64, ulps: i64) -> bool {
    if want.is_nan() {
        return got.is_nan();
    }
    got == want || (got.to_bits() as i64 - want.to_bits() as i64).abs() <= ulps
}

fn close32(got: f32, want: f32, ulps: i32) -> bool {
    if want.is_nan() {
        return got.is_nan();
    }
    got == want || (got.to_bits() as i32 - want.to_bits() as i32).abs() <= ulps
}

// (x, sin_pi, cos_pi)
fn cases64() -> Vec<(f64, f64, f64)> {
    let p = |e: i32| 2f64.powi(e);
    let mut v = vec![
        (p(51) + 0.5, 1.0, 0.0),
        (p(51) + 1.5, -1.0, 0.0),
        (p(52) + 1.0, 0.0, -1.0),
        (p(52) + 2.0, 0.0, 1.0),
        (p(53), 0.0, 1.0),
        (p(50) + 0.25, H64, H64),
        (p(50) + 1.25, -H64, -H64),
        (f64::MAX, 0.0, 1.0),
        (f64::INFINITY, f64::NAN, f64::NAN),
    ];
    // sin_pi is odd, cos_pi even
    let neg: Vec<_> = v.iter().map(|&(x, s, c)| (-x, -s, c)).collect();
    v.extend(neg);
    v
}

fn cases32() -> Vec<(f32, f32, f32)> {
    let p = |e: i32| 2f32.powi(e);
    let mut v = vec![
        (p(22) + 0.5, 1.0, 0.0),
        (p(22) + 1.5, -1.0, 0.0),
        (p(23) + 1.0, 0.0, -1.0),
        (p(23) + 2.0, 0.0, 1.0),
        (p(21) + 0.25, H32, H32),
        (p(21) + 1.25, -H32, -H32),
        // past the i32 range of the quadrant cast
        (p(31) + 256.0, 0.0, 1.0),
        (f32::MAX, 0.0, 1.0),
        (f32::INFINITY, f32::NAN, f32::NAN),
    ];
    let neg: Vec<_> = v.iter().map(|&(x, s, c)| (-x, -s, c)).collect();
    v.extend(neg);
    v
}

/// IEEE 754-2019 (and C23) zero signs, which `Reference` follows: `sinPi(n)` has `n`'s
/// sign, `cosPi(n + 1/2)` is `+0`. (x, sin_pi, cos_pi), NaN where a column does not apply.
fn zero_signs64() -> Vec<(f64, f64, f64)> {
    let n = f64::NAN;
    vec![
        (0.0, 0.0, n),
        (-0.0, -0.0, n),
        (1.0, 0.0, n),
        (-1.0, -0.0, n),
        (2.0, 0.0, n),
        (-2.0, -0.0, n),
        (2f64.powi(52) + 1.0, 0.0, n),
        (0.5, n, 0.0),
        (1.5, n, 0.0),
        (-0.5, n, 0.0),
        (-1.5, n, 0.0),
        (2f64.powi(51) + 0.5, n, 0.0),
    ]
}

for_each_backend! {
    fn pi_trig_zero_signs_reference<S: Simd>() {
        use thermite::math::policy::policies::Reference;

        for (x, s, c) in zero_signs64() {
            let v = Vector::<S::f64x4>::splat(x);
            if !s.is_nan() {
                let got = v.sin_pi_p::<Reference>().extract::<0>();
                assert_eq!(got.to_bits(), s.to_bits(), "Reference sin_pi({x:e}) = {got:+}, want {s:+}");
            }
            if !c.is_nan() {
                let got = v.cos_pi_p::<Reference>().extract::<0>();
                assert_eq!(got.to_bits(), c.to_bits(), "Reference cos_pi({x:e}) = {got:+}, want {c:+}");
            }

            // f32, where the value is representable there
            let xf = x as f32;
            if xf as f64 == x {
                let v = Vector::<S::f32x8>::splat(xf);
                if !s.is_nan() {
                    let got = v.sin_pi_p::<Reference>().extract::<0>();
                    assert_eq!(got.to_bits(), (s as f32).to_bits(), "Reference f32 sin_pi({xf:e}) = {got:+}");
                }
                if !c.is_nan() {
                    let got = v.cos_pi_p::<Reference>().extract::<0>();
                    assert_eq!(got.to_bits(), (c as f32).to_bits(), "Reference f32 cos_pi({xf:e}) = {got:+}");
                }
            }
        }
    }

    fn pi_trig_large_f64<S: Simd>() {
        for (x, s, c) in cases64() {
            let v = Vector::<S::f64x4>::splat(x);
            let (gs, gc) = (v.sin_pi().extract::<0>(), v.cos_pi().extract::<0>());
            let (ps, pc) = v.sincos_pi();
            let (ps, pc) = (ps.extract::<0>(), pc.extract::<0>());

            assert!(close64(gs, s, 2), "sin_pi({x:e}) = {gs:+}, want {s:+}");
            assert!(close64(gc, c, 2), "cos_pi({x:e}) = {gc:+}, want {c:+}");
            assert!(close64(ps, s, 2) && close64(pc, c, 2), "sincos_pi({x:e}) = ({ps:+}, {pc:+}), want ({s:+}, {c:+})");
        }
    }

    fn pi_trig_large_f32<S: Simd>() {
        for (x, s, c) in cases32() {
            let v = Vector::<S::f32x8>::splat(x);
            let (gs, gc) = (v.sin_pi().extract::<0>(), v.cos_pi().extract::<0>());
            let (ps, pc) = v.sincos_pi();
            let (ps, pc) = (ps.extract::<0>(), pc.extract::<0>());

            assert!(close32(gs, s, 2), "sin_pi({x:e}) = {gs:+}, want {s:+}");
            assert!(close32(gc, c, 2), "cos_pi({x:e}) = {gc:+}, want {c:+}");
            assert!(close32(ps, s, 2) && close32(pc, c, 2), "sincos_pi({x:e}) = ({ps:+}, {pc:+}), want ({s:+}, {c:+})");
        }
    }
}
