//! `softplus` and `softplus_d` in the left tail, where a fast arm can return exactly zero for
//! values that are comfortably representable.
//!
//! The outer form is the stable one, `max(0, x) + log(1 + e^{-|kx|})`, but spelling the log
//! leg as `(1 + e).log2()` breaks it: once `e` drops below the epsilon of 1 that sum rounds to
//! exactly 1. `softplus(-40)` is 4.25e-18, not 0: a relative error of exactly 1,
//! with the value sitting 280 orders of magnitude above the underflow boundary.
//!
//! `log2` is `ln * LOG2_E` through the same kernel, so `ln_1p` costs nothing here. The base-2
//! half this arm exists for is the `exp2`, which is untouched.
#![cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "wasm32", feature = "wasm"),
    target_arch = "aarch64"
))]

use thermite::Vector;
use thermite::math::policy::policies::{HighPerformance, Performance, Precision, UltraPerformance};
use thermite::prelude::*;
use thermite_special::{RealPrimalMathWithPolicy, SpecialMathWithPolicy};

type V = Vector<f64>;

/// `ln(1 + e^x)` for x well into the left tail, where it is `e^x` to within `e^{2x}`.
const CASES: [(f64, f64); 6] = [
    (-10.0, 4.5398899216864526e-05),
    (-20.0, 2.061153620314381e-09),
    (-30.0, 9.357622968839737e-14),
    (-40.0, 4.248354255291589e-18),
    (-60.0, 8.75651076269652e-27),
    (-80.0, 1.8048513878454153e-35),
];

#[test]
fn the_left_tail_does_not_collapse_to_zero() {
    macro_rules! tier {
        ($p:ty, $tol:expr) => {
            for &(x, want) in &CASES {
                let got = V::splat(x)
                    .softplus_p::<$p>(V::splat(1.0), V::splat(1.0))
                    .extract::<0>();

                assert!(
                    got > 0.0,
                    "{}: softplus({x}) = {got}, want {want:e} - a zero here is the `1 + e` sum \
                     rounding to 1",
                    stringify!($p)
                );

                let err = ((got - want) / want).abs();
                assert!(
                    err < $tol,
                    "{}: softplus({x}) = {got:e}, want {want:e} (rel {err:.3e})",
                    stringify!($p)
                );
            }
        };
    }

    tier!(UltraPerformance, 1e-5);
    tier!(HighPerformance, 1e-6);
    tier!(Performance, 1e-13);
    tier!(Precision, 1e-14);
}

/// `softplus_d` carries the same expression, and its value half had the same collapse. The
/// derivative is the logistic sigmoid, which was never affected. Asserted so the fix to one
/// half is not read as covering both.
#[test]
fn the_derivative_form_agrees_with_the_value_form() {
    macro_rules! tier {
        ($p:ty, $tol:expr) => {
            for &(x, want) in &CASES {
                let (y, dy) = V::splat(x).softplus_d_p::<$p>(V::splat(1.0), V::splat(1.0));
                let (y, dy) = (y.extract::<0>(), dy.extract::<0>());

                assert!(y > 0.0, "{}: softplus_d({x}).0 = {y}", stringify!($p));

                let err = ((y - want) / want).abs();
                assert!(
                    err < $tol,
                    "{}: softplus_d({x}).0 = {y:e}, want {want:e} (rel {err:.3e})",
                    stringify!($p)
                );

                // sigma(x) = e^x / (1 + e^x), which is e^x to the same order out here.
                let want_d = x.exp() / (1.0 + x.exp());
                let err_d = ((dy - want_d) / want_d).abs();
                assert!(
                    err_d < $tol,
                    "{}: softplus_d({x}).1 = {dy:e}, want {want_d:e} (rel {err_d:.3e})",
                    stringify!($p)
                );
            }
        };
    }

    tier!(UltraPerformance, 1e-5);
    tier!(HighPerformance, 1e-6);
    tier!(Performance, 1e-13);
    tier!(Precision, 1e-14);
}

/// The rest of the domain, including the `k` scaling. `rcp_k` is not pre-scaled by `ln 2` on
/// the fast arm, so a `k != 1` case gates that the scaling lands in exactly one place.
#[test]
fn the_steepness_parameter_still_scales_correctly() {
    macro_rules! tier {
        ($p:ty, $tol:expr) => {
            for &k in &[0.25f64, 1.0, 2.0, 7.5] {
                for &x in &[-20.0f64, -5.0, -1.0, 0.0, 1.0, 5.0, 20.0] {
                    let kx = k * x;
                    let want = if kx < 0.0 {
                        kx.exp().ln_1p() / k
                    } else {
                        x + (-kx).exp().ln_1p() / k
                    };

                    let got = V::splat(x)
                        .softplus_p::<$p>(V::splat(k), V::splat(1.0 / k))
                        .extract::<0>();

                    let err = ((got - want) / want).abs();
                    assert!(
                        err < $tol,
                        "{}: softplus({x}, k = {k}) = {got:e}, want {want:e} (rel {err:.3e})",
                        stringify!($p)
                    );
                }
            }
        };
    }

    tier!(UltraPerformance, 1e-5);
    tier!(HighPerformance, 1e-6);
    tier!(Performance, 1e-13);
    tier!(Precision, 1e-14);
}
