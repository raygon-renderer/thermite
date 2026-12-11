//! `erfc` against a dense mpmath grid (`scripts/erfc_ref.py`), by region, on both the FMA
//! and the non-FMA lowering.
//!
//! The f64 kernel is one product of six rationals times `e^{-x^2}` for every `x`, so the
//! only place its error grows is the tail, where the rounding of `x * x` under the exp is
//! amplified by `x^2`. With a hardware FMA the kernel removes that with the exact residual
//! of the product at every tier. Without one, `Best` removes it with fdlibm's bit-split,
//! and the lower tiers keep the `x^2` growth and are scored against it. The f32 kernel's
//! large-argument arm is a minimax fit documented at 68 ulp, so it is only printed here.
#![cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "wasm32", feature = "wasm"),
    target_arch = "aarch64"
))]

use thermite::math::policy::DefaultPolicy;
use thermite::math::policy::policies::BestPrecision;
use thermite::prelude::*;
use thermite_special::{SpecialMath, SpecialMathWithPolicy};

include!("common/wide.rs");

include!("erfc_ref/table.rs");

type Best = BestPrecision<DefaultPolicy>;

const BANDS: [(&str, f64, f64); 5] = [
    ("0..1", 0.0, 1.0),
    ("1..3", 1.0, 3.0),
    ("3..6", 3.0, 6.0),
    ("6..15", 6.0, 15.0),
    ("15..27", 15.0, 27.0),
];

/// Worst relative error in ulps per band, printed, and returned in band order.
fn sweep(name: &str, eps: f64, max_x: f64, f: impl Fn(f64) -> f64) -> [f64; 5] {
    let mut worst = [(0.0f64, 0.0f64); 5];
    for &(x, want) in ERFC.iter() {
        if x > max_x || want < 1e-300 {
            continue;
        }
        let got = f(x);
        let u = ((got - want) / want).abs() / eps;
        assert!(u.is_finite(), "{name}({x}): got {got:e}, want {want:e}");
        for (k, &(_, lo, hi)) in BANDS.iter().enumerate() {
            if x >= lo && x < hi && u > worst[k].0 {
                worst[k] = (u, x);
            }
        }
    }
    let mut out = [0.0; 5];
    for (k, &(band, _, _)) in BANDS.iter().enumerate() {
        eprintln!("{name}: [{band}] worst {:.2} ulp at x = {}", worst[k].0, worst[k].1);
        out[k] = worst[k].0;
    }
    out
}

#[test]
fn f64_scalar_lowering() {
    type D = Vector<f64>;
    let fma = matches!(D::HAS_NATIVE_FMA, thermite::tribool::True);
    eprintln!("Vector<f64> HAS_NATIVE_FMA = {:?}", D::HAS_NATIVE_FMA);
    let def = sweep("f64 1-lane default", f64::EPSILON, 27.0, |x| {
        D::splat(x).erfc().extract::<0>()
    });
    let best = sweep("f64 1-lane best", f64::EPSILON, 27.0, |x| {
        D::splat(x).erfc_p::<Best>().extract::<0>()
    });
    // Mid-range holds a few ulp either way. The tail is flat with FMA at every tier and at
    // `Best` without one. The non-FMA default keeps the x^2 growth (47 ulp at 14, 237 at 24).
    assert!(def[0] <= 6.0 && def[1] <= 6.0, "{def:?}");
    assert!(best.iter().all(|&u| u <= 8.0), "{best:?}");
    if fma {
        assert!(def.iter().all(|&u| u <= 8.0), "{def:?}");
    } else {
        assert!(def[2] <= 20.0 && def[3] <= 100.0 && def[4] <= 400.0, "{def:?}");
    }
}

// x86 and aarch64 only: the assertion below is the point of the test, and wasm's relaxed madd
// reports `Indeterminate`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn f64_wide_fma_lowering() {
    assert!(matches!(f64x4::HAS_NATIVE_FMA, thermite::tribool::True));
    let def = sweep("f64x4 default", f64::EPSILON, 27.0, |x| {
        f64x4::splat(x).erfc().extract::<0>()
    });
    let best = sweep("f64x4 best", f64::EPSILON, 27.0, |x| {
        f64x4::splat(x).erfc_p::<Best>().extract::<0>()
    });
    for w in [def, best] {
        assert!(w.iter().all(|&u| u <= 8.0), "{w:?}");
    }
}

#[test]
fn f32_wide_lowering() {
    let eps = f32::EPSILON as f64;
    let def = sweep("f32x8 default", eps, 9.2, |x| {
        f32x8::splat(x as f32).erfc().extract::<0>() as f64
    });
    let best = sweep("f32x8 best", eps, 9.2, |x| {
        f32x8::splat(x as f32).erfc_p::<Best>().extract::<0>() as f64
    });
    let _ = (def, best);
}

#[test]
fn f32_scalar_lowering() {
    type F = Vector<f32>;
    let eps = f32::EPSILON as f64;
    eprintln!("Vector<f32> HAS_NATIVE_FMA = {:?}", F::HAS_NATIVE_FMA);
    let def = sweep("f32 1-lane default", eps, 9.2, |x| {
        F::splat(x as f32).erfc().extract::<0>() as f64
    });
    let best = sweep("f32 1-lane best", eps, 9.2, |x| {
        F::splat(x as f32).erfc_p::<Best>().extract::<0>() as f64
    });
    let _ = (def, best);
}

/// The fast float32 tiers must not return a **constant** down the tail. The input clamp
/// guarding the rational form's `t^n` from overflow is easy to size for `erf` (which
/// saturates to 1 by x = 3.81, so any clamp past that is free) and wrong for `erfc` (which
/// keeps falling): a clamp at 4.5 flattens `erfc` from there out. It sits at 11.2, where
/// `erfc` underflows float32.
///
/// This asserts the shape, not the accuracy. Both fast arms are A&S rational forms with an
/// **absolute** error bound, which is already larger than `erfc` itself past x ~ 2, so the tail
/// is not accurate at these tiers and cannot be without an `exp`. What it must not be is flat:
/// a constant makes `erfc` unusable as a monotone tail weight, which is how `gelu` consumes it.
#[test]
fn the_fast_f32_tiers_keep_decaying_down_the_tail() {
    use thermite::Vector;
    use thermite::math::policy::policies::{HighPerformance, UltraPerformance};

    type W = Vector<f32>;

    // The two arms decay at very different rates. Worst is `1/t^4` with `t ~ x^4`, so it
    // falls as `x^-16`, while Medium is `1/t^16` with `t ~ x^6`. The floor asserted below is
    // each arm's own reach, not a shared accuracy claim.
    macro_rules! tier {
        ($p:ty, $floor:expr) => {{
            let xs = [4.0f32, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0];
            let mut prev = W::splat(3.5).erfc_p::<$p>().extract::<0>();

            for &x in &xs {
                let got = W::splat(x).erfc_p::<$p>().extract::<0>();

                assert!(
                    got < prev,
                    "{}: erfc({x}) = {got:e} did not fall below erfc of the previous point \
                     ({prev:e}) - a flat tail is the input clamp biting",
                    stringify!($p)
                );
                assert!(got >= 0.0, "{}: erfc({x}) = {got:e}", stringify!($p));

                prev = got;
            }

            // And it must have travelled a long way, not merely drifted: a clamp at 4.5 pins
            // Medium at 2.86e-10 for every one of these.
            assert!(
                prev < $floor,
                "{}: erfc(11) = {prev:e}, above this arm's floor of {:e} - the clamp is back",
                stringify!($p),
                $floor as f32
            );
        }};
    }

    tier!(UltraPerformance, 1e-11);
    tier!(HighPerformance, 1e-20);
}

/// The clamp at 11.2 must not move `erf`, which saturates long before it.
#[test]
fn erf_is_unchanged_by_the_clamp_move() {
    use thermite::Vector;
    use thermite::math::policy::policies::{HighPerformance, UltraPerformance};

    type W = Vector<f32>;

    for &x in &[0.5f32, 1.0, 2.0, 3.81, 4.5, 6.0, 20.0, 1e8] {
        for (name, got) in [
            ("ultra", W::splat(x).erf_p::<UltraPerformance>().extract::<0>()),
            ("high", W::splat(x).erf_p::<HighPerformance>().extract::<0>()),
        ] {
            assert!(got.is_finite(), "{name}: erf({x}) = {got}");
            assert!((0.0..=1.0).contains(&got), "{name}: erf({x}) = {got}, outside [0, 1]");
            if x >= 4.5 {
                assert!(got > 0.999_99, "{name}: erf({x}) = {got}, should be 1 to float32");
            }
        }
    }
}
