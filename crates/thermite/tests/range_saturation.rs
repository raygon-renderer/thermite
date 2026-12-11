//! Gates on kernels that can hand back a _constant_ or an infinity over a whole stretch of
//! the exponent range, from an intermediate leaving the format rather than from the answer
//! doing so.
//!
//! - `asinh`/`acosh` form `x^2` on the way to `sqrt(x^2 +- 1)`, which overflows above
//!   `sqrt(MAX)`. A guard that switches to `ln(2|x|)` but is gated on `check_overflow`, which
//!   the two fast tiers turn off, leaves 48.7% of sampled `acosh` points returning
//!   `ln(DBL_MAX) = 709.7827` regardless of input.
//! - `ln(x/y)` inside `rel_entr`/`kl_div` forms a quotient that leaves the range long before
//!   either operand does, and `kl_div` then returns a _negative_ infinity for a divergence
//!   that is non-negative by definition.
//!
//! Both are asserted at every tier: an answer with no correct digits is not a precision
//! trade, so `ultra_performance` is held to the same kind-of-answer standard as `reference`.
#![cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "wasm32", feature = "wasm"),
    target_arch = "aarch64"
))]

use thermite::Vector;
use thermite::math::policy::policies::{HighPerformance, Performance, Precision, UltraPerformance};
use thermite::prelude::*;

type V = Vector<f64>;
type W = Vector<f32>;

fn rel(got: f64, want: f64) -> f64 {
    ((got - want) / want).abs()
}

/// `sqrt(DBL_MAX) = 1.3408e154` is where `x*x` leaves the format. Unguarded, everything above it
/// comes back as `ln(DBL_MAX)`, the same number for every input across half the exponent range.
///
/// The exact values are `ln(2x)`, which is not an approximation above 1e20: `x^2 + 1` is `x^2`
/// there and its square root is `x` exactly.
#[test]
fn asinh_and_acosh_do_not_saturate_above_sqrt_max() {
    // (x, ln(2x)): the true value of both functions to well inside a double at these
    // magnitudes, since acosh and asinh differ by O(1/x^2). The last entry is past the point
    // where `2x` itself overflows, so it also gates the choice to add `ln 2` after the log
    // rather than double the argument before it.
    let cases: [(f64, f64); 5] = [
        (1.343e154, 355.5861574191841),
        (1e200, 461.2101657793691),
        (1e250, 576.3394204290713),
        (1e300, 691.4686750787737),
        (1.7e308, 710.4199840737881),
    ];

    // The tolerance is the tier's own accuracy for `ln`, not a defect budget. This test
    // is about digits vs no digits, and a saturated 709.7827 misses by 1e-1 to 1e0.
    macro_rules! tier {
        ($p:ty, $tol:expr) => {
            for &(x, want) in &cases {
                let a = V::splat(x).asinh_p::<$p>().extract::<0>();
                let c = V::splat(x).acosh_p::<$p>().extract::<0>();

                for (name, got) in [("asinh", a), ("acosh", c)] {
                    assert!(got.is_finite(), "{}: {name}({x:e}) = {got}", stringify!($p));
                    assert!(
                        rel(got, want) < $tol,
                        "{}: {name}({x:e}) = {got}, want {want} (rel {:.3e}) - \
                         709.7827 here means the x^2 overflow guard is off",
                        stringify!($p),
                        rel(got, want)
                    );
                }
            }
        };
    }

    tier!(UltraPerformance, 1e-6);
    tier!(HighPerformance, 1e-8);
    tier!(Performance, 1e-13);
    tier!(Precision, 1e-14);
}

/// The same boundary in the narrow format, at `sqrt(FLT_MAX) = 1.844e19`.
#[test]
fn asinh_and_acosh_do_not_saturate_above_sqrt_max_f32() {
    let cases: [(f32, f32); 4] = [
        (2.0e19, 45.13541),
        (1.0e25, 58.257774),
        (1.0e30, 69.7707),
        (3.0e38, 89.28999),
    ];

    macro_rules! tier {
        ($p:ty, $tol:expr) => {
            for &(x, want) in &cases {
                let a = W::splat(x).asinh_p::<$p>().extract::<0>();
                let c = W::splat(x).acosh_p::<$p>().extract::<0>();

                for (name, got) in [("asinh", a), ("acosh", c)] {
                    let err = ((got - want) / want).abs();
                    assert!(got.is_finite(), "{}: {name}({x:e}) = {got}", stringify!($p));
                    assert!(
                        err < $tol,
                        "{}: {name}({x:e}) = {got}, want {want} (rel {err:.3e})",
                        stringify!($p)
                    );
                }
            }
        };
    }

    tier!(UltraPerformance, 1e-3);
    tier!(HighPerformance, 1e-4);
    tier!(Performance, 1e-5);
    tier!(Precision, 1e-5);
}

/// The large-|x| form has to agree with the ordinary one _across_ the threshold it is
/// introduced at, or the fix has traded a saturation for a step.
#[test]
fn the_large_argument_form_joins_smoothly() {
    // Straddling the 1e20 handover, where `sqrt(x^2 + 1) + x` and `2x` are the same number.
    for &x in &[9.9e19f64, 1.0e20, 1.00001e20, 1.1e20] {
        let want = (2.0 * x).ln();

        let a = V::splat(x).asinh_p::<Precision>().extract::<0>();
        let c = V::splat(x).acosh_p::<Precision>().extract::<0>();

        assert!(rel(a, want) < 1e-14, "asinh({x:e}) = {a}, want {want}");
        assert!(rel(c, want) < 1e-14, "acosh({x:e}) = {c}, want {want}");
    }
}

/// The ordinary domain must be untouched by the added select.
#[test]
fn the_ordinary_domain_is_unchanged() {
    for &x in &[0.0f64, 0.25, 0.5, 0.533, 1.0, 2.0, 10.0, 1e6, 1e15] {
        let a = V::splat(x).asinh_p::<Precision>().extract::<0>();
        assert!(
            rel(a, x.asinh()) < 1e-14 || x == 0.0,
            "asinh({x}) = {a}, want {}",
            x.asinh()
        );
    }

    for &x in &[1.0f64, 1.49, 1.5, 2.0, 10.0, 1e6, 1e15] {
        let c = V::splat(x).acosh_p::<Precision>().extract::<0>();
        assert!(
            rel(c, x.acosh()) < 1e-14 || x == 1.0,
            "acosh({x}) = {c}, want {}",
            x.acosh()
        );
    }

    // Infinity and the domain edge still behave.
    let inf = V::splat(f64::INFINITY).asinh_p::<Precision>().extract::<0>();
    assert!(inf.is_infinite() && inf > 0.0, "asinh(inf) = {inf}");

    let neg = V::splat(-1e300).asinh_p::<Precision>().extract::<0>();
    assert!(
        neg < 0.0 && rel(neg, -691.4686750787736) < 1e-9,
        "asinh(-1e300) = {neg}"
    );
}

/// `kl_div(1e-300, 1e300)` returned `-inf`. The Kullback-Leibler divergence is non-negative by
/// definition, so that is not a rounding question: the kernel formed `x/y`, which underflowed
/// to zero, and took `ln(0)`.
#[test]
fn the_divergences_survive_a_quotient_past_the_exponent_range() {
    // (x, y, kl_div, rel_entr)
    let cases: [(f64, f64, f64, f64); 3] = [
        (1e-300, 1e300, 1e300, -1.3815510557964273e-297),
        (1e300, 1e-300, 1.3805510557964273e303, 1.3815510557964274e303),
        (1e-200, 1e200, 1e200, -9.210340371976183e-198),
    ];

    macro_rules! tier {
        ($p:ty, $tol:expr) => {
            for &(x, y, want_kl, want_re) in &cases {
                let kl = V::splat(x).kl_div_p::<$p>(V::splat(y)).extract::<0>();
                let re = V::splat(x).rel_entr_p::<$p>(V::splat(y)).extract::<0>();

                assert!(
                    kl >= 0.0,
                    "{}: kl_div({x:e}, {y:e}) = {kl}, and a KL divergence is never negative",
                    stringify!($p)
                );

                if want_kl.is_finite() {
                    assert!(
                        rel(kl, want_kl) < $tol,
                        "{}: kl_div({x:e}, {y:e}) = {kl}, want {want_kl:e}",
                        stringify!($p)
                    );
                }

                assert!(
                    re.is_finite(),
                    "{}: rel_entr({x:e}, {y:e}) = {re}, want {want_re:e}",
                    stringify!($p)
                );
                assert!(
                    rel(re, want_re) < $tol,
                    "{}: rel_entr({x:e}, {y:e}) = {re}, want {want_re:e} (rel {:.3e})",
                    stringify!($p),
                    rel(re, want_re)
                );
            }
        };
    }

    tier!(UltraPerformance, 1e-5);
    tier!(HighPerformance, 1e-7);
    tier!(Performance, 1e-13);
    tier!(Precision, 1e-14);
}

/// The added fallback is masked per lane, so a packet that mixes a spent quotient with ordinary
/// ones must give each lane the answer it would get alone.
#[test]
fn a_spent_quotient_does_not_disturb_its_neighbours() {
    let xs = [1e-300f64, 1.0, 2.0, 0.5];
    let ys = [1e300f64, 1.0, 1.0, 4.0];

    let mut xv = V::splat(0.0);
    let mut yv = V::splat(0.0);

    for i in 0..V::LANES.min(4) {
        xv = xv.insertv(i, xs[i]);
        yv = yv.insertv(i, ys[i]);
    }

    let packed = xv.rel_entr_p::<Precision>(yv);

    for i in 0..V::LANES.min(4) {
        let alone = V::splat(xs[i]).rel_entr_p::<Precision>(V::splat(ys[i])).extract::<0>();
        let got = packed.extractv(i);
        assert!(
            (got - alone).abs() <= 1e-15 * alone.abs().max(1e-300),
            "lane {i}: packet {got}, alone {alone}"
        );
    }
}

/// The inverse hyperbolics at `ultra_performance` must not hand back a near-constant 0.0397 as
/// `x -> 0`, which is a relative error up to 4e7.
///
/// That constant is the diagnosis: this tier's float32 `ln` is a linear fit on the bit pattern
/// whose own documented budget is **0.0397 absolute** (`ln_f_internal` in
/// `crates/thermite/src/math/specialized/ps.rs`), which is the entire answer once the argument
/// of the log is near 1. The three functions have a correct small-argument arm, and skipping it
/// via `avoid_precision_branches()` (true only at `UltraPerformance`) produces that constant.
///
/// `ln` itself is not at fault and is not asserted on here. It is delivering what it promises.
#[test]
fn the_inverse_hyperbolics_do_not_saturate_toward_zero() {
    for &x in &[1e-2f32, 1e-3, 1e-4, 1e-5, 1e-7, 1e-9] {
        let a = W::splat(x).asinh_p::<UltraPerformance>().extract::<0>();
        let t = W::splat(x).atanh_p::<UltraPerformance>().extract::<0>();
        let c = W::splat(x).atanhc_p::<UltraPerformance>().extract::<0>();

        // Both are `x` to within `x^3`, so the tier has no excuse for missing them widely.
        for (name, got) in [("asinh", a), ("atanh", t)] {
            let err = ((got - x) / x).abs();
            assert!(
                err < 1e-4,
                "ultra_performance: {name}({x:e}) = {got:e}, want ~{x:e} (rel {err:.3e}) - \
                 ~0.0397 here is `ln`'s absolute error reaching the output"
            );
        }

        // atanhc = atanh(x)/x -> 1, and routes through atanh at this tier.
        let err = (c - 1.0).abs();
        assert!(
            err < 1e-4,
            "ultra_performance: atanhc({x:e}) = {c:e}, want ~1 (abs {err:.3e})"
        );
    }

    // Sign is preserved through the added select.
    let n = W::splat(-1e-5).atanh_p::<UltraPerformance>().extract::<0>();
    assert!(n < 0.0 && (n + 1e-5).abs() < 1e-9, "atanh(-1e-5) = {n:e}");

    // acosh's small arm sits at `x - 1`, and its log argument is near 1 for the same reason.
    for &t in &[1e-6f32, 1e-4, 1e-2, 0.1, 0.4] {
        let got = W::splat(1.0 + t).acosh_p::<UltraPerformance>().extract::<0>();
        let want = (1.0f32 + t).acosh();
        let err = ((got - want) / want).abs();
        assert!(
            err < 5e-2,
            "ultra_performance: acosh(1 + {t:e}) = {got:e}, want {want:e} (rel {err:.3e})"
        );
    }
}

/// The float64 twin, where `ln` is exact and the cause is instead `(1 + x)/(1 - x)` rounding to
/// a relative eps on a value near 1, so the log inherits an absolute eps. `atanh(1e-17)`
/// returned exactly 0.
#[test]
fn atanh_f64_does_not_collapse_at_tiny_arguments() {
    for &x in &[1e-8f64, 1e-10, 1e-12, 1e-14, 1e-17, 1e-30] {
        let got = V::splat(x).atanh_p::<UltraPerformance>().extract::<0>();
        assert!(got > 0.0, "ultra_performance: atanh({x:e}) = {got:e}");
        assert!(
            rel(got, x) < 1e-10,
            "ultra_performance: atanh({x:e}) = {got:e} (rel {:.3e})",
            rel(got, x)
        );
    }
}

/// The added guards must not disturb the range they were not written for.
#[test]
fn the_small_argument_guards_do_not_move_the_rest_of_the_domain() {
    for &x in &[0.4f32, 0.6, 0.9, 0.99] {
        let t = W::splat(x).atanh_p::<Precision>().extract::<0>();
        let want = x.atanh();
        assert!(((t - want) / want).abs() < 1e-5, "atanh({x}) = {t}, want {want}");
    }

    for &x in &[0.6f32, 1.0, 5.0, 100.0, 1e6] {
        let a = W::splat(x).asinh_p::<Precision>().extract::<0>();
        let want = x.asinh();
        assert!(((a - want) / want).abs() < 1e-5, "asinh({x}) = {a}, want {want}");
    }

    for &x in &[1.6f32, 2.0, 10.0, 1e6] {
        let c = W::splat(x).acosh_p::<Precision>().extract::<0>();
        let want = x.acosh();
        assert!(((c - want) / want).abs() < 1e-5, "acosh({x}) = {c}, want {want}");
    }
}
