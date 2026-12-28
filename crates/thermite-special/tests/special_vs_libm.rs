//! Correctness gate for `thermite-special` (which had **zero** tests).
//!
//! Each special function is swept over its valid domain and compared against
//! `libm` with a loose relative tolerance, the same philosophy as the core
//! `diff_math` gate: catch structural bugs (wrong sign, wrong identity, NaN
//! for a finite result, backend divergence), not audit ULPs. The default
//! `Performance` policy is in effect, so the bound is deliberately generous.
include!("common/wide.rs");

use thermite::math::policy::DefaultPolicy;
use thermite::math::policy::policies::{AveragePrecision, BestPrecision, Precision};
use thermite_special::{
    RealSpecialMath as _, RealSpecialMathWithPolicy as _, SpecialMath as _, SpecialMathWithPolicy as _,
};

fn close(got: f64, want: f64, tol: f64) -> bool {
    if got.is_nan() || want.is_nan() {
        return got.is_nan() == want.is_nan();
    }
    if got == want {
        return true;
    }
    if !got.is_finite() || !want.is_finite() {
        return got == want;
    }
    (got - want).abs() <= tol * want.abs().max(1.0)
}

/// Sweep `f` over `n` points of `[lo, hi]`, comparing each lane to `oracle`.
macro_rules! sweep_f32 {
    ($name:literal, $method:ident, $oracle:expr, $lo:expr, $hi:expr, $tol:expr) => {{
        let n = 4000usize;
        let mut buf = [0.0f32; 8];
        let mut i = 0;
        while i < n {
            for k in 0..8 {
                let t = ((i + k) as f32) / (n as f32);
                buf[k] = $lo + t * ($hi - $lo);
            }
            let got = f32x8::new(buf).$method().into_array();
            for k in 0..8 {
                let want = $oracle(buf[k]);
                assert!(
                    close(got[k] as f64, want as f64, $tol),
                    "{} f32 @ x={}: got {}, libm {}",
                    $name,
                    buf[k],
                    got[k],
                    want
                );
            }
            i += 8;
        }
    }};
}

macro_rules! sweep_f64 {
    ($name:literal, $method:ident, $oracle:expr, $lo:expr, $hi:expr, $tol:expr) => {{
        let n = 4000usize;
        let mut buf = [0.0f64; 4];
        let mut i = 0;
        while i < n {
            for k in 0..4 {
                let t = ((i + k) as f64) / (n as f64);
                buf[k] = $lo + t * ($hi - $lo);
            }
            let got = f64x4::new(buf).$method().into_array();
            for k in 0..4 {
                let want = $oracle(buf[k]);
                assert!(
                    close(got[k], want, $tol),
                    "{} f64 @ x={}: got {}, libm {}",
                    $name,
                    buf[k],
                    got[k],
                    want
                );
            }
            i += 4;
        }
    }};
}

#[test]
fn erf_f32() {
    sweep_f32!("erf", erf, libm::erff, -6.0, 6.0, 2.0e-3);
}
#[test]
fn erf_f64() {
    sweep_f64!("erf", erf, libm::erf, -6.0, 6.0, 1.0e-6);
}

#[test]
fn erfc_f32() {
    sweep_f32!("erfc", erfc, libm::erfcf, -4.0, 4.0, 3.0e-3);
}
#[test]
fn erfc_f64() {
    sweep_f64!("erfc", erfc, libm::erfc, -4.0, 4.0, 1.0e-6);
}

#[test]
fn tgamma_f32() {
    // Stay on the positive, non-pole side away from the rapid growth tail.
    sweep_f32!("tgamma", tgamma, libm::tgammaf, 0.1, 8.0, 5.0e-3);
}
#[test]
fn tgamma_f64() {
    sweep_f64!("tgamma", tgamma, libm::tgamma, 0.1, 8.0, 1.0e-6);
}

// The large-argument branch of `tgamma`, which no other test reaches.
//
// `tgamma_impl` splits `zgh^(z - 1/2)` into a half-exponent `h` so the full power
// never forms, then folds the tiny `denom` in BETWEEN the two halves. Associating
// it as `(h * h) * denom` instead overflows to +inf from x = 142.75 (f64) and
// x = 27.25 (f32) upward, the whole top third of the finite domain, which every
// sweep above misses because they stop at x = 8.
//
// Both tiers are checked on purpose. `Precision` has the exact factorial loop, so
// it is correct at integer arguments even when the split is broken, so only the
// non-integers expose it. `DefaultPolicy` has no such loop and fails everywhere.
// Testing the top tier alone sees the failure at non-integer arguments only.
#[test]
fn tgamma_f64_large_argument() {
    // 171.61 is the last finite Gamma in f64.
    sweep_f64!("tgamma", tgamma, libm::tgamma, 140.0, 171.6, 1.0e-6);

    // `sweep_f64!` takes an `ident`, so the policy form is spelled out.
    let n = 4000usize;
    let mut buf = [0.0f64; 4];
    let mut i = 0;
    while i < n {
        for k in 0..4 {
            let t = ((i + k) as f64) / (n as f64);
            buf[k] = 140.0 + t * 31.6;
        }
        let got = f64x4::new(buf).tgamma_p::<Precision>().into_array();
        for k in 0..4 {
            let want = libm::tgamma(buf[k]);
            assert!(
                close(got[k], want, 1.0e-9),
                "tgamma f64 Precision @ x={}: got {}, libm {}",
                buf[k],
                got[k],
                want
            );
        }
        i += 4;
    }
}

#[test]
fn tgamma_f32_large_argument() {
    // 34.65 is the last finite Gamma in f32.
    sweep_f32!("tgamma", tgamma, libm::tgammaf, 25.0, 34.6, 3.0e-3);

    let n = 4000usize;
    let mut buf = [0.0f32; 8];
    let mut i = 0;
    while i < n {
        for k in 0..8 {
            let t = ((i + k) as f32) / (n as f32);
            buf[k] = 25.0 + t * 9.6;
        }
        let got = f32x8::new(buf).tgamma_p::<Precision>().into_array();
        for k in 0..8 {
            let want = libm::tgammaf(buf[k]);
            assert!(
                close(got[k] as f64, want as f64, 3.0e-3),
                "tgamma f32 Precision @ x={}: got {}, libm {}",
                buf[k],
                got[k],
                want
            );
        }
        i += 8;
    }
}

// Past the overflow point the answer IS infinity, and this is not something the
// arithmetic can reach on its own: `h` overflows while `denom` underflows, and
// `inf * 0` is NaN. Before the guard, `tgamma(1e30)` and `tgamma(inf)` both returned
// NaN, as did everything above ~300 (f64) and ~100 (f32).
//
// `DefaultPolicy` and `Precision` both check overflow, so both must produce it.
#[test]
fn tgamma_overflows_to_infinity() {
    let big64 = [180.0f64, 300.0, 1.0e10, 1.0e30, 1.0e300, f64::INFINITY];
    for chunk in big64.chunks(4) {
        let mut buf = [200.0f64; 4];
        buf[..chunk.len()].copy_from_slice(chunk);

        for (name, got) in [
            ("DefaultPolicy", f64x4::new(buf).tgamma().into_array()),
            ("Precision", f64x4::new(buf).tgamma_p::<Precision>().into_array()),
        ] {
            for (i, v) in got.iter().enumerate() {
                assert!(
                    v.is_infinite() && v.is_sign_positive(),
                    "f64 {name}: tgamma({}) = {v}, want +inf",
                    buf[i]
                );
            }
        }
    }

    let big32 = [40.0f32, 100.0, 1.0e10, 1.0e30, 3.0e38, f32::INFINITY, 60.0, 500.0];
    for (name, got) in [
        ("DefaultPolicy", f32x8::new(big32).tgamma().into_array()),
        ("Precision", f32x8::new(big32).tgamma_p::<Precision>().into_array()),
    ] {
        for (i, v) in got.iter().enumerate() {
            assert!(
                v.is_infinite() && v.is_sign_positive(),
                "f32 {name}: tgamma({}) = {v}, want +inf",
                big32[i]
            );
        }
    }
}

// The guard sits at `int_cap` (172 / 36) while the true overflow points are 171.624 and
// 35.040. The gap is covered by the arithmetic, not by the guard, so it needs its own
// check, since a guard placed one integer too low would silently clip finite answers here.
#[test]
fn tgamma_is_finite_right_up_to_the_overflow_point() {
    let last64 = [171.0f64, 171.5, 171.6, 171.62];
    for (name, got) in [
        ("DefaultPolicy", f64x4::new(last64).tgamma().into_array()),
        ("Precision", f64x4::new(last64).tgamma_p::<Precision>().into_array()),
    ] {
        for (i, v) in got.iter().enumerate() {
            assert!(v.is_finite(), "f64 {name}: tgamma({}) = {v}, want finite", last64[i]);
            assert!(
                close(*v, libm::tgamma(last64[i]), 1.0e-6),
                "f64 {name}: tgamma({})",
                last64[i]
            );
        }
    }

    let last32 = [34.0f32, 34.5, 34.9, 35.0, 35.02, 33.0, 32.0, 30.0];
    for (name, got) in [
        ("DefaultPolicy", f32x8::new(last32).tgamma().into_array()),
        ("Precision", f32x8::new(last32).tgamma_p::<Precision>().into_array()),
    ] {
        for (i, v) in got.iter().enumerate() {
            assert!(v.is_finite(), "f32 {name}: tgamma({}) = {v}, want finite", last32[i]);
            assert!(
                close(*v as f64, libm::tgammaf(last32[i]) as f64, 3.0e-3),
                "f32 {name}: tgamma({}) = {v}",
                last32[i]
            );
        }
    }
}

// Reflected lanes: `Gamma` of a large negative non-integer is far below the smallest
// subnormal, so saturating to zero is the right answer. The overflow guard drives the
// reflected divisor to infinity, which lands there. Checked because it is a
// consequence of the guard rather than something written directly.
#[test]
fn tgamma_of_large_negative_saturates_to_zero() {
    let neg = [-180.5f64, -200.25, -1.0e10 - 0.5, -400.75];
    for (name, got) in [
        ("DefaultPolicy", f64x4::new(neg).tgamma().into_array()),
        ("Precision", f64x4::new(neg).tgamma_p::<Precision>().into_array()),
    ] {
        for (i, v) in got.iter().enumerate() {
            assert!(*v == 0.0, "f64 {name}: tgamma({}) = {v}, want +-0", neg[i]);
        }
    }
}

/// `lgamma(+-0) = +inf` (C99 F.10.5.3) at every tier. `-0` must not take the
/// negative-argument reflection, which evaluates `inf * 0` there.
#[test]
fn lgamma_of_signed_zero_is_infinity() {
    let z64 = f64x4::new([0.0, -0.0, 0.0, -0.0]);
    let z32 = f32x8::new([0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0]);
    for (name, got) in [
        ("DefaultPolicy", z64.lgamma().into_array()),
        (
            "Average",
            z64.lgamma_p::<AveragePrecision<DefaultPolicy>>().into_array(),
        ),
        ("Best", z64.lgamma_p::<BestPrecision<DefaultPolicy>>().into_array()),
        ("Precision", z64.lgamma_p::<Precision>().into_array()),
    ] {
        for v in got {
            assert_eq!(v, f64::INFINITY, "f64 lgamma_p::<{name}>(+-0) = {v}");
        }
    }
    for (name, got) in [
        ("DefaultPolicy", z32.lgamma().into_array()),
        (
            "Average",
            z32.lgamma_p::<AveragePrecision<DefaultPolicy>>().into_array(),
        ),
        ("Best", z32.lgamma_p::<BestPrecision<DefaultPolicy>>().into_array()),
        ("Precision", z32.lgamma_p::<Precision>().into_array()),
    ] {
        for v in got {
            assert_eq!(v, f32::INFINITY, "f32 lgamma_p::<{name}>(+-0) = {v}");
        }
    }
}

#[test]
fn lgamma_f32() {
    sweep_f32!("lgamma", lgamma, libm::lgammaf, 0.1, 40.0, 3.0e-3);
}
#[test]
fn lgamma_f64() {
    sweep_f64!("lgamma", lgamma, libm::lgamma, 0.1, 40.0, 1.0e-6);
}

// Exercise the `Best`-precision branches of the f64 gamma port (reflection for
// negatives, the integer fast-path, the (0,1) recurrence shift, and tiny-value
// handling) which the default `Performance` sweeps above do not reach.
#[test]
fn tgamma_f64_precision_wide() {
    let n = 4000usize;
    let mut buf = [0.0f64; 4];
    let mut i = 0;
    while i < n {
        for k in 0..4 {
            let t = ((i + k) as f64) / (n as f64);
            buf[k] = -8.0 + t * 16.0; // [-8, 8], includes negatives and integers
        }
        let got = f64x4::new(buf).tgamma_p::<Precision>().into_array();
        for k in 0..4 {
            let want = libm::tgamma(buf[k]);
            assert!(
                close(got[k], want, 1.0e-9),
                "tgamma f64 (Precision) @ x={}: got {}, libm {}",
                buf[k],
                got[k],
                want
            );
        }
        i += 4;
    }
}

#[test]
fn lgamma_f64_precision_wide() {
    let n = 4000usize;
    let mut buf = [0.0f64; 4];
    let mut i = 0;
    while i < n {
        for k in 0..4 {
            let t = ((i + k) as f64) / (n as f64);
            buf[k] = -20.0 + t * 60.0; // [-20, 40], includes negatives
        }
        let got = f64x4::new(buf).lgamma_p::<Precision>().into_array();
        for k in 0..4 {
            let want = libm::lgamma(buf[k]);
            // skip near the negative-integer poles where lgamma -> +inf
            if !want.is_finite() {
                continue;
            }
            assert!(
                close(got[k], want, 1.0e-9),
                "lgamma f64 (Precision) @ x={}: got {}, libm {}",
                buf[k],
                got[k],
                want
            );
        }
        i += 4;
    }
}

/// `lgamma` f64 against libm in ulps, away from the two zeros.
///
/// The existing wide sweep uses `close(.., 1e-9)`, whose tolerance floors at 1.0
/// and is therefore effectively absolute wherever `|lgamma| < 1`, which is the
/// entire interesting region. It cannot see a relative defect there.
///
/// Near `x = 1` and `x = 2` relative error is not a meaningful contract for
/// anybody: `lgamma` vanishes and libm itself measures up to 6.1e6 ulp against an
/// exact reference at `x = 2.000001`. Those neighbourhoods are excluded rather
/// than graded, as the ulpkit notes conclude too. Everywhere else libm
/// is a good yardstick, so a large disagreement here is ours.
#[test]
fn lgamma_f64_vs_libm_in_ulps_away_from_the_zeros() {
    fn ulps(got: f64, want: f64) -> f64 {
        if got == want || want == 0.0 {
            return 0.0;
        }
        let e = want.abs().log2().floor() as i32;
        ((got - want) / libm::exp2((e - 52) as f64)).abs()
    }

    let mut worst = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut worst_abs = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let n = 40000usize;
    let mut buf = [0.0f64; 4];
    let mut i = 0;
    while i < n {
        for k in 0..4 {
            let t = ((i + k) as f64) / (n as f64);
            buf[k] = 0.02 + t * 39.98; // (0, 40], positive side only
        }
        let got = f64x4::new(buf).lgamma_p::<Precision>().into_array();
        for k in 0..4 {
            let x = buf[k];
            let want = libm::lgamma(x);
            if !want.is_finite() {
                continue;
            }

            // The hybrid contract: error in ulps of `max(|want|, 1)`. Relative
            // where the answer is big, absolute where it is small. That is the
            // right measure for a function with interior zeros, and the only
            // one that can run THROUGH them: a pure relative measure divides by a
            // vanishing quantity, and a pure "ulps of 1.0" measure is meaningless
            // at x = 28 where lgamma is 65 and its own ulp is 2^-46, not 2^-52.
            let a = (got[k] - want).abs() / (libm::exp2(-52.0) * want.abs().max(1.0));
            if a > worst_abs.0 {
                worst_abs = (a, x, got[k], want);
            }

            // Relative error, only where it means something.
            if (x - 1.0).abs() < 0.25 || (x - 2.0).abs() < 0.25 {
                continue;
            }
            let u = ulps(got[k], want);
            if u > worst.0 {
                worst = (u, x, got[k], want);
            }
        }
        i += 4;
    }

    println!(
        "lgamma f64 vs libm: worst {:.1} rel-ulp at x={}, {:.2} hybrid-ulp at x={}",
        worst.0, worst.1, worst_abs.0, worst_abs.1
    );

    // The relative bound is loose on purpose and stays loose. Between its two
    // zeros `lgamma` is small, so relative error there is dominated by the
    // function's own magnitude and not by the kernel: at x = 1.343 the 52 rel-ulp
    // above is an ABSOLUTE error of 7.2e-17, a third of an ulp of unity.
    assert!(
        worst.0 < 200.0,
        "lgamma f64 (Precision) is {:.1} ulp from libm at x={} (got {}, libm {})",
        worst.0,
        worst.1,
        worst.2,
        worst.3
    );

    // This is the contract that actually holds, and the one worth guarding. It
    // covers the zeros too, where the relative check cannot go, and where libm
    // itself measures up to 6.1e6 ulp against an exact reference, so there is no
    // yardstick to be relatively accurate against in the first place.
    assert!(
        worst_abs.0 < 8.0,
        "lgamma f64 (Precision) hybrid error is {:.2} ulp of max(|lgamma|,1) at x={} (got {}, libm {})",
        worst_abs.0,
        worst_abs.1,
        worst_abs.2,
        worst_abs.3
    );
}

/// `erfinv` f64 against exact values, graded the only way a function with a zero
/// at the origin can be.
///
/// There is no `libm::erfinv`, so the references are `mpmath.erfinv` at 200 bits.
///
/// Graded in ulps of `max(|erfinv|, |y|)` rather than of `|erfinv|`. Near the
/// origin `erfinv(y) -> y*sqrt(pi)/2`, so it vanishes with `y` and a pure relative
/// measure divides by a quantity going to zero, the same trap `lgamma` sets at
/// its zeros. Scaling by `y` keeps the contract meaningful all the way down,
/// because the _input_ carries full relative precision even where the output is
/// tiny.
const ERFINV_REF: [(f64, f64); 34] = [
    (1e-08, 8.86226925452758e-09),
    (2.5e-08, 2.2155673136318953e-08),
    (5e-08, 4.4311346272637926e-08),
    (1e-07, 8.862269254527602e-08),
    (2.5e-07, 2.2155673136319312e-07),
    (5e-07, 4.43113462726408e-07),
    (1e-06, 8.8622692545299e-07),
    (2.4999999999999998e-06, 2.21556731363552e-06),
    (4.9999999999999996e-06, 4.4311346272927915e-06),
    (1e-05, 8.862269254759594e-06),
    (2.5e-05, 2.2155673139944166e-05),
    (5e-05, 4.431134630163961e-05),
    (0.0001, 8.862269277728948e-05),
    (0.00025, 0.00022155673498840318),
    (0.0005, 0.0004431134917280913),
    (0.001, 0.0008862271574665521),
    (0.0025, 0.002215570938857891),
    (0.005, 0.004431163629370727),
    (0.01, 0.008862501280950598),
    (0.025, 0.02215929959605285),
    (0.05, 0.044340387910005497),
    (0.1, 0.08885599049425769),
    (0.2, 0.1791434546212917),
    (0.25, 0.2253120550121781),
    (0.4, 0.37080715859355795),
    (0.5, 0.4769362762044699),
    (0.6, 0.5951160814499948),
    (0.8, 0.9061938024368233),
    (0.9, 1.1630871536766743),
    (0.99, 1.8213863677184494),
    (0.999, 2.3267537655135246),
    (0.9999, 2.75106390571208),
    (0.99999, 3.123413274341571),
    (0.999999, 3.458910737275499),
];

/// `erfinv` f32 at the top of its range: every f32 up to `nextbelow(1)` reaches the tail
/// polynomial with its own value, `+-1` is `+-inf`, and past 1 is NaN. References are mpmath
/// at the exact f32 inputs.
#[test]
fn erfinv_f32_near_one() {
    let x = [
        1.0f32 - 2.0f32.powi(-24),
        1.0 - 2.0f32.powi(-20),
        0.99999,
        0.999999,
        1.0,
        -1.0,
        1.5,
        -(1.0 - 2.0f32.powi(-24)),
    ];
    let want = [
        3.8325068569007109095,
        3.4655050258033307173,
        3.1232057711650707555,
        3.4570747260359500124,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        -3.8325068569007109095,
    ];
    for (name, got) in [
        ("DefaultPolicy", f32x8::new(x).erfinv().into_array()),
        ("Precision", f32x8::new(x).erfinv_p::<Precision>().into_array()),
    ] {
        for k in 0..8 {
            let (g, w) = (got[k] as f64, want[k]);
            let ok = if w.is_finite() {
                // A few f32 ulps of the value. The tail polynomial is Giles' single-precision fit.
                (g - w).abs() <= 4.0 * f32::EPSILON as f64 * w.abs()
            } else {
                g.is_nan() == w.is_nan() && (w.is_nan() || g == w)
            };
            assert!(ok, "erfinv f32 {name}({}): got {g}, want {w}", x[k]);
        }
    }
}

#[test]
fn erfinv_f64_against_exact_values() {
    let mut worst = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut worst_rel = 0.0f64;
    for chunk in ERFINV_REF.chunks(4) {
        let mut buf = [0.5f64; 4];
        for (k, (y, _)) in chunk.iter().enumerate() {
            buf[k] = *y;
        }
        let got = f64x4::new(buf).erfinv_p::<Precision>().into_array();
        for (k, (y, want)) in chunk.iter().enumerate() {
            let rel = ((got[k] - want) / want).abs();
            if rel > worst_rel {
                worst_rel = rel;
                worst = (rel, *y, got[k], *want);
            }
        }
    }
    println!(
        "erfinv f64: worst {:.3e} relative at y={} (got {}, exact {})",
        worst.0, worst.1, worst.2, worst.3
    );
    // Contract: a few ulps everywhere, including down to y = 1e-8. 1e-15 is 4.5 ulp
    // of a value near 1, and two Halley steps from a 1% seed have no business missing
    // it. A residual formed with `1 - |y|` in it measures 1.38e-8 at y = 2.5e-8, which
    // is why it comes from the small-x erf directly.
    assert!(
        worst_rel < 1.0e-15,
        "erfinv f64 (Precision) relative error {:.3e} at y={} (got {}, exact {})",
        worst_rel,
        worst.1,
        worst.2,
        worst.3
    );
}

#[test]
fn tgamma_f32_precision_wide() {
    let n = 4000usize;
    let mut buf = [0.0f32; 8];
    let mut i = 0;
    while i < n {
        for k in 0..8 {
            let t = ((i + k) as f32) / (n as f32);
            buf[k] = -8.0 + t * 16.0; // [-8, 8], includes negatives and integers
        }
        let got = f32x8::new(buf).tgamma_p::<Precision>().into_array();
        for k in 0..8 {
            let want = libm::tgammaf(buf[k]);
            assert!(
                close(got[k] as f64, want as f64, 5.0e-5),
                "tgamma f32 (Precision) @ x={}: got {}, libm {}",
                buf[k],
                got[k],
                want
            );
        }
        i += 8;
    }
}

// The default `Performance` policy takes the low-precision Pade branch in the f32
// `lgamma_r`, so the f32 Lanczos path is only reachable at `Best` precision.
#[test]
fn lgamma_f32_precision_wide() {
    let n = 4000usize;
    let mut buf = [0.0f32; 8];
    let mut i = 0;
    while i < n {
        for k in 0..8 {
            let t = ((i + k) as f32) / (n as f32);
            buf[k] = -20.0 + t * 60.0; // [-20, 40], includes negatives
        }
        let got = f32x8::new(buf).lgamma_p::<Precision>().into_array();
        for k in 0..8 {
            let want = libm::lgammaf(buf[k]);
            if !want.is_finite() {
                continue;
            }
            assert!(
                close(got[k] as f64, want as f64, 3.0e-4),
                "lgamma f32 (Precision) @ x={}: got {}, libm {}",
                buf[k],
                got[k],
                want
            );
        }
        i += 8;
    }
}

// B(a, b) = exp(lgamma(a) + lgamma(b) - lgamma(a + b)) for a, b > 0.
fn beta_ref(a: f64, b: f64) -> f64 {
    (libm::lgamma(a) + libm::lgamma(b) - libm::lgamma(a + b)).exp()
}

#[test]
fn beta_f32() {
    let mut a = [0.0f32; 8];
    let mut b = [0.0f32; 8];
    for i in 0..64 {
        for k in 0..8 {
            a[k] = 0.25 + (i as f32) * 0.125;
            b[k] = 0.25 + (k as f32) * 0.75;
        }
        let got = f32x8::new(a).beta(f32x8::new(b)).into_array();
        for k in 0..8 {
            let want = beta_ref(a[k] as f64, b[k] as f64);
            assert!(
                close(got[k] as f64, want, 1.0e-5),
                "beta f32 @ a={}, b={}: got {}, ref {}",
                a[k],
                b[k],
                got[k],
                want
            );
        }
    }
}

#[test]
fn beta_f64() {
    let mut a = [0.0f64; 4];
    let mut b = [0.0f64; 4];
    for i in 0..64 {
        for k in 0..4 {
            a[k] = 0.25 + (i as f64) * 0.125;
            b[k] = 0.25 + (k as f64) * 0.75;
        }
        let got = f64x4::new(a).beta(f64x4::new(b)).into_array();
        for k in 0..4 {
            let want = beta_ref(a[k], b[k]);
            assert!(
                close(got[k], want, 1.0e-12),
                "beta f64 @ a={}, b={}: got {}, ref {}",
                a[k],
                b[k],
                got[k],
                want
            );
        }
    }
}

// libm has no digamma, so use a high-accuracy scalar reference: shift the argument
// up to x >= 12 with the recurrence psi(x) = psi(x+1) - 1/x (valid for any non-pole x,
// including negative non-integers), then the Bernoulli asymptotic series. Independent
// of the implementation under test (different threshold, more series terms).
fn digamma_ref(mut x: f64) -> f64 {
    let mut result = 0.0;
    while x < 12.0 {
        result -= 1.0 / x;
        x += 1.0;
    }
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    result += x.ln() - 0.5 * inv;
    let mut t = inv2;
    result -= t / 12.0; // B2/(2)  = 1/12
    t *= inv2;
    result += t / 120.0; // -B4/4  = 1/120
    t *= inv2;
    result -= t / 252.0; // B6/6   = 1/252
    t *= inv2;
    result += t / 240.0; // -B8/8  = 1/240
    t *= inv2;
    result -= t / 132.0; // B10/10 = 1/132
    result
}

#[test]
fn digamma_f64() {
    let n = 4000usize;
    let mut buf = [0.0f64; 4];
    let mut i = 0;
    while i < n {
        for k in 0..4 {
            let t = ((i + k) as f64) / (n as f64);
            buf[k] = 0.05 + t * (20.0 - 0.05); // positive domain (pole only at 0)
        }
        let got = f64x4::new(buf).digamma().into_array();
        for k in 0..4 {
            let want = digamma_ref(buf[k]);
            assert!(
                close(got[k], want, 1.0e-6),
                "digamma f64 @ x={}: got {}, ref {}",
                buf[k],
                got[k],
                want
            );
        }
        i += 4;
    }
}

// Exercises the reflection path (x <= -1) at Precision, skipping the integer poles.
#[test]
fn digamma_f64_reflection() {
    let n = 4000usize;
    let mut buf = [0.0f64; 4];
    let mut i = 0;
    while i < n {
        for k in 0..4 {
            let t = ((i + k) as f64) / (n as f64);
            buf[k] = -8.0 + t * 7.0; // [-8, -1]
        }
        let got = f64x4::new(buf).digamma_p::<Precision>().into_array();
        for k in 0..4 {
            // skip within 0.02 of a negative integer (digamma pole)
            if (buf[k] - buf[k].round()).abs() < 0.02 {
                continue;
            }
            let want = digamma_ref(buf[k]);
            assert!(
                close(got[k], want, 1.0e-7),
                "digamma f64 reflect @ x={}: got {}, ref {}",
                buf[k],
                got[k],
                want
            );
        }
        i += 4;
    }
}

// `trigamma` is public on `SpecialMath` as of the polygamma arc. These tests use the
// public `_p` spelling (importing `SpecializedSpecialMath` at file scope would make
// every method the two traits share ambiguous).
mod trigamma {
    use super::*;

    // psi_1 reference: recurrence psi_1(x) = 1/x^2 + psi_1(x+1) walks any x (including
    // negative non-integers) up past the poles, then the Bernoulli asymptotic series
    //   psi_1(x) ~ 1/x + 1/(2x^2) + sum_{k>=1} B_2k / x^(2k+1).
    // Independent of the implementation under test: no minimax rationals, and it never
    // touches the reflection identity, so the reflection test below is a real check.
    fn trigamma_ref(mut x: f64) -> f64 {
        let mut result = 0.0;
        while x < 20.0 {
            result += 1.0 / (x * x);
            x += 1.0;
        }
        let inv = 1.0 / x;
        let inv2 = inv * inv;
        result += inv + 0.5 * inv2;
        let mut t = inv2 * inv; // 1/x^3
        result += t / 6.0; // B2  =  1/6
        t *= inv2;
        result -= t / 30.0; // B4  = -1/30
        t *= inv2;
        result += t / 42.0; // B6  =  1/42
        t *= inv2;
        result -= t / 30.0; // B8  = -1/30
        t *= inv2;
        result += t * 5.0 / 66.0; // B10 =  5/66
        result
    }

    // Closed forms: psi_1(1) = pi^2/6, psi_1(2) = pi^2/6 - 1, psi_1(1/2) = pi^2/2.
    #[test]
    fn trigamma_f64_exact_points() {
        let pi2 = core::f64::consts::PI * core::f64::consts::PI;
        let buf = [1.0, 2.0, 0.5, 3.0];
        let want = [pi2 / 6.0, pi2 / 6.0 - 1.0, pi2 / 2.0, pi2 / 6.0 - 1.25];
        let got = f64x4::new(buf).trigamma_p::<Precision>().into_array();
        for k in 0..4 {
            assert!(
                close(got[k], want[k], 1.0e-14),
                "trigamma f64 @ x={}: got {}, exact {}",
                buf[k],
                got[k],
                want[k]
            );
        }
    }

    #[test]
    fn trigamma_f64() {
        let n = 4000usize;
        let mut buf = [0.0f64; 4];
        let mut i = 0;
        while i < n {
            for k in 0..4 {
                let t = ((i + k) as f64) / (n as f64);
                buf[k] = 0.05 + t * (20.0 - 0.05); // positive domain (pole only at 0)
            }
            let got = f64x4::new(buf).trigamma_p::<DefaultPolicy>().into_array();
            for k in 0..4 {
                let want = trigamma_ref(buf[k]);
                assert!(
                    close(got[k], want, 1.0e-13),
                    "trigamma f64 @ x={}: got {}, ref {}",
                    buf[k],
                    got[k],
                    want
                );
            }
            i += 4;
        }
    }

    // Exercises the reflection path (x <= 0), skipping the double poles at the negative
    // integers, plus the single-step recurrence on (0, 1).
    #[test]
    fn trigamma_f64_reflection() {
        let n = 4000usize;
        let mut buf = [0.0f64; 4];
        let mut i = 0;
        while i < n {
            for k in 0..4 {
                let t = ((i + k) as f64) / (n as f64);
                buf[k] = -8.0 + t * 8.0; // [-8, 0]
            }
            let got = f64x4::new(buf).trigamma_p::<Precision>().into_array();
            for k in 0..4 {
                if (buf[k] - buf[k].round()).abs() < 0.02 {
                    continue;
                }
                let want = trigamma_ref(buf[k]);
                assert!(
                    close(got[k], want, 1.0e-12),
                    "trigamma f64 reflect @ x={}: got {}, ref {}",
                    buf[k],
                    got[k],
                    want
                );
            }
            i += 4;
        }
    }

    // The poles: psi_1 has a double pole at 0 and the negative integers, so unlike psi
    // both one-sided limits are +inf.
    #[test]
    fn trigamma_f64_poles() {
        let buf = [0.0, -1.0, -2.0, -7.0];
        let got = f64x4::new(buf).trigamma_p::<Precision>().into_array();
        for k in 0..4 {
            assert!(
                got[k] == f64::INFINITY,
                "trigamma f64 pole @ x={}: got {}, want +inf",
                buf[k],
                got[k]
            );
        }
    }

    #[test]
    fn trigamma_f32() {
        let n = 4000usize;
        let mut buf = [0.0f32; 8];
        let mut i = 0;
        while i < n {
            for k in 0..8 {
                let t = ((i + k) as f32) / (n as f32);
                buf[k] = 0.05 + t * (20.0 - 0.05);
            }
            let got = f32x8::new(buf).trigamma_p::<DefaultPolicy>().into_array();
            for k in 0..8 {
                let want = trigamma_ref(buf[k] as f64);
                assert!(
                    close(got[k] as f64, want, 1.0e-6),
                    "trigamma f32 @ x={}: got {}, ref {}",
                    buf[k],
                    got[k],
                    want
                );
            }
            i += 8;
        }
    }
}

#[test]
fn digamma_f32() {
    let n = 4000usize;
    let mut buf = [0.0f32; 8];
    let mut i = 0;
    while i < n {
        for k in 0..8 {
            let t = ((i + k) as f32) / (n as f32);
            buf[k] = 0.05 + t * (20.0 - 0.05);
        }
        let got = f32x8::new(buf).digamma().into_array();
        for k in 0..8 {
            let want = digamma_ref(buf[k] as f64);
            assert!(
                close(got[k] as f64, want, 2.0e-3),
                "digamma f32 @ x={}: got {}, ref {}",
                buf[k],
                got[k],
                want
            );
        }
        i += 8;
    }
}

// Round-trip check: the standard-normal CDF of probit(p) must recover p.
// cdf(x) = 0.5 * (1 + erf(x / sqrt(2))), using libm::erf as the oracle.
fn normal_cdf(x: f64) -> f64 {
    0.5 * (1.0 + libm::erf(x * core::f64::consts::FRAC_1_SQRT_2))
}

#[test]
fn probit_f64() {
    let n = 4000usize;
    let mut buf = [0.0f64; 4];
    let mut i = 0;
    while i < n {
        for k in 0..4 {
            let t = ((i + k) as f64) / (n as f64);
            buf[k] = 1.0e-6 + t * (1.0 - 2.0e-6); // p in (0, 1), away from the tails
        }
        let got = f64x4::new(buf).probit_p::<Precision>().into_array();
        for k in 0..4 {
            let round_trip = normal_cdf(got[k]);
            assert!(
                close(round_trip, buf[k], 1.0e-9),
                "probit f64 @ p={}: probit={}, cdf(probit)={}",
                buf[k],
                got[k],
                round_trip
            );
        }
        i += 4;
    }
}

/// Distance from `got` to `want` in ulps of `f32`, `want` being the exact value.
///
/// Not a bit-pattern difference: the two are different formats. `want` is an `f64`
/// standing in for the exact answer, so the ulp is the spacing of `f32` at that
/// magnitude and the quotient is allowed to be fractional. That is the quantity a
/// coefficient table is judged on.
fn ulps_f32(got: f32, want: f64) -> f64 {
    if got as f64 == want {
        return 0.0;
    }
    let ulp = if want == 0.0 {
        f32::MIN_POSITIVE as f64
    } else {
        // Spacing of f32 at |want|: 2^(exponent - 23).
        let e = want.abs().log2().floor() as i32;
        libm::exp2((e - 23) as f64)
    };
    ((got as f64 - want) / ulp).abs()
}

/// `probit` in f32 carries its own minimax fit rather than Acklam's f64 seed
/// coefficients, because this path performs no refinement step. Graded against the
/// f64 implementation, which does refine and is accurate to a few ulps of f64 --
/// far inside one ulp of f32, so it stands in for the exact value here.
///
/// The bound is a regression guard, not a knife edge. Acklam's coefficients
/// measured about 1270 ulp on this path. The fit measures about 25 central and 2
/// in the tail, so 60 catches a real regression while leaving room for the
/// evaluation to differ across backends.
#[test]
fn probit_f32_matches_the_refined_f64_path() {
    // Both precision levels, because they are not the same code: the polynomial
    // evaluator differs between them, so one coefficient set has to serve two
    // evaluation schemes and the fit was scored against neither exactly.
    probit_f32_at_tier::<AveragePrecision<DefaultPolicy>>("Average");
    probit_f32_at_tier::<BestPrecision<DefaultPolicy>>("Best");
}

fn probit_f32_at_tier<Pol: thermite::math::policy::Policy>(tier: &str) {
    let mut worst_central = (0.0f64, 0.0f64, 0.0f32, 0.0f64); // ulp, p, got, want
    let mut worst_tail = (0.0f64, 0.0f64, 0.0f32, 0.0f64);
    let mut worst_reflected = (0.0f64, 0.0f64, 0.0f32, 0.0f64);

    // Both branches, and both sides of the 0.02425 breakpoint. Sweeping in log
    // space below the breakpoint puts points where the tail branch actually lives
    // rather than crowding them all against it.
    let mut probes: Vec<f64> = Vec::new();
    for i in 1..2000 {
        probes.push(i as f64 / 2000.0); // central, uniform
    }
    for i in 0..600 {
        let t = i as f64 / 600.0;
        probes.push(libm::exp2(-4.0 - t * 40.0)) // tail, down to ~1e-13
    }

    let mut buf = [0.0f32; 4];
    for chunk in probes.chunks(4) {
        for (k, slot) in buf.iter_mut().enumerate() {
            *slot = chunk.get(k).copied().unwrap_or(0.5) as f32;
        }
        let got = f32x4::new(buf).probit_p::<Pol>().into_array();
        for k in 0..chunk.len() {
            let p = buf[k] as f64; // grade at the f32 input actually evaluated
            let want = f64x4::splat(p).probit_p::<Precision>().extract::<0>();

            // `probit` has a zero at p = 0.5, and relative error means nothing
            // across it: the f64 reference returns -2.8e-16 there where the exact
            // answer is 0, so grading f32's (correct) 0 against it in ulps of
            // 2.8e-16 invents a ten-million-ulp defect out of a reference that is
            // itself the less accurate of the two. Near the zero the contract is
            // absolute, so check it that way and move on.
            if want.abs() < 1.0e-6 {
                assert!(
                    (got[k] as f64 - want).abs() < 1.0e-6,
                    "probit f32 near its zero @ p={p}: got {}, want {want}",
                    got[k]
                );
                continue;
            }

            let u = ulps_f32(got[k], want);
            // Three buckets, not two. The kernel reflects with `p.min(1 - p)`, and
            // for p near 1 that subtraction destroys most of the information in the
            // input before any polynomial is touched: at p = 0.9995 the f32
            // `1 - p` is wrong by 1.2e-4 relative, and probit's slope there turns
            // that into ~90 ulp on its own. Scoring the reflected half together
            // with the direct half therefore reports the reflection, not the
            // coefficients, and no refit can move it.
            let slot = if p > 0.5 {
                &mut worst_reflected
            } else if p < 0.02425 {
                &mut worst_tail
            } else {
                &mut worst_central
            };
            if u > slot.0 {
                *slot = (u, p, got[k], want);
            }
        }
    }

    // Assert on the maximum, not on the first offender: a bound that trips inside
    // the loop reports whichever point happened to come first, which is rarely the
    // one worth looking at.
    assert!(
        // Measured: Average 78/2.8/95, Best 70/2.6/~85. Bounds are
        // regression guards with headroom, not targets.
        worst_central.0 < 110.0 && worst_tail.0 < 20.0 && worst_reflected.0 < 130.0,
        "probit f32 [{tier}]:\n  central worst {:.1} ulp at p={} (got {}, want {})\
         \n  tail    worst {:.1} ulp at p={} (got {}, want {})\
         \n  reflect worst {:.1} ulp at p={} (got {}, want {})",
        worst_central.0,
        worst_central.1,
        worst_central.2,
        worst_central.3,
        worst_tail.0,
        worst_tail.1,
        worst_tail.2,
        worst_tail.3,
        worst_reflected.0,
        worst_reflected.1,
        worst_reflected.2,
        worst_reflected.3,
    );

    // Guard the other direction too: if these ever pass trivially, the test has
    // stopped measuring something.
    assert!(
        worst_central.0 > 0.0 && worst_tail.0 > 0.0,
        "probit f32 matched f64 exactly everywhere, which means this test is not \
         evaluating what it thinks it is (central {}, tail {})",
        worst_central.0,
        worst_tail.0
    );
    println!(
        "probit f32 [{tier}]: {:.1} ulp central, {:.1} ulp tail, {:.1} ulp reflected (p > 0.5)",
        worst_central.0, worst_tail.0, worst_reflected.0
    );
}

// Round-trip check: erf(erfinv(y)) must recover y, using libm::erf as the oracle.
// Sweeps into the tails (|y| -> 1) where the previous fit degraded badly.
#[test]
fn erfinv_f64() {
    let n = 4000usize;
    let mut buf = [0.0f64; 4];
    let mut i = 0;
    while i < n {
        for k in 0..4 {
            let t = ((i + k) as f64) / (n as f64);
            buf[k] = -0.999999 + t * (2.0 * 0.999999); // (-1, 1), into the tails
        }
        let got = f64x4::new(buf).erfinv_p::<Precision>().into_array();
        for k in 0..4 {
            let round_trip = libm::erf(got[k]);
            assert!(
                close(round_trip, buf[k], 1.0e-9),
                "erfinv f64 @ y={}: erfinv={}, erf(erfinv)={}",
                buf[k],
                got[k],
                round_trip
            );
        }
        i += 4;
    }
}

// Default (Performance) policy uses a single Halley step, so verify it is still solid.
#[test]
fn erfinv_f64_default() {
    let n = 4000usize;
    let mut buf = [0.0f64; 4];
    let mut i = 0;
    while i < n {
        for k in 0..4 {
            let t = ((i + k) as f64) / (n as f64);
            buf[k] = -0.9999 + t * (2.0 * 0.9999);
        }
        let got = f64x4::new(buf).erfinv().into_array();
        for k in 0..4 {
            let round_trip = libm::erf(got[k]);
            assert!(
                close(round_trip, buf[k], 1.0e-6),
                "erfinv f64 (default) @ y={}: erfinv={}, erf(erfinv)={}",
                buf[k],
                got[k],
                round_trip
            );
        }
        i += 4;
    }
}

// Exercises the kind-dispatched public entry point SpecialMath::ellint with the request structs,
// end-to-end through the trait plumbing (vector path).
#[test]
fn ellint_public_api() {
    use thermite_special::elliptic::{EllintE, EllintEInc, EllintF, EllintK};

    // Complete: K(0.5), E(0.5).
    let k = f64x4::splat(0.5);
    let kk = f64x4::ellint_p::<Precision, _>(EllintK { k }).into_array();
    let ee = f64x4::ellint_p::<Precision, _>(EllintE { k }).into_array();
    assert!(close(kk[0], 1.685750354812596, 1.0e-12), "K(0.5) = {}", kk[0]);
    assert!(close(ee[0], 1.467462209339427, 1.0e-12), "E(0.5) = {}", ee[0]);

    // Incomplete: F(phi, k) and E(phi, k) from the reference tables.
    let phi = f64x4::splat(1.302990057703935);
    let k2 = f64x4::splat(0.1279518954120547);
    let f = f64x4::ellint_p::<Precision, _>(EllintF { phi, k: k2 }).into_array();
    let e = f64x4::ellint_p::<Precision, _>(EllintEInc { phi, k: k2 }).into_array();
    assert!(close(f[0], 1.307312511398114, 1.0e-12), "F(phi,k) = {}", f[0]);
    assert!(close(e[0], 1.298690225567921, 1.0e-12), "E(phi,k) = {}", e[0]);
}

// Exercises the public Carlson entry point (SpecialMath::carlson + CarlsonKind request structs)
// through the crate's re-export, confirming the type-dispatched API and per-kind arity are reachable.
#[test]
fn carlson_public_api() {
    use thermite_special::elliptic::{CarlsonRc, CarlsonRf, CarlsonRg, CarlsonRj};

    let q = f64x4::splat(4.0);
    // R_F(4,4,4)=1/2, R_G(4,4,4)=2, R_C(4,4)=1/2, R_J(4,4,4,4)=1/8 (each its own named fields).
    let rf = f64x4::carlson_p::<Precision, _>(CarlsonRf { x: q, y: q, z: q }).into_array();
    let rg = f64x4::carlson_p::<Precision, _>(CarlsonRg { x: q, y: q, z: q }).into_array();
    let rc = f64x4::carlson_p::<Precision, _>(CarlsonRc { x: q, y: q }).into_array();
    let rj = f64x4::carlson_p::<Precision, _>(CarlsonRj { x: q, y: q, z: q, p: q }).into_array();
    assert!(close(rf[0], 0.5, 1.0e-13), "R_F = {}", rf[0]);
    assert!(close(rg[0], 2.0, 1.0e-13), "R_G = {}", rg[0]);
    assert!(close(rc[0], 0.5, 1.0e-13), "R_C = {}", rc[0]);
    assert!(close(rj[0], 0.125, 1.0e-13), "R_J = {}", rj[0]);
    // Default-policy entry, V inferred from the request struct.
    let rf_def = f64x4::carlson(CarlsonRf { x: q, y: q, z: q }).into_array();
    assert!(close(rf_def[0], 0.5, 1.0e-13), "R_F default = {}", rf_def[0]);

    // Scalar path through the Scalar* trait (wrap -> vector eval -> unwrap).
    use thermite_special::ScalarSpecialMath as _;
    let rf_s = f64::scalar_carlson(CarlsonRf {
        x: 4.0_f64,
        y: 4.0,
        z: 4.0,
    });
    assert!(close(rf_s, 0.5, 1.0e-13), "scalar R_F = {rf_s}");
}

/// Finite answers whose intermediates leave the format, and limits at infinity. Finite
/// references from mpmath at the binary input.
#[test]
fn extreme_arguments_reach_their_limits() {
    let d = f64x4::splat;
    let f = f32x8::splat;
    let inf = f64::INFINITY;
    let near32 = |name: &str, got: f32x8, want: f32, tol: f32| {
        let got = got.extract::<0>();
        assert!((got / want - 1.0).abs() <= tol, "{name}: {got:e}, want {want:e}");
    };
    let near64 = |name: &str, got: f64x4, want: f64, tol: f64| {
        let got = got.extract::<0>();
        assert!((got / want - 1.0).abs() <= tol, "{name}: {got:e}, want {want:e}");
    };

    near32("lgamma(1e8)", f(1e8).lgamma(), 1742068066.1, 1e-5);
    near32("lgamma(-1e-24)", f(-1e-24).lgamma(), 55.262042, 1e-5);
    near32("tgamma(-1e-24)", f(-1e-24).tgamma_p::<Precision>(), -1e24, 1e-5);
    near32("zeta(-40.5)", f(-40.5).zeta(), -5.5304875851e15, 1e-3);
    near64("zeta(-200.5)", d(-200.5).zeta(), -2.3200006633528991e215, 1e-10);
    assert_eq!(f(-36.0).zeta().extract::<0>(), 0.0);
    assert_eq!(d(1e200).zeta().extract::<0>(), 1.0);
    near32("planck(95)", f(95.0).planck(), 4.73363791727e-36, 1e-3);
    near64("planck(720)", d(720.0).planck(), 7.5852608254326257e-305, 1e-11);
    assert_eq!(d(inf).planck().extract::<0>(), 0.0);
    near64("W_-1(-1e-306)", d(-1e-306).lambert_w().1, -711.15793298928814, 1e-13);
    near32("W_-1(-1e-37)", f(-1e-37).lambert_w().1, -89.6920303672, 1e-6);

    assert_eq!(d(0.0).probit().extract::<0>(), -inf);
    assert_eq!(d(1.0).probit().extract::<0>(), inf);
    assert_eq!(d(-1e200).erfcx().extract::<0>(), inf);
    assert_eq!(f(89.0).inv_digamma().extract::<0>(), f32::INFINITY);
    assert_eq!(d(inf).hermite_function_n::<1>().extract::<0>(), 0.0);
    assert_eq!(d(-inf).swish(d(1.0)).extract::<0>(), 0.0);
    assert_eq!(d(-inf).gelu(d(1.0)).extract::<0>(), 0.0);
    assert_eq!(d(inf).expint_n::<2>().extract::<0>(), 0.0);
    assert_eq!(d(1e200).gaussian_p::<Precision>(d(1.0), d(1.0)).extract::<0>(), 0.0);
    assert_eq!(f(4e7).algebraic_sigmoid_n::<5>().extract::<0>(), 1.0);
    assert_eq!(f(1e20).algebraic_swish().extract::<0>(), 1e20);
    assert_eq!(f(-1e20).algebraic_swish().extract::<0>(), 0.0);
}

/// Gamma(-0.5) < 0 < Gamma(-1.5): the sign flips at every negative pole.
#[test]
fn lgamma_r_sign_at_negative_arguments() {
    let (_, sign) = f64x4::new([-0.5, -1.5, -2.5, 2.5]).lgamma_r();
    assert_eq!(sign.into_array().as_slice(), &[-1.0, 1.0, -1.0, 1.0]);
    let (_, sign) = f32x8::splat(-0.5).lgamma_r();
    assert_eq!(sign.extract::<0>(), -1.0);
}

#[test]
fn logistic_sigmoid_f32() {
    sweep_f32!(
        "sigmoid",
        logistic_sigmoid,
        |x: f32| 1.0 / (1.0 + (-x).exp()),
        -30.0,
        30.0,
        2.0e-3
    );
}
#[test]
fn logistic_sigmoid_f64() {
    sweep_f64!(
        "sigmoid",
        logistic_sigmoid,
        |x: f64| 1.0 / (1.0 + (-x).exp()),
        -30.0,
        30.0,
        1.0e-6
    );
}
