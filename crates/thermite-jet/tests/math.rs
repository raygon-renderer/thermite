//! Transcendental math on jets.
//!
//! Every check is against a closed form or an exact identity, never against
//! another jet computation of the same thing. A chain rule would pass the
//! order-1 assertions in this file and fail almost every order-2 one.

use thermite::math::{RealMath, TranscendentalMath};
use thermite::prelude::*;
use thermite_jet::TaylorJet;

type S = Vector<f64>;
const C: usize = 6;
type J = TaylorJet<S, C>;

fn seed(x: f64) -> J {
    J::variable(S::splat(x))
}

/// Normalized coefficient `c_k = f^(k)(x)/k!` out of lane 0.
fn coeff(j: J, k: usize) -> f64 {
    j.coefficient(k).extract::<0>()
}

/// Un-normalized derivative `f^(k)(x)` out of lane 0.
fn deriv(j: J, k: usize) -> f64 {
    j.extractv(0).derivative(k)
}

#[track_caller]
fn close(a: f64, b: f64, what: &str) {
    let tol = 1e-11 * b.abs().max(1.0);
    assert!((a - b).abs() <= tol, "{what}: {a} != {b}");
}

/// Zero and negative bases with a constant exponent, and arguments whose `sinh`, `cosh` or
/// squares leave the exponent range.
#[test]
fn edges_of_the_domain() {
    let c = |x: f64| J::constant(S::splat(x));

    let j = seed(0.0).powf(c(2.0));
    assert_eq!((deriv(j, 0), deriv(j, 1), deriv(j, 2), deriv(j, 3)), (0.0, 0.0, 2.0, 0.0));
    // An exponent between orders: everything below it is 0, the first one above is infinite.
    let j = seed(0.0).powf(c(2.5));
    assert_eq!((deriv(j, 0), deriv(j, 1), deriv(j, 2), deriv(j, 3)), (0.0, 0.0, 0.0, f64::INFINITY));
    // 1 - (1 - t)^2 at t = 1, the mirrored form an ease-out takes: slope 0, then -2.
    let j = J::one() - (J::one() - seed(1.0)).powf(c(2.0));
    assert_eq!((deriv(j, 0), deriv(j, 1), deriv(j, 2)), (1.0, 0.0, -2.0));

    let j = seed(-2.0).powf(c(2.0));
    close(deriv(j, 1), -4.0, "d (-2)^2");
    close(deriv(j, 2), 2.0, "d2 (-2)^2");
    close(deriv(seed(-8.0).cbrt(), 1), 1.0 / 12.0, "d cbrt(-8)");

    let j = seed(800.0).tanh();
    assert_eq!((deriv(j, 0), deriv(j, 1), deriv(j, 2)), (1.0, 0.0, 0.0));

    // d/dy atan2(y, x) = x / (x^2 + y^2) = 1 / (2x) on the diagonal
    let d = deriv(seed(1e-200).atan2(c(1e-200)), 1);
    assert!((d / 5e199 - 1.0).abs() < 1e-12, "d atan2 at 1e-200: {d:e}");

    let q = c(49.0) / c(49.0);
    assert_eq!(deriv(q, 0), 1.0);
    assert_eq!(TaylorJet::<f64, 1>::variable(2.0).coefficient(0), 2.0);
}

// =====================================================================================
// The headline: the canonical Thermite example, unmodified, on a jet
// =====================================================================================

/// Straight out of the Thermite skill docs. Names no concrete type.
fn gaussian<V: FloatVector + TranscendentalMath>(x: V) -> V {
    (-(x * x)).exp()
}

#[test]
fn canonical_gaussian_kernel_runs_on_a_jet() {
    // f  = e^(-x^2)
    // f' = -2x e^(-x^2)
    // f'' = (4x^2 - 2) e^(-x^2)
    // f''' = (12x - 8x^3) e^(-x^2)
    let x = 0.5_f64;
    let e = (-x * x).exp();

    // Same function at a plain vector: value only.
    let plain = gaussian(S::splat(x)).extract::<0>();
    close(plain, e, "plain value");

    // Same function at a jet: value plus four more derivatives.
    let j = gaussian(seed(x));
    close(deriv(j, 0), e, "f");
    close(deriv(j, 1), -2.0 * x * e, "f'");
    close(deriv(j, 2), (4.0 * x * x - 2.0) * e, "f''");
    close(deriv(j, 3), (12.0 * x - 8.0 * x * x * x) * e, "f'''");
}

// =====================================================================================
// Closed-form coefficients
// =====================================================================================

#[test]
fn exp_coefficients_are_the_exponential_series() {
    // c_k = e^{x0} / k!
    let x0 = 0.75_f64;
    let j = seed(x0).exp();
    let e = x0.exp();
    let mut fact = 1.0;
    for k in 0..C {
        if k > 0 {
            fact *= k as f64;
        }
        close(coeff(j, k), e / fact, &format!("exp coeff {k}"));
    }
}

#[test]
fn ln_coefficients_are_the_logarithm_series() {
    // ln(x) at x0: c_0 = ln x0, c_k = (-1)^(k-1) / (k x0^k)
    let x0 = 2.5_f64;
    let j = seed(x0).ln();
    close(coeff(j, 0), x0.ln(), "ln coeff 0");
    for k in 1..C {
        let sign = if k % 2 == 1 { 1.0 } else { -1.0 };
        let want = sign / (k as f64 * x0.powi(k as i32));
        close(coeff(j, k), want, &format!("ln coeff {k}"));
    }
}

#[test]
fn sin_cos_coefficients_at_the_origin() {
    // sin: 0, 1, 0, -1/6, 0, 1/120
    // cos: 1, 0, -1/2, 0, 1/24, 0
    let (s, c) = seed(0.0).sin_cos();
    let sin_want = [0.0, 1.0, 0.0, -1.0 / 6.0, 0.0, 1.0 / 120.0];
    let cos_want = [1.0, 0.0, -0.5, 0.0, 1.0 / 24.0, 0.0];
    for k in 0..C {
        close(coeff(s, k), sin_want[k], &format!("sin coeff {k}"));
        close(coeff(c, k), cos_want[k], &format!("cos coeff {k}"));
    }
}

#[test]
fn atan_coefficients_at_the_origin() {
    // atan(x) = x - x^3/3 + x^5/5 - ...
    let j = seed(0.0).atan();
    let want = [0.0, 1.0, 0.0, -1.0 / 3.0, 0.0, 1.0 / 5.0];
    for (k, &w) in want.iter().enumerate() {
        close(coeff(j, k), w, &format!("atan coeff {k}"));
    }
}

#[test]
fn asin_coefficients_at_the_origin() {
    // asin(x) = x + x^3/6 + 3x^5/40 + ...
    let j = seed(0.0).asin();
    let want = [0.0, 1.0, 0.0, 1.0 / 6.0, 0.0, 3.0 / 40.0];
    for (k, &w) in want.iter().enumerate() {
        close(coeff(j, k), w, &format!("asin coeff {k}"));
    }
}

#[test]
fn sinh_cosh_coefficients_at_the_origin() {
    // sinh: 0, 1, 0, 1/6, 0, 1/120   cosh: 1, 0, 1/2, 0, 1/24, 0
    let (s, c) = seed(0.0).sinh_cosh();
    let sinh_want = [0.0, 1.0, 0.0, 1.0 / 6.0, 0.0, 1.0 / 120.0];
    let cosh_want = [1.0, 0.0, 0.5, 0.0, 1.0 / 24.0, 0.0];
    for k in 0..C {
        close(coeff(s, k), sinh_want[k], &format!("sinh coeff {k}"));
        close(coeff(c, k), cosh_want[k], &format!("cosh coeff {k}"));
    }
}

#[test]
fn ln_1p_coefficients_at_the_origin() {
    // ln(1+x) = x - x^2/2 + x^3/3 - ...
    let j = seed(0.0).ln_1p();
    for k in 1..C {
        let sign = if k % 2 == 1 { 1.0 } else { -1.0 };
        close(coeff(j, k), sign / k as f64, &format!("ln_1p coeff {k}"));
    }
}

#[test]
fn exp2_and_exp10_carry_their_log_factors() {
    // d^k/dx^k 2^x = (ln 2)^k 2^x
    let x0 = 1.5_f64;
    let j2 = seed(x0).exp2();
    let v2 = x0.exp2();
    for k in 0..C {
        close(deriv(j2, k), v2 * f64::ln(2.0).powi(k as i32), &format!("exp2 d{k}"));
    }
    let j10 = seed(x0).exp10();
    let v10 = 10f64.powf(x0);
    for k in 0..C {
        close(
            deriv(j10, k),
            v10 * f64::ln(10.0).powi(k as i32),
            &format!("exp10 d{k}"),
        );
    }
}

// =====================================================================================
// Exact identities: these fail loudly if any coefficient is off
// =====================================================================================

#[test]
fn pythagorean_identity_holds_to_every_order() {
    // sin^2 + cos^2 == 1 as a jet: coefficient 0 is one, all others zero.
    for &x in &[0.0_f64, 0.3, 1.2, -2.4] {
        let (s, c) = seed(x).sin_cos();
        let one = s * s + c * c;
        close(coeff(one, 0), 1.0, "sin^2+cos^2 primal");
        for k in 1..C {
            close(coeff(one, k), 0.0, &format!("sin^2+cos^2 coeff {k} at x={x}"));
        }
    }
}

#[test]
fn cosh_squared_minus_sinh_squared_is_one() {
    for &x in &[0.0_f64, 0.6, -1.1] {
        let (s, c) = seed(x).sinh_cosh();
        let one = c * c - s * s;
        close(coeff(one, 0), 1.0, "cosh^2-sinh^2 primal");
        for k in 1..C {
            close(coeff(one, k), 0.0, &format!("cosh^2-sinh^2 coeff {k} at x={x}"));
        }
    }
}

#[test]
fn exp_and_ln_are_inverses_as_jets() {
    // exp(ln(x)) == x: coefficients (x, 1, 0, 0, ...)
    for &x in &[0.4_f64, 1.0, 3.7] {
        let j = seed(x).ln().exp();
        close(coeff(j, 0), x, "exp(ln x) primal");
        close(coeff(j, 1), 1.0, "exp(ln x) first");
        for k in 2..C {
            close(coeff(j, k), 0.0, &format!("exp(ln x) coeff {k} at x={x}"));
        }
    }
}

#[test]
fn powf_matches_repeated_multiplication() {
    // x^3 via powf must equal x*x*x coefficient for coefficient.
    let x = 1.7_f64;
    let by_pow = seed(x).powf(J::constant(S::splat(3.0)));
    let v = seed(x);
    let by_mul = v * v * v;
    for k in 0..C {
        close(coeff(by_pow, k), coeff(by_mul, k), &format!("powf vs mul coeff {k}"));
    }
}

#[test]
fn cbrt_cubes_back() {
    for &x in &[0.5_f64, 2.0, 9.3] {
        let r = seed(x).cbrt();
        let back = r * r * r;
        close(coeff(back, 0), x, "cbrt cubed primal");
        close(coeff(back, 1), 1.0, "cbrt cubed first");
        for k in 2..C {
            close(coeff(back, k), 0.0, &format!("cbrt cubed coeff {k} at x={x}"));
        }
    }
}

#[test]
fn tanh_equals_sinh_over_cosh() {
    let x = 0.8_f64;
    let t = seed(x).tanh();
    let (s, c) = seed(x).sinh_cosh();
    let q = s / c;
    for k in 0..C {
        close(coeff(t, k), coeff(q, k), &format!("tanh coeff {k}"));
    }
}

#[test]
fn asin_and_sin_are_inverses() {
    for &x in &[0.0_f64, 0.35, -0.6] {
        let j = seed(x).sin().asin();
        close(coeff(j, 0), x, "asin(sin x) primal");
        close(coeff(j, 1), 1.0, "asin(sin x) first");
        for k in 2..C {
            close(coeff(j, k), 0.0, &format!("asin(sin x) coeff {k} at x={x}"));
        }
    }
}

#[test]
fn atan2_against_atan_on_the_positive_axis() {
    // For x > 0, atan2(y, x) == atan(y/x). Differentiate in y.
    let (yv, xv) = (0.7_f64, 1.9_f64);
    let y = seed(yv);
    let x = J::constant(S::splat(xv));
    let a = y.atan2(x);
    let b = (y / x).atan();
    for k in 0..C {
        close(coeff(a, k), coeff(b, k), &format!("atan2 coeff {k}"));
    }
}

// =====================================================================================
// Lane agreement
// =====================================================================================

#[test]
fn transcendentals_agree_across_lane_counts() {
    let x = 0.9_f64;
    let one_lane = seed(x).exp().sin().ln_1p();

    let native = thermite::dispatch_dyn!(for<B> |x: f64| -> [f64; C] {
        let j = TaylorJet::<f64xN, C>::variable(f64xN::splat(x));
        let r = j.exp().sin().ln_1p();
        let lane = r.extractv(0);
        let mut out = [0.0; C];
        for (k, slot) in out.iter_mut().enumerate() {
            *slot = lane.coefficient(k);
        }
        out
    });

    for (k, &n) in native.iter().enumerate() {
        close(n, coeff(one_lane, k), &format!("lane agreement coeff {k}"));
    }
}

// =====================================================================================
// Removable-singularity family: pins the region that IS correct
// =====================================================================================

#[test]
fn sinc_is_correct_away_from_the_origin() {
    // Guards the good region so a future series-based fix for small arguments
    // cannot regress it. sinc(x) = sin(x)/x, verified against sin and a jet
    // divide built from independently-tested pieces.
    for &x in &[0.5_f64, 1.4, -2.3, 7.0] {
        let j = seed(x).sinc();
        let (s, _) = seed(x).sin_cos();
        let q = s / seed(x);
        for k in 0..C {
            close(coeff(j, k), coeff(q, k), &format!("sinc coeff {k} at x={x}"));
        }
        // ...and the primal against the closed form.
        close(coeff(j, 0), x.sin() / x, &format!("sinc primal at x={x}"));
    }
}

#[test]
fn sinc_primal_stays_correct_at_the_origin() {
    // Documented defect: the higher coefficients are unusable near zero, but the
    // VALUE must remain right everywhere. If this ever fails, the primal path has
    // regressed too and the function is fully broken rather than partly.
    for &x in &[0.0_f64, 1e-12, 1e-8] {
        let j = seed(x).sinc();
        let want = if x == 0.0 { 1.0 } else { x.sin() / x };
        close(coeff(j, 0), want, &format!("sinc primal at x={x:e}"));
    }
}

// =====================================================================================
// Removable-singularity family verified against 60-digit references
// =====================================================================================
//
// Reference values from mpmath (dps=50). The jet-quotient path alone gives -0.5 for
// SINC_REF[1] index 2 (true -1/6) and -3.3e15 for index 4 (true 1/120), which is
// why sinc has a series path near zero.

// sinc: (x, [c_0..c_5]) with c_k = f^(k)(x)/k!
const SINC_REF: [(f64, [f64; 6]); 7] = [
    (
        0.0,
        [
            1.0000000000000000,
            -3.3333333333333333e-31,
            -0.16666666666666667,
            3.3333333333333333e-32,
            0.008_333_333_333_333_333,
            -1.1904761904761905e-33,
        ],
    ),
    (
        1e-08,
        [
            0.99999999999999998,
            -3.3333333333333334e-9,
            -0.16666666666666666,
            3.333_333_333_333_333e-10,
            0.008_333_333_333_333_333,
            -1.1904761904761905e-11,
        ],
    ),
    (
        0.0001,
        [
            0.999_999_998_333_333_3,
            -3.333_333_33e-5,
            -0.16666666616666667,
            3.3333333293650795e-6,
            0.008_333_333_303_571_428,
            -1.1904761889329807e-7,
        ],
    ),
    (
        0.1,
        [
            0.998_334_166_468_281_5,
            -0.033300011902557572,
            -0.16616696420856506,
            0.003_329_366_622_274_366,
            0.008_303_590_713_434_738,
            -0.00011889336117856063,
        ],
    ),
    (
        0.5,
        [
            0.958_851_077_208_406,
            -0.16253703063606657,
            -0.15435147733206986,
            0.016175434034015486,
            0.007_601_260_148_985_944,
            -0.000_576_144_266_465_675_8,
        ],
    ),
    (
        1.0,
        [
            0.841_470_984_807_896_5,
            -0.301_168_678_939_756_8,
            -0.11956681346419146,
            0.029516429152834845,
            0.005_544_861_880_827_51,
            -0.001_042_342_665_259_679,
        ],
    ),
    (
        2.5,
        [
            0.239_388_857_641_582_6,
            -0.416_212_989_275_406_5,
            0.046_790_766_889_371_31,
            0.034693267614047057,
            -0.003_902_771_310_552_881,
            -0.0011093701942686266,
        ],
    ),
];

// sinhc: (x, [c_0..c_5]) with c_k = f^(k)(x)/k!
const SINHC_REF: [(f64, [f64; 6]); 7] = [
    (
        0.0,
        [
            1.0000000000000000,
            3.3333333333333333e-31,
            0.16666666666666667,
            3.3333333333333333e-32,
            0.008_333_333_333_333_333,
            1.1904761904761905e-33,
        ],
    ),
    (
        1e-08,
        [
            1.0000000000000000,
            3.3333333333333334e-9,
            0.16666666666666667,
            3.333_333_333_333_333e-10,
            0.008_333_333_333_333_333,
            1.1904761904761905e-11,
        ],
    ),
    (
        0.0001,
        [
            1.0000000016666667,
            3.333_333_336_666_667e-5,
            0.16666666716666667,
            3.3333333373015875e-6,
            0.008_333_333_363_095_238,
            1.1904761920194004e-7,
        ],
    ),
    (
        0.1,
        [
            1.0016675001984403,
            0.033_366_678_573_633_41,
            0.16716696436288605,
            0.003_337_303_130_812_125,
            0.008_363_114_533_480_433,
            0.000_119_202_003_179_306_8,
        ],
    ),
    (
        0.5,
        [
            1.0421906109874947,
            0.170_870_708_437_772_1,
            0.17935388861820311,
            0.017167544499054034,
            0.009_089_519_793_037_544,
            0.000_614_726_500_697_923_6,
        ],
    ),
    (
        1.0,
        [
            1.1752011936438015,
            0.36787944117144232,
            0.219_721_155_650_458_4,
            0.037_458_950_152_082_22,
            0.011507766249742838,
            0.0013512390403841937,
        ],
    ),
    (
        2.5,
        [
            2.420_081_792_415_915,
            1.4848830748991085,
            0.616_087_666_248_314_1,
            0.16238423214492011,
            0.035_883_048_492_695_08,
            0.006_087_745_535_134_256,
        ],
    ),
];

// atanhc: (x, [c_0..c_5]) with c_k = f^(k)(x)/k!
const ATANHC_REF: [(f64, [f64; 6]); 7] = [
    (
        0.0,
        [
            1.0000000000000000,
            6.666_666_666_666_667e-31,
            0.333_333_333_333_333_3,
            8e-31,
            0.2,
            8.571_428_571_428_571e-31,
        ],
    ),
    (
        1e-08,
        [
            1.0000000000000000,
            6.666_666_666_666_668e-9,
            0.333_333_333_333_333_4,
            8.000_000_000_000_004e-9,
            0.200_000_000_000_000_2,
            8.571_428_571_428_578e-9,
        ],
    ),
    (
        0.0001,
        [
            1.0000000033333334,
            6.666_666_746_666_668e-5,
            0.33333334533333355,
            8.000_000_285_714_293e-5,
            0.200_000_021_428_572_2,
            8.571_429_193_650_817e-5,
        ],
    ),
    (
        0.1,
        [
            1.0033534773107558,
            0.067_475_327_902_542_94,
            0.34555077158165145,
            0.082_920_473_157_537_2,
            0.22222582766669696,
            0.092_171_827_235_214_23,
        ],
    ),
    (
        0.3,
        [
            1.0317320140103724,
            0.22389694963575504,
            0.461_260_459_713_525_9,
            0.335_030_706_890_047_1,
            0.47273242786156247,
            0.497_302_207_449_046_7,
        ],
    ),
    (
        0.5,
        [
            1.0986122886681097,
            0.469_442_089_330_447_3,
            0.838_893_599_116_883_2,
            1.0876449005316657,
            1.7753274828872859,
            2.875_682_482_785_099,
        ],
    ),
    (
        0.8,
        [
            1.3732653608351372,
            1.7556405211783013,
            5.521_498_731_243_176,
            19.175515703458621,
            73.671_971_016_157_68,
            298.541_651_498_478_5,
        ],
    ),
];

#[track_caller]
fn check_ref(name: &str, rows: &[(f64, [f64; C])], f: impl Fn(J) -> J) {
    for (x, want) in rows {
        let got = f(seed(*x));
        for (k, w) in want.iter().enumerate() {
            let g = coeff(got, k);
            // Absolute floor because several reference coefficients are ~0.
            let tol = 1e-13 * w.abs().max(1e-3);
            assert!((g - w).abs() <= tol, "{name}(x={x:e}) coeff {k}: got {g:e}, want {w:e}");
        }
    }
}

#[test]
fn sinc_matches_reference_including_the_origin() {
    check_ref("sinc", &SINC_REF, |j| j.sinc());
}

#[test]
fn sinhc_matches_reference_including_the_origin() {
    check_ref("sinhc", &SINHC_REF, |j| j.sinhc());
}

#[test]
fn atanhc_matches_reference_including_the_origin() {
    check_ref("atanhc", &ATANHC_REF, |j| j.atanhc());
}
