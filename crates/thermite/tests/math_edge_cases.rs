//! Edge-case behavior of the math kernels, where a fast path is easy to get
//! silently wrong. Each of these is a real failure mode:
//!
//! - an `ln_1p` f32 Medium kernel that never forms `1 + x` returns 177.5 for
//!   `ln_1p(-0.5)` instead of -0.693, and is wrong for every input, not just that one
//! - `ldexp` on the flush (non-`Preserve`) path can wrap the exponent at
//!   `i32::MAX`, encode overflow as NaN rather than infinity, or test underflow on
//!   the already-clamped exponent so the check never fires
//! - large-argument trig: without a Payne-Hanek reduction, f64
//!   `cos_p::<Precision>(1e16)` returns 1.0
//!
//! It also pins the deliberate `<= Average` clamp for huge trig arguments, so
//! that stays a decision rather than drifting into an accident.
#![cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    target_arch = "wasm32",
    target_arch = "aarch64"
))]

mod harness;

use thermite::math::policy::policies::{MediumPrecision, Performance, Precision};
use thermite::math::policy::{DenormalBehavior, Policy, PolicyParameters, PrecisionPolicy};
use thermite::prelude::*;

type MediumP = MediumPrecision<Performance>;

/// Pinned flush-to-zero policy so the ldexp edge tests are independent of the
/// `preserve_denormals`/`strict_ieee754` features (which flip the default
/// policy's denormal behavior and take the Preserve ldexp path instead).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct FlushPolicy;

impl Policy for FlushPolicy {
    const POLICY: PolicyParameters = PolicyParameters {
        check_overflow: true,
        unroll_loops: true,
        precision: PrecisionPolicy::Average,
        avoid_branching: false,
        max_iterations: 10000,
        use_compensation: false,
        denormal_behavior: DenormalBehavior::FlushToZero,
        ..PolicyParameters::DEFAULT
    };
}

for_each_backend! {

// -------------------------------------------------------
// ln_1p f32, Medium precision
// -------------------------------------------------------

fn ln1p_f32_medium<S: Simd>() {
    let name = harness::label::<S>("");
    // Medium tolerance is 10_000 * EPSILON ~= 1.19e-3 relative.
    const TOL: f32 = 1.2e-3;

    let mut cases: Vec<f32> = vec![-0.5, -0.9, -0.99, -0.001, 0.001, 0.5, 1.0, 3.0, 1000.0, 1.0e30];
    // log sweep both sides of zero
    for k in -30..=30 {
        let m = 10.0f32.powi(k / 3);
        cases.push(m);
        if m < 1.0 {
            cases.push(-m);
        }
    }

    for &x in &cases {
        let got = Vector::<S::f32x8>::splat(x).ln_1p_p::<MediumP>().extract::<0>();
        let want = libm::log1pf(x);

        let rel = ((got - want) / want.abs().max(f32::MIN_POSITIVE)).abs();
        assert!(
            rel <= TOL,
            "[{name}] ln_1p_p::<Medium>({x:e}): got {got:e}, want {want:e} (rel err {rel:e})"
        );
    }

    // domain edges (check_overflow is on in Performance)
    let at = |x: f32| Vector::<S::f32x8>::splat(x).ln_1p_p::<MediumP>().extract::<0>();
    assert_eq!(at(-1.0), f32::NEG_INFINITY, "[{name}] ln_1p(-1) should be -inf");
    assert!(at(-2.0).is_nan(), "[{name}] ln_1p(-2) should be NaN");
    assert_eq!(at(f32::INFINITY), f32::INFINITY, "[{name}] ln_1p(inf) should be inf");
    assert!(at(f32::NAN).is_nan(), "[{name}] ln_1p(NaN) should be NaN");
    assert_eq!(at(0.0), 0.0, "[{name}] ln_1p(0) should be 0");
}

// -------------------------------------------------------
// ldexp, default policy (FlushToZero + check_overflow)
// -------------------------------------------------------

fn ldexp_f32_flush_edges<S: Simd>() {
    let name = harness::label::<S>("");
    let ldexp = |x: f32, e: i32| -> f32 {
        Vector::<S::f32x8>::splat(x)
            .ldexp_p::<FlushPolicy>(Vector::<S::i32x8>::splat(e))
            .extract::<0>()
    };

    // the reported cases
    assert_eq!(
        ldexp(1.5, -200).to_bits(),
        0.0f32.to_bits(),
        "[{name}] ldexp(1.5, -200)"
    );
    assert_eq!(ldexp(1.0, i32::MAX), f32::INFINITY, "[{name}] ldexp(1.0, i32::MAX)");

    // exponent saturation / overflow encodes inf, not NaN
    assert_eq!(
        ldexp(1.0, i32::MIN).to_bits(),
        0.0f32.to_bits(),
        "[{name}] ldexp(1.0, i32::MIN)"
    );
    assert_eq!(ldexp(1.5, 300), f32::INFINITY, "[{name}] ldexp(1.5, 300)");
    assert_eq!(ldexp(-1.5, 300), f32::NEG_INFINITY, "[{name}] ldexp(-1.5, 300)");
    assert_eq!(ldexp(f32::MAX, 1), f32::INFINITY, "[{name}] ldexp(MAX, 1)");

    // underflow keeps the sign of zero
    assert_eq!(
        ldexp(-1.5, -200).to_bits(),
        (-0.0f32).to_bits(),
        "[{name}] ldexp(-1.5, -200)"
    );

    // in-range values still match libm exactly (skip subnormal expectations:
    // this is the FlushToZero path, subnormal results flush by design)
    for e in [-126, -30, -1, 0, 1, 30, 127] {
        for x in [1.0f32, 1.5, -0.75, core::f32::consts::PI] {
            let want = libm::ldexpf(x, e);
            if !want.is_normal() {
                continue;
            }
            assert_eq!(ldexp(x, e).to_bits(), want.to_bits(), "[{name}] ldexp({x}, {e})");
        }
    }

    // non-finite inputs pass through, for any exponent
    for e in [-1000, 0, 1000, i32::MIN, i32::MAX] {
        assert_eq!(ldexp(f32::INFINITY, e), f32::INFINITY, "[{name}] ldexp(inf, {e})");
        assert_eq!(
            ldexp(f32::NEG_INFINITY, e),
            f32::NEG_INFINITY,
            "[{name}] ldexp(-inf, {e})"
        );
        assert!(ldexp(f32::NAN, e).is_nan(), "[{name}] ldexp(NaN, {e})");
    }

    // signed zeros pass through, for ANY shift, including one that would
    // overflow a normal input (the zero/subnormal case has to win over the
    // overflow case, not the other way around)
    for e in [-1000, -1, 0, 1, 100, 300, 1000, i32::MIN, i32::MAX] {
        assert_eq!(ldexp(0.0, e).to_bits(), 0.0f32.to_bits(), "[{name}] ldexp(0, {e})");
        assert_eq!(ldexp(-0.0, e).to_bits(), (-0.0f32).to_bits(), "[{name}] ldexp(-0, {e})");
    }

    // subnormal input flushes to (signed) zero on this path, documented FTZ
    // semantics, again for any shift, overflowing ones included
    for e in [10, 300, i32::MAX] {
        assert_eq!(
            ldexp(1.0e-40, e).to_bits(),
            0.0f32.to_bits(),
            "[{name}] ldexp(subnormal, {e})"
        );
        assert_eq!(
            ldexp(-1.0e-40, e).to_bits(),
            (-0.0f32).to_bits(),
            "[{name}] ldexp(-subnormal, {e})"
        );
    }
}

fn ldexp_f64_flush_edges<S: Simd>() {
    let name = harness::label::<S>("");
    let ldexp = |x: f64, e: i64| -> f64 {
        Vector::<S::f64x4>::splat(x)
            .ldexp_p::<FlushPolicy>(Vector::<S::i64x4>::splat(e))
            .extract::<0>()
    };

    assert_eq!(
        ldexp(1.5, -2000).to_bits(),
        0.0f64.to_bits(),
        "[{name}] ldexp(1.5, -2000)"
    );
    assert_eq!(
        ldexp(-1.5, -2000).to_bits(),
        (-0.0f64).to_bits(),
        "[{name}] ldexp(-1.5, -2000)"
    );
    assert_eq!(ldexp(1.0, i64::MAX), f64::INFINITY, "[{name}] ldexp(1.0, i64::MAX)");
    assert_eq!(
        ldexp(1.0, i64::MIN).to_bits(),
        0.0f64.to_bits(),
        "[{name}] ldexp(1.0, i64::MIN)"
    );
    assert_eq!(ldexp(1.5, 3000), f64::INFINITY, "[{name}] ldexp(1.5, 3000)");
    assert_eq!(ldexp(f64::MAX, 1), f64::INFINITY, "[{name}] ldexp(MAX, 1)");

    for e in [-1022i64, -100, -1, 0, 1, 100, 1023] {
        for x in [1.0f64, 1.5, -0.75, core::f64::consts::PI] {
            let want = libm::ldexp(x, e as i32);
            if !want.is_normal() {
                continue;
            }
            assert_eq!(ldexp(x, e).to_bits(), want.to_bits(), "[{name}] ldexp({x}, {e})");
        }
    }

    for e in [-10000i64, 0, 10000, i64::MIN, i64::MAX] {
        assert_eq!(ldexp(f64::INFINITY, e), f64::INFINITY, "[{name}] ldexp(inf, {e})");
        assert!(ldexp(f64::NAN, e).is_nan(), "[{name}] ldexp(NaN, {e})");
    }
}

// -------------------------------------------------------
// Large-argument trig
// -------------------------------------------------------

fn trig_large_args_best_f64<S: Simd>() {
    let name = harness::label::<S>("");
    // Payne-Hanek path: Best+ precision must agree with libm even for huge args.
    const TOL: f64 = 1.0e-12; // absolute; results are O(1)

    let cases: [f64; 9] = [
        1.0e8,
        4.0e9,
        12345678901234.0,
        1.0e15,
        1.0e16,
        1.0e17,
        1.0e100,
        1.0e300,
        f64::MAX,
    ];

    for &x in &cases {
        let v = Vector::<S::f64x4>::splat(x);
        let (s, c) = v.sin_cos_p::<Precision>();
        let (gs, gc) = (s.extract::<0>(), c.extract::<0>());
        let (ws, wc) = (libm::sin(x), libm::cos(x));

        assert!(
            (gs - ws).abs() <= TOL,
            "[{name}] sin_p::<Precision>({x:e}): got {gs}, want {ws}"
        );
        assert!(
            (gc - wc).abs() <= TOL,
            "[{name}] cos_p::<Precision>({x:e}): got {gc}, want {wc}"
        );
    }

    // non-finite still propagates NaN through the Payne-Hanek branch
    for x in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        let (s, c) = Vector::<S::f64x4>::splat(x).sin_cos_p::<Precision>();
        assert!(
            s.extract::<0>().is_nan(),
            "[{name}] sin_p::<Precision>({x}) should be NaN"
        );
        assert!(
            c.extract::<0>().is_nan(),
            "[{name}] cos_p::<Precision>({x}) should be NaN"
        );
    }
}

fn trig_large_args_best_f32<S: Simd>() {
    let name = harness::label::<S>("");
    const TOL: f32 = 1.0e-6;

    let cases: [f32; 6] = [1.0e5, 1.0e7, 1.0e8, 1.0e16, 1.0e30, f32::MAX];

    for &x in &cases {
        let v = Vector::<S::f32x8>::splat(x);
        let (s, c) = v.sin_cos_p::<Precision>();
        let (gs, gc) = (s.extract::<0>(), c.extract::<0>());
        let (ws, wc) = (libm::sinf(x), libm::cosf(x));

        assert!(
            (gs - ws).abs() <= TOL,
            "[{name}] sinf_p::<Precision>({x:e}): got {gs}, want {ws}"
        );
        assert!(
            (gc - wc).abs() <= TOL,
            "[{name}] cosf_p::<Precision>({x:e}): got {gc}, want {wc}"
        );
    }

    for x in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        let (s, c) = Vector::<S::f32x8>::splat(x).sin_cos_p::<Precision>();
        assert!(
            s.extract::<0>().is_nan(),
            "[{name}] sinf_p::<Precision>({x}) should be NaN"
        );
        assert!(
            c.extract::<0>().is_nan(),
            "[{name}] cosf_p::<Precision>({x}) should be NaN"
        );
    }
}

/// The <= Average tiers deliberately clamp out-of-range trig arguments to zero
/// (sin -> 0, cos -> 1) instead of paying for Payne-Hanek. Pin that behavior so
/// a change to it is a deliberate decision, not an accident.
fn trig_large_args_average_clamp<S: Simd>() {
    let name = harness::label::<S>("");
    // Pin the Performance (Average) policy explicitly: under `strict_ieee754`
    // the DEFAULT policy is Precision, which correctly uses Payne-Hanek instead.
    let (s, c) = Vector::<S::f64x4>::splat(1.0e16).sin_cos_p::<Performance>();
    assert_eq!(s.extract::<0>(), 0.0, "[{name}] Average-policy sin(1e16) clamp");
    assert_eq!(c.extract::<0>(), 1.0, "[{name}] Average-policy cos(1e16) clamp");

    let (s, c) = Vector::<S::f32x8>::splat(1.0e8f32).sin_cos_p::<Performance>();
    assert_eq!(s.extract::<0>(), 0.0, "[{name}] Average-policy sinf(1e8) clamp");
    assert_eq!(c.extract::<0>(), 1.0, "[{name}] Average-policy cosf(1e8) clamp");

    // Below 2^17 the f32 reduction is still usable with or without FMA, so the
    // clamp must not fire there. Cody-Waite measures at most 16 ulp of 1.0 up
    // to that point; 32 leaves headroom.
    for x in [10000.0f32, 100000.0, 131000.0] {
        let (s, c) = Vector::<S::f32x8>::splat(x).sin_cos_p::<Performance>();
        let tol = 32.0 * f32::EPSILON as f64;
        let (ts, tc) = (x as f64).sin_cos();
        let (gs, gc) = (s.extract::<0>() as f64, c.extract::<0>() as f64);
        assert!((gs - ts).abs() <= tol, "[{name}] Average-policy sinf({x}) = {gs}, want {ts}");
        assert!((gc - tc).abs() <= tol, "[{name}] Average-policy cosf({x}) = {gc}, want {tc}");
    }

    // The clamp is for finite arguments only: sin/cos/tan of +-inf are NaN
    // (IEEE 754) at every tier, so an upstream overflow is not hidden behind a
    // point on the unit circle.
    macro_rules! inf_is_nan {
        ($($p:ty),*) => {$(
            for x in [f64::INFINITY, f64::NEG_INFINITY] {
                let v = Vector::<S::f64x4>::splat(x);
                let (s, c) = v.sin_cos_p::<$p>();
                let t = v.tan_p::<$p>();
                let tier = stringify!($p);
                assert!(s.extract::<0>().is_nan(), "[{name}] sin_p::<{tier}>({x}) should be NaN");
                assert!(c.extract::<0>().is_nan(), "[{name}] cos_p::<{tier}>({x}) should be NaN");
                assert!(t.extract::<0>().is_nan(), "[{name}] tan_p::<{tier}>({x}) should be NaN");
            }
            for x in [f32::INFINITY, f32::NEG_INFINITY] {
                let v = Vector::<S::f32x8>::splat(x);
                let (s, c) = v.sin_cos_p::<$p>();
                let t = v.tan_p::<$p>();
                let tier = stringify!($p);
                assert!(s.extract::<0>().is_nan(), "[{name}] sinf_p::<{tier}>({x}) should be NaN");
                assert!(c.extract::<0>().is_nan(), "[{name}] cosf_p::<{tier}>({x}) should be NaN");
                assert!(t.extract::<0>().is_nan(), "[{name}] tanf_p::<{tier}>({x}) should be NaN");
            }
        )*};
    }
    use thermite::math::policy::policies::{HighPerformance, Size, UltraPerformance};
    inf_is_nan!(Performance, MediumP, HighPerformance, UltraPerformance, Size, Precision);
}

// -------------------------------------------------------
// pow at zero and NaN bases (C99 Annex F.10.4.4), compared bit-exactly. Two
// real defects: the base's sign was tested as `x < 0`, false for -0, so
// `pow(-0, -3)` was +inf and `pow(-0, 3)` was +0; and `pow(NaN, 0)` was NaN.
// Rows are the standard's, not the kernel's. HighPerformance (no
// `check_overflow`) deliberately skips special-case handling, so it is not
// pinned here.
// -------------------------------------------------------

fn pow_zero_and_nan_bases<S: Simd>() {
    let name = harness::label::<S>("");
    let inf = f64::INFINITY;
    let rows: [(f64, f64, f64); 14] = [
        (-0.0, -3.0, -inf), // odd negative integer: -0 keeps its sign
        (-0.0, 3.0, -0.0),  // odd positive integer
        (-0.0, -2.0, inf),  // even: sign dropped
        (-0.0, 2.0, 0.0),
        (-0.0, -0.5, inf), // non-integer: +inf / +0
        (-0.0, 0.5, 0.0),
        (0.0, -3.0, inf),
        (0.0, 3.0, 0.0),
        (f64::NAN, 0.0, 1.0), // x^0 = 1 for every x
        (f64::NAN, -0.0, 1.0),
        (-0.0, 0.0, 1.0),
        (-inf, -3.0, -0.0), // cross-check the neighbouring rules
        (-inf, 3.0, -inf),
        (-2.0, 3.0, -8.0),
    ];

    macro_rules! check {
        ($p:ty) => {
            for (x, y, want) in rows {
                let tier = stringify!($p);
                let got = Vector::<S::f64x4>::splat(x).powf_p::<$p>(Vector::<S::f64x4>::splat(y)).extract::<0>();
                assert_eq!(got.to_bits(), want.to_bits(), "[{name}] f64 pow_p::<{tier}>({x}, {y}) = {got}, want {want}");

                let (x, y, want) = (x as f32, y as f32, want as f32);
                let got = Vector::<S::f32x8>::splat(x).powf_p::<$p>(Vector::<S::f32x8>::splat(y)).extract::<0>();
                assert_eq!(got.to_bits(), want.to_bits(), "[{name}] f32 pow_p::<{tier}>({x}, {y}) = {got}, want {want}");
            }
            // NaN still propagates everywhere else.
            for (x, y) in [(f64::NAN, 1.0), (f64::NAN, -2.0), (2.0, f64::NAN), (-0.0, f64::NAN)] {
                let tier = stringify!($p);
                let got = Vector::<S::f64x4>::splat(x).powf_p::<$p>(Vector::<S::f64x4>::splat(y)).extract::<0>();
                assert!(got.is_nan(), "[{name}] f64 pow_p::<{tier}>({x}, {y}) = {got}, want NaN");
                let got = Vector::<S::f32x8>::splat(x as f32)
                    .powf_p::<$p>(Vector::<S::f32x8>::splat(y as f32))
                    .extract::<0>();
                assert!(got.is_nan(), "[{name}] f32 pow_p::<{tier}>({x}, {y}) = {got}, want NaN");
            }
        };
    }
    check!(Precision);
    check!(Performance);
}

// -------------------------------------------------------
// Odd functions keep the sign of zero (C99 Annex F): `f(-0) = -0`. These took
// their sign from the flushed input, and `flush_denormals` dropped it at
// `Average`. Zeros are compared bit-exactly. A negative denormal under a
// flushing policy may give -0 or the true tiny result, so it is held only to a
// set sign bit and `|f(x)| <= |x|^(1/5)`, which bounds every function here for
// `|x| < 1`.
// -------------------------------------------------------

fn odd_functions_keep_signed_zero<S: Simd>() {
    let name = harness::label::<S>("");

    macro_rules! check {
        ($p:ty, $xs64:expr, $xs32:expr) => {
            let tier = stringify!($p);
            for x in $xs64 {
                let want = if x.is_sign_negative() { -0.0f64 } else { 0.0 };
                let v = Vector::<S::f64x4>::splat(x);
                let got64 = [
                    ("ln_1p", v.ln_1p_p::<$p>()),
                    ("exp_m1", v.exp_m1_p::<$p>()),
                    ("exp2_m1", v.exp2_m1_p::<$p>()),
                    ("exp10_m1", v.exp10_m1_p::<$p>()),
                    ("cbrt", v.cbrt_p::<$p>()),
                    ("nth_root_n::<5>", v.nth_root_n_p::<$p, 5>()),
                    ("nth_root(3)", v.nth_root_p::<$p>(3)),
                ];
                for (f, got) in got64 {
                    let got = got.extract::<0>();
                    if x == 0.0 {
                        assert_eq!(got.to_bits(), want.to_bits(), "[{name}] f64 {f}_p::<{tier}>({x:e}) = {got}");
                    } else {
                        let ok = got.is_sign_negative() && got.abs() <= x.abs().powf(0.2);
                        assert!(ok, "[{name}] f64 {f}_p::<{tier}>({x:e}) = {got}");
                    }
                }
            }
            for x in $xs32 {
                let want = if x.is_sign_negative() { -0.0f32 } else { 0.0 };
                let v = Vector::<S::f32x8>::splat(x);
                let got32 = [
                    ("ln_1p", v.ln_1p_p::<$p>()),
                    ("exp_m1", v.exp_m1_p::<$p>()),
                    ("exp2_m1", v.exp2_m1_p::<$p>()),
                    ("exp10_m1", v.exp10_m1_p::<$p>()),
                    ("cbrt", v.cbrt_p::<$p>()),
                    ("nth_root_n::<5>", v.nth_root_n_p::<$p, 5>()),
                    ("nth_root(3)", v.nth_root_p::<$p>(3)),
                ];
                for (f, got) in got32 {
                    let got = got.extract::<0>();
                    if x == 0.0 {
                        assert_eq!(got.to_bits(), want.to_bits(), "[{name}] f32 {f}_p::<{tier}>({x:e}) = {got}");
                    } else {
                        let ok = got.is_sign_negative() && got.abs() <= x.abs().powf(0.2);
                        assert!(ok, "[{name}] f32 {f}_p::<{tier}>({x:e}) = {got}");
                    }
                }
            }
        };
    }
    check!(Performance, [0.0f64, -0.0], [0.0f32, -0.0]);
    check!(Precision, [0.0f64, -0.0], [0.0f32, -0.0]);
    // Negative denormals, which the flush turns into -0.
    check!(FlushPolicy, [0.0f64, -0.0, -1e-310], [0.0f32, -0.0, -1e-40]);
}

// -------------------------------------------------------
// exp-family shoulders: the last binade before overflow and the subnormal
// underflow zone. Each of these was a real defect:
//
// - f64 `exp(709)` returned inf (gate at 708.39; ln(DBL_MAX) is 709.78), and at
//   Best precision the whole subnormal range returned 0
// - f64 `exph(-709)`: EXPH's `r - 1` reaches -1024, which wraps `pow2n_d`'s
//   biased exponent through the sign bit INSIDE the range gate, giving -9.8e307
// - f64 `exp_m1(-709.5)`: garbage instead of -1 for the same reason
// - f32 `exp_m1(88.5)`: NaN at the DEFAULT policy (r = 128 is the NaN exponent
//   field, while the answer, 2.7e38, is finite), and `exp_m1(-88.5)` -2.1e38
// - f32 `exph(88.9)` at Medium: NaN, 2^t overflowing before the halving
// -------------------------------------------------------

fn exp_shoulders_f64<S: Simd>() {
    let name = harness::label::<S>("");
    type P = Precision;

    let e = |x: f64| Vector::<S::f64x4>::splat(x).exp_p::<P>().extract::<0>();
    let h = |x: f64| Vector::<S::f64x4>::splat(x).exph_p::<P>().extract::<0>();
    let m1 = |x: f64| Vector::<S::f64x4>::splat(x).exp_m1_p::<P>().extract::<0>();

    // Best tier reaches the true domain edges via two-part scaling.
    let got = e(709.78);
    assert!(
        got.is_finite() && (got - 1.7928227943945155e308).abs() < 1e294,
        "[{name}] exp(709.78) should be ~1.79e308, got {got:e}"
    );
    assert!(e(709.79).is_infinite(), "[{name}] exp(709.79) overflows");

    // ...including subnormal results down to the very last one.
    let got = e(-745.0);
    assert!(
        got > 0.0 && got < 1e-323,
        "[{name}] exp(-745) should be the min subnormal, got {got:e}"
    );
    let got = h(-709.0);
    assert!(
        (got - 6.083903753117115e-309).abs() < 1e-315,
        "[{name}] exph(-709) should be ~6.08e-309, got {got:e}"
    );

    // exph gets ln 2 more than exp on both sides.
    assert!(h(710.4).is_finite(), "[{name}] exph(710.4) is representable");
    assert!(m1(-709.5) == -1.0, "[{name}] exp_m1(-709.5) saturates to exactly -1");

    let got = Vector::<S::f64x4>::splat(1023.9).exp2_p::<P>().extract::<0>();
    assert!(
        got.is_finite() && got > 1.6e308,
        "[{name}] exp2(1023.9) finite, got {got:e}"
    );
    let got = Vector::<S::f64x4>::splat(-1070.0).exp2_p::<P>().extract::<0>();
    assert!(got > 0.0, "[{name}] exp2(-1070) is a subnormal, got {got:e}");
    let got = Vector::<S::f64x4>::splat(308.2).exp10_p::<P>().extract::<0>();
    assert!(
        got.is_finite() && got > 1.5e308,
        "[{name}] exp10(308.2) finite, got {got:e}"
    );

    // Average tier: single-scale, but the widened gate and the low-side clamp
    // must hold, since a narrower gate returns sign-garbage inside it.
    let ha = |x: f64| Vector::<S::f64x4>::splat(x).exph_p::<Performance>().extract::<0>();
    let ma = |x: f64| Vector::<S::f64x4>::splat(x).exp_m1_p::<Performance>().extract::<0>();

    assert!(
        Vector::<S::f64x4>::splat(709.0)
            .exp_p::<Performance>()
            .extract::<0>()
            .is_finite(),
        "[{name}] Average exp(709) is representable (gate was 708.39)"
    );
    assert!(ha(710.0).is_finite(), "[{name}] Average exph(710) is representable");

    // Not `== +0`: that would pin a limitation of the single-scale form as if it were
    // correct. `Average` uses the two-scale reconstruction, which reaches the subnormal range, so `exph(-709) = e^-709 / 2` comes back as its true value
    // 6.0839e-309 instead of being flushed.
    let got = ha(-709.0);
    assert!(
        got > 0.0 && (got / 6.083903753117115e-309 - 1.0).abs() < 1e-6,
        "[{name}] Average exph(-709) is ~6.0839e-309, got {got:e}"
    );
    assert!(
        ma(-709.5) == -1.0,
        "[{name}] Average exp_m1(-709.5) is exactly -1, got {:e}",
        ma(-709.5)
    );
}

fn exp_shoulders_f32<S: Simd>() {
    let name = harness::label::<S>("");
    // Best tier (already asymmetric): unchanged contract.
    let got = Vector::<S::f32x8>::splat(89.3f32).exph_p::<Precision>().extract::<0>();
    assert!(
        got.is_finite() && got > 3.0e38,
        "[{name}] Best exph(89.3) finite, got {got:e}"
    );

    // Default policy: the NaN and sign-garbage cases.
    let m1 = |x: f32| Vector::<S::f32x8>::splat(x).exp_m1_p::<Performance>().extract::<0>();

    // Was `is_infinite()`, for the same reason as the f64 `exph(-709)` case above.
    // `e^88.5 - 1` is 2.723e38, comfortably inside float32, and `Performance` returned
    // `inf` only because the single-scale reconstruction capped the input at 88.3. The
    // assertion's original purpose, "not NaN", is preserved and strengthened to "the right
    // number".
    let got = m1(88.5);
    assert!(
        got.is_finite() && (got / 2.7230875e38 - 1.0).abs() < 1e-4,
        "[{name}] Performance exp_m1(88.5) is ~2.7231e38 and NOT NaN; got {got:e}"
    );
    assert!(
        m1(-88.5) == -1.0,
        "[{name}] Performance exp_m1(-88.5) is exactly -1, got {:e}",
        m1(-88.5)
    );

    // Was `== +0`, for the same reason as the two assertions above: the two-scale
    // reconstruction reaches subnormals, so `exph(-88) = e^-88 / 2` is now its true
    // value 3.0273e-39 rather than a flush.
    let got = Vector::<S::f32x8>::splat(-88.0f32)
        .exph_p::<Performance>()
        .extract::<0>();
    assert!(
        got > 0.0 && (got / 3.027301e-39 - 1.0).abs() < 1e-4,
        "[{name}] Performance exph(-88) is ~3.0273e-39, got {got:e}"
    );

    // The widened Performance gate: exp(88) is 1.65e38, representable.
    let got = Vector::<S::f32x8>::splat(88.0f32).exp_p::<Performance>().extract::<0>();
    assert!(
        got.is_finite() && got > 1.6e38,
        "[{name}] Performance exp(88) finite (gate was 87.3), got {got:e}"
    );

    // Medium tier: the halving now happens in the exponent, so neither end NaNs.
    let hm = |x: f32| Vector::<S::f32x8>::splat(x).exph_p::<MediumP>().extract::<0>();

    let got = hm(88.9);
    assert!(
        got.is_finite() && (got / 2.031188e38 - 1.0).abs() < 1e-2,
        "[{name}] Medium exph(88.9) should be ~2.03e38, got {got:e}"
    );
    let got = hm(-88.5);
    assert!(got == 0.0, "[{name}] Medium exph(-88.5) flushes to 0, got {got:e}");
}

// -------------------------------------------------------
// nth_root at extreme magnitudes. The textbook Halley numerator
// `y * (x - y^N)` is O(x^{(N+1)/N}): for N = 5 it overflows past x ~ 1e269
// (sign-garbage infinities), underflows below x ~ 1e-250 (silently dropping
// the refinement), and gives NaN at x = 0 and x = inf.
// -------------------------------------------------------

// nth_root at Average for degree 5..=8 takes the exponent-bit seed plus Halley steps
// (`nth_root_approx`: three for f64, two for f32, all but the last on an estimated
// reciprocal). Measured at 1 ulp on x86-v3; the budget is 2 ulp on every backend, which
// includes the ones without a hardware FMA. f64 references from mpmath at 50 digits
// (an f64 powf reference is ~7e-15 off at x ~ 1e300 from rounding 1/n alone), f32 against
// an f64 powf, which is far inside an f32 ulp.
#[allow(clippy::excessive_precision)]
fn nth_root_average_bit_seed<S: Simd>() {
    let name = harness::label::<S>("");

    const REF: [(f64, [f64; 4]); 14] = [
        (1e-300, [1e-60, 1e-50, 1.3894954943731376e-43, 3.162277660168379e-38]),
        (3.7e-200, [1.2990933056386602e-40, 5.772540040264731e-34, 3.234022994074879e-29, 1.1776743483138767e-25]),
        (2.5e-100, [1.2011244339814313e-20, 2.509901442183411e-17, 5.903836027749965e-15, 3.546030780581206e-13]),
        (1e-30, [1e-06, 1e-05, 5.179474679231211e-05, 0.00017782794100389227]),
        (0.001, [0.251188643150958, 0.31622776601683794, 0.372759372031494, 0.4216965034285822]),
        (0.3, [0.7860030855966228, 0.818188823000027, 0.8419824443450203, 0.8602806544914777]),
        (1.0, [1.0, 1.0, 1.0, 1.0]),
        (2.0, [1.148698354997035, 1.122462048309373, 1.1040895136738123, 1.0905077326652577]),
        (7.5, [1.4962778697388448, 1.3990832071697636, 1.3335483055908581, 1.286419628202025]),
        (1234.5, [4.152390787579016, 3.275280621806644, 2.7646590822851196, 2.4346491589773325]),
        (6.02e+23, [57005.833269206276, 9188.954093675498, 2495.0842400659035, 938.5330299122246]),
        (1e+100, [1e+20, 4.641588833612779e+16, 193069772888325.03, 3162277660168.3794]),
        (4.2e+200, [1.3324467383744965e+40, 2.736580418554972e+33, 4.5757699759639274e+28, 1.1964819776090505e+25]),
        (1.7e+308, [4.426798807421871e+61, 2.3536478616722733e+51, 1.0787511569066228e+44, 3.379139454706518e+38]),
    ];

    fn ulps64(got: f64, want: f64) -> f64 {
        (got - want).abs() / (f64::from_bits(want.abs().to_bits() + 1) - want.abs())
    }

    fn ulps32(got: f32, want: f64) -> f64 {
        let w = want as f32;
        (got as f64 - want).abs() / (f32::from_bits(w.abs().to_bits() + 1) - w.abs()) as f64
    }

    macro_rules! degree {
        ($n:literal, $i:expr) => {
            for &(x, roots) in &REF {
                let got = Vector::<S::f64x4>::splat(x).nth_root_n_p::<Performance, $n>().extract::<0>();
                let u = ulps64(got, roots[$i]);
                assert!(u <= 2.0, "[{name}] f64 nth_root{}({x:e}) = {got:e}, want {:e} ({u} ulp)", $n, roots[$i]);
            }

            let mut k = -120;
            while k <= 120 {
                for m in [1.0f32, 1.37, 1.91] {
                    let x = m * 2f32.powi(k);
                    let got = Vector::<S::f32x8>::splat(x).nth_root_n_p::<Performance, $n>().extract::<0>();
                    let want = (x as f64).powf(1.0 / $n as f64);
                    let u = ulps32(got, want);
                    assert!(u <= 2.0, "[{name}] f32 nth_root{}({x:e}) = {got:e}, want {want:e} ({u} ulp)", $n);
                }
                k += 3;
            }
        };
    }

    degree!(5, 0);
    degree!(6, 1);
    degree!(7, 2);
    degree!(8, 3);
}

fn nth_root_extremes<S: Simd>() {
    let name = harness::label::<S>("");
    fn check5<S: Simd>(name: &str, x: f64, want: f64) {
        let got = Vector::<S::f64x4>::splat(x)
            .nth_root_n_p::<Precision, 5>()
            .extract::<0>();
        assert!(
            (got - want).abs() <= 1e-12 * want.abs(),
            "[{name}] nth_root5({x:e}): got {got:e}, want {want:e}"
        );
    }

    check5::<S>(&name,1e300, 1e60);
    check5::<S>(&name,-1e300, -1e60);
    check5::<S>(&name,1e-300, 1e-60);
    check5::<S>(&name,1e269, 6.309573444801933e53); // where the textbook numerator overflows

    // Degenerate inputs: the dimensionless step's q = y^N/x is 0/0 or inf/inf
    // here, and the guard hands back the (already exact) guess instead.
    let r5 = |x: f64| {
        Vector::<S::f64x4>::splat(x)
            .nth_root_n_p::<Precision, 5>()
            .extract::<0>()
    };
    assert!(r5(0.0) == 0.0, "[{name}] nth_root5(0) = 0, got {:e}", r5(0.0));
    assert!(r5(f64::INFINITY).is_infinite(), "[{name}] nth_root5(inf) = inf");
    assert!(
        r5(f64::NEG_INFINITY) == f64::NEG_INFINITY,
        "[{name}] nth_root5(-inf) = -inf"
    );
    assert!(r5(f64::NAN).is_nan(), "[{name}] nth_root5(NaN) = NaN");

    // N = 4 takes the same generic arm at Best; N = 7 stresses a higher power.
    let got = Vector::<S::f64x4>::splat(1e300)
        .nth_root_n_p::<Precision, 4>()
        .extract::<0>();
    assert!(
        (got - 1e75).abs() <= 1e-12 * 1e75,
        "[{name}] nth_root4(1e300), got {got:e}"
    );
    let got = Vector::<S::f64x4>::splat(0.0)
        .nth_root_n_p::<Precision, 4>()
        .extract::<0>();
    assert!(got == 0.0, "[{name}] nth_root4(0) = 0, got {got:e}");
    let got = Vector::<S::f64x4>::splat(1e-294)
        .nth_root_n_p::<Precision, 7>()
        .extract::<0>();
    assert!(
        (got - 1e-42).abs() <= 1e-12 * 1e-42,
        "[{name}] nth_root7(1e-294), got {got:e}"
    );

    // The default policy shares the fixed arm.
    let got = Vector::<S::f64x4>::splat(1e300)
        .nth_root_n_p::<Performance, 5>()
        .extract::<0>();
    assert!(
        (got - 1e60).abs() <= 1e-9 * 1e60,
        "[{name}] Performance nth_root5(1e300), got {got:e}"
    );
}

/// Large arguments that land very close to a pole of `tan`, where the reduction cancels its
/// leading bits and an absolute error in the reduced angle shows. Values from mpmath.
#[allow(clippy::excessive_precision)]
fn tan_near_a_pole_at_large_arguments<S: Simd>() {
    let name = harness::label::<S>("");

    let x = 16367173.0f32 * 2f32.powi(72);
    let got = Vector::<S::f32x8>::splat(x).tan_p::<Precision>().extract::<0>() as f64;
    let want = -619283318.95061386812;
    assert!((got / want - 1.0).abs() <= 1e-6, "[{name}] tanf({x:e}) = {got:e}, want {want:e}");

    let x = 6381956970095103.0f64 * 2f64.powi(797);
    let got = Vector::<S::f64x4>::splat(x).tan_p::<Precision>().extract::<0>();
    let want = -2133485385753703843.7;
    assert!((got / want - 1.0).abs() <= 1e-14, "[{name}] tan({x:e}) = {got:e}, want {want:e}");
}

/// The top of the range, where the correctly rounded root raised back to the `n` overflows for
/// most degrees. Root and power are inverse, so `n ln(root)` must give `ln(MAX)` back.
fn nth_root_of_max<S: Simd>() {
    let name = harness::label::<S>("");
    for n in 5..200u32 {
        let r = Vector::<S::f64x4>::splat(f64::MAX).nth_root_p::<Precision>(n).extract::<0>();
        let back = r.ln() * n as f64;
        assert!((back - f64::MAX.ln()).abs() <= 1e-12 * back, "[{name}] f64 MAX^(1/{n}) = {r:e}");

        let r = Vector::<S::f32x8>::splat(f32::MAX).nth_root_p::<Precision>(n).extract::<0>();
        let back = (r as f64).ln() * n as f64;
        let tol = 4.0 * f32::EPSILON as f64 * n as f64;
        assert!((back - (f32::MAX as f64).ln()).abs() <= tol, "[{name}] f32 MAX^(1/{n}) = {r:e}");
    }

    // Past `i32::MAX`: 2^(1/n) = 1 + ln(2)/n to first order.
    for n in [3_000_000_000u32, u32::MAX] {
        let r = Vector::<S::f64x4>::splat(2.0).nth_root(n).extract::<0>();
        let want = 1.0 + core::f64::consts::LN_2 / n as f64;
        assert!((r - want).abs() <= 1e-15, "[{name}] 2^(1/{n}) = {r}");
    }
}

/// Limits and NaN at the default policy for functions whose correction or clamp can lose them.
fn default_policy_limits<S: Simd>() {
    let name = harness::label::<S>("");
    let (inf, nan) = (f64::INFINITY, f64::NAN);
    let d = |x: f64| Vector::<S::f64x4>::splat(x);
    let f = |x: f32| Vector::<S::f32x8>::splat(x);

    // The table rows with a zero or negative low word.
    for n in [3u32, 4, 10, 14, 16, 32] {
        assert_eq!(d(0.0).log_n_p::<Performance>(n).extract::<0>(), -inf, "[{name}] f64 log_{n}(0)");
        assert_eq!(d(inf).log_n_p::<Performance>(n).extract::<0>(), inf, "[{name}] f64 log_{n}(inf)");
        assert_eq!(f(0.0).log_n_p::<Performance>(n).extract::<0>(), f32::NEG_INFINITY, "[{name}] f32 log_{n}(0)");
    }

    assert_eq!(f(0.0).powi_p::<Performance>(-1).extract::<0>(), f32::INFINITY, "[{name}] 0^-1");
    assert_eq!(f(f32::INFINITY).powi_p::<Performance>(-2).extract::<0>(), 0.0, "[{name}] inf^-2");

    assert!(d(nan).logaddexp(d(1.0)).extract::<0>().is_nan(), "[{name}] logaddexp(NaN, 1)");
    assert!(d(1.0).logaddexp(d(nan)).extract::<0>().is_nan(), "[{name}] logaddexp(1, NaN)");
    assert_eq!(d(inf).logaddexp(d(inf)).extract::<0>(), inf, "[{name}] logaddexp(inf, inf)");

    assert!(d(nan).smoothstep_p::<Performance, 3>(None).extract::<0>().is_nan(), "[{name}] smoothstep(NaN)");
    assert!(d(nan).smoothstep_derivative_p::<Performance, 3>(None).extract::<0>().is_nan(), "[{name}] smoothstep'(NaN)");
    assert!(d(nan).inverse_smoothstep_p::<Performance, 2>(None).extract::<0>().is_nan(), "[{name}] inverse_smoothstep::<2>(NaN)");
    assert!(d(nan).inverse_smoothstep_p::<Performance, 3>(None).extract::<0>().is_nan(), "[{name}] inverse_smoothstep::<3>(NaN)");

    // (1 + x^2)/(2 + x^2) is even.
    let r = d(-1e160).poly_rational_n_p::<Precision, 3, 3>(&[1.0, 0.0, 1.0], &[2.0, 0.0, 1.0]);
    assert_eq!(r.extract::<0>(), 1.0, "[{name}] rational at -1e160");
}

// -------------------------------------------------------
// wrap_angle at large |x|. A fused `x - n * TAU` drifts by `n * (2pi - TAU)`,
// ~0.04 rad by x = 1e15, and gives outright WRONG angles (e.g. -3.164 for
// wrap_angle(1e15 + 1), true value +3.110). The Cody-Waite pair carries 2pi to
// ~110 bits. Expected values via mpmath.
// -------------------------------------------------------

fn wrap_angle_large_args<S: Simd>() {
    let name = harness::label::<S>("");
    use thermite::vector::ops::MulAddExt;

    type Vd<S> = Vector<<S as Simd>::f64x4>;
    let w = |x: f64| Vector::<S::f64x4>::splat(x).wrap_angle_p::<Precision>().extract::<0>();

    // Valid on every backend: within the exact-product range of the non-FMA
    // split path (|x| <~ 2^29 * 2 pi ~ 3.4e9) and of course the FMA path.
    for (x, want) in [
        (1e8 + 1.0, 2.94269513450401446f64),
        (-1e8 - 1.0, -2.94269513450401446),
        (1e9 + 1.0, 1.5773954235013851694),
        (3e9 + 1.0, 2.7321862705041555082),
    ] {
        let got = w(x);
        assert!(
            (got - want).abs() <= 1e-9,
            "[{name}] wrap_angle({x:e}): got {got}, want {want}"
        );
    }

    // The full range needs single-rounded products, which only FMA hardware
    // provides (emulated FMA is never used in these kernels); the non-FMA split
    // path degrades gradually out here but must stay confined to [-pi, pi).
    if const {
        matches!(
            <Vd<S> as MulAddExt<Vd<S>, Vd<S>>>::HAS_NATIVE_FMA,
            thermite::tribool::True
        )
    } {
        for (x, want) in [
            (1e15 + 1.0, 3.1096981170701125979f64),
            (5e15 + 1.0, -1.0178800290086099643),
            (1e10 + 1.0, 0.49076892783426521717),
        ] {
            let got = w(x);
            assert!(
                (got - want).abs() <= 1e-9,
                "[{name}] wrap_angle({x:e}): got {got}, want {want}"
            );
        }
    } else {
        for x in [1e10 + 1.0, 1e13, 1e15 + 1.0] {
            let got = w(x);
            assert!(
                (-core::f64::consts::PI..core::f64::consts::PI).contains(&got),
                "[{name}] wrap_angle({x:e}) escaped [-pi, pi): {got}"
            );
        }
    }

    // in range and congruent for f32 too, within the split path's validity
    let got = Vector::<S::f32x8>::splat(3e5f32)
        .wrap_angle_p::<Precision>()
        .extract::<0>();
    let want = 3.03432340346f32; // atan2(sin 3e5, cos 3e5) via mpmath
    assert!(
        (got - want).abs() <= 1e-4,
        "[{name}] wrap_angle_f32(3e5): got {got}, want {want}"
    );
}

}

// -------------------------------------------------------
// nth_root at Worst / Medium takes the exponent-bit seed plus one / two Halley steps
// (`nth_root_approx` in ps.rs / pd.rs). Budgets are twice the measured worst relative
// error at each degree, across the whole range including subnormals, and the special
// values must survive when the policy checks overflow.
// -------------------------------------------------------

#[test]
fn nth_root_low_tiers() {
    use thermite::math::policy::policies::{PreserveDenormals, WorstPrecision};

    type D = Vector<f64>;

    // Normal inputs, and subnormals separately: those are flushed to zero (root 0) under
    // the tiers' default FlushToZero and rooted exactly only under Preserve.
    let (mut normals, mut subnormals) = (Vec::new(), Vec::new());
    let mut k = -1074;
    while k <= 1023 {
        for m in [1.0, 1.3, 1.7] {
            let x = m * 2f64.powi(k);
            if x.is_finite() && x > 0.0 {
                if x < f64::MIN_POSITIVE {
                    subnormals.push(x)
                } else {
                    normals.push(x)
                }
            }
        }
        k += 7;
    }
    // The top binades, where an overshooting seed's y^n overflows unless the kernel rescales.
    normals.extend([f64::MAX, 1.7e308, 0.9 * f64::MAX, 2f64.powi(1021), 2f64.powi(1020)]);

    macro_rules! check {
        ($P:ty, $tier:literal, [$(($n:literal, $budget:expr)),+]) => {$(
            for &x in &subnormals {
                let got = D::splat(x).nth_root_n_p::<$P, $n>().extract::<0>();
                assert_eq!(got, 0.0, "{} nth_root{}({x:e}) under FlushToZero", $tier, $n);

                let got = D::splat(x).nth_root_n_p::<PreserveDenormals<$P>, $n>().extract::<0>();
                let want = x.powf(1.0 / $n as f64);
                let rel = ((got - want) / want).abs();
                assert!(rel <= $budget, "{} Preserve nth_root{}({x:e}) = {got:e}, want {want:e}", $tier, $n);
            }

            for &x in &normals {
                let got = D::splat(x).nth_root_n_p::<$P, $n>().extract::<0>();
                let want = x.powf(1.0 / $n as f64);
                let rel = ((got - want) / want).abs();
                assert!(rel <= $budget, "{} nth_root{}({x:e}) = {got:e}, want {want:e} (rel {rel:e})", $tier, $n);
            }

            let r = |x: f64| D::splat(x).nth_root_n_p::<$P, $n>().extract::<0>();
            assert_eq!(r(0.0), 0.0, "{} nth_root{}(0)", $tier, $n);
            assert_eq!(r(f64::INFINITY), f64::INFINITY, "{} nth_root{}(inf)", $tier, $n);
            assert!(r(f64::NAN).is_nan(), "{} nth_root{}(NaN)", $tier, $n);
            if $n & 1 == 1 {
                let want = -(32f64.powf(1.0 / $n as f64));
                assert!(((r(-32.0) - want) / want).abs() <= $budget, "{} odd root of a negative", $tier);
            } else {
                assert!(r(-32.0).is_nan(), "{} even root of a negative is NaN", $tier);
                assert!(r(f64::NEG_INFINITY).is_nan(), "{} even root of -inf is NaN", $tier);
            }
        )+};
    }

    check!(
        WorstPrecision<Precision>,
        "Worst",
        [(5, 1e-3), (8, 2.5e-3), (16, 1e-2), (32, 3e-2)]
    );
    check!(
        MediumPrecision<Precision>,
        "Medium",
        [(5, 3e-10), (8, 1.5e-8), (16, 4e-6), (32, 5e-4)]
    );
}

/// Constant terms have a zero second difference and no limit, so the sum must not converge.
#[test]
fn aitken_sum_rejects_constant_terms() {
    use thermite::math::algorithms::aitken_sum;
    type D = Vector<f64>;

    let r = aitken_sum::<D, Precision, _>(D::splat(1e-6), GenericMask::TRUTHY, 0, 100, |_| D::ONE);
    assert!(r.is_err(), "a divergent sum was reported as converged");
}

/// `smooth_interpolator_inverse` solves `l t^2 - (l + 2) t + 1 = 0` for
/// `l = k ln(1/y - 1)`. The textbook root `((l + 2) - sqrt(l^2 + 4)) / 2l` is 0/0 at
/// `y = 1/2` and cancels for large positive `l`. The midpoint is exactly 1/2 by symmetry, and
/// away from it the inverse must undo the forward function.
#[test]
fn smooth_interpolator_inverse_midpoint_and_round_trip() {
    type D = Vector<f64>;

    for k in [0.5, 1.0, 1.1] {
        let kv = D::splat(k);
        let mid = D::splat(0.5)
            .smooth_interpolator_inverse_p::<Precision>(None, kv)
            .extract::<0>();
        assert_eq!(mid, 0.5, "inverse(1/2), k = {k}");

        // Away from the flat ends, where the forward map is well conditioned.
        for i in 1..=19 {
            let t = 0.25 + 0.5 * (i as f64) / 20.0;
            let y = D::splat(t).smooth_interpolator_p::<Precision>(None, kv);
            let back = y.smooth_interpolator_inverse_p::<Precision>(None, kv).extract::<0>();
            assert!((back - t).abs() <= 1e-12, "k = {k}: inverse(forward({t})) = {back}");
        }
    }
}

mod inverse_trig_and_hyperbolics {
    use super::*;

    for_each_backend! {

    /// `f64::asin`, `f64::acos`, and `f64::atan` across their reduction seams (`|x| = 0.5`,
    /// `|x| = 2.0`), special values, and subnormals under `Performance`, `Precision`,
    /// `AvoidBranching`, and `PreserveDenormals`.
    fn f64_inverse_trig_seams_and_edges<S: Simd>() {
        use thermite::math::policy::policies::{AvoidBranching, PreserveDenormals};

        let name = harness::label::<S>("");
        type V64<S> = Vector<<S as Simd>::f64x4>;

        let mut unit_pts: Vec<f64> = Vec::new();
        for i in -200..=200 {
            unit_pts.push(i as f64 / 200.0);
        }
        // Tightly bracket the |x| = 0.5 reduction seam and endpoints +-1.
        for k in -16..=16 {
            let d = (k as f64) * 1.0e-7;
            unit_pts.push(0.5 + d);
            unit_pts.push(-0.5 + d);
        }
        unit_pts.extend([
            f64::from_bits(0.5f64.to_bits() - 1),
            f64::from_bits(0.5f64.to_bits() + 1),
            f64::from_bits(1.0f64.to_bits() - 1),
            -f64::from_bits(1.0f64.to_bits() - 1),
            1.0e-12,
            -1.0e-12,
        ]);

        let mut atan_pts: Vec<f64> = vec![
            0.0,
            -0.0,
            1.0e-12,
            -1.0e-12,
            0.5,
            -0.5,
            1.0,
            -1.0,
            2.0,
            -2.0,
            10.0,
            -10.0,
            1.0e8,
            -1.0e8,
            f64::MAX,
            -f64::MAX,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        for k in -16..=16 {
            let d = (k as f64) * 1.0e-4;
            atan_pts.push(0.5 + d);
            atan_pts.push(-0.5 - d);
            atan_pts.push(2.0 + d);
            atan_pts.push(-2.0 - d);
        }

        macro_rules! check_tier {
            ($P:ty, $tier:literal) => {{
                for &x in &unit_pts {
                    let got_as = V64::<S>::splat(x).asin_p::<$P>().extract::<0>();
                    let want_as = libm::asin(x);
                    let u_as = harness::ulp_f64(got_as, want_as);
                    assert!(
                        u_as <= 2.0,
                        "[{name}] {} asin({x:?}) = {got_as:?}, want {want_as:?} ({u_as:.2} ulp)",
                        $tier,
                    );

                    let got_ac = V64::<S>::splat(x).acos_p::<$P>().extract::<0>();
                    let want_ac = libm::acos(x);
                    let u_ac = harness::ulp_f64(got_ac, want_ac);
                    assert!(
                        u_ac <= 2.0,
                        "[{name}] {} acos({x:?}) = {got_ac:?}, want {want_ac:?} ({u_ac:.2} ulp)",
                        $tier,
                    );
                }

                // Exact endpoints, signed zero, and out-of-domain NaN.
                assert_eq!(V64::<S>::splat(0.0).asin_p::<$P>().extract::<0>().to_bits(), 0.0f64.to_bits());
                assert_eq!(
                    V64::<S>::splat(-0.0).asin_p::<$P>().extract::<0>().to_bits(),
                    (-0.0f64).to_bits()
                );
                assert_eq!(
                    V64::<S>::splat(1.0).asin_p::<$P>().extract::<0>(),
                    core::f64::consts::FRAC_PI_2
                );
                assert_eq!(
                    V64::<S>::splat(-1.0).asin_p::<$P>().extract::<0>(),
                    -core::f64::consts::FRAC_PI_2
                );
                assert_eq!(V64::<S>::splat(1.0).acos_p::<$P>().extract::<0>(), 0.0);
                assert_eq!(V64::<S>::splat(-1.0).acos_p::<$P>().extract::<0>(), core::f64::consts::PI);

                for bad in [1.000_001, -1.000_001, 2.0, -2.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
                    assert!(
                        V64::<S>::splat(bad).asin_p::<$P>().extract::<0>().is_nan(),
                        "[{name}] {} asin({bad}) should be NaN",
                        $tier
                    );
                    assert!(
                        V64::<S>::splat(bad).acos_p::<$P>().extract::<0>().is_nan(),
                        "[{name}] {} acos({bad}) should be NaN",
                        $tier
                    );
                }

                for &x in &atan_pts {
                    let got = V64::<S>::splat(x).atan_p::<$P>().extract::<0>();
                    let want = libm::atan(x);
                    let u = harness::ulp_f64(got, want);
                    assert!(
                        u <= 2.0,
                        "[{name}] {} atan({x:?}) = {got:?}, want {want:?} ({u:.2} ulp)",
                        $tier,
                    );
                }
                assert!(V64::<S>::splat(f64::NAN).atan_p::<$P>().extract::<0>().is_nan());
            }};
        }

        check_tier!(Performance, "Performance");
        check_tier!(Precision, "Precision");
        check_tier!(AvoidBranching<Performance, true>, "AvoidBranching<Performance>");
        check_tier!(AvoidBranching<Precision, true>, "AvoidBranching<Precision>");
        check_tier!(PreserveDenormals<Precision>, "PreserveDenormals<Precision>");

        // Subnormal preservation for f64 asin and atan under PreserveDenormals.
        for sub in [
            f64::from_bits(1),
            -f64::from_bits(1),
            f64::from_bits(0x000F_FFFF_FFFF_FFFF),
            -f64::from_bits(0x000F_FFFF_FFFF_FFFF),
        ] {
            let got_as = V64::<S>::splat(sub).asin_p::<PreserveDenormals<Precision>>().extract::<0>();
            assert_eq!(got_as.to_bits(), sub.to_bits(), "[{name}] Preserve asin({sub:e})");
            let got_at = V64::<S>::splat(sub).atan_p::<PreserveDenormals<Precision>>().extract::<0>();
            assert_eq!(got_at.to_bits(), sub.to_bits(), "[{name}] Preserve atan({sub:e})");
        }
    }

    /// Mixed small-`x` and large-`x` lanes in `f64` hyperbolics under `Precision`: ensures the
    /// direct rational evaluation on the small-`x` branch produces accurate, lane-independent
    /// results even when sibling lanes hold large values (`x^2 > 1` or `x = 1e200`).
    fn f64_hyperbolic_mixed_lanes_precision<S: Simd>() {
        let name = harness::label::<S>("");
        type V64<S> = Vector<<S as Simd>::f64x4>;

        let mixed = [0.25, -0.45, 3.5, 1.0e20];
        let v = V64::<S>::new(mixed);

        // sinh and sinh_cosh
        let sinh_v = v.sinh_p::<Precision>().into_array();
        let (sc_s, sc_c) = v.sinh_cosh_p::<Precision>();
        let (sc_s, sc_c) = (sc_s.into_array(), sc_c.into_array());
        for i in 0..4 {
            let alone = V64::<S>::splat(mixed[i]).sinh_p::<Precision>().extract::<0>();
            assert_eq!(sinh_v[i].to_bits(), alone.to_bits(), "[{name}] sinh lane {i}");
            assert_eq!(sc_s[i].to_bits(), alone.to_bits(), "[{name}] sinh_cosh.0 lane {i}");
            if mixed[i].abs() < 500.0 {
                assert!(harness::ulp_f64(sinh_v[i], libm::sinh(mixed[i])) <= 2.0);
                assert!(harness::ulp_f64(sc_c[i], libm::cosh(mixed[i])) <= 2.0);
            }
        }

        // tanh
        let tanh_v = v.tanh_p::<Precision>().into_array();
        for i in 0..4 {
            let alone = V64::<S>::splat(mixed[i]).tanh_p::<Precision>().extract::<0>();
            assert_eq!(tanh_v[i].to_bits(), alone.to_bits(), "[{name}] tanh lane {i}");
            assert!(harness::ulp_f64(tanh_v[i], libm::tanh(mixed[i])) <= 2.0);
        }

        // asinh (including huge lane x = 1e200 whose x^2 overflows to +inf!)
        let asinh_in = [0.2, -0.5, 4.0, 1.0e200];
        let asinh_v = V64::<S>::new(asinh_in).asinh_p::<Precision>().into_array();
        for i in 0..4 {
            let alone = V64::<S>::splat(asinh_in[i]).asinh_p::<Precision>().extract::<0>();
            assert_eq!(asinh_v[i].to_bits(), alone.to_bits(), "[{name}] asinh lane {i}");
            assert!(harness::ulp_f64(asinh_v[i], libm::asinh(asinh_in[i])) <= 2.0);
        }

        // acosh (including huge lane x = 1e200 and small lane x = 1.25)
        let acosh_in = [1.0, 1.25, 4.0, 1.0e200];
        let acosh_v = V64::<S>::new(acosh_in).acosh_p::<Precision>().into_array();
        for i in 0..4 {
            let alone = V64::<S>::splat(acosh_in[i]).acosh_p::<Precision>().extract::<0>();
            assert_eq!(acosh_v[i].to_bits(), alone.to_bits(), "[{name}] acosh lane {i}");
            assert!(harness::ulp_f64(acosh_v[i], libm::acosh(acosh_in[i])) <= 2.0);
        }

        // atanh (small + large inside (-1, 1) + out-of-domain)
        let atanh_in = [0.25, -0.49, 0.9, 1.0];
        let atanh_v = V64::<S>::new(atanh_in).atanh_p::<Precision>().into_array();
        for i in 0..4 {
            let alone = V64::<S>::splat(atanh_in[i]).atanh_p::<Precision>().extract::<0>();
            assert_eq!(atanh_v[i].to_bits(), alone.to_bits(), "[{name}] atanh lane {i}");
            assert!(harness::ulp_f64(atanh_v[i], libm::atanh(atanh_in[i])) <= 2.0);
        }
    }

    }
}
