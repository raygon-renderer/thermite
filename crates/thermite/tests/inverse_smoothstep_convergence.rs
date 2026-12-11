//! `inverse_smoothstep` must reach its answer by *converging*, not by bisecting.
//!
//! For order N >= 3 there is no closed form, so the kernel runs
//! `algorithms::newtons_method` inside a bracket. That solver is bisection-safeguarded:
//! a Newton step that lands outside the bracket is silently replaced by the midpoint. The
//! safeguard is what makes a broken derivative **invisible**. The answer stays correct, it
//! just takes ~53 iterations instead of ~5, and nothing in an accuracy test can see the
//! difference.
//!
//! That is not hypothetical. A closure returning `(fpx * dt_dx * xn1).min(HALF)` caps
//! the derivative at 0.5 where the true value peaks at 1.875 (N = 3) and rises with N.
//! Every Newton step in the middle of the domain is then inflated ~4x, overshoots the
//! bracket, and is thrown away, so the whole function runs as pure bisection. Over 2^21
//! points that is **723 ms against 1.13 ms for the forward `smoothstep`**, and flat
//! across N = 3, 5 and 8, which is the tell. A converging solver costs more for a
//! higher-degree polynomial, while a bisecting one costs the same 53 halvings whatever it
//! is bisecting.
//!
//! The derivative is returned raw. Clamping it the other way (`.max(HALF)`) fixes the
//! middle and breaks the tails far worse, because a floored derivative makes the step
//! tiny, a tiny step is inside the bracket, so the safeguard accepts it and the iteration
//! starves. Mean/max iterations over y from 1e-15 to 1-1e-15: **13.7/29 unclamped, 130/200
//! with a 0.5 floor.**
//!
//! **These tests pin the iteration budget**, which is the only thing that separates the
//! two behaviours, and the threshold sits in the gap between them rather than at either
//! end. Measured at twelve iterations from the midpoint seed:
//!
//! | | round-trip error after 12 iterations |
//! |---|---|
//! | bisection (a bracket of width 1, halved 12 times) | ~2.4e-04 |
//! | Newton, as it stands | **~3.3e-10** |
//! | the threshold below | 1e-08 |
//!
//! Four orders of margin on each side. This is deliberately NOT an accuracy test, since full
//! precision needs a few more iterations than twelve and is covered by the tier sweeps.
//! The only question here is whether the solver is converging or halving.
#![cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    target_arch = "wasm32",
    target_arch = "aarch64"
))]

mod harness;

use thermite::Vector;
use thermite::math::RealMathWithPolicy;
use thermite::math::policy::{DenormalBehavior, Policy, PolicyParameters, PrecisionPolicy};
use thermite::prelude::*;
use thermite::simd::Simd;

/// `Precision` in every respect except that the solver gets twelve iterations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct TightBudget;

impl Policy for TightBudget {
    const POLICY: PolicyParameters = PolicyParameters {
        check_overflow: true,
        unroll_loops: true,
        precision: PrecisionPolicy::Best,
        avoid_branching: false,
        max_iterations: 12,
        use_compensation: false,
        denormal_behavior: DenormalBehavior::FlushToZero,
        ..PolicyParameters::DEFAULT
    };
}

/// The order-N smoothstep evaluated in f64 scalar arithmetic, from the same
/// coefficients Thermite uses, so the round trip is checked against an independent
/// evaluation rather than against the vector kernel's own forward pass.
fn smoothstep_ref(x: f64, n: usize) -> f64 {
    // S_N(x) = x^N * sum_{k<N} C(N+k-1, k) C(2N-1, N-1-k) (-x)^k
    fn comb(a: usize, b: usize) -> f64 {
        let mut r = 1.0;
        for i in 0..b {
            r = r * (a - i) as f64 / (i + 1) as f64;
        }
        r
    }

    let mut sum = 0.0;
    for k in 0..n {
        sum += comb(n + k - 1, k) * comb(2 * n - 1, n - 1 - k) * (-x).powi(k as i32);
    }

    x.powi(n as i32) * sum
}

/// Probes across the interior. The endpoints are excluded because `smoothstep` has zero
/// derivative there, so its inverse has an infinite one and a relative error is amplified
/// by ~1e7 at y = 1e-6, a property of the function rather than of the solver.
const PROBES: &[f64] = &[
    0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98,
];

/// One order per test, every backend. The whole file is one stamper block.
macro_rules! check_orders {
    ($($name:ident = $n:literal),+ $(,)?) => {
        for_each_backend_concrete! {
            $(
                fn $name() {
                    type D = Vector<<S as Simd>::f64x4>;
                    for &y in PROBES {
                        let x = D::splat(y)
                            .inverse_smoothstep_p::<TightBudget, $n>(None)
                            .extract::<0>();

                        assert!(
                            (0.0..=1.0).contains(&x),
                            "n={}: inverse_smoothstep({y}) = {x}, outside [0, 1]",
                            $n
                        );

                        // Round trip. The forward map is well conditioned in the interior, so an
                        // unconverged root shows up here directly.
                        let back = smoothstep_ref(x, $n);

                        assert!(
                            (back - y).abs() <= 1e-8,
                            "n={}: inverse_smoothstep({y}) = {x} round-trips to {back} \
                             (off by {:.3e}) in {} iterations. A bisecting solver cannot resolve \
                             an f64 this quickly - check the derivative returned to newtons_method.",
                            $n,
                            (back - y).abs(),
                            TightBudget::POLICY.max_iterations
                        );
                    }
                }
            )+

            /// With edges the inverse is the unit-space inverse rescaled once (`a + (b - a) t`),
            /// exact in the scaling and round-tripping through an independent forward
            /// evaluation, including at y = 0 and y = 1 where an edge-space bracket
            /// (mapped through an approximate reciprocal) has no sign change.
            fn edges_are_a_single_exact_rescale() {
                type D = Vector<<S as Simd>::f64x4>;
                type F = Vector<<S as Simd>::f32x8>;
                // The exact endpoints are in: the kernel hands them back without solving.
                // Near-endpoint values are not, for the reason PROBES gives.
                let mut ys: Vec<f64> = PROBES.to_vec();
                ys.extend([0.0, 1.0]);
                for (a, b) in [(-1.0f64, 3.0), (10.0, 12.5), (-7.5, -2.0)] {
                    let ed = Some((D::splat(a), D::splat(b)));
                    let ef = Some((F::splat(a as f32), F::splat(b as f32)));
                    for &y in &ys {
                        for n in [3usize, 4, 5] {
                            let x = match n {
                                3 => D::splat(y).inverse_smoothstep_p::<TightBudget, 3>(ed).extract::<0>(),
                                4 => D::splat(y).inverse_smoothstep_p::<TightBudget, 4>(ed).extract::<0>(),
                                _ => D::splat(y).inverse_smoothstep_p::<TightBudget, 5>(ed).extract::<0>(),
                            };
                            let t = match n {
                                3 => D::splat(y).inverse_smoothstep_p::<TightBudget, 3>(None).extract::<0>(),
                                4 => D::splat(y).inverse_smoothstep_p::<TightBudget, 4>(None).extract::<0>(),
                                _ => D::splat(y).inverse_smoothstep_p::<TightBudget, 5>(None).extract::<0>(),
                            };
                            assert!(
                                (a..=b).contains(&x),
                                "n={n} edges=({a},{b}): inverse({y}) = {x} outside the edges"
                            );
                            // The scaling itself is one mul_add away from the unit result.
                            let want_x = D::splat(t).mul_adde(D::splat(b - a), D::splat(a)).extract::<0>();
                            assert_eq!(
                                x.to_bits(),
                                want_x.to_bits(),
                                "n={n} edges=({a},{b}): inverse({y}) = {x} is not the rescaled unit inverse {want_x}"
                            );
                            // Round trip through the scalar forward reference.
                            let back = smoothstep_ref(((x - a) / (b - a)).clamp(0.0, 1.0), n);
                            assert!(
                                (back - y).abs() <= 1e-8,
                                "n={n} edges=({a},{b}): inverse({y}) = {x} round-trips to {back}"
                            );
                        }

                        // f32 at the edge case that trips an edge-space bracket assert.
                        let xf = F::splat(y as f32).inverse_smoothstep_p::<TightBudget, 4>(ef).extract::<0>();
                        assert!(
                            ((a as f32)..=(b as f32)).contains(&xf),
                            "f32 n=4 edges=({a},{b}): inverse({y}) = {xf} outside the edges"
                        );
                        let back = smoothstep_ref((((xf as f64) - a) / (b - a)).clamp(0.0, 1.0), 4);
                        // f32 in, f64 reference: a few f32 ulps of t, amplified by S'(t) <= 2.5.
                        assert!(
                            (back - y).abs() <= 1e-5,
                            "f32 n=4 edges=({a},{b}): inverse({y}) = {xf} round-trips to {back}"
                        );
                    }
                }
            }

            /// The symmetry `S(1 - x) = 1 - S(x)` makes the inverse antisymmetric about (0.5, 0.5).
            /// Independent of the solver's speed, and a cheap check that the bracket handling is not
            /// biased toward one side.
            fn inverse_smoothstep_is_antisymmetric() {
                type D = Vector<<S as Simd>::f64x4>;
                for &y in PROBES {
                    let a = D::splat(y)
                        .inverse_smoothstep_p::<TightBudget, 3>(None)
                        .extract::<0>();
                    let b = D::splat(1.0 - y)
                        .inverse_smoothstep_p::<TightBudget, 3>(None)
                        .extract::<0>();

                    assert!(
                        (a + b - 1.0).abs() <= 1e-8,
                        "inverse_smoothstep({y}) + inverse_smoothstep({}) = {}, want 1",
                        1.0 - y,
                        a + b
                    );
                }
            }
        }
    };
}

check_orders! {
    inverse_smoothstep_n3_converges_in_12_iterations = 3,
    inverse_smoothstep_n4_converges_in_12_iterations = 4,
    inverse_smoothstep_n5_converges_in_12_iterations = 5,
    inverse_smoothstep_n8_converges_in_12_iterations = 8,
}

/// The endpoint contract under `check_overflow`, at every order including the `N = 2`
/// closed form: `S(0) = 0` and `S(1) = 1` exactly, so the inverse returns exactly 0 and 1
/// there, and `y` outside `[0, 1]` clamps to the nearer endpoint rather than NaN.
#[test]
fn endpoints_are_exact_and_out_of_range_clamps() {
    use thermite::math::policy::policies::Precision;

    type D = Vector<f64>;

    macro_rules! check {
        ($($n:literal),+) => {$(
            for (y, want) in [(0.0, 0.0), (1.0, 1.0), (-0.2, 0.0), (-1e300, 0.0), (1.2, 1.0), (1e300, 1.0)] {
                let x = D::splat(y).inverse_smoothstep_p::<Precision, $n>(None).extract::<0>();
                assert_eq!(x, want, "n={}: inverse_smoothstep({y}) = {x}, want {want}", $n);
            }
        )+};
    }

    check!(2, 3, 4, 5, 8);
}

/// The `N = 2` closed form at `Best` keeps its relative accuracy down to tiny `y`, where
/// `1/2 - sin(asin(1 - 2y)/3)` cancels (it returned 5.6e-17 for `y = 1e-300`). Reference
/// values from mpmath at 400 digits. The budget is twice the 4 ulp measured over a
/// 4264-point sweep.
#[test]
#[allow(clippy::excessive_precision)]
fn n2_closed_form_keeps_relative_accuracy_at_best() {
    use thermite::math::policy::policies::Precision;

    type D = Vector<f64>;

    const REF: &[(f64, f64)] = &[
        (1e-300, 5.77350269189625771743e-151),
        (8.673617379884035e-19, 5.37699339252995374262e-10),
        (1e-12, 5.77350380300790328205e-7),
        (0.25, 3.26351822333069651148e-1),
        (0.5, 5.0e-1),
        (0.75, 6.73648177666930348852e-1),
        (0.9999999999990905, 9.99999449395775648606e-1),
    ];

    for &(y, want) in REF {
        let got = D::splat(y).inverse_smoothstep_p::<Precision, 2>(None).extract::<0>();
        let ulps = (got - want).abs() / (f64::from_bits(want.to_bits() + 1) - want);
        assert!(
            ulps <= 8.0,
            "inverse_smoothstep::<2>({y}) = {got}, want {want} ({ulps} ulp)"
        );
    }
}

/// The Newton path (N >= 3) at `Average` and above keeps its accuracy at the ends: tiny `y`
/// (a relative stop plus a leading-term seed) and `y` near 1 (solved as the mirror on the
/// exact `1 - y`). The absolute-stop solver it replaced read 1e18..1e23 ulp at `y = 2^-120`
/// and ~9400 ulp at `y = 0.999` (N = 8). References from mpmath at 300 digits, and budgets are
/// twice the worst measured over a 4264-point sweep (2 / 3 / 39 ulp at N = 3 / 5 / 8).
#[test]
#[allow(clippy::excessive_precision)]
fn newton_path_keeps_accuracy_at_both_ends() {
    use thermite::math::policy::policies::Precision;

    type D = Vector<f64>;

    fn ulps(got: f64, want: f64) -> f64 {
        (got - want).abs() / (f64::from_bits(want.to_bits() + 1) - want)
    }

    macro_rules! check {
        ($n:literal, $budget:expr, [$(($y:expr, $t:expr)),+ $(,)?]) => {$(
            let got = D::splat($y).inverse_smoothstep_p::<Precision, $n>(None).extract::<0>();
            let u = ulps(got, $t);
            assert!(u <= $budget, "n={}: inverse_smoothstep({}) = {got}, want {} ({u} ulp)", $n, $y, $t);
        )+};
    }

    check!(
        3,
        4.0,
        [
            (7.52316384526264e-37, 4.221500451980099220125364e-13),
            (9.5367431640625e-07, 0.004579267365712712563014992),
            (0.9990234375, 0.9528319037556661123539111),
            (0.9999999403953552, 0.9981852323721720381692804),
        ]
    );
    check!(
        5,
        6.0,
        [
            (7.52316384526264e-37, 2.265718765209831235162934e-8),
            (9.5367431640625e-07, 0.02414694355194898343780875),
            (0.9990234375, 0.8980002943157689191314365),
            (0.9999999403953552, 0.9862282129275487065449384),
        ]
    );
    check!(
        8,
        80.0,
        [
            (7.52316384526264e-37, 0.00001019729399844350929868098),
            (9.5367431640625e-07, 0.06206883004046119150170671),
            (0.9990234375, 0.8393915873109628510704672),
            (0.9999999403953552, 0.9567778786862321412829299),
        ]
    );
}
