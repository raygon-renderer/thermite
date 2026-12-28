//! Thorough coverage of `newtons_method` (`math/algorithms/mod.rs`).
//!
//! Newton's method here is a Newton/bisection hybrid with per-lane convergence
//! tracking, optional bracketing bounds, monotonicity-independent shrink-wrap,
//! a zero-derivative bisection fallback, and an optional `check_overflow` guard.
//! Each of those branches gets a dedicated scenario, on every backend for
//! both `f32x4` and `f64x4`. Roots are known in closed form and checked against
//! `f64` oracles.
#![cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    target_arch = "wasm32",
    target_arch = "aarch64"
))]

mod harness;

use thermite::Vector;
use thermite::math::algorithms::{newtons_method, prod_f, sum_f};
use thermite::math::policy::policies::{CheckOverflow, MaxIterations, Performance, Precision, UseCompensation};
use thermite::prelude::*;
use thermite::simd::Simd;

use thermite::backend::scalar::Scalar;

/// All scenarios for one 4-lane float vector type.
///
/// `$btol`/`$brel`: tolerance + root rel-error for the *bounded* cases (the
/// bracket collapses to ~tolerance, so the root is tight). `$utol`/`$urel`: the
/// looser function-space pair for the *unbounded* cases.
macro_rules! newton_scenarios {
    ($V:ty, $e:ty, $L:expr, $btol:expr, $brel:expr, $utol:expr, $urel:expr) => {{
        type V = $V;
        let sp = |x: f64| V::splat(x as $e);
        let rd = |v: V| -> [f64; 4] {
            let g = v.into_array();
            [g[0] as f64, g[1] as f64, g[2] as f64, g[3] as f64]
        };
        // per-lane relative check against f64 roots
        let chk = |name: &str, root: V, want: [f64; 4], rel: f64| {
            let g = rd(root);
            for i in 0..4 {
                assert!(
                    (g[i] - want[i]).abs() <= rel * want[i].abs().max(1.0),
                    "{} [{}] lane {}: got {} want {} (rel {})",
                    $L, name, i, g[i], want[i], rel
                );
            }
        };

        let a = V::new([2.0 as $e, 3.0 as $e, 5.0 as $e, 7.0 as $e]);
        let sqrt_a = [2f64.sqrt(), 3f64.sqrt(), 5f64.sqrt(), 7f64.sqrt()];
        let two = sp(2.0);
        let three = sp(3.0);
        let four = sp(4.0);

        // f(x) = x^2 - a (increasing for x>0), f'(x) = 2x
        let sq = |x: V| (x * x - a, x + x);
        // f(x) = a - x^2 (decreasing for x>0), f'(x) = -2x
        let dsq = |x: V| (a - x * x, -(x + x));

        {
            let (root, conv) = newtons_method::<V, Precision, _>(a, sp($utol), GenericMask::TRUTHY, None, sq);
            assert!(conv.all(), "{} unbounded_sqrt did not converge", $L);
            chk("unbounded_sqrt", root, sqrt_a, $urel);
        }

        {
            let bounds = Some((V::ZERO, a + V::ONE));
            let (root, conv) = newtons_method::<V, Precision, _>(sp(0.1), sp($btol), GenericMask::TRUTHY, bounds, sq);
            assert!(conv.all(), "{} bounded_increasing did not converge", $L);
            chk("bounded_increasing", root, sqrt_a, $brel);
        }

        {
            let bounds = Some((V::ZERO, a + V::ONE));
            let (root, conv) = newtons_method::<V, Precision, _>(sp(-1.0e3), sp($btol), GenericMask::TRUTHY, bounds, sq);
            assert!(conv.all(), "{} clamp_outside did not converge", $L);
            chk("clamp_outside", root, sqrt_a, $brel);
        }

        {
            let bounds = Some((V::ZERO, a + V::ONE));
            let (root, conv) = newtons_method::<V, Precision, _>(sp(0.1), sp($btol), GenericMask::TRUTHY, bounds, dsq);
            assert!(conv.all(), "{} bounded_decreasing did not converge", $L);
            chk("bounded_decreasing", root, sqrt_a, $brel);
        }

        {
            let cube = |x: V| (x * x * x, three * x * x);
            let bounds = Some((sp(-1.0), two));
            let (root, conv) = newtons_method::<V, Precision, _>(sp(0.5), sp($btol), GenericMask::TRUTHY, bounds, cube);
            assert!(conv.all(), "{} zero_deriv_at_root did not converge", $L);
            for (i, &g) in rd(root).iter().enumerate() {
                assert!(g.abs() <= 0.05, "{} zero_deriv_at_root lane {}: got {} want ~0", $L, i, g);
            }
        }

        {
            let cubic = |x: V| {
                let x2 = x * x;
                (x2 * x - two * x2 + x - two, three * x2 - four * x + V::ONE)
            };
            let bounds = Some((V::ZERO, three));
            let (root, conv) = newtons_method::<V, Precision, _>(sp(0.5), sp($btol), GenericMask::TRUTHY, bounds, cubic);
            assert!(conv.all(), "{} interior_zero_deriv did not converge", $L);
            chk("interior_zero_deriv", root, [2.0, 2.0, 2.0, 2.0], ($brel as f64).max(1e-3));
        }

        {
            let f = |x: V| (x * x - two, x + x);
            let bounds = Some((V::ONE, two));
            let (root, conv) = newtons_method::<V, Precision, _>(sp(1.5), V::ZERO, GenericMask::TRUTHY, bounds, f);
            assert!(conv.all(), "{} bracket_collapse did not terminate-as-converged", $L);
            chk("bracket_collapse", root, [2f64.sqrt(); 4], ($brel as f64).max(1e-3));
        }

        {
            let f = |x: V| (x * x - two, x + x);
            let (root, conv) = newtons_method::<V, Precision, _>(sp(3.0), sp(1.0e9), GenericMask::TRUTHY, None, f);
            assert!(conv.all(), "{} large_tol not all-converged", $L);
            chk("large_tol_immediate", root, [3.0, 3.0, 3.0, 3.0], 0.0); // unchanged start
        }

        {
            let f = |x: V| (x * x - two, x + x);
            let tol = V::new([1.0e9 as $e, 1.0e-12 as $e, 1.0e-12 as $e, 1.0e-12 as $e]);
            let (_root, conv) = newtons_method::<V, MaxIterations<Performance, 1>, _>(sp(3.0), tol, GenericMask::TRUTHY, None, f);
            let bits = rd(conv.select(V::ONE, V::ZERO));
            assert_eq!(bits, [1.0, 0.0, 0.0, 0.0], "{} per_lane_partial mask wrong", $L);
        }

        {
            let f = |x: V| (x * x - two, x + x);
            let (_root, conv) =
                newtons_method::<V, MaxIterations<Performance, 1>, _>(sp(10.0), sp(1.0e-9), GenericMask::TRUTHY, None, f);
            assert!(!conv.all(), "{} should NOT fully converge in 1 iteration", $L);
        }

        {
            let bounds = Some((V::ZERO, a + V::ONE));
            let (r_on, c_on) =
                newtons_method::<V, CheckOverflow<Precision, true>, _>(sp(0.1), sp($btol), GenericMask::TRUTHY, bounds, sq);
            let (r_off, c_off) =
                newtons_method::<V, CheckOverflow<Precision, false>, _>(sp(0.1), sp($btol), GenericMask::TRUTHY, bounds, sq);
            assert!(c_on.all() && c_off.all(), "{} check_overflow arms did not converge", $L);
            chk("overflow_on", r_on, sqrt_a, $brel);
            chk("overflow_off", r_off, sqrt_a, $brel);
        }
    }};
}

for_each_backend_concrete! {
    fn f32() {
        newton_scenarios!(Vector<<S as Simd>::f32x4>, f32, "f32x4", 1.0e-6, 2.0e-4, 2.0e-3, 3.0e-3);
    }
    fn f64() {
        newton_scenarios!(Vector<<S as Simd>::f64x4>, f64, "f64x4", 1.0e-12, 1.0e-9, 1.0e-10, 1.0e-7);
    }
}

#[test]
fn series_sum_and_prod() {
    type V = Vector<<Scalar as Simd>::f64x4>;
    let tol = V::splat(1e-15);

    let geom = |n: i64| V::splat(0.5f64.powi(n as i32));
    let plain = sum_f::<V, Performance, _>(tol, GenericMask::TRUTHY, 0, 200, geom);
    let kahan = sum_f::<V, UseCompensation<Performance, true>, _>(tol, GenericMask::TRUTHY, 0, 200, geom); // drives swap
    for r in [plain, kahan] {
        let v = r.expect("geometric sum should converge").into_array()[0];
        assert!((v - 2.0).abs() < 1e-9, "sum_f geometric = {v}");
    }

    let err = sum_f::<V, Performance, _>(V::splat(1e-12), GenericMask::TRUTHY, 0, 10, |_| V::ONE);
    let p = err.expect_err("constant series must not converge").into_array()[0];
    assert!((p - 10.0).abs() < 1e-9, "partial sum = {p}");

    let pr = prod_f::<V, UseCompensation<Performance, true>, _>(tol, GenericMask::TRUTHY, 0, 80, |n| {
        V::splat(1.0 + 0.5f64.powi(n as i32 + 1))
    });
    let pv = pr.expect("converging product").into_array()[0];
    assert!(pv > 2.0 && pv < 3.0, "prod_f = {pv}");

    let perr = prod_f::<V, Performance, _>(tol, GenericMask::TRUTHY, 0, 8, |_| V::TWO);
    assert!(perr.is_err(), "doubling product must not converge");
}

#[test]
fn halley_converges_cubically() {
    use thermite::math::algorithms::{RootFinder, StandardNewton};
    type V = Vector<<Scalar as Simd>::f64x4>;
    type Cap = MaxIterations<Performance, 4>;
    // Cube roots of a from x0 = 1.5: x^3 - a, 3x^2, 6x. In f64, Newton needs
    // 4-5 steps to |f| <= 1e-14 and Halley 3 (checked by hand iteration), so
    // under a four-iteration cap (three steps, then the residual test) only
    // Halley finishes every lane.
    let a = V::new([2.0, 3.0, 5.0, 7.0]);
    let (x0, tol) = (V::splat(1.5), V::splat(1e-14));
    let cube = |x: V| (x * x * x - a, V::splat(3.0) * x * x, V::splat(6.0) * x);
    let (root, conv) = StandardNewton::new(tol).solve_halley::<Cap, _>(x0, GenericMask::TRUTHY, cube);
    assert!(conv.all(), "halley lanes {conv:?}");
    for (r, a) in root.into_array().iter().zip([2.0f64, 3.0, 5.0, 7.0]) {
        assert!((r - a.cbrt()).abs() <= 4.0 * f64::EPSILON * a.cbrt(), "cbrt({a}) = {r}");
    }
    let (_, conv) = StandardNewton::new(tol).solve::<Cap, _>(x0, GenericMask::TRUTHY, |x: V| {
        let (f, d, _) = cube(x);
        (f, d)
    });
    assert!(!conv.all(), "newton should still be running");
    // Bracketed, with a start the Halley step overshoots from: f'' large
    // relative to f' near 0 sends the step out, and bisection takes over.
    let (root, conv) = StandardNewton::new(tol)
        .bounded(V::splat(1e-3), V::splat(3.0))
        .solve_halley::<Precision, _>(V::splat(1e-3), GenericMask::TRUTHY, cube);
    assert!(conv.all());
    for (r, a) in root.into_array().iter().zip([2.0f64, 3.0, 5.0, 7.0]) {
        assert!((r - a.cbrt()).abs() <= 1e-13, "bracketed cbrt({a}) = {r}");
    }
}

/// A masked-off lane without a root in the bracket is ignored, the debug bracket check included.
#[test]
fn bounded_ignores_inactive_lanes() {
    use thermite::math::algorithms::{RootFinder, StandardNewton};
    type V = Vector<<Scalar as Simd>::f64x4>;
    // x^2 - a on [1, 2]: lanes 1 and 3 have no root there.
    let a = V::new([2.0, 9.0, 3.0, -1.0]);
    let active = a.cmp_gt(V::ONE) & a.cmp_lt(V::splat(4.0));
    let (root, conv) = StandardNewton::new(V::splat(1e-14))
        .bounded(V::ONE, V::TWO)
        .solve::<Precision, _>(V::splat(1.5), active, |x: V| (x * x - a, x + x));
    assert!(conv.all());
    let root = root.into_array();
    for (lane, a) in [(0, 2.0f64), (2, 3.0)] {
        assert!((root[lane] - a.sqrt()).abs() <= 1e-13, "sqrt({a}) = {}", root[lane]);
    }
}
