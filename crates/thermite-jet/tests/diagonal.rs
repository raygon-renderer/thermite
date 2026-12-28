//! The vector and math surfaces of `DiagonalJet`.
//!
//! The headline case is the same as `TaylorJet`'s: an UNMODIFIED generic kernel,
//! written once over `V: FloatVector + TranscendentalMath`, computes its own
//! pure derivatives along every axis when instantiated at
//! `DiagonalJet<Vector<R>, K, N>`.
//!
//! The strongest check available is per-column equivalence with `TaylorJet`: a
//! `DiagonalJet` column IS a univariate jet, so column `i` of any expression
//! must equal the `TaylorJet` of that expression with every other variable held
//! constant. Most of this file is that comparison.

use thermite::math::TranscendentalMath;
use thermite::prelude::*;
use thermite_jet::{DiagonalJet, TaylorJet};

type S = Vector<f64>;

/// Derivative orders tracked. A column is therefore a `TaylorJet` of `K + 1`
/// coefficients.
const K: usize = 4;
const CC: usize = K + 1;
/// Independent variables.
const N: usize = 3;

type D = DiagonalJet<S, K, N>;
type T = TaylorJet<S, CC>;

// =====================================================================================
// The generic kernels. No concrete vector type, lane count or element appears here.
// =====================================================================================

/// `exp(-x^2) * (1 + x)`: a product of a transcendental and a polynomial.
fn gaussian_tilt<V: FloatVector + TranscendentalMath>(x: V) -> V {
    (-(x * x)).exp() * (V::ONE + x)
}

/// `sqrt(1 + x^2) / (2 + sin(x))`, exercising sqrt, division and the paired
/// sin/cos recurrence in one expression.
fn mixed<V: FloatVector + TranscendentalMath>(x: V) -> V {
    (V::ONE + x * x).sqrt() / (V::TWO + x.sin())
}

/// `ln(1 + x^2) + atan(x)`.
fn log_atan<V: FloatVector + TranscendentalMath>(x: V) -> V {
    (V::ONE + x * x).ln() + x.atan()
}

/// A separable multivariate kernel: the sum of a univariate function of each
/// axis. Its pure derivatives are exactly the univariate ones, and it has no
/// mixed partials at all, so a diagonal jet loses nothing.
fn separable<V: FloatVector + TranscendentalMath>(xs: [V; N]) -> V {
    let mut acc = V::ZERO;
    for (i, &x) in xs.iter().enumerate() {
        acc += match i {
            0 => x.exp(),
            1 => x.sin(),
            _ => (V::ONE + x).ln(),
        };
    }
    acc
}

// =====================================================================================
// Helpers
// =====================================================================================

#[track_caller]
fn close(got: f64, want: f64, what: &str) {
    let tol = 1e-12 * want.abs().max(1.0);
    assert!((got - want).abs() <= tol, "{what}: {got} != {want}");
}

fn dvar(x: f64, i: usize) -> D {
    D::variable(S::splat(x), i)
}

fn dconst(x: f64) -> D {
    D::constant(S::splat(x))
}

/// The normalized coefficient `c_k` of column `i`, out of lane 0.
fn dcoeff(j: D, k: usize, i: usize) -> f64 {
    j.coefficient(k, i).extract::<0>()
}

fn tcoeff(j: T, k: usize) -> f64 {
    j.coefficient(k).extract::<0>()
}

/// Asserts that column `i` of `d` equals the univariate jet `t`, coefficient by
/// coefficient.
#[track_caller]
fn column_matches(d: D, i: usize, t: T, what: &str) {
    for k in 0..=K {
        close(
            dcoeff(d, k, i),
            tcoeff(t, k),
            &format!("{what}: column {i} coefficient {k}"),
        );
    }
}

// =====================================================================================
// The headline test: one kernel, two instantiations
// =====================================================================================

#[test]
fn same_kernel_at_vector_and_at_diagonal_jet() {
    let x = 0.75_f64;

    // Plain vector instantiation: value only.
    let plain = gaussian_tilt(S::splat(x)).extract::<0>();

    // Diagonal-jet instantiation of the SAME function, seeded on axis 1.
    let j = gaussian_tilt(dvar(x, 1));

    close(dcoeff(j, 0, 1), plain, "primal agrees with the plain run");

    // f  = e^{-x^2}(1 + x)
    // f' = e^{-x^2}(1 - 2x - 2x^2)
    let e = (-(x * x)).exp();
    close(j.value.extract::<0>(), e * (1.0 + x), "value");
    close(j.deriv[0][1].extract::<0>(), e * (1.0 - 2.0 * x - 2.0 * x * x), "df/dx");

    // The axes that were never seeded stay flat.
    for i in [0, 2] {
        for k in 1..=K {
            close(dcoeff(j, k, i), 0.0, &format!("unseeded axis {i} order {k}"));
        }
    }
}

#[test]
fn separable_kernel_gives_the_right_derivative_per_axis() {
    let xs = [0.4_f64, 1.1, 0.6];

    // Seed all three axes at once and run the multivariate kernel through the
    // diagonal jet.
    let seeded: [D; N] = [dvar(xs[0], 0), dvar(xs[1], 1), dvar(xs[2], 2)];
    let j = separable(seeded);

    // Reference: the same kernel at a plain vector for the value, and a
    // univariate TaylorJet per axis for the derivatives.
    let plain = separable([S::splat(xs[0]), S::splat(xs[1]), S::splat(xs[2])]).extract::<0>();
    close(j.value.extract::<0>(), plain, "value");

    for i in 0..N {
        // Hold the other axes constant and seed only axis i, univariately.
        let mut args = [
            T::constant(S::splat(xs[0])),
            T::constant(S::splat(xs[1])),
            T::constant(S::splat(xs[2])),
        ];
        args[i] = T::variable(S::splat(xs[i]));
        let t = separable(args);
        column_matches(j, i, t, "separable");
    }
}

// =====================================================================================
// Per-column equivalence with TaylorJet, the strongest available check
// =====================================================================================

/// Runs a univariate kernel over a diagonal jet seeded on `axis` and over the
/// equivalent `TaylorJet`, and asserts every coefficient of that column agrees.
#[track_caller]
fn check_univariate(name: &str, x: f64, axis: usize, d: D, t: T) {
    column_matches(d, axis, t, name);

    // ...and the axes that were not seeded carry a constant jet: the primal
    // shared with every other column, and zero derivatives.
    for i in 0..N {
        if i == axis {
            continue;
        }
        close(
            dcoeff(d, 0, i),
            tcoeff(t, 0),
            &format!("{name} at x={x}: shared primal"),
        );
        for k in 1..=K {
            close(
                dcoeff(d, k, i),
                0.0,
                &format!("{name} at x={x}: flat axis {i} order {k}"),
            );
        }
    }
}

#[test]
fn columns_match_taylor_for_transcendental_expressions() {
    for &x in &[0.25_f64, 0.75, 1.5, 2.5] {
        for axis in 0..N {
            check_univariate(
                "gaussian_tilt",
                x,
                axis,
                gaussian_tilt(dvar(x, axis)),
                gaussian_tilt(T::variable(S::splat(x))),
            );
            check_univariate("mixed", x, axis, mixed(dvar(x, axis)), mixed(T::variable(S::splat(x))));
            check_univariate(
                "log_atan",
                x,
                axis,
                log_atan(dvar(x, axis)),
                log_atan(T::variable(S::splat(x))),
            );
        }
    }
}

/// A sweep over the whole transcendental surface, one function at a time.
#[test]
fn columns_match_taylor_across_the_transcendental_surface() {
    macro_rules! sweep {
        ($($name:literal, $x:expr, |$v:ident| $body:expr;)*) => {$({
            let x: f64 = $x;
            for axis in 0..N {
                let d = { let $v = dvar(x, axis); $body };
                let t = { let $v = T::variable(S::splat(x)); $body };
                check_univariate($name, x, axis, d, t);
            }
        })*};
    }

    sweep! {
        "exp",    0.7,  |v| v.exp();
        "exp2",   0.7,  |v| v.exp2();
        "exp10",  0.4,  |v| v.exp10();
        "exp_m1", 0.3,  |v| v.exp_m1();
        "ln",     1.7,  |v| v.ln();
        "ln_1p",  0.6,  |v| v.ln_1p();
        "log2",   1.9,  |v| v.log2();
        "log10",  2.3,  |v| v.log10();
        "sin",    0.9,  |v| v.sin();
        "cos",    0.9,  |v| v.cos();
        "tan",    0.5,  |v| v.tan();
        "asin",   0.4,  |v| v.asin();
        "acos",   0.4,  |v| v.acos();
        "atan",   0.8,  |v| v.atan();
        "sinh",   0.6,  |v| v.sinh();
        "cosh",   0.6,  |v| v.cosh();
        "tanh",   0.6,  |v| v.tanh();
        "asinh",  0.6,  |v| v.asinh();
        "acosh",  1.8,  |v| v.acosh();
        "atanh",  0.35, |v| v.atanh();
        "cbrt",   2.2,  |v| v.cbrt();
        "sqrt",   2.2,  |v| v.sqrt();
        "rcp",    1.4,  |v| v.rcp();
        "rsqrt",  1.4,  |v| v.rsqrt();
        "sinhc",  1.6,  |v| v.sinhc();
        "atanhc", 0.7,  |v| v.atanhc();
    }
}

#[test]
fn columns_match_taylor_for_binary_functions() {
    let (x, y) = (1.3_f64, 0.7_f64);

    for axis in 0..N {
        // powf: seeded base, constant exponent.
        let d = dvar(x, axis).powf(dconst(y));
        let t = T::variable(S::splat(x)).powf(T::constant(S::splat(y)));
        check_univariate("powf base", x, axis, d, t);

        // powf at a zero base, where the logarithm form has no derivative: x^2 is 0, 0, 2.
        let d = dvar(0.0, axis).powf(dconst(2.0));
        let t = T::variable(S::splat(0.0)).powf(T::constant(S::splat(2.0)));
        check_univariate("powf zero base", 0.0, axis, d, t);
        assert_eq!(d.coefficient(1, axis).extract::<0>(), 0.0);
        assert_eq!(d.coefficient(2, axis).extract::<0>(), 1.0);

        // powf: constant base, seeded exponent.
        let d = dconst(x).powf(dvar(y, axis));
        let t = T::constant(S::splat(x)).powf(T::variable(S::splat(y)));
        check_univariate("powf exponent", y, axis, d, t);

        // atan2: both arguments depending on the same seeded variable, so the
        // integrate-the-derivative path is genuinely exercised.
        let dv = dvar(x, axis);
        let tv = T::variable(S::splat(x));
        check_univariate(
            "atan2",
            x,
            axis,
            (dv * dv).atan2(dv + dconst(1.0)),
            (tv * tv).atan2(tv + T::constant(S::splat(1.0))),
        );

        // Remainder, whose quotient is locally constant.
        check_univariate(
            "rem",
            x,
            axis,
            (dv * dconst(3.0)) % dconst(y),
            (tv * T::constant(S::splat(3.0))) % T::constant(S::splat(y)),
        );

        // hypot, mul_add and mix, from the shared trait surface.
        check_univariate(
            "hypot",
            x,
            axis,
            dv.hypot(dconst(y)),
            tv.hypot(T::constant(S::splat(y))),
        );
        check_univariate(
            "mul_add",
            x,
            axis,
            dv.mul_add(dv + dconst(1.0), dv * dconst(2.0)),
            tv.mul_add(tv + T::constant(S::splat(1.0)), tv * T::constant(S::splat(2.0))),
        );
        check_univariate(
            "mix",
            x,
            axis,
            (dv * dconst(0.25)).mix(dconst(1.0), dv * dv),
            (tv * T::constant(S::splat(0.25))).mix(T::constant(S::splat(1.0)), tv * tv),
        );
    }
}

#[test]
fn several_axes_seeded_at_once_still_match_column_by_column() {
    // Each axis gets its own value, and a single expression touches all of them.
    // Because the expression is a sum of univariate terms plus one product of
    // terms from different axes, every PURE derivative is still recoverable and
    // must match the univariate jet with the other axes frozen.
    let xs = [0.5_f64, 1.2, 0.9];

    let f_d = {
        let a = dvar(xs[0], 0);
        let b = dvar(xs[1], 1);
        let c = dvar(xs[2], 2);
        a.exp() + b * b * b + c.sin() * dconst(2.0)
    };

    for i in 0..N {
        let mut cols = [
            T::constant(S::splat(xs[0])),
            T::constant(S::splat(xs[1])),
            T::constant(S::splat(xs[2])),
        ];
        cols[i] = T::variable(S::splat(xs[i]));
        let f_t = cols[0].exp() + cols[1] * cols[1] * cols[1] + cols[2].sin() * T::constant(S::splat(2.0));
        column_matches(f_d, i, f_t, "multi-axis");
    }
}

// =====================================================================================
// The mixed-partial boundary still holds
// =====================================================================================

#[test]
fn mixed_partials_are_still_discarded() {
    let x = dvar(2.0, 0);
    let y = dvar(5.0, 1);
    let f = x * y;

    close(f.value.extract::<0>(), 10.0, "f = xy");
    close(f.deriv[0][0].extract::<0>(), 5.0, "df/dx = y");
    close(f.deriv[0][1].extract::<0>(), 2.0, "df/dy = x");

    // The pure second derivatives of x*y really are zero. d2f/dxdy = 1 has
    // nowhere to live and is simply absent. This is the documented design.
    for i in 0..N {
        for k in 2..=K {
            close(dcoeff(f, k, i), 0.0, &format!("pure order {k} on axis {i}"));
        }
    }
    // ...and the third axis, never seeded, is flat throughout.
    for k in 1..=K {
        close(dcoeff(f, k, 2), 0.0, &format!("unseeded axis order {k}"));
    }
}

// =====================================================================================
// Whole-jet lane ops, and the piecewise-constant family
// =====================================================================================

#[test]
fn select_min_max_carry_whole_jets() {
    let a = dvar(1.0, 0) * dvar(1.0, 0) * dvar(1.0, 0); // x^3 at x = 1 => c = [1, 3, 3, 1, 0]
    let b = dvar(4.0, 1) * dvar(4.0, 1); // y^2 at y = 4 => primal 16

    // min/max are keyed on the PRIMAL and move the whole table.
    let lo = a.min(b);
    let hi = a.max(b);
    for k in 0..=K {
        for i in 0..N {
            close(dcoeff(lo, k, i), dcoeff(a, k, i), &format!("min took a: k={k} i={i}"));
            close(dcoeff(hi, k, i), dcoeff(b, k, i), &format!("max took b: k={k} i={i}"));
        }
    }

    // select likewise: never a componentwise blend of two different jets.
    let take_a = a.value.cmp_lt(b.value);
    let picked = take_a.select(a, b);
    for k in 0..=K {
        for i in 0..N {
            close(dcoeff(picked, k, i), dcoeff(a, k, i), &format!("select: k={k} i={i}"));
        }
    }

    // clamp, on the same principle.
    let clamped = b.clamp(dconst(0.0), a);
    for k in 0..=K {
        for i in 0..N {
            close(dcoeff(clamped, k, i), dcoeff(a, k, i), &format!("clamp: k={k} i={i}"));
        }
    }
}

#[test]
fn piecewise_constant_ops_collapse_the_whole_table() {
    let x = dvar(2.7, 0) * dvar(2.7, 0); // x^2 at 2.7 => 7.29, with live derivatives

    for (name, j, want) in [
        ("floor", x.floor(), 7.0),
        ("ceil", x.ceil(), 8.0),
        ("round", x.round(), 7.0),
        ("trunc", x.trunc(), 7.0),
        ("signum", x.signum(), 1.0),
    ] {
        close(j.value.extract::<0>(), want, name);
        for k in 1..=K {
            for i in 0..N {
                close(dcoeff(j, k, i), 0.0, &format!("{name}: k={k} i={i}"));
            }
        }
    }
}

#[test]
fn fract_passes_the_derivative_table_through() {
    let x = dvar(2.7, 0) * dvar(2.7, 0);
    let f = x.fract();

    close(f.value.extract::<0>(), 7.29_f64.fract(), "fract primal");
    for k in 1..=K {
        for i in 0..N {
            close(
                dcoeff(f, k, i),
                dcoeff(x, k, i),
                &format!("fract passthrough k={k} i={i}"),
            );
        }
    }
}

#[test]
fn abs_negates_the_entire_table() {
    // -x^3 at x = 1.5 has a negative primal, so abs must flip every slot.
    let x = dvar(1.5, 2);
    let f = -(x * x * x);
    let a = f.abs();

    assert!(f.value.extract::<0>() < 0.0);
    for k in 0..=K {
        for i in 0..N {
            close(dcoeff(a, k, i), -dcoeff(f, k, i), &format!("abs k={k} i={i}"));
        }
    }

    // A positive primal leaves the jet untouched.
    let g = x * x * x;
    let b = g.abs();
    for k in 0..=K {
        for i in 0..N {
            close(dcoeff(b, k, i), dcoeff(g, k, i), &format!("abs positive k={k} i={i}"));
        }
    }
}

#[test]
fn predicates_and_comparisons_read_the_primal_only() {
    let a = dvar(1.0, 0); // primal 1, derivative 1
    let b = dconst(2.0); // primal 2, flat

    assert!(a.cmp_lt(b).all());
    assert!(b.cmp_gt(a).all());
    assert!(a.cmp_eq(dvar(1.0, 1)).all(), "equal primals, different derivatives");
    assert!(a.is_finite().all());
    assert!(!a.is_nan().any());
    assert!(a.is_positive().all());
}

#[test]
fn next_up_down_step_only_the_primal() {
    let x = dvar(1.5, 0) * dvar(1.5, 0);
    let up = x.next_up();

    assert_ne!(up.value.extract::<0>(), x.value.extract::<0>());
    close(
        up.value.extract::<0>(),
        x.value.extract::<0>().next_up(),
        "next_up primal",
    );
    for k in 1..=K {
        for i in 0..N {
            close(dcoeff(up, k, i), dcoeff(x, k, i), &format!("next_up k={k} i={i}"));
        }
    }
}

// =====================================================================================
// Exactness promises
// =====================================================================================

#[test]
fn approx_reciprocal_flags_are_false() {
    const _: () = assert!(!<D as FloatVector>::HAS_APPROX_RCP);
    const _: () = assert!(!<D as FloatVector>::HAS_APPROX_RSQRT);

    // ...and the promise is kept: rcp inverts exactly, column by column.
    let x = dvar(1.7, 0) + dconst(0.3);
    let r = x.rcp();
    let one = x * r;
    close(one.value.extract::<0>(), 1.0, "x * (1/x) primal");
    for k in 1..=K {
        for i in 0..N {
            close(dcoeff(one, k, i), 0.0, &format!("x * (1/x) k={k} i={i}"));
        }
    }
}

#[test]
fn has_native_fma_forwards_the_inner_flag() {
    use thermite::vector::ops::MulAddExt;
    assert_eq!(
        <D as MulAddExt<D, D>>::HAS_NATIVE_FMA,
        <S as MulAddExt<S, S>>::HAS_NATIVE_FMA
    );
}

#[test]
fn mul_add_primal_is_a_single_fused_fma() {
    // The addend is folded into the convolution accumulator seed, so at k = 0
    // the sum has exactly one term and the primal is bit-identical to the inner
    // type's own fused multiply-add.
    let (a, b, c) = (0.1_f64, 0.2_f64, 0.3_f64);
    let j = dvar(a, 0).mul_add(dvar(b, 1), dvar(c, 2));

    let want = S::splat(a).mul_add(S::splat(b), S::splat(c)).extract::<0>();
    assert_eq!(j.value.extract::<0>(), want, "primal must be a genuine FMA");

    // The derivatives are still the product rule per axis: d/da = b, d/db = a,
    // d/dc = 1.
    close(j.deriv[0][0].extract::<0>(), b, "d/da");
    close(j.deriv[0][1].extract::<0>(), a, "d/db");
    close(j.deriv[0][2].extract::<0>(), 1.0, "d/dc");
}

// =====================================================================================
// sinc: the removable singularity, at and near the origin
// =====================================================================================

#[test]
fn sinc_matches_taylor_at_and_near_the_origin() {
    // TaylorJet's sinc is verified against 60-digit references in tests/math.rs,
    // so it is a legitimate oracle here.
    for &x in &[0.0_f64, 1e-8, 1e-4, 0.1, 0.5, 0.9, 1.5, 3.0] {
        for axis in 0..N {
            let d = dvar(x, axis).sinc();
            let t = T::variable(S::splat(x)).sinc();
            for k in 0..=K {
                let (got, want) = (dcoeff(d, k, axis), tcoeff(t, k));
                assert!(
                    (got - want).abs() <= 1e-13 * want.abs().max(1.0),
                    "sinc at x={x:e} axis={axis} coefficient {k}: {got} != {want}"
                );
            }
        }
    }

    // At the origin the value is exactly 1 and the odd derivatives vanish.
    let z = dvar(0.0, 0).sinc();
    close(z.value.extract::<0>(), 1.0, "sinc(0)");
    close(dcoeff(z, 1, 0), 0.0, "sinc'(0)");
    // c_2 = f''(0)/2! = -1/6 / ... : sinc(x) = 1 - x^2/6 + x^4/120, so c_2 = -1/6.
    close(dcoeff(z, 2, 0), -1.0 / 6.0, "sinc c_2 at 0");
    close(dcoeff(z, 3, 0), 0.0, "sinc c_3 at 0");
    close(dcoeff(z, 4, 0), 1.0 / 120.0, "sinc c_4 at 0");
}

#[test]
fn sinhc_matches_taylor_at_and_near_the_origin() {
    for &x in &[0.0_f64, 1e-8, 1e-4, 0.3, 0.9, 2.0] {
        let d = dvar(x, 1).sinhc();
        let t = T::variable(S::splat(x)).sinhc();
        for k in 0..=K {
            let (got, want) = (dcoeff(d, k, 1), tcoeff(t, k));
            assert!(
                (got - want).abs() <= 1e-13 * want.abs().max(1.0),
                "sinhc at x={x:e} coefficient {k}: {got} != {want}"
            );
        }
    }
}

#[test]
fn atanhc_matches_taylor_at_and_near_the_origin() {
    for &x in &[0.0_f64, 1e-8, 1e-4, 0.2, 0.45, 0.7] {
        let d = dvar(x, 2).atanhc();
        let t = T::variable(S::splat(x)).atanhc();
        for k in 0..=K {
            let (got, want) = (dcoeff(d, k, 2), tcoeff(t, k));
            assert!(
                (got - want).abs() <= 1e-13 * want.abs().max(1.0),
                "atanhc at x={x:e} coefficient {k}: {got} != {want}"
            );
        }
    }
}

// =====================================================================================
// Lane agnosticism: one lane vs native width
// =====================================================================================

#[test]
fn lanes_agree_with_the_one_lane_backend() {
    let seeds: &[f64] = &[
        0.25, 0.75, 1.25, 1.75, 2.25, 2.75, 3.25, 3.75, 4.25, 4.75, 5.25, 5.75, 6.25, 6.75, 7.25, 7.75,
    ];

    // One-lane reference: run the kernel once per seed, on every axis.
    let reference: Vec<[[f64; CC]; N]> = seeds
        .iter()
        .map(|&x| {
            let mut cols = [[0.0; CC]; N];
            for (axis, col) in cols.iter_mut().enumerate() {
                let out = mixed(dvar(x, axis));
                for (k, slot) in col.iter_mut().enumerate() {
                    *slot = dcoeff(out, k, axis);
                }
            }
            cols
        })
        .collect();

    // Native-width run: every lane carries an independent jet through the SAME
    // kernel, on all N axes at once.
    let (lanes, wide) = thermite::dispatch_dyn!(for<B> |seeds: &[f64]| -> (usize, Vec<[[f64; CC]; N]>) {
        let mut primal = f64xN::ZERO;
        for (i, &x) in seeds.iter().enumerate().take(f64xN::lanes()) {
            primal = primal.insertv(i, x);
        }

        let mut outs = [DiagonalJet::<f64xN, K, N>::ZERO; N];
        for (axis, out) in outs.iter_mut().enumerate() {
            *out = mixed(DiagonalJet::<f64xN, K, N>::variable(primal, axis));
        }

        let mut rows = Vec::new();
        for lane in 0..f64xN::lanes() {
            let mut cols = [[0.0; CC]; N];
            for (axis, col) in cols.iter_mut().enumerate() {
                let jet = outs[axis].extractv(lane);
                for (k, slot) in col.iter_mut().enumerate() {
                    *slot = jet.coefficient(k, axis);
                }
            }
            rows.push(cols);
        }
        (f64xN::lanes(), rows)
    });

    assert_eq!(wide.len(), lanes);
    for (lane, cols) in wide.iter().enumerate() {
        for (axis, col) in cols.iter().enumerate() {
            for (k, &got) in col.iter().enumerate() {
                close(got, reference[lane][axis][k], &format!("lane {lane} axis {axis} k {k}"));
            }
        }
    }
}

#[test]
fn scalar_element_and_one_lane_vector_agree() {
    // The same expression at DiagonalJet<f64, ..> (element storage) and at
    // DiagonalJet<Vector<f64>, ..> (one-lane vector storage).
    let x = 1.4_f64;
    let ev = DiagonalJet::<f64, K, N>::variable(x, 1);
    let es = ev * ev * ev + DiagonalJet::<f64, K, N>::constant(2.0);

    let vv = dvar(x, 1);
    let vs = vv * vv * vv + dconst(2.0);

    for k in 0..=K {
        for i in 0..N {
            close(dcoeff(vs, k, i), es.coefficient(k, i), &format!("k={k} i={i}"));
        }
    }
}

// =====================================================================================
// Lane movement carries whole jets
// =====================================================================================

#[test]
fn load_store_round_trips() {
    let mut buf = [DiagonalJet::<f64, K, N>::ZERO; 1];
    let src = {
        let v = DiagonalJet::<f64, K, N>::variable(1.7, 0);
        v * v * v
    };
    buf[0] = src;

    let loaded = unsafe { DiagonalJet::<S, K, N>::load_unaligned(buf.as_ptr()) };
    let back = loaded.extractv(0);

    for k in 0..=K {
        for i in 0..N {
            close(back.coefficient(k, i), src.coefficient(k, i), &format!("k={k} i={i}"));
        }
    }

    let mut out = [DiagonalJet::<f64, K, N>::ZERO; 1];
    unsafe { loaded.store_unaligned(out.as_mut_ptr()) };
    for k in 0..=K {
        for i in 0..N {
            close(
                out[0].coefficient(k, i),
                src.coefficient(k, i),
                &format!("store k={k} i={i}"),
            );
        }
    }
}

#[test]
fn splat_of_a_jet_element_preserves_every_coefficient() {
    let e = {
        let v = DiagonalJet::<f64, K, N>::variable(2.5, 2);
        v * v
    };
    let splatted = D::splat(e);
    let back = splatted.extractv(0);

    for k in 0..=K {
        for i in 0..N {
            close(back.coefficient(k, i), e.coefficient(k, i), &format!("k={k} i={i}"));
        }
    }
}

#[test]
fn constants_are_flat_jets() {
    for (name, j) in [
        ("ZERO", <D as NumericVector>::ZERO),
        ("ONE", <D as NumericVector>::ONE),
        ("HALF", <D as FloatVector>::HALF),
        ("PI", <D as thermite::math::FloatConsts>::PI),
    ] {
        for k in 1..=K {
            for i in 0..N {
                close(dcoeff(j, k, i), 0.0, &format!("{name}: k={k} i={i}"));
            }
        }
    }

    close(<D as NumericVector>::ONE.value.extract::<0>(), 1.0, "ONE primal");
    close(
        <D as thermite::math::FloatConsts>::PI.value.extract::<0>(),
        core::f64::consts::PI,
        "PI primal",
    );
}

/// `is_finite`, `is_infinite` and `is_nan` partition, by the value unless any part is NaN.
#[test]
fn classification_partitions() {
    let (inf, nan) = (f64::INFINITY, f64::NAN);
    for (value, d, want) in [
        (1.0, inf, (true, false, false)),
        (1.0, nan, (false, false, true)),
        (inf, nan, (false, false, true)),
        (inf, 1.0, (false, true, false)),
        (1.0, 1.0, (true, false, false)),
    ] {
        let mut deriv = [[S::ZERO; N]; K];
        deriv[K - 1][N - 1] = S::splat(d);
        let j = D::new(S::splat(value), deriv);
        let got = (j.is_finite().all(), j.is_infinite().all(), j.is_nan().all());
        assert_eq!(got, want, "value {value}, deriv {d}");
    }
}
