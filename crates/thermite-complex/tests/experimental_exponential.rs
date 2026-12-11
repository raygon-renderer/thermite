//! **Experimental.** The complex `exponential<B, SCALE, M1>`, for real and complex bases.
//!
//! Every expected value here is derived from the definition `b^z = exp(z Log b)` or from a
//! closed form that can be checked by hand, never read back from the kernel.

use thermite::Vector;
use thermite::math::policy::policies::Precision;
use thermite::math::specialized::SpecializedExperimentalMath;
use thermite::math::base::{Base2, Base10, BaseE};
use thermite::prelude::*;
use thermite_complex::Complex;
use thermite_complex::math::{BaseI, BaseNegOne};

type V = Vector<f64>;
type C = Complex<V>;

fn c(re: f64, im: f64) -> C {
    Complex {
        re: V::splat(re),
        im: V::splat(im),
    }
}

fn parts(z: C) -> (f64, f64) {
    (z.re.extract::<0>(), z.im.extract::<0>())
}

fn close(name: &str, got: (f64, f64), want: (f64, f64), tol: f64) {
    let scale = want.0.abs().max(want.1.abs()).max(1e-300);
    let err = ((got.0 - want.0).abs() + (got.1 - want.1).abs()) / scale;

    assert!(
        err < tol,
        "{name}: got {:e} + {:e}i, want {:e} + {:e}i (rel {err:.3e})",
        got.0,
        got.1,
        want.0,
        want.1
    );
}

/// A real base with a real argument must reproduce the ordinary real answer, with a zero
/// imaginary part. The closed forms are exact integers, so this needs no oracle.
#[test]
fn a_real_base_on_the_real_axis_is_the_ordinary_answer() {
    // 2^10 = 1024, 10^3 = 1000, e^0 = 1.
    close(
        "2^10",
        parts(c(10.0, 0.0).exponential::<Precision, Base2, 0, false>()),
        (1024.0, 0.0),
        1e-14,
    );
    close(
        "10^3",
        parts(c(3.0, 0.0).exponential::<Precision, Base10, 0, false>()),
        (1000.0, 0.0),
        1e-14,
    );
    close(
        "e^0",
        parts(c(0.0, 0.0).exponential::<Precision, BaseE, 0, false>()),
        (1.0, 0.0),
        1e-15,
    );
}

/// `e^(i pi)` is `-1`, and `e^(i pi/2)` is `i`. The two identities everyone can check.
#[test]
fn the_imaginary_axis_rotates() {
    close(
        "e^(i pi)",
        parts(c(0.0, core::f64::consts::PI).exponential::<Precision, BaseE, 0, false>()),
        (-1.0, 0.0),
        1e-15,
    );
    close(
        "e^(i pi/2)",
        parts(c(0.0, core::f64::consts::FRAC_PI_2).exponential::<Precision, BaseE, 0, false>()),
        (0.0, 1.0),
        1e-15,
    );

    // `2^(i x)` rotates at `x ln 2` radians, so a half turn takes `pi / ln 2`.
    let half_turn = core::f64::consts::PI / core::f64::consts::LN_2;
    close(
        "2^(i pi/ln2)",
        parts(c(0.0, half_turn).exponential::<Precision, Base2, 0, false>()),
        (-1.0, 0.0),
        1e-14,
    );
}

/// The general case, against `exp(z Log b)` evaluated independently in scalar `f64`.
#[test]
fn a_real_base_matches_the_definition() {
    for &(a, ci) in &[(1.0f64, 1.0f64), (-2.0, 0.5), (3.0, -4.0), (0.25, 10.0), (-30.0, 2.0)] {
        for &(name, ln_b) in &[
            ("e", 1.0f64),
            ("2", core::f64::consts::LN_2),
            ("10", core::f64::consts::LN_10),
        ] {
            // b^(a + ci) = b^a (cos(c ln b) + i sin(c ln b))
            let mag = (a * ln_b).exp();
            let theta = ci * ln_b;
            let want = (mag * theta.cos(), mag * theta.sin());

            let got = match name {
                "e" => parts(c(a, ci).exponential::<Precision, BaseE, 0, false>()),
                "2" => parts(c(a, ci).exponential::<Precision, Base2, 0, false>()),
                _ => parts(c(a, ci).exponential::<Precision, Base10, 0, false>()),
            };

            close(&format!("{name}^({a} + {ci}i)"), got, want, 1e-13);
        }
    }
}

/// Base `i`. `Log i` is `i pi/2`, so `i^z = exp(i pi z / 2)`.
///
/// `i^i = e^(-pi/2)`, a real number, is the one everybody knows. `i^2 = -1` and `i^3 = -i`
/// are exact and check the branch.
#[test]
fn base_i_is_reachable() {
    let e_neg_half_pi = (-core::f64::consts::FRAC_PI_2).exp();

    close(
        "i^i",
        parts(c(0.0, 1.0).exponential::<Precision, BaseI, 0, false>()),
        (e_neg_half_pi, 0.0),
        1e-14,
    );
    close(
        "i^2",
        parts(c(2.0, 0.0).exponential::<Precision, BaseI, 0, false>()),
        (-1.0, 0.0),
        1e-14,
    );
    close(
        "i^3",
        parts(c(3.0, 0.0).exponential::<Precision, BaseI, 0, false>()),
        (0.0, -1.0),
        1e-14,
    );
    close(
        "i^1",
        parts(c(1.0, 0.0).exponential::<Precision, BaseI, 0, false>()),
        (0.0, 1.0),
        1e-14,
    );
}

/// Base `-1`, the representative negative real base. `(-1)^0.5` is `i` and `(-1)^2` is `1`,
/// and both are NaN through every other entry point in the workspace.
#[test]
fn a_negative_real_base_is_reachable() {
    close(
        "(-1)^0.5",
        parts(c(0.5, 0.0).exponential::<Precision, BaseNegOne, 0, false>()),
        (0.0, 1.0),
        1e-14,
    );
    close(
        "(-1)^2",
        parts(c(2.0, 0.0).exponential::<Precision, BaseNegOne, 0, false>()),
        (1.0, 0.0),
        1e-14,
    );
    close(
        "(-1)^1",
        parts(c(1.0, 0.0).exponential::<Precision, BaseNegOne, 0, false>()),
        (-1.0, 0.0),
        1e-14,
    );

    // The real `powf` cannot do this at all. It is the capability the complex base adds.
    assert!(V::splat(-1.0).powf(V::splat(0.5)).extract::<0>().is_nan());
}

/// The scale axis is an exact power of two on both components.
#[test]
fn the_scale_axis_carries_through_both_components() {
    for &(a, ci) in &[(1.0f64, 1.0f64), (-3.0, 2.0), (5.0, -0.5)] {
        let plain = parts(c(a, ci).exponential::<Precision, BaseE, 0, false>());
        let scaled = parts(c(a, ci).exponential::<Precision, BaseE, 8, false>());

        close(
            &format!("e^({a}+{ci}i) scaled"),
            (scaled.0 * 256.0, scaled.1 * 256.0),
            plain,
            1e-15,
        );
    }
}

/// The `M1` form near the origin, where the naive spelling cancels twice: once because
/// `e^a -> 1` and once because `cos c -> 1`.
///
/// For tiny `z`, `e^z - 1` is `z + z^2/2 + ...`, so the leading behaviour is `z` itself. That
/// is the reference: a form that cancels returns something far from `z`.
#[test]
fn the_m1_form_survives_the_origin() {
    for &(a, ci) in &[(1e-9f64, 1e-9f64), (1e-7, -1e-7), (-1e-8, 3e-8)] {
        let got = parts(c(a, ci).exponential::<Precision, BaseE, 0, true>());

        // z + z^2/2, with z^2 = (a^2 - c^2) + 2ac i.
        let want = (a + 0.5 * (a * a - ci * ci), ci + 0.5 * (2.0 * a * ci));

        close(&format!("expm1({a}+{ci}i)"), got, want, 1e-7);
    }

    // And at a moderate argument it must still agree with the definition.
    let (a, ci) = (0.5f64, 0.25f64);
    let mag = a.exp();
    let want = (mag * ci.cos() - 1.0, mag * ci.sin());

    close(
        "expm1(0.5 + 0.25i)",
        parts(c(a, ci).exponential::<Precision, BaseE, 0, true>()),
        want,
        1e-13,
    );
}

/// `M1` and the scale together, on the complex path.
#[test]
fn the_m1_and_scale_axes_compose_on_complex() {
    for &(a, ci) in &[(1e-9f64, 1e-9f64), (0.5, 0.25), (-2.0, 1.0)] {
        let plain = parts(c(a, ci).exponential::<Precision, BaseE, 0, true>());
        let scaled = parts(c(a, ci).exponential::<Precision, BaseE, 8, true>());

        close(
            &format!("expm1({a}+{ci}i) scaled"),
            (scaled.0 * 256.0, scaled.1 * 256.0),
            plain,
            1e-14,
        );
    }
}
