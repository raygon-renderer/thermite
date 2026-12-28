//! `power::<K, M1>(w, shift)` on a complex: the modulus finishes on the real kernel, the
//! angle rides the reduced exponent's imaginary part.
//!
//! Every expectation is derived. A fixed base agrees with the shipped `exp` family. A
//! `shift` is an exact `2^-shift` on the modulus, so it commutes with the rotation bit
//! for bit. `M1` near zero is the series `z + z^2/2 + z^3/6`. `1 + z` with a negative
//! real part is a legitimate base (`(-2)^2 = 4`, `(-2)^(1/2) = i sqrt 2`, principal), and
//! `0^w` follows the real rules on the modulus.

use thermite::Vector;
use thermite::math::policy::policies::Precision;
use thermite::math::ExperimentalMathWithPolicy as _;
use thermite::math::base::{Base2, Base10, BaseE, Dynamic, Fixed, OnePlus};
use thermite::prelude::*;
use thermite_complex::Complex;

type V = Vector<f64>;
type C = Complex<V>;

fn c(re: f64, im: f64) -> C {
    Complex::new(V::splat(re), V::splat(im))
}

fn parts(z: C) -> (f64, f64) {
    (z.re.extract::<0>(), z.im.extract::<0>())
}

fn ulp(x: f64) -> f64 {
    let a = x.abs();
    f64::from_bits(a.to_bits() + 1) - a
}

/// `|got - want|` in ulps of `|want|`.
fn ulps(got: C, want: C) -> f64 {
    let (gr, gi) = parts(got);
    let (wr, wi) = parts(want);
    (gr - wr).hypot(gi - wi) / ulp(wr.hypot(wi))
}

const ZS: [(f64, f64); 6] = [
    (0.3, 0.7),
    (-2.0, 1.5),
    (10.0, -3.0),
    (1e-3, 2.0),
    (-40.0, 0.5),
    (300.0, 100.0),
];

#[test]
fn fixed_bases_agree_with_the_exp_family() {
    for &(x, y) in &ZS {
        let z = c(x, y);
        // (name, got, want, ln of the base)
        let rows = [
            (
                "exp",
                C::ZERO.power_p::<Precision, Fixed<BaseE>, false>(z, C::ZERO),
                z.exp_p::<Precision>(),
                1.0,
            ),
            (
                "exp2",
                C::ZERO.power_p::<Precision, Fixed<Base2>, false>(z, C::ZERO),
                z.exp2_p::<Precision>(),
                core::f64::consts::LN_2,
            ),
            (
                "exp10",
                C::ZERO.power_p::<Precision, Fixed<Base10>, false>(z * V::splat(0.5), C::ZERO),
                (z * V::splat(0.5)).exp10_p::<Precision>(),
                core::f64::consts::LN_10,
            ),
            (
                "exp_m1",
                C::ZERO.power_p::<Precision, Fixed<BaseE>, true>(z, C::ZERO),
                z.exp_m1_p::<Precision>(),
                1.0,
            ),
        ];
        for (name, got, want, ln_b) in rows {
            let (wr, wi) = parts(want);
            if !(wr.is_finite() && wi.is_finite()) {
                continue;
            }
            // A complex fixed base multiplies by `Log b` as one word before the real
            // reduction (the shipped `exp2`/`exp10` go through the real kernels' exact
            // per-base reductions above `Average`): two roundings per part, the constant's
            // and the product's, each at most `2^-53` relative and amplified by the part's
            // size, so `2 (|x| + |y|) ln b * 2^-53` relative. An ulp of the result is
            // between `2^-53` and `2^-52` of it, so that is up to `2 (|x| + |y|) ln b` ulps,
            // plus the few of the kernel. Base `e` has no such product.
            let (x, y) = if name == "exp10" { (x * 0.5, y * 0.5) } else { (x, y) };
            let budget = 4.0
                + if ln_b == 1.0 {
                    0.0
                } else {
                    2.0 * (x.abs() + y.abs()) * ln_b
                };
            let u = ulps(got, want);
            assert!(
                u <= budget,
                "{name}({x} + {y}i): {u:.2} ulp from the shipped {name}, budget {budget:.1}"
            );
        }
    }
}

#[test]
fn shift_is_an_exact_scale_on_the_modulus() {
    for &(x, y) in &ZS {
        for &(a, b) in &[(2.0_f64, 0.0_f64), (0.5, 3.0), (-1.5, -0.25)] {
            let z = c(x, y);
            let w = c(a, b);
            let plain = z.power_p::<Precision, Dynamic, false>(w, C::ZERO);
            let (pr, pi) = parts(plain);
            if !(pr.is_finite() && pi.is_finite()) || pr.hypot(pi) < 1e-300 {
                continue;
            }
            for s in [1.0, -2.0, 5.0] {
                let shifted = z.power_p::<Precision, Dynamic, false>(w, c(s, 0.0));
                let (sr, si) = parts(shifted);
                let scale = (-s).exp2();
                assert_eq!(
                    sr.to_bits(),
                    (pr * scale).to_bits(),
                    "Re power({x}+{y}i, {a}+{b}i, shift {s})"
                );
                assert_eq!(
                    si.to_bits(),
                    (pi * scale).to_bits(),
                    "Im power({x}+{y}i, {a}+{b}i, shift {s})"
                );
            }
        }
    }
}

#[test]
fn m1_near_zero_is_the_series() {
    for &(x, y) in &[(1e-8_f64, 1e-8_f64), (-3e-9, 2e-9), (1e-6, -1e-7), (0.0, 1e-9)] {
        let z = c(x, y);
        let got = C::ZERO.power_p::<Precision, Fixed<BaseE>, true>(z, C::ZERO);
        // e^z - 1 = z + z^2/2 + z^3/6 + ..., the fourth term below 1e-24 relative here.
        let z2 = z * z;
        let want = z + z2 * V::splat(0.5) + z2 * z * V::splat(1.0 / 6.0);
        let u = ulps(got, want);
        assert!(u <= 4.0, "expm1({x} + {y}i): {u:.2} ulp from the series");

        // `(2^z - 1)` the same way: `z ln2 + (z ln2)^2 / 2 + ...`
        let got = C::ZERO.power_p::<Precision, Fixed<Base2>, true>(z, C::ZERO);
        let t = z * V::LN_2;
        let t2 = t * t;
        let want = t + t2 * V::splat(0.5) + t2 * t * V::splat(1.0 / 6.0);
        let u = ulps(got, want);
        assert!(u <= 4.0, "exp2_m1({x} + {y}i): {u:.2} ulp from the series");
    }
}

#[test]
fn one_plus_takes_any_complex_base() {
    // (1 + z) with a negative real part is a base like any other over C.
    let m3 = c(-3.0, 0.0); // 1 + z = -2
    let (r, i) = parts(m3.power_p::<Precision, OnePlus, false>(c(2.0, 0.0), C::ZERO));
    assert!(
        (r - 4.0).abs() <= 4.0 * ulp(4.0) && i.abs() <= 4.0 * ulp(4.0),
        "(-2)^2 = {r} + {i}i"
    );

    let (r, i) = parts(m3.power_p::<Precision, OnePlus, false>(c(0.5, 0.0), C::ZERO));
    let s2 = core::f64::consts::SQRT_2;
    assert!(
        r.abs() <= 4.0 * ulp(s2) && (i - s2).abs() <= 4.0 * ulp(s2),
        "(-2)^0.5 = {r} + {i}i, want i sqrt 2"
    );

    // Away from the axis it agrees with the dynamic kind on `1 + z` (both single-word
    // in the angle, but the modulus of `1 + z` is formed from `z`'s low bits here, so
    // agreement is to a few ulp, not bit equality).
    for &(x, y) in &[(0.25_f64, 0.5_f64), (-0.5, 2.0), (3.0, -1.0)] {
        for &(a, b) in &[(3.0_f64, 1.0_f64), (-2.5, 0.5)] {
            let z = c(x, y);
            let w = c(a, b);
            let got = z.power_p::<Precision, OnePlus, false>(w, C::ZERO);
            let want = (C::ONE + z).power_p::<Precision, Dynamic, false>(w, C::ZERO);
            let u = ulps(got, want);
            assert!(
                u <= 8.0,
                "compound({x}+{y}i, {a}+{b}i): {u:.2} ulp from the dynamic form"
            );
        }
    }

    // The tiny-`z` case is the reason the kind exists: `(1 + 1e-17)^1e17 = e`.
    let (r, i) = parts(c(1e-17, 0.0).power_p::<Precision, OnePlus, false>(c(1e17, 0.0), C::ZERO));
    let e = core::f64::consts::E;
    assert!(
        (r - e).abs() <= 8.0 * ulp(e) && i == 0.0,
        "(1 + 1e-17)^1e17 = {r} + {i}i, want e"
    );
}

/// `logarithm` on a complex composes out of the complex arithmetic: a fixed base is
/// `Log z / ln b`, the dynamic kind `Log w / Log z`, both principal.
#[test]
fn logarithm_is_the_principal_log_scaled() {
    for &(x, y) in &ZS {
        let z = c(x, y);
        let ln = z.ln_p::<Precision>();
        let rows = [
            (
                "log2",
                C::ZERO.logarithm_p::<Precision, Fixed<Base2>, false>(z),
                ln * V::splat(core::f64::consts::LOG2_E),
            ),
            ("ln", C::ZERO.logarithm_p::<Precision, Fixed<BaseE>, false>(z), ln),
            (
                "log10",
                C::ZERO.logarithm_p::<Precision, Fixed<Base10>, false>(z),
                ln * V::splat(core::f64::consts::LOG10_E),
            ),
        ];
        for (name, got, want) in rows {
            let u = ulps(got, want);
            assert!(u <= 8.0, "{name}({x} + {y}i): {u:.2} ulp from the scaled principal log");
        }
        let w = c(1.5, -0.5);
        let got = z.logarithm_p::<Precision, Dynamic, false>(w);
        let want = w.ln_p::<Precision>() / ln;
        let u = ulps(got, want);
        assert!(u <= 8.0, "log_z(w) at z = {x} + {y}i: {u:.2} ulp from Log w / Log z");
    }
}

/// `i^i = e^(-pi/2)`: a zero real exponent is not `x^0` while the imaginary part rotates.
/// The packet-wide special path is the one that applies the real rule, hence the policy
/// that always takes it.
#[test]
fn an_imaginary_exponent_scales_the_modulus() {
    use thermite::math::policy::policies::HighPerformance;

    let want = c((-core::f64::consts::FRAC_PI_2).exp(), 0.0);
    let got = C::I.power_p::<HighPerformance, Dynamic, false>(C::I, C::ZERO);
    assert!(ulps(got, want) < 1e6, "{:?}", parts(got));
    let got = C::I.power_p::<Precision, Dynamic, false>(C::I, C::ZERO);
    assert!(ulps(got, want) <= 8.0, "{:?}", parts(got));
}

#[test]
fn zero_base_follows_the_modulus_rules() {
    let zero = c(0.0, 0.0);
    assert_eq!(
        parts(zero.power_p::<Precision, Dynamic, false>(c(2.0, 0.0), C::ZERO)),
        (0.0, 0.0),
        "0^2"
    );
    assert_eq!(
        parts(zero.power_p::<Precision, Dynamic, false>(c(0.0, 0.0), C::ZERO)),
        (1.0, 0.0),
        "0^0"
    );
    let (r, _) = parts(zero.power_p::<Precision, Dynamic, false>(c(-1.0, 0.0), C::ZERO));
    assert_eq!(r, f64::INFINITY, "0^-1");
}
