//! `power::<K, M1>(y, shift)` on a dual: the value is the real kernel's, bit for bit,
//! and the derivatives are the textbook ones.
//!
//! Every expected derivative is derived, never read off the code:
//! `d/dx x^y = y x^(y-1)`, `d/dy x^y = x^y ln x`, `d/dx (1+x)^n = n (1+x)^(n-1)`,
//! `d/dn (1+x)^n = (1+x)^n ln(1+x)`, `d/dy b^y = b^y ln b`. A `2^-shift` scale and a
//! `- 1` leave every derivative alone except by the same scale.

use thermite::Vector;
use thermite::math::policy::policies::Precision;
use thermite::math::ExperimentalMathWithPolicy as _;
use thermite::math::base::{Base10, Base2, BaseE, Dynamic, Fixed, OnePlus};
use thermite::prelude::*;
use thermite_dual::Dual;

type V = Vector<f64>;
/// Value plus two partials: `d/dx` (or `d/dy` for a fixed base) and `d/dy`.
type D = Dual<V, 2>;

fn rel(got: f64, want: f64) -> f64 {
    let scale = want.abs().max(f64::MIN_POSITIVE);
    (got - want).abs() / scale
}

/// `x` seeded as variable 0, `y` as variable 1.
fn seeds(x: f64, y: f64) -> (D, D) {
    (D::variable(V::splat(x), 0), D::variable(V::splat(y), 1))
}

fn parts(d: D) -> (f64, f64, f64) {
    (d.re.extract::<0>(), d.dual[0].extract::<0>(), d.dual[1].extract::<0>())
}

const SHIFTS: [f64; 3] = [0.0, 1.0, -3.0];

#[test]
fn dynamic_base_value_and_gradient() {
    for &(x, y) in &[(2.5_f64, 3.0_f64), (0.3, -1.7), (10.0, 0.5), (1.0 + 1e-9, 1e6), (7.0, 0.0)] {
        for &s in &SHIFTS {
            let scale = (-s).exp2();
            let (dx, dy) = seeds(x, y);
            let shift = D::constant(V::splat(s));

            let got = dx.power_p::<Precision, Dynamic, false>(dy, shift);
            let (v, gx, gy) = parts(got);

            // The value is the real kernel's, bit for bit.
            let real = V::splat(x).power_p::<Precision, Dynamic, false>(V::splat(y), V::splat(s)).extract::<0>();
            assert_eq!(v.to_bits(), real.to_bits(), "power({x}, {y}, {s}) value");

            let want = x.powf(y) * scale;
            assert!(rel(gx, y * x.powf(y - 1.0) * scale) < 1e-12, "d/dx power({x}, {y}, {s}) = {gx:e}");
            assert!(rel(gy, want * x.ln()) < 1e-12, "d/dy power({x}, {y}, {s}) = {gy:e}");

            // `M1`: `(x^y - 1) 2^-shift`, same derivatives.
            let got = dx.power_p::<Precision, Dynamic, true>(dy, shift);
            let (v, gx, gy) = parts(got);
            let real = V::splat(x).power_p::<Precision, Dynamic, true>(V::splat(y), V::splat(s)).extract::<0>();
            assert_eq!(v.to_bits(), real.to_bits(), "power_m1({x}, {y}, {s}) value");
            assert!(rel(gx, y * x.powf(y - 1.0) * scale) < 1e-12, "d/dx power_m1({x}, {y}, {s}) = {gx:e}");
            assert!(rel(gy, want * x.ln()) < 1e-12, "d/dy power_m1({x}, {y}, {s}) = {gy:e}");
        }
    }
}

/// `d/dx x^y = y x^(y-1)`, which the kernel forms as `y * x^y / x`: 0/0 at the origin. The
/// true slopes there are 0 for y > 1, 1 at y = 1, and inf for 0 < y < 1.
#[test]
fn powf_slope_at_the_origin() {
    for &(y, want) in &[(2.0, 0.0), (3.0, 0.0), (2.5, 0.0), (1.0, 1.0), (0.5, f64::INFINITY)] {
        let x = D::variable(V::splat(0.0), 0);
        let (v, gx, gy) = parts(x.powf(D::constant(V::splat(y))));
        assert_eq!(v, 0.0, "0^{y}");
        assert_eq!(gx, want, "d/dx x^{y} at 0");
        assert_eq!(gy, 0.0);
    }
}

#[test]
fn constant_exponent_skips_the_log_and_allows_a_negative_base() {
    // `(-2)^3 = -8` with `d/dx = 3 x^2 = 12`. The `d/dy` term would be NaN (ln of a
    // negative), and must not poison a constant exponent.
    let real = V::splat(-2.0).power_p::<Precision, Dynamic, false>(V::splat(3.0), V::ZERO).extract::<0>();
    assert_eq!(real, -8.0, "the real kernel's (-2)^3");
    let real = V::splat(-2.0).powf_p::<Precision>(V::splat(3.0)).extract::<0>();
    assert_eq!(real, -8.0, "the real powf's (-2)^3");

    let x = D::variable(V::splat(-2.0), 0);
    let y = D::constant(V::splat(3.0));
    let (v, gx, gy) = parts(x.power_p::<Precision, Dynamic, false>(y, D::ZERO));
    assert_eq!(v, -8.0);
    assert!(rel(gx, 12.0) < 1e-13, "d/dx (-2)^3 = {gx}");
    assert_eq!(gy, 0.0);
}

#[test]
fn one_plus_value_and_gradient() {
    for &(x, n) in &[(1e-12_f64, 5.0_f64), (0.5, -2.5), (-0.25, 10.0), (3.0, 0.75)] {
        for &s in &SHIFTS {
            let scale = (-s).exp2();
            let (dx, dn) = seeds(x, n);
            let shift = D::constant(V::splat(s));

            for m1 in [false, true] {
                let (got, real) = if m1 {
                    (
                        dx.power_p::<Precision, OnePlus, true>(dn, shift),
                        V::splat(x).power_p::<Precision, OnePlus, true>(V::splat(n), V::splat(s)).extract::<0>(),
                    )
                } else {
                    (
                        dx.power_p::<Precision, OnePlus, false>(dn, shift),
                        V::splat(x).power_p::<Precision, OnePlus, false>(V::splat(n), V::splat(s)).extract::<0>(),
                    )
                };
                let (v, gx, gn) = parts(got);
                assert_eq!(v.to_bits(), real.to_bits(), "compound({x}, {n}, {s}, m1 = {m1}) value");

                let b = 1.0 + x;
                let want = b.powf(n) * scale;
                assert!(rel(gx, n * b.powf(n - 1.0) * scale) < 1e-12, "d/dx compound({x}, {n}, {s}) = {gx:e}");
                assert!(rel(gn, want * x.ln_1p()) < 1e-12, "d/dn compound({x}, {n}, {s}) = {gn:e}");
            }
        }
    }
}

#[test]
fn fixed_bases_value_and_gradient() {
    for &y in &[0.0_f64, 1e-10, 0.7, -3.3, 25.0, -40.0, 300.0] {
        for &s in &SHIFTS {
            let scale = (-s).exp2();
            let dy = D::variable(V::splat(y), 1);
            let shift = D::constant(V::splat(s));

            // (name, dual result, real result, b^y, ln b)
            let rows = [
                (
                    "exp",
                    D::ZERO.power_p::<Precision, Fixed<BaseE>, false>(dy, shift),
                    V::ZERO.power_p::<Precision, Fixed<BaseE>, false>(V::splat(y), V::splat(s)).extract::<0>(),
                    y.exp(),
                    1.0,
                ),
                (
                    "exp2",
                    D::ZERO.power_p::<Precision, Fixed<Base2>, false>(dy, shift),
                    V::ZERO.power_p::<Precision, Fixed<Base2>, false>(V::splat(y), V::splat(s)).extract::<0>(),
                    y.exp2(),
                    core::f64::consts::LN_2,
                ),
                (
                    "exp10",
                    D::ZERO.power_p::<Precision, Fixed<Base10>, false>(dy, shift),
                    V::ZERO.power_p::<Precision, Fixed<Base10>, false>(V::splat(y), V::splat(s)).extract::<0>(),
                    10f64.powf(y),
                    core::f64::consts::LN_10,
                ),
                (
                    "exp_m1",
                    D::ZERO.power_p::<Precision, Fixed<BaseE>, true>(dy, shift),
                    V::ZERO.power_p::<Precision, Fixed<BaseE>, true>(V::splat(y), V::splat(s)).extract::<0>(),
                    y.exp(),
                    1.0,
                ),
                (
                    "exp2_m1",
                    D::ZERO.power_p::<Precision, Fixed<Base2>, true>(dy, shift),
                    V::ZERO.power_p::<Precision, Fixed<Base2>, true>(V::splat(y), V::splat(s)).extract::<0>(),
                    y.exp2(),
                    core::f64::consts::LN_2,
                ),
            ];
            for (name, got, real, by, ln_b) in rows {
                let (v, gx, gy) = parts(got);
                assert_eq!(v.to_bits(), real.to_bits(), "{name}({y}, shift {s}) value");
                assert_eq!(gx, 0.0, "{name}: no derivative in the unused slot");
                let want = by * ln_b * scale;
                if want.is_finite() {
                    assert!(rel(gy, want) < 1e-12, "d/dy {name}({y}, shift {s}) = {gy:e}, want {want:e}");
                }
            }
        }
    }
}

#[test]
fn m1_near_zero_does_not_cancel_in_value_or_derivative() {
    // `expm1(1e-10)` is `1e-10 + 5e-21 + ...`, and the naive `e^y - 1` loses ten digits.
    let y = D::variable(V::splat(1e-10), 1);
    let (v, _, gy) = parts(D::ZERO.power_p::<Precision, Fixed<BaseE>, true>(y, D::ZERO));
    assert!(rel(v, 1e-10_f64.exp_m1()) < 1e-15, "expm1(1e-10) = {v:e}");
    assert!(rel(gy, 1e-10_f64.exp()) < 1e-14, "d/dy expm1 at 1e-10 = {gy:e}");
}

/// `logarithm` on a dual composes out of the dual arithmetic (no dual code of its own):
/// `d/dy log_b(y) = 1 / (y ln b)`, `d/dx log_x(y) = -ln y / (x ln^2 x)`.
#[test]
fn logarithm_value_and_gradient() {
    for &y in &[0.3_f64, 2.0, 1024.0, 7.5e-4, 3e8] {
        let dy = D::variable(V::splat(y), 1);
        let rows = [
            ("log2", D::ZERO.logarithm_p::<Precision, Fixed<Base2>, false>(dy), core::f64::consts::LN_2),
            ("ln", D::ZERO.logarithm_p::<Precision, Fixed<BaseE>, false>(dy), 1.0),
            ("log10", D::ZERO.logarithm_p::<Precision, Fixed<Base10>, false>(dy), core::f64::consts::LN_10),
        ];
        for (name, got, ln_b) in rows {
            let (v, gx, gy) = parts(got);
            let real = V::ZERO.logarithm_p::<Precision, Fixed<Base2>, false>(V::splat(y)).extract::<0>();
            if name == "log2" {
                assert_eq!(v.to_bits(), real.to_bits(), "log2({y}) value");
            }
            assert_eq!(gx, 0.0);
            assert!(rel(gy, 1.0 / (y * ln_b)) < 1e-12, "d/dy {name}({y}) = {gy:e}");
        }
    }

    // The dynamic kind, both partials.
    for &(x, y) in &[(3.0_f64, 20.0_f64), (0.5, 0.125), (10.0, 1e-3)] {
        let (dx, dy) = seeds(x, y);
        let (v, gx, gy) = parts(dx.logarithm_p::<Precision, Dynamic, false>(dy));
        assert!(rel(v, y.ln() / x.ln()) < 1e-13, "log_{x}({y}) = {v:e}");
        assert!(rel(gy, 1.0 / (y * x.ln())) < 1e-12, "d/dy log_{x}({y}) = {gy:e}");
        assert!(rel(gx, -y.ln() / (x * x.ln() * x.ln())) < 1e-12, "d/dx log_{x}({y}) = {gx:e}");
    }
}

#[test]
fn exponential_is_power_with_a_fixed_shift() {
    let y = D::variable(V::splat(3.25), 1);
    let via_exponential = y.exponential_p::<Precision, BaseE, 4, false>();
    let via_power = D::ZERO.power_p::<Precision, Fixed<BaseE>, false>(y, D::constant(V::splat(4.0)));
    assert_eq!(parts(via_exponential), parts(via_power));

    let via_exponential = y.exponential_p::<Precision, Base2, -2, true>();
    let via_power = D::ZERO.power_p::<Precision, Fixed<Base2>, true>(y, D::constant(V::splat(-2.0)));
    assert_eq!(parts(via_exponential), parts(via_power));
}
