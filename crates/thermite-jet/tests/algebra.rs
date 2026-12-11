//! Core algebra for both jet types: convolution multiply, division recurrence,
//! and the semantic boundary of `DiagonalJet` (pure derivatives only).

use thermite::prelude::*;
use thermite_jet::{DiagonalJet, TaylorJet};

type V = Vector<f64>;

#[track_caller]
fn approx(a: f64, b: f64, what: &str) {
    assert!((a - b).abs() < 1e-12, "{what}: {a} vs {b}");
}

// --- TaylorJet: univariate ---

#[test]
fn order_is_count_minus_one() {
    assert_eq!(TaylorJet::<f64, 5>::ORDER, 4);
    assert_eq!(TaylorJet::<f64, 1>::ORDER, 0);
    assert_eq!(TaylorJet::<f64, 13>::ORDER, 12);
}

#[test]
fn univariate_convolution() {
    // (1 + 2t + 3t^2) * (4 + 5t) truncated at order 2
    // = 4 + (5 + 8)t + (10 + 12)t^2
    let a = TaylorJet::<f64, 3>::from_coeffs([1.0, 2.0, 3.0]);
    let b = TaylorJet::<f64, 3>::from_coeffs([4.0, 5.0, 0.0]);
    assert_eq!((a * b).c, [4.0, 13.0, 22.0]);
}

#[test]
fn powers_of_x_give_exact_derivatives() {
    // f(x) = x^5 at x = 2: 32, 80, 160, 240, 240
    let x = TaylorJet::<f64, 5>::variable(2.0);
    let y = x * x * x * x * x;
    approx(y.value(), 32.0, "f");
    approx(y.derivative(1), 80.0, "f'");
    approx(y.derivative(2), 160.0, "f''");
    approx(y.derivative(3), 240.0, "f'''");
    approx(y.derivative(4), 240.0, "f''''");
}

#[test]
fn division_inverts_multiplication() {
    let a = TaylorJet::<f64, 7>::from_coeffs([2.0, -1.0, 0.5, 3.0, -0.25, 1.5, 0.75]);
    let b = TaylorJet::<f64, 7>::from_coeffs([-3.0, 2.0, 1.25, -0.5, 2.0, 1.0, -1.0]);
    let back = (a * b) / b;
    for (i, (&g, &e)) in back.c.iter().zip(&a.c).enumerate() {
        approx(g, e, &format!("coeff {i}"));
    }
}

#[test]
fn reciprocal_series() {
    // 1/(1 - t) = 1 + t + t^2 + ..., so every normalized coefficient is 1.
    let mut d = TaylorJet::<f64, 9>::constant(1.0);
    d.c[1] = -1.0;
    let r = TaylorJet::<f64, 9>::one() / d;
    for (k, &c) in r.c.iter().enumerate() {
        approx(c, 1.0, &format!("1/(1-t) coeff {k}"));
    }
}

#[test]
fn quotient_matches_closed_form() {
    // y = (x^2 + 1)/x = x + 1/x at x = 2.
    // y' = 1 - 1/x^2, y'' = 2/x^3, y''' = -6/x^4
    let x = TaylorJet::<f64, 4>::variable(2.0);
    let y = (x * x + TaylorJet::constant(1.0)) / x;
    approx(y.value(), 2.5, "y");
    approx(y.derivative(1), 0.75, "y'");
    approx(y.derivative(2), 0.25, "y''");
    approx(y.derivative(3), -0.375, "y'''");
}

#[test]
fn add_sub_neg_are_componentwise() {
    let a = TaylorJet::<f64, 4>::from_coeffs([1.0, 2.0, 3.0, 4.0]);
    let b = TaylorJet::<f64, 4>::from_coeffs([0.5, -1.0, 2.0, 0.0]);
    assert_eq!((a + b).c, [1.5, 1.0, 5.0, 4.0]);
    assert_eq!((a - b).c, [0.5, 3.0, 1.0, 4.0]);
    assert_eq!((-a).c, [-1.0, -2.0, -3.0, -4.0]);
}

// --- DiagonalJet ---

#[test]
fn diagonal_pure_derivatives() {
    // f = x^3 + y^2 at (3, 4)
    let x = DiagonalJet::<f64, 3, 2>::variable(3.0, 0);
    let y = DiagonalJet::<f64, 3, 2>::variable(4.0, 1);
    let f = x * x * x + y * y;

    approx(f.value(), 27.0 + 16.0, "f");
    approx(f.derivative(1, 0), 27.0, "df/dx = 3x^2");
    approx(f.derivative(1, 1), 8.0, "df/dy = 2y");
    approx(f.derivative(2, 0), 18.0, "d2f/dx2 = 6x");
    approx(f.derivative(2, 1), 2.0, "d2f/dy2 = 2");
    approx(f.derivative(3, 0), 6.0, "d3f/dx3 = 6");
    approx(f.derivative(3, 1), 0.0, "d3f/dy3 = 0");
}

#[test]
fn diagonal_discards_mixed_partials() {
    // The documented boundary: f = x*y has fxy = 1, but a diagonal jet has
    // nowhere to put it and reports pure derivatives of zero.
    let x = DiagonalJet::<f64, 2, 2>::variable(2.0, 0);
    let y = DiagonalJet::<f64, 2, 2>::variable(5.0, 1);
    let f = x * y;

    approx(f.value(), 10.0, "f");
    approx(f.derivative(1, 0), 5.0, "df/dx = y");
    approx(f.derivative(1, 1), 2.0, "df/dy = x");
    // Pure second derivatives of x*y really are zero. fxy = 1 is simply absent.
    approx(f.derivative(2, 0), 0.0, "d2f/dx2");
    approx(f.derivative(2, 1), 0.0, "d2f/dy2");
}

#[test]
fn diagonal_matches_taylor_per_column() {
    // Each column of a DiagonalJet must equal the univariate TaylorJet of the
    // same expression with the other variables held constant.
    let (xv, yv) = (1.7_f64, -0.6_f64);

    let dx = DiagonalJet::<f64, 4, 2>::variable(xv, 0);
    let dy = DiagonalJet::<f64, 4, 2>::variable(yv, 1);
    let df = (dx * dx * dx + dy) / (dx + DiagonalJet::constant(2.0));

    // x-column: g(x) = (x^3 + y)/(x + 2), y constant
    let tx = TaylorJet::<f64, 5>::variable(xv);
    let gx = (tx * tx * tx + TaylorJet::constant(yv)) / (tx + TaylorJet::constant(2.0));
    for k in 0..=4 {
        approx(df.coefficient(k, 0), gx.coefficient(k), &format!("x-column coeff {k}"));
    }

    // y-column: h(y) = (x^3 + y)/(x + 2), x constant
    let ty = TaylorJet::<f64, 5>::variable(yv);
    let hy = (TaylorJet::constant(xv * xv * xv) + ty) / TaylorJet::constant(xv + 2.0);
    for k in 0..=4 {
        approx(df.coefficient(k, 1), hy.coefficient(k), &format!("y-column coeff {k}"));
    }
}

#[test]
fn diagonal_division_round_trips() {
    let a =
        DiagonalJet::<f64, 3, 3>::variable(1.5, 0) * DiagonalJet::variable(2.5, 1) + DiagonalJet::variable(-0.75, 2);
    let b = DiagonalJet::<f64, 3, 3>::variable(0.5, 1) + DiagonalJet::constant(3.0);
    let back = (a * b) / b;
    for k in 0..=3 {
        for i in 0..3 {
            approx(back.coefficient(k, i), a.coefficient(k, i), &format!("k={k} i={i}"));
        }
    }
}

// --- SIMD: lanes stay the data axis ---

#[test]
fn lanes_carry_independent_jets() {
    // One-lane Vector<f64> must agree exactly with the scalar instantiation.
    for &xv in &[0.5_f64, 1.5, -2.0, 3.25] {
        let jv = TaylorJet::<V, 5>::variable(V::splat(xv));
        let yv = (jv * jv * jv) / (jv + TaylorJet::constant(V::splat(4.0)));
        let js = TaylorJet::<f64, 5>::variable(xv);
        let ys = (js * js * js) / (js + TaylorJet::constant(4.0));
        for k in 0..5 {
            approx(yv.coefficient(k).extract::<0>(), ys.coefficient(k), "lane vs scalar");
        }
    }
}

#[test]
fn diagonal_lanes_match_scalar() {
    let xv = 1.25_f64;
    let dv = DiagonalJet::<V, 3, 2>::variable(V::splat(xv), 0);
    let rv = dv * dv * dv;
    let ds = DiagonalJet::<f64, 3, 2>::variable(xv, 0);
    let rs = ds * ds * ds;
    for k in 0..=3 {
        for i in 0..2 {
            approx(
                rv.coefficient(k, i).extract::<0>(),
                rs.coefficient(k, i),
                &format!("k={k} i={i}"),
            );
        }
    }
}

// --- recip / sqrt recurrences ---

#[test]
fn recip_matches_division() {
    let a = TaylorJet::<f64, 8>::from_coeffs([1.5, 2.0, -0.5, 3.0, 1.0, -2.0, 0.25, 0.5]);
    let by_div = TaylorJet::<f64, 8>::one() / a;
    let by_recip = a.recip();
    for k in 0..8 {
        approx(by_recip.c[k], by_div.c[k], &format!("recip vs div coeff {k}"));
    }
}

#[test]
fn recip_closed_form() {
    // f(x) = 1/x at x = 2: 1/2, -1/4, 1/4, -3/8 (k-th derivative = (-1)^k k! / x^(k+1))
    let x = TaylorJet::<f64, 4>::variable(2.0);
    let r = x.recip();
    approx(r.value(), 0.5, "1/x");
    approx(r.derivative(1), -0.25, "-1/x^2");
    approx(r.derivative(2), 0.25, "2/x^3");
    approx(r.derivative(3), -0.375, "-6/x^4");
}

#[test]
fn sqrt_squares_back() {
    let u = TaylorJet::<f64, 9>::from_coeffs([4.0, 1.0, -0.5, 2.0, 0.25, -1.0, 0.5, 1.5, -0.75]);
    let s = u.sqrt();
    let back = s * s;
    for k in 0..9 {
        approx(back.c[k], u.c[k], &format!("sqrt(u)^2 coeff {k}"));
    }
}

#[test]
fn sqrt_closed_form() {
    // f(x) = sqrt(x) at x = 4: 2, 1/4, -1/32, 3/256
    let x = TaylorJet::<f64, 4>::variable(4.0);
    let s = x.sqrt();
    approx(s.value(), 2.0, "sqrt(x)");
    approx(s.derivative(1), 0.25, "1/(2 sqrt x)");
    approx(s.derivative(2), -1.0 / 32.0, "-1/(4 x^{3/2})");
    approx(s.derivative(3), 3.0 / 256.0, "3/(8 x^{5/2})");
}

#[test]
fn diagonal_recip_and_sqrt_match_columns() {
    let (xv, yv) = (2.5_f64, 0.75_f64);
    let dx = DiagonalJet::<f64, 4, 2>::variable(xv, 0);
    let dy = DiagonalJet::<f64, 4, 2>::variable(yv, 1);
    let u = dx * dx + dy + DiagonalJet::constant(1.0); // x^2 + y + 1

    let dr = u.recip();
    let ds = u.sqrt();

    // x-column against the univariate jet with y frozen
    let tx = TaylorJet::<f64, 5>::variable(xv);
    let ux = tx * tx + TaylorJet::constant(yv + 1.0);
    for k in 0..=4 {
        approx(
            dr.coefficient(k, 0),
            ux.recip().coefficient(k),
            &format!("recip x-col {k}"),
        );
        approx(
            ds.coefficient(k, 0),
            ux.sqrt().coefficient(k),
            &format!("sqrt x-col {k}"),
        );
    }

    // y-column against the univariate jet with x frozen
    let ty = TaylorJet::<f64, 5>::variable(yv);
    let uy = ty + TaylorJet::constant(xv * xv + 1.0);
    for k in 0..=4 {
        approx(
            dr.coefficient(k, 1),
            uy.recip().coefficient(k),
            &format!("recip y-col {k}"),
        );
        approx(
            ds.coefficient(k, 1),
            uy.sqrt().coefficient(k),
            &format!("sqrt y-col {k}"),
        );
    }
}

#[test]
fn sqrt_recip_lanes_match_scalar() {
    let xv = 3.5_f64;
    let jv = TaylorJet::<V, 6>::variable(V::splat(xv));
    let js = TaylorJet::<f64, 6>::variable(xv);
    let rv = (jv * jv + TaylorJet::constant(V::splat(2.0))).sqrt().recip();
    let rs = (js * js + TaylorJet::constant(2.0)).sqrt().recip();
    for k in 0..6 {
        approx(
            rv.coefficient(k).extract::<0>(),
            rs.coefficient(k),
            &format!("coeff {k}"),
        );
    }
}
