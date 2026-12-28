//! Combinators `Sum`, `Blend`, `Chain`, `ChainN`, `Repeat`,
//! `PingPong`, `Rescale`, `Graph`, `Polar`, `ArcLength`, `Timed` and the
//! `Affine` shorthands, against closed forms and identities.

#![allow(clippy::needless_range_loop)]

use core::f64::consts::TAU;

use thermite::prelude::*;
use thermite_curves::combinators::{
    Affine, ArcLength, Blend, Chain, ChainN, Eased, Graph, In, Offset, PingPong, Polar,
    Repeat, Reparam, Rescale, Sum, Trim, Vectorize, timed,
};
use thermite_curves::easing::{Cubic, Power, Quad};
use thermite_curves::shapes::{Bezier, Constant, Ellipse, Helix, Line};
use thermite_curves::{Curve, CurveAt, CurveVector, arc_length, arc_length_intervals};

type S64 = Vector<f64>;

/// Derivative orders checked: 0 through `N - 1`.
const N: usize = 6;

// ---- helpers ----

fn close(got: f64, want: f64, tol: f64, what: &str) {
    assert!(
        (got - want).abs() <= tol * want.abs().max(1.0),
        "{what}: got {got:e}, want {want:e}, diff {:e}",
        (got - want).abs()
    );
}

/// True derivatives `[k][d]`, `k < N`, at `x` on one lane.
fn derivs<K: CurveAt<S64, D, f64>, const D: usize>(curve: &K, x: f64) -> [[f64; D]; N] {
    let j = curve.jet::<N>(S64::splat(x));
    let mut out = [[0.0; D]; N];
    for k in 0..N {
        let p = j.derivative(k);
        for d in 0..D {
            out[k][d] = p[d].extract::<0>();
        }
    }
    out
}

/// Normalized coefficients `[d][k]` at `x`, one lane.
fn coeffs<K: CurveAt<S64, D, f64>, const D: usize, const C: usize>(curve: &K, x: f64) -> [[f64; C]; D] {
    let j = curve.jet::<C>(S64::splat(x));
    let mut out = [[0.0; C]; D];
    for d in 0..D {
        for k in 0..C {
            out[d][k] = j.coords[d].c[k].extract::<0>();
        }
    }
    out
}

/// `jet::<3>` is the truncation of `jet::<6>`, bit for bit.
fn truncation_is_bitwise<K: CurveAt<S64, D, f64>, const D: usize>(curve: &K, x: f64, what: &str) {
    let lo = coeffs::<K, D, 3>(curve, x);
    let hi = coeffs::<K, D, 6>(curve, x);
    for d in 0..D {
        for k in 0..3 {
            assert_eq!(lo[d][k].to_bits(), hi[d][k].to_bits(), "{what}: truncation at x = {x}, coord {d}, k {k}");
        }
    }
}

/// Equal coefficients (`==`, so `-0 == 0`) through order `N - 1`.
fn same_jets<A: CurveAt<S64, D, f64>, B: CurveAt<S64, D, f64>, const D: usize>(a: &A, xa: f64, b: &B, xb: f64, what: &str) {
    let (ja, jb) = (coeffs::<A, D, N>(a, xa), coeffs::<B, D, N>(b, xb));
    assert_eq!(ja, jb, "{what}: at {xa} vs {xb}");
}

fn breakpoints<K: CurveAt<S64, D, f64>, const D: usize>(curve: &K) -> Vec<f64> {
    (0..=curve.segments())
        .map(|i| curve.breakpoint(S64::splat(i as f64)).extract::<0>())
        .collect()
}

fn grid(lo: f64, hi: f64) -> impl Iterator<Item = f64> {
    (1..12).map(move |i| lo + (hi - lo) * i as f64 / 12.0)
}

/// `d^k/dt^k (cos t, sin t)`.
fn trig_d(t: f64, k: usize) -> [f64; 2] {
    let (s, c) = t.sin_cos();
    match k % 4 {
        0 => [c, s],
        1 => [-s, c],
        2 => [-c, -s],
        _ => [s, -c],
    }
}

const R: f64 = 1.5;
const CENTER: [f64; 2] = [0.25, -0.5];

fn circle() -> Ellipse<f64, 2> {
    Ellipse::circle(CENTER, R)
}

/// Derivatives of `circle()` at `x` (angle `2 pi x`).
fn circle_d(x: f64, k: usize) -> [f64; 2] {
    let w = TAU.powi(k as i32) * R;
    let t = trig_d(TAU * x, k);
    let c = if k == 0 { CENTER } else { [0.0; 2] };
    [c[0] + w * t[0], c[1] + w * t[1]]
}

const LA: [f64; 2] = [-1.0, 0.5];
const LB: [f64; 2] = [2.0, 1.25];

fn line() -> Line<f64, 2> {
    Line::new(LA, LB)
}

fn line_d(x: f64, k: usize) -> [f64; 2] {
    match k {
        0 => [LA[0] + (LB[0] - LA[0]) * x, LA[1] + (LB[1] - LA[1]) * x],
        1 => [LB[0] - LA[0], LB[1] - LA[1]],
        _ => [0.0; 2],
    }
}

fn bezier() -> Bezier<f64, 2, 4> {
    Bezier::new::<S64>([[0.0, 0.0], [0.5, 1.0], [1.5, -0.5], [2.0, 0.25]])
}

/// Derivatives of `$\rho(\theta)$` `(cos, sin)` by Leibniz, from `rho[k]`.
fn polar_d(theta: f64, rho: &[f64; N], n: usize) -> [f64; 2] {
    let mut out = [0.0; 2];
    let mut binom = 1.0;
    for j in 0..=n {
        let t = trig_d(theta, n - j);
        out[0] += binom * rho[j] * t[0];
        out[1] += binom * rho[j] * t[1];
        binom = binom * (n - j) as f64 / (j + 1) as f64;
    }
    out
}

// ---- Sum / Blend ----

#[test]
fn sum_of_circle_and_line() {
    let s = Sum::new(circle(), line());
    for x in grid(0.0, 1.0) {
        let d = derivs(&s, x);
        for k in 0..N {
            let (c, l) = (circle_d(x, k), line_d(x, k));
            for i in 0..2 {
                // Coefficient k of the circle carries (2 pi)^k / k! R.
                close(d[k][i], c[i] + l[i], 1e-13 * TAU.powi(k as i32), "sum");
            }
        }
        truncation_is_bitwise(&s, x, "sum");
    }
    // Plus a zero curve: the same jets.
    let z = Sum::new(circle(), Line::new([0.0; 2], [0.0; 2]));
    for x in grid(0.0, 1.0) {
        same_jets(&z, x, &circle(), x, "sum with zero");
    }
    assert_eq!(breakpoints(&s), [0.0, 1.0]);
}

#[test]
fn blend_with_constant_weight() {
    let w = 0.25;
    let l = Blend::new(circle(), line(), Constant::new([w]));
    for x in grid(0.0, 1.0) {
        let d = derivs(&l, x);
        for k in 0..N {
            let (c, li) = (circle_d(x, k), line_d(x, k));
            for i in 0..2 {
                close(d[k][i], (1.0 - w) * c[i] + w * li[i], 1e-13 * TAU.powi(k as i32), "constant blend");
            }
        }
        truncation_is_bitwise(&l, x, "constant blend");
        // w = 0 is exactly `a`. w = 1: a + (b - a) per coefficient, which
        // is `b` to rounding (exact where `b - a` is).
        same_jets(&Blend::new(circle(), line(), Constant::new([0.0])), x, &circle(), x, "blend w = 0");
        let one = coeffs::<_, 2, N>(&Blend::new(circle(), line(), Constant::new([1.0])), x);
        let b = coeffs::<_, 2, N>(&line(), x);
        for d in 0..2 {
            for k in 0..N {
                close(one[d][k], b[d][k], 1e-14 * TAU.powi(k as i32), "blend w = 1");
            }
        }
    }
}

#[test]
fn blend_per_coordinate_weight() {
    // Weight 0 on x, 1 on y: x from the circle, y from the line, exactly
    // (b - a with weight 1 adds back what it took away only to rounding, so
    // y is checked to rounding).
    let bl = Blend::per_coordinate(circle(), line(), Constant::new([0.0, 1.0]));
    for x in grid(0.0, 1.0) {
        let (got, c, l) = (coeffs::<_, 2, N>(&bl, x), coeffs::<_, 2, N>(&circle(), x), coeffs::<_, 2, N>(&line(), x));
        assert_eq!(got[0], c[0], "per-coordinate weight 0");
        for k in 0..N {
            close(got[1][k], l[1][k], 1e-14 * TAU.powi(k as i32), "per-coordinate weight 1");
        }
        truncation_is_bitwise(&bl, x, "per-coordinate blend");
    }
    // A varying per-coordinate weight w = (x, 1 - x) by the product rule.
    let w = Line::new([0.0, 1.0], [1.0, 0.0]);
    let bl = Blend::per_coordinate(circle(), line(), w);
    for x in grid(0.0, 1.0) {
        let d = derivs(&bl, x);
        for n in 0..N {
            for i in 0..2 {
                let (w0, w1) = if i == 0 { (x, 1.0) } else { (1.0 - x, -1.0) };
                let delta = |k: usize| line_d(x, k)[i] - circle_d(x, k)[i];
                let want =
                    circle_d(x, n)[i] + w0 * delta(n) + if n > 0 { n as f64 * w1 * delta(n - 1) } else { 0.0 };
                close(d[n][i], want, 1e-12 * TAU.powi(n as i32), "per-coordinate varying weight");
            }
        }
    }
}

#[test]
fn blend_with_linear_weight() {
    // w(x) = x: r^(n) = a^(n) + x delta^(n) + n delta^(n - 1).
    let bl = Blend::new(circle(), line(), Line::new([0.0], [1.0]));
    for x in grid(0.0, 1.0) {
        let d = derivs(&bl, x);
        for n in 0..N {
            for i in 0..2 {
                let a = circle_d(x, n)[i];
                let delta = |k: usize| line_d(x, k)[i] - circle_d(x, k)[i];
                let want = a + x * delta(n) + if n > 0 { n as f64 * delta(n - 1) } else { 0.0 };
                close(d[n][i], want, 1e-12 * TAU.powi(n as i32), "blend w = x");
            }
        }
        truncation_is_bitwise(&bl, x, "blend");
    }
    // A flat Line weight agrees with the Constant weight (its value is a
    // lerp of w with itself, w to rounding, slope exactly 0).
    let w = 0.375;
    let flat = Blend::new(circle(), line(), Line::new([w], [w]));
    let cw = Blend::new(circle(), line(), Constant::new([w]));
    for x in grid(0.0, 1.0) {
        let (a, b) = (coeffs::<_, 2, N>(&flat, x), coeffs::<_, 2, N>(&cw, x));
        for d in 0..2 {
            for k in 0..N {
                close(a[d][k], b[d][k], 1e-14 * TAU.powi(k as i32), "flat line weight vs constant");
            }
        }
    }
}

// ---- Chain / ChainN ----

#[test]
fn chain_pieces_and_breakpoints() {
    let arc = Ellipse::arc([3.0, 0.0], 1.0, 0.0, 2.0);
    // Second piece with two segments: [0, 1] and [1, 2].
    let rep = Repeat::new::<S64, 2>(arc, 2);
    let ch = Chain::new::<S64, 2>(line(), rep);
    assert_eq!(Curve::<2, f64>::segments(&ch), 3);
    assert_eq!(breakpoints(&ch), [0.0, 1.0, 2.0, 3.0]);
    for x in grid(0.0, 3.0) {
        if x < 1.0 {
            same_jets(&ch, x, &line(), x, "chain first piece");
        } else {
            same_jets(&ch, x, &rep, x - 1.0, "chain second piece");
        }
        truncation_is_bitwise(&ch, x, "chain");
    }
    // The join belongs to the second piece.
    same_jets(&ch, 1.0, &rep, 0.0, "chain join");
}

#[test]
fn chain_n_polyline() {
    let p = [[0.0, 0.0], [1.0, 2.0], [3.0, 2.0], [4.0, -1.0]];
    let pieces = [Line::new(p[0], p[1]), Line::new(p[1], p[2]), Line::new(p[2], p[3])];
    let ch = ChainN::new::<S64, 2>(pieces);
    assert_eq!(Curve::<2, f64>::segments(&ch), 3);
    assert_eq!(breakpoints(&ch), [0.0, 1.0, 2.0, 3.0]);
    for x in grid(0.0, 3.0) {
        let i = (x.floor() as usize).min(2);
        let t = x - i as f64;
        let d = derivs(&ch, x);
        for c in 0..2 {
            close(d[0][c], p[i][c] + (p[i + 1][c] - p[i][c]) * t, 1e-15, "polyline position");
            close(d[1][c], p[i + 1][c] - p[i][c], 0.0, "polyline velocity");
            for k in 2..N {
                assert_eq!(d[k][c], 0.0, "polyline higher derivative");
            }
        }
        truncation_is_bitwise(&ch, x, "chain_n");
    }
    // Joins take the later piece, and the far end extrapolates the last.
    same_jets(&ch, 2.0, &pieces[2], 0.0, "chain_n join");
    same_jets(&ch, 3.5, &pieces[2], 1.5, "chain_n past end");
}

// ---- Repeat / PingPong / Rescale ----

#[test]
fn repeat_is_periodic() {
    let b = bezier();
    let rep = Repeat::new::<S64, 2>(b, 3);
    assert_eq!(Curve::<2, f64>::segments(&rep), 3);
    assert_eq!(breakpoints(&rep), [0.0, 1.0, 2.0, 3.0]);
    for x in grid(0.0, 1.0) {
        // Dyadic x: x + k is exact, so the wrap is too.
        let x = (x * 64.0).round() / 64.0;
        same_jets(&rep, x, &b, x, "repeat first period");
        same_jets(&rep, x + 1.0, &b, x, "repeat second period");
        same_jets(&rep, x + 2.0, &b, x, "repeat third period");
        truncation_is_bitwise(&rep, x + 1.0, "repeat");
    }
}

#[test]
fn ping_pong_reflects() {
    let b = bezier();
    let pp = PingPong::new::<S64, 2>(b, 2);
    assert_eq!(breakpoints(&pp), [0.0, 1.0, 2.0]);
    for x in grid(0.0, 1.0) {
        let x = (x * 64.0).round() / 64.0;
        same_jets(&pp, x, &b, x, "ping-pong forward");
        // Return pass at 2 - x: r(x) with coefficient k times (-1)^k.
        let back = coeffs::<_, 2, N>(&pp, 2.0 - x);
        let fwd = coeffs::<_, 2, N>(&b, x);
        for d in 0..2 {
            for k in 0..N {
                let want = if k % 2 == 1 { -fwd[d][k] } else { fwd[d][k] };
                assert_eq!(back[d][k], want, "ping-pong return pass, k {k}");
            }
        }
        same_jets(&pp, x + 2.0, &b, x, "ping-pong second period");
        truncation_is_bitwise(&pp, 2.0 - x, "ping-pong");
    }
    // Uneven inner breakpoints [0, 1, 3]: the return pass mirrors them.
    let inner = Chain::new::<S64, 2>(line(), Rescale::new::<S64, 2>(line(), 0.0, 2.0));
    assert_eq!(breakpoints(&inner), [0.0, 1.0, 3.0]);
    let pp = PingPong::new::<S64, 2>(inner, 2);
    assert_eq!(breakpoints(&pp), [0.0, 1.0, 3.0, 5.0, 6.0]);
    let pp3 = PingPong::new::<S64, 2>(inner, 3);
    assert_eq!(breakpoints(&pp3), [0.0, 1.0, 3.0, 5.0, 6.0, 7.0, 9.0]);
}

#[test]
fn rescale_moves_domain_keeping_breakpoints() {
    let rs = Rescale::new::<S64, 2>(circle(), 2.0, 6.0);
    assert_eq!(breakpoints(&rs), [2.0, 6.0]);
    for u in grid(2.0, 6.0) {
        // x = (u - 2) / 4: derivative k picks up 4^-k.
        let x = (u - 2.0) / 4.0;
        let d = derivs(&rs, u);
        for k in 0..N {
            let c = circle_d(x, k);
            for i in 0..2 {
                close(d[k][i], c[i] / 4f64.powi(k as i32), 1e-13 * (TAU / 4.0).powi(k as i32), "rescale");
            }
        }
        truncation_is_bitwise(&rs, u, "rescale");
    }
    let two = Rescale::new::<S64, 2>(Repeat::new::<S64, 2>(circle(), 2), 0.0, 1.0);
    assert_eq!(breakpoints(&two), [0.0, 0.5, 1.0]);
}

// ---- Affine shorthands ----

#[test]
fn affine_shorthands() {
    let h = Helix::new([0.0; 3], [0.0, 0.0, 1.0], 1.25, 0.5, 2.0);
    let xy = Affine::<_, f64, 3, 2>::select(h, [0, 1]);
    let sc = Affine::scaled(circle(), [2.0, -3.0]);
    let tr = Affine::translated(circle(), [1.0, 4.0]);
    for x in grid(0.0, 1.0) {
        let (a, b) = (coeffs::<_, 2, N>(&xy, x), coeffs::<_, 3, N>(&h, x));
        assert_eq!(a, [b[0], b[1]], "select xy");
        let (s, c) = (coeffs::<_, 2, N>(&sc, x), coeffs::<_, 2, N>(&circle(), x));
        let t = coeffs::<_, 2, N>(&tr, x);
        for k in 0..N {
            assert_eq!(s[0][k], 2.0 * c[0][k], "scaled x");
            assert_eq!(s[1][k], -3.0 * c[1][k], "scaled y");
            let shift = if k == 0 { [1.0, 4.0] } else { [0.0; 2] };
            for d in 0..2 {
                close(t[d][k], c[d][k] + shift[d], 1e-15, "translated");
            }
        }
    }
}

// ---- Graph / Polar ----

#[test]
fn graph_of_cubic() {
    let g = Graph::new(Eased::<_, In>::new(Cubic));
    for x in grid(0.0, 1.0) {
        let d = derivs(&g, x);
        let want = [x * x * x, 3.0 * x * x, 6.0 * x, 6.0, 0.0, 0.0];
        let xs = [x, 1.0, 0.0, 0.0, 0.0, 0.0];
        for k in 0..N {
            close(d[k][0], xs[k], 1e-15, "graph x");
            close(d[k][1], want[k], 1e-14, "graph y");
        }
        truncation_is_bitwise(&g, x, "graph");
    }
}

#[test]
fn polar_spiral_and_circle() {
    // Archimedean spiral rho = a + b theta on [0.5, 6].
    let (a, b) = (0.5, 0.75);
    let sp = Polar::new(Rescale::new::<S64, 1>(Line::new([a + 0.5 * b], [a + 6.0 * b]), 0.5, 6.0));
    assert_eq!(breakpoints(&sp), [0.5, 6.0]);
    for th in grid(0.5, 6.0) {
        let mut rho = [0.0; N];
        rho[0] = a + b * th;
        rho[1] = b;
        let d = derivs(&sp, th);
        for k in 0..N {
            let want = polar_d(th, &rho, k);
            for i in 0..2 {
                close(d[k][i], want[i], 2e-14 * (k as f64 + 1.0) * rho[0].max(1.0), "spiral");
            }
        }
        truncation_is_bitwise(&sp, th, "polar");
    }
    // Constant radius: a circle, curvature 1 / r.
    let c = Polar::new(Constant::on([2.0], 0.0, TAU));
    for th in grid(0.0, TAU) {
        let j = c.jet::<3>(S64::splat(th));
        close(j.curvature().extract::<0>(), 0.5, 1e-14, "polar circle curvature");
        close(j.signed_curvature().extract::<0>(), 0.5, 1e-14, "polar circle signed curvature");
    }
}

// ---- ArcLength / Timed ----

const SUB: usize = 16;

fn arc_tables<K: Curve<2, f64>>(curve: &K) -> (Vec<f64>, Vec<f64>) {
    let m = arc_length_intervals(curve, SUB);
    (vec![0.0; m + 1], vec![0.0; 4 * m])
}

fn arc_of<K: CurveAt<S64, 2, f64>>(curve: K) -> ArcLength<K, Vec<f64>, f64> {
    let (k, c) = arc_tables(&curve);
    ArcLength::build::<S64, 2>(curve, SUB, k, c)
}

type UnevenCircle = Trim<Reparam<Ellipse<f64, 2>, Eased<Quad, In>>, f64>;

/// A quarter of `circle()` onward, run at non-uniform speed: `x = u^2` on
/// `u` in `[1/2, 1]`, so the angle is `2 pi u^2` and the speed `4 pi R u`.
fn uneven_circle() -> UnevenCircle {
    Trim::new::<S64, 2>(Reparam::new(circle(), Eased::new(Quad)), 0.5, 1.0)
}

#[test]
fn arc_length_of_circle_is_unit_speed() {
    let arc = arc_of(circle());
    close(arc.length(), TAU * R, 1e-12, "circle length");
    assert_eq!(breakpoints(&arc)[0], 0.0);
    for s in grid(0.0, arc.length()) {
        // Uniform speed: x(s) = s / (2 pi R), angle s / R.
        let d = derivs(&arc, s);
        for k in 0..N {
            let t = trig_d(s / R, k);
            let w = R.powi(1 - k as i32);
            let c = if k == 0 { CENTER } else { [0.0; 2] };
            for i in 0..2 {
                close(d[k][i], c[i] + w * t[i], 1e-12, "arc circle");
            }
        }
        let j = arc.jet::<3>(S64::splat(s));
        let v = j.velocity();
        close(v[0].extract::<0>().hypot(v[1].extract::<0>()), 1.0, 1e-14, "unit speed");
        close(j.signed_curvature().extract::<0>(), 1.0 / R, 1e-13, "circle curvature");
        truncation_is_bitwise(&arc, s, "arc length");
    }
}

#[test]
fn arc_length_of_uneven_circle() {
    let arc = arc_of(uneven_circle());
    // Angle runs from pi / 2 to 2 pi.
    close(arc.length(), 0.75 * TAU * R, 1e-9, "uneven length");
    for s in grid(0.0, arc.length()) {
        let d = derivs(&arc, s);
        // Derivatives at the angle the table landed on (its error moves the
        // point, not the jet): unit speed along a circle of radius R.
        let th = (d[0][1] - CENTER[1]).atan2(d[0][0] - CENTER[0]);
        // Table error: Hermite bound h^4 / 384 max|x''''| with x(s) =
        // 2 sqrt(s / (2 pi R) + 1/4) - 1, worst on the first interval
        // (h = 0.304), is 6.8e-7 in x, times d(theta)/dx <= 3.4.
        close(th.rem_euclid(TAU), (TAU / 4.0 + s / R).rem_euclid(TAU), 2.5e-6, "uneven angle");
        for k in 1..N {
            let t = trig_d(th, k);
            let w = R.powi(1 - k as i32);
            for i in 0..2 {
                close(d[k][i], w * t[i], 1e-10, "uneven arc derivative");
            }
        }
        truncation_is_bitwise(&arc, s, "uneven arc");
    }
}

#[test]
fn timed_with_linear_easing_is_arc_length() {
    let arc = arc_of(uneven_circle());
    let len = arc.length();
    let tl = timed(arc.clone(), Eased::<_, In>::new(Power::<1>));
    let ti = timed(arc_of(uneven_circle()), Line::new([0.0], [1.0]));
    for u in grid(0.0, 1.0) {
        let a = coeffs::<_, 2, N>(&arc, len * u);
        let (b, c) = (coeffs::<_, 2, N>(&tl, u), coeffs::<_, 2, N>(&ti, u));
        for d in 0..2 {
            for k in 0..N {
                // s = L u: coefficient k picks up L^k.
                let want = a[d][k] * len.powi(k as i32);
                let tol = 1e-12 * len.powi(k as i32) * R.powi(1 - k as i32).max(1.0);
                close(b[d][k], want, tol, "timed power-1");
                close(c[d][k], want, tol, "timed identity");
            }
        }
        truncation_is_bitwise(&tl, u, "timed");
    }
}

#[test]
fn arc_length_from_tables_matches_build() {
    let built = arc_of(circle());
    let (mut k, mut c) = arc_tables(&circle());
    let len = arc_length::<S64, 2>(&circle(), SUB, &mut k, &mut c).value;
    let borrowed = ArcLength::from_tables::<2>(circle(), SUB, &k[..], &c[..]);
    assert_eq!(borrowed.length(), len);
    for s in grid(0.0, len) {
        same_jets(&borrowed, s, &built, s, "borrowed tables");
    }
}

#[test]
#[should_panic(expected = "too many intervals")]
fn arc_length_tables_reject_a_wrapping_count() {
    // 2 * 2^(BITS - 1) would wrap to 0 intervals.
    let two = Repeat::new::<S64, 2>(circle(), 2);
    let _ = ArcLength::from_tables::<2>(two, 1 << (usize::BITS - 1), vec![0.0f64], vec![]);
}

#[test]
#[should_panic(expected = "out of bounds")]
fn store_lanes_rejects_a_wrapping_start() {
    type W4 = thermite::simd::f64x4<thermite::backend::scalar::Scalar>;
    thermite_curves::util::store_lanes(W4::ZERO, &mut [0.0; 4], usize::MAX - 1, 4);
}

// ---- wide vs 1-lane ----

const WC: usize = 5;

fn wide_chain() -> Chain<Line<f64, 2>, Ellipse<f64, 2>, f64> {
    Chain::new::<S64, 2>(line(), Ellipse::arc([2.0, 1.25], 0.75, -1.0, 2.0))
}

fn wide_pp() -> PingPong<Bezier<f64, 2, 4>, f64> {
    PingPong::new::<S64, 2>(bezier(), 2)
}

fn wide_blend() -> Blend<Ellipse<f64, 2>, Line<f64, 2>, Eased<Cubic, In>> {
    Blend::new(circle(), line(), Eased::new(Cubic))
}

fn wide_polar() -> Polar<Rescale<Line<f64, 1>, f64>> {
    Polar::new(Rescale::new::<S64, 1>(Line::new([0.5], [2.0]), 0.0, 2.0))
}

/// Jets of the five test curves at `x` or `2 x` (`x` in `[0, 1]`, the arc at
/// `x L`), stored `[curve][point][coord][k]`. `xs.len()` is a multiple of
/// the lane count.
#[thermite::dispatch(V, outline)]
fn wide_jets<V: CurveVector<Element = f64>>(xs: &[f64], arc: &ArcLength<Ellipse<f64, 2>, Vec<f64>, f64>, out: &mut [f64]) {
    let (ch, pp, bl, po) = (wide_chain(), wide_pp(), wide_blend(), wide_polar());
    let n = xs.len();
    let mut buf = vec![0.0; V::LANES];
    for c in 0..n / V::LANES {
        let x = V::from_slice(&xs[c * V::LANES..(c + 1) * V::LANES]);
        let x2 = x + x;
        let jets = [
            ch.jet::<WC>(x2),
            pp.jet::<WC>(x2),
            bl.jet::<WC>(x),
            po.jet::<WC>(x2),
            arc.jet::<WC>(x * V::splat(arc.length())),
        ];
        for (q, j) in jets.iter().enumerate() {
            for d in 0..2 {
                for k in 0..WC {
                    j.coords[d].c[k].copy_to_slice(&mut buf);
                    for (l, &v) in buf.iter().enumerate() {
                        out[((q * n + c * V::LANES + l) * 2 + d) * WC + k] = v;
                    }
                }
            }
        }
    }
}

#[test]
fn wide_matches_one_lane() {
    let n = 64;
    // Lanes straddle the chain's join and the ping-pong turn at 1.
    let xs: Vec<f64> = (0..n).map(|p| 0.01 + 0.98 * p as f64 / (n - 1) as f64).collect();
    let arc = arc_of(circle());
    let mut out = vec![0.0; 5 * n * 2 * WC];
    thermite::dispatch_dyn!(for<S> |xs: &[f64], arc: &ArcLength<Ellipse<f64, 2>, Vec<f64>, f64>, out: &mut [f64]| {
        wide_jets::<f64xN>(xs, arc, out)
    });
    let (ch, pp, bl, po) = (wide_chain(), wide_pp(), wide_blend(), wide_polar());
    for (p, &x) in xs.iter().enumerate() {
        let want = [
            coeffs::<_, 2, WC>(&ch, 2.0 * x),
            coeffs::<_, 2, WC>(&pp, 2.0 * x),
            coeffs::<_, 2, WC>(&bl, x),
            coeffs::<_, 2, WC>(&po, 2.0 * x),
            coeffs::<_, 2, WC>(&arc, x * arc.length()),
        ];
        for (q, w) in want.iter().enumerate() {
            for d in 0..2 {
                for k in 0..WC {
                    // Wide lanes fuse multiply-adds the scalar path rounds twice.
                    close(out[((q * n + p) * 2 + d) * WC + k], w[d][k], 1e-11, "wide vs 1-lane");
                }
            }
        }
    }
}

// ---- per-lane parameters mixed with scalar curves ----

const PL_R: f64 = 2.0;
const PL_C: usize = 4;

/// Per-lane offset `d_i` and per-lane scale `s_i` of one scalar circle of radius `PL_R`.
fn pl_offset(i: usize) -> f64 {
    0.1 + 0.02 * i as f64
}

fn pl_scale(i: usize) -> f64 {
    0.5 + 0.03 * i as f64
}

/// For lane `i`: `Offset(circle, d)` is the circle of radius `R - d` (left normal of a
/// counterclockwise circle points in), `Affine(circle, s I)` the circle of radius `s R`.
/// Normalized coefficients of `rho (cos, sin)(2 pi x)`: `rho (2 pi)^k / k!` times the
/// phase-shifted cosine/sine.
fn pl_circle_coeffs(rho: f64, x: f64) -> [[f64; PL_C]; 2] {
    let mut out = [[0.0; PL_C]; 2];
    let mut f = 1.0;
    for k in 0..PL_C {
        if k >= 2 {
            f *= k as f64;
        }
        let a = TAU * x + k as f64 * core::f64::consts::FRAC_PI_2;
        let s = rho * TAU.powi(k as i32) / f;
        out[0][k] = s * a.cos();
        out[1][k] = s * a.sin();
    }
    out
}

/// Lanes are curves: lane `i` evaluates its own offset and scaled circles at `xs[i]`,
/// built from one scalar-parameter circle (through `Vectorize`) and per-lane parameters. Writes jets
/// `[curve][i][d][k]` and lengths `[curve][i]`.
#[allow(clippy::chunks_exact_to_as_chunks)]
#[thermite::dispatch(V, outline)]
fn per_lane_curves<V: CurveVector<Element = f64>>(xs: &[f64], jets: &mut [f64], lens: &mut [f64]) {
    let n = xs.len();
    let circle = Ellipse::circle([0.0, 0.0], PL_R);
    let (mut dv, mut sv) = (vec![0.0; V::LANES], vec![0.0; V::LANES]);
    let mut buf = vec![0.0; V::LANES];
    for (c, x) in xs.chunks_exact(V::LANES).enumerate() {
        for l in 0..V::LANES {
            dv[l] = pl_offset(c * V::LANES + l);
            sv[l] = pl_scale(c * V::LANES + l);
        }
        let (d, s, x) = (V::from_slice(&dv), V::from_slice(&sv), V::from_slice(x));
        let off = Offset::new(Vectorize::<_, V>::new(circle), d);
        let sc = Affine::new(Vectorize::<_, V>::new(circle), [[s, V::ZERO], [V::ZERO, s]], [V::ZERO; 2]);
        let (jo, js) = (off.jet::<PL_C>(x), sc.jet::<PL_C>(x));
        for (q, j) in [jo, js].iter().enumerate() {
            for d in 0..2 {
                for k in 0..PL_C {
                    j.coords[d].c[k].copy_to_slice(&mut buf);
                    for l in 0..V::LANES {
                        jets[((q * n + c * V::LANES + l) * 2 + d) * PL_C + k] = buf[l];
                    }
                }
            }
        }
        for (q, len) in [CurveAt::<V, 2, V>::length(&off), CurveAt::<V, 2, V>::length(&sc)].iter().enumerate() {
            assert!(len.converged.all(), "per-lane length did not converge");
            len.value.copy_to_slice(&mut buf);
            lens[q * n + c * V::LANES..q * n + (c + 1) * V::LANES].copy_from_slice(&buf);
        }
    }
}

#[test]
fn per_lane_parameters_with_scalar_curves() {
    let n = 64;
    let xs: Vec<f64> = (0..n).map(|p| 0.013 + 0.97 * p as f64 / (n - 1) as f64).collect();
    let (mut jets, mut lens) = (vec![0.0; 2 * n * 2 * PL_C], vec![0.0; 2 * n]);
    // The same code at 1 lane (vector storage of width 1) and at the native width.
    for wide in [false, true] {
        jets.fill(f64::NAN);
        lens.fill(f64::NAN);
        if wide {
            thermite::dispatch_dyn!(for<S> |xs: &[f64], jets: &mut [f64], lens: &mut [f64]| {
                per_lane_curves::<f64xN>(xs, jets, lens)
            });
        } else {
            per_lane_curves::<S64>(&xs, &mut jets, &mut lens);
        }
        for (i, &x) in xs.iter().enumerate() {
            let rho = [PL_R - pl_offset(i), PL_R * pl_scale(i)];
            for q in 0..2 {
                let want = pl_circle_coeffs(rho[q], x);
                for d in 0..2 {
                    for k in 0..PL_C {
                        let got = jets[((q * n + i) * 2 + d) * PL_C + k];
                        let scale = rho[q] * TAU.powi(k as i32);
                        assert!(
                            (got - want[d][k]).abs() <= 1e-12 * scale,
                            "curve {q} lane {i} coord {d} order {k} (wide {wide}): {got:e} vs {:e}",
                            want[d][k]
                        );
                    }
                }
                let want_len = TAU * rho[q];
                close(lens[q * n + i], want_len, 1e-13, &format!("curve {q} lane {i} length (wide {wide})"));
            }
        }
    }
}

// ---- scalar-parameter curves joined with per-lane curves through Vectorize ----

const MX_C: usize = 3;

/// Lane `i`'s scale and translation of `line()`.
fn mx_scale(i: usize) -> f64 {
    0.75 + 0.05 * i as f64
}

fn mx_shift(i: usize) -> [f64; 2] {
    [0.1 * i as f64, -0.2 + 0.03 * i as f64]
}

/// Lane `i` of `Sum(Vectorize(circle), Affine(Vectorize(line), s_i I, t_i))` and of its
/// two parts evaluated on their own, true derivatives `[part][i][k][d]` for parts
/// `sum, circle, affine`. Then the circle's length three ways per lane: spread across
/// the lanes (scalar parameters), per lane through `Vectorize`, and `length_between`
/// through `Vectorize` with per-lane ends `[0, 1/2]`.
#[allow(clippy::chunks_exact_to_as_chunks)]
#[thermite::dispatch(V, outline)]
fn mixed_storage<V: CurveVector<Element = f64>>(xs: &[f64], jets: &mut [f64], lens: &mut [f64]) {
    let n = xs.len();
    let (mut sv, mut tx, mut ty) = (vec![0.0; V::LANES], vec![0.0; V::LANES], vec![0.0; V::LANES]);
    let mut buf = vec![0.0; V::LANES];
    for (c, x) in xs.chunks_exact(V::LANES).enumerate() {
        for l in 0..V::LANES {
            let i = c * V::LANES + l;
            sv[l] = mx_scale(i);
            [tx[l], ty[l]] = mx_shift(i);
        }
        let (s, x) = (V::from_slice(&sv), V::from_slice(x));
        let t = [V::from_slice(&tx), V::from_slice(&ty)];
        let per_lane = Affine::new(Vectorize::<_, V>::new(line()), [[s, V::ZERO], [V::ZERO, s]], t);
        let mixed = Sum::new(Vectorize::<_, V>::new(circle()), per_lane);
        let parts = [mixed.jet::<MX_C>(x), circle().jet::<MX_C>(x), per_lane.jet::<MX_C>(x)];
        for (q, j) in parts.iter().enumerate() {
            for k in 0..MX_C {
                let p = j.derivative(k);
                for d in 0..2 {
                    p[d].copy_to_slice(&mut buf);
                    for l in 0..V::LANES {
                        jets[((q * n + c * V::LANES + l) * MX_C + k) * 2 + d] = buf[l];
                    }
                }
            }
        }
        let lanes = Vectorize::<_, V>::new(circle());
        let half = V::HALF;
        let ls = [
            CurveAt::<V, 2, f64>::length(&circle()),
            CurveAt::<V, 2, V>::length(&lanes),
            CurveAt::<V, 2, V>::length_between(&lanes, V::ZERO, half),
        ];
        for (q, len) in ls.iter().enumerate() {
            assert!(len.converged.all(), "length {q} did not converge");
            len.value.copy_to_slice(&mut buf);
            lens[q * n + c * V::LANES..q * n + (c + 1) * V::LANES].copy_from_slice(&buf);
        }
    }
}

#[test]
fn vectorize_joins_scalar_and_per_lane_curves() {
    let n = 64;
    let xs: Vec<f64> = (0..n).map(|p| 0.021 + 0.95 * p as f64 / (n - 1) as f64).collect();
    let (mut jets, mut lens) = (vec![0.0; 3 * n * MX_C * 2], vec![0.0; 3 * n]);
    for wide in [false, true] {
        jets.fill(f64::NAN);
        lens.fill(f64::NAN);
        if wide {
            thermite::dispatch_dyn!(for<S> |xs: &[f64], jets: &mut [f64], lens: &mut [f64]| {
                mixed_storage::<f64xN>(xs, jets, lens)
            });
        } else {
            mixed_storage::<S64>(&xs, &mut jets, &mut lens);
        }
        let at = |q: usize, i: usize, k: usize, d: usize| jets[((q * n + i) * MX_C + k) * 2 + d];
        for (i, &x) in xs.iter().enumerate() {
            let (s, t) = (mx_scale(i), mx_shift(i));
            for k in 0..MX_C {
                // s (LA + (LB - LA) x) + t, differentiated k times.
                let line_k = |d: usize| match k {
                    0 => s * (LA[d] + (LB[d] - LA[d]) * x) + t[d],
                    1 => s * (LB[d] - LA[d]),
                    _ => 0.0,
                };
                let circ = circle_d(x, k);
                let scale = R * TAU.powi(k as i32);
                for d in 0..2 {
                    let what = |p: &str| format!("{p} lane {i} order {k} coord {d} (wide {wide})");
                    close(at(1, i, k, d), circ[d], 1e-13 * scale, &what("circle"));
                    close(at(2, i, k, d), line_k(d), 1e-14, &what("affine"));
                    // The sum is lane by lane the sum of the parts evaluated separately.
                    let sum = at(1, i, k, d) + at(2, i, k, d);
                    close(at(0, i, k, d), sum, 4.0 * f64::EPSILON, &what("sum"));
                }
            }
            // Circumference 2 pi R, half of it over [0, 1/2].
            let what = |p: &str| format!("{p} length lane {i} (wide {wide})");
            close(lens[i], TAU * R, 1e-13, &what("spread"));
            close(lens[n + i], TAU * R, 1e-13, &what("per-lane"));
            close(lens[2 * n + i], TAU * R / 2.0, 1e-13, &what("per-lane half"));
        }
    }
}
