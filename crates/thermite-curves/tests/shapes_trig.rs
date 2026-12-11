//! `Line`, `Ellipse` and `Helix` against closed forms written out here in f64
//! with std trig, and against geometric invariants (curvature, torsion, arc
//! length) through the crate's generic algorithms.

#![allow(clippy::needless_range_loop)]

use std::f64::consts::{FRAC_PI_2, TAU};

use thermite::prelude::*;
use thermite_curves::shapes::{Ellipse, Helix, Line};
use thermite_curves::{CurveAt, CurveVector, Jet, arc_length, arc_length_intervals};

type S64 = Vector<f64>;
type Pt3 = [f64; 3];

const EPS: f64 = f64::EPSILON;

fn grid() -> Vec<f64> {
    let mut xs: Vec<f64> = (0..=16).map(|i| i as f64 / 16.0).collect();
    xs.extend([0.037, 0.3712, 0.61803, 0.9921]);
    xs
}

fn v(x: f64) -> S64 {
    S64::splat(x)
}

fn norm<const D: usize>(p: [f64; D]) -> f64 {
    p.iter().map(|a| a * a).sum::<f64>().sqrt()
}

/// `jerk` through `pop` on a circle of radius `r` over one turn: the `k`-th derivative is
/// `$w^k r (\cos(\theta + k\pi/2), \sin(\theta + k\pi/2))$`, `$w = 2\pi$`, `$\theta = w x$`.
#[test]
fn circle_higher_derivatives() {
    let r = 1.75;
    let c = Ellipse::circle([0.0, 0.0], r);
    for &x in &grid() {
        let j = c.jet::<7>(v(x));
        let got = [j.jerk(), j.snap(), j.crackle(), j.pop()];
        for (i, g) in got.iter().enumerate() {
            let k = i + 3;
            let theta = TAU * x + k as f64 * FRAC_PI_2;
            let scale = TAU.powi(k as i32) * r;
            let want = [scale * theta.cos(), scale * theta.sin()];
            for d in 0..2 {
                let e = g[d].extract::<0>();
                assert!((e - want[d]).abs() <= 1e-12 * scale, "order {k} x {x} d{d}: {e} vs {}", want[d]);
            }
        }
    }
}

fn jet_at<K: CurveAt<S64, D, f64>, const D: usize, const C: usize>(k: &K, x: f64) -> Jet<S64, D, C> {
    k.jet::<C>(v(x))
}

fn deriv<const D: usize, const C: usize>(j: &Jet<S64, D, C>, k: usize) -> [f64; D] {
    let p = j.derivative(k);
    let mut o = [0.0; D];
    for d in 0..D {
        o[d] = p[d].extract::<0>();
    }
    o
}

/// The closed form of an elliptic arc's `k`-th derivative:
/// `w^k (u cos(theta + k pi/2) + v sin(theta + k pi/2))`, plus `c` at `k = 0`.
struct EllipseRef<const D: usize> {
    c: [f64; D],
    u: [f64; D],
    v: [f64; D],
    th0: f64,
    th1: f64,
}

impl<const D: usize> EllipseRef<D> {
    fn deriv(&self, x: f64, k: usize) -> [f64; D] {
        let w = self.th1 - self.th0;
        let phi = self.th0 + w * x + k as f64 * FRAC_PI_2;
        let (s, c) = phi.sin_cos();
        let wk = w.powi(k as i32);
        let mut o = [0.0; D];
        for d in 0..D {
            o[d] = wk * (self.u[d] * c + self.v[d] * s) + if k == 0 { self.c[d] } else { 0.0 };
        }
        o
    }

    /// Size of the `k`-th derivative's terms, the scale its rounding error
    /// is measured against.
    fn scale(&self, k: usize) -> f64 {
        let w = (self.th1 - self.th0).abs();
        let mut m = w.powi(k as i32) * (norm(self.u) + norm(self.v));
        if k == 0 {
            m += norm(self.c);
        }
        m
    }
}

/// The derivative error is dominated by the angle: `theta / pi` rounds to
/// within `eps (|theta_0| + |w|)` and the reference's `theta + k pi/2` to
/// `eps (|theta| + k pi/2)`, each moving the value by that times its scale.
/// `w^k / k!` and the `k!` back out add `~2k eps`. 16 eps per unit of those
/// covers the sum with room to spare.
fn deriv_tol(scale: f64, th0: f64, w: f64, k: usize) -> f64 {
    16.0 * EPS * scale * (1.0 + th0.abs() + 2.0 * w.abs() + 2.0 * k as f64)
}

fn check_close<const D: usize>(got: [f64; D], want: [f64; D], tol: f64, what: &str) {
    for d in 0..D {
        assert!(
            (got[d] - want[d]).abs() <= tol,
            "{what} coord {d}: got {}, want {}, tol {tol:e}",
            got[d],
            want[d]
        );
    }
}

fn check_ellipse<const D: usize>(e: &Ellipse<f64, D>, r: &EllipseRef<D>, name: &str) {
    let w = r.th1 - r.th0;
    for x in grid() {
        let j: Jet<S64, D, 8> = jet_at(e, x);
        for k in 0..8 {
            let tol = deriv_tol(r.scale(k), r.th0, w, k);
            check_close(deriv(&j, k), r.deriv(x, k), tol, &format!("{name} x={x} k={k}"));
        }
    }
}

fn general_3d() -> (Ellipse<f64, 3>, EllipseRef<3>) {
    let (c, u, w) = ([0.5, -1.0, 2.0], [1.5, 0.25, -0.5], [-0.3, 0.8, 1.1]);
    (
        Ellipse::new(c, u, w, 0.3, 2.1),
        EllipseRef { c, u, v: w, th0: 0.3, th1: 2.1 },
    )
}

#[test]
fn ellipse_derivatives_match_closed_form() {
    let (e, r) = general_3d();
    check_ellipse(&e, &r, "general 3d");

    let (c, u, w) = ([0.0, 1.0, -1.0, 0.25], [0.7, -0.2, 0.1, 0.9], [0.0, 1.3, -0.4, 0.2]);
    check_ellipse(
        &Ellipse::new(c, u, w, 1.0, -2.5),
        &EllipseRef { c, u, v: w, th0: 1.0, th1: -2.5 },
        "reversed 4d",
    );

    check_ellipse(
        &Ellipse::circle([1.0, -0.5], 2.5),
        &EllipseRef { c: [1.0, -0.5], u: [2.5, 0.0], v: [0.0, 2.5], th0: 0.0, th1: TAU },
        "circle",
    );
    check_ellipse(
        &Ellipse::arc([0.0, 0.0], 1.75, 0.4, 2.9),
        &EllipseRef { c: [0.0, 0.0], u: [1.75, 0.0], v: [0.0, 1.75], th0: 0.4, th1: 2.9 },
        "arc",
    );
    check_ellipse(
        &Ellipse::axis_aligned([0.2, 0.1], 3.0, 1.25),
        &EllipseRef { c: [0.2, 0.1], u: [3.0, 0.0], v: [0.0, 1.25], th0: 0.0, th1: TAU },
        "axis aligned",
    );

    // Semi-axis rx along angle phi, ry along phi + pi/2.
    let phi: f64 = 0.7;
    let (rx, ry) = (3.0, 1.25);
    let u = [rx * phi.cos(), rx * phi.sin()];
    let w = [-ry * phi.sin(), ry * phi.cos()];
    check_ellipse(
        &Ellipse::rotated([0.2, 0.1], rx, ry, phi),
        &EllipseRef { c: [0.2, 0.1], u, v: w, th0: 0.0, th1: TAU },
        "rotated",
    );
    check_ellipse(
        &Ellipse::rotated_arc([0.2, 0.1], rx, ry, phi, -0.5, 1.5),
        &EllipseRef { c: [0.2, 0.1], u, v: w, th0: -0.5, th1: 1.5 },
        "rotated arc",
    );
}

#[test]
fn line_derivatives_match_closed_form() {
    let (a, b) = ([1.0, -2.0, 0.5], [3.0, 1.0, -1.5]);
    let line = Line::new(a, b);
    for x in grid() {
        let j: Jet<S64, 3, 8> = jet_at(&line, x);
        let pos = [a[0] + (b[0] - a[0]) * x, a[1] + (b[1] - a[1]) * x, a[2] + (b[2] - a[2]) * x];
        // Lerp vs the reference's FMA-free form: a couple of ulps of 3.
        check_close(deriv(&j, 0), pos, 4.0 * 3.0 * EPS, &format!("line pos x={x}"));
        assert_eq!(deriv(&j, 1), [2.0, 3.0, -2.0], "line velocity x={x}");
        for k in 2..8 {
            assert_eq!(deriv(&j, k), [0.0; 3], "line k={k} x={x}");
        }
    }
    // Exact at both ends.
    assert_eq!(deriv(&jet_at::<_, 3, 1>(&line, 0.0), 0), a);
    assert_eq!(deriv(&jet_at::<_, 3, 1>(&line, 1.0), 0), b);
}

struct HelixRef {
    base: Pt3,
    axis: Pt3,
    u: Pt3,
    v: Pt3,
    radius: f64,
    pitch: f64,
    turns: f64,
    phase: f64,
}

impl HelixRef {
    /// `r = b + R (u cos theta + v sin theta) + p n x a`, `theta = phase + 2 pi n x`.
    fn deriv(&self, x: f64, k: usize) -> Pt3 {
        let w = TAU * self.turns;
        let (s, c) = (self.phase + w * x + k as f64 * FRAC_PI_2).sin_cos();
        let rk = self.radius * w.powi(k as i32);
        let lin = match k {
            0 => self.pitch * self.turns * x,
            1 => self.pitch * self.turns,
            _ => 0.0,
        };
        let mut o = [0.0; 3];
        for d in 0..3 {
            o[d] = rk * (self.u[d] * c + self.v[d] * s) + lin * self.axis[d] + if k == 0 { self.base[d] } else { 0.0 };
        }
        o
    }
}

fn helix_frame() -> (Helix<f64>, HelixRef) {
    let r = HelixRef {
        base: [1.0, 2.0, 3.0],
        axis: [0.0, 0.0, 1.0],
        u: [1.0, 0.0, 0.0],
        v: [0.0, 1.0, 0.0],
        radius: 1.5,
        pitch: -0.8,
        turns: 2.5,
        phase: 0.6,
    };
    (
        Helix::with_frame(r.base, r.axis, r.u, r.v, r.radius, r.pitch, r.turns, r.phase),
        r,
    )
}

fn helix_tilted() -> Helix<f64> {
    Helix::new([0.5, -1.0, 2.0], [1.0, 2.0, -2.0], 1.2, 0.9, 3.0)
}

#[test]
fn helix_derivatives_match_closed_form() {
    let (h, r) = helix_frame();
    let w = TAU * r.turns;
    for x in grid() {
        let j: Jet<S64, 3, 8> = jet_at(&h, x);
        for k in 0..8 {
            let mut scale = r.radius * w.powi(k as i32);
            if k <= 1 {
                scale += (r.pitch * r.turns).abs() + if k == 0 { norm(r.base) } else { 0.0 };
            }
            let tol = deriv_tol(scale, r.phase, w, k);
            check_close(deriv(&j, k), r.deriv(x, k), tol, &format!("helix x={x} k={k}"));
        }
    }
}

/// The tilted helix's frame is built internally, so check what it must
/// satisfy: the start is `R` from the base, perpendicular to the axis, and
/// whole turns end one rise along the axis.
#[test]
fn helix_built_frame() {
    let h = helix_tilted();
    let base = h.base();
    let a = h.axis();
    let len = 3.0; // |(1, 2, -2)|
    check_close(a, [1.0 / len, 2.0 / len, -2.0 / len], 2.0 * EPS, "unit axis");

    let p0 = h.eval(v(0.0)).0.map(|c| c.extract::<0>());
    let p1 = h.eval(v(1.0)).0.map(|c| c.extract::<0>());
    let off = [p0[0] - base[0], p0[1] - base[1], p0[2] - base[2]];
    assert!((norm(off) - 1.2).abs() <= 8.0 * EPS, "start radius {}", norm(off));
    let along: f64 = (0..3).map(|d| off[d] * a[d]).sum();
    assert!(along.abs() <= 8.0 * EPS, "start not perpendicular: {along}");
    // 3 whole turns: sincos_pi(6) is exact, so only the axial term moves.
    let rise = 0.9 * 3.0;
    let want = [p0[0] + rise * a[0], p0[1] + rise * a[1], p0[2] + rise * a[2]];
    check_close(p1, want, 16.0 * EPS * 4.0, "end after whole turns");
}

/// Lower orders are the leading coefficients of higher ones, and the cheap
/// `eval` override runs the same arithmetic as the jet.
fn check_truncation<K: CurveAt<S64, D, f64>, const D: usize>(k: &K, name: &str) {
    for x in grid() {
        let x = v(x);
        let (j3, j7) = (k.jet::<3>(x), k.jet::<7>(x));
        for d in 0..D {
            for c in 0..3 {
                assert_eq!(
                    j3.coords[d].c[c].extract::<0>().to_bits(),
                    j7.coords[d].c[c].extract::<0>().to_bits(),
                    "{name} coord {d} coefficient {c}"
                );
            }
            assert_eq!(k.eval(x)[d].extract::<0>().to_bits(), j3.coords[d].c[0].extract::<0>().to_bits(), "{name} eval");
            assert_eq!(
                k.jet::<2>(x).velocity()[d].extract::<0>().to_bits(),
                j3.coords[d].c[1].extract::<0>().to_bits(),
                "{name} velocity"
            );
        }
    }
}

#[test]
fn low_orders_are_truncations() {
    check_truncation(&Line::new([1.0, -2.0, 0.5], [3.0, 1.0, -1.5]), "line");
    check_truncation(&general_3d().0, "ellipse");
    check_truncation(&Ellipse::circle([1.0, -0.5], 2.5), "circle");
    check_truncation(&helix_frame().0, "helix");
    check_truncation(&helix_tilted(), "tilted helix");
}

fn length<K: CurveAt<S64, D, f64>, const D: usize>(k: &K) -> f64 {
    let sub = 16;
    let m = arc_length_intervals(k, sub);
    let (mut s, mut c) = (vec![0.0; m + 1], vec![0.0; 4 * m]);
    arc_length::<S64, D>(k, sub, &mut s, &mut c).value
}

fn rel_close(got: f64, want: f64, rtol: f64, what: &str) {
    assert!((got - want).abs() <= rtol * want.abs(), "{what}: got {got}, want {want}");
}

// Constant-speed curves make every quadrature panel exact, so the
// lengths carry only the rounding of 16 interval sums: 64 eps relative.
// Curvature and torsion are a few products and one root of well-separated
// terms (no cancellation away from straight pieces): 64 eps relative.
const GEO: f64 = 64.0 * EPS;

#[test]
fn circle_and_arc_geometry() {
    let r = 2.5;
    let c = Ellipse::circle([1.0, -0.5], r);
    let arc = Ellipse::arc([0.3, 0.2], 1.75, 0.4, 2.9);
    let back = Ellipse::arc([0.0, 0.0], 0.8, 3.0, -1.0);
    for x in grid() {
        let j: Jet<S64, 2, 3> = jet_at(&c, x);
        rel_close(j.curvature().extract::<0>(), 1.0 / r, GEO, "circle curvature");
        rel_close(j.signed_curvature().extract::<0>(), 1.0 / r, GEO, "circle signed curvature");
        let j: Jet<S64, 2, 3> = jet_at(&arc, x);
        rel_close(j.curvature().extract::<0>(), 1.0 / 1.75, GEO, "arc curvature");
        let j: Jet<S64, 2, 3> = jet_at(&back, x);
        rel_close(j.signed_curvature().extract::<0>(), -1.0 / 0.8, GEO, "clockwise arc signed curvature");
    }
    rel_close(length(&c), TAU * r, GEO, "circle length");
    rel_close(length(&arc), 1.75 * 2.5, GEO, "arc length");
    rel_close(length(&back), 0.8 * 4.0, GEO, "clockwise arc length");

    // A full turn closes: the end angle is exactly 2 half-turns.
    let (p0, p1) = (c.eval(v(0.0)), c.eval(v(1.0)));
    for d in 0..2 {
        assert_eq!(p0[d].extract::<0>(), p1[d].extract::<0>(), "circle closes");
    }
}

#[test]
fn ellipse_curvature() {
    // kappa = a b / (a^2 sin^2 t + b^2 cos^2 t)^(3/2) at parameter angle t,
    // the same for any rotation.
    let (a, b) = (3.0, 1.25);
    let kappa = |t: f64| a * b / (a * a * t.sin().powi(2) + b * b * t.cos().powi(2)).powf(1.5);
    let aligned = Ellipse::axis_aligned([0.2, 0.1], a, b);
    let rotated = Ellipse::rotated([-1.0, 4.0], a, b, 2.2);
    for x in grid() {
        let want = kappa(TAU * x);
        for (e, name) in [(&aligned, "aligned"), (&rotated, "rotated")] {
            let j: Jet<S64, 2, 3> = jet_at(e, x);
            rel_close(j.curvature().extract::<0>(), want, GEO, name);
            rel_close(j.signed_curvature().extract::<0>(), want, GEO, name);
        }
    }
}

#[test]
fn helix_geometry() {
    let (framed, r) = helix_frame();
    let cases = [
        (framed, r.radius, r.pitch, r.turns, "framed"),
        (helix_tilted(), 1.2, 0.9, 3.0, "tilted"),
    ];
    for (h, radius, pitch, turns, name) in cases {
        let c = pitch / TAU;
        let den = radius * radius + c * c;
        for x in grid() {
            let j: Jet<S64, 3, 4> = jet_at(&h, x);
            rel_close(j.curvature().extract::<0>(), radius / den, GEO, name);
            rel_close(j.torsion().extract::<0>(), c / den, GEO, name);
        }
        let want = turns * ((TAU * radius).powi(2) + pitch * pitch).sqrt();
        rel_close(length(&h), want, GEO, name);
    }
}

#[test]
fn line_geometry() {
    let (a, b) = ([1.0, -2.0, 0.5], [3.0, 1.0, -1.5]);
    let line = Line::new(a, b);
    for x in grid() {
        let j: Jet<S64, 3, 3> = jet_at(&line, x);
        assert_eq!(j.curvature().extract::<0>(), 0.0);
    }
    rel_close(length(&line), 17.0f64.sqrt(), GEO, "line length");
}

// ---- wide vs 1-lane ----

const ORDER: usize = 7;

fn shapes() -> (Line<f64, 3>, Ellipse<f64, 3>, Helix<f64>) {
    (Line::new([1.0, -2.0, 0.5], [3.0, 1.0, -1.5]), general_3d().0, helix_tilted())
}

#[inline(always)]
fn put<V: CurveVector<Element = f64>>(j: &Jet<V, 3, ORDER>, out: &mut [f64], shape: usize, n: usize, i: usize) {
    for d in 0..3 {
        for k in 0..ORDER {
            let at = ((shape * 3 + d) * ORDER + k) * n + i;
            j.coords[d].c[k].copy_to_slice(&mut out[at..at + V::LANES]);
        }
    }
}

#[thermite::dispatch(V, outline)]
fn all_jets<V: CurveVector<Element = f64>>(xs: &[f64], out: &mut [f64]) {
    let (line, ellipse, helix) = shapes();
    let n = xs.len();
    let mut i = 0;
    while i + V::LANES <= n {
        let x = V::from_slice(&xs[i..]);
        put(&line.jet::<ORDER>(x), out, 0, n, i);
        put(&ellipse.jet::<ORDER>(x), out, 1, n, i);
        put(&helix.jet::<ORDER>(x), out, 2, n, i);
        i += V::LANES;
    }
}

#[test]
fn wide_matches_one_lane() {
    let xs: Vec<f64> = (0..1024).map(|i| i as f64 / 1023.0).collect();
    let n = xs.len();
    let len = 3 * 3 * ORDER * n;
    let mut one = vec![0.0; len];
    all_jets::<S64>(&xs, &mut one);
    for run in 0..2 {
        let mut wide = vec![0.0; len];
        if run == 0 {
            thermite::dispatch_dyn!(for<S> |xs: &[f64], wide: &mut [f64]| {
                all_jets::<f64xN>(xs, wide);
            });
        } else {
            thermite::dispatch_dyn!(for<S> |xs: &[f64], wide: &mut [f64]| {
                all_jets::<f64x8>(xs, wide);
            });
        }
        // mul_adde fuses on wide backends and not on the 1-lane one. The
        // angle rounds to within eps |theta / pi| (at most 6 half-turns here),
        // moving each value by up to ~20 eps of its row's scale. 256 eps of
        // the largest value in the row covers that and the coefficient FMAs.
        for row in 0..len / n {
            let scale = one[row * n..(row + 1) * n].iter().fold(0.0f64, |m, a| m.max(a.abs()));
            let tol = 256.0 * EPS * scale;
            for i in 0..n {
                let (a, b) = (one[row * n + i], wide[row * n + i]);
                assert!((a - b).abs() <= tol, "run {run} row {row} at {}: {a} vs {b}", xs[i]);
            }
        }
    }
}
