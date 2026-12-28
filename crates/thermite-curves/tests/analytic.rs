//! `AnalyticCurve`: every shape's and combinator's hand-written jet against
//! the jet of its own position formula (Taylor-mode autodiff, an independent
//! derivation of the same derivatives), plus user-defined analytic curves
//! getting the `Curve` toolkit (curvature, torsion, frames, arc length).

#![allow(clippy::needless_range_loop)]

use core::f64::consts::{PI, TAU};

use thermite::prelude::*;
use thermite_curves::combinators::{
    Affine, Blend, Chain, ChainN, Graph, Offset, PingPong, Polar, Repeat, Reparam, Rescale, Reverse, Sum, Trim,
};
use thermite_curves::shapes::{Bezier, Constant, Ellipse, Helix, Line, RationalBezier};
use thermite::into_vector::promote_value;
use thermite_curves::{
    Analytic, AnalyticCurve, Curve, CurveAt, CurveNumber, CurveVector, Integral, arc_length, arc_length_intervals, curve_length,
    rotation_minimizing,
};

type S64 = Vector<f64>;

/// Lane 0 of a per-lane length.
fn lane0(r: Integral<S64, <S64 as GenericVector>::Mask>) -> Integral<f64, bool> {
    Integral {
        value: r.value.extract::<0>(),
        error: r.error.extract::<0>(),
        l1: r.l1.extract::<0>(),
        levels: r.levels,
        converged: r.converged.all(),
        outcome: r.outcome,
    }
}

/// Coefficients compared: orders 0 through `C - 1`.
const C: usize = 7;

/// The hand jet against the analytic jet, coefficient by coefficient, scaled
/// by the largest coefficient of that order (cancellation inside one order
/// is relative to the order's size, not the entry's), and `eval` against
/// `position`.
fn oracle<K, const D: usize>(curve: &K, xs: &[f64], tol: f64, what: &str)
where
    K: CurveAt<S64, D, f64> + AnalyticCurve<f64, D>,
{
    for &x in xs {
        let hand = curve.jet::<C>(S64::splat(x));
        let auto = curve.analytic_jet::<_, C>(S64::splat(x));
        for k in 0..C {
            let mut scale = 1.0f64;
            for d in 0..D {
                scale = scale.max(auto.coords[d].c[k].extract::<0>().abs());
            }
            for d in 0..D {
                let (h, a) = (hand.coords[d].c[k].extract::<0>(), auto.coords[d].c[k].extract::<0>());
                assert!(
                    (h - a).abs() <= tol * scale,
                    "{what}: x = {x}, coord {d}, order {k}: hand {h:e}, analytic {a:e}"
                );
            }
        }
        let (p, q) = (curve.eval(S64::splat(x)), curve.position(S64::splat(x)));
        for d in 0..D {
            let (p, q) = (p[d].extract::<0>(), q[d].extract::<0>());
            assert!((p - q).abs() <= tol * q.abs().max(1.0), "{what}: position at {x}: {p:e} vs {q:e}");
        }
    }
}

/// Interior points of `[lo, hi]`, avoiding the ends and midpoint.
fn pts(lo: f64, hi: f64) -> Vec<f64> {
    (0..9).map(|i| lo + (hi - lo) * (0.03 + 0.107 * i as f64)).collect()
}

fn circle() -> Ellipse<f64, 2> {
    Ellipse::circle([0.25, -0.5], 1.5)
}

fn bezier2() -> Bezier<f64, 2, 4> {
    Bezier::new::<S64>([[0.0, 0.0], [0.5, 1.0], [1.5, -0.5], [2.0, 0.25]])
}

fn bezier1() -> Bezier<f64, 1, 4> {
    Bezier::new::<S64>([[0.1], [0.9], [0.2], [0.8]])
}

fn helix() -> Helix<f64> {
    Helix::new([0.5, -0.25, 1.0], [0.3, -0.2, 1.0], 1.25, 0.6, 1.5)
}

// ---- shapes ----

#[test]
fn shapes_match_their_formulas() {
    let x = pts(0.0, 1.0);
    oracle(&Line::new([1.0, -2.0, 0.5], [3.0, 5.0, -1.0]), &x, 1e-15, "line");
    oracle(&Constant::new([1.0, -2.0]), &x, 0.0, "constant");
    oracle(&circle(), &x, 1e-13, "circle");
    oracle(
        &Ellipse::new([0.0, 1.0, 2.0], [1.0, 0.5, 0.0], [0.0, 0.25, 2.0], 0.3, 2.9),
        &x,
        1e-13,
        "3d elliptic arc",
    );
    oracle(&helix(), &x, 1e-12, "helix");
    oracle(&bezier2(), &x, 1e-13, "cubic bezier");
    let pts13: [[f64; 2]; 13] = core::array::from_fn(|i| {
        let t = i as f64;
        [t * 0.25 - 1.0, (t * 0.7).sin()]
    });
    // Degree 12 (de Casteljau path): coefficients grow like binom(12, k).
    oracle(&Bezier::new::<S64>(pts13), &x, 1e-11, "degree-12 bezier");
    oracle(
        &RationalBezier::circular_arc::<S64>([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        &x,
        1e-12,
        "rational circular arc",
    );
    oracle(
        &RationalBezier::new::<S64>([[0.0, 0.0], [1.0, 2.0], [2.0, -1.0], [3.0, 0.5]], [1.0, 0.5, 2.0, 0.75]),
        &x,
        1e-11,
        "rational cubic",
    );
}

// ---- combinators ----

#[test]
fn transforms_match_their_formulas() {
    let x = pts(0.0, 1.0);
    let m = [[1.0, 0.5, -2.0], [0.25, -1.0, 3.0]];
    oracle(&Affine::new(helix(), m, [3.0, -1.5]), &x, 1e-12, "affine 3d -> 2d");
    oracle(&Reverse::new::<S64, _>(bezier2()), &x, 1e-13, "reverse");
    oracle(&Trim::new::<S64, _>(helix(), 0.2, 0.7), &x, 1e-12, "trim");
    oracle(&Rescale::new::<S64, _>(circle(), -1.0, 3.0), &pts(-1.0, 3.0), 1e-13, "rescale");
    oracle(&Reparam::new(circle(), Line::new([0.1], [0.8])), &x, 1e-13, "reparam by line");
    oracle(&Reparam::new(helix(), bezier1()), &x, 1e-12, "reparam by cubic");
    oracle(&Graph::new(bezier1()), &x, 1e-13, "graph");
    oracle(&Polar::new(bezier1()), &x, 1e-13, "polar");
}

#[test]
fn mixes_match_their_formulas() {
    let x = pts(0.0, 1.0);
    let line = Line::new([-1.0, 0.5], [2.0, 1.25]);
    oracle(&Sum::new(circle(), bezier2()), &x, 1e-13, "sum");
    oracle(&Blend::new(circle(), line, Constant::new([0.3])), &x, 1e-13, "blend constant");
    oracle(&Blend::new(circle(), bezier2(), bezier1()), &x, 1e-12, "blend cubic weight");
    oracle(
        &Blend::per_coordinate(circle(), bezier2(), Line::new([0.0, 1.0], [1.0, 0.25])),
        &x,
        1e-12,
        "blend per coordinate",
    );
}

#[test]
fn offsets_match_their_formulas() {
    let x = pts(0.0, 1.0);
    oracle(&Offset::new(circle(), 0.4), &x, 1e-12, "offset circle");
    // Non-constant speed: the normal's series is a real quotient here.
    oracle(&Offset::new(bezier2(), -0.3), &x, 1e-10, "offset bezier");
    // A monotone cubic map (the offset needs r' != 0, and `bezier1` turns back).
    // Its speed still varies, and the series reciprocal of |r'| amplifies
    // rounding like (m''/m')^k between the two routes.
    let map = Bezier::new::<S64>([[0.1], [0.3], [0.8], [0.9]]);
    oracle(&Offset::new(Reparam::new(circle(), map), 0.2), &x, 1e-10, "offset reparam");
}

#[test]
fn pieces_match_their_formulas() {
    let arc = Ellipse::arc([3.0, 0.0], 1.0, 0.0, 2.0);
    let ch = Chain::new::<S64, 2>(bezier2(), arc);
    // Domain [0, 2], join at 1.
    let x: Vec<f64> = pts(0.0, 2.0).into_iter().filter(|x| (x - 1.0).abs() > 1e-3).collect();
    oracle(&ch, &x, 1e-12, "chain");
    let chn = ChainN::new::<S64, 2>([circle(), Ellipse::arc([1.0, 1.0], 0.5, 1.0, 4.0), circle()]);
    let x: Vec<f64> = pts(0.0, 3.0)
        .into_iter()
        .filter(|x| (x - 1.0).abs() > 1e-3 && (x - 2.0).abs() > 1e-3)
        .collect();
    oracle(&chn, &x, 1e-12, "chain n");
    let rep = Repeat::new::<S64, 2>(bezier2(), 3);
    let x: Vec<f64> = pts(0.0, 3.0).into_iter().filter(|x| (x - x.round()).abs() > 1e-3).collect();
    oracle(&rep, &x, 1e-12, "repeat");
    let pp = PingPong::new::<S64, 2>(bezier2(), 3);
    oracle(&pp, &x, 1e-12, "ping-pong");
}

// ---- user-defined analytic curves ----

/// `(sin(a t), sin(b t + phi))`, written once.
#[derive(Clone, Copy)]
struct Lissajous {
    a: f64,
    b: f64,
    phi: f64,
}

impl AnalyticCurve<f64, 2> for Lissajous {
    fn position<T: CurveNumber<f64>>(&self, t: T) -> [T; 2] {
        [(promote_value::<T>(self.a) * t).sin(), promote_value::<T>(self.b).mul_adde(t, promote_value::<T>(self.phi)).sin()]
    }
}

/// `(R cos t, R sin t, c t)`, written once.
#[derive(Clone, Copy)]
struct UserHelix {
    r: f64,
    c: f64,
}

impl AnalyticCurve<f64, 3> for UserHelix {
    fn position<T: CurveNumber<f64>>(&self, t: T) -> [T; 3] {
        let (s, c) = t.sin_cos();
        let r = promote_value::<T>(self.r);
        [r * c, r * s, promote_value::<T>(self.c) * t]
    }
}

#[test]
fn user_lissajous_curvature_and_length() {
    let liss = Lissajous { a: 3.0, b: 2.0, phi: 0.7 };
    let curve = Analytic::on(liss, 0.0, TAU);
    let (a, b, phi) = (liss.a, liss.b, liss.phi);
    for p in 0..50 {
        let t = TAU * (p as f64 + 0.37) / 50.0;
        let (x1, x2) = (a * (a * t).cos(), -a * a * (a * t).sin());
        let (y1, y2) = (b * (b * t + phi).cos(), -b * b * (b * t + phi).sin());
        let sp2 = x1 * x1 + y1 * y1;
        let want = (x1 * y2 - y1 * x2) / (sp2 * sp2.sqrt());
        let got = curve.jet::<3>(S64::splat(t)).signed_curvature().extract::<0>();
        assert!((got - want).abs() <= 1e-11 * want.abs().max(1.0), "curvature at {t}: {got} vs {want}");
    }
    // Length vs composite Simpson on the closed-form speed (error ~h^4 at
    // h = 2 pi / 2e5, far below the tolerance).
    let speed = |t: f64| (a * (a * t).cos()).hypot(b * (b * t + phi).cos());
    let n = 200_000;
    let h = TAU / n as f64;
    let mut sum = speed(0.0) + speed(TAU);
    for i in 1..n {
        sum += speed(i as f64 * h) * if i % 2 == 1 { 4.0 } else { 2.0 };
    }
    let want = sum * h / 3.0;
    let sub = 256;
    let m = arc_length_intervals::<f64, 2>(&curve, sub);
    let (mut knots, mut coeffs) = (vec![0.0; m + 1], vec![0.0; 4 * m]);
    let got = arc_length::<S64, _>(&curve, sub, &mut knots, &mut coeffs).value;
    assert!((got - want).abs() <= 1e-9 * want, "length {got} vs {want}");
    // The reference's summation rounding is ~1e-13 relative.
    let whole = lane0(CurveAt::<S64, 2, f64>::length(&curve));
    assert!(whole.converged, "length converged");
    assert!((whole.value - want).abs() <= 1e-11 * want, "length() {} vs {want}", whole.value);
}

#[test]
fn user_helix_frenet_and_frames() {
    let (r, c) = (1.0, 0.3);
    let curve = Analytic::on(UserHelix { r, c }, 0.0, TAU);
    let w2 = r * r + c * c;
    for p in 0..20 {
        let t = TAU * (p as f64 + 0.5) / 20.0;
        let j = curve.jet::<4>(S64::splat(t));
        let kappa = j.curvature().extract::<0>();
        let tau = j.torsion().extract::<0>();
        assert!((kappa - r / w2).abs() <= 1e-13, "helix curvature {kappa}");
        assert!((tau - c / w2).abs() <= 1e-13, "helix torsion {tau}");
    }
    // Rotation-minimizing frames: in the Frenet basis (N, B) the up vector's
    // angle runs at d(theta)/ds = -tau (from r' parallel to T), so
    // theta(s) = -tau s with s = sqrt(R^2 + c^2) t, seeding up = N(0).
    let n = 2001;
    let xs: Vec<f64> = (0..n).map(|i| TAU * i as f64 / (n - 1) as f64).collect();
    let (mut u0, mut u1, mut u2) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    rotation_minimizing::<S64, _>(&curve, &xs, [-1.0, 0.0, 0.0], [&mut u0, &mut u1, &mut u2]);
    let w = w2.sqrt();
    for i in (0..n).step_by(50) {
        let t = xs[i];
        let nn = [-t.cos(), -t.sin(), 0.0];
        let bb = [c * t.sin() / w, -c * t.cos() / w, r / w];
        let up = [u0[i], u1[i], u2[i]];
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let theta = dot(up, bb).atan2(dot(up, nn));
        let want = -(c / w2) * w * t;
        // Double reflection is fourth order in the step (h = 2 pi / 2000).
        assert!((theta - want).abs() <= 1e-8, "rmf angle at {t}: {theta} vs {want}");
    }
    let _ = PI;
}

// ---- wide vs 1-lane through the analytic route ----

#[thermite::dispatch(V, outline)]
fn analytic_wide<V: CurveVector<Element = f64>>(xs: &[f64], out: &mut [f64]) {
    let curve = Offset::new(bezier2(), -0.3);
    let mut buf = vec![0.0; V::LANES];
    for (c, x) in xs.chunks(V::LANES).enumerate() {
        let j = curve.analytic_jet::<_, 5>(V::from_slice(x));
        for d in 0..2 {
            for k in 0..5 {
                j.coords[d].c[k].copy_to_slice(&mut buf);
                for (l, &v) in buf.iter().enumerate() {
                    out[((c * V::LANES + l) * 2 + d) * 5 + k] = v;
                }
            }
        }
    }
}

#[test]
fn analytic_wide_matches_one_lane() {
    let xs: Vec<f64> = (0..64).map(|p| 0.01 + 0.98 * p as f64 / 63.0).collect();
    let mut out = vec![0.0; 64 * 2 * 5];
    thermite::dispatch_dyn!(for<S> |xs: &[f64], out: &mut [f64]| { analytic_wide::<f64xN>(xs, out) });
    let curve = Offset::new(bezier2(), -0.3);
    for (p, &x) in xs.iter().enumerate() {
        let j = curve.analytic_jet::<_, 5>(S64::splat(x));
        for d in 0..2 {
            for k in 0..5 {
                let want = j.coords[d].c[k].extract::<0>();
                let got = out[(p * 2 + d) * 5 + k];
                assert!((got - want).abs() <= 1e-12 * want.abs().max(1.0), "wide analytic at {x}");
            }
        }
    }
}

// ---- arc length by quadrature ----

/// `(t^2, t^3 + delta t)`: the speed `sqrt(4 t^2 + (3 t^2 + delta)^2)` dips to
/// `delta` at `t = 0` over a width of about `delta`, nearly a cusp.
#[derive(Clone, Copy)]
struct NearCusp {
    delta: f64,
}

impl AnalyticCurve<f64, 2> for NearCusp {
    fn position<T: CurveNumber<f64>>(&self, t: T) -> [T; 2] {
        let t2 = t * t;
        [t2, promote_value::<T>(self.delta).mul_adde(t, t2 * t)]
    }
}

/// `delta = 2^-10`. mpmath, 40 digits, `quad(f, [-1, 0, 1])` and
/// `quad(f, [-1/4, 0, 1/2])` of the speed above.
const CUSP_DELTA: f64 = 0.0009765625;
const CUSP_LENGTH: f64 = 2.880468856552235691840319185353027062616;
const CUSP_PART: f64 = 0.3472663530236841413449544982588867670254;

#[test]
fn near_cusp_error_estimates() {
    let curve = Analytic::on(NearCusp { delta: CUSP_DELTA }, -1.0, 1.0);
    // Coarse table: t = 0 sits inside an interval of width 2/7, where one
    // 15-point panel cannot resolve the dip. The estimate must say so and
    // cover the true error.
    let coarse = |sub: usize| {
        let m = arc_length_intervals::<f64, 2>(&curve, sub);
        let (mut k, mut c) = (vec![0.0; m + 1], vec![0.0; 4 * m]);
        arc_length::<S64, _>(&curve, sub, &mut k, &mut c)
    };
    let r = coarse(7);
    let actual = (r.value - CUSP_LENGTH).abs();
    assert!(!r.converged, "coarse table claims convergence: error {:e}", r.error);
    assert!(actual <= r.error, "coarse: actual {actual:e} above estimate {:e}", r.error);
    assert!(actual > 1e-10, "coarse table should be visibly off: {actual:e}");
    // Fine enough that every panel resolves the dip.
    let r = coarse(4001);
    let actual = (r.value - CUSP_LENGTH).abs();
    assert!(r.converged, "fine table: estimate {:e}", r.error);
    assert!(actual <= 1e-12 * CUSP_LENGTH, "fine table: actual {actual:e}");
    // Adaptive whole length and a sub-range straddling the dip.
    let w = lane0(CurveAt::<S64, 2, f64>::length(&curve));
    assert!(w.converged, "length: estimate {:e}", w.error);
    assert!((w.value - CUSP_LENGTH).abs() <= 1e-14 * CUSP_LENGTH, "length {} vs {CUSP_LENGTH}", w.value);
    let p = lane0(CurveAt::<S64, 2, f64>::length_between(&curve, -0.25, 0.5));
    assert!(p.converged);
    assert!((p.value - CUSP_PART).abs() <= 1e-14, "length_between {} vs {CUSP_PART}", p.value);
}

#[test]
fn length_matches_closed_forms() {
    let (r, c) = (1.0f64, 0.3f64);
    let w = (r * r + c * c).sqrt();
    let helix = Analytic::on(UserHelix { r, c }, 0.0, TAU);
    let whole = lane0(CurveAt::<S64, 3, f64>::length(&helix));
    assert!(whole.converged);
    assert!((whole.value - TAU * w).abs() <= 1e-14 * TAU * w, "helix {}", whole.value);
    let part = lane0(CurveAt::<S64, 3, f64>::length_between(&helix, 0.5, 2.0)).value;
    assert!((part - 1.5 * w).abs() <= 1e-14, "helix part {part}");
    let back = lane0(CurveAt::<S64, 3, f64>::length_between(&helix, 2.0, 0.5)).value;
    assert_eq!(back, -part);
    // 20 periods: 19 interior joins, more than one planner run holds.
    let many = Repeat::new::<S64, 3>(helix, 20);
    assert_eq!(Curve::<3, f64>::segments(&many), 20);
    // `Repeat::length` multiplies the inner length. Integrate across the joins too.
    for r20 in [CurveAt::<S64, 3, f64>::length(&many), curve_length::<S64, f64, _, 3>(&many)].map(lane0) {
        assert!(r20.converged);
        assert!((r20.value - 20.0 * TAU * w).abs() <= 1e-13 * 20.0 * TAU * w, "20 periods {}", r20.value);
    }
    // From inside the 3rd period to inside the 19th.
    let (lo, hi) = (2.5 * TAU, 18.25 * TAU);
    let mid = lane0(CurveAt::<S64, 3, f64>::length_between(&many, lo, hi)).value;
    assert!((mid - (hi - lo) * w).abs() <= 1e-13 * (hi - lo) * w, "periods 3..19 {mid}");
}

#[test]
fn arc_length_speed_jump_at_a_join() {
    // Speeds 1 then 2: each inverse piece is a line, x' = 1 / speed scaled by its length.
    let curve = Chain::new::<S64, 2>(Line::new([0.0, 0.0], [1.0, 0.0]), Line::new([1.0, 0.0], [3.0, 0.0]));
    let (mut k, mut c) = ([0.0; 3], [0.0; 8]);
    arc_length::<S64, 2>(&curve, 1, &mut k, &mut c);
    for (got, want) in c.iter().zip([0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 1.0]) {
        assert!((got - want).abs() <= 1e-14, "{c:?}");
    }
}

#[test]
fn length_past_the_domain_per_lane() {
    let line = Line::new([0.0, 0.0], [1.0, 0.0]);
    let scalar = lane0(CurveAt::<S64, 2, f64>::length_between(&line, -1.0, 2.0)).value;
    let lanes = CurveAt::<S64, 2, f64>::length_between(&line, S64::splat(-1.0), S64::splat(2.0));
    assert!((scalar - 3.0).abs() <= 1e-14 && (lane0(lanes).value - 3.0).abs() <= 1e-14);
}

#[test]
fn length_wide_matches_closed_form() {
    let (r, c) = (1.0f64, 0.3f64);
    let w = (r * r + c * c).sqrt();
    let helix = Analytic::on(UserHelix { r, c }, 0.0, TAU);
    let got = thermite::dispatch_dyn!(for<S> |helix: Analytic<UserHelix, f64>| -> f64 {
        CurveAt::<f64xN, 3, f64>::length(&helix).value.extract::<0>()
    });
    assert!((got - TAU * w).abs() <= 1e-14 * TAU * w, "wide helix {got}");
}

/// A `Dual` point through `position` (thermite-jet's `dual` feature makes `Dual` a
/// `CurveNumber`): the value is the plain position bit for bit, the slope the jet's velocity.
/// Offset differentiates its inner curve on `TaylorJet<Dual, 2>`.
#[test]
fn dual_through_position() {
    type D1 = thermite_dual::Dual<S64, 1>;

    #[thermite::dispatch(S64, outline)]
    fn check<K: AnalyticCurve<f64, 2>>(what: &str, curve: &K) {
        for x in pts(0.0, 1.0) {
            let p = curve.position(D1::variable(S64::splat(x), 0));
            let plain = curve.position(S64::splat(x));
            let vel = curve.analytic_jet::<S64, 2>(S64::splat(x)).velocity();
            for d in 0..2 {
                let (re, want_re) = (p[d].re.extract::<0>(), plain[d].extract::<0>());
                assert_eq!(re.to_bits(), want_re.to_bits(), "{what} at {x} d{d}");
                let (got, want) = (p[d].dual[0].extract::<0>(), vel[d].extract::<0>());
                assert!((got - want).abs() <= 1e-13 * want.abs().max(1.0), "{what} at {x} d{d}: {got} vs {want}");
            }
        }
    }

    check("circle", &circle());
    check("bezier", &bezier2());
    check("sum", &Sum::new(circle(), bezier2()));
    check("chain", &Chain::new::<S64, 2>(circle(), bezier2()));
    check("offset circle", &Offset::new(circle(), 0.4));
    check("offset bezier", &Offset::new(bezier2(), -0.3));
}
