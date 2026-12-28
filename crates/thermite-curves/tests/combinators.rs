//! Combinators (`Affine`, `Reverse`, `Trim`, `Reparam`, `Offset`) against the
//! closed forms of the transformed curves.

use core::f64::consts::{FRAC_PI_2, TAU};

use thermite::math::policy::DefaultPolicy;
use thermite::math::scalar::Unwrap as _;
use thermite::prelude::*;
use thermite_curves::combinators::{
    Affine, EaseVariant, Eased, In, InOut, Offset, Out, OutIn, Reparam,
    Reverse, Trim,
};
use thermite_curves::easing::{
    Overshoot, Bounce, Circ, Clamped, Cubic, CubicBezier, Easing, Elastic, Expo, Jump, Pow, Sine, Smoothstep, Spring,
    Steps,
};
use thermite_curves::shapes::Line as Segment;
use thermite_curves::{Curve, CurveAt, CurveVector, Jet, Point};

type S64 = Vector<f64>;

/// Derivative orders checked: 0 through `N - 1`.
const N: usize = 6;

// ---- test curves ----

/// `(r cos x, r sin x, b x)` with breakpoints `x0 + i h`, `i` in `0..=n`.
#[derive(Clone, Copy, Debug)]
struct Helix {
    r: f64,
    b: f64,
    x0: f64,
    h: f64,
    n: usize,
}

const HELIX: Helix = Helix {
    r: 1.5,
    b: 0.4,
    x0: -1.0,
    h: 0.5,
    n: 6,
};

/// `d^k/dx^k (cos x, sin x)`.
fn trig_d(x: f64, k: usize) -> [f64; 2] {
    let (s, c) = x.sin_cos();
    match k % 4 {
        0 => [c, s],
        1 => [-s, c],
        2 => [-c, -s],
        _ => [s, -c],
    }
}

impl Helix {
    fn d(&self, x: f64, k: usize) -> [f64; 3] {
        let [c, s] = trig_d(x, k);
        let z = match k {
            0 => self.b * x,
            1 => self.b,
            _ => 0.0,
        };
        [self.r * c, self.r * s, z]
    }
}

/// `d^k/dx^k (r cos x, r sin x)` as true derivatives, `K` of them.
#[inline(always)]
fn circle_derivs<V: CurveVector<Element = f64>, const K: usize>(x: V, r: f64) -> [[V; 2]; K] {
    let (s, c) = x.sin_cos();
    let r = V::splat(r);
    let (s, c) = (s * r, c * r);
    let cyc = [[c, s], [-s, c], [-c, -s], [s, -c]];
    let mut out = [[V::ZERO; 2]; K];
    let mut k = 0;
    while k < K {
        out[k] = cyc[k % 4];
        k += 1;
    }
    out
}

impl Curve<3, f64> for Helix {
    fn segments(&self) -> usize {
        self.n
    }
}

impl<V: CurveVector<Element = f64>> CurveAt<V, 3, f64> for Helix {
    #[inline(always)]
    fn breakpoint(&self, i: V) -> V {
        V::splat(self.x0) + i * V::splat(self.h)
    }

    #[inline(always)]
    fn eval(&self, x: V) -> Point<V, 3> {
        self.jet::<1>(x).position()
    }

    #[inline(always)]
    fn jet<const C: usize>(&self, x: V) -> Jet<V, 3, C> {
        let xy = circle_derivs::<V, 16>(x, self.r);
        let mut d = [[V::ZERO; 3]; 16];
        let mut k = 0;
        while k < 16 {
            d[k] = [xy[k][0], xy[k][1], V::ZERO];
            k += 1;
        }
        d[0][2] = x * V::splat(self.b);
        d[1][2] = V::splat(self.b);
        Jet::from_derivatives(d)
    }
}

/// Counterclockwise circle of radius `r` about the origin on `[0, 2 pi]`.
#[derive(Clone, Copy, Debug)]
struct Circle {
    r: f64,
}

impl Curve<2, f64> for Circle {
    fn segments(&self) -> usize {
        1
    }
}

impl<V: CurveVector<Element = f64>> CurveAt<V, 2, f64> for Circle {
    #[inline(always)]
    fn breakpoint(&self, i: V) -> V {
        i * V::splat(TAU)
    }

    #[inline(always)]
    fn eval(&self, x: V) -> Point<V, 2> {
        self.jet::<1>(x).position()
    }

    #[inline(always)]
    fn jet<const C: usize>(&self, x: V) -> Jet<V, 2, C> {
        Jet::from_derivatives(circle_derivs::<V, 16>(x, self.r))
    }
}

/// `p + v x` on `[0, 1]`.
#[derive(Clone, Copy, Debug)]
struct Line {
    p: [f64; 2],
    v: [f64; 2],
}

impl Curve<2, f64> for Line {
    fn segments(&self) -> usize {
        1
    }
}

impl<V: CurveVector<Element = f64>> CurveAt<V, 2, f64> for Line {
    #[inline(always)]
    fn breakpoint(&self, i: V) -> V {
        i
    }

    #[inline(always)]
    fn eval(&self, x: V) -> Point<V, 2> {
        self.jet::<1>(x).position()
    }

    #[inline(always)]
    fn jet<const C: usize>(&self, x: V) -> Jet<V, 2, C> {
        let mut j = Jet::zero();
        for d in 0..2 {
            j.coords[d].c[0] = x.mul_adde(V::splat(self.v[d]), V::splat(self.p[d]));
            if C > 1 {
                j.coords[d].c[1] = V::splat(self.v[d]);
            }
        }
        j
    }
}

// ---- helpers ----

fn close(got: f64, want: f64, tol: f64, what: &str) {
    assert!(
        (got - want).abs() <= tol * want.abs().max(1.0),
        "{what}: got {got:e}, want {want:e}, diff {:e}",
        (got - want).abs()
    );
}

/// True derivatives 0..N at `x` on the 1-lane path.
fn derivs<K: CurveAt<S64, D, f64>, const D: usize>(curve: &K, x: f64) -> [[f64; D]; N] {
    let j = curve.jet::<N>(S64::splat(x));
    let mut out = [[0.0; D]; N];
    for (k, o) in out.iter_mut().enumerate() {
        let p = j.derivative(k);
        for d in 0..D {
            o[d] = p[d].extract::<0>();
        }
    }
    out
}

/// Normalized coefficients 0..C at `x`, bit patterns.
fn coeff_bits<K: CurveAt<S64, D, f64>, const D: usize, const C: usize>(curve: &K, x: f64) -> Vec<u64> {
    let j = curve.jet::<C>(S64::splat(x));
    let mut v = Vec::new();
    for d in 0..D {
        for k in 0..C {
            v.push(j.coords[d].c[k].extract::<0>().to_bits());
        }
    }
    v
}

/// `jet::<3>` is the truncation of `jet::<6>`, bit for bit.
fn truncation_is_bitwise<K: CurveAt<S64, D, f64>, const D: usize>(curve: &K, x: f64, what: &str) {
    let lo = coeff_bits::<K, D, 3>(curve, x);
    let hi = coeff_bits::<K, D, 6>(curve, x);
    for d in 0..D {
        assert_eq!(lo[d * 3..d * 3 + 3], hi[d * 6..d * 6 + 3], "{what}: truncation at x = {x}, coord {d}");
    }
}

fn breakpoints<K: CurveAt<S64, D, f64>, const D: usize>(curve: &K) -> Vec<f64> {
    (0..=curve.segments())
        .map(|i| curve.breakpoint(S64::splat(i as f64)).extract::<0>())
        .collect()
}

fn grid(lo: f64, hi: f64) -> impl Iterator<Item = f64> {
    (0..=40).map(move |p| lo + (hi - lo) * p as f64 / 40.0)
}

/// Faa di Bruno through order 5: derivatives of `r(m(u))` from `a[k] = r^(k)(m(u))`
/// and `m[k] = m^(k)(u)` (complete Bell polynomials).
fn chain<const D: usize>(a: &[[f64; D]; N], m: &[f64; N]) -> [[f64; D]; N] {
    let (m1, m2, m3, m4, m5) = (m[1], m[2], m[3], m[4], m[5]);
    let mut out = [[0.0; D]; N];
    for d in 0..D {
        let a = |k: usize| a[k][d];
        out[0][d] = a(0);
        out[1][d] = a(1) * m1;
        out[2][d] = a(2) * m1 * m1 + a(1) * m2;
        out[3][d] = a(3) * m1.powi(3) + 3.0 * a(2) * m1 * m2 + a(1) * m3;
        out[4][d] =
            a(4) * m1.powi(4) + 6.0 * a(3) * m1 * m1 * m2 + a(2) * (3.0 * m2 * m2 + 4.0 * m1 * m3) + a(1) * m4;
        out[5][d] = a(5) * m1.powi(5)
            + 10.0 * a(4) * m1.powi(3) * m2
            + a(3) * (15.0 * m1 * m2 * m2 + 10.0 * m1 * m1 * m3)
            + a(2) * (10.0 * m2 * m3 + 5.0 * m1 * m4)
            + a(1) * m5;
    }
    out
}

fn helix_derivs(x: f64) -> [[f64; 3]; N] {
    core::array::from_fn(|k| HELIX.d(x, k))
}

// ---- Affine ----

#[test]
fn affine_projects_helix_to_2d() {
    let m = [[1.0, 0.5, -2.0], [0.25, -1.0, 3.0]];
    let t = [3.0, -1.5];
    let curve = Affine::new(HELIX, m, t);
    assert_eq!(Curve::<2, f64>::segments(&curve), Curve::<3, f64>::segments(&HELIX));
    for x in grid(-1.0, 2.0) {
        let got = derivs(&curve, x);
        for (k, g) in got.iter().enumerate() {
            let h = HELIX.d(x, k);
            for o in 0..2 {
                let mut want = m[o][0] * h[0] + m[o][1] * h[1] + m[o][2] * h[2];
                if k == 0 {
                    want += t[o];
                }
                close(g[o], want, 1e-13, &format!("affine order {k}"));
            }
        }
        let (p, v) = (curve.eval(S64::splat(x)), curve.jet::<2>(S64::splat(x)).velocity());
        for o in 0..2 {
            close(p[o].extract::<0>(), got[0][o], 1e-15, "affine eval");
            close(v[o].extract::<0>(), got[1][o], 1e-15, "affine velocity");
        }
        truncation_is_bitwise(&curve, x, "affine");
    }
}

#[test]
fn affine_identity_is_original() {
    let id = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let curve = Affine::linear(HELIX, id);
    for x in grid(-1.0, 2.0) {
        assert_eq!(derivs(&curve, x), derivs(&HELIX, x), "x = {x}");
    }
}

// ---- Reverse ----

#[test]
fn reverse_mirrors_jets_and_breakpoints() {
    let curve = Reverse::new::<S64, _>(HELIX);
    // Domain [-1, 2]: x -> 1 - x, exact for the breakpoints.
    let inner = breakpoints(&HELIX);
    let got = breakpoints(&curve);
    for i in 0..=HELIX.n {
        assert_eq!(got[i], 1.0 - inner[HELIX.n - i], "breakpoint {i}");
    }
    for x in grid(-1.0, 2.0) {
        let got = derivs(&curve, x);
        for (k, g) in got.iter().enumerate() {
            let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
            let h = HELIX.d(1.0 - x, k);
            for d in 0..3 {
                close(g[d], sign * h[d], 1e-13, &format!("reverse order {k}"));
            }
        }
        let v = curve.jet::<2>(S64::splat(x)).velocity();
        for d in 0..3 {
            close(v[d].extract::<0>(), got[1][d], 1e-15, "reverse velocity");
        }
        truncation_is_bitwise(&curve, x, "reverse");
    }
}

#[test]
fn reverse_twice_is_original() {
    let curve = Reverse::new::<S64, _>(Reverse::new::<S64, _>(HELIX));
    assert_eq!(breakpoints(&curve), breakpoints(&HELIX));
    for x in grid(-1.0, 2.0) {
        let (got, want) = (derivs(&curve, x), derivs(&HELIX, x));
        for k in 0..N {
            for d in 0..3 {
                // 1 - (1 - x) rounds once, and derivatives are O(1)-Lipschitz.
                close(got[k][d], want[k][d], 1e-15, "reverse twice");
            }
        }
    }
}

// ---- Trim ----

#[test]
fn trim_scales_jets_and_keeps_interior_breakpoints() {
    let (a, b) = (-0.3, 1.2);
    let len = b - a;
    let curve = Trim::new::<S64, _>(HELIX, a, b);
    // Inner breakpoints inside (-0.3, 1.2): 0, 0.5, 1.
    let want: Vec<f64> = [a, 0.0, 0.5, 1.0, b].iter().map(|&x| (x - a) / len).collect();
    let got = breakpoints(&curve);
    assert_eq!(got.len(), want.len());
    assert_eq!(got[0], 0.0);
    assert_eq!(got[4], 1.0);
    for i in 1..4 {
        close(got[i], want[i], 1e-16, "trim breakpoint");
    }
    for u in grid(0.0, 1.0) {
        let x = a + len * u;
        let got = derivs(&curve, u);
        for (k, g) in got.iter().enumerate() {
            let s = len.powi(k as i32);
            let h = HELIX.d(x, k);
            for d in 0..3 {
                close(g[d], s * h[d], 1e-13, &format!("trim order {k}"));
            }
        }
        let v = curve.jet::<2>(S64::splat(u)).velocity();
        for d in 0..3 {
            close(v[d].extract::<0>(), got[1][d], 1e-15, "trim velocity");
        }
        truncation_is_bitwise(&curve, u, "trim");
    }
    // Ends on breakpoints: those are ends, not interior breaks.
    let on = Trim::new::<S64, _>(HELIX, 0.0, 1.0);
    assert_eq!(breakpoints(&on), vec![0.0, 0.5, 1.0]);
    let inside = Trim::new::<S64, _>(HELIX, 0.1, 0.4);
    assert_eq!(breakpoints(&inside), vec![0.0, 1.0]);
}

#[test]
fn trim_to_full_domain_is_original() {
    let curve = Trim::new::<S64, _>(HELIX, -1.0, 2.0);
    let got = breakpoints(&curve);
    let inner = breakpoints(&HELIX);
    assert_eq!(got.len(), inner.len());
    for i in 0..got.len() {
        close(got[i], (inner[i] + 1.0) / 3.0, 1e-16, "full trim breakpoint");
    }
    for u in grid(0.0, 1.0) {
        let (got, want) = (derivs(&curve, u), derivs(&HELIX, -1.0 + 3.0 * u));
        for k in 0..N {
            for d in 0..3 {
                close(got[k][d], 3f64.powi(k as i32) * want[k][d], 1e-13, "full trim");
            }
        }
    }
}

// ---- Reparam ----

#[test]
fn reparam_identity_and_affine_maps() {
    // The identity on [0, 1]: x = u exactly, so the jets are the helix's
    // bit for bit (the map's coefficients are exactly 1 and 0).
    let id = Reparam::new(HELIX, Segment::new([0.0], [1.0]));
    assert_eq!(breakpoints(&id), vec![0.0, 1.0]);
    let (a, b) = (-0.3, 1.2);
    let line = Reparam::new(HELIX, Segment::new([a], [b]));
    let onto = Reparam::new(HELIX, Affine::onto(Segment::new([0.0], [1.0]), a, b));
    let trim = Trim::new::<S64, _>(HELIX, a, b);
    for x in grid(0.0, 1.0) {
        assert_eq!(derivs(&id, x), derivs(&HELIX, x), "identity map, x = {x}");
        truncation_is_bitwise(&id, x, "identity reparam");
    }
    for u in grid(0.0, 1.0) {
        let want = derivs(&trim, u);
        for (map, got) in [("line map", derivs(&line, u)), ("affine onto", derivs(&onto, u))] {
            for k in 0..N {
                for d in 0..3 {
                    // x = a + (b - a) u rounds once either way.
                    close(got[k][d], want[k][d], 1e-14, &format!("{map} vs trim"));
                }
            }
        }
        truncation_is_bitwise(&line, u, "line reparam");
    }
}

/// Checks `Reparam(HELIX, map)` against the chain rule with `m(u)` and its
/// derivatives worked out by hand.
fn check_eased<M: CurveAt<S64, 1, f64>>(map: M, m: impl Fn(f64) -> [f64; N], what: &str) {
    let curve = Reparam::new(HELIX, map);
    for p in 0..=40 {
        let u = 0.03 + 0.94 * p as f64 / 40.0;
        if (u - 0.5).abs() < 1e-3 {
            continue;
        }
        let mu = m(u);
        let want = chain(&helix_derivs(mu[0]), &mu);
        let got = derivs(&curve, u);
        for k in 0..N {
            for d in 0..3 {
                close(got[k][d], want[k][d], 1e-12, &format!("{what} order {k} at u = {u}"));
            }
        }
        let e = curve.eval(S64::splat(u));
        for d in 0..3 {
            close(e[d].extract::<0>(), got[0][d], 1e-15, "eased eval");
        }
        truncation_is_bitwise(&curve, u, what);
    }
}

#[test]
fn reparam_easing_chain_rule() {
    // Cubic in-out: 4 u^3 below 1/2, 1 - 4 (1 - u)^3 above.
    check_eased(Eased::<_, InOut>::new(Cubic), |u| {
        if u < 0.5 {
            [4.0 * u * u * u, 12.0 * u * u, 24.0 * u, 24.0, 0.0, 0.0]
        } else {
            let w = 1.0 - u;
            [1.0 - 4.0 * w * w * w, 12.0 * w * w, -24.0 * w, 24.0, 0.0, 0.0]
        }
    }, "cubic in-out");
    // Overshoot in: (s + 1) u^3 - s u^2.
    let s = 1.7;
    let kind = Overshoot::<S64>::new(S64::splat(s)).unwrap();
    check_eased(Eased::<_, In>::new(kind), |u| {
        let s1 = s + 1.0;
        [
            s1 * u * u * u - s * u * u,
            3.0 * s1 * u * u - 2.0 * s * u,
            6.0 * s1 * u - 2.0 * s,
            6.0 * s1,
            0.0,
            0.0,
        ]
    }, "overshoot in");
    // Sine out: sin(pi u / 2), derivative k = (pi/2)^k sin(pi u / 2 + k pi / 2).
    check_eased(Eased::<_, Out>::new(Sine), |u| {
        core::array::from_fn(|k| FRAC_PI_2.powi(k as i32) * trig_d(FRAC_PI_2 * u, k)[1])
    }, "sine out");
}

/// The easing as a curve (`Eased`): its jet's value matches the easing itself, and its slope a
/// central difference: evidence that every family evaluates on `TaylorJet`.
fn check_family<K, St, M>(kind: K, what: &str)
where
    K: Easing<f64, St>,
    St: IntoVector<S64>,
    M: EaseVariant,
{
    let map = Eased::<_, M>::new(kind);

    for u in [0.13, 0.37, 0.71, 0.88] {
        let [j] = map.jet::<3>(S64::splat(u)).coords;
        let f = |t: f64| M::eval::<f64, St, K, DefaultPolicy, S64>(kind, S64::splat(t)).extract::<0>();
        close(j.c[0].extract::<0>(), f(u), 1e-14, &format!("{what} value at {u}"));
        let h = 1e-6;
        let fd = (f(u + h) - f(u - h)) / (2.0 * h);
        close(j.c[1].extract::<0>(), fd, 1e-5, &format!("{what} slope at {u}"));
        assert!(j.c[2].extract::<0>().is_finite(), "{what} curvature at {u}");
    }
}

/// Slopes of `cubic-bezier` by hand, `y'(s) / x'(s)`: ease-in-out at `s = 1/2`, where the
/// solver's start is already exact, and ease-in at the start, where `y1 / x1 = 0`.
#[test]
fn cubic_bezier_slopes() {
    let slope = |kind: CubicBezier<S64>, u: f64| {
        let [j] = Eased::<_, In>::new(kind).jet::<4>(S64::splat(u)).coords;
        j.c[1].extract::<0>()
    };
    let mid = slope(CubicBezier::css_ease_in_out(), 0.5);
    // x' = 3/4 (p1 + 2 (p2 - p1) + 1 - p2) = 0.87 and y' = 1.5.
    close(mid, 1.5 / 0.87, 1e-14, "ease-in-out at 1/2");
    close(slope(CubicBezier::css_ease_in(), 0.0), 0.0, 1e-15, "ease-in at 0");
}

fn check_family_variants<K, St>(kind: K, what: &str)
where
    K: Easing<f64, St>,
    St: IntoVector<S64>,
{
    check_family::<K, St, In>(kind, what);
    check_family::<K, St, Out>(kind, what);
    check_family::<K, St, InOut>(kind, what);
    check_family::<K, St, OutIn>(kind, what);
}

#[test]
fn every_easing_family_on_jets() {
    let v = S64::splat;
    check_family_variants(Cubic, "cubic");
    check_family_variants(Pow::new(v(2.5)), "pow");
    check_family_variants(Sine, "sine");
    check_family_variants(Circ, "circ");
    check_family_variants(Expo::new(v(10.0)), "expo");
    check_family_variants(Overshoot::new(v(1.7)), "overshoot");
    check_family_variants(Elastic::new(v(1.0), v(0.3)), "elastic");
    check_family_variants(Bounce::<S64>::new(v(0.5)), "bounce");
    check_family_variants(Spring::new(v(0.5), v(10.0)), "spring");
    check_family_variants(CubicBezier::new(v(0.25), v(0.1), v(0.25), v(1.0)), "cubic bezier");
    check_family_variants(Smoothstep::<2>, "smoothstep");
    check_family_variants(Steps::new(v(4.0), Jump::End), "steps");
    check_family_variants(Clamped(Cubic), "clamped cubic");
}

// ---- Offset ----

#[test]
fn offset_of_circle_is_circle() {
    let r = 2.0;
    for d in [0.5, -0.5] {
        let rr = r - d;
        let curve = Offset::new(Circle { r }, d);
        for x in grid(0.0, TAU) {
            let got = derivs(&curve, x);
            for (k, g) in got.iter().enumerate() {
                let w = trig_d(x, k);
                for c in 0..2 {
                    close(g[c], rr * w[c], 1e-13, &format!("offset {d} order {k}"));
                }
            }
            let j = curve.jet::<3>(S64::splat(x));
            close(j.curvature().extract::<0>(), 1.0 / rr, 1e-13, "offset curvature");
            close(j.signed_curvature().extract::<0>(), 1.0 / rr, 1e-13, "offset signed curvature");
            let e = curve.eval(S64::splat(x));
            for c in 0..2 {
                close(e[c].extract::<0>(), got[0][c], 1e-15, "offset eval");
            }
            truncation_is_bitwise(&curve, x, "offset");
        }
    }
}

#[test]
fn offset_of_line_is_parallel_line() {
    let line = Line {
        p: [1.0, 2.0],
        v: [3.0, -4.0],
    };
    let d = 2.0;
    // Left normal (4, 3) / 5.
    let shift = [d * 4.0 / 5.0, d * 3.0 / 5.0];
    let curve = Offset::new(line, d);
    for x in grid(0.0, 1.0) {
        let got = derivs(&curve, x);
        for c in 0..2 {
            close(got[0][c], line.p[c] + shift[c] + line.v[c] * x, 1e-15, "line offset position");
            close(got[1][c], line.v[c], 1e-15, "line offset velocity");
            for g in &got[2..] {
                assert_eq!(g[c], 0.0, "line offset higher order");
            }
        }
    }
}

#[test]
fn offset_of_nonuniform_circle() {
    // Circle driven by sine-out: speed varies, the normal does not turn back,
    // so the offset is the radius r - d circle under the same map.
    let (r, d) = (2.0, 0.75);
    let map = || Eased::<_, Out>::new(Sine);
    let curve = Offset::new(Reparam::new(Circle { r }, map()), d);
    for p in 0..=40 {
        let u = 0.02 + 0.9 * p as f64 / 40.0;
        let mu: [f64; N] = core::array::from_fn(|k| FRAC_PI_2.powi(k as i32) * trig_d(FRAC_PI_2 * u, k)[1]);
        let a: [[f64; 2]; N] = core::array::from_fn(|k| {
            let w = trig_d(mu[0], k);
            [(r - d) * w[0], (r - d) * w[1]]
        });
        let want = chain(&a, &mu);
        let got = derivs(&curve, u);
        // The normalization's series sqrt/reciprocal cancel terms growing like
        // (m''/m')^k, and order k carries k!: scale the tolerance by both.
        let ratio = 1.0 + (mu[2] / mu[1]).abs();
        for k in 0..N {
            let fact: f64 = (1..=k).map(|i| i as f64).product();
            let tol = (1e-15 * fact * ratio.powi(k as i32)).max(1e-13);
            for c in 0..2 {
                close(got[k][c], want[k][c], tol, &format!("eased offset order {k} at u = {u}"));
            }
        }
    }
}

// ---- wide vs 1-lane ----

type CompositeA = Offset<Affine<Trim<Reverse<Helix, f64>, f64>, f64, 3, 2>, f64>;

/// Offset of the 2D projection of a trimmed, reversed helix, and an eased helix.
fn composite_a() -> CompositeA {
    let m = [[1.0, 0.5, -2.0], [0.25, -1.0, 3.0]];
    Offset::new(Affine::new(Trim::new::<S64, _>(Reverse::new::<S64, _>(HELIX), -0.6, 1.4), m, [0.5, 0.25]), 0.3)
}

fn composite_b() -> Reparam<Helix, Eased<Sine, OutIn>> {
    Reparam::new(HELIX, Eased::new(Sine))
}

const WC: usize = 5;

#[allow(clippy::chunks_exact_to_as_chunks)]
#[thermite::dispatch(V, outline)]
fn wide_jets<V: CurveVector<Element = f64>>(xs: &[f64], wide_a: &mut [f64], wide_b: &mut [f64]) {
    let (a, b) = (composite_a(), composite_b());
    let mut buf = vec![0.0; V::LANES];
    for (c, x) in xs.chunks_exact(V::LANES).enumerate() {
        let x = V::from_slice(x);
        let ja = a.jet::<WC>(x);
        let jb = b.jet::<WC>(x);
        for k in 0..WC {
            for d in 0..2 {
                ja.coords[d].c[k].copy_to_slice(&mut buf);
                for (l, &v) in buf.iter().enumerate() {
                    wide_a[((c * V::LANES + l) * 2 + d) * WC + k] = v;
                }
            }
            for d in 0..3 {
                jb.coords[d].c[k].copy_to_slice(&mut buf);
                for (l, &v) in buf.iter().enumerate() {
                    wide_b[((c * V::LANES + l) * 3 + d) * WC + k] = v;
                }
            }
        }
    }
}

#[test]
fn wide_matches_one_lane() {
    let xs: Vec<f64> = (0..64).map(|p| 0.01 + 0.98 * p as f64 / 63.0).collect();
    let mut wide_a = vec![0.0; 64 * 2 * WC];
    let mut wide_b = vec![0.0; 64 * 3 * WC];
    thermite::dispatch_dyn!(for<S> |xs: &[f64], wide_a: &mut [f64], wide_b: &mut [f64]| {
        wide_jets::<f64xN>(xs, wide_a, wide_b)
    });
    let (a, b) = (composite_a(), composite_b());
    for (p, &x) in xs.iter().enumerate() {
        let ja = a.jet::<WC>(S64::splat(x));
        let jb = b.jet::<WC>(S64::splat(x));
        for k in 0..WC {
            for d in 0..2 {
                let want = ja.coords[d].c[k].extract::<0>();
                close(wide_a[(p * 2 + d) * WC + k], want, 1e-12, "wide composite a");
            }
            for d in 0..3 {
                let want = jb.coords[d].c[k].extract::<0>();
                close(wide_b[(p * 3 + d) * WC + k], want, 1e-12, "wide composite b");
            }
        }
    }
}

// ---- uniform Overshoot converted through IntoVector ----

const BC: usize = 5;

/// Normalized Taylor coefficients of Overshoot variant `v` (in, out, in-out, out-in) at `t`.
/// Every variant is `A g(B t + C) + D` with `g(x) = a3 x^3 + a2 x^2`, so
/// `f^(k) = A B^k g^(k)(B t + C)`. Past order 3 they vanish.
fn overshoot_ref(v: usize, s: f64, s_io: f64, t: f64) -> [f64; BC] {
    let (a, b, c, d, a3, a2) = match v {
        0 => (1.0, 1.0, 0.0, 0.0, s + 1.0, -s),
        1 => (-1.0, -1.0, 1.0, 1.0, s + 1.0, -s),
        2 if t < 0.5 => (0.5, 2.0, 0.0, 0.0, s_io + 1.0, -s_io),
        2 => (-0.5, -2.0, 2.0, 1.0, s_io + 1.0, -s_io),
        _ => {
            let sign = if 2.0 * t - 1.0 < 0.0 { -1.0 } else { 1.0 };
            (0.5, 2.0, -1.0, 0.5, s + 1.0, -sign * s)
        }
    };
    let x = b * t + c;
    let g = [a3 * x * x * x + a2 * x * x, 3.0 * a3 * x * x + 2.0 * a2 * x, 6.0 * a3 * x + 2.0 * a2, 6.0 * a3];
    let fact = [1.0, 1.0, 2.0, 6.0];
    let mut out = [0.0; BC];
    for k in 0..4 {
        out[k] = a * b.powi(k as i32) * g[k] / fact[k];
    }
    out[0] += d;
    out
}

const OVERSHOOT_S: f64 = 1.3;
const OVERSHOOT_S_IO: f64 = 2.1;

fn scalar_overshoot() -> Overshoot<f64> {
    Overshoot::<S64>::with_in_out(S64::splat(OVERSHOOT_S), S64::splat(OVERSHOOT_S_IO)).unwrap()
}

#[inline(always)]
fn store_overshoot_jet<V: CurveVector<Element = f64>>(j: &Jet<V, 1, BC>, v: usize, p0: usize, buf: &mut [f64], out: &mut [f64]) {
    for k in 0..BC {
        j.coords[0].c[k].copy_to_slice(buf);
        for (l, &x) in buf.iter().enumerate() {
            out[((p0 + l) * 4 + v) * BC + k] = x;
        }
    }
}

#[allow(clippy::chunks_exact_to_as_chunks)]
#[thermite::dispatch(V, outline)]
fn overshoot_jets<V: CurveVector<Element = f64>>(kind: Overshoot<f64>, xs: &[f64], out: &mut [f64]) {
    let mut buf = vec![0.0; V::LANES];
    for (c, x) in xs.chunks_exact(V::LANES).enumerate() {
        let (x, p0) = (V::from_slice(x), c * V::LANES);
        store_overshoot_jet(&Eased::<_, In>::new(kind).jet::<BC>(x), 0, p0, &mut buf, out);
        store_overshoot_jet(&Eased::<_, Out>::new(kind).jet::<BC>(x), 1, p0, &mut buf, out);
        store_overshoot_jet(&Eased::<_, InOut>::new(kind).jet::<BC>(x), 2, p0, &mut buf, out);
        store_overshoot_jet(&Eased::<_, OutIn>::new(kind).jet::<BC>(x), 3, p0, &mut buf, out);
    }
}

#[test]
fn eased_overshoot_scalar_parameters_into_jets() {
    let xs: Vec<f64> = (0..64).map(|p| 0.01 + 0.98 * p as f64 / 63.0).collect();
    let kind = scalar_overshoot();
    let mut one = vec![0.0; 64 * 4 * BC];
    let mut wide = vec![0.0; 64 * 4 * BC];
    overshoot_jets::<S64>(kind, &xs, &mut one);
    thermite::dispatch_dyn!(for<S> |kind: Overshoot<f64>, xs: &[f64], wide: &mut [f64]| {
        overshoot_jets::<f64xN>(kind, xs, wide)
    });
    let names = ["in", "out", "in-out", "out-in"];
    for (p, &t) in xs.iter().enumerate() {
        for (v, name) in names.iter().enumerate() {
            let want = overshoot_ref(v, OVERSHOOT_S, OVERSHOOT_S_IO, t);
            for (k, &w) in want.iter().enumerate() {
                let i = (p * 4 + v) * BC + k;
                close(one[i], w, 1e-13, &format!("overshoot {name} c{k} at {t} (1 lane)"));
                close(wide[i], w, 1e-13, &format!("overshoot {name} c{k} at {t} (wide)"));
            }
        }
    }
}

/// Lane `i`'s overshoot `s` (in-out `s_io`): one easing per lane.
fn lane_overshoot(i: usize) -> (f64, f64) {
    (0.8 + 0.05 * i as f64, 1.4 + 0.03 * i as f64)
}

#[allow(clippy::chunks_exact_to_as_chunks)]
#[thermite::dispatch(V, outline)]
fn overshoot_lane_jets<V: CurveVector<Element = f64>>(xs: &[f64], out: &mut [f64]) {
    let (mut sv, mut iv) = (vec![0.0; V::LANES], vec![0.0; V::LANES]);
    let mut buf = vec![0.0; V::LANES];
    for (c, x) in xs.chunks_exact(V::LANES).enumerate() {
        let (x, p0) = (V::from_slice(x), c * V::LANES);
        for l in 0..V::LANES {
            (sv[l], iv[l]) = lane_overshoot(p0 + l);
        }
        let kind = Overshoot::with_in_out(V::from_slice(&sv), V::from_slice(&iv));
        store_overshoot_jet(&Eased::<_, In>::new(kind).jet::<BC>(x), 0, p0, &mut buf, out);
        store_overshoot_jet(&Eased::<_, Out>::new(kind).jet::<BC>(x), 1, p0, &mut buf, out);
        store_overshoot_jet(&Eased::<_, InOut>::new(kind).jet::<BC>(x), 2, p0, &mut buf, out);
        store_overshoot_jet(&Eased::<_, OutIn>::new(kind).jet::<BC>(x), 3, p0, &mut buf, out);
    }
}

#[test]
fn eased_overshoot_per_lane_parameters_into_jets() {
    let xs: Vec<f64> = (0..64).map(|p| 0.01 + 0.98 * p as f64 / 63.0).collect();
    let mut out = vec![0.0; 64 * 4 * BC];
    for wide in [false, true] {
        out.fill(f64::NAN);
        if wide {
            thermite::dispatch_dyn!(for<S> |xs: &[f64], out: &mut [f64]| {
                overshoot_lane_jets::<f64xN>(xs, out)
            });
        } else {
            overshoot_lane_jets::<S64>(&xs, &mut out);
        }
        let names = ["in", "out", "in-out", "out-in"];
        for (p, &t) in xs.iter().enumerate() {
            let (s, s_io) = lane_overshoot(p);
            for (v, name) in names.iter().enumerate() {
                let want = overshoot_ref(v, s, s_io, t);
                for (k, &w) in want.iter().enumerate() {
                    let i = (p * 4 + v) * BC + k;
                    close(out[i], w, 1e-13, &format!("overshoot {name} c{k} lane {p} (wide {wide})"));
                }
            }
        }
    }
}

/// Composites through the curve traits: positions evaluate in any `V` a curve's bound allows.
mod composites {
    use thermite::prelude::*;
    use thermite_curves::CurveAt;
    use thermite_curves::combinators::Sum;
    use thermite_curves::shapes::Ellipse;
    use thermite_dual::Dual;

    type V = Vector<f64>;
    type D1 = Dual<V, 1>;

    /// A `Dual` point flows through `eval`: its value is the plain eval bit for bit and its slope
    /// is the jet's velocity.
    #[test]
    fn dual_eval() {
        let c = Sum::new(
            Ellipse::rotated([0.5, -1.0], 2.0, 0.75, 0.3),
            Ellipse::arc([0.0, 0.0], 0.25, 0.1, 2.9),
        );
        for x in [0.0, 0.2, 0.55, 1.0] {
            let xd = D1::variable(V::splat(x), 0);
            let p = c.eval(xd);
            let plain = c.eval(V::splat(x));
            let vel = c.jet::<2>(V::splat(x)).velocity();
            for d in 0..2 {
                assert_eq!(p[d].re.extract::<0>().to_bits(), plain[d].extract::<0>().to_bits(), "{x} d{d}");
                let (got, want) = (p[d].dual[0].extract::<0>(), vel[d].extract::<0>());
                assert!((got - want).abs() <= 1e-14 * want.abs().max(1.0), "{x} d{d}: {got} vs {want}");
            }
        }
    }

    /// `eval` and `breakpoint` on a `Dual` point: values bit for bit as plain, slope the jet's
    /// velocity, at points spread over the curve's whole domain.
    #[thermite::dispatch(V, outline)]
    fn check_dual<K: CurveAt<V, 2, f64> + CurveAt<D1, 2, f64>>(name: &str, k: &K) {
        let n = k.segments();
        for i in 0..=n {
            let iv = V::splat(i as f64);
            let (b, bd) = (CurveAt::<V, 2, f64>::breakpoint(k, iv), k.breakpoint(D1::constant(iv)));
            assert_eq!(bd.re.extract::<0>().to_bits(), b.extract::<0>().to_bits(), "{name} breakpoint {i}");
        }
        let lo = CurveAt::<V, 2, f64>::breakpoint(k, V::ZERO).extract::<0>();
        let hi = CurveAt::<V, 2, f64>::breakpoint(k, V::splat(n as f64)).extract::<0>();
        for f in [0.0, 0.13, 0.4, 0.5, 0.77, 0.999] {
            let x = lo + f * (hi - lo);
            let p = k.eval(D1::variable(V::splat(x), 0));
            let plain = CurveAt::<V, 2, f64>::eval(k, V::splat(x));
            let vel = k.jet::<2>(V::splat(x)).velocity();
            for d in 0..2 {
                let (re, want_re) = (p[d].re.extract::<0>(), plain[d].extract::<0>());
                assert_eq!(re.to_bits(), want_re.to_bits(), "{name} at {x} d{d}");
                let (got, want) = (p[d].dual[0].extract::<0>(), vel[d].extract::<0>());
                assert!((got - want).abs() <= 1e-13 * want.abs().max(1.0), "{name} at {x} d{d}: {got} vs {want}");
            }
        }
    }

    /// The combinators whose `CurveAt` takes any `RealMath` evaluate on `Dual`.
    #[test]
    fn dual_through_combinators() {
        use thermite_curves::combinators::{Chain, ChainN, PingPong, Repeat, Reparam, Rescale, Trim};
        use thermite_curves::shapes::Line;

        let a = Ellipse::rotated([0.5, -1.0], 2.0, 0.75, 0.3);
        let b = Ellipse::arc([0.0, 0.0], 0.25, 0.1, 2.9);
        check_dual("chain", &Chain::new::<V, 2>(a, b));
        check_dual("chain_n", &ChainN::new::<V, 2>([a, b, a]));
        check_dual("repeat", &Repeat::new::<V, 2>(b, 3));
        check_dual("pingpong", &PingPong::new::<V, 2>(b, 3));
        check_dual("rescale", &Rescale::new::<V, 2>(b, -1.0, 2.5));
        check_dual("trim", &Trim::new::<V, 2>(a, 0.2, 0.7));
        check_dual("reparam", &Reparam::new(a, Line::new([0.1], [0.8])));
    }
}
