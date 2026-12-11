//! Bezier and rational Bezier curves: end conditions, exact polynomial
//! reproduction, accuracy against exact rational evaluation, circular arcs,
//! and wide vectors against one lane.

#![allow(clippy::needless_range_loop)]

use thermite::prelude::*;
use thermite_curves::shapes::{Bezier, RationalBezier};
use thermite_curves::{CurveAt, CurveVector, arc_length};

type S64 = Vector<f64>;

const EPS: f64 = f64::EPSILON;

fn binom(n: usize, k: usize) -> f64 {
    if k > n {
        return 0.0;
    }
    let mut r = 1.0;
    for i in 0..k {
        r = r * (n - i) as f64 / (i + 1) as f64;
    }
    r.round()
}

/// Normalized coefficients `[k][d]` at `x`, one lane.
fn coeffs<Cu: CurveAt<S64, D, f64>, const D: usize, const C: usize>(c: &Cu, x: f64) -> [[f64; D]; C] {
    let j = c.jet::<C>(S64::splat(x));
    let mut out = [[0.0; D]; C];
    for k in 0..C {
        for d in 0..D {
            out[k][d] = j.coords[d].c[k].extract::<0>();
        }
    }
    out
}

/// Deterministic control points in `[-1, 1]`.
fn points<const D: usize, const N: usize>() -> [[f64; D]; N] {
    let mut p = [[0.0; D]; N];
    for i in 0..N {
        for d in 0..D {
            p[i][d] = ((i * 7 + d * 3 + 2) % 11) as f64 / 5.0 - 1.0;
        }
    }
    p
}

// ---- end conditions ----

fn check_ends<const N: usize>() {
    let p = points::<2, N>();
    let b = Bezier::<f64, 2, N>::new::<S64>(p);
    let n = (N - 1) as f64;
    let (c0, c1) = (coeffs::<_, 2, 2>(&b, 0.0), coeffs::<_, 2, 2>(&b, 1.0));
    for d in 0..2 {
        // Power-form values round a few times (measured <= 3 eps on [-1, 1] data).
        assert!((c0[0][d] - p[0][d]).abs() <= 16.0 * EPS, "N={N} start");
        assert!((c1[0][d] - p[N - 1][d]).abs() <= 16.0 * EPS, "N={N} end");
        let (v0, v1) = if N > 1 {
            (n * (p[1][d] - p[0][d]), n * (p[N - 1][d] - p[N - 2][d]))
        } else {
            (0.0, 0.0)
        };
        let tol = 32.0 * EPS * n.max(1.0);
        assert!((c0[1][d] - v0).abs() <= tol, "N={N} start velocity {} vs {v0}", c0[1][d]);
        assert!((c1[1][d] - v1).abs() <= tol, "N={N} end velocity {} vs {v1}", c1[1][d]);
    }
}

#[test]
fn endpoints_and_end_derivatives() {
    check_ends::<1>();
    check_ends::<2>();
    check_ends::<3>();
    check_ends::<4>();
    check_ends::<7>();
    check_ends::<11>();
    check_ends::<12>();
    check_ends::<13>();
    check_ends::<16>();
}

// ---- polynomial reproduction ----

/// The cubic `f(x) = sum_j binom(n, j) alpha_j x^j` has Bernstein coefficients
/// `P_i = sum_j binom(i, j) alpha_j` at degree `n`: dyadic, so exact. Every
/// coefficient of order 0..8 must match the cubic's Taylor shift, zero from 4.
fn check_cubic<const N: usize>() {
    const ALPHA: [[f64; 4]; 2] = [[0.5, -1.25, 0.75, 0.375], [-1.0, 0.25, -0.5, 1.5]];
    let n = N - 1;
    let mut p = [[0.0; 2]; N];
    let mut a = [[0.0; 4]; 2];
    for d in 0..2 {
        for j in 0..4 {
            a[d][j] = binom(n, j) * ALPHA[d][j];
        }
        for (i, pi) in p.iter_mut().enumerate() {
            pi[d] = (0..4).map(|j| binom(i, j) * ALPHA[d][j]).sum();
        }
    }
    let scale = p.iter().flatten().fold(0.0f64, |m, v| m.max(v.abs()));
    let b = Bezier::<f64, 2, N>::new::<S64>(p);
    for xi in 0..=16 {
        let x = xi as f64 / 16.0;
        let got = coeffs::<_, 2, 9>(&b, x);
        for k in 0..9 {
            for d in 0..2 {
                let want: f64 = (k..4).map(|j| binom(j, k) * a[d][j] * x.powi((j - k) as i32)).sum();
                let tol = 4.0 * EPS * binom(n, k).max(1.0) * scale;
                assert!(
                    (got[k][d] - want).abs() <= tol,
                    "N={N} x={x} k={k} d={d}: {} vs {want}",
                    got[k][d]
                );
            }
        }
    }
}

#[test]
fn reproduces_elevated_cubic() {
    check_cubic::<4>();
    check_cubic::<6>();
    check_cubic::<9>();
    check_cubic::<11>();
    check_cubic::<12>();
    check_cubic::<15>();
}

// ---- accuracy against exact rational evaluation ----

// Exact coefficients (python `fractions.Fraction` at the binary inputs,
// rounded once) of the degree-10 curve P10 and the degree-12 curve P10 + 2
// points, at XS. [x][k][d], k = 0..6.
const P10: [[f64; 2]; 11] = [
    [0.31, -0.72],
    [-0.95, 0.18],
    [0.64, 0.87],
    [0.12, -0.43],
    [-0.58, 0.99],
    [0.83, -0.27],
    [-0.21, 0.56],
    [0.47, -0.91],
    [-0.76, 0.05],
    [0.29, 0.68],
    [0.91, -0.34],
];
const XS: [f64; 8] = [0.0, 0.1, 0.25, 0.37, 0.5, 0.63, 0.9, 1.0];

#[rustfmt::skip]
const REF10: [[[f64; 2]; 7]; 8] = [
    [[0.31, -0.72], [-12.6, 9.0], [128.25, -9.45], [-595.2, -213.6], [1446.9, 1362.9], [-1645.56, -4183.2], [-142.7999999999998, 7744.8]],
    [[-0.13436009554399997, -0.026748886191999968], [0.16731882260000028, 4.4677027337999995], [20.333809331999998, -23.715333144], [-175.80892007999998, 39.63584376], [678.9832055999999, 156.48050879999997], [-1313.5170888, -1113.2740583999998], [997.8309600000001, 3013.8124799999996]],
    [[0.010921936035156265, 0.26566596984863283], [0.7252243041992187, 0.37946319580078125], [-3.362420654296875, -5.60863037109375], [8.05224609375, 20.47236328125], [52.294921875, -76.9658203125], [-385.96359375, 89.94234374999999], [843.084375, 284.8125]],
    [[0.06696804873572842, 0.2526248510089465], [0.33959471495549065, -0.49644119527430597], [-0.33570072573271315, -2.8829126917337953], [1.9231644408977768, 0.588552960959568], [-37.2540123020016, -5.709373576048803], [20.370819997583993, 101.352716729712], [292.666672536, -118.07929795199999]],
    [[0.100859375, 0.1421875], [0.09882812499999993, -1.149609375], [-2.0671874999999997, -1.546875], [-6.20625, 9.16875], [12.862499999999999, 27.825], [88.9875, 1.4175000000000042], [-51.449999999999996, -130.2]],
    [[0.07179011481363776, -0.0059188076952132245], [-0.5285393126726285, -0.8710962377261354], [-1.5332963209015686, 4.281859395106469], [12.265150832789425, 17.57401717258363], [50.9294411251584, -9.221787612088802], [23.715557134416, -126.225086237712], [-95.27964986399999, -208.29837235200003]],
    [[0.3082182572560001, 0.108331690608], [4.589418515400001, -0.4619997558000012], [20.230996212, -24.40975586400001], [-12.368943120000026, -139.33084296000004], [-324.45290640000013, -233.6413632], [-1171.8051912000003, 254.3093784000002], [-2522.0378400000004, 1737.0796800000005]],
    [[0.91, -0.34], [6.2, -10.200000000000001], [-19.349999999999998, -74.25], [-325.2, -158.4], [-1449.0, 302.4], [-3709.44, 2250.36], [-6371.4, 5363.400000000001]],
];

#[rustfmt::skip]
const REF12: [[[f64; 2]; 7]; 8] = [
    [[0.31, -0.72], [-15.12, 10.799999999999999], [188.1, -13.859999999999998], [-1091.2, -391.6], [3410.55, 3212.55], [-5171.76, -13147.2], [-628.3199999999993, 34077.12]],
    [[-0.12197938765478998, 0.048299960810220026], [0.8853344594412002, 4.232400504194399], [15.674118469745995, -29.758334753268], [-210.07053460579996, 85.6561064524], [1158.4273556295, 86.40939690899995], [-3338.819414568, -1911.4407401759997], [4607.05107324, 8121.385844879999]],
    [[0.037782788872718825, 0.2672719180583954], [0.585301923751831, -0.08389738082885742], [-2.611775951385498, -5.387366065979004], [13.94303207397461, 14.517848205566406], [-27.398343658447267, -79.31374969482422], [-303.5002587890625, 310.437509765625], [1667.190615234375, -152.13966796874996]],
    [[0.08522031307570198, 0.19516433806763292], [0.24654099126806966, -1.0194277158438099], [-1.4698875966195104, -2.6053831216772134], [-4.9273716768099, 9.796859953479352], [-6.374177138802036, 30.241823418922372], [167.16141427391787, 32.301480188543245], [-56.268583977800006, -392.1526872692537]],
    [[0.08521728515624999, 0.0482763671875], [-0.24134765625000004, -0.9645703125], [-1.1801367187499998, 3.5719921875], [10.660546875, 17.19609375], [40.3927734375, -20.457421874999998], [-58.843125, -136.49625], [-349.820625, 5.486249999999986]],
    [[0.06513228551554645, 0.010520323840233974], [0.19381610033245913, 0.4827583309582394], [4.491212670642398, 5.695471282945538], [9.276727551369337, -10.314203180914026], [-61.100609603434535, -62.62622145077258], [-190.53931128506787, 67.68753425443423], [146.26158886719998, 443.0009823690344]],
    [[0.24036526814521, 0.21860493863741998], [0.19313343605880046, -0.20635552394640055], [7.889281849746012, -11.507350687668005], [178.7186651558001, -93.11717796040006], [1095.2863436295004, -690.5268581310004], [2999.2622845680007, -3176.640832464001], [3489.28827324, -7913.560836720002]],
    [[0.66, -0.12], [13.200000000000001, -10.2], [161.70000000000002, -126.72], [972.4, -882.2], [2950.2000000000003, -3836.25], [3793.6800000000003, -10145.52], [-3030.7199999999993, -15181.320000000002]],
];

/// Worst error over XS per order 0..6, in units of
/// `eps * max(binom(n, k), |reference|)` (control points are within [-1, 1]).
fn worst_error<Cu: CurveAt<S64, 2, f64>>(c: &Cu, n: usize, reference: &[[[f64; 2]; 7]; 8]) -> [f64; 7] {
    let mut worst = [0.0f64; 7];
    for (xi, &x) in XS.iter().enumerate() {
        let got = coeffs::<_, 2, 7>(c, x);
        for k in 0..7 {
            for d in 0..2 {
                let want = reference[xi][k][d];
                let unit = EPS * binom(n, k).max(want.abs());
                worst[k] = worst[k].max((got[k][d] - want).abs() / unit);
            }
        }
    }
    worst
}

/// The Delta^k cancellation grows with k, so higher orders get a wider
/// bound (the offline study over random data saw up to 36 units at k = 6).
fn check_bounds(worst: [f64; 7], what: &str) {
    for (k, &e) in worst.iter().enumerate() {
        let bound = if k <= 2 { 8.0 } else { 48.0 };
        assert!(e <= bound, "{what} order {k}: {e} units ({worst:?})");
    }
}

#[test]
fn accuracy_against_exact_rational() {
    // Power form (degree 10).
    let b10 = Bezier::<f64, 2, 11>::new::<S64>(P10);
    let e10 = worst_error(&b10, 10, &REF10);
    // Measured (f64, 1 lane): 1.5, 1.3, 3.2, 2.9, 4.9, 4.5, 7.9 units for k = 0..6.
    check_bounds(e10, "degree 10");

    // de Casteljau (degree 12).
    let mut p12 = [[0.0; 2]; 13];
    p12[..11].copy_from_slice(&P10);
    p12[11] = [-0.44, 0.73];
    p12[12] = [0.66, -0.12];
    let b12 = Bezier::<f64, 2, 13>::new::<S64>(p12);
    let e12 = worst_error(&b12, 12, &REF12);
    // Measured: 0.3, 0.5, 0.8, 1.7, 1.8, 1.6, 14.4 units for k = 0..6.
    check_bounds(e12, "degree 12");
}

// ---- order truncation ----

fn check_truncation<Cu: CurveAt<S64, D, f64>, const D: usize>(c: &Cu, what: &str) {
    for xi in 0..=20 {
        let x = xi as f64 / 20.0 - 0.05 * (xi % 3) as f64 * 0.1;
        let lo = coeffs::<_, D, 3>(c, x);
        let hi = coeffs::<_, D, 7>(c, x);
        assert_eq!(lo[..], hi[..3], "{what} at {x}");
    }
}

#[test]
fn low_order_jet_is_truncation() {
    check_truncation(&Bezier::<f64, 3, 6>::new::<S64>(points::<3, 6>()), "bezier 6");
    check_truncation(&Bezier::<f64, 2, 2>::new::<S64>(points::<2, 2>()), "bezier 2");
    check_truncation(&Bezier::<f64, 2, 14>::new::<S64>(points::<2, 14>()), "bezier 14");
    let w = [1.0, 0.5, 2.0, 0.75, 1.25];
    check_truncation(&RationalBezier::<f64, 2, 5>::new::<S64>(points::<2, 5>(), w), "rational 5");
}

// ---- rational ----

#[test]
fn unit_weights_reproduce_bezier() {
    // Power path: the denominator's table is exactly [1, 0, ..], so equal.
    let p = points::<3, 5>();
    let (b, r) = (Bezier::<f64, 3, 5>::new::<S64>(p), RationalBezier::<f64, 3, 5>::new::<S64>(p, [1.0; 5]));
    for xi in 0..=16 {
        let x = xi as f64 / 16.0;
        assert_eq!(coeffs::<_, 3, 6>(&b, x), coeffs::<_, 3, 6>(&r, x), "at {x}");
    }
    // de Casteljau path: the denominator's lerps of 1 round, so to rounding.
    let p = points::<2, 13>();
    let (b, r) = (Bezier::<f64, 2, 13>::new::<S64>(p), RationalBezier::<f64, 2, 13>::new::<S64>(p, [1.0; 13]));
    for xi in 0..=16 {
        let x = xi as f64 / 16.0;
        let (gb, gr) = (coeffs::<_, 2, 4>(&b, x), coeffs::<_, 2, 4>(&r, x));
        for k in 0..4 {
            for d in 0..2 {
                let tol = 64.0 * EPS * binom(12, k) * 2f64.powi(k as i32);
                assert!((gb[k][d] - gr[k][d]).abs() <= tol, "x={x} k={k}");
            }
        }
    }
}

#[test]
fn circular_arc_2d() {
    let (c, r) = ([0.3, -0.2], 1.7);
    let (t0, sweep) = (0.4f64, 2.2f64);
    let at = |t: f64| [c[0] + r * t.cos(), c[1] + r * t.sin()];
    let arc = RationalBezier::<f64, 2, 3>::circular_arc::<S64>(c, at(t0), at(t0 + sweep));
    for xi in 0..=32 {
        let x = xi as f64 / 32.0;
        let j = arc.jet::<3>(S64::splat(x));
        let p = j.position();
        let dist = (p[0].extract::<0>() - c[0]).hypot(p[1].extract::<0>() - c[1]);
        assert!((dist - r).abs() <= 8.0 * EPS * r, "radius at {x}: {dist}");
        let k = j.curvature().extract::<0>();
        assert!((k * r - 1.0).abs() <= 1e-13, "curvature at {x}: {k}");
        // Counterclockwise sweep.
        assert!((j.signed_curvature().extract::<0>() * r - 1.0).abs() <= 1e-13);
    }
    let end = coeffs::<_, 2, 1>(&arc, 1.0)[0];
    let want = at(t0 + sweep);
    assert!((end[0] - want[0]).abs() <= 8.0 * EPS && (end[1] - want[1]).abs() <= 8.0 * EPS);

    let m = 64;
    let (mut s, mut h) = (vec![0.0; m + 1], vec![0.0; 4 * m]);
    let len = arc_length::<S64, _>(&arc, m, &mut s, &mut h).value;
    // A 15-point Gauss-Kronrod panel on each of 64 intervals of a smooth speed.
    assert!((len / (r * sweep) - 1.0).abs() <= 1e-13, "length {len} vs {}", r * sweep);
}

#[test]
fn circular_arc_3d() {
    // An arc in a tilted plane: orthonormal u, v, so p(t) = c + r (cos t u + sin t v).
    let c = [1.0, -2.0, 0.5];
    let r = 0.8;
    let s3 = 1.0 / 3f64.sqrt();
    let s2 = 1.0 / 2f64.sqrt();
    let u = [s3, s3, s3];
    let v = [s2, -s2, 0.0];
    let n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    let at = |t: f64| core::array::from_fn::<f64, 3, _>(|d| c[d] + r * (t.cos() * u[d] + t.sin() * v[d]));
    let sweep = 1.3;
    let arc = RationalBezier::<f64, 3, 3>::circular_arc::<S64>(c, at(0.0), at(sweep));
    for xi in 0..=32 {
        let x = xi as f64 / 32.0;
        let j = arc.jet::<4>(S64::splat(x));
        let p = j.position().0.map(|v| v.extract::<0>());
        let rel = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
        let dist = (rel[0] * rel[0] + rel[1] * rel[1] + rel[2] * rel[2]).sqrt();
        assert!((dist - r).abs() <= 16.0 * EPS, "radius at {x}: {dist}");
        let off = rel[0] * n[0] + rel[1] * n[1] + rel[2] * n[2];
        assert!(off.abs() <= 16.0 * EPS, "plane at {x}: {off}");
        assert!((j.curvature().extract::<0>() * r - 1.0).abs() <= 1e-13);
        assert!(j.torsion().extract::<0>().abs() <= 1e-10, "torsion at {x}");
    }
    let m = 64;
    let (mut s, mut h) = (vec![0.0; m + 1], vec![0.0; 4 * m]);
    let len = arc_length::<S64, _>(&arc, m, &mut s, &mut h).value;
    assert!((len / (r * sweep) - 1.0).abs() <= 1e-13, "length {len}");
}

// ---- wide vectors ----

type B3 = Bezier<f64, 3, 6>;
type B14 = Bezier<f64, 2, 14>;
type R3 = RationalBezier<f64, 2, 3>;
type R5 = RationalBezier<f64, 3, 5>;

const ROWS: usize = 5 * (3 + 2 + 2 + 3);

#[inline(always)]
fn put<V: CurveVector<Element = f64>, Cu: CurveAt<V, D, f64>, const D: usize>(
    c: &Cu,
    x: V,
    out: &mut [f64],
    row: &mut usize,
    n: usize,
    i: usize,
) {
    let j = c.jet::<5>(x);
    for d in 0..D {
        for k in 0..5 {
            j.coords[d].c[k].copy_to_slice(&mut out[*row * n + i..]);
            *row += 1;
        }
    }
}

#[thermite::dispatch(V, outline)]
fn all_jets<V: CurveVector<Element = f64>>(b3: B3, b14: B14, r3: R3, r5: R5, xs: &[f64], out: &mut [f64]) {
    let n = xs.len();
    let mut i = 0;
    while i + V::LANES <= n {
        let x = V::from_slice(&xs[i..]);
        let mut row = 0;
        put(&b3, x, out, &mut row, n, i);
        put(&b14, x, out, &mut row, n, i);
        put(&r3, x, out, &mut row, n, i);
        put(&r5, x, out, &mut row, n, i);
        i += V::LANES;
    }
}

#[test]
fn wide_matches_one_lane() {
    let b3 = B3::new::<S64>(points::<3, 6>());
    let b14 = B14::new::<S64>(points::<2, 14>());
    let r3 = R3::circular_arc::<S64>([0.0, 0.0], [1.0, 0.0], [0.0, 1.0]);
    let r5 = R5::new::<S64>(points::<3, 5>(), [1.0, 0.5, 2.0, 0.75, 1.25]);
    let xs: Vec<f64> = (0..1024).map(|i| i as f64 / 1023.0).collect();
    let n = xs.len();
    let mut one = vec![0.0; ROWS * n];
    all_jets::<S64>(b3, b14, r3, r5, &xs, &mut one);
    let mut wide = vec![0.0; ROWS * n];
    thermite::dispatch_dyn!(for<S> |b3: B3, b14: B14, r3: R3, r5: R5, xs: &[f64], wide: &mut [f64]| {
        all_jets::<f64xN>(b3, b14, r3, r5, xs, wide);
    });
    // mul_adde fuses and poly takes Estrin on wide backends, not on one lane:
    // compare to rounding, relative to each row's largest value.
    for row in 0..ROWS {
        let (a, b) = (&one[row * n..(row + 1) * n], &wide[row * n..(row + 1) * n]);
        let scale = a.iter().fold(1.0f64, |m, v| m.max(v.abs()));
        for i in 0..n {
            assert!(
                (a[i] - b[i]).abs() <= 64.0 * EPS * scale,
                "row {row} at {}: {} vs {}",
                xs[i],
                a[i],
                b[i]
            );
        }
    }
}

// ---- construction: per-lane storage, batches ----

/// Control points of curve `c` (lane or batch index): distinct per curve.
fn curve_points<const D: usize, const N: usize>(c: usize) -> [[f64; D]; N] {
    let mut p = points::<D, N>();
    for i in 0..N {
        for d in 0..D {
            p[i][d] += 0.37 * c as f64 - 0.11 * (i * d) as f64 * c as f64;
        }
    }
    p
}

fn curve_weights<const N: usize>(c: usize) -> [f64; N] {
    core::array::from_fn(|i| 0.5 + 0.25 * ((i + c) % 3) as f64)
}

/// Jets of `a` and `b` at `x` agree bitwise on lane `l`.
#[inline(always)]
fn same_lane<A: CurveAt<V, D, SA>, B: CurveAt<V, D, SB>, SA, SB, V, const D: usize>(
    a: &A,
    b: &B,
    x: V,
    l: usize,
    what: &str,
) where
    V: CurveVector<Element = f64>,
    SA: IntoVector<V>,
    SB: IntoVector<V>,
{
    let (ja, jb) = (a.jet::<4>(x), b.jet::<4>(x));
    for d in 0..D {
        for k in 0..4 {
            let (p, q) = (ja.coords[d].c[k].extractv(l), jb.coords[d].c[k].extractv(l));
            assert!(p.to_bits() == q.to_bits(), "{what}: lane {l} coord {d} c{k}: {p:e} vs {q:e}");
        }
    }
}

/// Per-lane Beziers against scalar ones built from each lane's points, and
/// batches against single builds, all in `V` (same vector type, so bitwise).
#[thermite::dispatch(V, outline)]
fn construction_checks<V: CurveVector<Element = f64>>() {
    const N: usize = 4;
    let lanes = V::LANES;
    // Per-lane cubic: lane l holds curve_points(l).
    let mut pv = [[V::ZERO; 2]; N];
    let mut wv = [V::ZERO; N];
    for l in 0..lanes {
        let (p, w) = (curve_points::<2, N>(l), curve_weights::<N>(l));
        for i in 0..N {
            for d in 0..2 {
                pv[i][d] = pv[i][d].insertv(l, p[i][d]);
            }
            wv[i] = wv[i].insertv(l, w[i]);
        }
    }
    let per_lane = Bezier::new_v(pv);
    let per_lane_r = RationalBezier::new_v(pv, wv);
    for x in [0.0, 0.3, 0.71, 1.0, 1.4] {
        let xv = V::splat(x) + V::indexed() * V::splat(0.01);
        for l in 0..lanes {
            let s = Bezier::new::<V>(curve_points::<2, N>(l));
            same_lane(&per_lane, &s, xv, l, "per-lane bezier");
            let r = RationalBezier::new::<V>(curve_points::<2, N>(l), curve_weights::<N>(l));
            same_lane(&per_lane_r, &r, xv, l, "per-lane rational");
        }
    }
    // Batches, with a ragged count, against single builds.
    for count in [1, lanes, 2 * lanes + 1] {
        let pts: Vec<[[f64; 3]; 6]> = (0..count).map(curve_points::<3, 6>).collect();
        let ws: Vec<[f64; 6]> = (0..count).map(curve_weights::<6>).collect();
        let mut out = vec![Bezier::<f64, 3, 6>::default(); count];
        let mut out_r = vec![RationalBezier::<f64, 3, 6>::default(); count];
        Bezier::batch::<V>(&pts, &mut out);
        RationalBezier::batch::<V>(&pts, &ws, &mut out_r);
        let xv = V::splat(0.2) + V::indexed() * V::splat(0.05);
        for c in 0..count {
            let s = Bezier::new::<V>(pts[c]);
            let r = RationalBezier::new::<V>(pts[c], ws[c]);
            for l in 0..lanes {
                same_lane(&out[c], &s, xv, l, "bezier batch");
                same_lane(&out_r[c], &r, xv, l, "rational batch");
            }
        }
    }
}

#[test]
fn per_lane_and_batch_construction() {
    construction_checks::<S64>();
    thermite::dispatch_dyn!(for<S> || {
        construction_checks::<f64xN>();
    });
}

/// Derivatives of a per-lane cubic on one lane against the Bernstein forms.
#[test]
fn per_lane_cubic_jet_on_one_lane() {
    let p = curve_points::<2, 4>(3);
    let mut pv = [[S64::ZERO; 2]; 4];
    for i in 0..4 {
        for d in 0..2 {
            pv[i][d] = S64::splat(p[i][d]);
        }
    }
    let b = Bezier::new_v(pv);
    for x in [0.0, 0.25, 0.6, 1.0] {
        let j = b.jet::<4>(S64::splat(x));
        let u = 1.0 - x;
        for d in 0..2 {
            let [p0, p1, p2, p3] = [p[0][d], p[1][d], p[2][d], p[3][d]];
            let want = [
                u * u * u * p0 + 3.0 * u * u * x * p1 + 3.0 * u * x * x * p2 + x * x * x * p3,
                3.0 * (u * u * (p1 - p0) + 2.0 * u * x * (p2 - p1) + x * x * (p3 - p2)),
                6.0 * (u * (p2 - 2.0 * p1 + p0) + x * (p3 - 2.0 * p2 + p1)),
                6.0 * (p3 - 3.0 * p2 + 3.0 * p1 - p0),
            ];
            for k in 0..4 {
                let got = j.derivative(k)[d].extract::<0>();
                let scale = want.iter().fold(1.0f64, |m, v| m.max(v.abs()));
                assert!((got - want[k]).abs() <= 16.0 * EPS * scale, "x {x} coord {d} order {k}: {got} vs {}", want[k]);
            }
        }
    }
}
