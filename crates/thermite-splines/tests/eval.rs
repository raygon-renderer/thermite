//! Expected values come from polynomial reproduction, derived symbolically:
//! with `h = 1`, `x0 = 0` and coefficients `c_j = (j - 1)^d`, Catmull-Rom
//! returns `x^d` exactly for `d <= 2`, and the cubic B-spline returns `x` for
//! `d = 1` and `x^2 + 1/3` for `d = 2`.

use thermite::prelude::*;
use thermite_splines::{
    Basis, CatmullRom, CubicBSpline, CubicHermite, Curve, CurveAt, Frames, Knots, Monomial, NonUniform, Segment, Spline,
    SplineBank, SplineCurve, SplineSurface, SplineVector, Uniform, convert, fetch, fit,
};
use thermite_curves::{
    arc_length, arc_length_maps, bake_polyline, closest, frames_by_length, frames_by_length_closed,
    frames_closed, rotation_minimizing, rotation_minimizing_closed,
};

type S64 = Vector<f64>;

const SEGMENTS: usize = 9;

fn power_coeffs(d: i32, n: usize) -> Vec<f64> {
    (0..n).map(|j| (j as f64 - 1.0).powi(d)).collect()
}

/// Points across the domain, including both ends and every knot.
fn points() -> Vec<f64> {
    (0..=SEGMENTS * 8).map(|p| p as f64 / 8.0).collect()
}

fn assert_close(got: f64, want: f64, what: &str) {
    let tol = 8.0 * f64::EPSILON * want.abs().max(1.0);
    assert!((got - want).abs() <= tol, "{what}: got {got}, want {want}");
}

#[test]
fn weights_sum_to_one() {
    for p in 0..=64 {
        let t = S64::splat(p as f64 / 64.0);
        let cr: f64 = CatmullRom::weights(t).iter().map(|w| w.extract::<0>()).sum();
        let bs: f64 = CubicBSpline::weights(t).iter().map(|w| w.extract::<0>()).sum();
        assert_close(cr, 1.0, "catmull-rom");
        assert_close(bs, 1.0, "b-spline");
    }
}

#[test]
fn catmull_rom_reproduces_quadratics() {
    let knots = Uniform::new(0.0, 1.0, SEGMENTS);
    for d in 0..=2 {
        let c = power_coeffs(d, SEGMENTS + 3);
        let s = Spline::<_, _, CatmullRom>::new(knots, &c);
        for x in points() {
            assert_close(s.eval(S64::splat(x)).extract::<0>(), x.powi(d), "catmull-rom");
        }
    }
}

#[test]
fn bspline_reproduces_lines_and_offsets_quadratics() {
    let knots = Uniform::new(0.0, 1.0, SEGMENTS);
    let c1 = power_coeffs(1, SEGMENTS + 3);
    let c2 = power_coeffs(2, SEGMENTS + 3);
    let s1 = Spline::<_, _, CubicBSpline>::new(knots, &c1);
    let s2 = Spline::<_, _, CubicBSpline>::new(knots, &c2);
    for x in points() {
        assert_close(s1.eval(S64::splat(x)).extract::<0>(), x, "b-spline line");
        assert_close(
            s2.eval(S64::splat(x)).extract::<0>(),
            x * x + 1.0 / 3.0,
            "b-spline quadratic",
        );
    }
}

#[test]
fn locate_clamps_out_of_domain_and_nan() {
    let u = Uniform::new(0.0, 1.0, SEGMENTS);
    let k: Vec<f64> = (0..=SEGMENTS).map(|j| j as f64).collect();
    let nu = NonUniform::new(&k);
    for x in [-1e300, -1.0, f64::NAN, 1e300, f64::INFINITY, f64::NEG_INFINITY] {
        let (i, _) = u.locate(S64::splat(x));
        assert!((i.extract::<0>() as usize) < SEGMENTS, "uniform index for {x}");
        let (i, _) = nu.locate(S64::splat(x));
        assert!((i.extract::<0>() as usize) < SEGMENTS, "non-uniform index for {x}");
    }
}

#[test]
fn non_uniform_locate_brackets_x() {
    // Uneven spacing: k_j = j^2 / 4.
    let k: Vec<f64> = (0..=13).map(|j| (j * j) as f64 / 4.0).collect();
    let nu = NonUniform::new(&k);
    let last = *k.last().unwrap();
    for p in 0..=400 {
        let x = last * p as f64 / 400.0;
        let (i, t) = nu.locate(S64::splat(x));
        let (i, t) = (i.extract::<0>() as usize, t.extract::<0>());
        assert!(k[i] <= x && x <= k[i + 1], "x = {x} not in segment {i}");
        assert_close(k[i] + t * (k[i + 1] - k[i]), x, "t reconstructs x");
    }
}

/// Lane-parallel results vs the 1-lane scalar path, per backend and tail length.
#[thermite::dispatch(V, outline)]
fn spline_slice_matches_scalar<V: SplineVector<Element = f64>, B: Basis>(knots: Uniform<f64>, c: &[f64], xs: &[f64]) {
    let s = Spline::<_, _, B>::new(knots, c);
    let mut out = vec![0.0; xs.len()];
    s.eval_slice::<V>(xs, &mut out);
    for (&x, &got) in xs.iter().zip(&out) {
        assert_close(got, s.eval(S64::splat(x)).extract::<0>(), "eval_slice");
    }
}

#[test]
fn eval_slice_all_tails() {
    let knots = Uniform::new(-2.0, 0.5, SEGMENTS);
    // Non-polynomial data, so every coefficient matters.
    let c: Vec<f64> = (0..SEGMENTS + 3).map(|j| ((j * 7 % 5) as f64) - 1.5).collect();
    for len in 0..=19 {
        let xs: Vec<f64> = (0..len).map(|p| -2.5 + p as f64 * 0.31).collect();
        thermite::dispatch_dyn!(for<S> |knots: Uniform<f64>, c: &[f64], xs: &[f64]| {
            spline_slice_matches_scalar::<f64xN, CatmullRom>(knots, &c, &xs)
        });
        thermite::dispatch_dyn!(for<S> |knots: Uniform<f64>, c: &[f64], xs: &[f64]| {
            spline_slice_matches_scalar::<f64xN, CubicBSpline>(knots, &c, &xs)
        });
    }
}

/// Bank kernels vs one `Spline` per column.
#[thermite::dispatch(V, outline)]
fn bank_matches_columns<V: SplineVector<Element = f64>>(knots: Uniform<f64>, splines: usize, stride: usize) {
    let rows = SEGMENTS + 3;
    let coeffs: Vec<f64> = (0..rows * stride)
        .map(|n| ((n * 13 % 11) as f64) * 0.25 - 1.0)
        .collect();
    let bank = SplineBank::<_, _, CatmullRom>::new(knots, &coeffs, splines, stride);
    let columns: Vec<Vec<f64>> = (0..splines)
        .map(|s| (0..rows).map(|j| coeffs[j * stride + s]).collect())
        .collect();
    let xs: Vec<f64> = (0..23).map(|p| -0.3 + p as f64 * 0.43).collect();

    let mut grid = vec![0.0; xs.len() * stride];
    bank.eval_grid::<V>(&xs, &mut grid);
    for (p, &x) in xs.iter().enumerate() {
        for (s, col) in columns.iter().enumerate() {
            let want = Spline::<_, _, CatmullRom>::new(knots, col)
                .eval(S64::splat(x))
                .extract::<0>();
            assert_close(grid[p * stride + s], want, "eval_grid");
        }
    }

    let mut first = 0;
    while first + V::LANES <= splines {
        let x = V::from_slice(&xs[first % 8..]);
        let mut got = vec![0.0; V::LANES];
        bank.eval_lanes(first, x).copy_to_slice(&mut got);
        for (l, &got) in got.iter().enumerate() {
            let want = Spline::<_, _, CatmullRom>::new(knots, &columns[first + l])
                .eval(S64::splat(xs[first % 8 + l]))
                .extract::<0>();
            assert_close(got, want, "eval_lanes");
        }
        first += V::LANES;
    }
}

#[test]
fn bank_grid_and_lanes() {
    let knots = Uniform::new(0.0, 0.75, SEGMENTS);
    for splines in [1usize, 5, 16, 21] {
        let stride = splines.next_multiple_of(16);
        thermite::dispatch_dyn!(for<S> |knots: Uniform<f64>, splines: usize, stride: usize| {
            bank_matches_columns::<f64xN>(knots, splines, stride)
        });
    }
}

/// Every fetch strategy vs `Gather` on the same inputs: identical values and
/// the same FMA chain, so results must match bitwise.
#[thermite::dispatch(V, outline)]
fn fetch_paths_agree<V: SplineVector>(c: &[V::Element], xs: &[V::Element]) {
    let segments = c.len() - 3;
    let knots = Uniform::new(V::Element::ZERO, V::Element::ONE, segments);
    let s = Spline::<_, _, CatmullRom>::new(knots, c);
    let mut want = vec![V::Element::ZERO; V::LANES];
    let mut got = vec![V::Element::ZERO; V::LANES];
    for x in xs.chunks_exact(V::LANES) {
        let x = V::from_slice(x);
        s.eval_with::<V, fetch::Gather>(x).copy_to_slice(&mut want);
        for (name, v) in [
            ("transposed", s.eval_with::<V, fetch::Transposed>(x)),
            ("window", s.eval_with::<V, fetch::Window>(x)),
            ("broadcast", s.eval_with::<V, fetch::Broadcast>(x)),
        ] {
            v.copy_to_slice(&mut got);
            assert_eq!(got, want, "{name} disagrees with gather");
        }
    }
}

fn fetch_inputs(n: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
    let c: Vec<f64> = (0..n + 3).map(|j| ((j * 37 % 23) as f64) * 0.125 - 1.0).collect();
    let n = n as f64;
    // Dense ascending (window path), scattered (transposed path), the far end of
    // the table (window bound check), and out-of-domain values.
    let dense: Vec<f64> = (0..64).map(|p| p as f64 * 0.11).collect();
    let scattered: Vec<f64> = (0..64).map(|p| ((p * 7919) % 1000) as f64 / 1000.0 * n).collect();
    let tail: Vec<f64> = (0..64).map(|p| n - p as f64 * 0.05).collect();
    let wild: Vec<f64> = (0..64).map(|p| (p as f64 - 32.0) * n / 8.0).collect();
    (c, vec![dense, scattered, tail, wild])
}

#[test]
fn fetch_paths_agree_all_widths() {
    for n in [1, 2, 5, 13, 40, 300] {
        let (c, sets) = fetch_inputs(n);
        let c32: Vec<f32> = c.iter().map(|&v| v as f32).collect();
        for xs in &sets {
            let xs32: Vec<f32> = xs.iter().map(|&v| v as f32).collect();
            thermite::dispatch_dyn!(for<S> |c: &[f64], xs: &[f64], c32: &[f32], xs32: &[f32]| {
                fetch_paths_agree::<f64xN>(c, xs);
                fetch_paths_agree::<f64x2>(c, xs);
                fetch_paths_agree::<f64x4>(c, xs);
                fetch_paths_agree::<f64x8>(c, xs);
                fetch_paths_agree::<f32xN>(c32, xs32);
                fetch_paths_agree::<f32x4>(c32, xs32);
                fetch_paths_agree::<f32x8>(c32, xs32);
                fetch_paths_agree::<f32x16>(c32, xs32);
            });
            fetch_paths_agree::<S64>(&c, xs);
        }
    }
}

/// `Segment` runs the same FMA and clamp as a one-segment `Uniform`, and its
/// broadcast reads the same coefficients, so the two agree bitwise.
#[thermite::dispatch(V, outline)]
fn single_segment_matches_uniform<V: SplineVector, B: Basis>(
    c: &[V::Element],
    xs: &[V::Element],
    x0: V::Element,
    x1: V::Element,
) {
    let seg = Spline::<_, _, B>::new(Segment::new(x0, x1), c);
    let uni = Spline::<_, _, B>::new(Uniform::new(x0, x1 - x0, 1), c);
    let tol = V::splat(V::Element::from_int(64)) * <V as FloatVector>::EPSILON;
    for x in xs.chunks_exact(V::LANES) {
        let x = V::from_slice(x);
        // Segment knots evaluate the power form, Uniform the weights: equal up
        // to rounding.
        let (p, q) = (seg.eval(x), uni.eval(x));
        let ok = (p - q).abs().cmp_le(tol * (V::ONE + q.abs())) | (p.cmp_ne(p) & q.cmp_ne(q));
        assert!(ok.all(), "segment {p:?} vs uniform {q:?}");
    }
}

#[test]
fn single_segment_all_widths() {
    let c: &[f64] = &[0.5, -1.25, 2.0, 0.75];
    let c32: &[f32] = &[0.5, -1.25, 2.0, 0.75];
    let xs: Vec<f64> = (0..64).map(|p| -1.0 + p as f64 * 0.07).chain([f64::NAN; 16]).collect();
    let xs32: Vec<f32> = xs.iter().map(|&v| v as f32).collect();
    thermite::dispatch_dyn!(for<S> |c: &[f64], xs: &[f64], c32: &[f32], xs32: &[f32]| {
        single_segment_matches_uniform::<f64xN, CatmullRom>(c, xs, -0.5, 2.5);
        single_segment_matches_uniform::<f64x2, CubicBSpline>(c, xs, -0.5, 2.5);
        single_segment_matches_uniform::<f64x8, CatmullRom>(c, xs, -0.5, 2.5);
        single_segment_matches_uniform::<f32xN, CatmullRom>(c32, xs32, -0.5, 2.5);
        single_segment_matches_uniform::<f32x16, CubicBSpline>(c32, xs32, -0.5, 2.5);
    });
}

/// `f(x) = x^3 - 2x + 1` on uneven knots, in both per-segment forms. Both
/// reproduce cubics exactly, so the only error is rounding.
fn cubic(x: f64) -> (f64, f64, f64, f64) {
    (x * x * x - 2.0 * x + 1.0, 3.0 * x * x - 2.0, 6.0 * x, 6.0)
}

fn per_segment_coeffs(k: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let (mut mono, mut herm) = (Vec::new(), Vec::new());
    for w in k.windows(2) {
        let (a, h) = (w[0], w[1] - w[0]);
        let (f0, d0, dd0, ddd0) = cubic(a);
        let (f1, d1, _, _) = cubic(w[1]);
        // Taylor terms of f(a + h t).
        mono.extend([f0, h * d0, h * h * dd0 / 2.0, h * h * h * ddd0 / 6.0]);
        herm.extend([f0, h * d0, f1, h * d1]);
    }
    (mono, herm)
}

#[thermite::dispatch(V, outline)]
fn per_segment_reproduces_cubic<V: SplineVector<Element = f64>, F: fetch::Fetch>(
    k: &[f64],
    mono: &[f64],
    herm: &[f64],
    xs: &[f64],
) {
    let m = Spline::<_, _, Monomial>::new(NonUniform::new(k), mono);
    let h = Spline::<_, _, CubicHermite>::new(NonUniform::new(k), herm);
    let mut a = vec![0.0; V::LANES];
    let mut b = vec![0.0; V::LANES];
    for x in xs.chunks_exact(V::LANES) {
        m.eval_with::<V, F>(V::from_slice(x)).copy_to_slice(&mut a);
        h.eval_with::<V, F>(V::from_slice(x)).copy_to_slice(&mut b);
        for l in 0..V::LANES {
            let want = cubic(x[l]).0;
            let tol = 64.0 * f64::EPSILON * (x[l].abs().powi(3) + 2.0 * x[l].abs() + 1.0);
            assert!((a[l] - want).abs() <= tol, "monomial at {}: {} vs {want}", x[l], a[l]);
            assert!((b[l] - want).abs() <= tol, "hermite at {}: {} vs {want}", x[l], b[l]);
        }
    }
}

#[test]
fn per_segment_forms_exact_on_uneven_knots() {
    let k: Vec<f64> = (0..=11).map(|j| -3.0 + (j * j) as f64 / 20.0).collect();
    let (mono, herm) = per_segment_coeffs(&k);
    let (lo, hi) = (k[0], *k.last().unwrap());
    let xs: Vec<f64> = (0..256).map(|p| lo + (hi - lo) * p as f64 / 255.0).collect();
    thermite::dispatch_dyn!(for<S> |k: &[f64], mono: &[f64], herm: &[f64], xs: &[f64]| {
        per_segment_reproduces_cubic::<f64xN, fetch::Transposed>(k, mono, herm, xs);
        per_segment_reproduces_cubic::<f64xN, fetch::Gather>(k, mono, herm, xs);
        per_segment_reproduces_cubic::<f64xN, fetch::Broadcast>(k, mono, herm, xs);
        per_segment_reproduces_cubic::<f64x2, fetch::Transposed>(k, mono, herm, xs);
        per_segment_reproduces_cubic::<f64x8, fetch::Window>(k, mono, herm, xs);
    });
    per_segment_reproduces_cubic::<S64, fetch::Transposed>(&k, &mono, &herm, &xs);
}

/// A bank of per-segment splines vs one `Spline` per column, on uneven knots.
#[thermite::dispatch(V, outline)]
fn per_segment_bank_matches<V: SplineVector<Element = f64>>(k: &[f64], splines: usize, stride: usize) {
    let rows = 4 * (k.len() - 1);
    let coeffs: Vec<f64> = (0..rows * stride)
        .map(|n| ((n * 29 % 17) as f64) * 0.125 - 1.0)
        .collect();
    let bank = SplineBank::<_, _, CubicHermite>::new(NonUniform::new(k), &coeffs, splines, stride);
    let columns: Vec<Vec<f64>> = (0..splines)
        .map(|s| (0..rows).map(|j| coeffs[j * stride + s]).collect())
        .collect();
    let xs: Vec<f64> = (0..19).map(|p| k[0] - 0.2 + p as f64 * 0.37).collect();
    let mut grid = vec![0.0; xs.len() * stride];
    bank.eval_grid::<V>(&xs, &mut grid);
    for (p, &x) in xs.iter().enumerate() {
        for (s, col) in columns.iter().enumerate() {
            let want = Spline::<_, _, CubicHermite>::new(NonUniform::new(k), col)
                .eval(S64::splat(x))
                .extract::<0>();
            assert_close(grid[p * stride + s], want, "per-segment eval_grid");
        }
    }
    if splines >= V::LANES {
        let x = V::from_slice(&xs);
        let mut got = vec![0.0; V::LANES];
        bank.eval_lanes(0, x).copy_to_slice(&mut got);
        for l in 0..V::LANES {
            let want = Spline::<_, _, CubicHermite>::new(NonUniform::new(k), &columns[l])
                .eval(S64::splat(xs[l]))
                .extract::<0>();
            assert_close(got[l], want, "per-segment eval_lanes");
        }
    }
}

#[test]
fn per_segment_bank() {
    let k: Vec<f64> = (0..=7).map(|j| (j * j) as f64 / 7.0).collect();
    for splines in [1usize, 9, 16] {
        let stride = splines.next_multiple_of(16);
        thermite::dispatch_dyn!(for<S> |k: &[f64], splines: usize, stride: usize| {
            per_segment_bank_matches::<f64xN>(k, splines, stride);
        });
    }
}

/// `eval_grid_tiled` runs the same FMA chain per output as `eval_grid`, so the
/// two agree bitwise, whatever mix of shared and split segments the points hit.
#[thermite::dispatch(V, outline)]
fn tiled_matches_grid<V: SplineVector<Element = f64>, B: Basis>(c: &[f64], splines: usize, stride: usize, xs: &[f64]) {
    let rows = c.len() / stride;
    let segments = (rows - 4) / B::STRIDE + 1;
    let bank = SplineBank::<_, _, B>::new(Uniform::new(0.0, 1.0, segments), c, splines, stride);
    let mut a = vec![0.0; xs.len() * stride];
    let mut b = vec![1.0; xs.len() * stride];
    bank.eval_grid::<V>(xs, &mut a);
    bank.eval_grid_tiled::<V>(xs, &mut b);
    assert_eq!(a, b, "tiled grid disagrees");
}

#[test]
fn tiled_grid_all_patterns() {
    let segments = 6;
    const STRIDE: usize = 16;
    let stride = STRIDE;
    let cr: Vec<f64> = (0..(segments + 3) * stride)
        .map(|n| ((n * 31 % 13) as f64) * 0.25 - 1.5)
        .collect();
    let mono: Vec<f64> = (0..4 * segments * stride)
        .map(|n| ((n * 31 % 13) as f64) * 0.25 - 1.5)
        .collect();
    // Sorted dense (mostly pairs), alternating segments (no pairs), odd counts, empty.
    let sets: Vec<Vec<f64>> = vec![
        (0..41).map(|p| p as f64 * 0.13).collect(),
        (0..20).map(|p| if p % 2 == 0 { 0.5 } else { 4.5 }).collect(),
        vec![2.2, 2.3, 2.4],
        vec![1.0],
        vec![],
    ];
    for xs in &sets {
        thermite::dispatch_dyn!(for<S> |cr: &[f64], mono: &[f64], xs: &[f64]| {
            tiled_matches_grid::<f64xN, CatmullRom>(cr, 11, STRIDE, xs);
            tiled_matches_grid::<f64x2, CatmullRom>(cr, 16, STRIDE, xs);
            tiled_matches_grid::<f64xN, Monomial>(mono, 16, STRIDE, xs);
        });
    }
}

// ---- fitting -------------------------------------------------------------

/// Sample rows for `splines` columns, padded to `stride`: column `s` is
/// `f(x_j) + s`.
fn rows(xs: &[f64], stride: usize, splines: usize, f: impl Fn(f64) -> f64) -> Vec<f64> {
    let mut v = vec![0.0; xs.len() * stride];
    for (j, &x) in xs.iter().enumerate() {
        for s in 0..splines {
            v[j * stride + s] = f(x) + s as f64;
        }
    }
    v
}

fn column(rows: &[f64], stride: usize, s: usize) -> Vec<f64> {
    rows.chunks_exact(stride).map(|r| r[s]).collect()
}

#[thermite::dispatch(V, outline)]
fn fit_rows<V: SplineVector<Element = f64>>(kind: u8, x: &[f64], ys: &[f64], stride: usize, out: &mut [f64]) {
    match kind {
        0 => fit::catmull_rom::<V>(ys, stride, out),
        1 => fit::pchip::<V>(x, ys, stride, out),
        _ => fit::bspline_natural::<V>(ys, stride, out),
    }
}

/// Fit with the widest native vector and with 1-lane vectors, and check they
/// agree to rounding (`mul_adde` fuses on some backends and not others).
fn fit_both(kind: u8, x: &[f64], ys: &[f64], stride: usize, out_rows: usize) -> Vec<f64> {
    let mut wide = vec![f64::NAN; out_rows * stride];
    let mut one = vec![f64::NAN; out_rows * stride];
    thermite::dispatch_dyn!(
        for<S> |kind: u8, x: &[f64], ys: &[f64], stride: usize, wide: &mut [f64]| {
            fit_rows::<f64xN>(kind, x, ys, stride, wide);
        }
    );
    fit_rows::<S64>(kind, x, ys, stride, &mut one);
    for (&a, &b) in wide.iter().zip(&one) {
        assert_close(a, b, "wide vs 1-lane fit");
    }
    wide
}

#[test]
fn fit_catmull_rom_passes_through_samples() {
    let n = 9;
    let knots: Vec<f64> = (0..n).map(|j| j as f64).collect();
    let (stride, splines) = (16, 11);
    let ys = rows(&knots, stride, splines, |x| (x * 0.7).sin() * 3.0);
    let c = fit_both(0, &knots, &ys, stride, fit::catmull_rom_rows(n));
    for s in 0..splines {
        let col = column(&c, stride, s);
        let sp = Spline::<_, _, CatmullRom>::new(Uniform::new(0.0, 1.0, n - 1), &col);
        for (j, &x) in knots.iter().enumerate() {
            assert_eq!(
                sp.eval(S64::splat(x)).extract::<0>(),
                ys[j * stride + s],
                "knot {j}, spline {s}"
            );
        }
    }
}

/// Slopes from scipy 1.16 `PchipInterpolator(x, y).derivative()(x)` for these
/// samples.
#[test]
fn fit_pchip_matches_scipy() {
    let x = [0.0, 0.5, 1.7, 2.0, 3.1, 4.0, 4.2, 6.0];
    let y = [1.0, 1.5, 1.5, 0.2, -0.4, -0.4, 2.0, 2.1];
    let want = [
        1.2941176470588236,
        0.0,
        0.0,
        -1.137105171815342,
        0.0,
        0.0,
        0.1503131524008352,
        0.0,
    ];
    let stride = 8;
    let ys = rows(&x, stride, 1, |_| 0.0)
        .iter()
        .enumerate()
        .map(|(n, &v)| if n % stride == 0 { y[n / stride] } else { v })
        .collect::<Vec<_>>();
    let c = fit_both(1, &x, &ys, stride, fit::pchip_rows(x.len()));
    let col = column(&c, stride, 0);
    for k in 0..x.len() - 1 {
        let h = x[k + 1] - x[k];
        assert_eq!(col[4 * k], y[k]);
        assert_eq!(col[4 * k + 2], y[k + 1]);
        assert_close(col[4 * k + 1] / h, want[k], "pchip left slope");
        assert_close(col[4 * k + 3] / h, want[k + 1], "pchip right slope");
    }
    // Three samples: the end rule with a sign change but no clamp.
    let (x2, y2, want2) = (
        [0.0, 1.0, 3.0],
        [0.0, 1.0, -5.0],
        [2.3333333333333335, 0.0, -5.666666666666667],
    );
    let ys2: Vec<f64> = y2
        .iter()
        .flat_map(|&v| [v, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        .collect();
    let c2 = column(&fit_both(1, &x2, &ys2, stride, fit::pchip_rows(3)), stride, 0);
    for k in 0..2 {
        let h = x2[k + 1] - x2[k];
        assert_close(c2[4 * k + 1] / h, want2[k], "pchip3 left slope");
        assert_close(c2[4 * k + 3] / h, want2[k + 1], "pchip3 right slope");
    }
}

#[test]
fn fit_pchip_monotone_and_bounded() {
    // Monotone data with flat runs and a jump, uneven knots.
    let x: Vec<f64> = (0..14).map(|j| (j as f64).powf(1.3)).collect();
    let y = [0.0, 0.0, 0.1, 0.2, 3.0, 3.0, 3.0, 3.1, 3.15, 7.0, 7.0, 7.2, 9.0, 9.0];
    let stride = 8;
    let ys: Vec<f64> = y.iter().flat_map(|&v| [v, -v, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]).collect();
    let c = fit_both(1, &x, &ys, stride, fit::pchip_rows(x.len()));
    for (s, sign) in [(0, 1.0), (1, -1.0)] {
        let col = column(&c, stride, s);
        let sp = Spline::<_, _, CubicHermite>::new(NonUniform::new(&x), &col);
        let mut prev = f64::NEG_INFINITY;
        for p in 0..=2000 {
            let xv = x[0] + (x[13] - x[0]) * p as f64 / 2000.0;
            let v = sign * sp.eval(S64::splat(xv)).extract::<0>();
            assert!(v >= prev - 1e-12, "not monotone at {xv}: {v} < {prev}");
            prev = v;
        }
        for k in 0..13 {
            let (lo, hi) = (y[k].min(y[k + 1]), y[k].max(y[k + 1]));
            for q in 0..=50 {
                let xv = x[k] + (x[k + 1] - x[k]) * q as f64 / 50.0;
                let v = sign * sp.eval(S64::splat(xv)).extract::<0>();
                assert!(v >= lo - 1e-12 && v <= hi + 1e-12, "overshoot in segment {k}: {v}");
            }
        }
    }
}

#[test]
fn fit_bspline_interpolates_with_natural_ends() {
    for n in [2usize, 3, 4, 7, 40, 200] {
        let knots: Vec<f64> = (0..n).map(|j| j as f64).collect();
        let (stride, splines) = (16, 13);
        let ys = rows(&knots, stride, splines, |x| (x * 0.37).cos() * 2.0 + x * 0.1);
        let c = fit_both(2, &knots, &ys, stride, fit::bspline_rows(n));
        for s in 0..splines {
            let col = column(&c, stride, s);
            // Natural: zero second difference of the end coefficients.
            assert_close(col[0] - 2.0 * col[1] + col[2], 0.0, "natural start");
            assert_close(col[n - 1] - 2.0 * col[n] + col[n + 1], 0.0, "natural end");
            let sp = Spline::<_, _, CubicBSpline>::new(Uniform::new(0.0, 1.0, n - 1), &col);
            for (j, &x) in knots.iter().enumerate() {
                assert_close(
                    sp.eval(S64::splat(x)).extract::<0>(),
                    ys[j * stride + s],
                    "b-spline at knot",
                );
            }
        }
    }
    // Linear data: the natural interpolant is the line itself.
    let n = 25;
    let knots: Vec<f64> = (0..n).map(|j| j as f64).collect();
    let ys = rows(&knots, 16, 16, |x| 0.75 * x - 2.0);
    let col = column(&fit_both(2, &knots, &ys, 16, fit::bspline_rows(n)), 16, 3);
    let sp = Spline::<_, _, CubicBSpline>::new(Uniform::new(0.0, 1.0, n - 1), &col);
    for p in 0..=480 {
        let x = p as f64 / 20.0;
        assert_close(
            sp.eval(S64::splat(x)).extract::<0>(),
            0.75 * x - 2.0 + 3.0,
            "b-spline line",
        );
    }
}

// ---- conversion ------------------------------------------------------------

/// `kind`: 0 B-spline, 1 Catmull-Rom, 2 Monomial, 3 Hermite. A runtime tag,
/// since `dispatch_dyn!` closures cannot name the outer generic basis.
#[thermite::dispatch(V, outline)]
fn convert_rows<V: SplineVector<Element = f64>>(kind: u8, c: &[f64], stride: usize, segments: usize, out: &mut [f64]) {
    match kind {
        0 => convert::to_monomial::<V, CubicBSpline>(c, stride, segments, out),
        1 => convert::to_monomial::<V, CatmullRom>(c, stride, segments, out),
        2 => convert::to_monomial::<V, Monomial>(c, stride, segments, out),
        _ => convert::to_monomial::<V, CubicHermite>(c, stride, segments, out),
    }
}

/// Converts a bank and checks every spline against its original at many points.
fn check_convert<B: convert::ToMonomial, K: Knots<f64> + Copy>(kind: u8, knots: K, segments: usize, x0: f64, x1: f64) {
    let (stride, splines) = (16, 13);
    let rows = (segments - 1) * B::STRIDE + 4;
    let c: Vec<f64> = (0..rows * stride)
        .map(|n| ((n * 37 % 19) as f64) * 0.25 - 2.0)
        .collect();
    let mut m = vec![f64::NAN; convert::monomial_rows(segments) * stride];
    thermite::dispatch_dyn!(
        for<S> |kind: u8, c: &[f64], stride: usize, segments: usize, m: &mut [f64]| {
            convert_rows::<f64xN>(kind, c, stride, segments, m);
        }
    );
    // The 1-lane path on a single column agrees too.
    let col0 = column(&c, stride, 0);
    let mut m1 = vec![f64::NAN; convert::monomial_rows(segments)];
    convert_rows::<S64>(kind, &col0, 1, segments, &mut m1);
    for (a, b) in column(&m, stride, 0).iter().zip(&m1) {
        assert_close(*a, *b, "wide vs 1-lane conversion");
    }
    for s in 0..splines {
        let orig = column(&c, stride, s);
        let mono = column(&m, stride, s);
        let so = Spline::<_, _, B>::new(knots, &orig);
        let sm = Spline::<_, _, Monomial>::new(knots, &mono);
        for p in 0..=300 {
            let x = x0 + (x1 - x0) * p as f64 / 300.0;
            let (a, b) = (
                so.eval(S64::splat(x)).extract::<0>(),
                sm.eval(S64::splat(x)).extract::<0>(),
            );
            assert!(
                (a - b).abs() <= 64.0 * f64::EPSILON * a.abs().max(4.0),
                "spline {s} at {x}: {a} vs {b}"
            );
        }
    }
}

#[test]
fn convert_to_monomial_preserves_curves() {
    let segments = 9;
    let u = Uniform::new(-1.0, 0.5, segments);
    check_convert::<CubicBSpline, _>(0, u, segments, -1.5, 4.0);
    check_convert::<CatmullRom, _>(1, u, segments, -1.5, 4.0);
    check_convert::<Monomial, _>(2, u, segments, -1.5, 4.0);
    let k: Vec<f64> = (0..=segments).map(|j| (j * j) as f64 / 9.0).collect();
    check_convert::<CubicHermite, _>(3, NonUniform::new(&k), segments, -0.5, 9.5);
    check_convert::<CubicHermite, _>(3, Segment::new(0.0, 2.0), 1, -0.5, 2.5);
}

// ---- derivatives and curves -------------------------------------------------

/// Monomial (Taylor) coefficients of a cubic `f` on knots `k`, from its exact
/// value and derivatives `(f, f', f'', f''')`.
fn taylor(k: &[f64], f: impl Fn(f64) -> (f64, f64, f64, f64)) -> Vec<f64> {
    let mut c = Vec::new();
    for w in k.windows(2) {
        let (a, h) = (w[0], w[1] - w[0]);
        let (f0, d1, d2, d3) = f(a);
        c.extend([f0, h * d1, h * h * d2 / 2.0, h * h * h * d3 / 6.0]);
    }
    c
}

fn close_rel(got: f64, want: f64, scale: f64, what: &str) {
    assert!(
        (got - want).abs() <= 256.0 * f64::EPSILON * scale.max(1.0),
        "{what}: got {got}, want {want}"
    );
}

#[thermite::dispatch(V, outline)]
fn derivs_vs_exact<V: SplineVector<Element = f64>>(k: &[f64], mono: &[f64], herm: &[f64], xs: &[f64]) {
    let m = Spline::<_, _, Monomial>::new(NonUniform::new(k), mono);
    let h = Spline::<_, _, CubicHermite>::new(NonUniform::new(k), herm);
    let (mut a, mut b, mut c) = (vec![0.0; V::LANES], vec![0.0; V::LANES], vec![0.0; V::LANES]);
    for x in xs.chunks_exact(V::LANES) {
        let xv = V::from_slice(x);
        for (name, (f, d1, d2)) in [("monomial", m.eval_d2(xv)), ("hermite", h.eval_d2(xv))] {
            f.copy_to_slice(&mut a);
            d1.copy_to_slice(&mut b);
            d2.copy_to_slice(&mut c);
            for l in 0..V::LANES {
                let (f0, f1, f2, _) = cubic(x[l]);
                let s = x[l].abs().powi(3) + 3.0;
                close_rel(a[l], f0, s, name);
                // Differentiating data amplifies rounding by the weights (up to 12) over
                // h and h^2, and the narrowest segment here is 1/20.
                close_rel(b[l], f1, s * 20.0 * 6.0, name);
                close_rel(c[l], f2, s * 400.0 * 12.0, name);
            }
            let (v, d) = if name == "monomial" { m.eval_d(xv) } else { h.eval_d(xv) };
            v.copy_to_slice(&mut a);
            d.copy_to_slice(&mut b);
            for l in 0..V::LANES {
                close_rel(a[l], cubic(x[l]).0, x[l].abs().powi(3) + 3.0, "eval_d value");
                close_rel(
                    b[l],
                    cubic(x[l]).1,
                    (x[l].abs().powi(3) + 3.0) * 20.0 * 6.0,
                    "eval_d slope",
                );
            }
        }
    }
}

#[test]
fn derivatives_per_segment_uneven() {
    let k: Vec<f64> = (0..=11).map(|j| -3.0 + (j * j) as f64 / 20.0).collect();
    let (mono, herm) = per_segment_coeffs(&k);
    let xs: Vec<f64> = (0..256).map(|p| k[0] + (k[11] - k[0]) * p as f64 / 255.0).collect();
    thermite::dispatch_dyn!(for<S> |k: &[f64], mono: &[f64], herm: &[f64], xs: &[f64]| {
        derivs_vs_exact::<f64xN>(k, mono, herm, xs);
        derivs_vs_exact::<f64x2>(k, mono, herm, xs);
    });
    derivs_vs_exact::<S64>(&k, &mono, &herm, &xs);
}

#[test]
fn derivatives_control_point_bases() {
    // Uniform knots x0 = -1, h = 0.5, so the chain rule's 1/h is exercised.
    let (x0, hh, n) = (-1.0, 0.5, 8);
    let knots = Uniform::new(x0, hh, n);
    let node = |j: usize| x0 + (j as f64 - 1.0) * hh;
    // Catmull-Rom reproduces x^2: f' = 2x, f'' = 2. The B-spline with the same
    // coefficients gives x^2 + h^2/3: the same derivatives.
    let c: Vec<f64> = (0..n + 3).map(|j| node(j) * node(j)).collect();
    let scr = Spline::<_, _, CatmullRom>::new(knots, &c);
    let sbs = Spline::<_, _, CubicBSpline>::new(knots, &c);
    for p in 0..=200 {
        let x = x0 + (n as f64 * hh) * p as f64 / 200.0;
        let (f, d1, d2) = scr.eval_d2(S64::splat(x));
        close_rel(f.extract::<0>(), x * x, 4.0, "cr value");
        close_rel(d1.extract::<0>(), 2.0 * x, 4.0, "cr slope");
        close_rel(d2.extract::<0>(), 2.0, 4.0, "cr second");
        let (f, d1, d2) = sbs.eval_d2(S64::splat(x));
        close_rel(f.extract::<0>(), x * x + hh * hh / 3.0, 4.0, "bspline value");
        close_rel(d1.extract::<0>(), 2.0 * x, 4.0, "bspline slope");
        close_rel(d2.extract::<0>(), 2.0, 4.0, "bspline second");
    }
}

/// r(x) = (x, x^2, x^3 - x) on uneven knots, in Monomial form. Expectations
/// from the analytic first and second derivatives with an explicit cross
/// product: B = (r1 x r2) / |r1 x r2|, N = B x T.
#[thermite::dispatch(V, outline)]
fn curve3_vs_exact<V: SplineVector<Element = f64>>(k: &[f64], cx: &[f64], cy: &[f64], cz: &[f64], xs: &[f64]) {
    let curve = SplineCurve::<_, _, Monomial, 3>::new(NonUniform::new(k), [cx, cy, cz]);
    let lanes = |v: V| -> Vec<f64> {
        let mut b = vec![0.0; V::LANES];
        v.copy_to_slice(&mut b);
        b
    };
    for x in xs.chunks_exact(V::LANES) {
        let j = curve.jet::<3>(V::from_slice(x));
        let p = curve.eval(V::from_slice(x));
        let tan = curve.tangent(V::from_slice(x));
        let [t, n, b] = j.frame();
        let kappa = lanes(j.curvature());
        let got_t: Vec<Vec<f64>> = t.0.iter().map(|&v| lanes(v)).collect();
        let got_t2: Vec<Vec<f64>> = tan.0.iter().map(|&v| lanes(v)).collect();
        let got_n: Vec<Vec<f64>> = n.0.iter().map(|&v| lanes(v)).collect();
        let got_b: Vec<Vec<f64>> = b.0.iter().map(|&v| lanes(v)).collect();
        let got_p: Vec<Vec<f64>> = p.0.iter().map(|&v| lanes(v)).collect();
        for l in 0..V::LANES {
            let u = x[l];
            let r1 = [1.0, 2.0 * u, 3.0 * u * u - 1.0];
            let r2 = [0.0, 2.0, 6.0 * u];
            let len = (r1[0] * r1[0] + r1[1] * r1[1] + r1[2] * r1[2]).sqrt();
            let cr = [
                r1[1] * r2[2] - r1[2] * r2[1],
                r1[2] * r2[0] - r1[0] * r2[2],
                r1[0] * r2[1] - r1[1] * r2[0],
            ];
            let crl = (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt();
            let bw = [cr[0] / crl, cr[1] / crl, cr[2] / crl];
            let tw = [r1[0] / len, r1[1] / len, r1[2] / len];
            let nw = [
                bw[1] * tw[2] - bw[2] * tw[1],
                bw[2] * tw[0] - bw[0] * tw[2],
                bw[0] * tw[1] - bw[1] * tw[0],
            ];
            let pw = [u, u * u, u * u * u - u];
            let s = 1e3;
            for d in 0..3 {
                close_rel(got_p[d][l], pw[d], s, "position");
                close_rel(got_t[d][l], tw[d], s, "tangent");
                close_rel(got_t2[d][l], tw[d], s, "curve tangent");
                close_rel(got_n[d][l], nw[d], s, "normal");
                close_rel(got_b[d][l], bw[d], s, "binormal");
            }
            close_rel(kappa[l], crl / (len * len * len), s, "curvature");
        }
    }
}

#[test]
fn curve_3d_frame_and_curvature() {
    let k: Vec<f64> = (0..=9).map(|j| -1.5 + (j * j) as f64 / 27.0).collect();
    let cx = taylor(&k, |x| (x, 1.0, 0.0, 0.0));
    let cy = taylor(&k, |x| (x * x, 2.0 * x, 2.0, 0.0));
    let cz = taylor(&k, |x| (x * x * x - x, 3.0 * x * x - 1.0, 6.0 * x, 6.0));
    let xs: Vec<f64> = (0..128).map(|p| k[0] + (k[9] - k[0]) * p as f64 / 127.0).collect();
    thermite::dispatch_dyn!(for<S> |k: &[f64], cx: &[f64], cy: &[f64], cz: &[f64], xs: &[f64]| {
        curve3_vs_exact::<f64xN>(k, cx, cy, cz, xs);
    });
    curve3_vs_exact::<S64>(&k, &cx, &cy, &cz, &xs);
}

#[test]
fn curve_2d_parabola_and_line() {
    // (x, x^2): signed curvature 2 / (1 + 4x^2)^(3/2), left normal (-2x, 1) / |.|.
    let k: Vec<f64> = (0..=6).map(|j| -2.0 + j as f64 * 0.7).collect();
    let cx = taylor(&k, |x| (x, 1.0, 0.0, 0.0));
    let cy = taylor(&k, |x| (x * x, 2.0 * x, 2.0, 0.0));
    let curve = SplineCurve::<_, _, Monomial, 2>::new(NonUniform::new(&k), [&cx, &cy]);
    for p in 0..=100 {
        let x = k[0] + (k[6] - k[0]) * p as f64 / 100.0;
        let j = curve.jet::<3>(S64::splat(x));
        let q = 1.0 + 4.0 * x * x;
        close_rel(
            j.signed_curvature().extract::<0>(),
            2.0 / (q * q.sqrt()),
            10.0,
            "signed curvature",
        );
        close_rel(j.curvature().extract::<0>(), 2.0 / (q * q.sqrt()), 10.0, "curvature");
        let nl = j.normal_left();
        close_rel(nl[0].extract::<0>(), -2.0 * x / q.sqrt(), 10.0, "left normal x");
        close_rel(nl[1].extract::<0>(), 1.0 / q.sqrt(), 10.0, "left normal y");
        // The parabola turns left everywhere, so the Frenet normal is the left normal.
        let n = j.normal();
        close_rel(n[0].extract::<0>(), -2.0 * x / q.sqrt(), 10.0, "frenet normal x");
        close_rel(n[1].extract::<0>(), 1.0 / q.sqrt(), 10.0, "frenet normal y");
    }
    // A straight line: curvature 0, Frenet normal undefined (NaN), left normal fine.
    let cl = taylor(&k, |x| (2.0 * x + 1.0, 2.0, 0.0, 0.0));
    let line = SplineCurve::<_, _, Monomial, 2>::new(NonUniform::new(&k), [&cx, &cl]);
    let j = line.jet::<3>(S64::splat(0.3));
    assert_eq!(j.curvature().extract::<0>(), 0.0);
    assert!(j.normal()[0].extract::<0>().is_nan());
    close_rel(
        j.normal_left()[0].extract::<0>(),
        -2.0 / 5f64.sqrt(),
        10.0,
        "line left normal",
    );
}

// ---- surfaces -----------------------------------------------------------------

/// Catmull-Rom reproduces quadratics along each axis, so the tensor product
/// reproduces `f(x, y) = x^2 y + 3 y^2 - x` exactly (to rounding).
#[thermite::dispatch(V, outline)]
fn surface_cr_vs_exact<V: SplineVector<Element = f64>>(c: &[f64], xs: &[f64], ys: &[f64]) {
    let (kx, ky) = (Uniform::new(-1.0, 0.5, 6), Uniform::new(0.0, 0.25, 5));
    let s = SplineSurface::<_, _, _, CatmullRom>::new(kx, ky, c);
    let lanes = |v: V| -> Vec<f64> {
        let mut b = vec![0.0; V::LANES];
        v.copy_to_slice(&mut b);
        b
    };
    for (x, y) in xs.chunks_exact(V::LANES).zip(ys.chunks_exact(V::LANES)) {
        let (xv, yv) = (V::from_slice(x), V::from_slice(y));
        let f = lanes(s.eval(xv, yv));
        let (g0, gx, gy) = s.eval_grad(xv, yv);
        let (g0, gx, gy) = (lanes(g0), lanes(gx), lanes(gy));
        let n = s.normal(xv, yv).map(lanes);
        for l in 0..V::LANES {
            let (u, w) = (x[l], y[l]);
            let (fw, fxw, fyw) = (u * u * w + 3.0 * w * w - u, 2.0 * u * w - 1.0, u * u + 6.0 * w);
            close_rel(f[l], fw, 40.0, "surface value");
            close_rel(g0[l], fw, 40.0, "grad value");
            close_rel(gx[l], fxw, 40.0 * 8.0, "df/dx");
            close_rel(gy[l], fyw, 40.0 * 16.0, "df/dy");
            let q = (fxw * fxw + fyw * fyw + 1.0).sqrt();
            close_rel(n[0][l], -fxw / q, 400.0, "normal x");
            close_rel(n[1][l], -fyw / q, 400.0, "normal y");
            close_rel(n[2][l], 1.0 / q, 400.0, "normal z");
        }
    }
}

#[test]
fn surface_catmull_rom_reproduces_quadratics() {
    let (cols, rows) = (6 + 3, 5 + 3);
    let nx = |j: usize| -1.0 + (j as f64 - 1.0) * 0.5;
    let ny = |r: usize| (r as f64 - 1.0) * 0.25;
    let mut c = vec![0.0; rows * cols];
    for r in 0..rows {
        for j in 0..cols {
            let (u, w) = (nx(j), ny(r));
            c[r * cols + j] = u * u * w + 3.0 * w * w - u;
        }
    }
    let xs: Vec<f64> = (0..64).map(|p| -1.0 + 3.0 * ((p * 37) % 64) as f64 / 63.0).collect();
    let ys: Vec<f64> = (0..64).map(|p| 1.25 * ((p * 23) % 64) as f64 / 63.0).collect();
    thermite::dispatch_dyn!(for<S> |c: &[f64], xs: &[f64], ys: &[f64]| {
        surface_cr_vs_exact::<f64xN>(c, xs, ys);
        surface_cr_vs_exact::<f64x8>(c, xs, ys);
    });
    surface_cr_vs_exact::<S64>(&c, &xs, &ys);
}

#[test]
fn surface_monomial_bicubic_uneven() {
    // f(x, y) = X(x) Y(y) with X = x^3 - 2x + 1 and Y = y^2 + y. Separable, so
    // the patch coefficient a_{pq} = X_p(a) * Y_q(b) from the Taylor terms.
    let kx: Vec<f64> = (0..=7).map(|j| -2.0 + (j * j) as f64 / 12.0).collect();
    let ky: Vec<f64> = (0..=5).map(|j| 0.5 * j as f64 + 0.05 * (j * j) as f64).collect();
    let tx = taylor(&kx, cubic);
    let ty = taylor(&ky, |y| (y * y + y, 2.0 * y + 1.0, 2.0, 0.0));
    let (cols, rows) = (tx.len(), ty.len());
    let mut c = vec![0.0; rows * cols];
    for r in 0..rows {
        for j in 0..cols {
            // Same segment pair: row block r / 4 is the y segment, column block
            // j / 4 the x segment. Within a block, r % 4 = q and j % 4 = p.
            c[r * cols + j] = ty[r] * tx[j];
        }
    }
    let s = SplineSurface::<_, _, _, Monomial>::new(NonUniform::new(&kx), NonUniform::new(&ky), &c);
    for p in 0..=40 {
        for q in 0..=40 {
            let x = kx[0] + (kx[7] - kx[0]) * p as f64 / 40.0;
            let y = ky[0] + (ky[5] - ky[0]) * q as f64 / 40.0;
            let (xv, xd, _, _) = cubic(x);
            let (yv, yd) = (y * y + y, 2.0 * y + 1.0);
            let (f, fx, fy) = s.eval_grad(S64::splat(x), S64::splat(y));
            close_rel(f.extract::<0>(), xv * yv, 100.0, "bicubic value");
            close_rel(fx.extract::<0>(), xd * yv, 100.0 * 12.0 * 6.0, "bicubic df/dx");
            close_rel(fy.extract::<0>(), xv * yd, 100.0 * 2.0 * 6.0, "bicubic df/dy");
        }
    }
}

// ---- camera paths: Catmull-Rom curves, rotation-minimizing frames, arc length ----

/// Barry-Goldman pyramid for the segment P1 -> P2 with knots t0..t3, evaluated
/// directly (the reference definition of the non-uniform Catmull-Rom).
fn barry_goldman(p: [f64; 4], k: [f64; 4], t: f64) -> f64 {
    let lerp = |a: f64, b: f64, ta: f64, tb: f64| ((tb - t) * a + (t - ta) * b) / (tb - ta);
    let a1 = lerp(p[0], p[1], k[0], k[1]);
    let a2 = lerp(p[1], p[2], k[1], k[2]);
    let a3 = lerp(p[2], p[3], k[2], k[3]);
    let b1 = lerp(a1, a2, k[0], k[2]);
    let b2 = lerp(a2, a3, k[1], k[3]);
    lerp(b1, b2, k[1], k[2])
}

#[thermite::dispatch(V, outline)]
fn fit_curve3<V: SplineVector<Element = f64>>(
    px: &[f64],
    py: &[f64],
    pz: &[f64],
    param: u8,
    knots: &mut [f64],
    cx: &mut [f64],
    cy: &mut [f64],
    cz: &mut [f64],
) {
    let p = match param {
        0 => fit::Parametrization::Uniform,
        1 => fit::Parametrization::Centripetal,
        _ => fit::Parametrization::Chordal,
    };
    fit::catmull_rom_curve::<V, 3>([px, py, pz], p, knots, [cx, cy, cz]);
}

/// Points on a wobbly 3D path, unevenly spaced (some close pairs).
fn path_points(n: usize) -> [Vec<f64>; 3] {
    let u = |j: usize| j as f64 + 0.8 * ((j * 7 % 5) as f64 / 5.0);
    [
        (0..n).map(|j| u(j).cos() * 3.0 + u(j)).collect(),
        (0..n).map(|j| (u(j) * 0.7).sin() * 2.0).collect(),
        (0..n).map(|j| 0.3 * u(j) + ((j * 3 % 4) as f64) * 0.05).collect(),
    ]
}

fn fit_both_widths(p: &[Vec<f64>; 3], param: u8) -> (Vec<f64>, [Vec<f64>; 3]) {
    let n = p[0].len();
    let mut k = vec![f64::NAN; n];
    let mut c = [
        vec![f64::NAN; 4 * (n - 1)],
        vec![f64::NAN; 4 * (n - 1)],
        vec![f64::NAN; 4 * (n - 1)],
    ];
    let [cx, cy, cz] = &mut c;
    let (px, py, pz) = (&p[0][..], &p[1][..], &p[2][..]);
    thermite::dispatch_dyn!(for<S> |px: &[f64],
                                    py: &[f64],
                                    pz: &[f64],
                                    param: u8,
                                    k: &mut [f64],
                                    cx: &mut [f64],
                                    cy: &mut [f64],
                                    cz: &mut [f64]| {
        fit_curve3::<f64xN>(px, py, pz, param, k, cx, cy, cz);
    });
    // 1-lane path agrees to rounding.
    let mut k1 = vec![f64::NAN; n];
    let mut c1 = [
        vec![f64::NAN; 4 * (n - 1)],
        vec![f64::NAN; 4 * (n - 1)],
        vec![f64::NAN; 4 * (n - 1)],
    ];
    let [ax, ay, az] = &mut c1;
    fit_curve3::<S64>(&p[0], &p[1], &p[2], param, &mut k1, ax, ay, az);
    for (a, b) in k.iter().zip(&k1) {
        assert_close(*a, *b, "knots wide vs 1-lane");
    }
    for d in 0..3 {
        for (a, b) in c[d].iter().zip(&c1[d]) {
            close_rel(*a, *b, 100.0, "coeffs wide vs 1-lane");
        }
    }
    (k, c)
}

#[test]
fn catmull_rom_curve_matches_barry_goldman() {
    for n in [2usize, 3, 4, 5, 9, 17, 23] {
        let p = path_points(n);
        for param in [0u8, 1, 2] {
            let (k, c) = fit_both_widths(&p, param);
            // Knot spacing |dP|^alpha.
            for j in 0..n - 1 {
                let d = ((p[0][j + 1] - p[0][j]).powi(2)
                    + (p[1][j + 1] - p[1][j]).powi(2)
                    + (p[2][j + 1] - p[2][j]).powi(2))
                .sqrt();
                let want = [1.0, d.sqrt(), d][param as usize];
                close_rel(k[j + 1] - k[j], want, 100.0, "knot spacing");
            }
            let curve = SplineCurve::<_, _, CubicHermite, 3>::new(NonUniform::new(&k), [&c[0], &c[1], &c[2]]);
            for j in 0..n - 1 {
                for q in 0..=16 {
                    let t = k[j] + (k[j + 1] - k[j]) * q as f64 / 16.0;
                    let got = curve.eval(S64::splat(t)).0.map(|v| v.extract::<0>());
                    for d in 0..3 {
                        let want = if n == 2 {
                            // Two points: the chord.
                            p[d][0] + (p[d][1] - p[d][0]) * (t - k[0]) / (k[1] - k[0])
                        } else {
                            // Phantom ends reflected through the end points, with the
                            // end chord's own spacing.
                            let at = |i: isize| -> (f64, f64) {
                                if i < 0 {
                                    (2.0 * p[d][0] - p[d][1], k[0] - (k[1] - k[0]))
                                } else if i as usize >= n {
                                    (2.0 * p[d][n - 1] - p[d][n - 2], k[n - 1] + (k[n - 1] - k[n - 2]))
                                } else {
                                    (p[d][i as usize], k[i as usize])
                                }
                            };
                            let ji = j as isize;
                            let (q0, q1, q2, q3) = (at(ji - 1), at(ji), at(ji + 1), at(ji + 2));
                            barry_goldman([q0.0, q1.0, q2.0, q3.0], [q0.1, q1.1, q2.1, q3.1], t)
                        };
                        close_rel(got[d], want, 1e3, "curve vs Barry-Goldman");
                    }
                }
            }
        }
    }
}

#[test]
fn uniform_catmull_rom_curve_is_classic() {
    let n = 11;
    let p = path_points(n);
    let (k, c) = fit_both_widths(&p, 0);
    let curve = SplineCurve::<_, _, CubicHermite, 3>::new(NonUniform::new(&k), [&c[0], &c[1], &c[2]]);
    for d in 0..3 {
        let ys: Vec<f64> = p[d]
            .iter()
            .flat_map(|&v| [v, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            .collect();
        let classic = column(&fit_both(0, &[], &ys, 8, fit::catmull_rom_rows(n)), 8, 0);
        let s = Spline::<_, _, CatmullRom>::new(Uniform::new(0.0, 1.0, n - 1), &classic);
        for q in 0..=200 {
            let t = (n - 1) as f64 * q as f64 / 200.0;
            close_rel(
                curve.eval(S64::splat(t))[d].extract::<0>(),
                s.eval(S64::splat(t)).extract::<0>(),
                100.0,
                "classic CR",
            );
        }
    }
}

/// `2^25 - 1` segments is not exact in `f32` (24-bit significand): `locate`'s clamp
/// to `segments - 1` would round up to `segments`, one past the table.
#[test]
#[should_panic(expected = "segment count not exact")]
fn uniform_rejects_an_inexact_segment_count() {
    let _ = thermite_splines::Uniform::<f32>::new(0.0, 1.0, (1 << 25) - 1);
}

#[test]
#[should_panic(expected = "consecutive points coincide")]
fn catmull_rom_curve_rejects_duplicates() {
    let p = [vec![0.0, 1.0, 1.0, 2.0], vec![0.0; 4], vec![0.0; 4]];
    let mut k = vec![0.0; 4];
    let (mut a, mut b, mut c) = (vec![0.0; 12], vec![0.0; 12], vec![0.0; 12]);
    fit::catmull_rom_curve::<S64, 3>(
        [&p[0], &p[1], &p[2]],
        fit::Parametrization::Centripetal,
        &mut k,
        [&mut a, &mut b, &mut c],
    );
}

#[thermite::dispatch(V, outline)]
fn rmf_run<V: SplineVector<Element = f64>>(
    k: &[f64],
    cx: &[f64],
    cy: &[f64],
    cz: &[f64],
    xs: &[f64],
    up: [f64; 3],
    ox: &mut [f64],
    oy: &mut [f64],
    oz: &mut [f64],
) {
    let curve = SplineCurve::<_, _, CubicHermite, 3>::new(NonUniform::new(k), [cx, cy, cz]);
    rotation_minimizing::<V, _>(&curve,xs, up, [ox, oy, oz]);
}

/// Wang et al.'s double reflection, one sample at a time, from the curve's
/// positions and unit tangents.
fn rmf_sequential(pos: &[[f64; 3]], tan: &[[f64; 3]], up: [f64; 3]) -> Vec<[f64; 3]> {
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let refl = |v: [f64; 3], n: [f64; 3], c: f64| {
        let s = 2.0 / c * dot(n, v);
        [v[0] - s * n[0], v[1] - s * n[1], v[2] - s * n[2]]
    };
    let a = dot(up, tan[0]);
    let mut r = [up[0] - a * tan[0][0], up[1] - a * tan[0][1], up[2] - a * tan[0][2]];
    let l = dot(r, r).sqrt();
    r = [r[0] / l, r[1] / l, r[2] / l];
    let mut out = vec![r];
    for i in 0..pos.len() - 1 {
        let v1 = [
            pos[i + 1][0] - pos[i][0],
            pos[i + 1][1] - pos[i][1],
            pos[i + 1][2] - pos[i][2],
        ];
        let c1 = dot(v1, v1);
        let (rl, tl) = (refl(r, v1, c1), refl(tan[i], v1, c1));
        let v2 = [tan[i + 1][0] - tl[0], tan[i + 1][1] - tl[1], tan[i + 1][2] - tl[2]];
        let c2 = dot(v2, v2);
        r = if c2 > 0.0 { refl(rl, v2, c2) } else { rl };
        out.push(r);
    }
    out
}

#[test]
fn rotation_minimizing_frames() {
    let n = 14;
    let p = path_points(n);
    let (k, c) = fit_both_widths(&p, 1);
    let curve = SplineCurve::<_, _, CubicHermite, 3>::new(NonUniform::new(&k), [&c[0], &c[1], &c[2]]);
    for samples in [1usize, 2, 5, 8, 9, 33, 400] {
        let xs: Vec<f64> = (0..samples)
            .map(|i| k[n - 1] * i as f64 / (samples.max(2) - 1) as f64)
            .collect();
        let up = [0.0, 0.0, 1.0];
        let (cx, cy, cz) = (&c[0][..], &c[1][..], &c[2][..]);
        let (mut ox, mut oy, mut oz) = (vec![0.0; samples], vec![0.0; samples], vec![0.0; samples]);
        thermite::dispatch_dyn!(for<S> |k: &[f64],
                                        cx: &[f64],
                                        cy: &[f64],
                                        cz: &[f64],
                                        xs: &[f64],
                                        up: [f64; 3],
                                        ox: &mut [f64],
                                        oy: &mut [f64],
                                        oz: &mut [f64]| {
            rmf_run::<f64xN>(k, cx, cy, cz, xs, up, ox, oy, oz);
        });
        let pos: Vec<[f64; 3]> = xs
            .iter()
            .map(|&x| curve.eval(S64::splat(x)).0.map(|v| v.extract::<0>()))
            .collect();
        let tan: Vec<[f64; 3]> = xs
            .iter()
            .map(|&x| curve.tangent(S64::splat(x)).0.map(|v| v.extract::<0>()))
            .collect();
        let want = rmf_sequential(&pos, &tan, up);
        for i in 0..samples {
            let r = [ox[i], oy[i], oz[i]];
            let len = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
            let along = r[0] * tan[i][0] + r[1] * tan[i][1] + r[2] * tan[i][2];
            assert!((len - 1.0).abs() < 1e-12, "|r| = {len} at {i}");
            assert!(along.abs() < 1e-12, "r . T = {along} at {i}");
            for d in 0..3 {
                assert!(
                    (r[d] - want[i][d]).abs() < 1e-9,
                    "sample {i}/{samples}, axis {d}: {} vs {}",
                    r[d],
                    want[i][d]
                );
            }
        }
    }
}

#[test]
fn rotation_minimizing_frame_of_planar_curve_is_constant() {
    // A planar curve: the RMF seeded with the plane normal keeps it exactly.
    let n = 12;
    let mut p = path_points(n);
    p[2] = vec![0.0; n];
    let (k, c) = fit_both_widths(&p, 1);
    let samples = 77;
    let xs: Vec<f64> = (0..samples)
        .map(|i| k[n - 1] * i as f64 / (samples - 1) as f64)
        .collect();
    let (mut ox, mut oy, mut oz) = (vec![0.0; samples], vec![0.0; samples], vec![0.0; samples]);
    thermite::dispatch_dyn!(for<S> |k: &[f64],
                                    c: &[Vec<f64>; 3],
                                    xs: &[f64],
                                    ox: &mut [f64],
                                    oy: &mut [f64],
                                    oz: &mut [f64]| {
        rmf_run::<f64xN>(k, &c[0], &c[1], &c[2], xs, [0.0, 0.0, 1.0], ox, oy, oz);
    });
    for i in 0..samples {
        assert!(
            ox[i].abs() < 1e-12 && oy[i].abs() < 1e-12 && (oz[i] - 1.0).abs() < 1e-12,
            "sample {i}: ({}, {}, {})",
            ox[i],
            oy[i],
            oz[i]
        );
    }
}

#[thermite::dispatch(V, outline)]
fn arc_run<V: SplineVector<Element = f64>>(
    k: &[f64],
    cx: &[f64],
    cy: &[f64],
    sub: usize,
    s: &mut [f64],
    c: &mut [f64],
) -> f64 {
    let curve = SplineCurve::<_, _, Monomial, 2>::new(NonUniform::new(k), [cx, cy]);
    arc_length::<V, 2>(&curve, sub, s, c).value
}

#[test]
fn arc_length_of_parabola() {
    // (x, x^2) for x in [0, 2]: length (X sqrt(1 + 4X^2)) / 2 + asinh(2X) / 4.
    let k: Vec<f64> = (0..=5).map(|j| 2.0 * ((j * j) as f64 / 25.0)).collect();
    let cx = taylor(&k, |x| (x, 1.0, 0.0, 0.0));
    let cy = taylor(&k, |x| (x * x, 2.0 * x, 2.0, 0.0));
    let exact = |x: f64| x * (1.0 + 4.0 * x * x).sqrt() / 2.0 + (2.0 * x).asinh() / 4.0;
    for sub in [1usize, 3, 8, 16] {
        let m = 5 * sub;
        let (mut s, mut c) = (vec![0.0; m + 1], vec![0.0; 4 * m]);
        let total = thermite::dispatch_dyn!(for<S> |k: &[f64],
                                                    cx: &[f64],
                                                    cy: &[f64],
                                                    sub: usize,
                                                    s: &mut [f64],
                                                    c: &mut [f64]|
                -> f64 { arc_run::<f64xN>(k, cx, cy, sub, s, c) });
        let tol = [2e-4, 1e-7, 1e-10, 1e-12][[1, 3, 8, 16].iter().position(|&v| v == sub).unwrap()];
        assert!((total - exact(2.0)).abs() < tol, "sub {sub}: {total} vs {}", exact(2.0));
        // Every knot is the length up to its interval boundary.
        let inv = Spline::<_, _, CubicHermite>::new(NonUniform::new(&s), &c);
        for q in 0..=100 {
            let target = total * q as f64 / 100.0;
            let x = inv.eval(S64::splat(target)).extract::<0>();
            // Fourth order: measured 6e-3, 8.7e-5, 1.7e-6, 1.1e-7 at sub 1, 3, 8, 16.
            let inv_tol = 1.2e-2 / (sub as f64).powi(4);
            assert!(
                (exact(x) - target).abs() < inv_tol,
                "sub {sub}: s({x}) = {} vs {target}",
                exact(x)
            );
        }
    }
}

#[test]
fn arc_length_constant_speed() {
    // A line traversed at a varying rate: r(x) = (f(x), 2 f(x)), f = x^3 + x.
    // Length to x is sqrt(5) (f(x) - f(0)), so x(s) is known in closed form via
    // f, and the reparametrized speed must be 1.
    let k: Vec<f64> = (0..=6).map(|j| j as f64 * 0.25).collect();
    let cx = taylor(&k, |x| (x * x * x + x, 3.0 * x * x + 1.0, 6.0 * x, 6.0));
    let cy = taylor(&k, |x| {
        (2.0 * (x * x * x + x), 2.0 * (3.0 * x * x + 1.0), 12.0 * x, 12.0)
    });
    let sub = 12;
    let m = 6 * sub;
    let (mut s, mut c) = (vec![0.0; m + 1], vec![0.0; 4 * m]);
    let total = arc_run::<S64>(&k, &cx, &cy, sub, &mut s, &mut c);
    let f = |x: f64| x * x * x + x;
    close_rel(total, 5f64.sqrt() * f(1.5), 10.0, "line length");
    let curve = SplineCurve::<_, _, Monomial, 2>::new(NonUniform::new(&k), [&cx, &cy]);
    let inv = Spline::<_, _, CubicHermite>::new(NonUniform::new(&s), &c);
    for q in 1..100 {
        let target = total * q as f64 / 100.0;
        let (x, dxds) = inv.eval_d(S64::splat(target));
        let v = curve.velocity(x);
        let speed = (v[0] * v[0] + v[1] * v[1]).sqrt() * dxds;
        // The slope of a Hermite interpolant converges as h^3.
        assert!(
            (speed.extract::<0>() - 1.0).abs() < 1e-5,
            "speed {} at s = {target}",
            speed.extract::<0>()
        );
        // Interpolation error of the inverse map, fourth order (measured 1.3e-7 here).
        assert!(
            (5f64.sqrt() * f(x.extract::<0>()) - target).abs() < 5e-7,
            "position at s = {target}"
        );
    }
}

type Out3 = [Vec<f64>; 3];

fn out3(n: usize) -> Out3 {
    [vec![f64::NAN; n], vec![f64::NAN; n], vec![f64::NAN; n]]
}

#[thermite::dispatch(V, outline)]
fn frames_run<V: SplineVector<Element = f64>>(
    k: &[f64],
    c: &[Vec<f64>; 3],
    xs: &[f64],
    by_length: Option<(&[f64], &[f64])>,
    o: &mut [Out3; 5],
) {
    let curve = SplineCurve::<_, _, CubicHermite, 3>::new(NonUniform::new(k), [&c[0], &c[1], &c[2]]);
    let up = [0.2, 0.1, 1.0];
    let [p, f, u, s, r] = o;
    let [p0, p1, p2] = p;
    let [f0, f1, f2] = f;
    let [u0, u1, u2] = u;
    let [s0, s1, s2] = s;
    let [r0, r1, r2] = r;
    let frames = Frames {
        position: [p0, p1, p2],
        forward: [f0, f1, f2],
        up: [u0, u1, u2],
        side: [s0, s1, s2],
    };
    match by_length {
        None => {
            thermite_curves::frames::<V, _>(&curve, xs, up, frames);
            rotation_minimizing::<V, _>(&curve,xs, up, [r0, r1, r2]);
        }
        Some((s_knots, coeffs)) => {
            let inv = Spline::<_, _, CubicHermite>::new(NonUniform::new(s_knots), coeffs);
            frames_by_length::<V, _, _>(&curve, &inv, xs, up, frames);
            // Reference: map the distances to parameters first, then plain RMF.
            let mut mapped = vec![0.0; xs.len()];
            inv.eval_slice::<V>(xs, &mut mapped);
            rotation_minimizing::<V, _>(&curve,&mapped, up, [r0, r1, r2]);
        }
    }
}

fn check_frames(curve: &SplineCurve<'_, f64, NonUniform<'_, f64>, CubicHermite, 3>, params: &[f64], o: &[Out3; 5]) {
    let [p, f, u, s, r] = o;
    for (i, &x) in params.iter().enumerate() {
        let pos = curve.eval(S64::splat(x)).0.map(|v| v.extract::<0>());
        let tan = curve.tangent(S64::splat(x)).0.map(|v| v.extract::<0>());
        let (fw, up, sd) = (
            [f[0][i], f[1][i], f[2][i]],
            [u[0][i], u[1][i], u[2][i]],
            [s[0][i], s[1][i], s[2][i]],
        );
        for d in 0..3 {
            close_rel(p[d][i], pos[d], 1e3, "frame position");
            close_rel(fw[d], tan[d], 1e3, "frame forward");
            // Same kernel, same vector type: the up vector is identical.
            assert_eq!(
                u[d][i].to_bits(),
                r[d][i].to_bits(),
                "frames up vs rotation_minimizing at {i}"
            );
        }
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let cross = |a: [f64; 3], b: [f64; 3]| {
            [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ]
        };
        for (a, b) in [(fw, up), (fw, sd), (up, sd)] {
            assert!(dot(a, b).abs() < 1e-12, "frame not orthogonal at {i}");
        }
        for v in [fw, up, sd] {
            assert!((dot(v, v) - 1.0).abs() < 1e-12, "frame axis not unit at {i}");
        }
        // Right-handed: side = forward x up.
        let want = cross(fw, up);
        for d in 0..3 {
            assert!((sd[d] - want[d]).abs() < 1e-12, "side != forward x up at {i}");
        }
    }
}

#[test]
fn frames_full_and_by_length() {
    let n = 10;
    let p = path_points(n);
    let (k, c) = fit_both_widths(&p, 1);
    let curve = SplineCurve::<_, _, CubicHermite, 3>::new(NonUniform::new(&k), [&c[0], &c[1], &c[2]]);
    for samples in [1usize, 3, 8, 13, 100] {
        let xs: Vec<f64> = (0..samples)
            .map(|i| k[n - 1] * i as f64 / (samples.max(2) - 1) as f64)
            .collect();
        let mut o = [
            out3(samples),
            out3(samples),
            out3(samples),
            out3(samples),
            out3(samples),
        ];
        thermite::dispatch_dyn!(for<S> |k: &[f64], c: &[Vec<f64>; 3], xs: &[f64], o: &mut [Out3; 5]| {
            frames_run::<f64xN>(k, c, xs, None, o);
        });
        check_frames(&curve, &xs, &o);
    }
    // By length: equal distances along the curve.
    let sub = 16;
    let m = (n - 1) * sub;
    let (mut sk, mut sc) = (vec![0.0; m + 1], vec![0.0; 4 * m]);
    let total = arc_length::<S64, _>(&curve, sub, &mut sk, &mut sc).value;
    let inv = Spline::<_, _, CubicHermite>::new(NonUniform::new(&sk), &sc);
    for samples in [1usize, 9, 64] {
        let ds: Vec<f64> = (0..samples)
            .map(|i| total * i as f64 / (samples.max(2) - 1) as f64)
            .collect();
        let mut o = [
            out3(samples),
            out3(samples),
            out3(samples),
            out3(samples),
            out3(samples),
        ];
        thermite::dispatch_dyn!(for<S> |k: &[f64],
                                        c: &[Vec<f64>; 3],
                                        ds: &[f64],
                                        sk: &[f64],
                                        sc: &[f64],
                                        o: &mut [Out3; 5]| {
            frames_run::<f64xN>(k, c, ds, Some((sk, sc)), o);
        });
        let params: Vec<f64> = ds.iter().map(|&s| inv.eval(S64::splat(s)).extract::<0>()).collect();
        check_frames(&curve, &params, &o);
        // A chord is never longer than the arc it spans, and the slack is the inverse
        // map's own error (fourth order, about 1e-5 of a hop at 16 subdivisions).
        if samples > 2 {
            let step = total / (samples - 1) as f64;
            for i in 0..samples - 1 {
                let d = ((o[0][0][i + 1] - o[0][0][i]).powi(2)
                    + (o[0][1][i + 1] - o[0][1][i]).powi(2)
                    + (o[0][2][i + 1] - o[0][2][i]).powi(2))
                .sqrt();
                assert!(d <= step * (1.0 + 1e-3), "hop {i}: chord {d} vs arc {step}");
            }
        }
    }
}

// ---- closed curves ----

#[thermite::dispatch(V, outline)]
fn closed_run<V: SplineVector<Element = f64>>(ys: &[f64], stride: usize, out: &mut [f64]) {
    fit::closed_coeffs::<V>(ys, stride, out);
}

fn closed_fit(ys: &[f64], stride: usize, n: usize) -> Vec<f64> {
    let mut wide = vec![f64::NAN; fit::closed_rows(n) * stride];
    let mut one = vec![f64::NAN; fit::closed_rows(n) * stride];
    thermite::dispatch_dyn!(for<S> |ys: &[f64], stride: usize, wide: &mut [f64]| {
        closed_run::<f64xN>(ys, stride, wide);
    });
    closed_run::<S64>(ys, stride, &mut one);
    // Row copies are exact at every width.
    assert_eq!(wide, one, "wide vs 1-lane closed rows");
    wide
}

/// Closed sample loop: a smooth periodic function of `j / n`.
fn closed_samples(n: usize, stride: usize, splines: usize) -> Vec<f64> {
    let mut ys = vec![0.0; n * stride];
    for j in 0..n {
        for s in 0..splines {
            let a = std::f64::consts::TAU * j as f64 / n as f64;
            ys[j * stride + s] = (a * (s + 1) as f64).sin() * 2.0 + (a + s as f64).cos();
        }
    }
    ys
}

#[test]
fn closed_coeffs_rows_are_wrapped_copies() {
    for n in [3usize, 4, 7, 12] {
        let (stride, splines) = (16, 5);
        let ys = closed_samples(n, stride, splines);
        let c = closed_fit(&ys, stride, n);
        for r in 0..fit::closed_rows(n) {
            let src = (r + n - 1) % n;
            assert_eq!(
                c[r * stride..(r + 1) * stride],
                ys[src * stride..(src + 1) * stride],
                "row {r}"
            );
        }
    }
}

#[test]
fn closed_catmull_rom_interpolates_and_is_c1_at_seam() {
    let (n, stride, splines) = (9usize, 16, 5);
    let ys = closed_samples(n, stride, splines);
    let c = closed_fit(&ys, stride, n);
    let len = n as f64;
    for s in 0..splines {
        let col = column(&c, stride, s);
        let sp = Spline::<_, _, CatmullRom>::new(thermite_splines::Periodic::new(Uniform::new(0.0, 1.0, n)), &col);
        let ev = |x: f64| sp.eval(S64::splat(x)).extract::<0>();
        for j in 0..n {
            let want = ys[j * stride + s];
            close_rel(ev(j as f64), want, 100.0, "passes through P_j");
            close_rel(ev(j as f64 + 3.0 * len), want, 100.0, "periodic");
            close_rel(ev(j as f64 - len), want, 100.0, "periodic (negative)");
        }
        for q in 0..=40 {
            let x = 0.5 + q as f64 * 0.37;
            close_rel(ev(x + len), ev(x), 100.0, "periodic between samples");
        }
        // Seam: last segment at t = 1 against the first at t = 0, through
        // unwrapped knots.
        let open = Spline::<_, _, CatmullRom>::new(Uniform::new(0.0, 1.0, n), &col);
        let (vl, dl) = open.eval_d(S64::splat(len));
        let (vr, dr) = open.eval_d(S64::splat(0.0));
        close_rel(vl.extract::<0>(), vr.extract::<0>(), 100.0, "seam value");
        close_rel(dl.extract::<0>(), dr.extract::<0>(), 100.0, "seam slope");
    }
}

#[test]
fn closed_bspline_is_periodic_and_c2_at_seam() {
    let (n, stride, splines) = (8usize, 16, 3);
    let ys = closed_samples(n, stride, splines);
    let c = closed_fit(&ys, stride, n);
    let len = n as f64;
    for s in 0..splines {
        let col = column(&c, stride, s);
        let sp = Spline::<_, _, CubicBSpline>::new(thermite_splines::Periodic::new(Uniform::new(0.0, 1.0, n)), &col);
        let ev = |x: f64| sp.eval(S64::splat(x)).extract::<0>();
        for q in 0..=40 {
            let x = 0.3 + q as f64 * 0.41;
            close_rel(ev(x + len), ev(x), 100.0, "periodic");
        }
        // B-spline knot value is (P_{j-1} + 4 P_j + P_{j+1}) / 6.
        for j in 0..n {
            let (a, b, d) = (
                ys[((j + n - 1) % n) * stride + s],
                ys[j * stride + s],
                ys[((j + 1) % n) * stride + s],
            );
            close_rel(ev(j as f64), (a + 4.0 * b + d) / 6.0, 100.0, "knot value");
        }
        // Seam: the last segment at t = 1 against the first at t = 0, through
        // unwrapped knots (Periodic would wrap x = len back to segment 0).
        let open = Spline::<_, _, CubicBSpline>::new(Uniform::new(0.0, 1.0, n), &col);
        let (vl, dl, d2l) = open.eval_d2(S64::splat(len));
        let (vr, dr, d2r) = open.eval_d2(S64::splat(0.0));
        close_rel(vl.extract::<0>(), vr.extract::<0>(), 100.0, "seam value");
        close_rel(dl.extract::<0>(), dr.extract::<0>(), 100.0, "seam slope");
        close_rel(d2l.extract::<0>(), d2r.extract::<0>(), 100.0, "seam curvature");
    }
}

#[thermite::dispatch(V, outline)]
fn fit_curve3_closed<V: SplineVector<Element = f64>>(
    px: &[f64],
    py: &[f64],
    pz: &[f64],
    param: u8,
    knots: &mut [f64],
    cx: &mut [f64],
    cy: &mut [f64],
    cz: &mut [f64],
) {
    let p = match param {
        0 => fit::Parametrization::Uniform,
        1 => fit::Parametrization::Centripetal,
        _ => fit::Parametrization::Chordal,
    };
    fit::catmull_rom_curve_closed::<V, 3>([px, py, pz], p, knots, [cx, cy, cz]);
}

fn fit_closed_both_widths(p: &[Vec<f64>; 3], param: u8) -> (Vec<f64>, [Vec<f64>; 3]) {
    let n = p[0].len();
    let fresh = || [vec![f64::NAN; 4 * n], vec![f64::NAN; 4 * n], vec![f64::NAN; 4 * n]];
    let mut k = vec![f64::NAN; n + 1];
    let mut c = fresh();
    let [cx, cy, cz] = &mut c;
    let (px, py, pz) = (&p[0][..], &p[1][..], &p[2][..]);
    thermite::dispatch_dyn!(for<S> |px: &[f64],
                                    py: &[f64],
                                    pz: &[f64],
                                    param: u8,
                                    k: &mut [f64],
                                    cx: &mut [f64],
                                    cy: &mut [f64],
                                    cz: &mut [f64]| {
        fit_curve3_closed::<f64xN>(px, py, pz, param, k, cx, cy, cz);
    });
    let mut k1 = vec![f64::NAN; n + 1];
    let mut c1 = fresh();
    let [ax, ay, az] = &mut c1;
    fit_curve3_closed::<S64>(&p[0], &p[1], &p[2], param, &mut k1, ax, ay, az);
    for (a, b) in k.iter().zip(&k1) {
        assert_close(*a, *b, "closed knots wide vs 1-lane");
    }
    for d in 0..3 {
        for (a, b) in c[d].iter().zip(&c1[d]) {
            close_rel(*a, *b, 100.0, "closed coeffs wide vs 1-lane");
        }
    }
    (k, c)
}

#[test]
fn closed_catmull_rom_curve_matches_barry_goldman() {
    for n in [3usize, 4, 5, 9, 17, 23] {
        let p = path_points(n);
        for param in [0u8, 1, 2] {
            let (k, c) = fit_closed_both_widths(&p, param);
            let total = k[n];
            // Knot spacing |dP|^alpha, closing chord included.
            for j in 0..n {
                let m = (j + 1) % n;
                let d =
                    ((p[0][m] - p[0][j]).powi(2) + (p[1][m] - p[1][j]).powi(2) + (p[2][m] - p[2][j]).powi(2)).sqrt();
                let want = [1.0, d.sqrt(), d][param as usize];
                close_rel(k[j + 1] - k[j], want, 100.0, "knot spacing");
            }
            let curve = SplineCurve::<_, _, CubicHermite, 3>::new(
                thermite_splines::Periodic::new(NonUniform::new(&k)),
                [&c[0], &c[1], &c[2]],
            );
            // Wrapped knot t_i for any integer i.
            let kk = |i: isize| -> f64 {
                let (w, r) = (i.div_euclid(n as isize), i.rem_euclid(n as isize) as usize);
                k[r] + w as f64 * total
            };
            let pp = |d: usize, i: isize| p[d][i.rem_euclid(n as isize) as usize];
            for j in 0..n {
                let ji = j as isize;
                for q in 0..=16 {
                    let t = k[j] + (k[j + 1] - k[j]) * q as f64 / 16.0;
                    let got = curve.eval(S64::splat(t)).0.map(|v| v.extract::<0>());
                    for d in 0..3 {
                        let want = barry_goldman(
                            [pp(d, ji - 1), pp(d, ji), pp(d, ji + 1), pp(d, ji + 2)],
                            [kk(ji - 1), kk(ji), kk(ji + 1), kk(ji + 2)],
                            t,
                        );
                        close_rel(got[d], want, 1e3, "closed curve vs Barry-Goldman");
                    }
                }
                // Interpolates P_j (and its periodic image).
                let at = curve.eval(S64::splat(k[j] + total)).0.map(|v| v.extract::<0>());
                for d in 0..3 {
                    close_rel(at[d], p[d][j], 1e3, "interpolates P_j");
                }
            }
            // C1 across the seam: the closing segment at its end against the
            // first at its start, through unwrapped knots.
            let open = SplineCurve::<_, _, CubicHermite, 3>::new(NonUniform::new(&k), [&c[0], &c[1], &c[2]]);
            let vl = open.velocity(S64::splat(total)).0.map(|v| v.extract::<0>());
            let vr = open.velocity(S64::splat(0.0)).0.map(|v| v.extract::<0>());
            let pl = open.eval(S64::splat(total)).0.map(|v| v.extract::<0>());
            let pr = open.eval(S64::splat(0.0)).0.map(|v| v.extract::<0>());
            let h = k.windows(2).map(|w| w[1] - w[0]).fold(f64::MAX, f64::min);
            for d in 0..3 {
                close_rel(pl[d], pr[d], 1e3, "seam position");
                // Velocities carry 1/h from the stored h * m slopes.
                close_rel(vl[d], vr[d], 1e3 * (1.0 + vl[d].abs()) / h.min(1.0), "seam velocity");
            }
        }
    }
}

// ---- knot adapters and extrapolation ------------------------------------------

use thermite_splines::{Extrapolate, Periodic, PingPong};

fn uneven_knots() -> Vec<f64> {
    (0..=11).map(|j| -3.0 + (j * j) as f64 / 20.0).collect()
}

/// `(f, f', f'')` at `x`.
fn ev3<K: Knots<f64>, B: Basis>(s: &Spline<'_, f64, K, B>, x: f64) -> (f64, f64, f64) {
    let (v, d, dd) = s.eval_d2(S64::splat(x));
    (v.extract::<0>(), d.extract::<0>(), dd.extract::<0>())
}

#[test]
fn knots_domain() {
    assert_eq!(Segment::new(1.0, 3.0).domain(), (1.0, 3.0));
    // 9 * 0.5 is exact.
    assert_eq!(Uniform::new(-2.0, 0.5, SEGMENTS).domain(), (-2.0, 2.5));
    let k = uneven_knots();
    assert_eq!(NonUniform::new(&k).domain(), (k[0], k[11]));
    let inf = (f64::NEG_INFINITY, f64::INFINITY);
    assert_eq!(Periodic::new(Uniform::new(-2.0, 0.5, SEGMENTS)).domain(), inf);
    assert_eq!(Periodic::new(Segment::new(1.0, 3.0)).domain(), inf);
    assert_eq!(PingPong::new(NonUniform::new(&k)).domain(), inf);
    assert_eq!(PingPong::new(Uniform::new(-2.0, 0.5, SEGMENTS)).domain(), inf);
}

/// `x + kL` equals `x`. Points sit off the knots, and the tolerance is the
/// rounding of `x + kL` pushed through the local slope and curvature.
fn check_periodic<K: Knots<f64> + Copy, B: Basis>(inner: K, c: &[f64]) {
    let (x0, x1) = inner.domain();
    let l = x1 - x0;
    let s = Spline::<_, _, B>::new(Periodic::new(inner), c);
    for p in 0..24 {
        let x = x0 + l * ((p as f64 + 0.37) / 24.0);
        let (v, d, dd) = ev3(&s, x);
        let m = 1.0 + v.abs() + d.abs() + dd.abs();
        for k in -3..=3 {
            let xk = x + k as f64 * l;
            let tol = 64.0 * f64::EPSILON * (1.0 + xk.abs() + l) * m;
            let (vk, dk) = s.eval_d(S64::splat(xk));
            let (vk, dk) = (vk.extract::<0>(), dk.extract::<0>());
            assert!((vk - v).abs() <= tol, "value x={x} k={k}: {vk} vs {v}");
            assert!((dk - d).abs() <= tol, "deriv x={x} k={k}: {dk} vs {d}");
        }
    }
}

#[test]
fn periodic_repeats_with_period() {
    let c: Vec<f64> = (0..SEGMENTS + 3).map(|j| ((j * 7 % 5) as f64) - 1.5).collect();
    check_periodic::<_, CatmullRom>(Uniform::new(-2.0, 0.5, SEGMENTS), &c);
    let k = uneven_knots();
    check_periodic::<_, Monomial>(NonUniform::new(&k), &taylor(&k, cubic));
    let (a, b) = (-1.5, 2.0);
    check_periodic::<_, CubicHermite>(Segment::new(a, b), &per_segment_coeffs(&[a, b]).1);
    check_periodic::<_, Monomial>(Segment::new(a, b), &taylor(&[a, b], cubic));
}

/// Reflections of `x0 + w`: about `x0`, about `x1`, and by full periods `2L`.
fn check_ping_pong<K: Knots<f64> + Copy, B: Basis>(inner: K, c: &[f64]) {
    let (x0, x1) = inner.domain();
    let l = x1 - x0;
    let s = Spline::<_, _, B>::new(PingPong::new(inner), c);
    for p in 0..24 {
        let w = l * ((p as f64 + 0.37) / 24.0);
        let (v, d, dd) = ev3(&s, x0 + w);
        let m = 1.0 + v.abs() + d.abs() + dd.abs();
        let mut cases = vec![(x0 - w, -1.0), (x0 + 2.0 * l - w, -1.0)];
        for k in -3..=3 {
            let kk = 2.0 * l * k as f64;
            cases.push((x0 + w + kk, 1.0));
            cases.push((x0 - w + kk, -1.0));
        }
        for (x, sign) in cases {
            let tol = 64.0 * f64::EPSILON * (1.0 + x.abs() + l) * m;
            let (vx, dx) = s.eval_d(S64::splat(x));
            let (vx, dx) = (vx.extract::<0>(), dx.extract::<0>());
            assert!((vx - v).abs() <= tol, "value x={x} w={w}: {vx} vs {v}");
            assert!((dx - sign * d).abs() <= tol, "deriv x={x} w={w}: {dx} vs {}", sign * d);
        }
    }
}

#[test]
fn ping_pong_reflects_and_negates_slope() {
    let c: Vec<f64> = (0..SEGMENTS + 3).map(|j| ((j * 7 % 5) as f64) - 1.5).collect();
    check_ping_pong::<_, CatmullRom>(Uniform::new(-2.0, 0.5, SEGMENTS), &c);
    let k = uneven_knots();
    check_ping_pong::<_, Monomial>(NonUniform::new(&k), &taylor(&k, cubic));
    let (a, b) = (-1.5, 2.0);
    check_ping_pong::<_, CubicHermite>(Segment::new(a, b), &per_segment_coeffs(&[a, b]).1);
}

/// Every mode against the analytic cubic `f` (see [`cubic`]) the spline holds.
/// Derivative tolerances carry a `1/h` factor of 20 (smallest segment 0.05).
fn check_ext<K: Knots<f64>, B: Basis>(s: &Spline<'_, f64, K, B>, hmin: f64, what: &str) {
    let (lo, hi) = s.knots().domain();
    let fill = 3.5;
    let mut xs = vec![lo - 2.7, lo - 0.01, hi + 0.01, hi + 0.5, hi + 3.3, lo, hi];
    xs.extend((0..=16).map(|p| lo + (hi - lo) * p as f64 / 16.0));
    for x in xs {
        let xv = S64::splat(x);
        let inside = x >= lo && x <= hi;
        let end = if x < lo { lo } else { hi };
        let (fe, de) = (cubic(end).0, cubic(end).1);
        let (f, df) = (cubic(x).0, cubic(x).1);
        // Beyond the end the weights grow like t^3, t the distance in end-segment
        // units, and amplify the coefficients' rounding by the same factor.
        let grow = (1.0 + (x - x.clamp(lo, hi)).abs() / hmin).powi(3);
        let scale = (x.abs().powi(3) + 3.0 * x * x + 2.0 * x.abs() + 1.0) * grow;
        let dscale = 20.0 * scale;
        let lin = if inside { f } else { fe + de * (x - end) };
        let lin_scale = scale + (x - end).abs() * de.abs() * 20.0;
        let plain = s.eval(xv).extract::<0>();
        let plain_d = s.eval_d(xv).1.extract::<0>();
        let ex = |m| s.eval_ext(xv, m).extract::<0>();
        let exd = |m| {
            let (v, d) = s.eval_d_ext(xv, m);
            (v.extract::<0>(), d.extract::<0>())
        };
        let tag = format!("{what} x={x}");

        assert_eq!(ex(Extrapolate::Clamp), plain, "{tag} clamp");
        let (v, d) = exd(Extrapolate::Clamp);
        // eval_d_ext takes the value from the jet form, eval from the weights:
        // equal up to rounding.
        close_rel(v, plain, scale, &format!("{tag} clamp d value"));
        if inside {
            assert_eq!(d, plain_d, "{tag} clamp d inside");
        } else {
            assert_eq!(d, 0.0, "{tag} clamp d outside");
        }

        let fm = Extrapolate::Fill(fill);
        let want = if inside { plain } else { fill };
        assert_eq!(ex(fm), want, "{tag} fill");
        let (v, d) = exd(fm);
        if inside {
            close_rel(v, plain, scale, &format!("{tag} fill d value"));
        } else {
            assert_eq!(v, fill, "{tag} fill d value");
        }
        assert_eq!(d, if inside { plain_d } else { 0.0 }, "{tag} fill d");

        close_rel(ex(Extrapolate::Linear), lin, lin_scale, &format!("{tag} linear"));
        let (v, d) = exd(Extrapolate::Linear);
        close_rel(v, lin, lin_scale, &format!("{tag} linear d value"));
        close_rel(d, if inside { df } else { de }, dscale, &format!("{tag} linear d"));

        close_rel(ex(Extrapolate::Cubic), f, scale, &format!("{tag} cubic"));
        let (v, d) = exd(Extrapolate::Cubic);
        close_rel(v, f, scale, &format!("{tag} cubic d value"));
        close_rel(d, df, dscale, &format!("{tag} cubic d"));
    }
}

#[test]
fn extrapolate_modes_match_analytic_cubic() {
    let k = uneven_knots();
    let (mono, herm) = per_segment_coeffs(&k);
    check_ext(
        &Spline::<_, _, Monomial>::new(NonUniform::new(&k), &mono),
        0.05,
        "nonuniform monomial",
    );
    check_ext(
        &Spline::<_, _, CubicHermite>::new(NonUniform::new(&k), &herm),
        0.05,
        "nonuniform hermite",
    );
    let uk: Vec<f64> = (0..=SEGMENTS).map(|j| -2.0 + 0.5 * j as f64).collect();
    let (mono, _) = per_segment_coeffs(&uk);
    check_ext(
        &Spline::<_, _, Monomial>::new(Uniform::new(-2.0, 0.5, SEGMENTS), &mono),
        0.5,
        "uniform monomial",
    );
    let (a, b) = (-1.5, 2.0);
    let (mono, herm) = per_segment_coeffs(&[a, b]);
    check_ext(
        &Spline::<_, _, Monomial>::new(Segment::new(a, b), &mono),
        3.5,
        "segment monomial",
    );
    check_ext(
        &Spline::<_, _, CubicHermite>::new(Segment::new(a, b), &herm),
        3.5,
        "segment hermite",
    );
}

/// Wrapping knots have no outside: every mode equals `eval`.
#[test]
fn extrapolate_is_inert_on_wrapping_knots() {
    let k = uneven_knots();
    let c = taylor(&k, cubic);
    let sp = Spline::<_, _, Monomial>::new(Periodic::new(NonUniform::new(&k)), &c);
    let sg = Spline::<_, _, Monomial>::new(PingPong::new(NonUniform::new(&k)), &c);
    for p in 0..40 {
        let x = S64::splat(-20.0 + p as f64 * 1.013);
        for m in [Extrapolate::Fill(9.0), Extrapolate::Linear, Extrapolate::Cubic] {
            assert_eq!(sp.eval_ext(x, m).extract::<0>(), sp.eval(x).extract::<0>());
            assert_eq!(sg.eval_ext(x, m).extract::<0>(), sg.eval(x).extract::<0>());
        }
    }
}

#[thermite::dispatch(V, outline)]
fn slice_ext_matches<V: SplineVector<Element = f64>>(k: &[f64], mono: &[f64], modes: &[Extrapolate<f64>]) {
    let s = Spline::<_, _, Monomial>::new(NonUniform::new(k), mono);
    let (lo, hi) = s.knots().domain();
    let step = (hi - lo + 2.6) / 7.0;
    for &mode in modes {
        for len in 0..=2 * V::LANES {
            let mut xs = Vec::new();
            for p in 0..len {
                xs.push(lo - 1.3 + p as f64 * step);
            }
            let mut out = vec![f64::NAN; len];
            s.eval_slice_ext::<V>(&xs, &mut out, mode);
            for p in 0..len {
                let want = s.eval_ext(S64::splat(xs[p]), mode).extract::<0>();
                let tol = 1024.0 * f64::EPSILON * (1.0 + want.abs() + xs[p].abs().powi(3));
                assert!(
                    (out[p] - want).abs() <= tol,
                    "{mode:?} len {len} x={}: {} vs {want}",
                    xs[p],
                    out[p]
                );
            }
        }
    }
}

#[thermite::dispatch(V, outline)]
fn slice_ext_matches_f32<V: SplineVector<Element = f32>>(k: &[f32], mono: &[f32], modes: &[Extrapolate<f32>]) {
    let s = Spline::<_, _, Monomial>::new(NonUniform::new(k), mono);
    let (lo, hi) = s.knots().domain();
    let step = (hi - lo + 2.6) / 7.0;
    for &mode in modes {
        for len in 0..=2 * V::LANES {
            let mut xs = Vec::new();
            for p in 0..len {
                xs.push(lo - 1.3 + p as f32 * step);
            }
            let mut out = vec![f32::NAN; len];
            s.eval_slice_ext::<V>(&xs, &mut out, mode);
            for p in 0..len {
                let want = s.eval_ext(Vector::<f32>::splat(xs[p]), mode).extract::<0>();
                let tol = 4096.0 * f32::EPSILON * (1.0 + want.abs() + xs[p].abs().powi(3));
                assert!(
                    (out[p] - want).abs() <= tol,
                    "{mode:?} len {len} x={}: {} vs {want}",
                    xs[p],
                    out[p]
                );
            }
        }
    }
}

#[test]
fn eval_slice_ext_all_tails() {
    let k = uneven_knots();
    let mono = taylor(&k, cubic);
    let modes = vec![
        Extrapolate::Clamp,
        Extrapolate::Fill(-7.0),
        Extrapolate::Linear,
        Extrapolate::Cubic,
    ];
    thermite::dispatch_dyn!(for<S> |k: &[f64], mono: &[f64], modes: &[Extrapolate<f64>]| {
        slice_ext_matches::<f64xN>(&k, &mono, &modes);
        slice_ext_matches::<f64x2>(&k, &mono, &modes);
        slice_ext_matches::<f64x8>(&k, &mono, &modes);
    });
    slice_ext_matches::<S64>(&k, &mono, &modes);

    let k32: Vec<f32> = k.iter().map(|&v| v as f32).collect();
    let mono32: Vec<f32> = mono.iter().map(|&v| v as f32).collect();
    let modes32 = vec![
        Extrapolate::Clamp,
        Extrapolate::Fill(-7.0f32),
        Extrapolate::Linear,
        Extrapolate::Cubic,
    ];
    thermite::dispatch_dyn!(for<S> |k32: &[f32], mono32: &[f32], modes32: &[Extrapolate<f32>]| {
        slice_ext_matches_f32::<f32xN>(&k32, &mono32, &modes32);
    });
    slice_ext_matches_f32::<Vector<f32>>(&k32, &mono32, &modes32);
}

/// Memory safety with NaN and infinities in every lane position.
#[thermite::dispatch(V, outline)]
fn nonfinite_run<V: SplineVector<Element = f64>>(k: &[f64], mono: &[f64], xs: &[f64], modes: &[Extrapolate<f64>]) {
    let plain = Spline::<_, _, Monomial>::new(NonUniform::new(k), mono);
    let per = Spline::<_, _, Monomial>::new(Periodic::new(NonUniform::new(k)), mono);
    let pp = Spline::<_, _, Monomial>::new(PingPong::new(NonUniform::new(k)), mono);
    let mut out = vec![0.0; xs.len()];
    for &mode in modes {
        for x in xs.chunks(V::LANES) {
            let v = V::from_slice_or(x, 0.0);
            core::hint::black_box((plain.eval_ext(v, mode), plain.eval_d_ext(v, mode)));
            core::hint::black_box((per.eval_ext(v, mode), per.eval_d_ext(v, mode)));
            core::hint::black_box((pp.eval_ext(v, mode), pp.eval_d_ext(v, mode)));
        }
        plain.eval_slice_ext::<V>(xs, &mut out, mode);
        per.eval_slice_ext::<V>(xs, &mut out, mode);
        pp.eval_slice_ext::<V>(xs, &mut out, mode);
        core::hint::black_box(&out);
    }
}

#[test]
fn nonfinite_inputs_are_memory_safe() {
    let k = uneven_knots();
    let mono = taylor(&k, cubic);
    let xs = vec![
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        1e300,
        -1e300,
        f64::MAX,
        f64::MIN,
        f64::MIN_POSITIVE,
        0.0,
        -0.0,
        1.0,
    ];
    let modes = vec![
        Extrapolate::Clamp,
        Extrapolate::Fill(f64::NAN),
        Extrapolate::Linear,
        Extrapolate::Cubic,
    ];
    thermite::dispatch_dyn!(
        for<S> |k: &[f64], mono: &[f64], xs: &[f64], modes: &[Extrapolate<f64>]| {
            nonfinite_run::<f64xN>(&k, &mono, &xs, &modes);
            nonfinite_run::<f64x2>(&k, &mono, &xs, &modes);
        }
    );
    nonfinite_run::<S64>(&k, &mono, &xs, &modes);

    // Infinities are outside a bounded domain, so Fill applies.
    let s = Spline::<_, _, Monomial>::new(NonUniform::new(&k), &mono);
    for x in [f64::INFINITY, f64::NEG_INFINITY, 1e300, -1e300] {
        let v = s.eval_ext(S64::splat(x), Extrapolate::Fill(2.5)).extract::<0>();
        assert_eq!(v, 2.5, "fill at {x}");
    }
}

// ---- closed frames ----

use thermite_splines::{Jet, Point};

const TAU: f64 = std::f64::consts::TAU;

/// Analytic closed curve on `[0, 2pi]`: the trefoil, or a planar unit circle.
struct ClosedCurve {
    circle: bool,
}

impl Curve<3, f64> for ClosedCurve {
    fn segments(&self) -> usize {
        1
    }
}

impl<V: SplineVector<Element = f64>> CurveAt<V, 3, f64> for ClosedCurve {
    #[inline(always)]
    fn breakpoint(&self, i: V) -> V {
        i * V::splat(TAU)
    }

    #[inline(always)]
    fn eval(&self, x: V) -> Point<V, 3> {
        Point(self.derivatives(x)[0])
    }

    #[inline(always)]
    fn jet<const C: usize>(&self, x: V) -> Jet<V, 3, C> {
        Jet::from_derivatives(self.derivatives(x))
    }
}

impl ClosedCurve {
    /// Position, velocity and acceleration.
    #[inline(always)]
    fn derivatives<V: SplineVector<Element = f64>>(&self, x: V) -> [[V; 3]; 3] {
        let (s1, c1) = x.sin_cos();
        if self.circle {
            return [[c1, s1, V::ZERO], [-s1, c1, V::ZERO], [-c1, -s1, V::ZERO]];
        }
        let (s2, c2) = (x + x).sin_cos();
        let (s3, c3) = (x * V::splat(3.0)).sin_cos();
        let (two, four, eight, three, nine) = (
            V::splat(2.0),
            V::splat(4.0),
            V::splat(8.0),
            V::splat(3.0),
            V::splat(9.0),
        );
        [
            [s1 + two * s2, c1 - two * c2, -s3],
            [c1 + four * c2, -s1 + four * s2, -(three * c3)],
            [-s1 - eight * s2, -c1 + eight * c2, nine * s3],
        ]
    }
}

#[thermite::dispatch(V, outline)]
fn rmf_closed_run<V: SplineVector<Element = f64>>(
    circle: bool,
    xs: &[f64],
    turns: i32,
    open: &mut Out3,
    closed: &mut Out3,
    fr: &mut [Out3; 4],
) {
    let curve = ClosedCurve { circle };
    let up = [0.3, 0.2, 1.0];
    let [o0, o1, o2] = open;
    let [c0, c1, c2] = closed;
    rotation_minimizing::<V, _>(&curve,xs, up, [o0, o1, o2]);
    rotation_minimizing_closed::<V, _>(&curve,xs, up, turns, [c0, c1, c2]);
    let [p, f, u, s] = fr;
    let [p0, p1, p2] = p;
    let [f0, f1, f2] = f;
    let [u0, u1, u2] = u;
    let [s0, s1, s2] = s;
    frames_closed::<V, _>(&curve,
        xs,
        up,
        turns,
        Frames {
            position: [p0, p1, p2],
            forward: [f0, f1, f2],
            up: [u0, u1, u2],
            side: [s0, s1, s2],
        },
    );
}

struct ClosedRes {
    xs: Vec<f64>,
    open: Out3,
    closed: Out3,
    /// position, forward, up, side
    fr: [Out3; 4],
}

/// `n` samples with the last repeating the first point.
fn run_closed(circle: bool, n: usize, turns: i32, wide: bool) -> ClosedRes {
    let xs: Vec<f64> = (0..n).map(|i| TAU * i as f64 / (n - 1) as f64).collect();
    let (mut open, mut closed, mut fr) = (out3(n), out3(n), [out3(n), out3(n), out3(n), out3(n)]);
    if wide {
        thermite::dispatch_dyn!(for<S> |circle: bool,
                                        xs: &[f64],
                                        turns: i32,
                                        open: &mut Out3,
                                        closed: &mut Out3,
                                        fr: &mut [Out3; 4]| {
            rmf_closed_run::<f64xN>(circle, xs, turns, open, closed, fr);
        });
    } else {
        rmf_closed_run::<S64>(circle, &xs, turns, &mut open, &mut closed, &mut fr);
    }
    ClosedRes { xs, open, closed, fr }
}

fn cf_col(o: &Out3, i: usize) -> [f64; 3] {
    [o[0][i], o[1][i], o[2][i]]
}

fn cf_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cf_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn cf_dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    cf_dot(d, d).sqrt()
}

/// (cos, sin) of the angle from `a` to `b`, right-handed about unit `t`.
fn cf_angle(a: [f64; 3], b: [f64; 3], t: [f64; 3]) -> (f64, f64) {
    (cf_dot(a, b), cf_dot(cf_cross(a, b), t))
}

/// Cumulative polyline length of the positions.
fn cf_arclen(p: &Out3) -> Vec<f64> {
    let n = p[0].len();
    let mut s = vec![0.0; n];
    for i in 1..n {
        s[i] = s[i - 1] + cf_dist(cf_col(p, i), cf_col(p, i - 1));
    }
    s
}

/// Signed angle from open-RMF end to its start about the end tangent.
fn cf_holonomy(r: &ClosedRes) -> f64 {
    let n = r.xs.len();
    let (c, s) = cf_angle(cf_col(&r.open, n - 1), cf_col(&r.open, 0), cf_col(&r.fr[1], n - 1));
    s.atan2(c)
}

#[test]
fn closed_frames_close_up() {
    let mut hol = Vec::new();
    for n in [33usize, 65, 129] {
        let r = run_closed(false, n, 0, false);
        let closure = cf_dist(cf_col(&r.closed, n - 1), cf_col(&r.closed, 0));
        let drift = cf_dist(cf_col(&r.open, n - 1), cf_col(&r.open, 0));
        // The closing angle is measured from the discrete frames, so the seam
        // closes to rounding (measured 3e-16 at n = 65 and 129).
        assert!(closure < 1e-13, "closed up does not meet: {closure:e} at n = {n}");
        // The open frame is off by about 1.79 (chord), so closing is not trivial.
        assert!(drift > 1.0, "open RMF should drift on the trefoil: {drift:e}");
        hol.push(cf_holonomy(&r));
    }
    // The measured closing angle converges as h^4: the successive differences
    // shrink by about 16 (measured |65 vs 129| = 4.2e-6 against the true
    // holonomy of about -2.2250 rad).
    let (d1, d2) = ((hol[1] - hol[0]).abs(), (hol[2] - hol[1]).abs());
    assert!(d2 < 1e-5, "holonomy not converging: {hol:?}");
    let order = (d1 / d2).log2();
    assert!((3.5..4.5).contains(&order), "holonomy order {order} ({hol:?})");
}

#[test]
fn closed_frames_linear_in_arclength() {
    for wide in [false, true] {
        let n = 97;
        let r = run_closed(false, n, 0, wide);
        let s = cf_arclen(&r.fr[0]);
        let total = s[n - 1];
        let alpha = cf_holonomy(&r);
        assert!(alpha.abs() > 1.0, "needs a nonzero closing angle");
        for i in 1..n {
            let t = cf_col(&r.fr[1], i);
            let (c, sn) = cf_angle(cf_col(&r.open, i), cf_col(&r.closed, i), t);
            let ratio = sn.atan2(c) / s[i];
            // Each closed up is the open up turned exactly by alpha * s_i / L.
            assert!(
                (ratio - alpha / total).abs() < 1e-10,
                "angle / s at {i}: {ratio} vs {}",
                alpha / total
            );
        }
    }
}

#[test]
fn closed_frames_extra_turns() {
    let n = 97;
    let r0 = run_closed(false, n, 0, false);
    let r1 = run_closed(false, n, 1, false);
    let rm = run_closed(false, n, -2, false);
    let s = cf_arclen(&r0.fr[0]);
    let total = s[n - 1];
    for i in 0..n {
        let t = cf_col(&r0.fr[1], i);
        for (r, k) in [(&r1, 1.0), (&rm, -2.0)] {
            let (c, sn) = cf_angle(cf_col(&r0.closed, i), cf_col(&r.closed, i), t);
            let want = TAU * k * s[i] / total;
            assert!((c - want.cos()).abs() < 1e-10, "cos at {i}, turns {k}");
            assert!((sn - want.sin()).abs() < 1e-10, "sin at {i}, turns {k}");
        }
    }
    // Whole turns still close the seam.
    for r in [&r1, &rm] {
        assert!(cf_dist(cf_col(&r.closed, n - 1), cf_col(&r.closed, 0)) < 1e-13);
    }
}

#[test]
fn closed_frames_circle_control() {
    // A planar circle has no holonomy: closing changes nothing.
    for n in [17usize, 64] {
        let r = run_closed(true, n, 0, false);
        assert!(cf_holonomy(&r).abs() < 1e-12, "circle holonomy {}", cf_holonomy(&r));
        for i in 0..n {
            let d = cf_dist(cf_col(&r.open, i), cf_col(&r.closed, i));
            assert!(d < 1e-12, "circle closed vs open {d:e} at {i}");
        }
    }
}

#[test]
fn closed_frames_orthonormal_and_consistent() {
    let n = 97;
    for circle in [false, true] {
        let r = run_closed(circle, n, 0, false);
        let [p, f, u, s] = &r.fr;
        for i in 0..n {
            let (fw, up, sd) = (cf_col(f, i), cf_col(u, i), cf_col(s, i));
            for (a, b) in [(fw, up), (fw, sd), (up, sd)] {
                assert!(cf_dot(a, b).abs() < 1e-12, "not orthogonal at {i}");
            }
            for v in [fw, up, sd] {
                assert!((cf_dot(v, v) - 1.0).abs() < 1e-12, "not unit at {i}");
            }
            let want = cf_cross(fw, up);
            assert!(cf_dist(sd, want) < 1e-12, "side != forward x up at {i}");
            // Same kernels, same vector type: identical up.
            for d in 0..3 {
                assert_eq!(u[d][i].to_bits(), r.closed[d][i].to_bits(), "up vs closed at {i}");
            }
            // Position and forward come from the curve itself.
            let x = r.xs[i];
            let want_p = if circle {
                [x.cos(), x.sin(), 0.0]
            } else {
                [
                    x.sin() + 2.0 * (2.0 * x).sin(),
                    x.cos() - 2.0 * (2.0 * x).cos(),
                    -(3.0 * x).sin(),
                ]
            };
            assert!(cf_dist(cf_col(p, i), want_p) < 1e-12, "position at {i}");
        }
    }
}

#[test]
fn closed_frames_wide_vs_one_lane() {
    for circle in [false, true] {
        for turns in [0, 1] {
            let n = 101;
            let a = run_closed(circle, n, turns, true);
            let b = run_closed(circle, n, turns, false);
            for d in 0..3 {
                for i in 0..n {
                    for (x, y, what) in [
                        (a.closed[d][i], b.closed[d][i], "closed up"),
                        (a.fr[2][d][i], b.fr[2][d][i], "frames up"),
                        (a.fr[3][d][i], b.fr[3][d][i], "frames side"),
                        (a.fr[1][d][i], b.fr[1][d][i], "forward"),
                    ] {
                        assert!((x - y).abs() < 1e-11, "{what} wide vs 1-lane at {i}: {x} vs {y}");
                    }
                }
            }
        }
    }
}

/// Scalar double-reflection step: `ra` at `(pa, ta)` carried to `(pb, tb)`.
fn cf_reflect(pa: [f64; 3], ta: [f64; 3], ra: [f64; 3], pb: [f64; 3], tb: [f64; 3]) -> [f64; 3] {
    let v1 = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
    let c1 = cf_dot(v1, v1);
    let rl: [f64; 3] = std::array::from_fn(|d| ra[d] - 2.0 / c1 * cf_dot(v1, ra) * v1[d]);
    let tl: [f64; 3] = std::array::from_fn(|d| ta[d] - 2.0 / c1 * cf_dot(v1, ta) * v1[d]);
    let v2: [f64; 3] = std::array::from_fn(|d| tb[d] - tl[d]);
    let c2 = cf_dot(v2, v2);
    std::array::from_fn(|d| rl[d] - 2.0 / c2 * cf_dot(v2, rl) * v2[d])
}

fn cf_rotate(v: [f64; 3], t: [f64; 3], theta: f64) -> [f64; 3] {
    let w = cf_cross(t, v);
    std::array::from_fn(|d| v[d] * theta.cos() + w[d] * theta.sin())
}

#[test]
fn closed_frames_without_repeated_sample() {
    // Spacing 2pi / 64 both here and in the repeated run with 65 samples.
    let n = 64;
    let xs: Vec<f64> = (0..n).map(|i| TAU * i as f64 / n as f64).collect();
    let (mut open, mut closed, mut fr) = (out3(n), out3(n), [out3(n), out3(n), out3(n), out3(n)]);
    rmf_closed_run::<S64>(false, &xs, 0, &mut open, &mut closed, &mut fr);
    let (p0, t0, pl, tl) = (
        cf_col(&fr[0], 0),
        cf_col(&fr[1], 0),
        cf_col(&fr[0], n - 1),
        cf_col(&fr[1], n - 1),
    );
    let chord = cf_dist(pl, p0);
    assert!(chord > 0.1, "closing chord should be real");
    let s = cf_arclen(&fr[0]);
    let total = s[n - 1] + chord;
    // Open frame carried across the closing step: its angle to the start up is
    // the closing angle.
    let carried = cf_reflect(pl, tl, cf_col(&open, n - 1), p0, t0);
    let (c, sn) = cf_angle(carried, cf_col(&open, 0), t0);
    let alpha = sn.atan2(c);
    // Repeated-sample reference, finer, same method (h^4: error ~5e-6 at this spacing).
    let hol = cf_holonomy(&run_closed(false, 257, 0, false));
    assert!((alpha - hol).abs() < 5e-5, "holonomy {alpha} vs repeated {hol}");
    // The last closed frame carried to sample 0 and given the closing chord's
    // share of the angle lands on the first frame.
    let carried = cf_reflect(pl, tl, cf_col(&closed, n - 1), p0, t0);
    let met = cf_rotate(carried, t0, alpha * chord / total);
    let err = cf_dist(met, cf_col(&closed, 0));
    assert!(err < 1e-12, "closing step does not meet: {err:e}");
    // 63 steps leave the last wide vector partly full: same frames as one lane.
    let (mut wo, mut wc, mut wf) = (out3(n), out3(n), [out3(n), out3(n), out3(n), out3(n)]);
    thermite::dispatch_dyn!(for<S> |xs: &[f64],
                                    wo: &mut Out3,
                                    wc: &mut Out3,
                                    wf: &mut [Out3; 4]| {
        rmf_closed_run::<f64xN>(false, xs, 0, wo, wc, wf);
    });
    for i in 0..n {
        let err = cf_dist(cf_col(&wc, i), cf_col(&closed, i));
        assert!(err < 1e-12, "wide closed frame {i}: {err:e}");
    }
}

#[thermite::dispatch(V, outline)]
fn rmf_bylength_run<V: SplineVector<Element = f64>>(
    sub: usize,
    n: usize,
    turns: i32,
    dist: &mut Vec<f64>,
    by: &mut [Out3; 4],
    reference: &mut [Out3; 4],
) {
    let curve = ClosedCurve { circle: false };
    let m = sub;
    let (mut sk, mut co) = (vec![0.0; m + 1], vec![0.0; 4 * m]);
    let total = arc_length::<V, 3>(&curve, sub, &mut sk, &mut co).value;
    let inv = Spline::<_, _, CubicHermite>::new(NonUniform::new(&sk), &co[..]);
    *dist = (0..n).map(|i| total * i as f64 / (n - 1) as f64).collect();
    let up = [0.3, 0.2, 1.0];
    let [p, f, u, s] = by;
    let [p0, p1, p2] = p;
    let [f0, f1, f2] = f;
    let [u0, u1, u2] = u;
    let [s0, s1, s2] = s;
    frames_by_length_closed::<V, _, _>(&curve,
        &inv,
        dist,
        up,
        turns,
        Frames {
            position: [p0, p1, p2],
            forward: [f0, f1, f2],
            up: [u0, u1, u2],
            side: [s0, s1, s2],
        },
    );
    let mut mapped = vec![0.0; n];
    inv.eval_slice::<V>(dist, &mut mapped);
    let [p, f, u, s] = reference;
    let [p0, p1, p2] = p;
    let [f0, f1, f2] = f;
    let [u0, u1, u2] = u;
    let [s0, s1, s2] = s;
    frames_closed::<V, _>(&curve,
        &mapped,
        up,
        turns,
        Frames {
            position: [p0, p1, p2],
            forward: [f0, f1, f2],
            up: [u0, u1, u2],
            side: [s0, s1, s2],
        },
    );
}

#[test]
fn closed_frames_by_length() {
    let n = 101;
    for turns in [0, 1] {
        let mut dist = Vec::new();
        let new4 = || [out3(n), out3(n), out3(n), out3(n)];
        let (mut by, mut reference) = (new4(), new4());
        thermite::dispatch_dyn!(for<S> |n: usize,
                                        turns: i32,
                                        dist: &mut Vec<f64>,
                                        by: &mut [Out3; 4],
                                        reference: &mut [Out3; 4]| {
            rmf_bylength_run::<f64xN>(64, n, turns, dist, by, reference);
        });
        for i in 0..n {
            for k in 0..4 {
                let (a, b) = (cf_col(&by[k], i), cf_col(&reference[k], i));
                assert!(
                    cf_dist(a, b) < 1e-9,
                    "by-length vs closed at {i}, array {k}, turns {turns}"
                );
            }
        }
        // The seam meets (the last distance is the whole loop).
        assert!(
            cf_dist(cf_col(&by[2], n - 1), cf_col(&by[2], 0)) < 1e-9,
            "by-length seam"
        );
        assert!(
            cf_dist(cf_col(&by[0], n - 1), cf_col(&by[0], 0)) < 1e-6,
            "loop closes in position"
        );
    }
}

// ---- closest point ----

/// Analytic curves with exact jets: 0 = tilted ellipse, 1 = helix `(2 cos, 2 sin, x / 2)`
/// over 2.5 turns (constant speed `sqrt(4.25)`), 2 = unit circle.
struct Probe {
    kind: u8,
}

impl Probe {
    fn segs(&self) -> usize {
        [4, 5, 3][self.kind as usize]
    }

    fn length(&self) -> f64 {
        if self.kind == 1 { 2.5 * TAU } else { TAU }
    }
}

impl Curve<3, f64> for Probe {
    fn segments(&self) -> usize {
        self.segs()
    }
}

impl<V: SplineVector<Element = f64>> CurveAt<V, 3, f64> for Probe {
    #[inline(always)]
    fn breakpoint(&self, i: V) -> V {
        i * V::splat(Probe::length(self) / self.segs() as f64)
    }

    #[inline(always)]
    fn eval(&self, x: V) -> Point<V, 3> {
        Point(self.derivatives(x)[0])
    }

    #[inline(always)]
    fn jet<const C: usize>(&self, x: V) -> Jet<V, 3, C> {
        Jet::from_derivatives(self.derivatives(x))
    }
}

impl Probe {
    /// Position, velocity and acceleration.
    #[inline(always)]
    fn derivatives<V: SplineVector<Element = f64>>(&self, x: V) -> [[V; 3]; 3] {
        let (s, c) = x.sin_cos();
        let (z, h, two, half, ell) = (V::ZERO, V::HALF, V::splat(2.0), V::splat(0.5), V::splat(1.5));
        let three = V::splat(3.0);
        match self.kind {
            0 => [
                [three * c, ell * s, half * c],
                [-(three * s), ell * c, -(half * s)],
                [-(three * c), -(ell * s), -(half * c)],
            ],
            1 => [[two * c, two * s, h * x], [-(two * s), two * c, h], [-(two * c), -(two * s), z]],
            _ => [[c, s, z], [-s, c, z], [-c, -s, z]],
        }
    }
}

const SPLINE: u8 = 255;

/// One curve under test: an analytic `Probe` or a fitted Catmull-Rom spline.
struct Subject {
    name: &'static str,
    kind: u8,
    k: Vec<f64>,
    c: Out3,
    per: usize,
}

fn subjects() -> Vec<Subject> {
    let (k, c) = fit_both_widths(&path_points(12), 1);
    let mut v = vec![Subject {
        name: "spline",
        kind: SPLINE,
        k,
        c,
        per: 48,
    }];
    for (name, kind) in [("ellipse", 0), ("helix", 1)] {
        v.push(Subject {
            name,
            kind,
            k: vec![],
            c: out3(0),
            per: 256,
        });
    }
    v
}

fn v3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

impl Subject {
    fn domain(&self) -> (f64, f64) {
        if self.kind == SPLINE {
            (self.k[0], *self.k.last().unwrap())
        } else {
            (0.0, Probe { kind: self.kind }.length())
        }
    }

    /// Position and velocity, scalar.
    fn jet1(&self, x: f64) -> ([f64; 3], [f64; 3]) {
        let ext = |v: S64| v.extract::<0>();
        if self.kind == SPLINE {
            let curve = SplineCurve::<_, _, CubicHermite, 3>::new(
                NonUniform::new(&self.k),
                [&self.c[0], &self.c[1], &self.c[2]],
            );
            let j = curve.jet::<2>(S64::splat(x));
            (j.position().0.map(ext), j.velocity().0.map(ext))
        } else {
            let j = Probe { kind: self.kind }.jet::<2>(S64::splat(x));
            (j.position().0.map(ext), j.velocity().0.map(ext))
        }
    }

    /// Brute force: dense sampling, then bisection on `(C - q) . C'` in the
    /// winning bracket. Returns (parameter, squared distance) per query.
    fn oracle(&self, q: &Out3) -> Vec<(f64, f64)> {
        let (lo, hi) = self.domain();
        let n = 20000;
        let at = |j: usize| lo + (hi - lo) * j as f64 / n as f64;
        let samples: Vec<[f64; 3]> = (0..=n).map(|j| self.jet1(at(j)).0).collect();
        let mut out = vec![];
        for i in 0..q[0].len() {
            let qi = [q[0][i], q[1][i], q[2][i]];
            let d2 = |p: [f64; 3]| dot3(v3(p, qi), v3(p, qi));
            let j = (0..=n)
                .min_by(|&a, &b| d2(samples[a]).total_cmp(&d2(samples[b])))
                .unwrap();
            let g = |x: f64| {
                let (p, v) = self.jet1(x);
                dot3(v3(p, qi), v)
            };
            let (mut a, mut b) = (at(j.saturating_sub(1)), at((j + 1).min(n)));
            let mut best = (at(j), d2(samples[j]));
            if g(a) <= 0.0 && g(b) >= 0.0 {
                for _ in 0..200 {
                    let m = 0.5 * (a + b);
                    if g(m) < 0.0 {
                        a = m;
                    } else {
                        b = m;
                    }
                }
                let m = 0.5 * (a + b);
                let dm = d2(self.jet1(m).0);
                if dm < best.1 {
                    best = (m, dm);
                }
            }
            out.push(best);
        }
        out
    }

    /// Queries: near the curve, far from it, and beyond both ends along the
    /// end tangents. The second vector tags them: 0 near, 1 far, 2 start, 3 end.
    fn queries(&self) -> (Out3, Vec<u8>) {
        let (lo, hi) = self.domain();
        let mut q = out3(0);
        let mut tag = vec![];
        let mut push = |p: [f64; 3], t: u8| {
            for d in 0..3 {
                q[d].push(p[d]);
            }
            tag.push(t);
        };
        let wob = |i: usize, s: f64| {
            let f = i as f64;
            [s * (f * 1.7).sin(), s * (f * 2.3).cos(), s * (f * 0.9 + 0.4).sin()]
        };
        for i in 0..24 {
            let x = lo + (hi - lo) * (i as f64 + 0.37) / 24.0;
            let p = self.jet1(x).0;
            let o = wob(i, 0.05);
            push([p[0] + o[0], p[1] + o[1], p[2] + o[2]], 0);
        }
        for i in 0..8 {
            let x = lo + (hi - lo) * (i as f64 + 0.5) / 8.0;
            let p = self.jet1(x).0;
            let o = wob(i + 5, 3.0 + i as f64);
            push([p[0] + o[0], p[1] + o[1], p[2] + o[2]], 1);
        }
        for (x, sign, t) in [(lo, -1.0, 2), (hi, 1.0, 3)] {
            let (p, v) = self.jet1(x);
            let len = dot3(v, v).sqrt();
            push([0, 1, 2].map(|d| p[d] + sign * 4.0 * v[d] / len), t);
        }
        (q, tag)
    }

    fn run(&self, q: &Out3, wide: bool) -> Baked {
        let segs = if self.kind == SPLINE {
            self.k.len() - 1
        } else {
            Probe { kind: self.kind }.segs()
        };
        let m = self.per * segs + 1;
        let mut out = Baked {
            xs: vec![f64::NAN; m],
            p: out3(m),
            x: vec![f64::NAN; q[0].len()],
            d2: vec![f64::NAN; q[0].len()],
        };
        if wide {
            let (kind, k, c, per) = (self.kind, &self.k[..], &self.c, self.per);
            thermite::dispatch_dyn!(
                for<S> |kind: u8, k: &[f64], c: &Out3, per: usize, q: &Out3, out: &mut Baked| {
                    closest_run::<f64xN>(kind, k, c, per, q, out);
                }
            );
        } else {
            closest_run::<S64>(self.kind, &self.k, &self.c, self.per, q, &mut out);
        }
        out
    }
}

struct Baked {
    xs: Vec<f64>,
    p: Out3,
    x: Vec<f64>,
    d2: Vec<f64>,
}

#[inline(always)]
fn closest_body<V: SplineVector<Element = f64>, C: CurveAt<V, 3, f64>>(curve: &C, per: usize, q: &Out3, o: &mut Baked) {
    let [px, py, pz] = &mut o.p;
    bake_polyline::<V, 3>(curve, per, &mut o.xs, [px, py, pz]);
    closest::<V, 3>(
        curve,
        &o.xs,
        [&o.p[0], &o.p[1], &o.p[2]],
        [&q[0], &q[1], &q[2]],
        &mut o.x,
        &mut o.d2,
    );
}

#[thermite::dispatch(V, outline)]
fn closest_run<V: SplineVector<Element = f64>>(kind: u8, k: &[f64], c: &Out3, per: usize, q: &Out3, o: &mut Baked) {
    if kind == SPLINE {
        let curve = SplineCurve::<_, _, CubicHermite, 3>::new(NonUniform::new(k), [&c[0], &c[1], &c[2]]);
        closest_body::<V, _>(&curve, per, q, o);
    } else {
        closest_body::<V, _>(&Probe { kind }, per, q, o);
    }
}

#[test]
fn bake_polyline_samples_the_curve() {
    for s in subjects() {
        let (q, _) = s.queries();
        let o = s.run(&q, true);
        let (lo, hi) = s.domain();
        let m = o.xs.len();
        assert_eq!(o.xs[0], lo, "{}", s.name);
        assert!((o.xs[m - 1] - hi).abs() < 1e-13 * hi.abs().max(1.0), "{}", s.name);
        for j in 0..m {
            if j > 0 {
                assert!(o.xs[j] > o.xs[j - 1], "{}: increasing", s.name);
            }
            let p = s.jet1(o.xs[j]).0;
            for d in 0..3 {
                assert!((o.p[d][j] - p[d]).abs() < 1e-12, "{} sample {j}", s.name);
            }
        }
    }
}

#[test]
fn closest_matches_brute_force() {
    // Parameter agreement is checked where the minimum is unique and
    // well conditioned (near queries, end queries), distances everywhere.
    for s in subjects() {
        let (q, tag) = s.queries();
        let want = s.oracle(&q);
        let o = s.run(&q, true);
        let (lo, hi) = s.domain();
        let (mut max_dx, mut max_dd) = (0.0f64, 0.0f64);
        for i in 0..tag.len() {
            let (wx, wd) = want[i];
            let dd = (o.d2[i] - wd).abs() / wd.max(1.0);
            max_dd = max_dd.max(dd);
            assert!(dd < 1e-12, "{} q{i} (tag {}): d2 {} vs {wd}", s.name, tag[i], o.d2[i]);
            assert!(
                o.x[i] >= lo && o.x[i] <= hi,
                "{} q{i}: x {} outside domain",
                s.name,
                o.x[i]
            );
            if tag[i] != 1 {
                let dx = (o.x[i] - wx).abs();
                max_dx = max_dx.max(dx);
                assert!(dx < 1e-7 * (hi - lo), "{} q{i}: x {} vs {wx}", s.name, o.x[i]);
            }
            // Where the true answer is an end (the wobbly spline can double back
            // so that a point past an end is closer to another part), it is exact.
            if wx == lo || wx == hi {
                assert_eq!(o.x[i], wx, "{} q{i}: end query", s.name);
            }
            if s.kind == 1 {
                // The open helix: ends beat everything past them.
                match tag[i] {
                    2 => assert_eq!(o.x[i], lo, "{} start query", s.name),
                    3 => assert_eq!(o.x[i], hi, "{} end query", s.name),
                    _ => {}
                }
            }
        }
        eprintln!("{}: max |dx| {max_dx:e}, max rel d2 {max_dd:e}", s.name);
    }
}

#[test]
fn closest_never_worse_and_orthogonal() {
    for s in subjects() {
        let (q, tag) = s.queries();
        let o = s.run(&q, true);
        let (lo, hi) = s.domain();
        let mut max_orth = 0.0f64;
        for i in 0..tag.len() {
            let qi = [q[0][i], q[1][i], q[2][i]];
            for j in 0..o.xs.len() {
                let e = v3([o.p[0][j], o.p[1][j], o.p[2][j]], qi);
                let d = dot3(e, e);
                assert!(
                    o.d2[i] <= d + 1e-12 * d.max(1.0),
                    "{} q{i}: worse than sample {j}",
                    s.name
                );
            }
            let (p, v) = s.jet1(o.x[i]);
            let e = v3(p, qi);
            let dist = dot3(e, e);
            assert!(
                (dist - o.d2[i]).abs() <= 1e-12 * dist.max(1.0),
                "{} q{i}: d2 matches x",
                s.name
            );
            if o.x[i] > lo + 1e-9 && o.x[i] < hi - 1e-9 {
                let speed = dot3(v, v).sqrt();
                let orth = dot3(e, v).abs() / (speed * dist.sqrt().max(1.0));
                max_orth = max_orth.max(orth);
                assert!(orth < 1e-9, "{} q{i}: orthogonality {orth:e}", s.name);
            }
        }
        eprintln!("{}: max orthogonality residual {max_orth:e}", s.name);
    }
}

#[test]
fn closest_query_tails_and_one_lane() {
    for s in subjects() {
        let (q, _) = s.queries();
        let full = s.run(&q, true);
        let one = s.run(&q, false);
        let scale = s.domain().1;
        for i in 0..q[0].len() {
            assert!(
                (full.x[i] - one.x[i]).abs() < 1e-9 * scale,
                "{} q{i}: x wide vs 1-lane",
                s.name
            );
            assert!(
                (full.d2[i] - one.d2[i]).abs() < 1e-12 * full.d2[i].max(1.0),
                "{} q{i}: d2 wide vs 1-lane",
                s.name
            );
        }
        // Every tail length up to twice any native width: same answers, bitwise.
        for nq in 0..=17 {
            let qn: Out3 = [0, 1, 2].map(|d| q[d][..nq].to_vec());
            let o = s.run(&qn, true);
            assert_eq!(o.x[..], full.x[..nq], "{} nq {nq}: x", s.name);
            assert_eq!(o.d2[..], full.d2[..nq], "{} nq {nq}: d2", s.name);
            let o1 = s.run(&qn, false);
            assert_eq!(o1.x[..], one.x[..nq], "{} nq {nq}: x 1-lane", s.name);
        }
    }
}

// Arc-length maps.

struct ArcOut {
    s: Vec<f64>,
    inv: Vec<f64>,
    xk: Vec<f64>,
    fw: Vec<f64>,
}

impl ArcOut {
    fn new(m: usize) -> Self {
        Self {
            s: vec![f64::NAN; m + 1],
            inv: vec![f64::NAN; 4 * m],
            xk: vec![f64::NAN; m + 1],
            fw: vec![f64::NAN; 4 * m],
        }
    }
}

/// Maps and the plain inverse-only build, to compare bitwise.
#[thermite::dispatch(V, outline)]
fn arc_maps_run<V: SplineVector<Element = f64>>(
    kind: u8,
    sub: usize,
    maps: &mut ArcOut,
    plain: &mut ArcOut,
) -> [f64; 2] {
    let curve = Probe { kind };
    let a = arc_length_maps::<V, _>(&curve, sub, &mut maps.s, &mut maps.inv, &mut maps.xk, &mut maps.fw).value;
    let b = arc_length::<V, _>(&curve, sub, &mut plain.s, &mut plain.inv).value;
    [a, b]
}

fn arc_maps(kind: u8, sub: usize) -> (ArcOut, f64) {
    let m = Probe { kind }.segs() * sub;
    let (mut maps, mut plain) = (ArcOut::new(m), ArcOut::new(m));
    let t = thermite::dispatch_dyn!(
        for<S> |kind: u8, sub: usize, maps: &mut ArcOut, plain: &mut ArcOut| -> [f64; 2] {
            arc_maps_run::<f64xN>(kind, sub, maps, plain)
        }
    );
    assert_eq!(t[0], t[1], "total length");
    assert_eq!(maps.s, plain.s, "s_knots bitwise");
    assert_eq!(maps.inv, plain.inv, "inverse bitwise");
    (maps, t[0])
}

fn hermite_at(knots: &[f64], c: &[f64], x: f64) -> f64 {
    Spline::<_, _, CubicHermite>::new(NonUniform::new(knots), c)
        .eval(S64::splat(x))
        .extract::<0>()
}

#[test]
fn arc_length_maps_constant_speed_exact() {
    // Helix: s = x sqrt(a^2 + b^2) exactly. Circle: s = x. Constant speed makes
    // both Hermite maps exact up to rounding at any subdivision count.
    for (kind, speed) in [(1u8, 4.25f64.sqrt()), (2, 1.0)] {
        let len = Probe { kind }.length();
        for sub in [1usize, 3, 8] {
            let (o, total) = arc_maps(kind, sub);
            assert!(
                (total - len * speed).abs() < 1e-13 * total,
                "kind {kind} sub {sub}: total {total}"
            );
            for i in 0..=200 {
                let x = len * i as f64 / 200.0;
                let s = hermite_at(&o.xk, &o.fw, x);
                assert!(
                    (s - x * speed).abs() < 1e-13 * total,
                    "kind {kind} sub {sub}: s({x}) = {s}"
                );
                let sq = total * i as f64 / 200.0;
                let xq = hermite_at(&o.s, &o.inv, sq);
                assert!(
                    (hermite_at(&o.xk, &o.fw, xq) - sq).abs() < 1e-13 * total,
                    "kind {kind} sub {sub}: fwd(inv({sq}))"
                );
            }
        }
    }
}

#[test]
fn arc_length_maps_fourth_order() {
    // Ellipse: forward map against a 512-per-segment reference map, whose own
    // error is below rounding scale. Errors are fourth order in the interval.
    // Measured at sub 2, 4, 8: forward 8.4e-3, 5.3e-4, 3.8e-5. fwd(inv(s))
    // 7.1e-3, 8.7e-4, 5.1e-5. Total length 7.6e-6, 6.6e-8, 4.0e-12.
    let (rf, rtotal) = arc_maps(0, 512);
    let mut prev: Option<f64> = None;
    for sub in [2usize, 4, 8] {
        let (o, total) = arc_maps(0, sub);
        let (mut ef, mut er) = (0.0f64, 0.0f64);
        for i in 0..=400 {
            let x = TAU * i as f64 / 400.0;
            ef = ef.max((hermite_at(&o.xk, &o.fw, x) - hermite_at(&rf.xk, &rf.fw, x)).abs());
            let s = rtotal * i as f64 / 400.0;
            er = er.max((hermite_at(&o.xk, &o.fw, hermite_at(&o.s, &o.inv, s)) - s).abs());
        }
        eprintln!(
            "ellipse sub {sub}: total err {:e}, forward err {ef:e}, fwd(inv(s)) err {er:e}",
            total - rtotal
        );
        if let Some(p) = prev {
            assert!(ef < p / 10.0, "forward error {ef:e} not fourth order after {p:e}");
        }
        prev = Some(ef);
        assert!(er < 1.0 / (sub as f64).powi(4), "fwd(inv(s)) error {er:e} at sub {sub}");
    }
}

// ---- roots and bounds ----

/// Everything the root queries return for one spline.
#[derive(Clone, Debug)]
struct Roots {
    solve: Vec<f64>,
    ext: Vec<f64>,
    bounds: (f64, f64),
    seg_lo: Vec<f64>,
    seg_hi: Vec<f64>,
}

/// Runtime knot tag, since `dispatch_dyn!` closures cannot name outer generics.
enum Kn {
    Uni { x0: f64, h: f64, n: usize },
    Per { x0: f64, h: f64, n: usize },
    Non(Vec<f64>),
    Seg(f64, f64),
}

impl Kn {
    fn domain(&self) -> (f64, f64) {
        match self {
            Kn::Uni { x0, h, n } | Kn::Per { x0, h, n } => (*x0, *x0 + *h * *n as f64),
            Kn::Non(k) => (k[0], *k.last().unwrap()),
            Kn::Seg(a, b) => (*a, *b),
        }
    }
    fn segments(&self) -> usize {
        match self {
            Kn::Uni { n, .. } | Kn::Per { n, .. } => *n,
            Kn::Non(k) => k.len() - 1,
            Kn::Seg(..) => 1,
        }
    }
}

/// Builds the spline for runtime `kind` (0 B-spline, 1 Catmull-Rom, 2 Monomial,
/// 3 Hermite) and `kn`, and evaluates `body` with it bound to `$s`.
macro_rules! on_spline {
    ($kind:expr, $kn:expr, $c:expr, $s:ident => $body:expr) => {{
        macro_rules! by_basis {
            ($knots:expr) => {
                match $kind {
                    0 => {
                        let $s = Spline::<_, _, CubicBSpline>::new($knots, $c);
                        $body
                    }
                    1 => {
                        let $s = Spline::<_, _, CatmullRom>::new($knots, $c);
                        $body
                    }
                    2 => {
                        let $s = Spline::<_, _, Monomial>::new($knots, $c);
                        $body
                    }
                    _ => {
                        let $s = Spline::<_, _, CubicHermite>::new($knots, $c);
                        $body
                    }
                }
            };
        }
        match $kn {
            Kn::Uni { x0, h, n } => by_basis!(Uniform::new(*x0, *h, *n)),
            Kn::Per { x0, h, n } => by_basis!(Periodic::new(Uniform::new(*x0, *h, *n))),
            Kn::Non(k) => by_basis!(NonUniform::new(&k[..])),
            Kn::Seg(a, b) => by_basis!(Segment::new(*a, *b)),
        }
    }};
}

#[inline(always)]
fn query<V: SplineVector<Element = f64>, K: Knots<f64>, B: Basis + convert::ToMonomial>(
    s: &Spline<'_, f64, K, B>,
    y: f64,
    tol: f64,
) -> Roots {
    let mut out = vec![f64::NAN; 256];
    let n = s.solve_tol::<V>(y, tol, &mut out);
    assert!(n <= out.len());
    out.truncate(n);
    let mut ext = vec![f64::NAN; 256];
    let n = s.extrema::<V>(&mut ext);
    assert!(n <= ext.len());
    ext.truncate(n);
    let segs = s.knots().segments();
    let (mut seg_lo, mut seg_hi) = (vec![f64::NAN; segs], vec![f64::NAN; segs]);
    let sb = s.segment_bounds::<V>(&mut seg_lo, &mut seg_hi);
    let bounds = s.bounds::<V>();
    assert_eq!(bounds, sb, "bounds vs segment_bounds overall");
    Roots {
        solve: out,
        ext,
        bounds,
        seg_lo,
        seg_hi,
    }
}

#[thermite::dispatch(V, outline)]
fn run_kind<V: SplineVector<Element = f64>>(kind: u8, kn: &Kn, c: &[f64], y: f64, tol: f64) -> Roots {
    on_spline!(kind, kn, c, s => query::<V, _, _>(&s, y, tol))
}

fn same_list(got: &[f64], want: &[f64], tol: f64, what: &str) {
    same_any(got, want, tol, what);
    for p in got.windows(2) {
        assert!(p[0] <= p[1], "{what}: not increasing: {got:?}");
    }
}

fn same_any(got: &[f64], want: &[f64], tol: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: counts, got {got:?}, want {want:?}");
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() <= tol, "{what}: got {got:?}, want {want:?}");
    }
}

/// Native width vs 1-lane: same counts, values to rounding. Returns the wide result.
fn both(kind: u8, kn: &Kn, c: &[f64], y: f64, tol: f64) -> Roots {
    let wide = thermite::dispatch_dyn!(for<S> |kind: u8, kn: &Kn, c: &[f64], y: f64, tol: f64| -> Roots {
        run_kind::<f64xN>(kind, kn, c, y, tol)
    });
    let one = run_kind::<S64>(kind, kn, c, y, tol);
    same_list(&wide.solve, &one.solve, 1e-9, "wide vs 1-lane solve");
    same_list(&wide.ext, &one.ext, 1e-9, "wide vs 1-lane extrema");
    same_any(&wide.seg_lo, &one.seg_lo, 1e-9, "wide vs 1-lane seg lo");
    same_any(&wide.seg_hi, &one.seg_hi, 1e-9, "wide vs 1-lane seg hi");
    assert!((wide.bounds.0 - one.bounds.0).abs() <= 1e-9 && (wide.bounds.1 - one.bounds.1).abs() <= 1e-9);
    wide
}

fn lcg(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        })
        .collect()
}

/// Scalar oracle: dense sign scan plus bisection on `f(x) - y`. A zero sample
/// counts once. With `include_end` false, roots at or past `hi` are dropped.
fn scan_roots(f: &dyn Fn(f64) -> f64, lo: f64, hi: f64, samples: usize, y: f64, include_end: bool) -> Vec<f64> {
    let dx = (hi - lo) / samples as f64;
    let xs: Vec<f64> = (0..=samples)
        .map(|i| if i == samples { hi } else { lo + dx * i as f64 })
        .collect();
    let g: Vec<f64> = xs.iter().map(|&x| f(x) - y).collect();
    let mut out = Vec::new();
    for i in 0..=samples {
        if g[i] == 0.0 {
            out.push(xs[i]);
        } else if i > 0 && g[i - 1] != 0.0 && (g[i - 1] < 0.0) != (g[i] < 0.0) {
            let (mut a, mut b) = (xs[i - 1], xs[i]);
            let neg_a = g[i - 1] < 0.0;
            for _ in 0..200 {
                let m = 0.5 * (a + b);
                if m == a || m == b {
                    break;
                }
                if (f(m) - y < 0.0) == neg_a {
                    a = m;
                } else {
                    b = m;
                }
            }
            out.push(0.5 * (a + b));
        }
    }
    if !include_end {
        out.retain(|&x| x < hi);
    }
    out
}

/// `(f, f')` at `x` by the 1-lane evaluator.
fn rt_eval(kind: u8, kn: &Kn, c: &[f64], x: f64) -> (f64, f64) {
    on_spline!(kind, kn, c, s => {
        let (v, d) = s.eval_d(S64::splat(x));
        (v.extract::<0>(), d.extract::<0>())
    })
}

/// Hermite data `[f(a), h f'(a), f(b), h f'(b)]` per segment.
fn hermite_of(k: &[f64], f: impl Fn(f64) -> (f64, f64, f64, f64)) -> Vec<f64> {
    let mut c = Vec::new();
    for w in k.windows(2) {
        let h = w[1] - w[0];
        c.extend([f(w[0]).0, h * f(w[0]).1, f(w[1]).0, h * f(w[1]).1]);
    }
    c
}

fn data_for(kind: u8, k: &[f64], f: impl Fn(f64) -> (f64, f64, f64, f64)) -> Vec<f64> {
    if kind == 2 { taylor(k, f) } else { hermite_of(k, f) }
}

/// `(x + 3/2)(x - 1/2)(x - 3) = x^3 - 2x^2 - 15/4 x + 9/4`, all dyadic so the
/// per-segment forms are exact. Roots sit on the domain start, an interior
/// knot and the domain end.
fn poly_a(x: f64) -> (f64, f64, f64, f64) {
    (
        ((x - 2.0) * x - 3.75) * x + 2.25,
        (3.0 * x - 4.0) * x - 3.75,
        6.0 * x - 4.0,
        6.0,
    )
}

#[test]
fn roots_cubic_known_roots() {
    let k = vec![-1.5, -0.25, 0.5, 1.25, 2.0, 3.0];
    let kn = Kn::Non(k.clone());
    for kind in [2u8, 3] {
        let c = data_for(kind, &k, poly_a);
        let r = both(kind, &kn, &c, 0.0, 0.0);
        // Start, interior knot (once), end.
        same_list(&r.solve, &[-1.5, 0.5, 3.0], 1e-12, "roots of poly_a");
        // p(x) = p(x1) leaves (x - x1)(x^2 + (x1 - 2) x + x1^2 - 2 x1 - 15/4).
        for x1 in [-0.5, 1.5, 0.0, 2.5, -1.0, 1.0] {
            let y = poly_a(x1).0;
            let (b, cc) = (x1 - 2.0, x1 * x1 - 2.0 * x1 - 3.75);
            let disc = b * b - 4.0 * cc;
            assert!(disc > 1.0);
            let mut want = vec![x1];
            for s in [-1.0, 1.0] {
                let x = (-b + s * disc.sqrt()) / 2.0;
                if (-1.5..=3.0).contains(&x) {
                    want.push(x);
                }
            }
            want.sort_by(f64::total_cmp);
            let r = both(kind, &kn, &c, y, 0.0);
            same_list(&r.solve, &want, 1e-11, &format!("kind {kind} y = p({x1})"));
        }
        for y in [100.0, -100.0] {
            assert!(both(kind, &kn, &c, y, 0.0).solve.is_empty());
        }
        // Extrema: p' = 3x^2 - 4x - 15/4.
        let s61 = 61f64.sqrt();
        let want = [(4.0 - s61) / 6.0, (4.0 + s61) / 6.0];
        let r = both(kind, &kn, &c, 0.0, 0.0);
        same_list(&r.ext, &want, 1e-12, "extrema of poly_a");
        // Bounds: both ends are 0, the local max / min are interior.
        let (lo, hi) = (poly_a(want[1]).0, poly_a(want[0]).0);
        assert!(
            (r.bounds.0 - lo).abs() <= 1e-12 && (r.bounds.1 - hi).abs() <= 1e-12,
            "{:?} vs {lo} {hi}",
            r.bounds
        );
        // Segment 1 is [-1/4, 1/2], where p' < 0: monotone.
        assert!((r.seg_hi[1] - poly_a(-0.25).0).abs() <= 1e-12);
        assert!((r.seg_lo[1] - poly_a(0.5).0).abs() <= 1e-12);
    }
}

#[test]
fn roots_double_root_needs_tol() {
    // (x - 3/4)^2 (x - 2): a touching root inside a segment, a crossing on a knot.
    let f = |x: f64| {
        (
            ((x - 3.5) * x + 3.5625) * x - 1.125,
            (3.0 * x - 7.0) * x + 3.5625,
            6.0 * x - 7.0,
            6.0,
        )
    };
    let k = vec![0.0, 0.5, 1.25, 2.0, 3.0];
    let kn = Kn::Non(k.clone());
    for kind in [2u8, 3] {
        let c = data_for(kind, &k, f);
        // Plain solve: the touch is found or missed depending on rounding, never
        // reported away from the double root. The crossing is exact and once.
        let r = run_kind::<S64>(kind, &kn, &c, 0.0, 0.0);
        assert_eq!(r.solve.iter().filter(|&&x| x == 2.0).count(), 1, "{:?}", r.solve);
        for &x in &r.solve {
            assert!((x - 0.75).abs() < 1e-6 || x == 2.0, "stray root {x}");
        }
        let r = both(kind, &kn, &c, 0.0, 1e-9);
        same_list(&r.solve, &[0.75, 2.0], 1e-9, "solve_tol double root");
        // p' = 3 (x - 3/4)(x - 19/12).
        same_list(&r.ext, &[0.75, 19.0 / 12.0], 1e-12, "double root extrema");
    }
}

#[test]
fn roots_and_extrema_on_knots_reported_once() {
    // x^3 - 3x: extrema at -1 and 1 (both knots), roots 0 and +-sqrt(3).
    let f = |x: f64| (x * x * x - 3.0 * x, 3.0 * x * x - 3.0, 6.0 * x, 6.0);
    let k = vec![-2.0, -1.0, 0.5, 1.0, 2.0];
    let kn = Kn::Non(k.clone());
    for kind in [2u8, 3] {
        let c = data_for(kind, &k, f);
        let r = both(kind, &kn, &c, 0.0, 0.0);
        let s3 = 3f64.sqrt();
        same_list(&r.solve, &[-s3, 0.0, s3], 1e-12, "roots");
        same_list(&r.ext, &[-1.0, 1.0], 1e-12, "extrema on knots");
        assert_eq!(r.bounds, (-2.0, 2.0));
        same_any(&r.seg_lo, &[-2.0, -1.375, -2.0, -2.0], 1e-12, "seg lo");
        same_any(&r.seg_hi, &[2.0, 2.0, -1.375, 2.0], 1e-12, "seg hi");
        // y = 2 touches the maximum at -1 and meets the end: p(2) = 2.
        let r = both(kind, &kn, &c, 2.0, 1e-9);
        same_list(&r.solve, &[-1.0, 2.0], 1e-9, "y = 2 with tol");
        // y = -2 is the minimum at 1 and the start value p(-2).
        let r = both(kind, &kn, &c, -2.0, 1e-9);
        same_list(&r.solve, &[-2.0, 1.0], 1e-9, "y = -2 with tol");
    }
}

#[test]
fn extrema_judge_knots_from_both_sides() {
    let mut out = [f64::NAN; 4];
    // Smooth steps 0 -> 1 -> 2: every knot slope is 0, and the spline is monotone.
    let steps = [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 2.0, 0.0];
    let s = Spline::<_, _, CubicHermite>::new(Uniform::new(0.0, 1.0, 2), &steps);
    assert_eq!(s.extrema::<S64>(&mut out), 0);
    // |x|: the minimum is a corner.
    let vee = [1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    let s = Spline::<_, _, Monomial>::new(Uniform::new(-1.0, 1.0, 2), &vee);
    assert_eq!(s.extrema::<S64>(&mut out), 1);
    assert_eq!(out[0], 0.0);
}

#[test]
fn solve_at_a_rounded_sample_reports_once() {
    // Increasing Catmull-Rom data: y at the interior samples has one solution each.
    let c = [0.8, 1.7, 3.2, 7.2, 9.7];
    let s = Spline::<_, _, CatmullRom>::new(Uniform::new(0.0, 1.0, 2), &c);
    let mut out = [f64::NAN; 4];
    assert_eq!(s.solve::<S64>(3.2, &mut out), 1);
    assert!((out[0] - 1.0).abs() <= 1e-12);
}

#[test]
fn last_knot_is_inside_the_domain() {
    let seg = Segment::new(0.2, 0.9);
    assert_eq!(seg.domain(), (0.2, 0.9));
    assert_eq!(seg.knot_at(S64::splat(1.0)).extract::<0>(), 0.9);
    let uni = Uniform::new(0.1, 0.1, 5);
    assert_eq!(uni.knot_at(S64::splat(5.0)).extract::<0>(), uni.domain().1);
}

/// Dyadic data whose first, last and one interior value are 0.
#[test]
fn roots_at_catmull_rom_data_zeros() {
    let n = 6;
    let d = [0.0, 1.0, 0.5, 0.0, -1.0, -0.5, 0.0];
    let mut c = vec![2.0 * d[0] - d[1]];
    c.extend(d);
    c.push(2.0 * d[6] - d[5]);
    let kn = Kn::Uni { x0: 0.0, h: 1.0, n };
    let r = both(1, &kn, &c, 0.0, 0.0);
    // CR interpolates: f(0) = f(3) = f(6) = 0. Start, shared knot once, end.
    assert_eq!(r.solve[0], 0.0);
    assert_eq!(r.solve.last().copied(), Some(6.0));
    assert_eq!(r.solve.iter().filter(|&&x| x == 3.0).count(), 1, "{:?}", r.solve);
    let want = scan_roots(&|x| rt_eval(1, &kn, &c, x).0, 0.0, 6.0, 6 * 256, 0.0, true);
    same_list(&r.solve, &want, 1e-9, "dyadic CR roots vs scan");
}

fn check_vs_scan(kind: u8, kn: &Kn, c: &[f64], ys: &[f64], what: &str) {
    let (lo, hi) = kn.domain();
    let segs = kn.segments();
    let samples = segs * 256;
    for &y in ys {
        let r = both(kind, kn, c, y, 0.0);
        let want = scan_roots(&|x| rt_eval(kind, kn, c, x).0, lo, hi, samples, y, true);
        same_list(&r.solve, &want, 1e-9, &format!("{what} y = {y}"));
    }
    let r = both(kind, kn, c, 0.0, 0.0);
    let want = scan_roots(&|x| rt_eval(kind, kn, c, x).1, lo, hi, samples, 0.0, false);
    same_list(&r.ext, &want, 1e-9, &format!("{what} extrema"));
    // Bounds vs dense samples: never below a sample, within the sampling error.
    let (mut smin, mut smax) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut seg_min = vec![f64::INFINITY; segs];
    let mut seg_max = vec![f64::NEG_INFINITY; segs];
    let per = 512;
    let knots: Vec<f64> = match kn {
        Kn::Uni { x0, h, n } | Kn::Per { x0, h, n } => (0..=*n).map(|j| x0 + h * j as f64).collect(),
        Kn::Non(k) => k.clone(),
        Kn::Seg(a, b) => vec![*a, *b],
    };
    for s in 0..segs {
        let (ka, kb) = (knots[s], knots[s + 1]);
        for i in 0..=per {
            let x = if i == per {
                kb
            } else {
                ka + (kb - ka) * i as f64 / per as f64
            };
            let v = rt_eval(kind, kn, c, x).0;
            smin = smin.min(v);
            smax = smax.max(v);
            seg_min[s] = seg_min[s].min(v);
            seg_max[s] = seg_max[s].max(v);
        }
    }
    // Sampling error is f'' dx^2 / 8 with dx = h / per and |f''| <= ~36 / h^2 for
    // unit-amplitude data, so it is at most ~5 / per^2 independent of h.
    let slack = 8.0 / (per * per) as f64;
    let eps = 1e-12;
    assert!(
        r.bounds.1 >= smax - eps && r.bounds.1 <= smax + slack,
        "{what} max {} vs {smax}",
        r.bounds.1
    );
    assert!(
        r.bounds.0 <= smin + eps && r.bounds.0 >= smin - slack,
        "{what} min {} vs {smin}",
        r.bounds.0
    );
    for s in 0..segs {
        assert!(
            r.seg_hi[s] >= seg_max[s] - eps && r.seg_hi[s] <= seg_max[s] + slack,
            "{what} seg {s} hi"
        );
        assert!(
            r.seg_lo[s] <= seg_min[s] + eps && r.seg_lo[s] >= seg_min[s] - slack,
            "{what} seg {s} lo"
        );
    }
    let init = (f64::INFINITY, f64::NEG_INFINITY);
    let (mn, mx) = r
        .seg_lo
        .iter()
        .zip(&r.seg_hi)
        .fold(init, |a, (l, h)| (a.0.min(*l), a.1.max(*h)));
    assert_eq!((mn, mx), r.bounds, "overall bounds are the segment extremes");
}

#[test]
fn roots_uniform_match_scan_oracle() {
    // Segment counts around and across lane widths, including a single one.
    let cases = [
        (1usize, 1u8),
        (2, 0),
        (3, 1),
        (5, 0),
        (7, 1),
        (8, 0),
        (9, 1),
        (13, 0),
        (16, 1),
        (17, 0),
        (31, 1),
    ];
    for (seg, kind) in cases {
        let c = lcg(seg + 3, 11 + seg as u64);
        let kn = Kn::Uni {
            x0: -2.0,
            h: 0.5,
            n: seg,
        };
        check_vs_scan(
            kind,
            &kn,
            &c,
            &[0.0, 0.3, -0.4],
            &format!("uniform kind {kind} n {seg}"),
        );
    }
}

/// Random C1 per-segment data on knots `k`: shared values and slopes, in the
/// Hermite layout (kind 3) or its Taylor form (kind 2).
fn continuous(kind: u8, k: &[f64], seed: u64) -> Vec<f64> {
    let n = k.len();
    let (f, d) = (lcg(n, seed), lcg(n, seed + 100));
    let mut c = Vec::new();
    for j in 0..n - 1 {
        let h = k[j + 1] - k[j];
        let (f0, f1, m0, m1) = (f[j], f[j + 1], 2.0 * h * d[j], 2.0 * h * d[j + 1]);
        if kind == 3 {
            c.extend([f0, m0, f1, m1]);
        } else {
            c.extend([f0, m0, 3.0 * (f1 - f0) - 2.0 * m0 - m1, 2.0 * (f0 - f1) + m0 + m1]);
        }
    }
    c
}

#[test]
fn roots_per_segment_random_match_scan_oracle() {
    let kv: Vec<f64> = (0..=13).map(|j| -3.0 + (j * j) as f64 / 20.0).collect();
    for kind in [2u8, 3] {
        let c = continuous(kind, &kv, 5 + kind as u64);
        check_vs_scan(
            kind,
            &Kn::Non(kv.clone()),
            &c,
            &[0.0, 0.5, -0.7],
            &format!("non-uniform kind {kind}"),
        );
        // Fewer segments than lanes.
        let c = continuous(kind, &kv[..4], 9);
        check_vs_scan(kind, &Kn::Non(kv[..4].to_vec()), &c, &[0.0, 0.2], "3 segments");
        let c = continuous(kind, &[-1.0, 2.5], 3);
        check_vs_scan(kind, &Kn::Seg(-1.0, 2.5), &c, &[0.0, 0.1, -0.2], "one segment");
    }
}

#[test]
fn roots_truncated_output_keeps_count_and_prefix() {
    let n = 13;
    let c = lcg(n + 3, 21);
    let kn = Kn::Uni { x0: 0.0, h: 1.0, n };
    // Several lanes' worth of roots and extrema.
    let full = run_kind::<S64>(1, &kn, &c, 0.0, 0.0);
    assert!(
        full.solve.len() >= 5 && full.ext.len() >= 5,
        "{} {}",
        full.solve.len(),
        full.ext.len()
    );
    let s = Spline::<_, _, CatmullRom>::new(Uniform::new(0.0, 1.0, n), &c);
    for len in 0..=full.solve.len() + 2 {
        let mut out = vec![-99.0; len];
        let total = s.solve::<S64>(0.0, &mut out);
        assert_eq!(total, full.solve.len(), "solve count at out.len() {len}");
        let m = len.min(total);
        assert_eq!(&out[..m], &full.solve[..m]);
        assert!(out[m..].iter().all(|&v| v == -99.0), "past the count untouched");
        let mut out = vec![-99.0; len];
        assert_eq!(s.roots::<S64>(&mut out), total);
        let mut out = vec![-99.0; len];
        let total = s.extrema::<S64>(&mut out);
        assert_eq!(total, full.ext.len());
        let m = len.min(total);
        assert_eq!(&out[..m], &full.ext[..m]);
        assert!(out[m..].iter().all(|&v| v == -99.0));
    }
    let (solve, ext) = (full.solve.clone(), full.ext.clone());
    thermite::dispatch_dyn!(for<S> |c: &[f64], solve: &Vec<f64>, ext: &Vec<f64>| {
        truncated_wide::<f64xN>(c, solve, ext);
    });
}

#[thermite::dispatch(V, outline)]
fn truncated_wide<V: SplineVector<Element = f64>>(c: &[f64], solve: &[f64], ext: &[f64]) {
    let s = Spline::<_, _, CatmullRom>::new(Uniform::new(0.0, 1.0, 13), c);
    for len in 0..=solve.len() + 1 {
        let mut out = vec![-99.0; len];
        assert_eq!(s.solve::<V>(0.0, &mut out), solve.len());
        let m = len.min(solve.len());
        for q in 0..m {
            assert!((out[q] - solve[q]).abs() <= 1e-9);
        }
        assert!(out[m..].iter().all(|&v| v == -99.0));
        let mut out = vec![-99.0; len];
        assert_eq!(s.extrema::<V>(&mut out), ext.len());
        let m = len.min(ext.len());
        for q in 0..m {
            assert!((out[q] - ext[q]).abs() <= 1e-9);
        }
        assert!(out[m..].iter().all(|&v| v == -99.0));
    }
}

#[test]
fn roots_periodic_one_period_no_duplicate() {
    let n = 8;
    // Dyadic data with f(0) = 0 (start of period) and f(3) = 0 (a knot).
    let d = [0.0, 1.0, 0.5, 0.0, -1.0, -0.5, 0.75, -0.25];
    let mut c = vec![d[n - 1]];
    c.extend(d);
    c.push(d[0]);
    c.push(d[1]);
    let kn = Kn::Per { x0: 0.0, h: 1.0, n };
    for (x, v) in [(0.0, d[0]), (1.0, d[1]), (5.0, d[5]), (8.0, d[0]), (9.0, d[1])] {
        assert_eq!(rt_eval(1, &kn, &c, x).0, v, "periodic layout at {x}");
    }
    let r = both(1, &kn, &c, 0.0, 0.0);
    let want = scan_roots(&|x| rt_eval(1, &kn, &c, x).0, 0.0, 8.0, 8 * 256, 0.0, false);
    same_list(&r.solve, &want, 1e-9, "periodic roots over [0, 8)");
    assert_eq!(r.solve[0], 0.0);
    assert!(r.solve.iter().all(|&x| (0.0..8.0).contains(&x)), "{:?}", r.solve);
    assert_eq!(r.solve.iter().filter(|&&x| x == 3.0).count(), 1);
    // Random periodic B-spline and Catmull-Rom against the oracle.
    for (kind, seg) in [(1u8, 7usize), (0, 11)] {
        let d = lcg(seg, 40 + seg as u64);
        let mut c = vec![d[seg - 1]];
        c.extend(&d);
        c.push(d[0]);
        c.push(d[1]);
        let kn = Kn::Per {
            x0: 0.0,
            h: 0.5,
            n: seg,
        };
        let hi = 0.5 * seg as f64;
        let r = both(kind, &kn, &c, 0.1, 0.0);
        let want = scan_roots(&|x| rt_eval(kind, &kn, &c, x).0, 0.0, hi, seg * 256, 0.1, false);
        same_list(&r.solve, &want, 1e-9, &format!("periodic kind {kind}"));
    }
}

#[thermite::dispatch(V, outline)]
fn roots_f32<V: SplineVector<Element = f32>>(kind: u8, d32: &[f32], seg: usize) -> (Vec<f32>, Vec<f32>, (f32, f32)) {
    let k = Uniform::new(-2.0f32, 0.5f32, seg);
    let mut a = vec![0f32; 256];
    let mut b = vec![0f32; 256];
    let (n, m, bd) = if kind == 1 {
        let s = Spline::<_, _, CatmullRom>::new(k, d32);
        (s.solve::<V>(0.0, &mut a), s.extrema::<V>(&mut b), s.bounds::<V>())
    } else {
        let s = Spline::<_, _, CubicBSpline>::new(k, d32);
        (s.solve::<V>(0.0, &mut a), s.extrema::<V>(&mut b), s.bounds::<V>())
    };
    a.truncate(n);
    b.truncate(m);
    (a, b, bd)
}

#[test]
fn roots_f32_agrees_with_f64() {
    for (kind, seg) in [(1u8, 13usize), (0, 5), (1, 1)] {
        let d = lcg(seg + 3, 60 + seg as u64);
        let want = both(
            kind,
            &Kn::Uni {
                x0: -2.0,
                h: 0.5,
                n: seg,
            },
            &d,
            0.0,
            0.0,
        );
        let d32: Vec<f32> = d.iter().map(|&v| v as f32).collect();
        let (solve, ext, bounds) = thermite::dispatch_dyn!(for<S> |kind: u8,
                                                                   d32: &[f32],
                                                                   seg: usize|
                -> (Vec<f32>, Vec<f32>, (f32, f32)) {
            roots_f32::<f32xN>(kind, d32, seg)
        });
        let w: Vec<f64> = solve.iter().map(|&v| v as f64).collect();
        same_list(&w, &want.solve, 1e-3, "f32 roots");
        let w: Vec<f64> = ext.iter().map(|&v| v as f64).collect();
        same_list(&w, &want.ext, 1e-3, "f32 extrema");
        assert!((bounds.0 as f64 - want.bounds.0).abs() <= 1e-5 && (bounds.1 as f64 - want.bounds.1).abs() <= 1e-5);
    }
}

// ---- least squares ----

use thermite_splines::lsq::{self, FitError};

/// One least-squares call, any vector type. The kernels inside are dispatched.
#[allow(clippy::too_many_arguments)]
#[thermite::dispatch(V, outline)]
fn lsq_call<V: SplineVector<Element = f64>>(
    x: &[f64],
    ys: &[f64],
    stride: usize,
    sets: usize,
    w: Option<&[f64]>,
    breaks: &[f64],
    out: &mut [f64],
) -> Result<f64, FitError> {
    lsq::lsq::<V>(x, ys, stride, sets, w, breaks, out)
}

/// Wide fit at `stride` (a multiple of every native lane count, so 16) and
/// 1-lane fit at the same stride. Checks they agree to rounding and returns
/// the wide coefficients and residual.
fn lsq_both(
    x: &[f64],
    ys: &[f64],
    stride: usize,
    sets: usize,
    w: Option<&[f64]>,
    breaks: &[f64],
) -> Result<(Vec<f64>, f64), FitError> {
    let rows = lsq::lsq_rows(breaks.len() - 1);
    let mut wide = vec![f64::NAN; rows * stride];
    let mut one = vec![f64::NAN; rows * stride];
    let rw = thermite::dispatch_dyn!(for<S> |x: &[f64],
                                             ys: &[f64],
                                             stride: usize,
                                             sets: usize,
                                             w: Option<&[f64]>,
                                             breaks: &[f64],
                                             wide: &mut [f64]|
            -> Result<f64, FitError> {
        lsq_call::<f64xN>(x, ys, stride, sets, w, breaks, wide)
    });
    let r1 = lsq_call::<S64>(x, ys, stride, sets, w, breaks, &mut one);
    assert_eq!(rw.is_ok(), r1.is_ok());
    let rw = rw?;
    let r1 = r1?;
    let scale = wide
        .iter()
        .filter(|v| v.is_finite())
        .fold(1.0f64, |a, &v| a.max(v.abs()));
    for (i, (&a, &b)) in wide.iter().zip(&one).enumerate() {
        if a.is_nan() || b.is_nan() {
            assert!(a.is_nan() && b.is_nan(), "nan mismatch at {i}");
        } else {
            assert!((a - b).abs() <= 1e-11 * scale, "wide vs 1-lane at {i}: {a} vs {b}");
        }
    }
    assert!((rw - r1).abs() <= 1e-9 * r1.abs() + 1e-18, "residual {rw} vs {r1}");
    Ok((wide, rw))
}

/// Evaluate data set `s` of fitted rows at `x`.
fn lsq_eval(breaks: &[f64], out: &[f64], stride: usize, s: usize, x: f64) -> f64 {
    let col = column(out, stride, s);
    Spline::<_, _, Monomial>::new(NonUniform::new(breaks), &col)
        .eval(S64::splat(x))
        .extract::<0>()
}

const LSQ_BREAKS: [f64; 7] = [0.0, 0.7, 1.1, 2.5, 3.0, 4.6, 5.0];

/// Sorted samples over `[0, 5]` including both ends, denser at the left.
fn lsq_xs(m: usize) -> Vec<f64> {
    (0..m).map(|j| 5.0 * (j as f64 / (m - 1) as f64).powf(1.3)).collect()
}

fn lsq_weights(m: usize) -> Vec<f64> {
    (0..m).map(|j| 0.4 + (j % 5) as f64 * 0.7).collect()
}

fn lsq_dense() -> Vec<f64> {
    (0..=250).map(|p| p as f64 * 0.02).collect()
}

fn trunc3(x: f64, b: f64) -> f64 {
    if x > b { (x - b).powi(3) } else { 0.0 }
}

#[test]
fn lsq_reproduces_cubic_polynomial() {
    let p = |x: f64| 0.3 - 1.2 * x + 0.5 * x * x + 0.07 * x * x * x;
    let xs = lsq_xs(50);
    let (stride, sets) = (16, 4);
    let ys = rows(&xs, stride, sets, p);
    for w in [None, Some(lsq_weights(50))] {
        let (out, res) = lsq_both(&xs, &ys, stride, sets, w.as_deref(), &LSQ_BREAKS).unwrap();
        assert!(res.abs() < 1e-20, "residual {res}");
        for s in 0..sets {
            for x in lsq_dense() {
                let (got, want) = (lsq_eval(&LSQ_BREAKS, &out, stride, s, x), p(x) + s as f64);
                assert!(
                    (got - want).abs() <= 1e-11 * want.abs().max(1.0),
                    "x={x}: {got} vs {want}"
                );
            }
        }
    }
}

#[test]
fn lsq_reproduces_c2_spline_on_same_breaks() {
    // Cubic plus truncated powers at interior breaks is a C2 spline on them.
    let f = |x: f64| {
        0.5 + 0.8 * x - 0.3 * x * x + 0.05 * x * x * x + 1.7 * trunc3(x, 1.1) - 2.3 * trunc3(x, 3.0)
            + 0.9 * trunc3(x, 0.7)
    };
    let xs = lsq_xs(60);
    let (stride, sets) = (16, 1);
    let ys = rows(&xs, stride, sets, f);
    let w = lsq_weights(60);
    let (out, res) = lsq_both(&xs, &ys, stride, sets, Some(&w), &LSQ_BREAKS).unwrap();
    assert!(res.abs() < 1e-18, "residual {res}");
    for x in lsq_dense() {
        let (got, want) = (lsq_eval(&LSQ_BREAKS, &out, stride, 0, x), f(x));
        assert!(
            (got - want).abs() <= 1e-10 * want.abs().max(1.0),
            "x={x}: {got} vs {want}"
        );
    }
}

// Data and expected values from tests/data/lsq_ref.py (scipy make_lsq_spline,
// k = 3, knots = breaks with the ends repeated, weights multiply residuals).
const LSQ_X: [f64; 41] = [
    0.0,
    0.4583237577246796,
    0.4794896779705604,
    0.6473453808860014,
    0.7994780053752376,
    0.9336709280185668,
    0.9664719464474725,
    1.100674777727431,
    1.1366801123358483,
    1.241228573147855,
    1.3321051414538547,
    1.3688659124499374,
    1.5837916985487643,
    1.6323643203505607,
    1.6640696393319225,
    1.7005009247735265,
    1.955547753009545,
    2.209198330839064,
    2.2588935373738033,
    2.3259657685102546,
    2.4749397003941214,
    2.7309300454117653,
    2.991543767935949,
    2.9928400683245657,
    3.0081062084685657,
    3.336187265501862,
    3.3637802200731066,
    3.3812733537548727,
    3.4872674994101107,
    3.6239068054601002,
    3.6696408166503325,
    3.9868272866636705,
    4.078882017124035,
    4.273709521870007,
    4.302756586966462,
    4.432399596637588,
    4.6466890078765815,
    4.659941805679917,
    4.688364793838785,
    4.709014326349686,
    5.0,
];
const LSQ_Y: [f64; 41] = [
    -0.006540584511171995,
    0.6456936030005674,
    0.6020904051653385,
    0.7842741826610512,
    0.8705662959301417,
    1.0309129864732103,
    1.111748108182762,
    1.1144329774951092,
    1.12841808973396,
    1.1748317487294455,
    1.178401624685634,
    1.1921870106970884,
    1.16088569741847,
    1.1492350319895561,
    1.0667123214475884,
    1.1063543040105197,
    0.8664127531468867,
    0.7677751404135074,
    0.6507763767820984,
    0.6550127726166796,
    0.5604788305639546,
    0.32771517976230224,
    0.22007472152918509,
    0.1327087251218037,
    0.1666295993688624,
    0.2170476301539006,
    0.1308455396138655,
    0.22556572251992701,
    0.16265277136235937,
    0.26790178882190213,
    0.29354499787939914,
    0.6984886090981121,
    0.859592883129574,
    1.1082666748661674,
    1.206067809165322,
    1.5479094038493346,
    1.9031821489811713,
    1.9073542782848356,
    2.0302052997869486,
    2.0455336621438462,
    2.6800354476524477,
];
const LSQ_W: [f64; 41] = [
    1.120411224641131,
    2.212057461598498,
    0.7021791156272688,
    2.6876840018903154,
    1.5717359538499796,
    2.0459854884934447,
    1.2827637604627995,
    0.9474071382321689,
    0.5242803194886315,
    1.0251073961211326,
    2.6750016969291304,
    2.9320745059938966,
    1.604480857977756,
    1.4468737370231333,
    1.1898677031703753,
    2.9152602730861044,
    0.6455065131646099,
    1.5218347471546372,
    0.9215721113212151,
    1.1003601460042196,
    2.4500196408355297,
    1.009418990389031,
    1.8801273869040542,
    1.4174853551291686,
    1.768204303480892,
    1.3335944917407145,
    1.206804185269696,
    1.2045757532630175,
    0.7134532303032194,
    1.704534139451713,
    2.7083572362863855,
    2.868069415025053,
    0.568459304817797,
    2.7943806112563916,
    0.803811323713524,
    2.369619399464522,
    2.741301855124237,
    0.9198244998428907,
    1.3286580481670285,
    1.4453915640395063,
    1.3671223941854775,
];
const LSQ_XE: [f64; 13] = [0.0, 0.35, 0.7, 0.9, 1.1, 1.8, 2.5, 2.75, 3.0, 3.8, 4.6, 4.8, 5.0];
const LSQ_FE: [f64; 13] = [
    -0.005299021732862038,
    0.5276406640550318,
    0.8333692964180489,
    0.9937635806591795,
    1.1217722636847411,
    1.0589494388897944,
    0.5220630437702742,
    0.3148629424055695,
    0.169288460220883,
    0.45784741561723935,
    1.815481424730963,
    2.2814463413963555,
    2.679353057910008,
];
const LSQ_RES: f64 = 0.14492257981965861;

#[test]
fn lsq_matches_scipy() {
    let (stride, sets) = (16, 3);
    let mut ys = vec![0.0; 41 * stride];
    for j in 0..41 {
        for s in 0..sets {
            ys[j * stride + s] = LSQ_Y[j];
        }
    }
    let (out, res) = lsq_both(&LSQ_X, &ys, stride, sets, Some(&LSQ_W), &LSQ_BREAKS).unwrap();
    let mut worst = 0.0f64;
    for s in 0..sets {
        for (&x, &want) in LSQ_XE.iter().zip(&LSQ_FE) {
            let got = lsq_eval(&LSQ_BREAKS, &out, stride, s, x);
            let d = (got - want).abs() / want.abs().max(1.0);
            worst = worst.max(d);
            assert!(d <= 1e-12, "x={x}: {got} vs {want}");
        }
    }
    // Identical columns: the bank residual is `sets` times one fit's.
    let rel = (res / sets as f64 - LSQ_RES).abs() / LSQ_RES;
    println!("lsq scipy: max value deviation {worst:e}, residual relative {rel:e}");
    assert!(rel <= 1e-10, "residual {} vs {}", res / sets as f64, LSQ_RES);
}

#[test]
fn lsq_bank_sets_match_single_fits_and_ignore_padding() {
    let m = 45;
    let xs = lsq_xs(m);
    let w = lsq_weights(m);
    let (stride, sets) = (16, 5);
    let f = |s: usize, x: f64| {
        (1.0 + 0.3 * s as f64) * (0.9 * (1 + s) as f64 * x).sin() + 0.2 * s as f64 + 0.05 * (37.0 * x + s as f64).sin()
    };
    let mut ys = vec![f64::NAN; m * stride];
    for (j, &x) in xs.iter().enumerate() {
        for s in 0..sets {
            ys[j * stride + s] = f(s, x);
        }
    }
    let (bank, res) = lsq_both(&xs, &ys, stride, sets, Some(&w), &LSQ_BREAKS).unwrap();
    assert!(res.is_finite() && res > 0.0, "residual {res}");
    let mut total = 0.0;
    for s in 0..sets {
        let col = column(&ys, stride, s);
        let mut single = vec![0.0; lsq::lsq_rows(6)];
        let r = lsq_call::<S64>(&xs, &col, 1, 1, Some(&w), &LSQ_BREAKS, &mut single).unwrap();
        total += r;
        let scale = single.iter().fold(1.0f64, |a, &v| a.max(v.abs()));
        for (i, &want) in single.iter().enumerate() {
            let got = bank[i * stride + s];
            assert!((got - want).abs() <= 1e-11 * scale, "set {s} row {i}: {got} vs {want}");
        }
    }
    assert!((res - total).abs() <= 1e-9 * total, "residual {res} vs sum {total}");
}

fn lsq_fit1(x: &[f64], y: &[f64], w: Option<&[f64]>, breaks: &[f64]) -> Result<f64, FitError> {
    let mut out = vec![0.0; lsq::lsq_rows(breaks.len() - 1)];
    lsq_call::<S64>(x, y, 1, 1, w, breaks, &mut out)
}

#[test]
fn lsq_rejects_bad_input() {
    let b = [0.0, 1.0, 2.0, 3.0, 4.0];
    let x: Vec<f64> = (0..20).map(|j| j as f64 * 4.0 / 19.0).collect();
    let y: Vec<f64> = x.iter().map(|v| v.sin()).collect();
    assert!(lsq_fit1(&x, &y, None, &b).is_ok());

    let mut u = x.clone();
    u.swap(5, 9);
    assert_eq!(lsq_fit1(&u, &y, None, &b), Err(FitError::Unsorted));

    let mut hi = x.clone();
    *hi.last_mut().unwrap() = 4.5;
    assert_eq!(lsq_fit1(&hi, &y, None, &b), Err(FitError::OutOfRange));
    let mut lo = x.clone();
    lo[0] = -0.1;
    assert_eq!(lsq_fit1(&lo, &y, None, &b), Err(FitError::OutOfRange));

    for bad in [-1.0, f64::NAN, f64::INFINITY] {
        let mut w = vec![1.0; 20];
        w[7] = bad;
        assert_eq!(lsq_fit1(&x, &y, Some(&w), &b), Err(FitError::BadWeight));
    }

    for bb in [
        &[0.0, 1.0, 1.0, 2.0][..],
        &[0.0][..],
        &[2.0, 1.0, 0.0][..],
        &[0.0, f64::NAN, 2.0][..],
    ] {
        assert_eq!(lsq_fit1(&x, &y, None, bb), Err(FitError::BadBreaks));
    }

    // Too few samples: 6 < n + 3 = 7.
    let few = [0.0, 0.8, 1.7, 2.5, 3.3, 4.0];
    assert_eq!(lsq_fit1(&few, &few, None, &b), Err(FitError::Underdetermined));

    // Empty middle segments on 6 segments: B-spline 4 (support 1..5) has no
    // sample (Schoenberg-Whitney fails) although there are 20 > 9 samples.
    let b6 = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let gap: Vec<f64> = (0..10)
        .map(|j| j as f64 * 0.09)
        .chain((0..10).map(|j| 5.1 + j as f64 * 0.09))
        .collect();
    assert_eq!(lsq_fit1(&gap, &gap, None, &b6), Err(FitError::Underdetermined));
    // Same breaks with one sample in every segment is fine.
    let ok: Vec<f64> = (0..12).map(|j| j as f64 * 0.5).collect();
    assert!(lsq_fit1(&ok, &ok, None, &b6).is_ok());

    // Repeats are one row: three distinct samples cannot pin a cubic.
    let rep = [0.0, 0.5, 0.5, 1.0];
    assert_eq!(
        lsq_fit1(&rep, &rep, None, &[0.0, 1.0]),
        Err(FitError::Underdetermined)
    );

    // Zero-weight samples do not count towards the data.
    let mut w = vec![1.0; 20];
    for v in w.iter_mut().take(10) {
        *v = 0.0;
    }
    assert_eq!(lsq_fit1(&x, &y, Some(&w), &b), Err(FitError::Underdetermined));
}

#[test]
fn lsq_errors_write_nothing() {
    let b = [0.0, 1.0, 2.0, 3.0, 4.0];
    let x = [0.0, 1.0, 0.5, 2.0, 3.0, 3.5, 4.0];
    let mut out = vec![-7.0; lsq::lsq_rows(4)];
    assert_eq!(
        lsq_call::<S64>(&x, &x, 1, 1, None, &b, &mut out),
        Err(FitError::Unsorted)
    );
    assert!(out.iter().all(|&v| v == -7.0));
}

#[test]
fn lsq_minimum_samples_interpolate() {
    // n + 3 = 7 samples, each inside its own B-spline's support
    // (Schoenberg-Whitney for knots 0,0,0,0,1,2,3,4,4,4,4).
    let b = [0.0, 1.0, 2.0, 3.0, 4.0];
    let x = [0.0, 0.5, 1.2, 2.0, 2.6, 3.2, 4.0];
    let y = [0.4, -1.1, 0.9, 2.3, -0.6, 1.7, 0.2];
    let (stride, sets) = (16, 1);
    let mut ys = vec![0.0; 7 * stride];
    for j in 0..7 {
        ys[j * stride] = y[j];
    }
    let (out, res) = lsq_both(&x, &ys, stride, sets, None, &b).unwrap();
    assert!(res.abs() < 1e-20, "residual {res}");
    for j in 0..7 {
        let got = lsq_eval(&b, &out, stride, 0, x[j]);
        assert!((got - y[j]).abs() <= 1e-11, "sample {j}: {got} vs {}", y[j]);
    }
}

// ---- smoothing ----

use thermite_splines::smooth::{self, SmoothStatus, Smoothed};

#[thermite::dispatch(V, outline)]
fn smooth_call<V: SplineVector<Element = f64>>(
    x: &[f64],
    ys: &[f64],
    stride: usize,
    sets: usize,
    w: Option<&[f64]>,
    s: f64,
    cap: usize,
) -> Result<Smoothed<f64>, FitError> {
    smooth::smooth::<V>(x, ys, stride, sets, w, s, cap)
}

#[test]
fn smooth_interpolates_around_a_zero_weight() {
    let x: Vec<f64> = (0..6).map(|j| j as f64).collect();
    let y = [0.0, 2.0, 50.0, 1.0, 3.0, -1.0];
    let w = [1.0, 1.0, 0.0, 1.0, 1.0, 1.0];
    // `usize::MAX` is no cap.
    let r = smooth_call::<S64>(&x, &y, 1, 1, Some(&w), 0.0, usize::MAX).unwrap();
    assert_eq!(r.breaks, [0.0, 3.0, 5.0]);
    let s = Spline::<_, _, Monomial>::new(NonUniform::new(&r.breaks), &r.coeffs);
    for j in [0, 1, 3, 4, 5] {
        let got = s.eval(S64::splat(x[j])).extract::<0>();
        assert!((got - y[j]).abs() <= 1e-12, "{got} vs {}", y[j]);
    }
}

/// Wide and 1-lane smoothing at the same stride. They must agree on the
/// breakpoints exactly and on everything else to rounding.
fn smooth_both(
    x: &[f64],
    ys: &[f64],
    stride: usize,
    sets: usize,
    w: Option<&[f64]>,
    s: f64,
    cap: usize,
) -> Result<Smoothed<f64>, FitError> {
    let wide = thermite::dispatch_dyn!(for<S> |x: &[f64],
                                               ys: &[f64],
                                               stride: usize,
                                               sets: usize,
                                               w: Option<&[f64]>,
                                               s: f64,
                                               cap: usize|
            -> Result<Smoothed<f64>, FitError> {
        smooth_call::<f64xN>(x, ys, stride, sets, w, s, cap)
    });
    let one = smooth_call::<S64>(x, ys, stride, sets, w, s, cap);
    assert_eq!(wide.is_ok(), one.is_ok());
    let (wide, one) = (wide?, one?);
    assert_eq!(wide.status, one.status);
    assert_eq!(wide.breaks.len(), one.breaks.len(), "segment count wide vs 1-lane");
    for (a, b) in wide.breaks.iter().zip(&one.breaks) {
        assert!((a - b).abs() <= 1e-12, "breaks wide vs 1-lane: {a} vs {b}");
    }
    let scale = wide
        .coeffs
        .iter()
        .filter(|v| v.is_finite())
        .fold(1.0f64, |a, &v| a.max(v.abs()));
    for (i, (&a, &b)) in wide.coeffs.iter().zip(&one.coeffs).enumerate() {
        if a.is_nan() || b.is_nan() {
            assert!(a.is_nan() && b.is_nan(), "nan mismatch at {i}");
        } else {
            assert!((a - b).abs() <= 1e-8 * scale, "wide vs 1-lane at {i}: {a} vs {b}");
        }
    }
    assert!(
        (wide.residual - one.residual).abs() <= 1e-7 * one.residual.abs() + 1e-18,
        "residual {} vs {}",
        wide.residual,
        one.residual
    );
    Ok(wide)
}

/// Single data set at stride 16 (padding lanes NaN).
fn smooth_one(x: &[f64], y: &[f64], w: Option<&[f64]>, s: f64, cap: usize) -> Smoothed<f64> {
    let stride = 16;
    let mut ys = vec![f64::NAN; y.len() * stride];
    for (j, &v) in y.iter().enumerate() {
        ys[j * stride] = v;
    }
    smooth_both(x, &ys, stride, 1, w, s, cap).unwrap()
}

// Data and expected values from tests/data/smooth_ref.py (scipy make_splrep
// and make_splprep, k = 3. The s = 0 row is make_interp_spline, since
// make_splrep rejects s = 0).
const SM_X: [f64; 60] = [
    0.0,
    0.21639751710960387,
    0.23205738751801208,
    0.2876345533250896,
    0.35490769756739926,
    0.3719259393147373,
    0.5161677715546603,
    0.5263016191545761,
    0.5563425399196176,
    0.6399551472245513,
    0.6602585839377256,
    0.6688981642811626,
    0.7752471486443546,
    0.7887817923519375,
    0.8213087055428203,
    0.8302920051072527,
    0.8503498212834532,
    0.9808128121327409,
    1.000093624472476,
    1.0991534745182185,
    1.1408312247926062,
    1.5550902317494324,
    1.6030693787420485,
    1.6156712428483129,
    1.6852071093327186,
    1.747159486519136,
    1.914082952254141,
    2.048334686193596,
    2.108396847731164,
    2.154094005295679,
    2.313687668851677,
    2.448982955249775,
    2.697960517158171,
    2.842374910073305,
    3.000352627245011,
    3.055469649734856,
    3.203510571732899,
    3.399693014232354,
    3.456999828471623,
    3.4734701682879736,
    3.5076448560351645,
    3.578210817991481,
    3.680242130643836,
    3.69281303256614,
    3.693464363693441,
    3.7870338298735122,
    3.7974831463204586,
    3.801334646768204,
    3.8651143436802182,
    3.889509412210189,
    4.025817876022282,
    4.132809109153888,
    4.136733643053651,
    4.242149830385601,
    4.265628499357842,
    4.460071831996685,
    4.47584499579327,
    4.516574103312974,
    4.659529665261845,
    5.0,
];
const SM_Y0: [f64; 60] = [
    -0.05048880397247496,
    0.2634337177638699,
    0.3288317258299871,
    0.41167657551265535,
    0.4513635837466398,
    0.49812195450143826,
    0.568761261603794,
    0.6215340149038541,
    0.7315086324473088,
    0.8202871234130977,
    0.7361956168925142,
    0.8255336353327349,
    0.8169941723912797,
    0.9767644931987727,
    0.8917986160970716,
    0.9191241499946492,
    1.00021345026969,
    1.0763530861193518,
    1.0114929107419637,
    1.0926620156916296,
    1.1976758503254805,
    1.1491036092744737,
    1.046306149194837,
    1.2277702494435467,
    1.114414435824821,
    1.0283033763387817,
    0.8553231905581917,
    0.8105035362740728,
    0.78059417784383,
    0.7810870042978209,
    0.6019918420228738,
    0.5487467680598621,
    0.35798706734047336,
    0.40697513010866593,
    0.26828925546788185,
    0.19292604267497887,
    0.1338975916132546,
    0.07315622482561487,
    0.10995497249063295,
    0.23163541781398925,
    0.3070036337332921,
    0.33701750662596724,
    0.30656068134020553,
    0.3485779450858133,
    0.3795028796885419,
    0.39052838482266083,
    0.5004038959670021,
    0.48933311259065077,
    0.5892642460105006,
    0.6202148606392404,
    0.799472151971201,
    0.872695122143978,
    0.8374329471968239,
    1.125118150165965,
    1.0926466020596803,
    1.4716692128968403,
    1.5697016350940034,
    1.624584545721811,
    1.9717294639009266,
    2.80690161948356,
];
const SM_Y1: [f64; 60] = [
    0.9871749004823831,
    0.8914927285181393,
    0.9418555440527736,
    0.9196370392913913,
    0.9786454775525592,
    0.920950252202253,
    0.8114864539507488,
    0.7764312084672635,
    0.8559034348542394,
    0.7068224461411677,
    0.6613322449526847,
    0.6102098209330554,
    0.7043845551448974,
    0.6460212521039981,
    0.6577090295590436,
    0.583870063576233,
    0.5531085902724189,
    0.48183519275705006,
    0.4802044369463229,
    0.35728434257215774,
    0.45638689788671094,
    0.0667938739919125,
    0.09476243538205689,
    -0.051079968434670886,
    -0.09255057345471902,
    -0.13104280709482263,
    -0.334801400492204,
    -0.42801760778676057,
    -0.5456508481648309,
    -0.6367578069386808,
    -0.7481212149383069,
    -0.8438511509917387,
    -1.079752120390385,
    -1.2920203738775335,
    -1.384229379436142,
    -1.3615059615781888,
    -1.5007387938441765,
    -1.5940567887179464,
    -1.586848386757966,
    -1.697920664563666,
    -1.6435544951234107,
    -1.6927772549845703,
    -1.747864325970184,
    -1.7069455435143301,
    -1.8094653429109042,
    -1.7096047188942047,
    -1.778626404738713,
    -1.7512944248209146,
    -1.7791814912165347,
    -1.8087225561267297,
    -1.7698260005932265,
    -1.8831402219240658,
    -1.8399103170821782,
    -1.8264156401662481,
    -1.8072169897442132,
    -1.7433269319075249,
    -1.775733943578043,
    -1.7286918232196298,
    -1.7478391492224614,
    -1.7373340275805067,
];
const SM_W: [f64; 60] = [
    2.830417031538934,
    2.0438757517255044,
    2.0582564661052714,
    1.7733738257881195,
    2.253786619544049,
    2.42437657865246,
    1.8173053551487257,
    1.2797587499962817,
    1.118635948093034,
    2.535418244838384,
    2.116548635432154,
    1.248348834762954,
    0.7531028906113103,
    1.0506129842476013,
    2.6144152287027604,
    2.2951792616994315,
    1.5517515287559855,
    2.580240467858171,
    1.090467897793761,
    1.4159823597124142,
    1.0213587424194002,
    0.778326440738092,
    1.6421547722909378,
    2.1655329410798174,
    2.411748327339709,
    0.9582327494934082,
    0.7382262271310007,
    2.177734130574033,
    1.186685548698604,
    0.8169026764326464,
    1.4367585607143254,
    2.5182871496372687,
    0.6800681189103687,
    1.969583666427214,
    1.7769207930927444,
    0.9007721603102434,
    0.9006647055618915,
    2.4263427374670528,
    1.2553685089302418,
    2.725263771115157,
    2.0534781898394705,
    2.182771535416734,
    1.7703228683445944,
    1.6779783766506733,
    1.1722372606645421,
    1.262230122817744,
    2.6083101551862975,
    1.3906512060739815,
    1.7455467625534893,
    1.9870827159598061,
    1.3688587395239769,
    0.6993305647132076,
    1.734340543031232,
    2.629382025997148,
    2.870291301171402,
    1.9585130699750606,
    1.4602128521876856,
    0.915680045610427,
    2.051302496738471,
    2.133113469563661,
];
const SM_XE: [f64; 17] = [
    0.0, 0.3125, 0.625, 0.9375, 1.25, 1.5625, 1.875, 2.1875, 2.5, 2.8125, 3.125, 3.4375, 3.75, 4.0625, 4.375, 4.6875,
    5.0,
];
const SM_BIG_KNOTS: [f64; 0] = [];
const SM_BIG_FE: [f64; 17] = [
    -0.1569894516968446,
    0.4387445344024221,
    0.8197483930166235,
    1.0206407603749141,
    1.0760402727064486,
    1.020565566240382,
    0.8888352772058685,
    0.7154680418320627,
    0.5350824963481198,
    0.3822972769831937,
    0.2917310199664399,
    0.2980023615270124,
    0.4357299378940658,
    0.7395323852967552,
    1.2440283399642351,
    1.98383643812566,
    2.993575316010185,
];
const SM_BIG_RES: f64 = 1.5879261685964843;
const SM_MED_KNOTS: [f64; 12] = [
    0.5563425399196176,
    0.7752471486443546,
    0.8302920051072527,
    1.0991534745182185,
    1.6156712428483129,
    2.313687668851677,
    3.000352627245011,
    3.456999828471623,
    3.5076448560351645,
    3.680242130643836,
    3.7870338298735122,
    4.136733643053651,
];
const SM_MED_FE: [f64; 17] = [
    -0.05102469722038934,
    0.4137106780722334,
    0.7489875948704382,
    1.0179709779923498,
    1.201723477617742,
    1.1737031601204742,
    0.9688159776431432,
    0.7053817238246439,
    0.5211873317654984,
    0.3920813540726568,
    0.17861388782799567,
    0.15627844645257422,
    0.43608903100892227,
    0.8019105060696198,
    1.3260646422535807,
    2.030255516594937,
    2.8081245898033833,
];
const SM_MED_RES: f64 = 0.29996387010420195;
const SM_SMALL_KNOTS: [f64; 38] = [
    0.23205738751801208,
    0.35490769756739926,
    0.3719259393147373,
    0.5161677715546603,
    0.5563425399196176,
    0.6399551472245513,
    0.6602585839377256,
    0.6688981642811626,
    0.7752471486443546,
    0.7887817923519375,
    0.8213087055428203,
    0.8302920051072527,
    0.9808128121327409,
    1.0991534745182185,
    1.5550902317494324,
    1.6030693787420485,
    1.6156712428483129,
    1.6852071093327186,
    1.747159486519136,
    2.048334686193596,
    2.313687668851677,
    2.697960517158171,
    2.842374910073305,
    3.000352627245011,
    3.203510571732899,
    3.456999828471623,
    3.4734701682879736,
    3.5076448560351645,
    3.680242130643836,
    3.693464363693441,
    3.7870338298735122,
    3.801334646768204,
    3.889509412210189,
    4.132809109153888,
    4.136733643053651,
    4.242149830385601,
    4.265628499357842,
    4.47584499579327,
];
const SM_SMALL_FE: [f64; 17] = [
    -0.05048868515980752,
    0.4107159397757991,
    0.849933817055548,
    1.0811109729601112,
    1.4448516564968725,
    1.0968297740002313,
    0.9212185075819396,
    0.7203792821719843,
    0.5062214211601507,
    0.41578279716242555,
    0.18058201630194126,
    0.12674942418014384,
    0.37083840532142387,
    0.8439335499587564,
    1.2011500676446225,
    2.0209629364624035,
    2.8069223618538066,
];
const SM_SMALL_RES: f64 = 0.050000046647453465;
const SM_ZERO_KNOTS: [f64; 56] = [
    0.23205738751801208,
    0.2876345533250896,
    0.35490769756739926,
    0.3719259393147373,
    0.5161677715546603,
    0.5263016191545761,
    0.5563425399196176,
    0.6399551472245513,
    0.6602585839377256,
    0.6688981642811626,
    0.7752471486443546,
    0.7887817923519375,
    0.8213087055428203,
    0.8302920051072527,
    0.8503498212834532,
    0.9808128121327409,
    1.000093624472476,
    1.0991534745182185,
    1.1408312247926062,
    1.5550902317494324,
    1.6030693787420485,
    1.6156712428483129,
    1.6852071093327186,
    1.747159486519136,
    1.914082952254141,
    2.048334686193596,
    2.108396847731164,
    2.154094005295679,
    2.313687668851677,
    2.448982955249775,
    2.697960517158171,
    2.842374910073305,
    3.000352627245011,
    3.055469649734856,
    3.203510571732899,
    3.399693014232354,
    3.456999828471623,
    3.4734701682879736,
    3.5076448560351645,
    3.578210817991481,
    3.680242130643836,
    3.69281303256614,
    3.693464363693441,
    3.7870338298735122,
    3.7974831463204586,
    3.801334646768204,
    3.8651143436802182,
    3.889509412210189,
    4.025817876022282,
    4.132809109153888,
    4.136733643053651,
    4.242149830385601,
    4.265628499357842,
    4.460071831996685,
    4.47584499579327,
    4.516574103312974,
];
const SM_ZERO_FE: [f64; 17] = [
    -0.05048880397247496,
    0.41039180320096613,
    0.8972934030274996,
    1.1556035429070315,
    1.5261790743028494,
    1.086029581595637,
    0.9002892447408616,
    0.7616678785177474,
    0.5121919338401714,
    0.401945930826068,
    0.13978409416266596,
    0.036034868796885125,
    0.6610423537496449,
    0.9532279889916182,
    1.0913598183649396,
    2.0916698730203773,
    2.80690161948356,
];
const SM_ZERO_RES: f64 = 1.4702566637116571e-30;
const SM_PMED_KNOTS: [f64; 13] = [
    0.5563425399196176,
    0.7752471486443546,
    0.8302920051072527,
    1.0991534745182185,
    1.5550902317494324,
    1.6156712428483129,
    2.313687668851677,
    3.000352627245011,
    3.456999828471623,
    3.5076448560351645,
    3.680242130643836,
    3.7870338298735122,
    4.136733643053651,
];
const SM_PMED_FE0: [f64; 17] = [
    -0.05109506476311565,
    0.4136531726768117,
    0.7490896178590496,
    1.0169887557253596,
    1.2053752386157726,
    1.1800160272761409,
    0.9632763704104688,
    0.703367793753015,
    0.5250640912334795,
    0.3953004684106288,
    0.1700656269537626,
    0.15425362949978746,
    0.43201514652090167,
    0.8039077427402658,
    1.3253415950928669,
    2.0314174301506838,
    2.807945231558015,
];
const SM_PMED_FE1: [f64; 17] = [
    0.981882642573076,
    0.9266338555290775,
    0.7294471260711641,
    0.5362206123079463,
    0.2900860038758363,
    0.0603286466807715,
    -0.2864217442930073,
    -0.5892302330943875,
    -0.9133097465654924,
    -1.2358882912479516,
    -1.4669950818557962,
    -1.6295542547432822,
    -1.7557813687643904,
    -1.8194647948834157,
    -1.7919517497000865,
    -1.7243355233647455,
    -1.7396763666111583,
];
const SM_PMED_RES: f64 = 0.49979119339535694;
const SM_PSMALL_KNOTS: [f64; 39] = [
    0.23205738751801208,
    0.35490769756739926,
    0.5161677715546603,
    0.5563425399196176,
    0.6399551472245513,
    0.6602585839377256,
    0.6688981642811626,
    0.7752471486443546,
    0.7887817923519375,
    0.8213087055428203,
    0.8302920051072527,
    0.9808128121327409,
    1.0991534745182185,
    1.1408312247926062,
    1.5550902317494324,
    1.6030693787420485,
    1.6156712428483129,
    1.6852071093327186,
    1.747159486519136,
    2.048334686193596,
    2.313687668851677,
    2.697960517158171,
    3.000352627245011,
    3.203510571732899,
    3.399693014232354,
    3.456999828471623,
    3.4734701682879736,
    3.5076448560351645,
    3.680242130643836,
    3.69281303256614,
    3.693464363693441,
    3.7870338298735122,
    3.801334646768204,
    3.889509412210189,
    4.132809109153888,
    4.136733643053651,
    4.242149830385601,
    4.265628499357842,
    4.47584499579327,
];
const SM_PSMALL_FE0: [f64; 17] = [
    -0.05049056512071506,
    0.44751266694194763,
    0.8684203501741345,
    1.095468243983332,
    1.548132486547608,
    1.0883500225576441,
    0.9183739772162879,
    0.7094128190615483,
    0.5232332963665837,
    0.40584639522831034,
    0.14910762061642943,
    0.047775342786353515,
    0.3506346458379777,
    0.8494146992112317,
    1.198986864159084,
    2.0205353391864223,
    2.80692347614021,
];
const SM_PSMALL_FE1: [f64; 17] = [
    0.9871720618170403,
    0.9586074308788199,
    0.7420052904843293,
    0.4885804849723582,
    0.4203651796725725,
    0.10260394232671682,
    -0.265435799074109,
    -0.6000542986615723,
    -0.8996867782823394,
    -1.2390383391185662,
    -1.404966860262794,
    -1.5296173002726812,
    -1.696356028109889,
    -1.7801671702916808,
    -1.7591436230603898,
    -1.7466631583398384,
    -1.7373468052224759,
];
const SM_PSMALL_RES: f64 = 0.09998024083262724;

const SM_CAP: usize = 100;

fn smooth_check_breaks(got: &[f64], interior: &[f64], what: &str) {
    assert_eq!(got.len(), interior.len() + 2, "{what}: segment count");
    assert_eq!(got[0], SM_X[0]);
    assert_eq!(got[got.len() - 1], SM_X[59]);
    for (i, (&a, &b)) in got[1..got.len() - 1].iter().zip(interior).enumerate() {
        assert!((a - b).abs() <= 1e-12, "{what}: break {i}: {a} vs {b}");
    }
}

fn smooth_check_values(sm: &Smoothed<f64>, stride: usize, set: usize, fe: &[f64], what: &str) {
    for (i, &x) in SM_XE.iter().enumerate() {
        let got = lsq_eval(&sm.breaks, &sm.coeffs, stride, set, x);
        // Same algorithm and iteration path as scipy (same breaks, same p
        // steps), so only rounding separates the two.
        assert!(
            (got - fe[i]).abs() <= 1e-9 * fe[i].abs().max(1.0),
            "{what} x={x}: {got} vs {}",
            fe[i]
        );
    }
}

#[test]
fn smooth_matches_scipy_make_splrep() {
    let cases: [(&str, f64, &[f64], &[f64], f64); 4] = [
        ("big", 1e3, &SM_BIG_KNOTS, &SM_BIG_FE, SM_BIG_RES),
        ("med", 0.3, &SM_MED_KNOTS, &SM_MED_FE, SM_MED_RES),
        ("small", 0.05, &SM_SMALL_KNOTS, &SM_SMALL_FE, SM_SMALL_RES),
        ("zero", 0.0, &SM_ZERO_KNOTS, &SM_ZERO_FE, SM_ZERO_RES),
    ];
    for (what, s, knots, fe, res) in cases {
        let sm = smooth_one(&SM_X, &SM_Y0, Some(&SM_W), s, SM_CAP);
        smooth_check_breaks(&sm.breaks, knots, what);
        smooth_check_values(&sm, 16, 0, fe, what);
        assert!(
            (sm.residual - res).abs() <= 2e-3 * res + 1e-20,
            "{what}: residual {} vs {res}",
            sm.residual
        );
    }
}

#[test]
fn smooth_matches_scipy_make_splprep_bank() {
    let (stride, sets) = (16, 2);
    let mut ys = vec![f64::NAN; 60 * stride];
    for j in 0..60 {
        ys[j * stride] = SM_Y0[j];
        ys[j * stride + 1] = SM_Y1[j];
    }
    let cases: [(&str, f64, &[f64], &[f64], &[f64], f64); 2] = [
        ("pmed", 0.5, &SM_PMED_KNOTS, &SM_PMED_FE0, &SM_PMED_FE1, SM_PMED_RES),
        (
            "psmall",
            0.1,
            &SM_PSMALL_KNOTS,
            &SM_PSMALL_FE0,
            &SM_PSMALL_FE1,
            SM_PSMALL_RES,
        ),
    ];
    for (what, s, knots, fe0, fe1, res) in cases {
        let sm = smooth_both(&SM_X, &ys, stride, sets, Some(&SM_W), s, SM_CAP).unwrap();
        smooth_check_breaks(&sm.breaks, knots, what);
        smooth_check_values(&sm, stride, 0, fe0, what);
        smooth_check_values(&sm, stride, 1, fe1, what);
        assert!(
            (sm.residual - res).abs() <= 2e-3 * res,
            "{what}: residual {} vs {res}",
            sm.residual
        );
    }
}

#[test]
fn smooth_properties() {
    // Residual is non-increasing as s shrinks, and Converged hits the budget.
    let mut last = f64::INFINITY;
    for s in [1e3, 3.0, 1.0, 0.3, 0.1, 0.05, 0.01, 1e-3] {
        let sm = smooth_one(&SM_X, &SM_Y0, Some(&SM_W), s, SM_CAP);
        assert_eq!(sm.status, SmoothStatus::Converged, "s={s}");
        if sm.segments() == 1 {
            assert!(sm.residual <= s, "s={s}: single segment residual {}", sm.residual);
        } else {
            assert!((sm.residual - s).abs() <= 1e-3 * s, "s={s}: residual {}", sm.residual);
        }
        assert!(
            sm.residual <= last + 1e-12,
            "s={s}: residual {} rose from {last}",
            sm.residual
        );
        assert!(sm.segments() <= SM_CAP);
        last = sm.residual;
    }
}

#[test]
fn smooth_zero_budget_interpolates() {
    let sm = smooth_one(&SM_X, &SM_Y0, None, 0.0, SM_CAP);
    assert!(sm.residual.abs() < 1e-20, "residual {}", sm.residual);
    for j in 0..60 {
        let got = lsq_eval(&sm.breaks, &sm.coeffs, 16, 0, SM_X[j]);
        assert!(
            (got - SM_Y0[j]).abs() <= 1e-9 * SM_Y0[j].abs().max(1.0),
            "sample {j}: {got} vs {}",
            SM_Y0[j]
        );
    }
}

#[test]
fn smooth_cap_gives_least_squares_fit() {
    for cap in [2usize, 3, 5] {
        let sm = smooth_one(&SM_X, &SM_Y0, Some(&SM_W), 1e-4, cap);
        assert_eq!(sm.status, SmoothStatus::Capped, "cap {cap}");
        assert!(sm.segments() <= cap);
        let mut out = vec![0.0; lsq::lsq_rows(sm.segments())];
        let res = lsq_call::<S64>(&SM_X, &SM_Y0, 1, 1, Some(&SM_W), &sm.breaks, &mut out).unwrap();
        assert!(
            (res - sm.residual).abs() <= 1e-9 * res,
            "cap {cap}: {res} vs {}",
            sm.residual
        );
        for (i, &want) in out.iter().enumerate() {
            let got = sm.coeffs[i * 16];
            assert!(
                (got - want).abs() <= 1e-8 * want.abs().max(1.0),
                "cap {cap} row {i}: {got} vs {want}"
            );
        }
    }
    // Segment cap never exceeded for any budget.
    for s in [0.0, 1e-3, 0.3] {
        let sm = smooth_one(&SM_X, &SM_Y0, Some(&SM_W), s, 7);
        assert!(sm.segments() <= 7, "s={s}: {} segments", sm.segments());
    }
}

// ---- GCV smoothing ----

use thermite_splines::gcv::{self, SmoothingSpline};

#[thermite::dispatch(V, outline)]
fn gcv_call<V: SplineVector<Element = f64>>(
    x: &[f64],
    ys: &[f64],
    stride: usize,
    w: Option<&[f64]>,
    lam: Option<f64>,
) -> Result<SmoothingSpline<f64>, FitError> {
    gcv::smoothing_spline::<V>(x, ys, stride, w, lam)
}

/// Wide and 1-lane fits at the same stride (a multiple of 16). They must
/// agree to rounding. Returns the wide result.
fn gcv_both(
    x: &[f64],
    ys: &[f64],
    stride: usize,
    w: Option<&[f64]>,
    lam: Option<f64>,
) -> Result<SmoothingSpline<f64>, FitError> {
    let wide = thermite::dispatch_dyn!(for<S> |x: &[f64],
                                               ys: &[f64],
                                               stride: usize,
                                               w: Option<&[f64]>,
                                               lam: Option<f64>|
            -> Result<SmoothingSpline<f64>, FitError> {
        gcv_call::<f64xN>(x, ys, stride, w, lam)
    });
    let one = gcv_call::<S64>(x, ys, stride, w, lam);
    assert_eq!(wide.is_ok(), one.is_ok());
    let (wide, one) = (wide?, one?);
    let scale = wide.coeffs.iter().fold(1.0f64, |a, &v| a.max(v.abs()));
    for (i, (&a, &b)) in wide.coeffs.iter().zip(&one.coeffs).enumerate() {
        let ctol = if lam.is_some() { 1e-8 } else { 1e-5 };
        assert!((a - b).abs() <= ctol * scale, "wide vs 1-lane coeff {i}: {a} vs {b}");
    }
    for s in 0..stride {
        let (a, b) = (wide.lambda[s], one.lambda[s]);
        let tol = if lam.is_some() { 1e-14 } else { 1e-4 };
        assert!((a - b).abs() <= tol * a.abs().max(b.abs()), "lambda {s}: {a} vs {b}");
        assert!(
            (wide.edf[s] - one.edf[s]).abs() <= if lam.is_some() { 1e-9 } else { 1e-4 },
            "edf {s}: {} vs {}",
            wide.edf[s],
            one.edf[s]
        );
    }
    Ok(wide)
}

/// One data set at stride 16, and every lane holds a copy of it.
fn gcv_one(x: &[f64], y: &[f64], w: Option<&[f64]>, lam: Option<f64>) -> Result<SmoothingSpline<f64>, FitError> {
    let stride = 16;
    let mut ys = vec![0.0; y.len() * stride];
    for (j, &v) in y.iter().enumerate() {
        ys[j * stride..(j + 1) * stride].fill(v);
    }
    gcv_both(x, &ys, stride, w, lam)
}

fn gcv_eval(x: &[f64], res: &SmoothingSpline<f64>, stride: usize, s: usize, xv: f64) -> (f64, f64, f64) {
    let col = column(&res.coeffs, stride, s);
    let (f, d1, d2) = Spline::<_, _, Monomial>::new(NonUniform::new(x), &col).eval_d2(S64::splat(xv));
    (f.extract::<0>(), d1.extract::<0>(), d2.extract::<0>())
}

/// GCV score with scipy's unweighted numerator, from fitted values and edf.
fn gcv_score(x: &[f64], y: &[f64], res: &SmoothingSpline<f64>) -> f64 {
    let n = x.len() as f64;
    let rss: f64 = x
        .iter()
        .zip(y)
        .map(|(&xv, &yv)| (yv - gcv_eval(x, res, 16, 0, xv).0).powi(2))
        .sum();
    rss / n / (1.0 - res.edf[0] / n).powi(2)
}

/// Deterministic uniform noise in [-1, 1).
fn gcv_noise(seed: u64, j: usize) -> f64 {
    let mut z = seed.wrapping_add((j as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

fn gcv_xs(n: usize) -> Vec<f64> {
    (0..n).map(|j| 3.0 * (j as f64 / (n - 1) as f64).powf(1.2)).collect()
}

fn gcv_signal(x: f64) -> f64 {
    (2.0 * x).sin() + 0.3 * x
}

// Data and expected values from tests/data/gcv_ref.py (scipy
// make_smoothing_spline, weights and lam as given). GC_LAM / GC_SCORE are the
// optimum of the GCV score recomputed there, and GC_GCV_FE is scipy's lam=None.
const GC_X: [f64; 40] = [
    0.0,
    0.4910179067669094,
    0.5683463952505696,
    0.6084399586815032,
    0.7178453064640977,
    0.7355144606709167,
    0.8854674924415811,
    0.9495236138843874,
    0.9560260790811559,
    1.1097002016367274,
    1.2457180909181114,
    1.3612535187306256,
    1.3864946624732357,
    1.4132116812410063,
    1.416817610425872,
    1.5395534136360238,
    1.583157904938132,
    1.6916868933574931,
    1.77705889291106,
    2.0475364799196982,
    2.174229221344022,
    2.3011230684184585,
    2.3823483818588445,
    2.6286410633875232,
    2.685946838796003,
    2.735148272751451,
    2.8531282307707513,
    2.8729780563707403,
    2.880938652024215,
    3.0411363444650608,
    3.1290059010262046,
    3.262748208554521,
    3.6373657372480195,
    3.656313212532019,
    3.661214762781266,
    3.668038671011009,
    3.6708340523158105,
    3.7869201617550123,
    3.85127235550494,
    4.0,
];
const GC_Y: [f64; 40] = [
    -0.11311827599876101,
    0.8871872905537586,
    1.1109633837395017,
    1.2153342180323083,
    1.4582737450103103,
    0.9582706503863143,
    1.0552560708750078,
    1.404619948581327,
    1.06658104659285,
    1.5225591121441089,
    1.4476465245363603,
    1.1709591382595097,
    1.0216014488473668,
    1.1248469694121843,
    0.72468800878147,
    1.0414143963015838,
    0.9854677101707894,
    0.6934819709024952,
    0.7404300614365925,
    0.31547956136648514,
    0.33898743872505,
    -0.1056424435044963,
    -0.08756031977089705,
    0.02608974281012913,
    -0.24463834892508504,
    -0.2727250631768495,
    -0.10740447609151929,
    -0.022545428152623614,
    -0.2556777096601114,
    -0.07880210311229623,
    0.18808504197782933,
    0.45789400806499125,
    1.227933754801511,
    0.8544760431996523,
    1.2500679612536147,
    0.8854171496994127,
    0.9093704063230458,
    1.48307130278288,
    1.4916917238740526,
    1.793146828797,
];
const GC_W: [f64; 40] = [
    0.5165818933528983,
    0.6933099712555797,
    1.3392549620981018,
    2.1961043504259576,
    0.6498115303787761,
    1.5507683938437762,
    0.6152574688445012,
    0.8813496315750564,
    0.889001832524571,
    2.0050966709856013,
    1.3516460121711746,
    0.6570479235945381,
    1.2085616689393153,
    1.1266084117346944,
    0.778367566212641,
    1.69169524961953,
    1.4255908220981983,
    1.6314777690834719,
    1.1400974667188817,
    2.494839721187848,
    1.1317229782814684,
    1.8897023722558615,
    1.931966152001968,
    0.6052163501510714,
    0.6169261927462351,
    0.944459616259455,
    2.1065719443230337,
    2.1168287132736716,
    0.8822035279771387,
    1.495526712242782,
    1.4690423104628552,
    1.5614197753664827,
    0.7943675877955008,
    2.443192421777706,
    0.6446844377647316,
    1.2613114906592189,
    1.8672461600060568,
    1.6013137554362982,
    1.2851135429571647,
    1.067887098037171,
];
const GC_XE: [f64; 13] = [
    0.0,
    0.3333333333333333,
    0.6666666666666666,
    1.0,
    1.3333333333333333,
    1.6666666666666665,
    2.0,
    2.333333333333333,
    2.6666666666666665,
    3.0,
    3.333333333333333,
    3.6666666666666665,
    4.0,
];
const GC_TINY_FE: [f64; 13] = [
    -0.11311831158127672,
    0.43321106745999693,
    1.7838618839570968,
    -0.12928669391635947,
    1.5044744724398698,
    0.6831778328375381,
    0.34338317048034717,
    -0.1364303870341428,
    -0.17509437243495024,
    -0.5821416387322197,
    1.8142137775752538,
    0.9622564598422942,
    1.7931466491811072,
];
const GC_MED_FE: [f64; 13] = [
    0.009256683228000329,
    0.6979960324755603,
    1.1502544517360402,
    1.3340879784674822,
    1.2000550343156222,
    0.8150418116317621,
    0.3830853546008858,
    -0.026533539881883086,
    -0.1754655439602074,
    -0.002583854257770555,
    0.4412238176668134,
    1.023232266645721,
    1.8082184878348069,
];
const GC_HUGE_FE: [f64; 13] = [
    0.962747436969781,
    0.9254101711457204,
    0.8880523764019457,
    0.8506656579490509,
    0.8132865037666143,
    0.7760202635379458,
    0.7390405174118079,
    0.7025379567140756,
    0.6666525830422791,
    0.6314228205324706,
    0.5967583067780199,
    0.5624372530643726,
    0.528230024073755,
];
const GC_LAM: f64 = 0.02626897985510234;
const GC_SCORE: f64 = 0.0371018548999473;
const GC_GCV_FE: [f64; 13] = [
    0.12130317376853039,
    0.719245976424098,
    1.1457189329822568,
    1.3205441267312303,
    1.189814735503816,
    0.8171813200084204,
    0.3761855192865723,
    -0.012528217486436524,
    -0.16103666338889625,
    0.0009446703140056772,
    0.43234762318345904,
    1.030338866370286,
    1.773466683097798,
];

// scipy loses ~6 digits at lam = 1e3 (a dense Reinsch solve in float64 agrees with
// thermite to 1e-10 and differs from scipy by 5e-8), hence the loose tolerance there.
fn gcv_data() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    (GC_X.to_vec(), GC_Y.to_vec(), GC_W.to_vec())
}

fn gcv_values(res: &SmoothingSpline<f64>) -> Vec<f64> {
    GC_XE.iter().map(|&xv| gcv_eval(&GC_X, res, 16, 0, xv).0).collect()
}

#[test]
fn gcv_fixed_lambda_matches_scipy() {
    let (x, y, w) = gcv_data();
    for (lam, want, tol) in [
        (1e-9, &GC_TINY_FE, 1e-8),
        (1e-2, &GC_MED_FE, 1e-10),
        (1e3, &GC_HUGE_FE, 1e-6),
    ] {
        let res = gcv_one(&x, &y, Some(&w), Some(lam)).unwrap();
        assert_eq!(res.lambda[0], lam);
        for (i, (g, &e)) in gcv_values(&res).iter().zip(want.iter()).enumerate() {
            assert!(
                (g - e).abs() <= tol * e.abs().max(1.0),
                "lam {lam} point {i}: got {g}, want {e}"
            );
        }
    }
}

#[test]
fn gcv_lambda_matches_scipy() {
    let (x, y, w) = gcv_data();
    let res = gcv_one(&x, &y, Some(&w), None).unwrap();
    let lam = res.lambda[0];
    assert!(GC_LAM > 1e-6 && GC_LAM < 1e3, "scipy optimum must be interior");
    assert!((lam / GC_LAM - 1.0).abs() < 0.03, "lambda {lam} vs scipy {GC_LAM}");
    let score = gcv_score(&x, &y, &res);
    assert!(
        score <= GC_SCORE * (1.0 + 1e-6),
        "our score {score} worse than scipy {GC_SCORE}"
    );
    // Flat optimum: values follow lambda, and scipy's own lam=None is within its Brent tolerance.
    for (i, (g, &e)) in gcv_values(&res).iter().zip(GC_GCV_FE.iter()).enumerate() {
        assert!((g - e).abs() <= 2e-3 * e.abs().max(1.0), "point {i}: got {g}, want {e}");
    }
}

#[test]
fn gcv_interpolates_and_flattens() {
    let (x, y, w) = gcv_data();
    let n = x.len() as f64;
    let res = gcv_one(&x, &y, Some(&w), Some(0.0)).unwrap();
    assert!((res.edf[0] - n).abs() < 1e-9, "edf {}", res.edf[0]);
    for (k, (&xv, &yv)) in x.iter().zip(&y).enumerate() {
        let g = gcv_eval(&x, &res, 16, 0, xv).0;
        assert!((g - yv).abs() <= 1e-9, "sample {k}: {g} vs {yv}");
    }
    // Weighted least-squares line.
    let (sw, sx, sy) = (0..x.len()).fold((0.0, 0.0, 0.0), |a, k| {
        (a.0 + w[k], a.1 + w[k] * x[k], a.2 + w[k] * y[k])
    });
    let (mx, my) = (sx / sw, sy / sw);
    let sxx: f64 = (0..x.len()).map(|k| w[k] * (x[k] - mx).powi(2)).sum();
    let sxy: f64 = (0..x.len()).map(|k| w[k] * (x[k] - mx) * (y[k] - my)).sum();
    let slope = sxy / sxx;
    let res = gcv_one(&x, &y, Some(&w), Some(1e12)).unwrap();
    assert!((res.edf[0] - 2.0).abs() < 1e-5, "edf {}", res.edf[0]);
    for &xv in &x {
        let g = gcv_eval(&x, &res, 16, 0, xv).0;
        let want = my + slope * (xv - mx);
        assert!((g - want).abs() <= 1e-6, "line at {xv}: {g} vs {want}");
    }
}

#[test]
fn gcv_edf_decreases_and_ends_are_natural() {
    let (x, y, w) = gcv_data();
    let n = x.len();
    let mut last = f64::INFINITY;
    for e in -8..=8 {
        let lam = 10f64.powi(e);
        let res = gcv_one(&x, &y, Some(&w), Some(lam)).unwrap();
        assert!(res.edf[0] < last, "lam {lam}: edf {} not below {last}", res.edf[0]);
        last = res.edf[0];
        let scale = x
            .iter()
            .map(|&xv| gcv_eval(&x, &res, 16, 0, xv).2.abs())
            .fold(1.0f64, f64::max);
        for end in [x[0], x[n - 1]] {
            let d2 = gcv_eval(&x, &res, 16, 0, end).2;
            assert!(
                d2.abs() <= 1e-9 * scale,
                "lam {lam}: f'' at {end} = {d2} (scale {scale})"
            );
        }
    }
}

#[test]
fn gcv_bank_matches_single_sets() {
    let n = 50;
    let x = gcv_xs(n);
    let noise = [0.02, 0.1, 0.5];
    let sets: Vec<Vec<f64>> = noise
        .iter()
        .enumerate()
        .map(|(s, &a)| {
            (0..n)
                .map(|j| gcv_signal(x[j]) + a * gcv_noise(100 + s as u64, j))
                .collect()
        })
        .collect();
    let w: Vec<f64> = (0..n).map(|j| 0.5 + (j % 4) as f64 * 0.5).collect();
    let stride = 16;
    let mut ys = vec![0.0; n * stride];
    for j in 0..n {
        for s in 0..stride {
            ys[j * stride + s] = sets[s % 3][j];
        }
    }
    let bank = gcv_both(&x, &ys, stride, Some(&w), None).unwrap();
    for s in 0..stride {
        let single = gcv_one(&x, &sets[s % 3], Some(&w), None).unwrap();
        let (a, b) = (bank.lambda[s], single.lambda[0]);
        assert!(
            (a - b).abs() <= 1e-6 * a.abs().max(b.abs()),
            "set {s}: lambda {a} vs {b}"
        );
        assert!((bank.edf[s] - single.edf[0]).abs() <= 1e-6, "set {s}: edf");
        for &xv in &[x[0], 0.37, 1.1, 2.2, x[n - 1]] {
            let (f, ..) = gcv_eval(&x, &bank, stride, s, xv);
            let (g, ..) = gcv_eval(&x, &single, 16, 0, xv);
            assert!((f - g).abs() <= 1e-7, "set {s} at {xv}: {f} vs {g}");
        }
    }
    assert!(
        bank.lambda[0] < bank.lambda[1] && bank.lambda[1] < bank.lambda[2],
        "{:?}",
        &bank.lambda[..3]
    );
}

#[test]
fn gcv_errors() {
    let y = [0.0, 1.0, 0.5, 2.0];
    let x = [0.0, 1.0, 2.0, 3.0];
    let fit = |x: &[f64], y: &[f64], w: Option<&[f64]>| gcv_one(x, y, w, None).map(|_| ());
    assert_eq!(fit(&[0.0, 2.0, 1.0, 3.0], &y, None), Err(FitError::Unsorted));
    assert_eq!(fit(&[0.0, 1.0, 1.0, 3.0], &y, None), Err(FitError::Unsorted));
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let w = [1.0, bad, 1.0, 1.0];
        assert_eq!(fit(&x, &y, Some(&w)), Err(FitError::BadWeight), "weight {bad}");
    }
    assert_eq!(fit(&x[..2], &y[..2], None), Err(FitError::Underdetermined));
    assert!(fit(&x[..3], &y[..3], None).is_ok());
}

// ---- robust fitting ----

use thermite_splines::robust::{self, Loss, Robust};

/// Deterministic generator (Knuth MMIX LCG) with Box-Muller normals.
struct RbRng(u64);

impl RbRng {
    fn uniform(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * u.ln()).sqrt() * (TAU * v).cos()
    }
}

const RB_SIGMA: f64 = 0.05;

fn rb_truth(x: f64) -> f64 {
    (TAU * x).sin()
}

/// n samples of sin(2 pi x) on [0, 1] with N(0, sigma^2) noise. If `gross`,
/// about 10% of them get +-20 sigma added. Returns (x, y, outlier flags).
fn rb_data(n: usize, seed: u64, gross: bool) -> (Vec<f64>, Vec<f64>, Vec<bool>) {
    let mut rng = RbRng(seed);
    let x: Vec<f64> = (0..n).map(|k| k as f64 / (n - 1) as f64).collect();
    let mut y = Vec::new();
    let mut out = Vec::new();
    for &xk in &x {
        let mut v = rb_truth(xk) + RB_SIGMA * rng.normal();
        let o = gross && rng.uniform() < 0.1;
        if o {
            v += if rng.uniform() < 0.5 { 20.0 } else { -20.0 } * RB_SIGMA;
        }
        y.push(v);
        out.push(o);
    }
    (x, y, out)
}

/// One data set copied into every lane of a stride-16 bank.
fn rb_replicate(y: &[f64]) -> Vec<f64> {
    let mut ys = vec![0.0; y.len() * 16];
    for (j, &v) in y.iter().enumerate() {
        ys[j * 16..(j + 1) * 16].fill(v);
    }
    ys
}

#[allow(clippy::too_many_arguments)]
#[thermite::dispatch(V, outline)]
fn rb_call<V: SplineVector<Element = f64>>(
    x: &[f64],
    ys: &[f64],
    stride: usize,
    sets: usize,
    lam: Option<f64>,
    loss: Loss<f64>,
    iters: usize,
) -> Result<Robust<f64, SmoothingSpline<f64>>, FitError> {
    robust::robust_smoothing_spline::<V>(x, ys, stride, sets, None, lam, loss, iters)
}

fn rb_fit(
    x: &[f64],
    ys: &[f64],
    stride: usize,
    sets: usize,
    lam: Option<f64>,
    loss: Loss<f64>,
) -> Robust<f64, SmoothingSpline<f64>> {
    thermite::dispatch_dyn!(for<S> |x: &[f64],
                                    ys: &[f64],
                                    stride: usize,
                                    sets: usize,
                                    lam: Option<f64>,
                                    loss: Loss<f64>|
            -> Result<Robust<f64, SmoothingSpline<f64>>, FitError> {
        rb_call::<f64xN>(x, ys, stride, sets, lam, loss, 60)
    })
    .unwrap()
}

/// Plain GCV smoothing spline of one data set, wide only.
fn rb_plain(x: &[f64], y: &[f64], lam: Option<f64>) -> SmoothingSpline<f64> {
    let ys = rb_replicate(y);
    thermite::dispatch_dyn!(for<S> |x: &[f64],
                                    ys: &[f64],
                                    lam: Option<f64>|
            -> Result<SmoothingSpline<f64>, FitError> {
        gcv_call::<f64xN>(x, ys, 16, None, lam)
    })
    .unwrap()
}

/// Max |fit - truth| over 300 points of [0, 1].
fn rb_err(knots: &[f64], col: &[f64]) -> f64 {
    let sp = Spline::<_, _, Monomial>::new(NonUniform::new(knots), col);
    (0..300)
        .map(|i| {
            let xv = i as f64 / 299.0;
            (sp.eval(S64::splat(xv)).extract::<0>() - rb_truth(xv)).abs()
        })
        .fold(0.0, f64::max)
}

fn rb_set_err(x: &[f64], coeffs: &[f64], s: usize) -> f64 {
    rb_err(x, &column(coeffs, 16, s))
}

#[test]
fn robust_outliers_do_not_pull_the_fit() {
    let n = 400;
    let (x, y, out) = rb_data(n, 12345, true);
    let (_, yc, _) = rb_data(n, 12345, false);
    // lambda from GCV on the clean twin of the data.
    let lam = rb_plain(&x, &yc, None).lambda[0];
    let ys = rb_replicate(&y);
    for lam in [Some(lam), None] {
        let plain = rb_plain(&x, &y, lam);
        let ep = rb_set_err(&x, &plain.coeffs, 0);
        for (name, loss) in [("huber", Loss::<f64>::huber()), ("tukey", Loss::<f64>::tukey())] {
            let r = rb_fit(&x, &ys, 16, 1, lam, loss);
            let er = rb_set_err(&x, &r.fit.coeffs, 0);
            eprintln!(
                "{name} lam={lam:?}: robust {er:.4} plain {ep:.4} (sigma {RB_SIGMA}) iters {}",
                r.iterations
            );
            // Huber still passes outliers at weight ~0.07, so it is looser.
            // With lambda re-chosen by GCV the residual weight also lets lambda
            // shrink, so Huber/None improves on plain by less (1.7x measured).
            let (bound, ratio) = match (name, lam.is_some()) {
                ("huber", true) => (1.5, 3.0),
                ("huber", false) => (3.0, 1.3),
                _ => (1.0, 3.0),
            };
            assert!(er <= bound * RB_SIGMA, "{name} {lam:?}: robust error {er}");
            assert!(er < ep / ratio, "{name} {lam:?}: robust {er} vs plain {ep}");
            assert!(
                r.converged && r.iterations >= 1 && r.iterations < 60,
                "{name}: iterations {}",
                r.iterations
            );
            let rho = column(&r.rho, 16, 0);
            let (mut n_in, mut in_hi, mut n_out, mut out_lo) = (0, 0, 0, 0);
            for k in 0..n {
                if out[k] {
                    n_out += 1;
                    let limit = if name == "tukey" { 1e-5 } else { 0.2 };
                    if rho[k] <= limit {
                        out_lo += 1;
                    }
                } else {
                    n_in += 1;
                    if rho[k] > 0.5 {
                        in_hi += 1;
                    }
                }
            }
            assert_eq!(out_lo, n_out, "{name}: every outlier down-weighted");
            assert!(in_hi as f64 > 0.9 * n_in as f64, "{name}: inliers kept {in_hi}/{n_in}");
        }
    }
}

#[test]
fn robust_scale_is_mad_of_the_noise() {
    // Statistical: n = 400, fixed seed. MAD over 10% contaminated residuals
    // runs about 15% above the inlier sigma, so the band is 25%.
    let (x, y, _) = rb_data(400, 777, true);
    let ys = rb_replicate(&y);
    for loss in [Loss::<f64>::huber(), Loss::tukey()] {
        let r = rb_fit(&x, &ys, 16, 1, None, loss);
        let s = r.scale[0];
        eprintln!("scale {s:.4} vs {RB_SIGMA}");
        assert!((s - RB_SIGMA).abs() <= 0.25 * RB_SIGMA, "scale {s}");
    }
}

#[test]
fn robust_without_outliers_matches_plain() {
    let (x, y, _) = rb_data(400, 4242, false);
    let ys = rb_replicate(&y);
    let plain = rb_plain(&x, &y, None);
    let pcol = column(&plain.coeffs, 16, 0);
    let psp = Spline::<_, _, Monomial>::new(NonUniform::new(&x), &pcol);
    for (name, loss) in [("huber", Loss::<f64>::huber()), ("tukey", Loss::<f64>::tukey())] {
        let r = rb_fit(&x, &ys, 16, 1, None, loss);
        let rcol = column(&r.fit.coeffs, 16, 0);
        let rsp = Spline::<_, _, Monomial>::new(NonUniform::new(&x), &rcol);
        let d = (0..300)
            .map(|i| {
                let xv = i as f64 / 299.0;
                (psp.eval(S64::splat(xv)).extract::<0>() - rsp.eval(S64::splat(xv)).extract::<0>()).abs()
            })
            .fold(0.0, f64::max);
        eprintln!("{name}: robust vs plain max diff {d:.4}");
        assert!(d <= 0.5 * RB_SIGMA, "{name}: diff {d}");
        assert!(r.converged);
        let rho = column(&r.rho, 16, 0);
        if name == "huber" {
            let ones = rho.iter().filter(|&&v| v == 1.0).count();
            let mean = rho.iter().sum::<f64>() / rho.len() as f64;
            assert!(ones as f64 > 0.7 * rho.len() as f64, "rho==1 fraction {ones}");
            assert!(mean > 0.9 && rho.iter().all(|&v| v > 0.3), "huber rho mean {mean}");
        }
    }
}

#[test]
fn robust_bank_matches_single_sets() {
    let n = 400;
    let (x, y0, _) = rb_data(n, 99, true);
    let (_, y1, _) = rb_data(n, 100, false);
    let stride = 16;
    let mut ys = vec![0.0; n * stride];
    for k in 0..n {
        for s in 0..stride {
            ys[k * stride + s] = if s == 1 { y1[k] } else { y0[k] };
        }
    }
    let loss = Loss::<f64>::huber();
    let bank = rb_fit(&x, &ys, stride, 2, None, loss);
    for (s, y) in [(0usize, &y0), (1, &y1)] {
        let single = rb_fit(&x, &rb_replicate(y), 16, 1, None, loss);
        assert!(bank.converged && single.converged);
        let scale = single.fit.coeffs.iter().fold(1.0f64, |a, &v| a.max(v.abs()));
        for i in 0..single.fit.coeffs.len() / stride {
            let (a, b) = (bank.fit.coeffs[i * stride + s], single.fit.coeffs[i * stride]);
            // The loop stops when every set's weights move < 1e-6, so a
            // bank can run extra rounds for its slowest set: agreement is
            // to that stopping tolerance, not to rounding.
            assert!((a - b).abs() <= 1e-5 * scale, "set {s} coeff row {i}: {a} vs {b}");
        }
        let (ra, rb) = (column(&bank.rho, stride, s), column(&single.rho, stride, 0));
        for k in 0..n {
            assert!((ra[k] - rb[k]).abs() <= 1e-4, "set {s} rho {k}: {} vs {}", ra[k], rb[k]);
        }
        assert!(
            (bank.scale[s] - single.scale[0]).abs() <= 1e-5 * single.scale[0],
            "set {s} scale"
        );
        let (la, lb) = (bank.fit.lambda[s], single.fit.lambda[0]);
        assert!((la - lb).abs() <= 1e-3 * la.max(lb), "set {s} lambda {la} vs {lb}");
    }
    // The clean set keeps near-unit weights.
    let rho1 = column(&bank.rho, stride, 1);
    let mean = rho1.iter().sum::<f64>() / n as f64;
    assert!(mean > 0.9 && rho1.iter().all(|&v| v > 0.3), "clean set rho mean {mean}");
    // The outlier set is repaired.
    let e0 = rb_set_err(&x, &bank.fit.coeffs, 0);
    assert!(e0 <= 3.0 * RB_SIGMA, "outlier set error {e0}");
}

#[test]
fn robust_smooth_resists_outliers() {
    let n = 400;
    let (x, y, _) = rb_data(n, 2024, true);
    let s = n as f64 * RB_SIGMA * RB_SIGMA;
    let cap = 30;
    let plain = smooth::smooth::<S64>(&x, &y, 1, 1, None, s, cap).unwrap();
    for (name, loss) in [("huber", Loss::<f64>::huber()), ("tukey", Loss::<f64>::tukey())] {
        let r = robust::robust_smooth::<S64>(&x, &y, None, s, cap, loss, 30).unwrap();
        let (er, ep) = (
            rb_err(&r.fit.breaks, &r.fit.coeffs),
            rb_err(&plain.breaks, &plain.coeffs),
        );
        eprintln!(
            "{name}: segs {} (plain {}), err {er:.4} (plain {ep:.4}), iters {}, status {:?}",
            r.fit.segments(),
            plain.segments(),
            r.iterations,
            r.fit.status
        );
        assert!(r.fit.segments() <= plain.segments(), "{name}: segments");
        assert!(er < ep / 3.0, "{name}: robust {er} vs plain {ep}");
        // Huber keeps weight k/|u| (~0.07) on each 20-sigma outlier: those
        // spend ~3 budgets, so the cap binds and the loop need not settle.
        // The remaining checks are for Tukey, where outliers drop out.
        if name == "huber" {
            continue;
        }
        // The budget s = n sigma^2 allows 4 segments, whose bias for sin is ~2 sigma.
        assert!(er <= 2.5 * RB_SIGMA, "{name}: robust error {er}");
        assert_eq!(r.fit.status, SmoothStatus::Converged, "{name}");
        assert!(
            r.converged && r.iterations >= 1 && r.iterations < 60,
            "{name}: iterations {}",
            r.iterations
        );
        // Reweighted residual sum is within the budget tolerance (0.1%, doubled).
        let sp = Spline::<_, _, Monomial>::new(NonUniform::new(&r.fit.breaks), &r.fit.coeffs);
        let wrss: f64 = (0..n)
            .map(|k| r.rho[k] * (y[k] - sp.eval(S64::splat(x[k])).extract::<0>()).powi(2))
            .sum();
        assert!(
            (wrss - s).abs() <= 2e-3 * s,
            "{name}: reweighted rss {wrss} vs budget {s}"
        );
    }
}

/// A generous segment cap must not let the first fit chase the outliers so
/// closely that they are never down-weighted (the weights start from the
/// robust GCV fit).
#[test]
fn robust_smooth_generous_cap_still_resists() {
    let n = 400;
    let (x, y, _) = rb_data(n, 2024, true);
    let s = n as f64 * RB_SIGMA * RB_SIGMA;
    let r = robust::robust_smooth::<S64>(&x, &y, None, s, 100, Loss::<f64>::tukey(), 30).unwrap();
    let er = rb_err(&r.fit.breaks, &r.fit.coeffs);
    // Same bound as the cap-30 case: the budget's bias, ~2 sigma.
    assert!(er <= 2.5 * RB_SIGMA, "robust error {er} with cap 100");
    assert_eq!(r.fit.status, SmoothStatus::Converged);
}

// ---- jets of any order ----

#[test]
fn curve_jet_any_order_twisted_cubic() {
    // r = (x, x^2, x^3): r' = (1, 2x, 3x^2), r'' = (0, 2, 6x), r''' = (0, 0, 6), then 0.
    // r' x r'' = (6x^2, -6x, 2), (r' x r'') . r''' = 12, so
    // torsion = 12 / (36x^4 + 36x^2 + 4) = 3 / (9x^4 + 9x^2 + 1),
    // curvature = sqrt(36x^4 + 36x^2 + 4) / (1 + 4x^2 + 9x^4)^(3/2).
    let k = [-1.5, -0.4, 0.3, 0.9, 2.0];
    let cx = taylor(&k, |x| (x, 1.0, 0.0, 0.0));
    let cy = taylor(&k, |x| (x * x, 2.0 * x, 2.0, 0.0));
    let cz = taylor(&k, |x| (x * x * x, 3.0 * x * x, 6.0 * x, 6.0));
    let curve = SplineCurve::<_, _, Monomial, 3>::new(NonUniform::new(&k), [&cx, &cy, &cz]);
    for p in 0..=60 {
        let x = k[0] + (k[4] - k[0]) * p as f64 / 60.0;
        let want = [
            [x, x * x, x * x * x],
            [1.0, 2.0 * x, 3.0 * x * x],
            [0.0, 2.0, 6.0 * x],
            [0.0, 0.0, 6.0],
            [0.0; 3],
            [0.0; 3],
        ];
        let j = curve.jet::<6>(S64::splat(x));
        let scale = 1.0 + x.abs().powi(3);
        for (order, w) in want.iter().enumerate() {
            let got = j.derivative(order);
            for d in 0..3 {
                close_rel(
                    got[d].extract::<0>(),
                    w[d],
                    8.0 * scale,
                    &format!("x {x} order {order} coord {d}"),
                );
            }
        }
        let q = 9.0 * x.powi(4) + 9.0 * x * x + 1.0;
        close_rel(j.torsion().extract::<0>(), 3.0 / q, 8.0 * scale, "torsion");
        let s = 1.0 + 4.0 * x * x + 9.0 * x.powi(4);
        let kappa = (36.0 * x.powi(4) + 36.0 * x * x + 4.0).sqrt() / (s * s.sqrt());
        close_rel(j.curvature().extract::<0>(), kappa, 8.0 * scale, "curvature");
        // A lower order is the same computation truncated: bitwise equal.
        let j3 = curve.jet::<3>(S64::splat(x));
        for order in 0..3 {
            let (a, b) = (j3.coefficient(order), j.coefficient(order));
            for d in 0..3 {
                assert_eq!(a[d].extract::<0>(), b[d].extract::<0>(), "x {x} order {order}");
            }
        }
        let p1 = curve.jet::<1>(S64::splat(x)).position();
        for d in 0..3 {
            close_rel(p1[d].extract::<0>(), want[0][d], 8.0 * scale, "position via jet");
        }
    }
}

#[test]
fn jet_from_derivatives_round_trip() {
    // Orders 0-2 divide by 1, 1, 2: exact. Order 3 divides by 6 once, so
    // scaling back is within one rounding each way.
    let derivs = [
        [S64::splat(0.7)],
        [S64::splat(-1.3)],
        [S64::splat(5.1)],
        [S64::splat(2.9)],
    ];
    let j = Jet::<S64, 1, 4>::from_derivatives(derivs);
    assert_eq!(j.coefficient(2)[0].extract::<0>(), 2.55);
    for (k, d) in derivs.iter().enumerate() {
        let (got, want) = (j.derivative(k)[0].extract::<0>(), d[0].extract::<0>());
        if k < 3 {
            assert_eq!(got, want, "order {k}");
        } else {
            assert!(
                (got - want).abs() <= 2.0 * f64::EPSILON * want.abs(),
                "order {k}: {got} vs {want}"
            );
        }
    }
}
