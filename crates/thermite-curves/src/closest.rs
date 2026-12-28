//! Closest points on a curve: a coarse scan of a baked polyline, then a
//! safeguarded Newton refinement.

use thermite::prelude::*;

use crate::arc::interval_boundary;
use thermite_geometry::soa::prim::vector::VectorOps as _;

use crate::util::{index_from_float, load_window, store_lanes};
use crate::{CurveAt, CurveVector, Point};

/// Samples the curve for [`closest`]: `per_segment` evenly spaced parameters
/// per segment, `segments() * per_segment + 1` in all (both ends included),
/// written to `xs`, with the positions in `points` (one slice per
/// coordinate). Build it once and reuse it for every query. The curve takes
/// scalar parameters (`Curve<E, D>`).
///
/// # Panics
///
/// If `per_segment` is zero, an output has the wrong length, or there are more
/// samples than `i32::MAX` or than the element type counts exactly (`2^24` for
/// `f32`).
#[inline(always)]
pub fn bake_polyline<V: CurveVector, const D: usize>(
    curve: &impl CurveAt<V, D, V::Element>,
    per_segment: usize,
    xs: &mut [V::Element],
    points: [&mut [V::Element]; D],
) {
    assert!(per_segment > 0, "at least one sample per segment");
    let m = curve.segments().saturating_mul(per_segment).saturating_add(1);
    assert!(m <= i32::MAX as usize, "too many samples");
    assert!(
        (m as thermite::LargeUInt) < <V::Element as FloatElement>::MAX_LARGE_UINT,
        "sample count not exact in the element type"
    );
    assert_eq!(xs.len(), m, "xs needs segments * per_segment + 1 entries");
    assert!(points.iter().all(|p| p.len() == m), "one point per sample");
    bake_impl::<V, _, D>(curve, per_segment, xs, points);
}

#[thermite::dispatch(V, outline)]
fn bake_impl<V: CurveVector, C: CurveAt<V, D, V::Element>, const D: usize>(
    curve: &C,
    per_segment: usize,
    xs: &mut [V::Element],
    points: [&mut [V::Element]; D],
) {
    let m = xs.len();
    let sub = V::splat(V::Element::from_int(per_segment as thermite::LargeInt));
    let inv_sub = V::ONE / sub;
    let mut b = 0;
    while b < m {
        let count = (m - b).min(V::LANES);
        let j = V::indexed() + V::splat(V::Element::from_int(b as thermite::LargeInt));
        let x = interval_boundary(curve, j, sub, inv_sub);
        let p = curve.eval(x);
        store_lanes(x, xs, b, count);
        for_each_coord!(D, d => {
            store_lanes(p[d], points[d], b, count);
        });
        b += V::LANES;
    }
}

/// The parameter of the point on the curve closest to each query point
/// (`queries`, one slice per coordinate), and the squared distance to it.
/// Lanes are queries, and the curve takes scalar parameters
/// (`Curve<E, D>`).
///
/// `xs` / `points` is a polyline from [`bake_polyline`] (or any increasing
/// parameters with their positions). Each query takes the nearest polyline
/// sample, then refines with safeguarded Newton on
/// `$g(x) = (C(x) - q) \cdot C'(x)$` inside the bracket of the neighbouring
/// samples, falling back to bisection when a step leaves it. The answer is
/// never farther than the nearest sample. Sample densely enough that the true
/// closest point lies next to the nearest sample: a coarse polyline can lock
/// onto the wrong part of a curve that doubles back. Parameters stay within
/// `[xs[0], xs[last]]`, and a closed curve is not wrapped across its seam.
///
/// # Panics
///
/// If the polyline has fewer than two samples, too many (as [`bake_polyline`])
/// or mismatched lengths, or the query and output lengths differ.
#[inline(always)]
pub fn closest<V: CurveVector, const D: usize>(
    curve: &impl CurveAt<V, D, V::Element>,
    xs: &[V::Element],
    points: [&[V::Element]; D],
    queries: [&[V::Element]; D],
    x_out: &mut [V::Element],
    dist2_out: &mut [V::Element],
) {
    let m = xs.len();
    assert!(m >= 2, "at least two polyline samples");
    assert!(m <= i32::MAX as usize, "too many samples");
    assert!(
        (m as thermite::LargeUInt) < <V::Element as FloatElement>::MAX_LARGE_UINT,
        "sample count not exact in the element type"
    );
    assert!(points.iter().all(|p| p.len() == m), "one point per sample");
    let nq = x_out.len();
    assert!(
        queries.iter().all(|q| q.len() == nq),
        "every query coordinate needs one entry per output"
    );
    assert_eq!(dist2_out.len(), nq, "dist2_out needs one entry per query");
    closest_impl::<V, _, D>(curve, xs, points, queries, x_out, dist2_out);
}

/// Cap on the refinement steps after the coarse scan. It stops early once no
/// lane moves. Each step at least halves the bracket or takes a Newton step
/// inside it.
const REFINE_STEPS: usize = 16;

/// Squared distance from the queries to polyline sample `j`.
///
/// # Safety
///
/// `j` is below every `points[d].len()`.
#[inline(always)]
#[thermite::no_panic]
unsafe fn sample_d2<V: CurveVector, const D: usize>(points: &[&[V::Element]; D], j: usize, q: &Point<V, D>) -> V {
    let mut d2 = V::ZERO;
    for_each_coord!(D, d => {
        let e = V::splat(unsafe { *points[d].get_unchecked(j) }) - q[d];
        d2 = e.mul_adde(e, d2);
    });
    d2
}

#[thermite::dispatch(V, outline)]
fn closest_impl<V: CurveVector, C: CurveAt<V, D, V::Element>, const D: usize>(
    curve: &C,
    xs: &[V::Element],
    points: [&[V::Element]; D],
    queries: [&[V::Element]; D],
    x_out: &mut [V::Element],
    dist2_out: &mut [V::Element],
) {
    let m = xs.len();
    let nq = x_out.len();
    let last = V::splat(V::Element::from_int((m - 1) as thermite::LargeInt));
    let mut b = 0;
    while b < nq {
        let count = (nq - b).min(V::LANES);
        let mut q = Point::<V, D>::ZERO;
        for_each_coord!(D, d => {
            q[d] = load_window::<V>(queries[d], b as isize);
        });

        // Coarse: nearest polyline sample, lanes = queries. One running minimum
        // suffices: the loop is bound by the FP ports, not the select chain.
        let mut best = V::splat(V::Element::ORDER_MAX);
        let mut best_j = V::ZERO;
        let mut jv = V::ZERO;
        for j in 0..m {
            // SAFETY: j < m.
            let d2 = unsafe { sample_d2::<V, D>(&points, j, &q) };
            let closer = d2.cmp_lt(best);
            best = closer.select(d2, best);
            best_j = closer.select(jv, best_j);
            jv += V::ONE;
        }

        // Refine inside the neighbouring samples' bracket on
        // g(x) = (C(x) - q) . C'(x), which rises through 0 at a minimum.
        let lo_j = (best_j - V::ONE).max(V::ZERO);
        let hi_j = (best_j + V::ONE).min(last);
        // SAFETY: indices are integers in [0, m - 1].
        let (mut lo, mut hi, coarse_x) = unsafe {
            (
                V::lookup_unchecked(xs, index_from_float(lo_j)),
                V::lookup_unchecked(xs, index_from_float(hi_j)),
                V::lookup_unchecked(xs, index_from_float(best_j)),
            )
        };
        let mut x = coarse_x;
        let mut step = 0;
        while step < REFINE_STEPS {
            let x_prev = x;
            let jet = curve.jet::<3>(x);
            let (p, v, a) = (jet.position(), jet.velocity(), jet.acceleration());
            let e = p - q;
            let g = e.dot(&v);
            let gp = v.dot(&v) + e.dot(&a);
            let below = g.cmp_lt(V::ZERO);
            lo = below.select(x, lo);
            hi = below.select(hi, x);
            let xn = x - g / gp;
            let newton = gp.cmp_gt(V::ZERO) & xn.cmp_ge(lo) & xn.cmp_le(hi);
            x = newton.select(xn, (lo + hi) * V::HALF);
            step += 1;
            if x.cmp_eq(x_prev).all() {
                break;
            }
        }

        // Never worse than the coarse sample.
        let p = curve.eval(x);
        let mut d2 = V::ZERO;
        for_each_coord!(D, d => {
            let e = p[d] - q[d];
            d2 = e.mul_adde(e, d2);
        });
        let refined = d2.cmp_le(best);
        store_lanes(refined.select(x, coarse_x), x_out, b, count);
        store_lanes(refined.select(d2, best), dist2_out, b, count);
        b += V::LANES;
    }
}
