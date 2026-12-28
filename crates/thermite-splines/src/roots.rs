//! Roots, `f(x) = y`, extrema and exact bounds.
//!
//! Each segment is rewritten as a cubic `p(t)` in its local parameter
//! ([`ToMonomial`]), on the fly. The roots of `p'` (a stable quadratic, with
//! no cancellation) split `[0, 1]` into at most three monotone pieces. Each
//! holds at most one root of `p - y`, found by Newton steps safeguarded by
//! bisection. No cubic formula, which loses accuracy to cancellation. Lanes
//! are segments, and the variable number of roots per segment is written out
//! contiguously with [`compress_z`](thermite::vector::GenericVector::compress_z).

use thermite::math::PerLane;
use thermite::prelude::*;

use crate::convert::ToMonomial;
use crate::fetch;
use crate::spline::segment_coeffs;
use crate::{Basis, Knots, Spline, SplineCurve, SplineVector};
use thermite_curves::for_each_coord;
use thermite_curves::util::{index_from_float, index_splat, shift_up, store_lanes};

/// The coefficients of `p'`.
#[inline(always)]
#[thermite::no_panic]
fn derivative<V: SplineVector>(a: &[V; 4]) -> [V; 3] {
    let three: V = thermite::const_splat!(int <V::Element>: 3);
    [a[1], a[2] + a[2], a[3] * three]
}

/// The points in `[0, 1)` where `p'` changes sign, sorted, with absent ones
/// set to 1, and whether each is present.
#[inline(always)]
#[thermite::no_panic]
fn critical<V: FloatVector>(a: &[V; 4]) -> (V, V, V::Mask, V::Mask) {
    let three: V = thermite::const_splat!(int <V::Element>: 3);
    let four: V = thermite::const_splat!(int <V::Element>: 4);
    // p'(t) = qa t^2 + qb t + qc.
    let (qa, qb, qc) = (a[3] * three, a[2] + a[2], a[1]);
    let disc = qb.mul_adde(qb, -(four * qa * qc));
    // q = -(qb + sign(qb) sqrt(disc)) / 2, and the roots are q / qa and qc / q.
    // With qa = 0 the first is infinite and the second is the linear root.
    let q = -(qb + disc.max(V::ZERO).sqrt().copysign(qb)) * V::HALF;
    let (r1, r2) = (q / qa, qc / q);
    // A double root of p' (disc = 0) is no sign change. NaN fails every compare.
    let crossing = disc.cmp_gt(V::ZERO);
    let v1 = crossing & r1.cmp_ge(V::ZERO) & r1.cmp_lt(V::ONE);
    let v2 = crossing & r2.cmp_ge(V::ZERO) & r2.cmp_lt(V::ONE);
    let (r1, r2) = (v1.select(r1, V::ONE), v2.select(r2, V::ONE));
    let swap = r2.cmp_lt(r1);
    (
        swap.select(r2, r1),
        swap.select(r1, r2),
        (swap & v2) | v1.bitandnot(swap),
        (swap & v1) | v2.bitandnot(swap),
    )
}

/// Iteration cap for the root polish. A lane stops moving once converged.
const ROOT_STEPS: usize = 40;

/// The root of the monotone `p - y` on `[lo, hi)` in `active` lanes (others
/// return unspecified values).
#[inline(always)]
#[thermite::no_panic]
fn piece_root<V: SplineVector>(a: &[V; 4], y: V, active: V::Mask, mut lo: V, mut hi: V, flo: V, fhi: V) -> V {
    let da = derivative(a);
    let rising = fhi.cmp_gt(flo);
    // Regula falsi start, inside the bracket.
    let start = (lo - hi) * flo / (fhi - flo) + lo;
    let mut t = start.cmp_gt(lo).select(start.min(hi), lo);
    t = flo.cmp_eq(V::ZERO).select(lo, t);
    let mut step = 0;
    while step < ROOT_STEPS {
        let f = t.poly(PerLane(a)) - y;
        let d = t.poly(PerLane(&da));
        // The root is above t when f and the slope disagree in sign.
        let up = !(f.cmp_lt(V::ZERO) ^ rising);
        let done = f.cmp_eq(V::ZERO) | !active;
        lo = (up & !done).select(t, lo);
        hi = (!up & !done).select(t, hi);
        let tn = t - f / d;
        let newton = tn.cmp_ge(lo) & tn.cmp_le(hi);
        let next = newton.select(tn, (lo + hi) * V::HALF);
        let next = done.select(t, next);
        if next.cmp_eq(t).all() {
            break;
        }
        t = next;
        step += 1;
    }
    t
}

#[thermite::no_panic_all]
impl<E: FloatElement, K: Knots<E>, B: Basis + ToMonomial> Spline<'_, E, K, B> {
    /// Every `x` in [`Knots::domain`] (one period for wrapping knots) with
    /// `f(x) = y`, in increasing order, written to `out`. Returns how many
    /// there are. When that exceeds `out.len()`, `out` holds the first ones.
    ///
    /// A root shared by two segments is reported once. A root where `f`
    /// touches `y` without crossing (a double root) is found only if the
    /// extremum evaluates to exactly `y`. Use
    /// [`solve_tol`](Self::solve_tol) to accept near-touches.
    #[inline(always)]
    #[may_panic]
    pub fn solve<V: SplineVector<Element = E>>(&self, y: E, out: &mut [E]) -> usize {
        self.solve_tol::<V>(y, E::ZERO, out)
    }

    /// [`solve`](Self::solve), also reporting each extremum within `tol` of
    /// `y` as a root (once, at the extremum).
    #[inline(always)]
    #[may_panic]
    pub fn solve_tol<V: SplineVector<Element = E>>(&self, y: E, tol: E, out: &mut [E]) -> usize {
        assert_segments::<E>(self.knots().segments());
        solve_impl::<V, K, B>(self, y, tol, out)
    }

    /// The roots of `f`: [`solve`](Self::solve) with `y = 0`.
    #[inline(always)]
    #[may_panic]
    pub fn roots<V: SplineVector<Element = E>>(&self, out: &mut [E]) -> usize {
        self.solve::<V>(E::ZERO, out)
    }

    /// Every `x` where `f'` changes sign (local minima and maxima inside the
    /// domain, corners at the knots included), in increasing order. Not the
    /// domain ends, nor the seam of wrapping knots, nor a flat run of whole
    /// segments. Returns the count as [`solve`](Self::solve) does.
    #[inline(always)]
    #[may_panic]
    pub fn extrema<V: SplineVector<Element = E>>(&self, out: &mut [E]) -> usize {
        assert_segments::<E>(self.knots().segments());
        extrema_impl::<V, K, B>(self, out)
    }

    /// `(min, max)` of `f` over [`Knots::domain`] (one period for wrapping
    /// knots): exact, from the segment ends and interior extrema.
    #[inline(always)]
    #[may_panic]
    pub fn bounds<V: SplineVector<Element = E>>(&self) -> (E, E) {
        assert_segments::<E>(self.knots().segments());
        bounds_impl::<V, K, B>(self, &mut [], &mut [])
    }

    /// Per-segment `(min, max)` into `lo` / `hi` (one entry per segment),
    /// e.g. for culling. Returns the overall bounds.
    ///
    /// # Panics
    ///
    /// If `lo` or `hi` is not `segments()` long.
    #[inline(always)]
    #[may_panic]
    pub fn segment_bounds<V: SplineVector<Element = E>>(&self, lo: &mut [E], hi: &mut [E]) -> (E, E) {
        let n = self.knots().segments();
        assert_segments::<E>(n);
        assert!(lo.len() == n && hi.len() == n, "one bound per segment");
        bounds_impl::<V, K, B>(self, lo, hi)
    }
}

/// Segments `b .. b + LANES` as monomial cubics, their knots, and the mask of
/// real segments.
#[inline(always)]
#[thermite::no_panic]
fn segments_at<V: SplineVector, K: Knots<V::Element>, B: Basis + ToMonomial>(
    spline: &Spline<'_, V::Element, K, B>,
    b: usize,
) -> ([V; 4], V, V, V::Mask) {
    let n = spline.knots().segments();
    let count = (n - b).min(V::LANES);
    let valid = V::prefix_mask(count);
    let j = V::indexed() + V::splat(V::Element::from_int(b as thermite::LargeInt));
    // Lanes past the end read the last segment and are masked out.
    let last = V::splat(V::Element::from_int((n - 1) as thermite::LargeInt));
    let j = j.min(last);
    let c = segment_coeffs::<V, K, B, fetch::Transposed>(spline.coeffs(), index_from_float(j));
    let c = c.as_ref();
    let a = B::monomial([c[0], c[1], c[2], c[3]]);
    let k0 = spline.knots().knot_at(j);
    let k1 = spline.knots().knot_at(j + V::ONE);
    (a, k0, k1, valid)
}

/// Asserts that every segment index is exact in the element type and fits a lookup.
#[inline(always)]
fn assert_segments<E: FloatElement>(n: usize) {
    assert!(
        n <= i32::MAX as usize && (n as thermite::LargeUInt) < E::MAX_LARGE_UINT,
        "too many segments"
    );
}

/// The value each segment ends on, from its cubic `a`: the next segment's start value
/// where the two agree to rounding, so both judge a shared knot by the same number.
/// `ahead` is the start of the segment after the top lane, and `followed` the lanes
/// that have a next segment. A real jump keeps the cubic's own end.
#[inline(always)]
#[thermite::no_panic]
fn end_value<V: SplineVector>(a: &[V; 4], ahead: V, followed: V::Mask) -> V {
    let own = V::ONE.poly(PerLane(a));
    let iota = V::Unsigned::indexed();
    // The top lane reads an unspecified but safe value, replaced by `ahead`.
    let moved = a[0].permutev(iota + V::Unsigned::ONE);
    let top: V::Mask = iota.cmp_eq(index_splat::<V>(V::LANES - 1)).cast();
    let next = top.select(ahead, moved);
    let scale = a[0].abs() + a[1].abs() + a[2].abs() + a[3].abs();
    let tol = scale * V::splat(V::Element::EPSILON * V::Element::from_int(16));
    let shared = followed & (next - own).abs().cmp_le(tol);
    shared.select(next, own)
}

/// Writes the lanes of `v` under `keep` to `out[*pos..]`, in lane order, as
/// far as `out` has room, and advances `*pos` by the full count.
#[inline(always)]
fn emit<V: SplineVector>(v: V, keep: V::Mask, out: &mut [V::Element], pos: &mut usize) {
    let n = keep.count_set();
    if n == 0 {
        return;
    }
    let room = out.len().saturating_sub(*pos).min(n);
    if room > 0 {
        store_lanes(v.compress_z(keep), out, *pos, room);
    }
    *pos += n;
}

/// Interleaves three candidate vectors (and masks) into lane order: segment
/// `l`'s three candidates become consecutive, then emits them.
#[inline(always)]
fn emit3<V: SplineVector>(r: [V; 3], m: [V::Mask; 3], out: &mut [V::Element], pos: &mut usize) {
    let f = [
        m[0].select(V::ONE, V::ZERO),
        m[1].select(V::ONE, V::ZERO),
        m[2].select(V::ONE, V::ZERO),
    ];
    let rv = V::interleave_radix(r);
    let mv = V::interleave_radix(f);
    for_each_coord!(@ [0, 1, 2], q => {
        emit(rv[q], mv[q].cmp_ne(V::ZERO), out, pos);
    });
}

#[thermite::dispatch(V, outline)]
fn solve_impl<V: SplineVector, K: Knots<V::Element>, B: Basis + ToMonomial>(
    spline: &Spline<'_, V::Element, K, B>,
    y: V::Element,
    tol: V::Element,
    out: &mut [V::Element],
) -> usize {
    let n = spline.knots().segments();
    let (yv, tolv) = (V::splat(y), V::splat(tol));
    let mut pos = 0;
    let mut end_root = false;
    let mut b = 0;
    let mut segs = segments_at::<V, K, B>(spline, 0);
    while b < n {
        let (a, k0, k1, valid) = segs;
        let mut ahead = V::ZERO;
        if b + V::LANES < n {
            segs = segments_at::<V, K, B>(spline, b + V::LANES);
            ahead = segs.0[0].broadcast::<0>();
        }
        let followed = V::prefix_mask((n - 1 - b).min(V::LANES));
        let (e1, e2, v1, v2) = critical(&a);
        let (f0, f1) = (a[0] - yv, end_value(&a, ahead, followed) - yv);
        if b + V::LANES >= n {
            // The last segment's end, judged by the same cubic as its pieces.
            let last = V::indexed().cmp_eq(V::splat(V::Element::from_int((n - 1 - b) as thermite::LargeInt)));
            end_root = (last & f1.cmp_eq(V::ZERO)).any();
        }
        let (fe1, fe2) = (e1.poly(PerLane(&a)) - yv, e2.poly(PerLane(&a)) - yv);
        // Touching extrema snap to an exact root.
        let fe1 = (v1 & fe1.abs().cmp_le(tolv)).select(V::ZERO, fe1);
        let fe2 = (v2 & fe2.abs().cmp_le(tolv)).select(V::ZERO, fe2);
        // An absent extremum sits at t = 1, the segment's end.
        let (fe1, fe2) = (v1.select(fe1, f1), v2.select(fe2, f1));
        // Pieces [0, e1), [e1, e2), [e2, 1). A piece holds a root when it
        // starts on one, or crosses with its end not a root (the next piece
        // or segment owns that).
        let bounds = [(V::ZERO, e1, f0, fe1), (e1, e2, fe1, fe2), (e2, V::ONE, fe2, f1)];
        let mut r = [V::ZERO; 3];
        let mut m = [valid; 3];
        for_each_coord!(@ [0, 1, 2], p => {
            let (lo, hi, flo, fhi) = bounds[p];
            let crosses = (flo.cmp_lt(V::ZERO) ^ fhi.cmp_lt(V::ZERO)) & fhi.cmp_ne(V::ZERO);
            let has = lo.cmp_lt(hi) & (flo.cmp_eq(V::ZERO) | crosses);
            m[p] = m[p] & has;
            let t = piece_root(&a, yv, m[p], lo, hi, flo, fhi);
            r[p] = t.mix(k0, k1);
        });
        emit3(r, m, out, &mut pos);
        b += V::LANES;
    }
    // The far end of a bounded domain belongs to no half-open piece, and wrapping
    // knots report it as the start of the next period.
    if end_root && spline.knots().domain().1 < V::Element::ORDER_MAX {
        let x_end = spline
            .knots()
            .knot_at(V::splat(V::Element::from_int(n as thermite::LargeInt)));
        emit(x_end, V::prefix_mask(1), out, &mut pos);
    }
    pos
}

#[thermite::dispatch(V, outline)]
fn extrema_impl<V: SplineVector, K: Knots<V::Element>, B: Basis + ToMonomial>(
    spline: &Spline<'_, V::Element, K, B>,
    out: &mut [V::Element],
) -> usize {
    let n = spline.knots().segments();
    // A root of p' this close to a segment's end belongs to the knot there.
    let one_in = V::ONE - V::splat(V::Element::EPSILON * V::Element::from_int(64));
    let mut pos = 0;
    // The slope sign just before each segment's start. Zero (no sign) before the first.
    let mut carry = V::ZERO;
    let mut b = 0;
    while b < n {
        let (a, k0, k1, valid) = segments_at::<V, K, B>(spline, b);
        let (e1, e2, v1, v2) = critical(&a);
        let v1 = v1 & e1.cmp_gt(V::ZERO) & e1.cmp_lt(one_in);
        let v2 = v2 & e2.cmp_gt(V::ZERO) & e2.cmp_lt(one_in);
        // The slope just after the start: the first nonzero derivative there. Each
        // interior extremum flips it, so the count of flips stays consistent with the
        // signs on both sides of a knot however the roots round.
        let d = a[1].cmp_eq(V::ZERO).select(a[2], a[1]);
        let d = d.cmp_eq(V::ZERO).select(a[3], d);
        let start = d.cmp_gt(V::ZERO).select(V::ONE, d.cmp_lt(V::ZERO).select(V::NEG_ONE, V::ZERO));
        let end = (v1 ^ v2).select(-start, start);
        let before = shift_up(end, 1, carry);
        carry = end.reverse().broadcast::<0>();
        let knot = (before * start).cmp_lt(V::ZERO);
        let r = [k0, e1.mix(k0, k1), e2.mix(k0, k1)];
        let m = [valid & knot, valid & v1, valid & v2];
        emit3(r, m, out, &mut pos);
        b += V::LANES;
    }
    pos
}

#[thermite::dispatch(V, outline)]
fn bounds_impl<V: SplineVector, K: Knots<V::Element>, B: Basis + ToMonomial>(
    spline: &Spline<'_, V::Element, K, B>,
    lo_out: &mut [V::Element],
    hi_out: &mut [V::Element],
) -> (V::Element, V::Element) {
    let n = spline.knots().segments();
    let per_segment = !lo_out.is_empty();
    let mut lo_all = V::splat(V::Element::ORDER_MAX);
    let mut hi_all = V::splat(V::Element::ORDER_MIN);
    let mut b = 0;
    while b < n {
        let (a, _, _, valid) = segments_at::<V, K, B>(spline, b);
        // Absent critical points sit at t = 1, which is a candidate anyway.
        let (e1, e2, _, _) = critical(&a);
        let (p0, p1, pe1, pe2) = (
            a[0],
            V::ONE.poly(PerLane(&a)),
            e1.poly(PerLane(&a)),
            e2.poly(PerLane(&a)),
        );
        let lo = p0.min(p1).min(pe1.min(pe2));
        let hi = p0.max(p1).max(pe1.max(pe2));
        if per_segment {
            let count = (n - b).min(V::LANES);
            store_lanes(lo, lo_out, b, count);
            store_lanes(hi, hi_out, b, count);
        }
        lo_all = valid.select(lo.min(lo_all), lo_all);
        hi_all = valid.select(hi.max(hi_all), hi_all);
        b += V::LANES;
    }
    (lo_all.min_element(), hi_all.max_element())
}

#[thermite::no_panic_all]
impl<E: FloatElement, K: Knots<E> + Clone, B: Basis + ToMonomial, const D: usize> SplineCurve<'_, E, K, B, D> {
    /// The exact axis-aligned bounding box `(min, max)`, per coordinate
    /// [`Spline::bounds`].
    #[inline(always)]
    #[may_panic]
    pub fn bounds<V: SplineVector<Element = E>>(&self) -> ([E; D], [E; D]) {
        let (mut lo, mut hi) = ([E::ZERO; D], [E::ZERO; D]);
        for d in 0..D {
            (lo[d], hi[d]) = Spline::<E, K, B>::new(self.knots().clone(), self.coeffs()[d]).bounds::<V>();
        }
        (lo, hi)
    }

    /// Per-segment bounding boxes: `lo[d][i]`, `hi[d][i]` for coordinate `d`
    /// of segment `i`. Returns the whole curve's box.
    ///
    /// # Panics
    ///
    /// If any output slice is not `segments()` long.
    #[inline(always)]
    #[may_panic]
    pub fn segment_bounds<V: SplineVector<Element = E>>(
        &self,
        lo: [&mut [E]; D],
        hi: [&mut [E]; D],
    ) -> ([E; D], [E; D]) {
        let (mut blo, mut bhi) = ([E::ZERO; D], [E::ZERO; D]);
        for (d, (l, h)) in lo.into_iter().zip(hi).enumerate() {
            (blo[d], bhi[d]) = Spline::<E, K, B>::new(self.knots().clone(), self.coeffs()[d]).segment_bounds::<V>(l, h);
        }
        (blo, bhi)
    }
}
