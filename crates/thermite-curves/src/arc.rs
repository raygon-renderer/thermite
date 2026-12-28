//! Arc length: the inverse arc-length map tables, and whole lengths.

use thermite::LargeInt;
use thermite::prelude::*;
use thermite_quadrature::{
    DefaultQuadrature, GaussKronrod, Integral, MAX_BREAKPOINTS, Outcome, Panel, Panels, Quadrature, QuadraturePlanner,
    QuadraturePolicy,
};

use thermite_geometry::soa::prim::vector::VectorOps as _;

use crate::util::{shift_up, store_lanes};
use crate::{Curve, CurveAt, CurveVector};

/// The rule [`arc_length`](crate::arc_length) integrates each interval with: one 15-point
/// Gauss-Kronrod panel, no refinement, so the cost is fixed while `|K - G|`
/// still gives an error estimate.
pub type ArcRule = GaussKronrod<15, 0>;

/// Panels [`curve_length_between`] keeps on the stack.
const STACK_PANELS: usize = 64;

/// Intervals in the arc-length table for `subdivisions` per segment, saturated at
/// `usize::MAX` (which no table accepts).
#[inline(always)]
pub fn arc_length_intervals<E, const D: usize>(curve: &impl Curve<D, E>, subdivisions: usize) -> usize {
    curve.segments().saturating_mul(subdivisions)
}

/// Asserts that a table of `m` intervals is not empty, that its `4 m` coefficients can
/// be looked up, and that the interval indices are exact in `E`.
#[inline(always)]
pub(crate) fn assert_interval_count<E: FloatElement>(m: usize) {
    assert!(m > 0, "no intervals");
    assert!(m <= i32::MAX as usize / 4, "too many intervals");
    assert!(
        (m as thermite::LargeUInt) < E::MAX_LARGE_UINT,
        "interval count not exact in the element type"
    );
}

/// Builds the inverse arc-length map `s -> x`, for constant-speed motion:
/// writes `m + 1` knots `s_knots` (cumulative length, `s_knots[0] = 0`) and
/// `4 m` per-segment cubic Hermite coefficients `(x0, h x0', x1, h x1')`
/// (`h` the interval length in `s`), `m` = [`arc_length_intervals`]. Returns
/// the total length as an [`Integral`]: `value` is the length, `error` the
/// summed error estimate of the intervals, `converged` whether every interval
/// met the tolerance. In `thermite-splines` the tables are
/// `Spline<NonUniform, CubicHermite>` data, and any [`ParamMap`](crate::ParamMap)
/// evaluating them works with [`frames_by_length`](crate::frames_by_length).
///
/// Each segment is split into `subdivisions` equal parameter intervals, one
/// per lane, and the speed `|r'(x)|` integrated over each with [`ArcRule`]
/// (fixed cost, still an error estimate) at [`DefaultQuadrature`]. See
/// [`arc_length_with`] for another rule or policy. The inverse map
/// interpolates `x` with slopes `$\mathrm{d}x/\mathrm{d}s = 1 / |r'|$`, so its error falls as the
/// fourth power of the interval length.
///
/// One table serves every lane, so the curve takes scalar parameters
/// (`CurveAt<V, D, V::Element>`), and it must not stop (`r' = 0`) anywhere on it.
///
/// # Panics
///
/// If `subdivisions` is zero, there are more than `i32::MAX / 4` intervals or
/// more than the element type counts exactly (`2^24` for `f32`), the output
/// lengths are wrong, or an interval has zero length.
#[inline(always)]
pub fn arc_length<V: CurveVector, const D: usize>(
    curve: &impl CurveAt<V, D, V::Element>,
    subdivisions: usize,
    s_knots: &mut [V::Element],
    coeffs: &mut [V::Element],
) -> Integral<V::Element, bool> {
    arc_length_with::<V, ArcRule, DefaultQuadrature, D>(curve, subdivisions, s_knots, coeffs)
}

/// [`arc_length`] with rule `R` (every lane its own interval) and quadrature
/// policy `Q`.
#[inline(always)]
pub fn arc_length_with<V: CurveVector, R: Quadrature, Q: QuadraturePolicy, const D: usize>(
    curve: &impl CurveAt<V, D, V::Element>,
    subdivisions: usize,
    s_knots: &mut [V::Element],
    coeffs: &mut [V::Element],
) -> Integral<V::Element, bool> {
    arc_length_table::<V, _, R, Q, D>(curve, subdivisions, s_knots, coeffs)
}

#[inline(always)]
fn arc_length_table<V: CurveVector, C: CurveAt<V, D, V::Element>, R: Quadrature, Q: QuadraturePolicy, const D: usize>(
    curve: &C,
    subdivisions: usize,
    s_knots: &mut [V::Element],
    coeffs: &mut [V::Element],
) -> Integral<V::Element, bool> {
    assert!(subdivisions > 0, "at least one subdivision");
    let m = arc_length_intervals(curve, subdivisions);
    assert_interval_count::<V::Element>(m);
    assert_eq!(s_knots.len(), m + 1, "s_knots needs m + 1 entries");
    assert_eq!(coeffs.len(), 4 * m, "coeffs needs 4 m entries");
    let r = arc_length_impl::<V, C, R, Q, D, false>(curve, subdivisions, s_knots, coeffs, &mut [], &mut []);
    assert!(s_knots.windows(2).all(|w| w[0] < w[1]), "an interval has zero length");
    r
}

#[thermite::dispatch(V, outline)]
fn arc_length_impl<
    V: CurveVector,
    C: CurveAt<V, D, V::Element>,
    R: Quadrature,
    Q: QuadraturePolicy,
    const D: usize,
    const FORWARD: bool,
>(
    curve: &C,
    subdivisions: usize,
    s_knots: &mut [V::Element],
    coeffs: &mut [V::Element],
    x_knots: &mut [V::Element],
    forward: &mut [V::Element],
) -> Integral<V::Element, bool> {
    let m = arc_length_intervals(curve, subdivisions);
    let sub = V::splat(V::Element::from_int(subdivisions as LargeInt));
    let inv_sub = V::ONE / sub;
    let last = V::splat(V::Element::from_int(m as LargeInt));
    s_knots[0] = V::Element::ZERO;
    let mut carry = V::ZERO;
    let (mut error, mut l1) = (V::ZERO, V::ZERO);
    let (mut levels, mut converged, mut outcome) = (0, true, Outcome::Converged);
    // The speed may jump at a segment join, where a curve evaluates its next piece. An
    // interval ending on one takes its end speed this far inside, past the rounding of any
    // parameter in the domain.
    let ends = curve.breakpoint(V::ZERO).abs() + interval_boundary(curve, last, sub, inv_sub).abs();
    let inset = ends * V::splat(V::Element::EPSILON * V::Element::from_int(16));
    let mut b = 0;
    while b < m {
        let count = (m - b).min(V::LANES);
        // Lanes past the end take the empty interval at the end.
        let j = (V::indexed() + V::splat(V::Element::from_int(b as LargeInt))).min(last);
        let (xa, xb) = (
            interval_boundary(curve, j, sub, inv_sub),
            interval_boundary(curve, (j + V::ONE).min(last), sub, inv_sub),
        );
        let dx = xb - xa;
        let r = R::integrate::<Q, V, _>(
            #[inline(always)]
            |x: V| speed_at(curve, x),
            xa,
            xb,
        );
        (error, l1) = (error + r.error, l1 + r.l1);
        levels = levels.max(r.levels);
        converged &= r.converged.all();
        outcome = outcome.worse(r.outcome);
        let len = r.value;
        let s = len.prefix_sum() + carry;
        store_lanes(s, s_knots, b + 1, count);
        let s_start = shift_up(s, 1, carry);
        carry = s.reverse().broadcast::<0>();
        let next = j + V::ONE;
        let at_join = (((next + V::HALF) * inv_sub).floor() * sub).cmp_eq(next);
        let inside = xb - inset.min(dx * V::HALF);
        let sb = speed_at(curve, at_join.select(inside, xb));
        let sa = speed_at(curve, xa);
        let (da, db) = (len / sa, len / sb);
        let rows = V::interleave_radix_by::<4, 1>([xa, da, xb, db]);
        let total = 4 * count;
        for_each_coord!(@ [0, 1, 2, 3], q => {
            let done = q * V::LANES;
            if done < total {
                store_lanes(rows[q], coeffs, 4 * b + done, total - done);
            }
        });
        if const { FORWARD } {
            // x -> s: values s, slopes ds/dx = |r'| scaled by the interval width.
            store_lanes(xb, x_knots, b + 1, count);
            let rows = V::interleave_radix_by::<4, 1>([s_start, dx * sa, s, dx * sb]);
            for_each_coord!(@ [0, 1, 2, 3], q => {
                let done = q * V::LANES;
                if done < total {
                    store_lanes(rows[q], forward, 4 * b + done, total - done);
                }
            });
        }
        b += V::LANES;
    }
    if const { FORWARD } {
        x_knots[0] = curve.breakpoint(V::ZERO).extract::<0>();
    }
    Integral {
        value: s_knots[m],
        error: error.sum_elements(),
        l1: l1.sum_elements(),
        levels,
        converged,
        outcome,
    }
}

/// [`arc_length`] plus the forward map `x -> s` (distance along the curve at
/// a parameter) from the same samples: `x_knots` gets the `m + 1` interval
/// boundaries and `forward` the `4 m` cubic Hermite coefficients
/// `(s0, h s0', s1, h s1')`, `h` the interval width in `x` and `s' = |r'|`.
/// `inverse` is `arc_length`'s `coeffs`. Returns the total length, as
/// `arc_length` does.
///
/// # Panics
///
/// As [`arc_length`], for every output.
#[inline(always)]
pub fn arc_length_maps<V: CurveVector, const D: usize>(
    curve: &impl CurveAt<V, D, V::Element>,
    subdivisions: usize,
    s_knots: &mut [V::Element],
    inverse: &mut [V::Element],
    x_knots: &mut [V::Element],
    forward: &mut [V::Element],
) -> Integral<V::Element, bool> {
    arc_length_maps_with::<V, ArcRule, DefaultQuadrature, D>(curve, subdivisions, s_knots, inverse, x_knots, forward)
}

/// [`arc_length_maps`] with rule `R` and policy `Q`.
#[inline(always)]
pub fn arc_length_maps_with<V: CurveVector, R: Quadrature, Q: QuadraturePolicy, const D: usize>(
    curve: &impl CurveAt<V, D, V::Element>,
    subdivisions: usize,
    s_knots: &mut [V::Element],
    inverse: &mut [V::Element],
    x_knots: &mut [V::Element],
    forward: &mut [V::Element],
) -> Integral<V::Element, bool> {
    arc_length_maps_table::<V, _, R, Q, D>(curve, subdivisions, s_knots, inverse, x_knots, forward)
}

#[inline(always)]
fn arc_length_maps_table<
    V: CurveVector,
    C: CurveAt<V, D, V::Element>,
    R: Quadrature,
    Q: QuadraturePolicy,
    const D: usize,
>(
    curve: &C,
    subdivisions: usize,
    s_knots: &mut [V::Element],
    inverse: &mut [V::Element],
    x_knots: &mut [V::Element],
    forward: &mut [V::Element],
) -> Integral<V::Element, bool> {
    assert!(subdivisions > 0, "at least one subdivision");
    let m = arc_length_intervals(curve, subdivisions);
    assert_interval_count::<V::Element>(m);
    assert_eq!(s_knots.len(), m + 1, "s_knots needs m + 1 entries");
    assert_eq!(x_knots.len(), m + 1, "x_knots needs m + 1 entries");
    assert_eq!(inverse.len(), 4 * m, "inverse needs 4 m entries");
    assert_eq!(forward.len(), 4 * m, "forward needs 4 m entries");
    let r = arc_length_impl::<V, C, R, Q, D, true>(curve, subdivisions, s_knots, inverse, x_knots, forward);
    assert!(s_knots.windows(2).all(|w| w[0] < w[1]), "an interval has zero length");
    r
}

/// The length of `curve` over its whole domain, per lane. See
/// [`curve_length_between`]. The default body of [`CurveAt::length`].
#[inline(always)]
pub fn curve_length<V: CurveVector, S: IntoVector<V>, K: CurveAt<V, D, S>, const D: usize>(
    curve: &K,
) -> Integral<V, V::Mask> {
    let n = V::splat(V::Element::from_int(curve.segments() as LargeInt));
    let (lo, hi) = (curve.breakpoint(V::ZERO), curve.breakpoint(n));
    if const { <S as IntoVector<V>>::IS_VECTOR } {
        length_lanes::<V, S, K, D>(curve, lo, hi)
    } else {
        splat_integral(length_spread::<V, S, K, D>(curve, lo.extract::<0>(), hi.extract::<0>()))
    }
}

/// The length of `curve` from parameter `a` to `b` per lane (negative where
/// `b < a`), `$\int_a^b |r'(x)|\,dx$`, with its error estimate, at
/// [`DefaultQuadrature`](thermite_quadrature::DefaultQuadrature).
///
/// The domain is split at the segment joins, so no rule has to find a kink
/// there. When the curve's parameters and both ends are scalar, every lane
/// has the same integral: it is computed once with its nodes spread across
/// the lanes (thermite-quadrature's adaptive `Auto`, panels on the stack) and
/// splatted. Otherwise each lane integrates its own curve over its own range.
#[inline(always)]
pub fn curve_length_between<
    V: CurveVector,
    S: IntoVector<V>,
    K: CurveAt<V, D, S>,
    A: IntoVector<V>,
    B: IntoVector<V>,
    const D: usize,
>(
    curve: &K,
    a: A,
    b: B,
) -> Integral<V, V::Mask> {
    let (a, b): (V, V) = (a.into_vector(), b.into_vector());
    if const { <S as IntoVector<V>>::IS_VECTOR || A::IS_VECTOR || B::IS_VECTOR } {
        length_lanes::<V, S, K, D>(curve, a, b)
    } else {
        splat_integral(length_spread::<V, S, K, D>(curve, a.extract::<0>(), b.extract::<0>()))
    }
}

/// `i` in every lane, as a breakpoint index.
#[inline(always)]
#[thermite::no_panic]
fn index_v<V: CurveVector>(i: usize) -> V {
    V::splat(V::Element::from_int(i as LargeInt))
}

/// The length of two pieces laid end to end.
#[inline(always)]
#[thermite::no_panic]
pub(crate) fn sum_integral<V: CurveVector>(p: Integral<V, V::Mask>, q: Integral<V, V::Mask>) -> Integral<V, V::Mask> {
    Integral {
        value: p.value + q.value,
        error: p.error + q.error,
        l1: p.l1 + q.l1,
        levels: p.levels.max(q.levels),
        converged: p.converged & q.converged,
        outcome: p.outcome.worse(q.outcome),
    }
}

/// The length of `n` copies of one piece.
#[inline(always)]
#[thermite::no_panic]
pub(crate) fn repeat_integral<V: CurveVector>(r: Integral<V, V::Mask>, n: usize) -> Integral<V, V::Mask> {
    let k = V::splat(V::Element::from_int(n as LargeInt));
    Integral {
        value: r.value * k,
        error: r.error * k,
        l1: r.l1 * k,
        ..r
    }
}

/// A closed-form length (error 0, converged).
#[inline(always)]
#[thermite::no_panic]
pub(crate) fn exact_integral<V: CurveVector>(len: V) -> Integral<V, V::Mask> {
    Integral {
        value: len,
        error: V::ZERO,
        l1: len.abs(),
        levels: 0,
        converged: V::ZERO.cmp_eq(V::ZERO),
        outcome: Outcome::Converged,
    }
}

/// One integral's result in every lane.
#[inline(always)]
#[thermite::no_panic]
fn splat_integral<V: CurveVector>(r: Integral<V::Element, bool>) -> Integral<V, V::Mask> {
    let all = V::ZERO.cmp_eq(V::ZERO);
    Integral {
        value: V::splat(r.value),
        error: V::splat(r.error),
        l1: V::splat(r.l1),
        levels: r.levels,
        converged: if r.converged { all } else { !all },
        outcome: r.outcome,
    }
}

/// Every lane its own `$\int_a^b |r'|$`: segments taken [`MAX_BREAKPOINTS`]` + 1`
/// at a time, each run a per-lane planner whose ends and joins are clamped
/// into the lane's range (a lane the run misses gets an empty interval).
#[thermite::dispatch(V, outline)]
fn length_lanes<V: CurveVector, S: IntoVector<V>, K: CurveAt<V, D, S>, const D: usize>(
    curve: &K,
    a: V,
    b: V,
) -> Integral<V, V::Mask> {
    let flip = b.cmp_lt(a);
    let (lo, hi) = (flip.select(b, a), flip.select(a, b));
    let all = V::ZERO.cmp_eq(V::ZERO);
    let mut total = Integral {
        value: V::ZERO,
        error: V::ZERO,
        l1: V::ZERO,
        levels: 0,
        converged: all,
        outcome: Outcome::Converged,
    };
    let n = curve.segments();
    let mut g = 0;
    while g < n {
        let end = (g + MAX_BREAKPOINTS + 1).min(n);
        // The first and last runs reach the range's own ends, which may lie past the domain.
        let s0 = if g == 0 { lo } else { curve.breakpoint(index_v(g)).max(lo).min(hi) };
        let s1 = if end == n { hi } else { curve.breakpoint(index_v(end)).max(lo).min(hi) };
        if s0.cmp_lt(s1).any() {
            let mut plan = QuadraturePlanner::new(s0, s1);
            let mut i = g + 1;
            while i < end {
                plan = plan.breakpoint(curve.breakpoint(index_v(i)).max(lo).min(hi));
                i += 1;
            }
            let r = plan.integrate::<DefaultQuadrature, _>(
                #[inline(always)]
                |x: V| speed_at(curve, x),
            );
            total = sum_integral(total, r);
        }
        g = end;
    }
    total.value = flip.select(-total.value, total.value);
    total
}

/// One `$\int_a^b |r'|$` across the lanes (the curve is scalar), split at the
/// segment joins inside `(a, b)`: every [`MAX_BREAKPOINTS`] joins close one
/// planner's run.
#[inline(always)]
fn length_spread<V: CurveVector, S: IntoVector<V>, K: CurveAt<V, D, S>, const D: usize>(
    curve: &K,
    a: V::Element,
    b: V::Element,
) -> Integral<V::Element, bool> {
    let mut scratch = [Panel::<V>::default(); STACK_PANELS];
    length_spread_impl::<V, S, K, [Panel<V>], D>(curve, a, b, &mut scratch[..])
}

#[thermite::dispatch(V, outline)]
fn length_spread_impl<
    V: CurveVector,
    S: IntoVector<V>,
    C: CurveAt<V, D, S>,
    P: Panels<V> + ?Sized,
    const D: usize,
>(
    curve: &C,
    a: V::Element,
    b: V::Element,
    scratch: &mut P,
) -> Integral<V::Element, bool> {
    let flip = b < a;
    let (lo, hi) = if flip { (b, a) } else { (a, b) };
    let mut total = Integral {
        value: V::Element::ZERO,
        error: V::Element::ZERO,
        l1: V::Element::ZERO,
        levels: 0,
        converged: true,
        outcome: Outcome::Converged,
    };
    let mut joins = [lo; MAX_BREAKPOINTS];
    let (mut k, mut start) = (0, lo);
    let mut i = 1;
    while i < curve.segments() {
        let x = curve
            .breakpoint(V::splat(V::Element::from_int(i as LargeInt)))
            .extract::<0>();
        i += 1;
        if x <= start || x >= hi {
            continue;
        }
        if k == MAX_BREAKPOINTS {
            total = join(
                total,
                length_run::<V, S, C, P, D>(curve, start, x, &joins[..k], scratch),
            );
            (start, k) = (x, 0);
            continue;
        }
        joins[k] = x;
        k += 1;
    }
    total = join(
        total,
        length_run::<V, S, C, P, D>(curve, start, hi, &joins[..k], scratch),
    );
    if flip {
        total.value = -total.value;
    }
    total
}

/// One planner run over `[a, b]` with breakpoints `joins`.
#[inline(always)]
fn length_run<V: CurveVector, S: IntoVector<V>, C: CurveAt<V, D, S>, P: Panels<V> + ?Sized, const D: usize>(
    curve: &C,
    a: V::Element,
    b: V::Element,
    joins: &[V::Element],
    scratch: &mut P,
) -> Integral<V::Element, bool> {
    let mut plan = QuadraturePlanner::new(a, b);
    let mut i = 0;
    while i < joins.len() {
        plan = plan.breakpoint(joins[i]);
        i += 1;
    }
    plan.integrate_lanes_in::<DefaultQuadrature, V, _, P>(
        scratch,
        #[inline(always)]
        |x: V| speed_at(curve, x),
    )
}

/// Two integrals over adjacent intervals as one.
#[inline(always)]
#[thermite::no_panic]
fn join<E: FloatElement>(p: Integral<E, bool>, q: Integral<E, bool>) -> Integral<E, bool> {
    Integral {
        value: p.value + q.value,
        error: p.error + q.error,
        l1: p.l1 + q.l1,
        levels: p.levels.max(q.levels),
        converged: p.converged && q.converged,
        outcome: p.outcome.worse(q.outcome),
    }
}

#[inline(always)]
fn speed_at<V: CurveVector, S: IntoVector<V>, C: CurveAt<V, D, S>, const D: usize>(curve: &C, x: V) -> V {
    let v = curve.jet::<2>(x).velocity();
    v.dot(&v).sqrt()
}

/// Parameter at arc-length interval boundary `j` (an integer in a float
/// vector): segment `floor(j / sub)`, then the fraction `(j mod sub) / sub` of it.
#[inline(always)]
pub(crate) fn interval_boundary<V: CurveVector, S: IntoVector<V>, C: CurveAt<V, D, S>, const D: usize>(
    curve: &C,
    j: V,
    sub: V,
    inv_sub: V,
) -> V {
    let seg = ((j + V::HALF) * inv_sub).floor();
    let frac = (j - seg * sub) * inv_sub;
    let lo = curve.breakpoint(seg);
    frac.mix(lo, curve.breakpoint(seg + V::ONE))
}
