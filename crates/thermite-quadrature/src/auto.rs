//! The automatic choice between the rules: [`Auto`], and the drivers behind it and
//! [`QuadraturePlanner`].

use thermite::prelude::*;

use super::adaptive::{Found, adaptive, rescale_factors};
use super::exp_sinh::per_lane as exp_sinh_per_lane;
use super::patterson::per_lane as patterson_per_lane;
use super::sinh_sinh::per_lane as sinh_sinh_per_lane;
use super::tanh_sinh::per_lane as tanh_sinh_per_lane;
use super::*;

/// Chooses the rule for itself: a [`QuadraturePlanner`] with no hints.
///
/// - One integral across lanes ([`QuadratureLanesIn`]): the interval is split into panels,
///   each starting on Gauss-Kronrod 15 and running whichever rule suits it. A panel whose
///   error drops fast is raised in place to 31 and 63 points, reusing every evaluation. One
///   whose error does not is bisected, which isolates an interior kink or peak. A panel at an
///   endpoint still converging slowly after a few bisections holds a singularity and switches
///   to tanh-sinh, and a tanh-sinh panel that stops converging is bisected in turn. The worst
///   panel is refined first. The thresholds are the policy's
///   ([`QuadraturePolicyParameters`]).
/// - Every lane its own integral ([`Quadrature`]): the lanes share their nodes, so they cannot
///   take different paths. Patterson runs first, through the policy's
///   [`patterson_levels`](QuadraturePolicyParameters::patterson_levels), stopping a lane as soon
///   as its error shrinks only algebraically. Tanh-sinh then runs if some lane needs it.
///
/// Infinite ends: per lane, [`ExpSinh`] (one end) or [`SinhSinh`] (both). Across lanes, each half
/// line is mapped onto a finite stretch (`$x = c \pm t/(1 - t)$`) and integrated adaptively with the
/// rest, so a kink out on a half line is found (and learned) like any other.
///
/// Everything but tanh-sinh is held to the accuracy tanh-sinh would deliver at the policy's
/// tolerance (see [`QuadraturePolicyParameters::squared`]).
#[derive(Clone, Copy, Debug, Default)]
pub struct Auto;

/// Patterson through `Q`'s last level, lanes that converge only algebraically stopped early.
#[inline(always)]
fn patterson_stage<Q, V, F>(f: &mut F, a: V, b: V) -> Integral<V, V::Mask>
where
    Q: QuadraturePolicy,
    V: QuadratureVector,
    F: FnMut(V, V, V) -> V,
{
    const {
        assert!(
            2 <= Q::PARAMS.patterson_levels && Q::PARAMS.patterson_levels <= 6,
            "patterson_levels is 2 to 6"
        )
    };
    thermite::const_match! { Q::PARAMS.patterson_levels;
        2 => patterson_per_lane::<Q, V, _, 2, 2, true, true>(f, a, b),
        3 => patterson_per_lane::<Q, V, _, 2, 3, true, true>(f, a, b),
        4 => patterson_per_lane::<Q, V, _, 2, 4, true, true>(f, a, b),
        5 => patterson_per_lane::<Q, V, _, 2, 5, true, true>(f, a, b),
        _ => patterson_per_lane::<Q, V, _, 2, 6, true, true>(f, a, b),
    }
}

/// `x` where `m`, else `y`, field by field.
#[inline(always)]
#[thermite::no_panic]
fn pick<V: QuadratureVector>(m: V::Mask, x: Integral<V, V::Mask>, y: Integral<V, V::Mask>) -> Integral<V, V::Mask> {
    Integral {
        value: m.select(x.value, y.value),
        error: m.select(x.error, y.error),
        l1: m.select(x.l1, y.l1),
        levels: x.levels.max(y.levels),
        converged: (m & x.converged) | (y.converged & !m),
        outcome: if ((m & x.converged) | (y.converged & !m)).all() {
            Outcome::Converged
        } else {
            x.outcome.worse(y.outcome)
        },
    }
}

/// One segment per lane: [`ExpSinh`] where one end is infinite, [`SinhSinh`] where both are,
/// [`finite_segment`] elsewhere. Each rule runs only if some lane needs it, and the lanes it does
/// not take contribute nothing to it.
#[inline(always)]
fn segment<Q, V, F>(f: &mut F, a: V, b: V, singular: bool) -> Integral<V, V::Mask>
where
    Q: QuadraturePolicy,
    V: QuadratureVector,
    F: FnMut(V, V, V) -> V,
{
    // An unused breakpoint may sit on an infinite end. That empty segment becomes [0, 0].
    let nowhere = a.cmp_eq(b) & a.abs().cmp_eq(V::INFINITY);
    let (a, b) = (nowhere.select(V::ZERO, a), nowhere.select(V::ZERO, b));
    let (a_inf, b_inf) = (a.abs().cmp_eq(V::INFINITY), b.abs().cmp_eq(V::INFINITY));
    let whole = a_inf & b_inf;
    let half = (a_inf | b_inf) & !whole;
    let bounded = !(a_inf | b_inf);
    if bounded.all() {
        return finite_segment::<Q, V, F>(f, a, b, singular);
    }
    let mut r = None;
    if bounded.any() {
        // An empty interval in the lanes it does not take: done from the start
        // ([`Levels::only`]).
        let (fa, fb) = (bounded.select(a, V::ZERO), bounded.select(b, V::ZERO));
        r = Some(finite_segment::<Q, V, F>(f, fa, fb, singular));
    }
    if half.any() {
        let h = exp_sinh_per_lane::<Q, V, _, 3, 10>(&mut *f, a, b);
        r = Some(match r {
            Some(r) => pick(half, h, r),
            None => h,
        });
    }
    if whole.any() {
        let w = sinh_sinh_per_lane::<Q, V, _, 3, 10>(&mut *f, a, b);
        r = Some(match r {
            Some(r) => pick(whole, w, r),
            None => w,
        });
    }
    match r {
        Some(r) => r,
        None => unreachable!("some lane has an infinite end"),
    }
}

/// Per lane, whether `f` just inside `a` or `b` (a couple of ulps, at least the smallest
/// normal) exceeds 64 times the mean `|f|` over `[a, b]` (`l1` over the width), as the
/// adaptive form's end-gap check judges a segment end ([`Panel::spike`](super::adaptive)).
/// Values that are not finite do not count (an end singularity the rules already see). One
/// call site, two passes.
#[inline(always)]
fn wild_ends<V, F>(f: &mut F, a: V, b: V, l1: V) -> V::Mask
where
    V: QuadratureVector,
    F: FnMut(V, V, V) -> V,
{
    let dir = b.cmp_ge(a).select(V::ONE, -V::ONE);
    let mean = l1 / (b - a).abs();
    let limit = mean * V::splat(<V::Element as FloatElement>::from_int(64));
    let mut wild = V::ZERO.cmp_lt(V::ZERO);
    let mut pass = 0;
    while pass < 2 {
        let (end, toward) = if pass == 0 { (a, dir) } else { (b, -dir) };
        let o = toward * off_centre(end);
        let y = f(end + o, end, o).component_abs();
        wild |= y.all_components_finite() & y.any_component_gt(limit);
        pass += 1;
    }
    wild & mean.cmp_gt(V::ZERO)
}

/// One finite segment per lane: tanh-sinh straight away where an end is singular, else
/// Patterson, then tanh-sinh for the lanes it leaves.
#[inline(always)]
fn finite_segment<Q, V, F>(f: &mut F, a: V, b: V, singular: bool) -> Integral<V, V::Mask>
where
    Q: QuadraturePolicy,
    V: QuadratureVector,
    F: FnMut(V, V, V) -> V,
{
    if singular {
        return tanh_sinh_per_lane::<Q, V, _, 3, 10>(f, a, b);
    }
    let first = patterson_stage::<Q, V, F>(f, a, b);
    // Patterson never samples near the ends: a value there far beyond the mean (a boundary
    // layer, a slow singularity) says its nodes missed what lies next to the end.
    let keep = first.converged & !wild_ends::<V, F>(f, a, b, first.l1);
    if keep.all() {
        return first;
    }
    let r = tanh_sinh_per_lane::<Q, V, _, 3, 10>(f, a, b);
    Integral {
        value: keep.select(first.value, r.value),
        error: keep.select(first.error, r.error),
        l1: keep.select(first.l1, r.l1),
        levels: r.levels,
        converged: keep | r.converged,
        // Tanh-sinh ran for the lanes Patterson left: its outcome is theirs.
        outcome: if (keep | r.converged).all() {
            Outcome::Converged
        } else {
            r.outcome
        },
    }
}

/// Every lane its own integral, over the segments between consecutive `ends`, summed. Lanes
/// whose sums overflow are retried on `f` scaled down, where `Q` allows, as in the adaptive
/// form ([`rescale_on_overflow`](QuadraturePolicyParameters::rescale_on_overflow)).
#[thermite::dispatch(V, outline)]
pub(super) fn planned_per_lane<Q, V, F>(f: F, ends: &[V], singular: &[bool]) -> Integral<V, V::Mask>
where
    Q: QuadraturePolicy,
    V: QuadratureVector,
    F: FnMut(V, V, V) -> V,
{
    let mut f = f;
    let mut scale = V::ONE;
    let mut retry: Option<(Integral<V, V::Mask>, V::Mask, V)> = None;
    loop {
        // One call site, so the retry runs the same instance. The integrand is a closure
        // argument, never `&mut f`: `impl FnMut for &mut F` does not inline into dispatched code.
        let r = planned_per_lane_scaled::<Q, V, _>(
            #[inline(always)]
            |x: V, e: V, o: V| f(x, e, o) * scale,
            ends,
            singular,
        );
        if let Some((first, blown, up)) = retry {
            return merge_rescaled::<V>(first, r, blown, up);
        }
        // A lane the rules gave up as overflowed keeps its last finite estimate: with the
        // outcome `Overflow`, every unconverged lane is retried (the outcome is not per lane).
        let overflowed = r.outcome == Outcome::Overflow;
        let finite = r.value.all_components_finite() & r.l1.all_components_finite();
        let blown = (!finite | V::ZERO.cmp_lt(if overflowed { V::ONE } else { V::ZERO })) & !r.converged;
        if !blown.any() || !Q::PARAMS.rescale_on_overflow {
            return r;
        }
        let (down, up) = rescale_factors::<V>();
        scale = blown.select(down, V::ONE);
        retry = Some((r, blown, up));
    }
}

/// The cold end of [`planned_per_lane`]'s retry: the `blown` lanes of `first` replaced by the
/// retry `r`, scaled back by `up`.
#[cold]
#[thermite::dispatch(V, outline)]
#[thermite::no_panic]
fn merge_rescaled<V: QuadratureVector>(
    first: Integral<V, V::Mask>,
    r: Integral<V, V::Mask>,
    blown: V::Mask,
    up: V,
) -> Integral<V, V::Mask> {
    let (value, error, l1) = (r.value * up, r.error * up, r.l1 * up);
    let fits = value.all_components_finite() & l1.all_components_finite();
    let converged = (blown & r.converged & fits) | (!blown & first.converged);
    let outcome = if converged.all() {
        Outcome::Converged
    } else if (blown & !fits).any() {
        Outcome::Overflow
    } else {
        // The retry ran the other lanes unchanged, so its outcome covers every lane.
        r.outcome
    };
    Integral {
        value: blown.select(value, first.value),
        error: blown.select(error, first.error),
        l1: blown.select(l1, first.l1),
        levels: r.levels.max(first.levels),
        converged,
        outcome,
    }
}

/// [`planned_per_lane`]'s segments, summed (the caller scales `f` for the overflow retry).
#[thermite::dispatch(V, outline)]
fn planned_per_lane_scaled<Q, V, F>(f: F, ends: &[V], singular: &[bool]) -> Integral<V, V::Mask>
where
    Q: QuadraturePolicy,
    V: QuadratureVector,
    F: FnMut(V, V, V) -> V,
{
    let mut f = f;
    let mut total = segment::<Q, V, _>(&mut f, ends[0], ends[1], singular[0] || singular[1]);
    if ends.len() == 2 {
        return total;
    }
    let mut value = Sum::zero();
    value.add(total.value);
    let mut i = 1;
    while i + 1 < ends.len() {
        let r = segment::<Q, V, _>(&mut f, ends[i], ends[i + 1], singular[i] || singular[i + 1]);
        value.add(r.value);
        total.error += r.error;
        total.l1 += r.l1;
        total.levels = total.levels.max(r.levels);
        total.converged &= r.converged;
        total.outcome = total.outcome.worse(r.outcome);
        i += 1;
    }
    total.value = value.value();
    total
}

/// Whether `x` is infinite.
#[inline(always)]
#[thermite::no_panic]
fn infinite<V: QuadratureVector>(x: V::Element) -> bool {
    V::splat(x).abs().cmp_eq(V::INFINITY).all()
}

/// `r`, negated for `descending` ends.
#[inline(always)]
#[thermite::no_panic]
fn oriented<V: QuadratureVector>(mut r: Integral<V::Element, bool>, descending: bool) -> Integral<V::Element, bool> {
    if descending {
        r.value = (-V::splat(r.value)).extract::<0>();
    }
    r
}

/// One integral across the lanes over the segments between consecutive `ends` (sorted either
/// way round, the outer ones possibly infinite), in one adaptive run in `scratch`: each half
/// line is mapped onto a finite stretch of a virtual line (see `HalfStretch`). Descending ends
/// run ascending, which the searches inside a panel assume, and the value is negated.
#[thermite::dispatch(V, outline)]
pub(super) fn planned_lanes<Q, V, F, S, const LEARN: bool>(
    scratch: &mut S,
    f: F,
    ends: &[V::Element],
    singular: &[bool],
) -> (Integral<V::Element, bool>, Found<V::Element>)
where
    Q: QuadraturePolicy,
    V: QuadratureVector,
    F: FnMut(V, V, V) -> V,
    S: Panels<V> + ?Sized,
{
    let mut f = f;
    let n = ends.len();
    let zero = V::ZERO.extract::<0>();
    let (first, last) = (V::splat(ends[0]), V::splat(ends[n - 1]));
    if first.cmp_eq(last).all() {
        // An empty interval: every node would sit on its end, where `f` is never sampled.
        let r = Integral {
            value: zero,
            error: zero,
            l1: zero,
            levels: 0,
            converged: true,
            outcome: Outcome::Converged,
        };
        return (r, Found::new(ends[0]));
    }
    let descending = last.cmp_lt(first).all();
    let mut up = [zero; MAX_BREAKPOINTS + 2];
    let mut up_singular = [false; MAX_BREAKPOINTS + 2];
    let mut i = 0;
    while i < n {
        let k = if descending { n - 1 - i } else { i };
        (up[i], up_singular[i]) = (ends[k], singular[k]);
        i += 1;
    }
    let (ends, singular) = (&up[..n], &up_singular[..n]);
    let (lo, hi) = (infinite::<V>(ends[0]), infinite::<V>(ends[n - 1]));
    if !lo && !hi {
        // A closure argument, never `&mut f`: `impl FnMut for &mut F` does not inline into
        // dispatched code.
        let (r, found) = adaptive::<Q, V, _, S, LEARN>(
            scratch,
            #[inline(always)]
            |x: V, e: V, o: V| f(x, e, o),
            ends,
            singular,
        );
        return (oriented::<V>(r, descending), found);
    }
    // Each half line maps onto a finite stretch of a virtual line, so one adaptive run covers
    // every segment and can subdivide (and learn) out on the half lines too.
    let lo_half = if lo {
        let c = if n == 2 && hi { zero } else { ends[1] };
        let dir = V::splat(ends[0]).cmp_gt(V::ZERO).select(V::ONE, -V::ONE);
        Some(HalfStretch::<V>::new(c, dir, half_scale::<V, _>(&mut f, c, dir)))
    } else {
        None
    };
    let hi_half = if hi {
        let c = if n == 2 && lo { zero } else { ends[n - 2] };
        let dir = V::splat(ends[n - 1]).cmp_gt(V::ZERO).select(V::ONE, -V::ONE);
        Some(HalfStretch::<V>::new(c, dir, half_scale::<V, _>(&mut f, c, dir)))
    } else {
        None
    };
    // The virtual ends: an infinite end becomes its stretch's far end. With both ends
    // infinite and nothing between, the stretches meet at 0.
    let mut virt = [zero; MAX_BREAKPOINTS + 3];
    let mut sing = [false; MAX_BREAKPOINTS + 3];
    let mut m = 0;
    if let Some(h) = lo_half {
        (virt[m], sing[m]) = (h.far, false);
        m += 1;
        if n == 2 && hi {
            (virt[m], sing[m]) = (zero, false);
            m += 1;
        }
    }
    let (from, to) = (lo as usize, n - hi as usize);
    let mut i = from;
    while i < to {
        (virt[m], sing[m]) = (ends[i], singular[i]);
        m += 1;
        i += 1;
    }
    if let Some(h) = hi_half {
        (virt[m], sing[m]) = (h.far, false);
        m += 1;
    }
    // The integrand on the virtual line, as a closure argument (a `let`-bound closure cannot
    // take `#[inline(always)]`).
    let (r, virtual_found) = adaptive::<Q, V, _, S, LEARN>(
        scratch,
        #[inline(always)]
        |v: V, e: V, o: V| {
            let (mut x, mut end, mut off, mut jac) = (v, e, o, V::ONE);
            if let Some(h) = hi_half {
                h.apply(v, e, o, &mut x, &mut end, &mut off, &mut jac);
            }
            if let Some(h) = lo_half {
                h.apply(v, e, o, &mut x, &mut end, &mut off, &mut jac);
            }
            f(x, end, off) * jac
        },
        &virt[..m],
        &sing[..m],
    );
    // Learned points back on the real line. A point at a stretch's far end is infinity.
    let mut found = Found::new(ends[0]);
    for p in virtual_found.as_slice() {
        let mut x = Some(p.x);
        if let (Some(h), Some(v)) = (hi_half, x) {
            x = h.real(v);
        }
        if let (Some(h), Some(v)) = (lo_half, x) {
            x = h.real(v);
        }
        if let Some(x) = x {
            found.merge(x, p.singular);
        }
    }
    (oriented::<V>(r, descending), found)
}

/// The length scale of the half line from `c` toward `dir` times infinity: the power of 4 `L`
/// at which `$L |f(c + \mathrm{dir}\, L)|$`, the mass per unit of `$\ln x$`, is largest over
/// `$4^{-K} .. 4^K$` (K = 32 in binary64, 16 in binary32), 1 if `f` is zero or not finite at
/// every probe. A half line maps its scale onto the middle of its stretch: a density centred
/// at 1000 or a decay over a microsecond would otherwise fall between the stretch's nodes
/// (at unit scale the first nodes sit near 0.004, 38 and 233) and integrate to an exact 0.
#[thermite::dispatch(V, outline)]
fn half_scale<V: QuadratureVector, F: FnMut(V, V, V) -> V>(f: &mut F, c: V::Element, dir: V) -> V::Element {
    let int = |k: LargeInt| V::splat(<V::Element as FloatElement>::from_int(k));
    let narrow =
        <V as FloatConsts>::EPSILON.cmp_gt(V::splat(<V::Element as FloatElement>::from_ratio(1, 10_000_000_000)));
    let k_max = if narrow.all() { 16 } else { 32 };
    let (four, quarter) = (int(4), V::ONE / int(4));
    // 4^-K, and lane l of `step` at 4^l (exact: powers of 2).
    let mut s = V::ONE;
    let mut k = 0;
    while k < k_max {
        s *= quarter;
        k += 1;
    }
    let mut step = V::ONE;
    let mut l = 1;
    while l < V::LANES {
        step = V::prefix_mask(l).select(step, step * four);
        l += 1;
    }
    let mut lane_step = V::ONE;
    let mut l = 0;
    while l < V::LANES {
        lane_step *= four;
        l += 1;
    }
    let (mut best, mut best_mass, mut unit) = (V::ONE.extract::<0>(), V::ZERO.extract::<0>(), V::ZERO.extract::<0>());
    let cv = V::splat(c);
    let mut k = 0;
    while k <= 2 * k_max {
        let ls = s * step;
        let o = dir * ls;
        let mass = (ls * f(cv + o, cv, o).component_abs()).into_array();
        let la = ls.into_array();
        let mut l = 0;
        while l < V::LANES && k + l <= 2 * k_max {
            let m = V::splat(mass[l]);
            if m.is_finite().all() {
                if k + l == k_max {
                    unit = mass[l];
                }
                if m.cmp_gt(V::splat(best_mass)).all() {
                    (best, best_mass) = (la[l], mass[l]);
                }
            }
            l += 1;
        }
        s *= lane_step;
        k += V::LANES;
    }
    // Unit scale unless the mass there is negligible next to the best: most integrands keep
    // their usual nodes, and a slowly decaying or divergent tail (mass flat or rising) is
    // left alone.
    if V::splat(unit).cmp_ge(V::splat(best_mass) / int(1024)).all() {
        V::ONE.extract::<0>()
    } else {
        best
    }
}

/// A half line from the finite end `c` toward `dir` (`$\pm 1$`) times infinity, mapped onto the
/// virtual stretch from `c` to `far = c + dir w`: at `$t = |v - c| / w \in [0, 1)$` the real point
/// is `$c + \mathrm{dir}\, L\, t / (1 - t)$` (`L` the scale from [`half_scale`], a power of 2),
/// and `$dx = L\, dv / (w (1 - t)^2)$`. `far` and `w` are exact (`w` is 1, or `|c|` when that is
/// larger), and the integrand's offsets give `t` and `1 - t` exactly near both ends.
#[derive(Clone, Copy)]
struct HalfStretch<V: QuadratureVector> {
    c: V::Element,
    far: V::Element,
    w: V::Element,
    scale: V::Element,
    dir: V,
}

#[thermite::no_panic_all]
impl<V: QuadratureVector> HalfStretch<V> {
    #[inline(always)]
    fn new(c: V::Element, dir: V, scale: V::Element) -> Self {
        let cv = V::splat(c);
        let far = cv + dir * cv.abs().max(V::ONE);
        HalfStretch {
            c,
            far: far.extract::<0>(),
            w: (far - cv).abs().extract::<0>(),
            scale,
            dir,
        }
    }

    /// Rewrites the virtual point `v` (with its segment end `e` and offset `o`) in the lanes
    /// that lie on this stretch: the real point, its end and offset, and the Jacobian.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn apply(&self, v: V, e: V, o: V, x: &mut V, end: &mut V, off: &mut V, jac: &mut V) {
        let (c, far, w) = (V::splat(self.c), V::splat(self.far), V::splat(self.w));
        let on = ((v - c) * self.dir).cmp_gt(V::ZERO);
        // `t` and `1 - t`, each from the exact offset at its own end.
        let t = e.cmp_eq(c).select(o, v - c) * self.dir / w;
        let s = e.cmp_eq(far).select(-o, far - v) * self.dir / w;
        let u = V::splat(self.scale) * (t / s);
        *x = on.select(c + self.dir * u, *x);
        *end = on.select(c, *end);
        *off = on.select(self.dir * u, *off);
        *jac = on.select(V::splat(self.scale) / (w * s * s), *jac);
    }

    /// The real point of the virtual point `v` if it lies on this stretch (`None` at its far
    /// end, which is infinity), or `v` itself otherwise.
    #[inline(always)]
    fn real(&self, v: V::Element) -> Option<V::Element> {
        let (vv, c, far, w) = (V::splat(v), V::splat(self.c), V::splat(self.far), V::splat(self.w));
        if !((vv - c) * self.dir).cmp_gt(V::ZERO).all() {
            return Some(v);
        }
        if vv.cmp_eq(far).all() {
            return None;
        }
        let t = (vv - c) * self.dir / w;
        Some((c + self.dir * (V::splat(self.scale) * (t / (V::ONE - t)))).extract::<0>())
    }
}

impl Quadrature for Auto {
    #[inline(always)]
    fn integrate_with_offset<Q, V, F>(f: F, a: V, b: V) -> Integral<V, V::Mask>
    where
        Q: QuadraturePolicy,
        V: QuadratureVector,
        F: FnMut(V, V, V) -> V,
    {
        planned_per_lane::<Q, V, F>(f, &[a, b], &[false, false])
    }
}

impl QuadratureLanesIn for Auto {
    #[inline(always)]
    fn integrate_lanes_in_with_offset<Q, V, F, S>(
        scratch: &mut S,
        f: F,
        a: V::Element,
        b: V::Element,
    ) -> Integral<V::Element, bool>
    where
        Q: QuadraturePolicy,
        V: QuadratureVector,
        F: FnMut(V, V, V) -> V,
        S: Panels<V> + ?Sized,
    {
        planned_lanes::<Q, V, F, S, false>(scratch, f, &[a, b], &[false, false]).0
    }
}

#[cfg(feature = "alloc")]
impl QuadratureLanes for Auto {
    #[inline(always)]
    fn integrate_lanes_with_offset<Q, V, F>(f: F, a: V::Element, b: V::Element) -> Integral<V::Element, bool>
    where
        Q: QuadraturePolicy,
        V: QuadratureVector,
        F: FnMut(V, V, V) -> V,
    {
        let mut scratch = alloc::vec::Vec::new();
        Self::integrate_lanes_in_with_offset::<Q, V, F, _>(&mut scratch, f, a, b)
    }
}
