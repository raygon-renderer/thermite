//! Panel storage for the adaptive forms, and the per-panel adaptive integrator behind
//! [`Auto`]'s one-integral form.

use thermite::{element::FloatElement, generic_array::GenericArray, prelude::*};

use super::points::Points;
use super::policy::nested_tolerance;
use super::tanh_sinh::{DEEPEST as TANH_SINH_DEEPEST, Running, row_lanes};
use super::*;

/// One subinterval of an adaptive integration: its ends, its current estimate, and enough of
/// its rule's state to refine it in place. Provide these as scratch ([`Panels`]). The
/// contents are internal.
pub struct Panel<V: QuadratureVector> {
    pub(super) a: V::Element,
    pub(super) b: V::Element,
    /// The segment between breakpoints holding the panel: offsets are taken from its ends.
    sa: V::Element,
    sb: V::Element,
    pub(super) value: V::Element,
    pub(super) l1: V::Element,
    /// The error estimate the totals use ([`scaled_error`] for nested panels), every
    /// component.
    pub(super) err: V::Element,
    /// The ranking key: `err`'s largest component.
    pub(super) key: CElem<V>,
    /// The unscaled difference of the last two estimates, which the decisions compare.
    raw: Elem<V>,
    /// `raw` before the last refinement: the previous level's, or the parent panel's.
    last: Elem<V>,
    /// Nested: each level's sums of `w f` and `w |f|`, unscaled. Tanh-sinh: the running
    /// sums (value and compensation, then the same for `|f|`), then the edge term.
    sums: [V::Element; 8],
    pub(super) kind: Kind,
    level: u8,
    pub(super) depth: u8,
    /// Bisections in a row in which this panel was the only slowly converging child: an
    /// interior singularity being closed in on. `u8::MAX` once a search for it failed.
    chain: u8,
    /// `f` at the panel's ends where sampled (bit 0 of `ends` for `fa`, bit 1 for `fb`): only
    /// ends inside the segment, from the bisection that made them.
    fa: V::Element,
    fb: V::Element,
    ends: u8,
    /// What a jump or kink in the end gaps may hide ([`end_gap`]), part of `err`.
    gap: V::Element,
    /// The Gauss-Kronrod 15 variation about the panel's mean, `$\int |f - \bar f|$`: a scale of
    /// the scaled estimate ([`panel_error`]).
    asc: V::Element,
    /// Tanh-sinh: its last level saw the sign of a divergent end (`Row::rising`).
    rising: bool,
    /// Nested: a node value was not finite (counted as 0), so the rules' agreement says nothing
    /// about what lies there: the error is infinite until bisection isolates it. Tanh-sinh: such
    /// a value away from the ends.
    pub(super) blind: bool,
    /// Nested, at a segment end: `f` just inside that end is far beyond anything the nodes saw
    /// ([`end_gap`]): tanh-sinh next, whose nodes crowd toward the ends.
    spike: bool,
}

/// The panel's interval, estimates and refinement state, for inspecting scratch after a run.
impl<V: QuadratureVector> core::fmt::Debug for Panel<V> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Panel")
            .field("a", &self.a)
            .field("b", &self.b)
            .field("kind", &self.kind)
            .field("level", &self.level)
            .field("depth", &self.depth)
            .field("value", &self.value)
            .field("l1", &self.l1)
            .field("err", &self.err)
            .field("raw", &self.raw)
            .field("last", &self.last)
            .field("asc", &self.asc)
            .field("gap", &self.gap)
            .finish()
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Kind {
    Nested,
    TanhSinh,
    /// No further refinement possible.
    Spent,
}

/// The most points one run learns.
pub(super) const MAX_FOUND: usize = 16;

/// What an adaptive run learned about the integrand: points that want to be breakpoints, each
/// marked singular or not (a kink or a jump).
pub(super) type Found<E> = Points<E, MAX_FOUND>;

/// Kinks and jumps among the final panels: nested panels at least `depth` bisections deep and
/// no shallower than their neighbours. Each gives the interval holding the feature (the panel
/// with its neighbours in the same segment) and that segment, for [`pin`]. Sorts `slots` by
/// position.
#[thermite::dispatch(V, outline)]
#[thermite::no_panic]
fn find_kinks<V: QuadratureVector>(slots: &mut [Panel<V>], depth: u8) -> ([[V::Element; 4]; MAX_FOUND], usize) {
    slots.sort_unstable_by(|x, y| x.a.partial_cmp(&y.a).unwrap_or(core::cmp::Ordering::Equal));
    let n = slots.len();
    let mut out = [[V::ZERO.extract::<0>(); 4]; MAX_FOUND];
    let mut count = 0;
    let mut i = 0;
    while i < n && count < MAX_FOUND {
        let p = slots[i];
        let d = p.depth;
        let (prev, next) = (
            if i > 0 { slots[i - 1].depth } else { 0 },
            if i + 1 < n { slots[i + 1].depth } else { 0 },
        );
        if p.kind == Kind::TanhSinh || d < depth || d < prev || d < next {
            i += 1;
            continue;
        }
        let same = |q: &Panel<V>| q.sa == p.sa && q.sb == p.sb && q.kind != Kind::TanhSinh;
        let (mut lo, mut hi) = (p.a, p.b);
        if i > 0 && same(&slots[i - 1]) {
            lo = slots[i - 1].a;
        }
        if i + 1 < n && same(&slots[i + 1]) {
            hi = slots[i + 1].b;
            // A neighbour as deep is the other half of the same feature.
            if next == d {
                i += 1;
                if i + 1 < n && same(&slots[i + 1]) {
                    hi = slots[i + 1].b;
                }
            }
        }
        out[count] = [lo, hi, p.sa, p.sb];
        count += 1;
        i += 1;
    }
    (out, count)
}

/// Narrows the kink or jump in `[lo, hi]` of segment `seg` to adjacent floats: bisection
/// keeping the half whose Gauss-Kronrod 15 estimates disagree more. The point, or `None` when
/// neither half shows a feature (both agree to rounding: it was smooth after all, or sits on
/// the midpoint, which is then the point).
#[thermite::dispatch(V, outline)]
fn pin<Q: QuadraturePolicy, V: QuadratureVector, F: FnMut(V, V, V) -> V>(
    f: &mut F,
    nest: &Nest<Elem<V>>,
    seg: &Geometry<V>,
    lo: V::Element,
    hi: V::Element,
) -> Option<V::Element> {
    let infinite = primal0(V::INFINITY);
    let eps = <Pr<V> as FloatConsts>::EPSILON * Pr::<V>::splat(<Elem<V> as FloatElement>::from_int(16));
    let (mut lo, mut hi) = (el::<V>(lo), el::<V>(hi));
    let mut iter = 0;
    while iter < 80 {
        iter += 1;
        let mid = lo + (hi - lo) * V::HALF;
        if mid.cmp_eq(lo).all() || mid.cmp_eq(hi).all() {
            return Some(lo.extract::<0>());
        }
        let l = start_nested::<Q, V, F>(f, nest, &seg.panel(lo, mid), 0, infinite, Ends::none());
        let r = start_nested::<Q, V, F>(f, nest, &seg.panel(mid, hi), 0, infinite, Ends::none());
        let (dl, dr) = (pr::<V>(l.raw), pr::<V>(r.raw));
        let scale = (pr::<V>(primal0(el::<V>(l.l1))) + pr::<V>(primal0(el::<V>(r.l1)))) * eps;
        if dl.max(dr).cmp_le(scale).all() {
            return if iter == 1 { None } else { Some(mid.extract::<0>()) };
        }
        if dl.cmp_ge(dr).all() {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Some(lo.extract::<0>())
}

#[thermite::no_panic_all]
impl<V: QuadratureVector> Clone for Panel<V> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

impl<V: QuadratureVector> Copy for Panel<V> {}

#[thermite::no_panic_all]
impl<V: QuadratureVector> Default for Panel<V> {
    #[inline(always)]
    fn default() -> Self {
        let z = V::ZERO.extract::<0>();
        let (zero, _) = zero_one::<V>();
        Panel {
            a: z,
            b: z,
            sa: z,
            sb: z,
            value: z,
            l1: z,
            err: z,
            key: <V::Component as NumericVector>::ZERO.extract::<0>(),
            raw: zero,
            last: zero,
            sums: [z; 8],
            kind: Kind::Spent,
            level: 0,
            depth: 0,
            chain: 0,
            fa: z,
            fb: z,
            ends: 0,
            gap: z,
            asc: z,
            rising: false,
            blind: false,
            spike: false,
        }
    }
}

/// Scratch for the adaptive forms: room for their [`Panel`]s. A slice or array caps the
/// subdivision at its length. With the `alloc` feature a `Vec` grows as needed (to 4096) and
/// keeps its allocation between calls.
pub trait Panels<V: QuadratureVector> {
    /// Makes room for `n` panels, or returns false if there is none.
    fn reserve_panels(&mut self, n: usize) -> bool;

    /// The panels.
    fn slots(&mut self) -> &mut [Panel<V>];
}

#[thermite::no_panic_all]
impl<V: QuadratureVector> Panels<V> for [Panel<V>] {
    #[inline(always)]
    fn reserve_panels(&mut self, n: usize) -> bool {
        n <= self.len()
    }

    #[inline(always)]
    fn slots(&mut self) -> &mut [Panel<V>] {
        self
    }
}

#[thermite::no_panic_all]
impl<V: QuadratureVector, const N: usize> Panels<V> for [Panel<V>; N] {
    #[inline(always)]
    fn reserve_panels(&mut self, n: usize) -> bool {
        n <= N
    }

    #[inline(always)]
    fn slots(&mut self) -> &mut [Panel<V>] {
        self
    }
}

/// The most panels a growable store takes.
#[cfg(feature = "alloc")]
const HEAP_PANELS: usize = 4096;

#[cfg(feature = "alloc")]
impl<V: QuadratureVector> Panels<V> for alloc::vec::Vec<Panel<V>> {
    #[inline(always)]
    fn reserve_panels(&mut self, n: usize) -> bool {
        if n > HEAP_PANELS {
            return false;
        }
        if n > self.len() {
            let grown = n.next_power_of_two().clamp(64, HEAP_PANELS);
            self.resize(grown, Panel::default());
        }
        true
    }

    #[inline(always)]
    #[thermite::no_panic]
    fn slots(&mut self) -> &mut [Panel<V>] {
        self
    }
}

/// A rule for one integral across the lanes that subdivides adaptively, keeping its
/// subintervals in caller-provided scratch. With the `alloc` feature these rules also
/// implement [`QuadratureLanes`], allocating the scratch themselves.
pub trait QuadratureLanesIn {
    /// As [`QuadratureLanes::integrate_lanes`], its subintervals kept in `scratch`.
    #[inline(always)]
    fn integrate_lanes_in<Q, V, F, S>(
        scratch: &mut S,
        mut f: F,
        a: V::Element,
        b: V::Element,
    ) -> Integral<V::Element, bool>
    where
        Q: QuadraturePolicy,
        V: QuadratureVector,
        F: FnMut(V) -> V,
        S: Panels<V> + ?Sized,
    {
        Self::integrate_lanes_in_with_offset::<Q, V, _, S>(
            scratch,
            #[inline(always)]
            move |x, _, _| f(x),
            a,
            b,
        )
    }

    /// As [`integrate_lanes_in`](QuadratureLanesIn::integrate_lanes_in), with `f` also given
    /// each point's nearer end and offset from it, as `f(x, end, offset)`.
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
        S: Panels<V> + ?Sized;
}

/// The result when the scratch cannot hold even the first panels.
#[inline(always)]
#[thermite::no_panic]
pub(super) fn no_room<V: QuadratureVector>() -> Integral<V::Element, bool> {
    let nan = V::NAN.extract::<0>();
    Integral {
        value: nan,
        error: nan,
        l1: nan,
        levels: 0,
        converged: false,
        outcome: Outcome::OutOfScratch,
    }
}

/// Element arithmetic through the vector type.
#[inline(always)]
#[thermite::no_panic]
fn el<V: QuadratureVector>(x: V::Element) -> V {
    V::splat(x)
}

#[inline(always)]
#[thermite::no_panic]
fn pr<V: QuadratureVector>(x: Elem<V>) -> Pr<V> {
    Pr::<V>::splat(x)
}

#[inline(always)]
#[thermite::no_panic]
fn primal0<V: QuadratureVector>(x: V) -> Elem<V> {
    x.to_primal().extract::<0>()
}

/// A plain element of `V`'s components.
pub(super) type CElem<V> = <<V as ComponentVector>::Component as GenericVector>::Element;

/// An error estimate's lane 0 for the totals, and its ranking key.
#[inline(always)]
#[thermite::no_panic]
pub(super) fn err_key<V: QuadratureVector>(err: V) -> (V::Element, CElem<V>) {
    (err.extract::<0>(), err.max_component().extract::<0>())
}

/// `x * k > y` in the primal element.
#[inline(always)]
#[thermite::no_panic]
fn exceeds<V: QuadratureVector>(x: Elem<V>, k: LargeInt, y: Elem<V>) -> bool {
    (pr::<V>(x) * pr::<V>(<Elem<V> as FloatElement>::from_int(k)))
        .cmp_gt(pr::<V>(y))
        .all()
}

type LaneArray<V, T> = GenericArray<T, <V as GenericVector>::Lanes>;

/// An empty panel covering `g`'s panel inside `g`'s segment.
#[inline(always)]
#[thermite::no_panic]
fn fresh<V: QuadratureVector>(g: &Geometry<V>, depth: u8, last: Elem<V>) -> Panel<V> {
    Panel {
        a: g.pa.extract::<0>(),
        b: g.pb.extract::<0>(),
        sa: g.a.extract::<0>(),
        sb: g.b.extract::<0>(),
        last,
        depth,
        ..Panel::default()
    }
}

/// What a new panel knows of `f` at its ends, for [`end_gap`]: each end's value where a
/// bisection sampled it (from inside the panel), and which to sample now ([`END_A`] or
/// [`END_B`], in the centre lane's second evaluation, which would only repeat the centre).
#[derive(Clone, Copy)]
struct Ends<T> {
    fa: Option<T>,
    fb: Option<T>,
    probe: u8,
}

#[thermite::no_panic_all]
impl<T> Ends<T> {
    /// Nothing known: a segment's own ends are never sampled.
    #[inline(always)]
    fn none() -> Self {
        Ends {
            fa: None,
            fb: None,
            probe: 0,
        }
    }
}

#[thermite::no_panic_all]
impl<V: QuadratureVector> Panel<V> {
    #[inline(always)]
    fn ends(&self) -> Ends<V::Element> {
        Ends {
            fa: (self.ends & END_A != 0).then_some(self.fa),
            fb: (self.ends & END_B != 0).then_some(self.fb),
            probe: 0,
        }
    }
}

/// What a jump or kink between a panel end and its outermost node may hide: no node samples
/// there, so the rules see a smooth function and agree. At an end where `f` is known, the
/// interpolants through the 15 and the 7 Gauss nodes miss it by `r15`, `r7` (`ext`: `p15(1)`,
/// `p15(-1)`, `p7(1)`, `p7(-1)`). A smooth `f` makes `r15` far smaller than `r7`, but a feature
/// in the gap fools both alike. Where `|r15| > |r7|/16` and above rounding, the end adds
/// `|r15|` times the gap: a jump of `|r15|` across it, the most the rules can have missed.
/// Rounding includes the points' own: a node or end off by an ulp of `x` moves `f` by
/// `slope` (the steepest node pair's) times it, which both interpolants miss alike too.
/// Primal only.
///
/// Also whether a segment end's sample is wild (beyond the 64 times the mean that counts): the
/// nodes missed what lies next to that end (a boundary layer, or a singularity the panel has
/// not yet felt), so the gap term is then the panel's whole `$L^1$` and the panel goes to
/// tanh-sinh ([`Panel::spike`]).
#[inline(always)]
#[thermite::no_panic]
fn end_gap<V: QuadratureVector>(
    g: &Geometry<V>,
    nest: &Nest<Elem<V>>,
    ext: [V::Element; 4],
    slope: Elem<V>,
    ends: Ends<V::Element>,
    l1: V::Element,
    raw: Elem<V>,
) -> (V::Element, bool) {
    let half = pr::<V>(primal0(g.half.abs()));
    // Every table has level 1's nodes, so the lookup always succeeds.
    let outer = nest.xc.get(nest.start[2].wrapping_sub(1));
    let gap = half * outer.map_or(Pr::<V>::ZERO, |&x| Pr::<V>::splat(x));
    // A few dozen ulp (the weights sum to about 4 in absolute value) of the panel's mean |f|,
    // of f(end), and of f's change over an ulp of x.
    let mean = pr::<V>(primal0(el::<V>(l1))) / (half + half);
    let ulps = <Pr<V> as FloatConsts>::EPSILON * Pr::<V>::splat(<Elem<V> as FloatElement>::from_int(64));
    #[inline(always)]
    #[thermite::no_panic]
    fn p<V: QuadratureVector>(e: V::Element) -> Pr<V> {
        pr::<V>(primal0(el::<V>(e)))
    }
    // Whether f(end) is within 64 times the panel's mean |f| (or the nodes saw only zeros).
    #[inline(always)]
    #[thermite::no_panic]
    fn tame<V: QuadratureVector>(e: V::Element, mean: Pr<V>) -> bool {
        p::<V>(e)
            .abs()
            .cmp_le(mean * Pr::<V>::splat(<Elem<V> as FloatElement>::from_int(64)))
            .all()
            || mean.cmp_eq(Pr::<V>::ZERO).all()
    }
    let sixteen = Pr::<V>::splat(<Elem<V> as FloatElement>::from_int(16));
    let moved = pr::<V>(slope) * pr::<V>(primal0(g.pa.abs().max(g.pb.abs())));
    let mut total = Pr::<V>::ZERO;
    // At a segment end the sample sits just inside it ([`sample_ends`]). There an end
    // singularity makes it far larger than anything the nodes saw, and it says nothing about a
    // jump: only a value within 64 times the panel's mean |f| (or any, where the nodes saw only
    // zeros) counts, and only where the rules agree better than the gap term (`raw`): a panel
    // still resolving an oscillation fools the extrapolation without hiding anything in the gap.
    let at = [g.pa.cmp_eq(g.a).all(), g.pb.cmp_eq(g.b).all()];
    let mut spike = false;
    for (k, (fe, p15, p7)) in [(ends.fa, ext[1], ext[3]), (ends.fb, ext[0], ext[2])]
        .into_iter()
        .enumerate()
    {
        if let Some(fe) = fe
            && at[k]
            && !tame::<V>(fe, mean)
        {
            spike = true;
        }
        if let Some(fe) = fe
            && (!at[k] || tame::<V>(fe, mean))
        {
            let pe = p::<V>(fe);
            let (r15, r7) = ((pe - p::<V>(p15)).abs(), (pe - p::<V>(p7)).abs());
            let fooled = (r15 * sixteen).cmp_gt(r7) & r15.cmp_gt(ulps * (mean + pe.abs() + moved));
            let hidden = if at[k] { pr::<V>(raw).cmp_lt(r15 * gap) } else { fooled };
            total += (fooled & hidden).select(r15, Pr::<V>::ZERO);
        }
    }
    if spike {
        return (l1, true);
    }
    (V::from_primal(total * gap).extract::<0>(), false)
}

/// `f` just inside the segment `g`'s ends (the float beside each, [`beside`]), each `None`
/// where not finite: what the end-gap check of the segment's first panel compares against, so
/// a jump within the gap next to a segment end (where no node reaches) is seen. One call.
#[thermite::dispatch(V, outline)]
fn sample_ends<V: QuadratureVector, F: FnMut(V, V, V) -> V>(f: &mut F, g: &Geometry<V>) -> Ends<V::Element> {
    let (in_a, in_b) = (beside::<V>(g.a).1, beside::<V>(g.b).0);
    // Lane 0 at `a`, the rest at `b`. One lane takes a second pass (one call site either way).
    let passes = if V::LANES >= 2 { 1 } else { 2 };
    let (mut ya, mut yb) = (V::NAN, V::NAN);
    let mut pass = 0;
    while pass < passes {
        let lane0 = if pass == 0 {
            V::prefix_mask(1)
        } else {
            V::ZERO.cmp_lt(V::ZERO)
        };
        let x = lane0.select(in_a, in_b);
        let end = lane0.select(g.a, g.b);
        let y = f(x, end, x - end);
        if pass == 0 {
            let a = y.into_array();
            ya = V::splat(a[0]);
            yb = V::splat(a[V::LANES - 1]);
        } else {
            yb = y;
        }
        pass += 1;
    }
    #[inline(always)]
    #[thermite::no_panic]
    fn pick<V: QuadratureVector>(v: V) -> Option<V::Element> {
        if v.all_components_finite().all() {
            Some(v.extract::<0>())
        } else {
            None
        }
    }
    Ends {
        fa: pick(ya),
        fb: pick(yb),
        probe: 0,
    }
}

/// The floats just below and just above `x` (lane 0), in every lane: where a panel end shared
/// by two panels is sampled for each, so each sees its own side of a jump sitting on it. At
/// least the smallest normal away: next to 0 the neighbours are subnormal, which flushing
/// math reads as 0 itself.
#[inline(always)]
#[thermite::no_panic]
fn beside<V: QuadratureVector>(x: V) -> (V, V) {
    let p = primal0(x);
    let tiny = <Pr<V> as SignedVector>::MIN_POSITIVE;
    (
        V::from_primal(pr::<V>(<Elem<V> as FloatElement>::next_down(p)).min(pr::<V>(p) - tiny)),
        V::from_primal(pr::<V>(<Elem<V> as FloatElement>::next_up(p)).max(pr::<V>(p) + tiny)),
    )
}

/// [`Panel::ends`] bits: `fa` known, `fb` known.
const END_A: u8 = 1;
const END_B: u8 = 2;

/// A new panel on `g` at Gauss-Kronrod 15: the 7-point Gauss rule and its Kronrod extension
/// from one set of evaluations, with every later level's sums started, and its end gaps
/// checked where its ends are known ([`end_gap`]). Outlined: called from several places in
/// [`adaptive`].
#[thermite::dispatch(V, outline)]
fn start_nested<Q: QuadraturePolicy, V: QuadratureVector, F: FnMut(V, V, V) -> V>(
    f: &mut F,
    nest: &Nest<Elem<V>>,
    g: &Geometry<V>,
    depth: u8,
    last: Elem<V>,
    ends: Ends<V::Element>,
) -> Panel<V> {
    let (zero, one) = zero_one::<V>();
    let (mut acc, mut abs) = ([V::ZERO; NEST_LEVELS], [V::ZERO; NEST_LEVELS]);
    let top = nest.levels - 1;
    let to = nest.start[2];
    // p15(1), p15(-1), p7(1), p7(-1), lane by lane.
    let mut ext = [V::ZERO; 4];
    // The steepest node pair's difference quotient.
    let mut slope = Pr::<V>::ZERO;
    let span = pr::<V>(primal0(g.half.abs()));
    let mut kept = V::ZERO.cmp_eq(V::ZERO);
    let mut seen = false;
    let mut probed = None;
    // The probe samples whichever end is unknown, `pb` first.
    let probe_b = ends.probe == END_B;
    // The node values, for the variation about the mean.
    let mut ys = [[V::ZERO; 2]; 8];
    let mut next = 0;
    while next < to {
        let x = promote_slice::<V>(&nest.x[next..to], zero);
        let xc = promote_slice::<V>(&nest.xc[next..to], one);
        let mut pts = points(g.pa, g.pb, g.mid, g.half, x, xc);
        let probe = ends.probe != 0 && next == 0;
        let first = V::prefix_mask(1);
        if probe {
            // The centre lane's right point: the unknown panel end, inside the segment, from
            // inside the panel (the float beside it), so a jump exactly on it shows on its own
            // side only.
            let (end, q) = if probe_b {
                (g.pb, beside::<V>(g.pb).0)
            } else {
                (g.pa, beside::<V>(g.pa).1)
            };
            pts[1] = (
                first.select(q, pts[1].0),
                first.select(q - end, pts[1].1),
                first.select(end, pts[1].2),
            );
        }
        let centre = x.cmp_eq(V::ZERO) & !(if probe { first } else { V::ZERO.cmp_lt(V::ZERO) });
        let ([yl, mut yr], ok, _) = g.values(f, pts, centre);
        kept &= ok;
        seen |= (ok & V::prefix_mask(to - next)).any();
        if probe {
            // Lane 0 kept: both the centre and the probe finite.
            let fine = primal0(ok.select(V::ONE, V::ZERO)) == one;
            probed = fine.then_some(yr.extract::<0>());
            yr = first.select(yl, yr);
        }
        add_levels(
            nest,
            next,
            to,
            top,
            yl + yr,
            yl.component_abs() + yr.component_abs(),
            &mut acc,
            &mut abs,
        );
        let (w0, w1, w2, w3) = (
            promote_slice::<V>(&nest.ext[0][next..to], zero),
            promote_slice::<V>(&nest.ext[1][next..to], zero),
            promote_slice::<V>(&nest.ext[2][next..to], zero),
            promote_slice::<V>(&nest.ext[3][next..to], zero),
        );
        ext[0] = w0.mul_adde(yr, w1.mul_adde(yl, ext[0]));
        ext[1] = w0.mul_adde(yl, w1.mul_adde(yr, ext[1]));
        ext[2] = w2.mul_adde(yr, w3.mul_adde(yl, ext[2]));
        ext[3] = w2.mul_adde(yl, w3.mul_adde(yr, ext[3]));
        let xp = x.to_primal();
        let q = (yr - yl).to_primal().abs() / ((xp + xp) * span);
        slope = xp.cmp_gt(Pr::<V>::ZERO).select(q, Pr::<V>::ZERO).max(slope);
        ys[next / V::LANES] = [yl, yr];
        next = to.min(next + V::LANES);
    }
    let mut sums = [V::ZERO.extract::<0>(); 8];
    let mut k = 0;
    while k < 4 {
        sums[k] = acc[k].sum_elements();
        sums[4 + k] = abs[k].sum_elements();
        k += 1;
    }
    // The Kronrod-weighted variation about the panel's mean.
    let mean = el::<V>(sums[1]) * V::HALF;
    let mut asc = V::ZERO;
    let mut next = 0;
    while next < to {
        let wk = promote_slice::<V>(&nest.w[nest.row[1] + next..nest.row[1] + to], zero);
        let [yl, yr] = ys[next / V::LANES];
        let d = (yl - mean).component_abs() + (yr - mean).component_abs();
        let d = if next == 0 {
            V::prefix_mask(1).select(d * V::HALF, d)
        } else {
            d
        };
        asc = wk.mul_adde(d, asc);
        next = to.min(next + V::LANES);
    }
    let asc = (V::splat(asc.sum_elements()) * g.half.abs()).extract::<0>();
    let p = nested_panel::<Q, V>(g, depth, last, sums, Some(asc));
    let ends = Ends {
        fa: if probe_b { ends.fa } else { probed.or(ends.fa) },
        fb: if probe_b { probed.or(ends.fb) } else { ends.fb },
        probe: 0,
    };
    if !kept.all() {
        return unresolved(p, ends, seen);
    }
    let ext = [
        ext[0].sum_elements(),
        ext[1].sum_elements(),
        ext[2].sum_elements(),
        ext[3].sum_elements(),
    ];
    with_ends(p, ends, end_gap(g, nest, ext, slope.max_element(), ends, p.l1, p.raw))
}

/// A panel's error `err` with its end-gap term `gap` added. A flagged end means the rules do
/// not resolve `f` there. Where they also agree to better than the gap term (`raw`, their
/// unscaled difference), the agreement is no evidence: two equal jumps in mirrored node gaps
/// cancel exactly in the difference. The error is then at least the variation about the mean
/// `asc`, which bounds the Kronrod rule's error about as well as the integral's.
#[inline(always)]
#[thermite::no_panic]
fn gap_error<V: QuadratureVector>(err: V, raw: Elem<V>, gap: V::Element, asc: V::Element) -> V {
    let err = err + el::<V>(gap);
    if pr::<V>(raw).cmp_lt(pr::<V>(primal0(el::<V>(gap)))).all() {
        err.max(el::<V>(asc))
    } else {
        err
    }
}

/// `p` marked blind ([`Panel::blind`]): its error infinite.
#[inline(always)]
#[thermite::no_panic]
fn blinded<V: QuadratureVector>(p: Panel<V>) -> Panel<V> {
    let (err, key) = err_key(V::INFINITY);
    Panel {
        blind: true,
        err,
        key,
        ..p
    }
}

/// A new nested panel with a node that was not finite: its gaps unchecked and itself blind.
/// Where no node was finite (`seen` false) it is given up, as a region where `f` overflows or
/// is undefined.
#[inline(always)]
#[thermite::no_panic]
fn unresolved<V: QuadratureVector>(p: Panel<V>, ends: Ends<V::Element>, seen: bool) -> Panel<V> {
    let p = blinded(with_ends(p, ends, (V::ZERO.extract::<0>(), false)));
    if seen { p } else { Panel { kind: Kind::Spent, ..p } }
}

/// `p` with its end values and end-gap term recorded, the term added to its error.
#[inline(always)]
#[thermite::no_panic]
fn with_ends<V: QuadratureVector>(p: Panel<V>, ends: Ends<V::Element>, (gap, spike): (V::Element, bool)) -> Panel<V> {
    let (err, key) = err_key(gap_error::<V>(el::<V>(p.err), p.raw, gap, p.asc));
    Panel {
        fa: ends.fa.unwrap_or(p.fa),
        fb: ends.fb.unwrap_or(p.fb),
        ends: if ends.fa.is_some() { END_A } else { 0 } | if ends.fb.is_some() { END_B } else { 0 },
        gap,
        spike,
        err,
        key,
        ..p
    }
}

/// The two halves of `g` started at once, each in half the lanes: a vector of 16 or more
/// lanes holds both halves' Gauss-Kronrod 15 nodes (8 each, counting the centre). The shared
/// end is sampled in the left half's centre lane, and both halves' end gaps checked
/// ([`end_gap`]). `ends` are `g`'s.
#[thermite::dispatch(V, outline)]
#[allow(clippy::too_many_arguments)]
fn start_halves<Q: QuadraturePolicy, V: QuadratureVector, F: FnMut(V, V, V) -> V>(
    f: &mut F,
    nest: &Nest<Elem<V>>,
    seg: &Geometry<V>,
    g: &Geometry<V>,
    depth: u8,
    last: Elem<V>,
    ends: Ends<V::Element>,
) -> (Panel<V>, Panel<V>) {
    let h = nest.start[2];
    let mid = g.pa + (g.pb - g.pa) * V::HALF;
    let (left, right) = (seg.panel(g.pa, mid), seg.panel(mid, g.pb));
    let lo = V::prefix_mask(h);
    let both = seg.panel(lo.select(left.pa, right.pa), lo.select(left.pb, right.pb));
    // Lane i holds node i mod h, and the second centre lane is halved like the first.
    let (zero, _) = zero_one::<V>();
    let mut x = LaneArray::<V, Elem<V>>::default();
    let mut xc = LaneArray::<V, Elem<V>>::default();
    let mut w = [
        LaneArray::<V, Elem<V>>::default(),
        LaneArray::<V, Elem<V>>::default(),
        LaneArray::<V, Elem<V>>::default(),
        LaneArray::<V, Elem<V>>::default(),
    ];
    let mut i = 0;
    while i < V::LANES {
        let n = if i < 2 * h { i % h } else { 0 };
        (x[i], xc[i]) = (nest.x[n], nest.xc[n]);
        let mut j = 0;
        while j < 4 {
            w[j][i] = if i < 2 * h { nest.ext[j][n] } else { zero };
            j += 1;
        }
        i += 1;
    }
    let (x, xc) = (promote_slice::<V>(&x, zero), promote_slice::<V>(&xc, zero));
    let mut pts = points(both.pa, both.pb, both.mid, both.half, x, xc);
    // The centre lanes' right points (duplicates of the centres): the shared end from each
    // side, the float just below it for the left half (lane 0) and just above for the right
    // (lane h). A jump exactly there then shows on its own side only.
    let first = V::prefix_mask(1);
    let second = V::prefix_mask(h + 1) & !lo;
    let (below, above) = beside::<V>(mid);
    pts[1] = (
        first.select(below, second.select(above, pts[1].0)),
        first.select(below - mid, second.select(above - mid, pts[1].1)),
        (first | second).select(mid, pts[1].2),
    );
    let ([yl, mut yr], ok, _) = both.values(f, pts, x.cmp_eq(V::ZERO) & !(first | second));
    let kept = ok.select(V::ONE, V::ZERO).into_array();
    let yra = yr.into_array();
    let side = |lane: usize| (kept[lane] == V::ONE.extract::<0>()).then_some(yra[lane]);
    let (probed_l, probed_r) = (side(0), side(h));
    yr = (first | second).select(yl, yr);
    let (mut s, mut sa) = (yl + yr, yl.component_abs() + yr.component_abs());
    let centre = V::prefix_mask(1) | (V::prefix_mask(h + 1) & !lo);
    let used = V::prefix_mask(2 * h);
    let once = centre.select(V::HALF, V::ONE);
    s = used.select(s * once, V::ZERO);
    sa = used.select(sa * once, V::ZERO);
    let wv = |j: usize| promote_slice::<V>(&w[j], zero);
    let (w0, w1, w2, w3) = (wv(0), wv(1), wv(2), wv(3));
    let ext = [
        w0.mul_adde(yr, w1 * yl),
        w0.mul_adde(yl, w1 * yr),
        w2.mul_adde(yr, w3 * yl),
        w2.mul_adde(yl, w3 * yr),
    ];
    let half_sums = |v: V| {
        (
            lo.select(v, V::ZERO).sum_elements(),
            lo.select(V::ZERO, v).sum_elements(),
        )
    };
    let (e0, e1, e2, e3) = (
        half_sums(ext[0]),
        half_sums(ext[1]),
        half_sums(ext[2]),
        half_sums(ext[3]),
    );
    // Per half, whether every node was finite, and whether any was.
    let (kept_l, seen_l) = ((ok | !(used & lo)).all(), (ok & used & lo).any());
    let (kept_r, seen_r) = ((ok | !(used & !lo)).all(), (ok & used & !lo).any());
    // The steepest node pair's difference quotient, over both halves.
    let xp = x.to_primal();
    let q = (yr - yl).to_primal().abs() / ((xp + xp) * pr::<V>(primal0(left.half.abs())));
    // (Unused lanes and the centres sit at x = 0.)
    let slope = xp.cmp_gt(Pr::<V>::ZERO).select(q, Pr::<V>::ZERO).max_element();
    let (mut l, mut r) = ([V::ZERO.extract::<0>(); 8], [V::ZERO.extract::<0>(); 8]);
    let mut kronrod = V::ZERO;
    let mut k = 0;
    while k < 4 {
        // Level k weighs the nodes below `start[k + 1]`, and the rest are 0 at this level.
        let mut w = LaneArray::<V, Elem<V>>::default();
        let mut i = 0;
        while i < 2 * h {
            let n = i % h;
            w[i] = if n < nest.start[k + 1] {
                nest.w[nest.row[k] + n]
            } else {
                zero
            };
            i += 1;
        }
        let w = promote_slice::<V>(&w, zero);
        if k == 1 {
            kronrod = w;
        }
        let (ws, wa) = (w * s, w * sa);
        l[k] = lo.select(ws, V::ZERO).sum_elements();
        r[k] = lo.select(V::ZERO, ws).sum_elements();
        l[4 + k] = lo.select(wa, V::ZERO).sum_elements();
        r[4 + k] = lo.select(V::ZERO, wa).sum_elements();
        k += 1;
    }
    // Each half's Kronrod-weighted variation about its mean, as in `start_nested`.
    let mean = lo.select(el::<V>(l[1]), el::<V>(r[1])) * V::HALF;
    let d = (yl - mean).component_abs() + (yr - mean).component_abs();
    let wd = kronrod * used.select(d * once, V::ZERO);
    let spread = |m: V::Mask, half: V| (V::splat(m.select(wd, V::ZERO).sum_elements()) * half.abs()).extract::<0>();
    let (al, ar) = (spread(lo, left.half), spread(!lo, right.half));
    let (pl, pr_) = (
        nested_panel::<Q, V>(&left, depth, last, l, Some(al)),
        nested_panel::<Q, V>(&right, depth, last, r, Some(ar)),
    );
    let (el_, er) = (
        Ends {
            fa: ends.fa,
            fb: probed_l,
            probe: 0,
        },
        Ends {
            fa: probed_r,
            fb: ends.fb,
            probe: 0,
        },
    );
    let l = if kept_l {
        let gap = end_gap(&left, nest, [e0.0, e1.0, e2.0, e3.0], slope, el_, pl.l1, pl.raw);
        with_ends(pl, el_, gap)
    } else {
        unresolved(pl, el_, seen_l)
    };
    let r = if kept_r {
        let gap = end_gap(&right, nest, [e0.1, e1.1, e2.1, e3.1], slope, er, pr_.l1, pr_.raw);
        with_ends(pr_, er, gap)
    } else {
        unresolved(pr_, er, seen_r)
    };
    (l, r)
}

/// A nested panel's error from its two rules' difference `raw`. The scaled estimate
/// ([`scaled_error`]) assumes the finer rule far more accurate than `raw`, true where the
/// error shrinks fast. Where it shrank from `last` (the parent's, or the level before's) by
/// less than `ratio`, the panel converges algebraically (a kink, a cusp), the finer rule is
/// about as wrong as `raw`, and `raw` stands unscaled. The scaling is taken against both the
/// panel's variation about its mean `asc` (a near-flat panel's `$L^1$`
/// overstates how smooth it is) and its `$L^1$` (whose cap is the higher where a jump
/// inflates the variation's ratio past 1), the larger standing.
#[inline(always)]
#[thermite::no_panic]
fn panel_error<Q: QuadraturePolicy, V: QuadratureVector>(raw: V, asc: V, l1: V, last: Elem<V>, ratio: u32) -> V {
    let scaled = scaled_error::<Q, V>(raw, asc).max(scaled_error::<Q, V>(raw, l1));
    if exceeds::<V>(primal0(raw), ratio as LargeInt, last) {
        scaled.max(raw)
    } else {
        scaled
    }
}

/// A nested panel on `g` at level 1 from its levels' unscaled sums (`w f`, then `w |f|`).
#[inline(always)]
#[thermite::no_panic]
fn nested_panel<Q: QuadraturePolicy, V: QuadratureVector>(
    g: &Geometry<V>,
    depth: u8,
    last: Elem<V>,
    sums: [V::Element; 8],
    asc: Option<V::Element>,
) -> Panel<V> {
    let p = Panel {
        sums,
        ..fresh(g, depth, last)
    };
    let (kr, ga) = (el::<V>(p.sums[1]) * g.half, el::<V>(p.sums[0]) * g.half);
    let (l1, raw) = (el::<V>(p.sums[5]) * g.half.abs(), (kr - ga).error_abs());
    let asc = match asc {
        Some(a) => el::<V>(a),
        None => l1,
    };
    let (err, key) = err_key(panel_error::<Q, V>(raw, asc, l1, last, Q::PARAMS.split_ratio));
    Panel {
        value: kr.extract::<0>(),
        l1: l1.extract::<0>(),
        asc: asc.extract::<0>(),
        err,
        key,
        raw: primal0(raw),
        last,
        kind: Kind::Nested,
        level: 1,
        depth,
        ..p
    }
}

/// Raises a nested panel one level, evaluating only the new nodes.
#[thermite::dispatch(V, outline)]
fn raise<Q: QuadraturePolicy, V: QuadratureVector, F: FnMut(V, V, V) -> V>(
    f: &mut F,
    nest: &Nest<Elem<V>>,
    g: &Geometry<V>,
    p: Panel<V>,
) -> Panel<V> {
    let mut p = p;
    let level = p.level as usize + 1;
    let (mut acc, mut abs) = ([V::ZERO; NEST_LEVELS], [V::ZERO; NEST_LEVELS]);
    let top = nest.levels - 1;
    let (kept, _) = nested_lanes(
        f,
        nest,
        g,
        nest.start[level],
        nest.start[level + 1],
        top,
        &mut acc,
        &mut abs,
    );
    let mut k = level;
    while k <= top {
        p.sums[k] = (el::<V>(p.sums[k]) + V::splat(acc[k].sum_elements())).extract::<0>();
        p.sums[4 + k] = (el::<V>(p.sums[4 + k]) + V::splat(abs[k].sum_elements())).extract::<0>();
        k += 1;
    }
    let now = el::<V>(p.sums[level]) * g.half;
    let before = el::<V>(p.sums[level - 1]) * g.half;
    let (l1, raw) = (el::<V>(p.sums[4 + level]) * g.half.abs(), (now - before).error_abs());
    let (err, key) = err_key(gap_error::<V>(
        panel_error::<Q, V>(raw, el::<V>(p.asc), l1, p.raw, Q::PARAMS.raise_ratio),
        primal0(raw),
        p.gap,
        p.asc,
    ));
    let p = Panel {
        value: now.extract::<0>(),
        l1: l1.extract::<0>(),
        err,
        key,
        raw: primal0(raw),
        last: p.raw,
        level: level as u8,
        ..p
    };
    if p.blind || !kept { blinded(p) } else { p }
}

/// A tanh-sinh panel's error at `level` from its newest difference `diff` and the two before,
/// `last` and `older`. The difference stands where the levels converge as tanh-sinh does, the
/// difference squaring against the one before relative to the panel's `$L^1$` from level 4 on
/// (the minimum, since at level 3 one large drop squares by accident), and that one about
/// squaring against its own predecessor (a panel of jumps can drop once by accident at any
/// level, but not converge twice running), or where it is too small to matter,
/// `trend_margin` below the tolerance or at the rounding floor, both against `scale`, the whole
/// integral's `$L^1$`. Otherwise the panel converges algebraically, as on an interior kink,
/// jump or singularity near its end taken for an endpoint singularity, and two levels can
/// agree by accident far below the true error: the difference before stands.
#[inline(always)]
#[thermite::no_panic]
fn tanh_error<Q: QuadraturePolicy, V: QuadratureVector>(
    diff: V,
    last: Elem<V>,
    older: Elem<V>,
    l1: V,
    scale: Elem<V>,
    level: u8,
) -> V {
    let (d, n) = (pr::<V>(primal0(diff)), pr::<V>(primal0(l1.abs())));
    let total = n.max(pr::<V>(scale));
    let (lp, op) = (pr::<V>(last), pr::<V>(older));
    let int = |k: u32| Pr::<V>::splat(<Elem<V> as FloatElement>::from_int(k as LargeInt));
    let tol = pr::<V>(primal0(nested_tolerance::<Q, V>()));
    let twice = (d * n).cmp_le(lp * lp).all() && (lp * n).cmp_le(op * op).all();
    let squared = level >= 4 && twice;
    let quiet = Q::PARAMS.trend_margin != 0 && (d * int(Q::PARAMS.trend_margin)).cmp_le(tol * total).all();
    // At the floor, the level before was near it too (rounding noise), or the differences
    // squared twice: one drop from far above onto it is an accident like any other.
    let noise = <Pr<V> as FloatConsts>::EPSILON * int(Q::PARAMS.floor) * total;
    let floor = d.cmp_le(noise).all() && (twice || lp.cmp_le(noise * int(64)).all());
    if squared || quiet || floor {
        diff
    } else {
        diff.max(V::from_primal(lp))
    }
}

/// Saves a tanh-sinh state into the panel. A panel that lost a value away from its ends, at this
/// level or (`p.blind`) one before, is blind.
#[inline(always)]
#[thermite::no_panic]
fn save_tanh<Q: QuadraturePolicy, V: QuadratureVector>(
    mut p: Panel<V>,
    run: &Running<V>,
    e: Estimate<V>,
    before: V,
    level: u8,
    last: Elem<V>,
    older: Elem<V>,
    scale: Elem<V>,
) -> Panel<V> {
    p.sums[0] = run.sum.s.extract::<0>();
    p.sums[1] = run.sum.c.extract::<0>();
    p.sums[2] = run.abs.s.extract::<0>();
    p.sums[3] = run.abs.c.extract::<0>();
    p.sums[4] = e.edge.extract::<0>();
    let diff = (e.value - before).error_abs();
    let ev = diff + e.edge;
    let (err, key) = err_key(tanh_error::<Q, V>(diff, last, older, e.l1, scale, level) + e.edge);
    let blind = p.blind || e.lost.any();
    let p = Panel {
        value: e.value.extract::<0>(),
        l1: e.l1.extract::<0>(),
        err,
        key,
        raw: primal0(ev),
        last,
        kind: Kind::TanhSinh,
        level,
        ..p
    };
    if blind { blinded(p) } else { p }
}

/// Switches a panel to tanh-sinh, through its first `MIN` levels. `scale` is the `$L^1$` norm
/// of the whole integral so far ([`tanh_error`]).
#[thermite::dispatch(V, outline)]
fn start_tanh<Q: QuadraturePolicy, V: QuadratureVector, F: FnMut(V, V, V) -> V>(
    f: &mut F,
    g: &Geometry<V>,
    p: Panel<V>,
    scale: Elem<V>,
) -> Panel<V> {
    type P<Q> = QuadratureMath<Q>;
    const MIN: u32 = 3;
    let mut run = Running::lanes(f, g);
    let mut prev = run.level(row_lanes::<P<Q>, V, F>(f, 0, g));
    let (mut before, mut older) = (V::INFINITY, V::INFINITY);
    let mut level = 1;
    loop {
        let row = row_lanes::<P<Q>, V, F>(f, level, g);
        let rising = row.rising.any();
        let e = run.level(row);
        if level == MIN {
            let last = primal0((prev.value - before).abs());
            let older = primal0((before - older).abs());
            // The nested rule's blindness goes with it: these nodes judge `f` afresh.
            let blind = false;
            return save_tanh::<Q, V>(
                Panel { rising, blind, ..p },
                &run,
                e,
                prev.value,
                MIN as u8,
                last,
                older,
                scale,
            );
        }
        older = before;
        before = prev.value;
        prev = e;
        level += 1;
    }
}

/// One more tanh-sinh level on a panel.
#[thermite::dispatch(V, outline)]
fn step_tanh<Q: QuadraturePolicy, V: QuadratureVector, F: FnMut(V, V, V) -> V>(
    f: &mut F,
    g: &Geometry<V>,
    p: Panel<V>,
    scale: Elem<V>,
) -> Panel<V> {
    let sum = Sum {
        s: el::<V>(p.sums[0]),
        c: el::<V>(p.sums[1]),
    };
    let abs = Sum {
        s: el::<V>(p.sums[2]),
        c: el::<V>(p.sums[3]),
    };
    let mut run = Running::resume(sum, abs, exp2_neg::<V>(p.level as u32), g.half);
    let row = row_lanes::<QuadratureMath<Q>, V, F>(f, p.level as u32 + 1, g);
    let rising = row.rising.any();
    let e = run.level(row);
    // The previous level's difference, without its edge term.
    let last = primal0(V::from_primal(pr::<V>(p.raw)) - el::<V>(p.sums[4]).abs());
    save_tanh::<Q, V>(
        Panel { rising, ..p },
        &run,
        e,
        el::<V>(p.value),
        p.level + 1,
        last,
        p.last,
        scale,
    )
}

enum Action {
    Raise,
    Bisect,
    StartTanh,
    StepTanh,
    Locate,
    Spend,
}

/// A search for an interior singularity in the panel `g`: the point of largest `|f|` on a
/// grid of `LANES` points, the interval narrowed to its neighbours until they are adjacent
/// floats. The point where `f` is not finite, or where `|f|` has grown by `Q`'s
/// [`locate_growth`](QuadraturePolicyParameters::locate_growth) over the first grid, is the
/// singularity, or `None` if there is none (a kink or a jump, which bisection handles).
#[thermite::dispatch(V, outline)]
fn locate<Q: QuadraturePolicy, V: QuadratureVector, F: FnMut(V, V, V) -> V>(
    f: &mut F,
    g: &Geometry<V>,
) -> Option<Elem<V>> {
    let (zero, one) = zero_one::<V>();
    // At least four grid points, from several vectors below four lanes: a grid of one point
    // cannot narrow.
    const MIN_GRID: usize = 4;
    const { assert!(V::LANES <= 64, "locate holds at most 64 grid points") };
    let lanes = V::LANES;
    let m = if lanes >= MIN_GRID { 1 } else { MIN_GRID.div_ceil(lanes) };
    let n = m * lanes;
    let (mut lo, mut hi) = (primal0(g.pa), primal0(g.pb));
    let width = pr::<V>(hi) - pr::<V>(lo);
    let denom = Pr::<V>::splat(<Elem<V> as FloatElement>::from_int(n as LargeInt + 1));
    let (mut xs, mut ys) = ([zero; 64], [zero; 64]);
    let mut first = None;
    let mut iter = 0;
    while iter < 200 {
        iter += 1;
        let mut v = 0;
        while v < m {
            // Grid fractions (i + 1) / (n + 1).
            let i0 = Pr::<V>::splat(<Elem<V> as FloatElement>::from_int((v * lanes) as LargeInt));
            let frac = (Pr::<V>::indexed() + i0 + Pr::<V>::ONE) / denom;
            let x = pr::<V>(hi - lo).mul_add(frac, pr::<V>(lo));
            let xv = V::from_primal(x);
            let (e, o) = g.offset(xv, xv - g.pa, g.pa);
            let y = f(xv, e, o).to_primal().abs();
            let (xa, ya) = (x.into_array(), y.into_array());
            let mut l = 0;
            while l < lanes {
                (xs[v * lanes + l], ys[v * lanes + l]) = (xa[l], ya[l]);
                l += 1;
            }
            v += 1;
        }
        // Argmax |f|. A value that is not finite wins at once.
        let mut k = 0;
        let mut i = 0;
        while i < n {
            if !(pr::<V>(ys[i]).is_finite().all()) {
                return Some(xs[i]);
            }
            if pr::<V>(ys[i]).cmp_gt(pr::<V>(ys[k])).all() {
                k = i;
            }
            i += 1;
        }
        let peak = ys[k];
        let base = *first.get_or_insert(peak);
        let (nlo, nhi) = (
            if k == 0 { lo } else { xs[k - 1] },
            if k + 1 == n { hi } else { xs[k + 1] },
        );
        // Around 0 the floats run down to the subnormals, hundreds of narrowings away: a
        // bracket of 0 within `$\varepsilon^2$` of the panel's width is 0.
        let eps = <Pr<V> as FloatConsts>::EPSILON;
        let at_zero = pr::<V>(nlo).cmp_le(Pr::<V>::ZERO).all()
            && pr::<V>(nhi).cmp_ge(Pr::<V>::ZERO).all()
            && (pr::<V>(nhi) - pr::<V>(nlo)).cmp_le(eps * eps * width).all();
        // Adjacent floats: the grid can narrow no further.
        if at_zero || !(pr::<V>(nlo).cmp_lt(pr::<V>(nhi)).all()) || (nlo == lo && nhi == hi) {
            let grown = pr::<V>(peak).cmp_ge(
                pr::<V>(base) * pr::<V>(<Elem<V> as FloatElement>::from_int(Q::PARAMS.locate_growth as LargeInt)),
            );
            let _ = one;
            let at = if at_zero { zero } else { xs[k] };
            return if grown.all() && base > zero { Some(at) } else { None };
        }
        (lo, hi) = (nlo, nhi);
    }
    None
}

/// A search for a jump in the panel `g`, after [`locate`] found no singularity: the interval
/// between consecutive points of a grid of at least four, ends included, across which `f`
/// changes most, narrowed until its ends are adjacent floats. A jump keeps that change at its
/// height however narrow the interval, while a kink, a cusp or a steep stretch halves it with each
/// halving at least, so the search gives up as soon as the change halves (after two grids, a
/// kink costs about two vectors of evaluations). The upper end of the final pair is the jump.
/// The panel's ends are sampled just inside it ([`beside`]): `f` is never called at a segment's
/// end, and a half line's stretch has its Jacobian only past its own.
/// `f` at the panel's ends and on both sides of the jump come with it, for the end-gap checks of
/// the segments it splits the panel into.
#[thermite::dispatch(V, outline)]
fn pin_jump<Q: QuadraturePolicy, V: QuadratureVector, F: FnMut(V, V, V) -> V>(
    f: &mut F,
    g: &Geometry<V>,
) -> Option<Jump<Elem<V>>> {
    let (zero, _) = zero_one::<V>();
    const MIN_GRID: usize = 4;
    const { assert!(V::LANES <= 64, "pin_jump holds at most 64 grid points") };
    let lanes = V::LANES;
    let m = if lanes >= MIN_GRID { 1 } else { MIN_GRID.div_ceil(lanes) };
    let n = m * lanes;
    #[inline(always)]
    fn value<V: QuadratureVector, F: FnMut(V, V, V) -> V>(f: &mut F, g: &Geometry<V>, x: Pr<V>) -> Pr<V> {
        let xv = V::from_primal(x);
        let (e, o) = g.offset(xv, xv - g.pa, g.pa);
        f(xv, e, o).to_primal()
    }
    let (mut lo, mut hi) = (primal0(g.pa), primal0(g.pb));
    let width = hi - lo;
    let (in_lo, in_hi) = (primal0(beside::<V>(g.pa).1), primal0(beside::<V>(g.pb).0));
    let (mut ylo, mut yhi) = (zero, zero);
    // Grid points 1..=n between the ends at 0 and n + 1.
    let (mut xs, mut ys) = ([zero; 66], [zero; 66]);
    // The first grid: at four lanes or more, the ends ride in lanes 0 and 1 of its vector and
    // the grid takes the rest (one vector in all). Below that, the ends take a call of their own.
    let wide = const { V::LANES >= MIN_GRID };
    let first = if wide { n - 2 } else { n };
    if !wide {
        let ends = value(f, g, Pr::<V>::prefix_mask(1).select(pr::<V>(in_lo), pr::<V>(in_hi))).into_array();
        (ylo, yhi) = if const { V::LANES >= 2 } {
            (ends[0], ends[lanes - 1])
        } else {
            (ends[0], value(f, g, pr::<V>(in_hi)).extract::<0>())
        };
    }
    let mut fs = (ylo, yhi);
    let mut prev = None;
    let mut iter = 0;
    // Each grid narrows at least fivefold (threefold the first, at four lanes): 64 reach
    // adjacent floats from any panel unless the change persists toward 0 (a weak singularity
    // there, not a jump).
    while iter < 64 {
        iter += 1;
        let cnt = if iter == 1 { first } else { n };
        let denom = Pr::<V>::splat(<Elem<V> as FloatElement>::from_int(cnt as LargeInt + 1));
        let mut v = 0;
        while v < m {
            if iter == 1 && wide {
                // Lanes 0 and 1 at the ends, lane i + 2 at grid point i + 1.
                let idx = Pr::<V>::indexed();
                let one = Pr::<V>::ONE;
                let frac = (idx - one) / denom;
                let x = pr::<V>(hi - lo).mul_add(frac, pr::<V>(lo));
                let ends = Pr::<V>::prefix_mask(1).select(pr::<V>(in_lo), pr::<V>(in_hi));
                let x = Pr::<V>::prefix_mask(2).select(ends, x);
                let (xa, ya) = (x.into_array(), value(f, g, x).into_array());
                (ylo, yhi) = (ya[0], ya[1]);
                let mut l = 2;
                while l < lanes {
                    (xs[l - 1], ys[l - 1]) = (xa[l], ya[l]);
                    l += 1;
                }
                fs = (ylo, yhi);
            } else {
                let i0 = Pr::<V>::splat(<Elem<V> as FloatElement>::from_int((v * lanes) as LargeInt));
                let frac = (Pr::<V>::indexed() + i0 + Pr::<V>::ONE) / denom;
                let x = pr::<V>(hi - lo).mul_add(frac, pr::<V>(lo));
                let (xa, ya) = (x.into_array(), value(f, g, x).into_array());
                let mut l = 0;
                while l < lanes {
                    (xs[1 + v * lanes + l], ys[1 + v * lanes + l]) = (xa[l], ya[l]);
                    l += 1;
                }
            }
            v += 1;
        }
        (xs[0], ys[0], xs[cnt + 1], ys[cnt + 1]) = (lo, ylo, hi, yhi);
        // The largest change between neighbours. One not finite is a singularity, not ours.
        let (mut k, mut big) = (0, zero);
        let mut i = 0;
        while i <= cnt {
            let d = (pr::<V>(ys[i + 1]) - pr::<V>(ys[i])).abs();
            if !(d.is_finite().all()) {
                return None;
            }
            if d.cmp_gt(pr::<V>(big)).all() {
                (k, big) = (i, d.extract::<0>());
            }
            i += 1;
        }
        let two = Pr::<V>::splat(<Elem<V> as FloatElement>::from_int(2));
        if let Some(p) = prev
            && (pr::<V>(big) * two).cmp_lt(pr::<V>(p)).all()
        {
            return None;
        }
        if !(pr::<V>(big).cmp_gt(Pr::<V>::ZERO).all()) {
            return None;
        }
        prev = Some(big);
        let (nlo, nhi) = (xs[k], xs[k + 1]);
        (lo, hi, ylo, yhi) = (nlo, nhi, ys[k], ys[k + 1]);
        // Adjacent floats, or within `$\varepsilon^2$` of the panel's width from 0, where adjacent
        // floats are out of reach and splitting at 0 misplaces the jump by less than that.
        let eps = <Pr<V> as FloatConsts>::EPSILON;
        if nlo == xs[0] && nhi == xs[cnt + 1]
            || pr::<V>(nlo)
                .abs()
                .max(pr::<V>(nhi).abs())
                .cmp_le(eps * eps * pr::<V>(width))
                .all()
        {
            // At the panel's own end there is nothing to split, nor anything past it to sample.
            if nlo == primal0(g.pa) || nhi == primal0(g.pb) {
                return None;
            }
            // A jump is flat on both sides at float scale, but a spike narrower than a float
            // spacing (one sample far off its neighbours both ways) is not, and splitting there
            // would only move it into the next panel.
            let (below, above) = (
                <Elem<V> as FloatElement>::next_down(nlo),
                <Elem<V> as FloatElement>::next_up(nhi),
            );
            let out = if const { V::LANES >= 2 } {
                let o = value(f, g, Pr::<V>::prefix_mask(1).select(pr::<V>(below), pr::<V>(above))).into_array();
                (o[0], o[lanes - 1])
            } else {
                (
                    value(f, g, pr::<V>(below)).extract::<0>(),
                    value(f, g, pr::<V>(above)).extract::<0>(),
                )
            };
            let quarter = Pr::<V>::splat(<Elem<V> as FloatElement>::from_ratio(1, 4)) * pr::<V>(big);
            let flat = (pr::<V>(out.0) - pr::<V>(ylo)).abs().cmp_le(quarter)
                & (pr::<V>(out.1) - pr::<V>(yhi)).abs().cmp_le(quarter);
            if !flat.all() {
                return None;
            }
            // A jump at 0 sits on it exactly.
            let x = if nlo <= zero && zero <= nhi { zero } else { nhi };
            let inside = pr::<V>(x).cmp_gt(pr::<V>(primal0(g.pa))) & pr::<V>(x).cmp_lt(pr::<V>(primal0(g.pb)));
            return inside.all().then_some(Jump {
                x,
                f: [fs.0, ylo, yhi, fs.1],
            });
        }
    }
    None
}

/// The uniform grid [`scan_support`] samples a segment on.
const SCAN_POINTS: usize = 64;

/// The first exponent `j` of [`scan_support`]'s geometric offsets `$2^{-j/2}$` (of the width)
/// from each end: the largest such offset below the uniform grid's first point, `1 / 65`.
const SCAN_FIRST: usize = 13;

/// Where `f` is nonzero in the segment `g`, whose first panel saw only zeros: a feature
/// narrower than the gaps between those nodes (a window, a compact kernel) would otherwise be
/// accepted as an integral of 0 with an error of 0. Samples a uniform grid of
/// [`SCAN_POINTS`], and offsets from each end shrinking by `$\sqrt 2$` down to `$\varepsilon$`
/// of the width (on a half line's stretch the far end is infinity, and those offsets reach out
/// along it geometrically: a pulse on `[100, 200]` sits there). Returns the points just outside
/// the first and last nonzero (or not finite) values, the segment's own ends where the
/// support reaches them, or `None` if every value is zero.
#[thermite::dispatch(V, outline)]
fn scan_support<V: QuadratureVector, F: FnMut(V, V, V) -> V>(f: &mut F, g: &Geometry<V>) -> Option<(Elem<V>, Elem<V>)> {
    type E<V> = Elem<V>;
    let lanes = V::LANES;
    let (lo, hi) = (primal0(g.pa), primal0(g.pb));
    let w = hi - lo;
    let int = |k: usize| <E<V> as FloatElement>::from_int(k as LargeInt);
    let (one, eps) = (int(1), <E<V> as FloatConsts>::EPSILON);
    let root_half = <E<V> as FloatConsts>::FRAC_1_SQRT_2;
    // `$2^{-j/2}$`.
    let off = |j: usize| {
        let mut o = if j % 2 == 1 { root_half } else { one };
        let mut i = 0;
        while i < j / 2 {
            o = o * <E<V> as FloatElement>::from_ratio(1, 2);
            i += 1;
        }
        o
    };
    let mut deepest = SCAN_FIRST;
    while off(deepest) > eps {
        deepest += 1;
    }
    let geo = deepest - SCAN_FIRST + 1;
    let total = 2 * geo + SCAN_POINTS;
    // Point k, ascending: offsets from `lo`, the uniform grid, offsets from `hi`.
    let at = |k: usize| {
        if k < geo {
            lo + w * off(deepest - k)
        } else if k < geo + SCAN_POINTS {
            lo + w * <E<V> as FloatElement>::from_ratio((k - geo + 1) as LargeInt, SCAN_POINTS as LargeInt + 1)
        } else {
            hi - w * off(SCAN_FIRST + (k - geo - SCAN_POINTS))
        }
    };
    let (mut first, mut last) = (usize::MAX, 0);
    let mut buf = [lo; 64];
    let mut j = 0;
    while j < total {
        let mut l = 0;
        while l < lanes {
            buf[l] = at((j + l).min(total - 1));
            l += 1;
        }
        let xv = promote_slice::<V>(&buf[..lanes], lo);
        let (e, o) = g.offset(xv, xv - g.pa, g.pa);
        let y = f(xv, e, o).to_primal().into_array();
        let mut l = 0;
        while l < lanes && j + l < total {
            // NaN compares unequal to 0: counted as support. A point that rounds onto an end
            // is not inside the segment.
            let inside = buf[l] > lo && buf[l] < hi;
            if inside && !(pr::<V>(y[l]).cmp_eq(Pr::<V>::ZERO).all()) {
                first = first.min(j + l);
                last = j + l;
            }
            l += 1;
        }
        j += lanes;
    }
    if first == usize::MAX {
        return None;
    }
    let below = if first == 0 { lo } else { at(first - 1) };
    let above = if last + 1 >= total { hi } else { at(last + 1) };
    Some((below, above))
}

/// A jump found by [`pin_jump`]: its point (the first float past it), and `f` at the panel's
/// start, just before the jump, at it, and at the panel's end.
#[derive(Clone, Copy)]
struct Jump<T> {
    x: T,
    f: [T; 4],
}

/// The panel `g` split at `jump` into two segments meeting there, each started at
/// Gauss-Kronrod 15 and smooth up to its ends, whose values the search sampled: two jumps
/// left inside one, cancelling in its rules' difference, still show in its end gaps.
#[inline(always)]
fn jump_halves<Q: QuadraturePolicy, V: QuadratureVector, F: FnMut(V, V, V) -> V>(
    f: &mut F,
    nest: &Nest<Elem<V>>,
    g: &Geometry<V>,
    jump: Jump<Elem<V>>,
    depth: u8,
    last: Elem<V>,
) -> (Panel<V>, Panel<V>) {
    let el = |y: Elem<V>| Some(V::from_primal(Pr::<V>::splat(y)).extract::<0>());
    let x = V::from_primal(Pr::<V>::splat(jump.x));
    let (ls, rs) = (Geometry::whole(g.pa, x), Geometry::whole(x, g.pb));
    let [fa, fxm, fx, fb] = jump.f;
    let left_ends = Ends {
        fa: el(fa),
        fb: el(fxm),
        probe: 0,
    };
    let right_ends = Ends {
        fa: el(fx),
        fb: el(fb),
        probe: 0,
    };
    let left = start_nested::<Q, V, F>(f, nest, &ls, depth, last, left_ends);
    let right = start_nested::<Q, V, F>(f, nest, &rs, depth, last, right_ends);
    (left, right)
}

/// What to do with the worst panel.
///
/// A nested panel converging fast is raised in place (its earlier evaluations reused).
/// One that is not is bisected, which isolates an interior kink or peak. A panel at `a` or
/// `b` still converging slowly after a few bisections holds an endpoint singularity and
/// switches to tanh-sinh, as does one whose segment-end sample is wild ([`Panel::spike`]) once
/// it is as deep. A tanh-sinh panel that stops converging, or is blind, is bisected again. The
/// thresholds are `Q`'s.
#[inline(always)]
#[thermite::no_panic]
fn decide<Q: QuadraturePolicy, V: QuadratureVector>(p: &Panel<V>, at_end: bool) -> Action {
    let q = Q::PARAMS;
    match p.kind {
        Kind::Spent => Action::Spend,
        Kind::Nested => {
            let slow = if p.level == 1 {
                // Against the parent: a smooth child keeps a tiny fraction of its error.
                exceeds::<V>(p.raw, q.split_ratio as LargeInt, p.last)
            } else {
                exceeds::<V>(p.raw, q.raise_ratio as LargeInt, p.last)
            };
            if p.spike && at_end {
                // Bisection first: a pole just inside the end looks the same from there, and
                // `locate` finds it. Tanh-sinh comes once the panel is as deep as for a slow end.
                if p.depth >= q.tanh_sinh_depth {
                    Action::StartTanh
                } else {
                    Action::Bisect
                }
            } else if !slow && (p.level as usize) < 3 {
                Action::Raise
            } else if slow && at_end && p.depth >= q.tanh_sinh_depth {
                Action::StartTanh
            } else if at_end
                && p.level == 1
                && p.depth >= 1
                && q.endpoint_ratio != 0
                && exceeds::<V>(p.raw, q.endpoint_ratio as LargeInt, p.last)
            {
                // A child at the end keeping this much of its parent's error converges
                // algebraically: an endpoint singularity, not a kink (which keeps about 1/4).
                Action::StartTanh
            } else if slow && !at_end && q.locate_chain != 0 && p.chain != u8::MAX && p.chain >= q.locate_chain {
                Action::Locate
            } else {
                Action::Bisect
            }
        }
        Kind::TanhSinh => {
            // An edge term the size of the error: the format cannot place nodes closer.
            let edge = primal0(el::<V>(p.sums[4]).abs());
            if p.blind {
                // More levels only find more of the region where `f` is not finite.
                Action::Bisect
            } else if exceeds::<V>(edge, q.edge_ratio as LargeInt, p.raw) {
                Action::Spend
            } else if (p.level as u32) < TANH_SINH_DEEPEST
                && !(p.level >= 4 && exceeds::<V>(p.raw, q.tanh_sinh_ratio as LargeInt, p.last))
            {
                Action::StepTanh
            } else {
                Action::Bisect
            }
        }
    }
}

/// The adaptive integrator over the segments between consecutive `ends` ([`adaptive_scaled`]).
/// A run that overflows is retried, where `Q` allows
/// ([`rescale_on_overflow`](QuadraturePolicyParameters::rescale_on_overflow)), on `f` scaled
/// down by a power of 2: the node sums are formed before the panel widths scale them, so they
/// can overflow on an integral that fits (a value near the largest float on a narrow panel).
/// The scale is a runtime value, so the retry runs the same compiled integrator.
#[thermite::dispatch(V, outline)]
pub(super) fn adaptive<Q, V, F, S, const LEARN: bool>(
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
    let (mut down, mut up) = (V::ONE, V::ONE);
    loop {
        // One call site, so the retry runs the same instance. The integrand is a closure
        // argument, never `&mut f`: `impl FnMut for &mut F` does not inline into dispatched code.
        let r = adaptive_scaled::<Q, V, _, S, LEARN>(
            scratch,
            #[inline(always)]
            |x: V, e: V, o: V| {
                let (e, o) = given_end::<V>(ends, e, o);
                f(x, e, o) * down
            },
            ends,
            singular,
        );
        if up.cmp_ne(V::ONE).all() {
            return scaled_back::<V>(r, up);
        }
        if r.0.outcome != Outcome::Overflow || !Q::PARAMS.rescale_on_overflow {
            return r;
        }
        (down, up) = rescale_factors::<V>();
    }
}

/// The segment end and offset the integrand is promised: one of `ends` (ascending). A run also
/// measures from points it found itself (a pinned jump, a located singularity, the edge of a
/// scan), and there `(e, o)` becomes the nearer of the two `ends` around `e`.
#[inline(always)]
fn given_end<V: QuadratureVector>(ends: &[V::Element], e: V, o: V) -> (V, V) {
    let last = ends.len() - 1;
    let mut given = e.cmp_eq(V::splat(ends[0]));
    let mut i = 1;
    while i <= last {
        given |= e.cmp_eq(V::splat(ends[i]));
        i += 1;
    }
    if thermite::likely(given.all()) {
        return (e, o);
    }
    let (mut lo, mut hi) = (V::splat(ends[0]), V::splat(ends[last]));
    let mut i = 1;
    while i < last {
        let (below, above) = (V::splat(ends[i]), V::splat(ends[last - i]));
        lo = below.cmp_lt(e).select(below, lo);
        hi = above.cmp_gt(e).select(above, hi);
        i += 1;
    }
    let (from_lo, from_hi) = ((e - lo) + o, (e - hi) + o);
    let left = from_lo.abs().cmp_lt(from_hi.abs());
    (
        given.select(e, left.select(lo, hi)),
        given.select(o, left.select(from_lo, from_hi)),
    )
}

/// The scales of the overflow retries ([`adaptive`], `planned_per_lane`): `$2^{-K}$` for `f`
/// and `$2^K$` back (K = 64, or 32 in
/// binary32).
#[cold]
#[thermite::dispatch(V, outline)]
#[thermite::no_panic]
pub(super) fn rescale_factors<V: QuadratureVector>() -> (V, V) {
    let narrow =
        <V as FloatConsts>::EPSILON.cmp_gt(V::splat(<V::Element as FloatElement>::from_ratio(1, 10_000_000_000)));
    let k = if narrow.all() { 32 } else { 64 };
    let (mut down, mut up) = (V::ONE, V::ONE);
    let two = V::splat(<V::Element as FloatElement>::from_int(2));
    let mut i = 0;
    while i < k {
        (down, up) = (down * V::HALF, up * two);
        i += 1;
    }
    (down, up)
}

/// The retry's result scaled back by `up`, still `Overflow` where the integral itself is beyond
/// the format.
#[cold]
#[thermite::dispatch(V, outline)]
#[thermite::no_panic]
fn scaled_back<V: QuadratureVector>(
    retry: (Integral<V::Element, bool>, Found<V::Element>),
    up: V,
) -> (Integral<V::Element, bool>, Found<V::Element>) {
    let (mut r, found) = retry;
    r.value = (V::splat(r.value) * up).extract::<0>();
    r.error = (V::splat(r.error) * up).extract::<0>();
    r.l1 = (V::splat(r.l1) * up).extract::<0>();
    let fits = (V::splat(r.value).is_finite() & V::splat(r.l1).is_finite()).all();
    if !fits {
        (r.converged, r.outcome) = (false, Outcome::Overflow);
    }
    (r, found)
}

/// The adaptive integrator over the segments between consecutive `ends` (the caller scales
/// `f` for the overflow retry): one panel per segment, at Gauss-Kronrod 15, or at tanh-sinh where
/// an end is marked `singular`, then the worst panel refined until the summed error estimate is
/// within [`nested_tolerance`] of the summed `$L^1$` norm. Offsets and the endpoint tests are
/// relative to each panel's segment.
#[thermite::dispatch(V, outline)]
fn adaptive_scaled<Q, V, F, S, const LEARN: bool>(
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
    let tol = nested_tolerance::<Q, V>().component(0);
    let segments = ends.len() - 1;
    let mut found = Found::new(ends[0]);
    if !scratch.reserve_panels(segments) {
        return (no_room::<V>(), found);
    }
    let nest = Nest::<Elem<V>>::kronrod();
    let infinite = primal0(V::INFINITY);
    let mut i = 0;
    while i < segments {
        let seg = Geometry::whole(V::splat(ends[i]), V::splat(ends[i + 1]));
        scratch.slots()[i] = if singular[i] || singular[i + 1] {
            start_tanh::<Q, V, _>(&mut f, &seg, fresh(&seg, 0, infinite), primal0(V::ZERO))
        } else {
            let ends = sample_ends::<V, _>(&mut f, &seg);
            start_nested::<Q, V, _>(&mut f, &nest, &seg, 0, infinite, ends)
        };
        i += 1;
    }
    let mut count = segments;
    // A segment whose first panel saw only zeros is scanned for support its nodes missed. The
    // support found becomes a segment of its own, between zero segments.
    let mut i = 0;
    while i < segments {
        let p = scratch.slots()[i];
        if (p.kind == Kind::Nested || (p.kind == Kind::TanhSinh && !p.blind))
            && pr::<V>(primal0(el::<V>(p.l1))).cmp_eq(Pr::<V>::ZERO).all()
            && scratch.reserve_panels(count + 2)
        {
            let seg = Geometry::whole(el::<V>(p.a), el::<V>(p.b));
            if let Some((lo, hi)) = scan_support::<V, _>(&mut f, &seg) {
                let mut cuts = [p.a, p.a, p.a, p.b];
                let mut n = 1;
                for x in [lo, hi] {
                    let x = V::from_primal(Pr::<V>::splat(x)).extract::<0>();
                    if el::<V>(x).cmp_gt(el::<V>(cuts[n - 1])).all() && el::<V>(x).cmp_lt(el::<V>(p.b)).all() {
                        cuts[n] = x;
                        n += 1;
                    }
                }
                cuts[n] = p.b;
                let mut k = 0;
                while k < n {
                    let piece = Geometry::whole(el::<V>(cuts[k]), el::<V>(cuts[k + 1]));
                    let panel = start_nested::<Q, V, _>(&mut f, &nest, &piece, 0, infinite, Ends::none());
                    let slot = if k == 0 { i } else { count + k - 1 };
                    scratch.slots()[slot] = panel;
                    k += 1;
                }
                count += n - 1;
            }
        }
        i += 1;
    }
    let mut deepest = 0;
    let mut actions = 0;
    // Why panels were given up (spent), the most serious so far, or `Roundoff` when none was
    // and refining stopped anyway (what is left lies in panels the format cannot improve).
    let mut stopped = Outcome::Roundoff;
    loop {
        // Totals, and the worst panel still refinable. The value total is formed only at the
        // stop: its compensated sum is the longest dependency chain of the scan.
        let slots = &scratch.slots()[..count];
        let (mut l1, mut err, mut open) = (V::ZERO, V::ZERO, V::ZERO);
        let (mut worst, mut worst_key) = (usize::MAX, <V::Component as NumericVector>::ZERO.extract::<0>());
        let mut i = 0;
        while i < count {
            let p = &slots[i];
            l1 += el::<V>(p.l1);
            err += el::<V>(p.err);
            if p.kind != Kind::Spent {
                open += el::<V>(p.err);
                if worst == usize::MAX || p.key > worst_key {
                    (worst, worst_key) = (i, p.key);
                }
            }
            i += 1;
        }
        let converged = fits(err, l1, tol).all();
        // What refining can still remove is already negligible: the rest is in spent panels.
        let futile = (open * V::splat(<V::Element as FloatElement>::from_int(8)))
            .within(l1, tol)
            .all();
        // A panel's sums left the format: where the rescaled retry follows, stop now rather
        // than bisect until the panels are small enough for their sums to fit.
        let blown = Q::PARAMS.rescale_on_overflow && !l1.is_finite().all();
        if converged || futile || blown || worst == usize::MAX || actions == Q::PARAMS.max_refinements {
            let (mut value, mut rising, mut lost) = (Sum::<V>::zero(), false, false);
            for p in slots {
                value.add(el::<V>(p.value));
                rising |= p.rising;
                // Given up with no finite value: `f` overflowed (or is undefined) there.
                lost |= p.blind && p.kind == Kind::Spent;
            }
            let total = value.value();
            let overflow = lost || !(total.is_finite() & l1.is_finite()).all();
            // Short of convergence: a value beyond the format, else a tanh-sinh panel's divergent
            // end, else the most serious way a panel was given up, else the cap.
            let outcome = if converged {
                Outcome::Converged
            } else if overflow {
                Outcome::Overflow
            } else if rising {
                Outcome::ProbablyDivergent
            } else if actions == Q::PARAMS.max_refinements {
                stopped.worse(Outcome::MaxDepth)
            } else {
                stopped
            };
            let r = Integral {
                value: total.extract::<0>(),
                error: err.extract::<0>(),
                l1: l1.extract::<0>(),
                levels: deepest,
                converged,
                outcome,
            };
            if const { LEARN } {
                // Pinned to float precision, so a learned breakpoint sits on the feature.
                let (kinks, n) = find_kinks(&mut scratch.slots()[..count], Q::PARAMS.learn_depth);
                let mut k = 0;
                while k < n {
                    let [lo, hi, sa, sb] = kinks[k];
                    let seg = Geometry::whole(el::<V>(sa), el::<V>(sb));
                    if let Some(x) = pin::<Q, V, _>(&mut f, &nest, &seg, lo, hi)
                        && x != sa
                        && x != sb
                    {
                        found.merge(x, false);
                    }
                    k += 1;
                }
            }
            return (r, found);
        }
        actions += 1;

        let p = slots[worst];
        let scale = primal0(l1.abs());
        let seg = Geometry::whole(el::<V>(p.sa), el::<V>(p.sb));
        let g = seg.panel(el::<V>(p.a), el::<V>(p.b));
        match decide::<Q, V>(&p, g.at_end().any()) {
            Action::Raise => scratch.slots()[worst] = raise::<Q, V, _>(&mut f, &nest, &g, p),
            // A slowly converging end panel may hold a jump instead of an endpoint singularity.
            Action::StartTanh => match pin_jump::<Q, V, _>(&mut f, &g) {
                Some(jump) if scratch.reserve_panels(count + 1) => {
                    if const { LEARN } {
                        found.merge(V::from_primal(Pr::<V>::splat(jump.x)).extract::<0>(), false);
                    }
                    let (left, right) = jump_halves::<Q, V, _>(&mut f, &nest, &g, jump, p.depth, p.raw);
                    let slots = scratch.slots();
                    slots[worst] = left;
                    slots[count] = right;
                    count += 1;
                }
                _ => {
                    if const { LEARN } {
                        // Switched for a slowly converging end: an endpoint singularity.
                        found.merge(if p.a == p.sa { p.sa } else { p.sb }, true);
                    }
                    scratch.slots()[worst] = start_tanh::<Q, V, _>(&mut f, &g, p, scale)
                }
            },
            Action::StepTanh => scratch.slots()[worst] = step_tanh::<Q, V, _>(&mut f, &g, p, scale),
            Action::Bisect if p.depth < Q::PARAMS.max_depth && scratch.reserve_panels(count + 1) => {
                let depth = p.depth + 1;
                // The shared end is sampled by the left half, and each half's end gaps checked.
                let ends = p.ends();
                let (left, right) = if const { V::LANES >= 16 } {
                    start_halves::<Q, V, _>(&mut f, &nest, &seg, &g, depth, p.raw, ends)
                } else {
                    let mid = g.pa + (g.pb - g.pa) * V::HALF;
                    let left_ends = Ends {
                        fb: None,
                        probe: END_B,
                        ..ends
                    };
                    let left = start_nested::<Q, V, _>(&mut f, &nest, &seg.panel(g.pa, mid), depth, p.raw, left_ends);
                    let right_ends = Ends {
                        fa: None,
                        probe: END_A,
                        ..ends
                    };
                    let right = start_nested::<Q, V, _>(&mut f, &nest, &seg.panel(mid, g.pb), depth, p.raw, right_ends);
                    (left, right)
                };
                let (mut left, mut right) = (left, right);
                // Exactly one slow child continues the chain toward an interior singularity.
                let slow = |c: &Panel<V>| exceeds::<V>(c.raw, Q::PARAMS.split_ratio as LargeInt, p.raw);
                let next = if p.chain == u8::MAX { u8::MAX } else { p.chain + 1 };
                (left.chain, right.chain) = match (slow(&left), slow(&right)) {
                    (true, false) => (next, 0),
                    (false, true) => (0, next),
                    _ => (0, 0),
                };
                let slots = scratch.slots();
                slots[worst] = left;
                slots[count] = right;
                count += 1;
                deepest = deepest.max(depth as u32);
            }
            Action::Locate => match locate::<Q, V, _>(&mut f, &g) {
                Some(c) if scratch.reserve_panels(count + 1) => {
                    if const { LEARN } {
                        found.merge(V::from_primal(Pr::<V>::splat(c)).extract::<0>(), true);
                    }
                    // Two segments meeting at the singularity, both on tanh-sinh, the offsets
                    // taken from it.
                    let c = V::from_primal(Pr::<V>::splat(c));
                    let (ls, rs) = (Geometry::whole(g.pa, c), Geometry::whole(c, g.pb));
                    let left = start_tanh::<Q, V, _>(&mut f, &ls, fresh(&ls, p.depth, p.raw), scale);
                    let right = start_tanh::<Q, V, _>(&mut f, &rs, fresh(&rs, p.depth, p.raw), scale);
                    let slots = scratch.slots();
                    slots[worst] = left;
                    slots[count] = right;
                    count += 1;
                }
                Some(_) => scratch.slots()[worst].chain = u8::MAX,
                None => match pin_jump::<Q, V, _>(&mut f, &g) {
                    Some(jump) if scratch.reserve_panels(count + 1) => {
                        if const { LEARN } {
                            found.merge(V::from_primal(Pr::<V>::splat(jump.x)).extract::<0>(), false);
                        }
                        let (left, right) = jump_halves::<Q, V, _>(&mut f, &nest, &g, jump, p.depth, p.raw);
                        let slots = scratch.slots();
                        slots[worst] = left;
                        slots[count] = right;
                        count += 1;
                    }
                    _ => scratch.slots()[worst].chain = u8::MAX,
                },
            },
            action @ (Action::Bisect | Action::Spend) => {
                stopped = stopped.worse(match action {
                    Action::Spend => Outcome::Roundoff,
                    _ if p.depth >= Q::PARAMS.max_depth => Outcome::MaxDepth,
                    _ => Outcome::OutOfScratch,
                });
                scratch.slots()[worst].kind = Kind::Spent;
            }
        }
    }
}
