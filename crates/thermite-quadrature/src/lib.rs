//! Numerical integration to a requested tolerance.
//!
//! Three rules, each a type implementing [`Quadrature`] (every lane its own integral) and,
//! where it fits, [`QuadratureLanes`] (one integral, its nodes spread across the lanes):
//!
//! - [`TanhSinh`]: double exponential. After `$x = \tanh(\tfrac{\pi}{2}\sinh t)$` the integrand
//!   decays double-exponentially in `t`, and the trapezoid rule in `t` converges exponentially,
//!   through endpoint singularities (`$x^{-0.9}$`, `$\log x$`, `$e^{-1/x}$`, a `$\sqrt{1 - x^2}$`
//!   branch point) that slow Gauss rules to a crawl.
//! - [`Patterson`]: the nested Gauss-Kronrod-Patterson rules, 3 to 255 points. Far fewer
//!   evaluations than tanh-sinh on a smooth integrand, but slow at an endpoint singularity.
//! - [`GaussKronrod`]: a Gauss rule and its Kronrod extension, `$|K - G|$` the error
//!   estimate. One integral across lanes bisects adaptively, worst subinterval first, which
//!   also finds interior kinks. Every lane its own integral refines uniformly.
//! - [`Auto`]: chooses for itself. One integral across lanes is split into panels, each
//!   running whichever rule suits it: Gauss-Kronrod raised in place while it converges fast,
//!   bisection where it does not, tanh-sinh on a panel at an endpoint singularity, and back.
//!   Every lane its own integral runs Patterson, then tanh-sinh for the lanes it leaves.
//!   [`integrate`] and [`integrate_lanes`] use it.
//! - [`ExpSinh`] and [`SinhSinh`]: the double exponential rules for `$[a, \infty)$` (or
//!   `$(-\infty, b]$`) and `$(-\infty, \infty)$`.
//!
//! The adaptive forms ([`QuadratureLanesIn`]) keep their subintervals in scratch the caller
//! provides and can reuse, any [`Panels`] store: a slice or array of [`Panel`], or a `Vec`
//! that grows as needed. With the `alloc` feature they also implement [`QuadratureLanes`],
//! allocating the scratch themselves.
//!
//! Each rule's levels are const parameters, with defaults: `<TanhSinh>::integrate` uses them,
//! `TanhSinh::<3, 4>::integrate` caps the work, and equal bounds give a fixed rule that still
//! reports an error estimate.
//!
//! The integrand is `FnMut(V) -> V`, evaluated a vector of points at a time. For scalar use,
//! take `Vector<f64>`. The `_with_offset` forms call `f(x, end, offset)`: with the point, the
//! nearer end of its segment (`a`, `b`, or a [`QuadraturePlanner`] breakpoint) and the point's
//! offset from that end, exact even where `x - end` would round. An integrand singular at an
//! end should form its singular factor from the offset (with the end
//! so a singular breakpoint can be told apart: `end == c`).
//!
//! # Policy and tolerance
//!
//! Every entry point takes a [`QuadraturePolicy`] (`DefaultQuadrature`, `FastQuadrature`, or
//! your own): the tolerance, the adaptive integrator's switching thresholds, and the native-math
//! knobs. The integrators' own math always runs at [`Precision`](thermite::math::policy::policies::Precision).
//!
//! The tolerance is relative to the `$L^1$` norm `$\int |f|$`, which is returned: a rule stops
//! once its error estimate is at most `$\tau \int |f|$`. Measuring against `$\int |f|$` keeps an
//! integral that cancels to nearly zero from demanding unreachable precision. The nested rules'
//! estimate, the difference of the last two levels, is the error of the coarser one, and once
//! converging the error roughly squares each level, so `$\tau = \sqrt\varepsilon$` (the
//! default) already lands near `$\varepsilon$`: over a battery of fifteen integrands (smooth,
//! endpoint power and log singularities, `$e^{-1/x}$`, a Planck bump, oscillatory, a zero
//! integral) tanh-sinh's method error at that stop was at most 0.035 ulp of the `$L^1$` norm.
#![no_std]
#![cfg_attr(docsrs, feature(doc_cfg))]

#[cfg(feature = "alloc")]
extern crate alloc;

pub mod tables;

mod adaptive;
mod auto;
mod exp_sinh;
mod gauss_kronrod;
mod patterson;
mod planner;
mod points;
pub mod policy;
mod sinh_sinh;
mod tanh_sinh;

pub use adaptive::{Panel, Panels, QuadratureLanesIn};
pub use auto::Auto;
pub use exp_sinh::ExpSinh;
pub use gauss_kronrod::GaussKronrod;
pub use patterson::Patterson;
pub use planner::{MAX_BREAKPOINTS, QuadraturePlanner};
pub use points::Point;
pub use policy::{
    DefaultQuadrature, FastQuadrature, QuadratureMath, QuadraturePolicy, QuadraturePolicyParameters, Tolerance,
    tolerance,
};
pub use sinh_sinh::SinhSinh;
pub use tanh_sinh::TanhSinh;

use thermite::{
    LargeInt,
    element::FloatElement,
    math::{ErrorNorm, PrimalFloatProjection, PrimalProjection, RealMath},
    prelude::*,
    vector::component::ComponentZip,
};

use crate::tables::{
    exp_sinh::ExpSinhTables,
    gauss_kronrod::GaussKronrodTables,
    patterson::{KronrodPattersonTables, PattersonTables},
    sinh_sinh::SinhSinhTables,
    tanh_sinh::TanhSinhTables,
};

/// The result of an integration.
#[derive(Clone, Copy, Debug)]
pub struct Integral<T, M> {
    /// The integral.
    pub value: T,
    /// The estimated absolute error.
    pub error: T,
    /// `$\int |f|$`: the scale the tolerance is relative to, and a condition measure
    /// (`l1 / |value|` large means the integral cancels).
    pub l1: T,
    /// The deepest level evaluated (by any lane): the bisection depth for adaptive
    /// [`GaussKronrod`], the last rule's level for [`Auto`].
    pub levels: u32,
    /// Whether the error estimate met the tolerance. Lanes that did not hold the deepest
    /// estimate, or the last one before the error began to grow.
    pub converged: M,
    /// How the integration ended. With every lane its own integral, [`Converged`] when every
    /// lane converged, else the most serious reason among the lanes that did not (`converged`
    /// says which).
    ///
    /// The error estimate is an estimate, not a bound, whatever the outcome (no practical
    /// quadrature promises a bound). Short of [`Converged`] it is the best the rules could
    /// say, and less reliable.
    ///
    /// [`Converged`]: Outcome::Converged
    pub outcome: Outcome,
}

/// How an integration ended. More reasons may be added.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Outcome {
    /// The error estimate met the tolerance.
    Converged,
    /// Refinement stopped at the rule's deepest level, or the adaptive integrator's deepest
    /// bisection ([`max_depth`](QuadraturePolicyParameters::max_depth)) or its last refinement
    /// ([`max_refinements`](QuadraturePolicyParameters::max_refinements)). A jump with no
    /// breakpoint at it ends here: bisection closes in on it about one level per bit.
    MaxDepth,
    /// The adaptive integrator ran out of scratch panels.
    OutOfScratch,
    /// The floating-point format can resolve no further: the area past the last node it can
    /// place exceeds the tolerance, or the estimates stopped improving (their difference grew
    /// twice running). The tolerance is below what this integrand allows in this format.
    Roundoff,
    /// Did not converge because a value exceeded the format: the integral or its `$L^1$` norm
    /// is beyond the largest float, or `f` was not finite over a whole panel (it overflowed,
    /// as `$e^x / (1 + e^x)$` does at `inf/inf`), or, for a single rule on a finite interval,
    /// at a node away from the ends and the point next to it. The value cannot be trusted. An
    /// integrand that overflows only at a few nodes near a singularity does not count.
    Overflow,
    /// Did not converge, and the integral probably diverges: next to an end (or a located
    /// singularity) `$|x - c|\,|f(x)|$` grows toward it at the nodes nearest it, as for
    /// `$|x - c|^{\alpha}$` with `$\alpha \le -1$`, or falls so slowly (as for
    /// `$1 / (|x - c|\,|\ln |x - c||)$`) that the area it predicts past each node does not
    /// shrink toward the end. Only a sign: an integrable singularity with `$\alpha$` within
    /// about `$10^{-3}$` of `-1` looks the same in floating point.
    ProbablyDivergent,
    /// The rule does not take these ends: [`ExpSinh`] needs exactly one infinite end, and
    /// [`SinhSinh`] two opposite ones. The value is NaN.
    InvalidInterval,
}

impl Outcome {
    /// The more serious of two outcomes: the one to report for a result made of both.
    #[inline(always)]
    #[thermite::no_panic]
    pub fn worse(self, other: Outcome) -> Outcome {
        let rank = |o: Outcome| match o {
            Outcome::Converged => 0,
            Outcome::Roundoff => 1,
            Outcome::MaxDepth => 2,
            Outcome::OutOfScratch => 3,
            Outcome::Overflow => 4,
            Outcome::ProbablyDivergent => 5,
            Outcome::InvalidInterval => 6,
        };
        if rank(other) > rank(self) { other } else { self }
    }
}

/// A vector the integrators accept: its primal element carries the node tables. Every float
/// vector and `Dual` qualify.
///
/// Convergence and finiteness are judged by [`ErrorNorm`] over every component: a `Dual`
/// integral converges only once its derivatives have, each against its own `$L^1$` norm
/// (the norm is taken componentwise, `$\int |\partial f|$` for a derivative).
pub trait QuadratureVector:
    RealMath
    + ErrorNorm<Component: GenericVector<Mask = <Self as GenericVector>::Mask>>
    + PrimalFloatProjection<Primal: GenericVector<Element: QuadratureTables>>
{
}

impl<V> QuadratureVector for V where
    V: RealMath
        + ErrorNorm<Component: GenericVector<Mask = <V as GenericVector>::Mask>>
        + PrimalFloatProjection<Primal: GenericVector<Element: QuadratureTables>>
{
}

/// Every node table, for one float format.
pub trait QuadratureTables:
    TanhSinhTables + PattersonTables + KronrodPattersonTables + GaussKronrodTables + ExpSinhTables + SinhSinhTables
{
}

impl<E> QuadratureTables for E where
    E: TanhSinhTables + PattersonTables + KronrodPattersonTables + GaussKronrodTables + ExpSinhTables + SinhSinhTables
{
}

/// A rule for every lane its own integral.
pub trait Quadrature {
    /// `$\int_a^b f$` per lane, each lane its own `a`, `b` and integrand parameters, to `Q`'s
    /// tolerance relative to `$\int |f|$`. `f` is called with a vector of points, one per lane.
    /// All lanes share the nodes, so refinement is uniform: it continues until every lane has
    /// converged, and a converged lane keeps its value.
    ///
    /// ```rust,ignore
    /// // Gamma(s) as an integral, one s per lane: x^{s-1} e^{-x} on [0, 50].
    /// let r = <TanhSinh>::integrate::<DefaultQuadrature, _, _>(|x| (s - V::ONE).mul_add(x.ln(), -x).exp(), V::ZERO, V::splat(50.0));
    /// ```
    #[inline(always)]
    fn integrate<Q, V, F>(mut f: F, a: V, b: V) -> Integral<V, V::Mask>
    where
        Q: QuadraturePolicy,
        V: QuadratureVector,
        F: FnMut(V) -> V,
    {
        Self::integrate_with_offset::<Q, V, _>(
            #[inline(always)]
            move |x, _, _| f(x),
            a,
            b,
        )
    }

    /// As [`integrate`](Quadrature::integrate), called as `f(x, end, offset)`: the nearer of
    /// `a`, `b` and the exact offset `x - end`.
    fn integrate_with_offset<Q, V, F>(f: F, a: V, b: V) -> Integral<V, V::Mask>
    where
        Q: QuadraturePolicy,
        V: QuadratureVector,
        F: FnMut(V, V, V) -> V;
}

/// A rule for one integral with its nodes spread across the lanes.
pub trait QuadratureLanes {
    /// `$\int_a^b f$` for one integral, `f` called with `LANES` different points at a time, so a
    /// single integral costs `LANES` times fewer calls than through [`Quadrature`].
    ///
    /// ```rust,ignore
    /// let r = <Patterson>::integrate_lanes::<DefaultQuadrature, f64x8, _>(|x| x.sqrt() * (-x).exp(), 0.0, 20.0);
    /// ```
    #[inline(always)]
    fn integrate_lanes<Q, V, F>(mut f: F, a: V::Element, b: V::Element) -> Integral<V::Element, bool>
    where
        Q: QuadraturePolicy,
        V: QuadratureVector,
        F: FnMut(V) -> V,
    {
        Self::integrate_lanes_with_offset::<Q, V, _>(
            #[inline(always)]
            move |x, _, _| f(x),
            a,
            b,
        )
    }

    /// As [`integrate_lanes`](QuadratureLanes::integrate_lanes), with `f` also given each
    /// point's nearer end and offset from it, as `f(x, end, offset)`.
    fn integrate_lanes_with_offset<Q, V, F>(f: F, a: V::Element, b: V::Element) -> Integral<V::Element, bool>
    where
        Q: QuadraturePolicy,
        V: QuadratureVector,
        F: FnMut(V, V, V) -> V;
}

/// `$\int_a^b f$` per lane by [`Auto`]. See [`Quadrature::integrate`].
#[inline(always)]
pub fn integrate<Q, V, F>(f: F, a: V, b: V) -> Integral<V, V::Mask>
where
    Q: QuadraturePolicy,
    V: QuadratureVector,
    F: FnMut(V) -> V,
{
    <Auto>::integrate::<Q, V, F>(f, a, b)
}

/// One `$\int_a^b f$` across the lanes by [`Auto`], its subintervals kept in `scratch`. See
/// [`QuadratureLanesIn::integrate_lanes_in`].
#[inline(always)]
pub fn integrate_lanes_in<Q, V, F, S>(scratch: &mut S, f: F, a: V::Element, b: V::Element) -> Integral<V::Element, bool>
where
    Q: QuadraturePolicy,
    V: QuadratureVector,
    F: FnMut(V) -> V,
    S: Panels<V> + ?Sized,
{
    <Auto>::integrate_lanes_in::<Q, V, F, S>(scratch, f, a, b)
}

/// One `$\int_a^b f$` across the lanes by [`Auto`], allocating its scratch. See
/// [`QuadratureLanes::integrate_lanes`].
#[cfg(feature = "alloc")]
#[inline(always)]
pub fn integrate_lanes<Q, V, F>(f: F, a: V::Element, b: V::Element) -> Integral<V::Element, bool>
where
    Q: QuadraturePolicy,
    V: QuadratureVector,
    F: FnMut(V) -> V,
{
    <Auto>::integrate_lanes::<Q, V, F>(f, a, b)
}

/// A Gauss-Kronrod panel's error estimate from the difference `diff` of its two rules and its
/// `l1` (see [`QuadraturePolicyParameters::scaled_error`]).
/// Componentwise: each part's difference against its own `l1`.
#[inline(always)]
#[thermite::no_panic]
fn scaled_error<Q: QuadraturePolicy, V: QuadratureVector>(diff: V, l1: V) -> V {
    if const { !Q::PARAMS.scaled_error } {
        return diff;
    }
    diff.zip_components::<ScaledError>(l1)
}

/// [`scaled_error`] on one component.
struct ScaledError;

#[thermite::no_panic_all]
impl ComponentZip for ScaledError {
    #[inline(always)]
    fn zip<C: FloatVector>(diff: C, l1: C) -> C {
        let r = diff * C::splat(<C::Element as FloatElement>::from_int(200)) / l1;
        let s = l1 * (r * r.sqrt()).min(C::ONE);
        // l1 = 0 (or a non-finite ratio) keeps the plain difference.
        let s = r.is_finite().select(s, diff);
        s.max(<C as FloatConsts>::EPSILON * l1)
    }
}

/// `$2^{-k}$` in the primal element, exact.
#[inline(always)]
#[thermite::no_panic]
fn exp2_neg<V: QuadratureVector>(k: u32) -> V {
    V::from_primal(Pr::<V>::ONE / Pr::<V>::splat(<Elem<V> as FloatElement>::from_int((1 as LargeInt) << k)))
}

type Elem<V> = <<V as PrimalProjection>::Primal as GenericVector>::Element;
type Pr<V> = <V as PrimalProjection>::Primal;

/// A node constant as a vector.
#[inline(always)]
#[thermite::no_panic]
fn promote_element<V: QuadratureVector>(e: Elem<V>) -> V {
    V::from_primal(<Pr<V>>::splat(e))
}

/// A run of table entries as a vector, `fill` past the end.
#[inline(always)]
#[thermite::no_panic]
fn promote_slice<V: QuadratureVector>(s: &[Elem<V>], fill: Elem<V>) -> V {
    V::from_primal(<Pr<V>>::from_slice_or(s, fill))
}

/// `0` and `1` in the primal element.
#[inline(always)]
#[thermite::no_panic]
fn zero_one<V: QuadratureVector>() -> (Elem<V>, Elem<V>) {
    (
        <Elem<V> as FloatElement>::from_int(0),
        <Elem<V> as FloatElement>::from_int(1),
    )
}

/// The two points `$\mathrm{mid} \mp \mathrm{half}\, x$`, each placed from the nearer
/// endpoint once `$x > 1/2$` (so a point near an endpoint is exact relative to its distance),
/// with the offset from that endpoint.
#[inline(always)]
#[thermite::no_panic]
fn points<V: RealMath>(a: V, b: V, mid: V, half: V, x: V, xc: V) -> [(V, V, V); 2] {
    let near = xc.cmp_lt(x);
    let edge = half * xc;
    // The centre (x = 0) is its own pair: its second point sits a couple of ulps above it, the
    // fallback where `f(mid)` is a removable 0/0 (`Geometry::values`).
    let d = x.cmp_eq(V::ZERO).select(off_centre(mid), V::ZERO);
    let left = near.select(a + edge, mid - half * x);
    let right = near.select(b - edge, mid + half * x + d);
    // (point, offset from the nearer endpoint, the endpoint)
    [
        (left, near.select(edge, left - a), a),
        (right, near.select(-edge, right - b), b),
    ]
}

/// How far from `mid` the centre node is sampled: a couple of ulps, and at least the smallest
/// normal (next to 0 the neighbours are subnormal, which flushing math reads as 0).
#[inline(always)]
#[thermite::no_panic]
fn off_centre<V: RealMath>(mid: V) -> V {
    mid.abs() * <V as FloatConsts>::EPSILON + <V as SignedVector>::MIN_POSITIVE
}

/// Lanes where the error `err` is within `tol` times the `$L^1$` norm `l1` and the norm is
/// finite: with both infinite (sums that overflowed) the bare test would pass.
#[inline(always)]
#[thermite::no_panic]
pub(crate) fn fits<V: QuadratureVector>(err: V, l1: V, tol: <V as ComponentVector>::Component) -> V::Mask {
    err.within(l1, tol) & l1.all_components_finite()
}

/// A finite value (every component), or 0: an integrable singularity can still overflow at
/// the extreme nodes.
#[inline(always)]
#[thermite::no_panic]
fn finite<V: QuadratureVector>(y: V) -> V {
    y.all_components_finite().select(y, V::ZERO)
}

/// A panel `[pa, pb]` of the integration interval `[a, b]` (possibly all of it), and how its
/// points reach `f`: with their offset from the nearer of `a`, `b`, which is the panel's own
/// (exact) offset where that panel end is `a` or `b`, and formed directly otherwise.
#[derive(Clone, Copy)]
struct Geometry<V> {
    a: V,
    b: V,
    centre: V,
    pa: V,
    pb: V,
    mid: V,
    half: V,
}

#[thermite::no_panic_all]
impl<V: QuadratureVector> Geometry<V> {
    #[inline(always)]
    fn whole(a: V, b: V) -> Self {
        let half = (b - a) * V::HALF;
        let mid = a + half;
        Geometry {
            a,
            b,
            centre: mid,
            pa: a,
            pb: b,
            mid,
            half,
        }
    }

    #[inline(always)]
    fn panel(self, pa: V, pb: V) -> Self {
        let half = (pb - pa) * V::HALF;
        Geometry {
            pa,
            pb,
            mid: pa + half,
            half,
            ..self
        }
    }

    /// The segment end nearer the point `p`, and `p`'s offset from it: `c` (exact) when the
    /// panel end `end` it was placed from is a segment end, else formed directly.
    #[inline(always)]
    fn offset(&self, p: V, c: V, end: V) -> (V, V) {
        let exact = end.cmp_eq(self.a) | end.cmp_eq(self.b);
        let left = p.cmp_lt(self.centre);
        (
            exact.select(end, left.select(self.a, self.b)),
            exact.select(c, left.select(p - self.a, p - self.b)),
        )
    }

    /// `f` at the panel's centre, or a couple of ulps above it ([`off_centre`]) where that is
    /// not finite (a removable 0/0 like `$\frac{\sin x}{x}$` at 0). Where neither is (at 0 the point
    /// beside it is the smallest normal, whose square underflows: `$\sin^2 x / x^2$`), the
    /// mean of `f` at `$\pm\sqrt{\varepsilon}$` half-widths from the centre, whose first-order
    /// terms cancel. 0 if none of those is finite, and then lost (see
    /// [`values`](Geometry::values)).
    #[may_panic]
    #[inline(always)]
    fn centre_value<F: FnMut(V, V, V) -> V>(&self, f: &mut F) -> (V, V::Mask) {
        let mut y = V::ZERO;
        // One call site, and each pass runs only for lanes the ones before left without a value.
        let mut todo = V::ZERO.cmp_eq(V::ZERO);
        let wide = self.half.abs() * V::SQRT_EPSILON;
        let (mut pair, mut paired) = (V::ZERO, todo);
        let mut pass = 0;
        while pass < 4 && todo.any() {
            let x = match pass {
                0 => self.mid,
                1 => self.mid + off_centre(self.mid),
                2 => self.mid + wide,
                _ => self.mid - wide,
            };
            let (e, o) = self.offset(x, x - self.pa, self.pa);
            let v = f(x, e, o);
            let fine = v.all_components_finite();
            if pass < 2 {
                let ok = fine & todo;
                y = ok.select(v, y);
                todo &= !ok;
            } else {
                // Both points must be finite: one alone carries the first-order term.
                pair = fine.select(pair + v * V::HALF, pair);
                paired &= fine;
                if pass == 3 {
                    let ok = paired & todo;
                    y = ok.select(pair, y);
                    todo &= !ok;
                }
            }
            pass += 1;
        }
        (y, todo)
    }

    /// `$f_- + f_+$` and `$|f_-| + |f_+|$` at the node pair `x`, a non-finite value or a zero
    /// offset contributing nothing (the segment ends are never sampled), then `kept` and `lost`
    /// as in [`values`](Geometry::values). A point that rounds
    /// onto an end but keeps a nonzero offset is evaluated: the offset form can still place
    /// it, and the plain form's value there, when finite, carries a negligible weight.
    #[may_panic]
    #[inline(always)]
    fn pair<F: FnMut(V, V, V) -> V>(&self, f: &mut F, x: V, xc: V) -> (V, V, V::Mask, V::Mask) {
        let pts = points(self.pa, self.pb, self.mid, self.half, x, xc);
        let ([l, r], kept, lost) = self.values(f, pts, x.cmp_eq(V::ZERO));
        (l + r, l.component_abs() + r.component_abs(), kept, lost)
    }

    /// `f` at two points as [`points`] lays them out (point, offset, the end it is placed
    /// from), each 0 where not finite or at a zero offset, whether both were kept, and whether
    /// one away from the ends was lost (not finite, nor the value next to it): a region where
    /// `f` leaves the format, not an end singularity. In `centre` lanes the two points are the
    /// centre and the point just above it, and both values are the centre's, or the other's
    /// where the centre's is not finite.
    #[may_panic]
    #[inline(always)]
    fn values<F: FnMut(V, V, V) -> V>(
        &self,
        f: &mut F,
        pts: [(V, V, V); 2],
        centre: V::Mask,
    ) -> ([V; 2], V::Mask, V::Mask) {
        let mut oks = [V::ZERO.cmp_lt(V::ZERO); 2];
        let mut y = [V::ZERO; 2];
        // Passes 0 and 1 sample the points. 2 and 3 retry, a couple of ulps toward the panel's
        // inside, a point whose value was not finite away from the ends (a removable 0/0, an
        // isolated NaN), where the nearby value stands in for it. Near an end a value that is
        // not finite is the singularity's, and stays dropped. One call site.
        let near = self.half.abs() * V::SQRT_EPSILON;
        let mut i = 0;
        while i < 4 {
            let (p, c, end) = pts[i % 2];
            let (p, c, todo) = if i < 2 {
                (p, c, V::ZERO.cmp_eq(V::ZERO))
            } else {
                let todo = !oks[i % 2] & c.abs().cmp_gt(near) & !centre;
                let step = c.cmp_gt(V::ZERO).select(V::ONE, -V::ONE) * off_centre(p);
                (p + step, c + step, todo)
            };
            if todo.any() {
                let (e, o) = self.offset(p, c, end);
                let v = f(p, e, o);
                let ok = v.all_components_finite() & o.cmp_ne(V::ZERO) & todo;
                oks[i % 2] |= ok;
                y[i % 2] = ok.select(v, y[i % 2]);
            }
            i += 1;
        }
        let pick = oks[0].select(y[0], y[1]);
        let y = [centre.select(pick, y[0]), centre.select(pick, y[1])];
        let kept = (centre & (oks[0] | oks[1])) | (oks[0] & oks[1]);
        let far = [pts[0].1.abs().cmp_gt(near), pts[1].1.abs().cmp_gt(near)];
        let lost = (centre & !(oks[0] | oks[1])) | (!centre & ((!oks[0] & far[0]) | (!oks[1] & far[1])));
        (y, kept, lost)
    }

    /// [`pair`](Geometry::pair) for a node the same in every lane, so whether it is placed from
    /// the panel ends (`near`) is one branch instead of per-lane selects.
    #[may_panic]
    #[inline(always)]
    fn pair_node<F: FnMut(V, V, V) -> V>(&self, f: &mut F, x: V, xc: V, near: bool) -> (V, V, V::Mask, V::Mask) {
        // (left, right, their offsets from the nearer endpoint)
        let (left, right, cl, cr) = if near {
            let edge = self.half * xc;
            (self.pa + edge, self.pb - edge, edge, -edge)
        } else {
            // The centre's second point just above it, as in `points`.
            let hx = self.half * x;
            let d = x.cmp_eq(V::ZERO).select(off_centre(self.mid), V::ZERO);
            let (left, right) = (self.mid - hx, self.mid + hx + d);
            (left, right, left - self.pa, right - self.pb)
        };
        let pts = [(left, cl, self.pa), (right, cr, self.pb)];
        let ([l, r], kept, lost) = self.values(f, pts, x.cmp_eq(V::ZERO));
        (l + r, l.component_abs() + r.component_abs(), kept, lost)
    }

    /// [`pair_node`](Geometry::pair_node) at a tabulated node.
    #[may_panic]
    #[inline(always)]
    fn pair_at<F: FnMut(V, V, V) -> V>(&self, f: &mut F, x: Elem<V>, xc: Elem<V>) -> (V, V, V::Mask, V::Mask)
    where
        V: QuadratureVector,
    {
        self.pair_node(f, promote_element::<V>(x), promote_element::<V>(xc), xc < x)
    }

    /// Whether the panel ends at `a` or `b`, per lane.
    #[inline(always)]
    fn at_end(&self) -> V::Mask {
        self.pa.cmp_eq(self.a) | self.pb.cmp_eq(self.b)
    }
}

/// The most levels a nested family has.
const NEST_LEVELS: usize = 8;

/// A family of nested rules (`tables::patterson`): nodes by index in order of
/// appearance, level `k` adding `start[k]..start[k + 1]`, its weights covering
/// `0..start[k + 1]` at `w[row[k]..]`.
#[derive(Clone, Copy)]
struct Nest<E: 'static> {
    levels: usize,
    start: [usize; NEST_LEVELS + 1],
    row: [usize; NEST_LEVELS + 1],
    x: &'static [E],
    xc: &'static [E],
    w: &'static [E],
    /// Level 1's and level 0's interpolants at the end `x = 1` (`KP_EXT`, empty for Patterson's).
    ext: [&'static [E]; 4],
}

#[thermite::no_panic_all]
impl<E: QuadratureTables> Nest<E> {
    /// Patterson's, from the 3-point Gauss rule: 3, 7, ..., 255 points.
    #[inline(always)]
    fn patterson() -> Self {
        let (mut start, mut row) = ([0; NEST_LEVELS + 1], [0; NEST_LEVELS + 1]);
        let mut k = 0;
        while k <= E::PT_LEVELS {
            (start[k], row[k]) = (E::PT_START[k], E::PT_ROW[k]);
            k += 1;
        }
        Nest {
            levels: E::PT_LEVELS,
            start,
            row,
            x: E::PT_X,
            xc: E::PT_XC,
            w: E::PT_W,
            ext: [&[]; 4],
        }
    }

    /// From the 7-point Gauss rule: 7, 15 (G7K15), 31, 63 points.
    #[inline(always)]
    fn kronrod() -> Self {
        let (mut start, mut row) = ([0; NEST_LEVELS + 1], [0; NEST_LEVELS + 1]);
        let mut k = 0;
        while k <= E::KP_LEVELS {
            (start[k], row[k]) = (E::KP_START[k], E::KP_ROW[k]);
            k += 1;
        }
        Nest {
            levels: E::KP_LEVELS,
            start,
            row,
            x: E::KP_X,
            xc: E::KP_XC,
            w: E::KP_W,
            ext: E::KP_EXT,
        }
    }

    /// The level that introduces node index `i`.
    #[inline(always)]
    fn introduced(&self, i: usize) -> usize {
        // The constructors index `start[..=levels]`, so `levels <= NEST_LEVELS`: the clamp
        // never binds.
        let levels = self.levels.min(NEST_LEVELS);
        let mut k = 0;
        while k + 1 < levels && self.start[k + 1] <= i {
            k += 1;
        }
        k
    }
}

/// Evaluates nodes `from..to` of `nest` on the panel `g`, `LANES` at a time, adding each into
/// the sums of every level from its own through `top`. Padding lanes sit at the centre with
/// weight 0. The centre (index 0) is its own pair, so its lane is halved. Whether every value
/// was finite (a value that is not counts as 0), and whether one was lost (see
/// [`Geometry::values`]).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn nested_lanes<V: QuadratureVector, F: FnMut(V, V, V) -> V>(
    f: &mut F,
    nest: &Nest<Elem<V>>,
    g: &Geometry<V>,
    from: usize,
    to: usize,
    top: usize,
    acc: &mut [V; NEST_LEVELS],
    abs: &mut [V; NEST_LEVELS],
) -> (bool, bool) {
    // Not chunked like `nested_lanewise`: a call covers few vectors, and the chunk buffer costs
    // more than the accumulator traffic it saves.
    let (zero, one) = zero_one::<V>();
    let mut next = from;
    let (mut kept, mut lost) = (true, false);
    while next < to {
        let x = promote_slice::<V>(&nest.x[next..to], zero);
        let xc = promote_slice::<V>(&nest.xc[next..to], one);
        let (s, sa, ok, gone) = g.pair(f, x, xc);
        kept &= ok.all();
        lost |= gone.any();
        add_levels(nest, next, to, top, s, sa, acc, abs);
        next = to.min(next + V::LANES);
    }
    (kept, lost)
}

/// Adds the pair sums `s`, `sa` of nodes `next..` (one vector of them, to at most `to`) into
/// the sums of every level from their own through `top`. The centre (index 0) is its own
/// pair, so its lane is halved.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
#[thermite::no_panic]
fn add_levels<V: QuadratureVector>(
    nest: &Nest<Elem<V>>,
    next: usize,
    to: usize,
    top: usize,
    s: V,
    sa: V,
    acc: &mut [V; NEST_LEVELS],
    abs: &mut [V; NEST_LEVELS],
) {
    let (zero, _) = zero_one::<V>();
    let (mut s, mut sa) = (s, sa);
    if next == 0 {
        let once = V::prefix_mask(1).select(V::HALF, V::ONE);
        s *= once;
        sa *= once;
    }
    // `top < NEST_LEVELS` (it indexes `acc`), and the tables cover every row: the clamp never
    // binds and every `get` succeeds.
    let top = top.min(NEST_LEVELS - 1);
    let mut k = nest.introduced(next);
    while k <= top {
        let len = nest.start[k + 1];
        let row = nest.row[k];
        if next < len
            && let Some(w) = nest.w.get(row + next..row + to.min(len))
        {
            let wk = promote_slice::<V>(w, zero);
            acc[k] = wk.mul_adde(s, acc[k]);
            abs[k] = wk.mul_adde(sa, abs[k]);
        }
        k += 1;
    }
}

/// [`nested_lanes`] for every lane its own integral: one node at a time, in every lane. The
/// lanes where a value was lost (see [`Geometry::values`]).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn nested_lanewise<V: QuadratureVector, F: FnMut(V, V, V) -> V>(
    f: &mut F,
    nest: &Nest<Elem<V>>,
    g: &Geometry<V>,
    from: usize,
    to: usize,
    top: usize,
    acc: &mut [V; NEST_LEVELS],
    abs: &mut [V; NEST_LEVELS],
) -> V::Mask {
    // Nodes are evaluated a chunk at a time, then each level's sums take the chunk in node
    // order with the accumulators in registers (the same operations as node by node).
    const CHUNK: usize = 8;
    let mut lost = V::ZERO.cmp_lt(V::ZERO);
    let mut i = from;
    while i < to {
        let end = to.min(i + CHUNK);
        let mut vals = [(V::ZERO, V::ZERO); CHUNK];
        let mut c = 0;
        while c < CHUNK && i + c < end {
            let n = i + c;
            vals[c] = if n == 0 {
                let (y, gone) = g.centre_value(f);
                lost |= gone;
                (y, y.component_abs())
            } else {
                let (s, sa, _, gone) = g.pair_at(f, nest.x[n], nest.xc[n]);
                lost |= gone;
                (s, sa)
            };
            c += 1;
        }
        let mut k = nest.introduced(i);
        while k <= top {
            // Level `k` covers the nodes below `start[k + 1]`, past `i` from `introduced(i)` on.
            let row = nest.row[k];
            let w = &nest.w[row + i..row + end.min(nest.start[k + 1])];
            let (mut s, mut sa) = (acc[k], abs[k]);
            let mut c = 0;
            while c < w.len() && c < CHUNK {
                let wk = promote_element::<V>(w[c]);
                s = wk.mul_adde(vals[c].0, s);
                sa = wk.mul_adde(vals[c].1, sa);
                c += 1;
            }
            (acc[k], abs[k]) = (s, sa);
            k += 1;
        }
        i = end;
    }
    lost
}

/// Neumaier's compensated sum, branch-free: a row of a deep level adds thousands of terms.
#[derive(Clone, Copy)]
struct Sum<V> {
    s: V,
    c: V,
}

#[thermite::no_panic_all]
impl<V: RealMath> Sum<V> {
    #[inline(always)]
    fn zero() -> Self {
        Sum { s: V::ZERO, c: V::ZERO }
    }

    #[inline(always)]
    fn add(&mut self, y: V) {
        let t = self.s + y;
        let big = self.s.abs().cmp_ge(y.abs());
        self.c += big.select((self.s - t) + y, (y - t) + self.s);
        self.s = t;
    }

    #[inline(always)]
    fn value(self) -> V {
        self.s + self.c
    }
}

/// A nested rule's full estimate at one level: the integral, its `$L^1$` norm, and the edge
/// term, what truncating the rule leaves out (tanh-sinh only, 0 for a rule on the whole
/// interval), the lanes whose nodes nearest an end saw the sign of divergence (tanh-sinh
/// only), and the lanes that lost a value away from the ends at this level or any before (see
/// [`Geometry::values`]).
struct Estimate<V: GenericVector> {
    value: V,
    l1: V,
    edge: V,
    rising: V::Mask,
    lost: V::Mask,
}

/// The level loop of the nested rules, as a state machine driven from the integrator body
/// (a closure here would be compiled without the dispatched target features):
///
/// ```rust,ignore
/// let mut lv = Levels::<V, MIN, MAX>::new(tolerance, bail);
/// while let Some(level) = lv.next() {
///     lv.add(/* the full estimate at `level` */);
/// }
/// lv.finish()
/// ```
///
/// Levels run `0..=MAX` in order, and the error estimate is the difference of consecutive
/// levels. Per lane in the first form, uniform across lanes in the second.
///
/// The reported error adds the edge term at the stop: an estimate of the area past the last
/// node the format can place (`$\int_0 x^{-0.9}$` in binary32 loses about `$10^{-3}$` of its area
/// there). A lane whose edge term alone exceeds the tolerance stops with the rest but is not
/// `converged`: more levels cannot reach that area.
///
/// With `bail` nonzero, a lane whose error shrinks by less than `bail` from one level to the
/// next (past `MIN`) stops unconverged: it is converging algebraically, and another rule will
/// do better. `bail` is a policy constant, so the test folds away at 0.
///
/// With `PREDICT`, a lane also needs the predicted error of its newest estimate,
/// `$d_L^2 / d_{L-1}$` from the last two differences, within `target` (set by
/// [`predicting`](Levels::predicting)): the difference is the error of the level before, and
/// where the error does not square from level to level, stopping on it alone leaves the
/// newest estimate short of `target`.
///
/// With `TREND`, a lane also needs its newest difference to have squared, relative to `$L^1$`
/// (`$d_L / L^1 \le (d_{L-1} / L^1)^2$`), or the difference its last two predicted for this
/// level, `$d_{L-1}^2 / d_{L-2}$`, within the tolerance. A rule converging double-exponentially
/// passes the first. Past an interior kink the estimates converge algebraically and oscillate,
/// and two consecutive levels can agree by accident far below the true error, failing both.
/// A difference within `quiet` (set by [`trending`](Levels::trending)) skips the check. To
/// stop converged, the squaring must hold twice running and the trend counts only past `MIN`:
/// one large drop, or a rule still sampling an oscillation coarsely, passes either once by
/// accident. A lane whose edge term keeps it from the tolerance stops on the single test.
/// [`trending_until`](Levels::trending_until) limits the check to the first levels.
struct Levels<
    V: QuadratureVector,
    const MIN: u32,
    const MAX: u32,
    const PREDICT: bool = false,
    const TREND: bool = false,
> {
    tolerance: V,
    target: V,
    quiet: V,
    /// The last level `TREND` checks.
    trend_last: u32,
    bail: u32,
    value: V,
    error: V,
    norm: V,
    edge: V,
    last_err: V,
    /// The difference before `last_err`, with `TREND`.
    prev_err: V,
    /// The last level's factor for algebraic convergence ([`algebraic`]).
    factor: V::Component,
    /// The newest estimate of lanes still going.
    i_prev: V,
    grew: V::Mask,
    done: V::Mask,
    converged: V::Mask,
    /// Lanes stopped by the format: the estimates grew, or the edge term exceeds the tolerance.
    limited: V::Mask,
    /// Lanes whose last level (the stopping one, for lanes done) saw the sign of a divergent end.
    rising: V::Mask,
    /// Lanes whose estimate or `$L^1$` norm left the format, or whose `f` did away from the ends
    /// (stopped at once).
    blown: V::Mask,
    /// The next level to evaluate.
    next: u32,
    stop: bool,
}

#[thermite::no_panic_all]
impl<V: QuadratureVector, const MIN: u32, const MAX: u32, const PREDICT: bool, const TREND: bool>
    Levels<V, MIN, MAX, PREDICT, TREND>
{
    #[inline(always)]
    fn new(tolerance: V, bail: u32) -> Self {
        const { assert!(1 <= MIN && MIN <= MAX, "levels need 1 <= MIN <= MAX") };
        let never = V::ZERO.cmp_lt(V::ZERO);
        Levels {
            tolerance,
            target: tolerance,
            quiet: V::ZERO,
            trend_last: u32::MAX,
            bail,
            value: V::ZERO,
            error: V::INFINITY,
            norm: V::ZERO,
            edge: V::ZERO,
            last_err: V::INFINITY,
            prev_err: V::INFINITY,
            factor: <V::Component as NumericVector>::ONE,
            i_prev: V::ZERO,
            grew: never,
            done: never,
            converged: never,
            limited: never,
            rising: never,
            blown: never,
            next: 0,
            stop: false,
        }
    }

    /// The target the predicted error must meet (relative to `$L^1$`), with `PREDICT`.
    #[inline(always)]
    fn predicting(mut self, target: V) -> Self {
        self.target = target;
        self
    }

    /// The difference (relative to `$L^1$`) below which `TREND` accepts without its check.
    #[inline(always)]
    fn trending(mut self, quiet: V) -> Self {
        self.quiet = quiet;
        self
    }

    /// `TREND` checks only up to `level`.
    #[inline(always)]
    fn trending_until(mut self, level: u32) -> Self {
        self.trend_last = level;
        self
    }

    /// Lanes outside `live` hold an empty interval, or belong to another rule: finished from the
    /// start with value 0 and error 0, so they neither drive the levels deeper nor fail.
    #[inline(always)]
    fn only(mut self, live: V::Mask) -> Self {
        self.done = !live;
        self.converged = !live;
        self.error = live.select(self.error, V::ZERO);
        self
    }

    /// The level to evaluate next, if any.
    #[inline(always)]
    fn next(&self) -> Option<u32> {
        if self.stop || self.next > MAX {
            None
        } else {
            Some(self.next)
        }
    }

    /// Takes the full estimate at the level [`next`](Levels::next) returned.
    #[inline(always)]
    fn add(&mut self, e: Estimate<V>) {
        levels_add(self, e)
    }

    #[inline(always)]
    fn add_inline(&mut self, e: Estimate<V>) {
        let level = self.next;
        self.next += 1;
        if level == 0 {
            // Lanes done already ([`only`](Levels::only)) keep their zeros.
            self.value = self.done.select(self.value, e.value);
            self.norm = self.done.select(self.norm, e.l1);
            (self.edge, self.i_prev) = (e.edge, e.value);
            return;
        }
        let never = V::ZERO.cmp_lt(V::ZERO);
        // The tolerances are constants: their value component is the plain tolerance.
        let (tolerance, target) = (self.tolerance.component(0), self.target.component(0));
        let done = self.done;
        // Every component is judged against its own `l1`, and the growth tests fire on any.
        let err = (e.value - self.i_prev).error_abs();
        let (est, factor) = algebraic(err, self.last_err, self.factor);

        // Thrash rule: past level 4, an error that grows twice running means the
        // estimate stopped improving, so keep the one before.
        let grows = if level > 4 {
            (err * V::splat(<V::Element as FloatElement>::from_int(3)) * V::HALF).any_component_gt(self.last_err)
        } else {
            never
        };
        // A lane that has seen only zeros stops only at the last level: a feature between the
        // nodes so far (a window, a compact kernel) would otherwise pass as an exact 0.
        let ok = if level >= MAX {
            fits(est, e.l1, tolerance) & !done
        } else if level >= MIN {
            fits(est, e.l1, tolerance) & !done & e.l1.any_component_gt(V::ZERO)
        } else {
            never
        };
        // NaN (0/0: two exact levels) passes, but growth from 0 (inf) does not.
        let ok = if const { PREDICT } {
            ok & !err
                .component_mul(err.component_div(self.last_err))
                .exceeds(e.l1, target)
        } else {
            ok
        };
        // `ok` stops a lane as converged. `settled`, looser, also stops one whose edge term keeps
        // it from the tolerance (the format's limit, which more levels cannot pass).
        let (ok, settled) = if const { TREND } && level <= self.trend_last {
            let trend = self.last_err.component_mul(self.last_err.component_div(self.prev_err));
            // Relative to `l1`, the newest difference at most the square of the one before, and
            // for `ok` that one the square of its own predecessor: one large drop squares by
            // accident.
            let last = self.last_err.component_div(e.l1);
            let prev = self.prev_err.component_div(e.l1);
            let squared = !err.component_div(e.l1).any_component_gt(last.component_mul(last));
            let twice = squared
                & !last.any_component_gt(prev.component_mul(prev))
                & V::INFINITY.any_component_gt(self.prev_err);
            let quiet = err.within(e.l1, self.quiet.component(0));
            let trended = !trend.exceeds(e.l1, tolerance);
            // For `ok`, the trend needs one level past the first that may stop: there, a rule
            // still sampling an oscillation coarsely shows a steady trend by accident.
            let late = if level > MIN { trended } else { never };
            (ok & (twice | quiet | late), ok & (squared | quiet | trended))
        } else {
            (ok, ok)
        };
        let slow = if self.bail != 0 && level > MIN {
            (err * V::splat(<V::Element as FloatElement>::from_int(self.bail as LargeInt)))
                .any_component_gt(self.last_err)
                & !ok
        } else {
            never
        };
        let reached = fits(est + e.edge, e.l1, tolerance);
        let ok = ok & reached | settled & !reached;
        // A sum beyond the format, or a region where `f` is: more levels only add to it.
        let blown = (!(e.l1.all_components_finite() & e.value.all_components_finite()) | e.lost) & !done;
        self.blown |= blown;
        let give_up = ((grows & self.grew) | slow | blown) & !done;

        let value = ok.select(e.value, give_up.select(self.i_prev, self.value));
        let error = ok.select(est + e.edge, give_up.select(self.last_err + self.edge, self.error));
        let norm = ok.select(e.l1, self.norm);
        self.converged |= ok & reached;
        self.limited |= (ok & !reached) | (grows & self.grew & !done);
        self.rising = (done & self.rising) | (!done & e.rising);
        let done = done | ok | give_up;
        self.done = done;
        if done.all() {
            (self.value, self.error, self.norm) = (value, error, norm);
            self.stop = true;
            return;
        }
        self.grew = grows;
        self.factor = factor;
        // A lane still going reports, should it stop unconverged, the larger of its last two
        // differences: where the levels converge irregularly (an oscillation the nodes cannot
        // resolve near an end), the newest can fall below the error left.
        let open = est.component_max(self.last_err) + e.edge;
        self.prev_err = self.last_err;
        self.last_err = err;
        self.edge = e.edge;
        self.i_prev = e.value;
        // Lanes still going track the newest estimate.
        self.value = done.select(value, e.value);
        self.error = done.select(error, open);
        self.norm = done.select(norm, e.l1);
    }

    #[inline(always)]
    fn finish(self) -> Integral<V, V::Mask> {
        Integral {
            value: self.value,
            error: self.error,
            l1: self.norm,
            levels: self.next - 1,
            converged: self.converged,
            outcome: lane_outcome(self.converged, self.limited, self.rising, self.blown),
        }
    }
}

/// The error left after a level whose difference `err` follows `last`: `err` itself where the
/// differences at least halve (the rest of their geometric series is no larger), else, where
/// they shrink by a ratio `r` above 1/2 (algebraic convergence: a jump, an oscillation the
/// nodes still undersample), the series' remainder `$d\,r / (1 - r)$`, at most 16 times `err`.
/// A difference that did not shrink keeps `err`: the series says nothing there.
/// The factor is also returned: the next level takes the larger of its own and this one, so
/// a single drop that two levels' agreement makes by accident does not clear the evidence.
#[inline(always)]
#[thermite::no_panic]
fn algebraic<V: QuadratureVector>(err: V, last: V, before: V::Component) -> (V, V::Component) {
    type C<V> = <V as ComponentVector>::Component;
    let r = err.error_ratio(last);
    let one = <C<V> as NumericVector>::ONE;
    let cap = <C<V> as GenericVector>::splat(<<C<V> as GenericVector>::Element as FloatElement>::from_int(16));
    let slow = r.cmp_gt(<C<V> as FloatVector>::HALF) & r.cmp_lt(one);
    let factor = slow.select((r / (one - r)).min(cap), one);
    (err.component_mul(V::splat_components(factor.max(before))), factor)
}

/// [`Levels::add`], outlined: it does not depend on the integrand, so one copy serves them all.
#[thermite::dispatch(V, outline)]
#[thermite::no_panic]
fn levels_add<V: QuadratureVector, const MIN: u32, const MAX: u32, const PREDICT: bool, const TREND: bool>(
    lv: &mut Levels<V, MIN, MAX, PREDICT, TREND>,
    e: Estimate<V>,
) {
    lv.add_inline(e)
}

/// The outcome of a per-lane run of levels: converged everywhere, or not, each lane that did
/// not stopped by the format (`limited`) or else by the deepest level. Probably divergent
/// where such a lane's last level saw the sign (`rising`), overflowed where its sums left the
/// format (`blown`).
#[inline(always)]
#[thermite::no_panic]
fn lane_outcome<M: GenericMask>(converged: M, limited: M, rising: M, blown: M) -> Outcome {
    let open = !converged;
    if !open.any() {
        Outcome::Converged
    } else if (open & blown).any() {
        Outcome::Overflow
    } else if (open & rising).any() {
        Outcome::ProbablyDivergent
    } else if (open & !limited).any() {
        Outcome::MaxDepth
    } else {
        Outcome::Roundoff
    }
}

/// Lane 0 of a lanes-form result, every lane of which holds the same value.
#[inline(always)]
#[thermite::no_panic]
fn lane0<V: GenericVector>(r: Integral<V, V::Mask>) -> Integral<V::Element, bool> {
    Integral {
        value: r.value.extract::<0>(),
        error: r.error.extract::<0>(),
        l1: r.l1.extract::<0>(),
        levels: r.levels,
        converged: r.converged.all(),
        outcome: r.outcome,
    }
}
