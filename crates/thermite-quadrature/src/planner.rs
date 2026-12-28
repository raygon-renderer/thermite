//! [`QuadraturePlanner`]: an integration with hints about the integrand.

use super::auto::planned_lanes;
use super::auto::planned_per_lane;
use super::points::{Point, Points};
use super::*;

/// The most breakpoints a [`QuadraturePlanner`] holds.
pub const MAX_BREAKPOINTS: usize = 16;

/// An integral over `[a, b]` with what is known about the integrand: breakpoints, where it
/// has a kink, a jump or a singularity, and which of them (or of `a`, `b`) are singular.
///
/// The interval is split at the breakpoints, and each segment integrated on its own:
///
/// - A kink or jump at a breakpoint is a segment end, so no rule has to find it.
/// - A segment with a singular end starts on tanh-sinh, skipping the Gauss-Kronrod attempts
///   and bisections [`Auto`] spends discovering it.
/// - The `_with_offset` integrands get each point's nearer segment end and its exact offset
///   from it, so a singularity at a breakpoint `c` is formed from an exact `x - c`: where the
///   end is `c`, the offset is `x - c`. A singular point wants this form: in the plain one,
///   the points closer to `c` than its rounding round onto `c`, where the integrand is not
///   finite, and are lost (about `$\sqrt{\mathrm{ulp}(c)}$` of the area of a
///   `$|x - c|^{-1/2}$` singularity).
///
/// `a` and `b` may be infinite. Per lane, the segment reaching an infinite end runs [`ExpSinh`]
/// (`$(-\infty, \infty)$` with no breakpoints: [`SinhSinh`]), which does not subdivide, so a kink
/// out on a half line wants a breakpoint there. Across lanes, half lines are mapped onto finite
/// stretches and integrated adaptively, so kinks there are found and learned like any other.
///
/// A planner holds the points for one of the two forms: `QuadraturePlanner<V>` (vectors, one
/// interval per lane) for [`integrate`](QuadraturePlanner::integrate), and
/// `QuadraturePlanner<V::Element>` for
/// [`integrate_lanes_in`](QuadraturePlanner::integrate_lanes_in). Breakpoints of the first
/// must run from `a` to `b` in every lane. A lane that has no use for one can put it on an
/// end, where its segment is empty. Those of the second may come in any order: they are
/// sorted, and any outside the open interval dropped.
///
/// ```rust,ignore
/// // |x - 1/3|^{-1/2} on [0, 1]: the singularity becomes two segment ends.
/// let c = 1.0 / 3.0;
/// let plan = QuadraturePlanner::new(0.0, 1.0).singular_point(c);
/// let r = plan.integrate_lanes_in_with_offset::<DefaultQuadrature, f64x4, _, _>(&mut scratch, |x, end, d| {
///     let d = end.cmp_eq(f64x4::splat(c)).select(d, x - f64x4::splat(c));
///     d.abs().sqrt().recip()
/// });
/// ```
#[derive(Clone, Copy, Debug)]
pub struct QuadraturePlanner<T> {
    a: Point<T>,
    b: Point<T>,
    inner: Points<T, MAX_BREAKPOINTS>,
}

/// The ends of a planner's segments in order, `a` first and `b` last, as the integrators take
/// them: positions and singular marks side by side.
struct Ends<T> {
    x: [T; MAX_BREAKPOINTS + 2],
    singular: [bool; MAX_BREAKPOINTS + 2],
    len: usize,
}

#[thermite::no_panic_all]
impl<T: Copy> Ends<T> {
    #[inline(always)]
    fn of(a: Point<T>, inner: &[Point<T>], b: Point<T>) -> Self {
        let mut e = Ends {
            x: [a.x; MAX_BREAKPOINTS + 2],
            singular: [false; MAX_BREAKPOINTS + 2],
            len: 0,
        };
        // `inner` is a planner's, at most `MAX_BREAKPOINTS` long: every push lands.
        let mut push = |p: Point<T>| {
            if let (Some(x), Some(s)) = (e.x.get_mut(e.len), e.singular.get_mut(e.len)) {
                (*x, *s) = (p.x, p.singular);
                e.len += 1;
            }
        };
        push(a);
        for &p in inner {
            push(p);
        }
        push(b);
        e
    }

    #[inline(always)]
    fn x(&self) -> &[T] {
        &self.x[..self.len.min(MAX_BREAKPOINTS + 2)]
    }

    #[inline(always)]
    fn singular(&self) -> &[bool] {
        &self.singular[..self.len.min(MAX_BREAKPOINTS + 2)]
    }
}

#[thermite::no_panic_all]
impl<T: Copy> QuadraturePlanner<T> {
    /// `$\int_a^b$`, nothing known about the integrand.
    #[inline(always)]
    pub fn new(a: T, b: T) -> Self {
        QuadraturePlanner {
            a: Point { x: a, singular: false },
            b: Point { x: b, singular: false },
            inner: Points::new(a),
        }
    }

    #[may_panic]
    #[inline(always)]
    fn with(mut self, x: T, singular: bool) -> Self {
        assert!(
            self.inner.push(Point { x, singular }),
            "a QuadraturePlanner holds at most 16 breakpoints"
        );
        self
    }

    /// Adds a breakpoint: a point where the integrand, or a derivative, is discontinuous.
    // Asserts through `with` past `MAX_BREAKPOINTS`.
    #[may_panic]
    #[inline(always)]
    pub fn breakpoint(self, x: T) -> Self {
        self.with(x, false)
    }

    /// Adds a breakpoint where the integrand is singular.
    #[may_panic]
    #[inline(always)]
    pub fn singular_point(self, x: T) -> Self {
        self.with(x, true)
    }

    /// Marks `a` as singular.
    #[inline(always)]
    pub fn singular_start(mut self) -> Self {
        self.a.singular = true;
        self
    }

    /// Marks `b` as singular.
    #[inline(always)]
    pub fn singular_end(mut self) -> Self {
        self.b.singular = true;
        self
    }

    /// `a`, and whether it is singular.
    #[inline(always)]
    pub fn start(&self) -> Point<T> {
        self.a
    }

    /// `b`, and whether it is singular.
    #[inline(always)]
    pub fn end(&self) -> Point<T> {
        self.b
    }

    /// The breakpoints, in the order given (the one-integral form sorts them when it
    /// integrates, and a learned planner is sorted).
    #[inline(always)]
    pub fn breakpoints(&self) -> &[Point<T>] {
        self.inner.as_slice()
    }

    /// The number of segments, one more than the breakpoints.
    #[inline(always)]
    pub fn segments(&self) -> usize {
        self.inner.as_slice().len() + 1
    }

    #[inline(always)]
    fn ends(&self) -> Ends<T> {
        Ends::of(self.a, self.inner.as_slice(), self.b)
    }
}

impl<V: QuadratureVector> QuadraturePlanner<V> {
    /// `$\int_a^b f$` per lane, each lane its own interval and breakpoints. See
    /// [`Quadrature::integrate`].
    #[inline(always)]
    pub fn integrate<Q, F>(&self, mut f: F) -> Integral<V, V::Mask>
    where
        Q: QuadraturePolicy,
        F: FnMut(V) -> V,
    {
        self.integrate_with_offset::<Q, _>(
            #[inline(always)]
            move |x, _, _| f(x),
        )
    }

    /// As [`integrate`](QuadraturePlanner::integrate), with `f` also given each point's
    /// nearer segment end and offset from it, as `f(x, end, offset)`.
    #[inline(always)]
    pub fn integrate_with_offset<Q, F>(&self, f: F) -> Integral<V, V::Mask>
    where
        Q: QuadraturePolicy,
        F: FnMut(V, V, V) -> V,
    {
        let e = self.ends();
        planned_per_lane::<Q, V, F>(f, e.x(), e.singular())
    }
}

impl<E: Copy + PartialOrd> QuadraturePlanner<E> {
    /// The ends sorted from `a` to `b`, breakpoints outside the open interval dropped and
    /// repeated ones merged.
    #[inline(always)]
    fn sorted(&self) -> Self {
        QuadraturePlanner {
            inner: self.inner.sorted_between(self.a.x, self.b.x),
            ..*self
        }
    }

    /// `$\int_a^b f$` for one integral across the lanes, its subintervals kept in `scratch`.
    /// See [`QuadratureLanesIn::integrate_lanes_in`]. `scratch` needs room for at least one
    /// panel per segment.
    #[inline(always)]
    pub fn integrate_lanes_in<Q, V, F, S>(&self, scratch: &mut S, mut f: F) -> Integral<E, bool>
    where
        Q: QuadraturePolicy,
        V: QuadratureVector + GenericVector<Element = E>,
        F: FnMut(V) -> V,
        S: Panels<V> + ?Sized,
    {
        self.integrate_lanes_in_with_offset::<Q, V, _, S>(
            scratch,
            #[inline(always)]
            move |x, _, _| f(x),
        )
    }

    /// As [`integrate_lanes_in`](QuadraturePlanner::integrate_lanes_in), with `f` also given
    /// each point's nearer segment end and offset from it, as `f(x, end, offset)`.
    #[inline(always)]
    pub fn integrate_lanes_in_with_offset<Q, V, F, S>(&self, scratch: &mut S, f: F) -> Integral<E, bool>
    where
        Q: QuadraturePolicy,
        V: QuadratureVector + GenericVector<Element = E>,
        F: FnMut(V, V, V) -> V,
        S: Panels<V> + ?Sized,
    {
        let e = self.sorted().ends();
        planned_lanes::<Q, V, F, S, false>(scratch, f, e.x(), e.singular()).0
    }

    /// As [`integrate_lanes_in`](QuadraturePlanner::integrate_lanes_in), and this planner
    /// with what the run learned about `f`: the kinks and jumps its bisection closed in on
    /// become breakpoints, and the singular points it located, and the ends it found singular,
    /// become singular points.
    ///
    /// Keep the returned planner for the next integral of the same function (or one shaped
    /// like it: a parameter sweep): it starts from the features instead of rediscovering them,
    /// a kink in a few vectors of calls instead of hundreds, a singular end straight on
    /// tanh-sinh. Learned points are hints, accurate to the panel that found them, and a run
    /// converges with them either way. Points past [`MAX_BREAKPOINTS`] are dropped, and
    /// segments reaching an infinite end learn nothing (they do not subdivide).
    ///
    /// ```rust,ignore
    /// let (r, plan) = QuadraturePlanner::new(0.0, 1.0).learn_lanes_in::<Q, f64x4, _, _>(&mut scratch, f);
    /// // Later, the same f (or f with other parameters):
    /// let r = plan.integrate_lanes_in::<Q, f64x4, _, _>(&mut scratch, f);
    /// ```
    #[inline(always)]
    pub fn learn_lanes_in<Q, V, F, S>(&self, scratch: &mut S, mut f: F) -> (Integral<E, bool>, Self)
    where
        Q: QuadraturePolicy,
        V: QuadratureVector + GenericVector<Element = E>,
        F: FnMut(V) -> V,
        S: Panels<V> + ?Sized,
    {
        self.learn_lanes_in_with_offset::<Q, V, _, S>(
            scratch,
            #[inline(always)]
            move |x, _, _| f(x),
        )
    }

    /// As [`learn_lanes_in`](QuadraturePlanner::learn_lanes_in), with `f` called as
    /// `f(x, end, offset)`.
    #[inline(always)]
    pub fn learn_lanes_in_with_offset<Q, V, F, S>(&self, scratch: &mut S, f: F) -> (Integral<E, bool>, Self)
    where
        Q: QuadraturePolicy,
        V: QuadratureVector + GenericVector<Element = E>,
        F: FnMut(V, V, V) -> V,
        S: Panels<V> + ?Sized,
    {
        let p = self.sorted();
        let e = p.ends();
        let (r, found) = planned_lanes::<Q, V, F, S, true>(scratch, f, e.x(), e.singular());
        let mut learned = p;
        for q in found.as_slice() {
            // A point already an end only gains the singular mark. Past capacity, one is dropped.
            if q.x == learned.a.x {
                learned.a.singular |= q.singular;
            } else if q.x == learned.b.x {
                learned.b.singular |= q.singular;
            } else {
                learned.inner.merge(q.x, q.singular);
            }
        }
        (r, learned.sorted())
    }

    /// As [`learn_lanes_in`](QuadraturePlanner::learn_lanes_in), allocating the scratch.
    #[cfg(feature = "alloc")]
    #[inline(always)]
    pub fn learn_lanes<Q, V, F>(&self, f: F) -> (Integral<E, bool>, Self)
    where
        Q: QuadraturePolicy,
        V: QuadratureVector + GenericVector<Element = E>,
        F: FnMut(V) -> V,
    {
        let mut scratch = alloc::vec::Vec::new();
        self.learn_lanes_in::<Q, V, F, _>(&mut scratch, f)
    }

    /// As [`integrate_lanes_in`](QuadraturePlanner::integrate_lanes_in), allocating the
    /// scratch.
    #[cfg(feature = "alloc")]
    #[inline(always)]
    pub fn integrate_lanes<Q, V, F>(&self, f: F) -> Integral<E, bool>
    where
        Q: QuadraturePolicy,
        V: QuadratureVector + GenericVector<Element = E>,
        F: FnMut(V) -> V,
    {
        let mut scratch = alloc::vec::Vec::new();
        self.integrate_lanes_in::<Q, V, F, _>(&mut scratch, f)
    }

    /// As [`integrate_lanes_in_with_offset`](QuadraturePlanner::integrate_lanes_in_with_offset),
    /// allocating the scratch.
    #[cfg(feature = "alloc")]
    #[inline(always)]
    pub fn integrate_lanes_with_offset<Q, V, F>(&self, f: F) -> Integral<E, bool>
    where
        Q: QuadraturePolicy,
        V: QuadratureVector + GenericVector<Element = E>,
        F: FnMut(V, V, V) -> V,
    {
        let mut scratch = alloc::vec::Vec::new();
        self.integrate_lanes_in_with_offset::<Q, V, F, _>(&mut scratch, f)
    }
}
