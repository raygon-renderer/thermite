//! One spline, evaluated with lanes as points.

use core::marker::PhantomData;

use thermite::prelude::*;

use crate::fetch::{self, Fetch};
use crate::{Basis, Knots, ParamMap, SplineVector, coeff_count, segment_start};

/// One spline: a knot set and `(segments - 1) * STRIDE + WIDTH` coefficients
/// (see [`Basis::STRIDE`]).
///
/// Segment `i` reads `coeffs[i * STRIDE .. i * STRIDE + WIDTH]`. How those reads are done is a
/// [`Fetch`] strategy (see [`fetch`]).
#[derive(Debug)]
pub struct Spline<'a, E, K, B> {
    knots: K,
    coeffs: &'a [E],
    _basis: PhantomData<B>,
}

#[thermite::no_panic_all]
impl<E, K: Clone, B> Clone for Spline<'_, E, K, B> {
    fn clone(&self) -> Self {
        Self {
            knots: self.knots.clone(),
            coeffs: self.coeffs,
            _basis: PhantomData,
        }
    }
}

#[thermite::no_panic_all]
impl<'a, E: FloatElement, K: Knots<E>, B: Basis> Spline<'a, E, K, B> {
    /// # Panics
    ///
    /// If `coeffs.len() != (knots.segments() - 1) * B::STRIDE + B::WIDTH`, or
    /// `coeffs` is longer than `i32::MAX`.
    #[may_panic]
    pub fn new(knots: K, coeffs: &'a [E]) -> Self {
        assert_eq!(
            coeffs.len(),
            coeff_count::<B>(knots.segments()),
            "coefficient count must be (segments - 1) * STRIDE + WIDTH"
        );
        assert!(coeffs.len() <= i32::MAX as usize, "too many coefficients");
        Self {
            knots,
            coeffs,
            _basis: PhantomData,
        }
    }

    pub fn knots(&self) -> &K {
        &self.knots
    }

    pub fn coeffs(&self) -> &'a [E] {
        self.coeffs
    }

    /// The spline at each lane of `x`, reading coefficients with
    /// [`fetch::Transposed`]: no hardware gathers.
    #[inline(always)]
    pub fn eval<V: SplineVector<Element = E>>(&self, x: V) -> V {
        self.eval_with::<V, fetch::Transposed>(x)
    }

    /// [`eval`](Self::eval) with a chosen coefficient-read strategy. Bases wider
    /// than 4, and lane counts that are not 1, 2 or a multiple of 4, always use
    /// [`lookup`](GenericVector::lookup). Knots with
    /// [`SINGLE_SEGMENT`](Knots::SINGLE_SEGMENT) ignore `F` and broadcast.
    #[inline(always)]
    pub fn eval_with<V: SplineVector<Element = E>, F: Fetch>(&self, x: V) -> V {
        let (i, t) = self.knots.locate(x);
        let c = segment_coeffs::<V, K, B, F>(self.coeffs, i);
        if const { K::SINGLE_SEGMENT } {
            // The taps are loop-invariant: their power form hoists out of loops.
            return B::combine_power(t, &c);
        }
        B::combine(t, &c)
    }

    /// Value and first derivative `$\frac{d}{dx}$` at each lane of `x`. The coefficients
    /// are read once for both. Outside the domain, the derivative is the one
    /// at the nearest end.
    #[inline(always)]
    pub fn eval_d<V: SplineVector<Element = E>>(&self, x: V) -> (V, V) {
        self.eval_d_with::<V, fetch::Transposed>(x)
    }

    /// [`eval_d`](Self::eval_d) with a chosen read strategy.
    #[inline(always)]
    pub fn eval_d_with<V: SplineVector<Element = E>, F: Fetch>(&self, x: V) -> (V, V) {
        let (i, t, dt) = self.knots.locate_scaled(x);
        let c = segment_coeffs::<V, K, B, F>(self.coeffs, i);
        let [v, d, _] = B::combine_jet(t, &c);
        (v, d * dt)
    }

    /// Value, first and second derivatives at each lane of `x`, from one read
    /// of the coefficients.
    #[inline(always)]
    pub fn eval_d2<V: SplineVector<Element = E>>(&self, x: V) -> (V, V, V) {
        self.eval_d2_with::<V, fetch::Transposed>(x)
    }

    /// [`eval_d2`](Self::eval_d2) with a chosen read strategy.
    #[inline(always)]
    pub fn eval_d2_with<V: SplineVector<Element = E>, F: Fetch>(&self, x: V) -> (V, V, V) {
        let (i, t, dt) = self.knots.locate_scaled(x);
        let c = segment_coeffs::<V, K, B, F>(self.coeffs, i);
        let [v, d, d2] = B::combine_jet(t, &c);
        (v, d * dt, d2 * (dt * dt))
    }

    /// `out[p] = self(xs[p])` for every point, `V::LANES` at a time. The tail
    /// is padded into one more vector.
    ///
    /// # Panics
    ///
    /// If `xs` and `out` differ in length.
    #[inline(always)]
    #[may_panic]
    pub fn eval_slice<V: SplineVector<Element = E>>(&self, xs: &[E], out: &mut [E]) {
        assert_eq!(xs.len(), out.len(), "xs and out must match");
        eval_points::<V, K, B, 0>(self, xs, out, E::ZERO);
    }

    /// [`eval`](Self::eval) with a chosen behavior outside
    /// [`Knots::domain`]. Inside it, every mode equals `eval` (to rounding
    /// for [`Extrapolate::Linear`]).
    #[inline(always)]
    pub fn eval_ext<V: SplineVector<Element = E>>(&self, x: V, mode: Extrapolate<E>) -> V {
        self.eval_ext_with::<V, fetch::Transposed>(x, mode)
    }

    /// [`eval_ext`](Self::eval_ext) with a chosen read strategy.
    #[inline(always)]
    pub fn eval_ext_with<V: SplineVector<Element = E>, F: Fetch>(&self, x: V, mode: Extrapolate<E>) -> V {
        let (lo, hi) = self.knots.domain();
        let (lo, hi) = (V::splat(lo), V::splat(hi));
        match mode {
            Extrapolate::Clamp => self.eval_with::<V, F>(x),
            Extrapolate::Fill(fill) => {
                let outside = x.cmp_lt(lo) | x.cmp_gt(hi);
                outside.select(V::splat(fill), self.eval_with::<V, F>(x))
            }
            Extrapolate::Linear => {
                let (v, d) = self.eval_d_with::<V, F>(x);
                d.mul_adde(x - x.clamp(lo, hi), v)
            }
            Extrapolate::Cubic => {
                let (i, t, dt) = self.knots.locate_scaled(x);
                let c = segment_coeffs::<V, K, B, F>(self.coeffs, i);
                // Unclamp t: the clamped part of x, in segment units.
                let t = (x - x.clamp(lo, hi)).mul_adde(dt, t);
                B::combine(t, &c)
            }
        }
    }

    /// Value and `$\frac{d}{dx}$` under `mode`, consistent with
    /// [`eval_ext`](Self::eval_ext): outside the domain the derivative is 0
    /// for [`Clamp`](Extrapolate::Clamp) and [`Fill`](Extrapolate::Fill), the
    /// end slope for [`Linear`](Extrapolate::Linear), and the continued
    /// polynomial's for [`Cubic`](Extrapolate::Cubic). (Plain
    /// [`eval_d`](Self::eval_d) reports the end slope instead.)
    #[inline(always)]
    pub fn eval_d_ext<V: SplineVector<Element = E>>(&self, x: V, mode: Extrapolate<E>) -> (V, V) {
        let (lo, hi) = self.knots.domain();
        let (lo, hi) = (V::splat(lo), V::splat(hi));
        let (i, t, dt) = self.knots.locate_scaled(x);
        let c = &segment_coeffs::<V, K, B, fetch::Transposed>(self.coeffs, i);
        let outside = x.cmp_lt(lo) | x.cmp_gt(hi);
        match mode {
            Extrapolate::Clamp | Extrapolate::Fill(_) => {
                let [v, d, _] = B::combine_jet(t, c);
                let d = d * dt;
                let v = match mode {
                    Extrapolate::Fill(fill) => outside.select(V::splat(fill), v),
                    _ => v,
                };
                (v, outside.select(V::ZERO, d))
            }
            Extrapolate::Linear => {
                let [v, d, _] = B::combine_jet(t, c);
                let d = d * dt;
                (d.mul_adde(x - x.clamp(lo, hi), v), d)
            }
            Extrapolate::Cubic => {
                let t = (x - x.clamp(lo, hi)).mul_adde(dt, t);
                {
                    let [v, d, _] = B::combine_jet(t, c);
                    (v, d * dt)
                }
            }
        }
    }

    /// [`eval_slice`](Self::eval_slice) under `mode`.
    ///
    /// # Panics
    ///
    /// If `xs` and `out` differ in length.
    #[inline(always)]
    #[may_panic]
    pub fn eval_slice_ext<V: SplineVector<Element = E>>(&self, xs: &[E], out: &mut [E], mode: Extrapolate<E>) {
        assert_eq!(xs.len(), out.len(), "xs and out must match");
        // One loop per mode: a match inside the loop is not unswitched.
        match mode {
            Extrapolate::Clamp => eval_points::<V, K, B, 0>(self, xs, out, E::ZERO),
            Extrapolate::Fill(fill) => eval_points::<V, K, B, 1>(self, xs, out, fill),
            Extrapolate::Linear => eval_points::<V, K, B, 2>(self, xs, out, E::ZERO),
            Extrapolate::Cubic => eval_points::<V, K, B, 3>(self, xs, out, E::ZERO),
        }
    }
}

/// What [`Spline::eval_ext`] returns outside [`Knots::domain`]. Wrapping
/// knots ([`Periodic`](crate::Periodic), [`PingPong`](crate::PingPong)) have
/// no outside, so every mode equals `eval` there.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Extrapolate<E> {
    /// Hold the end value: what [`Spline::eval`] does.
    Clamp,
    /// A constant (zero, NaN, a sentinel).
    Fill(E),
    /// Continue along the end tangent: `f(end) + f'(end) (x - end)`.
    Linear,
    /// Continue the end segment's polynomial.
    Cubic,
}

/// A scalar spline as a parameter map, e.g. the arc-length inverse built by
/// [`arc_length`](thermite_curves::arc_length) for
/// [`frames_by_length`](thermite_curves::frames_by_length).
#[thermite::no_panic_all]
impl<E: FloatElement, K: Knots<E>, B: Basis> ParamMap<E> for Spline<'_, E, K, B> {
    #[inline(always)]
    fn map<V: SplineVector<Element = E>>(&self, s: V) -> V {
        self.eval(s)
    }
}

#[thermite::dispatch(V, outline)]
#[thermite::no_panic]
fn eval_points<V: SplineVector, K: Knots<V::Element>, B: Basis, const MODE: u8>(
    spline: &Spline<'_, V::Element, K, B>,
    xs: &[V::Element],
    out: &mut [V::Element],
    fill: V::Element,
) {
    let mode = if const { MODE == 0 } {
        Extrapolate::Clamp
    } else if const { MODE == 1 } {
        Extrapolate::Fill(fill)
    } else if const { MODE == 2 } {
        Extrapolate::Linear
    } else {
        Extrapolate::Cubic
    };
    let mut xc = xs.chunks_exact(V::LANES);
    let mut oc = out.chunks_exact_mut(V::LANES);
    for (x, o) in (&mut xc).zip(&mut oc) {
        spline.eval_ext(V::from_slice(x), mode).copy_to_slice(o);
    }
    let (xt, ot) = (xc.remainder(), oc.into_remainder());
    if !xt.is_empty() {
        spline
            .eval_ext(V::from_slice_or(xt, xt[0]), mode)
            .copy_to_slice_partial(ot);
    }
}

/// The `WIDTH` coefficients of each lane's segment (`i` from `Knots::locate`),
/// one vector per tap.
///
/// Single-segment knots broadcast. Width-4 bases at 1, 2 or 4k lanes use the
/// `F` strategy. Anything else falls back to [`lookup`](GenericVector::lookup).
///
/// `coeffs` must be the coefficient table of a spline whose knots produced `i`
/// (so every `i * STRIDE + WIDTH <= coeffs.len()`). The constructors that
/// take a table check its length.
#[inline(always)]
#[thermite::no_panic]
pub(crate) fn segment_coeffs<V: SplineVector, K: Knots<V::Element>, B: Basis, F: Fetch>(
    coeffs: &[V::Element],
    i: V::Unsigned,
) -> B::Taps<V> {
    segment_coeffs_at::<V, K, B, F>(coeffs, &segment_ref::<V, B, F>(i))
}

/// Each lane's window start, also in the read strategy's prepared form, so
/// several tables indexed alike (a curve's coordinates) share the work.
pub(crate) struct SegmentRef<V: SplineVector, F: Fetch> {
    start: V::Unsigned,
    prep: F::Prepared<V>,
}

/// The [`SegmentRef`] for segment indices `i`. Single-segment knots never
/// read it, and the work is dropped as dead code.
#[inline(always)]
#[thermite::no_panic]
pub(crate) fn segment_ref<V: SplineVector, B: Basis, F: Fetch>(i: V::Unsigned) -> SegmentRef<V, F> {
    let start = segment_start::<V, B>(i);
    SegmentRef {
        start,
        prep: F::prepare::<V>(start),
    }
}

/// [`segment_coeffs`] from a shared [`SegmentRef`].
#[inline(always)]
#[thermite::no_panic]
pub(crate) fn segment_coeffs_at<V: SplineVector, K: Knots<V::Element>, B: Basis, F: Fetch>(
    coeffs: &[V::Element],
    seg: &SegmentRef<V, F>,
) -> B::Taps<V> {
    let mut c = B::taps(V::ZERO);
    let cs = c.as_mut();
    if const { K::SINGLE_SEGMENT } {
        // SAFETY: one segment, so coeffs.len() == WIDTH.
        let p = coeffs.as_ptr();
        if const { B::WIDTH == 4 } {
            // Literal indices: LLVM leaves the generic loop below rolled.
            unsafe {
                (cs[0], cs[1], cs[2], cs[3]) = (
                    V::splat(*p),
                    V::splat(*p.add(1)),
                    V::splat(*p.add(2)),
                    V::splat(*p.add(3)),
                )
            };
            return c;
        }
        for (k, ck) in cs.iter_mut().enumerate() {
            *ck = V::splat(unsafe { *p.add(k) });
        }
        return c;
    }
    // SAFETY (both reads): i < segments, so i * STRIDE + WIDTH <= coeffs.len().
    if const { B::WIDTH == 4 && (V::LANES <= 2 || V::LANES % 4 == 0) } {
        let f = unsafe { F::fetch4_at::<V>(coeffs, &seg.prep) };
        (cs[0], cs[1], cs[2], cs[3]) = (f[0], f[1], f[2], f[3]);
        return c;
    }
    let mut idx = seg.start;
    for ck in cs.iter_mut() {
        *ck = unsafe { V::lookup_unchecked(coeffs, idx) };
        idx = idx + V::Unsigned::ONE;
    }
    c
}

/// `coeffs[start .. start + WIDTH]` per lane, one vector per tap: the `F`
/// strategy for width-4 bases at 1, 2 or 4k lanes, else
/// [`lookup`](GenericVector::lookup).
///
/// # Safety
///
/// Every lane of `start` satisfies `start + B::WIDTH <= coeffs.len()`, and
/// `coeffs.len() <= i32::MAX`.
#[inline(always)]
#[thermite::no_panic]
pub(crate) unsafe fn window<V: SplineVector, B: Basis, F: Fetch>(
    coeffs: &[V::Element],
    start: V::Unsigned,
) -> B::Taps<V> {
    let mut c = B::taps(V::ZERO);
    let cs = c.as_mut();
    if const { B::WIDTH == 4 && (V::LANES <= 2 || V::LANES % 4 == 0) } {
        let f = unsafe { F::fetch4::<V>(coeffs, start) };
        (cs[0], cs[1], cs[2], cs[3]) = (f[0], f[1], f[2], f[3]);
        return c;
    }
    let mut idx = start;
    for ck in cs.iter_mut() {
        *ck = unsafe { V::lookup_unchecked(coeffs, idx) };
        idx = idx + V::Unsigned::ONE;
    }
    c
}

/// `$\sum_k w_k c_k$` over `B::WIDTH` taps, as one FMA chain.
// Unmarked: always inlined, and every caller passes `Taps`-length slices
// (`Basis::combine*`, the curve and surface evaluators), proven in place.
#[inline(always)]
pub(crate) fn dot<V: FloatVector, B: Basis>(w: &[V], c: &[V]) -> V {
    if const { B::WIDTH == 4 } {
        // Literal indices: LLVM leaves the generic loop below rolled.
        return w[3].mul_adde(c[3], w[2].mul_adde(c[2], w[1].mul_adde(c[1], w[0] * c[0])));
    }
    let mut acc = w[0] * c[0];
    for k in 1..B::WIDTH {
        acc = w[k].mul_adde(c[k], acc);
    }
    acc
}
