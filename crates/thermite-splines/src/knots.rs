//! Knot sets: map `x` to a segment index and a local parameter `t` in `[0, 1]`.

use thermite::LargeInt;
use thermite::prelude::*;

use crate::{SplineVector, knot_search};
use thermite_curves::util::index_from_float;

/// A partition of the domain into segments.
///
/// # Safety
///
/// The evaluators read coefficient tables without bounds checks at the segment
/// indices this trait returns, so an implementation must guarantee, for every input
/// (NaN and infinities included):
///
/// - [`locate`](Self::locate) and [`locate_scaled`](Self::locate_scaled) return an
///   index below [`segments`](Self::segments) in every lane;
/// - `segments()` is at least 1 and never changes for the life of the value (tables
///   are validated against it once, at construction);
/// - if [`SINGLE_SEGMENT`](Self::SINGLE_SEGMENT) is `true`, `segments()` is 1.
#[thermite::no_panic_all]
pub unsafe trait Knots<E: FloatElement> {
    /// `true` when the type always has exactly one segment, so every lane's
    /// index is 0. Evaluators then broadcast the coefficients and never read
    /// the index.
    const SINGLE_SEGMENT: bool = false;

    /// Number of polynomial segments.
    fn segments(&self) -> usize;

    /// `(first knot, last knot)`. Wrapping adapters ([`Periodic`],
    /// [`PingPong`]) report `(-inf, inf)`: no `x` is outside them.
    fn domain(&self) -> (E, E);

    /// Per lane: the segment `x` falls in and the local parameter within it.
    ///
    /// `x` outside the domain clamps to the first or last segment (`t = 0` or
    /// `t = 1`). The index is always `< segments()`, whatever `x` holds,
    /// including NaN. Kernels rely on this for unchecked table reads.
    #[inline(always)]
    fn locate<V: SplineVector<Element = E>>(&self, x: V) -> (V::Unsigned, V) {
        let (i, t, _) = self.locate_scaled(x);
        (i, t)
    }

    /// [`locate`](Self::locate), plus `$\frac{dt}{dx}$`: the reciprocal of each lane's
    /// segment width, which turns `$\frac{d}{dt}$` into `$\frac{d}{dx}$`. Derivatives outside the
    /// domain are those at the nearest end.
    fn locate_scaled<V: SplineVector<Element = E>>(&self, x: V) -> (V::Unsigned, V, V);

    /// Knot position `k_i` per lane, `i` an integer in `0..=segments()` held
    /// in a float vector. Out-of-range or non-integer `i` is unspecified but
    /// memory-safe.
    fn knot_at<V: SplineVector<Element = E>>(&self, i: V) -> V;
}

/// One segment over `[x0, x1]`: a single cubic piece (one Bezier-like curve,
/// one Catmull-Rom span). Locating is an FMA and a clamp, and evaluation
/// broadcasts its `WIDTH` coefficients, so nothing is read per lane.
#[derive(Debug, Clone, Copy)]
pub struct Segment<E> {
    x0: E,
    x1: E,
    scale: E,
    offset: E,
}

#[thermite::no_panic_all]
impl<E: FloatElement> Segment<E> {
    /// # Panics
    ///
    /// If `x1 - x0` is not finite and positive.
    #[may_panic]
    pub fn new(x0: E, x1: E) -> Self {
        let h = x1 - x0;
        assert!(h > E::ZERO && (h - h) == E::ZERO, "x1 - x0 must be finite and positive");
        let scale = E::ONE / h;
        Self {
            scale,
            offset: -x0 * scale,
            x0,
            x1,
        }
    }
}

// SAFETY: one segment, every index 0.
#[thermite::no_panic_all]
unsafe impl<E: FloatElement> Knots<E> for Segment<E> {
    const SINGLE_SEGMENT: bool = true;

    #[inline(always)]
    fn segments(&self) -> usize {
        1
    }

    #[inline(always)]
    fn domain(&self) -> (E, E) {
        (self.x0, self.x1)
    }

    #[inline(always)]
    fn locate_scaled<V: SplineVector<Element = E>>(&self, x: V) -> (V::Unsigned, V, V) {
        let t = x
            .mul_adde(V::splat(self.scale), V::splat(self.offset))
            .clamp(V::ZERO, V::ONE);
        (V::Unsigned::ZERO, t, V::splat(self.scale))
    }

    #[inline(always)]
    fn knot_at<V: SplineVector<Element = E>>(&self, i: V) -> V {
        i.cmp_gt(V::ZERO).select(V::splat(self.x1), V::splat(self.x0))
    }
}

/// Evenly spaced knots: `segments` segments of width `h` starting at `x0`.
/// Locating is a multiply and a floor, no search.
#[derive(Debug, Clone, Copy)]
pub struct Uniform<E> {
    x0: E,
    /// The last knot, `x0 + segments * h`.
    x1: E,
    h: E,
    scale: E,
    offset: E,
    segments: usize,
}

#[thermite::no_panic_all]
impl<E: FloatElement> Uniform<E> {
    /// # Panics
    ///
    /// If `segments` is zero or not exact in `E` (above 2^24 for `f32`), or `h` is not
    /// finite and positive.
    #[may_panic]
    pub fn new(x0: E, h: E, segments: usize) -> Self {
        assert!(segments > 0, "at least one segment");
        // `locate` clamps the index to `segments - 1` in `E`: an inexact count could
        // round it up to `segments`, past the table.
        assert!(
            (segments as thermite::LargeUInt) < E::MAX_LARGE_UINT,
            "segment count not exact in the element type"
        );
        assert!(h > E::ZERO && (h - h) == E::ZERO, "h must be finite and positive");
        let scale = E::ONE / h;
        Self {
            scale,
            offset: -x0 * scale,
            x0,
            x1: x0 + h * E::from_int(segments as LargeInt),
            h,
            segments,
        }
    }
}

// SAFETY: `segments` is fixed, at least 1 and exact in `E` (`new`); `locate_scaled`
// clamps to `segments - 1` and sends NaN to 0.
#[thermite::no_panic_all]
unsafe impl<E: FloatElement> Knots<E> for Uniform<E> {
    #[inline(always)]
    fn segments(&self) -> usize {
        self.segments
    }

    #[inline(always)]
    fn domain(&self) -> (E, E) {
        (self.x0, self.x1)
    }

    #[inline(always)]
    fn locate_scaled<V: SplineVector<Element = E>>(&self, x: V) -> (V::Unsigned, V, V) {
        let n = V::splat(E::from_int(self.segments as LargeInt));
        let u = x
            .mul_adde(V::splat(self.scale), V::splat(self.offset))
            .clamp(V::ZERO, n);
        let i = u.min(n - V::ONE).floor();
        // A NaN compares false, so this maps it to 0 on every backend. After it
        // `i` is an integer in [0, segments), where the fast convert is exact.
        let i = i.cmp_ge(V::ZERO).select(i, V::ZERO);
        (index_from_float(i), u - i, V::splat(self.scale))
    }

    #[inline(always)]
    fn knot_at<V: SplineVector<Element = E>>(&self, i: V) -> V {
        // The last knot is the domain's end exactly, whichever way the products round.
        let n = V::splat(E::from_int(self.segments as LargeInt));
        let k = i.mul_adde(V::splat(self.h), V::splat(self.x0));
        i.cmp_ge(n).select(V::splat(self.x1), k)
    }
}

/// Strictly increasing knots `k[0] < k[1] < ... < k[n]`, `n` segments.
///
/// Locating is a branchless binary search: `ceil(log2 n)` steps, each one
/// table lookup and one select, the same step count in every lane.
///
/// Use a per-segment basis ([`Monomial`](crate::Monomial),
/// [`CubicHermite`](crate::CubicHermite)) here: each segment is unit length in
/// `t`, and only those forms carry the segment width in their coefficients.
/// A control-point basis over these knots is not a non-uniform B-spline.
#[derive(Debug, Clone, Copy)]
pub struct NonUniform<'a, E> {
    knots: &'a [E],
}

#[thermite::no_panic_all]
impl<'a, E: FloatElement> NonUniform<'a, E> {
    /// # Panics
    ///
    /// If there are fewer than two knots, more than `i32::MAX` or than the element
    /// type counts exactly (`2^24` for `f32`), or they are not strictly
    /// increasing (NaN included).
    #[may_panic]
    pub fn new(knots: &'a [E]) -> Self {
        assert!(knots.len() >= 2, "at least two knots");
        assert!(knots.len() <= i32::MAX as usize, "too many knots");
        // `knot_at` clamps to the segment count in `E`: an inexact count could round
        // up past the last knot.
        assert!(
            (knots.len() as thermite::LargeUInt) <= E::MAX_LARGE_UINT,
            "knot count not exact in the element type"
        );
        assert!(
            knots.windows(2).all(|w| w[0] < w[1]),
            "knots must be strictly increasing"
        );
        Self { knots }
    }
}

/// One [`NonUniform`] search: each lane of `x` looks for its segment from `base`.
struct SearchLanes<'a, V: SplineVector> {
    knots: &'a [V::Element],
    x: V,
    base: V::Unsigned,
}

#[thermite::no_panic_all]
impl<V: SplineVector> knot_search::Lanes for SearchLanes<'_, V> {
    #[inline(always)]
    unsafe fn probe(&mut self, half: usize) {
        // `NonUniform::new` caps the table at i32::MAX, so `half` always fits the lane
        // type. The fallback (probe = base) is never taken and stays in bounds.
        let probe = self.base + V::Unsigned::splat(half.try_into().unwrap_or_default());
        // SAFETY: probe < segments < knots.len(), the caller's contract.
        let k = unsafe { V::lookup_unchecked(self.knots, probe) };
        let take: <V::Unsigned as GenericVector>::Mask = k.cmp_le(self.x).cast();
        self.base = take.select(probe, self.base);
    }
}

// SAFETY: the knots are a shared slice of 2 to `i32::MAX` entries (`new`), so
// `segments()` is fixed and at least 1; the binary search keeps its probes below it.
#[thermite::no_panic_all]
unsafe impl<E: FloatElement> Knots<E> for NonUniform<'_, E> {
    #[inline(always)]
    fn segments(&self) -> usize {
        self.knots.len() - 1
    }

    #[inline(always)]
    fn domain(&self) -> (E, E) {
        // `new` guarantees at least two knots: one length check, no panic.
        match *self.knots {
            [first, .., last] => (first, last),
            _ => (E::ZERO, E::ZERO),
        }
    }

    #[inline(always)]
    fn locate_scaled<V: SplineVector<Element = E>>(&self, x: V) -> (V::Unsigned, V, V) {
        let mut lanes = SearchLanes {
            knots: self.knots,
            x,
            base: V::Unsigned::ZERO,
        };
        // SAFETY: at least one segment, every base at 0.
        unsafe { knot_search::search(&mut lanes, self.segments()) };
        let base = lanes.base;
        // SAFETY: base < segments (`search`), so base + 1 <= segments < knots.len().
        let (lo, hi) = unsafe {
            (
                V::lookup_unchecked(self.knots, base),
                V::lookup_unchecked(self.knots, base + V::Unsigned::ONE),
            )
        };
        let h = hi - lo;
        // A division, not `* (1 / h)`, so `t` keeps full accuracy. Plain
        // `locate` drops the unused reciprocal as dead code.
        let t = ((x - lo) / h).clamp(V::ZERO, V::ONE);
        (base, t, V::ONE / h)
    }

    #[inline(always)]
    fn knot_at<V: SplineVector<Element = E>>(&self, i: V) -> V {
        // Clamped into the table so a bad index stays memory-safe.
        let last = V::splat(E::from_int(self.segments() as LargeInt));
        let i = i.clamp(V::ZERO, last);
        let i = i.cmp_ge(V::ZERO).select(i, V::ZERO);
        // SAFETY: 0 <= i <= segments < knots.len(), and `segments` is exact in `E` (`new`).
        unsafe { V::lookup_unchecked(self.knots, index_from_float(i)) }
    }
}

/// `inner` repeated with period `L = last - first`: each `x` maps to
/// `x - floor((x - first) / L) L` before locating. Closed curves use this
/// with coefficients padded by wrapped copies (see
/// [`closed_coeffs`](crate::fit::closed_coeffs)).
#[derive(Debug, Clone, Copy)]
pub struct Periodic<K, E> {
    inner: K,
    x0: E,
    period: E,
    inv_period: E,
}

#[thermite::no_panic_all]
impl<E: FloatElement, K: Knots<E>> Periodic<K, E> {
    pub fn new(inner: K) -> Self {
        let (x0, x1) = inner.domain();
        let period = x1 - x0;
        Self {
            inner,
            x0,
            period,
            inv_period: E::ONE / period,
        }
    }

    pub fn inner(&self) -> &K {
        &self.inner
    }

    /// The repeat length `L`.
    pub fn period(&self) -> E {
        self.period
    }

    /// `x` mapped into the inner domain.
    #[inline(always)]
    pub fn wrap<V: SplineVector<Element = E>>(&self, x: V) -> V {
        let n = ((x - V::splat(self.x0)) * V::splat(self.inv_period)).floor();
        (-n).mul_adde(V::splat(self.period), x)
    }
}

// SAFETY: segments, single-segment flag and indices are all the inner knots'.
#[thermite::no_panic_all]
unsafe impl<E: FloatElement, K: Knots<E>> Knots<E> for Periodic<K, E> {
    const SINGLE_SEGMENT: bool = K::SINGLE_SEGMENT;

    #[inline(always)]
    fn segments(&self) -> usize {
        self.inner.segments()
    }

    #[inline(always)]
    fn domain(&self) -> (E, E) {
        (E::ORDER_MIN, E::ORDER_MAX)
    }

    #[inline(always)]
    fn locate_scaled<V: SplineVector<Element = E>>(&self, x: V) -> (V::Unsigned, V, V) {
        // Rounding can land a hair outside the inner domain, and the inner clamp
        // then picks the end, which on a closed curve is the same point.
        self.inner.locate_scaled(self.wrap(x))
    }

    #[inline(always)]
    fn knot_at<V: SplineVector<Element = E>>(&self, i: V) -> V {
        self.inner.knot_at(i)
    }
}

/// `inner` played forward then backward, period `2L`: `x` in
/// `[first + L, first + 2L]` reflects to `$2 \cdot \mathrm{last} - x$`. The reflected half
/// reports a negative `$\frac{dt}{dx}$`, so derivatives keep their sign right.
#[derive(Debug, Clone, Copy)]
pub struct PingPong<K, E> {
    inner: K,
    x0: E,
    x1: E,
    period: E,
    inv_period: E,
}

#[thermite::no_panic_all]
impl<E: FloatElement, K: Knots<E>> PingPong<K, E> {
    pub fn new(inner: K) -> Self {
        let (x0, x1) = inner.domain();
        let period = (x1 - x0) + (x1 - x0);
        Self {
            inner,
            x0,
            x1,
            period,
            inv_period: E::ONE / period,
        }
    }

    pub fn inner(&self) -> &K {
        &self.inner
    }

    /// `x` mapped into the inner domain, and the mask of lanes on the
    /// reflected half.
    #[inline(always)]
    pub fn wrap<V: SplineVector<Element = E>>(&self, x: V) -> (V, V::Mask) {
        let n = ((x - V::splat(self.x0)) * V::splat(self.inv_period)).floor();
        let r = (-n).mul_adde(V::splat(self.period), x);
        let x1 = V::splat(self.x1);
        let back = r.cmp_gt(x1);
        (back.select((x1 + x1) - r, r), back)
    }
}

// SAFETY: segments, single-segment flag and indices are all the inner knots'.
#[thermite::no_panic_all]
unsafe impl<E: FloatElement, K: Knots<E>> Knots<E> for PingPong<K, E> {
    const SINGLE_SEGMENT: bool = K::SINGLE_SEGMENT;

    #[inline(always)]
    fn segments(&self) -> usize {
        self.inner.segments()
    }

    #[inline(always)]
    fn domain(&self) -> (E, E) {
        (E::ORDER_MIN, E::ORDER_MAX)
    }

    #[inline(always)]
    fn locate_scaled<V: SplineVector<Element = E>>(&self, x: V) -> (V::Unsigned, V, V) {
        let (x, back) = self.wrap(x);
        let (i, t, dt) = self.inner.locate_scaled(x);
        (i, t, back.select(-dt, dt))
    }

    #[inline(always)]
    fn knot_at<V: SplineVector<Element = E>>(&self, i: V) -> V {
        self.inner.knot_at(i)
    }
}
