//! Curves reparameterized by distance, and timed by an easing over distance.

use thermite::math::{CoreMath, PerLane};
use thermite::prelude::*;

use super::reparam::compose_jet;
use super::{Affine, Reparam};

use crate::arc::exact_integral;
use crate::util::index_from_float;
use thermite::math::PrimalProjection;
use thermite_jet::JetMathVector;

use crate::{Curve, CurveAt, CurveVector, Integral, Jet, TaylorJet};

/// The inner curve by distance travelled: `$\tilde r(s) = r(x(s))$` for `s`
/// in `[0, L]`, `L` the curve's length, so the speed is 1.
///
/// # Tables
///
/// The inverse map `s -> x` is the table [`arc_length`](crate::arc_length) builds:
/// `m + 1` cumulative lengths and `4 m` cubic Hermite coefficients,
/// `m = arc_length_intervals(&inner, subdivisions)`. They live in a storage
/// type `S` the caller picks (`Vec<E>`, `Box<[E]>`, `&[E]`, a fixed array):
/// anything `AsRef<[E]>`, so the crate stays `no_std` without an allocator
/// and one table can be borrowed by many curves. [`build`](Self::build)
/// fills caller-supplied storage, [`from_tables`](Self::from_tables) takes
/// tables already built.
///
/// # Jets
///
/// Each lane first locates `x_0 = x(s)` in the table (a branchless binary
/// search over the lengths, then the cubic): accurate to the table's
/// fourth-order error. The derivatives are then exact for that point,
/// computed from the inner jet at `x_0` rather than from the cubic: with the
/// speed series `$\sigma(x_0 + \epsilon)$` (series square root of
/// `$|r'|^2$`), distance is `$s(x_0 + \epsilon) - s(x_0) = \sum_{k \ge 1}
/// \sigma_{k-1} \epsilon^k / k$`, whose series reversion `$\epsilon(t)$`
/// (`O(C^3)`, order by order) is the inverse map's jet. The inner jet is
/// composed with it as in [`Reparam`]. So the speed is 1 and the curvature is
/// the inner curve's at `x_0` to rounding, at every order, whatever the
/// table's accuracy. One inner jet of `C` coefficients per call.
///
/// # Breakpoints and limits
///
/// `segments()` is the inner curve's, breakpoint `i` the distance at inner
/// breakpoint `i` (table entry `i * subdivisions`). The inner curve must not
/// stop (`r' = 0`) on its domain. Past `[0, L]` the end intervals' cubics
/// extrapolate. Interval lengths are [`arc_length`](crate::arc_length)'s (one 15-point
/// Gauss-Kronrod panel each). Call it directly for their error estimate.
#[derive(Clone, Copy, Debug)]
pub struct ArcLength<K, S, E> {
    inner: K,
    knots: S,
    coeffs: S,
    subdivisions: usize,
    length: E,
}

impl<K, S: AsRef<[E]>, E: FloatElement> ArcLength<K, S, E> {
    /// Builds the tables into `knots` (`m + 1` entries) and `coeffs`
    /// (`4 m`) with [`arc_length`](crate::arc_length) over `V`, then wraps them.
    ///
    /// # Panics
    ///
    /// As [`arc_length`](crate::arc_length).
    #[inline(always)]
    pub fn build<V: CurveVector<Element = E>, const D: usize>(
        inner: K,
        subdivisions: usize,
        mut knots: S,
        mut coeffs: S,
    ) -> Self
    where
        S: AsMut<[E]>,
        K: CurveAt<V, D, E>,
    {
        let length = crate::arc_length::<V, D>(&inner, subdivisions, knots.as_mut(), coeffs.as_mut()).value;
        Self {
            inner,
            knots,
            coeffs,
            subdivisions,
            length,
        }
    }

    /// Wraps tables already built by [`arc_length`](crate::arc_length) for this curve
    /// and `subdivisions`.
    ///
    /// # Panics
    ///
    /// If the table lengths do not match, there are no intervals or too many
    /// (as [`arc_length`](crate::arc_length)), or the lengths do not start at 0
    /// and strictly increase.
    pub fn from_tables<const D: usize>(inner: K, subdivisions: usize, knots: S, coeffs: S) -> Self
    where
        K: Curve<D, E>,
    {
        let m = crate::arc_length_intervals::<E, D>(&inner, subdivisions);
        let (k, c) = (knots.as_ref(), coeffs.as_ref());
        assert!(subdivisions > 0, "at least one subdivision");
        crate::arc::assert_interval_count::<E>(m);
        assert_eq!(k.len(), m + 1, "knots needs m + 1 entries");
        assert_eq!(c.len(), 4 * m, "coeffs needs 4 m entries");
        assert!(k[0] == E::from_int(0), "lengths start at 0");
        assert!(k.windows(2).all(|w| w[0] < w[1]), "lengths must strictly increase");
        let length = k[m];
        Self {
            inner,
            knots,
            coeffs,
            subdivisions,
            length,
        }
    }

    #[inline(always)]
    #[thermite::no_panic]
    pub fn inner(&self) -> &K {
        &self.inner
    }

    /// Total length `L`.
    #[inline(always)]
    #[thermite::no_panic]
    pub fn length(&self) -> E {
        self.length
    }

    /// Whether the tables hold at least one interval: `m >= 1`, `m + 1` lengths, `4 m`
    /// coefficients, within `lookup`'s `i32::MAX`.
    #[inline(always)]
    const fn table_ok(knots_len: usize, coeffs_len: usize) -> bool {
        knots_len >= 2 && coeffs_len <= i32::MAX as usize && coeffs_len % 4 == 0 && coeffs_len / 4 == knots_len - 1
    }

    /// The inner parameter `x(s)` from the table. NaN if the tables' lengths no longer
    /// agree (only a storage type whose `as_ref` changes after construction).
    // The shapes are checked here, per call, against the slices actually read: `S` is
    // the caller's type, so shapes validated at construction are not trusted later.
    #[inline(always)]
    #[thermite::no_panic]
    pub fn parameter<V: CurveVector<Element = E>>(&self, s: V) -> V {
        let (knots, coeffs) = (self.knots.as_ref(), self.coeffs.as_ref());
        // What both constructors guarantee.
        if !Self::table_ok(knots.len(), coeffs.len()) {
            return V::NAN;
        }
        let m = knots.len() - 1;
        let index = |n: usize| V::Unsigned::splat(n.try_into().unwrap_or_default());
        // Answer in [base, base + len), probes stay below m.
        let mut base = V::Unsigned::ZERO;
        let mut len = m;
        // SAFETY (all lookups): probes and `base` stay below `m`, so `base + 1 <= m <
        // knots.len()` and `4 base + 3 < 4 m == coeffs.len() <= i32::MAX` (checked above).
        while len > 1 {
            let half = len / 2;
            let probe = base + index(half);
            let take: <V::Unsigned as GenericVector>::Mask =
                unsafe { V::lookup_unchecked(knots, probe) }.cmp_le(s).cast();
            base = take.select(probe, base);
            len -= half;
        }
        let (lo, hi) = unsafe {
            (V::lookup_unchecked(knots, base), V::lookup_unchecked(knots, base + V::Unsigned::ONE))
        };
        let t = (s - lo) / (hi - lo);
        let row = base * index(4);
        let (x0, m0, x1, m1) = unsafe {
            (
                V::lookup_unchecked(coeffs, row),
                V::lookup_unchecked(coeffs, row + V::Unsigned::ONE),
                V::lookup_unchecked(coeffs, row + index(2)),
                V::lookup_unchecked(coeffs, row + index(3)),
            )
        };
        // Cubic Hermite in monomial form.
        let dx = x1 - x0;
        let c2 = (dx + dx + dx) - (m0 + m0) - m1;
        let c3 = (m0 + m1) - (dx + dx);
        t.poly(PerLane(&[x0, m0, c2, c3]))
    }
}

/// The inverse of `$h(e) = \sum_{k \ge 1} b_k e^k$`, as `$g_k$` (`$g_0 = 0$`), by
/// order-by-order reversion: `p[j][n]` is coefficient `n` of `$g^j$`.
#[inline(always)]
#[thermite::no_panic]
fn revert<V: FloatVector, const C: usize>(b: &[V; C]) -> [V; C] {
    let mut g = [V::ZERO; C];
    if const { C < 2 } {
        return g;
    }
    let inv_b1 = V::ONE / b[1];
    g[1] = inv_b1;
    let mut p = [[V::ZERO; C]; C];
    p[1][1] = inv_b1;
    let mut k = 2;
    while k < C {
        // p[j][k] for j = 2..=k uses p[j - 1] at columns below k only.
        let mut acc = V::ZERO;
        let mut j = 2;
        while j <= k {
            // q = sum of g[i] p[j - 1][k - i] for i = 1..=k + 1 - j, in that order.
            let mut q = V::ZERO;
            let prev = p.get(j - 1).and_then(|r| r.get(j - 1..k));
            if let (Some(gs), Some(prev)) = (g.get(1..k + 2 - j), prev) {
                for (gi, pr) in gs.iter().zip(prev.iter().rev()) {
                    q = gi.mul_adde(*pr, q);
                }
            }
            if let Some(e) = p.get_mut(j).and_then(|r| r.get_mut(k)) {
                *e = q;
            }
            if let Some(bj) = b.get(j) {
                acc = bj.mul_adde(q, acc);
            }
            j += 1;
        }
        // `k < C`: both writes land.
        let gk = -(acc * inv_b1);
        if let Some(e) = g.get_mut(k) {
            *e = gk;
        }
        if let Some(e) = p[1].get_mut(k) {
            *e = gk;
        }
        k += 1;
    }
    g
}

impl<E, K: Curve<D, E>, T, const D: usize> Curve<D, E> for ArcLength<K, T, E> {
    #[inline(always)]
    fn segments(&self) -> usize {
        self.inner.segments()
    }
}

impl<E: FloatElement, V: CurveVector<Element = E>, K, T, const D: usize> CurveAt<V, D, E> for ArcLength<K, T, E>
where
    K: CurveAt<V, D, E>,
    T: AsRef<[E]>,
{
    /// `L`: the parameter is distance.
    #[inline(always)]
    #[thermite::no_panic]
    fn length(&self) -> Integral<V, V::Mask>
    where
        V: CurveVector,
        E: IntoVector<V>,
        Self: Sized,
    {
        exact_integral(V::splat(self.length))
    }

    #[inline(always)]
    fn breakpoint(&self, i: V) -> V {
        let knots = self.knots.as_ref();
        let top = V::splat(E::from_int(self.inner.segments() as thermite::LargeInt));
        let i = i.clamp(V::ZERO, top);
        let i = i.cmp_ge(V::ZERO).select(i, V::ZERO);
        let sub = V::splat(E::from_int(self.subdivisions as thermite::LargeInt));
        V::lookup(knots, index_from_float(i * sub))
    }

    #[inline(always)]
    fn jet<const C: usize>(&self, s: V) -> Jet<V, D, C>
    where
        V: PrimalProjection<Primal = V> + JetMathVector,
        E: IntoVector<V>,
    {
        let x0 = self.parameter(s);
        let a = self.inner.jet::<C>(x0);
        if const { C == 1 } {
            return a;
        }
        // |r'|^2 as a series in e = x - x0: r' has C - 1 known coefficients.
        let mut q = TaylorJet::<V, C>::from_coeffs([V::ZERO; C]);
        for_each_coord!(D, d => {
            let mut v = TaylorJet::<V, C>::from_coeffs([V::ZERO; C]);
            let mut k = 0;
            while k + 1 < C {
                let ck = a.coords[d].c[k + 1];
                v.c[k] = if k == 0 { ck } else { ck * V::splat(E::from_int((k + 1) as thermite::LargeInt)) };
                k += 1;
            }
            q += v * v;
        });
        let sigma = q.sqrt();
        // s(x0 + e) - s(x0) = sum_k sigma_{k-1} e^k / k.
        let mut b = [V::ZERO; C];
        let mut k = 1;
        while k < C {
            b[k] = if k <= 2 {
                sigma.c[k - 1] * if k == 2 { V::HALF } else { V::ONE }
            } else {
                sigma.c[k - 1] * V::splat(E::from_int(1) / E::from_int(k as thermite::LargeInt))
            };
            k += 1;
        }
        let mut m = TaylorJet::<V, C>::from_coeffs(revert(&b));
        m.c[0] = x0;
        compose_jet(a, &m)
    }

    #[inline(always)]
    fn eval(&self, s: V) -> crate::Point<V, D> {
        self.inner.eval(self.parameter(s))
    }
}

/// Shape plus timing: a curve by distance ([`ArcLength`]) driven by a map of
/// normalized time `u` in `[0, 1]` onto `[0, L]`,
/// `$\tilde r(u) = r(x(L\, m(u)))$`. With an easing `m` the motion follows
/// the easing's profile along the path, independent of how the curve was
/// parameterized. Segments and breakpoints are the map's (see
/// [`Reparam`]). Jets compose the map with the arc-length jets.
pub type Timed<K, S, M, E> = Reparam<ArcLength<K, S, E>, Affine<M, E, 1, 1>>;

/// Builds a [`Timed`] curve: `timing` (output `0..1`) scaled onto the length.
#[thermite::no_panic]
pub fn timed<K, S: AsRef<[E]>, M, E: FloatElement>(curve: ArcLength<K, S, E>, timing: M) -> Timed<K, S, M, E> {
    let len = curve.length();
    Reparam::new(curve, Affine::onto(timing, E::from_int(0), len))
}
