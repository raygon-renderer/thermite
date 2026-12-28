//! Rational Bezier curves, including exact circular arcs.

use core::mem::MaybeUninit;

use thermite::prelude::*;

use super::bezier::{
    BEZIER_POWER_MAX_POINTS, Bezier, as_points, copy_lane, de_casteljau, local_table, pascal_row, scalar_tables,
    splat_row, stage, two_prod, vector_tables,
};
use thermite::math::PrimalProjection;
use thermite_jet::JetMathVector;

use crate::{AnalyticCurve, Curve, CurveAt, CurveNumber, CurveVector, Jet, Point};

/// A rational Bezier curve with `N` weighted control points (degree `N - 1`)
/// in `D` dimensions, over `x` in `[0, 1]`:
///
/// ```math
/// r(x) = \frac{\sum_i w_i P_i B_i^n(x)}{\sum_i w_i B_i^n(x)}, \quad
/// B_i^n(x) = \binom{n}{i} x^i (1 - x)^{n - i}
/// ```
///
/// Positive weights keep the denominator positive on `[0, 1]`, so the curve
/// stays in the convex hull of its points. Conics (circles, ellipses,
/// hyperbolas) are exact at `N = 3`. See [`circular_arc`](Self::circular_arc).
///
/// The numerator `$n(x) = \sum w_i P_i B_i^n$` and denominator `$q(x)$` are
/// polynomial Bezier jets ([`Bezier`], same representation per degree). The
/// numerator's power table is rounded once from the exact products `w_i P_i`.
/// The quotient's coefficients follow from `$n = q r$`:
///
/// ```math
/// c_k = \Big(n_k - \sum_{j=1}^{\min(k, n)} q_j c_{k-j}\Big) / q_0
/// ```
///
/// with one reciprocal of `$q_0$` shared by every coordinate and order:
/// `k` FMAs and a multiply per coefficient. `TaylorJet` division would run the
/// same recurrence once per coordinate, each with its own division.
#[derive(Debug, Clone, Copy)]
pub struct RationalBezier<S, const D: usize, const N: usize> {
    points: [[S; D]; N],
    weights: [S; N],
    num: Bezier<S, D, N>,
    den: Bezier<S, 1, N>,
}

#[thermite::no_panic_all]
impl<E: FloatElement, const D: usize, const N: usize> Default for RationalBezier<E, D, N> {
    /// Every point zero with unit weights: the constant curve at the origin.
    /// A placeholder for [`batch`](RationalBezier::batch) output.
    fn default() -> Self {
        // The constant 1: only the value coefficient of the power form.
        let mut taylor = [[[E::ZERO; N]; N]; 1];
        taylor[0][0][0] = E::ONE;
        let den = Bezier {
            points: [[E::ONE]; N],
            binom: pascal_row::<E, N>(),
            taylor,
        };
        Self {
            points: [[E::ZERO; D]; N],
            weights: [E::ONE; N],
            num: Bezier::default(),
            den,
        }
    }
}

#[thermite::no_panic_all]
impl<E: FloatElement, const D: usize, const N: usize> RationalBezier<E, D, N> {
    /// From the control points and their weights (which should be positive),
    /// scalar parameters. The tables are built in `V`, its lanes across the
    /// coordinates.
    #[inline(always)]
    pub fn new<V: CurveVector<Element = E>>(points: [[E; D]; N], weights: [E; N]) -> Self {
        let mut out = MaybeUninit::uninit();
        Self::new_in::<V>(points, weights, &mut out);
        // SAFETY: `new_in` initialized `out`.
        unsafe { out.assume_init() }
    }

    /// [`new`](Self::new), built directly in `out`.
    #[inline(always)]
    pub fn new_in<V: CurveVector<Element = E>>(
        points: [[E; D]; N],
        weights: [E; N],
        out: &mut MaybeUninit<Self>,
    ) -> &mut Self {
        let p = out.as_mut_ptr();
        // SAFETY: raw writes to fields of `*p` initialize every field before
        // any reference to it (`num.taylor` after its write, `den` as
        // `MaybeUninit`) is made.
        unsafe {
            let num = &raw mut (*p).num;
            (&raw mut (*num).points).write(weighted(&points, &weights));
            (&raw mut (*num).binom).write(pascal_row::<E, N>());
            (&raw mut (*num).taylor).write([[[E::ZERO; N]; N]; D]);
            if const { N <= BEZIER_POWER_MAX_POINTS } {
                // The numerator's table from the exact products `w_i P_i`.
                scalar_tables::<V, D, N, true>(&points, &weights, &mut (*num).taylor);
            }
            Bezier::new_in::<V>(as_points(&weights), &mut *(&raw mut (*p).den).cast());
            (&raw mut (*p).points).write(points);
            (&raw mut (*p).weights).write(weights);
            out.assume_init_mut()
        }
    }

    /// One scalar-parameter curve per entry of `points` and `weights`, into
    /// `out`, built `V::LANES` curves at a time (lanes are curves). Each curve
    /// equals [`new`](Self::new)'s.
    ///
    /// # Panics
    ///
    /// If `points`, `weights` and `out` differ in length.
    #[inline(always)]
    #[may_panic]
    pub fn batch<V: CurveVector<Element = E>>(points: &[[[E; D]; N]], weights: &[[E; N]], out: &mut [Self]) {
        assert_eq!(points.len(), out.len(), "one output per curve");
        assert_eq!(weights.len(), out.len(), "one weight set per curve");
        let binom = pascal_row::<E, N>();
        for ((o, p), w) in out.iter_mut().zip(points).zip(weights) {
            o.points = *p;
            o.weights = *w;
            o.num.points = weighted(p, w);
            o.num.binom = binom;
            o.den.points = as_points(w);
            o.den.binom = binom;
        }
        if const { N <= BEZIER_POWER_MAX_POINTS } {
            rational_batch::<V, D, N>(points, weights, out);
        }
    }

    #[inline(always)]
    pub fn points(&self) -> &[[E; D]; N] {
        &self.points
    }

    #[inline(always)]
    pub fn weights(&self) -> &[E; N] {
        &self.weights
    }
}

#[thermite::no_panic_all]
impl<V: CurveVector, const D: usize, const N: usize> RationalBezier<V, D, N> {
    /// From control points and weights that differ per lane (per-lane
    /// parameters). Built in `V`.
    #[inline(always)]
    pub fn new_v(points: [[V; D]; N], weights: [V; N]) -> Self {
        let mut out = MaybeUninit::uninit();
        Self::new_in_v(points, weights, &mut out);
        // SAFETY: `new_in_v` initialized `out`.
        unsafe { out.assume_init() }
    }

    /// [`new_v`](Self::new_v), built directly in `out` (the tables are
    /// written in place, never moved).
    #[inline(always)]
    pub fn new_in_v(points: [[V; D]; N], weights: [V; N], out: &mut MaybeUninit<Self>) -> &mut Self {
        let p = out.as_mut_ptr();
        // SAFETY: raw writes, `vector_tables` and `new_in_v` (through
        // `MaybeUninit` views) initialize every field of `*p`, and nothing
        // reads it before.
        unsafe {
            let num = &raw mut (*p).num;
            (&raw mut (*num).points).write(weighted(&points, &weights));
            (&raw mut (*num).binom).write(splat_row(pascal_row::<V::Element, N>()));
            // The numerator's table from the exact products `w_i P_i`.
            vector_tables::<V, D, N, true>(&points, &weights, &mut *(&raw mut (*num).taylor).cast());
            Bezier::new_in_v(as_points(&weights), &mut *(&raw mut (*p).den).cast());
            (&raw mut (*p).points).write(points);
            (&raw mut (*p).weights).write(weights);
            out.assume_init_mut()
        }
    }
}

/// The weighted points `w_i P_i`, each rounded once (the de Casteljau path's
/// numerator).
#[inline(always)]
#[thermite::no_panic]
fn weighted<S: Copy + core::ops::Mul<Output = S>, const D: usize, const N: usize>(
    points: &[[S; D]; N],
    weights: &[S; N],
) -> [[S; D]; N] {
    let mut out = *points;
    for i in 0..N {
        for d in 0..D {
            out[i][d] = points[i][d] * weights[i];
        }
    }
    out
}

/// [`RationalBezier::batch`]'s tables: `V::LANES` curves per pass, one builder
/// pass per numerator coordinate and one for the denominator, the ragged tail
/// padded.
#[thermite::dispatch(V, outline)]
#[thermite::no_panic]
fn rational_batch<V: CurveVector, const D: usize, const N: usize>(
    points: &[[[V::Element; D]; N]],
    weights: &[[V::Element; N]],
    out: &mut [RationalBezier<V::Element, D, N>],
) {
    // Chunks keep every lane index below its own chunk's length.
    let chunks = points.chunks(V::LANES).zip(weights.chunks(V::LANES));
    for ((pts, wts), out) in chunks.zip(out.chunks_mut(V::LANES)) {
        // SAFETY: `chunks` never yields an empty chunk (`stage` reads lane 0).
        unsafe { core::hint::assert_unchecked(!pts.is_empty() && !wts.is_empty()) };
        let mut w = [V::ZERO; N];
        let mut i = 0;
        while i < N {
            w[i] = stage(
                wts.len(),
                #[inline(always)]
                |l| wts[l][i],
            );
            i += 1;
        }
        let mut d = 0;
        while d < D {
            let mut dd = [(V::ZERO, V::ZERO); N];
            let mut i = 0;
            while i < N {
                let p: V = stage(
                    pts.len(),
                    #[inline(always)]
                    |l| pts[l][i][d],
                );
                dd[i] = two_prod(p, w[i]);
                i += 1;
            }
            let t = local_table::<V, N>(&mut dd);
            let mut l = 0;
            while l < V::LANES {
                if l < out.len() {
                    copy_lane(&t, &mut out[l].num.taylor[d], l);
                }
                l += 1;
            }
            d += 1;
        }
        let mut dd = [(V::ZERO, V::ZERO); N];
        let mut i = 0;
        while i < N {
            dd[i].0 = w[i];
            i += 1;
        }
        let t = local_table::<V, N>(&mut dd);
        let mut l = 0;
        while l < V::LANES {
            if l < out.len() {
                copy_lane(&t, &mut out[l].den.taylor[0], l);
            }
            l += 1;
        }
    }
}

#[thermite::no_panic_all]
impl<E: FloatElement, const D: usize> RationalBezier<E, D, 3> {
    /// The minor circular arc from `p0` to `p2` about `center`, in any
    /// dimension (the arc lies in the plane of the three points), with no
    /// trigonometry: a quadratic with weights `$1, \cos(\theta/2), 1$`, `$\theta$` the
    /// angle the arc subtends, and middle point `$P_1$` where the end tangents
    /// meet:
    ///
    /// ```math
    /// P_1 = c + \frac{a + b}{1 + \cos\theta}, \quad
    /// w_1 = \sqrt{\frac{1 + \cos\theta}{2}}, \quad
    /// \cos\theta = \frac{a \cdot b}{|a| |b|}
    /// ```
    ///
    /// with `a = p0 - center`, `b = p2 - center`. `p0` and `p2` should be the
    /// same distance from `center`. The angle must be below `$\pi$`: at `$\pi$` the
    /// tangents are parallel (`$w_1 = 0$`, `$P_1$` at infinity), and accuracy falls
    /// off as it nears `$\pi$`. Split longer arcs (at most a half turn each,
    /// preferably a third) into several.
    ///
    /// The parameterization is not by arc length: the speed varies by the
    /// factor `$1 / \cos(\theta/2)$` along the arc.
    #[inline(always)]
    #[may_panic]
    pub fn circular_arc<V: CurveVector<Element = E>>(center: [E; D], p0: [E; D], p2: [E; D]) -> Self {
        let zero = E::ZERO;
        let mut a = [zero; D];
        let mut b = [zero; D];
        let (mut aa, mut bb, mut ab) = (zero, zero, zero);
        for d in 0..D {
            a[d] = p0[d] - center[d];
            b[d] = p2[d] - center[d];
            aa = a[d].mul_add(a[d], aa);
            bb = b[d].mul_add(b[d], bb);
            ab = a[d].mul_add(b[d], ab);
        }
        let cos = ab / E::sqrt(aa * bb);
        let one_plus = E::ONE + cos;
        let mut p1 = [zero; D];
        for d in 0..D {
            p1[d] = center[d] + (a[d] + b[d]) / one_plus;
        }
        let w1 = E::sqrt(one_plus * E::from_ratio(1, 2));
        Self::new::<V>([p0, p1, p2], [E::ONE, w1, E::ONE])
    }
}

#[thermite::no_panic_all]
impl<S: Copy, const D: usize, const N: usize> Curve<D, S> for RationalBezier<S, D, N> {
    #[inline(always)]
    fn segments(&self) -> usize {
        1
    }
}

#[thermite::no_panic_all]
impl<V: CurveVector, S: Copy + IntoVector<V>, const D: usize, const N: usize> CurveAt<V, D, S>
    for RationalBezier<S, D, N>
{
    #[inline(always)]
    fn breakpoint(&self, i: V) -> V {
        i
    }

    #[inline(always)]
    fn eval(&self, x: V) -> Point<V, D> {
        let (n, q) = (self.num.eval(x), CurveAt::<V, 1, S>::eval(&self.den, x));
        let inv = V::ONE / q[0];
        let mut p = n;
        for_each_coord!(D, d => {
            p[d] = n[d] * inv;
        });
        p
    }

    #[inline(always)]
    fn jet<const C: usize>(&self, x: V) -> Jet<V, D, C>
    where
        V: PrimalProjection<Primal = V> + JetMathVector,
        S: IntoVector<V>,
    {
        let n = CurveAt::<V, D, S>::jet::<C>(&self.num, x);
        let q = CurveAt::<V, 1, S>::jet::<C>(&self.den, x).coords[0].c;
        let mut out = Jet::zero();
        if const { C == 0 } {
            return out;
        }
        let inv = V::ONE / q[0];
        let mut k = 0;
        while k < C {
            for_each_coord!(D, d => {
                let mut acc = n.coords[d].c[k];
                if let Some((done, rest)) = out.coords[d].c.split_at_mut_checked(k) {
                    // (q[j], out[k - j]) for j = 1..=k, j < N.
                    for (qj, oj) in q.iter().take(N).skip(1).zip(done.iter().rev()) {
                        acc = qj.nmul_adde(*oj, acc);
                    }
                    if let Some(dst) = rest.first_mut() {
                        *dst = acc * inv;
                    }
                }
            });
            k += 1;
        }
        out
    }
}

#[thermite::no_panic_all]
impl<E: FloatElement, S: Copy, const D: usize, const N: usize> AnalyticCurve<E, D, S> for RationalBezier<S, D, N> {
    /// De Casteljau on the weighted points over de Casteljau on the weights.
    #[inline(always)]
    fn position<T: CurveNumber<E>>(&self, x: T) -> [T; D]
    where
        S: IntoVector<T::Primal>,
    {
        let mut w = [[self.weights[0]; 1]; N];
        let mut i = 0;
        while i < N {
            w[i][0] = self.weights[i];
            i += 1;
        }
        let inv = T::ONE / de_casteljau::<E, S, T, 1, N>(x, &w, 0, None);
        let mut p = [T::ZERO; D];
        for_each_coord!(D, d => {
            p[d] = de_casteljau::<E, S, T, D, N>(x, &self.points, d, Some(&self.weights)) * inv;
        });
        p
    }
}
