//! Pointwise sums and blends of two curves over one domain.

use thermite::math::{PrimalProjection, RealMath};
use thermite::prelude::*;
use thermite_jet::JetMathVector;

use crate::{AnalyticCurve, Curve, CurveAt, CurveNumber, Jet, Point, Vector};

/// `$a(x) + b(x)$`, coordinate by coordinate.
///
/// Differentiation is linear, so coefficient `k` is `$a_k + b_k$`. Both
/// curves are evaluated at the same `x` and should share a domain. Segments
/// and breakpoints are `a`'s: put the curve whose smoothness changes first,
/// since `b`'s breakpoints are not merged in (a merge is not a per-lane
/// formula).
///
/// For a curve times a scalar or a per-coordinate scale, use
/// [`Affine::uniform`](super::Affine::uniform) /
/// [`Affine::scaled`](super::Affine::scaled). For a difference, sum with a
/// negated `Affine`.
#[derive(Clone, Copy, Debug)]
pub struct Sum<A, B> {
    pub a: A,
    pub b: B,
}

impl<A, B> Sum<A, B> {
    #[inline(always)]
    pub const fn new(a: A, b: B) -> Self {
        Self { a, b }
    }
}

impl<S, A: Curve<D, S>, B: Curve<D, S>, const D: usize> Curve<D, S> for Sum<A, B> {
    #[inline(always)]
    fn segments(&self) -> usize {
        self.a.segments()
    }
}

impl<V: RealMath, S, A: CurveAt<V, D, S>, B: CurveAt<V, D, S>, const D: usize> CurveAt<V, D, S> for Sum<A, B> {
    #[inline(always)]
    fn breakpoint(&self, i: V) -> V {
        self.a.breakpoint(i)
    }

    #[inline(always)]
    fn eval(&self, x: V) -> Point<V, D> {
        self.a.eval(x) + Vector::from(self.b.eval(x))
    }

    #[inline(always)]
    fn jet<const C: usize>(&self, x: V) -> Jet<V, D, C>
    where
        V: PrimalProjection<Primal = V> + JetMathVector,
        S: IntoVector<V>,
    {
        let (mut ja, jb) = (self.a.jet::<C>(x), self.b.jet::<C>(x));
        let mut k = 0;
        while k < C {
            for_each_coord!(D, d => {
                ja.coords[d].c[k] += jb.coords[d].c[k];
            });
            k += 1;
        }
        ja
    }
}

/// `$a(x) + w(x)\,(b(x) - a(x))$`: the one mixing combinator, with the weight
/// `w` itself a [`Curve`] evaluated at the same `x`.
///
/// # Weights
///
/// `DW` is the weight curve's dimension. [`new`](Self::new) takes a 1-D
/// weight (`DW = 1`) broadcast to every coordinate: an
/// [`Eased`](super::Eased) easing morphs one curve into another, a
/// [`Constant`](crate::shapes::Constant) gives a fixed mix, a
/// [`Line<E, 1>`](crate::shapes::Line) a linear one.
/// [`per_coordinate`](Self::per_coordinate) takes a weight curve of the
/// blend's own dimension `D`, one weight per coordinate. Any other `DW` fails
/// to compile. `DW` is a const parameter of the type (fixed by the
/// constructor) because the `Curve` impl cannot name it otherwise. The
/// weight index is then picked with `if const`, so the broadcast costs
/// nothing.
///
/// # Jets
///
/// By the product rule (a convolution of normalized coefficients), with
/// `$\delta = b - a$`: `$r_n = a_n + \sum_{j=0}^{n} w_j \delta_{n-j}$`,
/// `O(D C^2)`. The position is `w_0.mix(a_0, b_0)`, so a constant weight of
/// 0 reproduces `a` exactly (every coefficient: `$w_j = 0$` past the value).
///
/// # Domain
///
/// Segments and breakpoints are `a`'s (see [`Sum`]). The weight's own domain
/// and breakpoints are ignored, so a weight with kinks (a folded in-out
/// easing) leaves kinks inside `a`'s segments.
#[derive(Clone, Copy, Debug)]
pub struct Blend<A, B, W, const DW: usize = 1> {
    pub a: A,
    pub b: B,
    pub weight: W,
}

impl<A, B, W> Blend<A, B, W, 1> {
    /// One 1-D weight curve for every coordinate.
    #[inline(always)]
    pub const fn new(a: A, b: B, weight: W) -> Self {
        Self { a, b, weight }
    }
}

impl<A, B, W, const DW: usize> Blend<A, B, W, DW> {
    /// One weight per coordinate, from a weight curve of the blend's dimension.
    /// `DW` is inferred from the weight curve's dimension where the blend is
    /// used.
    #[inline(always)]
    pub const fn per_coordinate(a: A, b: B, weight: W) -> Self {
        Self { a, b, weight }
    }
}

impl<S, A: Curve<D, S>, B, W, const D: usize, const DW: usize> Curve<D, S> for Blend<A, B, W, DW> {
    #[inline(always)]
    fn segments(&self) -> usize {
        self.a.segments()
    }
}

impl<V: RealMath, S, A, B, W, const D: usize, const DW: usize> CurveAt<V, D, S> for Blend<A, B, W, DW>
where
    A: CurveAt<V, D, S>,
    B: CurveAt<V, D, S>,
    W: CurveAt<V, DW, S>,
{
    #[inline(always)]
    fn breakpoint(&self, i: V) -> V {
        self.a.breakpoint(i)
    }

    #[inline(always)]
    fn jet<const C: usize>(&self, x: V) -> Jet<V, D, C>
    where
        V: PrimalProjection<Primal = V> + JetMathVector,
        S: IntoVector<V>,
    {
        const { assert!(DW == 1 || DW == D, "Blend weights are 1-D or one per coordinate") };
        let (ja, jb) = (self.a.jet::<C>(x), self.b.jet::<C>(x));
        let w = self.weight.jet::<C>(x);
        let mut out = Jet::<V, D, C>::zero();
        for_each_coord!(D, d => {
            let wd = &w.coords[if const { DW == 1 } { 0 } else { d }].c;
            let (a, b) = (&ja.coords[d].c, &jb.coords[d].c);
            let mut delta = [V::ZERO; C];
            let mut k = 0;
            while k < C {
                delta[k] = b[k] - a[k];
                k += 1;
            }
            out.coords[d].c[0] = wd[0].mix(a[0], b[0]);
            let mut n = 1;
            while n < C {
                let mut acc = a[n];
                let mut j = 0;
                while j <= n {
                    acc = wd[j].mul_adde(delta[n - j], acc);
                    j += 1;
                }
                out.coords[d].c[n] = acc;
                n += 1;
            }
        });
        out
    }

    #[inline(always)]
    fn eval(&self, x: V) -> Point<V, D> {
        const { assert!(DW == 1 || DW == D, "Blend weights are 1-D or one per coordinate") };
        let w = self.weight.eval(x);
        let (mut p, q) = (self.a.eval(x), self.b.eval(x));
        for_each_coord!(D, d => {
            p[d] = w[if const { DW == 1 } { 0 } else { d }].mix(p[d], q[d]);
        });
        p
    }
}

impl<E: FloatElement, S, A: AnalyticCurve<E, D, S>, B: AnalyticCurve<E, D, S>, const D: usize> AnalyticCurve<E, D, S>
    for Sum<A, B>
{
    #[inline(always)]
    fn position<T: CurveNumber<E>>(&self, x: T) -> [T; D]
    where
        S: IntoVector<T::Primal>,
    {
        let (mut p, q) = (self.a.position(x), self.b.position(x));
        for_each_coord!(D, d => {
            p[d] += q[d];
        });
        p
    }
}

impl<E: FloatElement, S, A, B, W, const D: usize, const DW: usize> AnalyticCurve<E, D, S> for Blend<A, B, W, DW>
where
    A: AnalyticCurve<E, D, S>,
    B: AnalyticCurve<E, D, S>,
    W: AnalyticCurve<E, DW, S>,
{
    #[inline(always)]
    fn position<T: CurveNumber<E>>(&self, x: T) -> [T; D]
    where
        S: IntoVector<T::Primal>,
    {
        const { assert!(DW == 1 || DW == D, "Blend weights are 1-D or one per coordinate") };
        let w = self.weight.position(x);
        let (mut p, q) = (self.a.position(x), self.b.position(x));
        for_each_coord!(D, d => {
            p[d] = w[if const { DW == 1 } { 0 } else { d }].mix(p[d], q[d]);
        });
        p
    }
}
