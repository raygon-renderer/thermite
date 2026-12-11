//! The [`Curve`] and [`CurveAt`] traits and the parameter-map trait used for distance sampling.

use thermite::math::{PrimalProjection, RealMath, SpatialMathWithPolicy};
use thermite::prelude::*;
use thermite_jet::JetMathVector;
use thermite_quadrature::Integral;

use thermite_geometry::soa::prim::Vector;
use thermite_geometry::soa::prim::vector::VectorOps as _;

use crate::arc::curve_length_between;
use crate::{CurveVector, Jet, Point};

/// A parametric curve in `D` dimensions over the parameter domain
/// `[breakpoint(0), breakpoint(segments())]`, with parameters stored as `S`.
///
/// The domain is split into `segments()` pieces at breakpoints. Algorithms that integrate or
/// sample (arc length) subdivide each piece, so breakpoints should sit where the curve's
/// smoothness changes (spline knots). An analytic curve can be a single segment.
///
/// What depends on the evaluation type is [`CurveAt`].
///
/// # Parameter storage
///
/// `S` is the storage of the curve's parameters: an element (scalar parameters, one curve for
/// every lane, so `Ellipse<f64, 2>` is a `Curve<2, f64>` and evaluates at any width of `f64`), or
/// a vector (per-lane parameters, a different curve per lane, evaluated at that vector's width
/// only). Combinators require one `S` of all their parts.
/// [`Vectorize`](crate::combinators::Vectorize) presents a scalar-parameter curve as vector
/// storage so it can join per-lane parts. Algorithms read [`IntoVector::IS_VECTOR`] of `S` (a
/// length spread across the lanes, or one per lane). Those that write one table for every lane
/// take scalar-parameter curves only.
pub trait Curve<const D: usize, S> {
    /// Number of pieces the domain is split into (at least 1).
    fn segments(&self) -> usize;
}

/// A [`Curve`] evaluated in `V`: what each curve writes. `V` is a trait parameter, so every
/// curve sets its own bound on it. Per-operation bounds sit on the methods (jets take plain
/// vectors only, lengths take [`CurveVector`]s).
///
/// Every method is per lane and `#[inline(always)]`-friendly: implementations must not loop
/// over buffers.
pub trait CurveAt<V: RealMath, const D: usize, S>: Curve<D, S> {
    /// Breakpoint `i` per lane, `i` an integer in `0..=segments()` held in a float vector.
    /// Out-of-range or non-integer `i` is unspecified but must be memory-safe.
    fn breakpoint(&self, i: V) -> V;

    /// Position at each lane of `x`.
    fn eval(&self, x: V) -> Point<V, D>;

    /// Position and derivatives through order `C - 1` at each lane of `x`, as normalized Taylor
    /// coefficients `$r^{(k)}(x) / k!$`: every derivative of the curve comes from here.
    ///
    /// Plain vectors only: a composite already carries its own derivative parts (a velocity on
    /// `Dual` is a derivative of a derivative, which a jet gives directly). Parameters enter the
    /// jet as constants, through `V`. Every `C >= 1` should work. A curve that only supplies
    /// derivatives up to some order may reject larger `C` at compile time (`const` assert).
    fn jet<const C: usize>(&self, x: V) -> Jet<V, D, C>
    where
        V: PrimalProjection<Primal = V> + JetMathVector,
        S: IntoVector<V>;

    /// Unit tangent at each lane of `x`, from a jet. NaN where the curve stops (`r' = 0`).
    #[inline(always)]
    fn tangent(&self, x: V) -> Vector<V, D>
    where
        V: PrimalProjection<Primal = V> + JetMathVector + SpatialMathWithPolicy,
        S: IntoVector<V>,
    {
        self.jet::<2>(x).velocity().normalize()
    }

    /// The curve's length per lane, `$\int |r'(x)|\,dx$` over its domain, with its error
    /// estimate: [`curve_length`](crate::curve_length) by default (one integral spread across
    /// the lanes for scalar parameters, one per lane otherwise). Combinators override it with
    /// their parts' lengths where that is exact.
    #[inline(always)]
    fn length(&self) -> Integral<V, V::Mask>
    where
        V: CurveVector,
        S: IntoVector<V>,
        Self: Sized,
    {
        crate::curve_length(self)
    }

    /// The length from parameter `a` to `b` per lane (negative where `b < a`). See
    /// [`curve_length_between`].
    #[inline(always)]
    fn length_between(&self, a: impl IntoVector<V>, b: impl IntoVector<V>) -> Integral<V, V::Mask>
    where
        V: CurveVector,
        S: IntoVector<V>,
        Self: Sized,
    {
        curve_length_between(self, a, b)
    }
}

/// A scalar map evaluated per lane, such as an arc-length inverse `s -> x`.
pub trait ParamMap<E: FloatElement> {
    fn map<V: CurveVector<Element = E>>(&self, s: V) -> V;
}
