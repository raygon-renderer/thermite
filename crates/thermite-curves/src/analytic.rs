//! Curves whose position is one formula, written once over any number type,
//! with jets of every order by Taylor-mode automatic differentiation.
//!
//! ```rust,ignore
//! struct Lissajous { a: f64, b: f64 }
//!
//! impl AnalyticCurve<f64, 2> for Lissajous {
//!     fn position<T: CurveNumber<f64>>(&self, x: T) -> [T; 2] {
//!         [(promote_value::<T>(self.a) * x).sin(), (promote_value::<T>(self.b) * x).sin()]
//!     }
//! }
//!
//! // A full `Curve` (frames, arc length, curvature) over `$[0, 2\pi]$`:
//! let curve = Analytic::on(Lissajous { a: 3.0, b: 2.0 }, 0.0, TAU);
//! ```

use thermite::math::{PrimalProjection, RealMath};
use thermite::prelude::*;
use thermite_jet::JetMathVector;

use crate::combinators::one_segment;
use crate::{Curve, CurveAt, CurveVector, Jet, Point, TaylorJet};

/// A number type an [`AnalyticCurve`] formula evaluates on: a plain curve vector (positions), a
/// [`TaylorJet`] of one (jets, including jets of jets), or another composite over one (`Dual`).
///
/// The bound is the full real math library and a primal projection onto a vector of `E`:
/// parameters enter the formula through [`promote_value`](thermite::into_vector::promote_value),
/// which converts the storage into the primal and embeds it as a constant (zero derivatives).
/// `PrimalProjection` is the thermite-wide owner of "the plain value type under a composite", so
/// this needs no per-type impls: every [`CurveVector`] is its own primal, and `TaylorJet<V, C>`'s
/// and `Dual<V, N>`'s primal is `V`'s.
pub trait CurveNumber<E: FloatElement>:
    JetMathVector + RealMath + PrimalProjection<Primal: CurveVector<Element = E>>
{
}

impl<E: FloatElement, T> CurveNumber<E> for T where
    T: JetMathVector + RealMath + PrimalProjection<Primal: CurveVector<Element = E>>
{
}

/// A curve given by its position formula alone, generic over the number
/// type, so the same code yields positions (`T = V`) and jets of any order
/// (`T = TaylorJet<V, C>`, see [`analytic_jet`](Self::analytic_jet)).
///
/// Write constants with [`promote_value::<T>`](thermite::into_vector::promote_value) and use the thermite math
/// methods on `T` (`sin_cos`, `sqrt`, `mix`, `mul_adde`, `select` on
/// compares). Everything differentiates automatically. A lane's jet is that
/// of the branch it takes.
///
/// # Getting a `Curve`
///
/// A blanket `Curve` impl would collide with the hand-written ones, so there
/// are two routes:
///
/// - wrap it: [`Analytic::on(curve, lo, hi)`](Analytic::on) is a `Curve`
///   with one segment over `[lo, hi]`.
/// - or implement `Curve` yourself (for your own segments and breakpoints)
///   and have `jet` return [`analytic_jet`](Self::analytic_jet).
///
/// The crate's shapes and combinators implement both traits: their `Curve`
/// jets are hand-written fast paths, and `AnalyticCurve` is the generic
/// route (and a test oracle for those fast paths).
///
/// # Cost
///
/// Every product, quotient and transcendental of `TaylorJet<V, C>` is a
/// truncated series operation, `O(C^2)` per operation (against `O(1)` for a
/// position), so an order-`C` jet of a formula with `n` nonlinear
/// operations costs about `n C^2` vector operations. That is fine for low
/// orders and prototypes. A hand jet with a closed form for coefficient `k`
/// (trig cycles, polynomial Taylor shifts) is `O(C)` and should be preferred
/// for hot paths and high orders.
pub trait AnalyticCurve<E: FloatElement, const D: usize, S = E> {
    /// The position at `x`, evaluated in `T`.
    fn position<T: CurveNumber<E>>(&self, x: T) -> [T; D]
    where
        S: IntoVector<T::Primal>;

    /// The jet of [`position`](Self::position) through order `C - 1`, by
    /// evaluating it on `TaylorJet<V, C>` seeded with `x + epsilon`.
    #[inline(always)]
    fn analytic_jet<V: CurveNumber<E>, const C: usize>(&self, x: V) -> Jet<V, D, C>
    where
        S: IntoVector<V::Primal>,
    {
        Jet {
            coords: self.position(variable::<V, C>(x)),
        }
    }
}

/// `x + epsilon` as a jet: value `x`, slope 1 (no slope when `C = 1`).
#[inline(always)]
#[thermite::no_panic]
pub(crate) fn variable<V: FloatVector, const C: usize>(x: V) -> TaylorJet<V, C> {
    let mut t = TaylorJet::from_coeffs([V::ZERO; C]);
    t.c[0] = x;
    if const { C > 1 } {
        t.c[1] = V::ONE;
    }
    t
}

/// An [`AnalyticCurve`] as a [`Curve`] with one segment over `[lo, hi]`:
/// positions straight from the formula, jets from
/// [`analytic_jet`](AnalyticCurve::analytic_jet).
#[derive(Clone, Copy, Debug)]
pub struct Analytic<K, S> {
    pub curve: K,
    pub lo: S,
    pub hi: S,
}

#[thermite::no_panic_all]
impl<K, E: FloatElement> Analytic<K, E> {
    /// Over `[0, 1]`.
    #[inline(always)]
    pub fn new(curve: K) -> Self {
        Self::on(curve, E::from_int(0), E::from_int(1))
    }
}

impl<K, S> Analytic<K, S> {
    /// Over `[lo, hi]`.
    #[inline(always)]
    pub const fn on(curve: K, lo: S, hi: S) -> Self {
        Self { curve, lo, hi }
    }
}

#[thermite::no_panic_all]
impl<K, S: Copy, const D: usize> Curve<D, S> for Analytic<K, S> {
    #[inline(always)]
    fn segments(&self) -> usize {
        1
    }
}

impl<E: FloatElement, V: CurveVector<Element = E>, S: Copy + IntoVector<V>, K: AnalyticCurve<E, D, S>, const D: usize>
    CurveAt<V, D, S> for Analytic<K, S>
{
    #[inline(always)]
    fn breakpoint(&self, i: V) -> V {
        one_segment(i, self.lo, self.hi)
    }

    #[inline(always)]
    fn jet<const C: usize>(&self, x: V) -> Jet<V, D, C>
    where
        V: PrimalProjection<Primal = V> + JetMathVector,
        S: IntoVector<V>,
    {
        self.curve.analytic_jet::<V, C>(x)
    }

    #[inline(always)]
    fn eval(&self, x: V) -> Point<V, D> {
        Point(self.curve.position(x))
    }
}

impl<E: FloatElement, S: Copy, K: AnalyticCurve<E, D, S>, const D: usize> AnalyticCurve<E, D, S> for Analytic<K, S> {
    #[inline(always)]
    fn position<T: CurveNumber<E>>(&self, x: T) -> [T; D]
    where
        S: IntoVector<T::Primal>,
    {
        self.curve.position(x)
    }
}
