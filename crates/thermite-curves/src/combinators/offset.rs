//! Offset (parallel) curves in 2D.

use thermite::math::PrimalProjection;
use thermite::prelude::*;
use thermite_geometry::soa::prim::vector::VectorOps as _;
use thermite_jet::JetMathVector;

use thermite::into_vector::promote_value;
use crate::{AnalyticCurve, Curve, CurveAt, CurveNumber, CurveVector, Jet, Point, TaylorJet};

/// Largest jet coefficient count [`Offset`] supports (derivatives through
/// order `MAX_OFFSET_COEFFS - 1`).
pub const MAX_OFFSET_COEFFS: usize = 12;

/// The 2D curve at signed distance `d` to the left of the inner curve:
/// `$\tilde r = r + d\, n$`, `$n = (-y', x') / |r'|$` the unit left normal.
///
/// For a counterclockwise circle of radius `R`, `d > 0` gives the circle of
/// radius `R - d` and `d < 0` radius `R - d` outside it. Domain and breakpoints
/// are the inner curve's.
///
/// # Jets
///
/// Order `C - 1` of the offset needs order `C` of the inner curve. `C + 1`
/// cannot be written as a const generic on stable Rust, so `jet::<C>`
/// picks the inner order from an `if const` ladder of literal pairs
/// `(C, C + 1)`, for `C` up to [`MAX_OFFSET_COEFFS`] (larger `C` is a compile
/// error). Only the taken arm is instantiated, so each order costs exactly
/// one inner jet one coefficient longer. The normal's series is built in
/// [`TaylorJet`] arithmetic: `$|r'|$` by the series square root, then one
/// series reciprocal and two products.
///
/// # Limits
///
/// Undefined (NaN) where the inner curve stops (`r' = 0`). The offset has a
/// cusp where `d` times the signed curvature reaches 1, and wherever the
/// inner curve is only `$C^k$` at a breakpoint, the offset is only `$C^{k-1}$`
/// there.
#[derive(Clone, Copy, Debug)]
pub struct Offset<K, E> {
    pub inner: K,
    pub distance: E,
}

impl<K, E> Offset<K, E> {
    #[inline(always)]
    pub const fn new(inner: K, distance: E) -> Self {
        Self { inner, distance }
    }
}

/// The offset jet with `C` coefficients from the inner jet with `CI = C + 1`
/// (the ladder only takes such pairs, with no const assert, since the untaken
/// arms name other pairs).
#[inline(always)]
#[thermite::no_panic]
fn offset_jet<V: CurveVector, const C: usize, const CI: usize>(j: Jet<V, 2, CI>, d: V) -> Jet<V, 2, C> {
    // r' as a series: coefficient k is (k + 1) c_{k + 1}.
    let mut vx = TaylorJet::<V, C>::from_coeffs([V::ZERO; C]);
    let mut vy = vx;
    let mut k = 0;
    while k < C {
        let f = V::splat(V::Element::from_int((k + 1) as thermite::LargeInt));
        vx.c[k] = if k == 0 {
            j.coords[0].c[1]
        } else {
            j.coords[0].c[k + 1] * f
        };
        vy.c[k] = if k == 0 {
            j.coords[1].c[1]
        } else {
            j.coords[1].c[k + 1] * f
        };
        k += 1;
    }
    let inv = (vx * vx + vy * vy).sqrt().recip();
    let (nx, ny) = (-(vy * inv), vx * inv);
    let mut out = Jet::<V, 2, C>::zero();
    let mut k = 0;
    while k < C {
        out.coords[0].c[k] = d.mul_adde(nx.c[k], j.coords[0].c[k]);
        out.coords[1].c[k] = d.mul_adde(ny.c[k], j.coords[1].c[k]);
        k += 1;
    }
    out
}

macro_rules! ladder {
    ($self:ident, $x:ident, $d:ident, $C:ident; $c:literal => $ci:literal $(, $cs:literal => $cis:literal)*) => {
        if const { $C == $c } {
            offset_jet::<V, $C, $ci>($self.inner.jet::<$ci>($x), $d)
        } else {
            ladder!($self, $x, $d, $C; $($cs => $cis),*)
        }
    };
    ($self:ident, $x:ident, $d:ident, $C:ident;) => {
        unreachable!()
    };
}

impl<S: Copy, K: Curve<2, S>> Curve<2, S> for Offset<K, S> {
    #[inline(always)]
    fn segments(&self) -> usize {
        self.inner.segments()
    }
}

impl<V: CurveVector, S: Copy + IntoVector<V>, K: CurveAt<V, 2, S>> CurveAt<V, 2, S> for Offset<K, S> {
    #[inline(always)]
    fn breakpoint(&self, i: V) -> V {
        self.inner.breakpoint(i)
    }

    #[inline(always)]
    fn jet<const C: usize>(&self, x: V) -> Jet<V, 2, C>
    where
        V: PrimalProjection<Primal = V> + JetMathVector,
        S: IntoVector<V>,
    {
        const {
            assert!(
                C >= 1 && C <= MAX_OFFSET_COEFFS,
                "Offset supports 1 <= C <= MAX_OFFSET_COEFFS"
            )
        };
        let d: V = self.distance.into_vector();
        ladder!(self, x, d, C; 1 => 2, 2 => 3, 3 => 4, 4 => 5, 5 => 6, 6 => 7,
            7 => 8, 8 => 9, 9 => 10, 10 => 11, 11 => 12, 12 => 13)
    }

    #[inline(always)]
    fn eval(&self, x: V) -> Point<V, 2> {
        let j = self.inner.jet::<2>(x);
        let mut p = j.position();
        let t = j.velocity().normalize();
        let d: V = self.distance.into_vector();
        p[0] = d.mul_adde(-t[1], p[0]);
        p[1] = d.mul_adde(t[0], p[1]);
        p
    }
}

impl<E: FloatElement, S: Copy, K: AnalyticCurve<E, 2, S>> AnalyticCurve<E, 2, S> for Offset<K, S> {
    /// The inner position and velocity from one evaluation of the inner
    /// formula on `TaylorJet<T, 2>`, then `r + d n`.
    #[inline(always)]
    fn position<T: CurveNumber<E>>(&self, x: T) -> [T; 2]
    where
        S: IntoVector<T::Primal>,
    {
        let [px, py] = self.inner.position(crate::analytic::variable::<T, 2>(x));
        let (vx, vy) = (px.c[1], py.c[1]);
        let s = promote_value::<T>(self.distance) / vx.mul_adde(vx, vy * vy).sqrt();
        [s.nmul_adde(vy, px.c[0]), s.mul_adde(vx, py.c[0])]
    }
}
