//! Coordinate combinators: graphs and polar curves of 1-D maps, and
//! [`Affine`] shorthands for scaling, translating and picking coordinates.

use thermite::math::{PrimalProjection, RealMath};
use thermite::prelude::*;
use thermite_jet::JetMathVector;

use super::Affine;
use crate::{AnalyticCurve, Curve, CurveAt, CurveNumber, Jet, Point};

#[thermite::no_panic_all]
impl<K, E: FloatElement, const D: usize> Affine<K, E, D, D> {
    /// Each coordinate scaled by its own factor (a diagonal matrix).
    pub fn scaled(inner: K, scale: [E; D]) -> Self {
        let mut m = [[E::from_int(0); D]; D];
        let mut d = 0;
        while d < D {
            m[d][d] = scale[d];
            d += 1;
        }
        Self::linear(inner, m)
    }

    /// Every coordinate scaled by `s`.
    pub fn uniform(inner: K, s: E) -> Self {
        Self::scaled(inner, [s; D])
    }

    /// Moved by `t`.
    pub fn translated(inner: K, t: [E; D]) -> Self {
        let one = E::from_int(1);
        Self::scaled(inner, [one; D]).with_translation(t)
    }
}

#[thermite::no_panic_all]
impl<K, E: FloatElement> Affine<K, E, 1, 1> {
    /// A 1-D map's output moved onto `[x0, x1]`: `$x_0 + (x_1 - x_0)\,m(u)$`,
    /// so an easing (output `0..1`) can drive a curve whose domain is not
    /// `[0, 1]`.
    pub fn onto(map: K, x0: E, x1: E) -> Self {
        Self::new(map, [[x1 - x0]], [x0])
    }
}

#[thermite::no_panic_all]
impl<K, E: FloatElement, const DI: usize, const DO: usize> Affine<K, E, DI, DO> {
    /// Output coordinate `o` is inner coordinate `pick[o]`: `[0, 1]` takes the
    /// xy plane of a 3D curve, `[1, 0]` swaps x and y.
    ///
    /// # Panics
    ///
    /// If an index is not below `DI`.
    #[may_panic]
    pub fn select(inner: K, pick: [usize; DO]) -> Self {
        let mut m = [[E::from_int(0); DI]; DO];
        let mut o = 0;
        while o < DO {
            assert!(pick[o] < DI, "Affine::select index out of range");
            m[o][pick[o]] = E::from_int(1);
            o += 1;
        }
        Self::linear(inner, m)
    }

    /// The same map with translation `t`.
    pub fn with_translation(mut self, t: [E; DO]) -> Self {
        self.translation = t;
        self
    }
}

/// The graph of a 1-D map, the 2D curve `$(x, f(x))$` over the map's domain
/// and breakpoints.
///
/// Coordinate 0 is the identity's jet `(x, 1, 0, ...)`, coordinate 1 the
/// map's own. Any 1-D [`Curve`] works: an [`Eased`](super::Eased) easing gives
/// its plot.
#[derive(Clone, Copy, Debug)]
pub struct Graph<M> {
    pub map: M,
}

impl<M> Graph<M> {
    #[inline(always)]
    pub const fn new(map: M) -> Self {
        Self { map }
    }
}

impl<S, M: Curve<1, S>> Curve<2, S> for Graph<M> {
    #[inline(always)]
    fn segments(&self) -> usize {
        self.map.segments()
    }
}

impl<V: RealMath, S, M: CurveAt<V, 1, S>> CurveAt<V, 2, S> for Graph<M> {
    #[inline(always)]
    fn breakpoint(&self, i: V) -> V {
        self.map.breakpoint(i)
    }

    #[inline(always)]
    fn jet<const C: usize>(&self, x: V) -> Jet<V, 2, C>
    where
        V: PrimalProjection<Primal = V> + JetMathVector,
        S: IntoVector<V>,
    {
        let mut j = Jet::zero();
        j.coords[0].c[0] = x;
        if const { C > 1 } {
            j.coords[0].c[1] = V::ONE;
        }
        let [m] = self.map.jet::<C>(x).coords;
        j.coords[1] = m;
        j
    }

    #[inline(always)]
    fn eval(&self, x: V) -> Point<V, 2> {
        Point([x, self.map.eval(x)[0]])
    }
}

/// A polar curve: radius `$\rho(\theta)$` from a 1-D map, traced as
/// `$(\rho \cos\theta, \rho \sin\theta)$` with the parameter `$\theta$` in
/// radians, over the map's domain and breakpoints.
///
/// # Jets
///
/// `$\cos(\theta + \epsilon)$` and `$\sin(\theta + \epsilon)$` have
/// closed-form coefficients (the derivatives cycle through
/// `$\pm\cos, \pm\sin$`, over `k!`), so one `sin_cos` serves every order.
/// Each coordinate is then the product series with the radius jet,
/// `$x_n = \sum_j \rho_j \cos_{n-j}$`, `O(C^2)`.
///
/// A negative radius traces through the origin to the opposite side, as
/// usual for polar curves. `theta` is reduced by the trig kernel, so very
/// large angles lose accuracy in the usual way.
#[derive(Clone, Copy, Debug)]
pub struct Polar<M> {
    pub radius: M,
}

impl<M> Polar<M> {
    #[inline(always)]
    pub const fn new(radius: M) -> Self {
        Self { radius }
    }
}

impl<S, M: Curve<1, S>> Curve<2, S> for Polar<M> {
    #[inline(always)]
    fn segments(&self) -> usize {
        self.radius.segments()
    }
}

impl<V: RealMath, S, M: CurveAt<V, 1, S>> CurveAt<V, 2, S> for Polar<M> {
    #[inline(always)]
    fn breakpoint(&self, i: V) -> V {
        self.radius.breakpoint(i)
    }

    #[inline(always)]
    fn jet<const C: usize>(&self, theta: V) -> Jet<V, 2, C>
    where
        V: PrimalProjection<Primal = V> + JetMathVector,
        S: IntoVector<V>,
    {
        type E<V> = <V as GenericVector>::Element;
        let [rho] = self.radius.jet::<C>(theta).coords;
        let (s, c) = theta.sin_cos();
        // Series of cos and sin about theta: k-th derivatives over k!.
        let (mut cs, mut sn) = ([V::ZERO; C], [V::ZERO; C]);
        let mut fact = E::<V>::from_int(1);
        let mut k = 0;
        while k < C {
            if k >= 2 {
                fact = fact * E::<V>::from_int(k as thermite::LargeInt);
            }
            let (dc, ds) = match k % 4 {
                0 => (c, s),
                1 => (-s, c),
                2 => (-c, -s),
                _ => (s, -c),
            };
            if k >= 3 {
                let inv = V::splat(E::<V>::from_int(1) / fact);
                cs[k] = dc * inv;
                sn[k] = ds * inv;
            } else if k == 2 {
                cs[k] = dc * V::HALF;
                sn[k] = ds * V::HALF;
            } else {
                cs[k] = dc;
                sn[k] = ds;
            }
            k += 1;
        }
        let mut j = Jet::<V, 2, C>::zero();
        let mut n = 0;
        while n < C {
            let (mut x, mut y) = (rho.c[0] * cs[n], rho.c[0] * sn[n]);
            let mut i = 1;
            while i <= n {
                x = rho.c[i].mul_adde(cs[n - i], x);
                y = rho.c[i].mul_adde(sn[n - i], y);
                i += 1;
            }
            j.coords[0].c[n] = x;
            j.coords[1].c[n] = y;
            n += 1;
        }
        j
    }

    #[inline(always)]
    fn eval(&self, theta: V) -> Point<V, 2> {
        let Point([rho]) = self.radius.eval(theta);
        let (s, c) = theta.sin_cos();
        Point([rho * c, rho * s])
    }
}

impl<E: FloatElement, S, M: AnalyticCurve<E, 1, S>> AnalyticCurve<E, 2, S> for Graph<M> {
    #[inline(always)]
    fn position<T: CurveNumber<E>>(&self, x: T) -> [T; 2]
    where
        S: IntoVector<T::Primal>,
    {
        let [y] = self.map.position(x);
        [x, y]
    }
}

impl<E: FloatElement, S, M: AnalyticCurve<E, 1, S>> AnalyticCurve<E, 2, S> for Polar<M> {
    #[inline(always)]
    fn position<T: CurveNumber<E>>(&self, theta: T) -> [T; 2]
    where
        S: IntoVector<T::Primal>,
    {
        let [rho] = self.radius.position(theta);
        let (s, c) = theta.sin_cos();
        [rho * c, rho * s]
    }
}
