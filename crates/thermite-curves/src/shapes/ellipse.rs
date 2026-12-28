//! Circles, circular arcs and ellipses in any dimension.

use thermite::math::{PrimalProjection, RealMath, ScalarMath};
use thermite::prelude::*;

use thermite_jet::JetMathVector;

use thermite::into_vector::promote_value;
use crate::{AnalyticCurve, Curve, CurveAt, CurveNumber, Jet, Point};

/// An elliptic arc `$r(\theta) = c + u \cos\theta + v \sin\theta$` with
/// `$\theta = \theta_0 + (\theta_1 - \theta_0)\,x$` for `x` in `[0, 1]`.
///
/// One type covers full circles, circular arcs and ellipses of any
/// orientation in any `D >= 2`: `u` and `v` are the conjugate semi-axis
/// vectors (perpendicular and of equal length `r` for a circle of radius `r`).
///
/// Angles are in radians at the API. They are stored in half-turns
/// (`$\theta / \pi$`) for `sincos_pi`, so constructors that take half-turns
/// ([`new_half_turns`](Self::new_half_turns), and the full-turn
/// constructors) carry no rounding from `pi`.
///
/// The jet is closed form: coefficient `k` is
/// `$\frac{w^k}{k!} \frac{d^k}{d\theta^k}(u \cos\theta + v \sin\theta)$`,
/// `$w = \theta_1 - \theta_0$`, whose derivatives cycle through
/// `$A, B, -A, -B$` with `$A = u\cos\theta + v\sin\theta$` and
/// `$B = v\cos\theta - u\sin\theta$`. One `sincos_pi` serves every order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ellipse<S, const D: usize> {
    center: [S; D],
    u: [S; D],
    v: [S; D],
    /// `$\theta_0 / \pi$`.
    t0: S,
    /// `$(\theta_1 - \theta_0) / \pi$`.
    dt: S,
    /// `$\theta_1 - \theta_0$` in radians: `$\mathrm{d}\theta / \mathrm{d}x$`.
    w: S,
}

#[thermite::no_panic_all]
impl<E: FloatElement, const D: usize> Ellipse<E, D> {
    /// The arc of `$c + u \cos\theta + v \sin\theta$` from `start` to `end`
    /// (radians). `end < start` runs the other way, from `u` toward `-v`.
    pub fn new(center: [E; D], u: [E; D], v: [E; D], start: E, end: E) -> Self {
        const { assert!(D >= 2, "an ellipse needs at least two dimensions") };
        Self {
            center,
            u,
            v,
            t0: start * E::FRAC_1_PI,
            dt: (end - start) * E::FRAC_1_PI,
            w: end - start,
        }
    }

    /// As [`new`](Self::new), with `start` and `end` in half-turns
    /// (`$\theta / \pi$`: `2` is a full turn).
    pub fn new_half_turns(center: [E; D], u: [E; D], v: [E; D], start: E, end: E) -> Self {
        Self::from_sweep(center, u, v, start, end - start)
    }

    /// Start `t0` and sweep `dt`, both in half-turns.
    pub(crate) fn from_sweep(center: [E; D], u: [E; D], v: [E; D], t0: E, dt: E) -> Self {
        const { assert!(D >= 2, "an ellipse needs at least two dimensions") };
        Self {
            center,
            u,
            v,
            t0,
            dt,
            w: dt * E::PI,
        }
    }

    /// The whole ellipse, one turn starting at `u`.
    pub fn full(center: [E; D], u: [E; D], v: [E; D]) -> Self {
        Self::new_half_turns(center, u, v, E::ZERO, E::from_int(2))
    }

    pub fn center(&self) -> [E; D] {
        self.center
    }

    /// The semi-axis vector at `$\theta = 0$`.
    pub fn u(&self) -> [E; D] {
        self.u
    }

    /// The semi-axis vector at `$\theta = \pi/2$`.
    pub fn v(&self) -> [E; D] {
        self.v
    }

    /// `$\theta_0$`, radians.
    pub fn start_angle(&self) -> E {
        self.t0 * E::PI
    }

    /// `$\theta_1 - \theta_0$`, radians: the angle swept, and `$d\theta/dx$`.
    pub fn sweep(&self) -> E {
        self.w
    }
}

#[thermite::no_panic_all]
impl<E: FloatElement> Ellipse<E, 2> {
    /// A full circle of `radius`, counterclockwise from `+x`.
    pub fn circle(center: [E; 2], radius: E) -> Self {
        Self::full(center, [radius, E::ZERO], [E::ZERO, radius])
    }

    /// The circular arc of `radius` from angle `start` to `end` (radians,
    /// counterclockwise from `+x`, and `end < start` runs clockwise).
    pub fn arc(center: [E; 2], radius: E, start: E, end: E) -> Self {
        Self::new(center, [radius, E::ZERO], [E::ZERO, radius], start, end)
    }

    /// The full ellipse with semi-axes `rx` along `x` and `ry` along `y`,
    /// counterclockwise from `+x`.
    pub fn axis_aligned(center: [E; 2], rx: E, ry: E) -> Self {
        Self::full(center, [rx, E::ZERO], [E::ZERO, ry])
    }
}

#[thermite::no_panic_all]
impl<E: FloatElement + ScalarMath> Ellipse<E, 2> {
    /// The full ellipse with semi-axis `rx` along the direction at angle
    /// `rotation` (radians, counterclockwise from `+x`) and `ry` perpendicular
    /// to it, counterclockwise from the end of the `rx` axis.
    pub fn rotated(center: [E; 2], rx: E, ry: E, rotation: E) -> Self {
        let (u, v) = rotated_axes(rx, ry, rotation);
        Self::full(center, u, v)
    }

    /// An arc of the [`rotated`](Self::rotated) ellipse from `start` to `end`
    /// (radians, measured from the `rx` axis in the ellipse's own parameter).
    pub fn rotated_arc(center: [E; 2], rx: E, ry: E, rotation: E, start: E, end: E) -> Self {
        let (u, v) = rotated_axes(rx, ry, rotation);
        Self::new(center, u, v, start, end)
    }
}

#[thermite::no_panic]
fn rotated_axes<E: FloatElement + ScalarMath>(rx: E, ry: E, rotation: E) -> ([E; 2], [E; 2]) {
    let (s, c) = rotation.scalar_sin_cos();
    ([rx * c, rx * s], [-(ry * s), ry * c])
}

#[thermite::no_panic_all]
impl<S: Copy, const D: usize> Ellipse<S, D> {
    /// `sin`, `cos` of `$\theta(x)$`.
    #[inline(always)]
    fn sin_cos<V: RealMath>(&self, x: V) -> (V, V)
    where
        S: IntoVector<V>,
    {
        let (dt, t0): (V, V) = (self.dt.into_vector(), self.t0.into_vector());
        dt.mul_adde(x, t0).sincos_pi()
    }

    /// The jet of `$u \cos + v \sin$` about the origin, plus `center` in
    /// coefficient 0, from `sin`/`cos` of `$\theta$`.
    #[inline(always)]
    fn jet_from<V: RealMath, const C: usize>(&self, s: V, c: V) -> Jet<V, D, C>
    where
        S: IntoVector<V>,
    {
        // Signed `w^k / k!`: `w^k` and `k!` built exactly as far as they can
        // be, then divided once.
        let w: V = self.w.into_vector();
        let mut scale = [V::ZERO; C];
        let mut wk = V::ONE;
        let mut fact = V::Element::ONE;
        let mut k = 1;
        while k < C {
            wk *= w;
            if k >= 2 {
                fact = fact * V::Element::from_int(k as thermite::LargeInt);
            }
            let f = if k >= 2 { wk / V::splat(fact) } else { wk };
            scale[k] = if k % 4 >= 2 { -f } else { f };
            k += 1;
        }

        let mut j = Jet::zero();
        for_each_coord!(D, d => {
            let (ud, vd): (V, V) = (self.u[d].into_vector(), self.v[d].into_vector());
            j.coords[d].c[0] = ud.mul_adde(c, vd.mul_adde(s, self.center[d].into_vector()));
            let a = ud.mul_adde(c, vd * s);
            let b = vd.mul_adde(c, -(ud * s));
            let mut k = 1;
            while k < C {
                j.coords[d].c[k] = scale[k] * if k % 2 == 0 { a } else { b };
                k += 1;
            }
        });
        j
    }
}

#[thermite::no_panic_all]
impl<S: Copy, const D: usize> Curve<D, S> for Ellipse<S, D> {
    #[inline(always)]
    fn segments(&self) -> usize {
        1
    }
}

#[thermite::no_panic_all]
impl<V: RealMath, S: IntoVector<V>, const D: usize> CurveAt<V, D, S> for Ellipse<S, D> {
    #[inline(always)]
    fn breakpoint(&self, i: V) -> V {
        i
    }

    #[inline(always)]
    fn eval(&self, x: V) -> Point<V, D> {
        let (s, c) = self.sin_cos(x);
        let mut p = Point::ZERO;
        for_each_coord!(D, d => {
            let (ud, vd): (V, V) = (self.u[d].into_vector(), self.v[d].into_vector());
            p[d] = ud.mul_adde(c, vd.mul_adde(s, self.center[d].into_vector()));
        });
        p
    }

    #[inline(always)]
    fn jet<const C: usize>(&self, x: V) -> Jet<V, D, C>
    where
        V: PrimalProjection<Primal = V> + JetMathVector,
        S: IntoVector<V>,
    {
        let (s, c) = self.sin_cos(x);
        self.jet_from(s, c)
    }
}

#[thermite::no_panic_all]
impl<E: FloatElement, S: Copy, const D: usize> AnalyticCurve<E, D, S> for Ellipse<S, D> {
    #[inline(always)]
    fn position<T: CurveNumber<E>>(&self, x: T) -> [T; D]
    where
        S: IntoVector<T::Primal>,
    {
        let (s, c) = promote_value::<T>(self.dt).mul_adde(x, promote_value::<T>(self.t0)).sincos_pi();
        let mut p = [T::ZERO; D];
        for_each_coord!(D, d => {
            p[d] = promote_value::<T>(self.u[d]).mul_adde(c, promote_value::<T>(self.v[d]).mul_adde(s, promote_value::<T>(self.center[d])));
        });
        p
    }
}
