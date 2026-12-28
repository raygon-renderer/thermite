//! Circular helices.

use thermite::math::{PrimalProjection, RealMath};
use thermite::prelude::*;
use thermite_geometry::soa::prim::vector::VectorOps as _;
use thermite_jet::JetMathVector;

use super::Ellipse;
use crate::arc::exact_integral;
use thermite::into_vector::promote_value;
use crate::{AnalyticCurve, Curve, CurveAt, CurveNumber, CurveVector, Integral, Jet, Point};

/// A circular helix in 3D,
/// `$r = b + R\,(u \cos\theta + v \sin\theta) + \frac{p}{2\pi}(\theta - \theta_0)\,a$`
/// with `$\theta = \theta_0 + 2\pi n x$` for `x` in `[0, 1]`.
///
/// `b` is the base point (on the axis, level with the start), `a` the unit
/// axis, `u`, `v` unit vectors spanning the plane perpendicular to it, `R` the
/// radius, `p` the rise per turn (pitch, along `a`), `n` the number of turns
/// and `$\theta_0$` the start phase (radians, from `u` toward `v`). The axial
/// term is measured from the start, so the start point is `$b + R\,(u\cos\theta_0 + v\sin\theta_0)$`
/// whatever the phase.
///
/// With `$u \times v = a$` and `p > 0` the helix is right-handed: curvature
/// `$R / (R^2 + c^2)$` and torsion `$c / (R^2 + c^2)$`, `$c = p / (2\pi)$`.
/// The jet is closed form, as for [`Ellipse`], plus the linear rise.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Helix<S> {
    /// The circle `$b + R (u \cos + v \sin)$`, swept `n` turns from the phase.
    circle: Ellipse<S, 3>,
    axis: [S; 3],
    radius: S,
    pitch: S,
    turns: S,
    /// `p n a`: the axial velocity `$\mathrm{d}r/\mathrm{d}x$`.
    rise: [S; 3],
}

#[thermite::no_panic_all]
impl<E: FloatElement> Helix<E> {
    /// A helix around `axis_dir` (any nonzero length) through `base`, starting
    /// at phase 0 of a right-handed frame built from the axis
    /// (Duff et al., "Building an Orthonormal Basis, Revisited", 2017).
    /// Positive `pitch` and `turns` wind counterclockwise looking down the
    /// axis and climb along it.
    pub fn new(base: [E; 3], axis_dir: [E; 3], radius: E, pitch: E, turns: E) -> Self {
        let [x, y, z] = axis_dir;
        let inv = E::ONE / FloatElement::sqrt(x * x + y * y + z * z);
        let (x, y, z) = (x * inv, y * inv, z * inv);
        let sign = if z >= E::ZERO { E::ONE } else { -E::ONE };
        let a = -E::ONE / (sign + z);
        let b = x * y * a;
        let u = [E::ONE + sign * x * x * a, sign * b, -(sign * x)];
        let v = [b, sign + y * y * a, -y];
        Self::with_frame(base, [x, y, z], u, v, radius, pitch, turns, E::ZERO)
    }

    /// A helix with an explicit frame: `axis`, `u`, `v` orthonormal
    /// (`$u \times v = a$` for a right-handed helix at positive pitch, not
    /// checked), start `phase` in radians from `u` toward `v`.
    #[allow(clippy::too_many_arguments)]
    pub fn with_frame(
        base: [E; 3],
        axis: [E; 3],
        u: [E; 3],
        v: [E; 3],
        radius: E,
        pitch: E,
        turns: E,
        phase: E,
    ) -> Self {
        let two = E::from_int(2);
        let ru = [radius * u[0], radius * u[1], radius * u[2]];
        let rv = [radius * v[0], radius * v[1], radius * v[2]];
        let circle = Ellipse::from_sweep(base, ru, rv, phase * E::FRAC_1_PI, two * turns);
        let h = pitch * turns;
        Self {
            circle,
            axis,
            radius,
            pitch,
            turns,
            rise: [h * axis[0], h * axis[1], h * axis[2]],
        }
    }

    /// The base point `b`.
    pub fn base(&self) -> [E; 3] {
        self.circle.center()
    }

    /// The unit axis `a`.
    pub fn axis(&self) -> [E; 3] {
        self.axis
    }

    pub fn radius(&self) -> E {
        self.radius
    }

    /// Rise per turn along the axis.
    pub fn pitch(&self) -> E {
        self.pitch
    }

    pub fn turns(&self) -> E {
        self.turns
    }
}

#[thermite::no_panic_all]
impl<S: Copy> Curve<3, S> for Helix<S> {
    #[inline(always)]
    fn segments(&self) -> usize {
        1
    }
}

#[thermite::no_panic_all]
impl<V: RealMath, S: IntoVector<V>> CurveAt<V, 3, S> for Helix<S> {
    #[inline(always)]
    fn breakpoint(&self, i: V) -> V {
        i
    }

    #[inline(always)]
    fn jet<const C: usize>(&self, x: V) -> Jet<V, 3, C>
    where
        V: PrimalProjection<Primal = V> + JetMathVector,
        S: IntoVector<V>,
    {
        let mut j = CurveAt::<V, 3, S>::jet::<C>(&self.circle, x);
        for_each_coord!(@ [0, 1, 2], d => {
            let h: V = self.rise[d].into_vector();
            j.coords[d].c[0] = h.mul_adde(x, j.coords[d].c[0]);
            if const { C > 1 } {
                j.coords[d].c[1] += h;
            }
        });
        j
    }

    #[inline(always)]
    fn eval(&self, x: V) -> Point<V, 3> {
        let mut p = CurveAt::<V, 3, S>::eval(&self.circle, x);
        for_each_coord!(@ [0, 1, 2], d => {
            let h: V = self.rise[d].into_vector();
            p[d] = h.mul_adde(x, p[d]);
        });
        p
    }

    /// Constant speed: `$|w R|$` around and the rise along, Pythagoras.
    #[inline(always)]
    fn length(&self) -> Integral<V, V::Mask>
    where
        V: CurveVector,
        S: IntoVector<V>,
        Self: Sized,
    {
        let v = self.jet::<2>(V::ZERO).velocity();
        exact_integral(v.dot(&v).sqrt())
    }
}

#[thermite::no_panic_all]
impl<E: FloatElement, S: Copy> AnalyticCurve<E, 3, S> for Helix<S> {
    #[inline(always)]
    fn position<T: CurveNumber<E>>(&self, x: T) -> [T; 3]
    where
        S: IntoVector<T::Primal>,
    {
        let mut p = AnalyticCurve::<E, 3, S>::position(&self.circle, x);
        for_each_coord!(@ [0, 1, 2], d => {
            p[d] = promote_value::<T>(self.rise[d]).mul_adde(x, p[d]);
        });
        p
    }
}
