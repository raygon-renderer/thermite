//! Vector and point operations on a bare register.
//!
//! These are extension traits with blanket impls, not newtypes: the register
//! already has the arithmetic operators, and [`VectorExt`] only adds the
//! geometry (norms, normalization, reflection) on top. Import it and every
//! [`AosVector`] register in scope gains the methods. [`Vector3Ext`] holds the
//! few that only exist in 3D (anything with a cross product).

use thermite::{
    element::FloatElement,
    math::{
        ScalarMathWithPolicy,
        policy::{DefaultPolicy, Policy},
    },
    prelude::*,
};

use super::AosVector;

/// Geometric operations on a register interpreted as a direction, in any
/// dimension.
///
/// Everything that reduces across the components (`dot`, the norms) returns a
/// **scalar**, not a vector, since one object per register means one answer.
#[thermite::no_panic_all]
pub trait VectorExt<const D: usize>: AosVector<D> {
    /// `$\|v\|^2 = v \cdot v$`. No square root, so prefer it whenever you only
    /// compare lengths.
    #[inline(always)]
    fn norm_sqr(self) -> Self::Element {
        self.dot(self)
    }

    /// `$\|v\| = \sqrt{v \cdot v}$`.
    #[inline(always)]
    fn norm(self) -> Self::Element {
        FloatElement::sqrt(self.norm_sqr())
    }

    /// The sum of the absolute components, `$\sum_i |v_i|$`.
    ///
    /// A **horizontal** reduction to a scalar, unlike
    /// [`SpatialMath::l1_norm`](thermite::math::SpatialMath::l1_norm), which is
    /// per-lane and returns a vector.
    #[inline(always)]
    fn l1_norm_h(self) -> Self::Element {
        self.abs().hsum()
    }

    /// The largest absolute component, `$\max_i |v_i|$`, the Chebyshev norm.
    ///
    /// Horizontal, like [`l1_norm_h`](Self::l1_norm_h).
    #[inline(always)]
    fn linf_norm_h(self) -> Self::Element {
        self.abs().hmax()
    }

    /// `$\hat{v} = v / \|v\|$`. A zero-length input gives `NaN`; see
    /// [`try_normalize`](Self::try_normalize).
    #[inline(always)]
    fn normalize(self) -> Self {
        // One reciprocal shared by all components, rather than one divide each.
        self * Self::splat(Self::Element::ONE / self.norm())
    }

    /// The normalized vector *and* the original norm, sharing one reciprocal.
    #[inline(always)]
    fn normalize_norm(self) -> (Self, Self::Element) {
        let norm = self.norm();

        (self * Self::splat(Self::Element::ONE / norm), norm)
    }

    /// Like [`normalize`](Self::normalize), but a zero-length or non-finite
    /// vector comes back as zero instead of `NaN`.
    ///
    /// Unlike the SoA counterpart this is a real branch: there is one vector
    /// here, so there is one answer, and a predictable branch beats computing
    /// both sides.
    #[inline(always)]
    fn try_normalize(self) -> Self {
        let norm_sqr = self.norm_sqr();

        // Finiteness is tested on the vector rather than the scalar norm:
        // `FloatElement` has no `is_finite`, and a non-finite component would
        // reach `norm_sqr` as an infinity or NaN anyway.
        if norm_sqr > Self::Element::ZERO && self.is_all_finite() {
            self * Self::splat(Self::Element::ONE / FloatElement::sqrt(norm_sqr))
        } else {
            Self::ZERO
        }
    }

    /// The component-wise reciprocal by **exact IEEE division**, so `1/0` is a
    /// signed infinity rather than `NaN`.
    ///
    /// Distinct from [`CoreMath::approx_reciprocal`](thermite::math::CoreMath::approx_reciprocal),
    /// which is policy-based: on any backend with `HAS_APPROX_RCP` (every x86
    /// one) it computes `rcp` plus a Newton refinement below `Best` precision,
    /// and that step, `$y(2 - dy)$`, evaluates to `inf * (2 - 0 * inf)` =
    /// `NaN` at `$d = 0$`. It is also merely approximate elsewhere (`1/2`
    /// measured as `0.49999997`).
    ///
    /// Use this wherever a division by zero must yield an infinity that later
    /// min/max operations act on, above all
    /// [`Bounds::intersect_ray`](super::Bounds::intersect_ray), whose
    /// empty-or-full interval per axis depends on exactly that behaviour.
    #[inline(always)]
    fn reciprocal_exact(self) -> Self {
        Self::ONE / self
    }

    /// Linear interpolation from `self` to `other` by `t`.
    #[inline(always)]
    fn lerp(self, other: Self, t: Self::Element) -> Self {
        Self::splat(t).mix(self, other)
    }

    /// Reflects `self` about the unit normal `n`:
    /// `$\mathbf{i} - 2(\mathbf{n}\cdot\mathbf{i})\mathbf{n}$`.
    ///
    /// GLSL convention: the incident vector points *into* the surface, so the
    /// result points away from it. The AoS mirror of
    /// [`soa`'s `reflect`](crate::soa::prim::vector::VectorOps::reflect).
    #[inline(always)]
    fn reflect(self, n: Self) -> Self {
        let coeff = self.dot(n);

        n.nmul_adde(Self::splat(coeff + coeff), self)
    }

    /// Returns `self` flipped, if needed, to lie in the hemisphere opposing
    /// `incident`.
    ///
    /// The test is against `reference` (usually the geometric normal), which is
    /// what lets a geometric normal decide the orientation of a shading normal.
    #[inline(always)]
    fn faceforward(self, incident: Self, reference: Self) -> Self {
        if incident.dot(reference) < Self::Element::ZERO {
            self
        } else {
            -self
        }
    }

    /// The component of `self` parallel to `onto` (which need not be unit).
    #[inline(always)]
    fn project_onto(self, onto: Self) -> Self {
        onto * Self::splat(self.dot(onto) / onto.norm_sqr())
    }

    /// The component of `self` perpendicular to `from`.
    #[inline(always)]
    fn reject_from(self, from: Self) -> Self {
        self - self.project_onto(from)
    }

    /// The unsigned angle between two vectors in radians, in `[0, pi]`.
    ///
    /// Uses `atan2(|a x b|, a . b)` rather than `acos(a . b / (|a||b|))`. The
    /// `acos` form needs both magnitudes divided out and then loses roughly
    /// half its digits for nearly parallel inputs, because `acos` has an
    /// unbounded derivative where the normalized dot product saturates. In the
    /// `atan2` form the magnitudes are a common factor of both arguments and
    /// cancel, so neither input has to be normalized.
    ///
    /// The cross magnitude comes from [`AosVector::cross_norm`], which is the
    /// perp-dot in 2D and a true cross product in 3D.
    #[inline(always)]
    fn angle_between_p<P: Policy>(self, other: Self) -> Self::Element
    where
        Self::Element: ScalarMathWithPolicy,
    {
        ScalarMathWithPolicy::scalar_atan2_p::<P>(self.cross_norm(other), self.dot(other))
    }

    /// The unsigned angle between two vectors in radians, in `[0, pi]`.
    /// Neither input has to be normalized. See
    /// [`angle_between_p`](Self::angle_between_p).
    #[inline(always)]
    fn angle_between(self, other: Self) -> Self::Element
    where
        Self::Element: ScalarMathWithPolicy,
    {
        self.angle_between_p::<DefaultPolicy>(other)
    }

    /// True when every component is finite.
    #[inline(always)]
    fn is_all_finite(self) -> bool {
        FloatVector::is_finite(self).all()
    }
}

impl<V: AosVector<D>, const D: usize> VectorExt<D> for V {}

/// The 3D-only vector operations: everything that needs a cross product.
#[thermite::no_panic_all]
pub trait Vector3Ext: AosVector<3> + LinAlg3Vector {
    // No `refract` here: [`LinAlg3Vector::refract`] already is the
    // implementation, a backend primitive that computes the replicated dot
    // product with the cross-product rotations rather than an extract-and-splat.
    // Only the checked form below adds anything.

    /// [`LinAlg3Vector::refract`], plus whether it actually refracted (`false`
    /// means total internal reflection, and the result is the zero vector).
    #[inline(always)]
    fn refract_checked(self, n: Self, eta: Self::Element) -> (Self, bool) {
        // Read off the result, so the flag cannot disagree with it: a refracted
        // unit vector has length 1, and total internal reflection gives zero.
        let refracted = LinAlg3Vector::refract(self, n, eta);

        (refracted, refracted.dot3(refracted) > Self::Element::ZERO)
    }

}

impl<V: AosVector<3> + LinAlg3Vector> Vector3Ext for V {}

/// The 2D-only vector operations: the planar analogues of the cross product.
#[thermite::no_panic_all]
pub trait Vector2Ext: AosVector<2> {
    /// The vector rotated a quarter turn counter-clockwise: `(-y, x)`.
    #[inline(always)]
    fn perp(self) -> Self {
        let swapped = thermite::swizzle!(self, [1, 0]);

        Self::Mask::from_native_bitmask(1).select(-swapped, swapped)
    }

    /// The 2D cross product `self.x * other.y - self.y * other.x`: the signed
    /// area of the parallelogram the two span, positive when `other` is
    /// counter-clockwise from `self`. The AoS twin of the SoA 2D `cross`.
    ///
    /// Formed as a compensated difference of products, so it keeps its digits
    /// when the two terms nearly cancel. Its absolute value is
    /// [`AosVector::cross_norm`] at `D = 2`.
    #[inline(always)]
    fn perp_dot(self, other: Self) -> Self::Element {
        super::dim::perp_dot(self, other)
    }
}

impl<V: AosVector<2>> Vector2Ext for V {}

/// Operations on a register interpreted as a position.
///
/// A point and a vector share a representation here, so this trait exists for
/// the operations whose *meaning* is affine: distances between positions rather
/// than lengths of displacements.
#[thermite::no_panic_all]
pub trait PointExt<const D: usize>: AosVector<D> {
    /// The Euclidean distance between two points.
    #[inline(always)]
    fn distance(self, other: Self) -> Self::Element {
        (self - other).norm()
    }

    /// The squared Euclidean distance. No square root, enough for comparisons.
    #[inline(always)]
    fn distance_sqr(self, other: Self) -> Self::Element {
        (self - other).norm_sqr()
    }

    /// The point halfway between `self` and `other`.
    #[inline(always)]
    fn midpoint(self, other: Self) -> Self {
        Self::HALF.mix(self, other)
    }
}

impl<V: AosVector<D>, const D: usize> PointExt<D> for V {}
