//! The dimension of an AoS register, and the few reductions that depend on it.
//!
//! An AoS shape type is generic over its register `V` and its dimension `D`,
//! and `D` is the register's lane count: `Bounds<f32x3, 3>`, `Bounds<f32x2, 2>`.
//! Everything lane-wise (`min`, `max`, compares, selects) is already generic on
//! [`FloatVector`]. What is _not_ is the handful of horizontal reductions and
//! the shape of a box's corner set. [`AosVector`] names exactly those, once per
//! dimension, so `Bounds`, `Ray` and the simplex family have one body each.
//!
//! The 3D impl uses the `LinAlg3Vector` primitives (`dot3`, `sum_elements3`,
//! ...), and those let the alpha-padded `f32x3A` register in: it reports
//! three lanes, and its reductions skip the pad lane. The 2D impl uses the
//! plain `NumericVector` reductions on a true 2-lane register.

use thermite::{
    element::{FloatElement, SignedElement},
    generic_array::typenum::{U2, U3},
    math::SpatialMath,
    prelude::*,
    vector::{LinAlg3Vector, SwizzleVector},
};

/// A register used as one `D`-dimensional vector or point.
///
/// Implemented for every 2-lane float register (`D = 2`) and every
/// `LinAlg3Vector` with three lanes (`D = 3`, so both `f32x3` and `f32x3A`).
/// The const parameter keeps the two impls from overlapping.
#[thermite::no_panic_all]
pub trait AosVector<const D: usize>: FloatVector + SpatialMath + SwizzleVector {
    /// `[Self; 2^D]`, the corners of an axis-aligned box.
    type Corners: AsRef<[Self]> + AsMut<[Self]> + Copy;

    /// `$\sum_i a_i b_i$`.
    fn dot(self, other: Self) -> Self::Element;

    /// `$\sum_i v_i$`.
    fn hsum(self) -> Self::Element;

    /// `$\prod_i v_i$`.
    fn hprod(self) -> Self::Element;

    /// `$\min_i v_i$`.
    fn hmin(self) -> Self::Element;

    /// `$\max_i v_i$`.
    fn hmax(self) -> Self::Element;

    /// The `2^D` corners of the box `[min, max]`. Bit `i` of a corner's index
    /// picks `max` on axis `i`, so corner 0 is `min` and the last is `max`.
    fn corners(min: Self, max: Self) -> Self::Corners;

    /// `$\|a \times b\| = \|a\|\|b\| \sin\theta$`, the magnitude of the cross
    /// product: the absolute perp-dot in 2D, the length of the cross vector in
    /// 3D. Paired with [`dot`](Self::dot) it gives the angle between two
    /// vectors without normalizing either.
    ///
    /// Both arms form their products in a cancellation-safe way, because the
    /// near-parallel case, where the terms nearly annihilate, is the one this
    /// exists to serve.
    fn cross_norm(self, other: Self) -> Self::Element;

    /// The measure of the boundary of a box with this diagonal: its perimeter
    /// in 2D, its surface area in 3D. The cost metric behind the surface-area
    /// heuristic in either dimension.
    fn boundary_measure(diagonal: Self) -> Self::Element;

    /// The unit vector along axis `I`: `basis::<0>()` is `(1, 0, ..)`.
    #[inline(always)]
    fn basis<const I: usize>() -> Self {
        Self::Mask::from_native_bitmask(1 << I).select(Self::ONE, Self::ZERO)
    }
}

/// The signed 2D cross product `x1 y2 - y1 x2`, as a compensated difference of
/// products so it stays accurate when the two terms nearly cancel.
///
/// Lane 0 of `a * swap(b) - swap(a) * b` is exactly that expression (lane 1 is
/// its negation), so one difference-of-products and two swizzles do it without
/// ever extracting a component to a scalar.
#[inline(always)]
#[thermite::no_panic]
pub(crate) fn perp_dot<V: FloatVector + SpatialMath + SwizzleVector>(a: V, b: V) -> V::Element {
    let (swapped_a, swapped_b) = (thermite::swizzle!(a, [1, 0]), thermite::swizzle!(b, [1, 0]));

    a.difference_of_products(swapped_b, swapped_a, b).extract::<0>()
}

/// Corner `index` of `[min, max]`: the index is already a per-lane bitmask
/// (bit `i` selects axis `i`), so it converts straight into a mask.
#[inline(always)]
#[thermite::no_panic]
fn corner<V: FloatVector>(min: V, max: V, index: u64) -> V {
    V::Mask::from_native_bitmask(index).select(max, min)
}

#[thermite::no_panic_all]
impl<V> AosVector<2> for V
where
    V: FloatVector<Lanes = U2> + SpatialMath + SwizzleVector,
{
    type Corners = [Self; 4];

    #[inline(always)]
    fn dot(self, other: Self) -> Self::Element {
        (self * other).sum_elements()
    }

    #[inline(always)]
    fn hsum(self) -> Self::Element {
        self.sum_elements()
    }

    #[inline(always)]
    fn hprod(self) -> Self::Element {
        self.prod_elements()
    }

    #[inline(always)]
    fn hmin(self) -> Self::Element {
        self.min_element()
    }

    #[inline(always)]
    fn hmax(self) -> Self::Element {
        self.max_element()
    }

    #[inline(always)]
    fn cross_norm(self, other: Self) -> Self::Element {
        SignedElement::abs(perp_dot(self, other))
    }

    #[inline(always)]
    fn corners(min: Self, max: Self) -> [Self; 4] {
        // The first and last corners are `min` and `max` themselves.
        [min, corner(min, max, 1), corner(min, max, 2), max]
    }

    /// `$P = 2(d_x + d_y)$`.
    #[inline(always)]
    fn boundary_measure(diagonal: Self) -> Self::Element {
        let s = diagonal.sum_elements();

        s + s
    }
}

#[thermite::no_panic_all]
impl<V> AosVector<3> for V
where
    V: LinAlg3Vector<Lanes = U3> + SpatialMath + SwizzleVector,
{
    type Corners = [Self; 8];

    #[inline(always)]
    fn dot(self, other: Self) -> Self::Element {
        self.dot3(other)
    }

    #[inline(always)]
    fn hsum(self) -> Self::Element {
        self.sum_elements3()
    }

    #[inline(always)]
    fn hprod(self) -> Self::Element {
        self.prod_elements3()
    }

    #[inline(always)]
    fn hmin(self) -> Self::Element {
        self.min_element3()
    }

    #[inline(always)]
    fn hmax(self) -> Self::Element {
        self.max_element3()
    }

    #[inline(always)]
    fn cross_norm(self, other: Self) -> Self::Element {
        let c = self.cross3::<false>(other);

        FloatElement::sqrt(c.dot3(c))
    }

    #[inline(always)]
    fn corners(min: Self, max: Self) -> [Self; 8] {
        // The first and last corners are `min` and `max` themselves.
        [
            min,
            corner(min, max, 1),
            corner(min, max, 2),
            corner(min, max, 3),
            corner(min, max, 4),
            corner(min, max, 5),
            corner(min, max, 6),
            max,
        ]
    }

    /// `$SA = 2(d_x d_y + d_x d_z + d_y d_z)$`, formed by one swizzle pair and
    /// a `dot3` rather than by extracting the components to scalars.
    #[inline(always)]
    fn boundary_measure(diagonal: Self) -> Self::Element {
        let a = thermite::swizzle!(diagonal, [0, 0, 1]).dot3(thermite::swizzle!(diagonal, [1, 2, 2]));

        a + a
    }
}
