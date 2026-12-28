//! Axis-aligned bounding box, one box per pair of registers.

use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, Mul, MulAssign};

use thermite::{prelude::*, simd::Simd3Vectors};

use super::{AosFloat, AosVector, Matrix4, vector::VectorExt as _};

/// An axis-aligned box `$[\mathbf{p}_{\min},\, \mathbf{p}_{\max}]$` in `D`
/// dimensions, where `D` is the register's lane count.
///
/// One box, so the queries return plain `bool`s. The SoA counterpart's
/// [`Bounds`](crate::soa::prim::Bounds) answers with a mask because its lanes
/// hold independent boxes.
///
/// `|` unions, `&` intersects. [`EMPTY`](Self::EMPTY) is the inverted sentinel
/// and the identity for union, so it is what an incremental fold starts from.
///
/// Spell it through the aliases: [`Bounds3<S, E>`](super::Bounds3) and
/// [`Bounds2<S, E>`](super::Bounds2).
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct Bounds<V: AosVector<D>, const D: usize> {
    pub min: V,
    pub max: V,
}

#[thermite::no_panic_all]
impl<V: AosVector<D>, const D: usize> Bounds<V, D> {
    /// The inverted sentinel box (`min = +inf`, `max = -inf`), which contains no
    /// points and is the **identity for union**: `EMPTY | b == b`.
    pub const EMPTY: Self = Self {
        min: V::INFINITY,
        max: V::NEG_INFINITY,
    };

    /// The box containing everything, the **identity for intersection**.
    pub const UNIVERSE: Self = Self {
        min: V::NEG_INFINITY,
        max: V::INFINITY,
    };

    #[inline(always)]
    pub const fn new(min: V, max: V) -> Self {
        Self { min, max }
    }

    /// Create bounds that contain no points. See [`EMPTY`](Self::EMPTY).
    #[inline(always)]
    pub const fn empty() -> Self {
        Self::EMPTY
    }

    /// The degenerate box containing exactly one point.
    #[inline(always)]
    pub const fn from_point(p: V) -> Self {
        Self { min: p, max: p }
    }

    /// Bounds symmetric about the origin with the given (positive) half-extents,
    /// i.e. `[-half_extent, half_extent]` per axis.
    #[inline(always)]
    pub fn symmetric(half_extent: V) -> Self {
        Self {
            min: -half_extent,
            max: half_extent,
        }
    }

    /// The smallest box containing both.
    #[inline(always)]
    pub fn union(self, other: Self) -> Self {
        // `self` goes second: x86 min/max return the second operand on NaN, so a
        // NaN input leaves the accumulated box alone there.
        Self {
            min: other.min.min(self.min),
            max: other.max.max(self.max),
        }
    }

    /// The box bounding a stream of boxes.
    ///
    /// The counterpart to the [`FromIterator`] impl, which takes points. See
    /// there for why only one of the two can be a trait impl.
    #[inline(always)]
    #[may_panic]
    pub fn union_all<I: IntoIterator<Item = Self>>(iter: I) -> Self {
        iter.into_iter().fold(Self::EMPTY, Self::union)
    }

    /// The smallest box containing `self` and `p`.
    #[inline(always)]
    pub fn union_point(self, p: V) -> Self {
        // Operand order as in `union`.
        Self {
            min: p.min(self.min),
            max: p.max(self.max),
        }
    }

    /// The intersection. Disjoint inputs give an inverted box, so test it with
    /// [`is_empty`](Self::is_empty).
    #[inline(always)]
    pub fn intersection(self, other: Self) -> Self {
        Self {
            min: self.min.max(other.min),
            max: self.max.min(other.max),
        }
    }

    /// Grows the box by `amount` on every side.
    #[inline(always)]
    pub fn expand(self, amount: V::Element) -> Self {
        self.expand_axes(V::splat(amount))
    }

    /// Grows the box by a per-axis amount on every side.
    #[inline(always)]
    pub fn expand_axes(self, amount: V) -> Self {
        Self {
            min: self.min - amount,
            max: self.max + amount,
        }
    }

    /// True when the box is inverted on at least one axis, so it contains no
    /// points.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.max.cmp_lt(self.min).any()
    }

    /// True when `p` is inside the box (faces inclusive).
    #[inline(always)]
    pub fn contains(&self, p: V) -> bool {
        (self.min.cmp_le(p) & self.max.cmp_ge(p)).all()
    }

    /// True when `self` fully contains `other`.
    #[inline(always)]
    pub fn contains_bounds(&self, other: &Self) -> bool {
        (self.min.cmp_le(other.min) & self.max.cmp_ge(other.max)).all()
    }

    /// True when the boxes overlap (touching faces count).
    ///
    /// Overlap requires the projections to overlap on **every** axis, hence the
    /// `all`. A per-axis test that used `any` would report crossing boxes that
    /// miss each other entirely.
    #[inline(always)]
    pub fn overlaps(&self, other: &Self) -> bool {
        (self.max.cmp_ge(other.min) & self.min.cmp_le(other.max)).all()
    }

    /// `$\mathbf{d} = \mathbf{p}_{\max} - \mathbf{p}_{\min}$`. Negative on any
    /// axis where the box is inverted.
    #[inline(always)]
    pub fn diagonal(&self) -> V {
        self.max - self.min
    }

    /// The center of the box.
    #[inline(always)]
    pub fn centroid(&self) -> V {
        V::HALF.mix(self.min, self.max)
    }

    /// `$V = \prod_i d_i$`: the area in 2D, the volume in 3D.
    #[inline(always)]
    pub fn volume(&self) -> V::Element {
        self.diagonal().hprod()
    }

    /// The measure of the boundary: the perimeter in 2D, `$2(d_x d_y + d_x d_z + d_y d_z)$`
    /// in 3D. The cost metric behind the surface-area heuristic.
    ///
    /// An inverted axis counts as zero extent, so [`EMPTY`](Self::EMPTY)
    /// measures zero.
    #[inline(always)]
    pub fn surface_area(&self) -> V::Element {
        V::boundary_measure(self.diagonal().max(V::ZERO))
    }

    /// The index of the longest axis, the one a BVH builder splits on.
    #[inline(always)]
    pub fn max_extent_axis(&self) -> usize {
        let d = self.diagonal();
        d.index_of(d.max_element()).unwrap_or(0)
    }

    /// The position of `p` within the box as a fraction of its extent: the min
    /// corner maps to 0 and the max corner to 1.
    ///
    /// This is the normalized coordinate a Morton or Hilbert code is built from.
    /// A zero-extent axis would give `0/0`, so those axes return the raw offset
    /// instead of `NaN`.
    #[inline(always)]
    pub fn offset(&self, p: V) -> V {
        let o = p - self.min;
        let d = self.diagonal();

        d.cmp_gt(V::ZERO).select(o / d, o)
    }

    /// One of the `2^D` corners. Bit `i` of `index` picks `max` on axis `i`.
    ///
    /// Corner 0 is the min corner and corner `2^D - 1` the max corner.
    #[inline(always)]
    pub fn vertex(&self, index: u8) -> V {
        debug_assert!((index as usize) < (1 << D), "a {D}D box has {} corners", 1 << D);

        // The corner index is already a per-lane bitmask (bit i selects axis i),
        // so it converts straight into a mask instead of being unpacked into a
        // vector and compared.
        V::Mask::from_native_bitmask(index as u64).select(self.max, self.min)
    }

    /// All `2^D` corners at once, in [`vertex`](Self::vertex) order.
    #[inline(always)]
    pub fn vertices(&self) -> V::Corners {
        V::corners(self.min, self.max)
    }

    /// The point of the box closest to `p`; `p` itself when it is inside.
    #[inline(always)]
    pub fn closest_point(&self, p: V) -> V {
        p.clamp(self.min, self.max)
    }

    /// The squared distance from `p` to the box, zero when it is inside.
    #[inline(always)]
    pub fn distance_sqr(&self, p: V) -> V::Element {
        (self.closest_point(p) - p).norm_sqr()
    }

    /// The center and radius of the smallest sphere enclosing the box.
    #[inline(always)]
    pub fn bounding_sphere(&self) -> (V, V::Element) {
        let center = self.centroid();

        (center, (self.max - center).norm())
    }

    /// Slab test against a ray, returning the `$[t_\text{min}, t_\text{max}]$`
    /// overlap, or `None` when the ray misses.
    ///
    /// `inv_direction` is the component-wise reciprocal of the ray direction,
    /// taken as a parameter so that one ray tested against many boxes (the
    /// entire point of the AoS layout) computes it once. Axis-aligned
    /// components give signed infinities there, which is exactly what makes the
    /// min/max below produce the correct empty-or-full interval per axis.
    ///
    /// `t_max` is widened by 4 ulps
    /// (<https://jcgt.org/published/0002/02/02/>): the rounding of the slab
    /// products can push it below the true exit point, which drops a ray
    /// grazing a thin box or lying exactly on a shared BVH split plane and
    /// punches a hole in the image. Widening is conservative, so it can only add
    /// false positives, which the leaf test rejects for free.
    #[inline(always)]
    pub fn intersect_ray(&self, origin: V, inv_direction: V) -> Option<(V::Element, V::Element)> {
        let t0 = (self.min - origin) * inv_direction;
        let t1 = (self.max - origin) * inv_direction;

        let t_min = t0.min(t1).hmax();
        let t_max = t0.max(t1).hmin();

        // ONE + 2 * EPSILON is that 4-ulp bound: EPSILON is the gap between 1 and
        // the next float, i.e. 2 ulps at the midpoint of a binade. Correct for
        // f32 and f64 alike, unlike a hardcoded 1.000_000_24.
        let one = V::Element::ONE;
        let t_far = t_max * (one + V::Element::EPSILON * (one + one));

        if t_far >= t_min && t_far >= V::Element::ZERO {
            Some((t_min, t_far))
        } else {
            None
        }
    }
}

#[thermite::no_panic_all]
impl<V: AosVector<3, Corners = [V; 8]>> Bounds<V, 3> {
    /// The AABB of this box transformed by `m`, the union of its eight
    /// transformed corners.
    ///
    /// A rotated box is no longer axis-aligned, so this is conservative: the
    /// tightest axis-aligned box that still contains the transformed geometry.
    /// The corners go through
    /// [`transform_points`](Matrix4::transform_points) in one batch. An empty
    /// box stays [`EMPTY`](Self::EMPTY).
    ///
    /// Generic over the matrix's `(S, E)` at the method rather than the impl:
    /// `V3<S, E>` is a projection, so an impl header naming it cannot
    /// constrain `S` and `E`, but the matrix argument can.
    #[inline(always)]
    pub fn transform<S: Simd3Vectors, E: AosFloat<S, V3 = V>>(&self, m: &Matrix4<S, E>) -> Self {
        // Its corners mix +inf and -inf, which a rotation spreads over every axis.
        if self.is_empty() {
            return Self::EMPTY;
        }

        let corners = m.transform_points(self.vertices());

        let mut out = Self::from_point(corners[0]);

        for &c in &corners[1..] {
            out = out.union_point(c);
        }

        out
    }
}

#[thermite::no_panic_all]
impl<V: AosVector<D>, const D: usize> Default for Bounds<V, D> {
    /// [`EMPTY`](Self::EMPTY), so `default()` is a valid fold accumulator.
    #[inline(always)]
    fn default() -> Self {
        Self::EMPTY
    }
}

/// Builds the box bounding a stream of **points**.
///
/// There is deliberately no matching `FromIterator<Bounds>`, and no
/// `BitOr<V>`: `V` is a type parameter, so the coherence checker cannot prove
/// it differs from `Bounds` and refuses the second impl of either trait. Points
/// get `FromIterator` (they have no operator alternative once `BitOr<V>` is
/// gone) and boxes get `|`, which makes folding a stream of boxes a one-liner.
/// See [`union_all`](Bounds::union_all).
#[thermite::no_panic_all]
impl<V: AosVector<D>, const D: usize> FromIterator<V> for Bounds<V, D> {
    #[inline(always)]
    #[may_panic]
    fn from_iter<T: IntoIterator<Item = V>>(iter: T) -> Self {
        iter.into_iter().fold(Self::EMPTY, Self::union_point)
    }
}

#[thermite::no_panic_all]
impl<V: AosVector<D>, const D: usize> BitOr for Bounds<V, D> {
    type Output = Self;

    #[inline(always)]
    fn bitor(self, rhs: Self) -> Self {
        self.union(rhs)
    }
}

#[thermite::no_panic_all]
impl<V: AosVector<D>, const D: usize> BitOrAssign for Bounds<V, D> {
    #[inline(always)]
    fn bitor_assign(&mut self, rhs: Self) {
        *self = self.union(rhs);
    }
}

/// Per-axis scaling of the box about the origin. A negative factor mirrors that
/// axis, so its min and max trade places.
#[thermite::no_panic_all]
impl<V: AosVector<D>, const D: usize> Mul<V> for Bounds<V, D> {
    type Output = Self;

    #[inline(always)]
    fn mul(self, rhs: V) -> Self {
        // Swapped by the factor's sign rather than reordered by min/max, which
        // would turn an empty box into a full one.
        let mirrored = rhs.cmp_lt(V::ZERO);

        Self {
            min: mirrored.select(self.max, self.min) * rhs,
            max: mirrored.select(self.min, self.max) * rhs,
        }
    }
}

#[thermite::no_panic_all]
impl<V: AosVector<D>, const D: usize> MulAssign<V> for Bounds<V, D> {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: V) {
        *self = *self * rhs;
    }
}

#[thermite::no_panic_all]
impl<V: AosVector<D>, const D: usize> BitAnd for Bounds<V, D> {
    type Output = Self;

    #[inline(always)]
    fn bitand(self, rhs: Self) -> Self {
        self.intersection(rhs)
    }
}

#[thermite::no_panic_all]
impl<V: AosVector<D>, const D: usize> BitAndAssign for Bounds<V, D> {
    #[inline(always)]
    fn bitand_assign(&mut self, rhs: Self) {
        *self = self.intersection(rhs);
    }
}
