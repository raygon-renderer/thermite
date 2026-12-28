//! Bounding simplices and their intersection, the axis-aligned bounding
//! octahedron (AABO).
//!
//! A [`Bounds`] encloses an object with `2N` half-spaces, two per axis. A
//! bounding simplex needs only `N + 1`: the `N` axis minima plus one extra
//! plane on the diagonal direction `-(x_0 + x_1 + ... )`. That single extra
//! direction turns an unbounded orthant into a finite volume. The
//! rejection test between an object's [`UpSimplex`] and a query's
//! [`DownSimplex`] is therefore `N + 1` compares instead of `2N`, and either
//! simplex already rejects on its own.
//!
//! The diagonal axis `-(x_0 + ... + x_{N-1})` is chosen over equal-angle
//! directions deliberately: every projection is exact (identity on the axes, a
//! sum on the diagonal), and its facets lie where axis-aligned content puts its
//! separating directions.
//!
//! The intersection of an up- and a down-simplex on these axes is a
//! [`Bounds`] with its two extreme corners cut off by the diagonal planes,
//! the [`Aabo`]. It is never looser than the box, and a query can test one
//! simplex half first and consult the other only on survivors.
//!
//! Reference: B. McNett, "The Bounding Simplex: A SIMD-Era Rejection
//! Primitive", 2026.
//!
//! As everywhere in [`soa`](crate::soa), one lane is one object and every
//! predicate returns a `V::Mask`.

use thermite::{
    LargeInt,
    element::FloatElement,
    math::algorithms::{reduce_array, reduce_with},
    vector::FloatVector,
};

use super::{Bounds, Point};

/// `x_0 + x_1 + ... + x_{N-1}`, the projection onto the diagonal axis.
#[inline(always)]
#[thermite::no_panic]
fn diagonal_sum<V: FloatVector, const N: usize>(p: &[V; N]) -> V {
    reduce_array(*p, |a, b| a + b)
}

/// How far the diagonal plane moves when every axis plane moves by `amount`:
/// the cube of half-extent `amount` has a corner at diagonal offset
/// `N * amount`.
#[inline(always)]
#[thermite::no_panic]
fn diagonal_pad<V: FloatVector, const N: usize>(amount: V) -> V {
    amount * V::splat(<V::Element as FloatElement>::from_int(N as LargeInt))
}

/// The up-simplex: `{ x_i >= lo_i for every i } ∩ { sum(x) <= sum_hi }`.
///
/// An object is bounded from below on every axis and from above along the
/// diagonal, which in 3D is a tetrahedron with its right-angled corner at
/// `lo`. Store this on objects and test it against a query's
/// [`DownSimplex`] with [`overlaps`](Self::overlaps).
///
/// Fit it from the object's own points ([`from_point`](Self::from_point) /
/// [`union_point`](Self::union_point) / `FromIterator`), not from its box:
/// [`from_bounds`](Self::from_bounds) must take the diagonal at the box's far
/// corner and circumscribes `N^N / N!` times the box's volume.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UpSimplex<V: FloatVector, const N: usize> {
    /// Minimum coordinate on each axis.
    pub lo: [V; N],
    /// Maximum of `x_0 + ... + x_{N-1}`.
    pub sum_hi: V,
}

/// The down-simplex: `{ x_i <= hi_i for every i } ∩ { sum(x) >= sum_lo }`.
///
/// The dual of [`UpSimplex`]: bounded from above on every axis and from below
/// along the diagonal. Store this on the query side.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DownSimplex<V: FloatVector, const N: usize> {
    /// Maximum coordinate on each axis.
    pub hi: [V; N],
    /// Minimum of `x_0 + ... + x_{N-1}`.
    pub sum_lo: V,
}

/// The axis-aligned bounding octahedron: a [`Bounds`] with its two extreme
/// corners cut off by the diagonal planes `sum_lo <= x_0 + ... <= sum_hi`.
///
/// Exactly the intersection of an [`UpSimplex`] and a [`DownSimplex`] on the
/// same points, so it is never looser than the box and each half rejects on
/// its own: test [`up`](Self::up) against the query's [`down`](Self::down)
/// first, and only the survivors need the opposing pair.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aabo<V: FloatVector, const N: usize> {
    /// The embedded axis-aligned box.
    pub bounds: Bounds<V, N>,
    /// `[min, max]` of `x_0 + ... + x_{N-1}`.
    pub sum: [V; 2],
}

#[thermite::no_panic_all]
impl<V: FloatVector, const N: usize> UpSimplex<V, N> {
    /// The inverted sentinel (`lo = +inf`, `sum_hi = -inf`): contains no
    /// points, overlaps nothing, and is the identity for union.
    pub const EMPTY: Self = Self {
        lo: [V::INFINITY; N],
        sum_hi: V::NEG_INFINITY,
    };

    /// The degenerate simplex containing exactly one point.
    #[inline(always)]
    pub fn from_point(point: Point<V, N>) -> Self {
        Self {
            lo: point.0,
            sum_hi: diagonal_sum(&point.0),
        }
    }

    /// The simplex circumscribing a box: the box's minima, with the diagonal
    /// through its maximum corner. Loose by construction (see the type docs).
    #[inline(always)]
    pub fn from_bounds(bounds: &Bounds<V, N>) -> Self {
        Self {
            lo: bounds.0.map(|p| p[0]),
            sum_hi: diagonal_sum(&bounds.0.map(|p| p[1])),
        }
    }

    /// The smallest up-simplex containing both `self` and `point`.
    #[inline(always)]
    pub fn union_point(mut self, point: Point<V, N>) -> Self {
        // `self` second in every fold here, see `Bounds`' point union.
        for i in 0..N {
            self.lo[i] = point[i].min(self.lo[i]);
        }
        self.sum_hi = diagonal_sum(&point.0).max(self.sum_hi);
        self
    }

    /// The smallest up-simplex containing both `self` and `other`.
    #[inline(always)]
    pub fn union(mut self, other: Self) -> Self {
        for i in 0..N {
            self.lo[i] = other.lo[i].min(self.lo[i]);
        }
        self.sum_hi = other.sum_hi.max(self.sum_hi);
        self
    }

    /// The simplex bounding a stream of simplices, the same fold as
    /// `FromIterator<Self>`.
    #[inline(always)]
    #[may_panic]
    pub fn union_all<I: IntoIterator<Item = Self>>(iter: I) -> Self {
        iter.into_iter().fold(Self::EMPTY, Self::union)
    }

    /// Grows the simplex by `amount` on every side: the Minkowski sum with the
    /// axis-aligned cube of half-extent `amount`. The axis planes move by
    /// `amount` and the diagonal plane by `N * amount`, which is exact for the
    /// cube and conservative for a ball of radius `amount` (whose true offset is
    /// `amount * sqrt(N)`).
    ///
    /// This is how a query object with a radius is turned into the
    /// [`DownSimplex`] it tests with, or an object bound padded for motion.
    #[inline(always)]
    pub fn expand(mut self, amount: V) -> Self {
        for i in 0..N {
            self.lo[i] -= amount;
        }
        self.sum_hi += diagonal_pad::<V, N>(amount);
        self
    }

    /// A mask set for the lanes whose simplex contains no points: the corner
    /// `lo` already lies beyond the diagonal plane.
    #[inline(always)]
    pub fn is_empty(&self) -> V::Mask {
        diagonal_sum(&self.lo).cmp_gt(self.sum_hi)
    }

    /// A mask set for the lanes whose simplex contains `point` (faces inclusive).
    #[inline(always)]
    pub fn contains(&self, point: Point<V, N>) -> V::Mask {
        reduce_with::<_, N, _, _>(|i| self.lo[i].cmp_le(point[i]), |a, b| a & b)
            & diagonal_sum(&point.0).cmp_le(self.sum_hi)
    }

    /// A mask set for the lanes where this object simplex may overlap the
    /// query's down-simplex: `N + 1` compares, one per axis plus the diagonal.
    ///
    /// This is a separating-axis test over the `N + 1` shared facet
    /// directions. It is conservative (never reports two intersecting
    /// simplices as disjoint) and exact in 2D, where the facet normals are the
    /// only separating directions a pair of polygons can have. An empty
    /// simplex on either side never overlaps.
    #[inline(always)]
    pub fn overlaps(&self, query: &DownSimplex<V, N>) -> V::Mask {
        reduce_with::<_, N, _, _>(|i| self.lo[i].cmp_le(query.hi[i]), |a, b| a & b) & self.sum_hi.cmp_ge(query.sum_lo)
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector, const N: usize> DownSimplex<V, N> {
    /// The inverted sentinel (`hi = -inf`, `sum_lo = +inf`): contains no
    /// points, overlaps nothing, and is the identity for union.
    pub const EMPTY: Self = Self {
        hi: [V::NEG_INFINITY; N],
        sum_lo: V::INFINITY,
    };

    /// The degenerate simplex containing exactly one point.
    #[inline(always)]
    pub fn from_point(point: Point<V, N>) -> Self {
        Self {
            hi: point.0,
            sum_lo: diagonal_sum(&point.0),
        }
    }

    /// The simplex circumscribing a box: the box's maxima, with the diagonal
    /// through its minimum corner. Loose by construction (see [`UpSimplex`]).
    #[inline(always)]
    pub fn from_bounds(bounds: &Bounds<V, N>) -> Self {
        Self {
            hi: bounds.0.map(|p| p[1]),
            sum_lo: diagonal_sum(&bounds.0.map(|p| p[0])),
        }
    }

    /// The smallest down-simplex containing both `self` and `point`.
    #[inline(always)]
    pub fn union_point(mut self, point: Point<V, N>) -> Self {
        for i in 0..N {
            self.hi[i] = point[i].max(self.hi[i]);
        }
        self.sum_lo = diagonal_sum(&point.0).min(self.sum_lo);
        self
    }

    /// The smallest down-simplex containing both `self` and `other`.
    #[inline(always)]
    pub fn union(mut self, other: Self) -> Self {
        for i in 0..N {
            self.hi[i] = other.hi[i].max(self.hi[i]);
        }
        self.sum_lo = other.sum_lo.min(self.sum_lo);
        self
    }

    /// The simplex bounding a stream of simplices, the same fold as
    /// `FromIterator<Self>`.
    #[inline(always)]
    #[may_panic]
    pub fn union_all<I: IntoIterator<Item = Self>>(iter: I) -> Self {
        iter.into_iter().fold(Self::EMPTY, Self::union)
    }

    /// Grows the simplex by `amount` on every side, see [`UpSimplex::expand`].
    #[inline(always)]
    pub fn expand(mut self, amount: V) -> Self {
        for i in 0..N {
            self.hi[i] += amount;
        }
        self.sum_lo -= diagonal_pad::<V, N>(amount);
        self
    }

    /// A mask set for the lanes whose simplex contains no points.
    #[inline(always)]
    pub fn is_empty(&self) -> V::Mask {
        diagonal_sum(&self.hi).cmp_lt(self.sum_lo)
    }

    /// A mask set for the lanes whose simplex contains `point` (faces inclusive).
    #[inline(always)]
    pub fn contains(&self, point: Point<V, N>) -> V::Mask {
        reduce_with::<_, N, _, _>(|i| self.hi[i].cmp_ge(point[i]), |a, b| a & b)
            & diagonal_sum(&point.0).cmp_ge(self.sum_lo)
    }

    /// [`UpSimplex::overlaps`] with the roles swapped.
    #[inline(always)]
    pub fn overlaps(&self, object: &UpSimplex<V, N>) -> V::Mask {
        object.overlaps(self)
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector, const N: usize> Aabo<V, N> {
    /// The inverted sentinel: contains no points and is the identity for union.
    pub const EMPTY: Self = Self {
        bounds: Bounds::EMPTY,
        sum: [V::INFINITY, V::NEG_INFINITY],
    };

    /// The degenerate octahedron containing exactly one point.
    #[inline(always)]
    pub fn from_point(point: Point<V, N>) -> Self {
        let s = diagonal_sum(&point.0);
        Self {
            bounds: Bounds::from_point(point),
            sum: [s, s],
        }
    }

    /// The octahedron whose diagonal planes pass through the box's own two
    /// extreme corners, which cuts nothing off: the result is exactly the box.
    #[inline(always)]
    pub fn from_bounds(bounds: Bounds<V, N>) -> Self {
        Self {
            sum: [
                diagonal_sum(&bounds.0.map(|p| p[0])),
                diagonal_sum(&bounds.0.map(|p| p[1])),
            ],
            bounds,
        }
    }

    /// The up-simplex half: the box's minima and the upper diagonal plane.
    #[inline(always)]
    pub fn up(&self) -> UpSimplex<V, N> {
        UpSimplex {
            lo: self.bounds.0.map(|p| p[0]),
            sum_hi: self.sum[1],
        }
    }

    /// The down-simplex half: the box's maxima and the lower diagonal plane.
    #[inline(always)]
    pub fn down(&self) -> DownSimplex<V, N> {
        DownSimplex {
            hi: self.bounds.0.map(|p| p[1]),
            sum_lo: self.sum[0],
        }
    }

    /// The smallest octahedron containing both `self` and `point`.
    #[inline(always)]
    pub fn union_point(mut self, point: Point<V, N>) -> Self {
        let s = diagonal_sum(&point.0);
        self.bounds |= point;
        self.sum[0] = s.min(self.sum[0]);
        self.sum[1] = s.max(self.sum[1]);
        self
    }

    /// The smallest octahedron containing both `self` and `other`.
    #[inline(always)]
    pub fn union(mut self, other: Self) -> Self {
        self.bounds |= other.bounds;
        self.sum[0] = other.sum[0].min(self.sum[0]);
        self.sum[1] = other.sum[1].max(self.sum[1]);
        self
    }

    /// The octahedron bounding a stream of octahedra, the same fold as
    /// `FromIterator<Self>`.
    #[inline(always)]
    #[may_panic]
    pub fn union_all<I: IntoIterator<Item = Self>>(iter: I) -> Self {
        iter.into_iter().fold(Self::EMPTY, Self::union)
    }

    /// Grows the octahedron by `amount` on every side, see [`UpSimplex::expand`].
    #[inline(always)]
    pub fn expand(mut self, amount: V) -> Self {
        let pad = diagonal_pad::<V, N>(amount);
        self.bounds = self.bounds.expand(amount);
        self.sum[0] -= pad;
        self.sum[1] += pad;
        self
    }

    /// A mask set for the lanes whose octahedron contains no points.
    #[inline(always)]
    pub fn is_empty(&self) -> V::Mask {
        self.bounds.is_empty() | self.sum[1].cmp_lt(self.sum[0])
    }

    /// A mask set for the lanes whose octahedron contains `point` (faces inclusive).
    #[inline(always)]
    pub fn contains(&self, point: Point<V, N>) -> V::Mask {
        let s = diagonal_sum(&point.0);
        self.bounds.contains(point) & self.sum[0].cmp_le(s) & s.cmp_le(self.sum[1])
    }

    /// A mask set for the lanes whose octahedra may overlap: the box test plus
    /// the diagonal slab, `2N + 2` compares, equal to testing both simplex
    /// pairs. Conservative in the same sense as [`UpSimplex::overlaps`].
    ///
    /// For the staged form that reads fewer values, test
    /// `a.up().overlaps(&b.down())` across the batch first and evaluate this
    /// only on the lanes that survive.
    #[inline(always)]
    pub fn overlaps(&self, other: &Self) -> V::Mask {
        self.bounds.overlaps(&other.bounds) & self.sum[1].cmp_ge(other.sum[0]) & self.sum[0].cmp_le(other.sum[1])
    }
}

macro_rules! impl_fold_traits {
    ($($ty:ident),*) => {$(
        #[thermite::no_panic_all]
        impl<V: FloatVector, const N: usize> Default for $ty<V, N> {
            /// [`EMPTY`](Self::EMPTY), so `default()` is a valid fold accumulator.
            #[inline(always)]
            fn default() -> Self {
                Self::EMPTY
            }
        }

        #[thermite::no_panic_all]
        impl<V: FloatVector, const N: usize> From<Point<V, N>> for $ty<V, N> {
            #[inline(always)]
            fn from(point: Point<V, N>) -> Self {
                Self::from_point(point)
            }
        }

        #[thermite::no_panic_all]
        impl<V: FloatVector, const N: usize> FromIterator<Point<V, N>> for $ty<V, N> {
            #[inline(always)]
            #[may_panic]
            fn from_iter<I: IntoIterator<Item = Point<V, N>>>(iter: I) -> Self {
                iter.into_iter().fold(Self::EMPTY, Self::union_point)
            }
        }

        #[thermite::no_panic_all]
        impl<V: FloatVector, const N: usize> FromIterator<$ty<V, N>> for $ty<V, N> {
            #[inline(always)]
            #[may_panic]
            fn from_iter<I: IntoIterator<Item = $ty<V, N>>>(iter: I) -> Self {
                iter.into_iter().fold(Self::EMPTY, Self::union)
            }
        }
    )*};
}

impl_fold_traits!(UpSimplex, DownSimplex, Aabo);
