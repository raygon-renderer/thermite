//! Bounding simplex and AABO, one object per register.
//!
//! The AoS twin of [`soa::prim::simplex`](crate::soa::prim::simplex), which
//! carries the geometry and the reference. In brief: an object is bounded
//! by `D + 1` half-spaces on the axes `{x_0, .., x_{D-1}, -(x_0 + .. + x_{D-1})}`,
//! the query supplies the opposing `D + 1`, and rejection is one register
//! compare plus one scalar compare instead of the box's two register compares.
//!
//! The paper's cost argument is about batches: a wide register holding many
//! objects cannot early-out, so the plane count is what it pays. One object
//! per register does not get that benefit. This module exists for API
//! symmetry with the SoA layout and for the tighter [`Aabo`] bound.

use thermite::{LargeInt, element::FloatElement, prelude::*};

use super::{AosVector, Bounds};

/// How far the diagonal plane moves when every axis plane moves by `amount`:
/// the cube of half-extent `amount` has a corner at diagonal offset `D * amount`.
#[inline(always)]
#[thermite::no_panic]
fn diagonal_pad<E: FloatElement, const D: usize>(amount: E) -> E {
    amount * E::from_int(D as LargeInt)
}

/// Scalar max on the element. `FloatElement` is only `PartialOrd`, but the
/// diagonal sums are ordinary finite scalars, so a comparison suffices.
#[inline(always)]
#[thermite::no_panic]
fn emax<E: PartialOrd>(a: E, b: E) -> E {
    if b > a { b } else { a }
}

/// Scalar min on the element. Same argument as [`emax`].
#[inline(always)]
#[thermite::no_panic]
fn emin<E: PartialOrd>(a: E, b: E) -> E {
    if b < a { b } else { a }
}

/// The up-simplex: `{ p >= lo } ∩ { sum(p) <= sum_hi }`, a simplex with its
/// right-angled corner at `lo`. Store this on objects.
///
/// Fit it from the object's points, not its box: [`from_bounds`](Self::from_bounds)
/// circumscribes `D^D / D!` times the box's volume (4.5x in 3D).
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct UpSimplex<V: AosVector<D>, const D: usize> {
    /// Minimum coordinate on each axis.
    pub lo: V,
    /// Maximum of the coordinate sum.
    pub sum_hi: V::Element,
}

/// The down-simplex: `{ p <= hi } ∩ { sum(p) >= sum_lo }`, the dual of
/// [`UpSimplex`]. Store this on the query side.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct DownSimplex<V: AosVector<D>, const D: usize> {
    /// Maximum coordinate on each axis.
    pub hi: V,
    /// Minimum of the coordinate sum.
    pub sum_lo: V::Element,
}

/// The axis-aligned bounding octahedron: a [`Bounds`] with its two extreme
/// corners cut off by the diagonal planes `sum_lo <= sum(p) <= sum_hi`.
///
/// Exactly the intersection of an [`UpSimplex`] and a [`DownSimplex`] on the
/// same points, so never looser than the box, and each half rejects on its
/// own.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct Aabo<V: AosVector<D>, const D: usize> {
    /// The embedded axis-aligned box.
    pub bounds: Bounds<V, D>,
    /// Minimum of the coordinate sum.
    pub sum_lo: V::Element,
    /// Maximum of the coordinate sum.
    pub sum_hi: V::Element,
}

#[thermite::no_panic_all]
impl<V: AosVector<D>, const D: usize> UpSimplex<V, D> {
    /// The inverted sentinel (`lo = +inf`, `sum_hi = -inf`): contains no
    /// points, overlaps nothing, and is the identity for union.
    pub const EMPTY: Self = Self {
        lo: V::INFINITY,
        sum_hi: V::Element::ORDER_MIN,
    };

    /// The degenerate simplex containing exactly one point.
    #[inline(always)]
    pub fn from_point(p: V) -> Self {
        Self {
            lo: p,
            sum_hi: p.hsum(),
        }
    }

    /// The simplex circumscribing a box: its minima, with the diagonal through
    /// its maximum corner. Loose by construction (see the type docs).
    #[inline(always)]
    pub fn from_bounds(bounds: &Bounds<V, D>) -> Self {
        Self {
            lo: bounds.min,
            sum_hi: bounds.max.hsum(),
        }
    }

    /// The smallest up-simplex containing both.
    #[inline(always)]
    pub fn union(self, other: Self) -> Self {
        // `self` second in every fold here, see `Bounds::union`.
        Self {
            lo: other.lo.min(self.lo),
            sum_hi: emax(self.sum_hi, other.sum_hi),
        }
    }

    /// The simplex bounding a stream of simplices. See
    /// [`Bounds::union_all`] for why this is not a `FromIterator` impl.
    #[inline(always)]
    #[may_panic]
    pub fn union_all<I: IntoIterator<Item = Self>>(iter: I) -> Self {
        iter.into_iter().fold(Self::EMPTY, Self::union)
    }

    /// The smallest up-simplex containing `self` and `p`.
    #[inline(always)]
    pub fn union_point(self, p: V) -> Self {
        Self {
            lo: p.min(self.lo),
            sum_hi: emax(self.sum_hi, p.hsum()),
        }
    }

    /// Grows the simplex by `amount` on every side: the Minkowski sum with the
    /// axis-aligned cube of half-extent `amount`. The axis planes move by
    /// `amount` and the diagonal plane by `D * amount`, which is exact for the
    /// cube and conservative for a ball of radius `amount`.
    #[inline(always)]
    pub fn expand(self, amount: V::Element) -> Self {
        Self {
            lo: self.lo - V::splat(amount),
            sum_hi: self.sum_hi + diagonal_pad::<_, D>(amount),
        }
    }

    /// True when the simplex contains no points: the corner `lo` already lies
    /// beyond the diagonal plane.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.lo.hsum() > self.sum_hi
    }

    /// True when `p` is inside (faces inclusive).
    #[inline(always)]
    pub fn contains(&self, p: V) -> bool {
        self.lo.cmp_le(p).all() && p.hsum() <= self.sum_hi
    }

    /// True when this object simplex may overlap the query's down-simplex:
    /// one register compare and one scalar compare.
    ///
    /// Conservative (never reports intersecting simplices as disjoint). The
    /// SoA docs derive when it is exact. An empty simplex on either side never
    /// overlaps.
    #[inline(always)]
    pub fn overlaps(&self, query: &DownSimplex<V, D>) -> bool {
        self.lo.cmp_le(query.hi).all() && self.sum_hi >= query.sum_lo
    }
}

#[thermite::no_panic_all]
impl<V: AosVector<D>, const D: usize> DownSimplex<V, D> {
    /// The inverted sentinel (`hi = -inf`, `sum_lo = +inf`): contains no
    /// points, overlaps nothing, and is the identity for union.
    pub const EMPTY: Self = Self {
        hi: V::NEG_INFINITY,
        sum_lo: V::Element::ORDER_MAX,
    };

    /// The degenerate simplex containing exactly one point.
    #[inline(always)]
    pub fn from_point(p: V) -> Self {
        Self {
            hi: p,
            sum_lo: p.hsum(),
        }
    }

    /// The simplex circumscribing a box: its maxima, with the diagonal through
    /// its minimum corner. Loose by construction (see [`UpSimplex`]).
    #[inline(always)]
    pub fn from_bounds(bounds: &Bounds<V, D>) -> Self {
        Self {
            hi: bounds.max,
            sum_lo: bounds.min.hsum(),
        }
    }

    /// The smallest down-simplex containing both.
    #[inline(always)]
    pub fn union(self, other: Self) -> Self {
        Self {
            hi: other.hi.max(self.hi),
            sum_lo: emin(self.sum_lo, other.sum_lo),
        }
    }

    /// The simplex bounding a stream of simplices.
    #[inline(always)]
    #[may_panic]
    pub fn union_all<I: IntoIterator<Item = Self>>(iter: I) -> Self {
        iter.into_iter().fold(Self::EMPTY, Self::union)
    }

    /// The smallest down-simplex containing `self` and `p`.
    #[inline(always)]
    pub fn union_point(self, p: V) -> Self {
        Self {
            hi: p.max(self.hi),
            sum_lo: emin(self.sum_lo, p.hsum()),
        }
    }

    /// Grows the simplex by `amount` on every side. See [`UpSimplex::expand`].
    #[inline(always)]
    pub fn expand(self, amount: V::Element) -> Self {
        Self {
            hi: self.hi + V::splat(amount),
            sum_lo: self.sum_lo - diagonal_pad::<_, D>(amount),
        }
    }

    /// True when the simplex contains no points.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.hi.hsum() < self.sum_lo
    }

    /// True when `p` is inside (faces inclusive).
    #[inline(always)]
    pub fn contains(&self, p: V) -> bool {
        self.hi.cmp_ge(p).all() && p.hsum() >= self.sum_lo
    }

    /// [`UpSimplex::overlaps`] with the roles swapped.
    #[inline(always)]
    pub fn overlaps(&self, object: &UpSimplex<V, D>) -> bool {
        object.overlaps(self)
    }
}

#[thermite::no_panic_all]
impl<V: AosVector<D>, const D: usize> Aabo<V, D> {
    /// The inverted sentinel: contains no points and is the identity for union.
    pub const EMPTY: Self = Self {
        bounds: Bounds::EMPTY,
        sum_lo: V::Element::ORDER_MAX,
        sum_hi: V::Element::ORDER_MIN,
    };

    /// The degenerate octahedron containing exactly one point.
    #[inline(always)]
    pub fn from_point(p: V) -> Self {
        let s = p.hsum();

        Self {
            bounds: Bounds::from_point(p),
            sum_lo: s,
            sum_hi: s,
        }
    }

    /// The octahedron whose diagonal planes pass through the box's own two
    /// extreme corners, which cuts nothing off: the result is exactly the box.
    #[inline(always)]
    pub fn from_bounds(bounds: Bounds<V, D>) -> Self {
        Self {
            sum_lo: bounds.min.hsum(),
            sum_hi: bounds.max.hsum(),
            bounds,
        }
    }

    /// The up-simplex half: the box's minima and the upper diagonal plane.
    #[inline(always)]
    pub fn up(&self) -> UpSimplex<V, D> {
        UpSimplex {
            lo: self.bounds.min,
            sum_hi: self.sum_hi,
        }
    }

    /// The down-simplex half: the box's maxima and the lower diagonal plane.
    #[inline(always)]
    pub fn down(&self) -> DownSimplex<V, D> {
        DownSimplex {
            hi: self.bounds.max,
            sum_lo: self.sum_lo,
        }
    }

    /// The smallest octahedron containing both.
    #[inline(always)]
    pub fn union(self, other: Self) -> Self {
        Self {
            bounds: self.bounds | other.bounds,
            sum_lo: emin(self.sum_lo, other.sum_lo),
            sum_hi: emax(self.sum_hi, other.sum_hi),
        }
    }

    /// The octahedron bounding a stream of octahedra.
    #[inline(always)]
    #[may_panic]
    pub fn union_all<I: IntoIterator<Item = Self>>(iter: I) -> Self {
        iter.into_iter().fold(Self::EMPTY, Self::union)
    }

    /// The smallest octahedron containing `self` and `p`.
    #[inline(always)]
    pub fn union_point(self, p: V) -> Self {
        let s = p.hsum();

        Self {
            bounds: self.bounds.union_point(p),
            sum_lo: emin(self.sum_lo, s),
            sum_hi: emax(self.sum_hi, s),
        }
    }

    /// Grows the octahedron by `amount` on every side. See [`UpSimplex::expand`].
    #[inline(always)]
    pub fn expand(self, amount: V::Element) -> Self {
        let pad = diagonal_pad::<_, D>(amount);

        Self {
            bounds: self.bounds.expand(amount),
            sum_lo: self.sum_lo - pad,
            sum_hi: self.sum_hi + pad,
        }
    }

    /// True when the octahedron contains no points.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.bounds.is_empty() || self.sum_hi < self.sum_lo
    }

    /// True when `p` is inside (faces inclusive).
    #[inline(always)]
    pub fn contains(&self, p: V) -> bool {
        let s = p.hsum();

        self.bounds.contains(p) && self.sum_lo <= s && s <= self.sum_hi
    }

    /// True when the octahedra may overlap: the box test plus the diagonal
    /// slab, equal to testing both simplex pairs.
    ///
    /// The staged form the paper describes is `a.up().overlaps(&b.down())`
    /// first, this only on survivors.
    #[inline(always)]
    pub fn overlaps(&self, other: &Self) -> bool {
        self.bounds.overlaps(&other.bounds) && self.sum_hi >= other.sum_lo && self.sum_lo <= other.sum_hi
    }
}

macro_rules! impl_fold_traits {
    ($($ty:ident),*) => {$(
        #[thermite::no_panic_all]
        impl<V: AosVector<D>, const D: usize> Default for $ty<V, D> {
            /// [`EMPTY`](Self::EMPTY), so `default()` is a valid fold accumulator.
            #[inline(always)]
            fn default() -> Self {
                Self::EMPTY
            }
        }

        /// Builds the bound of a stream of **points**. Streams of bounds go
        /// through `union_all` (see [`Bounds`] for the coherence reason).
        #[thermite::no_panic_all]
        impl<V: AosVector<D>, const D: usize> FromIterator<V> for $ty<V, D> {
            #[inline(always)]
            #[may_panic]
            fn from_iter<T: IntoIterator<Item = V>>(iter: T) -> Self {
                iter.into_iter().fold(Self::EMPTY, Self::union_point)
            }
        }
    )*};
}

impl_fold_traits!(UpSimplex, DownSimplex, Aabo);
