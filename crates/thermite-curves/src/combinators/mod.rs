//! Curves built from other curves: transforms, reparameterizations, sub-ranges,
//! offsets, sums and blends, chains, periodic adapters, arc length and timing,
//! graphs and polar curves of 1-D maps.
//!
//! Each combinator wraps an inner [`Curve`](crate::Curve) and is itself a
//! `Curve`, so they nest (`Offset` of a `Trim` of an `Affine` ...). Jets of every
//! order come from the inner curve's jets by exact coefficient formulas.

mod affine;
mod arclength;
mod chain;
mod coords;
mod offset;
mod periodic;
mod reparam;
mod reverse;
mod sum;
mod trim;
mod vectorize;

pub use affine::*;
pub use arclength::*;
pub use chain::*;
pub use coords::*;
pub use offset::*;
pub use periodic::*;
pub(crate) use reparam::one_segment;
pub use reparam::{EaseVariant, Eased, In, InOut, Out, OutIn, Reparam};
pub use reverse::*;
pub use sum::*;
pub use trim::*;
pub use vectorize::*;

use thermite::prelude::*;

use crate::{CurveAt, CurveVector};

/// The integer `n` as a constant in `V`.
#[inline(always)]
#[thermite::no_panic]
pub(crate) fn splat_index<V, E: FloatElement + IntoVector<V>>(n: usize) -> V {
    E::from_int(n as thermite::LargeInt).into_vector()
}

/// Breakpoint `i` of a scalar-parameter curve as a scalar, read through `V`.
/// For construction.
#[inline(always)]
pub(crate) fn breakpoint_at<V: CurveVector, K: CurveAt<V, D, V::Element>, const D: usize>(
    curve: &K,
    i: usize,
) -> V::Element {
    curve
        .breakpoint(V::splat(V::Element::from_int(i as thermite::LargeInt)))
        .extract::<0>()
}

/// Breakpoints `i` and `j` of a scalar-parameter curve, in one `breakpoint` call
/// (lane 0 reads `i`, the others `j`) when `V` has two lanes or more.
#[inline(always)]
pub(crate) fn breakpoint_pair<V: CurveVector, K: CurveAt<V, D, V::Element>, const D: usize>(
    curve: &K,
    i: usize,
    j: usize,
) -> (V::Element, V::Element) {
    let (vi, vj) = (
        V::splat(V::Element::from_int(i as thermite::LargeInt)),
        V::splat(V::Element::from_int(j as thermite::LargeInt)),
    );
    let first = V::indexed().cmp_eq(V::ZERO);
    let b = curve.breakpoint(first.select(vi, vj));
    if const { V::LANES >= 2 } {
        (b.extract::<0>(), b.last_element())
    } else {
        (b.extract::<0>(), curve.breakpoint(vj).extract::<0>())
    }
}
