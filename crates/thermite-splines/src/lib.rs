#![cfg_attr(docsrs, feature(doc_cfg))]
#![cfg_attr(not(feature = "std"), no_std)]

//! SIMD spline evaluation, built on Thermite.
//!
//! A spline here is a knot set plus coefficients, evaluated by two stages
//! that depend on different inputs:
//!
//! 1. **Locate and weigh**: [`Knots::locate`] maps `x` to a segment `i` and a
//!    local `t` in `[0, 1]`, then [`Basis::weights`] turns `t` into `WIDTH`
//!    weights. This depends only on `x` and the knots.
//! 2. **Fetch and combine**: `$\sum_k w_k\, c_{i \cdot \mathrm{STRIDE} + k}$`. This depends
//!    only on the coefficients.
//!
//! When many splines share one knot set, stage 1 runs once per point and its
//! weights serve every spline. Derivatives reuse stage 2's reads: the same
//! coefficients against [`Basis::d_weights`] / [`Basis::d2_weights`].
//!
//! | Type | Lanes are | Coefficient reads |
//! |---|---|---|
//! | [`Spline`] | points | one 4-wide window per lane, transposed ([`fetch`]) |
//! | [`SplineCurve`] (`D` coordinates: tangents, normals, curvature) | points | one window per lane per coordinate |
//! | [`SplineSurface`] (tensor product `f(x, y)`, gradient, normal) | points | four row windows per lane |
//! | [`SplineBank`], [`eval_at`](SplineBank::eval_at) / [`eval_grid`](SplineBank::eval_grid) | splines, all at one `x` | contiguous vector loads |
//! | [`SplineBank`], [`eval_lanes`](SplineBank::eval_lanes) | splines, each at its own `x` | strided gathers |
//!
//! Bases: control-point [`CubicBSpline`] and [`CatmullRom`] (uniform knots),
//! per-segment [`Monomial`] and [`CubicHermite`] (any knots). [`fit`] builds
//! coefficients that pass through data, and [`convert`] rewrites a spline as
//! `Monomial`, the fastest form but four times the table.
//!
//! Fitting near data (feature `alloc`, on by default): [`lsq`] (least
//! squares on given breakpoints), [`smooth`] (a residual budget and a
//! segment cap), [`gcv`] (penalized smoothing, the smoothing
//! chosen by cross validation) and [`robust`] (outlier-resistant reweighting
//! of either). Roots, extrema and exact bounds are methods on [`Spline`].
//!
//! [`eval_grid`](SplineBank::eval_grid) is the S-splines-by-P-points case:
//! with shared knots it is a banded matrix product, `WIDTH` nonzeros per row,
//! and the kernel is `WIDTH` loads and `WIDTH` FMAs per output vector.
//!
//! # Dispatch
//!
//! Per-point methods (`eval`, `eval_lanes`, `locate`, `weights`) are
//! `#[inline(always)]` leaves: put `#[thermite::dispatch]` on your own entry
//! point. Slice and grid methods loop over buffers and carry their own
//! `#[thermite::dispatch(V, outline)]`, so they get `V`'s ISA wherever they
//! are called from.

#[cfg(feature = "alloc")]
extern crate alloc;

mod bank;
mod basis;
pub mod convert;
pub mod curve;
pub mod fetch;
pub mod fit;
#[cfg(feature = "alloc")]
pub mod gcv;
mod knot_search;
mod knots;
mod layout;
#[cfg(feature = "alloc")]
pub mod lsq;
#[cfg(feature = "alloc")]
pub mod robust;
mod roots;
#[cfg(feature = "alloc")]
pub mod smooth;
mod spline;
pub mod surface;

pub use bank::SplineBank;
pub use basis::{Basis, CatmullRom, CubicBSpline, CubicHermite, Monomial};
pub use curve::SplineCurve;
pub use knots::{Knots, NonUniform, Periodic, PingPong, Segment, Uniform};
pub use spline::{Extrapolate, Spline};
pub use surface::SplineSurface;

use thermite_curves::util::index_splat;

pub use thermite_curves::CurveVector as SplineVector;
pub use thermite_curves::{
    Curve, CurveAt, Frames, Integral, Jet, ParamMap, Point, TaylorJet, arc_length, arc_length_intervals, arc_length_maps,
    bake_polyline, closest, curve_length, curve_length_between, frames, frames_by_length, frames_by_length_closed,
    frames_closed, rotation_minimizing, rotation_minimizing_closed,
};

/// Coefficients needed for `segments` segments of basis `B`, `usize::MAX` (which no
/// slice length equals) when that does not fit or `segments` is zero.
#[inline(always)]
const fn coeff_count<B: Basis>(segments: usize) -> usize {
    layout::coeff_count(segments, B::STRIDE, B::WIDTH)
}

/// First coefficient of each lane's segment, `i * B::STRIDE`. Adds instead of a
/// multiply for the usual strides: AVX2 has no 64-bit lane multiply.
#[inline(always)]
#[thermite::no_panic]
fn segment_start<V: SplineVector, B: Basis>(i: V::Unsigned) -> V::Unsigned {
    if const { B::STRIDE == 1 } {
        i
    } else if const { B::STRIDE == 2 } {
        i + i
    } else if const { B::STRIDE == 4 } {
        let d = i + i;
        d + d
    } else {
        i * index_splat::<V>(B::STRIDE)
    }
}
