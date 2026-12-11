#![cfg_attr(docsrs, feature(doc_cfg))]
#![cfg_attr(not(feature = "std"), no_std)]

//! SIMD parametric curves in `D` dimensions, built on Thermite.
//!
//! A [`Curve`] is anything that can give its position and derivatives to a
//! requested order (a [`Jet`], one [`TaylorJet`] per coordinate) at a vector of
//! parameters. Everything here is built on that alone, so it works for any
//! curve: splines (`thermite-splines` implements [`Curve`] for its
//! `SplineCurve`) and analytic curves alike.
//!
//! - Frenet quantities on a [`Jet`]: unit tangent, principal normal (any `D`),
//!   curvature. 2D left normal and signed curvature. 3D binormal, frame and
//!   torsion.
//! - [`CurveAt::length`] / [`CurveAt::length_between`]: lengths by quadrature
//!   (thermite-quadrature), each with its error estimate. [`arc_length`]: the
//!   inverse arc-length map, for constant-speed motion.
//! - [`rotation_minimizing`] and [`frames`] (3D): rotation-minimizing frames
//!   and complete moving [`Frames`] (position, forward, up, side), by
//!   parameter or by distance.
//!
//! # Scalar and vector curves
//!
//! `Curve<E, D, S>` names the element `E` and the parameter storage `S`. A
//! curve with scalar parameters (`Ellipse<f64, 2>`, a `Curve<f64, 2>`) is
//! one curve for every lane and evaluates at any width. One with per-lane
//! parameters (`Ellipse<f64x8, 2>`, a `Curve<f64, 2, f64x8>`) is a different
//! curve per lane, evaluated at its own width. A combinator takes one
//! storage of all its parts. [`Vectorize`](combinators::Vectorize) presents
//! a scalar-parameter curve as per-lane storage to join per-lane parts.
//! Algorithms that write one table for every lane (arc-length tables,
//! frames, polylines) take scalar-parameter curves only, called as
//! `arc_length::<V, _>(&curve, ..)`.
//! - [`AnalyticCurve`]: write a position formula once, generic over the
//!   number type, and get jets of every order by Taylor-mode autodiff
//!   ([`Analytic`] makes it a `Curve`). Shapes and combinators implement it
//!   alongside their hand-written jets.
//!
//! Lanes are points along the curve, and every result is one vector per
//! coordinate (structure of arrays).
//!
//! # Dispatch
//!
//! Per-point methods are `#[inline(always)]` leaves: put `#[thermite::dispatch]`
//! on your own entry point. Methods that loop over buffers carry their own
//! `#[thermite::dispatch(V, outline)]`.

/// Runs `$body` once per coordinate with `$d` bound to a literal index for
/// `D <= 4`: LLVM leaves a plain `for d in 0..D` over these bodies rolled, with
/// the weights and results on the stack. For a literal count use the list form,
/// `for_each_coord!(@ [0, 1, 2], d => { .. })`: the count form's dead arms would
/// index past a fixed-size array, which rustc rejects.
#[doc(hidden)]
#[macro_export]
macro_rules! for_each_coord {
    (@ [$($i:literal),*], $d:ident => $body:block) => {
        $( { let $d = $i; $body } )*
    };
    ($D:expr, $d:ident => $body:block) => {
        if const { $D == 1 } {
            let $d = 0;
            $body
        } else if const { $D == 2 } {
            { let $d = 0; $body }
            { let $d = 1; $body }
        } else if const { $D == 3 } {
            { let $d = 0; $body }
            { let $d = 1; $body }
            { let $d = 2; $body }
        } else if const { $D == 4 } {
            { let $d = 0; $body }
            { let $d = 1; $body }
            { let $d = 2; $body }
            { let $d = 3; $body }
        } else {
            // Bodies index several arrays by `d`, and an iterator form would
            // not unroll the same way.
            #[allow(clippy::needless_range_loop, reason = "index form, as the unrolled arms")]
            for $d in 0..$D $body;
        }
    };
}

pub mod analytic;
mod arc;
mod closest;
pub mod combinators;
mod curve;
pub mod easing;
mod frames;
mod jet;
pub mod shapes;
#[doc(hidden)]
pub mod util;
pub mod window;

pub use analytic::{Analytic, AnalyticCurve, CurveNumber};
pub use arc::{
    ArcRule, arc_length, arc_length_intervals, arc_length_maps, arc_length_maps_with, arc_length_with, curve_length,
    curve_length_between,
};
pub use closest::{bake_polyline, closest};
pub use curve::{Curve, CurveAt, ParamMap};
pub use frames::{
    Frames, frames, frames_by_length, frames_by_length_closed, frames_closed, rotation_minimizing,
    rotation_minimizing_closed,
};
pub use jet::Jet;
pub use thermite_geometry::soa::prim::{Point, Vector};
pub use thermite_jet::{JetMathVector, TaylorJet};
pub use thermite_quadrature::Integral;

use thermite::element::IntegerElement;
use thermite::math::RealMath;
use thermite::prelude::*;
use thermite::vector::{BlockVector, RawIntegerVector};

/// Vectors this crate evaluates on: a real float vector (with the full math
/// library, for analytic curves) whose unsigned companion indexes tables of it,
/// whose element broadcasts into it ([`IntoVector`]), and which thermite-quadrature
/// integrates (arc lengths).
pub trait CurveVector:
    FloatVector<
        Element: IntoVector<Self>,
        Unsigned: NumericVector<Element: IntegerElement> + VectorIndices<Self> + CastVector<Self>,
        Signed: RawIntegerVector<Unsigned = Self::Unsigned>,
    > + RealMath
    + thermite::math::SpatialMathWithPolicy
    + BlockVector
    + thermite_jet::JetMathVector
    + thermite::math::PrimalProjection<Primal = Self>
    + thermite_quadrature::QuadratureVector
    + IntoVector<Self>
{
}

impl<V> CurveVector for V where
    V: FloatVector<
            Element: IntoVector<Self>,
            Unsigned: NumericVector<Element: IntegerElement> + VectorIndices<Self> + CastVector<Self>,
            Signed: RawIntegerVector<Unsigned = Self::Unsigned>,
        > + RealMath
        + thermite::math::SpatialMathWithPolicy
        + BlockVector
        + thermite_jet::JetMathVector
        + thermite::math::PrimalProjection<Primal = Self>
        + thermite_quadrature::QuadratureVector
        + IntoVector<Self>
{
}
