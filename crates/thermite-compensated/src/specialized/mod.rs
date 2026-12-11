//! Compensated's own backend layer, one rung below `thermite-special`'s.
//!
//! `thermite-special` exposes its math through a two-rung ladder: the user-facing
//! `SpecialMath` / `SpecialMathWithPolicy` traits are blanket-implemented for anything
//! that implements the corresponding `Specialized*Math<E>`, so a type supplies one
//! backend and gets the whole public API. That is how `Vector<R>`, `Dual`, `Compensated`
//! and `Complex` all present the same surface without any of them writing it.
//!
//! For `Compensated` that ladder is one rung short. Its backend impl is a single blanket
//!
//! ```ignore
//! impl<V: CompensatedFloatVector> SpecializedSpecialMath<Compensated<V::Element>> for Compensated<V>
//! ```
//!
//! which covers every width at once, and the widths are not alike.
//! `Compensated<Vector<f32>>` is double-single at ~48 bits of mantissa, and
//! `Compensated<Vector<f64>>` is double-double at ~106. Anything carrying fitted
//! coefficients needs a *different* table for each, and that impl has nowhere to put
//! two. The gamma family stayed unimplemented for that reason, not for lack of an
//! algorithm.
//!
//! This module adds the missing rung. The traits here are the real backend for the
//! coefficient-bearing functions. `Compensated`'s `SpecializedSpecialMath` impl is
//! blanket-implemented over them the same way `SpecialMath` is blanket-implemented over
//! _it_. Per-width impls live in `ps` / `pd` submodules, named after
//! `thermite-special`'s own.
//!
//! Methods carry element-agnostic defaults (series, continued fractions, recurrences)
//! that are correct at any width. A width that needs no special treatment implements the
//! trait with an empty block, and a per-element impl is only ever an optimization or a
//! precision fix, never a prerequisite.

pub mod special;
