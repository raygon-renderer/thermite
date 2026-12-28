#![doc = include_str!("../README.md")]
#![no_std]
#![cfg_attr(docsrs, feature(doc_cfg))]

use core::ops::{Add, Div, Mul, Neg, Sub};

use thermite::vector::ops::MulAddExt;

pub mod ad;
mod common;
pub mod diagonal;
#[cfg(feature = "dual")]
#[cfg_attr(docsrs, doc(cfg(feature = "dual")))]
pub mod nesting;
pub mod taylor;

pub use ad::{AutoDiffJet, Expansion, NestedJet};
pub use diagonal::DiagonalJet;
pub use taylor::TaylorJet;
pub use taylor::math::JetMathVector;
pub use taylor::vector::JetFloatVector;

/// `k!` for `k` in `0..=20`, the whole range a `u64` can hold exactly: `21!`
/// overflows. Built at compile time so the table is never hand-typed.
const FACTORIAL: [u64; 21] = {
    let mut t = [1u64; 21];
    let mut i = 1;
    while i < 21 {
        t[i] = t[i - 1] * i as u64;
        i += 1;
    }
    t
};

/// A value usable as the coefficient storage of a jet.
///
/// Implemented for the scalar float elements (`f32`, `f64`) and for every
/// Thermite float [`Vector`](thermite::prelude::Vector). This lets the core
/// algebra be written once and reused both at the element level
/// (`TaylorJet<f32, C>`) and at the vector level (`TaylorJet<Vector<R>, C>`,
/// where each lane carries an independent jet).
///
/// Deliberately minimal, and deliberately _not_ `thermite_dual::DualValue`:
/// duplicating a handful of lines keeps `thermite-jet` independent of
/// `thermite-dual`.
///
/// `Copy` is not negotiable. A jet has to be `Copy` to implement Thermite's
/// vector traits at all, which is why there is no heap-backed, runtime-order
/// variant of these types and never can be.
pub trait JetValue:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + MulAddExt<Self, Self, Output = Self>
{
    /// The additive identity in this value type.
    const VAL_ZERO: Self;
    /// The multiplicative identity in this value type.
    const VAL_ONE: Self;

    /// Square root, seeding the `sqrt` recurrence's leading coefficient.
    ///
    /// Named here because it lives under different names at the element layer
    /// (`FloatElement::sqrt`) and the vector layer (`FloatVector::sqrt`), and
    /// the recurrences have to run at both.
    fn val_sqrt(self) -> Self;

    /// Truncate towards zero. Used to give a jet a (locally-correct) `Rem`,
    /// which `NumericVector` requires.
    fn val_trunc(self) -> Self;
}

#[thermite::no_panic_all]
impl JetValue for f32 {
    const VAL_ZERO: Self = 0.0;
    const VAL_ONE: Self = 1.0;

    #[inline(always)]
    fn val_sqrt(self) -> Self {
        thermite::register::FloatElement::sqrt(self)
    }

    #[inline(always)]
    fn val_trunc(self) -> Self {
        thermite::register::FloatElement::trunc(self)
    }
}

#[thermite::no_panic_all]
impl JetValue for f64 {
    const VAL_ZERO: Self = 0.0;
    const VAL_ONE: Self = 1.0;

    #[inline(always)]
    fn val_sqrt(self) -> Self {
        thermite::register::FloatElement::sqrt(self)
    }

    #[inline(always)]
    fn val_trunc(self) -> Self {
        thermite::register::FloatElement::trunc(self)
    }
}

#[thermite::no_panic_all]
impl<R: thermite::register::FloatRegister> JetValue for thermite::prelude::Vector<R> {
    const VAL_ZERO: Self = <Self as thermite::prelude::NumericVector>::ZERO;
    const VAL_ONE: Self = <Self as thermite::prelude::NumericVector>::ONE;

    #[inline(always)]
    fn val_sqrt(self) -> Self {
        <Self as thermite::prelude::FloatVector>::sqrt(self)
    }

    #[inline(always)]
    fn val_trunc(self) -> Self {
        <Self as thermite::prelude::FloatVector>::trunc(self)
    }
}

/// `k!` as a `u64`, for converting a normalized coefficient back into a raw
/// derivative.
///
/// A table lookup, not a loop. `const fn` only folds when the argument is
/// itself const, and the caller that matters (`derivative(k)`) passes a runtime `k`.
///
/// # Panics
/// If `k > 20`, where the result would not fit a `u64`. Reachable only from a
/// jet with more than 21 coefficients, which is far past the point where the
/// convolution stops unrolling (see `TaylorJet`'s docs on choosing `C`).
#[inline(always)]
pub(crate) const fn factorial(k: usize) -> u64 {
    FACTORIAL[k]
}
