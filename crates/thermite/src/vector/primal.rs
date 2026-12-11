//! [`PrimalProjection`]: building a composite up from, and tearing it down to, its
//! unaugmented inner vector.

use super::{FloatVectorWithBits, NumericVector};
use crate::Vector;
use crate::register::NumericRegister;
use crate::into_vector::IntoVector;

/// Projection from a vector down to its unaugmented "primal" value type.
///
/// [`Primal`](Self::Primal) is `Self` for plain vectors, and the (recursive)
/// primal of the inner value vector for composites like `Dual` or `Complex`.
/// It is the natural type for precomputed constants and coefficient tables: a
/// constant's derivative and imaginary parts are identically zero, so storing
/// them wastes lanes. Generate and cache tables in `Self::Primal`, and let the
/// composite's kernels lift entries as needed.
///
/// `Compensated` is deliberately its own primal: the error half of a
/// double-double constant carries real precision, not augmentation.
///
/// This trait is the _single_ owner of the `Primal` projection. The math traits
/// ([`CoreMathWithPolicy`](crate::math::CoreMathWithPolicy) and its specialized
/// backing traits) inherit it, so `Self::Primal` means the same thing on either
/// side by construction.
///
/// Every plain [`Vector`] is its own primal, and [`FloatVectorWithBits`] states
/// that as a supertrait bound (`PrimalProjection<Primal = Self>`), so generic code
/// over a bit-level float vector sees `V::Primal == V` without any further bound.
/// [`PrimalMath`](crate::math::PrimalMath) states the same fixpoint for the
/// single-value real types, so a primal type is always its own primal and the
/// projection collapses in one step.
#[diagnostic::on_unimplemented(
    message = "`{Self}` does not declare a primal (unaugmented) value type",
    label = "needs an `impl PrimalProjection for {Self}`",
    note = "Every type carrying the math traits has to answer this, because coefficient tables are stored in `Self::Primal`. There are two answers. A wide composite, one that adds fields which are zero or degenerate for a constant (`Dual`'s derivatives, `Complex`'s imaginary part, `Interval`'s width), projects to its inner vector's primal: `type Primal = V::Primal`, recursively, so towers collapse in one step. A deep composite, one that carries the same value to more precision (`Compensated`), is its own primal: `type Primal = Self`, since dropping the extra digits would throw away the thing the type exists for.",
    note = "If `{Self}` is a type parameter that is always its own primal, bound it on `FloatVectorWithBits` (which carries `PrimalProjection<Primal = Self>`) or add an explicit `PrimalProjection<Primal = {Self}>` bound so `{Self}::Primal` normalizes to `{Self}`."
)]
pub trait PrimalProjection: Sized + IntoVector<Self> {
    /// The unaugmented value type of `Self`. See the trait docs.
    type Primal: NumericVector + PrimalProjection<Primal = Self::Primal>;

    /// Embeds a primal value as a constant of `Self`: every non-primal field
    /// (derivative parts, imaginary part) is initialized to zero. The identity
    /// for primal types.
    ///
    /// This is the load path for tables stored in [`Primal`](Self::Primal) form.
    fn from_primal(p: Self::Primal) -> Self;

    /// Projects `self` down to its primal value, discarding every non-primal
    /// field. The identity for primal types.
    ///
    /// Lossy by design: for `Dual` this drops the derivatives, for `Complex`
    /// the imaginary part.
    fn to_primal(self) -> Self::Primal;
}

// Plain vectors are their own primal, integer and float alike. A struct impl rather
// than a blanket over `V`: two blankets (one per numeric family) would overlap.
impl<R: NumericRegister> PrimalProjection for Vector<R> {
    type Primal = Self;

    #[inline(always)]
    fn from_primal(p: Self::Primal) -> Self {
        p
    }

    #[inline(always)]
    fn to_primal(self) -> Self::Primal {
        self
    }
}
