//! Error measures for convergence tests, over the components of a value.

use crate::element::FloatElement;
use crate::register::FloatRegister;
use crate::vector::component::{ComponentMask, ComponentVector};
use crate::vector::{FloatVector, NumericVector, PartialOrdVector, SignedVector, Vector};

/// How a convergence test measures an error against a scale.
///
/// A loop that runs until a value converges has to stop on _every_ part of the value, or a
/// `Dual` stops when its value converges whatever its derivatives are doing. `ErrorNorm`
/// supplies the measure. The defaults treat the value as a bag of plain vectors
/// ([`ComponentVector`]): each component is judged against its own scale, and the error is
/// the worst of them.
///
/// Composite types derive it (`#[derive(ErrorNorm)]`), which applies each field's own
/// measure, so a type that overrides it keeps its measure when nested: a `Compensated`
/// value is one number (its error is the `abs` of the whole value, compared as a whole), so
/// `Dual<Compensated<V>, N>` judges its value and each derivative as one compensated number
/// each. `impl ErrorNorm for T {}` instead takes the flat bag defaults.
///
/// Every method is per lane. `tol` is a plain vector, the same for every component.
pub trait ErrorNorm: ComponentVector {
    /// The number of terms [`error_rms`](Self::error_rms) averages over.
    const ERROR_TERMS: usize = Self::COMPONENTS;

    /// The error magnitude of a difference: `|c|` for each component by default.
    #[inline(always)]
    fn error_abs(self) -> Self {
        self.component_abs()
    }

    /// Lanes where the error `self` is within `tol` times `scale`: by default where every
    /// component satisfies `err <= tol * scale`. False where any part is NaN.
    #[inline(always)]
    fn within(self, scale: Self, tol: Self::Component) -> ComponentMask<Self> {
        self.all_components_le(Self::splat_components(tol).component_mul(scale))
    }

    /// Lanes where the error `self` exceeds `tol` times `scale`: by default where some
    /// component has `err > tol * scale`. The complement of [`within`](Self::within) except
    /// at NaN, which exceeds nothing.
    #[inline(always)]
    fn exceeds(self, scale: Self, tol: Self::Component) -> ComponentMask<Self> {
        self.any_component_gt(Self::splat_components(tol).component_mul(scale))
    }

    /// The worst ratio of error to scale, per lane: by default the largest `|err / scale|`
    /// over the components (NaN handling as [`max`](NumericVector::max)).
    #[inline(always)]
    fn error_ratio(self, scale: Self) -> Self::Component {
        self.error_ratio_into(scale, <Self::Component as NumericVector>::ZERO)
    }

    /// The root mean square of the error-to-scale ratios, per lane, over
    /// [`ERROR_TERMS`](Self::ERROR_TERMS) terms.
    #[inline(always)]
    fn error_rms(self, scale: Self) -> Self::Component {
        let sq = self.error_sq_into(scale, <Self::Component as FloatVector>::NEG_ZERO);
        let n = <Self::Component as crate::vector::GenericVector>::splat(
            <<Self::Component as crate::vector::GenericVector>::Element as FloatElement>::from_int(
                Self::ERROR_TERMS as crate::LargeInt,
            ),
        );
        (sq / n).sqrt()
    }

    /// `max(acc, ratio)` for each error-to-scale ratio. The hook behind
    /// [`error_ratio`](Self::error_ratio) that a derive recurses through.
    #[doc(hidden)]
    #[inline(always)]
    fn error_ratio_into(self, scale: Self, acc: Self::Component) -> Self::Component {
        self.component_div(scale)
            .component_abs()
            .fold_components::<crate::vector::component::op::Max>(acc)
    }

    /// `acc + ratio^2` for each error-to-scale ratio. The hook behind
    /// [`error_rms`](Self::error_rms) that a derive recurses through.
    #[doc(hidden)]
    #[inline(always)]
    fn error_sq_into(self, scale: Self, acc: Self::Component) -> Self::Component {
        let r = self.component_div(scale);
        r.component_mul(r)
            .fold_components::<crate::vector::component::op::Add>(acc)
    }
}

// A plain float vector: the ordinary absolute error, compared directly.
impl<R: FloatRegister> ErrorNorm for Vector<R> {
    const ERROR_TERMS: usize = 1;

    #[inline(always)]
    fn error_abs(self) -> Self {
        self.abs()
    }

    #[inline(always)]
    fn within(self, scale: Self, tol: Self) -> ComponentMask<Self> {
        self.cmp_le(tol * scale)
    }

    #[inline(always)]
    fn exceeds(self, scale: Self, tol: Self) -> ComponentMask<Self> {
        self.cmp_gt(tol * scale)
    }

    #[inline(always)]
    fn error_ratio(self, scale: Self) -> Self {
        (self / scale).abs()
    }

    #[inline(always)]
    fn error_rms(self, scale: Self) -> Self {
        (self / scale).abs()
    }

    #[inline(always)]
    fn error_ratio_into(self, scale: Self, acc: Self) -> Self {
        acc.max((self / scale).abs())
    }

    #[inline(always)]
    fn error_sq_into(self, scale: Self, acc: Self) -> Self {
        let r = self / scale;
        acc + r * r
    }
}

// Arrays apply their elements' measure, so derived composites keep nested overrides.
impl<T: ErrorNorm, const N: usize> ErrorNorm for [T; N] {
    const ERROR_TERMS: usize = N * T::ERROR_TERMS;

    #[inline(always)]
    fn error_abs(mut self) -> Self {
        let mut i = 0;
        while i < N {
            self[i] = self[i].error_abs();
            i += 1;
        }
        self
    }

    #[inline(always)]
    fn within(self, scale: Self, tol: Self::Component) -> ComponentMask<Self> {
        let mut acc = <ComponentMask<Self> as crate::mask::GenericMask>::TRUTHY;
        let mut i = 0;
        while i < N {
            acc &= self[i].within(scale[i], tol);
            i += 1;
        }
        acc
    }

    #[inline(always)]
    fn exceeds(self, scale: Self, tol: Self::Component) -> ComponentMask<Self> {
        let mut acc = <ComponentMask<Self> as crate::mask::GenericMask>::FALSY;
        let mut i = 0;
        while i < N {
            acc |= self[i].exceeds(scale[i], tol);
            i += 1;
        }
        acc
    }

    #[inline(always)]
    fn error_ratio_into(self, scale: Self, mut acc: Self::Component) -> Self::Component {
        let mut i = 0;
        while i < N {
            acc = self[i].error_ratio_into(scale[i], acc);
            i += 1;
        }
        acc
    }

    #[inline(always)]
    fn error_sq_into(self, scale: Self, mut acc: Self::Component) -> Self::Component {
        let mut i = 0;
        while i < N {
            acc = self[i].error_sq_into(scale[i], acc);
            i += 1;
        }
        acc
    }
}
