//! Composite vectors as bags of plain float vectors.
//!
//! A composite vector (`Dual`, `Complex`, `Compensated`, an interval, a jet, or any nesting
//! of them) stores a fixed number of plain float vectors. [`ComponentVector`] views it as a
//! _bag_ of those vectors, its components: operations on one or more bags line the
//! components up one to one, and no relationship between them matters (no product rule, no
//! real/imaginary or high/low meaning). Reductions treat the bag as plain numbers. A plain
//! float vector is a bag of one.
//!
//! This is the structural layer: what a convergence test or a finiteness check needs to
//! look at _every_ part of a value, where the arithmetic traits look only at the value as a
//! number. The error-measure layer built on it is
//! [`ErrorNorm`](crate::math::ErrorNorm).
//!
//! Composite types implement it with `#[derive(ComponentVector)]`, which requires every
//! field to be a [`ComponentVector`] with the same [`Component`](ComponentVector::Component)
//! (arrays of one are, recursively) and skips `PhantomData` fields.

use crate::mask::GenericMask;
use crate::register::FloatRegister;
use crate::vector::ops::MulAddExt;
use crate::vector::{FloatVector, GenericVector, NumericVector, PartialOrdVector, SignedVector, Vector};

/// The lane mask of a [`ComponentVector`]'s components.
pub type ComponentMask<V> = <<V as ComponentVector>::Component as GenericVector>::Mask;

/// A unary operation applied to each component, as a type: see
/// [`ComponentVector::map_components`].
pub trait ComponentMap {
    /// The operation on one component.
    fn map<C: FloatVector>(a: C) -> C;
}

/// A binary operation applied to matching components, as a type: see
/// [`ComponentVector::zip_components`] and [`ComponentVector::fold_components`].
pub trait ComponentZip {
    /// The operation on one pair of components.
    fn zip<C: FloatVector>(a: C, b: C) -> C;
}

/// A ternary operation applied to matching components, as a type: see
/// [`ComponentVector::zip3_components`].
pub trait ComponentZip3 {
    /// The operation on one triple of components.
    fn zip3<C: FloatVector>(a: C, b: C, c: C) -> C;
}

/// A lane test applied to matching components and reduced over the bag: see
/// [`ComponentVector::test_components`].
pub trait ComponentTest {
    /// `true` to reduce with `|` (any component), `false` with `&` (all components).
    const ANY: bool;

    /// The test on one pair of components.
    fn test<C: FloatVector>(a: C, b: C) -> C::Mask;
}

/// The operations behind the provided [`ComponentVector`] methods, usable with its
/// `map`/`zip`/`fold`/`test` hooks.
pub mod op {
    use super::*;

    /// `|a|`.
    pub struct Abs;
    /// `-a`.
    pub struct Neg;
    /// `a + b`.
    pub struct Add;
    /// `a - b`.
    pub struct Sub;
    /// `a * b`.
    pub struct Mul;
    /// `a / b`.
    pub struct Div;
    /// `min(a, b)`.
    pub struct Min;
    /// `max(a, b)`.
    pub struct Max;
    /// `a * b + c`, fused.
    pub struct MulAdd;
    /// `a <= b`.
    pub struct Le;
    /// `a < b`.
    pub struct Lt;
    /// `a > b`, any component.
    pub struct Gt;
    /// `a >= b`, any component.
    pub struct Ge;
    /// `a` finite.
    pub struct Finite;
    /// `a` NaN, any component.
    pub struct Nan;

    impl ComponentMap for Abs {
        #[inline(always)]
        fn map<C: FloatVector>(a: C) -> C {
            a.abs()
        }
    }

    impl ComponentMap for Neg {
        #[inline(always)]
        fn map<C: FloatVector>(a: C) -> C {
            -a
        }
    }

    macro_rules! zip_ops {
        ($($ty:ident => |$a:ident, $b:ident| $e:expr;)*) => {$(
            impl ComponentZip for $ty {
                #[inline(always)]
                fn zip<C: FloatVector>($a: C, $b: C) -> C {
                    $e
                }
            }
        )*};
    }

    zip_ops! {
        Add => |a, b| a + b;
        Sub => |a, b| a - b;
        Mul => |a, b| a * b;
        Div => |a, b| a / b;
        Min => |a, b| a.min(b);
        Max => |a, b| a.max(b);
    }

    impl ComponentZip3 for MulAdd {
        #[inline(always)]
        fn zip3<C: FloatVector>(a: C, b: C, c: C) -> C {
            a.mul_add(b, c)
        }
    }

    macro_rules! test_ops {
        ($($ty:ident, $any:literal => |$a:ident, $b:ident| $e:expr;)*) => {$(
            impl ComponentTest for $ty {
                const ANY: bool = $any;

                #[inline(always)]
                fn test<C: FloatVector>($a: C, $b: C) -> C::Mask {
                    $e
                }
            }
        )*};
    }

    test_ops! {
        Le, false => |a, b| a.cmp_le(b);
        Lt, false => |a, b| a.cmp_lt(b);
        Gt, true => |a, b| a.cmp_gt(b);
        Ge, true => |a, b| a.cmp_ge(b);
        Finite, false => |a, _b| a.is_finite();
        Nan, true => |a, _b| a.is_nan();
    }
}

/// A vector viewed as a bag of plain float vectors (see the [module docs](self)).
///
/// [`Component`](Self::Component) is the plain float vector at the bottom of the nesting,
/// and [`COMPONENTS`](Self::COMPONENTS) how many of them the bag holds: nested composites
/// flatten, so `Dual<Complex<V>, N>` is a bag of `2 (N + 1)` vectors of type `V`.
///
/// For the wide composites (`Dual`, `Complex`, intervals, jets) `Component` is the same type
/// as [`PrimalProjection::Primal`](crate::math::PrimalProjection::Primal). The two differ
/// exactly for types built on `Compensated`: a compensated value is its own primal, since its
/// low word carries real precision, but its bag is the two plain vectors it is made of, so
/// `Dual<Compensated<V>, N>` has `Component = V` and `2 (N + 1)` components.
///
/// The required methods are structural hooks the derive fills in, and the operations are the
/// provided methods, built on them. Components are numbered in field order, depth first.
pub trait ComponentVector: Copy {
    /// The plain float vector each component is.
    type Component: FloatVector;

    /// The number of components.
    const COMPONENTS: usize;

    /// Component `i`. Panics if `i >= COMPONENTS`.
    fn component(self, i: usize) -> Self::Component;

    /// `self` with component `i` replaced by `value`. Panics if `i >= COMPONENTS`.
    fn with_component(self, i: usize, value: Self::Component) -> Self;

    /// Every component `value`: how a plain tolerance or scale becomes a bag.
    fn splat_components(value: Self::Component) -> Self;

    /// `F` applied to each component.
    fn map_components<F: ComponentMap>(self) -> Self;

    /// `F` applied to each pair of matching components.
    fn zip_components<F: ComponentZip>(self, other: Self) -> Self;

    /// `F` applied to each triple of matching components.
    fn zip3_components<F: ComponentZip3>(self, b: Self, c: Self) -> Self;

    /// `acc = F(acc, c)` for each component `c` in order.
    fn fold_components<F: ComponentZip>(self, acc: Self::Component) -> Self::Component;

    /// `acc` combined (`|` if `T::ANY`, else `&`) with `T` on each pair of matching
    /// components.
    fn test_components<T: ComponentTest>(self, other: Self, acc: ComponentMask<Self>) -> ComponentMask<Self>;

    /// `|c|` for each component.
    #[inline(always)]
    fn component_abs(self) -> Self {
        self.map_components::<op::Abs>()
    }

    /// `-c` for each component.
    #[inline(always)]
    fn component_neg(self) -> Self {
        self.map_components::<op::Neg>()
    }

    /// Componentwise `self + other`.
    #[inline(always)]
    fn component_add(self, other: Self) -> Self {
        self.zip_components::<op::Add>(other)
    }

    /// Componentwise `self - other`.
    #[inline(always)]
    fn component_sub(self, other: Self) -> Self {
        self.zip_components::<op::Sub>(other)
    }

    /// Componentwise `self * other` (no product rule).
    #[inline(always)]
    fn component_mul(self, other: Self) -> Self {
        self.zip_components::<op::Mul>(other)
    }

    /// Componentwise `self / other`.
    #[inline(always)]
    fn component_div(self, other: Self) -> Self {
        self.zip_components::<op::Div>(other)
    }

    /// Componentwise fused `self * b + c`.
    #[inline(always)]
    fn component_mul_add(self, b: Self, c: Self) -> Self {
        self.zip3_components::<op::MulAdd>(b, c)
    }

    /// Componentwise minimum.
    #[inline(always)]
    fn component_min(self, other: Self) -> Self {
        self.zip_components::<op::Min>(other)
    }

    /// Componentwise maximum.
    #[inline(always)]
    fn component_max(self, other: Self) -> Self {
        self.zip_components::<op::Max>(other)
    }

    /// Lanes where every component of `self` is `<=` its match in `other`.
    #[inline(always)]
    fn all_components_le(self, other: Self) -> ComponentMask<Self> {
        self.test_components::<op::Le>(other, <ComponentMask<Self> as GenericMask>::TRUTHY)
    }

    /// Lanes where every component of `self` is `<` its match in `other`.
    #[inline(always)]
    fn all_components_lt(self, other: Self) -> ComponentMask<Self> {
        self.test_components::<op::Lt>(other, <ComponentMask<Self> as GenericMask>::TRUTHY)
    }

    /// Lanes where some component of `self` is `>` its match in `other`.
    #[inline(always)]
    fn any_component_gt(self, other: Self) -> ComponentMask<Self> {
        self.test_components::<op::Gt>(other, <ComponentMask<Self> as GenericMask>::FALSY)
    }

    /// Lanes where some component of `self` is `>=` its match in `other`.
    #[inline(always)]
    fn any_component_ge(self, other: Self) -> ComponentMask<Self> {
        self.test_components::<op::Ge>(other, <ComponentMask<Self> as GenericMask>::FALSY)
    }

    /// Lanes where every component is finite.
    #[inline(always)]
    fn all_components_finite(self) -> ComponentMask<Self> {
        self.test_components::<op::Finite>(self, <ComponentMask<Self> as GenericMask>::TRUTHY)
    }

    /// Lanes where some component is NaN.
    #[inline(always)]
    fn any_component_nan(self) -> ComponentMask<Self> {
        self.test_components::<op::Nan>(self, <ComponentMask<Self> as GenericMask>::FALSY)
    }

    /// The largest component, per lane (NaN handling as [`max`](NumericVector::max)).
    /// Needs `COMPONENTS >= 1`.
    #[inline(always)]
    fn max_component(self) -> Self::Component {
        self.fold_components::<op::Max>(self.component(0))
    }

    /// The smallest component, per lane (NaN handling as [`min`](NumericVector::min)).
    /// Needs `COMPONENTS >= 1`.
    #[inline(always)]
    fn min_component(self) -> Self::Component {
        self.fold_components::<op::Min>(self.component(0))
    }

    /// The sum of the components, per lane, in component order.
    #[inline(always)]
    fn sum_components(self) -> Self::Component {
        // -0 is the exact additive identity: it leaves every sum, including -0, unchanged.
        self.fold_components::<op::Add>(<Self::Component as FloatVector>::NEG_ZERO)
    }
}

// A plain float vector: a bag of one. The provided operations are overridden with the
// plain ones, so a bag of one costs nothing.
impl<R: FloatRegister> ComponentVector for Vector<R> {
    type Component = Self;

    const COMPONENTS: usize = 1;

    #[inline(always)]
    fn component(self, i: usize) -> Self {
        assert!(i == 0, "component index out of range");
        self
    }

    #[inline(always)]
    fn with_component(self, i: usize, value: Self) -> Self {
        assert!(i == 0, "component index out of range");
        value
    }

    #[inline(always)]
    fn splat_components(value: Self) -> Self {
        value
    }

    #[inline(always)]
    fn map_components<F: ComponentMap>(self) -> Self {
        F::map(self)
    }

    #[inline(always)]
    fn zip_components<F: ComponentZip>(self, other: Self) -> Self {
        F::zip(self, other)
    }

    #[inline(always)]
    fn zip3_components<F: ComponentZip3>(self, b: Self, c: Self) -> Self {
        F::zip3(self, b, c)
    }

    #[inline(always)]
    fn fold_components<F: ComponentZip>(self, acc: Self) -> Self {
        F::zip(acc, self)
    }

    #[inline(always)]
    fn test_components<T: ComponentTest>(self, other: Self, acc: ComponentMask<Self>) -> ComponentMask<Self> {
        if const { T::ANY } {
            acc | T::test(self, other)
        } else {
            acc & T::test(self, other)
        }
    }

    #[inline(always)]
    fn all_components_le(self, other: Self) -> ComponentMask<Self> {
        self.cmp_le(other)
    }

    #[inline(always)]
    fn all_components_lt(self, other: Self) -> ComponentMask<Self> {
        self.cmp_lt(other)
    }

    #[inline(always)]
    fn any_component_gt(self, other: Self) -> ComponentMask<Self> {
        self.cmp_gt(other)
    }

    #[inline(always)]
    fn any_component_ge(self, other: Self) -> ComponentMask<Self> {
        self.cmp_ge(other)
    }

    #[inline(always)]
    fn all_components_finite(self) -> ComponentMask<Self> {
        self.is_finite()
    }

    #[inline(always)]
    fn any_component_nan(self) -> ComponentMask<Self> {
        self.is_nan()
    }

    #[inline(always)]
    fn max_component(self) -> Self {
        self
    }

    #[inline(always)]
    fn min_component(self) -> Self {
        self
    }

    #[inline(always)]
    fn sum_components(self) -> Self {
        self
    }
}

// Arrays are bags of their elements' bags, so composite fields like `[V; N]` and
// `[[V; N]; K]` need nothing from the derive.
impl<T: ComponentVector, const N: usize> ComponentVector for [T; N] {
    type Component = T::Component;

    const COMPONENTS: usize = N * T::COMPONENTS;

    #[inline(always)]
    fn component(self, i: usize) -> Self::Component {
        assert!(i < Self::COMPONENTS, "component index out of range");
        self[i / T::COMPONENTS].component(i % T::COMPONENTS)
    }

    #[inline(always)]
    fn with_component(mut self, i: usize, value: Self::Component) -> Self {
        assert!(i < Self::COMPONENTS, "component index out of range");
        let k = i / T::COMPONENTS;
        self[k] = self[k].with_component(i % T::COMPONENTS, value);
        self
    }

    #[inline(always)]
    fn splat_components(value: Self::Component) -> Self {
        [T::splat_components(value); N]
    }

    #[inline(always)]
    fn map_components<F: ComponentMap>(mut self) -> Self {
        let mut i = 0;
        while i < N {
            self[i] = self[i].map_components::<F>();
            i += 1;
        }
        self
    }

    #[inline(always)]
    fn zip_components<F: ComponentZip>(mut self, other: Self) -> Self {
        let mut i = 0;
        while i < N {
            self[i] = self[i].zip_components::<F>(other[i]);
            i += 1;
        }
        self
    }

    #[inline(always)]
    fn zip3_components<F: ComponentZip3>(mut self, b: Self, c: Self) -> Self {
        let mut i = 0;
        while i < N {
            self[i] = self[i].zip3_components::<F>(b[i], c[i]);
            i += 1;
        }
        self
    }

    #[inline(always)]
    fn fold_components<F: ComponentZip>(self, mut acc: Self::Component) -> Self::Component {
        let mut i = 0;
        while i < N {
            acc = self[i].fold_components::<F>(acc);
            i += 1;
        }
        acc
    }

    #[inline(always)]
    fn test_components<T2: ComponentTest>(self, other: Self, mut acc: ComponentMask<Self>) -> ComponentMask<Self> {
        let mut i = 0;
        while i < N {
            acc = self[i].test_components::<T2>(other[i], acc);
            i += 1;
        }
        acc
    }
}
