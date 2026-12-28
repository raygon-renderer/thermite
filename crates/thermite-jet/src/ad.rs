//! Multivariate automatic differentiation by nesting jets.
//!
//! [`AutoDiffJet`] is the jet counterpart of `thermite_dual::AutoDiff`: it
//! seeds a function's arguments as independent variables and evaluates it. The
//! difference is what you get back. `AutoDiff` gives first derivatives, and this
//! gives the **full multivariate Taylor expansion, mixed partials included**,
//! to whatever order the jets carry.
//!
//! ```
//! use thermite_jet::ad::{AutoDiffJet, Expansion, Jet3};
//!
//! // Three variables, 4 coefficients each => order 3 in every direction.
//! let r: Expansion<Jet3<f64, 4>, 3> =
//!     (|x, y, z| x * x * y * z).ad_jet([1.5, 2.0, 5.0]);
//!
//! assert_eq!(r.value(), 1.5 * 1.5 * 2.0 * 5.0);
//! assert_eq!(r.partial([1, 0, 0]), 2.0 * 1.5 * 2.0 * 5.0); // df/dx
//! assert_eq!(r.partial([2, 1, 0]), 2.0 * 5.0);             // d3f/dx2 dy
//! assert_eq!(r.partial([3, 0, 0]), 0.0);                   // past the degree
//! ```
//!
//! # How it works
//!
//! One level of nesting is one variable. `TaylorJet<TaylorJet<V, C>, C>` is a
//! `C x C` grid of coefficients, `TaylorJet<TaylorJet<TaylorJet<V, C>, C>, C>`
//! is a `C x C x C` cube, and so on. The derivative table is a hypercube
//! whose dimensions come from the const parameters.
//!
//! [`NestedJet`] recurses on the TYPE rather than on a const parameter, so
//! [`VARS`](NestedJet::VARS) is an associated-const expression (`V::VARS + 1`)
//! rather than const arithmetic that stable Rust would reject. Seeding and
//! extraction are therefore fully generic. Only [`AutoDiffJet`] itself is
//! stamped per arity, because it has to name that many function parameters.
//!
//! # Cost
//!
//! Storage is `C^N` (the tensor product, not the simplex), so this is
//! exponential in the VARIABLE COUNT, exactly as nesting `Dual` is exponential
//! in the ORDER. The two cross over at `N == K`:
//!
//! | | 2 vars, order 4 | 3 vars, order 3 | 4 vars, order 2 |
//! |---|---|---|---|
//! | nested jets | **25** | 64 | 81 |
//! | nested duals | 81 | 64 | **25** |
//!
//! So reach for this when the order exceeds the variable count, and for nested
//! `Dual` when it does not. Two or three variables is the honest envelope.
//! Four is supported because the arity is cheap to stamp, not because `C^4` is
//! a good idea at any real `C`.
//!
//! # What is not here
//!
//! [`DiagonalJet`](crate::DiagonalJet) deliberately does not implement
//! [`NestedJet`]. It contributes `N` variables at one level rather than one,
//! so it does not fit the one-level-one-variable model this module is built
//! on, and mixing the two would make [`VARS`](NestedJet::VARS) ambiguous.

use thermite::prelude::*;

use crate::{JetValue, TaylorJet};

/// Nesting aliases, so a result type can be written without spelling out the
/// tower. `JetN<V, C>` is `N` variables with `C` coefficients each, hence
/// order `C - 1` in every direction.
pub type Jet1<V, const C: usize> = TaylorJet<V, C>;
/// Two variables. See [`Jet1`].
pub type Jet2<V, const C: usize> = TaylorJet<Jet1<V, C>, C>;
/// Three variables. See [`Jet1`].
pub type Jet3<V, const C: usize> = TaylorJet<Jet2<V, C>, C>;
/// Four variables. See [`Jet1`].
pub type Jet4<V, const C: usize> = TaylorJet<Jet3<V, C>, C>;

/// A multivariate Taylor expansion in `N` variables: the result of
/// [`AutoDiffJet::ad_jet`].
///
/// Wraps the nested jet so the derivative table can be read by multi-index
/// instead of by chained `coefficient` calls. The index array is fixed at `N`,
/// so indexing with the wrong number of variables will not compile.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Expansion<J, const N: usize> {
    jet: J,
}

/// `N` nested [`TaylorJet`]s: an `N`-variable Taylor expansion.
///
/// Recursion happens on the type, so no per-depth stamping is needed. The base
/// case is the underlying value type (a scalar or a Thermite vector), which has
/// [`VARS`](Self::VARS) `== 0`.
pub trait NestedJet: JetValue {
    /// Number of independent variables, i.e. how deep the nesting goes.
    const VARS: usize;

    /// The innermost value type, once every jet layer is peeled off.
    type Base: JetValue;

    /// The normalized coefficient at multi-index `idx`, which is
    /// `d^|idx| f / dx_0^idx[0] ... ` divided by the product of `idx[i]!`.
    ///
    /// # Panics
    /// If `idx` is shorter than [`VARS`](Self::VARS), or any index is out of
    /// range for its level.
    fn nested_coefficient(&self, idx: &[usize]) -> Self::Base;

    /// A constant: this value at every level, no variable seeded.
    fn nested_constant(v: Self::Base) -> Self;

    /// Seeds variable `var` (0 is the outermost level) as the independent
    /// variable, holding every other level constant.
    ///
    /// A `var` at or past [`VARS`](Self::VARS) seeds nothing, yielding a
    /// constant, the same convention as differentiating by a variable the
    /// expression does not contain.
    fn nested_variable(v: Self::Base, var: usize) -> Self;

    /// `n` as a [`Base`](Self::Base) value, for scaling a normalized
    /// coefficient back up by `k!`.
    fn base_from_count(n: u64) -> Self::Base;
}

/// Seeds a function's `N` arguments as independent jet variables and evaluates
/// it, returning the full multivariate expansion.
///
/// Implemented for `FnOnce` of 1 to 4 arguments. The jet type is not inferable
/// from the inputs alone (nothing in `[V; N]` says how many coefficients you
/// want), so annotate the result, which is what the [`Jet1`]..[`Jet4`] aliases
/// are for:
///
/// ```
/// use thermite_jet::ad::{AutoDiffJet, Expansion, Jet2};
///
/// let r: Expansion<Jet2<f64, 3>, 2> = (|x, y| x * y).ad_jet([3.0, 4.0]);
/// assert_eq!(r.partial([1, 1]), 1.0); // d2f/dx dy
/// ```
pub trait AutoDiffJet<J: NestedJet, const N: usize>: Sized {
    /// The wrapped expansion this returns.
    type Output;

    /// Seed each input as an independent variable and evaluate.
    fn ad_jet(self, inputs: [J::Base; N]) -> Self::Output;
}

/// Base-case impls: a value type carries no variables and IS its own base.
macro_rules! impl_nested_base {
    ($($t:ty => |$n:ident| $from:expr),* $(,)?) => {$(
        #[thermite::no_panic_all]
        impl NestedJet for $t {
            const VARS: usize = 0;
            type Base = Self;

            #[inline(always)]
            fn nested_coefficient(&self, _idx: &[usize]) -> Self {
                *self
            }

            #[inline(always)]
            fn nested_constant(v: Self) -> Self {
                v
            }

            #[inline(always)]
            fn nested_variable(v: Self, _var: usize) -> Self {
                v
            }

            #[inline(always)]
            fn base_from_count($n: u64) -> Self {
                $from
            }
        }
    )*};
}

impl_nested_base! {
    f32 => |n| n as f32,
    f64 => |n| n as f64,
}

#[thermite::no_panic_all]
impl<R: thermite::register::FloatRegister> NestedJet for Vector<R> {
    const VARS: usize = 0;
    type Base = Self;

    #[inline(always)]
    fn nested_coefficient(&self, _idx: &[usize]) -> Self {
        *self
    }

    #[inline(always)]
    fn nested_constant(v: Self) -> Self {
        v
    }

    #[inline(always)]
    fn nested_variable(v: Self, _var: usize) -> Self {
        v
    }

    #[inline(always)]
    fn base_from_count(n: u64) -> Self {
        Self::splat(<R::Element as thermite::register::FloatElement>::from_int(
            n as thermite::LargeInt,
        ))
    }
}

#[thermite::no_panic_all]
impl<V: NestedJet, const C: usize> NestedJet for TaylorJet<V, C> {
    const VARS: usize = V::VARS + 1;
    type Base = V::Base;

    #[inline(always)]
    #[may_panic]
    fn nested_coefficient(&self, idx: &[usize]) -> Self::Base {
        self.c[idx[0]].nested_coefficient(&idx[1..])
    }

    #[inline(always)]
    fn nested_constant(v: Self::Base) -> Self {
        TaylorJet::constant(V::nested_constant(v))
    }

    #[inline(always)]
    fn nested_variable(v: Self::Base, var: usize) -> Self {
        if var == 0 {
            // This level's `c[1]` becomes the nested ONE, so this level, and
            // only this level, carries the seed.
            TaylorJet::variable(V::nested_constant(v))
        } else {
            TaylorJet::constant(V::nested_variable(v, var - 1))
        }
    }

    #[inline(always)]
    fn base_from_count(n: u64) -> Self::Base {
        V::base_from_count(n)
    }
}

#[thermite::no_panic_all]
impl<J: NestedJet, const N: usize> Expansion<J, N> {
    /// Wraps an already-evaluated nested jet.
    #[inline(always)]
    pub const fn from_jet(jet: J) -> Self {
        Self { jet }
    }

    /// The underlying nested jet.
    #[inline(always)]
    pub const fn jet(&self) -> &J {
        &self.jet
    }

    /// Consumes the wrapper, returning the nested jet.
    #[inline(always)]
    pub fn into_jet(self) -> J {
        self.jet
    }

    /// The value at the expansion point.
    #[inline(always)]
    pub fn value(&self) -> J::Base {
        self.jet.nested_coefficient(&[0; N])
    }

    /// The **normalized** coefficient at `idx`, i.e. the mixed partial divided
    /// by the product of `idx[i]!`.
    ///
    /// This is the form the arithmetic actually stores. Prefer it when feeding
    /// the number back into series work, and [`partial`](Self::partial) when
    /// you want a derivative.
    ///
    /// # Panics
    /// If any `idx[i]` is out of range for its level.
    #[inline(always)]
    #[may_panic]
    pub fn coefficient(&self, idx: [usize; N]) -> J::Base {
        self.jet.nested_coefficient(&idx)
    }

    /// The raw mixed partial `d^|idx| f / dx_0^idx[0] dx_1^idx[1] ...`.
    ///
    /// `idx[i]` is how many times to differentiate by variable `i`, so
    /// `[2, 1, 0]` reads "twice by the first, once by the second, not at all by
    /// the third".
    ///
    /// # Panics
    /// If any `idx[i]` is out of range for its level.
    #[inline(always)]
    #[may_panic]
    pub fn partial(&self, idx: [usize; N]) -> J::Base {
        let mut out = self.jet.nested_coefficient(&idx);

        // The factorials go in as groups of whole factors, each group small enough to be
        // exact in every float type, so neither the integer nor its conversion can overflow.
        let mut scale = 1u64;
        let mut i = 0;
        while i < N {
            let mut k = 2;
            while k <= idx[i] {
                match grouped_scale(scale, k as u64) {
                    Some(s) => scale = s,
                    None => {
                        out = out * J::base_from_count(scale);
                        scale = k as u64;
                    }
                }
                k += 1;
            }
            i += 1;
        }
        out * J::base_from_count(scale)
    }

    /// Every first derivative, `[df/dx_0, ..., df/dx_{N-1}]`.
    ///
    /// # Panics
    /// If the jets are of order zero (`C == 1`), which carry no derivatives.
    #[may_panic]
    #[inline(always)]
    pub fn gradient(&self) -> [J::Base; N] {
        let mut out = [self.value(); N];
        let mut v = 0;
        while v < N {
            let mut idx = [0usize; N];
            idx[v] = 1;
            out[v] = self.jet.nested_coefficient(&idx);
            v += 1;
        }
        out
    }
}

/// `scale * k`, or `None` where it passes `2^24`, the largest count every float type holds
/// exactly.
#[inline(always)]
#[thermite::no_panic]
fn grouped_scale(scale: u64, k: u64) -> Option<u64> {
    match scale.checked_mul(k) {
        Some(s) if s <= 1 << 24 => Some(s),
        _ => None,
    }
}

/// Expands to its trailing tokens, discarding the leading index. Lets a
/// repetition over argument indices emit one fixed type fragment per argument.
macro_rules! ad_subst {
    ($idx:tt, $($keep:tt)*) => { $($keep)* };
}

macro_rules! impl_autodiff_jet {
    ($($n:literal; $($idx:tt),+);* $(;)?) => {$(
        // `J` has to appear in the trait reference, not merely in the where
        // clause: a type parameter used only as an Fn ARGUMENT is not
        // constrained by the impl (E0207), unlike one used only as its return.
        impl<F, J> AutoDiffJet<J, $n> for F
        where
            J: NestedJet,
            F: FnOnce($( ad_subst!($idx, J) ),+) -> J,
        {
            type Output = Expansion<J, $n>;

            #[inline(always)]
            fn ad_jet(self, inputs: [J::Base; $n]) -> Self::Output {
                const {
                    assert!(
                        J::VARS == $n,
                        "the jet's nesting depth must equal the argument count",
                    );
                }
                Expansion::from_jet(self(
                    $( J::nested_variable(inputs[$idx], $idx) ),+
                ))
            }
        }
    )*};
}

impl_autodiff_jet! {
    1; 0;
    2; 0, 1;
    3; 0, 1, 2;
    4; 0, 1, 2, 3;
}
