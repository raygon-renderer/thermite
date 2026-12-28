//! Lets a [`Dual`](thermite_dual::Dual) be the value type of a jet.
//!
//! Enabled by the `dual` feature. With it, `TaylorJet<Dual<V, M>, C>` tracks
//! order `C - 1` in one parameter while carrying a first-order gradient in `M`
//! others, the shape you want for jet-transport ODE integration with
//! parameter sensitivities.
//!
//! # What this tower is and is not
//!
//! It is `order C-1` x `first order in M variables`. It is **not** a route to
//! second-or-higher order in many variables: stacking `Dual` inside `Dual` for
//! that is the exponential blowup this crate exists to avoid, and the packed
//! multivariate alternative was measured and rejected. For pure derivatives along
//! many axes use [`DiagonalJet`](crate::DiagonalJet). For a Hessian, nest `Dual`.
//!
//! # One impl, not two
//!
//! A jet's vector surface needs its value type AND that type's `Element` to be
//! [`JetValue`](crate::JetValue). For `Dual<Vector<R>, M>` the element is
//! `Dual<R::Element, M>`, a _scalar_ dual, which thermite-dual deliberately
//! gives arithmetic only, with no `FloatVector` surface to delegate `sqrt` and
//! `trunc` to.
//!
//! The obvious response, a blanket impl for vector duals plus explicit ones for
//! `Dual<f32, _>` and `Dual<f64, _>`, does not compile: coherence performs no
//! negative reasoning, so it cannot rule out a future
//! `f32: DualFloatVector` and calls the impls conflicting.
//!
//! Bounding on `JetValue` instead fixes it. `JetValue` is already implemented
//! for `f32`, `f64` and every `Vector<R>`, and it names exactly the two
//! operations the chain rule needs, so a single impl covers both layers of the
//! tower.

use thermite_dual::{Dual, DualValue};

use crate::JetValue;

#[thermite::no_panic_all]
impl<V: DualValue + JetValue, const M: usize> JetValue for Dual<V, M> {
    const VAL_ZERO: Self = Self::ZERO;
    const VAL_ONE: Self = Self::ONE;

    // `V` implements both `DualValue` and `JetValue`, and they share the names
    // `VAL_ZERO`, `VAL_ONE` and `val_trunc`, so every use below has to name the
    // trait explicitly.
    #[inline(always)]
    fn val_sqrt(self) -> Self {
        let s = <V as JetValue>::val_sqrt(self.re);
        // d/dx sqrt(x) = 1 / (2 sqrt(x))
        self.chain(s, <V as JetValue>::VAL_ONE / (s + s))
    }

    #[inline(always)]
    fn val_trunc(self) -> Self {
        // Piecewise constant: the derivative is zero wherever it exists.
        Self::constant(<V as JetValue>::val_trunc(self.re))
    }
}
