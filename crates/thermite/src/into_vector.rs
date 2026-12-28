//! [`IntoVector`]: values that supply the lanes of a vector type.
//!
//! State and evaluation are separate axes. A type that holds parameters (a curve, a
//! filter, a window, an easing) can be generic over how each parameter is _stored_,
//! while its evaluation code only ever asks for lanes of the type it computes in:
//!
//! - **uniform** storage, a scalar element, is one value shared by every lane and is
//!   broadcast;
//! - **varying** storage, a vector, carries one value per lane and passes through.
//!
//! The same call lifts into composites built on a vector: a uniform or varying value
//! becomes the constant (every derivative zero) [`TaylorJet`], `Dual`, ... of it, through
//! [`PrimalProjection::from_primal`]. So one parameter struct serves plain evaluation and
//! automatic differentiation alike.
//!
//! ```
//! use thermite::prelude::*;
//!
//! type V = Vector<f64>;
//!
//! let a: V = 0.5f64.into_vector(); // uniform: broadcast
//! let b: V = a.into_vector(); // varying: pass through
//! assert_eq!(a.extract::<0>(), b.extract::<0>());
//! ```
//!
//! [`TaylorJet`]: https://docs.rs/thermite-jet

use crate::math::PrimalProjection;
use crate::vector::{FloatVector, GenericVector};

/// A value that can supply the lanes of `T`: uniform storage (a scalar element)
/// broadcasts, varying storage (a vector) passes through. For float targets `T` may be
/// a plain vector or any composite whose [`PrimalProjection::Primal`] is that vector.
///
/// [`IS_VECTOR`](Self::IS_VECTOR) is known at compile time, so code that needs every
/// lane to hold the same value (a gather from one table, a per-segment loop, one
/// integral spread across the lanes) can branch on it with `if const`.
pub trait IntoVector<T>: Copy {
    /// Whether this is vector storage, which may hold a different value in each lane.
    /// `false` for scalars, which broadcast.
    const IS_VECTOR: bool;

    /// The lanes of `T` this value stands for.
    fn into_vector(self) -> T;
}

/// For any type T whose PrimalProjection is a vector of element $e,
/// we can construct that from that element via splatting and upcasting
/// via from_primal. This includes all Vector<R>s and Composite types
macro_rules! impl_from_element {
    ($($e:ty),*) => {$(
        #[thermite_macros::no_panic_all(crate)]
        impl<T> IntoVector<T> for $e
        where
            T: PrimalProjection<Primal: GenericVector<Element = $e>>,
        {
            const IS_VECTOR: bool = false;

            #[inline(always)]
            fn into_vector(self) -> T {
                T::from_primal(<T::Primal as GenericVector>::splat(self))
            }
        }
    )*};
}

impl_from_element!(f32, f64, u8, u16, u32, u64, i8, i16, i32, i64);

/// Varying: a vector supplies its own lanes, and those of anything built on it
/// (its constant `TaylorJet`, `Dual`, ...).
#[thermite_macros::no_panic_all(crate)]
impl<R: crate::register::Register, T> IntoVector<T> for crate::Vector<R>
where
    crate::Vector<R>: GenericVector,
    T: PrimalProjection<Primal = crate::Vector<R>>,
{
    const IS_VECTOR: bool = true;

    #[inline(always)]
    fn into_vector(self) -> T {
        T::from_primal(self)
    }
}

/// A parameter struct rebuilt with every stored value promoted into `T` through `T`'s primal
/// `P`: each stored `s` becomes `T::from_primal(s.into_vector())`, a constant of `T`. Derived
/// fields are promoted as stored, not recomputed, so the promoted struct holds the same values.
///
/// This lets code written over `S: IntoVector<V>` run on `T` (a `TaylorJet<V, C>`, say) with
/// only that bound: the promoted storage is `T` itself, which converts into `T` component-wise.
/// `#[derive(Promote)]` writes the impl for a struct generic over its storage.
///
/// The promoted storage's [`IntoVector::IS_VECTOR`] is `T`'s, true for any vector `P`, even
/// where the original storage was a uniform scalar: code that branches on it (integrals spread
/// across the lanes) should take the original struct.
pub trait Promote<P> {
    /// This struct with its storage replaced by `T`.
    type Promoted<T>;

    fn promote<T: PrimalProjection<Primal = P>>(&self) -> Self::Promoted<T>;
}

/// One stored value promoted into `T`: `promote_value::<T>(s)`.
#[inline(always)]
#[crate::no_panic]
pub fn promote_value<T: PrimalProjection>(s: impl IntoVector<T::Primal>) -> T {
    T::from_primal(s.into_vector())
}

/// Each element of `a` promoted into `T`.
#[inline(always)]
#[crate::no_panic]
pub fn promote_array<T: PrimalProjection + Copy, S: IntoVector<T::Primal>, const K: usize>(a: &[S; K]) -> [T; K] {
    const { assert!(K >= 1, "promote_array needs at least one element") };
    let mut out = [promote_value::<T>(a[0]); K];
    let mut k = 1;
    while k < K {
        out[k] = promote_value(a[k]);
        k += 1;
    }
    out
}
