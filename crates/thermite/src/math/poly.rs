//! Coefficient sources for [`poly`](crate::math::CoreMath::poly) and
//! [`poly_rev`](crate::math::CoreMath::poly_rev).
//!
//! One polynomial method serves every coefficient spelling, and the argument's type says where
//! the coefficients live:
//!
//! | Argument | Coefficients | Length |
//! |---|---|---|
//! | `&[E; N]` | elements, shared by every lane | const |
//! | `&[E]` | elements, shared by every lane | runtime |
//! | [`PerLane`]`(&[V; N])`, `PerLane(&[V])` | vectors, one polynomial per lane | const / runtime |
//! | [`Primal`]`(&[V::Primal; N])`, `Primal(&[V::Primal])`, `Primal(&GenericArray<V::Primal, N>)` | primal values, augmented fields left out | const / runtime / typenum |
//!
//! Prefer a const length where the length is known: it unrolls, and real vectors take the
//! Estrin lowering at a constant degree.

use generic_array::{ArrayLength, GenericArray, typenum::Unsigned};

use crate::math::policy::Policy;
use crate::math::specialized::SpecializedCoreMath;
use crate::vector::{FloatVector, NumVector};

/// Where a polynomial reads its coefficients from.
///
/// Implemented for element arrays and slices directly, and for vector and primal tables
/// through the [`PerLane`] and [`Primal`] wrappers. Every evaluator is written once over
/// this trait, so the element forms lower exactly as a hand-written `V::splat(c[i])` would,
/// and a source that needs a cheaper Horner step (primal coefficients) says so in
/// [`mul_add_coeff_unchecked`](PolyCoeffs::mul_add_coeff_unchecked).
///
/// A caller can implement it for its own source, e.g. coefficients generated on the fly.
///
/// The methods carry `coeff` in their names because the trait is implemented for bare
/// arrays and slices: a plain `len` or `get_unchecked` would shadow the slice methods of
/// the same name on every `&[T; N]` wherever this trait is in scope.
#[thermite_macros::no_panic_all(crate)]
pub trait PolyCoeffs<V: FloatVector>: Copy {
    /// The length when the source carries it in its type, `0` for a runtime length.
    ///
    /// Evaluators branch on it with `if const`, so a known length never pays for an
    /// empty check. A const-length source must return exactly this from
    /// [`coeff_count`](PolyCoeffs::coeff_count).
    const LEN: usize;

    /// The number of coefficients.
    fn coeff_count(self) -> usize;

    /// Coefficient `i`, constant term first, as a full `V`.
    ///
    /// # Safety
    /// `i < self.coeff_count()`.
    unsafe fn coeff_unchecked(self, i: usize) -> V;

    /// One Horner step against coefficient `i`: `acc * x + c_i`.
    ///
    /// The default lifts the coefficient through [`coeff_unchecked`](PolyCoeffs::coeff_unchecked).
    /// Override it when the coefficient is cheaper to add than to lift, as [`Primal`] does.
    ///
    /// # Safety
    /// `i < self.coeff_count()`.
    #[inline(always)]
    unsafe fn mul_add_coeff_unchecked<P: Policy>(self, acc: V, x: V, i: usize) -> V {
        acc.mul_adde(x, unsafe { self.coeff_unchecked(i) })
    }

    /// The Estrin-style ILP lowering of `fast_polynomial`, leading-term-first when `REV`.
    ///
    /// A method so that const-generic arrays can override it with `poly_f_n::<N>`. That
    /// pins fast_polynomial's own `LENGTH`, whose `n == LENGTH` hint folds its 16-arm
    /// length match inside the callee, without relying on the caller to
    /// constant-propagate `n`. `LEN` cannot be passed as a const generic on stable, so the
    /// evaluator could not make that call itself. The default is `poly_f` at the runtime
    /// length.
    #[doc(hidden)]
    #[inline(always)]
    fn poly_f<const REV: bool>(self, x: V) -> V {
        let n = self.coeff_count();

        // NumVector provides the num_traits::MulAdd implementation fast_polynomial needs.
        let res = fast_polynomial::poly_f(NumVector(x), n, |i| unsafe {
            NumVector(self.coeff_unchecked(if REV { n - 1 - i } else { i }))
        });

        res.0
    }
}

/// Vector coefficients, one polynomial per lane.
///
/// For coefficients that differ per lane, such as a spline whose lanes sit in different
/// segments, or a table gathered by index. On a composite the coefficients are full
/// composites too, so a `Dual` coefficient carries its own derivatives.
#[derive(Clone, Copy)]
pub struct PerLane<T>(pub T);

/// Coefficients in [`Primal`](crate::math::PrimalProjection::Primal) form.
///
/// The augmented fields of a constant (a `Dual`'s derivatives, a `Complex`'s imaginary
/// part) are identically zero, so carrying coefficients in `Self` stores those zeros and
/// then adds them at every Horner step. Neither the storage nor the addition can be
/// optimized away: `x + 0.0` is not `x` when `x` is `-0.0`, so the adds survive to run
/// time. Primal coefficients remove both: the table shrinks by the augmentation factor
/// (4x for `Dual<V, 3>`, 2x for `Complex`), and each step adds to the primal component
/// alone, through [`SpecializedCoreMath::mul_add_primal`].
///
/// For a type that is its own primal this is exactly [`PerLane`].
///
/// The [`GenericArray`] form exists so a table can be supplied by a type that knows its
/// length only as an associated type.
#[derive(Clone, Copy)]
pub struct Primal<T>(pub T);

#[thermite_macros::no_panic_all(crate)]
impl<E: Copy, V: FloatVector<Element = E>, const N: usize> PolyCoeffs<V> for &[E; N] {
    const LEN: usize = N;

    #[inline(always)]
    fn coeff_count(self) -> usize {
        N
    }

    #[inline(always)]
    unsafe fn coeff_unchecked(self, i: usize) -> V {
        V::splat(unsafe { *<[E]>::get_unchecked(self, i) })
    }

    #[inline(always)]
    fn poly_f<const REV: bool>(self, x: V) -> V {
        let res = fast_polynomial::poly_f_n::<_, _, N>(NumVector(x), |i| unsafe {
            NumVector(V::splat(*<[E]>::get_unchecked(self, if REV { N - 1 - i } else { i })))
        });

        res.0
    }
}

#[thermite_macros::no_panic_all(crate)]
impl<E: Copy, V: FloatVector<Element = E>> PolyCoeffs<V> for &[E] {
    const LEN: usize = 0;

    #[inline(always)]
    fn coeff_count(self) -> usize {
        <[E]>::len(self)
    }

    #[inline(always)]
    unsafe fn coeff_unchecked(self, i: usize) -> V {
        V::splat(unsafe { *<[E]>::get_unchecked(self, i) })
    }
}

#[thermite_macros::no_panic_all(crate)]
impl<V: FloatVector, const N: usize> PolyCoeffs<V> for PerLane<&[V; N]> {
    const LEN: usize = N;

    #[inline(always)]
    fn coeff_count(self) -> usize {
        N
    }

    #[inline(always)]
    unsafe fn coeff_unchecked(self, i: usize) -> V {
        unsafe { *<[_]>::get_unchecked(self.0, i) }
    }

    #[inline(always)]
    fn poly_f<const REV: bool>(self, x: V) -> V {
        let res = fast_polynomial::poly_f_n::<_, _, N>(NumVector(x), |i| unsafe {
            NumVector(*<[_]>::get_unchecked(self.0, if REV { N - 1 - i } else { i }))
        });

        res.0
    }
}

#[thermite_macros::no_panic_all(crate)]
impl<V: FloatVector> PolyCoeffs<V> for PerLane<&[V]> {
    const LEN: usize = 0;

    #[inline(always)]
    fn coeff_count(self) -> usize {
        self.0.len()
    }

    #[inline(always)]
    unsafe fn coeff_unchecked(self, i: usize) -> V {
        unsafe { *<[_]>::get_unchecked(self.0, i) }
    }
}

#[thermite_macros::no_panic_all(crate)]
impl<E, V, const N: usize> PolyCoeffs<V> for Primal<&[V::Primal; N]>
where
    V: FloatVector<Element = E> + SpecializedCoreMath<E>,
{
    const LEN: usize = N;

    #[inline(always)]
    fn coeff_count(self) -> usize {
        N
    }

    #[inline(always)]
    unsafe fn coeff_unchecked(self, i: usize) -> V {
        V::from_primal(unsafe { *<[_]>::get_unchecked(self.0, i) })
    }

    #[inline(always)]
    unsafe fn mul_add_coeff_unchecked<P: Policy>(self, acc: V, x: V, i: usize) -> V {
        acc.mul_add_primal::<P>(x, unsafe { *<[_]>::get_unchecked(self.0, i) })
    }

    #[inline(always)]
    fn poly_f<const REV: bool>(self, x: V) -> V {
        let res = fast_polynomial::poly_f_n::<_, _, N>(NumVector(x), |i| unsafe {
            NumVector(V::from_primal(*<[_]>::get_unchecked(
                self.0,
                if REV { N - 1 - i } else { i },
            )))
        });

        res.0
    }
}

#[thermite_macros::no_panic_all(crate)]
impl<E, V> PolyCoeffs<V> for Primal<&[V::Primal]>
where
    V: FloatVector<Element = E> + SpecializedCoreMath<E>,
{
    const LEN: usize = 0;

    #[inline(always)]
    fn coeff_count(self) -> usize {
        self.0.len()
    }

    #[inline(always)]
    unsafe fn coeff_unchecked(self, i: usize) -> V {
        V::from_primal(unsafe { *<[_]>::get_unchecked(self.0, i) })
    }

    #[inline(always)]
    unsafe fn mul_add_coeff_unchecked<P: Policy>(self, acc: V, x: V, i: usize) -> V {
        acc.mul_add_primal::<P>(x, unsafe { *<[_]>::get_unchecked(self.0, i) })
    }
}

/// A typenum length cannot reach `poly_f_n`, so this takes the default `poly_f`, which
/// folds through constant propagation of `N::USIZE` (checked byte-identical at N=13 on
/// AVX2 by `probes/poly_primal_probe`).
#[thermite_macros::no_panic_all(crate)]
impl<E, V, N: ArrayLength> PolyCoeffs<V> for Primal<&GenericArray<V::Primal, N>>
where
    V: FloatVector<Element = E> + SpecializedCoreMath<E>,
{
    const LEN: usize = N::USIZE;

    #[inline(always)]
    fn coeff_count(self) -> usize {
        N::USIZE
    }

    #[inline(always)]
    unsafe fn coeff_unchecked(self, i: usize) -> V {
        V::from_primal(unsafe { *<[_]>::get_unchecked(self.0, i) })
    }

    #[inline(always)]
    unsafe fn mul_add_coeff_unchecked<P: Policy>(self, acc: V, x: V, i: usize) -> V {
        acc.mul_add_primal::<P>(x, unsafe { *<[_]>::get_unchecked(self.0, i) })
    }
}
