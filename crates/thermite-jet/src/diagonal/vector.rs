//! Element and vector-trait integration for [`DiagonalJet`].
//!
//! - `DiagonalJet<E, K, N>` (where `E` is a scalar float element) implements
//!   [`Element`]/[`SignedElement`]/[`FloatElement`], so it can be the element
//!   type of a jet vector.
//! - `DiagonalJet<V, K, N>` (where `V` is a real [`FloatVector`]) implements the
//!   full [`GenericVector`] -> [`FloatVector`] stack, with
//!   `Element = DiagonalJet<V::Element, K, N>` and the same mask/lanes as `V`.
//!
//! A kernel written once over `V: FloatVector` therefore runs at
//! `DiagonalJet<Vector<R>, K, N>` and hands back the pure derivatives
//! `d^k f / dx_i^k` for every axis `i`, to order `K`, with no change.
//!
//! ## Column-wise, always
//!
//! Every operation here is [`TaylorJet`](crate::TaylorJet)'s operation applied
//! independently to each column `[value, deriv[0][i], ..., deriv[K-1][i]]`, with
//! the shared primal computed once. That is exact for what the type stores,
//! because single-variable Leibniz never reaches across variables.
//!
//! ## What is _not_ componentwise
//!
//! - `sqrt` / `rcp` / `rsqrt` run the exact per-column recurrences from the
//!   parent module, never a chain rule. Consequently
//!   [`HAS_APPROX_RCP`](FloatVector::HAS_APPROX_RCP) and
//!   [`HAS_APPROX_RSQRT`](FloatVector::HAS_APPROX_RSQRT) are `false`.
//! - `floor`/`ceil`/`round`/`trunc`/`signum`/`signed_zero` are piecewise
//!   constant, so they collapse the whole table to a constant jet.
//! - `fract` has derivative 1, so the derivative table passes through.
//! - `min`/`max`/`clamp`/`select` move whole jets, keyed on the primal.
//!
//! ## Compile-time splats
//!
//! Building a jet vector from a _compile-time constant_ element splats the
//! primal and zeroes the derivative table, i.e. it treats a compile-time
//! constant as having zero derivative, which is correct for every constant the
//! library produces. The runtime [`splat`](GenericVector::splat) and
//! [`new`](GenericVector::new) constructors preserve every coefficient.

use core::marker::PhantomData;
use core::ops::{Add, Div, Mul, Rem, RemAssign, Sub};

use thermite::Swizzle;
use thermite::element::{Element, FloatElement, SignedElement};
use thermite::generic_array::{GenericArray, IntoArrayLength, typenum::Const};
use thermite::mask::{GenericMask, GenericSelectable};
use thermite::math::algorithms::reduce_in_place;
use thermite::register::SwizzleIndices;
use thermite::tribool::Tribool;
use thermite::vector::ops::{AddSubExt, AddSubExtMasked, MulAddAssignExt, MulAddExt, NegMasked, Square, SquareMasked};
use thermite::vector::{NewConst, NewVector, SplatConst, SplatVector, VectorValue, const_new, const_splat};
use thermite::{LargeInt, prelude::*};

use crate::common::sort_lanes_scalar;
use crate::{DiagonalJet, JetFloatVector, JetValue};

macro_rules! impl_float_consts {
    ($($name:ident),* $(,)?) => {
        impl<V: JetValue + thermite::math::FloatConsts, const K: usize, const N: usize> thermite::math::FloatConsts
            for DiagonalJet<V, K, N>
        {
            $(const $name: Self = Self::constant(<V as thermite::math::FloatConsts>::$name);)*
        }
    };
}

/// Marker type splatting a compile-time integer constant as
/// `DiagonalJet<E, K, N>` (with a zero derivative table).
pub struct DiagJetIntConst<E, const K: usize, const N: usize, const VAL: LargeInt>(PhantomData<E>);

/// Marker type splatting a compile-time rational constant `N/D` as
/// `DiagonalJet<E, K, N>` (with a zero derivative table).
pub struct DiagJetRatioConst<E, const K: usize, const N: usize, const NUM: LargeInt, const DEN: LargeInt>(
    PhantomData<E>,
);

// =====================================================================================
// Compile-time splat / new machinery (primal correct, derivative table zeroed)
// =====================================================================================

/// `SplatConst<V::Element>` carrier extracting the primal of a jet element constant.
struct DiagPrimalSplat<E, V, const K: usize, const N: usize>(PhantomData<(E, V)>);

/// `NewConst<V::Element, Lanes>` carrier extracting the per-lane primals of a jet element array.
struct DiagPrimalNew<T, V, const K: usize, const N: usize>(PhantomData<(T, V)>);

/// `VectorValue` implementor for per-lane (`new`) construction of jet vectors.
pub struct DiagJetNewImpl;

// =====================================================================================
// Missing algebra required by the vector traits (Rem, FMA family, Square, Sum/Product)
// =====================================================================================

// `x % y = x - trunc(x/y) * y`. Treating the integer quotient `k = trunc(x/y)`
// as locally constant gives the correct one-sided derivatives away from the
// jump points, so every slot takes the same affine combination.
#[thermite::no_panic_all]
impl<V: JetValue, const K: usize, const N: usize> Rem for DiagonalJet<V, K, N> {
    type Output = Self;

    #[inline(always)]
    fn rem(self, rhs: Self) -> Self {
        let q = (self.value / rhs.value).val_trunc();

        let mut out = self;
        out.value = q.nmul_adde(rhs.value, self.value);
        let mut k = 0;
        while k < K {
            let mut i = 0;
            while i < N {
                out.deriv[k][i] = q.nmul_adde(rhs.deriv[k][i], self.deriv[k][i]);
                i += 1;
            }
            k += 1;
        }
        out
    }
}

// The jet product is a per-column truncated convolution:
//
//     (self*a)_{k,i} = sum_{j<=k} self_{j,i} a_{k-j,i}
//
// so `self*a + b` looks like it needs a separate add. It does not: seeding the
// per-slot accumulator with `b_{k,i}` folds the addend into the convolution's
// first FMA instead of paying an extra rounded add per coefficient.
//
// The payoff is exact where it matters most. At k = 0 the sum has a single term,
// so the whole operation collapses to ONE fused multiply-add on the inner value
// type: the primal of `jet.mul_add(a, b)` is bit-identical to
// `jet.value().mul_add(a.value(), b.value())`. Higher coefficients still round
// once per product, but every one of those products is itself a true FMA.
//
// `HAS_NATIVE_FMA` therefore forwards the inner type's flag, exactly as
// `TaylorJet` does.
macro_rules! diag_fma {
    ($($name:ident => $neg_b:literal, $prod:ident);* $(;)?) => {
        $(
            #[inline(always)]
            #[thermite::no_panic]
            fn $name(self, a: Self, b: Self) -> Self {
                let mut out = Self::ZERO;

                // k = 0: one term, so this is a genuine single fused multiply-add.
                out.value = if $neg_b {
                    self.value.$prod(a.value, -b.value)
                } else {
                    self.value.$prod(a.value, b.value)
                };

                // Column-major with a register accumulator per column, same
                // reasoning as the `Mul` impl in `diagonal/mod.rs`.
                let mut i = 0;
                while i < N {
                    let mut k = 1;
                    while k <= K {
                        let bk = b.deriv[k - 1][i];
                        let mut acc = if $neg_b { -bk } else { bk };
                        let mut j = 0;
                        while j <= k {
                            acc = self.coefficient(j, i).$prod(a.coefficient(k - j, i), acc);
                            j += 1;
                        }
                        out.deriv[k - 1][i] = acc;
                        k += 1;
                    }
                    i += 1;
                }
                out
            }
        )*
    };
}

#[thermite::no_panic_all]
impl<V: JetValue, const K: usize, const N: usize> RemAssign for DiagonalJet<V, K, N> {
    #[inline(always)]
    fn rem_assign(&mut self, rhs: Self) {
        *self = *self % rhs;
    }
}

#[thermite::no_panic_all]
#[rustfmt::skip]
impl<V: JetValue, const K: usize, const N: usize> MulAddExt<Self, Self> for DiagonalJet<V, K, N> {
    type Output = Self;

    const HAS_NATIVE_FMA: Tribool = <V as MulAddExt<V, V>>::HAS_NATIVE_FMA;

    diag_fma! {
        mul_add   => false, mul_add;
        mul_sub   => true,  mul_add;
        nmul_add  => false, nmul_add;
        nmul_sub  => true,  nmul_add;
        mul_adde  => false, mul_adde;
        mul_sube  => true,  mul_adde;
        nmul_adde => false, nmul_adde;
        nmul_sube => true,  nmul_adde;
    }
}

#[thermite::no_panic_all]
#[rustfmt::skip]
impl<V: JetValue, const K: usize, const N: usize, A, B> MulAddAssignExt<A, B> for DiagonalJet<V, K, N>
where
    Self: MulAddExt<A, B, Output = Self>,
{
    #[inline(always)] fn mul_add_assign(&mut self, a: A, b: B) { *self = self.mul_add(a, b); }
    #[inline(always)] fn mul_sub_assign(&mut self, a: A, b: B) { *self = self.mul_sub(a, b); }
    #[inline(always)] fn nmul_add_assign(&mut self, a: A, b: B) { *self = self.nmul_add(a, b); }
    #[inline(always)] fn nmul_sub_assign(&mut self, a: A, b: B) { *self = self.nmul_sub(a, b); }
    #[inline(always)] fn mul_adde_assign(&mut self, a: A, b: B) { *self = self.mul_adde(a, b); }
    #[inline(always)] fn mul_sube_assign(&mut self, a: A, b: B) { *self = self.mul_sube(a, b); }
    #[inline(always)] fn nmul_adde_assign(&mut self, a: A, b: B) { *self = self.nmul_adde(a, b); }
    #[inline(always)] fn nmul_sube_assign(&mut self, a: A, b: B) { *self = self.nmul_sube(a, b); }
}

#[thermite::no_panic_all]
impl<V: JetValue, const K: usize, const N: usize> Square for DiagonalJet<V, K, N> {
    type Output = Self;

    /// The symmetric per-column convolution, i.e. the general product with both
    /// operands the same.
    #[inline(always)]
    fn square(self) -> Self {
        self * self
    }
}

#[thermite::no_panic_all]
impl<V: JetValue, const K: usize, const N: usize> Default for DiagonalJet<V, K, N> {
    #[inline(always)]
    fn default() -> Self {
        Self::ZERO
    }
}

impl<V: JetValue, const K: usize, const N: usize> core::iter::Sum for DiagonalJet<V, K, N> {
    #[inline(always)]
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::ZERO, |a, b| a + b)
    }
}

/// Builds a jet slot by slot without a closure, so it always inlines under
/// `#[target_feature]`. `$k` runs `0..=K` (with `0` the shared primal) and `$i`
/// runs `0..N`. Read operands with `coefficient($k, $i)`. The body is pasted
/// directly into the loops.
macro_rules! diag_slots {
    ($init:expr, |$k:ident, $i:ident| $body:expr) => {{
        let mut out = $init;
        {
            #[allow(unused_variables)]
            let ($k, $i) = (0usize, 0usize);
            out.value = $body;
        }
        let mut $k = 1usize;
        while $k <= K {
            let mut $i = 0usize;
            while $i < N {
                out.deriv[$k - 1][$i] = $body;
                $i += 1;
            }
            $k += 1;
        }
        out
    }};
}

/// As [`diag_slots`], but every slot takes the same expression regardless of
/// which one it is. Used where the operand is reached through a name bound
/// outside (`$src.value` / `$src.deriv[k][i]`).
macro_rules! diag_map {
    ($init:expr, $src:expr, |$v:ident| $body:expr) => {{
        let src = $src;
        let mut out = $init;
        {
            let $v = src.value;
            out.value = $body;
        }
        let mut k = 0usize;
        while k < K {
            let mut i = 0usize;
            while i < N {
                let $v = src.deriv[k][i];
                out.deriv[k][i] = $body;
                i += 1;
            }
            k += 1;
        }
        out
    }};
}

impl<V: JetValue, const K: usize, const N: usize> core::iter::Product for DiagonalJet<V, K, N> {
    #[inline(always)]
    fn product<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::one(), |a, b| a * b)
    }
}

// =====================================================================================
// Swizzles
// =====================================================================================

// Lane swizzles apply to every slot: the whole table moves through the same
// permutation, so a swizzled jet is the jet of the swizzled inputs.
#[thermite::no_panic_all]
impl<V: JetFloatVector, const K: usize, const N: usize> Swizzle<V::Lanes> for DiagonalJet<V, K, N> {
    #[inline(always)]
    fn swizzle_const<I: SwizzleIndices<V::Lanes>>(self, other: Self) -> Self {
        diag_slots!(Self::ZERO, |k, i| self
            .coefficient(k, i)
            .swizzle_const::<I>(other.coefficient(k, i)))
    }

    #[inline(always)]
    fn permutev_const<I: SwizzleIndices<V::Lanes>>(self) -> Self {
        diag_map!(Self::ZERO, self, |v| v.permutev_const::<I>())
    }
}

// =====================================================================================
// Element stack: DiagonalJet<E, K, N> as a scalar element
// =====================================================================================

#[thermite::no_panic_all]
#[rustfmt::skip]
impl<E: JetValue + Element, const K: usize, const N: usize> Element for DiagonalJet<E, K, N> {
    type Signed = <E as Element>::Signed;
    type Unsigned = <E as Element>::Unsigned;

    const ZERO: Self = Self::ZERO;
    const ONE: Self = Self::one();

    // Ordering is by the primal value, so the order extremes are constants
    // (zero derivative) at the primal's extremes, and unordered values (NaN)
    // exist exactly when the primal type has them.
    const ORDER_MAX: Self = Self::constant(E::ORDER_MAX);
    const ORDER_MIN: Self = Self::constant(E::ORDER_MIN);
    const HAS_UNORDERED: bool = E::HAS_UNORDERED;
    const IS_FLOAT: bool = E::IS_FLOAT;

    #[inline(always)] fn from_i8(value: i8) -> Self { Self::constant(E::from_i8(value)) }
    #[inline(always)] fn from_u8(value: u8) -> Self { Self::constant(E::from_u8(value)) }
    #[inline(always)] fn from_u16(value: u16) -> Self { Self::constant(E::from_u16(value)) }
}

#[thermite::no_panic_all]
impl<E: JetValue + SignedElement, const K: usize, const N: usize> SignedElement for DiagonalJet<E, K, N> {
    /// `|x| = sign(x) * x`, so a negative primal negates the whole table.
    #[inline(always)]
    fn abs(self) -> Self {
        let mut out = if self.value < E::ZERO { -self } else { self };
        // the inner `abs` also clears the sign of `-0.0`
        out.value = self.value.abs();
        out
    }

    /// Piecewise constant: the derivative is zero everywhere it exists.
    #[inline(always)]
    fn signum(self) -> Self {
        Self::constant(self.value.signum())
    }
}

impl<E: JetValue + FloatElement, const K: usize, const N: usize, const VAL: LargeInt> SplatConst<DiagonalJet<E, K, N>>
    for DiagJetIntConst<E, K, N, VAL>
{
    const VALUE: DiagonalJet<E, K, N> = DiagonalJet::constant(<E::ConstInt<VAL> as SplatConst<E>>::VALUE);
}

impl<E: JetValue + FloatElement, const K: usize, const N: usize, const NUM: LargeInt, const DEN: LargeInt>
    SplatConst<DiagonalJet<E, K, N>> for DiagJetRatioConst<E, K, N, NUM, DEN>
{
    const VALUE: DiagonalJet<E, K, N> = DiagonalJet::constant(<E::ConstRatio<NUM, DEN> as SplatConst<E>>::VALUE);
}

#[thermite::no_panic_all]
#[rustfmt::skip]
impl<E: JetValue + FloatElement, const K: usize, const N: usize> FloatElement for DiagonalJet<E, K, N> {
    /// The exact per-column `sqrt` recurrence, not a chain rule.
    #[inline(always)]
    fn sqrt(this: Self) -> Self {
        DiagonalJet::sqrt(this)
    }

    // Piecewise constant: the whole table collapses.
    #[inline(always)] fn floor(this: Self) -> Self { Self::constant(E::floor(this.value)) }
    #[inline(always)] fn ceil(this: Self) -> Self { Self::constant(E::ceil(this.value)) }
    #[inline(always)] fn round(this: Self) -> Self { Self::constant(E::round(this.value)) }
    #[inline(always)] fn trunc(this: Self) -> Self { Self::constant(E::trunc(this.value)) }

    // fract(x) = x - trunc(x), derivative 1: the derivative table passes through.
    #[inline(always)]
    fn fract(this: Self) -> Self {
        let mut out = this;
        out.value = E::fract(this.value);
        out
    }

    // next_up/next_down only perturb the representation, not the derivatives.
    #[inline(always)]
    fn next_up(this: Self) -> Self {
        let mut out = this;
        out.value = E::next_up(this.value);
        out
    }

    #[inline(always)]
    fn next_down(this: Self) -> Self {
        let mut out = this;
        out.value = E::next_down(this.value);
        out
    }

    #[inline(always)]
    fn try_from_int(value: LargeInt) -> Option<Self> {
        E::try_from_int(value).map(Self::constant)
    }

    #[inline(always)]
    fn try_from_ratio(n: LargeInt, d: LargeInt) -> Option<Self> {
        E::try_from_ratio(n, d).map(Self::constant)
    }

    const HAS_INFINITY: bool = E::HAS_INFINITY;
    const HAS_SIGNED_ZERO: bool = E::HAS_SIGNED_ZERO;
    const HAS_SUBNORMALS: bool = E::HAS_SUBNORMALS;
    const MAX_LARGE_UINT: thermite::LargeUInt = E::MAX_LARGE_UINT;

    type ConstInt<const VAL: LargeInt> = DiagJetIntConst<E, K, N, VAL>;
    type ConstRatio<const NUM: LargeInt, const DEN: LargeInt> = DiagJetRatioConst<E, K, N, NUM, DEN>;
}

// =====================================================================================
// const_default / FloatConsts / HasIsa / Selectable / Interleave
// =====================================================================================

impl<V: JetValue, const K: usize, const N: usize> thermite::const_default::ConstDefault for DiagonalJet<V, K, N> {
    const DEFAULT: Self = Self::ZERO;
}

thermite::for_each_float_const!(impl_float_consts);

unsafe impl<V: thermite::simd::HasIsa, const K: usize, const N: usize> thermite::simd::HasIsa for DiagonalJet<V, K, N> {
    type Native = V::Native;

    const ISA: thermite::isa::InstructionSet = V::ISA;
}

#[thermite::no_panic_all]
impl<V: JetFloatVector, const K: usize, const N: usize> GenericSelectable for DiagonalJet<V, K, N> {
    type SelectableMask = <V as GenericSelectable>::SelectableMask;

    /// Blends whole jets: a selected lane carries its own derivative table along.
    #[inline(always)]
    fn select<M>(mask: M, t: Self, f: Self) -> Self
    where
        Self::SelectableMask: CastMask<M>,
    {
        let mask = <Self::SelectableMask as CastMask<M>>::mask_from(mask);

        diag_slots!(Self::ZERO, |k, i| mask.select(t.coefficient(k, i), f.coefficient(k, i)))
    }
}

#[thermite::no_panic_all]
impl<V: JetFloatVector, const K: usize, const N: usize> Interleave for DiagonalJet<V, K, N> {
    #[inline(always)]
    fn interleave(self, other: Self) -> (Self, Self) {
        let mut lo = Self::ZERO;
        let mut hi = Self::ZERO;
        let (a, b) = self.value.interleave(other.value);
        lo.value = a;
        hi.value = b;
        let mut k = 0;
        while k < K {
            let mut i = 0;
            while i < N {
                let (a, b) = self.deriv[k][i].interleave(other.deriv[k][i]);
                lo.deriv[k][i] = a;
                hi.deriv[k][i] = b;
                i += 1;
            }
            k += 1;
        }
        (lo, hi)
    }

    #[inline(always)]
    fn deinterleave(self, other: Self) -> (Self, Self) {
        let mut lo = Self::ZERO;
        let mut hi = Self::ZERO;
        let (a, b) = self.value.deinterleave(other.value);
        lo.value = a;
        hi.value = b;
        let mut k = 0;
        while k < K {
            let mut i = 0;
            while i < N {
                let (a, b) = self.deriv[k][i].deinterleave(other.deriv[k][i]);
                lo.deriv[k][i] = a;
                hi.deriv[k][i] = b;
                i += 1;
            }
            k += 1;
        }
        (lo, hi)
    }
}

// Builds a `DiagonalJet` by applying `$f` to each slot of `$a` (and `$b`).
// The derivative slots are walked flat, one `chunks` loop: nesting the
// literal-unrolled loops multiplies the expanded source.
macro_rules! map_slots {
    ($a:expr, |$x:ident| $f:expr) => {{
        let a = $a;
        let value = {
            let $x = a.value;
            $f
        };
        let mut deriv = [[value; N]; K];
        thermite::__unroll_small!(chunks for s < (K * N) {
            let $x = a.deriv.as_flattened()[s];
            deriv.as_flattened_mut()[s] = $f;
        });
        DiagonalJet { value, deriv }
    }};
    ($a:expr, $b:expr, |$x:ident, $y:ident| $f:expr) => {{
        let (a, b) = ($a, $b);
        let value = {
            let ($x, $y) = (a.value, b.value);
            $f
        };
        let mut deriv = [[value; N]; K];
        thermite::__unroll_small!(chunks for s < (K * N) {
            let ($x, $y) = (a.deriv.as_flattened()[s], b.deriv.as_flattened()[s]);
            deriv.as_flattened_mut()[s] = $f;
        });
        DiagonalJet { value, deriv }
    }};
}

// Block ops apply to the primal and every derivative slot alike. A block of a
// jet is the jet of the slots' blocks.
#[thermite::no_panic_all]
impl<V, const K: usize, const N: usize> BlockVector for DiagonalJet<V, K, N>
where
    V: JetFloatVector + BlockVector<Block: JetFloatVector>,
{
    type Block = DiagonalJet<V::Block, K, N>;
    type Blocks = V::Blocks;

    const BLOCKS: usize = V::BLOCKS;

    #[inline(always)]
    fn extract_block<const B: usize>(self) -> DiagonalJet<V::Block, K, N> {
        map_slots!(self, |v| v.extract_block::<B>())
    }

    #[inline(always)]
    fn insert_block<const B: usize>(self, block: DiagonalJet<V::Block, K, N>) -> Self {
        map_slots!(self, block, |v, b| v.insert_block::<B>(b))
    }

    #[inline(always)]
    fn broadcast_block(block: DiagonalJet<V::Block, K, N>) -> Self {
        map_slots!(block, |b| V::broadcast_block(b))
    }

    #[inline(always)]
    fn to_blocks(self) -> GenericArray<DiagonalJet<V::Block, K, N>, V::Blocks> {
        let mut out = core::mem::MaybeUninit::<GenericArray<DiagonalJet<V::Block, K, N>, V::Blocks>>::uninit();
        let dst = out.as_mut_ptr().cast::<DiagonalJet<V::Block, K, N>>();

        let value = self.value.to_blocks();
        thermite::__unroll_small!(const for b < (V::BLOCKS) {
            // SAFETY: `out` has `BLOCKS` slots, and fields are written through raw pointers.
            unsafe { (&raw mut (*dst.add(b)).value).write(value[b]) };
        });

        thermite::__unroll_small!(chunks for s < (K * N) {
            let d = self.deriv.as_flattened()[s].to_blocks();
            thermite::__unroll_small!(const for b < (V::BLOCKS) {
                // SAFETY: as above, and `deriv` is `K * N` contiguous slots.
                unsafe { (&raw mut (*dst.add(b)).deriv).cast::<V::Block>().add(s).write(d[b]) };
            });
        });

        // SAFETY: every field of every slot was written above.
        unsafe { out.assume_init() }
    }

    #[inline(always)]
    fn from_blocks(blocks: GenericArray<DiagonalJet<V::Block, K, N>, V::Blocks>) -> Self {
        let mut value = core::mem::MaybeUninit::<GenericArray<V::Block, V::Blocks>>::uninit();
        let v_dst = value.as_mut_ptr().cast::<V::Block>();
        thermite::__unroll_small!(const for b < (V::BLOCKS) {
            // SAFETY: the array has `BLOCKS` slots.
            unsafe { v_dst.add(b).write(blocks[b].value) };
        });

        // SAFETY: every slot was written above.
        let value = V::from_blocks(unsafe { value.assume_init() });
        let mut deriv = [[value; N]; K];

        thermite::__unroll_small!(chunks for s < (K * N) {
            let mut d = core::mem::MaybeUninit::<GenericArray<V::Block, V::Blocks>>::uninit();
            let d_dst = d.as_mut_ptr().cast::<V::Block>();
            thermite::__unroll_small!(const for b < (V::BLOCKS) {
                // SAFETY: the array has `BLOCKS` slots.
                unsafe { d_dst.add(b).write(blocks[b].deriv.as_flattened()[s]) };
            });

            // SAFETY: every slot was written above.
            deriv.as_flattened_mut()[s] = V::from_blocks(unsafe { d.assume_init() });
        });

        DiagonalJet { value, deriv }
    }

    #[inline(always)]
    fn extract_block_mask<const B: usize>(mask: V::Mask) -> <V::Block as GenericVector>::Mask {
        V::extract_block_mask::<B>(mask)
    }

    #[inline(always)]
    fn insert_block_mask<const B: usize>(mask: V::Mask, block: <V::Block as GenericVector>::Mask) -> V::Mask {
        V::insert_block_mask::<B>(mask, block)
    }

    #[inline(always)]
    fn broadcast_block_mask(block: <V::Block as GenericVector>::Mask) -> V::Mask {
        V::broadcast_block_mask(block)
    }

    #[inline(always)]
    fn permute_in_blocks_const<I: SwizzleIndices<<V::Block as GenericVector>::Lanes>>(self) -> Self {
        map_slots!(self, |v| v.permute_in_blocks_const::<I>())
    }

    #[inline(always)]
    fn shuffle_in_blocks_const<I: SwizzleIndices<<V::Block as GenericVector>::Lanes>>(self, other: Self) -> Self {
        map_slots!(self, other, |a, b| a.shuffle_in_blocks_const::<I>(b))
    }

    #[inline(always)]
    fn interleave_lower_in_blocks(self, other: Self) -> Self {
        map_slots!(self, other, |a, b| a.interleave_lower_in_blocks(b))
    }

    #[inline(always)]
    fn interleave_upper_in_blocks(self, other: Self) -> Self {
        map_slots!(self, other, |a, b| a.interleave_upper_in_blocks(b))
    }

    #[inline(always)]
    fn select_blocks<const PICK: u32>(self, other: Self) -> Self {
        map_slots!(self, other, |a, b| a.select_blocks::<PICK>(b))
    }
}

/// The lane-sort key: strictly-before by the primal alone.
#[thermite::no_panic_all]
impl<V: JetFloatVector, const K: usize, const N: usize> thermite::sort::SortKey<Self> for DiagonalJet<V, K, N> {
    #[inline(always)]
    fn key_lt(a: Self, b: Self) -> V::Mask {
        a.value.cmp_lt(b.value)
    }
}

impl<E, V: JetFloatVector, const K: usize, const N: usize> SplatConst<V::Element> for DiagPrimalSplat<E, V, K, N>
where
    E: SplatConst<DiagonalJet<V::Element, K, N>>,
{
    const VALUE: V::Element = <E as SplatConst<DiagonalJet<V::Element, K, N>>>::VALUE.value;
}

impl<V: JetFloatVector, const K: usize, const N: usize> SplatVector<DiagonalJet<V::Element, K, N>>
    for DiagonalJet<V, K, N>
{
    type Splat<T: SplatConst<DiagonalJet<V::Element, K, N>>> = Self;
}

impl<V: JetFloatVector, const K: usize, const N: usize, E: SplatConst<DiagonalJet<V::Element, K, N>>>
    VectorValue<E, DiagonalJet<V, K, N>> for DiagonalJet<V, K, N>
{
    const VALUE: DiagonalJet<V, K, N> = DiagonalJet::constant(const_splat::<V, DiagPrimalSplat<E, V, K, N>>());
}

impl<T, V: JetFloatVector, const K: usize, const N: usize> NewConst<V::Element, V::Lanes> for DiagPrimalNew<T, V, K, N>
where
    T: NewConst<DiagonalJet<V::Element, K, N>, V::Lanes>,
{
    const VALUES: GenericArray<V::Element, V::Lanes> = const {
        let c_vals = T::VALUES;
        let src = c_vals.as_slice();
        let mut out: GenericArray<V::Element, V::Lanes> = unsafe { core::mem::zeroed() };
        let dst = out.as_mut_slice();
        let mut i = 0;
        while i < V::LANES {
            dst[i] = src[i].value;
            i += 1;
        }
        core::mem::forget(c_vals);
        out
    };
}

impl<T, V: JetFloatVector, const K: usize, const N: usize> VectorValue<T, DiagonalJet<V, K, N>> for DiagJetNewImpl
where
    T: NewConst<DiagonalJet<V::Element, K, N>, V::Lanes>,
{
    const VALUE: DiagonalJet<V, K, N> = DiagonalJet::constant(const_new::<V, V::Lanes, DiagPrimalNew<T, V, K, N>>());
}

impl<V: JetFloatVector, const K: usize, const N: usize> NewVector<DiagonalJet<V::Element, K, N>, V::Lanes>
    for DiagonalJet<V, K, N>
{
    type New<T: NewConst<DiagonalJet<V::Element, K, N>, V::Lanes>> = DiagJetNewImpl;
}

// =====================================================================================
// CastVector
// =====================================================================================

#[thermite::no_panic_all]
impl<FROM, TO, const K: usize, const N: usize> CastVector<DiagonalJet<FROM, K, N>> for DiagonalJet<TO, K, N>
where
    FROM: JetFloatVector + CastVector<TO>,
    TO: JetFloatVector + CastVector<FROM>,
{
    #[inline(always)]
    fn cast_into(self) -> DiagonalJet<FROM, K, N> {
        DiagonalJet::<FROM, K, N>::cast_from(self)
    }

    #[inline(always)]
    fn cast_from(from: DiagonalJet<FROM, K, N>) -> Self {
        diag_map!(Self::ZERO, from, |v| TO::cast_from(v))
    }
}

// =====================================================================================
// GenericVector
// =====================================================================================

/// Component-wise: the value and every derivative lift alike, so `DiagonalJet<f64, K, N>`
/// broadcasts into `DiagonalJet<f64x4, K, N>` and a `DiagonalJet<V, K, N>` passes through.
#[thermite::no_panic_all]
impl<V, U: Copy, const K: usize, const N: usize> thermite::into_vector::IntoVector<DiagonalJet<U, K, N>>
    for DiagonalJet<V, K, N>
where
    V: thermite::into_vector::IntoVector<U>,
{
    const IS_VECTOR: bool = V::IS_VECTOR;

    #[inline(always)]
    fn into_vector(self) -> DiagonalJet<U, K, N> {
        let value = self.value.into_vector();
        let mut deriv = [[value; N]; K];
        let mut k = 0;
        while k < K {
            let mut i = 0;
            while i < N {
                deriv[k][i] = self.deriv[k][i].into_vector();
                i += 1;
            }
            k += 1;
        }
        DiagonalJet { value, deriv }
    }
}

#[thermite::no_panic_all]
impl<V: JetFloatVector, const K: usize, const N: usize> GenericVector for DiagonalJet<V, K, N> {
    /// Forwarded, not inherited: the empty default would drop the marker, and a
    /// kernel traced through this type would lose its loop structure.
    #[inline(always)]
    #[track_caller]
    fn _loop_hint() {
        V::_loop_hint()
    }

    #[inline(always)]
    #[track_caller]
    fn _enter(name: &'static str) -> u32 {
        V::_enter_tagged("DiagonalJet", name)
    }

    #[inline(always)]
    #[track_caller]
    fn _enter_tagged(tag: &'static str, name: &'static str) -> u32 {
        V::_enter_tagged(tag, name)
    }

    #[inline(always)]
    #[track_caller]
    fn _exit(token: u32) {
        V::_exit(token)
    }

    #[inline(always)]
    #[track_caller]
    fn _region_arg(mut self, token: u32) -> Self {
        self.value = self.value._region_arg(token);
        for k in 0..K {
            for i in 0..N {
                self.deriv[k][i] = self.deriv[k][i]._region_arg(token);
            }
        }
        self
    }

    #[inline(always)]
    #[track_caller]
    fn _region_result(mut self, token: u32) -> Self {
        self.value = self.value._region_result(token);
        for k in 0..K {
            for i in 0..N {
                self.deriv[k][i] = self.deriv[k][i]._region_result(token);
            }
        }
        self
    }

    #[inline(always)]
    #[track_caller]
    fn _region_imm(token: u32, imm: core::fmt::Arguments) {
        V::_region_imm(token, imm)
    }

    type Element = DiagonalJet<V::Element, K, N>;

    const EMPTY: Self = Self::ZERO;
    const LANES: usize = V::LANES;
    const IS_COMPOSITE: bool = true;

    type Lanes = V::Lanes;

    type Unsigned = V::Unsigned;
    type Signed = V::Signed;
    type Mask = V::Mask;

    // Every slot moves through the same permutation, so a permuted jet is the
    // jet of the permuted inputs.
    #[inline(always)]
    fn permutev(self, indices: Self::Unsigned) -> Self {
        diag_map!(Self::ZERO, self, |v| v.permutev(indices))
    }

    #[inline(always)]
    fn swizzle(self, other: Self, indices: Self::Unsigned) -> Self {
        diag_slots!(Self::ZERO, |k, i| self
            .coefficient(k, i)
            .swizzle(other.coefficient(k, i), indices))
    }

    #[inline(always)]
    fn new<const M: usize>(value: [Self::Element; M]) -> Self
    where
        Const<M>: IntoArrayLength<ArrayLength = Self::Lanes>,
    {
        let mut lanes = [<V::Element as Element>::ZERO; M];
        let mut out = Self::ZERO;

        let mut m = 0;
        while m < M {
            lanes[m] = value[m].value;
            m += 1;
        }
        out.value = V::new(lanes);

        let mut k = 0;
        while k < K {
            let mut i = 0;
            while i < N {
                let mut m = 0;
                while m < M {
                    lanes[m] = value[m].deriv[k][i];
                    m += 1;
                }
                out.deriv[k][i] = V::new(lanes);
                i += 1;
            }
            k += 1;
        }
        out
    }

    #[inline(always)]
    fn into_array(self) -> GenericArray<Self::Element, Self::Lanes> {
        let mut arr = GenericArray::default();
        for lane in 0..Self::LANES {
            arr[lane] = self.extractv(lane);
        }
        arr
    }

    #[inline(always)]
    fn splat(value: Self::Element) -> Self {
        diag_slots!(Self::ZERO, |k, i| V::splat(value.coefficient(k, i)))
    }

    #[inline(always)]
    fn single(value: Self::Element) -> Self {
        diag_slots!(Self::ZERO, |k, i| V::single(value.coefficient(k, i)))
    }

    // A lane walk has no aligned variant, so `load`/`store` (and the
    // `load_aligned`/`store_aligned` defaults through them) take the unaligned path.
    #[inline(always)]
    unsafe fn load(ptr: *const Self::Element) -> Self {
        unsafe { Self::load_unaligned(ptr) }
    }

    /// A jet element is `#[repr(C)]` over `1 + K*N` floats. Unlike
    /// [`TaylorJet`](crate::TaylorJet), that count is not expressible as a const
    /// parameter on stable, so this cannot hand the stream to the inner vector's
    /// deinterleave engine and walks whole elements instead.
    #[inline(always)]
    unsafe fn load_unaligned(ptr: *const Self::Element) -> Self {
        let mut out = Self::EMPTY;
        for lane in 0..Self::LANES {
            out = out.insertv(lane, unsafe { ptr.add(lane).read() });
        }
        out
    }

    #[inline(always)]
    unsafe fn load_streaming(ptr: *const Self::Element) -> Self {
        unsafe { Self::load(ptr) }
    }

    #[inline(always)]
    unsafe fn load_deinterleaved<const M: usize>(ptr: *const Self::Element) -> [Self; M] {
        let mut out = [Self::EMPTY; M];
        for lane in 0..Self::LANES {
            for (m, slot) in out.iter_mut().enumerate() {
                *slot = slot.insertv(lane, unsafe { ptr.add(lane * M + m).read() });
            }
        }
        out
    }

    /// The exact inverse of [`load_deinterleaved`](Self::load_deinterleaved).
    #[inline(always)]
    unsafe fn store_interleaved<const M: usize>(ptr: *mut Self::Element, values: [Self; M]) {
        for lane in 0..Self::LANES {
            for (m, v) in values.iter().enumerate() {
                unsafe { ptr.add(lane * M + m).write(v.extractv(lane)) };
            }
        }
    }

    #[inline(always)]
    unsafe fn load_m(src: Self, mask: Self::Mask, ptr: *const Self::Element) -> Self {
        let flags = mask.select(<V::Signed as NumericVector>::ONE, <V::Signed as NumericVector>::ZERO);
        let zero = <<V::Signed as GenericVector>::Element as Element>::ZERO;
        let mut out = src;
        for lane in 0..Self::LANES {
            if flags.extractv(lane) != zero {
                // `wrapping_add`: `ptr` may lie outside the allocation when its
                // leading lanes are masked off.
                out = out.insertv(lane, unsafe { ptr.wrapping_add(lane).read() });
            }
        }
        out
    }

    #[inline(always)]
    unsafe fn load_z(mask: Self::Mask, ptr: *const Self::Element) -> Self {
        unsafe { Self::load_m(Self::EMPTY, mask, ptr) }
    }

    // See the note on `load` above.
    #[inline(always)]
    unsafe fn store(self, ptr: *mut Self::Element) {
        unsafe { self.store_unaligned(ptr) }
    }

    #[inline(always)]
    unsafe fn store_unaligned(self, ptr: *mut Self::Element) {
        unsafe { Self::store_interleaved::<1>(ptr, [self]) }
    }

    /// NOT non-temporal: a plain [`store`](Self::store). Streaming needs the
    /// `1 + K * N` interleaved chunks in registers, which is not expressible as a
    /// const parameter on stable. The grouped engine only stores.
    #[inline(always)]
    unsafe fn store_streaming(self, ptr: *mut Self::Element) {
        unsafe { self.store(ptr) }
    }

    #[inline(always)]
    fn interleave_by<const GROUP: usize>(self, other: Self) -> (Self, Self) {
        let mut lo = Self::ZERO;
        let mut hi = Self::ZERO;
        let (a, b) = self.value.interleave_by::<GROUP>(other.value);
        lo.value = a;
        hi.value = b;
        let mut k = 0;
        while k < K {
            let mut i = 0;
            while i < N {
                let (a, b) = self.deriv[k][i].interleave_by::<GROUP>(other.deriv[k][i]);
                lo.deriv[k][i] = a;
                hi.deriv[k][i] = b;
                i += 1;
            }
            k += 1;
        }
        (lo, hi)
    }

    #[inline(always)]
    fn deinterleave_by<const GROUP: usize>(self, other: Self) -> (Self, Self) {
        let mut lo = Self::ZERO;
        let mut hi = Self::ZERO;
        let (a, b) = self.value.deinterleave_by::<GROUP>(other.value);
        lo.value = a;
        hi.value = b;
        let mut k = 0;
        while k < K {
            let mut i = 0;
            while i < N {
                let (a, b) = self.deriv[k][i].deinterleave_by::<GROUP>(other.deriv[k][i]);
                lo.deriv[k][i] = a;
                hi.deriv[k][i] = b;
                i += 1;
            }
            k += 1;
        }
        (lo, hi)
    }

    // `M` is the radix (input count). Each slot is radix-interleaved
    // independently across the `M` inputs.
    #[inline(always)]
    fn interleave_radix<const M: usize>(inputs: [Self; M]) -> [Self; M] {
        radix_slots::<V, K, N, M>(inputs, V::interleave_radix::<M>)
    }

    #[inline(always)]
    fn deinterleave_radix<const M: usize>(inputs: [Self; M]) -> [Self; M] {
        radix_slots::<V, K, N, M>(inputs, V::deinterleave_radix::<M>)
    }

    #[inline(always)]
    fn deinterleave_radix_by<const M: usize, const GROUP: usize>(inputs: [Self; M]) -> [Self; M] {
        radix_slots::<V, K, N, M>(inputs, V::deinterleave_radix_by::<M, GROUP>)
    }

    #[inline(always)]
    fn interleave_radix_by<const M: usize, const GROUP: usize>(inputs: [Self; M]) -> [Self; M] {
        radix_slots::<V, K, N, M>(inputs, V::interleave_radix_by::<M, GROUP>)
    }

    #[inline(always)]
    unsafe fn store_masked(self, mask: Self::Mask, ptr: *mut Self::Element) {
        let flags = mask.select(<V::Signed as NumericVector>::ONE, <V::Signed as NumericVector>::ZERO);
        let zero = <<V::Signed as GenericVector>::Element as Element>::ZERO;
        for lane in 0..Self::LANES {
            if flags.extractv(lane) != zero {
                unsafe { ptr.wrapping_add(lane).write(self.extractv(lane)) }; // see `load_m`
            }
        }
    }

    #[inline(always)]
    #[may_panic]
    unsafe fn lookup_unchecked(values: &[Self::Element], indices: Self::Unsigned) -> Self {
        let mut res = Self::EMPTY;
        for lane in 0..Self::LANES {
            let Ok(idx) = indices.extractv(lane).try_into() else {
                panic!("Index out of bounds for usize");
            };
            res = res.insertv(lane, values[idx]);
        }
        res
    }

    #[inline(always)]
    fn broadcast<const I: usize>(self) -> Self {
        diag_map!(Self::ZERO, self, |v| V::broadcast::<I>(v))
    }

    #[inline(always)]
    fn broadcastv(self, idx: usize) -> Self {
        diag_map!(Self::ZERO, self, |v| v.broadcastv(idx))
    }

    #[inline(always)]
    fn extract<const I: usize>(self) -> Self::Element {
        diag_map!(DiagonalJet::<V::Element, K, N>::ZERO, self, |v| V::extract::<I>(v))
    }

    #[inline(always)]
    fn extractv(self, idx: usize) -> Self::Element {
        diag_map!(DiagonalJet::<V::Element, K, N>::ZERO, self, |v| v.extractv(idx))
    }

    #[inline(always)]
    fn insert<const I: usize>(self, value: Self::Element) -> Self {
        diag_slots!(Self::ZERO, |k, i| V::insert::<I>(
            self.coefficient(k, i),
            value.coefficient(k, i)
        ))
    }

    #[inline(always)]
    fn insertv(self, idx: usize, value: Self::Element) -> Self {
        diag_slots!(Self::ZERO, |k, i| self
            .coefficient(k, i)
            .insertv(idx, value.coefficient(k, i)))
    }

    #[inline(always)]
    fn reverse(self) -> Self {
        diag_map!(Self::ZERO, self, |v| v.reverse())
    }

    #[inline(always)]
    fn swap_bytes(self) -> Self {
        diag_map!(Self::ZERO, self, |v| v.swap_bytes())
    }

    #[inline(always)]
    fn zz(self, mask: Self::Mask) -> Self {
        diag_map!(Self::ZERO, self, |v| v.zz(mask))
    }

    #[inline(always)]
    fn nz(self, mask: Self::Mask) -> Self {
        diag_map!(Self::ZERO, self, |v| v.nz(mask))
    }

    // The compaction family is pure lane movement driven by `mask` alone, so
    // every slot takes the same permutation and the table survives it intact.
    #[inline(always)]
    fn compress(self, mask: Self::Mask) -> Self {
        diag_map!(Self::ZERO, self, |v| v.compress(mask))
    }

    #[inline(always)]
    fn compress_z(self, mask: Self::Mask) -> Self {
        diag_map!(Self::ZERO, self, |v| v.compress_z(mask))
    }

    #[inline(always)]
    fn compress_m(self, src: Self, mask: Self::Mask) -> Self {
        diag_slots!(Self::ZERO, |k, i| self
            .coefficient(k, i)
            .compress_m(src.coefficient(k, i), mask))
    }

    #[inline(always)]
    fn expand(self, mask: Self::Mask) -> Self {
        diag_map!(Self::ZERO, self, |v| v.expand(mask))
    }

    #[inline(always)]
    fn expand_z(self, mask: Self::Mask) -> Self {
        diag_map!(Self::ZERO, self, |v| v.expand_z(mask))
    }

    #[inline(always)]
    fn expand_m(self, src: Self, mask: Self::Mask) -> Self {
        diag_slots!(Self::ZERO, |k, i| self
            .coefficient(k, i)
            .expand_m(src.coefficient(k, i), mask))
    }

    #[inline(always)]
    fn align<const OFFSET: usize>(self, other: Self) -> Self {
        diag_slots!(Self::ZERO, |k, i| self
            .coefficient(k, i)
            .align::<OFFSET>(other.coefficient(k, i)))
    }

    // Every slot aligns through `V`, so this is only as native as `V` is.
    const HAS_NATIVE_ALIGN: bool = V::HAS_NATIVE_ALIGN;

    #[inline(always)]
    #[may_panic]
    fn map<F>(mut self, f: F) -> Self
    where
        F: Fn(Self::Element) -> Self::Element,
    {
        for lane in 0..Self::LANES {
            self = self.insertv(lane, f(self.extractv(lane)));
        }
        self
    }

    #[inline(always)]
    #[may_panic]
    fn fold<F>(self, mut init: Self::Element, f: F) -> Self::Element
    where
        F: Fn(Self::Element, Self::Element) -> Self::Element,
    {
        for lane in 0..Self::LANES {
            init = f(init, self.extractv(lane));
        }
        init
    }

    #[inline(always)]
    #[may_panic]
    fn reduce<F>(self, f: F) -> Self::Element
    where
        F: Fn(Self::Element, Self::Element) -> Self::Element,
    {
        let mut result = self.extractv(0);
        for lane in 1..Self::LANES {
            result = f(result, self.extractv(lane));
        }
        result
    }

    #[inline(always)]
    fn splat_m(src: Self, mask: Self::Mask, value: Self::Element) -> Self {
        mask.select(Self::splat(value), src)
    }
    #[inline(always)]
    fn splat_z(mask: Self::Mask, value: Self::Element) -> Self {
        mask.select(Self::splat(value), Self::EMPTY)
    }
    #[inline(always)]
    fn broadcast_c<const I: usize>(self, mask: Self::Mask) -> Self {
        mask.select(self.broadcast::<I>(), self)
    }
    #[inline(always)]
    fn broadcast_m<const I: usize>(self, src: Self, mask: Self::Mask) -> Self {
        mask.select(self.broadcast::<I>(), src)
    }
    #[inline(always)]
    fn broadcast_z<const I: usize>(self, mask: Self::Mask) -> Self {
        mask.select(self.broadcast::<I>(), Self::EMPTY)
    }
    #[inline(always)]
    fn broadcastv_c(self, mask: Self::Mask, idx: usize) -> Self {
        mask.select(self.broadcastv(idx), self)
    }
    #[inline(always)]
    fn broadcastv_m(self, src: Self, mask: Self::Mask, idx: usize) -> Self {
        mask.select(self.broadcastv(idx), src)
    }
    #[inline(always)]
    fn broadcastv_z(self, mask: Self::Mask, idx: usize) -> Self {
        mask.select(self.broadcastv(idx), Self::EMPTY)
    }
    #[inline(always)]
    fn reverse_c(self, mask: Self::Mask) -> Self {
        mask.select(self.reverse(), self)
    }
    #[inline(always)]
    fn reverse_m(self, src: Self, mask: Self::Mask) -> Self {
        mask.select(self.reverse(), src)
    }
    #[inline(always)]
    fn reverse_z(self, mask: Self::Mask) -> Self {
        mask.select(self.reverse(), Self::EMPTY)
    }
    #[inline(always)]
    fn swap_bytes_c(self, mask: Self::Mask) -> Self {
        mask.select(self.swap_bytes(), self)
    }
    #[inline(always)]
    fn swap_bytes_m(self, src: Self, mask: Self::Mask) -> Self {
        mask.select(self.swap_bytes(), src)
    }
    #[inline(always)]
    fn swap_bytes_z(self, mask: Self::Mask) -> Self {
        mask.select(self.swap_bytes(), Self::EMPTY)
    }
}

// =====================================================================================
// Masked variants of the operator traits (select-based)
// =====================================================================================

macro_rules! impl_masked_fma {
    ($($m:ident, $c:ident, $mm:ident, $z:ident, $ac:ident, $am:ident, $az:ident;)*) => {
        #[thermite::no_panic_all]
        impl<V: JetFloatVector, const K: usize, const N: usize, A, B>
            thermite::vector::ops::MulAddExtMasked<V::Mask, A, B> for DiagonalJet<V, K, N>
        where
            DiagonalJet<V, K, N>: MulAddExt<A, B, Output = Self>,
        {
            $(
                #[inline(always)]
                fn $c(self, mask: V::Mask, a: A, b: B) -> Self { mask.select(self.$m(a, b), self) }
                #[inline(always)]
                fn $mm(self, src: Self, mask: V::Mask, a: A, b: B) -> Self { mask.select(self.$m(a, b), src) }
                #[inline(always)]
                fn $z(self, mask: V::Mask, a: A, b: B) -> Self { mask.select(self.$m(a, b), Self::EMPTY) }
            )*
        }

        #[thermite::no_panic_all]
        impl<V: JetFloatVector, const K: usize, const N: usize, A, B>
            thermite::vector::ops::MulAddAssignExtMasked<V::Mask, A, B> for DiagonalJet<V, K, N>
        where
            DiagonalJet<V, K, N>: MulAddExt<A, B, Output = Self>,
        {
            $(
                #[inline(always)]
                fn $ac(&mut self, mask: V::Mask, a: A, b: B) { *self = mask.select(self.$m(a, b), *self); }
                #[inline(always)]
                fn $am(&mut self, src: Self, mask: V::Mask, a: A, b: B) { *self = mask.select(self.$m(a, b), src); }
                #[inline(always)]
                fn $az(&mut self, mask: V::Mask, a: A, b: B) { *self = mask.select(self.$m(a, b), Self::EMPTY); }
            )*
        }
    };
}

// =====================================================================================
// PartialOrdVector: compare by primal value
// =====================================================================================

#[thermite::no_panic_all]
#[rustfmt::skip]
impl<V: JetFloatVector, const K: usize, const N: usize> PartialOrdVector for DiagonalJet<V, K, N> {
    #[inline(always)] fn cmp_eq(self, other: Self) -> Self::Mask { self.value.cmp_eq(other.value) }
    #[inline(always)] fn cmp_ne(self, other: Self) -> Self::Mask { self.value.cmp_ne(other.value) }
    #[inline(always)] fn cmp_lt(self, other: Self) -> Self::Mask { self.value.cmp_lt(other.value) }
    #[inline(always)] fn cmp_gt(self, other: Self) -> Self::Mask { self.value.cmp_gt(other.value) }
    #[inline(always)] fn cmp_le(self, other: Self) -> Self::Mask { self.value.cmp_le(other.value) }
    #[inline(always)] fn cmp_ge(self, other: Self) -> Self::Mask { self.value.cmp_ge(other.value) }
}

macro_rules! impl_masked_binop {
    ($($trait:ident, $assign:ident, $masked:ident, $assign_masked:ident, $m:ident, $c:ident, $mm:ident, $z:ident,
       $ac:ident, $am:ident, $az:ident;)*) => {$(
        #[thermite::no_panic_all]
        impl<V: JetFloatVector, const K: usize, const N: usize, Rhs> thermite::vector::ops::$masked<V::Mask, Rhs>
            for DiagonalJet<V, K, N>
        where
            DiagonalJet<V, K, N>: core::ops::$trait<Rhs, Output = Self>,
        {
            #[inline(always)]
            fn $c(self, mask: V::Mask, rhs: Rhs) -> Self { mask.select(self.$m(rhs), self) }
            #[inline(always)]
            fn $mm(self, src: Self, mask: V::Mask, rhs: Rhs) -> Self { mask.select(self.$m(rhs), src) }
            #[inline(always)]
            fn $z(self, mask: V::Mask, rhs: Rhs) -> Self { mask.select(self.$m(rhs), Self::EMPTY) }
        }

        #[thermite::no_panic_all]
        impl<V: JetFloatVector, const K: usize, const N: usize, Rhs>
            thermite::vector::ops::$assign_masked<V::Mask, Rhs> for DiagonalJet<V, K, N>
        where
            DiagonalJet<V, K, N>: core::ops::$trait<Rhs, Output = Self> + core::ops::$assign<Rhs>,
        {
            #[inline(always)]
            fn $ac(&mut self, mask: V::Mask, rhs: Rhs) { *self = mask.select(self.$m(rhs), *self); }
            #[inline(always)]
            fn $am(&mut self, src: Self, mask: V::Mask, rhs: Rhs) { *self = mask.select(self.$m(rhs), src); }
            #[inline(always)]
            fn $az(&mut self, mask: V::Mask, rhs: Rhs) { *self = mask.select(self.$m(rhs), Self::EMPTY); }
        }
    )*};
}

impl_masked_fma! {
    mul_add, mul_add_c, mul_add_m, mul_add_z, mul_add_assign_c, mul_add_assign_m, mul_add_assign_z;
    mul_sub, mul_sub_c, mul_sub_m, mul_sub_z, mul_sub_assign_c, mul_sub_assign_m, mul_sub_assign_z;
    nmul_add, nmul_add_c, nmul_add_m, nmul_add_z, nmul_add_assign_c, nmul_add_assign_m, nmul_add_assign_z;
    nmul_sub, nmul_sub_c, nmul_sub_m, nmul_sub_z, nmul_sub_assign_c, nmul_sub_assign_m, nmul_sub_assign_z;
    mul_adde, mul_adde_c, mul_adde_m, mul_adde_z, mul_adde_assign_c, mul_adde_assign_m, mul_adde_assign_z;
    mul_sube, mul_sube_c, mul_sube_m, mul_sube_z, mul_sube_assign_c, mul_sube_assign_m, mul_sube_assign_z;
    nmul_adde, nmul_adde_c, nmul_adde_m, nmul_adde_z, nmul_adde_assign_c, nmul_adde_assign_m, nmul_adde_assign_z;
    nmul_sube, nmul_sube_c, nmul_sube_m, nmul_sube_z, nmul_sube_assign_c, nmul_sube_assign_m, nmul_sube_assign_z;
}

impl_masked_binop! {
    Add, AddAssign, AddMasked, AddAssignMasked, add, add_c, add_m, add_z, add_assign_c, add_assign_m, add_assign_z;
    Sub, SubAssign, SubMasked, SubAssignMasked, sub, sub_c, sub_m, sub_z, sub_assign_c, sub_assign_m, sub_assign_z;
    Mul, MulAssign, MulMasked, MulAssignMasked, mul, mul_c, mul_m, mul_z, mul_assign_c, mul_assign_m, mul_assign_z;
    Div, DivAssign, DivMasked, DivAssignMasked, div, div_c, div_m, div_z, div_assign_c, div_assign_m, div_assign_z;
    Rem, RemAssign, RemMasked, RemAssignMasked, rem, rem_c, rem_m, rem_z, rem_assign_c, rem_assign_m, rem_assign_z;
}

#[thermite::no_panic_all]
impl<V: JetFloatVector, const K: usize, const N: usize> SquareMasked<V::Mask> for DiagonalJet<V, K, N> {
    #[inline(always)]
    fn square_c(self, mask: V::Mask) -> Self::Output {
        mask.select(self.square(), self)
    }

    #[inline(always)]
    fn square_m(self, src: Self, mask: V::Mask) -> Self::Output {
        mask.select(self.square(), src)
    }

    #[inline(always)]
    fn square_z(self, mask: V::Mask) -> Self::Output {
        mask.select(self.square(), Self::ZERO)
    }
}

#[thermite::no_panic_all]
impl<V: JetFloatVector, const K: usize, const N: usize> AddSubExt for DiagonalJet<V, K, N> {
    type Output = Self;

    #[inline(always)]
    fn addsub(self, b: Self) -> Self {
        self + neg_even_jet(b)
    }
    #[inline(always)]
    fn fmaddsub(self, b: Self, c: Self) -> Self {
        self * b + neg_even_jet(c)
    }
    #[inline(always)]
    fn fmsubadd(self, b: Self, c: Self) -> Self {
        self * b - neg_even_jet(c)
    }
}

// `_c`/`_m`/`_z` masked variants of the inherent unary (`fn m(self) -> Self`) and
// binary (`fn m(self, Self) -> Self`) vector ops, as plain blends. Invoked inside
// the relevant trait impls below.
macro_rules! diag_masked {
    (unary: $($m:ident, $c:ident, $mm:ident, $z:ident;)*) => {$(
        #[inline(always)] #[thermite::no_panic] fn $c(self, mask: Self::Mask) -> Self { mask.select(self.$m(), self) }
        #[inline(always)] #[thermite::no_panic] fn $mm(self, src: Self, mask: Self::Mask) -> Self { mask.select(self.$m(), src) }
        #[inline(always)] #[thermite::no_panic] fn $z(self, mask: Self::Mask) -> Self { mask.select(self.$m(), Self::ZERO) }
    )*};
    (binary: $($m:ident, $c:ident, $mm:ident, $z:ident;)*) => {$(
        #[inline(always)] #[thermite::no_panic] fn $c(self, mask: Self::Mask, rhs: Self) -> Self { mask.select(self.$m(rhs), self) }
        #[inline(always)] #[thermite::no_panic] fn $mm(self, src: Self, mask: Self::Mask, rhs: Self) -> Self { mask.select(self.$m(rhs), src) }
        #[inline(always)] #[thermite::no_panic] fn $z(self, mask: Self::Mask, rhs: Self) -> Self { mask.select(self.$m(rhs), Self::ZERO) }
    )*};
}

#[thermite::no_panic_all]
impl<V: JetFloatVector, const K: usize, const N: usize> AddSubExtMasked<V::Mask> for DiagonalJet<V, K, N> {
    #[inline(always)]
    fn addsub_c(self, mask: V::Mask, b: Self) -> Self {
        mask.select(self.addsub(b), self)
    }
    #[inline(always)]
    fn addsub_m(self, src: Self, mask: V::Mask, b: Self) -> Self {
        mask.select(self.addsub(b), src)
    }
    #[inline(always)]
    fn addsub_z(self, mask: V::Mask, b: Self) -> Self {
        mask.select(self.addsub(b), Self::EMPTY)
    }

    #[inline(always)]
    fn fmaddsub_c(self, mask: V::Mask, b: Self, c: Self) -> Self {
        mask.select(self.fmaddsub(b, c), self)
    }
    #[inline(always)]
    fn fmaddsub_m(self, src: Self, mask: V::Mask, b: Self, c: Self) -> Self {
        mask.select(self.fmaddsub(b, c), src)
    }
    #[inline(always)]
    fn fmaddsub_z(self, mask: V::Mask, b: Self, c: Self) -> Self {
        mask.select(self.fmaddsub(b, c), Self::EMPTY)
    }

    #[inline(always)]
    fn fmsubadd_c(self, mask: V::Mask, b: Self, c: Self) -> Self {
        mask.select(self.fmsubadd(b, c), self)
    }
    #[inline(always)]
    fn fmsubadd_m(self, src: Self, mask: V::Mask, b: Self, c: Self) -> Self {
        mask.select(self.fmsubadd(b, c), src)
    }
    #[inline(always)]
    fn fmsubadd_z(self, mask: V::Mask, b: Self, c: Self) -> Self {
        mask.select(self.fmsubadd(b, c), Self::EMPTY)
    }
}

// =====================================================================================
// NumericVector
// =====================================================================================

#[thermite::no_panic_all]
#[rustfmt::skip]
impl<V: JetFloatVector, const K: usize, const N: usize> NumericVector for DiagonalJet<V, K, N> {
    // The integer conversions are primal-only in both directions: an integer has no
    // derivative, so converting one in yields a constant jet, and converting out
    // reads the primal alone.
    #[inline(always)]
    fn to_signed_integer(self) -> Self::Signed {
        self.value.to_signed_integer()
    }

    #[inline(always)]
    fn from_signed_integer(v: Self::Signed) -> Self {
        Self::constant(V::from_signed_integer(v))
    }

    #[inline(always)]
    fn to_unsigned_integer(self) -> Self::Unsigned {
        self.value.to_unsigned_integer()
    }

    #[inline(always)]
    fn from_unsigned_integer(v: Self::Unsigned) -> Self {
        Self::constant(V::from_unsigned_integer(v))
    }

    const ZERO: Self = <Self as JetValue>::VAL_ZERO;
    const ONE: Self = <Self as JetValue>::VAL_ONE;
    const TWO: Self = Self::constant(V::TWO);
    const MIN: Self = Self::constant(V::MIN);
    const MAX: Self = Self::constant(V::MAX);

    #[inline(always)] fn is_zero(self) -> Self::Mask { self.value.is_zero() }
    #[inline(always)] fn is_all_zero(self) -> bool { self.value.is_all_zero() }

    // Ordered by the primal, and the winner's whole table comes with it.
    #[inline(always)] fn min(self, other: Self) -> Self { self.cmp_lt(other).select(self, other) }
    #[inline(always)] fn max(self, other: Self) -> Self { self.cmp_gt(other).select(self, other) }

    // Lane sorts are keyed on the PRIMAL alone: each compare-exchange derives its
    // routing mask from `value` and moves every slot through the same permutation
    // and select, so a sorted jet is the jet of the sorted inputs.
    #[inline(always)]
    fn sort_by<O: thermite::sort::SortOrder>(self) -> Self {
        if const { Self::LANES <= 16 && Self::LANES.is_power_of_two() } {
            thermite::sort::sort_lanes_by_key::<Self, O, Self>(self)
        } else {
            sort_lanes_scalar::<Self, O>(self)
        }
    }

    #[inline(always)]
    fn bitonic_clean_by<O: thermite::sort::SortOrder>(self) -> Self {
        if const { Self::LANES <= 16 && Self::LANES.is_power_of_two() } {
            thermite::sort::bitonic_clean_lanes_by_key::<Self, O, Self>(self)
        } else {
            // A full sort trivially cleans a bitonic input.
            sort_lanes_scalar::<Self, O>(self)
        }
    }

    // Compare the primal against both bounds once, then select per slot, rather
    // than `self.max(min).min(max)` which builds an intermediate jet and
    // recompares it.
    #[inline(always)]
    fn clamp(self, min: Self, max: Self) -> Self {
        let is_lt = self.value.cmp_lt(min.value);
        let is_gt = self.value.cmp_gt(max.value);

        diag_slots!(Self::ZERO, |k, i| is_lt.select(
            min.coefficient(k, i),
            is_gt.select(max.coefficient(k, i), self.coefficient(k, i))
        ))
    }

    // Ordering of a jet is by its primal, so reduce the primal in SIMD, find
    // its lane with `index_of`, then extract that lane's whole table. The
    // extremum always comes from a lane (NaN included), so the `unwrap_or`
    // never fires.
    #[inline(always)]
    fn min_element(self) -> Self::Element {
        self.extractv(self.value.index_of(self.value.min_element()).unwrap_or(0))
    }

    #[inline(always)]
    fn max_element(self) -> Self::Element {
        self.extractv(self.value.index_of(self.value.max_element()).unwrap_or(0))
    }

    // One primal reduction for both ends.
    #[inline(always)]
    fn min_max_element(self) -> (Self::Element, Self::Element) {
        let (lo, hi) = self.value.min_max_element();
        (
            self.extractv(self.value.index_of(lo).unwrap_or(0)),
            self.extractv(self.value.index_of(hi).unwrap_or(0)),
        )
    }

    // Sum is linear, so it commutes with the slot split: reduce each slot with
    // the inner vector's native horizontal sum rather than extracting and
    // folding `LANES` scalar jets.
    #[inline(always)]
    fn sum_elements(self) -> Self::Element {
        diag_map!(DiagonalJet::<V::Element, K, N>::ZERO, self, |v| v.sum_elements())
    }

    // Same linearity as `sum_elements`.
    #[inline(always)]
    fn prefix_sum(self) -> Self {
        diag_map!(Self::ZERO, self, |v| v.prefix_sum())
    }

    #[inline(always)]
    fn reverse_prefix_sum(self) -> Self {
        diag_map!(Self::ZERO, self, |v| v.reverse_prefix_sum())
    }

    // min/max are _not_ slotwise: a jet is ordered by its primal and the winner's
    // table comes with it, so scanning each slot separately would pair a primal
    // from one lane with derivatives from another. Run the ladder over whole jets.
    #[inline(always)]
    fn prefix_min(self) -> Self {
        thermite::scan_ladder!(forward, self, self.broadcast::<0>(), Self::min)
    }

    #[inline(always)]
    fn prefix_max(self) -> Self {
        thermite::scan_ladder!(forward, self, self.broadcast::<0>(), Self::max)
    }

    #[inline(always)]
    fn reverse_prefix_min(self) -> Self {
        thermite::scan_ladder!(reverse, self, Self::splat(self.last_element()), Self::min)
    }

    #[inline(always)]
    fn reverse_prefix_max(self) -> Self {
        thermite::scan_ladder!(reverse, self, Self::splat(self.last_element()), Self::max)
    }

    // Product is a convolution across lanes, not a slotwise multiply, so it needs
    // real jet multiplications. A log-depth tree reduction shortens the dependency
    // chain versus a sequential fold.
    #[inline(always)]
    fn prod_elements(self) -> Self::Element {
        let mut arr = self.into_array();
        reduce_in_place(&mut arr, |a, b| a * b);
        arr[0]
    }

    #[inline(always)] fn offset() -> Self { Self::constant(V::offset()) }
    #[inline(always)] fn indexed() -> Self { Self::constant(V::indexed()) }

    // Matches `cmp_eq`, which compares the primal.
    #[inline(always)] fn index_of(self, x: Self::Element) -> Option<usize> { self.value.index_of(x.value) }

    // The scalar factor is itself a jet, so this is the full per-column product
    // against the splatted factor, not a per-slot scale.
    #[inline(always)]
    fn scale(self, factor: Self::Element) -> Self {
        self * Self::splat(factor)
    }

    #[inline(always)] fn scale_c(self, mask: Self::Mask, factor: Self::Element) -> Self { mask.select(self.scale(factor), self) }
    #[inline(always)] fn scale_m(self, src: Self, mask: Self::Mask, factor: Self::Element) -> Self { mask.select(self.scale(factor), src) }
    #[inline(always)] fn scale_z(self, mask: Self::Mask, factor: Self::Element) -> Self { mask.select(self.scale(factor), Self::ZERO) }

    diag_masked!(binary: min, min_c, min_m, min_z; max, max_c, max_m, max_z;);

    // pairwise_sum is a linear rearrange-and-add, so it applies slotwise.
    #[inline(always)]
    fn pairwise_sum(lo: Self, hi: Self) -> Self {
        diag_slots!(Self::ZERO, |k, i| V::pairwise_sum(lo.coefficient(k, i), hi.coefficient(k, i)))
    }

    #[inline(always)]
    fn relaxed_pairwise_sum(lo: Self, hi: Self) -> Self {
        diag_slots!(Self::ZERO, |k, i| V::relaxed_pairwise_sum(
            lo.coefficient(k, i),
            hi.coefficient(k, i)
        ))
    }
}

// =====================================================================================
// SignedVector
// =====================================================================================

#[thermite::no_panic_all]
impl<V: JetFloatVector, const K: usize, const N: usize> NegMasked<V::Mask> for DiagonalJet<V, K, N> {
    // Blend the negation per slot in a single pass, rather than
    // `select(-self, src)` which first builds the whole negated jet.
    #[inline(always)]
    fn neg_c(self, mask: V::Mask) -> Self {
        diag_map!(Self::ZERO, self, |v| v.neg_c(mask))
    }

    #[inline(always)]
    fn neg_m(self, src: Self, mask: V::Mask) -> Self {
        diag_slots!(Self::ZERO, |k, i| mask
            .select(-self.coefficient(k, i), src.coefficient(k, i)))
    }

    #[inline(always)]
    fn neg_z(self, mask: V::Mask) -> Self {
        diag_map!(Self::ZERO, self, |v| mask.select(-v, V::ZERO))
    }
}

#[thermite::no_panic_all]
#[rustfmt::skip]
impl<V: JetFloatVector, const K: usize, const N: usize> SignedVector for DiagonalJet<V, K, N> {
    const NEG_ONE: Self = Self::constant(V::NEG_ONE);
    const MIN_POSITIVE: Self = Self::constant(V::MIN_POSITIVE);

    /// `|x| = sign(x) * x`, so a negative primal negates the WHOLE table, not
    /// just the primal.
    #[inline(always)]
    fn abs(self) -> Self {
        let mut out = self.neg_c(self.value.cmp_lt(V::ZERO));
        // the inner `abs` also clears the sign of `-0.0`
        out.value = <V as SignedVector>::abs(self.value);
        out
    }

    /// Piecewise constant: the derivative is zero everywhere it exists.
    #[inline(always)] fn signum(self) -> Self { Self::constant(self.value.signum()) }

    #[inline(always)] fn is_positive(self) -> Self::Mask { self.value.is_positive() }
    #[inline(always)] fn is_negative(self) -> Self::Mask { self.value.is_negative() }
    #[inline(always)] fn select_negative(self, if_neg: Self, if_pos: Self) -> Self { self.is_negative().select(if_neg, if_pos) }

    #[inline(always)]
    fn copysign(self, sign: Self) -> Self {
        self.neg_c(self.is_negative() ^ sign.is_negative())
    }

    diag_masked!(unary: abs, abs_c, abs_m, abs_z;);
    diag_masked!(binary: copysign, copysign_c, copysign_m, copysign_z;);
}

// =====================================================================================
// FloatVector
// =====================================================================================

#[thermite::no_panic_all]
#[rustfmt::skip]
impl<V: JetFloatVector, const K: usize, const N: usize> FloatVector for DiagonalJet<V, K, N> {
    const HALF: Self = Self::constant(<V as FloatVector>::HALF);
    const NEG_ZERO: Self = Self::constant(<V as FloatVector>::NEG_ZERO);
    const INFINITY: Self = Self::constant(<V as FloatVector>::INFINITY);
    const NEG_INFINITY: Self = Self::constant(<V as FloatVector>::NEG_INFINITY);
    const NAN: Self = Self::constant(<V as FloatVector>::NAN);
    const EPSILON: Self = Self::constant(<V as FloatVector>::EPSILON);

    type ExtendedPrecision = Self;

    // `rcp` and `rsqrt` run the exact per-column recurrences (a true division for
    // the leading coefficient, then a forward solve), never the inner vector's
    // approximate estimates. `false` here is the promise that they are exact.
    const HAS_APPROX_RCP: bool = false;
    const HAS_APPROX_RSQRT: bool = false;

    // Classification looks at the primal alone.
    // A partition: NaN if any part is NaN, else finite or infinite by the value.
    #[inline(always)] fn is_infinite(self) -> Self::Mask { self.value.is_infinite().bitandnot(self.is_nan()) }
    #[inline(always)] fn is_finite(self) -> Self::Mask { self.value.is_finite().bitandnot(self.is_nan()) }
    #[inline(always)]
    fn is_nan(self) -> Self::Mask {
        let mut m = self.value.is_nan();
        let mut k = 0;
        while k < K {
            let mut i = 0;
            while i < N {
                m |= self.deriv[k][i].is_nan();
                i += 1;
            }
            k += 1;
        }
        m
    }
    #[inline(always)] fn is_zero_or_subnormal(self) -> Self::Mask { self.value.is_zero_or_subnormal() }
    #[inline(always)] fn is_normal(self) -> Self::Mask { self.value.is_normal() }
    #[inline(always)] fn is_subnormal(self) -> Self::Mask { self.value.is_subnormal() }

    /// The per-column `s*s = self` recurrence from the parent module, exact to
    /// every order - NOT a first-order chain rule.
    #[inline(always)]
    fn sqrt(self) -> Self {
        DiagonalJet::sqrt(self)
    }

    /// The per-column `u*r = 1` recurrence from the parent module.
    #[inline(always)]
    fn rcp(self) -> Self {
        DiagonalJet::recip(self)
    }

    /// Composed from the two exact recurrences. A direct recurrence would save a
    /// pass, but correctness comes first.
    #[inline(always)]
    fn rsqrt(self) -> Self {
        DiagonalJet::recip(DiagonalJet::sqrt(self))
    }

    // Piecewise constant: the whole table collapses to a constant jet.
    #[inline(always)] fn floor(self) -> Self { Self::constant(self.value.floor()) }
    #[inline(always)] fn ceil(self) -> Self { Self::constant(self.value.ceil()) }
    #[inline(always)] fn round(self) -> Self { Self::constant(self.value.round()) }
    #[inline(always)] fn trunc(self) -> Self { Self::constant(self.value.trunc()) }
    #[inline(always)] fn signed_zero(self) -> Self { Self::constant(self.value.signed_zero()) }

    // fract(x) = x - trunc(x) has derivative 1, so the derivative table passes
    // through unchanged. Avoids the full jet subtract (K*N subtractions of zero)
    // the `self - self.trunc()` form would do.
    #[inline(always)]
    fn fract(self) -> Self {
        let mut out = self;
        out.value = self.value.fract();
        out
    }

    // next_up/next_down only perturb the representation, not the derivatives.
    #[inline(always)]
    fn next_up(self) -> Self {
        let mut out = self;
        out.value = self.value.next_up();
        out
    }

    #[inline(always)]
    fn next_down(self) -> Self {
        let mut out = self;
        out.value = self.value.next_down();
        out
    }

    /// Multiplies the whole table by the sign of `sign`'s primal.
    #[inline(always)]
    fn mul_sign(self, sign: Self) -> Self {
        diag_map!(Self::ZERO, self, |v| v.mul_sign(sign.value))
    }

    #[inline(always)] unsafe fn block_autovectorization(&mut self) {
        unsafe {
            self.value.block_autovectorization();
            let mut k = 0;
            while k < K {
                let mut i = 0;
                while i < N {
                    self.deriv[k][i].block_autovectorization();
                    i += 1;
                }
                k += 1;
            }
        }
    }

    // mix(t) = a*(1 - t) + b*t = a + (b - a)*t, composed through jet arithmetic.
    #[inline(always)] fn mix(self, a: Self, b: Self) -> Self { a + (b - a) * self }

    diag_masked!(unary:
        sqrt, sqrt_c, sqrt_m, sqrt_z;
        rsqrt, rsqrt_c, rsqrt_m, rsqrt_z;
        rcp, rcp_c, rcp_m, rcp_z;
        floor, floor_c, floor_m, floor_z;
        ceil, ceil_c, ceil_m, ceil_z;
        round, round_c, round_m, round_z;
        trunc, trunc_c, trunc_m, trunc_z;
        fract, fract_c, fract_m, fract_z;
        signed_zero, signed_zero_c, signed_zero_m, signed_zero_z;
        next_up, next_up_c, next_up_m, next_up_z;
        next_down, next_down_c, next_down_m, next_down_z;
    );
    diag_masked!(binary: mul_sign, mul_sign_c, mul_sign_m, mul_sign_z;);
}

// =====================================================================================
// JetValue for the jet itself, so towers like DiagonalJet<TaylorJet<V, C>, K, N>
// typecheck
// =====================================================================================

#[thermite::no_panic_all]
impl<V: JetValue, const K: usize, const N: usize> JetValue for DiagonalJet<V, K, N> {
    const VAL_ZERO: Self = Self::ZERO;
    const VAL_ONE: Self = Self::one();

    #[inline(always)]
    fn val_sqrt(self) -> Self {
        DiagonalJet::sqrt(self)
    }

    #[inline(always)]
    fn val_trunc(self) -> Self {
        Self::constant(self.value.val_trunc())
    }
}
/// Runs one of the inner vector's radix (de)interleave engines slot by slot
/// across `M` jets. The engine is passed as a function item, so it inlines.
#[inline(always)]
#[thermite::no_panic]
fn radix_slots<V: JetFloatVector, const K: usize, const N: usize, const M: usize>(
    inputs: [DiagonalJet<V, K, N>; M],
    engine: fn([V; M]) -> [V; M],
) -> [DiagonalJet<V, K, N>; M] {
    let mut out = [DiagonalJet::<V, K, N>::ZERO; M];

    let mut comp = [V::EMPTY; M];
    for m in 0..M {
        comp[m] = inputs[m].value;
    }
    let comp = engine(comp);
    for m in 0..M {
        out[m].value = comp[m];
    }

    for k in 0..K {
        for i in 0..N {
            let mut comp = [V::EMPTY; M];
            for m in 0..M {
                comp[m] = inputs[m].deriv[k][i];
            }
            let comp = engine(comp);
            for m in 0..M {
                out[m].deriv[k][i] = comp[m];
            }
        }
    }
    out
}

// =====================================================================================
// Lane-alternating add/sub (`AddSubExt`). `addsub` is linear in the lane axis and
// leaves the derivative axis alone, so it applies to every slot. The building block
// is `neg_even`, which flips the sign of the even lanes of every slot (exact) via
// the inner vector's `addsub(0, w) = [-w0, w1, -w2, ...]`.
// =====================================================================================

#[inline(always)]
#[thermite::no_panic]
fn neg_even_jet<V: JetFloatVector, const K: usize, const N: usize>(x: DiagonalJet<V, K, N>) -> DiagonalJet<V, K, N> {
    diag_map!(DiagonalJet::<V, K, N>::ZERO, x, |v| V::ZERO.addsub(v))
}
