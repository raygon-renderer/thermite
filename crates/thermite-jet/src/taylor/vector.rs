//! Element and vector-trait integration for [`TaylorJet`].
//!
//! - `TaylorJet<E, C>` (where `E` is a scalar float element) implements
//!   [`Element`]/[`SignedElement`]/[`FloatElement`], so it can be the element
//!   type of a jet vector.
//! - `TaylorJet<V, C>` (where `V` is a real [`FloatVector`]) implements the full
//!   [`GenericVector`] -> [`FloatVector`] stack, with
//!   `Element = TaylorJet<V::Element, C>` and the same mask/lanes as `V`.
//!
//! That is what lets a kernel written once over `V: FloatVector` be instantiated
//! at `TaylorJet<Vector<R>, C>` and hand back derivatives up to order `C - 1`
//! with no change to the kernel.
//!
//! ## What is _not_ componentwise
//!
//! A jet is a truncated Taylor series, not a first-order dual, so several ops
//! deliberately diverge from a per-coefficient lowering:
//!
//! - `sqrt` / `rcp` / `rsqrt` run the exact Taylor recurrences from the parent
//!   module, never a chain rule. Consequently
//!   [`HAS_APPROX_RCP`](FloatVector::HAS_APPROX_RCP) and
//!   [`HAS_APPROX_RSQRT`](FloatVector::HAS_APPROX_RSQRT) are `false`.
//! - `floor`/`ceil`/`round`/`trunc`/`signum`/`signed_zero` are piecewise
//!   constant, so they collapse the whole expansion to a constant jet.
//! - `fract` has derivative 1, so the higher coefficients pass through.
//! - `min`/`max`/`clamp`/`select` move whole jets, keyed on the primal.
//!
//! ## Compile-time splats
//!
//! Building a jet vector from a _compile-time constant_ element (via
//! [`SplatConst`]/[`const_splat!`](thermite::const_splat) and the
//! [`NewVector`]/[`const_new!`](thermite::const_new) machinery) splats the
//! primal correctly and zeroes the higher coefficients. That treats a
//! compile-time constant as having zero derivative, which is correct for every
//! constant the library produces (`ZERO`, `ONE`, `PI`, polynomial coefficients,
//! ...). The runtime [`splat`](GenericVector::splat) and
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
use crate::{JetValue, TaylorJet};

macro_rules! impl_float_consts {
    ($($name:ident),* $(,)?) => {
        impl<V: JetValue + thermite::math::FloatConsts, const C: usize> thermite::math::FloatConsts for TaylorJet<V, C> {
            $(const $name: Self = Self::constant(<V as thermite::math::FloatConsts>::$name);)*
        }
    };
}

/// Marker type splatting a compile-time integer constant as `TaylorJet<E, JC>`
/// (with zero higher coefficients).
pub struct JetIntConst<E, const JC: usize, const VAL: LargeInt>(PhantomData<E>);

/// Marker type splatting a compile-time rational constant `N/D` as
/// `TaylorJet<E, JC>` (with zero higher coefficients).
pub struct JetRatioConst<E, const JC: usize, const NUM: LargeInt, const DEN: LargeInt>(PhantomData<E>);

// =====================================================================================
// Compile-time splat / new machinery (primal correct, higher coefficients zeroed)
// =====================================================================================

/// `SplatConst<V::Element>` carrier extracting the primal of a jet element constant.
struct JetPrimalSplat<E, V, const C: usize>(PhantomData<(E, V)>);

/// `NewConst<V::Element, Lanes>` carrier extracting the per-lane primals of a jet element array.
struct JetPrimalNew<T, V, const C: usize>(PhantomData<(T, V)>);

/// `VectorValue` implementor for per-lane (`new`) construction of jet vectors.
pub struct JetNewImpl;

/// A real [`FloatVector`] usable as the coefficient storage of a [`TaylorJet`]
/// vector.
///
/// Requires the value type to support jet arithmetic ([`JetValue`]), to be a
/// real float vector whose element is itself a [`JetValue`], and to be castable
/// to itself.
pub trait JetFloatVector: JetValue + FloatVector<Element: JetValue> + CastVector<Self> + SwizzleVector {}
impl<V> JetFloatVector for V where V: JetValue + FloatVector<Element: JetValue> + CastVector<V> + SwizzleVector {}

// =====================================================================================
// Missing algebra required by the vector traits (Rem, FMA family, Square, Sum/Product)
// =====================================================================================

// `x % y = x - trunc(x/y) * y`. Treating the integer quotient `k = trunc(x/y)`
// as locally constant gives the correct one-sided derivatives away from the
// jump points, so every coefficient takes the same affine combination.
#[thermite::no_panic_all]
impl<V: JetValue, const C: usize> Rem for TaylorJet<V, C> {
    type Output = Self;

    #[inline(always)]
    fn rem(self, rhs: Self) -> Self {
        let k = (self.c[0] / rhs.c[0]).val_trunc();

        let mut out = self;
        let mut i = 0;
        while i < C {
            // self.c[i] - k * rhs.c[i]
            out.c[i] = k.nmul_adde(rhs.c[i], self.c[i]);
            i += 1;
        }
        out
    }
}

// The jet product is a truncated convolution:
//
//     (self*a)_k = sum_{j<=k} self_j a_{k-j}
//
// so `self*a + b` looks like it needs a separate add. It does not: seeding the
// per-coefficient accumulator with `b_k` folds the addend into the convolution's
// first FMA instead of paying an extra rounded add per coefficient.
//
// The payoff is exact where it matters most. At k = 0 the sum has a single term,
// so the whole operation collapses to ONE fused multiply-add on the inner value
// type: the primal of `jet.mul_add(a, b)` is bit-identical to
// `jet.value().mul_add(a.value(), b.value())`. Higher coefficients still round
// once per product, but every one of those products is itself a true FMA.
//
// `HAS_NATIVE_FMA` therefore forwards the inner type's flag: the trait documents it
// as "uses true fused-multiply-add instructions", which is exactly what this does
// whenever `V` has them. It is NOT a claim that a whole higher coefficient is
// single-rounded, which a k-term convolution cannot be, for any implementation. Note
// this deliberately differs from `thermite-dual`, which hardcodes `false`.
macro_rules! jet_fma {
    ($($name:ident => $neg_b:literal, $prod:ident);* $(;)?) => {
        $(
            #[inline(always)]
            #[thermite::no_panic]
            fn $name(self, a: Self, b: Self) -> Self {
                // Chain order, NOT the outer-product order `Mul` uses. With a
                // loaded addend seeding every accumulator, the outer-product
                // form keeps all C output rows live from the first sweep and
                // LLVM spills the accumulation, turning every row update into
                // a store and the loop goes store-pipe bound. One register accumulator
                // per output stores each coefficient exactly once. The addend
                // seeds the accumulator, so the primal is a single fused step.
                let mut out = Self::ZERO;
                let mut k = 0;
                while k < C {
                    let mut acc = if $neg_b { -b.c[k] } else { b.c[k] };
                    let mut j = 0;
                    while j <= k {
                        acc = self.c[j].$prod(a.c[k - j], acc);
                        j += 1;
                    }
                    out.c[k] = acc;
                    k += 1;
                }
                out
            }
        )*
    };
}

#[thermite::no_panic_all]
impl<V: JetValue, const C: usize> RemAssign for TaylorJet<V, C> {
    #[inline(always)]
    fn rem_assign(&mut self, rhs: Self) {
        *self = *self % rhs;
    }
}

#[thermite::no_panic_all]
#[rustfmt::skip]
impl<V: JetValue, const C: usize> MulAddExt<Self, Self> for TaylorJet<V, C> {
    type Output = Self;

    const HAS_NATIVE_FMA: Tribool = <V as MulAddExt<V, V>>::HAS_NATIVE_FMA;

    jet_fma! {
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
impl<V: JetValue, const C: usize, A, B> MulAddAssignExt<A, B> for TaylorJet<V, C>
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
impl<V: JetValue, const C: usize> Square for TaylorJet<V, C> {
    type Output = Self;

    /// The symmetric convolution `c_k = sum_{j<=k} a_j a_{k-j}`, i.e. the
    /// general product with both operands the same.
    #[inline(always)]
    fn square(self) -> Self {
        self * self
    }
}

#[thermite::no_panic_all]
impl<V: JetValue, const C: usize> Default for TaylorJet<V, C> {
    #[inline(always)]
    fn default() -> Self {
        Self::ZERO
    }
}

impl<V: JetValue, const C: usize> core::iter::Sum for TaylorJet<V, C> {
    #[inline(always)]
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::ZERO, |a, b| a + b)
    }
}

/// Build a `[_; $n]` array from a per-index expression without a closure, so it
/// always inlines under `#[target_feature]`, unlike `core::array::from_fn` /
/// `array::map`, which are only `#[inline]` and can be left out-of-line
/// (dropping the target feature). The body is pasted directly into a `while`
/// loop.
macro_rules! array_each {
    ([$init:expr; $n:expr], |$j:ident| $body:expr) => {{
        let mut out = [$init; $n];
        let mut $j = 0usize;
        while $j < $n {
            out[$j] = $body;
            $j += 1;
        }
        out
    }};
}

impl<V: JetValue, const C: usize> core::iter::Product for TaylorJet<V, C> {
    #[inline(always)]
    fn product<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::one(), |a, b| a * b)
    }
}

// =====================================================================================
// Swizzles
// =====================================================================================

// Lane swizzles apply to every coefficient: the whole expansion moves through
// the same permutation, so a swizzled jet is the jet of the swizzled inputs.
// (The dynamic forms live on `GenericVector`. This impl is the const-index
// surface.)
#[thermite::no_panic_all]
impl<V: JetFloatVector, const C: usize> Swizzle<V::Lanes> for TaylorJet<V, C> {
    #[inline(always)]
    fn swizzle_const<I: SwizzleIndices<V::Lanes>>(self, other: Self) -> Self {
        Self {
            c: array_each!([V::ZERO; C], |k| self.c[k].swizzle_const::<I>(other.c[k])),
        }
    }

    #[inline(always)]
    fn permutev_const<I: SwizzleIndices<V::Lanes>>(self) -> Self {
        Self {
            c: array_each!([V::ZERO; C], |k| self.c[k].permutev_const::<I>()),
        }
    }
}

// =====================================================================================
// Element stack: TaylorJet<E, C> as a scalar element
// =====================================================================================

#[thermite::no_panic_all]
#[rustfmt::skip]
impl<E: JetValue + Element, const C: usize> Element for TaylorJet<E, C> {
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
impl<E: JetValue + SignedElement, const C: usize> SignedElement for TaylorJet<E, C> {
    /// `|x| = sign(x) * x`, so a negative primal negates the whole expansion.
    #[inline(always)]
    fn abs(self) -> Self {
        let mut out = if self.c[0] < E::ZERO { -self } else { self };
        // the inner `abs` also clears the sign of `-0.0`
        out.c[0] = self.c[0].abs();
        out
    }

    /// Piecewise constant: the derivative is zero everywhere it exists.
    #[inline(always)]
    fn signum(self) -> Self {
        Self::constant(self.c[0].signum())
    }
}

impl<E: JetValue + FloatElement, const JC: usize, const VAL: LargeInt> SplatConst<TaylorJet<E, JC>>
    for JetIntConst<E, JC, VAL>
{
    const VALUE: TaylorJet<E, JC> = TaylorJet::constant(<E::ConstInt<VAL> as SplatConst<E>>::VALUE);
}

impl<E: JetValue + FloatElement, const JC: usize, const NUM: LargeInt, const DEN: LargeInt> SplatConst<TaylorJet<E, JC>>
    for JetRatioConst<E, JC, NUM, DEN>
{
    const VALUE: TaylorJet<E, JC> = TaylorJet::constant(<E::ConstRatio<NUM, DEN> as SplatConst<E>>::VALUE);
}

#[thermite::no_panic_all]
#[rustfmt::skip]
impl<E: JetValue + FloatElement, const C: usize> FloatElement for TaylorJet<E, C> {
    /// The exact `sqrt` recurrence, not a chain rule.
    #[inline(always)]
    fn sqrt(this: Self) -> Self {
        TaylorJet::sqrt(this)
    }

    // Piecewise constant: the whole expansion collapses.
    #[inline(always)] fn floor(this: Self) -> Self { Self::constant(E::floor(this.c[0])) }
    #[inline(always)] fn ceil(this: Self) -> Self { Self::constant(E::ceil(this.c[0])) }
    #[inline(always)] fn round(this: Self) -> Self { Self::constant(E::round(this.c[0])) }
    #[inline(always)] fn trunc(this: Self) -> Self { Self::constant(E::trunc(this.c[0])) }

    // fract(x) = x - trunc(x), derivative 1: the higher coefficients pass through.
    #[inline(always)]
    fn fract(this: Self) -> Self {
        let mut out = this;
        out.c[0] = E::fract(this.c[0]);
        out
    }

    // next_up/next_down only perturb the representation, not the derivatives.
    #[inline(always)]
    fn next_up(this: Self) -> Self {
        let mut out = this;
        out.c[0] = E::next_up(this.c[0]);
        out
    }

    #[inline(always)]
    fn next_down(this: Self) -> Self {
        let mut out = this;
        out.c[0] = E::next_down(this.c[0]);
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

    type ConstInt<const VAL: LargeInt> = JetIntConst<E, C, VAL>;
    type ConstRatio<const NUM: LargeInt, const DEN: LargeInt> = JetRatioConst<E, C, NUM, DEN>;
}

// =====================================================================================
// const_default / FloatConsts / HasIsa / Selectable / Interleave
// =====================================================================================

impl<V: JetValue, const C: usize> thermite::const_default::ConstDefault for TaylorJet<V, C> {
    const DEFAULT: Self = Self::ZERO;
}

thermite::for_each_float_const!(impl_float_consts);

unsafe impl<V: thermite::simd::HasIsa, const C: usize> thermite::simd::HasIsa for TaylorJet<V, C> {
    type Native = V::Native;

    const ISA: thermite::isa::InstructionSet = V::ISA;
}

#[thermite::no_panic_all]
impl<V: JetFloatVector, const C: usize> GenericSelectable for TaylorJet<V, C> {
    type SelectableMask = <V as GenericSelectable>::SelectableMask;

    /// Blends whole jets: a selected lane carries its own coefficients along.
    #[inline(always)]
    fn select<M>(mask: M, t: Self, f: Self) -> Self
    where
        Self::SelectableMask: CastMask<M>,
    {
        let mask = <Self::SelectableMask as CastMask<M>>::mask_from(mask);

        Self {
            c: array_each!([V::ZERO; C], |k| mask.select(t.c[k], f.c[k])),
        }
    }
}

#[thermite::no_panic_all]
impl<V: JetFloatVector, const C: usize> Interleave for TaylorJet<V, C> {
    #[inline(always)]
    fn interleave(self, other: Self) -> (Self, Self) {
        let mut lo = Self::ZERO;
        let mut hi = Self::ZERO;
        let mut k = 0;
        while k < C {
            let (a, b) = self.c[k].interleave(other.c[k]);
            lo.c[k] = a;
            hi.c[k] = b;
            k += 1;
        }
        (lo, hi)
    }

    #[inline(always)]
    fn deinterleave(self, other: Self) -> (Self, Self) {
        let mut lo = Self::ZERO;
        let mut hi = Self::ZERO;
        let mut k = 0;
        while k < C {
            let (a, b) = self.c[k].deinterleave(other.c[k]);
            lo.c[k] = a;
            hi.c[k] = b;
            k += 1;
        }
        (lo, hi)
    }
}

// Builds a `TaylorJet<$t, C>` by applying `$f` to each coefficient of `$a` (and `$b`).
macro_rules! map_coeffs {
    ($t:ty, $a:expr, |$x:ident| $f:expr) => {{
        let a = $a;
        let mut c = [<$t as GenericVector>::EMPTY; C];
        thermite::__unroll_small!(const for j < C {
            let $x = a.c[j];
            c[j] = $f;
        });
        TaylorJet { c }
    }};
    ($t:ty, $a:expr, $b:expr, |$x:ident, $y:ident| $f:expr) => {{
        let (a, b) = ($a, $b);
        let mut c = [<$t as GenericVector>::EMPTY; C];
        thermite::__unroll_small!(const for j < C {
            let ($x, $y) = (a.c[j], b.c[j]);
            c[j] = $f;
        });
        TaylorJet { c }
    }};
}

// Block ops apply to every coefficient alike, so a block of a jet is the jet of
// the coefficients' blocks.
#[thermite::no_panic_all]
impl<V, const C: usize> BlockVector for TaylorJet<V, C>
where
    V: JetFloatVector + BlockVector<Block: JetFloatVector>,
{
    type Block = TaylorJet<V::Block, C>;
    type Blocks = V::Blocks;

    const BLOCKS: usize = V::BLOCKS;

    #[inline(always)]
    fn extract_block<const B: usize>(self) -> TaylorJet<V::Block, C> {
        map_coeffs!(V::Block, self, |v| v.extract_block::<B>())
    }

    #[inline(always)]
    fn insert_block<const B: usize>(self, block: TaylorJet<V::Block, C>) -> Self {
        map_coeffs!(V, self, block, |v, b| v.insert_block::<B>(b))
    }

    #[inline(always)]
    fn broadcast_block(block: TaylorJet<V::Block, C>) -> Self {
        map_coeffs!(V, block, |b| V::broadcast_block(b))
    }

    #[inline(always)]
    fn to_blocks(self) -> GenericArray<TaylorJet<V::Block, C>, V::Blocks> {
        let mut out = core::mem::MaybeUninit::<GenericArray<TaylorJet<V::Block, C>, V::Blocks>>::uninit();
        let dst = out.as_mut_ptr().cast::<TaylorJet<V::Block, C>>();

        // `chunks`, not `const for`: nested literal unrolls multiply the expanded source.
        thermite::__unroll_small!(chunks for j < C {
            let d = self.c[j].to_blocks();
            thermite::__unroll_small!(const for i < (V::BLOCKS) {
                // SAFETY: `out` has `BLOCKS` slots of `C` coefficients each.
                unsafe { (&raw mut (*dst.add(i)).c).cast::<V::Block>().add(j).write(d[i]) };
            });
        });

        // SAFETY: every coefficient of every slot was written above.
        unsafe { out.assume_init() }
    }

    #[inline(always)]
    fn from_blocks(blocks: GenericArray<TaylorJet<V::Block, C>, V::Blocks>) -> Self {
        let mut c = [V::EMPTY; C];

        thermite::__unroll_small!(chunks for j < C {
            let mut d = core::mem::MaybeUninit::<GenericArray<V::Block, V::Blocks>>::uninit();
            let d_dst = d.as_mut_ptr().cast::<V::Block>();
            thermite::__unroll_small!(const for i < (V::BLOCKS) {
                // SAFETY: the array has `BLOCKS` slots.
                unsafe { d_dst.add(i).write(blocks[i].c[j]) };
            });

            // SAFETY: every slot was written above.
            c[j] = V::from_blocks(unsafe { d.assume_init() });
        });

        TaylorJet { c }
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
        map_coeffs!(V, self, |v| v.permute_in_blocks_const::<I>())
    }

    #[inline(always)]
    fn shuffle_in_blocks_const<I: SwizzleIndices<<V::Block as GenericVector>::Lanes>>(self, other: Self) -> Self {
        map_coeffs!(V, self, other, |a, b| a.shuffle_in_blocks_const::<I>(b))
    }

    #[inline(always)]
    fn interleave_lower_in_blocks(self, other: Self) -> Self {
        map_coeffs!(V, self, other, |a, b| a.interleave_lower_in_blocks(b))
    }

    #[inline(always)]
    fn interleave_upper_in_blocks(self, other: Self) -> Self {
        map_coeffs!(V, self, other, |a, b| a.interleave_upper_in_blocks(b))
    }

    #[inline(always)]
    fn select_blocks<const PICK: u32>(self, other: Self) -> Self {
        map_coeffs!(V, self, other, |a, b| a.select_blocks::<PICK>(b))
    }
}

/// The lane-sort key: strictly-before by the primal alone. See
/// `thermite::sort::SortKey` for why this is a static trait method and not a
/// closure.
#[thermite::no_panic_all]
impl<V: JetFloatVector, const C: usize> thermite::sort::SortKey<Self> for TaylorJet<V, C> {
    #[inline(always)]
    fn key_lt(a: Self, b: Self) -> V::Mask {
        a.c[0].cmp_lt(b.c[0])
    }
}

impl<E, V: JetFloatVector, const C: usize> SplatConst<V::Element> for JetPrimalSplat<E, V, C>
where
    E: SplatConst<TaylorJet<V::Element, C>>,
{
    const VALUE: V::Element = <E as SplatConst<TaylorJet<V::Element, C>>>::VALUE.c[0];
}

impl<V: JetFloatVector, const C: usize> SplatVector<TaylorJet<V::Element, C>> for TaylorJet<V, C> {
    type Splat<T: SplatConst<TaylorJet<V::Element, C>>> = Self;
}

impl<V: JetFloatVector, const C: usize, E: SplatConst<TaylorJet<V::Element, C>>> VectorValue<E, TaylorJet<V, C>>
    for TaylorJet<V, C>
{
    const VALUE: TaylorJet<V, C> = TaylorJet::constant(const_splat::<V, JetPrimalSplat<E, V, C>>());
}

impl<T, V: JetFloatVector, const C: usize> NewConst<V::Element, V::Lanes> for JetPrimalNew<T, V, C>
where
    T: NewConst<TaylorJet<V::Element, C>, V::Lanes>,
{
    const VALUES: GenericArray<V::Element, V::Lanes> = const {
        let c_vals = T::VALUES;
        let src = c_vals.as_slice();
        let mut out: GenericArray<V::Element, V::Lanes> = unsafe { core::mem::zeroed() };
        let dst = out.as_mut_slice();
        let mut i = 0;
        while i < V::LANES {
            dst[i] = src[i].c[0];
            i += 1;
        }
        core::mem::forget(c_vals);
        out
    };
}

impl<T, V: JetFloatVector, const C: usize> VectorValue<T, TaylorJet<V, C>> for JetNewImpl
where
    T: NewConst<TaylorJet<V::Element, C>, V::Lanes>,
{
    const VALUE: TaylorJet<V, C> = TaylorJet::constant(const_new::<V, V::Lanes, JetPrimalNew<T, V, C>>());
}

impl<V: JetFloatVector, const C: usize> NewVector<TaylorJet<V::Element, C>, V::Lanes> for TaylorJet<V, C> {
    type New<T: NewConst<TaylorJet<V::Element, C>, V::Lanes>> = JetNewImpl;
}

// =====================================================================================
// CastVector
// =====================================================================================

#[thermite::no_panic_all]
impl<FROM, TO, const C: usize> CastVector<TaylorJet<FROM, C>> for TaylorJet<TO, C>
where
    FROM: JetFloatVector + CastVector<TO>,
    TO: JetFloatVector + CastVector<FROM>,
{
    #[inline(always)]
    fn cast_into(self) -> TaylorJet<FROM, C> {
        TaylorJet::<FROM, C>::cast_from(self)
    }

    #[inline(always)]
    fn cast_from(from: TaylorJet<FROM, C>) -> Self {
        Self {
            c: array_each!([TO::ZERO; C], |k| TO::cast_from(from.c[k])),
        }
    }
}

// =====================================================================================
// GenericVector
// =====================================================================================

/// Component-wise: every coefficient lifts alike, so `TaylorJet<f64, C>` broadcasts into
/// `TaylorJet<f64x4, C>` and a `TaylorJet<V, C>` passes through.
#[thermite::no_panic_all]
impl<V, U: Copy, const C: usize> thermite::into_vector::IntoVector<TaylorJet<U, C>> for TaylorJet<V, C>
where
    V: thermite::into_vector::IntoVector<U>,
{
    const IS_VECTOR: bool = V::IS_VECTOR;

    #[inline(always)]
    fn into_vector(self) -> TaylorJet<U, C> {
        const { assert!(C >= 1, "a jet has at least its value") };
        let c0 = self.c[0].into_vector();
        let mut c = [c0; C];
        let mut k = 1;
        while k < C {
            c[k] = self.c[k].into_vector();
            k += 1;
        }
        TaylorJet { c }
    }
}

#[thermite::no_panic_all]
impl<V: JetFloatVector, const C: usize> GenericVector for TaylorJet<V, C> {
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
        V::_enter_tagged("TaylorJet", name)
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
        for i in 0..C {
            self.c[i] = self.c[i]._region_arg(token);
        }
        self
    }

    #[inline(always)]
    #[track_caller]
    fn _region_result(mut self, token: u32) -> Self {
        for i in 0..C {
            self.c[i] = self.c[i]._region_result(token);
        }
        self
    }

    #[inline(always)]
    #[track_caller]
    fn _region_imm(token: u32, imm: core::fmt::Arguments) {
        V::_region_imm(token, imm)
    }

    type Element = TaylorJet<V::Element, C>;

    const EMPTY: Self = Self::ZERO;
    const LANES: usize = V::LANES;
    const IS_COMPOSITE: bool = true;

    type Lanes = V::Lanes;

    type Unsigned = V::Unsigned;
    type Signed = V::Signed;
    type Mask = V::Mask;

    // Every coefficient moves through the same permutation, so a permuted jet is
    // the jet of the permuted inputs.
    #[inline(always)]
    fn permutev(self, indices: Self::Unsigned) -> Self {
        Self {
            c: array_each!([V::ZERO; C], |k| self.c[k].permutev(indices)),
        }
    }

    #[inline(always)]
    fn swizzle(self, other: Self, indices: Self::Unsigned) -> Self {
        Self {
            c: array_each!([V::ZERO; C], |k| self.c[k].swizzle(other.c[k], indices)),
        }
    }

    #[inline(always)]
    fn new<const M: usize>(value: [Self::Element; M]) -> Self
    where
        Const<M>: IntoArrayLength<ArrayLength = Self::Lanes>,
    {
        Self {
            c: array_each!([V::ZERO; C], |k| V::new(array_each!(
                [<V::Element as Element>::ZERO; M],
                |m| value[m].c[k]
            ))),
        }
    }

    #[inline(always)]
    fn into_array(self) -> GenericArray<Self::Element, Self::Lanes> {
        let mut arr = GenericArray::default();
        for i in 0..Self::LANES {
            arr[i] = TaylorJet {
                c: array_each!([<V::Element as Element>::ZERO; C], |k| self.c[k].extractv(i)),
            };
        }
        arr
    }

    #[inline(always)]
    fn splat(value: Self::Element) -> Self {
        Self {
            c: array_each!([V::ZERO; C], |k| V::splat(value.c[k])),
        }
    }

    #[inline(always)]
    fn single(value: Self::Element) -> Self {
        Self {
            c: array_each!([V::ZERO; C], |k| V::single(value.c[k])),
        }
    }

    // The deinterleave engine has no aligned variant, so `load`/`store` (and the
    // `load_aligned`/`store_aligned` defaults through them) take the unaligned path.
    #[inline(always)]
    unsafe fn load(ptr: *const Self::Element) -> Self {
        unsafe { Self::load_unaligned(ptr) }
    }

    /// A jet element is `#[repr(C)]` over `C` floats, so one lane-wide load of
    /// jets is exactly `C` interleaved float streams, handed straight to the
    /// inner vector's tuned deinterleave engine rather than a scalar lane walk.
    #[inline(always)]
    unsafe fn load_unaligned(ptr: *const Self::Element) -> Self {
        Self {
            c: unsafe { V::load_deinterleaved::<C>(ptr as *const V::Element) },
        }
    }

    #[inline(always)]
    unsafe fn load_streaming(ptr: *const Self::Element) -> Self {
        unsafe { Self::load(ptr) }
    }

    /// `M` interleaved jet streams are `M * C` interleaved float streams, and
    /// `M * C` is not expressible as a const parameter on stable, so this walks
    /// whole elements. The `M == 1` case (which is what `load`/`load_unaligned`
    /// use) takes the vectorized path above instead.
    #[inline(always)]
    unsafe fn load_deinterleaved<const M: usize>(ptr: *const Self::Element) -> [Self; M] {
        let mut out = [Self::EMPTY; M];
        for i in 0..Self::LANES {
            for (m, slot) in out.iter_mut().enumerate() {
                *slot = slot.insertv(i, unsafe { ptr.add(i * M + m).read() });
            }
        }
        out
    }

    /// The exact inverse of [`load_deinterleaved`](Self::load_deinterleaved).
    #[inline(always)]
    unsafe fn store_interleaved<const M: usize>(ptr: *mut Self::Element, values: [Self; M]) {
        for i in 0..Self::LANES {
            for (m, v) in values.iter().enumerate() {
                unsafe { ptr.add(i * M + m).write(v.extractv(i)) };
            }
        }
    }

    #[inline(always)]
    unsafe fn load_m(src: Self, mask: Self::Mask, ptr: *const Self::Element) -> Self {
        let flags = mask.select(<V::Signed as NumericVector>::ONE, <V::Signed as NumericVector>::ZERO);
        let zero = <<V::Signed as GenericVector>::Element as Element>::ZERO;
        let mut out = src;
        for i in 0..Self::LANES {
            if flags.extractv(i) != zero {
                // `wrapping_add`: `ptr` may lie outside the allocation when its
                // leading lanes are masked off.
                out = out.insertv(i, unsafe { ptr.wrapping_add(i).read() });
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
        unsafe { V::store_interleaved::<C>(ptr as *mut V::Element, self.c) }
    }

    /// Interleaved in registers (`interleave_radix::<C>` is the AoS order), then `C`
    /// non-temporal inner stores. Needs whole-vector alignment.
    #[inline(always)]
    unsafe fn store_streaming(self, ptr: *mut Self::Element) {
        let ptr = ptr as *mut V::Element;
        let out = V::interleave_radix::<C>(self.c);
        let mut k = 0;
        while k < C {
            unsafe { out[k].store_streaming(ptr.add(k * V::LANES)) };
            k += 1;
        }
    }

    #[inline(always)]
    fn interleave_by<const GROUP: usize>(self, other: Self) -> (Self, Self) {
        let mut lo = Self::ZERO;
        let mut hi = Self::ZERO;
        let mut k = 0;
        while k < C {
            let (a, b) = self.c[k].interleave_by::<GROUP>(other.c[k]);
            lo.c[k] = a;
            hi.c[k] = b;
            k += 1;
        }
        (lo, hi)
    }

    #[inline(always)]
    fn deinterleave_by<const GROUP: usize>(self, other: Self) -> (Self, Self) {
        let mut lo = Self::ZERO;
        let mut hi = Self::ZERO;
        let mut k = 0;
        while k < C {
            let (a, b) = self.c[k].deinterleave_by::<GROUP>(other.c[k]);
            lo.c[k] = a;
            hi.c[k] = b;
            k += 1;
        }
        (lo, hi)
    }

    // `M` is the radix (input count) and `C` is the coefficient count. Each
    // coefficient is radix-interleaved independently across the `M` inputs.
    #[inline(always)]
    fn interleave_radix<const M: usize>(inputs: [Self; M]) -> [Self; M] {
        let mut out = [Self::EMPTY; M];
        for k in 0..C {
            let mut comp = [V::EMPTY; M];
            for i in 0..M {
                comp[i] = inputs[i].c[k];
            }
            let comp = V::interleave_radix::<M>(comp);
            for i in 0..M {
                out[i].c[k] = comp[i];
            }
        }
        out
    }

    #[inline(always)]
    fn deinterleave_radix<const M: usize>(inputs: [Self; M]) -> [Self; M] {
        let mut out = [Self::EMPTY; M];
        for k in 0..C {
            let mut comp = [V::EMPTY; M];
            for i in 0..M {
                comp[i] = inputs[i].c[k];
            }
            let comp = V::deinterleave_radix::<M>(comp);
            for i in 0..M {
                out[i].c[k] = comp[i];
            }
        }
        out
    }

    #[inline(always)]
    fn deinterleave_radix_by<const M: usize, const GROUP: usize>(inputs: [Self; M]) -> [Self; M] {
        let mut out = [Self::EMPTY; M];
        for k in 0..C {
            let mut comp = [V::EMPTY; M];
            for i in 0..M {
                comp[i] = inputs[i].c[k];
            }
            let comp = V::deinterleave_radix_by::<M, GROUP>(comp);
            for i in 0..M {
                out[i].c[k] = comp[i];
            }
        }
        out
    }

    #[inline(always)]
    fn interleave_radix_by<const M: usize, const GROUP: usize>(inputs: [Self; M]) -> [Self; M] {
        let mut out = [Self::EMPTY; M];
        for k in 0..C {
            let mut comp = [V::EMPTY; M];
            for i in 0..M {
                comp[i] = inputs[i].c[k];
            }
            let comp = V::interleave_radix_by::<M, GROUP>(comp);
            for i in 0..M {
                out[i].c[k] = comp[i];
            }
        }
        out
    }

    #[inline(always)]
    unsafe fn store_masked(self, mask: Self::Mask, ptr: *mut Self::Element) {
        let flags = mask.select(<V::Signed as NumericVector>::ONE, <V::Signed as NumericVector>::ZERO);
        let zero = <<V::Signed as GenericVector>::Element as Element>::ZERO;
        for i in 0..Self::LANES {
            if flags.extractv(i) != zero {
                unsafe { ptr.wrapping_add(i).write(self.extractv(i)) }; // see `load_m`
            }
        }
    }

    #[inline(always)]
    #[may_panic]
    unsafe fn lookup_unchecked(values: &[Self::Element], indices: Self::Unsigned) -> Self {
        let mut res = Self::EMPTY;
        for i in 0..Self::LANES {
            let Ok(idx) = indices.extractv(i).try_into() else {
                panic!("Index out of bounds for usize");
            };
            res = res.insertv(i, values[idx]);
        }
        res
    }

    #[inline(always)]
    fn broadcast<const I: usize>(self) -> Self {
        Self {
            c: array_each!([V::ZERO; C], |k| V::broadcast::<I>(self.c[k])),
        }
    }

    #[inline(always)]
    fn broadcastv(self, idx: usize) -> Self {
        Self {
            c: array_each!([V::ZERO; C], |k| self.c[k].broadcastv(idx)),
        }
    }

    #[inline(always)]
    fn extract<const I: usize>(self) -> Self::Element {
        TaylorJet {
            c: array_each!([<V::Element as Element>::ZERO; C], |k| V::extract::<I>(self.c[k])),
        }
    }

    #[inline(always)]
    fn extractv(self, idx: usize) -> Self::Element {
        TaylorJet {
            c: array_each!([<V::Element as Element>::ZERO; C], |k| self.c[k].extractv(idx)),
        }
    }

    #[inline(always)]
    fn insert<const I: usize>(self, value: Self::Element) -> Self {
        Self {
            c: array_each!([V::ZERO; C], |k| V::insert::<I>(self.c[k], value.c[k])),
        }
    }

    #[inline(always)]
    fn insertv(self, idx: usize, value: Self::Element) -> Self {
        Self {
            c: array_each!([V::ZERO; C], |k| self.c[k].insertv(idx, value.c[k])),
        }
    }

    #[inline(always)]
    fn reverse(self) -> Self {
        Self {
            c: array_each!([V::ZERO; C], |k| self.c[k].reverse()),
        }
    }

    #[inline(always)]
    fn swap_bytes(self) -> Self {
        Self {
            c: array_each!([V::ZERO; C], |k| self.c[k].swap_bytes()),
        }
    }

    #[inline(always)]
    fn zz(self, mask: Self::Mask) -> Self {
        Self {
            c: array_each!([V::ZERO; C], |k| self.c[k].zz(mask)),
        }
    }

    #[inline(always)]
    fn nz(self, mask: Self::Mask) -> Self {
        Self {
            c: array_each!([V::ZERO; C], |k| self.c[k].nz(mask)),
        }
    }

    // The compaction family is pure lane movement driven by `mask` alone, so
    // every coefficient takes the same permutation and the expansion survives
    // it intact. That includes `compress_m`, whose keep-lanes are chosen by the
    // population count of the shared mask and so land identically in each
    // coefficient.
    #[inline(always)]
    fn compress(self, mask: Self::Mask) -> Self {
        Self {
            c: array_each!([V::ZERO; C], |k| self.c[k].compress(mask)),
        }
    }

    #[inline(always)]
    fn compress_z(self, mask: Self::Mask) -> Self {
        Self {
            c: array_each!([V::ZERO; C], |k| self.c[k].compress_z(mask)),
        }
    }

    #[inline(always)]
    fn compress_m(self, src: Self, mask: Self::Mask) -> Self {
        Self {
            c: array_each!([V::ZERO; C], |k| self.c[k].compress_m(src.c[k], mask)),
        }
    }

    #[inline(always)]
    fn expand(self, mask: Self::Mask) -> Self {
        Self {
            c: array_each!([V::ZERO; C], |k| self.c[k].expand(mask)),
        }
    }

    #[inline(always)]
    fn expand_z(self, mask: Self::Mask) -> Self {
        Self {
            c: array_each!([V::ZERO; C], |k| self.c[k].expand_z(mask)),
        }
    }

    #[inline(always)]
    fn expand_m(self, src: Self, mask: Self::Mask) -> Self {
        Self {
            c: array_each!([V::ZERO; C], |k| self.c[k].expand_m(src.c[k], mask)),
        }
    }

    #[inline(always)]
    fn align<const OFFSET: usize>(self, other: Self) -> Self {
        Self {
            c: array_each!([V::ZERO; C], |k| self.c[k].align::<OFFSET>(other.c[k])),
        }
    }

    // Every coefficient aligns through `V`, so this is only as native as `V` is.
    const HAS_NATIVE_ALIGN: bool = V::HAS_NATIVE_ALIGN;

    #[inline(always)]
    #[may_panic]
    fn map<F>(mut self, f: F) -> Self
    where
        F: Fn(Self::Element) -> Self::Element,
    {
        for i in 0..Self::LANES {
            self = self.insertv(i, f(self.extractv(i)));
        }
        self
    }

    #[inline(always)]
    #[may_panic]
    fn fold<F>(self, mut init: Self::Element, f: F) -> Self::Element
    where
        F: Fn(Self::Element, Self::Element) -> Self::Element,
    {
        for i in 0..Self::LANES {
            init = f(init, self.extractv(i));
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
        for i in 1..Self::LANES {
            result = f(result, self.extractv(i));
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
// Masked variants of the operator traits (select-based, like thermite-dual)
// =====================================================================================

macro_rules! impl_masked_fma {
    ($($m:ident, $c:ident, $mm:ident, $z:ident, $ac:ident, $am:ident, $az:ident;)*) => {
        #[thermite::no_panic_all]
        impl<V: JetFloatVector, const C: usize, A, B> thermite::vector::ops::MulAddExtMasked<V::Mask, A, B>
            for TaylorJet<V, C>
        where
            TaylorJet<V, C>: MulAddExt<A, B, Output = Self>,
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
        impl<V: JetFloatVector, const C: usize, A, B> thermite::vector::ops::MulAddAssignExtMasked<V::Mask, A, B>
            for TaylorJet<V, C>
        where
            TaylorJet<V, C>: MulAddExt<A, B, Output = Self>,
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
impl<V: JetFloatVector, const C: usize> PartialOrdVector for TaylorJet<V, C> {
    #[inline(always)] fn cmp_eq(self, other: Self) -> Self::Mask { self.c[0].cmp_eq(other.c[0]) }
    #[inline(always)] fn cmp_ne(self, other: Self) -> Self::Mask { self.c[0].cmp_ne(other.c[0]) }
    #[inline(always)] fn cmp_lt(self, other: Self) -> Self::Mask { self.c[0].cmp_lt(other.c[0]) }
    #[inline(always)] fn cmp_gt(self, other: Self) -> Self::Mask { self.c[0].cmp_gt(other.c[0]) }
    #[inline(always)] fn cmp_le(self, other: Self) -> Self::Mask { self.c[0].cmp_le(other.c[0]) }
    #[inline(always)] fn cmp_ge(self, other: Self) -> Self::Mask { self.c[0].cmp_ge(other.c[0]) }
}

macro_rules! impl_masked_binop {
    ($($trait:ident, $assign:ident, $masked:ident, $assign_masked:ident, $m:ident, $c:ident, $mm:ident, $z:ident,
       $ac:ident, $am:ident, $az:ident;)*) => {$(
        #[thermite::no_panic_all]
        impl<V: JetFloatVector, const C: usize, Rhs> thermite::vector::ops::$masked<V::Mask, Rhs> for TaylorJet<V, C>
        where
            TaylorJet<V, C>: core::ops::$trait<Rhs, Output = Self>,
        {
            #[inline(always)]
            fn $c(self, mask: V::Mask, rhs: Rhs) -> Self { mask.select(self.$m(rhs), self) }
            #[inline(always)]
            fn $mm(self, src: Self, mask: V::Mask, rhs: Rhs) -> Self { mask.select(self.$m(rhs), src) }
            #[inline(always)]
            fn $z(self, mask: V::Mask, rhs: Rhs) -> Self { mask.select(self.$m(rhs), Self::EMPTY) }
        }

        #[thermite::no_panic_all]
        impl<V: JetFloatVector, const C: usize, Rhs> thermite::vector::ops::$assign_masked<V::Mask, Rhs>
            for TaylorJet<V, C>
        where
            TaylorJet<V, C>: core::ops::$trait<Rhs, Output = Self> + core::ops::$assign<Rhs>,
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
impl<V: JetFloatVector, const C: usize> SquareMasked<V::Mask> for TaylorJet<V, C> {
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
impl<V: JetFloatVector, const C: usize> AddSubExt for TaylorJet<V, C> {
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
macro_rules! jet_masked {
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
impl<V: JetFloatVector, const C: usize> AddSubExtMasked<V::Mask> for TaylorJet<V, C> {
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
impl<V: JetFloatVector, const C: usize> NumericVector for TaylorJet<V, C> {
    // The integer conversions are primal-only in both directions: an integer has no
    // derivative, so converting one in yields a constant jet, and converting out
    // reads the primal alone.
    #[inline(always)]
    fn to_signed_integer(self) -> Self::Signed {
        self.c[0].to_signed_integer()
    }

    #[inline(always)]
    fn from_signed_integer(v: Self::Signed) -> Self {
        Self::constant(V::from_signed_integer(v))
    }

    #[inline(always)]
    fn to_unsigned_integer(self) -> Self::Unsigned {
        self.c[0].to_unsigned_integer()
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

    #[inline(always)] fn is_zero(self) -> Self::Mask { self.c[0].is_zero() }
    #[inline(always)] fn is_all_zero(self) -> bool { self.c[0].is_all_zero() }

    // Ordered by the primal, and the winner's whole expansion comes with it.
    #[inline(always)] fn min(self, other: Self) -> Self { self.cmp_lt(other).select(self, other) }
    #[inline(always)] fn max(self, other: Self) -> Self { self.cmp_gt(other).select(self, other) }

    // Lane sorts are keyed on the PRIMAL alone: each compare-exchange derives its
    // routing mask from `c[0]` and moves every coefficient through the same
    // permutation and select (`thermite::sort::sort_lanes_by_key`), so a sorted jet
    // is the jet of the sorted inputs. Widths past the network ladder take the
    // scalar walk (whose composite `PartialOrd` tie-breaks by higher coefficients -
    // ties by key are unspecified order either way).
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

    // Compare the primal against both bounds once, then select per coefficient,
    // rather than `self.max(min).min(max)` which builds an intermediate jet and
    // recompares it.
    #[inline(always)]
    fn clamp(self, min: Self, max: Self) -> Self {
        let is_lt = self.c[0].cmp_lt(min.c[0]);
        let is_gt = self.c[0].cmp_gt(max.c[0]);

        Self {
            c: array_each!([V::ZERO; C], |k| is_lt.select(min.c[k], is_gt.select(max.c[k], self.c[k]))),
        }
    }

    // Ordering of a jet is by its primal, so reduce the primal in SIMD, find
    // its lane with `index_of`, then extract that lane's whole expansion,
    // never a scalar per-lane comparison. The extremum always comes from a
    // lane (NaN included), so the `unwrap_or` never fires.
    #[inline(always)]
    fn min_element(self) -> Self::Element {
        self.extractv(self.c[0].index_of(self.c[0].min_element()).unwrap_or(0))
    }

    #[inline(always)]
    fn max_element(self) -> Self::Element {
        self.extractv(self.c[0].index_of(self.c[0].max_element()).unwrap_or(0))
    }

    // One primal reduction for both ends.
    #[inline(always)]
    fn min_max_element(self) -> (Self::Element, Self::Element) {
        let (lo, hi) = self.c[0].min_max_element();
        (
            self.extractv(self.c[0].index_of(lo).unwrap_or(0)),
            self.extractv(self.c[0].index_of(hi).unwrap_or(0)),
        )
    }

    // Sum is linear, so it commutes with the coefficient split: reduce each
    // coefficient with the inner vector's native horizontal sum rather than
    // extracting and folding `LANES` scalar jets.
    #[inline(always)]
    fn sum_elements(self) -> Self::Element {
        TaylorJet {
            c: array_each!([<V::Element as Element>::ZERO; C], |k| self.c[k].sum_elements()),
        }
    }

    // Same linearity as `sum_elements`.
    #[inline(always)]
    fn prefix_sum(self) -> Self {
        Self {
            c: array_each!([V::ZERO; C], |k| self.c[k].prefix_sum()),
        }
    }

    #[inline(always)]
    fn reverse_prefix_sum(self) -> Self {
        Self {
            c: array_each!([V::ZERO; C], |k| self.c[k].reverse_prefix_sum()),
        }
    }

    // min/max are _not_ componentwise: a jet is ordered by its primal and the
    // winner's coefficients come with it, so scanning each coefficient separately
    // would pair a primal from one lane with coefficients from another. Run the
    // ladder over whole jets instead, on `Self::min`/`Self::max` above.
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

    // Product is a convolution across lanes, not a componentwise multiply, so it
    // needs real jet multiplications. A log-depth tree reduction shortens the
    // dependency chain versus a sequential fold.
    #[inline(always)]
    fn prod_elements(self) -> Self::Element {
        let mut arr = self.into_array();
        reduce_in_place(&mut arr, |a, b| a * b);
        arr[0]
    }

    #[inline(always)] fn offset() -> Self { Self::constant(V::offset()) }
    #[inline(always)] fn indexed() -> Self { Self::constant(V::indexed()) }

    // Matches `cmp_eq`, which compares the primal.
    #[inline(always)] fn index_of(self, x: Self::Element) -> Option<usize> { self.c[0].index_of(x.c[0]) }

    // The scalar factor is itself a jet, so this is the full truncated product
    // against the splatted factor, not a per-coefficient scale.
    #[inline(always)]
    fn scale(self, factor: Self::Element) -> Self {
        self * Self::splat(factor)
    }

    #[inline(always)] fn scale_c(self, mask: Self::Mask, factor: Self::Element) -> Self { mask.select(self.scale(factor), self) }
    #[inline(always)] fn scale_m(self, src: Self, mask: Self::Mask, factor: Self::Element) -> Self { mask.select(self.scale(factor), src) }
    #[inline(always)] fn scale_z(self, mask: Self::Mask, factor: Self::Element) -> Self { mask.select(self.scale(factor), Self::ZERO) }

    jet_masked!(binary: min, min_c, min_m, min_z; max, max_c, max_m, max_z;);

    // pairwise_sum is a linear rearrange-and-add, so it applies coefficientwise.
    #[inline(always)]
    fn pairwise_sum(lo: Self, hi: Self) -> Self {
        Self {
            c: array_each!([V::ZERO; C], |k| V::pairwise_sum(lo.c[k], hi.c[k])),
        }
    }

    #[inline(always)]
    fn relaxed_pairwise_sum(lo: Self, hi: Self) -> Self {
        Self {
            c: array_each!([V::ZERO; C], |k| V::relaxed_pairwise_sum(lo.c[k], hi.c[k])),
        }
    }
}

// =====================================================================================
// SignedVector
// =====================================================================================

#[thermite::no_panic_all]
impl<V: JetFloatVector, const C: usize> NegMasked<V::Mask> for TaylorJet<V, C> {
    // Blend the negation per coefficient in a single pass, rather than
    // `select(-self, src)` which first builds the whole negated jet and then
    // blends it.
    #[inline(always)]
    fn neg_c(self, mask: V::Mask) -> Self {
        Self {
            c: array_each!([V::ZERO; C], |k| self.c[k].neg_c(mask)),
        }
    }

    #[inline(always)]
    fn neg_m(self, src: Self, mask: V::Mask) -> Self {
        Self {
            c: array_each!([V::ZERO; C], |k| mask.select(-self.c[k], src.c[k])),
        }
    }

    #[inline(always)]
    fn neg_z(self, mask: V::Mask) -> Self {
        Self {
            c: array_each!([V::ZERO; C], |k| mask.select(-self.c[k], V::ZERO)),
        }
    }
}

#[thermite::no_panic_all]
#[rustfmt::skip]
impl<V: JetFloatVector, const C: usize> SignedVector for TaylorJet<V, C> {
    const NEG_ONE: Self = Self::constant(V::NEG_ONE);
    const MIN_POSITIVE: Self = Self::constant(V::MIN_POSITIVE);

    /// `|x| = sign(x) * x`, so a negative primal negates the WHOLE expansion, not
    /// just the primal.
    #[inline(always)]
    fn abs(self) -> Self {
        let mut out = self.neg_c(self.c[0].cmp_lt(V::ZERO));
        // the inner `abs` also clears the sign of `-0.0`
        out.c[0] = <V as SignedVector>::abs(self.c[0]);
        out
    }

    /// Piecewise constant: the derivative is zero everywhere it exists.
    #[inline(always)] fn signum(self) -> Self { Self::constant(self.c[0].signum()) }

    #[inline(always)] fn is_positive(self) -> Self::Mask { self.c[0].is_positive() }
    #[inline(always)] fn is_negative(self) -> Self::Mask { self.c[0].is_negative() }
    #[inline(always)] fn select_negative(self, if_neg: Self, if_pos: Self) -> Self { self.is_negative().select(if_neg, if_pos) }

    #[inline(always)]
    fn copysign(self, sign: Self) -> Self {
        self.neg_c(self.is_negative() ^ sign.is_negative())
    }

    jet_masked!(unary: abs, abs_c, abs_m, abs_z;);
    jet_masked!(binary: copysign, copysign_c, copysign_m, copysign_z;);
}

// =====================================================================================
// FloatVector
// =====================================================================================

#[thermite::no_panic_all]
#[rustfmt::skip]
impl<V: JetFloatVector, const C: usize> FloatVector for TaylorJet<V, C> {
    const HALF: Self = Self::constant(<V as FloatVector>::HALF);
    const NEG_ZERO: Self = Self::constant(<V as FloatVector>::NEG_ZERO);
    const INFINITY: Self = Self::constant(<V as FloatVector>::INFINITY);
    const NEG_INFINITY: Self = Self::constant(<V as FloatVector>::NEG_INFINITY);
    const NAN: Self = Self::constant(<V as FloatVector>::NAN);
    const EPSILON: Self = Self::constant(<V as FloatVector>::EPSILON);

    type ExtendedPrecision = Self;

    // `rcp` and `rsqrt` run the exact Taylor recurrences (a true division for the
    // leading coefficient, then a forward solve), never the inner vector's
    // approximate estimates. `false` here is the promise that they are exact.
    const HAS_APPROX_RCP: bool = false;
    const HAS_APPROX_RSQRT: bool = false;

    // Classification looks at the primal alone.
    // A partition: NaN if any coefficient is NaN, else finite or infinite by `c[0]`.
    #[inline(always)] fn is_infinite(self) -> Self::Mask { self.c[0].is_infinite().bitandnot(self.is_nan()) }
    #[inline(always)] fn is_finite(self) -> Self::Mask { self.c[0].is_finite().bitandnot(self.is_nan()) }
    #[inline(always)]
    fn is_nan(self) -> Self::Mask {
        let mut m = self.c[0].is_nan();
        let mut k = 1;
        while k < C {
            m |= self.c[k].is_nan();
            k += 1;
        }
        m
    }
    #[inline(always)] fn is_zero_or_subnormal(self) -> Self::Mask { self.c[0].is_zero_or_subnormal() }
    #[inline(always)] fn is_normal(self) -> Self::Mask { self.c[0].is_normal() }
    #[inline(always)] fn is_subnormal(self) -> Self::Mask { self.c[0].is_subnormal() }

    /// The `s*s = self` recurrence from the parent module, exact to every order -
    /// NOT a first-order chain rule, which would be wrong past order 1.
    #[inline(always)]
    fn sqrt(self) -> Self {
        TaylorJet::sqrt(self)
    }

    /// The `u*r = 1` recurrence from the parent module, exact to every order.
    #[inline(always)]
    fn rcp(self) -> Self {
        TaylorJet::recip(self)
    }

    /// Composed from the two exact recurrences. A direct recurrence would save a
    /// pass, but correctness comes first.
    #[inline(always)]
    fn rsqrt(self) -> Self {
        TaylorJet::recip(TaylorJet::sqrt(self))
    }

    // Piecewise constant: the whole expansion collapses to a constant jet.
    #[inline(always)] fn floor(self) -> Self { Self::constant(self.c[0].floor()) }
    #[inline(always)] fn ceil(self) -> Self { Self::constant(self.c[0].ceil()) }
    #[inline(always)] fn round(self) -> Self { Self::constant(self.c[0].round()) }
    #[inline(always)] fn trunc(self) -> Self { Self::constant(self.c[0].trunc()) }
    #[inline(always)] fn signed_zero(self) -> Self { Self::constant(self.c[0].signed_zero()) }

    // fract(x) = x - trunc(x) has derivative 1, so the higher coefficients pass
    // through unchanged. Avoids the full jet subtract (C - 1 subtractions of zero)
    // the `self - self.trunc()` form would do.
    #[inline(always)]
    fn fract(self) -> Self {
        let mut out = self;
        out.c[0] = self.c[0].fract();
        out
    }

    // next_up/next_down only perturb the representation, not the derivatives.
    #[inline(always)]
    fn next_up(self) -> Self {
        let mut out = self;
        out.c[0] = self.c[0].next_up();
        out
    }

    #[inline(always)]
    fn next_down(self) -> Self {
        let mut out = self;
        out.c[0] = self.c[0].next_down();
        out
    }

    /// Multiplies the whole expansion by the sign of `sign`'s primal.
    #[inline(always)]
    fn mul_sign(self, sign: Self) -> Self {
        Self {
            c: array_each!([V::ZERO; C], |k| self.c[k].mul_sign(sign.c[0])),
        }
    }

    #[inline(always)] unsafe fn block_autovectorization(&mut self) {
        unsafe {
            for k in 0..C {
                self.c[k].block_autovectorization();
            }
        }
    }

    // mix(t) = a*(1 - t) + b*t = a + (b - a)*t, composed through jet arithmetic.
    #[inline(always)] fn mix(self, a: Self, b: Self) -> Self { a + (b - a) * self }

    jet_masked!(unary:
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
    jet_masked!(binary: mul_sign, mul_sign_c, mul_sign_m, mul_sign_z;);
}

// =====================================================================================
// JetValue for the jet itself, so towers like TaylorJet<TaylorJet<V, C>, D> typecheck
// =====================================================================================

#[thermite::no_panic_all]
impl<V: JetValue, const C: usize> JetValue for TaylorJet<V, C> {
    const VAL_ZERO: Self = Self::ZERO;
    const VAL_ONE: Self = Self::one();

    #[inline(always)]
    fn val_sqrt(self) -> Self {
        TaylorJet::sqrt(self)
    }

    #[inline(always)]
    fn val_trunc(self) -> Self {
        Self::constant(self.c[0].val_trunc())
    }
}

// =====================================================================================
// Lane-alternating add/sub (`AddSubExt`). `addsub` is linear in the lane axis and
// leaves the derivative axis alone, so it applies to every coefficient. The building
// block is `neg_even`, which flips the sign of the even lanes of every coefficient
// (exact) via the inner vector's `addsub(0, w) = [-w0, w1, -w2, ...]`.
// =====================================================================================

#[inline(always)]
#[thermite::no_panic]
fn neg_even_jet<V: JetFloatVector, const C: usize>(x: TaylorJet<V, C>) -> TaylorJet<V, C> {
    TaylorJet {
        c: array_each!([V::ZERO; C], |k| V::ZERO.addsub(x.c[k])),
    }
}
