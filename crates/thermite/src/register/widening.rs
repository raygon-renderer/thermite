//! Widening multiplication at the register layer: [`WideningMulRegister`] (pair of
//! double-width products) and [`DotAddRegister`] (grouped products accumulated into wider
//! lanes), each with its lane-wise body and `ArrayRegister` delegation, and the portable
//! body of the lane-preserving `IntegerRegister::mul_low_halves`. Native registers override
//! them per backend with hand-tuned `arch::` functions.

use generic_array::typenum;

use super::{CoreRegister, IntegerRegister, Storage, array::ArrayRegister};
use crate::{
    element::{IntegerElement, WideningElement},
    widening::{EvenOdd, LoHi, WideningLayout, WideningMode, is_lo_hi},
};

// Same shape as the SAD traits: implemented on the narrow register, generic over the wide
// output register `W` of the same total width (`LANES / 2` lanes). The lane-count relation
// is not in the bounds. The per-backend macros and the `Simd` slot bounds pin the exact
// output register. A 1-lane input (the scalar backend's `xN` slots) has no odd or high
// product, so that half of the pair is zero.

/// Lane-wise widening multiply: `a[i] * b[i]` with each product twice as wide, returned as
/// two registers of `W` whose layout is picked by a [`WideningMode`] (see
/// [`crate::widening`]).
///
/// Products cannot overflow `W`'s element, so the result is exact for every input.
pub trait WideningMulRegister<W>: IntegerRegister<Element: WideningElement>
where
    W: IntegerRegister<Element = <Self::Element as WideningElement>::Wide>,
{
    /// The layout [`Native`](crate::widening::Native) resolves to on this register:
    /// [`EvenOdd`](WideningLayout::EvenOdd) or [`LoHi`](WideningLayout::LoHi), never
    /// [`Native`](WideningLayout::Native).
    const NATIVE_WIDENING: WideningLayout;

    fn widening_mul<M: WideningMode>(a: Storage<Self>, b: Storage<Self>) -> (Storage<W>, Storage<W>);
}

/// Lane-wise body: the correctness floor, and the scalar backend's oracle. Missing input
/// lanes (an input with fewer than `2 * W::LANES` lanes) give zero products.
#[inline(always)]
pub(crate) fn widening_mul_lanes<C, W, M>(a: Storage<C>, b: Storage<C>) -> (Storage<W>, Storage<W>)
where
    C: WideningMulRegister<W>,
    W: IntegerRegister<Element = <C::Element as WideningElement>::Wide>,
    M: WideningMode,
{
    let lo_hi = const { is_lo_hi(M::LAYOUT, C::NATIVE_WIDENING) };

    let (a, b) = (C::as_slice(&a), C::as_slice(&b));
    let n = a.len();

    let mut out0 = W::EMPTY;
    let mut out1 = W::EMPTY;
    {
        let o0 = W::as_mut_slice(&mut out0);
        let o1 = W::as_mut_slice(&mut out1);
        let m = o0.len();

        let mut j = 0;
        while j < m {
            let (i0, i1) = if lo_hi { (j, m + j) } else { (2 * j, 2 * j + 1) };
            if i0 < n {
                o0[j] = a[i0].widen() * b[i0].widen();
            }
            if i1 < n {
                o1[j] = a[i1].widen() * b[i1].widen();
            }
            j += 1;
        }
    }
    (out0, out1)
}

// The 2-lane scalar-element registers are `ArrayRegister<E, 2>` on every backend, and
// their outputs are the 1-lane scalar registers, so these cover every backend at once.
macro_rules! impl_widening_mul_pair {
    ($($narrow:ty => $wide:ty),* $(,)?) => {$(
        impl WideningMulRegister<$wide> for ArrayRegister<$narrow, 2> {
            const NATIVE_WIDENING: WideningLayout = WideningLayout::EvenOdd;

            #[inline(always)]
            fn widening_mul<M: WideningMode>(a: Storage<Self>, b: Storage<Self>) -> (Storage<$wide>, Storage<$wide>) {
                widening_mul_lanes::<Self, $wide, M>(a, b)
            }
        }
    )*};
}

impl_widening_mul_pair!(u8 => u16, i8 => i16, u16 => u32, i16 => i32);

// An `ArrayRegister` composite (`u32x16` = `[u32x8; 2]`, ...) runs the inner register's
// multiply per chunk, and the output is the array of the inner outputs. `EvenOdd` is per chunk
// as-is. `LoHi` uses the inner `LoHi` and only decides placement: chunk `i` widens into
// flat wide chunks `2i` and `2i + 1`, the first `N` of which form `.0`. Neither costs a
// shuffle, so `Native` follows the inner register.
impl<C, W, const N: usize> WideningMulRegister<ArrayRegister<W, N>> for ArrayRegister<C, N>
where
    C: WideningMulRegister<W>,
    W: IntegerRegister<Element = <C::Element as WideningElement>::Wide>,
    ArrayRegister<C, N>: IntegerRegister<Element = C::Element, Storage = ArrayRegister<C, N>>,
    ArrayRegister<W, N>: IntegerRegister<Element = W::Element, Storage = ArrayRegister<W, N>>,
{
    const NATIVE_WIDENING: WideningLayout = C::NATIVE_WIDENING;

    #[inline(always)]
    fn widening_mul<M: WideningMode>(
        a: Storage<Self>,
        b: Storage<Self>,
    ) -> (Storage<ArrayRegister<W, N>>, Storage<ArrayRegister<W, N>>) {
        let mut out0 = <ArrayRegister<W, N> as CoreRegister>::EMPTY;
        let mut out1 = <ArrayRegister<W, N> as CoreRegister>::EMPTY;

        // Hand-rolled: `array::map`/`zip` do not inline in target_feature code.
        let mut i = 0;
        if const { is_lo_hi(M::LAYOUT, C::NATIVE_WIDENING) } {
            while i < N {
                let (p, q) = C::widening_mul::<LoHi>(a.0[i], b.0[i]);
                let (k0, k1) = (2 * i, 2 * i + 1);
                if k0 < N {
                    out0.0[k0] = p
                } else {
                    out1.0[k0 - N] = p
                }
                if k1 < N {
                    out0.0[k1] = q
                } else {
                    out1.0[k1 - N] = q
                }
                i += 1;
            }
        } else {
            while i < N {
                (out0.0[i], out1.0[i]) = C::widening_mul::<EvenOdd>(a.0[i], b.0[i]);
                i += 1;
            }
        }
        (out0, out1)
    }
}

/// Widening dot-product-accumulate: multiply lanes of `Self` and `Rhs`, sum each group of
/// `G` adjacent products exactly, and add the sum into lane `i` of the accumulator:
///
/// ```text
/// acc[i] + sum_{j<G} a[G*i + j] * b[G*i + j]
/// ```
///
/// Implemented on the lhs register. `Acc` has the same total width, so `G` is the ratio
/// of element widths: 4 for 8 -> 32 and 16 -> 64 bits, 2 for 16 -> 32 and 32 -> 64. The
/// accumulator is signed when either operand is. A register holding fewer than `G` lanes
/// (the scalar backend's `xN` slots) sums the lanes it has.
///
/// | Method | Final add | Exact |
/// |---|---|---|
/// | [`widening_dot_add`](Self::widening_dot_add) | wrapping | always |
/// | [`widening_dot_add_sat`](Self::widening_dot_add_sat) | saturating: `saturate(acc + exact group sum)` | always |
/// | [`widening_dot_add_relaxed`](Self::widening_dot_add_relaxed) | wrapping | under its precondition |
///
/// Lowerings. "Compile-time" rows apply when the feature is enabled for the whole build
/// (`-C target-feature`). Every other mix and backend takes a polyfill.
///
/// | Backend | Bytes -> 32 | Words -> 32 | -> 64 |
/// |---|---|---|---|
/// | x86 SSE2+ | widen + `pmaddwd`; relaxed `pmaddubsw` (SSSE3+) | `pmaddwd` (+ fixups for unsigned words) | polyfill |
/// | AVX512-VNNI (tier 2+) | `vpdpbusd(s)` for `u8 x i8` | `vpdpwssd(s)` for `i16 x i16` | polyfill |
/// | AVX-VNNI / -INT8 / -INT16 (compile-time) | `vpdpb{us,ss,uu}d(s)` | `vpdpw{ss,us,su,uu}d(s)` | polyfill |
/// | NEON | `vmull` + pairwise adds; `sdot`/`udot` (`dotprod`), `usdot` (`i8mm`, nightly) | `vmull` + `addp` | `vmull` + `addp` / `saddlp` |
/// | wasm | `dot_i16x8_s`; relaxed `relaxed_dot_i8x16_i7x16_add_s` | `dot_i16x8_s` | polyfill |
///
/// SVE (no backend yet) has 4-way `sdot`/`udot` for 16 -> 64 and `usdot` for 8 -> 32.
pub trait DotAddRegister<Rhs, Acc>: IntegerRegister
where
    Rhs: IntegerRegister,
    Acc: IntegerRegister,
{
    /// `acc + group sum`, wrapping on overflow of the accumulator lane.
    fn widening_dot_add(a: Storage<Self>, b: Storage<Rhs>, acc: Storage<Acc>) -> Storage<Acc>;

    /// `acc + group sum` computed exactly, then saturated to the accumulator's range. The
    /// group sum alone may exceed that range (two `u16 x u16` products reach ~8.6e9).
    fn widening_dot_add_sat(a: Storage<Self>, b: Storage<Rhs>, acc: Storage<Acc>) -> Storage<Acc>;

    /// [`widening_dot_add`](Self::widening_dot_add) that may take a faster path which is
    /// exact only for 8-bit operands whose lanes all lie in `[-127, 127]` (unsigned lanes
    /// `<= 127`). For `u8 x i8` and `i8 x u8` the signed operand may also be `-128`. Outside
    /// that range the affected lanes are unspecified, never UB. 16- and 32-bit operands
    /// have no precondition.
    ///
    /// This is x86 `pmaddubsw` (whose adjacent-pair `i16` sums saturate) and wasm
    /// `relaxed_dot_i8x16_i7x16_add`. On VNNI or NEON it is the exact operation.
    #[inline(always)]
    fn widening_dot_add_relaxed(a: Storage<Self>, b: Storage<Rhs>, acc: Storage<Acc>) -> Storage<Acc> {
        Self::widening_dot_add(a, b, acc)
    }
}

/// Lane-wise body of [`DotAddRegister`] in `i128`: the scalar backend's oracle and the
/// sub-native registers' path. Missing input lanes count as zero.
#[inline(always)]
pub(crate) fn dot_add_lanes<L, R, A, const SAT: bool>(a: Storage<L>, b: Storage<R>, acc: Storage<A>) -> Storage<A>
where
    L: IntegerRegister<Element: Into<i128>>,
    R: IntegerRegister<Element: Into<i128>>,
    A: IntegerRegister<Element: Into<i128> + TryFrom<i128>>,
{
    use num_traits::Bounded;

    let group = core::mem::size_of::<A::Element>() / core::mem::size_of::<L::Element>();
    let bits = 8 * core::mem::size_of::<A::Element>() as u32;
    let (lo, hi): (i128, i128) = (A::Element::min_value().into(), A::Element::max_value().into());

    let (a, b) = (L::as_slice(&a), R::as_slice(&b));
    let n = a.len();

    let mut out = acc;
    let o = A::as_mut_slice(&mut out);
    let mut i = 0;
    while i < o.len() {
        let mut s: i128 = o[i].into();
        let mut k = group * i;
        while k < group * (i + 1) && k < n {
            s += a[k].into() * b[k].into();
            k += 1;
        }
        let r = if SAT {
            s.clamp(lo, hi)
        } else {
            // Reduce mod 2^bits into [lo, hi].
            (s - lo).rem_euclid(1i128 << bits) + lo
        };
        o[i] = match A::Element::try_from(r) {
            Ok(v) => v,
            Err(_) => unreachable!(),
        };
        i += 1;
    }
    out
}

// Same total width per chunk, so groups never span chunks and the composite runs the inner
// register's op chunk by chunk.
impl<C, CR, CA, const N: usize> DotAddRegister<ArrayRegister<CR, N>, ArrayRegister<CA, N>> for ArrayRegister<C, N>
where
    C: DotAddRegister<CR, CA>,
    CR: IntegerRegister,
    CA: IntegerRegister,
    ArrayRegister<C, N>: IntegerRegister<Element = C::Element, Storage = ArrayRegister<C, N>>,
    ArrayRegister<CR, N>: IntegerRegister<Element = CR::Element, Storage = ArrayRegister<CR, N>>,
    ArrayRegister<CA, N>: IntegerRegister<Element = CA::Element, Storage = ArrayRegister<CA, N>>,
{
    #[inline(always)]
    fn widening_dot_add(a: Storage<Self>, b: Storage<ArrayRegister<CR, N>>, acc: Storage<ArrayRegister<CA, N>>) -> Storage<ArrayRegister<CA, N>> {
        let mut out = acc;
        let mut i = 0;
        while i < N {
            out.0[i] = C::widening_dot_add(a.0[i], b.0[i], acc.0[i]);
            i += 1;
        }
        out
    }

    #[inline(always)]
    fn widening_dot_add_sat(a: Storage<Self>, b: Storage<ArrayRegister<CR, N>>, acc: Storage<ArrayRegister<CA, N>>) -> Storage<ArrayRegister<CA, N>> {
        let mut out = acc;
        let mut i = 0;
        while i < N {
            out.0[i] = C::widening_dot_add_sat(a.0[i], b.0[i], acc.0[i]);
            i += 1;
        }
        out
    }

    #[inline(always)]
    fn widening_dot_add_relaxed(a: Storage<Self>, b: Storage<ArrayRegister<CR, N>>, acc: Storage<ArrayRegister<CA, N>>) -> Storage<ArrayRegister<CA, N>> {
        let mut out = acc;
        let mut i = 0;
        while i < N {
            out.0[i] = C::widening_dot_add_relaxed(a.0[i], b.0[i], acc.0[i]);
            i += 1;
        }
        out
    }
}

/// Portable body of [`IntegerRegister::mul_low_halves`](super::IntegerRegister::mul_low_halves):
/// extend each low half in register ops, then the full-width `mul`. Signed lanes sign-extend
/// with `((x & mask) ^ h) - h`, `h` the half's sign bit, since `IntegerRegister` has no
/// arithmetic shift. Correct everywhere, and backends override where the general `mul` is slow
/// (64-bit lanes on x86) or a widening multiply exists.
#[inline(always)]
pub(crate) fn mul_low_halves_default<R: IntegerRegister>(a: Storage<R>, b: Storage<R>) -> Storage<R> {
    use num_traits::{One, PrimInt, Zero};

    let half = (core::mem::size_of::<R::Element>() * 4) as u32;
    let mask = R::splat(PrimInt::unsigned_shr(!R::Element::zero(), half));

    let (a, b) = (R::bitand(a, mask), R::bitand(b, mask));
    if const { <<R::Element as IntegerElement>::IsSigned as typenum::Bit>::BOOL } {
        let h = R::splat(PrimInt::unsigned_shl(R::Element::one(), half - 1));
        R::mul(R::sub(R::bitxor(a, h), h), R::sub(R::bitxor(b, h), h))
    } else {
        R::mul(a, b)
    }
}
