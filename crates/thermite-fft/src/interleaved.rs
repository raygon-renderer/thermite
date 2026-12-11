//! Interleaved-complex kernels for small single transforms.
//!
//! This is the _second_ layout in the crate, and it exists for one reason: the planar
//! `Complex<V>` layout (separate re/im vectors) makes the batched interior shuffle-free but
//! pays a full deinterleave at every AoS load and a full transpose between the two DFTs of a
//! small single transform, shuffles and spills that dwarf its arithmetic.
//!
//! Here a register holds complex numbers **interleaved** (`[re0, im0, re1, im1, ...]`, the
//! caller's own AoS layout), so:
//!
//! * The AoS load/store is a _plain vector load/store_, no deinterleave.
//! * The "transpose" between decimation stages becomes complex-granularity shuffles that are
//!   folded into the butterfly, not a separate pass.
//! * Complex multiply by a twiddle is `swap + mul + fmaddsub` (3 ops), using the
//!   `AddSubExt` family thermite exposes on every `FloatVector`. The twiddle is pre-split
//!   into duplicated real/imag vectors at plan time so no runtime broadcast is needed.
//!
//! The trade is that per-butterfly complex multiplies cost a shuffle the planar layout does
//! not, which is why this layout is for _small single_ transforms and the planar one stays
//! the batched/large workhorse.

use alloc::boxed::Box;
use alloc::vec::Vec;

use thermite::generic_array::sequence::GenericSequence;
use thermite::generic_array::{ArrayLength, GenericArray};
use thermite::prelude::*;
use thermite::swizzle::{Swizzle, SwizzleIndices};

use crate::{Direction, FftReal};

/// Swizzle indices that swap the two lanes of each adjacent pair: `[1,0,3,2,5,4,...]`.
///
/// Applied to interleaved complex data this swaps re<->im within every complex number, the
/// one shuffle the interleaved complex multiply needs. `index[i] = i ^ 1`.
pub struct SwapReIm<N>(core::marker::PhantomData<N>);

impl<N: ArrayLength> SwizzleIndices<N> for SwapReIm<N> {
    const INDICES: GenericArray<u32, N> = const {
        // GenericArray has no const literal constructor for a generic N, so zero-init (valid
        // for u32) and fill through a raw pointer (the AlignIndices pattern in thermite).
        let mut idxs: GenericArray<u32, N> = unsafe { core::mem::zeroed() };
        let ptr = &mut idxs as *mut GenericArray<u32, N> as *mut u32;
        let mut i = 0;
        while i < N::USIZE {
            unsafe { *ptr.add(i) = (i ^ 1) as u32 };
            i += 1;
        }
        idxs
    };
}

/// Swizzle indices that reverse the order of the interleaved complex values in a register, each
/// keeping its re/im order: `[6,7,4,5,2,3,0,1]` at 8 lanes. `index[i] = (N - 2 - (i & !1)) | (i & 1)`.
pub struct ReverseComplex<N>(core::marker::PhantomData<N>);

impl<N: ArrayLength> SwizzleIndices<N> for ReverseComplex<N> {
    const INDICES: GenericArray<u32, N> = const {
        let mut idxs: GenericArray<u32, N> = unsafe { core::mem::zeroed() };
        let ptr = &mut idxs as *mut GenericArray<u32, N> as *mut u32;
        let mut i = 0;
        while i < N::USIZE {
            // A one-lane register holds no whole complex, so it is never reversed.
            let v = if N::USIZE >= 2 { (N::USIZE - 2 - (i & !1)) | (i & 1) } else { i };
            unsafe { *ptr.add(i) = v as u32 };
            i += 1;
        }
        idxs
    };
}

/// Swizzle indices that swap re<->im within only the **second complex of each 128-bit (2-complex)
/// group**: `[0,1,3,2, 4,5,7,6, ...]`, the partial swap
/// [`codelet8`] applies before its `+/-i` sign flip. `index[i] = i` unless `i % 4 >= 2` (`i ^ 1`).
pub struct Swap2ndReIm<N>(core::marker::PhantomData<N>);

impl<N: ArrayLength> SwizzleIndices<N> for Swap2ndReIm<N> {
    const INDICES: GenericArray<u32, N> = const {
        let mut idxs: GenericArray<u32, N> = unsafe { core::mem::zeroed() };
        let ptr = &mut idxs as *mut GenericArray<u32, N> as *mut u32;
        let mut i = 0;
        while i < N::USIZE {
            let v = if i % 4 >= 2 { i ^ 1 } else { i };
            unsafe { *ptr.add(i) = v as u32 };
            i += 1;
        }
        idxs
    };
}

/// Swap re<->im within each complex: `[re, im, ...] -> [im, re, ...]`.
///
/// One `shufps`/`vpermilps`-class instruction.
#[inline(always)]
pub fn swap_re_im<V: FloatVector + Swizzle<<V as GenericVector>::Lanes>>(a: V) -> V {
    a.permutev_const::<SwapReIm<V::Lanes>>()
}

/// Complex multiply of interleaved `a` by a twiddle given as duplicated real/imag vectors.
///
/// `wr = [wr0, wr0, wr1, wr1, ...]` (each complex's real part, duplicated across its two
/// lanes) and `wi = [wi0, wi0, ...]` (imag, duplicated). Precomputing the twiddle in this
/// split-and-duplicated form at plan time is what keeps the hot path to three instructions:
///
/// ```text
/// (ar + ai i)(wr + wi i) = (ar*wr - ai*wi) + (ar*wi + ai*wr) i
///
/// swapped = [ai, ar]         swap_re_im
/// t       = swapped * wi     = [ai*wi, ar*wi]
/// out     = fmaddsub(a, wr, t)
///         = [ar*wr - ai*wi,  ai*wr + ar*wi]     even subtract, odd add
/// ```
#[inline(always)]
pub fn cmul<V: FloatVector + Swizzle<<V as GenericVector>::Lanes>>(a: V, wr: V, wi: V) -> V {
    let t = swap_re_im(a) * wi;
    a.fmaddsub(wr, t)
}

/// Multiply interleaved `a` by `-i` (forward) or `+i` (inverse), the radix-4 rotation.
///
/// `-i (ar + ai i) = ai - ar i`, i.e. swap then negate the (new) imaginary lane. `sign_mask`
/// carries the sign flip as an `xor` pattern (`[+0, -0, +0, -0, ...]` for `-i`, negating the
/// odd lanes of the swapped value), so the rotation is a swap plus an `xor`, never a multiply.
#[inline(always)]
pub fn rotate<V: FloatVector + BitwiseVector + Swizzle<<V as GenericVector>::Lanes>>(a: V, sign_mask: V) -> V {
    swap_re_im(a) ^ sign_mask
}

/// Partner permutation for one in-register radix-2 stage of complex stride `S` (measured in
/// _complex numbers_, always a power of two): the constant swizzle `index[f] = ((f>>1 ^ S) << 1) | (f & 1)`.
///
/// A radix-2 stage butterflies complex `c` with complex `c ^ S`. On interleaved data that is a
/// pair-granularity shuffle: the two lanes of complex `c` take the two lanes of complex `c ^ S`,
/// re/im order preserved. Because `S` is a const generic, the whole index set is a compile-time
/// constant, so [`ireg_stage`] uses `permutev_const` (a single fixed `vpermps` with the index
/// vector in `.rodata`, and the backend is free to fold it to a cheaper immediate shuffle), not
/// a runtime `permute` with an index array on the stack.
///
/// The stage _count_ and strides of an in-register FFT still depend on `V::LANES`. That is
/// handled by an `if S < C` guard ladder over literal strides (see [`ireg_tail`]), which
/// const-folds away the inactive strides for each width. No length-named type, no const
/// arithmetic in generic position, no reinterpret, just a const stride threaded through.
pub struct PartnerPerm<N, const S: usize>(core::marker::PhantomData<N>);

impl<N: ArrayLength, const S: usize> SwizzleIndices<N> for PartnerPerm<N, S> {
    const INDICES: GenericArray<u32, N> = const {
        // Same const-fill pattern as `SwapReIm`: zero-init (valid for u32) then write through a
        // raw pointer, since `GenericArray` has no const literal constructor for a generic `N`.
        let mut idxs: GenericArray<u32, N> = unsafe { core::mem::zeroed() };
        let ptr = &mut idxs as *mut GenericArray<u32, N> as *mut u32;
        let mut f = 0;
        while f < N::USIZE {
            unsafe { *ptr.add(f) = ((((f >> 1) ^ S) << 1) | (f & 1)) as u32 };
            f += 1;
        }
        idxs
    };
}

/// One in-register radix-2 DIF stage on interleaved complex data, at compile-time stride `S`.
///
/// * `t = a[c ^ S]` via [`PartnerPerm`] - one compile-time `permutev_const`.
/// * `signs` is `+1` on every lane of a "low" complex (the sum output) and `-1` on every lane of
///   a "high" complex (the difference output). `a.mul_adde(signs, t)` is then `a + t` on the low
///   half and `t - a` on the high half in a single FMA, the shared radix-2 butterfly.
/// * `wr`/`wi` are the split twiddle: `(1, 0)` on low positions, the stage root on high. Folded
///   through [`cmul`], so the multiply is identity on the low half and costs nothing there.
///
/// `signs`, `wr`, `wi` are element-typed vectors the planner builds once (their _structure_ is
/// fixed by `S` and `V::LANES`, but their twiddle values are runtime, direction-dependent data).
/// The kernel just loads them. A full `log2(LANES/2)`-stage sweep leaves output in bit-reversed
/// complex order.
#[inline(always)]
pub fn ireg_stage<V, const S: usize>(a: V, signs: V, wr: V, wi: V) -> V
where
    V: FloatVector + Swizzle<<V as GenericVector>::Lanes>,
{
    let t = a.permutev_const::<PartnerPerm<V::Lanes, S>>();
    let pre = a.mul_adde(signs, t);
    cmul(pre, wr, wi)
}

/// A radix-2 stage with **no twiddle** - just the partner permute and the sign FMA.
///
/// The final stride-1 stage of any radix-2 FFT has twiddle `W_2^0 = 1` on every position, so a
/// general [`ireg_stage`] would spend a whole `cmul` (`swap + mul + fmaddsub`) computing the
/// identity. This drops it, which is a real saving for a small transform, where the
/// trivial-twiddle stages are a large fraction of the work.
#[inline(always)]
pub fn ireg_stage_notwiddle<V, const S: usize>(a: V, signs: V) -> V
where
    V: FloatVector + Swizzle<<V as GenericVector>::Lanes>,
{
    let t = a.permutev_const::<PartnerPerm<V::Lanes, S>>();
    a.mul_adde(signs, t)
}

/// The in-register tail: a full size-`C` radix-2 FFT within one register, `C = LANES/2` complex.
///
/// This is the width-generic heart of the interleaved small-N codelet. The stages of an
/// in-register FFT run at complex strides `C/2, C/4, ..., 1`, and how many there are depends on
/// `V::LANES` - the exact thing that resists a single generic function. It is resolved with a
/// **const-fold guard ladder**: literal strides `8, 4, 2, 1` (const generics, no arithmetic in
/// generic position) each guarded by `if S < C`. For any concrete `V`, `C` is a compile-time
/// constant, so every guard folds to `true`/`false` and the inactive strides vanish: `f32x8`
/// (`C=4`) runs strides `2, 1`, `f32x4` (`C=2`) runs just `1`, and a future `f32x16` (`C=8`) runs
/// `4, 2, 1`. Same source, every width, all indices compile-time.
///
/// `signs`/`wr`/`wi` are indexed by `log2(stride)` (`{1,2,4,8} -> {0,1,2,3}`) so a stage always
/// finds its own twiddle regardless of which strides its width skips. The planner fills the
/// active slots. Inactive slots are never read (their branch is folded out). Output is in
/// bit-reversed complex order.
#[inline(always)]
pub fn ireg_tail<V>(mut a: V, signs: &[V; 4], wr: &[V; 4], wi: &[V; 4]) -> V
where
    V: FloatVector + Swizzle<<V as GenericVector>::Lanes>,
{
    // Complex per register. A compile-time constant for any concrete `V`, so the guards below
    // are const conditions and the ladder unrolls to exactly this width's active stages.
    const fn complex_per_reg<V: GenericVector>() -> usize {
        <V::Lanes as thermite::generic_array::typenum::Unsigned>::USIZE / 2
    }
    let c = complex_per_reg::<V>();

    if 8 < c {
        a = ireg_stage::<V, 8>(a, signs[3], wr[3], wi[3]);
    }
    if 4 < c {
        a = ireg_stage::<V, 4>(a, signs[2], wr[2], wi[2]);
    }
    if 2 < c {
        a = ireg_stage::<V, 2>(a, signs[1], wr[1], wi[1]);
    }
    if 1 < c {
        // Stride-1 is always the final stage: twiddle is W_2^0 = 1, so skip the cmul.
        a = ireg_stage_notwiddle::<V, 1>(a, signs[0]);
    }
    a
}

/// All twiddle data for one interleaved size-`n` codelet at a given width `V`.
///
/// Split into the cross-register twiddles (`xwr`/`xwi`, one `V` per high-register butterfly, in
/// the codelet's exact stage/base/off walk order) and the in-register tail twiddles
/// (`signs`/`wr`/`wi`, indexed by `log2(stride)`, shared by every register since every register
/// runs the same size-`C` tail). Everything is precomputed once, and the kernel only loads.
pub struct CodeletTwiddles<V> {
    /// Cross-register twiddle real parts, one per high-register butterfly, walk-ordered.
    pub xwr: Vec<V>,
    /// Cross-register twiddle imaginary parts, paired with [`Self::xwr`].
    pub xwi: Vec<V>,
    /// Tail butterfly signs, indexed by `log2(stride)` (see [`ireg_tail`]).
    pub signs: [V; 4],
    /// Tail twiddle real parts, indexed by `log2(stride)`.
    pub wr: [V; 4],
    /// Tail twiddle imaginary parts, indexed by `log2(stride)`.
    pub wi: [V; 4],
}

/// Build a vector lane-by-lane from a closure with **no heap allocation** - the `GenericArray` is
/// a stack array, then one `from_slice` load. Used by the plan-time twiddle builders.
#[inline(always)]
fn build_lanes<V: FloatVector>(f: impl FnMut(usize) -> V::Element) -> V {
    V::from_slice(GenericArray::<V::Element, V::Lanes>::generate(f).as_slice())
}

/// Build the twiddle tables an interleaved size-`n` codelet consumes, at width `V`.
///
/// `n` must be a power of two and a whole number of registers (`n % (LANES/2) == 0`) with at
/// least two registers (`n >= LANES`). The walk order here **must** match [`codelet`]'s exactly,
/// since the cross-register twiddles are consumed positionally.
#[inline(always)]
pub fn build_twiddles<V>(n: usize, dir: Direction) -> CodeletTwiddles<V>
where
    V: FloatVector,
    V::Element: FftReal,
{
    let lanes = V::LANES;
    let c = lanes / 2; // complex per register
    let r = n / c; // registers

    let one = <V::Element as FftReal>::from_f64(1.0);
    let neg = <V::Element as FftReal>::from_f64(-1.0);
    let zero = <V::Element as FftReal>::from_f64(0.0);

    // Tail twiddles: for stride `s` (< C), complex position `p = lane/2` is "low" when
    // `p & s == 0` (identity twiddle, +1 sign) and "high" otherwise (root `W_{2s}^{p & (s-1)}`,
    // -1 sign). Indexed by log2(s) so a stage finds its slot regardless of which strides its
    // width runs.
    let mut signs = [V::EMPTY; 4];
    let mut wr = [V::EMPTY; 4];
    let mut wi = [V::EMPTY; 4];
    for s in [1usize, 2, 4, 8] {
        if s >= c {
            continue;
        }
        let idx = s.trailing_zeros() as usize;
        signs[idx] = build_lanes::<V>(|l| if (l / 2) & s == 0 { one } else { neg });
        wr[idx] = build_lanes::<V>(|l| {
            let p = l / 2;
            if p & s == 0 {
                one
            } else {
                <V::Element as FftReal>::twiddle(p & (s - 1), 2 * s, dir).re
            }
        });
        wi[idx] = build_lanes::<V>(|l| {
            let p = l / 2;
            if p & s == 0 {
                zero
            } else {
                <V::Element as FftReal>::twiddle(p & (s - 1), 2 * s, dir).im
            }
        });
    }

    // Cross-register twiddles: at register distance `rd` (sub-DFT length `L = 2*rd*C`), the high
    // register of the butterfly at group `base`, offset `off` gets per-lane twiddle
    // `W_L^{off*C + p}` (`p = lane/2`). Walk `rd = r/2 .. 1`, `base = 0 .. r step 2*rd`,
    // `off = 0 .. rd` - the same order `codelet` consumes them.
    let mut xwr = Vec::new();
    let mut xwi = Vec::new();
    let mut rd = r / 2;
    while rd >= 1 {
        let modulus = 2 * rd * c;
        let mut base = 0;
        while base < r {
            let mut off = 0;
            while off < rd {
                xwr.push(build_lanes::<V>(|l| {
                    <V::Element as FftReal>::twiddle(off * c + l / 2, modulus, dir).re
                }));
                xwi.push(build_lanes::<V>(|l| {
                    <V::Element as FftReal>::twiddle(off * c + l / 2, modulus, dir).im
                }));
                off += 1;
            }
            base += 2 * rd;
        }
        rd /= 2;
    }

    CodeletTwiddles {
        xwr,
        xwi,
        signs,
        wr,
        wi,
    }
}

/// A complete interleaved single-transform codelet: one size-`N` FFT of an interleaved
/// `[re, im, ...]` buffer, entirely in registers, generic over the width `V`.
///
/// `N` is a const generic (the transform size). `R = N / C` registers (`C = LANES/2`) live in a
/// `[V; N]` array of which only the first `R` are ever touched. The loops are bounded by
/// compile-time constants derived from `V::LANES`, so they unroll and the array scalar-replaces
/// to exactly `R` live registers. Structure:
///
/// 1. **load** `R` registers with plain vector loads (the interleaved layout _is_ the caller's
///    AoS, so no deinterleave).
/// 2. **cross-register DIF stages** (distances `N/2 .. C`): [`xreg_stage`] butterflies, all `C`
///    complex lane-wise, per-lane twiddles from [`CodeletTwiddles::xwr`]/`xwi`.
/// 3. **in-register tails** ([`ireg_tail`]): a size-`C` FFT inside each register.
/// 4. **scatter store**: a full DIF leaves register `i`, position `p` holding
///    `X_{BR(p)*R + BR(i)}`, so writing each lane to that bit-reversed index folds the entire
///    output permutation into the store, with no separate transpose pass.
///
/// `scalars` is the AoS buffer viewed as `2*N` reals, transformed in place.
#[inline(always)]
pub fn codelet<V, const N: usize>(scalars: &mut [V::Element], tw: &CodeletTwiddles<V>)
where
    V: FloatVector + Swizzle<<V as GenericVector>::Lanes>,
    V::Element: FftReal,
{
    let lanes = V::LANES;
    let c = lanes / 2;
    let r = N / c;
    let logc = c.trailing_zeros();
    let logr = r.trailing_zeros();

    // Load all R registers before any store (the scatter below aliases the same buffer).
    let mut regs = [V::EMPTY; N];
    let mut i = 0;
    while i < r {
        regs[i] = V::from_slice(&scalars[i * lanes..]);
        i += 1;
    }

    // Cross-register DIF stages. Distances halve each stage, and the twiddle stream is consumed in
    // lockstep with `build_twiddles`.
    let mut ti = 0;
    let mut rd = r / 2;
    while rd >= 1 {
        let mut base = 0;
        while base < r {
            let mut off = 0;
            while off < rd {
                let lo = base + off;
                let hi = lo + rd;
                let (a, b) = (regs[lo], regs[hi]);
                let (sum, diff) = xreg_stage(a, b, tw.xwr[ti], tw.xwi[ti]);
                regs[lo] = sum;
                regs[hi] = diff;
                ti += 1;
                off += 1;
            }
            base += 2 * rd;
        }
        rd /= 2;
    }

    // In-register size-C tails.
    let mut i = 0;
    while i < r {
        regs[i] = ireg_tail(regs[i], &tw.signs, &tw.wr, &tw.wi);
        i += 1;
    }

    // Output unscramble. Two regimes:
    //
    // * `R <= C` - the register-level transpose fits (a transposed row of `R` complex fits in a
    //   `C`-lane register). Do it with a vectorized `complex_interleave` network + contiguous
    //   vector stores. This is the fast path for the small sizes the codelet targets (`N <= C^2`).
    // * `R > C` - the transpose does not fit a single register (this is where a real FFT switches
    //   to mixed-radix). Fall back to the scalar scatter store, which is correct for any shape.
    if r <= c {
        // Bit-reverse within each register: register i, position q now holds X_{q*R + BR(i)}.
        let mut i = 0;
        while i < r {
            regs[i] = inreg_bitrev(regs[i]);
            i += 1;
        }

        // Complex-granularity transpose network (log2(R) perfect-shuffle rounds), producing
        // natural order across the R registers.
        let mut out = [V::EMPTY; N];
        let mut round = 0;
        while round < logr {
            let half = r / 2;
            let mut i = 0;
            while i < half {
                let (lo, hi) = complex_interleave(regs[i], regs[i + half]);
                out[2 * i] = lo;
                out[2 * i + 1] = hi;
                i += 1;
            }
            regs = out;
            round += 1;
        }

        // Post-correction: the log2(R)-round network leaves each register bit-reversed by log2(R)
        // bits. Reverse them back. Literal `BITS` in a guard ladder (logr is a compile-time
        // constant, so exactly one arm survives). `logr <= 1` needs nothing (a 0/1-bit reverse is
        // identity).
        if logr == 2 {
            let mut i = 0;
            while i < r {
                regs[i] = regs[i].permutev_const::<ComplexBitRevBits<V::Lanes, 2>>();
                i += 1;
            }
        } else if logr == 3 {
            let mut i = 0;
            while i < r {
                regs[i] = regs[i].permutev_const::<ComplexBitRevBits<V::Lanes, 3>>();
                i += 1;
            }
        }

        // Contiguous vector stores.
        let mut i = 0;
        while i < r {
            regs[i].copy_to_slice(&mut scalars[i * lanes..]);
            i += 1;
        }
        return;
    }

    // Scatter store (R > C): register i, position p -> natural index BR(p)*R + BR(i).
    let mut i = 0;
    while i < r {
        let arr = regs[i].into_array();
        let bi = bitrev(i, logr);
        let mut p = 0;
        while p < c {
            let dst = bitrev(p, logc) * r + bi;
            scalars[2 * dst] = arr[2 * p];
            scalars[2 * dst + 1] = arr[2 * p + 1];
            p += 1;
        }
        i += 1;
    }
}

/// Reverse the low `bits` bits of `x`. Const so the bit-reversal swizzle is compile-time.
const fn bitrev(mut x: usize, bits: u32) -> usize {
    let mut r = 0;
    let mut i = 0;
    while i < bits {
        r = (r << 1) | (x & 1);
        x >>= 1;
        i += 1;
    }
    r
}

/// Compile-time complex-granularity bit-reversal of the `C = N/2` complex in one register:
/// `index[f] = (bitrev(f>>1) << 1) | (f & 1)`, reversing `log2(C)` bits of the complex index.
///
/// A DIF sweep (cross-register stages + [`ireg_tail`]) leaves each register bit-reversed (e.g.
/// a `C=4` register holds `[X0, X2, X1, X3]`). Applying this permutation restores natural
/// within-register order (`[X0, X1, X2, X3]`), which is exactly what turns the cross-register
/// unscramble into a plain complex-pair transpose instead of a full-N bit-reversal. All indices
/// are compile-time (they depend only on `N`), so it is one `permutev_const`.
pub struct ComplexBitRev<N>(core::marker::PhantomData<N>);

impl<N: ArrayLength> SwizzleIndices<N> for ComplexBitRev<N> {
    const INDICES: GenericArray<u32, N> = const {
        let bits = (N::USIZE / 2).trailing_zeros(); // log2(C)
        let mut idxs: GenericArray<u32, N> = unsafe { core::mem::zeroed() };
        let ptr = &mut idxs as *mut GenericArray<u32, N> as *mut u32;
        let mut f = 0;
        while f < N::USIZE {
            unsafe { *ptr.add(f) = ((bitrev(f >> 1, bits) << 1) | (f & 1)) as u32 };
            f += 1;
        }
        idxs
    };
}

/// Restore natural within-register complex order after a DIF sweep, one compile-time
/// [`ComplexBitRev`] permute. See that type. This is half the output unscramble (the other half
/// is the cross-register complex-pair transpose).
#[inline(always)]
pub fn inreg_bitrev<V: FloatVector + Swizzle<<V as GenericVector>::Lanes>>(a: V) -> V {
    a.permutev_const::<ComplexBitRev<V::Lanes>>()
}

/// Complex-granularity bit-reversal of only the **low `BITS` bits** of each complex position,
/// leaving the higher bits (and re/im order) fixed: `p -> (p & !mask) | bitrev(p & mask, BITS)`.
///
/// The `R <= C` transpose network in [`codelet`] lands the registers in natural order but leaves
/// each one internally bit-reversed by `log2(R)` bits (a `log2(R)`-round perfect shuffle scrambles
/// exactly those bits). This is the post-correction: reverse the low `log2(R)` bits. It
/// generalizes [`ComplexBitRev`] (which reverses all `log2(C)` bits) to a chosen bit count, so a
/// guard ladder over `BITS` can pick the width's value.
pub struct ComplexBitRevBits<N, const BITS: usize>(core::marker::PhantomData<N>);

impl<N: ArrayLength, const BITS: usize> SwizzleIndices<N> for ComplexBitRevBits<N, BITS> {
    const INDICES: GenericArray<u32, N> = const {
        let mask = (1usize << BITS) - 1;
        let mut idxs: GenericArray<u32, N> = unsafe { core::mem::zeroed() };
        let ptr = &mut idxs as *mut GenericArray<u32, N> as *mut u32;
        let mut f = 0;
        while f < N::USIZE {
            let p = f >> 1;
            let newp = (p & !mask) | bitrev(p & mask, BITS as u32);
            unsafe { *ptr.add(f) = ((newp << 1) | (f & 1)) as u32 };
            f += 1;
        }
        idxs
    };
}

/// Complex-pair interleave of two registers: the pair-granularity analog of
/// `GenericVector::interleave`. Returns `(lo, hi)`.
///
/// Thin wrapper over the native [`GenericVector::interleave_by`]`::<2>` primitive, which lowers to
/// the doubled-element unpack (`unpacklo_pd` + `permute2f128` on AVX2), so the FFT transpose gets
/// the native op instead of a general cross-lane swizzle.
#[inline(always)]
pub fn complex_interleave<V: FloatVector>(a: V, b: V) -> (V, V) {
    a.interleave_by::<2>(b)
}

/// Size-2 column butterfly: `(a + b, a - b)`, all `C` complex lane-wise. The multiply-free
/// radix-2 across two whole registers.
#[inline(always)]
pub fn column_butterfly2<V: FloatVector>(a: V, b: V) -> (V, V) {
    (a + b, a - b)
}

/// Size-4 column butterfly across four registers, **multiply-free**.
///
/// The size-4 DFT's only twiddle is `-i`, which is a [`rotate`] (swap + xor), not a multiply. So
/// a size-4 is four `column_butterfly2`s plus one rotation: two butterfly2s down the "columns",
/// the `-i` rotation on the odd diff, two more butterfly2s, and an output swap (the 2x2 transpose).
/// The flat radix-2 [`codelet`] spends a full `cmul` per stage where this spends none.
///
/// `rot` is the rotation sign mask (`rotation_signs`-style): forward `-i`, inverse `+i`.
#[inline(always)]
pub fn column_butterfly4<V>(r: [V; 4], rot: V) -> [V; 4]
where
    V: FloatVector + BitwiseVector + Swizzle<<V as GenericVector>::Lanes>,
{
    let (m0, m2) = column_butterfly2(r[0], r[2]);
    let (m1, m3) = column_butterfly2(r[1], r[3]);
    let m3r = rotate(m3, rot);
    let (o0, o1) = column_butterfly2(m0, m1);
    let (o2, o3) = column_butterfly2(m2, m3r);
    [o0, o2, o1, o3]
}

/// Size-8 column butterfly across eight registers, `4x2` mixed
/// radix. The only non-`+/-i` twiddles are `W_8^1`/`W_8^3`, applied not with a `cmul` but as
/// `(sqrt(2)/2) * (rotate(x) +/- x)`: a rotate, an add/sub, and a scalar scale. So a size-8 costs two
/// [`column_butterfly4`]s, three rotations, two scalar muls, and four [`column_butterfly2`]s, with
/// no per-lane complex multiply.
///
/// `rot` is the [`rotation_mask`], and `half_root2` is `sqrt(2)/2` splat across all lanes.
#[inline(always)]
pub fn column_butterfly8<V>(rows: [V; 8], rot: V, half_root2: V) -> [V; 8]
where
    V: FloatVector + BitwiseVector + Swizzle<<V as GenericVector>::Lanes>,
{
    // Size-4 FFTs down the even/odd register columns.
    let mid0 = column_butterfly4([rows[0], rows[2], rows[4], rows[6]], rot);
    let mut mid1 = column_butterfly4([rows[1], rows[3], rows[5], rows[7]], rot);

    // Butterfly-8 twiddles: W_8^1, W_8^2 = -i, W_8^3.
    mid1[1] = half_root2 * (rotate(mid1[1], rot) + mid1[1]);
    mid1[2] = rotate(mid1[2], rot);
    mid1[3] = half_root2 * (rotate(mid1[3], rot) - mid1[3]);

    // Size-2 FFTs down the columns, then the transposed output order.
    let (o0, o1) = column_butterfly2(mid0[0], mid1[0]);
    let (o2, o3) = column_butterfly2(mid0[1], mid1[1]);
    let (o4, o5) = column_butterfly2(mid0[2], mid1[2]);
    let (o6, o7) = column_butterfly2(mid0[3], mid1[3]);

    [o0, o2, o4, o6, o1, o3, o5, o7]
}

/// `sqrt(2)/2` splat across all lanes, the scale factor [`column_butterfly8`] needs.
#[inline(always)]
pub fn half_root2<V>() -> V
where
    V: FloatVector,
    V::Element: FftReal,
{
    V::splat(<V::Element as FftReal>::from_f64(core::f64::consts::FRAC_1_SQRT_2))
}

/// The `+/-i` rotation sign mask for [`rotate`]/[`column_butterfly4`]: `-i` forward, `+i` inverse.
///
/// `rotate` swaps re<->im then xors this mask. Forward `-i` needs the (post-swap) imaginary lanes
/// negated (odd lanes carry `-0.0`). Inverse `+i` negates the reals (even lanes carry `-0.0`).
#[inline(always)]
pub fn rotation_mask<V>(dir: Direction) -> V
where
    V: FloatVector,
    V::Element: FftReal,
{
    let neg = <V::Element as FftReal>::from_f64(-0.0);
    let pos = <V::Element as FftReal>::from_f64(0.0);
    let odd = matches!(dir, Direction::Forward);
    build_lanes::<V>(|l| if (l & 1 == 1) == odd { neg } else { pos })
}

/// True complex 4x4 transpose: `out[i]` is column `i` of the input, `out[i].complex(j) ==
/// in[j].complex(i)`. This is exactly the square group-radix transpose
/// [`GenericVector::deinterleave_radix_by`]`::<4, 2>`. On AVX2 that is the native path
/// (four `unpacklo/hi_pd` + four `permute2f128`), fewer ops than a two-round
/// [`complex_interleave`] network folds to.
#[inline(always)]
pub fn transpose4x4<V: FloatVector>(r: [V; 4]) -> [V; 4] {
    V::deinterleave_radix_by::<4, 2>(r)
}

/// Twiddles for [`codelet16`]: the size-16 mixed-radix twiddle `W_16^{k1*n2}` per register `k1`
/// (lane `n2`), duplicated per complex. `k1 = 0` is all-ones (identity), so slot 0 is unused.
#[inline(always)]
pub fn build_twiddles16<V>(dir: Direction) -> ([V; 4], [V; 4])
where
    V: FloatVector,
    V::Element: FftReal,
{
    let mut tw_r = [V::EMPTY; 4];
    let mut tw_i = [V::EMPTY; 4];
    for k1 in 1..4 {
        tw_r[k1] = build_lanes::<V>(|l| <V::Element as FftReal>::twiddle(k1 * (l / 2), 16, dir).re);
        tw_i[k1] = build_lanes::<V>(|l| <V::Element as FftReal>::twiddle(k1 * (l / 2), 16, dir).im);
    }
    (tw_r, tw_i)
}

/// Size-16 codelet, **4x4 six-step** (valid when `C == 4`, i.e. an 8-lane f32
/// width). The point of this over the flat radix-2 path: two _multiply-free_ [`column_butterfly4`]s
/// and a single set of three `cmul`s (register `k1 = 0`'s twiddle is 1), versus the flat path's
/// eight `cmul`s, and the transpose produces natural order, so there is no bit-reversal.
///
/// N = 16 = 4 (rows) x 4 (cols). Load 4 registers row-major, size-4 column DFT, twiddle,
/// transpose, size-4 column DFT, store. Output register `k2` holds `X[4*k2 .. 4*k2+4]`.
#[inline(always)]
pub fn codelet16<V>(scalars: &mut [V::Element], tw_r: &[V; 4], tw_i: &[V; 4], rot: V)
where
    V: FloatVector + BitwiseVector + Swizzle<<V as GenericVector>::Lanes>,
{
    assert!(scalars.len() >= 4 * V::LANES, "codelet16 needs 32 scalars");
    let x = scalars.as_mut_ptr();
    // SAFETY: in place over the checked buffer.
    unsafe { codelet16_to::<V>(x, x, tw_r, tw_i, rot) }
}

/// [`codelet16`] from `x` to `y`.
///
/// # Safety
///
/// `x` and `y` are each valid for `4 * V::LANES` scalars and equal or disjoint.
#[inline(always)]
pub unsafe fn codelet16_to<V>(x: *const V::Element, y: *mut V::Element, tw_r: &[V; 4], tw_i: &[V; 4], rot: V)
where
    V: FloatVector + BitwiseVector + Swizzle<<V as GenericVector>::Lanes>,
{
    let lanes = V::LANES; // 8; C = 4
    // SAFETY (loads and stores): per the contract.
    let r = unsafe {
        [
            V::load_unaligned(x),
            V::load_unaligned(x.add(lanes)),
            V::load_unaligned(x.add(2 * lanes)),
            V::load_unaligned(x.add(3 * lanes)),
        ]
    };

    // Size-4 column DFTs (multiply-free).
    let a = column_butterfly4(r, rot);

    // Mixed-radix twiddles (k1 = 0 is identity).
    let b = [
        a[0],
        cmul(a[1], tw_r[1], tw_i[1]),
        cmul(a[2], tw_r[2], tw_i[2]),
        cmul(a[3], tw_r[3], tw_i[3]),
    ];

    // Transpose, then the second set of size-4 column DFTs.
    let t = transpose4x4(b);
    let c = column_butterfly4(t, rot);

    // Natural order: register k2 = X[4*k2 .. 4*k2+4].
    unsafe {
        c[0].store_unaligned(y);
        c[1].store_unaligned(y.add(lanes));
        c[2].store_unaligned(y.add(2 * lanes));
        c[3].store_unaligned(y.add(3 * lanes));
    }
}

/// Twiddles for [`codelet8`]: the size-8 factor `W_8^j` for the four complex `j = 0..4` in a
/// register, split into duplicated real/imag vectors (`W_8^0 = 1`, so lane 0-1 is identity).
#[inline(always)]
pub fn build_twiddles8<V>(dir: Direction) -> (V, V)
where
    V: FloatVector,
    V::Element: FftReal,
{
    let wr = build_lanes::<V>(|l| <V::Element as FftReal>::twiddle(l / 2, 8, dir).re);
    let wi = build_lanes::<V>(|l| <V::Element as FftReal>::twiddle(l / 2, 8, dir).im);
    (wr, wi)
}

/// The `W_4` (`+/-i`) sign mask for [`codelet8`]'s second stage (xored after the
/// [`Swap2ndReIm`] partial swap). Forward negates lanes `3, 7`, inverse lanes `2, 6`.
#[inline(always)]
fn codelet8_rot_b4<V>(dir: Direction) -> V
where
    V: FloatVector,
    V::Element: FftReal,
{
    let neg = <V::Element as FftReal>::from_f64(-0.0);
    let pos = <V::Element as FftReal>::from_f64(0.0);
    let forward = matches!(dir, Direction::Forward);
    build_lanes::<V>(|l| {
        if l % 4 >= 2 && (l % 4 == 3) == forward {
            neg
        } else {
            pos
        }
    })
}

/// Size-8 codelet, a single size-8 transform in **2 registers** (valid when `C == 4`). It is
/// a radix-2 DIF, three `column_butterfly2` stages with a `W_8` twiddle after the
/// first and a `+/-i` rotation after the second, `permute2f128` (= `interleave_by::<4>`) regroupings,
/// and a final within-128 pair-unpack transpose (= `deinterleave_by::<2>`) that lands natural order.
///
/// N=8 does not fit the load-`R`-registers factorization the larger codelets use (`R = N/C = 2 < C`),
/// so it needs this in-register permute form.
///
/// **Gotcha:** the final transpose is `deinterleave_by::<2>`, NOT `interleave_by::<2>`. The step
/// needed is the _raw_ `unpacklo/hi_pd` (within-128, no `permute2f128`) after a 128-bit regroup.
/// Thermite's `interleave_by::<2>` is the _full cross-lane_ pair transpose (it folds in a
/// `permute2f128`). `deinterleave_by::<2>(pb0, pb1)` = `permute2f128` then raw unpack, exactly
/// the regroup + raw unpack in one primitive. Using `interleave_by::<2>` here does
/// the `permute2f128` twice and produces `out0.c0 = 2*intermediate0.c0` (a wrong DC).
#[inline(always)]
pub fn codelet8<V>(scalars: &mut [V::Element], tw_r: V, tw_i: V, rot_b4: V)
where
    V: FloatVector + BitwiseVector + Swizzle<<V as GenericVector>::Lanes>,
    V::Element: FftReal,
{
    assert!(scalars.len() >= 2 * V::LANES, "codelet8 needs 16 scalars");
    let x = scalars.as_mut_ptr();
    // SAFETY: in place over the checked buffer.
    unsafe { codelet8_to::<V>(x, x, tw_r, tw_i, rot_b4) }
}

/// [`codelet8`] from `x` to `y`.
///
/// # Safety
///
/// `x` and `y` are each valid for `2 * V::LANES` scalars and equal or disjoint.
#[inline(always)]
pub unsafe fn codelet8_to<V>(x: *const V::Element, y: *mut V::Element, tw_r: V, tw_i: V, rot_b4: V)
where
    V: FloatVector + BitwiseVector + Swizzle<<V as GenericVector>::Lanes>,
    V::Element: FftReal,
{
    let lanes = V::LANES; // 8; C = 4, R = 2

    // SAFETY: per the contract.
    let (row0, row1) = unsafe { (V::load_unaligned(x), V::load_unaligned(x.add(lanes))) };

    // Stage 1: size-2 butterfly down the two registers, W_8 twiddle on the difference.
    let (i0, i1_pre) = column_butterfly2(row0, row1);

    // The twiddle as `a * wr + swap(a) * [-wi, wi]`: unlike [`cmul`]'s `fmaddsub` (an
    // add/sub pair plus a blend), there is no blend for LLVM to fold into the permutes below,
    // where it became three serial blends on the critical path.
    let wi_signed = tw_i ^ rotation_mask::<V>(Direction::Inverse);
    let i1 = swap_re_im(i1_pre).mul_adde(wi_signed, i1_pre * tw_r);

    // Regroup 128-bit halves (two `permute2f128`), then stage-2 size-2 butterfly.
    let (permuted0, permuted1) = i0.interleave_by::<4>(i1);
    let (pb0, pb1_pre) = column_butterfly2(permuted0, permuted1);

    // Apply the W_4 rotation to the second complex of each half: partial re<->im swap then sign xor.
    let pb1 = pb1_pre.permutev_const::<Swap2ndReIm<<V as GenericVector>::Lanes>>() ^ rot_b4;

    // Within-128 pair-unpack transpose (see the gotcha above), final size-2 butterfly, store.
    let (u0, u1) = pb0.deinterleave_by::<2>(pb1);
    let (out0, out1) = column_butterfly2(u0, u1);

    // SAFETY: per the contract.
    unsafe {
        out0.store_unaligned(y);
        out1.store_unaligned(y.add(lanes));
    }
}

/// Transpose an `8x4` array to `4x8` by transposing each `4x4` half. Used by [`codelet32`]
/// between the size-4 and size-8 stages.
#[inline(always)]
pub fn transpose_8x4_to_4x8<V: FloatVector + Swizzle<<V as GenericVector>::Lanes>>(
    rows0: [V; 4],
    rows1: [V; 4],
) -> [V; 8] {
    let t0 = transpose4x4(rows0);
    let t1 = transpose4x4(rows1);
    [t0[0], t0[1], t0[2], t0[3], t1[0], t1[1], t1[2], t1[3]]
}

/// Twiddles for [`codelet32`]: the `4x8` mixed-radix factors `W_32^{k1*n2}` for `k1 in 1..4`.
/// Six vectors: slot `2*k1-2` covers columns `n2 = 0..4`
/// (register `mid0[k1]`), slot `2*k1-1` covers `n2 = 4..8` (`mid1[k1]`).
#[inline(always)]
pub fn build_twiddles32<V>(dir: Direction) -> ([V; 6], [V; 6])
where
    V: FloatVector,
    V::Element: FftReal,
{
    let mut tw_r = [V::EMPTY; 6];
    let mut tw_i = [V::EMPTY; 6];
    for k1 in 1..4 {
        tw_r[2 * k1 - 2] = build_lanes::<V>(|l| <V::Element as FftReal>::twiddle(k1 * (l / 2), 32, dir).re);
        tw_i[2 * k1 - 2] = build_lanes::<V>(|l| <V::Element as FftReal>::twiddle(k1 * (l / 2), 32, dir).im);
        tw_r[2 * k1 - 1] = build_lanes::<V>(|l| <V::Element as FftReal>::twiddle(k1 * (4 + l / 2), 32, dir).re);
        tw_i[2 * k1 - 1] = build_lanes::<V>(|l| <V::Element as FftReal>::twiddle(k1 * (4 + l / 2), 32, dir).im);
    }
    (tw_r, tw_i)
}

/// Size-32 codelet, **4x8 mixed radix** (valid when `C == 4`). N = 32 = 8 registers.
///
/// This is the first size where `R > C` (8 registers, 4 complex each), the regime the flat radix-2
/// codelet handled only with a slow scalar scatter store. Here it is two size-4 column DFTs (on the
/// even/odd register halves) -> six `cmul` twiddles -> tiled `4x4` transpose -> one size-8 column
/// DFT -> contiguous natural-order store. Only six per-lane `cmul`s in the whole transform.
#[inline(always)]
pub fn codelet32<V>(scalars: &mut [V::Element], tw_r: &[V; 6], tw_i: &[V; 6], rot: V, hr2: V)
where
    V: FloatVector + BitwiseVector + Swizzle<<V as GenericVector>::Lanes>,
{
    assert!(scalars.len() >= 8 * V::LANES, "codelet32 needs 64 scalars");
    let x = scalars.as_mut_ptr();
    // SAFETY: in place over the checked buffer.
    unsafe { codelet32_to::<V>(x, x, tw_r, tw_i, rot, hr2) }
}

/// [`codelet32`] from `x` to `y`.
///
/// # Safety
///
/// `x` and `y` are each valid for `8 * V::LANES` scalars and equal or disjoint.
#[inline(always)]
pub unsafe fn codelet32_to<V>(x: *const V::Element, y: *mut V::Element, tw_r: &[V; 6], tw_i: &[V; 6], rot: V, hr2: V)
where
    V: FloatVector + BitwiseVector + Swizzle<<V as GenericVector>::Lanes>,
{
    let lanes = V::LANES; // 8; C = 4, R = 8
    // Even registers -> rows0, odd -> rows1 (complex offsets 8r and 8r+4).
    // SAFETY: per the contract.
    let (rows0, rows1) = unsafe {
        (
            [
                V::load_unaligned(x),
                V::load_unaligned(x.add(2 * lanes)),
                V::load_unaligned(x.add(4 * lanes)),
                V::load_unaligned(x.add(6 * lanes)),
            ],
            [
                V::load_unaligned(x.add(lanes)),
                V::load_unaligned(x.add(3 * lanes)),
                V::load_unaligned(x.add(5 * lanes)),
                V::load_unaligned(x.add(7 * lanes)),
            ],
        )
    };

    // Size-4 column DFTs down each half.
    let mut mid0 = column_butterfly4(rows0, rot);
    let mut mid1 = column_butterfly4(rows1, rot);

    // Mixed-radix twiddles (k1 = 0 is identity).
    let mut k1 = 1;
    while k1 < 4 {
        mid0[k1] = cmul(mid0[k1], tw_r[2 * k1 - 2], tw_i[2 * k1 - 2]);
        mid1[k1] = cmul(mid1[k1], tw_r[2 * k1 - 1], tw_i[2 * k1 - 1]);
        k1 += 1;
    }

    // Tiled transpose, then one size-8 column DFT.
    let transposed = transpose_8x4_to_4x8(mid0, mid1);
    let out = column_butterfly8(transposed, rot, hr2);

    // Contiguous natural-order store.
    // SAFETY: per the contract.
    unsafe {
        out[0].store_unaligned(y);
        out[1].store_unaligned(y.add(lanes));
        out[2].store_unaligned(y.add(2 * lanes));
        out[3].store_unaligned(y.add(3 * lanes));
        out[4].store_unaligned(y.add(4 * lanes));
        out[5].store_unaligned(y.add(5 * lanes));
        out[6].store_unaligned(y.add(6 * lanes));
        out[7].store_unaligned(y.add(7 * lanes));
    }
}

/// Transpose an `8x8` complex array as four `4x4` tiles with the
/// off-diagonal tiles crossed. Used by [`codelet64`] between the two size-8 stages.
#[inline(always)]
pub fn transpose_8x8<V: FloatVector + Swizzle<<V as GenericVector>::Lanes>>(
    rows0: [V; 8],
    rows1: [V; 8],
) -> ([V; 8], [V; 8]) {
    let t00 = transpose4x4([rows0[0], rows0[1], rows0[2], rows0[3]]);
    let t01 = transpose4x4([rows0[4], rows0[5], rows0[6], rows0[7]]);
    let t10 = transpose4x4([rows1[0], rows1[1], rows1[2], rows1[3]]);
    let t11 = transpose4x4([rows1[4], rows1[5], rows1[6], rows1[7]]);
    (
        [t00[0], t00[1], t00[2], t00[3], t10[0], t10[1], t10[2], t10[3]],
        [t01[0], t01[1], t01[2], t01[3], t11[0], t11[1], t11[2], t11[3]],
    )
}

/// Twiddles for [`codelet64`]: the `8x8` mixed-radix factors `W_64^{k1*n2}` for `k1 in 1..8`.
/// 14 vectors: slot `k1-1` covers columns `n2 = 0..4` (`mid0[k1]`), slot `k1-1+7` covers `n2 = 4..8`.
#[inline(always)]
pub fn build_twiddles64<V>(dir: Direction) -> ([V; 14], [V; 14])
where
    V: FloatVector,
    V::Element: FftReal,
{
    let mut tw_r = [V::EMPTY; 14];
    let mut tw_i = [V::EMPTY; 14];
    for k1 in 1..8 {
        tw_r[k1 - 1] = build_lanes::<V>(|l| <V::Element as FftReal>::twiddle(k1 * (l / 2), 64, dir).re);
        tw_i[k1 - 1] = build_lanes::<V>(|l| <V::Element as FftReal>::twiddle(k1 * (l / 2), 64, dir).im);
        tw_r[k1 - 1 + 7] = build_lanes::<V>(|l| <V::Element as FftReal>::twiddle(k1 * (4 + l / 2), 64, dir).re);
        tw_i[k1 - 1 + 7] = build_lanes::<V>(|l| <V::Element as FftReal>::twiddle(k1 * (4 + l / 2), 64, dir).im);
    }
    (tw_r, tw_i)
}

/// Size-64 codelet, **8x8 mixed radix** (valid when `C == 4`). N = 64 = 16 registers.
///
/// Two size-8 column DFTs on the even/odd register halves -> 14 `cmul` twiddles -> tiled `8x8`
/// transpose -> two more size-8 column DFTs -> contiguous store. The 8x8 working set is 16
/// vectors (the entire AVX register file), so some spilling is unavoidable. The **compute order
/// is the critical part**: each half is computed to
/// completion and then not referenced for a while, and the output halves are stored one at a
/// time, so the register allocator spills each half as one _coherent_ block (sequential stack
/// traffic) instead of thrashing individual vectors throughout. The order alone cuts this
/// codelet's spills several-fold.
#[inline(always)]
pub fn codelet64<V>(scalars: &mut [V::Element], tw_r: &[V; 14], tw_i: &[V; 14], rot: V, hr2: V)
where
    V: FloatVector + BitwiseVector + Swizzle<<V as GenericVector>::Lanes>,
{
    codelet64_with::<V, _>(scalars, &(tw_r, tw_i), rot, hr2);
}

/// Where a codelet reads twiddle slot `s` from. Reading at the point of use matters once the
/// codelet fills the register file: twiddles loaded up front get spilled and copied.
pub trait TwiddleSlots<V> {
    /// Slot `s`, as `(re, im)` duplicated per complex.
    fn slot(&self, s: usize) -> (V, V);
}

impl<V: Copy, const K: usize> TwiddleSlots<V> for (&[V; K], &[V; K]) {
    #[inline(always)]
    fn slot(&self, s: usize) -> (V, V) {
        (self.0[s], self.1[s])
    }
}

/// The flat plan-time tables of [`build_codelet_twiddles_flat`]: `V::LANES` reals per slot.
pub struct FlatSlots<'a, E>(pub &'a [E], pub &'a [E]);

impl<V: GenericVector> TwiddleSlots<V> for FlatSlots<'_, V::Element> {
    #[inline(always)]
    fn slot(&self, s: usize) -> (V, V) {
        (
            V::from_slice(&self.0[s * V::LANES..]),
            V::from_slice(&self.1[s * V::LANES..]),
        )
    }
}

/// [`codelet64`] over any [`TwiddleSlots`].
#[inline(always)]
pub fn codelet64_with<V, T>(scalars: &mut [V::Element], tw: &T, rot: V, hr2: V)
where
    V: FloatVector + BitwiseVector + Swizzle<<V as GenericVector>::Lanes>,
    T: TwiddleSlots<V>,
{
    assert!(scalars.len() >= 16 * V::LANES, "codelet64 needs 128 scalars");
    let x = scalars.as_mut_ptr();
    // SAFETY: in place over the checked buffer.
    unsafe { codelet64_with_to::<V, T>(x, x, tw, rot, hr2) }
}

/// [`codelet64_with`] from `x` to `y`. Raw pointers: no per-access bounds checks, which
/// would be memory-op scheduling barriers.
///
/// # Safety
///
/// `x` and `y` are each valid for `16 * V::LANES` scalars and equal or disjoint.
#[inline(always)]
pub unsafe fn codelet64_with_to<V, T>(x: *const V::Element, y: *mut V::Element, tw: &T, rot: V, hr2: V)
where
    V: FloatVector + BitwiseVector + Swizzle<<V as GenericVector>::Lanes>,
    T: TwiddleSlots<V>,
{
    let lanes = V::LANES; // 8; C = 4, R = 16

    // One half at a time (even registers, then odd), each finished before the next loads, so
    // the spills fall on whole finished halves. Literal indices throughout: a
    // rolled loop keeps the arrays in memory.
    // SAFETY (loads): per the contract (register `2r + 1 < 16`).
    macro_rules! half {
        ($h:literal, $s:literal) => {{
            let rows = unsafe {
                [
                    V::load_unaligned(x.add($h * lanes)),
                    V::load_unaligned(x.add((2 + $h) * lanes)),
                    V::load_unaligned(x.add((4 + $h) * lanes)),
                    V::load_unaligned(x.add((6 + $h) * lanes)),
                    V::load_unaligned(x.add((8 + $h) * lanes)),
                    V::load_unaligned(x.add((10 + $h) * lanes)),
                    V::load_unaligned(x.add((12 + $h) * lanes)),
                    V::load_unaligned(x.add((14 + $h) * lanes)),
                ]
            };
            // Size-8 column DFTs, then the mixed-radix twiddles (k1 = 0 identity).
            let m = column_butterfly8(rows, rot, hr2);
            macro_rules! tw {
                ($k1:literal) => {{
                    let (r, i) = tw.slot($k1 - 1 + $s);
                    cmul(m[$k1], r, i)
                }};
            }
            [m[0], tw!(1), tw!(2), tw!(3), tw!(4), tw!(5), tw!(6), tw!(7)]
        }};
    }
    let mid0 = half!(0, 0);
    let mid1 = half!(1, 7);

    // Tiled transpose, then the second size-8 column DFTs, each half stored as soon as it
    // exists: out0[r] -> register 2r, out1[r] -> register 2r+1.
    let (t0, t1) = transpose_8x8(mid0, mid1);
    // SAFETY (stores): per the contract.
    macro_rules! out {
        ($t:expr, $h:literal) => {{
            let o = column_butterfly8($t, rot, hr2);
            unsafe {
                o[0].store_unaligned(y.add($h * lanes));
                o[1].store_unaligned(y.add((2 + $h) * lanes));
                o[2].store_unaligned(y.add((4 + $h) * lanes));
                o[3].store_unaligned(y.add((6 + $h) * lanes));
                o[4].store_unaligned(y.add((8 + $h) * lanes));
                o[5].store_unaligned(y.add((10 + $h) * lanes));
                o[6].store_unaligned(y.add((12 + $h) * lanes));
                o[7].store_unaligned(y.add((14 + $h) * lanes));
            }
        }};
    }
    out!(t0, 0);
    out!(t1, 1);
}

/// Packed `8 x 4 -> 4 x 8` complex transpose: two [`transpose4x4`] tiles, interleaved so
/// output `2i` is column `i` of rows `0..4` and `2i + 1` is column `i` of rows `4..8`.
#[inline(always)]
pub fn transpose8_packed<V: FloatVector>(rows: [V; 8]) -> [V; 8] {
    let a = transpose4x4([rows[0], rows[1], rows[2], rows[3]]);
    let b = transpose4x4([rows[4], rows[5], rows[6], rows[7]]);

    [a[0], b[0], a[1], b[1], a[2], b[2], a[3], b[3]]
}

/// Multiply `x` by `W_M^e`, with `e < M` a compile-time literal at every call site so the
/// branches fold: the eighth-turn exponents become a rotate, an add and a scale, the
/// quarter turn a rotate, the half turn a negate, and only the rest a [`cmul`] against the
/// splatted table row `e` (`V::LANES` scalars at `wr`/`wi + e * LANES`).
///
/// # Safety
///
/// `wr` and `wi` hold at least `(e + 1) * V::LANES` scalars.
#[inline(always)]pub(crate) unsafe fn apply_pow<V>(x: V, e: usize, m: usize, rot: V, hr2: V, wr: *const V::Element, wi: *const V::Element) -> V
where
    V: FloatVector + BitwiseVector + Swizzle<<V as GenericVector>::Lanes>,
{
    if e == 0 {
        x
    } else if 8 * e == m {
        hr2 * (rotate(x, rot) + x)
    } else if 4 * e == m {
        rotate(x, rot)
    } else if 8 * e == 3 * m {
        hr2 * (rotate(x, rot) - x)
    } else if 2 * e == m {
        -x
    } else {
        unsafe { cmul(x, V::load(wr.add(e * V::LANES)), V::load(wi.add(e * V::LANES))) }
    }
}

/// A 16-point FFT **down** 16 rows of `C = LANES/2` independent columns each (4x4 mixed
/// radix). Row `i` is read from `src + i * stride` and
/// bin `i` written to `dst + i * stride` (scalars). `src` and `dst` may alias.
///
/// Rows load only when their size-4 column needs them, and outputs store as soon as they
/// exist, so at most one size-4 group plus the mids are live (the coherent-spill order).
///
/// # Safety
///
/// Every `src`/`dst + i * stride` for `i < 16` is valid for `LANES` scalars; `wr`/`wi` hold
/// the 16 splatted `W_16^e` rows.
#[inline(always)]pub(crate) unsafe fn vertical16<V>(
    src: *const V::Element,
    dst: *mut V::Element,
    stride: usize,
    rot: V,
    hr2: V,
    wr: *const V::Element,
    wi: *const V::Element,
) where
    V: FloatVector + BitwiseVector + Swizzle<<V as GenericVector>::Lanes>,
{
    macro_rules! ld {
        ($i:expr) => {
            unsafe { V::load(src.add($i * stride)) }
        };
    }
    macro_rules! pw {
        ($x:expr, $e:expr) => {
            unsafe { apply_pow($x, $e, 16, rot, hr2, wr, wi) }
        };
    }

    let m1 = column_butterfly4([ld!(1), ld!(5), ld!(9), ld!(13)], rot);
    let m1 = [m1[0], pw!(m1[1], 1), pw!(m1[2], 2), pw!(m1[3], 3)];

    let m2 = column_butterfly4([ld!(2), ld!(6), ld!(10), ld!(14)], rot);
    let m2 = [m2[0], pw!(m2[1], 2), pw!(m2[2], 4), pw!(m2[3], 6)];

    let m3 = column_butterfly4([ld!(3), ld!(7), ld!(11), ld!(15)], rot);
    let m3 = [m3[0], pw!(m3[1], 3), pw!(m3[2], 6), pw!(m3[3], 9)];

    // The untwiddled group last: it needs no intermediates.
    let m0 = column_butterfly4([ld!(0), ld!(4), ld!(8), ld!(12)], rot);

    macro_rules! out {
        ($($i:literal),*) => {$(
            let o = column_butterfly4([m0[$i], m1[$i], m2[$i], m3[$i]], rot);
            unsafe {
                o[0].store(dst.add($i * stride));
                o[1].store(dst.add(($i + 4) * stride));
                o[2].store(dst.add(($i + 8) * stride));
                o[3].store(dst.add(($i + 12) * stride));
            }
        )*};
    }

    out!(0, 1, 2, 3);
}

/// [`vertical16`]'s 32-point sibling: 4x8 mixed radix. Same contract,
/// with 32 rows and the 32 `W_32^e` rows.
///
/// # Safety
///
/// As [`vertical16`], for 32 rows.
#[inline(always)]pub(crate) unsafe fn vertical32<V>(
    src: *const V::Element,
    dst: *mut V::Element,
    stride: usize,
    rot: V,
    hr2: V,
    wr: *const V::Element,
    wi: *const V::Element,
) where
    V: FloatVector + BitwiseVector + Swizzle<<V as GenericVector>::Lanes>,
{
    macro_rules! ld {
        ($i:expr) => {
            unsafe { V::load(src.add($i * stride)) }
        };
    }
    macro_rules! pw {
        ($x:expr, $e:expr) => {
            unsafe { apply_pow($x, $e, 32, rot, hr2, wr, wi) }
        };
    }
    macro_rules! group {
        ($k:literal) => {{
            let m = column_butterfly4([ld!($k), ld!($k + 8), ld!($k + 16), ld!($k + 24)], rot);
            [m[0], pw!(m[1], $k), pw!(m[2], 2 * $k), pw!(m[3], 3 * $k)]
        }};
    }

    let m1 = group!(1);
    let m2 = group!(2);
    let m3 = group!(3);
    let m4 = group!(4);
    let m5 = group!(5);
    let m6 = group!(6);
    let m7 = group!(7);
    let m0 = column_butterfly4([ld!(0), ld!(8), ld!(16), ld!(24)], rot);

    macro_rules! out {
        ($($i:literal),*) => {$(
            let o = column_butterfly8([m0[$i], m1[$i], m2[$i], m3[$i], m4[$i], m5[$i], m6[$i], m7[$i]], rot, hr2);
            unsafe {
                o[0].store(dst.add($i * stride));
                o[1].store(dst.add(($i + 4) * stride));
                o[2].store(dst.add(($i + 8) * stride));
                o[3].store(dst.add(($i + 12) * stride));
                o[4].store(dst.add(($i + 16) * stride));
                o[5].store(dst.add(($i + 20) * stride));
                o[6].store(dst.add(($i + 24) * stride));
                o[7].store(dst.add(($i + 28) * stride));
            }
        )*};
    }

    out!(0, 1, 2, 3);
}

/// Twiddle slots the `8 x M` mixed-radix codelet consumes: `7 * M/4` per-lane column slots
/// (`W_N^{r*c}`, `r in 1..8`, four columns per slot), then `M` splatted row slots (`W_M^e`).
pub(crate) const fn mixed8_slots(m: usize) -> usize {
    7 * (m / 4) + m
}

/// The `N = 8 x M` single transform (`M` in {16, 32}), at 8-lane width (`C = 4` complex per register).
///
/// Phase 1, per set of four columns: load the 8 rows (`x[c + M*r]`), [`column_butterfly8`]
/// down them, twiddle by `W_N^{r*c}`, [`transpose8_packed`], and store so column `c`'s 8 values
/// are contiguous in `scratch` (`c*8 + r`). Phase 2: a vertical `M`-point FFT down `scratch`
/// (rows of 8 complex, two column sets of 4), writing bin `k1 + 8*k2` to `scalars[k2*8 + k1]` -
/// natural order, no final transpose.
///
/// Phase 1 reads `x`, phase 2 writes `y`, so the transform runs in place (`x == y`) or out of
/// place.
///
/// # Safety
///
/// `x`, `y` and `scratch` each hold `2 * 8 * M` scalars, `scratch` distinct from both.
/// `tw_r`/`tw_i` hold [`mixed8_slots`]`(M)` slots of `V::LANES` scalars, laid out as
/// [`build_codelet_twiddles_flat`] writes them.
#[inline(always)]unsafe fn mixed8<V, const M: usize>(
    x: *const V::Element,
    y: *mut V::Element,
    scratch: *mut V::Element,
    tw_r: *const V::Element,
    tw_i: *const V::Element,
    rot: V,
    hr2: V,
) where
    V: FloatVector + BitwiseVector + Swizzle<<V as GenericVector>::Lanes>,
{
    let w = V::LANES;
    let col_slots = 7 * (M / 4);

    // SAFETY (whole body): every offset below stays inside the 2*8*M-scalar buffers and the
    // twiddle tables, per the layout in the contract.
    unsafe {
        let mut cs = 0;
        while cs < M / 4 {
            // Row r of the 8 x M matrix starts at complex `M*r`, and this column set at `4*cs`.
            let rows = [
                V::load(x.add(2 * (4 * cs))),
                V::load(x.add(2 * (4 * cs + M))),
                V::load(x.add(2 * (4 * cs + 2 * M))),
                V::load(x.add(2 * (4 * cs + 3 * M))),
                V::load(x.add(2 * (4 * cs + 4 * M))),
                V::load(x.add(2 * (4 * cs + 5 * M))),
                V::load(x.add(2 * (4 * cs + 6 * M))),
                V::load(x.add(2 * (4 * cs + 7 * M))),
            ];

            let mid = column_butterfly8(rows, rot, hr2);

            let t = 7 * cs * w;

            let mid = [
                mid[0],
                cmul(mid[1], V::load(tw_r.add(t)), V::load(tw_i.add(t))),
                cmul(mid[2], V::load(tw_r.add(t + w)), V::load(tw_i.add(t + w))),
                cmul(mid[3], V::load(tw_r.add(t + 2 * w)), V::load(tw_i.add(t + 2 * w))),
                cmul(mid[4], V::load(tw_r.add(t + 3 * w)), V::load(tw_i.add(t + 3 * w))),
                cmul(mid[5], V::load(tw_r.add(t + 4 * w)), V::load(tw_i.add(t + 4 * w))),
                cmul(mid[6], V::load(tw_r.add(t + 5 * w)), V::load(tw_i.add(t + 5 * w))),
                cmul(mid[7], V::load(tw_r.add(t + 6 * w)), V::load(tw_i.add(t + 6 * w))),
            ];

            let tr = transpose8_packed(mid);

            // Column `4*cs + i`: rows 0..4 then 4..8, contiguous at complex `(4*cs + i) * 8`.
            let base = scratch.add(2 * (32 * cs));
            tr[0].store(base);
            tr[1].store(base.add(8));
            tr[2].store(base.add(16));
            tr[3].store(base.add(24));
            tr[4].store(base.add(32));
            tr[5].store(base.add(40));
            tr[6].store(base.add(48));
            tr[7].store(base.add(56));

            cs += 1;
        }

        let (wr, wi) = (tw_r.add(col_slots * w), tw_i.add(col_slots * w));

        // Phase 2: rows of 8 complex = 16 scalars apart, two column sets of 4 complex.
        let mut cs2 = 0;
        while cs2 < 2 {
            let src = scratch.add(2 * 4 * cs2).cast_const();
            let dst = y.add(2 * 4 * cs2);

            if const { M == 16 } {
                vertical16(src, dst, 16, rot, hr2, wr, wi);
            } else {
                vertical32(src, dst, 16, rot, hr2, wr, wi);
            }

            cs2 += 1;
        }
    }
}

/// Twiddle slots of the `16 x 32` codelet: 15 column slots per set of four columns
/// (`W_512^{k1 * c}`, `k1 in 1..16`), then 32 splatted `W_32^e` rows, then 16 `W_16^e` rows.
const MIXED16X32_COL: usize = 8 * 15;

/// `N = 512 = 16 x 32` in two phases, at 8-lane width.
///
/// Phase 1, per set `cs` of four columns: a [`vertical16`] down the 16 rows `x[32 r + 4 cs ..]`
/// into the same slots of `y` (staging), then twiddle by `W_512^{k1 c}`, [`transpose4x4`], and
/// store so that `scratch[16 c + k1] = Y[k1, c]`. Phase 2, per four-bin set of `k1`: a
/// [`vertical32`] down `scratch` (rows of 16 complex) into `y`, bin `k1 + 16 k2`.
///
/// # Safety
///
/// `x`, `y` and `scratch` each hold 1024 scalars, `x` and `y` equal or disjoint, `scratch`
/// distinct from both. `wr`/`wi` hold `codelet_slots(512)` slots of `V::LANES` scalars.
#[inline(always)]
unsafe fn mixed16x32<V>(
    x: *const V::Element,
    y: *mut V::Element,
    scratch: *mut V::Element,
    wr: *const V::Element,
    wi: *const V::Element,
    rot: V,
    hr2: V,
) where
    V: FloatVector + BitwiseVector + Swizzle<<V as GenericVector>::Lanes>,
{
    let w = V::LANES;

    // SAFETY (whole body): every offset stays inside the 1024-scalar buffers and the tables.
    unsafe {
        let (r32, i32_) = (wr.add(w * MIXED16X32_COL), wi.add(w * MIXED16X32_COL));
        let (r16, i16_) = (wr.add(w * (MIXED16X32_COL + 32)), wi.add(w * (MIXED16X32_COL + 32)));

        let mut cs = 0;
        while cs < 8 {
            // Column set `cs` owns its 16 row slots of `y` (phase 2 overwrites them).
            let stage = y.add(8 * cs);
            vertical16(x.add(8 * cs), stage, 64, rot, hr2, r16, i16_);

            let (r, i) = (wr.add(15 * w * cs), wi.add(15 * w * cs));
            let base = scratch.add(128 * cs);

            // Rows `4 j .. 4 j + 4` (twiddle slot `k1 - 1`, row 0 is untwiddled).
            macro_rules! tw {
                // `wrapping_sub` only so the dead `k == 0` arm compiles.
                ($k:expr) => {{
                    let s = w * ($k as usize).wrapping_sub(1);
                    cmul(V::load(stage.add(64 * $k)), V::load(r.add(s)), V::load(i.add(s)))
                }};
            }
            macro_rules! quad {
                ($($j:literal),*) => {$(
                    let first = if $j == 0 { V::load(stage) } else { tw!(4 * $j) };
                    let t = transpose4x4([first, tw!(4 * $j + 1), tw!(4 * $j + 2), tw!(4 * $j + 3)]);
                    t[0].store(base.add(8 * $j));
                    t[1].store(base.add(32 + 8 * $j));
                    t[2].store(base.add(64 + 8 * $j));
                    t[3].store(base.add(96 + 8 * $j));
                )*};
            }

            quad!(0, 1, 2, 3);

            cs += 1;
        }

        let mut j2 = 0;
        while j2 < 4 {
            vertical32(scratch.add(8 * j2).cast_const(), y.add(8 * j2), 32, rot, hr2, r32, i32_);
            j2 += 1;
        }
    }
}

/// Which sizes the `C == 4` interleaved codelets cover.
#[must_use]
pub fn codelet_covers(n: usize) -> bool {
    matches!(n, 8 | 16 | 32 | 64 | 128 | 256 | 512)
}

/// Whether the size-`n` codelet needs a scratch buffer (the two-phase mixed-radix sizes).
#[must_use]
pub fn codelet_needs_scratch(n: usize) -> bool {
    n >= 128
}

/// Number of twiddle _slots_ the size-`n` codelet consumes (`codelet8` = 1, `16` = 4, `32` = 6,
/// `64` = 14, then [`mixed8_slots`]).
pub(crate) const fn codelet_slots(n: usize) -> usize {
    match n {
        8 => 1,
        16 => 4,
        32 => 6,
        64 => 14,
        128 => mixed8_slots(16),
        256 => mixed8_slots(32),
        512 => MIXED16X32_COL + 32 + 16,
        _ => panic!("no codelet for N"),
    }
}

/// The codelet lane count / register width these C==4 codelets are built for.
pub(crate) const CODELET_LANES: usize = 8;

/// Plan-time twiddle tables for the size-`n` codelet, **pre-duplicated and flat** so the executor
/// reconstructs each per-lane vector with a single `from_slice` (no `sin`/`cos`, no per-lane
/// packing on the hot path). Layout: `slot`-major, `CODELET_LANES` reals then the same for imags,
/// with each complex twiddle duplicated across its two lanes (`lane l -> complex l/2`). Returns
/// `(tw_r, tw_i)`, each `slots * 8` scalars. Panics unless [`codelet_covers`].
#[must_use]
pub fn build_codelet_twiddles_flat<E: FftReal>(n: usize, dir: Direction) -> (Box<[E]>, Box<[E]>) {
    let slots = codelet_slots(n);
    let zero = E::from_f64(0.0);
    let mut r = alloc::vec![zero; slots * CODELET_LANES];
    let mut i = alloc::vec![zero; slots * CODELET_LANES];

    // Fill one slot from a per-complex-position twiddle index (duplicated across each pair of lanes).
    let mut set = |slot: usize, idx: &dyn Fn(usize) -> usize| {
        for l in 0..CODELET_LANES {
            let w = E::twiddle(idx(l / 2), n, dir);
            r[slot * CODELET_LANES + l] = w.re;
            i[slot * CODELET_LANES + l] = w.im;
        }
    };

    // Slot layout mirrors `build_twiddles16/32/64` exactly. Unused slots (codelet16's slot 0) stay
    // zero. The codelet reads `a[0]` untwiddled, so they are never loaded.
    match n {
        8 => {
            // Single slot: the size-8 twiddle `W_8^p` for complex position `p` (matches build_twiddles8).
            set(0, &|p| p);
        }
        16 => {
            for k1 in 1..4 {
                set(k1, &|p| k1 * p);
            }
        }
        32 => {
            for k1 in 1..4 {
                set(2 * k1 - 2, &|p| k1 * p);
                set(2 * k1 - 1, &|p| k1 * (4 + p));
            }
        }
        64 => {
            for k1 in 1..8 {
                set(k1 - 1, &|p| k1 * p);
                set(k1 - 1 + 7, &|p| k1 * (4 + p));
            }
        }
        128 | 256 => {
            // Column slots: set `cs`, row `r` covers columns `4*cs + p`, twiddle W_N^{r*c}.
            let m = n / 8;
            for cs in 0..m / 4 {
                for row in 1..8 {
                    set(7 * cs + row - 1, &|p| row * (4 * cs + p));
                }
            }

            // Row slots: W_M^e splatted, for the vertical M-point phase.
            let base = 7 * (m / 4);
            for e in 0..m {
                let w = E::twiddle(e, m, dir);
                for l in 0..CODELET_LANES {
                    r[(base + e) * CODELET_LANES + l] = w.re;
                    i[(base + e) * CODELET_LANES + l] = w.im;
                }
            }
        }
        512 => {
            // `mixed16x32`: column slots `15 cs + k1 - 1` hold W_512^{k1 c}, then the splatted
            // W_32^e and W_16^e rows of its two vertical phases.
            for cs in 0..8 {
                for k1 in 1..16 {
                    set(15 * cs + k1 - 1, &|p| k1 * (4 * cs + p));
                }
            }
            let mut base = MIXED16X32_COL;
            for m in [32, 16] {
                for e in 0..m {
                    let w = E::twiddle(e, m, dir);
                    for l in 0..CODELET_LANES {
                        r[(base + e) * CODELET_LANES + l] = w.re;
                        i[(base + e) * CODELET_LANES + l] = w.im;
                    }
                }
                base += m;
            }
        }
        _ => unreachable!(),
    }
    (r.into_boxed_slice(), i.into_boxed_slice())
}

/// Run the size-`n` interleaved codelet on `scalars` in place, loading the pre-packed flat twiddles
/// (see [`build_codelet_twiddles_flat`]) with one `from_slice` per slot. **Only valid when
/// `V::LANES == 8`** (`C == 4`), and callers must guard on that.
///
/// `#[inline(always)]` so it inherits the caller's `target_feature` - a non-inlined generic call
/// from a dispatch context compiles to a baseline (non-SIMD) function.
#[inline(always)]
pub fn run_codelet_from_flat<V>(
    n: usize,
    scalars: &mut [V::Element],
    tw_r: &[V::Element],
    tw_i: &[V::Element],
    dir: Direction,
) where
    V: FloatVector + BitwiseVector + Swizzle<<V as GenericVector>::Lanes>,
    V::Element: FftReal,
{
    match n {
        8 => run_codelet_n::<V, 8>(scalars, tw_r, tw_i, dir),
        16 => run_codelet_n::<V, 16>(scalars, tw_r, tw_i, dir),
        32 => run_codelet_n::<V, 32>(scalars, tw_r, tw_i, dir),
        64 => run_codelet_n::<V, 64>(scalars, tw_r, tw_i, dir),
        _ => panic!("no codelet for N={n}"),
    }
}

/// [`run_codelet_from_flat`] at a compile-time size, so a per-size entry point carries only its
/// own codelet. One up-front check covers the buffer and both tables, which lets every twiddle
/// load below go unchecked.
///
/// # Panics
///
/// Panics unless `V::LANES == 8`, `scalars` holds `2 * N` reals and the tables hold the size-`N`
/// slot count (see [`build_codelet_twiddles_flat`]).
#[inline(always)]
pub fn run_codelet_n<V, const N: usize>(
    scalars: &mut [V::Element],
    tw_r: &[V::Element],
    tw_i: &[V::Element],
    dir: Direction,
) where
    V: FloatVector + BitwiseVector + Swizzle<<V as GenericVector>::Lanes>,
    V::Element: FftReal,
{
    assert!(scalars.len() >= 2 * N, "interleaved codelet buffers do not match N={N}");
    let x = scalars.as_mut_ptr();
    // SAFETY: in place over the checked buffer.
    unsafe { run_codelet_n_to::<V, N>(x, x, tw_r, tw_i, dir) }
}

/// [`run_codelet_n`] from the AoS signal at `x` to `y`.
///
/// # Safety
///
/// `x` and `y` are each valid for `2 N` scalars and equal or disjoint.
///
/// # Panics
///
/// Panics unless `V::LANES == 8` and the tables hold the size-`N` slot count.
#[inline(always)]
pub unsafe fn run_codelet_n_to<V, const N: usize>(
    x: *const V::Element,
    y: *mut V::Element,
    tw_r: &[V::Element],
    tw_i: &[V::Element],
    dir: Direction,
) where
    V: FloatVector + BitwiseVector + Swizzle<<V as GenericVector>::Lanes>,
    V::Element: FftReal,
{
    let w = CODELET_LANES;
    let slots = const { codelet_slots(N) };

    assert!(
        V::LANES == CODELET_LANES && tw_r.len() >= slots * w && tw_i.len() >= slots * w,
        "interleaved codelet buffers do not match N={N}"
    );

    // Literal slot indices, so the loads fold to fixed offsets.
    macro_rules! tw {
        ($($s:literal),*) => {
            ([$(V::from_slice(&tw_r[$s * w..])),*], [$(V::from_slice(&tw_i[$s * w..])),*])
        };
    }

    // `if const`, so each size instantiates only its own codelet.
    // SAFETY (each arm): `x`/`y` hold `2 N` scalars per the contract.
    unsafe {
        thermite::const_match! { N;
            8 => {
                // One W_8 twiddle vector. The second-stage rotation is its own +/-i sign mask.
                let r = V::from_slice(&tw_r[0..]);
                let i = V::from_slice(&tw_i[0..]);
                codelet8_to::<V>(x, y, r, i, codelet8_rot_b4::<V>(dir));
            },
            16 => {
                let (r, i) = tw!(0, 1, 2, 3);
                codelet16_to::<V>(x, y, &r, &i, rotation_mask::<V>(dir));
            },
            32 => {
                let (r, i) = tw!(0, 1, 2, 3, 4, 5);
                codelet32_to::<V>(x, y, &r, &i, rotation_mask::<V>(dir), half_root2::<V>());
            },
            64 => {
                // Read at the point of use: loading all 28 up front spills and copies them.
                codelet64_with_to::<V, _>(x, y, &FlatSlots(tw_r, tw_i), rotation_mask::<V>(dir), half_root2::<V>());
            },
            _ => panic!("no codelet for N={N}"),
        }
    }
}

/// [`run_codelet_from_flat`] for the two-phase mixed-radix sizes (`N` in {128, 256}), which
/// need `scratch` (`2 * N` scalars). Kept a separate entry point so the small codelets do not
/// carry this path's code and stack frame.
#[inline(always)]
pub fn run_mixed_from_flat<V>(
    n: usize,
    scalars: &mut [V::Element],
    scratch: &mut [V::Element],
    tw_r: &[V::Element],
    tw_i: &[V::Element],
    dir: Direction,
) where
    V: FloatVector + BitwiseVector + Swizzle<<V as GenericVector>::Lanes>,
    V::Element: FftReal,
{
    let rot = rotation_mask::<V>(dir);
    let w = V::LANES;

    match n {
        128 | 256 => {
            assert!(
                scalars.len() >= 2 * n
                    && scratch.len() >= 2 * n
                    && w == CODELET_LANES
                    && tw_r.len() >= codelet_slots(n) * w
                    && tw_i.len() >= codelet_slots(n) * w,
                "mixed-radix codelet buffers do not match N={n}"
            );

            let (s, t) = (scalars.as_mut_ptr(), scratch.as_mut_ptr());
            let (r, i) = (tw_r.as_ptr(), tw_i.as_ptr());

            // SAFETY: the lengths and the lane count are checked just above.
            unsafe {
                if n == 128 {
                    mixed8::<V, 16>(s, s, t, r, i, rot, half_root2::<V>());
                } else {
                    mixed8::<V, 32>(s, s, t, r, i, rot, half_root2::<V>());
                }
            }
        }
        _ => panic!("no codelet for N={n}"),
    }
}

/// [`run_mixed_from_flat`] at a compile-time size: each instantiation carries only its own
/// codelet, and a size this family lacks compiles to a panic.
#[inline(always)]
pub fn run_mixed_n<V, const N: usize>(
    scalars: &mut [V::Element],
    scratch: &mut [V::Element],
    tw_r: &[V::Element],
    tw_i: &[V::Element],
    dir: Direction,
) where
    V: FloatVector + BitwiseVector + Swizzle<<V as GenericVector>::Lanes>,
    V::Element: FftReal,
{
    assert!(scalars.len() >= 2 * N, "mixed-radix codelet buffers do not match N={N}");
    let x = scalars.as_mut_ptr();
    // SAFETY: in place over the checked buffer.
    unsafe { run_mixed_n_to::<V, N>(x, x, scratch, tw_r, tw_i, dir) }
}

/// [`run_mixed_n`] from the AoS signal at `x` to `y`.
///
/// # Safety
///
/// `x` and `y` are each valid for `2 N` scalars and equal or disjoint, and distinct from
/// `scratch`.
///
/// # Panics
///
/// Panics unless the lane count, `scratch` and the tables match `N`.
#[inline(always)]
pub unsafe fn run_mixed_n_to<V, const N: usize>(
    x: *const V::Element,
    y: *mut V::Element,
    scratch: &mut [V::Element],
    tw_r: &[V::Element],
    tw_i: &[V::Element],
    dir: Direction,
) where
    V: FloatVector + BitwiseVector + Swizzle<<V as GenericVector>::Lanes>,
    V::Element: FftReal,
{
    if const { N == 128 || N == 256 || N == 512 } {
        let w = V::LANES;
        assert!(
            scratch.len() >= 2 * N
                && w == CODELET_LANES
                && tw_r.len() >= codelet_slots(N) * w
                && tw_i.len() >= codelet_slots(N) * w,
            "mixed-radix codelet buffers do not match N={N}"
        );

        let rot = rotation_mask::<V>(dir);
        let t = scratch.as_mut_ptr();
        let (r, i) = (tw_r.as_ptr(), tw_i.as_ptr());

        // SAFETY: the lengths and the lane count are checked just above, and `x`/`y` per the contract.
        unsafe {
            thermite::const_match! { N;
                128 => mixed8::<V, 16>(x, y, t, r, i, rot, half_root2::<V>()),
                256 => mixed8::<V, 32>(x, y, t, r, i, rot, half_root2::<V>()),
                _ => mixed16x32::<V>(x, y, t, r, i, rot, half_root2::<V>()),
            }
        }
    } else {
        panic!("no mixed-radix codelet for N={N}")
    }
}

/// One cross-register radix-2 DIF stage: butterfly two whole registers of interleaved complex
/// whose partners lie a full register (or more) apart.
///
/// This is the _easy_ half of the interleaved FFT. When the butterfly distance is >= `C` complex,
/// partner `c` and `c + distance` sit in different registers at the _same_ lane, so all `C`
/// complex butterfly in parallel with no shuffle at all: `sum = a + b` lane-wise, `diff =
/// (a - b) * w` via one [`cmul`]. The twiddle `wr`/`wi` is per-lane (it varies with position
/// within the register), pre-split and duplicated per complex at plan time exactly like the tail's.
///
/// Returns `(sum, diff)` for the low and high output registers respectively.
#[inline(always)]
pub fn xreg_stage<V>(a: V, b: V, wr: V, wi: V) -> (V, V)
where
    V: FloatVector + Swizzle<<V as GenericVector>::Lanes>,
{
    let sum = a + b;
    let diff = cmul(a - b, wr, wi);
    (sum, diff)
}

#[cfg(test)]
mod tests {
    use super::*;

    use thermite::backend::x86_v3::X86V3;
    use thermite::simd::Simd;

    type V = Vector<<X86V3 as Simd>::f32x8>; // 4 interleaved complex per register

    /// `cmul` must match scalar complex multiplication on every packed complex.
    #[test]
    fn cmul_matches_scalar() {
        // Four distinct (a, w) complex pairs packed into one register each.
        let ar = [1.0f32, -2.0, 0.5, 3.0];
        let ai = [0.5f32, 1.5, -1.0, 2.0];
        let wr = [0.8f32, -0.6, 1.0, 0.0];
        let wi = [0.6f32, 0.8, 0.0, -1.0];

        let a = V::new([ar[0], ai[0], ar[1], ai[1], ar[2], ai[2], ar[3], ai[3]]);
        // Twiddle, duplicated per complex.
        let wr_v = V::new([wr[0], wr[0], wr[1], wr[1], wr[2], wr[2], wr[3], wr[3]]);
        let wi_v = V::new([wi[0], wi[0], wi[1], wi[1], wi[2], wi[2], wi[3], wi[3]]);

        let got = cmul(a, wr_v, wi_v).into_array();

        for k in 0..4 {
            let want_re = ar[k] * wr[k] - ai[k] * wi[k];
            let want_im = ar[k] * wi[k] + ai[k] * wr[k];

            assert!(
                (got[2 * k] - want_re).abs() < 1e-6,
                "complex {k} re: {} vs {want_re}",
                got[2 * k]
            );
            assert!(
                (got[2 * k + 1] - want_im).abs() < 1e-6,
                "complex {k} im: {} vs {want_im}",
                got[2 * k + 1]
            );
        }
    }

    /// `swap_re_im` swaps within each pair and nowhere else.
    #[test]
    fn swap_is_a_pairwise_swap() {
        let a = V::new([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
        let got = swap_re_im(a).into_array();
        assert_eq!(got.as_slice(), &[1.0, 0.0, 3.0, 2.0, 5.0, 4.0, 7.0, 6.0]);
    }

    /// The in-register tail computes a genuine size-`C` FFT: for `C=4` (one `f32x8`) it must
    /// match a naive 4-point DFT, up to the bit-reversed output order the DIF sweep produces.
    #[test]
    fn ireg_dft4_matches_naive() {
        // Four arbitrary complex inputs, packed interleaved into one register.
        let x = [(1.0f32, 0.5), (-2.0, 1.5), (0.5, -1.0), (3.0, 2.0)];
        let a = V::new([x[0].0, x[0].1, x[1].0, x[1].1, x[2].0, x[2].1, x[3].0, x[3].1]);

        // Forward twiddles for C=4, indexed by log2(stride). Stride 2 (idx1): position 3 carries
        // W_4^1 = -i, all else identity. Stride 1 (idx0): all identity. Signs: +1 on the low
        // (sum) complex of each stage's blocks, -1 on the high (difference) complex.
        let zero = V::splat(0.0);
        let mut signs = [zero; 4];
        let mut wr = [zero; 4];
        let mut wi = [zero; 4];

        signs[1] = V::new([1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0]);
        wr[1] = V::new([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]);
        wi[1] = V::new([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, -1.0]);

        signs[0] = V::new([1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0]);
        wr[0] = V::splat(1.0);
        wi[0] = zero;

        let got = ireg_tail(a, &signs, &wr, &wi).into_array();

        // Naive DFT: X_k = sum_n x_n e^{-2 pi i k n / 4}.
        let mut want = [(0.0f32, 0.0); 4];
        for (k, wk) in want.iter_mut().enumerate() {
            for (n, xn) in x.iter().enumerate() {
                let ang = -core::f32::consts::TAU * (k * n) as f32 / 4.0;
                let (s, cth) = ang.sin_cos();
                // (xr + xi i)(cos + i sin)
                wk.0 += xn.0 * cth - xn.1 * s;
                wk.1 += xn.0 * s + xn.1 * cth;
            }
        }

        // DIF leaves the register in bit-reversed complex order: lanes hold X0, X2, X1, X3.
        let order = [0usize, 2, 1, 3];
        for (slot, &k) in order.iter().enumerate() {
            assert!(
                (got[2 * slot] - want[k].0).abs() < 1e-5,
                "X{k} re: {} vs {}",
                got[2 * slot],
                want[k].0
            );
            assert!(
                (got[2 * slot + 1] - want[k].1).abs() < 1e-5,
                "X{k} im: {} vs {}",
                got[2 * slot + 1],
                want[k].1
            );
        }

        // ...and `inreg_bitrev` restores natural within-register order: lanes hold X0, X1, X2, X3.
        let nat = inreg_bitrev(ireg_tail(a, &signs, &wr, &wi)).into_array();
        for (k, wk) in want.iter().enumerate() {
            assert!(
                (nat[2 * k] - wk.0).abs() < 1e-5,
                "natural X{k} re: {} vs {}",
                nat[2 * k],
                wk.0
            );
            assert!(
                (nat[2 * k + 1] - wk.1).abs() < 1e-5,
                "natural X{k} im: {} vs {}",
                nat[2 * k + 1],
                wk.1
            );
        }
    }

    /// Full composition: a cross-register stage feeding two in-register tails computes a genuine
    /// N=8 FFT (two `f32x8` registers, `C=4`). This exercises `xreg_stage` + `ireg_tail` together
    /// and pins the output permutation the assembled codelet will have to unscramble.
    #[test]
    fn interleaved_dft8_matches_naive() {
        let x: [(f32, f32); 8] = [
            (1.0, 0.5),
            (-2.0, 1.5),
            (0.5, -1.0),
            (3.0, 2.0),
            (0.25, -0.75),
            (-1.5, 0.5),
            (2.0, -2.0),
            (0.0, 1.0),
        ];

        // reg0 = complex 0..3, reg1 = complex 4..7, interleaved.
        let pack = |c: &[(f32, f32)]| V::new([c[0].0, c[0].1, c[1].0, c[1].1, c[2].0, c[2].1, c[3].0, c[3].1]);
        let reg0 = pack(&x[0..4]);
        let reg1 = pack(&x[4..8]);

        // Cross-register stage (distance 4, sub-DFT length 8): high output at position p gets W_8^p.
        // Duplicate each complex twiddle across its two lanes.
        let mut xr = [0.0f32; 8];
        let mut xi = [0.0f32; 8];
        for p in 0..4 {
            let ang = -core::f32::consts::TAU * p as f32 / 8.0;
            let (s, c) = ang.sin_cos();
            xr[2 * p] = c;
            xr[2 * p + 1] = c;
            xi[2 * p] = s;
            xi[2 * p + 1] = s;
        }
        let (mut r0, mut r1) = xreg_stage(reg0, reg1, V::new(xr), V::new(xi));

        // In-register size-4 tails (forward, C=4), same twiddle structure as ireg_dft4_matches_naive.
        let zero = V::splat(0.0);
        let mut signs = [zero; 4];
        let mut wr = [zero; 4];
        let mut wi = [zero; 4];
        signs[1] = V::new([1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0]);
        wr[1] = V::new([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]);
        wi[1] = V::new([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, -1.0]);
        signs[0] = V::new([1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0]);
        wr[0] = V::splat(1.0);

        r0 = ireg_tail(r0, &signs, &wr, &wi);
        r1 = ireg_tail(r1, &signs, &wr, &wi);

        let g0 = r0.into_array();
        let g1 = r1.into_array();

        // Naive DFT8.
        let mut want = [(0.0f32, 0.0); 8];
        for (k, wk) in want.iter_mut().enumerate() {
            for (n, xn) in x.iter().enumerate() {
                let ang = -core::f32::consts::TAU * (k * n) as f32 / 8.0;
                let (s, c) = ang.sin_cos();
                wk.0 += xn.0 * c - xn.1 * s;
                wk.1 += xn.0 * s + xn.1 * c;
            }
        }

        // Derived output permutation: reg0 lanes hold X0,X4,X2,X6, and reg1 holds X1,X5,X3,X7.
        let reg0_order = [0usize, 4, 2, 6];
        let reg1_order = [1usize, 5, 3, 7];
        for j in 0..4 {
            let k0 = reg0_order[j];
            assert!(
                (g0[2 * j] - want[k0].0).abs() < 1e-4,
                "X{k0} re: {} vs {}",
                g0[2 * j],
                want[k0].0
            );
            assert!(
                (g0[2 * j + 1] - want[k0].1).abs() < 1e-4,
                "X{k0} im: {} vs {}",
                g0[2 * j + 1],
                want[k0].1
            );

            let k1 = reg1_order[j];
            assert!(
                (g1[2 * j] - want[k1].0).abs() < 1e-4,
                "X{k1} re: {} vs {}",
                g1[2 * j],
                want[k1].0
            );
            assert!(
                (g1[2 * j + 1] - want[k1].1).abs() < 1e-4,
                "X{k1} im: {} vs {}",
                g1[2 * j + 1],
                want[k1].1
            );
        }

        // Full unscramble: bit-reverse each register, then complex-interleave the two. Output is
        // now fully natural order across the two registers (out0 = X0..X3, out1 = X4..X7).
        let (out0, out1) = complex_interleave(inreg_bitrev(r0), inreg_bitrev(r1));
        let n0 = out0.into_array();
        let n1 = out1.into_array();
        for k in 0..4 {
            assert!(
                (n0[2 * k] - want[k].0).abs() < 1e-4,
                "natural X{k} re: {} vs {}",
                n0[2 * k],
                want[k].0
            );
            assert!(
                (n0[2 * k + 1] - want[k].1).abs() < 1e-4,
                "natural X{k} im: {} vs {}",
                n0[2 * k + 1],
                want[k].1
            );
            let kh = k + 4;
            assert!(
                (n1[2 * k] - want[kh].0).abs() < 1e-4,
                "natural X{kh} re: {} vs {}",
                n1[2 * k],
                want[kh].0
            );
            assert!(
                (n1[2 * k + 1] - want[kh].1).abs() < 1e-4,
                "natural X{kh} im: {} vs {}",
                n1[2 * k + 1],
                want[kh].1
            );
        }
    }

    /// The assembled codelet computes a full natural-order FFT for every register count `R`, from
    /// `R=2` (N=8) up through the DRAM-irrelevant small sizes, matching a naive DFT.
    #[test]
    fn codelet_matches_naive() {
        fn check<const N: usize>() {
            // Deterministic pseudo-signal.
            let mut scalars = alloc::vec::Vec::with_capacity(2 * N);
            let mut want = alloc::vec![(0.0f64, 0.0f64); N];
            for k in 0..N {
                let re = ((k as f64 * 0.1).sin() + 0.3 * (k as f64 * 0.7).cos()) as f32;
                let im = ((k as f64 * 0.2).cos() - 0.2 * (k as f64 * 1.1).sin()) as f32;
                scalars.push(re);
                scalars.push(im);
            }
            // Naive DFT of the original signal (in f64).
            for (j, wj) in want.iter_mut().enumerate() {
                for k in 0..N {
                    let ang = -core::f64::consts::TAU * (j * k) as f64 / N as f64;
                    let (s, c) = ang.sin_cos();
                    let (xr, xi) = (scalars[2 * k] as f64, scalars[2 * k + 1] as f64);
                    wj.0 += xr * c - xi * s;
                    wj.1 += xr * s + xi * c;
                }
            }

            let tw = build_twiddles::<V>(N, Direction::Forward);
            codelet::<V, N>(&mut scalars, &tw);

            let tol = 2e-3 * (N as f32); // grows mildly with N; f32 accumulation.
            for j in 0..N {
                assert!(
                    (scalars[2 * j] - want[j].0 as f32).abs() < tol,
                    "N={N} X{j} re: {} vs {}",
                    scalars[2 * j],
                    want[j].0
                );
                assert!(
                    (scalars[2 * j + 1] - want[j].1 as f32).abs() < tol,
                    "N={N} X{j} im: {} vs {}",
                    scalars[2 * j + 1],
                    want[j].1
                );
            }
        }

        // f32x8: C=4, so R = 2, 4, 8, 16.
        check::<8>();
        check::<16>();
        check::<32>();
        check::<64>();
    }

    /// Forward rotation is `-i`: `(ar + ai i) -> (ai - ar i)`.
    #[test]
    fn rotate_forward_is_minus_i() {
        // sign_mask negates the odd (imaginary) lanes of the swapped value.
        let neg = f32::from_bits(0x8000_0000);
        let mask = V::new([0.0, neg, 0.0, neg, 0.0, neg, 0.0, neg]);

        let a = V::new([1.0, 2.0, -3.0, 4.0, 5.0, -6.0, 7.0, 8.0]);
        let got = rotate(a, mask).into_array();

        // -i(ar + ai i) = ai - ar i
        assert_eq!(got.as_slice(), &[2.0, -1.0, 4.0, 3.0, -6.0, -5.0, 8.0, -7.0]);
    }

    /// The 4x4 six-step `codelet16` computes a full size-16 FFT in natural order.
    #[test]
    fn codelet8_matches_naive() {
        for dir in [Direction::Forward, Direction::Inverse] {
            let mut scalars: alloc::vec::Vec<f32> = (0..16)
                .map(|i| (i as f32 * 0.21).sin() + 0.3 * (i as f32 * 1.1).cos())
                .collect();

            let sign = if matches!(dir, Direction::Forward) { -1.0 } else { 1.0 };
            let mut want = [(0.0f64, 0.0f64); 8];
            for (j, wj) in want.iter_mut().enumerate() {
                for k in 0..8 {
                    let ang = sign * core::f64::consts::TAU * (j * k) as f64 / 8.0;
                    let (s, c) = ang.sin_cos();
                    let (xr, xi) = (scalars[2 * k] as f64, scalars[2 * k + 1] as f64);
                    wj.0 += xr * c - xi * s;
                    wj.1 += xr * s + xi * c;
                }
            }

            let (tw_r, tw_i) = build_twiddles8::<V>(dir);
            let rot_b4 = codelet8_rot_b4::<V>(dir);
            codelet8::<V>(&mut scalars, tw_r, tw_i, rot_b4);

            for j in 0..8 {
                assert!(
                    (scalars[2 * j] - want[j].0 as f32).abs() < 2e-3,
                    "{dir:?} X{j} re: {} vs {}",
                    scalars[2 * j],
                    want[j].0
                );
                assert!(
                    (scalars[2 * j + 1] - want[j].1 as f32).abs() < 2e-3,
                    "{dir:?} X{j} im: {} vs {}",
                    scalars[2 * j + 1],
                    want[j].1
                );
            }
        }
    }

    #[test]
    fn codelet16_matches_naive() {
        let mut scalars: alloc::vec::Vec<f32> = (0..32)
            .map(|i| (i as f32 * 0.13).sin() + 0.4 * (i as f32 * 0.9).cos())
            .collect();

        let mut want = [(0.0f64, 0.0f64); 16];
        for (j, wj) in want.iter_mut().enumerate() {
            for k in 0..16 {
                let ang = -core::f64::consts::TAU * (j * k) as f64 / 16.0;
                let (s, c) = ang.sin_cos();
                let (xr, xi) = (scalars[2 * k] as f64, scalars[2 * k + 1] as f64);
                wj.0 += xr * c - xi * s;
                wj.1 += xr * s + xi * c;
            }
        }

        let (tw_r, tw_i) = build_twiddles16::<V>(Direction::Forward);
        let rot = rotation_mask::<V>(Direction::Forward);
        codelet16::<V>(&mut scalars, &tw_r, &tw_i, rot);

        for j in 0..16 {
            assert!(
                (scalars[2 * j] - want[j].0 as f32).abs() < 2e-3,
                "X{j} re: {} vs {}",
                scalars[2 * j],
                want[j].0
            );
            assert!(
                (scalars[2 * j + 1] - want[j].1 as f32).abs() < 2e-3,
                "X{j} im: {} vs {}",
                scalars[2 * j + 1],
                want[j].1
            );
        }
    }

    /// The 4x8 mixed-radix `codelet32` (the first `R > C` size) matches a naive DFT-32.
    #[test]
    fn codelet32_matches_naive() {
        let mut scalars: alloc::vec::Vec<f32> = (0..64)
            .map(|i| (i as f32 * 0.07).sin() + 0.3 * (i as f32 * 0.5).cos())
            .collect();

        let mut want = [(0.0f64, 0.0f64); 32];
        for (j, wj) in want.iter_mut().enumerate() {
            for k in 0..32 {
                let ang = -core::f64::consts::TAU * (j * k) as f64 / 32.0;
                let (s, c) = ang.sin_cos();
                let (xr, xi) = (scalars[2 * k] as f64, scalars[2 * k + 1] as f64);
                wj.0 += xr * c - xi * s;
                wj.1 += xr * s + xi * c;
            }
        }

        let (tw_r, tw_i) = build_twiddles32::<V>(Direction::Forward);
        let rot = rotation_mask::<V>(Direction::Forward);
        let hr2 = half_root2::<V>();
        codelet32::<V>(&mut scalars, &tw_r, &tw_i, rot, hr2);

        for j in 0..32 {
            assert!(
                (scalars[2 * j] - want[j].0 as f32).abs() < 5e-3,
                "X{j} re: {} vs {}",
                scalars[2 * j],
                want[j].0
            );
            assert!(
                (scalars[2 * j + 1] - want[j].1 as f32).abs() < 5e-3,
                "X{j} im: {} vs {}",
                scalars[2 * j + 1],
                want[j].1
            );
        }
    }

    /// The 8x8 mixed-radix `codelet64` (16 registers, R > C) matches a naive DFT-64.
    #[test]
    fn codelet64_matches_naive() {
        let mut scalars: alloc::vec::Vec<f32> = (0..128)
            .map(|i| (i as f32 * 0.05).sin() + 0.3 * (i as f32 * 0.37).cos())
            .collect();

        let mut want = [(0.0f64, 0.0f64); 64];
        for (j, wj) in want.iter_mut().enumerate() {
            for k in 0..64 {
                let ang = -core::f64::consts::TAU * (j * k) as f64 / 64.0;
                let (s, c) = ang.sin_cos();
                let (xr, xi) = (scalars[2 * k] as f64, scalars[2 * k + 1] as f64);
                wj.0 += xr * c - xi * s;
                wj.1 += xr * s + xi * c;
            }
        }

        let (tw_r, tw_i) = build_twiddles64::<V>(Direction::Forward);
        let rot = rotation_mask::<V>(Direction::Forward);
        let hr2 = half_root2::<V>();
        codelet64::<V>(&mut scalars, &tw_r, &tw_i, rot, hr2);

        for j in 0..64 {
            assert!(
                (scalars[2 * j] - want[j].0 as f32).abs() < 1e-2,
                "X{j} re: {} vs {}",
                scalars[2 * j],
                want[j].0
            );
            assert!(
                (scalars[2 * j + 1] - want[j].1 as f32).abs() < 1e-2,
                "X{j} im: {} vs {}",
                scalars[2 * j + 1],
                want[j].1
            );
        }
    }

    /// The multiply-free `column_butterfly4` computes a size-4 DFT (in natural order) across four
    /// registers. Test the first lane-complex of each register.
    #[test]
    fn column_butterfly4_matches_naive() {
        let x = [(1.0f32, 0.5), (-2.0, 1.5), (0.5, -1.0), (3.0, 2.0)];
        // Put input complex k into lane-0 of register k (other lanes zero).
        let mk = |z: (f32, f32)| V::new([z.0, z.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        let r = [mk(x[0]), mk(x[1]), mk(x[2]), mk(x[3])];

        // Forward -i rotation mask.
        let neg = f32::from_bits(0x8000_0000);
        let rot = V::new([0.0, neg, 0.0, neg, 0.0, neg, 0.0, neg]);

        let out = column_butterfly4(r, rot);

        // Naive DFT4.
        for (k, o) in out.iter().enumerate() {
            let mut want = (0.0f32, 0.0);
            for (n, xn) in x.iter().enumerate() {
                let ang = -core::f32::consts::TAU * (k * n) as f32 / 4.0;
                let (s, c) = ang.sin_cos();
                want.0 += xn.0 * c - xn.1 * s;
                want.1 += xn.0 * s + xn.1 * c;
            }
            let got = o.into_array();
            assert!((got[0] - want.0).abs() < 1e-5, "X{k} re: {} vs {}", got[0], want.0);
            assert!((got[1] - want.1).abs() < 1e-5, "X{k} im: {} vs {}", got[1], want.1);
        }
    }

    /// The multiply-free `column_butterfly8` computes a size-8 DFT across eight registers.
    #[test]
    fn column_butterfly8_matches_naive() {
        let x = [
            (1.0f32, 0.5),
            (-2.0, 1.5),
            (0.5, -1.0),
            (3.0, 2.0),
            (0.25, -0.75),
            (-1.5, 0.5),
            (2.0, -2.0),
            (0.0, 1.0),
        ];
        let mk = |z: (f32, f32)| V::new([z.0, z.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        let r: [V; 8] = core::array::from_fn(|k| mk(x[k]));

        let rot = rotation_mask::<V>(Direction::Forward);
        let hr2 = half_root2::<V>();
        let out = column_butterfly8(r, rot, hr2);

        for (k, o) in out.iter().enumerate() {
            let mut want = (0.0f32, 0.0);
            for (n, xn) in x.iter().enumerate() {
                let ang = -core::f32::consts::TAU * (k * n) as f32 / 8.0;
                let (s, c) = ang.sin_cos();
                want.0 += xn.0 * c - xn.1 * s;
                want.1 += xn.0 * s + xn.1 * c;
            }
            let got = o.into_array();
            assert!((got[0] - want.0).abs() < 1e-4, "X{k} re: {} vs {}", got[0], want.0);
            assert!((got[1] - want.1).abs() < 1e-4, "X{k} im: {} vs {}", got[1], want.1);
        }
    }
}
