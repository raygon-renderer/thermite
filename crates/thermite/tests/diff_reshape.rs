//! Width-changing reshape ops, tested at the **`Vector` (public API) layer**:
//! `concat` / `split` / `extend` / `narrow`. These are pure lane-routing
//! operations, exactly the family a widening bug hides in, and they had no
//! lane-correctness coverage.
//!
//! Written once as a generic `fn check_reshape::<N, W>()` over a (narrow, wide)
//! `Vector` pair and instantiated per backend/width by `for_each_backend!`.
//! Testing at the `Vector` layer covers the `vector/` wrapper _and_ the
//! underlying register `Concat`/`Extend` impls.
//!
//! Oracles are trivial and exact (bit-preserving, so NaN lanes must match too):
//!   concat(lo, hi) == lo ++ hi          split(concat(lo,hi)) == (lo, hi)
//!   extend(lo)     == lo ++ [0; HALF]   narrow(concat(lo,hi)) == lo
//!
//! The 16-byte block ops (`BlockRegister`) are checked at the register layer,
//! against lane slices: block `K` is lanes `[K * BL, (K + 1) * BL)`, with `K`
//! taken modulo `BLOCKS`.
#![cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    target_arch = "wasm32",
    target_arch = "aarch64"
))]

mod harness;

use core::marker::PhantomData;

use harness::{Diff, Tol};
use rand::RngExt;
use thermite::Vector;
use thermite::generic_array::{ArrayLength, GenericArray};
use thermite::mask::GenericMask;
use thermite::register::BlockRegister;
use thermite::simd::{NativeSimd, Simd};
use thermite::swizzle::SwizzleIndices;
use thermite::vector::{
    BitshiftVector, BlockVector, ConcatVector, ExtendVector, FloatBlockVector, FloatBlockVectorWithBits,
    FloatVectorWithBits, GenericVector, NumericVector, PartialOrdVector, SignedVector, UnsignedIntegerBlockVector,
};

/// Read a vector's lanes into a `Vec` for comparison.
#[inline(always)]
fn lanes<V: GenericVector>(v: V) -> Vec<V::Element> {
    v.into_array().as_slice().to_vec()
}

/// Exercise concat/split/extend/narrow for a (narrow `N`, wide `W`) pair, where
/// `W` is exactly twice the lane count of `N`.
#[inline(always)]
fn check_reshape<N, W>(label: &str)
where
    N: GenericVector<Element: Diff + Default>,
    W: GenericVector<Element = N::Element> + ConcatVector<N> + ExtendVector<N>,
{
    let mut rng = harness::rng();
    let nl = N::LANES;
    let zero = <N::Element as Default>::default();

    let los = harness::corpus::<N::Element>(nl, &mut rng);
    let his = harness::corpus::<N::Element>(nl, &mut rng);

    for (lo_in, hi_in) in los.iter().zip(his.iter()) {
        let lo = N::from_slice(lo_in);
        let hi = N::from_slice(hi_in);

        // concat: lo's lanes in the low half, hi's in the high half.
        let w: W = lo.concat::<W>(hi);
        let mut want = lo_in.clone();
        want.extend_from_slice(hi_in);
        harness::assert_lanes_eq(&format!("{label} [concat]"), &[], &lanes(w), &want, Tol::Exact);

        // split: the exact inverse of concat. (Fully qualified: `Concat::split`
        // is also in scope via the `ConcatVector` supertrait.)
        let (slo, shi) = GenericVector::split::<N>(w);
        harness::assert_lanes_eq(&format!("{label} [split.lo]"), &[], &lanes(slo), lo_in, Tol::Exact);
        harness::assert_lanes_eq(&format!("{label} [split.hi]"), &[], &lanes(shi), hi_in, Tol::Exact);

        // extend: lo's lanes in the low half, zeros in the high half.
        let ext: W = lo.extend::<W>();
        let mut want_ext = lo_in.clone();
        want_ext.resize(nl * 2, zero);
        harness::assert_lanes_eq(&format!("{label} [extend]"), &[], &lanes(ext), &want_ext, Tol::Exact);

        // narrow: keep the low half, drop the high half. On `concat(lo, hi)`
        // the low half is `lo`.
        let nr: N = GenericVector::narrow::<N>(w);
        harness::assert_lanes_eq(&format!("{label} [narrow]"), &[], &lanes(nr), lo_in, Tol::Exact);

        // extend of a narrowed value: a reduced register may still hold `hi` in
        // its dead lanes after `narrow`, and extend must still zero them.
        let ext_dirty: W = nr.extend::<W>();
        harness::assert_lanes_eq(&format!("{label} [extend(narrow)]"), &[], &lanes(ext_dirty), &want_ext, Tol::Exact);

        // extend_unspecified: only the low half is specified.
        let ext_u: W = nr.extend_unspecified::<W>();
        harness::assert_lanes_eq(&format!("{label} [extend_unspecified]"), &[], &lanes(ext_u)[..nl], lo_in, Tol::Exact);
    }
}

/// (narrow slot, wide slot) pair of backend `$S`.
macro_rules! reshape {
    ($S:ty, $narrow:ident, $wide:ident) => {
        check_reshape::<Vector<<$S as Simd>::$narrow>, Vector<<$S as Simd>::$wide>>(&harness::label::<$S>(concat!(
            stringify!($narrow),
            "|",
            stringify!($wide)
        )))
    };
}

// The "half" of a 128-bit x2 register (`f64x2`/`i64x2`/`u64x2`) is the *scalar*
// element register (`Vector<f64>` etc.), not a Simd-aliased SIMD type, so the
// scalar/x2 reshape (`concat(scalar,scalar) -> x2`, `split`/`extend`/`narrow`) needs
// its own stamper.
macro_rules! reshape_half {
    ($S:ty, $elem:ty, $wide:ident) => {
        check_reshape::<Vector<$elem>, Vector<<$S as Simd>::$wide>>(&harness::label::<$S>(concat!(
            stringify!($elem),
            "|",
            stringify!($wide)
        )))
    };
}

for_each_backend! {
    fn floats<S: Simd>() {
        reshape!(S, f32x2, f32x4);
        reshape!(S, f32x4, f32x8);
        reshape!(S, f32x8, f32x16);
        reshape!(S, f64x2, f64x4);
        reshape!(S, f64x4, f64x8);
        reshape_half!(S, f64, f64x2);
    }
    fn ints<S: Simd>() {
        reshape!(S, i32x2, i32x4);
        reshape!(S, u32x2, u32x4);
        reshape!(S, i32x4, i32x8);
        reshape!(S, i32x8, i32x16);
        reshape!(S, i64x2, i64x4);
        reshape!(S, i64x4, i64x8);
        reshape!(S, u32x4, u32x8);
        reshape!(S, u32x8, u32x16);
        reshape!(S, u64x2, u64x4);
        reshape!(S, u64x4, u64x8);
        reshape_half!(S, i64, i64x2);
        reshape_half!(S, u64, u64x2);
    }
    /// The sub-native 16-bit ladder, x2 up to x16.
    fn words<S: Simd>() {
        reshape!(S, i16x2, i16x4);
        reshape!(S, u16x2, u16x4);
        reshape!(S, i16x4, i16x8);
        reshape!(S, u16x4, u16x8);
        reshape!(S, i16x8, i16x16);
        reshape!(S, u16x8, u16x16);
    }
    /// The sub-native 8-bit ladder, scalar element up to x16.
    fn bytes<S: Simd>() {
        reshape_half!(S, i8, i8x2);
        reshape_half!(S, u8, u8x2);
        reshape!(S, i8x2, i8x4);
        reshape!(S, u8x2, u8x4);
        reshape!(S, i8x4, i8x8);
        reshape!(S, u8x4, u8x8);
        reshape!(S, i8x8, i8x16);
        reshape!(S, u8x8, u8x16);
    }
}

/// Within a block: lane `j` <- lane `B - 1 - j`.
struct RevIndices<B>(PhantomData<B>);

impl<B: ArrayLength> SwizzleIndices<B> for RevIndices<B> {
    const INDICES: GenericArray<u32, B> = const {
        let mut out: GenericArray<u32, B> = unsafe { core::mem::zeroed() };
        let dst = out.as_mut_slice();
        let mut j = 0;
        while j < B::USIZE {
            dst[j] = (B::USIZE - 1 - j) as u32;
            j += 1;
        }
        out
    };
}

/// Across a block pair: even lanes keep the first block's lane, odd lanes take
/// the second block reversed (index `2B - 1 - j`).
struct ZipRevIndices<B>(PhantomData<B>);

impl<B: ArrayLength> SwizzleIndices<B> for ZipRevIndices<B> {
    const INDICES: GenericArray<u32, B> = const {
        let mut out: GenericArray<u32, B> = unsafe { core::mem::zeroed() };
        let dst = out.as_mut_slice();
        let mut j = 0;
        while j < B::USIZE {
            dst[j] = (if j % 2 == 0 { j } else { 2 * B::USIZE - 1 - j }) as u32;
            j += 1;
        }
        out
    };
}

/// `BlockVector` ops and their mask forms on `V`.
#[inline(always)]
fn check_blocks<V>(label: &str)
where
    V: BlockVector<Element: Diff>,
{
    let mut rng = harness::rng();
    let nl = V::LANES;
    let bl = V::BLOCK_LANES;
    let nb = V::BLOCKS;
    let size = size_of::<V::Element>();

    assert_eq!(bl * nb, nl, "{label}: blocks must tile the vector");
    assert!(
        bl * size == 16 || (nb == 1 && nl * size < 16),
        "{label}: a block is 16 bytes, or the whole vector when smaller"
    );

    let inputs = harness::corpus::<V::Element>(nl, &mut rng);
    let blocks = harness::corpus::<V::Element>(bl, &mut rng);

    for (v_in, b_in) in inputs.iter().zip(blocks.iter().cycle()) {
        let v = V::from_slice(v_in);
        let b = V::Block::from_slice(b_in);

        macro_rules! at_k {
            ($($k:literal)*) => {$(
                if const { $k < V::BLOCKS } {
                    let window = $k * bl..($k + 1) * bl;

                    let got = v.extract_block::<$k>();
                    harness::assert_lanes_eq(
                        &format!("{label} [extract_block::<{}>]", $k), &[&v_in[..]],
                        &lanes(got), &v_in[window.clone()], Tol::Exact,
                    );

                    let got = v.insert_block::<$k>(b);
                    let mut want = v_in.clone();
                    want[window].copy_from_slice(b_in);
                    harness::assert_lanes_eq(
                        &format!("{label} [insert_block::<{}>]", $k), &[&v_in[..], &b_in[..]],
                        &lanes(got), &want, Tol::Exact,
                    );
                }
            )*};
        }

        at_k!(0 1 2 3 4 5 6 7);

        let got = V::broadcast_block(b);
        let want: Vec<_> = b_in.iter().copied().cycle().take(nl).collect();
        harness::assert_lanes_eq(
            &format!("{label} [broadcast_block]"),
            &[&b_in[..]],
            &lanes(got),
            &want,
            Tol::Exact,
        );

        let split = v.to_blocks();
        for i in 0..nb {
            harness::assert_lanes_eq(
                &format!("{label} [to_blocks[{i}]]"),
                &[&v_in[..]],
                &lanes(split[i]),
                &v_in[i * bl..(i + 1) * bl],
                Tol::Exact,
            );
        }

        let joined = V::from_blocks(split);
        harness::assert_lanes_eq(
            &format!("{label} [from_blocks]"),
            &[&v_in[..]],
            &lanes(joined),
            v_in,
            Tol::Exact,
        );
    }

    // In-block ops, against a per-block oracle: lane `j` of block `k` comes
    // from `table(j)` within block `k` of the concatenation `[a's, b's]`.
    let in_blocks = |a_in: &[V::Element], b_in: &[V::Element], table: &dyn Fn(usize) -> usize| {
        let mut out = Vec::with_capacity(nl);
        for k in 0..nb {
            for j in 0..bl {
                let t = table(j);
                out.push(if t < bl {
                    a_in[k * bl + t]
                } else {
                    b_in[k * bl + t - bl]
                });
            }
        }
        out
    };

    for (i, a_in) in inputs.iter().enumerate() {
        let b_in = &inputs[(i + 1) % inputs.len()];
        let a = V::from_slice(a_in);
        let b = V::from_slice(b_in);
        let ins: &[&[V::Element]] = &[&a_in[..], &b_in[..]];

        let got = a.permute_in_blocks_const::<RevIndices<_>>();
        let want = in_blocks(a_in, b_in, &|j| bl - 1 - j);
        harness::assert_lanes_eq(
            &format!("{label} [permute_in_blocks]"),
            ins,
            &lanes(got),
            &want,
            Tol::Exact,
        );

        let got = a.shuffle_in_blocks_const::<ZipRevIndices<_>>(b);
        let want = in_blocks(a_in, b_in, &|j| if j % 2 == 0 { j } else { 2 * bl - 1 - j });
        harness::assert_lanes_eq(
            &format!("{label} [shuffle_in_blocks]"),
            ins,
            &lanes(got),
            &want,
            Tol::Exact,
        );

        let got = a.interleave_lower_in_blocks(b);
        let want = in_blocks(a_in, b_in, &|j| if j % 2 == 0 { j / 2 } else { bl + j / 2 });
        harness::assert_lanes_eq(
            &format!("{label} [interleave_lower]"),
            ins,
            &lanes(got),
            &want,
            Tol::Exact,
        );

        let got = a.interleave_upper_in_blocks(b);
        let want = in_blocks(a_in, b_in, &|j| bl / 2 + if j % 2 == 0 { j / 2 } else { bl + j / 2 });
        harness::assert_lanes_eq(
            &format!("{label} [interleave_upper]"),
            ins,
            &lanes(got),
            &want,
            Tol::Exact,
        );

        macro_rules! select {
            ($($pick:literal)*) => {$({
                let got = a.select_blocks::<$pick>(b);
                let want: Vec<_> = (0..nl)
                    .map(|l| if ($pick >> (l / bl)) & 1 != 0 { b_in[l] } else { a_in[l] })
                    .collect();
                harness::assert_lanes_eq(
                    &format!("{label} [select_blocks::<{:#b}>]", $pick), ins, &lanes(got), &want, Tol::Exact,
                );
            })*};
        }

        select!(0b0 0b1 0b10 0b101 0b1010 0b0110 0b11111111);
    }

    let mask_lanes = |bits: u64, n: usize| (0..n).map(|i| (bits >> i) & 1 != 0).collect::<Vec<bool>>();

    for _ in 0..64 {
        let bits: u64 = rng.random();
        let block_bits: u64 = rng.random();

        let mask = V::Mask::from_native_bitmask(bits);
        let bmask = <V::Block as GenericVector>::Mask::from_native_bitmask(block_bits);

        let pattern = mask_lanes(bits, nl);
        let block_pattern = mask_lanes(block_bits, bl);

        macro_rules! at_k {
            ($($k:literal)*) => {$(
                if const { $k < V::BLOCKS } {
                    let window = $k * bl..($k + 1) * bl;

                    let got = V::extract_block_mask::<$k>(mask).native_bitmask().unwrap();
                    assert_eq!(mask_lanes(got, bl), &pattern[window.clone()], "{label} [extract_block_mask::<{}>]", $k);

                    let got = V::insert_block_mask::<$k>(mask, bmask).native_bitmask().unwrap();
                    let mut want = pattern.clone();
                    want[window].copy_from_slice(&block_pattern);
                    assert_eq!(mask_lanes(got, nl), want, "{label} [insert_block_mask::<{}>]", $k);
                }
            )*};
        }

        at_k!(0 1 2 3 4 5 6 7);

        let got = V::broadcast_block_mask(bmask).native_bitmask().unwrap();
        let want: Vec<bool> = block_pattern.iter().copied().cycle().take(nl).collect();
        assert_eq!(mask_lanes(got, nl), want, "{label} [broadcast_block_mask]");
    }
}

/// The register layer takes block indices modulo `BLOCKS` (the vector layer
/// rejects out-of-range ones at compile time), which `ArrayRegister` relies on
/// to forward its array-wide index.
#[inline(always)]
fn check_block_wrap<R>(label: &str)
where
    R: BlockRegister<Element: Diff>,
{
    let mut rng = harness::rng();
    let nb = R::BLOCKS;

    for v_in in harness::corpus::<R::Element>(R::lanes(), &mut rng) {
        let v = Vector::<R>::from_slice(&v_in);
        let blocks = v.to_blocks();

        macro_rules! wrap_k {
            ($($k:literal)*) => {$({
                let got = Vector::<R::Block>(R::extract_block::<$k>(v.0));
                harness::assert_lanes_eq(
                    &format!("{label} [wrap extract_block::<{}>]", $k), &[&v_in[..]],
                    &lanes(got), &lanes(blocks[$k % nb]), Tol::Exact,
                );
            })*};
        }

        wrap_k!(8 9 13);
    }
}

/// The typed subtraits imply their block's kind with no extra bounds.
#[inline(always)]
fn float_block_sum<V: FloatBlockVector>(v: V) -> V::Block {
    let mut acc = V::Block::ZERO;
    for b in v.to_blocks() {
        acc = acc + b.abs();
    }
    acc
}

/// Bits-of-block and block-of-bits are the same type and value.
#[inline(always)]
fn block_bits_agree<V: FloatBlockVectorWithBits>(v: V) -> bool {
    let a = v.into_bits::<V::Bits>().extract_block::<0>();
    let b = v
        .extract_block::<0>()
        .into_bits::<<V::Block as FloatVectorWithBits>::Bits>();
    a.cmp_eq(b).all()
}

#[inline(always)]
fn uint_block_shift<V: UnsignedIntegerBlockVector>(v: V) -> V::Block {
    v.extract_block::<0>().shri::<1>()
}

macro_rules! blocks {
    ($S:ty, $tr:ident: $($slot:ident),* $(,)?) => {$(
        check_blocks::<Vector<<$S as $tr>::$slot>>(&harness::label::<$S>(stringify!($slot)));
        check_block_wrap::<<$S as $tr>::$slot>(&harness::label::<$S>(stringify!($slot)));
    )*};
}

/// `float_block_sum` of all `-1.0` is `BLOCKS` in every lane.
macro_rules! float_sum {
    ($S:ty: $($slot:ident),* $(,)?) => {$({
        type V = Vector<<$S as Simd>::$slot>;
        let got = float_block_sum(V::splat(-1.0));
        let want = vec![V::BLOCKS as f32; <V as BlockVector>::BLOCK_LANES];
        harness::assert_lanes_eq(&harness::label::<$S>(stringify!($slot)), &[], &lanes(got), &want, Tol::Exact);
        assert!(block_bits_agree(V::splat(-1.5)), "{}", harness::label::<$S>(stringify!($slot)));
    })*};
}

/// `swizzle_in_blocks!` on 4-lane-block f32 vectors.
macro_rules! swizzle_macro {
    ($S:ty: $($slot:ident),* $(,)?) => {$({
        type V = Vector<<$S as Simd>::$slot>;
        let label = harness::label::<$S>(stringify!($slot));
        let a = V::indexed();
        let b = a + V::splat(100.0);

        let got = thermite::swizzle_in_blocks!(a, [1, 0, 3, 2]);
        let want: Vec<f32> = (0..V::LANES).map(|l| (l ^ 1) as f32).collect();
        harness::assert_lanes_eq(&format!("{label} [swizzle_in_blocks! 1]"), &[], &lanes(got), &want, Tol::Exact);

        let got = thermite::swizzle_in_blocks!(a, b, [0, 4, 3, 7]);
        let want: Vec<f32> = (0..V::LANES)
            .map(|l| {
                let base = (l & !3) as f32;
                [base, base + 100.0, base + 3.0, base + 103.0][l & 3]
            })
            .collect();
        harness::assert_lanes_eq(&format!("{label} [swizzle_in_blocks! 2]"), &[], &lanes(got), &want, Tol::Exact);
    })*};
}

/// `uint_block_shift` halves block 0.
macro_rules! uint_shift {
    ($S:ty: $($slot:ident),* $(,)?) => {$({
        type V = Vector<<$S as Simd>::$slot>;
        let got = uint_block_shift(V::indexed());
        let want: Vec<_> = (0..<V as BlockVector>::BLOCK_LANES).map(|i| (i / 2) as _).collect();
        harness::assert_lanes_eq(&harness::label::<$S>(stringify!($slot)), &[], &lanes(got), &want, Tol::Exact);
    })*};
}

// The `Simd` / `SimdVectors` slot bounds alone prove the block traits in
// code generic over `S`.
mod block_bounds {
    use super::*;
    use thermite::simd::{NativeSimdVectors, SimdVectors, SimdVectorsWithRegisters};

    for_each_backend! {
        fn generic_over_s<S: SimdVectorsWithRegisters>() {
            let label = harness::label::<S>("generic");

            let got = float_block_sum(Vector::<<S as Simd>::f32x16>::splat(-1.0));
            assert_eq!(lanes(got), vec![4.0f32; 4], "{label} f32x16");
            assert!(block_bits_agree(Vector::<<S as Simd>::f64x8>::splat(-1.5)), "{label} f64x8");
            assert!(block_bits_agree(<S as SimdVectors>::f32x8::splat(-1.5)), "{label} SimdVectors f32x8");

            let n = <S as NativeSimdVectors>::f32xN::BLOCKS as f32;
            let got = float_block_sum(<S as NativeSimdVectors>::f32xN::splat(-1.0));
            assert!(lanes(got).iter().all(|&x| x == n), "{label} f32xN");

            let got = uint_block_shift(Vector::<<S as Simd>::u32x8>::indexed());
            assert_eq!(lanes(got), vec![0u32, 0, 1, 1], "{label} u32x8");
        }
    }
}

// The x2/x3 slots are smaller than a block and have no block structure. The
// 1-lane scalar `xN` registers are one partial block.
mod block_ops {
    use super::*;

    for_each_backend_concrete! {
        fn blocks_f32() {
            blocks!(S, Simd: f32x4, f32x8, f32x16);
            blocks!(S, NativeSimd: f32xN);
            float_sum!(S: f32x4, f32x8, f32x16);
            swizzle_macro!(S: f32x4, f32x8, f32x16);
        }
        fn blocks_f64() {
            blocks!(S, Simd: f64x2, f64x4, f64x8, f64x16);
            blocks!(S, NativeSimd: f64xN);
        }
        fn blocks_32() {
            blocks!(S, Simd: i32x4, i32x8, i32x16, u32x4, u32x8, u32x16);
            blocks!(S, NativeSimd: i32xN, u32xN);
            uint_shift!(S: u32x4, u32x8, u32x16);
        }
        fn blocks_64() {
            blocks!(S, Simd: i64x2, i64x8, u64x4, u64x16);
            blocks!(S, NativeSimd: i64xN, u64xN);
        }
        fn blocks_16() {
            blocks!(S, Simd: i16x8, i16x16, u16x8, u16x16);
            blocks!(S, NativeSimd: i16xN, u16xN);
        }
        fn blocks_8() {
            blocks!(S, Simd: i8x16, u8x16);
            blocks!(S, NativeSimd: i8xN, u8xN);
        }
    }
}
