//! Gather / scatter / lookup, tested at the **`Vector` (public API) layer**.
//!
//! The safe wrappers (`gather`, `gather_or`, `gather_or_zero`, `lookup`,
//! `scatter`) live only at the `Vector` layer (the register `*_ptr` primitives
//! are unchecked), so their bounds-checking and masking logic is only covered here.
//! Each is oracled against plain Rust slice indexing.
//!
//! One generic `fn check_gather::<V>()` over any `GenericVector`, instantiated
//! per backend/width by `for_each_backend!`. Indices are the vector's own
//! `Unsigned` type. Values are bit-preserving, so NaN lanes must match too.
//! On wasm gather is the scalar-fallback IndexableRegister path (no hw gather),
//! which still validates the API.
#![cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    target_arch = "wasm32",
    target_arch = "aarch64"
))]

mod harness;

use rand::RngExt;

use harness::{Diff, Tol};
use thermite::Vector;
use thermite::mask::CastMask;
use thermite::simd::Simd;
use thermite::vector::{GenericVector, VectorIndices};

const TRIALS: usize = 256;

/// Build an index vector (the vector's `Unsigned` companion) from `usize` lanes.
fn mk_indices<V>(us: &[usize]) -> V::Unsigned
where
    V: GenericVector,
    <V::Unsigned as GenericVector>::Element: TryFrom<usize>,
{
    let e: Vec<<V::Unsigned as GenericVector>::Element> = us
        .iter()
        .map(|&u| {
            <<V::Unsigned as GenericVector>::Element as TryFrom<usize>>::try_from(u)
                .ok()
                .unwrap()
        })
        .collect();
    <V::Unsigned as GenericVector>::from_slice(&e)
}

#[inline(always)]
fn check_gather<V>(label: &str)
where
    V: GenericVector<Element: Diff + Default>,
    V::Unsigned: VectorIndices<V>,
    V::Mask: CastMask<<V::Unsigned as GenericVector>::Mask>,
    <V::Unsigned as GenericVector>::Element: TryFrom<usize>,
{
    let mut rng = harness::rng();
    let lanes = V::LANES;
    let len = lanes * 4; // backing slice length
    let zero = <V::Element as Default>::default();
    let read = |v: V| v.into_array().as_slice().to_vec();
    let rand_vec = |rng: &mut _, n: usize| (0..n).map(|_| <V::Element as Diff>::rand(rng)).collect::<Vec<_>>();

    for _ in 0..TRIALS {
        let data = rand_vec(&mut rng, len);

        // --- gather: every index in bounds. result[lane] == data[idx[lane]] ---
        let idx: Vec<usize> = (0..lanes).map(|_| rng.random_range(0..len)).collect();
        let got = read(V::gather(&data, mk_indices::<V>(&idx)));
        let want: Vec<V::Element> = idx.iter().map(|&i| data[i]).collect();
        harness::assert_lanes_eq(&format!("{label} [gather]"), &[], &got, &want, Tol::Exact);

        // --- gather_or: ~half the indices out of bounds -> `or` lane ---
        let idx2: Vec<usize> = (0..lanes).map(|_| rng.random_range(0..len * 2)).collect();
        let or_e = rand_vec(&mut rng, lanes);
        let got = read(V::gather_or(&data, mk_indices::<V>(&idx2), V::from_slice(&or_e)));
        let want: Vec<V::Element> = idx2
            .iter()
            .enumerate()
            .map(|(ln, &i)| if i < len { data[i] } else { or_e[ln] })
            .collect();
        harness::assert_lanes_eq(&format!("{label} [gather_or]"), &[], &got, &want, Tol::Exact);

        // --- gather_or_zero: out of bounds -> 0 ---
        let got = read(V::gather_or_zero(&data, mk_indices::<V>(&idx2)));
        let want: Vec<V::Element> = idx2.iter().map(|&i| if i < len { data[i] } else { zero }).collect();
        harness::assert_lanes_eq(&format!("{label} [gather_or_zero]"), &[], &got, &want, Tol::Exact);

        // --- lookup: small table, out of bounds -> table[0] ---
        let table = rand_vec(&mut rng, lanes);
        let idxl: Vec<usize> = (0..lanes).map(|_| rng.random_range(0..lanes * 2)).collect();
        let got = read(V::lookup(&table, mk_indices::<V>(&idxl)));
        let want: Vec<V::Element> = idxl
            .iter()
            .map(|&i| if i < lanes { table[i] } else { table[0] })
            .collect();
        harness::assert_lanes_eq(&format!("{label} [lookup]"), &[], &got, &want, Tol::Exact);

        // --- lookup, large table: past the in-register permute, into the gather path ---
        let big = rand_vec(&mut rng, lanes * 8 + 3);
        let idxb: Vec<usize> = (0..lanes).map(|_| rng.random_range(0..big.len() * 2)).collect();
        let got = read(V::lookup(&big, mk_indices::<V>(&idxb)));
        let want: Vec<V::Element> = idxb
            .iter()
            .map(|&i| if i < big.len() { big[i] } else { big[0] })
            .collect();
        harness::assert_lanes_eq(&format!("{label} [lookup large]"), &[], &got, &want, Tol::Exact);

        // --- scatter: unique in-bounds indices (a permutation), so the winning
        // lane is deterministic. out[idx[lane]] == value[lane] ---
        let mut perm: Vec<usize> = (0..lanes).collect();
        for i in (1..lanes).rev() {
            perm.swap(i, rng.random_range(0..i + 1));
        }
        let val_e = rand_vec(&mut rng, lanes);
        let mut out = vec![zero; lanes];
        V::from_slice(&val_e).scatter(&mut out, mk_indices::<V>(&perm));
        let mut want = vec![zero; lanes];
        for (ln, &dst) in perm.iter().enumerate() {
            want[dst] = val_e[ln];
        }
        harness::assert_lanes_eq(&format!("{label} [scatter]"), &[], &out, &want, Tol::Exact);
    }
}

/// Build a signed offset vector (the vector's `Signed` companion) from `isize` lanes.
fn mk_offsets<V>(is: &[isize]) -> V::Signed
where
    V: GenericVector,
    <V::Signed as GenericVector>::Element: TryFrom<isize>,
{
    let e: Vec<<V::Signed as GenericVector>::Element> = is
        .iter()
        .map(|&i| {
            <<V::Signed as GenericVector>::Element as TryFrom<isize>>::try_from(i)
                .ok()
                .unwrap()
        })
        .collect();
    <V::Signed as GenericVector>::from_slice(&e)
}

/// Signed offsets: the safe API treats them as `0 <= off < len` (negative is
/// out of bounds), and the raw pointer API reaches both sides of a pointer into
/// the middle of a buffer.
#[inline(always)]
fn check_gather_signed<V>(label: &str)
where
    V: GenericVector<Element: Diff + Default>,
    V::Signed: VectorIndices<V>,
    V::Mask: CastMask<<V::Signed as GenericVector>::Mask>,
    <V::Signed as GenericVector>::Element: TryFrom<isize>,
{
    let mut rng = harness::rng();
    let lanes = V::LANES;
    let len = lanes * 4;
    let half = (len / 2) as isize;
    let zero = <V::Element as Default>::default();
    let read = |v: V| v.into_array().as_slice().to_vec();
    let rand_vec = |rng: &mut _, n: usize| (0..n).map(|_| <V::Element as Diff>::rand(rng)).collect::<Vec<_>>();

    for _ in 0..TRIALS {
        let data = rand_vec(&mut rng, len);

        // --- gather: every offset in bounds ---
        let off: Vec<isize> = (0..lanes).map(|_| rng.random_range(0..len as i64) as isize).collect();
        let got = read(V::gather(&data, mk_offsets::<V>(&off)));
        let want: Vec<V::Element> = off.iter().map(|&i| data[i as usize]).collect();
        harness::assert_lanes_eq(&format!("{label} [signed gather]"), &[], &got, &want, Tol::Exact);

        // --- gather_or / gather_or_zero: negative and past-the-end offsets ---
        let off2: Vec<isize> = (0..lanes)
            .map(|_| rng.random_range(-(len as i64)..2 * len as i64) as isize)
            .collect();
        let in_bounds = |i: isize| i >= 0 && (i as usize) < len;
        let or_e = rand_vec(&mut rng, lanes);
        let got = read(V::gather_or(&data, mk_offsets::<V>(&off2), V::from_slice(&or_e)));
        let want: Vec<V::Element> = off2
            .iter()
            .enumerate()
            .map(|(ln, &i)| if in_bounds(i) { data[i as usize] } else { or_e[ln] })
            .collect();
        harness::assert_lanes_eq(&format!("{label} [signed gather_or]"), &[], &got, &want, Tol::Exact);
        let got = read(V::gather_or_zero(&data, mk_offsets::<V>(&off2)));
        let want: Vec<V::Element> = off2
            .iter()
            .map(|&i| if in_bounds(i) { data[i as usize] } else { zero })
            .collect();
        harness::assert_lanes_eq(
            &format!("{label} [signed gather_or_zero]"),
            &[],
            &got,
            &want,
            Tol::Exact,
        );

        // --- raw gather_ptr: offsets on both sides of a pointer into the middle ---
        let rel: Vec<isize> = (0..lanes)
            .map(|_| rng.random_range(-(half as i64)..half as i64) as isize)
            .collect();
        let mid = unsafe { data.as_ptr().add(len / 2) };
        let got = read(unsafe { <V::Signed as VectorIndices<V>>::gather_ptr(mid, mk_offsets::<V>(&rel)) });
        let want: Vec<V::Element> = rel.iter().map(|&r| data[(half + r) as usize]).collect();
        harness::assert_lanes_eq(&format!("{label} [signed gather_ptr]"), &[], &got, &want, Tol::Exact);

        // --- raw scatter_ptr: a permutation of offsets around the middle ---
        let mut perm: Vec<isize> = (-(lanes as isize) / 2..(lanes as isize + 1) / 2).collect();
        for i in (1..lanes).rev() {
            perm.swap(i, rng.random_range(0..i + 1));
        }
        let val_e = rand_vec(&mut rng, lanes);
        let mut out = vec![zero; len];
        let omid = unsafe { out.as_mut_ptr().add(len / 2) };
        unsafe { <V::Signed as VectorIndices<V>>::scatter_ptr(V::from_slice(&val_e), omid, mk_offsets::<V>(&perm)) };
        let mut want = vec![zero; len];
        for (ln, &r) in perm.iter().enumerate() {
            want[(half + r) as usize] = val_e[ln];
        }
        harness::assert_lanes_eq(&format!("{label} [signed scatter_ptr]"), &[], &out, &want, Tol::Exact);
    }
}

/// `u32` indices at and above 2^31 must address forward from the pointer. x86
/// VSIB sign-extends 32-bit indices, so without the rebase these lanes would
/// land 2^32 elements early. Checked without an 8 GiB buffer: the base pointer
/// sits 2^31 elements before a small buffer and every index is `2^31 + j`, so
/// the addresses the hardware touches are `buf[j]`.
///
/// Only the raw hardware gathers compute the address this way. The portable
/// per-lane fallback does `ptr.offset(..)`, which is UB from an out-of-bounds
/// base, so this runs on x86 v3/v4 only.
///
/// `hw_scatter` adds the scatter forms. Only AVX-512 has scatter instructions
/// (AVX2 scatters take the portable loop).
#[inline(always)]
fn check_u32_rebase<V, I>(label: &str, hw_scatter: bool)
where
    V: GenericVector<Element: Diff + Copy + Default>,
    I: VectorIndices<V> + GenericVector<Element = u32>,
{
    let lanes = V::LANES;
    let mut rng = harness::rng();
    let buf: Vec<V::Element> = (0..lanes * 4).map(|_| <V::Element as Diff>::rand(&mut rng)).collect();
    let shift = 1usize << 31;
    let base = buf.as_ptr().wrapping_sub(shift);
    let read = |v: V| v.into_array().as_slice().to_vec();
    for _ in 0..TRIALS {
        let j: Vec<usize> = (0..lanes).map(|_| rng.random_range(0..buf.len())).collect();
        let idx: Vec<u32> = j.iter().map(|&j| (shift + j) as u32).collect();
        let got = read(unsafe { <I as VectorIndices<V>>::gather_ptr(base, I::from_slice(&idx)) });
        let want: Vec<V::Element> = j.iter().map(|&j| buf[j]).collect();
        harness::assert_lanes_eq(&format!("{label} [u32 rebase]"), &[], &got, &want, Tol::Exact);

        // Masked: selected lanes load, the rest keep `src`.
        let sel: Vec<u32> = (0..lanes).map(|_| rng.random_range(0..2u32)).collect();
        let bits = sel
            .iter()
            .enumerate()
            .fold(0u64, |acc, (l, &s)| acc | ((s as u64) << l));
        let mask = <V::Mask as thermite::mask::GenericMask>::from_native_bitmask(bits);
        let src: Vec<V::Element> = (0..lanes).map(|_| <V::Element as Diff>::rand(&mut rng)).collect();
        let got = read(unsafe {
            <I as VectorIndices<V>>::gather_ptr_m(V::from_slice(&src), mask, base, I::from_slice(&idx))
        });
        let want: Vec<V::Element> = (0..lanes)
            .map(|l| if sel[l] == 1 { buf[j[l]] } else { src[l] })
            .collect();
        harness::assert_lanes_eq(&format!("{label} [u32 rebase gather_m]"), &[], &got, &want, Tol::Exact);

        if hw_scatter {
            // Unique destinations so the winning lane is deterministic.
            let mut perm: Vec<usize> = (0..lanes).collect();
            for i in (1..lanes).rev() {
                perm.swap(i, rng.random_range(0..i + 1));
            }
            let pidx: Vec<u32> = perm.iter().map(|&p| (shift + p) as u32).collect();
            let val: Vec<V::Element> = (0..lanes).map(|_| <V::Element as Diff>::rand(&mut rng)).collect();
            let mut out = vec![<V::Element as Default>::default(); lanes];
            let obase = out.as_mut_ptr().wrapping_sub(shift);
            unsafe { <I as VectorIndices<V>>::scatter_ptr(V::from_slice(&val), obase, I::from_slice(&pidx)) };
            let mut want = vec![<V::Element as Default>::default(); lanes];
            for (ln, &p) in perm.iter().enumerate() {
                want[p] = val[ln];
            }
            harness::assert_lanes_eq(&format!("{label} [u32 rebase scatter]"), &[], &out, &want, Tol::Exact);

            // Masked scatter: only selected lanes write.
            let mut out = vec![<V::Element as Default>::default(); lanes];
            let obase = out.as_mut_ptr().wrapping_sub(shift);
            unsafe { <I as VectorIndices<V>>::scatter_ptr_m(V::from_slice(&val), mask, obase, I::from_slice(&pidx)) };
            let mut want = vec![<V::Element as Default>::default(); lanes];
            for (ln, &p) in perm.iter().enumerate() {
                if sel[ln] == 1 {
                    want[p] = val[ln];
                }
            }
            harness::assert_lanes_eq(&format!("{label} [u32 rebase scatter_m]"), &[], &out, &want, Tol::Exact);
        }
    }
}

macro_rules! gather {
    ($S:ty, $reg:ident) => {{
        check_gather::<Vector<<$S as Simd>::$reg>>(&harness::label::<$S>(stringify!($reg)));
        check_gather_signed::<Vector<<$S as Simd>::$reg>>(&harness::label::<$S>(stringify!($reg)));
    }};
}

macro_rules! rebase {
    ($S:ty, $reg:ident, $idx:ident, $hw_scatter:expr) => {
        check_u32_rebase::<Vector<<$S as Simd>::$reg>, Vector<<$S as Simd>::$idx>>(
            &harness::label::<$S>(concat!(stringify!($reg), " by ", stringify!($idx))),
            $hw_scatter,
        )
    };
}

for_each_backend! {
    fn f32x4<S: Simd>() { gather!(S, f32x4) }
    fn f32x8<S: Simd>() { gather!(S, f32x8) }
    fn f32x16<S: Simd>() { gather!(S, f32x16) }
    fn f64x2<S: Simd>() { gather!(S, f64x2) }
    fn f64x4<S: Simd>() { gather!(S, f64x4) }
    fn f64x8<S: Simd>() { gather!(S, f64x8) }
    fn i32x4<S: Simd>() { gather!(S, i32x4) }
    fn i32x8<S: Simd>() { gather!(S, i32x8) }
    fn i32x16<S: Simd>() { gather!(S, i32x16) }
    fn i64x2<S: Simd>() { gather!(S, i64x2) }
    fn i64x4<S: Simd>() { gather!(S, i64x4) }
    fn i64x8<S: Simd>() { gather!(S, i64x8) }
    fn u32x4<S: Simd>() { gather!(S, u32x4) }
    fn u32x8<S: Simd>() { gather!(S, u32x8) }
    fn u32x16<S: Simd>() { gather!(S, u32x16) }
    fn u64x2<S: Simd>() { gather!(S, u64x2) }
    fn u64x4<S: Simd>() { gather!(S, u64x4) }
    fn u64x8<S: Simd>() { gather!(S, u64x8) }

    fn u32_rebase<S: Simd>() {
        // The rebase only exists on x86 v3/v4, whose variants are x86-only.
        #[cfg(target_arch = "x86_64")]
        {
            use thermite::isa::InstructionSet;
            if !matches!(S::ISA, InstructionSet::X86V3 | InstructionSet::X86V4) {
                return;
            }
            let sc = matches!(S::ISA, InstructionSet::X86V4);
            rebase!(S, f32x4, u32x4, sc);
            rebase!(S, i32x4, u32x4, sc);
            rebase!(S, u32x4, u32x4, sc);
            rebase!(S, f32x8, u32x8, sc);
            rebase!(S, i32x8, u32x8, sc);
            rebase!(S, u32x8, u32x8, sc);
            rebase!(S, f32x16, u32x16, sc);
            rebase!(S, f64x2, u32x2, sc);
            rebase!(S, f64x4, u32x4, sc);
            rebase!(S, i64x4, u32x4, sc);
            rebase!(S, u64x4, u32x4, sc);
            rebase!(S, f64x8, u32x8, sc);
            rebase!(S, f64x16, u32x16, sc);
        }
    }
}
