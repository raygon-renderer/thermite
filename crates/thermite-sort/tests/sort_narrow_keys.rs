//! Slice sort with **narrow** (8- and 16-bit) keys, against `slice::sort` as
//! the oracle.
//!
//! `tests/sort_slice.rs` covers 32- and 64-bit keys, which reach the compress
//! table path (<= 8 lanes). Narrow keys are the only way to reach the
//! _grouped_ compaction kernels from the sort, so the partition's dominant
//! primitive has a different lowering here than anywhere else in the suite.
//! This file exists to cover that.
//!
//! # Why nothing here is wider than 16 lanes
//!
//! `merge`'s block sort tops out at `LANES <= 16` (`merge::MAX_LANES`, and the
//! `if const { V::LANES >= 16 }` ladder in `sort_block_*` has no wider stage),
//! so an `i8`/`u8` register at its AVX2-native 32 lanes is outside the sort's
//! contract: it compiles, and only a `debug_assert` stands between it and a
//! silently unmerged block. 8-bit keys are therefore covered at 16 lanes, and
//! the 32-lane grouped kernels stay covered by core's own `diff_compress`
//! suite rather than from here.
//!
//! Same contract as `sort_slice.rs`: multiset equality as well as ordering,
//! because the partition's characteristic failure is duplicated and dropped
//! keys rather than a misordering.

use thermite_sort::merge::MergeVector;
use thermite_sort::{Ascending, Descending, sort_by};

mod harness;

fn xorshift(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

fn check<V>(label: &str, input: &[V::Element])
where
    V: MergeVector,
    V::Element: PartialOrd + Ord + Copy + core::fmt::Debug,
{
    let mut got = input.to_vec();
    sort_by::<V, Ascending>(&mut got);
    let mut want = input.to_vec();
    want.sort_unstable();
    assert_eq!(got, want, "{label} asc (len {})", input.len());

    let mut got = input.to_vec();
    sort_by::<V, Descending>(&mut got);
    want.reverse();
    assert_eq!(got, want, "{label} desc (len {})", input.len());
}

/// Lengths spanning every small case, the base-case boundary, and enough
/// recursion to hit the buffered cold path repeatedly.
fn lens() -> Vec<usize> {
    let mut lens: Vec<usize> = (0..200).collect();
    lens.extend([255, 256, 257, 511, 512, 513, 1000, 4095, 4096, 4097, 20_000]);
    lens
}

/// `V::Element` from a raw random word, plus the adversarial patterns. `from`
/// maps a `u64` onto the element type, and `ramp` maps an index onto a
/// monotonically non-decreasing element (saturating, since 8-bit keys cannot
/// count to 20000. A saturating ramp is still sorted, and its long equal
/// runs are themselves worth covering).
fn run_for<V, F, G>(tag: &str, from: F, ramp: G)
where
    V: MergeVector,
    V::Element: PartialOrd + Ord + Copy + core::fmt::Debug,
    F: Fn(u64) -> V::Element,
    G: Fn(usize) -> V::Element,
{
    let mut s = 0x9E3779B97F4A7C15u64;

    for len in lens() {
        let rand: Vec<V::Element> = (0..len).map(|_| from(xorshift(&mut s))).collect();
        check::<V>(&format!("{tag} random"), &rand);

        // Few distinct values: the all-equal and extreme-pivot paths. Narrow
        // keys make this the _typical_ case rather than a corner. An 8-bit
        // key has at most 256 distinct values, so any long slice is
        // duplicate-heavy by construction.
        let dup: Vec<V::Element> = (0..len).map(|_| from(xorshift(&mut s) % 3)).collect();
        check::<V>(&format!("{tag} 3-valued"), &dup);

        let mid: Vec<V::Element> = (0..len).map(|_| from(xorshift(&mut s) % 24)).collect();
        check::<V>(&format!("{tag} 24-valued"), &mid);

        let flat: Vec<V::Element> = (0..len).map(|_| from(7)).collect();
        check::<V>(&format!("{tag} all-equal"), &flat);

        let asc: Vec<V::Element> = (0..len).map(&ramp).collect();
        check::<V>(&format!("{tag} sorted"), &asc);

        let desc: Vec<V::Element> = (0..len).rev().map(&ramp).collect();
        check::<V>(&format!("{tag} reversed"), &desc);

        let pipe: Vec<V::Element> = (0..len).map(|i| ramp(if i < len / 2 { i } else { len - i })).collect();
        check::<V>(&format!("{tag} organ-pipe"), &pipe);
    }
}

fn run_i16<V: MergeVector<Element = i16>>(tag: &str) {
    run_for::<V, _, _>(tag, |w| w as i16, |i| i.min(i16::MAX as usize) as i16);
}

fn run_u16<V: MergeVector<Element = u16>>(tag: &str) {
    run_for::<V, _, _>(tag, |w| w as u16, |i| i.min(u16::MAX as usize) as u16);
}

fn run_i8<V: MergeVector<Element = i8>>(tag: &str) {
    run_for::<V, _, _>(tag, |w| w as i8, |i| i.min(i8::MAX as usize) as i8);
}

fn run_u8<V: MergeVector<Element = u8>>(tag: &str) {
    run_for::<V, _, _>(tag, |w| w as u8, |i| i.min(u8::MAX as usize) as u8);
}

// --- scalar backend: the reference lowering, and the `sort_unstable` fence ---

#[test]
fn scalar_backend_narrow() {
    use thermite::backend::scalar::Scalar;
    run_i16::<thermite::simd::i16x8<Scalar>>("scalar i16x8");
    run_u8::<thermite::simd::u8x16<Scalar>>("scalar u8x16");
}

// --- x86: the grouped compaction kernels, at 8 and 16 lanes ---

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn x86_v3_i16x16() {
    use thermite::backend::x86_v3::X86V3;
    run_i16::<thermite::simd::i16x16<X86V3>>("v3 i16x16");
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn x86_v3_u16x16() {
    use thermite::backend::x86_v3::X86V3;
    run_u16::<thermite::simd::u16x16<X86V3>>("v3 u16x16");
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn x86_v2_i16x8() {
    use thermite::backend::x86_v2::X86V2;
    run_i16::<thermite::simd::i16x8<X86V2>>("v2 i16x8");
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn x86_v3_i8x16() {
    use thermite::backend::x86_v3::X86V3;
    run_i8::<thermite::simd::i8x16<X86V3>>("v3 i8x16");
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn x86_v3_u8x16() {
    use thermite::backend::x86_v3::X86V3;
    run_u8::<thermite::simd::u8x16<X86V3>>("v3 u8x16");
}

// --- x86-v4: the same narrow keys under opmask compaction ---
//
// 16-lane word registers at v4 take the compress/expand TABLE path rather than
// `compress_grouped` (which const-asserts 16..=64 lanes), so these rows are the
// sort-level cover for that arm.

#[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "avx512-tier1"))]
#[test]
fn x86_v4_i16x16() {
    use thermite::backend::x86_v4::X86V4Default;
    type V = thermite::simd::i16x16<X86V4Default>;
    harness::run::<V>(|| run_i16::<V>("v4 i16x16"));
}

#[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "avx512-tier1"))]
#[test]
fn x86_v4_u16x16() {
    use thermite::backend::x86_v4::X86V4Default;
    type V = thermite::simd::u16x16<X86V4Default>;
    harness::run::<V>(|| run_u16::<V>("v4 u16x16"));
}

#[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "avx512-tier1"))]
#[test]
fn x86_v4_i8x16() {
    use thermite::backend::x86_v4::X86V4Default;
    type V = thermite::simd::i8x16<X86V4Default>;
    harness::run::<V>(|| run_i8::<V>("v4 i8x16"));
}

#[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "avx512-tier1"))]
#[test]
fn x86_v4_u8x16() {
    use thermite::backend::x86_v4::X86V4Default;
    type V = thermite::simd::u8x16<X86V4Default>;
    harness::run::<V>(|| run_u8::<V>("v4 u8x16"));
}
