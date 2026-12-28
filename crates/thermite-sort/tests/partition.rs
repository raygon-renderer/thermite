//! Partition correctness.
//!
//! The cursor arithmetic is the risky part: two overlapping full-vector stores
//! per step, where correctness depends on the slack between the write cursors
//! never dropping below two vectors. A bug there does not usually misorder, it
//! **duplicates and drops** keys, because the slack region gets overwritten by
//! the wrong iteration. So every check below is a multiset comparison, not just
//! a "left side is all small" predicate.

use thermite::prelude::*;
use thermite_sort::partition::partition;
use thermite_sort::{Ascending, Descending};

mod harness;

fn xorshift(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

/// Every key must survive (multiset preserved), and the split index must
/// actually separate the two sides under the order.
fn check<V: NumericVector<Element = i32>, O: thermite_sort::SortOrder>(label: &str, input: &[i32], pivot: i32) {
    let mut keys = input.to_vec();
    let split = partition::<V, O>(&mut keys, V::splat(pivot));

    let mut before = input.to_vec();
    let mut after = keys.clone();
    before.sort();
    after.sort();
    assert_eq!(
        before,
        after,
        "{label}: partition lost or duplicated keys (len {})",
        input.len()
    );

    assert!(split <= keys.len(), "{label}: split {split} out of range");

    for (i, &k) in keys.iter().enumerate() {
        let is_left = i < split;
        let sorts_before = if O::IS_ASCENDING { k < pivot } else { k > pivot };
        assert_eq!(
            is_left,
            sorts_before,
            "{label}: key {k} at {i} on the {} side of split {split} (pivot {pivot})",
            if is_left { "left" } else { "right" }
        );
    }
}

fn lengths() -> Vec<usize> {
    // Around every boundary the implementation cares about: the scalar
    // threshold, exact multiples of the unrolled block, and one either side.
    let mut v: Vec<usize> = (0..80).collect();
    v.extend([95, 96, 97, 127, 128, 129, 159, 160, 161, 255, 256, 257, 500, 1000, 4096]);
    v
}

fn run_for<V: NumericVector<Element = i32>>(label: &str) {
    let mut s = 0x243F6A8885A308D3u64;

    for len in lengths() {
        // Random data, pivot in the middle of the range.
        let data: Vec<i32> = (0..len).map(|_| (xorshift(&mut s) % 200) as i32).collect();
        check::<V, Ascending>(&format!("{label} rand len={len}"), &data, 100);
        check::<V, Descending>(&format!("{label} rand desc len={len}"), &data, 100);

        // Degenerate pivots: everything left, everything right.
        check::<V, Ascending>(&format!("{label} all-left len={len}"), &data, 1000);
        check::<V, Ascending>(&format!("{label} all-right len={len}"), &data, -1);

        // All-equal input, the classic partition killer.
        let flat = vec![42i32; len];
        check::<V, Ascending>(&format!("{label} flat len={len}"), &flat, 42);
        check::<V, Ascending>(&format!("{label} flat-lt len={len}"), &flat, 43);

        // Already sorted and reverse sorted.
        let mut asc: Vec<i32> = (0..len as i32).collect();
        check::<V, Ascending>(&format!("{label} asc len={len}"), &asc, len as i32 / 2);
        asc.reverse();
        check::<V, Ascending>(&format!("{label} desc-input len={len}"), &asc, len as i32 / 2);
    }
}

#[test]
fn scalar_backend() {
    use thermite::backend::scalar::Scalar;
    run_for::<thermite::simd::i32x4<Scalar>>("scalar i32x4");
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn x86_v3_i32x8() {
    run_for::<thermite::backend::x86_v3::i32x8>("v3 i32x8");
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn x86_v1_i32x4() {
    run_for::<thermite::backend::x86_v1::i32x4>("v1 i32x4");
}

/// 64 lanes: the longest ragged tail plus the final two vectors, all on one side,
/// is the most the stack scratch ever holds.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn x86_v3_u8x64() {
    use thermite::{backend::x86_v3::X86V3, register::array::ArrayRegister, simd::Simd};
    type V = Vector<ArrayRegister<<X86V3 as Simd>::u8x16, 4>>;
    let mut s = 0x243F6A8885A308D3u64;

    for len in [511, 512, 513, 575, 640, 767, 768, 1023, 4095] {
        let data: Vec<u8> = (0..len).map(|_| (xorshift(&mut s) % 200) as u8).collect();
        for pivot in [0u8, 100, 255] {
            let mut keys = data.clone();
            let split = partition::<V, Ascending>(&mut keys, V::splat(pivot));
            assert!(keys[..split].iter().all(|&k| k < pivot), "len {len} pivot {pivot}: left side");
            assert!(keys[split..].iter().all(|&k| k >= pivot), "len {len} pivot {pivot}: right side");

            let mut want = data.clone();
            want.sort();
            keys.sort();
            assert_eq!(keys, want, "len {len} pivot {pivot}: keys lost or duplicated");
        }
    }
}

/// AVX-512: the partition's compaction is `vpcompressd` under an opmask rather
/// than a permute-table lookup, at all three EVEX widths.
#[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "avx512-tier1"))]
#[test]
fn x86_v4_i32() {
    use thermite::backend::x86_v4::{i32x4, i32x8, i32x16};
    harness::run::<i32x16>(|| {
        run_for::<i32x16>("v4 i32x16");
        run_for::<i32x8>("v4 i32x8");
        run_for::<i32x4>("v4 i32x4");
    });
}
