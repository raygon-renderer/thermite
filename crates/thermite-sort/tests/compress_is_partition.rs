//! The invariant the whole partition design rests on.
//!
//! Thermite's `compress` resolves its permutation from `COMPRESS8`, whose rows
//! _stably partition_ `[0, 8)`: selected lanes first in order, then unselected
//! lanes, also in order. If that holds, one `compress` yields **both** sides of
//! a partition, so a partition step is one shuffle plus two full-vector stores.
//!
//! This is the same property vqsort calls `CompressIsPartition`, and it is why
//! a pre-AVX512 target is not disadvantaged here: `vpcompressd` keeps only the
//! selected side, so a native-compress target needs _two_ compress stores per
//! vector.
//!
//! A `compress` that merely left-packed (leaving the tail undefined or zeroed)
//! would still pass every stream-compaction test in the tree while silently
//! destroying half of every partition step. Hence this test.

use thermite::prelude::*;

mod harness;

/// Selected lanes must come out first in their original relative order, and the
/// unselected ones must follow, also in their original relative order.
fn check_partition<V: NumericVector<Element = i32>>(label: &str) {
    let lanes = V::LANES;
    assert!(lanes <= 16, "widen the mask enumeration for {lanes} lanes");

    for bits in 0u32..(1 << lanes) {
        let mut v = V::ZERO;
        for lane in 0..lanes {
            // Distinct, non-zero, order-revealing values.
            v = v.insertv(lane, (lane as i32 + 1) * 10);
        }

        // Build the mask from a comparison rather than a bitmask constructor,
        // so the test does not bake in any backend's bit-order convention.
        let mut sel = V::ZERO;
        for lane in 0..lanes {
            sel = sel.insertv(lane, i32::from(bits & (1 << lane) != 0));
        }
        let mask = sel.cmp_gt(V::ZERO);

        let got: Vec<i32> = {
            let out = v.compress(mask);
            (0..lanes).map(|l| out.extractv(l)).collect()
        };

        let mut want: Vec<i32> = (0..lanes)
            .filter(|&l| bits & (1 << l) != 0)
            .map(|l| (l as i32 + 1) * 10)
            .collect();
        let n_sel = want.len();
        want.extend(
            (0..lanes)
                .filter(|&l| bits & (1 << l) == 0)
                .map(|l| (l as i32 + 1) * 10),
        );

        assert_eq!(got, want, "{label}: mask {bits:#b} is not a stable partition");
        assert_eq!(n_sel, mask.count_set(), "{label}: count_set disagrees with the mask");
    }
}

#[test]
fn scalar_backend() {
    use thermite::backend::scalar::Scalar;
    check_partition::<thermite::simd::i32x4<Scalar>>("scalar i32x4");
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn x86_all_tiers() {
    check_partition::<thermite::backend::x86_v1::i32x4>("v1 i32x4");
    check_partition::<thermite::backend::x86_v2::i32x4>("v2 i32x4");
    check_partition::<thermite::backend::x86_v3::i32x4>("v3 i32x4");
    check_partition::<thermite::backend::x86_v3::i32x8>("v3 i32x8");
}

/// The v4 lowering is the interesting one: `vpcompressd` alone is the ZEROING
/// variant, so the stable-partition property has to be rebuilt (pack selected,
/// pack unselected, merge). This is the test that pins it.
#[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "avx512-tier1"))]
#[test]
fn x86_v4_all_widths() {
    use thermite::backend::x86_v4::{i32x4, i32x8, i32x16};
    harness::run::<i32x16>(|| {
        check_partition::<i32x4>("v4 i32x4");
        check_partition::<i32x8>("v4 i32x8");
        check_partition::<i32x16>("v4 i32x16");
    });
}
