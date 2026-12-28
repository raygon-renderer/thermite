//! `IntegerVector::count_conflicts` and `PartialOrdVector::group_by_value`.
//!
//! Both are about duplicate values across lanes, so both are tested by
//! enumerating *every* value pattern over a small alphabet, which makes
//! duplicates dense, which is exactly the interesting case and is what a random
//! sweep would mostly miss. Oracles are plain scalar loops over the input array.
//!
//! Run across the scalar backend and every native backend for the target: the
//! rotate ladder underneath `count_conflicts` is built on `align`, whose
//! lowering differs per backend (and AVX-512 has `vpconflictd/q`), so
//! cross-backend agreement is the point.
#![cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    target_arch = "wasm32",
    target_arch = "aarch64"
))]

mod harness;

use thermite::prelude::*;

/// Enumerate every `ALPHABET^N` value pattern and check both ops against
/// scalar oracles.
macro_rules! check {
    ($vty:ty, $elem:ty, $n:literal, $alphabet:literal) => {{
        type V = $vty;
        const N: usize = $n;
        const A: usize = $alphabet;

        // No per-lane accessor on `Mask`, so materialize through `select`.
        let set_at = |m: <V as GenericVector>::Mask, i: usize| m.select(V::ONE, V::ZERO).as_slice()[i] != 0 as $elem;

        let total = A.pow(N as u32);
        for pattern in 0..total {
            // Decode the pattern into lane values.
            let mut d = [0 as $elem; N];
            let mut p = pattern;
            for i in 0..N {
                d[i] = (p % A) as $elem;
                p /= A;
            }
            let v = V::new(d.into());

            // --- count_conflicts -------------------------------------
            let mut want = [0 as $elem; N];
            for i in 0..N {
                let mut c = 0;
                for j in 0..i {
                    if d[j] == d[i] {
                        c += 1;
                    }
                }
                want[i] = c as $elem;
            }

            let got = v.count_conflicts();
            for i in 0..N {
                assert_eq!(
                    got.as_slice()[i],
                    want[i],
                    "count_conflicts lane={} input={:?} got={:?}",
                    i,
                    d,
                    got.as_slice()
                );
            }

            // First-occurrence mask falls out of the count.
            let first = got.cmp_eq(V::ZERO);
            for i in 0..N {
                let is_first = !d[..i].contains(&d[i]);
                assert_eq!(set_at(first, i), is_first, "first-occurrence lane={} input={:?}", i, d);
            }

            // --- group_by_value --------------------------------------
            // Exercise a non-trivial `valid` derived from the pattern, so
            // masked-out lanes are covered too.
            let valid_bits = pattern % (1usize << N);
            let mut sel = [0 as $elem; N];
            for i in 0..N {
                if (valid_bits >> i) & 1 == 1 {
                    sel[i] = 1 as $elem;
                }
            }
            let valid = V::new(sel.into()).cmp_ne(V::ZERO);

            let mut seen = [false; N];
            let mut groups = v.group_by_value(valid);
            let mut order = std::vec::Vec::new();

            while let Some((value, lanes)) = groups.next_group() {
                order.push(value);
                let mut any = false;
                for i in 0..N {
                    if set_at(lanes, i) {
                        any = true;
                        assert!((valid_bits >> i) & 1 == 1, "group included an invalid lane {}", i);
                        assert_eq!(d[i], value, "group value mismatch lane={} input={:?}", i, d);
                        assert!(!seen[i], "lane {} yielded twice", i);
                        seen[i] = true;
                    }
                }
                assert!(any, "empty group yielded");
            }

            // Every valid lane yielded exactly once, invalid lanes never.
            for i in 0..N {
                assert_eq!(seen[i], (valid_bits >> i) & 1 == 1, "coverage lane={} input={:?}", i, d);
            }
            assert!(groups.is_empty(), "iterator finished with lanes remaining");

            for a in 0..order.len() {
                for b in (a + 1)..order.len() {
                    assert_ne!(order[a], order[b], "duplicate group value");
                }
            }
            let mut expect_order = std::vec::Vec::new();
            for i in 0..N {
                if (valid_bits >> i) & 1 == 1 && !expect_order.contains(&d[i]) {
                    expect_order.push(d[i]);
                }
            }
            assert_eq!(order, expect_order, "group order input={:?}", d);
        }
    }};
}

for_each_backend_concrete! {
    fn i32x4() { check!(thermite::simd::i32x4<S>, i32, 4, 4) }
    fn u32x4() { check!(thermite::simd::u32x4<S>, u32, 4, 4) }
    fn i32x8() { check!(thermite::simd::i32x8<S>, i32, 8, 3) }
    fn u32x16() { check!(thermite::simd::u32x16<S>, u32, 16, 2) }
    fn u16x8() { check!(thermite::simd::u16x8<S>, u16, 8, 3) }
    fn i64x4() { check!(thermite::simd::i64x4<S>, i64, 4, 4) }
    fn u64x2() { check!(thermite::simd::u64x2<S>, u64, 2, 4) }
    fn u64x8() { check!(thermite::simd::u64x8<S>, u64, 8, 3) }
    fn i16x16() { check!(thermite::simd::i16x16<S>, i16, 16, 2) }
    fn u8x16() { check!(thermite::simd::u8x16<S>, u8, 16, 2) }

    fn degenerate() {
        type V = thermite::simd::i32x8<S>;

        let uniform = V::splat(7);
        let mut g = uniform.group_by_value(<V as GenericVector>::Mask::TRUTHY);
        let (val, lanes) = g.next_group().expect("uniform packet has one group");
        assert_eq!(val, 7);
        assert_eq!(lanes.count_set(), 8);
        assert!(g.next_group().is_none());
        assert_eq!(
            uniform.count_conflicts().into_array(),
            [0i32, 1, 2, 3, 4, 5, 6, 7].into()
        );

        let distinct = V::indexed();
        assert_eq!(distinct.count_conflicts().into_array(), [0i32; 8].into());
        assert_eq!(
            distinct
                .group_by_value(<V as GenericVector>::Mask::TRUTHY)
                .count(),
            8
        );

        let mut none = distinct.group_by_value(<V as GenericVector>::Mask::FALSY);
        assert!(none.is_empty());
        assert!(none.next_group().is_none());
    }

    fn nan_lanes() {
        type V = thermite::simd::f32x4<S>;

        let v = V::new([f32::NAN, 1.0, f32::NAN, 1.0]);
        let mut g = v.group_by_value(<V as GenericVector>::Mask::TRUTHY);
        // Each NaN is a group alone, in lane order around the group of ones.
        let (val, lanes) = g.next_group().expect("the first NaN");
        assert!(val.is_nan());
        assert_eq!((lanes.first_set(), lanes.count_set()), (Some(0), 1));
        let (val, lanes) = g.next_group().expect("the group of ones");
        assert_eq!(val, 1.0);
        assert_eq!((lanes.first_set(), lanes.count_set()), (Some(1), 2));
        let (val, lanes) = g.next_group().expect("the second NaN");
        assert!(val.is_nan());
        assert_eq!((lanes.first_set(), lanes.count_set()), (Some(2), 1));
        assert!(g.next_group().is_none());
    }
}
