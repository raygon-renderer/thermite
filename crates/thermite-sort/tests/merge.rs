//! Block sorts: `N` vectors into one **row-major** sorted run.
//!
//! The distinction from `columns.rs` is the whole point of this module: a
//! columnar network leaves the block column-sorted, which is a different thing
//! from sorted. Here the oracle is the flat `N * LANES`-element multiset, so a
//! value that stays in its column instead of migrating to its rank fails.

use thermite::prelude::*;
use thermite_sort::merge::{MergeVector, sort_block_2, sort_block_4, sort_block_8, sort_block_16};
use thermite_sort::{Ascending, Descending, SortOrder};

mod harness;

/// Read a block back the way the sort promises it: `v0`'s lanes, then `v1`'s.
fn flatten<V: GenericVector<Element = i32>, const N: usize>(c: &[V; N]) -> Vec<i32> {
    let mut out = Vec::with_capacity(N * V::LANES);
    for v in c {
        for lane in 0..V::LANES {
            out.push(v.extractv(lane));
        }
    }
    out
}

/// Fill a block with distinct-ish pseudo-random values, sort it, and compare the
/// flattened result against a sorted copy of the flattened input.
///
/// `modulus` controls how many ties there are: a small one exercises the
/// equal-key paths (where a network that drops or duplicates an element still
/// looks ordered), a large one keeps every key distinct.
fn check<V, O, const N: usize>(label: &str, sort: fn([V; N]) -> [V; N], modulus: i32)
where
    V: MergeVector<Element = i32>,
    O: SortOrder,
{
    let sort = core::hint::black_box(sort);

    let mut s = 0x243F6A8885A308D3u64;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s % (modulus as u64)) as i32
    };

    for round in 0..64 {
        let mut input = [V::ZERO; N];
        for slot in input.iter_mut() {
            let mut v = V::ZERO;
            for lane in 0..V::LANES {
                v = v.insertv(lane, next());
            }
            *slot = v;
        }

        let mut want = flatten(&input);
        want.sort();
        if !O::IS_ASCENDING {
            want.reverse();
        }

        let have = flatten(&sort(input));
        assert_eq!(have, want, "{label}: round {round}, modulus {modulus}");
    }
}

/// Already-sorted, reverse-sorted and all-equal inputs, which are where an
/// off-by-one in a merge stage hides: a network that is a no-op on sorted input
/// passes every random round and still fails these.
fn check_structured<V, O, const N: usize>(label: &str, sort: fn([V; N]) -> [V; N])
where
    V: MergeVector<Element = i32>,
    O: SortOrder,
{
    let sort = core::hint::black_box(sort);

    let total = N * V::LANES;

    for (name, fill) in [
        ("ascending", (|i| i as i32) as fn(usize) -> i32),
        ("descending", |i| -(i as i32)),
        ("equal", |_| 7),
        ("two values", |i| (i % 2) as i32),
        ("sawtooth", |i| (i % 4) as i32),
    ] {
        let mut input = [V::ZERO; N];
        for (j, slot) in input.iter_mut().enumerate() {
            let mut v = V::ZERO;
            for lane in 0..V::LANES {
                v = v.insertv(lane, fill(j * V::LANES + lane));
            }
            *slot = v;
        }

        let mut want = flatten(&input);
        want.sort();
        if !O::IS_ASCENDING {
            want.reverse();
        }

        let have = flatten(&sort(input));
        assert_eq!(have, want, "{label}: {name} ({total} keys)");
    }
}

/// Run every width and both directions for one vector type.
macro_rules! suite {
    ($label:literal, $v:ty) => {
        check::<$v, Ascending, 2>(concat!($label, " 2"), sort_block_2::<$v, Ascending>, 251);
        check::<$v, Ascending, 4>(concat!($label, " 4"), sort_block_4::<$v, Ascending>, 251);
        check::<$v, Ascending, 8>(concat!($label, " 8"), sort_block_8::<$v, Ascending>, 251);
        check::<$v, Ascending, 16>(concat!($label, " 16"), sort_block_16::<$v, Ascending>, 251);

        // Heavy ties: an element dropped in favour of a duplicate is only
        // visible as a multiset mismatch, which needs repeated values to show.
        check::<$v, Ascending, 8>(concat!($label, " 8 tied"), sort_block_8::<$v, Ascending>, 3);
        check::<$v, Ascending, 16>(concat!($label, " 16 tied"), sort_block_16::<$v, Ascending>, 3);

        check::<$v, Descending, 2>(concat!($label, " 2 desc"), sort_block_2::<$v, Descending>, 251);
        check::<$v, Descending, 4>(concat!($label, " 4 desc"), sort_block_4::<$v, Descending>, 251);
        check::<$v, Descending, 8>(concat!($label, " 8 desc"), sort_block_8::<$v, Descending>, 251);
        check::<$v, Descending, 16>(concat!($label, " 16 desc"), sort_block_16::<$v, Descending>, 251);

        check_structured::<$v, Ascending, 2>(concat!($label, " 2"), sort_block_2::<$v, Ascending>);
        check_structured::<$v, Ascending, 4>(concat!($label, " 4"), sort_block_4::<$v, Ascending>);
        check_structured::<$v, Ascending, 8>(concat!($label, " 8"), sort_block_8::<$v, Ascending>);
        check_structured::<$v, Ascending, 16>(concat!($label, " 16"), sort_block_16::<$v, Ascending>);

        check_structured::<$v, Descending, 16>(concat!($label, " 16 desc"), sort_block_16::<$v, Descending>);
    };
}

/// One lane per vector. The merge ladder skips every stage, so this pins that
/// the columnar network alone is already the row-major answer at `LANES == 1`,
/// a claim the module makes and nothing else would catch.
#[test]
fn scalar_one_lane() {
    type V = thermite::Vector<i32>;

    suite!("scalar x1", V);
}

/// Four lanes: `c2` and `c4` run, `c8` and `c16` fold away.
#[test]
fn scalar_four_lanes() {
    use thermite::backend::scalar::Scalar;
    type V = thermite::simd::i32x4<Scalar>;

    suite!("scalar x4", V);
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn x86_v2_four_lanes() {
    use thermite::backend::x86_v2::i32x4;

    suite!("v2 x4", i32x4);
}

/// Eight lanes on AVX2, the shape the slice sort actually runs, and the one the
/// counts in the module docs are quoted for.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn x86_v3_eight_lanes() {
    use thermite::backend::x86_v3::i32x8;

    suite!("v3 x8", i32x8);
}

/// Sixteen lanes, which reaches the widest merge stage (`c16`). Emulated as a
/// pair of 8-lane registers on AVX2, so this also checks the merge does not
/// assume a native full-width permute.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn x86_v3_sixteen_lanes() {
    use thermite::backend::x86_v3::i32x16;

    suite!("v3 x16", i32x16);
}

/// Sixteen lanes in ONE register (zmm) rather than a pair of ymm halves: the
/// merge swizzles are single `vpermd`/`vshuf` ops here, a different lowering of
/// the same network than `x86_v3_sixteen_lanes` checks.
#[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "avx512-tier1"))]
#[test]
fn x86_v4_sixteen_lanes() {
    use thermite::backend::x86_v4::i32x16;

    harness::run::<i32x16>(|| {
        suite!("v4 x16", i32x16);
    });
}

#[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "avx512-tier1"))]
#[test]
fn x86_v4_eight_lanes() {
    use thermite::backend::x86_v4::i32x8;

    harness::run::<i32x8>(|| {
        suite!("v4 x8", i32x8);
    });
}
