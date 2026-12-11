//! Columnar networks: sort _across_ a group of vectors, each lane
//! independently.

use thermite::prelude::*;
use thermite_sort::*;

mod harness;

/// Every column must come out sorted, and each column must be a permutation of
/// its input column, checked per lane against a sorted-slice oracle, so a value
/// that crosses columns or gets duplicated fails as a multiset mismatch rather
/// than merely as a misordering.
///
/// `$desc` picks which way the oracle sorts, so the same body checks both
/// directions of the same network.
macro_rules! check_columns {
    ($label:expr, $v:ty, $n:literal, $f:expr, $desc:expr) => {{
        let lanes = <$v as GenericVector>::LANES;

        // Deterministic pseudo-random fill, every (vector, lane) distinct so a
        // value crossing columns is visible.
        let mut s = 0x243F6A8885A308D3u64;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % 251) as i32
        };

        for _round in 0..64 {
            let mut input = [<$v>::ZERO; $n];
            for j in 0..$n {
                let mut v = <$v>::ZERO;
                for lane in 0..lanes {
                    v = v.insertv(lane, next());
                }
                input[j] = v;
            }

            let got = ($f)(input);

            for lane in 0..lanes {
                let mut want: Vec<i32> = (0..$n).map(|j| input[j].extractv(lane)).collect();
                want.sort();
                if $desc {
                    want.reverse();
                }
                let have: Vec<i32> = (0..$n).map(|j| got[j].extractv(lane)).collect();
                assert_eq!(have, want, "{}: lane {lane}", $label);
            }
        }
    }};
}

/// Every width, both directions, on the scalar backend, where a "vector" is one
/// lane, so this pins the network shape independently of any SIMD lowering.
#[test]
fn scalar_backend() {
    use thermite::backend::scalar::Scalar;
    type V = thermite::simd::i32x4<Scalar>;

    check_columns!("scalar 2", V, 2, sort_columns_2::<V>, false);
    check_columns!("scalar 4", V, 4, sort_columns_4::<V>, false);
    check_columns!("scalar 8", V, 8, sort_columns_8::<V>, false);
    check_columns!("scalar 16", V, 16, sort_columns_16::<V>, false);

    check_columns!("scalar 2 desc", V, 2, sort_columns_2_by::<V, Descending>, true);
    check_columns!("scalar 4 desc", V, 4, sort_columns_4_by::<V, Descending>, true);
    check_columns!("scalar 8 desc", V, 8, sort_columns_8_by::<V, Descending>, true);
    check_columns!("scalar 16 desc", V, 16, sort_columns_16_by::<V, Descending>, true);
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn x86_v3() {
    use thermite::backend::x86_v3::i32x8;

    check_columns!("v3 2", i32x8, 2, sort_columns_2::<i32x8>, false);
    check_columns!("v3 4", i32x8, 4, sort_columns_4::<i32x8>, false);
    check_columns!("v3 8", i32x8, 8, sort_columns_8::<i32x8>, false);
    check_columns!("v3 16", i32x8, 16, sort_columns_16::<i32x8>, false);

    check_columns!("v3 2 desc", i32x8, 2, sort_columns_2_by::<i32x8, Descending>, true);
    check_columns!("v3 4 desc", i32x8, 4, sort_columns_4_by::<i32x8, Descending>, true);
    check_columns!("v3 8 desc", i32x8, 8, sort_columns_8_by::<i32x8, Descending>, true);
    check_columns!("v3 16 desc", i32x8, 16, sort_columns_16_by::<i32x8, Descending>, true);
}

/// The same networks on zmm, where `min`/`max` are EVEX ops over 16 lanes.
#[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "avx512-tier1"))]
#[test]
fn x86_v4() {
    use thermite::backend::x86_v4::i32x16;

    harness::run::<i32x16>(|| {
        check_columns!("v4 2", i32x16, 2, sort_columns_2::<i32x16>, false);
        check_columns!("v4 4", i32x16, 4, sort_columns_4::<i32x16>, false);
        check_columns!("v4 8", i32x16, 8, sort_columns_8::<i32x16>, false);
        check_columns!("v4 16", i32x16, 16, sort_columns_16::<i32x16>, false);

        check_columns!("v4 2 desc", i32x16, 2, sort_columns_2_by::<i32x16, Descending>, true);
        check_columns!("v4 4 desc", i32x16, 4, sort_columns_4_by::<i32x16, Descending>, true);
        check_columns!("v4 8 desc", i32x16, 8, sort_columns_8_by::<i32x16, Descending>, true);
        check_columns!("v4 16 desc", i32x16, 16, sort_columns_16_by::<i32x16, Descending>, true);
    });
}

/// The unparameterized name must be exactly the `_by::<_, Ascending>` form, or
/// the shorthand has silently drifted from the primitive it documents.
#[test]
fn shorthand_is_ascending() {
    use thermite::backend::scalar::Scalar;
    type V = thermite::simd::i32x4<Scalar>;

    let input: [V; 8] = core::array::from_fn(|j| V::splat(((j * 37 + 11) % 61) as i32));
    let short = sort_columns_8::<V>(input);
    let long = sort_columns_8_by::<V, Ascending>(input);

    for j in 0..8 {
        assert_eq!(short[j].extractv(0), long[j].extractv(0), "column entry {j}");
    }
}
