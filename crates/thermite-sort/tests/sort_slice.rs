//! End-to-end slice sort, against `slice::sort` as the oracle.
//!
//! Multiset equality is checked as well as ordering: the partition writes
//! overlapping full vectors, so the characteristic failure is duplicated and
//! dropped keys rather than a misordering, and a pure is-sorted predicate would
//! happily pass an array of all the same value.

use thermite_sort::merge::MergeVector;
use thermite_sort::{Ascending, Descending, sort_by};

mod harness;

fn xorshift(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

fn check<V: MergeVector<Element = i32>>(label: &str, input: &[i32]) {
    let mut got = input.to_vec();
    sort_by::<V, Ascending>(&mut got);
    let mut want = input.to_vec();
    want.sort();
    assert_eq!(got, want, "{label} asc (len {})", input.len());

    let mut got = input.to_vec();
    sort_by::<V, Descending>(&mut got);
    want.reverse();
    assert_eq!(got, want, "{label} desc (len {})", input.len());
}

fn run_for<V: MergeVector<Element = i32>>(tag: &str) {
    let mut s = 0x9E3779B97F4A7C15u64;

    // Every small length, then a spread across the base-case and recursion
    // boundaries.
    let mut lens: Vec<usize> = (0..200).collect();
    lens.extend([255, 256, 257, 511, 512, 513, 1000, 4095, 4096, 4097, 20_000]);

    for len in lens {
        let rand: Vec<i32> = (0..len).map(|_| xorshift(&mut s) as i32).collect();
        check::<V>(&format!("{tag} random"), &rand);

        // Few distinct values: hammers the all-equal and extreme-pivot paths.
        let dup: Vec<i32> = (0..len).map(|_| (xorshift(&mut s) % 3) as i32).collect();
        check::<V>(&format!("{tag} 3-valued"), &dup);

        // Moderate and high cardinality, where the equal-run peel runs many
        // times over but never covers the whole range. Between them these
        // cover every `ancestor_pivot` shape the 3-valued case cannot reach.
        let mid: Vec<i32> = (0..len).map(|_| (xorshift(&mut s) % 24) as i32).collect();
        check::<V>(&format!("{tag} 24-valued"), &mid);

        let many: Vec<i32> = (0..len).map(|_| (xorshift(&mut s) % 64) as i32).collect();
        check::<V>(&format!("{tag} 64-valued"), &many);

        let flat = vec![7i32; len];
        check::<V>(&format!("{tag} all-equal"), &flat);

        let asc: Vec<i32> = (0..len as i32).collect();
        check::<V>(&format!("{tag} sorted"), &asc);

        let desc: Vec<i32> = (0..len as i32).rev().collect();
        check::<V>(&format!("{tag} reversed"), &desc);

        // Organ pipe, a classic median-of-three killer.
        let pipe: Vec<i32> = (0..len).map(|i| if i < len / 2 { i } else { len - i } as i32).collect();
        check::<V>(&format!("{tag} organ-pipe"), &pipe);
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

/// AVX-512 at the native zmm width: 16 lanes through the whole quicksort, the
/// widest register the sort runs on and the one whose partition uses the
/// hardware `vpcompressd` rather than a permute table.
#[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "avx512-tier1"))]
#[test]
fn x86_v4_i32x16() {
    use thermite::backend::x86_v4::i32x16;
    harness::run::<i32x16>(|| run_for::<i32x16>("v4 i32x16"));
}

/// The same sort at the 256-bit v4 width, which is the EVEX encoding of the
/// shape `x86_v3_i32x8` runs with VEX, a direct A/B on the opmask lowering.
#[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "avx512-tier1"))]
#[test]
fn x86_v4_i32x8() {
    use thermite::backend::x86_v4::i32x8;
    harness::run::<i32x8>(|| run_for::<i32x8>("v4 i32x8"));
}

fn check_u64<V: MergeVector<Element = u64>>(label: &str, input: &[u64]) {
    let mut got = input.to_vec();
    sort_by::<V, Ascending>(&mut got);
    let mut want = input.to_vec();
    want.sort();
    assert_eq!(got, want, "{label} asc (len {})", input.len());

    let mut got = input.to_vec();
    sort_by::<V, Descending>(&mut got);
    want.reverse();
    assert_eq!(got, want, "{label} desc (len {})", input.len());
}

fn run_for_u64<V: MergeVector<Element = u64>>(tag: &str) {
    let mut s = 0x9E3779B97F4A7C15u64;

    let mut lens: Vec<usize> = (0..200).collect();
    lens.extend([255, 256, 257, 511, 512, 513, 1000, 4095, 4096, 4097, 20_000]);

    for len in lens {
        // Full-range values: the top bit is set about half the time, which is
        // exactly what a signed 64-bit compare standing in for an unsigned one
        // would misorder (x86 has no unsigned compare, and `cmp_lt` on u64 lanes
        // goes through a sign-bias).
        let rand: Vec<u64> = (0..len).map(|_| xorshift(&mut s)).collect();
        check_u64::<V>(&format!("{tag} random"), &rand);

        let dup: Vec<u64> = (0..len).map(|_| xorshift(&mut s) % 3).collect();
        check_u64::<V>(&format!("{tag} 3-valued"), &dup);

        let flat = vec![7u64; len];
        check_u64::<V>(&format!("{tag} all-equal"), &flat);

        let asc: Vec<u64> = (0..len as u64).collect();
        check_u64::<V>(&format!("{tag} sorted"), &asc);

        let desc: Vec<u64> = (0..len as u64).rev().collect();
        check_u64::<V>(&format!("{tag} reversed"), &desc);

        let pipe: Vec<u64> = (0..len).map(|i| if i < len / 2 { i } else { len - i } as u64).collect();
        check_u64::<V>(&format!("{tag} organ-pipe"), &pipe);

        // The key-value packing idiom: few distinct keys in the high 32 bits,
        // a unique index in the low 32. Sorting the packed words must order by
        // key first and break ties by index, the property the KV32 payload
        // trick rests on.
        let kv: Vec<u64> = (0..len).map(|i| ((xorshift(&mut s) % 5) << 32) | (i as u64)).collect();
        check_u64::<V>(&format!("{tag} packed-kv"), &kv);
    }
}

#[test]
fn scalar_backend_u64() {
    use thermite::backend::scalar::Scalar;
    run_for_u64::<thermite::simd::u64x2<Scalar>>("scalar u64x2");
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn x86_v3_u64x4() {
    run_for_u64::<thermite::backend::x86_v3::u64x4>("v3 u64x4");
}

/// Two-lane vectors through the whole quicksort, the narrowest vector the
/// sort can run on, and a width nothing else exercises.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn x86_v2_u64x2() {
    run_for_u64::<thermite::backend::x86_v2::u64x2>("v2 u64x2");
}

/// 64-bit lanes on AVX-512: unlike x86, the opmask compare is natively
/// unsigned, so this is the row that would catch a v4 `cmp_lt` still going
/// through the sign-bias.
#[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "avx512-tier1"))]
#[test]
fn x86_v4_u64x8() {
    use thermite::backend::x86_v4::u64x8;
    harness::run::<u64x8>(|| run_for_u64::<u64x8>("v4 u64x8"));
}

/// Floats, including infinities. The sentinel is `+inf` ascending, so a real
/// `+inf` in the data is exactly the case a finite `MAX` pad would misorder.
fn run_floats_with_infinities<V: MergeVector<Element = f32>>() {
    let mut s = 0x243F6A8885A308D3u64;
    for len in [1usize, 7, 8, 9, 63, 64, 65, 127, 128, 129, 1000, 5000] {
        let mut v: Vec<f32> = (0..len).map(|_| (xorshift(&mut s) % 1000) as f32 - 500.0).collect();
        // Salt with infinities at both ends of the order.
        if len > 4 {
            v[0] = f32::INFINITY;
            v[len / 2] = f32::NEG_INFINITY;
            v[len - 1] = f32::INFINITY;
            v[len / 3] = f32::MAX;
            v[len / 4] = f32::MIN;
        }

        let mut got = v.clone();
        sort_by::<V, Ascending>(&mut got);
        let mut want = v.clone();
        want.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert_eq!(got, want, "f32 asc len {len}");
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn floats_with_infinities() {
    run_floats_with_infinities::<thermite::backend::x86_v3::f32x8>();
}

#[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "avx512-tier1"))]
#[test]
fn x86_v4_floats_with_infinities() {
    use thermite::backend::x86_v4::f32x16;
    harness::run::<f32x16>(run_floats_with_infinities::<f32x16>);
}

/// The NaN contract: NaNs (bit patterns preserved) at the back for both
/// orders, the ordered prefix sorted, the whole thing a permutation of the
/// input. Multiset equality is checked on the raw bits, so a sweep that
/// canonicalized or duplicated a NaN payload fails here.
fn run_floats_with_nans<V: MergeVector<Element = f32>>() {
    // Distinct payloads/signs so preservation is observable.
    let nans = [
        f32::NAN,
        -f32::NAN,
        f32::from_bits(0x7FC0_0001),
        f32::from_bits(0xFFC0_0BAD),
    ];

    #[allow(clippy::too_many_lines)]
    fn check_nan_contract<V: MergeVector<Element = f32>>(label: &str, input: &[f32]) {
        for asc in [true, false] {
            let mut got = input.to_vec();
            if asc {
                sort_by::<V, Ascending>(&mut got);
            } else {
                sort_by::<V, Descending>(&mut got);
            }

            let nan_count = input.iter().filter(|k| k.is_nan()).count();
            let split = input.len() - nan_count;
            let (prefix, tail) = got.split_at(split);

            assert!(tail.iter().all(|k| k.is_nan()), "{label} ({asc}): tail has non-NaN");
            assert!(
                prefix.windows(2).all(|w| if asc { w[0] <= w[1] } else { w[0] >= w[1] }),
                "{label} ({asc}): prefix misordered"
            );

            // Permutation check on raw bits (NaN != NaN, so compare encodings).
            let mut a: Vec<u32> = input.iter().map(|k| k.to_bits()).collect();
            let mut b: Vec<u32> = got.iter().map(|k| k.to_bits()).collect();
            a.sort_unstable();
            b.sort_unstable();
            assert_eq!(a, b, "{label} ({asc}): not a permutation (bitwise)");
        }
    }

    let mut s = 0x452821E638D01377u64;
    for len in [1usize, 2, 7, 8, 9, 63, 64, 65, 127, 128, 129, 1000, 5000] {
        let base: Vec<f32> = (0..len).map(|_| (xorshift(&mut s) % 1000) as f32 - 500.0).collect();

        // NaNs sprinkled through random data.
        let mut v = base.clone();
        for i in (0..len).step_by(7) {
            v[i] = nans[i % nans.len()];
        }
        check_nan_contract::<V>(&format!("sprinkled len={len}"), &v);

        // Sorted data with NaNs inserted, which exercises the post-sweep re-check
        // of the run detectors.
        let mut v: Vec<f32> = (0..len).map(|i| i as f32).collect();
        for i in (0..len).step_by(5) {
            v[i] = nans[(i / 5) % nans.len()];
        }
        check_nan_contract::<V>(&format!("sorted+nans len={len}"), &v);

        // NaN at the very ends, single NaN, and all-NaN.
        let mut v = base.clone();
        v[0] = nans[0];
        if len > 1 {
            v[len - 1] = nans[1];
        }
        check_nan_contract::<V>(&format!("ends len={len}"), &v);

        let v = vec![f32::NAN; len];
        check_nan_contract::<V>(&format!("all-nan len={len}"), &v);

        // Infinities and NaN together: the sentinel (+inf) must still sort
        // below the swept NaNs, and real infinities must stay in the prefix.
        if len >= 8 {
            let mut v = base.clone();
            v[0] = f32::INFINITY;
            v[1] = f32::NEG_INFINITY;
            v[2] = nans[2];
            v[len / 2] = f32::INFINITY;
            v[len - 1] = nans[3];
            check_nan_contract::<V>(&format!("inf+nan len={len}"), &v);
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn floats_with_nans() {
    run_floats_with_nans::<thermite::backend::x86_v3::f32x8>();
}

/// The NaN contract at zmm width. AVX-512 `vminps`/`vmaxps` keep x86's
/// non-IEEE NaN propagation, but the sweep runs through opmask compares here,
/// so the two halves of the contract are lowered differently than at v3.
#[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "avx512-tier1"))]
#[test]
fn x86_v4_floats_with_nans() {
    use thermite::backend::x86_v4::f32x16;
    harness::run::<f32x16>(run_floats_with_nans::<f32x16>);
}
