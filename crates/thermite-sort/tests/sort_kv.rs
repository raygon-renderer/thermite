//! Key-value sort against a zipped-tuple oracle.
//!
//! The contract is: keys sorted in `O` order, and the multiset of
//! `(key, payload)` pairs preserved, which is exactly what "the payload
//! stays glued to its key" means for an unstable sort. Both are checked,
//! since neither alone would catch a payload stream that drifted one slot.

use thermite_sort::{Ascending, Descending, SortOrder, sort_kv_by};

mod harness;

fn xorshift(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

/// Run one case at u64 keys / u32 payload (K64V32) and check both contract
/// halves against the input.
fn check<VK, PM, O>(label: &str, keys: &[u64], vals: &[u32])
where
    VK: thermite_sort::kv::KvVectors<PM, Element = u64>,
    PM: thermite::vector::GenericVector<Lanes = VK::Lanes, Element = u32>,
    O: SortOrder,
{
    let mut gk = keys.to_vec();
    let mut gv = vals.to_vec();
    sort_kv_by::<VK, PM, O>(&mut gk, &mut gv);

    let asc = O::IS_ASCENDING;
    assert!(
        gk.windows(2).all(|w| if asc { w[0] <= w[1] } else { w[0] >= w[1] }),
        "{label}: keys misordered (len {})",
        keys.len()
    );

    let mut got: Vec<(u64, u32)> = gk.iter().copied().zip(gv.iter().copied()).collect();
    let mut want: Vec<(u64, u32)> = keys.iter().copied().zip(vals.iter().copied()).collect();
    got.sort_unstable();
    want.sort_unstable();
    assert_eq!(got, want, "{label}: pairs not preserved (len {})", keys.len());
}

fn run_for<VK, PM>(tag: &str)
where
    VK: thermite_sort::kv::KvVectors<PM, Element = u64>,
    PM: thermite::vector::GenericVector<Lanes = VK::Lanes, Element = u32>,
{
    let mut s = 0x9E3779B97F4A7C15u64;

    // Small lengths cross the scalar-partition and insertion thresholds,
    // and the rest exercise the vector partition and deep recursion.
    let mut lens: Vec<usize> = (0..130).collect();
    lens.extend([255, 256, 257, 1000, 4096, 20_000]);

    for len in lens {
        let idx: Vec<u32> = (0..len as u32).collect();

        // Full-range keys: top bit set half the time (the unsigned-compare
        // trap), unique index payload.
        let rand: Vec<u64> = (0..len).map(|_| xorshift(&mut s)).collect();
        check::<VK, PM, Ascending>(&format!("{tag} random asc"), &rand, &idx);
        check::<VK, PM, Descending>(&format!("{tag} random desc"), &rand, &idx);

        // Heavy ties: the equal-run (`ancestor_pivot`) path, where a payload
        // bug would shuffle payloads between equal keys' _positions_ but the
        // pair multiset still catches any cross-key leak.
        let dup: Vec<u64> = (0..len).map(|_| xorshift(&mut s) % 3).collect();
        check::<VK, PM, Ascending>(&format!("{tag} 3-valued"), &dup, &idx);

        let flat = vec![7u64; len];
        check::<VK, PM, Ascending>(&format!("{tag} all-equal"), &flat, &idx);

        let sorted: Vec<u64> = (0..len as u64).collect();
        check::<VK, PM, Ascending>(&format!("{tag} sorted"), &sorted, &idx);

        // Reverse-ordered input takes the entry-detection path, which must
        // reverse the payload too.
        let rev: Vec<u64> = (0..len as u64).rev().collect();
        check::<VK, PM, Ascending>(&format!("{tag} reversed"), &rev, &idx);

        let pipe: Vec<u64> = (0..len).map(|i| if i < len / 2 { i } else { len - i } as u64).collect();
        check::<VK, PM, Ascending>(&format!("{tag} organ-pipe"), &pipe, &idx);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn x86_v3_k64v32() {
    use thermite::backend::x86_v3::{u32x4, u64x4};
    run_for::<u64x4, u32x4>("v3 u64x4/u32x4");
}

/// Full-width payload: the memory casts are identities (K64V64).
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn x86_v3_k64v64() {
    use thermite::backend::x86_v3::u64x4;

    let mut s = 0x243F6A8885A308D3u64;
    for len in [0usize, 1, 5, 31, 32, 33, 100, 1000, 20_000] {
        let keys: Vec<u64> = (0..len).map(|_| xorshift(&mut s) % 50).collect();
        let vals: Vec<u64> = (0..len as u64).map(|i| i | (1 << 40)).collect();

        let mut gk = keys.clone();
        let mut gv = vals.clone();
        thermite_sort::sort_kv_by::<u64x4, u64x4, Ascending>(&mut gk, &mut gv);

        assert!(gk.windows(2).all(|w| w[0] <= w[1]), "keys misordered (len {len})");
        let mut got: Vec<(u64, u64)> = gk.into_iter().zip(gv).collect();
        let mut want: Vec<(u64, u64)> = keys.into_iter().zip(vals).collect();
        got.sort_unstable();
        want.sort_unstable();
        assert_eq!(got, want, "pairs not preserved (len {len})");
    }
}

/// Signed keys: the sign-aware compare must pair with the sign-extending
/// payload round-trip.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn x86_v3_signed_keys() {
    use thermite::backend::x86_v3::{i32x4, i64x4};

    let mut s = 0x452821E638D01377u64;
    for len in [0usize, 1, 17, 33, 100, 1000, 20_000] {
        let keys: Vec<i64> = (0..len).map(|_| xorshift(&mut s) as i64).collect();
        // Negative payloads too: the round-trip is sign-extend + truncate.
        let vals: Vec<i32> = (0..len as i32).map(|i| i - (len as i32 / 2)).collect();

        let mut gk = keys.clone();
        let mut gv = vals.clone();
        thermite_sort::sort_kv_by::<i64x4, i32x4, Ascending>(&mut gk, &mut gv);

        assert!(gk.windows(2).all(|w| w[0] <= w[1]), "keys misordered (len {len})");
        let mut got: Vec<(i64, i32)> = gk.into_iter().zip(gv).collect();
        let mut want: Vec<(i64, i32)> = keys.into_iter().zip(vals).collect();
        got.sort_unstable();
        want.sort_unstable();
        assert_eq!(got, want, "pairs not preserved (len {len})");
    }
}

/// Narrow (16-bit) keys and payload: the only shape in this file whose
/// partition reaches the **grouped** compaction kernels rather than the <= 8
/// lane table path, and the widest register the shared key+payload
/// `compress_n::<2>` runs at. K16V16, so the memory casts are identities.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn x86_v3_k16v16() {
    use thermite::backend::x86_v3::X86V3;
    type V = thermite::simd::u16x16<X86V3>;

    let mut s = 0x9E3779B97F4A7C15u64;
    for len in [0usize, 1, 15, 16, 17, 31, 33, 100, 257, 1000, 4096, 20_000] {
        // A u16 key space is small enough that any long slice is
        // duplicate-heavy by construction. The payload is a rotating tag that
        // the pair multiset pins to its key.
        for (tag, keys) in [
            (
                "random",
                (0..len).map(|_| xorshift(&mut s) as u16).collect::<Vec<u16>>(),
            ),
            ("3-valued", (0..len).map(|_| (xorshift(&mut s) % 3) as u16).collect()),
            ("all-equal", vec![7u16; len]),
            ("sorted", (0..len).map(|i| i.min(u16::MAX as usize) as u16).collect()),
            (
                "reversed",
                (0..len).rev().map(|i| i.min(u16::MAX as usize) as u16).collect(),
            ),
        ] {
            let vals: Vec<u16> = (0..len).map(|i| (i % 65_521) as u16).collect();

            let mut gk = keys.clone();
            let mut gv = vals.clone();
            thermite_sort::sort_kv_by::<V, V, Ascending>(&mut gk, &mut gv);

            assert!(
                gk.windows(2).all(|w| w[0] <= w[1]),
                "{tag}: keys misordered (len {len})"
            );
            let mut got: Vec<(u16, u16)> = gk.into_iter().zip(gv).collect();
            let mut want: Vec<(u16, u16)> = keys.into_iter().zip(vals).collect();
            got.sort_unstable();
            want.sort_unstable();
            assert_eq!(got, want, "{tag}: pairs not preserved (len {len})");
        }
    }
}

/// Keys equal to the block sort's **padding sentinel** (`ORDER_MAX` ascending,
/// `ORDER_MIN` descending).
///
/// The key-only sort can leave those ambiguous, since padding and datum are
/// the same value and either one is right to store back. With a payload they are
/// not interchangeable: the padding rows carry a zero payload, and a real
/// record whose key is the extreme value can lose its payload to one. This
/// applies at every key width. It is unreachable in practice at 64 bits (a
/// random `u64` is never `u64::MAX`) and ordinary at 16. Both widths are
/// pinned here.
///
/// The payload is the record's original index, so `keys[val] == key` is an
/// exact per-record check, not just a multiset one.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn extreme_keys_keep_their_payloads() {
    use thermite::backend::x86_v3::{X86V3, u64x4};
    type V16 = thermite::simd::u16x16<X86V3>;

    fn check<K, F>(tag: &str, keys: &[K], sort: F)
    where
        K: Copy + PartialEq + PartialOrd + core::fmt::Debug,
        F: Fn(&mut Vec<K>, &mut Vec<u32>, bool),
    {
        let len = keys.len();
        let vals: Vec<u32> = (0..len as u32).collect();
        for asc in [true, false] {
            let mut gk = keys.to_vec();
            let mut gv = vals.clone();
            sort(&mut gk, &mut gv, asc);
            assert!(
                gk.windows(2).all(|w| if asc { w[0] <= w[1] } else { w[0] >= w[1] }),
                "{tag} (asc {asc}, len {len}): keys misordered"
            );
            let detached = (0..len).filter(|&i| keys[gv[i] as usize] != gk[i]).count();
            assert_eq!(
                detached, 0,
                "{tag} (asc {asc}, len {len}): {detached} payloads detached"
            );
            // The per-record check above cannot see the canonical failure on
            // its own: a substituted ZERO payload reads keys[0], which this
            // generator pins to the sentinel, making the bad pair
            // self-consistent under Ascending. The payloads must also be a
            // permutation, so a duplicated/lost payload fails here regardless.
            let mut sv = gv.clone();
            sv.sort_unstable();
            assert!(
                sv.iter().copied().eq(0..len as u32),
                "{tag} (asc {asc}, len {len}): payloads are not a permutation"
            );
        }
    }

    let sort16 = |k: &mut Vec<u16>, v: &mut Vec<u32>, asc: bool| {
        if asc {
            thermite_sort::sort_kv_by::<V16, thermite::simd::u32x16<X86V3>, Ascending>(k, v);
        } else {
            thermite_sort::sort_kv_by::<V16, thermite::simd::u32x16<X86V3>, Descending>(k, v);
        }
    };
    let sort64 = |k: &mut Vec<u64>, v: &mut Vec<u32>, asc: bool| {
        use thermite::backend::x86_v3::u32x4;
        if asc {
            thermite_sort::sort_kv_by::<u64x4, u32x4, Ascending>(k, v);
        } else {
            thermite_sort::sort_kv_by::<u64x4, u32x4, Descending>(k, v);
        }
    };

    let mut s = 0x452821E638D01377u64;
    // Lengths spanning the base case (<= 16 * LANES), its ragged tails, and
    // enough recursion that extremes reach leaves from every direction.
    for len in [1usize, 2, 15, 16, 17, 63, 64, 65, 255, 256, 257, 1000, 4097] {
        for step in [1usize, 2, 5, 17, 64] {
            let mut k16: Vec<u16> = (0..len).map(|_| (xorshift(&mut s) % 1000) as u16).collect();
            let mut k64: Vec<u64> = (0..len).map(|_| xorshift(&mut s) % 1000).collect();
            // Both ends: one is the sentinel ascending, the other descending.
            for i in (0..len).step_by(step) {
                let hi = i % 2 == 0;
                k16[i] = if hi { u16::MAX } else { u16::MIN };
                k64[i] = if hi { u64::MAX } else { u64::MIN };
            }
            check(&format!("u16 step={step}"), &k16, sort16);
            check(&format!("u64 step={step}"), &k64, sort64);
        }

        // Every key extreme: the peel takes the whole range.
        check("u16 all-max", &vec![u16::MAX; len], sort16);
        check("u16 all-min", &vec![u16::MIN; len], sort16);
        check("u64 all-max", &vec![u64::MAX; len], sort64);
    }
}

/// The heapsort route for ISAs whose vector path loses (scalar backend).
#[test]
fn scalar_backend_heapsort_route() {
    use thermite::backend::scalar::Scalar;
    run_for::<thermite::simd::u64x2<Scalar>, thermite::simd::u32x2<Scalar>>("scalar u64x2/u32x2");
}

/// 2-lane vectors through the whole KV quicksort (SSE4.2).
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn x86_v2_k64v32() {
    use thermite::backend::x86_v2::{u32x2, u64x2};
    run_for::<u64x2, u32x2>("v2 u64x2/u32x2");
}

/// KV at zmm width: 8 64-bit keys with a half-width payload, so the payload
/// cast is the 512 -> 256 bit narrowing and the shared `compress_n::<2>` runs
/// under a `__mmask8`.
#[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "avx512-tier1"))]
#[test]
fn x86_v4_k64v32() {
    use thermite::backend::x86_v4::{u32x8, u64x8};
    harness::run::<u64x8>(|| run_for::<u64x8, u32x8>("v4 u64x8/u32x8"));
}

/// The v4 narrow-key KV shape (K16V16), whose partition reaches the grouped
/// compaction kernels rather than the table path.
#[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "avx512-tier1"))]
#[test]
fn x86_v4_k16v16() {
    use thermite::backend::x86_v4::X86V4Default;
    type V = thermite::simd::u16x16<X86V4Default>;

    harness::run::<V>(|| {
        let mut s = 0x9E3779B97F4A7C15u64;
        for len in [0usize, 1, 15, 16, 17, 31, 33, 100, 257, 1000, 4096, 20_000] {
            for (tag, keys) in [
                (
                    "random",
                    (0..len).map(|_| xorshift(&mut s) as u16).collect::<Vec<u16>>(),
                ),
                ("3-valued", (0..len).map(|_| (xorshift(&mut s) % 3) as u16).collect()),
                ("all-equal", vec![7u16; len]),
                ("sorted", (0..len).map(|i| i.min(u16::MAX as usize) as u16).collect()),
                (
                    "reversed",
                    (0..len).rev().map(|i| i.min(u16::MAX as usize) as u16).collect(),
                ),
            ] {
                let vals: Vec<u16> = (0..len).map(|i| (i % 65_521) as u16).collect();

                let mut gk = keys.clone();
                let mut gv = vals.clone();
                thermite_sort::sort_kv_by::<V, V, Ascending>(&mut gk, &mut gv);

                assert!(
                    gk.windows(2).all(|w| w[0] <= w[1]),
                    "v4 k16v16 {tag}: keys misordered (len {len})"
                );
                let mut got: Vec<(u16, u16)> = gk.into_iter().zip(gv).collect();
                let mut want: Vec<(u16, u16)> = keys.into_iter().zip(vals).collect();
                got.sort_unstable();
                want.sort_unstable();
                assert_eq!(got, want, "v4 k16v16 {tag}: pairs not preserved (len {len})");
            }
        }
    });
}

#[test]
#[should_panic(expected = "equal length")]
fn length_mismatch_panics() {
    use thermite::backend::scalar::Scalar;
    let mut k = [1u64, 2, 3];
    let mut v = [1u32, 2];
    sort_kv_by::<thermite::simd::u64x2<Scalar>, thermite::simd::u32x2<Scalar>, Ascending>(&mut k, &mut v);
}
