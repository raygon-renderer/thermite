//! Cached-key object sort against `slice::sort_by_cached_key` as the oracle.
//!
//! Both are stable sorts by the same `u32` key, so the outputs must match
//! _exactly_, not just be equivalently ordered. That makes ties the
//! sharpest check here: a stability break shows up as a hard mismatch.

#![cfg(any(target_arch = "x86", target_arch = "x86_64"))]

use thermite::backend::x86_v3::u64x4;
use thermite_sort::cached_key::{
    ordered_bits_f64, ordered_key_f32, ordered_key_f64, ordered_key_i32, sort_by_cached_key, sort_by_cached_key_in,
};

mod harness;

fn xorshift(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

/// A non-Copy payload: the apply pass must move objects, not lanes, and a
/// duplicated or dropped object would break the id permutation check even if
/// the keys came out ordered.
#[derive(Debug, Clone, PartialEq)]
struct Obj {
    key: f64,
    id: usize,
    tag: String,
}

fn check_f64<V: thermite_sort::merge::MergeVector<Element = u64>>(label: &str, objs: &[Obj]) {
    let mut got = objs.to_vec();
    sort_by_cached_key::<V, _, _>(&mut got, |o| ordered_key_f64(o.key));

    let mut want = objs.to_vec();
    want.sort_by_cached_key(|o| ordered_key_f64(o.key));

    // Compare key _bits_, not f64s: NaN keys are legal here and NaN != NaN
    // would fail the derived PartialEq on identical outputs.
    let raw = |v: &[Obj]| {
        v.iter()
            .map(|o| (o.key.to_bits(), o.id, o.tag.clone()))
            .collect::<Vec<_>>()
    };
    assert_eq!(raw(&got), raw(&want), "{label} (len {})", objs.len());

    // Belt and braces: the ids must be a permutation of the input's.
    let mut ids: Vec<usize> = got.iter().map(|o| o.id).collect();
    ids.sort_unstable();
    assert!(ids.iter().copied().eq(0..objs.len()), "{label}: ids not a permutation");
}

fn objs_from_keys(keys: impl IntoIterator<Item = f64>) -> Vec<Obj> {
    keys.into_iter()
        .enumerate()
        .map(|(id, key)| Obj {
            key,
            id,
            tag: format!("#{id}"),
        })
        .collect()
}

fn run_f64_keys<V: thermite_sort::merge::MergeVector<Element = u64>>() {
    let mut s = 0x9E3779B97F4A7C15u64;

    let mut lens: Vec<usize> = (0..64).collect();
    lens.extend([127, 128, 129, 255, 256, 257, 1000, 4096, 20_000]);

    for len in lens {
        // Signed, fractional, wide range.
        let rand = objs_from_keys((0..len).map(|_| (xorshift(&mut s) as i64 as f64) * 1e-9));
        check_f64::<V>("random", &rand);

        // Heavy ties: 5 distinct keys, so stability carries the whole check.
        let ties = objs_from_keys((0..len).map(|_| (xorshift(&mut s) % 5) as f64 - 2.0));
        check_f64::<V>("5-valued", &ties);

        let flat = objs_from_keys(core::iter::repeat_n(3.25, len));
        check_f64::<V>("all-equal", &flat);

        let sorted = objs_from_keys((0..len).map(|i| i as f64));
        check_f64::<V>("sorted", &sorted);

        let rev = objs_from_keys((0..len).rev().map(|i| i as f64));
        check_f64::<V>("reversed", &rev);
    }
}

#[test]
fn f64_keys() {
    run_f64_keys::<u64x4>();
}

/// The same cached-key sort driven by a zmm key vector: the key gather and the
/// apply pass move 8 keys per step instead of 4.
#[cfg(feature = "avx512-tier1")]
#[test]
fn x86_v4_f64_keys() {
    use thermite::backend::x86_v4::u64x8;
    harness::run::<u64x8>(run_f64_keys::<u64x8>);
}

/// Infinities, signed zero and NaN all have _defined_ order under the
/// total-order transform, so the oracle comparison stays exact.
#[test]
fn f64_special_values() {
    let mut s = 0x243F6A8885A308D3u64;
    for len in [8usize, 64, 129, 1000] {
        let mut keys: Vec<f64> = (0..len).map(|_| (xorshift(&mut s) % 1000) as f64 - 500.0).collect();
        keys[0] = f64::INFINITY;
        keys[1] = f64::NEG_INFINITY;
        keys[2] = f64::NAN;
        keys[3] = -f64::NAN;
        keys[4] = 0.0;
        keys[5] = -0.0;
        keys[len / 2] = f64::MAX;
        keys[len - 1] = f64::MIN_POSITIVE;
        check_f64::<u64x4>(&format!("specials len={len}"), &objs_from_keys(keys));
    }
}

/// Keys that collapse under truncation (agree in their top 32 ordered bits)
/// must come out in original order, the documented resolution contract.
#[test]
fn f64_truncation_ties() {
    // 1.0 + k * 2^-40: distinct f64s, identical top-32 ordered bits.
    let near: Vec<f64> = (0..100).map(|k| 1.0 + (k as f64) * 2.0_f64.powi(-40)).collect();
    for (a, b) in near.iter().zip(near.iter().skip(1)) {
        assert_ne!(a, b);
        assert_eq!(ordered_key_f64(*a), ordered_key_f64(*b), "keys should collapse");
    }

    // Shuffle deterministically, sort, expect original-index order within the
    // collapsed group (= the shuffled ids in ascending position order).
    let mut s = 0x452821E638D01377u64;
    let mut objs = objs_from_keys(near);
    for i in (1..objs.len()).rev() {
        objs.swap(i, (xorshift(&mut s) % (i as u64 + 1)) as usize);
    }
    check_f64::<u64x4>("collapsed group", &objs);
}

#[test]
fn i32_and_f32_transforms() {
    // The transforms are order-isomorphisms: spot-check the boundary cases,
    // then a random sweep.
    assert!(ordered_key_i32(i32::MIN) < ordered_key_i32(-1));
    assert!(ordered_key_i32(-1) < ordered_key_i32(0));
    assert!(ordered_key_i32(0) < ordered_key_i32(i32::MAX));

    assert!(ordered_key_f32(f32::NEG_INFINITY) < ordered_key_f32(f32::MIN));
    assert!(ordered_key_f32(-0.0) < ordered_key_f32(0.0));
    assert!(ordered_key_f32(f32::MAX) < ordered_key_f32(f32::INFINITY));
    assert!(ordered_key_f32(f32::INFINITY) < ordered_key_f32(f32::NAN));
    assert!(ordered_key_f32(-f32::NAN) < ordered_key_f32(f32::NEG_INFINITY));

    let mut s = 0x9E3779B97F4A7C15u64;
    for _ in 0..10_000 {
        let (a, b) = (xorshift(&mut s) as i32, xorshift(&mut s) as i32);
        assert_eq!(a < b, ordered_key_i32(a) < ordered_key_i32(b));

        let (x, y) = (
            f32::from_bits(xorshift(&mut s) as u32),
            f32::from_bits(xorshift(&mut s) as u32),
        );
        if !x.is_nan() && !y.is_nan() {
            assert_eq!(x < y, ordered_key_f32(x) < ordered_key_f32(y), "{x} vs {y}");
        }
    }

    // End to end with i32 keys and the descending idiom (!key), which must
    // stay stable: ties still in original order.
    let mut s = 0x452821E638D01377u64;
    let keyed: Vec<(i32, usize)> = (0..5000).map(|id| ((xorshift(&mut s) % 7) as i32 - 3, id)).collect();

    let mut got = keyed.clone();
    sort_by_cached_key::<u64x4, _, _>(&mut got, |t| !ordered_key_i32(t.0));
    let mut want = keyed.clone();
    want.sort_by_cached_key(|t| !ordered_key_i32(t.0));
    assert_eq!(got, want, "descending via !key");
}

#[test]
fn scratch_variant_and_edges() {
    // Empty and single-element slices, straight through both entry points.
    let mut empty: Vec<Obj> = Vec::new();
    sort_by_cached_key::<u64x4, _, _>(&mut empty, |o| ordered_key_f64(o.key));
    let mut one = objs_from_keys([42.0]);
    sort_by_cached_key_in::<u64x4, _, _>(&mut one, &mut [], |o| ordered_key_f64(o.key));
    assert_eq!(one[0].id, 0);

    // The _in variant with an oversized buffer must match the allocating one.
    let mut s = 0x9E3779B97F4A7C15u64;
    let objs = objs_from_keys((0..3000).map(|_| (xorshift(&mut s) % 50) as f64));

    let mut got = objs.clone();
    let mut scratch = vec![0xDEAD_BEEF_DEAD_BEEFu64; 4096]; // dirty, oversized
    sort_by_cached_key_in::<u64x4, _, _>(&mut got, &mut scratch, |o| ordered_key_f64(o.key));

    let mut want = objs.clone();
    want.sort_by_cached_key(|o| ordered_key_f64(o.key));
    assert_eq!(got, want, "scratch variant");
}

/// The u64-key tier: exact f64 order via `ordered_bits_f64` + the two-stream
/// KV sort. The keys that _collapse_ under the 32-bit truncation must come
/// out in exact value order here.
#[test]
fn u64_keys_exact_f64_order() {
    use thermite::backend::x86_v3::u32x4;
    use thermite::backend::x86_v3::u64x4;
    use thermite_sort::cached_key::sort_by_cached_key_u64;

    // Distinct f64s that share their top 32 ordered bits (see
    // f64_truncation_ties), shuffled.
    let near: Vec<f64> = (0..500).map(|k| 1.0 + (k as f64) * 2.0_f64.powi(-40)).collect();
    let mut s = 0x9E3779B97F4A7C15u64;
    let mut objs = objs_from_keys(near);
    for i in (1..objs.len()).rev() {
        objs.swap(i, (xorshift(&mut s) % (i as u64 + 1)) as usize);
    }

    let mut got = objs.clone();
    sort_by_cached_key_u64::<u64x4, u32x4, _, _>(&mut got, |o| ordered_bits_f64(o.key));

    let mut want = objs.clone();
    want.sort_by(|a, b| a.key.partial_cmp(&b.key).unwrap());
    // Keys here are all distinct, so exact order (ids included) must match.
    assert_eq!(got, want, "u64 keys must give exact f64 order");

    // And a general randomized case with specials, against a stable oracle:
    // unstable sort, so compare canonically by (key bits, id).
    for len in [0usize, 1, 33, 1000, 20_000] {
        let mut keys: Vec<f64> = (0..len).map(|_| (xorshift(&mut s) as i64 as f64) * 1e-12).collect();
        if len > 8 {
            keys[0] = f64::INFINITY;
            keys[1] = f64::NEG_INFINITY;
            keys[2] = f64::NAN;
            keys[3] = -0.0;
        }
        let objs = objs_from_keys(keys);

        let mut got = objs.clone();
        sort_by_cached_key_u64::<u64x4, u32x4, _, _>(&mut got, |o| ordered_bits_f64(o.key));

        assert!(
            got.windows(2)
                .all(|w| ordered_bits_f64(w[0].key) <= ordered_bits_f64(w[1].key)),
            "misordered (len {len})"
        );
        let canon = |v: &[Obj]| {
            let mut c: Vec<(u64, usize)> = v.iter().map(|o| (o.key.to_bits(), o.id)).collect();
            c.sort_unstable();
            c
        };
        assert_eq!(canon(&got), canon(&objs), "not a permutation (len {len})");
    }
}

/// The scalar `ordered_*` transforms are the scalar counterpart of core's
/// vector `FloatVectorWithBits::total_order()`, which produces the same IEEE
/// total order as **signed** bits. Pinning the relation
/// (`unsigned = signed ^ sign_bit`) keeps the two from drifting, and tells a
/// caller writing a vectorized key generator which core primitive to reach
/// for.
#[test]
fn matches_core_total_order() {
    use thermite::backend::x86_v3::{f32x8, f64x4};
    use thermite::prelude::*;

    let xs = [1.0f32, -1.0, 0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::MIN, 3.5];
    let t = f32x8::new(xs).total_order();
    for (i, &x) in xs.iter().enumerate() {
        let core_unsigned = (t.extractv(i) as u32) ^ 0x8000_0000;
        assert_eq!(ordered_key_f32(x), core_unsigned, "f32 {x}");
    }

    let ys = [1.0f64, -1.0, 0.0, -0.0];
    let t = f64x4::new(ys).total_order();
    for (i, &y) in ys.iter().enumerate() {
        let core_unsigned = (t.extractv(i) as u64) ^ (1u64 << 63);
        assert_eq!(ordered_bits_f64(y), core_unsigned, "f64 {y}");
        // And the truncating u32 key is just its top half.
        assert_eq!(ordered_key_f64(y), (core_unsigned >> 32) as u32, "f64 trunc {y}");
    }
}

#[test]
#[should_panic(expected = "scratch")]
fn scratch_too_short_panics() {
    let mut objs = objs_from_keys((0..16).map(|i| i as f64));
    let mut scratch = vec![0u64; 8];
    sort_by_cached_key_in::<u64x4, _, _>(&mut objs, &mut scratch, |o| ordered_key_f64(o.key));
}
