//! Rough throughput for the key-value sort, against sorting zipped tuples
//! with `slice::sort_unstable` as the scalar reference.
//!
//! Same caveats as `bench`: best-of-N wall clock, treat anything under ~15%
//! as noise. The rows line up with `bench-hwy/bench_hwy_kv.cc`:
//!
//! - `u64-plain` <-> Highway's plain `VQSort(uint64_t*)` (payload-free
//!   baseline, so the KV columns show what carrying a payload costs).
//! - `k32v32-packed` <-> Highway's `K32V32`: identical u64 bit patterns
//!   (key high 32, index low 32), thermite sorting them as plain u64.
//! - `k64v64` <-> Highway's `K64V64`: u64 key + u64 payload. Highway moves
//!   interleaved 128-bit blocks, thermite two separate slices.

use std::time::Instant;

use thermite::backend::x86_v3::{u32x4, u64x4};
use thermite_sort::{Ascending, sort_by, sort_kv_by};

fn xorshift(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

fn bench(name: &str, len: usize, mut make: impl FnMut(&mut u64) -> u64) {
    const ROUNDS: usize = 9;
    let mut s = 0x9E3779B97F4A7C15u64;
    let keys: Vec<u64> = (0..len).map(|_| make(&mut s)).collect();
    let idx: Vec<u32> = (0..len as u32).collect();
    let idx64: Vec<u64> = (0..len as u64).collect();

    let mut best_plain = f64::MAX;
    let mut best_v32 = f64::MAX;
    let mut best_v64 = f64::MAX;
    let mut best_std = f64::MAX;

    for _ in 0..ROUNDS {
        let mut p = keys.clone();
        let t = Instant::now();
        sort_by::<u64x4, Ascending>(&mut p);
        best_plain = best_plain.min(t.elapsed().as_secs_f64());

        let (mut k, mut v) = (keys.clone(), idx.clone());
        let t = Instant::now();
        sort_kv_by::<u64x4, u32x4, Ascending>(&mut k, &mut v);
        best_v32 = best_v32.min(t.elapsed().as_secs_f64());

        let (mut k64, mut v64) = (keys.clone(), idx64.clone());
        let t = Instant::now();
        sort_kv_by::<u64x4, u64x4, Ascending>(&mut k64, &mut v64);
        best_v64 = best_v64.min(t.elapsed().as_secs_f64());

        let mut pairs: Vec<(u64, u32)> = keys.iter().copied().zip(idx.iter().copied()).collect();
        let t = Instant::now();
        pairs.sort_unstable();
        best_std = best_std.min(t.elapsed().as_secs_f64());

        // Cross-check (multiset + key order).
        assert!(k.windows(2).all(|w| w[0] <= w[1]), "{name}: misordered");
        let mut got: Vec<(u64, u32)> = k.into_iter().zip(v).collect();
        got.sort_unstable();
        assert_eq!(got, pairs, "{name}: disagreement at len {len}");
        assert!(k64.windows(2).all(|w| w[0] <= w[1]), "{name}: k64v64 misordered");
        assert_eq!(p, pairs.iter().map(|&(k, _)| k).collect::<Vec<_>>(), "{name}: plain");
    }

    let mps = |secs: f64| (len as f64) / secs / 1e6;
    println!(
        "{name:<14} n={len:<9} u64-plain {:>7.1}   k64v32 {:>7.1}   k64v64 {:>7.1}   std-tuples {:>7.1} M/s",
        mps(best_plain),
        mps(best_v32),
        mps(best_v64),
        mps(best_std),
    );
}

/// The K32V32 packing idiom: key in the high 32 bits, index in the low 32,
/// sorted as plain u64. Bit-identical input to Highway's `K32V32` rows.
fn bench_packed(name: &str, len: usize, modulus: u64) {
    const ROUNDS: usize = 9;
    let mut s = 0x9E3779B97F4A7C15u64;
    let data: Vec<u64> = (0..len)
        .map(|i| {
            let key = if modulus != 0 {
                xorshift(&mut s) % modulus
            } else {
                xorshift(&mut s)
            };
            ((key as u32 as u64) << 32) | i as u64
        })
        .collect();

    let mut best = f64::MAX;
    let mut want = data.clone();
    want.sort_unstable();
    for _ in 0..ROUNDS {
        let mut a = data.clone();
        let t = Instant::now();
        sort_by::<u64x4, Ascending>(&mut a);
        best = best.min(t.elapsed().as_secs_f64());
        assert_eq!(a, want, "{name}: packed disagreement at len {len}");
    }

    println!("{name:<20} n={len:<9} {:>7.1} M/s", (len as f64) / best / 1e6);
}

fn main() {
    println!("u64 keys + payload, AVX2 (u64x4). Best of 9. Rough signal only.\n");
    for &len in &[10_000usize, 100_000, 1_000_000, 10_000_000] {
        bench("uniform", len, xorshift);
    }
    println!();
    let len = 1_000_000usize;
    bench("few-unique", len, |s| xorshift(s) % 32);

    let mut i = 0u64;
    bench("sorted", len, move |_| {
        i += 1;
        i
    });

    let mut i = len as u64;
    bench("reverse-sorted", len, move |_| {
        i -= 1;
        i
    });

    println!();
    for &len in &[10_000usize, 100_000, 1_000_000, 10_000_000] {
        bench_packed("k32v32-packed", len, 0);
    }
    bench_packed("k32v32-packed few", 1_000_000, 32);
}
