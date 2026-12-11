//! Rough throughput comparison against `slice::sort_unstable`.
//!
//! Deliberately crude: best-of-N wall clock with no warmup control, good for
//! an order-of-magnitude check and nothing finer. Treat anything under ~15% as
//! noise and settle it with criterion or llvm-mca instead.

use std::time::Instant;

use thermite::backend::x86_v3::i32x8;
use thermite_sort::{Ascending, sort_by};

fn xorshift(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

fn bench(name: &str, len: usize, mut make: impl FnMut(&mut u64) -> i32) {
    const ROUNDS: usize = 9;
    let mut s = 0x9E3779B97F4A7C15u64;
    let data: Vec<i32> = (0..len).map(|_| make(&mut s)).collect();

    let mut best_vq = f64::MAX;
    let mut best_std = f64::MAX;

    for _ in 0..ROUNDS {
        let mut a = data.clone();
        let t = Instant::now();
        sort_by::<i32x8, Ascending>(&mut a);
        best_vq = best_vq.min(t.elapsed().as_secs_f64());

        let mut b = data.clone();
        let t = Instant::now();
        b.sort_unstable();
        best_std = best_std.min(t.elapsed().as_secs_f64());

        assert_eq!(a, b, "{name}: disagreement with std at len {len}");
    }

    let mps = |secs: f64| (len as f64) / secs / 1e6;
    println!(
        "{name:<14} n={len:<9} thermite {:>8.1} M/s   std {:>8.1} M/s   {:>5.2}x",
        mps(best_vq),
        mps(best_std),
        best_std / best_vq
    );
}

fn main() {
    println!("i32, AVX2 (i32x8). Best of 9. Rough signal only.\n");
    for &len in &[1_000usize, 10_000, 100_000, 1_000_000, 10_000_000] {
        bench("uniform", len, |s| xorshift(s) as i32);
    }
    println!();
    for &len in &[100_000usize, 1_000_000] {
        bench("few-unique", len, |s| (xorshift(s) % 32) as i32);

        // Ordered input: finishes in the entry scan, without partitioning.
        let mut i = 0i32;
        bench("sorted", len, move |_| {
            i += 1;
            i
        });

        // Reverse-ordered: the entry scan detects it and reverses in place, so
        // this should land close to `sorted` rather than near the worst case.
        let mut i = len as i32;
        bench("reverse-sorted", len, move |_| {
            i -= 1;
            i
        });

        // Almost sorted: ascending with ~1% of positions replaced by a random
        // value. Deliberately the case both run detectors _fail_ on (one early
        // violation is enough), so it measures the full recursion on input that
        // is nearly ordered. This is where a scan that sorts as it goes
        // (pdqsort's partial insertion sort) would pay and pure detection does
        // not, so it is the case to watch if that trade is ever revisited.
        let mut i = 0i32;
        bench("almost-sorted", len, move |s| {
            i += 1;
            if xorshift(s).is_multiple_of(100) {
                (xorshift(s) % len as u64) as i32
            } else {
                i
            }
        });
    }
}
