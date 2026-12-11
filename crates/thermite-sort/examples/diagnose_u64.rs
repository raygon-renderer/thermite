//! Stage breakdown for the u64 slice sort, mirroring `diagnose` (i32): one
//! partition pass, the base case, the full sort, to attribute the
//! deficit against vqsort's u64 path.

use std::time::Instant;

use thermite::backend::x86_v3::u64x4;
use thermite::prelude::*;
use thermite_sort::base::base_case;
use thermite_sort::partition::partition;
use thermite_sort::{Ascending, sort_by};

fn xorshift(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

fn best<F: FnMut()>(rounds: usize, mut f: F) -> f64 {
    let mut b = f64::MAX;
    for _ in 0..rounds {
        let t = Instant::now();
        f();
        b = b.min(t.elapsed().as_secs_f64());
    }
    b
}

fn main() {
    const N: usize = 1_000_000;
    let mut s = 0x9E3779B97F4A7C15u64;

    let random: Vec<u64> = (0..N).map(|_| xorshift(&mut s)).collect();
    let sorted: Vec<u64> = (0..N as u64).collect();

    println!("=== one partition call over {N} u64 (pivot = median) ===");
    for (name, data, pivot) in [("random", &random, u64::MAX / 2), ("sorted", &sorted, N as u64 / 2)] {
        let t = best(9, || {
            let mut v = data.clone();
            std::hint::black_box(partition::<u64x4, Ascending>(&mut v, u64x4::splat(pivot)));
        });
        let clone_only = best(9, || {
            std::hint::black_box(data.clone());
        });
        println!(
            "  {name:<8} {:>7.2} ms partition -> {:>6.0} M/s",
            (t - clone_only) * 1e3,
            N as f64 / (t - clone_only) / 1e6
        );
    }

    let leaf = 16 * 4; // MAX_CHUNKS * LANES
    println!("\n=== base_case: {} leaves of {leaf} ===", N / leaf);
    for (name, data) in [("random", &random), ("sorted", &sorted)] {
        let t = best(9, || {
            let mut v = data.clone();
            for chunk in v.chunks_mut(leaf) {
                base_case::<u64x4, Ascending>(chunk);
            }
            std::hint::black_box(&v);
        });
        let clone_only = best(9, || {
            std::hint::black_box(data.clone());
        });
        println!(
            "  {name:<8} {:>7.2} ms base cases -> {:>6.0} M/s",
            (t - clone_only) * 1e3,
            N as f64 / (t - clone_only) / 1e6
        );
    }

    println!("\n=== full sort ===");
    for (name, data) in [("random", &random), ("sorted", &sorted)] {
        let t = best(9, || {
            let mut v = data.clone();
            sort_by::<u64x4, Ascending>(&mut v);
            std::hint::black_box(&v);
        });
        let clone_only = best(9, || {
            std::hint::black_box(data.clone());
        });
        println!(
            "  {name:<8} {:>7.2} ms sort -> {:>6.0} M/s",
            (t - clone_only) * 1e3,
            N as f64 / (t - clone_only) / 1e6
        );
    }

    // Implied pass arithmetic: partition share of the random sort at the
    // measured per-pass rate.
    println!("\nfloor passes = log2({N}/{leaf}) = {:.2}", ((N / leaf) as f64).log2());
}
