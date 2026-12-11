//! Stage breakdown for the slice sort: times one partition call, the base-case
//! network and the whole sort separately, on random and on sorted input.
//!
//! Useful for attributing a change to a stage rather than guessing from the
//! end-to-end number, which the partition dominates.

use std::time::Instant;

use thermite::backend::x86_v3::i32x8;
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

    let random: Vec<i32> = (0..N).map(|_| xorshift(&mut s) as i32).collect();
    let sorted: Vec<i32> = (0..N as i32).collect();

    println!("=== one partition call over {N} elements (pivot = true median) ===");
    for (name, data, pivot) in [("random", &random, 0i32), ("sorted", &sorted, N as i32 / 2)] {
        let t = best(9, || {
            let mut v = data.clone();
            std::hint::black_box(partition::<i32x8, Ascending>(&mut v, i32x8::splat(pivot)));
        });
        // Subtract the clone cost so we time the partition, not the memcpy.
        let clone_only = best(9, || {
            std::hint::black_box(data.clone());
        });
        println!(
            "  {name:<8} {:>7.2} ms total, {:>7.2} ms clone, {:>7.2} ms partition -> {:>6.0} M/s",
            t * 1e3,
            clone_only * 1e3,
            (t - clone_only) * 1e3,
            N as f64 / (t - clone_only) / 1e6
        );
    }

    println!("\n=== base_case: {} leaves of 128 ===", N / 128);
    for (name, data) in [("random", &random), ("sorted", &sorted)] {
        let t = best(9, || {
            let mut v = data.clone();
            for chunk in v.chunks_mut(128) {
                base_case::<i32x8, Ascending>(chunk);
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

    println!("\n=== full sort, for reference ===");
    for (name, data) in [("random", &random), ("sorted", &sorted)] {
        let t = best(9, || {
            let mut v = data.clone();
            sort_by::<i32x8, Ascending>(&mut v);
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
}
