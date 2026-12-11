//! Cardinality sweep for the counting-sort crossover: few-unique 1M at
//! k distinct values, i32x8. Scratch probe for tuning `counting::K_PER_LANE`.

use std::time::Instant;

use thermite::backend::x86_v3::i32x8;
use thermite_sort::{Ascending, sort_by};

fn xorshift(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

fn main() {
    const N: usize = 1_000_000;
    for k in [2u64, 4, 8, 16, 24, 32, 64, 256] {
        let mut s = 0x9E3779B97F4A7C15u64;
        let data: Vec<i32> = (0..N).map(|_| (xorshift(&mut s) % k) as i32).collect();
        let mut best = f64::MAX;
        for _ in 0..9 {
            let mut a = data.clone();
            let t = Instant::now();
            sort_by::<i32x8, Ascending>(&mut a);
            best = best.min(t.elapsed().as_secs_f64());
            assert!(a.windows(2).all(|w| w[0] <= w[1]));
        }
        println!("k={k:<4} {:>7.1} M/s", N as f64 / best / 1e6);
    }
}
