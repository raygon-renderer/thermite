//! Structural counters for the **real** sort: partitions, passes over `n`,
//! depth exhaustions, equal-run shortcuts.
//!
//! `cargo run -p thermite-sort --release --features std,stats --example counts`
//!
//! # Why counters instead of a stopwatch
//!
//! Most pivot and partition effects are smaller than the wall-clock noise
//! floor. Pass counts are exactly reproducible, so they
//! resolve changes a timing run cannot see, and they say _why_ a timing moved
//! rather than only that it did.
//!
//! # Measure the shipped sort
//!
//! This calls [`sort_by`] and reads counters compiled into the shipped recursion
//! behind the `stats` feature. **Keep it that way.** If an experiment
//! needs a number this does not report, add a counter to `src/stats.rs` rather
//! than a second copy of the algorithm here.

use thermite::backend::x86_v3::i32x8;
use thermite_sort::{Ascending, sort_by, stats};

fn xorshift(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

fn report(label: &str, keys: &mut [i32]) {
    let n = keys.len();

    stats::reset();
    sort_by::<i32x8, Ascending>(keys);
    let s = stats::snapshot();
    let sorted_ok = keys.windows(2).all(|w| w[0] <= w[1]);

    let passes = s.keys_partitioned as f64 / n as f64;
    // A perfect halving bottoms out at log2(n / base_case) passes, the floor any
    // quicksort with this base case can reach.
    let floor = (n as f64 / 128.0).log2();

    println!("--- {label} (n = {n}) ---");
    println!(
        "  partitions={:<8} keys_partitioned={:<12} = {passes:.2} passes over n  ({:.2}x the {floor:.1}-pass floor)",
        s.partitions,
        s.keys_partitioned,
        passes / floor
    );
    println!(
        "  base_cases={:<8} base_case_keys={:<12} = {:.1}% of n, avg leaf {:.0}",
        s.base_cases,
        s.base_case_keys,
        100.0 * s.base_case_keys as f64 / n as f64,
        if s.base_cases == 0 {
            0.0
        } else {
            s.base_case_keys as f64 / s.base_cases as f64
        }
    );
    println!(
        "  equal_runs={:<8} degenerate={:<8} uniform_skips={:<4} depth_exhausted={:<8} sorted_ok={sorted_ok}",
        s.equal_runs, s.degenerate, s.uniform_skips, s.depth_exhausted
    );
    assert!(sorted_ok, "{label}: output is not sorted");
}

fn main() {
    const N: usize = 1_000_000;
    let mut s = 0x9E3779B97F4A7C15u64;

    let mut random: Vec<i32> = (0..N).map(|_| xorshift(&mut s) as i32).collect();
    report("random", &mut random);

    // Exercises the `ancestor_pivot` equal-run path, which is what keeps
    // k-distinct input at O(n * k) instead of letting it degrade.
    let mut few: Vec<i32> = (0..N).map(|_| (xorshift(&mut s) % 16) as i32).collect();
    report("few-unique (16 values)", &mut few);

    // Entry run detection should catch these outright, so expect zero partitions.
    let mut sorted: Vec<i32> = (0..N as i32).collect();
    report("sorted", &mut sorted);

    let mut rev: Vec<i32> = (0..N as i32).rev().collect();
    report("reverse sorted", &mut rev);

    // Defeats entry run detection and then has to be partitioned for real. This
    // is where section 8c's block-scrambling hazard lives, so watch
    // `depth_exhausted` here above all.
    let mut nearly: Vec<i32> = (0..N as i32).collect();
    nearly[N - 1] = 0;
    report("sorted with one late violation", &mut nearly);

    // Organ pipe: up then down. Bitonic, and adversarial for median-of-three.
    let mut pipe: Vec<i32> = (0..N).map(|i| if i < N / 2 { i } else { N - i } as i32).collect();
    report("organ pipe", &mut pipe);
}
