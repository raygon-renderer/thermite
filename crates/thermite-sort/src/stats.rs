//! Opt-in counters for the real sort, behind the `stats` feature.
//!
//! The counters live in the shipped recursion, so the counts describe the
//! algorithm that ships rather than a reimplementation of it.
//!
//! A structural counter is the _only_ trustworthy signal for pivot and partition
//! work, because most of these effects are smaller than the wall-clock noise
//! floor. So it has to measure the shipped code.
//!
//! # Cost
//!
//! Nothing without the feature: [`bump`] expands to nothing and no counter is
//! linked. With it, one relaxed atomic add per _partition_ (not per element),
//! which is far below the noise of what it measures.
//!
//! Not thread-safe in the sense of attributing counts to a caller, since they
//! are process-global. Sort one input at a time when reading them.

use core::sync::atomic::{AtomicUsize, Ordering};

/// Partitions performed (both the ordinary and the equal-run kernel).
pub static PARTITIONS: AtomicUsize = AtomicUsize::new(0);
/// Keys passed through a partition, summed. Divided by `n` this is the number
/// of full passes over the input, which is the headline cost of a quicksort.
pub static KEYS_PARTITIONED: AtomicUsize = AtomicUsize::new(0);
/// Ranges that reached the base-case network.
pub static BASE_CASES: AtomicUsize = AtomicUsize::new(0);
/// Keys sorted by the base-case network, summed.
pub static BASE_CASE_KEYS: AtomicUsize = AtomicUsize::new(0);
/// Ranges that exhausted the depth budget and fell back to heapsort. Any
/// nonzero value here means pivot selection is failing on this input.
pub static DEPTH_EXHAUSTED: AtomicUsize = AtomicUsize::new(0);
/// Partitions that took the `ancestor_pivot` equal-run path, which consumes a
/// whole run of duplicates in one pass.
pub static EQUAL_RUNS: AtomicUsize = AtomicUsize::new(0);
/// Splits that put everything on one side, a wasted pass.
pub static DEGENERATE: AtomicUsize = AtomicUsize::new(0);
/// Equal-run partitions whose harvest reported the remainder uniform, ending
/// the range without the two discovery passes (handoff 8r theory 1/2).
pub static UNIFORM_SKIPS: AtomicUsize = AtomicUsize::new(0);

/// Add to a counter. Compiles to nothing without the `stats` feature.
macro_rules! bump {
    ($counter:ident, $by:expr) => {
        #[cfg(feature = "stats")]
        {
            $crate::stats::$counter.fetch_add($by, core::sync::atomic::Ordering::Relaxed);
        }
    };
}

pub(crate) use bump;

/// Every counter, read together.
#[derive(Debug, Clone, Copy, Default)]
pub struct Snapshot {
    pub partitions: usize,
    pub keys_partitioned: usize,
    pub base_cases: usize,
    pub base_case_keys: usize,
    pub depth_exhausted: usize,
    pub equal_runs: usize,
    pub degenerate: usize,
    pub uniform_skips: usize,
}

/// Zero every counter. Call before the sort being measured.
pub fn reset() {
    for c in [
        &PARTITIONS,
        &KEYS_PARTITIONED,
        &BASE_CASES,
        &BASE_CASE_KEYS,
        &DEPTH_EXHAUSTED,
        &EQUAL_RUNS,
        &DEGENERATE,
        &UNIFORM_SKIPS,
    ] {
        c.store(0, Ordering::Relaxed);
    }
}

/// Read every counter.
pub fn snapshot() -> Snapshot {
    Snapshot {
        partitions: PARTITIONS.load(Ordering::Relaxed),
        keys_partitioned: KEYS_PARTITIONED.load(Ordering::Relaxed),
        base_cases: BASE_CASES.load(Ordering::Relaxed),
        base_case_keys: BASE_CASE_KEYS.load(Ordering::Relaxed),
        depth_exhausted: DEPTH_EXHAUSTED.load(Ordering::Relaxed),
        equal_runs: EQUAL_RUNS.load(Ordering::Relaxed),
        degenerate: DEGENERATE.load(Ordering::Relaxed),
        uniform_skips: UNIFORM_SKIPS.load(Ordering::Relaxed),
    }
}
