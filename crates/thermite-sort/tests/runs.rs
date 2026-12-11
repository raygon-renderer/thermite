//! Run detection. The two predicates are deliberately asymmetric (`is_ordered`
//! admits ties, `is_reverse_ordered` does not), so they get separate coverage.

use thermite::prelude::*;
use thermite_sort::runs::{is_ordered, is_reverse_ordered};
use thermite_sort::{Ascending, Descending};

mod harness;

/// The bodies, generic over the vector the predicates scan with. Stamped per
/// backend below. The widths differ, so the vector loop and its ragged tail
/// land at different lengths on each.
mod imp {
    use super::*;

    /// Every length around the vector boundary, so the tail loop is exercised as
    /// well as the vector loop, and so a violation is tested at every position.
    pub fn detects_a_violation_at_every_position<V: NumericVector<Element = i32>>() {
        for len in 2..80usize {
            let base: Vec<i32> = (0..len as i32).collect();
            assert!(is_ordered::<V, Ascending>(&base), "ascending len={len}");

            for bad in 0..len - 1 {
                let mut v = base.clone();
                v.swap(bad, bad + 1);
                assert!(
                    !is_ordered::<V, Ascending>(&v),
                    "len={len}: swapping {bad},{} must break ordering",
                    bad + 1
                );
            }
        }
    }

    pub fn ties_are_ordered_but_not_reverse_ordered<V: NumericVector<Element = i32>>() {
        for len in 2..40usize {
            let flat = vec![5i32; len];
            assert!(is_ordered::<V, Ascending>(&flat), "all-equal len={len} is ordered");
            assert!(
                !is_reverse_ordered::<V, Ascending>(&flat),
                "all-equal len={len} must NOT count as a descending run - reversing it \
             is pointless and would hide that is_ordered already claimed it"
            );
        }
    }

    pub fn descending_runs<V: NumericVector<Element = i32>>() {
        for len in 2..80usize {
            let desc: Vec<i32> = (0..len as i32).rev().collect();
            assert!(is_reverse_ordered::<V, Ascending>(&desc), "len={len}");
            assert!(!is_ordered::<V, Ascending>(&desc), "len={len}");

            // One tie anywhere breaks a strict descending run.
            if len > 2 {
                let mut with_tie = desc.clone();
                with_tie[len / 2] = with_tie[len / 2 - 1];
                assert!(!is_reverse_ordered::<V, Ascending>(&with_tie), "len={len} with a tie");
            }
        }
    }

    /// Under `Descending` the two predicates swap roles.
    pub fn descending_order_inverts_both<V: NumericVector<Element = i32>>() {
        let asc: Vec<i32> = (0..50).collect();
        let desc: Vec<i32> = (0..50).rev().collect();

        assert!(is_ordered::<V, Descending>(&desc));
        assert!(!is_ordered::<V, Descending>(&asc));
        assert!(is_reverse_ordered::<V, Descending>(&asc));
        assert!(!is_reverse_ordered::<V, Descending>(&desc));
    }

    /// Degenerate lengths must not read out of bounds.
    pub fn short_slices<V: NumericVector<Element = i32>>() {
        for len in 0..2usize {
            let v = vec![1i32; len];
            assert!(is_ordered::<V, Ascending>(&v));
            assert!(is_reverse_ordered::<V, Ascending>(&v));
        }
    }
}

/// AVX2, the width the sort actually runs at on this host.
mod x86_v3 {
    type V = thermite::backend::x86_v3::i32x8;

    #[test]
    fn detects_a_violation_at_every_position() {
        crate::imp::detects_a_violation_at_every_position::<V>();
    }

    #[test]
    fn ties_are_ordered_but_not_reverse_ordered() {
        crate::imp::ties_are_ordered_but_not_reverse_ordered::<V>();
    }

    #[test]
    fn descending_runs() {
        crate::imp::descending_runs::<V>();
    }

    #[test]
    fn descending_order_inverts_both() {
        crate::imp::descending_order_inverts_both::<V>();
    }

    #[test]
    fn short_slices() {
        crate::imp::short_slices::<V>();
    }
}

/// AVX-512 at zmm width. The scan compares under an opmask and reduces through
/// `kortest` rather than `vpmovmskb`, and 16 lanes moves every vector/tail
/// boundary the lengths above sweep across.
#[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "avx512-tier1"))]
mod x86_v4 {
    type V = thermite::backend::x86_v4::i32x16;

    #[test]
    fn detects_a_violation_at_every_position() {
        crate::harness::run::<V>(crate::imp::detects_a_violation_at_every_position::<V>);
    }

    #[test]
    fn ties_are_ordered_but_not_reverse_ordered() {
        crate::harness::run::<V>(crate::imp::ties_are_ordered_but_not_reverse_ordered::<V>);
    }

    #[test]
    fn descending_runs() {
        crate::harness::run::<V>(crate::imp::descending_runs::<V>);
    }

    #[test]
    fn descending_order_inverts_both() {
        crate::harness::run::<V>(crate::imp::descending_order_inverts_both::<V>);
    }

    #[test]
    fn short_slices() {
        crate::harness::run::<V>(crate::imp::short_slices::<V>);
    }
}
