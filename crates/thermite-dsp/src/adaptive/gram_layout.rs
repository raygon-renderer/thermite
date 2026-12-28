//! Layout of the multichannel adaptive filter's per-bin `ch x ch` complex matrices, the
//! integers its Gauss-Jordan inversion's unchecked accesses trust. The file is
//! integer-only so a Creusot harness can include it; the contracts are
//! `cfg_attr(thermite_creusot, ..)` and vanish from every other build.

#[cfg(thermite_creusot)]
use creusot_std::{invariant::Invariant, prelude::*};
// The prelude's `Clone` derive (it emits a contract) over core's.
#[cfg(thermite_creusot)]
use creusot_std::prelude::Clone;

/// `ch * ch` entries, row-major, each `[re; bins][im; bins]`, with the total computed
/// without wrapping.
#[derive(Debug, Clone, Copy)]
pub(super) struct GramLayout {
    ch: usize,
    bins: usize,
    /// `ch * ch`.
    entries: usize,
    /// `2 * bins`, one entry.
    spectrum: usize,
    /// `entries * spectrum`.
    total: usize,
}

#[cfg(thermite_creusot)]
impl Invariant for GramLayout {
    #[logic]
    fn invariant(self) -> bool {
        pearlite! {
            self.entries@ == self.ch@ * self.ch@ && self.spectrum@ == 2 * self.bins@
                && self.total@ == self.entries@ * self.spectrum@
        }
    }
}

#[cfg_attr(not(thermite_creusot), thermite::no_panic_all)]
impl GramLayout {
    /// The layout, or `None` when its size does not fit in `usize`.
    #[inline(always)]
    pub(super) fn new(ch: usize, bins: usize) -> Option<Self> {
        let Some(entries) = ch.checked_mul(ch) else {
            return None;
        };
        let Some(spectrum) = bins.checked_mul(2) else {
            return None;
        };
        let Some(total) = entries.checked_mul(spectrum) else {
            return None;
        };
        Some(Self { ch, bins, entries, spectrum, total })
    }

    /// Elements in all entries.
    #[cfg_attr(thermite_creusot, ensures(result@ == self.ch@ * self.ch@ * (2 * self.bins@)))]
    #[inline(always)]
    pub(super) fn total(&self) -> usize {
        self.total
    }

    /// Entries, `ch * ch`.
    #[cfg_attr(thermite_creusot, ensures(result@ == self.ch@ * self.ch@))]
    #[inline(always)]
    pub(super) fn entries(&self) -> usize {
        self.entries
    }

    /// Entry `(p, q)` (both below `ch`): below [`entries`](Self::entries).
    #[cfg_attr(thermite_creusot,
        requires(p@ < self.ch@ && q@ < self.ch@),
        ensures(result@ < self.ch@ * self.ch@),
    )]
    #[inline(always)]
    pub(super) fn entry(&self, p: usize, q: usize) -> usize {
        // Hint: row `p` ends inside the matrix.
        #[cfg(thermite_creusot)]
        proof_assert!(p@ * self.ch@ + self.ch@ <= self.ch@ * self.ch@);
        p * self.ch + q
    }

    /// Real and imaginary offsets of bin `j` of entry `e` (below
    /// [`entries`](Self::entries)): `width` elements from each end inside the
    /// [`total`](Self::total) when `j + width <= bins`.
    #[cfg_attr(thermite_creusot,
        requires(e@ < self.ch@ * self.ch@ && j@ + width@ <= self.bins@),
        ensures(result.0@ + width@ <= self.total@ && result.1@ + width@ <= self.total@),
    )]
    #[inline(always)]
    pub(super) fn at(&self, e: usize, j: usize, width: usize) -> (usize, usize) {
        // Hint: entry `e` ends inside the matrix.
        #[cfg(thermite_creusot)]
        proof_assert!(e@ * self.spectrum@ + self.spectrum@ <= self.total@);
        debug_assert!(width <= self.bins);
        // `e * spectrum`, not `e * 2 * bins`: with no bins the latter can overflow.
        let re = e * self.spectrum + j;
        (re, re + self.bins)
    }
}
