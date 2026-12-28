//! Index state of the Hadamard networks' line rings: where each sits in the shared
//! buffer, its row mask, and the 32-bit gather values built from them, the integers
//! [`HadamardFdn`](super::hadamard::HadamardFdn)'s unchecked stores and gathers trust.
//! The file is integer-only so a Creusot harness can include it; the contracts are
//! `cfg_attr(thermite_creusot, ..)` and vanish from every other build.

#[cfg(thermite_creusot)]
use creusot_std::{invariant::Invariant, prelude::*};
// The prelude's `Clone` derive (it emits a contract) over core's.
#[cfg(thermite_creusot)]
use creusot_std::prelude::Clone;

/// The most elements the rows up to a network's end hold, `2^31 - 1`: every element
/// index fits a 32-bit gather index read as signed.
const MAX_ELEMENTS: usize = 2_147_483_647;

/// `rows` rows (a power of two) of `n` elements (one per line) from row `base` of a
/// shared buffer, all below 2^31 elements.
#[derive(Debug, Clone, Copy)]
pub(super) struct Lines {
    base: usize,
    rows: usize,
    n: usize,
}

#[cfg(thermite_creusot)]
impl Invariant for Lines {
    #[logic]
    fn invariant(self) -> bool {
        pearlite! {
            1 <= self.n@ && self.rows != 0usize && self.rows & (self.rows - 1usize) == 0usize
                && (self.base@ + self.rows@) * self.n@ <= MAX_ELEMENTS@
        }
    }
}

#[cfg_attr(not(thermite_creusot), thermite::no_panic_all)]
impl Lines {
    /// A ring of at least `min_rows` rows (rounded up to a power of two) for `n` lines
    /// (at least 1) from row `base`; or `None` when its end would reach 2^31 elements.
    #[inline(always)]
    pub(super) fn new(n: usize, min_rows: usize, base: usize) -> Option<Self> {
        let Some(rows) = min_rows.checked_next_power_of_two() else {
            return None;
        };
        let Some(end) = rows.checked_add(base) else {
            return None;
        };
        let Some(elements) = end.checked_mul(n) else {
            return None;
        };
        if n == 0 || elements > MAX_ELEMENTS {
            return None;
        }
        Some(Self { base, rows, n })
    }

    /// Rows after the base row, a power of two.
    #[inline(always)]
    pub(super) fn rows(&self) -> usize {
        self.rows
    }

    /// The first row.
    #[inline(always)]
    pub(super) fn base(&self) -> usize {
        self.base
    }

    /// Elements of buffer up to the ring's end, `(base + rows) * n`, below 2^31.
    #[cfg_attr(thermite_creusot, ensures(result@ == (self.base@ + self.rows@) * self.n@ && result@ <= MAX_ELEMENTS@))]
    #[inline(always)]
    pub(super) fn end(&self) -> usize {
        (self.base + self.rows) * self.n
    }

    /// Counter `i` masked to a row of the ring.
    #[cfg_attr(thermite_creusot, bitwise_proof, ensures(result < self.rows))]
    #[inline(always)]
    fn masked(&self, i: usize) -> usize {
        i & (self.rows - 1)
    }

    /// First element of the row counter `i` falls on: its `n` elements end inside
    /// [`end`](Self::end).
    #[cfg_attr(thermite_creusot, ensures(result@ + self.n@ <= (self.base@ + self.rows@) * self.n@))]
    #[inline(always)]
    pub(super) fn row(&self, i: usize) -> usize {
        let r = self.masked(i);
        // Hint: row `r` ends inside the ring.
        #[cfg(thermite_creusot)]
        proof_assert!((self.base@ + r@) * self.n@ + self.n@ <= (self.base@ + self.rows@) * self.n@);
        (self.base + r) * self.n
    }

    /// `(base, row mask, n)` as 32-bit lane values, exact: the 2^31 bound is what makes
    /// these casts lossless.
    #[cfg_attr(thermite_creusot,
        ensures(result.0@ == self.base@ && result.1@ == self.rows@ - 1 && result.2@ == self.n@),
    )]
    #[inline(always)]
    pub(super) fn u32s(&self) -> (u32, u32, u32) {
        // Hint: each factor is below the bound.
        #[cfg(thermite_creusot)]
        proof_assert!(self.base@ <= MAX_ELEMENTS@ && self.rows@ <= MAX_ELEMENTS@ && self.n@ <= MAX_ELEMENTS@);
        (self.base as u32, (self.rows - 1) as u32, self.n as u32)
    }
}
