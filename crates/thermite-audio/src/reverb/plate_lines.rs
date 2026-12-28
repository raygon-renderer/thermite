//! Index state of the plate reverb's delay lines: where each sits in the shared buffer
//! and its write position, the integers the plate's unchecked accesses trust. The file
//! is integer-only so a Creusot harness can include it; the contracts are
//! `cfg_attr(thermite_creusot, ..)` and vanish from every other build.

#[cfg(thermite_creusot)]
use creusot_std::{invariant::Invariant, prelude::*};
// The prelude's `Clone` derive (it emits a contract) over core's.
#[cfg(thermite_creusot)]
use creusot_std::prelude::Clone;

/// A fixed delay ring of `len` rows (at least 1) from row `base` of the shared buffer.
#[derive(Debug, Clone, Copy)]
pub(super) struct Line {
    base: usize,
    len: usize,
    /// The row written next, below `len`.
    i: usize,
}

#[cfg(thermite_creusot)]
impl Invariant for Line {
    #[logic]
    fn invariant(self) -> bool {
        pearlite! { 1 <= self.len@ && self.i@ < self.len@ }
    }
}

#[cfg_attr(not(thermite_creusot), thermite::no_panic_all)]
impl Line {
    /// Rows, at least 1.
    #[inline(always)]
    pub(super) fn len(&self) -> usize {
        self.len
    }

    /// The row written next, below [`len`](Self::len).
    #[cfg_attr(thermite_creusot, ensures(result@ < self.len@))]
    #[inline(always)]
    pub(super) fn position(&self) -> usize {
        self.i
    }

    /// Moves to the next row, wrapping at [`len`](Self::len).
    #[inline(always)]
    pub(super) fn step(&mut self) {
        self.i += 1;
        if self.i >= self.len {
            self.i = 0;
        }
    }

    /// Back to row 0.
    #[inline(always)]
    pub(super) fn rewind(&mut self) {
        self.i = 0;
    }

    /// Element offset of ring row `row` (below [`len`](Self::len)) for `lanes` lanes
    /// per row: its `lanes` elements end inside the `(base + len) * lanes` that hold
    /// this line, when that does not overflow.
    #[cfg_attr(thermite_creusot,
        requires(row@ < self.len@ && lanes@ >= 1),
        requires((self.base@ + self.len@) * lanes@ <= usize::MAX@),
        ensures(result@ + lanes@ <= (self.base@ + self.len@) * lanes@),
    )]
    #[inline(always)]
    pub(super) fn row_offset(&self, lanes: usize, row: usize) -> usize {
        (self.base + row) * lanes
    }
}

/// Lays lines end to end from row 0. Sizes saturate: absurd lengths give a total no
/// buffer can hold, never a wrapped one.
pub(super) struct LineAlloc {
    next: usize,
}

#[cfg_attr(not(thermite_creusot), thermite::no_panic_all)]
impl LineAlloc {
    /// Nothing laid out yet.
    #[inline(always)]
    pub(super) fn new() -> Self {
        Self { next: 0 }
    }

    /// The next line, `len` rows (at least 1) after the previous ones: it ends at the new
    /// total, which never decreases.
    #[cfg_attr(thermite_creusot,
        ensures(result.base == self.next),
        ensures(self.next@ <= (^self).next@),
        ensures(self.next@ + result.len@ <= usize::MAX@ ==> (^self).next@ == result.base@ + result.len@),
    )]
    #[inline(always)]
    pub(super) fn line(&mut self, len: usize) -> Line {
        let l = Line {
            base: self.next,
            len: len.max(1),
            i: 0,
        };
        self.next = self.next.saturating_add(l.len);
        l
    }

    /// Rows laid out so far: every line ends at or before it.
    #[cfg_attr(thermite_creusot, ensures(result == self.next))]
    #[inline(always)]
    pub(super) fn rows(&self) -> usize {
        self.next
    }
}
