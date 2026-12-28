//! Index state of [`LaneFir`](super::LaneFir): its write position and the offsets of its
//! taps, doubled history and window, the integers its unchecked accesses trust. The file
//! is integer-only so a Creusot harness can include it; the contracts are
//! `cfg_attr(thermite_creusot, ..)` and vanish from every other build.

#[cfg(thermite_creusot)]
use creusot_std::{invariant::Invariant, prelude::*};
// The prelude's `Clone` derive (it emits a contract) over core's.
#[cfg(thermite_creusot)]
use creusot_std::prelude::Clone;

/// `len` taps per lane, then a doubled history of `2 len` rows (row `pos` and row `pos +
/// len` hold the same sample), all rows `lanes` elements: `3 len` rows in all.
#[derive(Debug, Clone, Copy)]
pub(super) struct LaneFirIndex {
    len: usize,
    /// The history row written next, below `len`.
    pos: usize,
}

#[cfg(thermite_creusot)]
impl Invariant for LaneFirIndex {
    #[logic]
    fn invariant(self) -> bool {
        pearlite! { 1 <= self.len@ && self.pos@ < self.len@ }
    }
}

#[cfg_attr(not(thermite_creusot), thermite::no_panic_all)]
impl LaneFirIndex {
    /// `len` taps (at least 1), at history row 0.
    #[inline(always)]
    pub(super) fn new(len: usize) -> Self {
        Self { len: len.max(1), pos: 0 }
    }

    /// Taps per lane, at least 1.
    #[inline(always)]
    pub(super) fn len(&self) -> usize {
        self.len
    }

    /// Moves to the next history row, wrapping at `len`.
    #[inline(always)]
    pub(super) fn advance(&mut self) {
        self.pos = if self.pos + 1 == self.len { 0 } else { self.pos + 1 };
    }

    /// Back to history row 0.
    #[inline(always)]
    pub(super) fn rewind(&mut self) {
        self.pos = 0;
    }

    /// Elements of memory for `lanes` lanes per row, saturating: an absurd size gets a
    /// length no buffer can hold, instead of a wrapped one that a too-small buffer
    /// satisfies.
    #[cfg_attr(thermite_creusot, ensures(3 * self.len@ * lanes@ <= usize::MAX@ ==> result@ == 3 * self.len@ * lanes@))]
    #[inline(always)]
    pub(super) fn buffer_len_for(&self, lanes: usize) -> usize {
        3usize.saturating_mul(self.len).saturating_mul(lanes)
    }

    /// Row `k` (below `len`) of the taps, or of the window from
    /// [`window`](Self::window): its `lanes` elements end inside the `len` rows.
    #[cfg_attr(thermite_creusot,
        requires(k@ < self.len@ && 3 * self.len@ * lanes@ <= usize::MAX@),
        ensures(result@ + lanes@ <= self.len@ * lanes@),
    )]
    #[inline(always)]
    pub(super) fn row(&self, lanes: usize, k: usize) -> usize {
        k * lanes
    }

    /// The newest sample's two history rows, `pos` and `pos + len`, from the start of the
    /// buffer: both rows end inside [`buffer_len_for`](Self::buffer_len_for) when that
    /// did not saturate.
    #[cfg_attr(thermite_creusot,
        requires(lanes@ >= 1 && 3 * self.len@ * lanes@ <= usize::MAX@),
        ensures(result.0@ + lanes@ <= 3 * self.len@ * lanes@),
        ensures(result.1@ + lanes@ <= 3 * self.len@ * lanes@),
    )]
    #[inline(always)]
    pub(super) fn newest(&self, lanes: usize) -> (usize, usize) {
        let row = self.len + self.pos;
        (row * lanes, (row + self.len) * lanes)
    }

    /// The window of the last `len` samples, oldest first, from the start of the buffer:
    /// its `len` rows end inside [`buffer_len_for`](Self::buffer_len_for) when that did
    /// not saturate.
    #[cfg_attr(thermite_creusot,
        requires(lanes@ >= 1 && 3 * self.len@ * lanes@ <= usize::MAX@),
        ensures(result@ + self.len@ * lanes@ <= 3 * self.len@ * lanes@),
    )]
    #[inline(always)]
    pub(super) fn window(&self, lanes: usize) -> usize {
        (self.len + self.pos + 1) * lanes
    }

    /// The history rows, from the start of the buffer to its end, `(len * lanes, 3 len *
    /// lanes)`.
    #[cfg_attr(thermite_creusot,
        requires(lanes@ >= 1 && 3 * self.len@ * lanes@ <= usize::MAX@),
        ensures(result.0@ == self.len@ * lanes@ && result.1@ == 3 * self.len@ * lanes@),
    )]
    #[inline(always)]
    pub(super) fn history(&self, lanes: usize) -> (usize, usize) {
        (self.len * lanes, 3 * self.len * lanes)
    }
}
