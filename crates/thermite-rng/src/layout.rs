//! Integer layout and buffer cursors for `thermite-rng`: `ChaCha::fill`'s batch
//! and staging bounds (`store_interleaved` safety) and `BufCursor<N>` for the
//! fixed-size buffered generators (`ChaChaRng`, `Philox4x32Rng`).
//!
//! This file is integer-only so a Creusot harness can include it; the contracts sit
//! behind `cfg_attr(thermite_creusot, ..)` and vanish from every other build.

#[cfg(thermite_creusot)]
use creusot_std::{invariant::Invariant, prelude::*};
#[cfg(thermite_creusot)]
use creusot_std::prelude::Clone;

/// Words per ChaCha block.
pub const BLOCK_WORDS: usize = 16;

/// Largest lane count `ChaCha::fill` stages a partial batch for.
pub(crate) const MAX_LANES: usize = 64;

/// Words in `ChaCha::fill`'s stack staging buffer (`BLOCK_WORDS * MAX_LANES`).
pub(crate) const STAGED_WORDS: usize = BLOCK_WORDS * MAX_LANES;

/// Batch size in words for `ChaCha::fill`: `BLOCK_WORDS * lanes`, non-zero and
/// bounded by `STAGED_WORDS` so both `chunks_exact_mut(batch)` and the staging
/// buffer stay in bounds.
#[cfg_attr(thermite_creusot,
    requires(1 <= lanes@ && lanes@ <= MAX_LANES@),
    ensures(result@ == BLOCK_WORDS@ * lanes@ && 1 <= result@ && result@ <= STAGED_WORDS@),
)]
#[inline(always)]
#[cfg_attr(not(thermite_creusot), thermite::no_panic)]
pub(crate) const fn fill_batch(lanes: usize) -> usize {
    BLOCK_WORDS * lanes
}

/// Number of `BLOCK_WORDS`-word blocks touched by a non-empty `ChaCha::fill`
/// remainder (`1 <= tail_len < BLOCK_WORDS * lanes`).
#[cfg_attr(thermite_creusot,
    requires(1 <= lanes@ && lanes@ <= MAX_LANES@),
    requires(1 <= tail_len@ && tail_len@ < BLOCK_WORDS@ * lanes@),
    ensures(1 <= result@ && result@ <= lanes@),
    ensures(result@ * BLOCK_WORDS@ >= tail_len@ && (result@ - 1) * BLOCK_WORDS@ < tail_len@),
)]
#[inline(always)]
#[cfg_attr(not(thermite_creusot), thermite::no_panic)]
pub(crate) const fn tail_blocks(tail_len: usize, lanes: usize) -> u64 {
    let _ = lanes;
    ((tail_len + BLOCK_WORDS - 1) / BLOCK_WORDS) as u64
}

/// Cursor over a fixed `N`-word buffered generator batch (`ChaChaRng`, `Philox4x32Rng`).
///
/// Private field keeps `next <= N` across every method, so once `is_empty()` is false
/// (or right after `rewind()`), `take()` returns an index strictly below `N`.
#[derive(Debug, Clone, Copy)]
#[repr(transparent)]
pub(crate) struct BufCursor<const N: usize> {
    next: usize,
}

#[cfg(thermite_creusot)]
impl<const N: usize> Invariant for BufCursor<N> {
    #[logic]
    fn invariant(self) -> bool {
        pearlite! { N@ >= 1 && self.next@ <= N@ }
    }
}

#[cfg_attr(not(thermite_creusot), thermite::no_panic_all)]
impl<const N: usize> BufCursor<N> {
    /// Logical cursor position for caller contracts.
    #[cfg(thermite_creusot)]
    #[logic]
    pub(crate) fn pos(self) -> Int {
        pearlite! { self.next@ }
    }

    /// An exhausted cursor; the next draw will refill.
    #[cfg_attr(thermite_creusot,
        requires(N@ >= 1),
        ensures(result.pos() == N@),
    )]
    #[inline(always)]
    pub(crate) const fn empty() -> Self {
        Self { next: N }
    }

    /// Marks the buffer exhausted so the next draw refills.
    #[cfg_attr(thermite_creusot, ensures((^self).pos() == N@))]
    #[inline(always)]
    pub(crate) fn reset(&mut self) {
        self.next = N;
    }

    /// Whether the buffer has no unread words left.
    #[cfg_attr(thermite_creusot, ensures(result == (self.pos() == N@)))]
    #[inline(always)]
    pub(crate) fn is_empty(&self) -> bool {
        // `>=` rather than `==`: lets LLVM see `self.next < N` on the else branch
        // with no bounds check.
        self.next >= N
    }

    /// Rewinds to word 0 after refilling the buffer.
    #[cfg_attr(thermite_creusot, ensures((^self).pos() == 0))]
    #[inline(always)]
    pub(crate) fn rewind(&mut self) {
        self.next = 0;
    }

    /// Returns the next unread slot (`< N`) and advances the cursor.
    #[cfg_attr(thermite_creusot,
        requires(self.pos() < N@),
        ensures(result@ < N@ && (^self).pos() == self.pos() + 1),
    )]
    #[inline(always)]
    pub(crate) fn take(&mut self) -> usize {
        let idx = self.next;
        self.next += 1;
        idx
    }
}
