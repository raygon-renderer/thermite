//! Index state of [`Limiter`](super::Limiter): its frame cursor and its peak tree's
//! layout, the integers its unchecked accesses trust. The file is integer-only so a
//! Creusot harness can include it; the contracts are `cfg_attr(thermite_creusot, ..)`
//! and vanish from every other build.

#[cfg(thermite_creusot)]
use creusot_std::{invariant::Invariant, prelude::*};
// The prelude's `Clone` derive (it emits a contract) over core's.
#[cfg(thermite_creusot)]
use creusot_std::prelude::Clone;

/// The longest look-ahead, samples, `2^(BITS - 2)`: neither the tree's leaf offset (the
/// next power of two) nor its length can wrap below it. Spelled by division because
/// proofs outside bit-vector mode cannot see through a shift.
const MAX_LOOKAHEAD: usize = usize::MAX / 4 + 1;

/// Frames `0..length` of the look-ahead window, and a segment tree over their peaks:
/// node 1 is the root, inner nodes are below `leaf_offset` (a power of two at least
/// `length`), leaf `k` is node `leaf_offset + k`.
#[derive(Debug, Clone, Copy)]
pub(super) struct LimiterIndex {
    length: usize,
    leaf_offset: usize,
    /// The frame written next, below `length`.
    index: usize,
}

#[cfg(thermite_creusot)]
impl Invariant for LimiterIndex {
    #[logic]
    fn invariant(self) -> bool {
        pearlite! {
            1usize <= self.length && self.length <= self.leaf_offset
                && self.leaf_offset & (self.leaf_offset - 1usize) == 0usize
                && self.leaf_offset <= MAX_LOOKAHEAD && self.index < self.length
        }
    }
}

#[cfg_attr(not(thermite_creusot), thermite::no_panic_all)]
impl LimiterIndex {
    /// A window of `lookahead` frames (clamped to `1..=2^(BITS - 2)`), at frame 0.
    #[cfg_attr(thermite_creusot, bitwise_proof)]
    #[inline(always)]
    pub(super) fn new(lookahead: usize) -> Self {
        let length = lookahead.clamp(1, MAX_LOOKAHEAD);
        let leaf_offset = length.next_power_of_two();
        // The cap is a power of two, so it bounds the least one above `length`.
        #[cfg(thermite_creusot)]
        proof_assert!(MAX_LOOKAHEAD & (MAX_LOOKAHEAD - 1usize) == 0usize);
        #[cfg(thermite_creusot)]
        proof_assert!(leaf_offset <= MAX_LOOKAHEAD);
        Self { length, leaf_offset, index: 0 }
    }

    /// Frames in the window, at least 1.
    #[inline(always)]
    pub(super) fn length(&self) -> usize {
        self.length
    }

    /// Moves to the next frame, wrapping at [`length`](Self::length).
    #[inline(always)]
    pub(super) fn advance(&mut self) {
        self.index += 1;
        if self.index >= self.length {
            self.index = 0;
        }
    }

    /// Back to frame 0.
    #[inline(always)]
    pub(super) fn rewind(&mut self) {
        self.index = 0;
    }

    #[cfg(thermite_creusot)]
    #[logic]
    fn tree_len_logic(self) -> Int {
        pearlite! { self.leaf_offset@ + self.length@ + self.length@ % 2 }
    }

    /// Elements in the tree: inner nodes, the leaves, and the last leaf's sibling when
    /// `length` is odd.
    #[cfg_attr(thermite_creusot, ensures(result@ == self.tree_len_logic()))]
    #[inline(always)]
    pub(super) fn tree_len(&self) -> usize {
        self.leaf_offset + self.length + self.length % 2
    }

    /// Elements of memory for `lanes` lanes per frame, frames then tree, saturating: an
    /// absurd size gets a length no buffer can hold, instead of a wrapped one that a
    /// too-small buffer satisfies.
    #[cfg_attr(thermite_creusot, ensures(self.length@ * lanes@ + self.tree_len_logic() <= usize::MAX@
        ==> result@ == self.length@ * lanes@ + self.tree_len_logic()))]
    #[inline(always)]
    pub(super) fn buffer_len_for(&self, lanes: usize) -> usize {
        self.length.saturating_mul(lanes).saturating_add(self.tree_len())
    }

    /// First element of the current frame: its `lanes` elements end inside the frames
    /// when [`buffer_len_for`](Self::buffer_len_for) did not saturate.
    #[cfg_attr(thermite_creusot,
        requires(self.length@ * lanes@ + self.tree_len_logic() <= usize::MAX@),
        ensures(result@ + lanes@ <= self.length@ * lanes@),
    )]
    #[inline(always)]
    pub(super) fn frame_offset(&self, lanes: usize) -> usize {
        self.index * lanes
    }

    /// First element of the tree, after the frames: the tree's
    /// [`tree_len`](Self::tree_len) elements end inside the buffer under
    /// [`frame_offset`](Self::frame_offset)'s terms.
    #[cfg_attr(thermite_creusot,
        requires(self.length@ * lanes@ + self.tree_len_logic() <= usize::MAX@),
        ensures(result@ == self.length@ * lanes@),
    )]
    #[inline(always)]
    pub(super) fn tree_offset(&self, lanes: usize) -> usize {
        self.length * lanes
    }

    /// The current frame's leaf: a tree node (`1 <= node < leaf_offset + length`).
    #[cfg_attr(thermite_creusot, ensures(1usize <= result && result < self.leaf_offset + self.length))]
    #[inline(always)]
    pub(super) fn leaf(&self) -> usize {
        self.leaf_offset + self.index
    }

    /// The sibling of node `node` (`2 <= node < leaf_offset + length`): inside the tree.
    #[cfg_attr(thermite_creusot,
        bitwise_proof,
        requires(2usize <= node && node < self.leaf_offset + self.length),
        ensures(result < self.leaf_offset + self.length + (self.length & 1usize)),
    )]
    #[inline(always)]
    pub(super) fn sibling(&self, node: usize) -> usize {
        node ^ 1
    }

    /// The parent of node `node` (`2 <= node < leaf_offset + length`): an inner node,
    /// so again a tree node.
    #[cfg_attr(thermite_creusot,
        bitwise_proof,
        requires(2usize <= node && node < self.leaf_offset + self.length),
        ensures(1usize <= result && result < self.leaf_offset),
    )]
    #[inline(always)]
    pub(super) fn parent(&self, node: usize) -> usize {
        node >> 1
    }
}
