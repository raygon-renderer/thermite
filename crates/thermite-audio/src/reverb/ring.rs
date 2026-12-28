//! Index state of the reverbs' [`Ring`]: the integers their unchecked accesses trust.
//! The file is integer-only so a Creusot harness can include it; the contracts are
//! `cfg_attr(thermite_creusot, ..)` and vanish from every other build.

#[cfg(thermite_creusot)]
use creusot_std::{invariant::Invariant, prelude::*};
// The prelude's `Clone` derive (it emits a contract) over core's.
#[cfg(thermite_creusot)]
use creusot_std::prelude::Clone;

/// `len` samples at 44.1 kHz scaled to `sample_rate` Hz, rounded (Freeverb's lengths
/// are for 44.1 kHz, and scaling is common practice, not Jezar's). Saturates instead of
/// wrapping for absurd lengths.
#[cfg_attr(thermite_creusot, ensures(len@ * sample_rate@ + 22_050 <= usize::MAX@ ==> result@ == (len@ * sample_rate@ + 22_050) / 44_100))]
pub const fn scale_44k1(len: usize, sample_rate: u32) -> usize {
    len.saturating_mul(sample_rate as usize).saturating_add(22_050) / 44_100
}

/// A delay of `len` samples inside a shared buffer: a power-of-two ring of `rows` rows
/// of `LANES` elements from row `base`. The owner keeps one sample counter `t` for all
/// its rings. At tick `t` a ring writes row `t mod rows` and reads the row written
/// `len` ticks earlier, so no ring keeps its own position.
#[derive(Debug, Clone, Copy)]
pub(super) struct Ring {
    base: usize,
    len: usize,
    rows: usize,
}

/// The longest [`Ring`], samples, `2^(BITS - 2)`: `next_power_of_two` cannot wrap below
/// it. Spelled by division because proofs outside bit-vector mode cannot see through a
/// shift.
const MAX_RING: usize = usize::MAX / 4 + 1;

#[cfg(thermite_creusot)]
impl Invariant for Ring {
    #[logic]
    fn invariant(self) -> bool {
        pearlite! {
            1usize <= self.len && self.len <= self.rows
                && self.rows & (self.rows - 1usize) == 0usize && self.rows <= MAX_RING
        }
    }
}

#[cfg_attr(not(thermite_creusot), thermite::no_panic_all)]
impl Ring {
    /// A ring of `len` samples (clamped to `1..=MAX_RING`) starting at row `base`.
    ///
    /// Owners sum ring rows and compute their buffer length with saturating
    /// arithmetic, so an absurd length gives a buffer no slice can satisfy instead of
    /// a wrapped one that every unchecked access would trust.
    #[cfg_attr(thermite_creusot, bitwise_proof)]
    #[inline(always)]
    pub(super) fn new(base: usize, len: usize) -> Self {
        let len = len.clamp(1, MAX_RING);
        let rows = len.next_power_of_two();
        // The cap is a power of two, so it bounds the least one above `len`.
        #[cfg(thermite_creusot)]
        proof_assert!(MAX_RING & (MAX_RING - 1usize) == 0usize);
        #[cfg(thermite_creusot)]
        proof_assert!(rows <= MAX_RING);
        Self { base, len, rows }
    }

    /// First row.
    #[inline(always)]
    pub(super) fn base(&self) -> usize {
        self.base
    }

    /// Delay, samples (at least 1).
    #[inline(always)]
    pub(super) fn len(&self) -> usize {
        self.len
    }

    /// Rows, a power of two at least [`len`](Self::len).
    #[inline(always)]
    pub(super) fn rows(&self) -> usize {
        self.rows
    }

    /// One past the last row, saturating: where the next ring of a shared buffer starts.
    #[cfg_attr(thermite_creusot, ensures(self.base@ + self.rows@ <= usize::MAX@ ==> result@ == self.base@ + self.rows@))]
    #[inline(always)]
    pub(super) fn end(&self) -> usize {
        self.base.saturating_add(self.rows)
    }

    /// Tick `t`'s row within the ring, below [`rows`](Self::rows).
    #[cfg_attr(thermite_creusot, bitwise_proof, ensures(result < self.rows))]
    #[inline(always)]
    pub(super) fn row_of(&self, t: usize) -> usize {
        t & (self.rows - 1)
    }

    /// The row read at tick `t`: the one written [`len`](Self::len) ticks earlier.
    #[cfg_attr(thermite_creusot, ensures(result < self.rows))]
    #[inline(always)]
    pub(super) fn read_row_of(&self, t: usize) -> usize {
        self.row_of(t.wrapping_sub(self.len))
    }

    /// Element offset of `row` (below [`rows`](Self::rows)) for `lanes` lanes per row:
    /// its `lanes` elements end inside the `(base + rows) * lanes` the owners' unchecked
    /// accesses require, when that does not overflow.
    #[cfg_attr(thermite_creusot,
        requires(row@ < self.rows@ && lanes@ >= 1),
        requires((self.base@ + self.rows@) * lanes@ <= usize::MAX@),
        ensures(self.base@ * lanes@ <= result@),
        ensures(result@ + lanes@ <= (self.base@ + self.rows@) * lanes@),
    )]
    #[inline(always)]
    pub(super) fn offset_for(&self, lanes: usize, row: usize) -> usize {
        (self.base + row) * lanes
    }
}
