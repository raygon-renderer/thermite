//! Index state of the `[row][lane]` rings ([`Delay`], the comb filter, [`Ring`]) and of
//! [`LaneRing`]: the integers their unchecked accesses trust. The file is integer-only
//! so a Creusot harness can include it; the contracts are `cfg_attr(thermite_creusot,
//! ..)` and vanish from every other build.

#[cfg(thermite_creusot)]
use creusot_std::{invariant::Invariant, prelude::*};
// The prelude's `Clone` derive (it emits a contract) over core's.
#[cfg(thermite_creusot)]
use creusot_std::prelude::Clone;

/// The current row of a ring of whole rows, wrapping at the row count. Every value
/// has a row below a nonzero row count, so owners may expose or replace it freely.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RowCursor {
    rows: usize,
    i: usize,
}

#[cfg(thermite_creusot)]
impl Invariant for RowCursor {
    #[logic]
    fn invariant(self) -> bool {
        pearlite! { self.i@ < self.rows@ }
    }
}

#[cfg_attr(not(thermite_creusot), thermite::no_panic_all)]
impl RowCursor {
    /// A ring of `rows` rows (at least 1), at row 0.
    #[inline(always)]
    pub(crate) fn new(rows: usize) -> Self {
        Self { rows: rows.max(1), i: 0 }
    }

    /// Current row, below the row count.
    #[cfg_attr(thermite_creusot, ensures(result@ < self.rows@))]
    #[inline(always)]
    pub(crate) fn row(&self) -> usize {
        self.i
    }

    /// Moves to the next row, wrapping at the row count.
    #[inline(always)]
    pub(crate) fn step(&mut self) {
        self.i += 1;
        if self.i >= self.rows {
            self.i = 0;
        }
    }

    /// Back to row 0.
    #[inline(always)]
    pub(crate) fn rewind(&mut self) {
        self.i = 0;
    }

    /// Elements of memory for `lanes` lanes per row, saturating: an absurd size gets a
    /// length no buffer can hold, instead of a wrapped one that a too-small buffer
    /// satisfies.
    #[cfg_attr(thermite_creusot, ensures(self.rows@ * lanes@ <= usize::MAX@ ==> result@ == self.rows@ * lanes@))]
    #[inline(always)]
    pub(crate) fn buffer_len_for(&self, lanes: usize) -> usize {
        self.rows.saturating_mul(lanes)
    }

    /// First element of the current row. When [`buffer_len_for`](Self::buffer_len_for)
    /// did not saturate, the row's `lanes` elements end inside it.
    #[cfg_attr(thermite_creusot,
        requires(self.rows@ * lanes@ <= usize::MAX@),
        ensures(result@ + lanes@ <= self.rows@ * lanes@),
    )]
    #[inline(always)]
    pub(crate) fn offset(&self, lanes: usize) -> usize {
        self.i * lanes
    }
}

/// Fixed integer delay shared by every lane: the output is the
/// input from `samples` samples ago (0 passes it through).
#[derive(Debug, Clone, Copy)]
pub struct Delay {
    pub(super) cursor: RowCursor,
}

#[cfg_attr(not(thermite_creusot), thermite::no_panic_all)]
impl Delay {
    /// A delay of `samples` samples (0 passes the input through).
    #[inline(always)]
    pub fn new(samples: usize) -> Self {
        Self {
            cursor: RowCursor::new(samples.saturating_add(1)),
        }
    }
}

/// Ring-buffer bookkeeping for `[row][lane]` rings: a power-of-two row count so
/// wrapping is a mask, and a current row below it.
#[derive(Debug, Clone, Copy)]
pub struct Ring {
    rows: usize,
    i: usize,
}

/// The most rows [`Ring::new`] makes, `2^25`: `rows * LANES` element indices (up to 64
/// lanes) stay below 2^31, where 32-bit gather indices read as signed still reach.
/// Spelled without a shift because proofs outside bit-vector mode cannot see through
/// one.
const MAX_RING_ROWS: usize = 32 * 1024 * 1024;

#[cfg(thermite_creusot)]
impl Invariant for Ring {
    #[logic]
    fn invariant(self) -> bool {
        pearlite! {
            self.rows != 0usize && self.rows & (self.rows - 1usize) == 0usize
                && self.rows <= MAX_RING_ROWS && self.i < self.rows
        }
    }
}

#[cfg_attr(not(thermite_creusot), thermite::no_panic_all)]
impl Ring {
    /// A ring of at least `min_rows` rows (rounded up to a power of two), at row 0.
    /// `min_rows` is clamped to 2^25.
    #[cfg_attr(thermite_creusot, bitwise_proof)]
    #[inline(always)]
    pub fn new(min_rows: usize) -> Self {
        let rows = min_rows.clamp(1, MAX_RING_ROWS).next_power_of_two();
        // The cap is a power of two, so it bounds the least one above the clamp.
        #[cfg(thermite_creusot)]
        proof_assert!(MAX_RING_ROWS & (MAX_RING_ROWS - 1usize) == 0usize);
        #[cfg(thermite_creusot)]
        proof_assert!(rows <= MAX_RING_ROWS);
        Self { rows, i: 0 }
    }

    /// Rows in the ring, a power of two at most 2^25.
    #[inline(always)]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Current row, below [`rows`](Self::rows).
    #[cfg_attr(thermite_creusot, ensures(result@ < self.rows@))]
    #[inline(always)]
    pub fn row(&self) -> usize {
        self.i
    }

    /// Moves to the next row, wrapping at [`rows`](Self::rows).
    #[cfg_attr(thermite_creusot, bitwise_proof)]
    #[inline(always)]
    pub fn advance(&mut self) {
        self.i = (self.i + 1) & (self.rows - 1);
    }

    /// Back to row 0.
    #[inline(always)]
    pub fn rewind(&mut self) {
        self.i = 0;
    }

    /// Elements of memory for `lanes` lanes per row, saturating; below 2^31 (so every
    /// element index fits a signed 32-bit gather index) for up to 64 lanes.
    #[cfg_attr(thermite_creusot, ensures(lanes@ <= 64 ==> result@ == self.rows@ * lanes@ && result@ <= 2147483648))]
    #[inline(always)]
    pub fn buffer_len_for(&self, lanes: usize) -> usize {
        self.rows.saturating_mul(lanes)
    }

    /// First element of the current row: its `lanes` elements end inside
    /// [`buffer_len_for`](Self::buffer_len_for) when that did not saturate.
    #[cfg_attr(thermite_creusot,
        requires(self.rows@ * lanes@ <= usize::MAX@),
        ensures(result@ + lanes@ <= self.rows@ * lanes@),
    )]
    #[inline(always)]
    pub fn row_offset(&self, lanes: usize) -> usize {
        self.i * lanes
    }

    /// [`row`](Self::row) as a 32-bit lane value, exact.
    #[cfg_attr(thermite_creusot, bitwise_proof, ensures(result as usize == self.i))]
    #[inline(always)]
    pub(super) fn position_u32(&self) -> u32 {
        self.i as u32
    }

    /// `rows - 1`, the row mask, as a 32-bit lane value, exact.
    #[cfg_attr(thermite_creusot, bitwise_proof, ensures(result as usize == self.rows - 1usize))]
    #[inline(always)]
    pub(super) fn mask_u32(&self) -> u32 {
        (self.rows - 1) as u32
    }
}

/// A ring of `rows` samples (a power of two) per lane, laid out lane-major: lane `k`'s
/// samples start at `k * stride`, `stride = rows + pad` with `pad = max(LANES, reach)`
/// (`reach` 4 unless set by [`with_reach`](Self::with_reach)), and its first `pad - 1`
/// samples are mirrored past `rows`, so any `pad` consecutive samples of a lane are
/// contiguous. A cubic read is then one load per lane and a transpose instead of four
/// gathers. Positions wrap by masking: lane integer arithmetic wraps and `rows` is a power
/// of two at most `2^32`, so the masked value is right modulo `rows` for 32- and 64-bit
/// lanes alike.
///
/// The fields are private because the unchecked reads and writes trust them: `i <
/// rows`, `rows` a power of two. Sizes saturate, so an absurd request gives a
/// [`len`](Self::len) no buffer can satisfy instead of a wrapped one.
#[derive(Debug, Clone, Copy)]
pub struct LaneRing {
    /// Samples per lane, a power of two.
    rows: usize,
    /// Position of the newest sample.
    i: usize,
    reach: usize,
}

/// The most rows a [`LaneRing`] takes: positions are masked in 32-bit lanes.
const MAX_LANE_RING_ROWS: usize = 1 << (if usize::BITS > 32 { 32 } else { usize::BITS - 1 });

#[cfg(thermite_creusot)]
impl Invariant for LaneRing {
    #[logic]
    fn invariant(self) -> bool {
        pearlite! {
            self.rows != 0usize && self.rows & (self.rows - 1usize) == 0usize
                && self.rows <= MAX_LANE_RING_ROWS && self.i < self.rows
        }
    }
}

#[cfg_attr(not(thermite_creusot), thermite::no_panic_all)]
impl LaneRing {
    /// A ring of at least `min_rows` samples per lane (rounded up to a power of two),
    /// for reads of up to 4 consecutive samples.
    #[inline(always)]
    pub fn new(min_rows: usize) -> Self {
        Self::with_reach(min_rows, 4)
    }

    /// A ring of at least `min_rows` samples per lane, for reads of up to `reach`
    /// consecutive samples (interpolators with more than 4 taps). `min_rows` is clamped
    /// to 2^32 (2^31 on 32-bit targets).
    #[cfg_attr(thermite_creusot,
        bitwise_proof,
        ensures(min_rows <= MAX_LANE_RING_ROWS ==> min_rows <= result.rows),
    )]
    #[inline(always)]
    pub fn with_reach(min_rows: usize, reach: usize) -> Self {
        let rows = min_rows.clamp(1, MAX_LANE_RING_ROWS).next_power_of_two();
        // The cap is a power of two, so it bounds the least one above the clamp.
        #[cfg(thermite_creusot)]
        proof_assert!(MAX_LANE_RING_ROWS & (MAX_LANE_RING_ROWS - 1usize) == 0usize);
        #[cfg(thermite_creusot)]
        proof_assert!(rows <= MAX_LANE_RING_ROWS);
        Self { rows, i: 0, reach }
    }

    /// A ring for delays of up to `max_delay` samples read with `extra` samples past the
    /// delay (an interpolator's taps), for reads of up to `reach` consecutive samples,
    /// and the longest delay it holds: `max_delay`, unless the 2^32 row cap cuts it.
    /// Readers clamp to the returned delay, so an absurd request gets the longest ring
    /// instead of a wrapped, too-short one.
    #[cfg_attr(thermite_creusot,
        ensures(result.1@ <= max_delay@),
        ensures(result.1@ + extra@ <= result.0.rows@ || result.1@ == 0),
        ensures(max_delay@ + extra@ <= MAX_LANE_RING_ROWS@ ==> result.1 == max_delay),
    )]
    #[inline(always)]
    pub fn for_delay(max_delay: usize, extra: usize, reach: usize) -> (Self, usize) {
        let ring = Self::with_reach(max_delay.saturating_add(extra), reach);
        let held = max_delay.min(ring.rows.saturating_sub(extra));
        (ring, held)
    }

    /// Samples per lane, a power of two.
    #[inline(always)]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Position of the newest sample, below [`rows`](Self::rows).
    #[inline(always)]
    pub fn position(&self) -> usize {
        self.i
    }

    /// Moves the newest-sample position `n` samples on, for code that writes the ring
    /// itself (`n` samples per lane, mirror included).
    #[cfg_attr(thermite_creusot, bitwise_proof)]
    #[inline(always)]
    pub fn advance(&mut self, n: usize) {
        self.i = self.i.wrapping_add(n) & (self.rows - 1);
    }

    /// Back to position 0. The caller zeroes the buffer.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.i = 0;
    }

    #[cfg(thermite_creusot)]
    #[logic]
    fn pad_logic(self, lanes: usize) -> Int {
        pearlite! { if lanes@ > self.reach@ { lanes@ } else { self.reach@ } }
    }

    /// Mirrored samples past `rows`, plus one, for `lanes` lanes.
    #[cfg_attr(thermite_creusot, ensures(result@ == self.pad_logic(lanes)))]
    #[inline(always)]
    pub(super) fn pad_for(&self, lanes: usize) -> usize {
        if lanes > self.reach { lanes } else { self.reach }
    }

    /// Elements per lane, saturating.
    #[cfg_attr(thermite_creusot, ensures(self.rows@ + self.pad_logic(lanes) <= usize::MAX@ ==> result@ == self.rows@ + self.pad_logic(lanes)))]
    #[inline(always)]
    pub(super) fn stride_for(&self, lanes: usize) -> usize {
        self.rows.saturating_add(self.pad_for(lanes))
    }

    /// Elements of memory the ring needs for `lanes` lanes, saturating (never zero).
    #[cfg_attr(thermite_creusot, ensures(lanes@ * (self.rows@ + self.pad_logic(lanes)) <= usize::MAX@ ==> result@ == lanes@ * (self.rows@ + self.pad_logic(lanes))))]
    #[inline(always)]
    pub(super) fn len_for(&self, lanes: usize) -> usize {
        lanes.saturating_mul(self.stride_for(lanes))
    }

    /// Whether the newest sample also has a mirror copy past `rows`.
    #[cfg_attr(thermite_creusot, ensures(result == (self.i@ + 1 < self.pad_logic(lanes))))]
    #[inline(always)]
    pub(super) fn mirrors(&self, lanes: usize) -> bool {
        self.i + 1 < self.pad_for(lanes)
    }

    /// Lane `k`'s newest sample: below [`len_for`](Self::len_for) when that did not
    /// saturate and `stride` is [`stride_for`](Self::stride_for).
    #[cfg_attr(thermite_creusot,
        requires(k@ < lanes@),
        requires(stride@ == self.rows@ + self.pad_logic(lanes)),
        requires(lanes@ * stride@ <= usize::MAX@),
        ensures(result@ < lanes@ * stride@),
    )]
    #[inline(always)]
    pub(super) fn slot(&self, lanes: usize, stride: usize, k: usize) -> usize {
        debug_assert!(k < lanes);
        k * stride + self.i
    }

    /// The mirror copy of lane `k`'s newest sample, under [`slot`](Self::slot)'s terms
    /// when [`mirrors`](Self::mirrors) holds.
    #[cfg_attr(thermite_creusot,
        requires(k@ < lanes@),
        requires(stride@ == self.rows@ + self.pad_logic(lanes)),
        requires(lanes@ * stride@ <= usize::MAX@),
        requires(self.i@ + 1 < self.pad_logic(lanes)),
        ensures(result@ < lanes@ * stride@),
    )]
    #[inline(always)]
    pub(super) fn mirror_slot(&self, lanes: usize, stride: usize, k: usize) -> usize {
        debug_assert!(k < lanes);
        k * stride + self.rows + self.i
    }

    /// Lane `k`'s sample at position `s` (below `rows`), under [`slot`](Self::slot)'s
    /// terms: the `pad` samples from there are inside lane `k`, so inside the ring.
    #[cfg_attr(thermite_creusot,
        requires(k@ < lanes@ && s@ < self.rows@),
        requires(stride@ == self.rows@ + self.pad_logic(lanes)),
        requires(lanes@ * stride@ <= usize::MAX@),
        ensures(result@ + self.pad_logic(lanes) <= (k@ + 1) * stride@),
        ensures((k@ + 1) * stride@ <= lanes@ * stride@),
    )]
    #[inline(always)]
    pub(super) fn read_offset(&self, lanes: usize, stride: usize, k: usize, s: usize) -> usize {
        debug_assert!(k < lanes && s < self.rows);
        k * stride + s
    }

    /// [`position`](Self::position) as a 32-bit lane value, exact.
    #[cfg_attr(thermite_creusot, bitwise_proof, ensures(result as usize == self.i))]
    #[inline(always)]
    pub(super) fn position_u32(&self) -> u32 {
        self.i as u32
    }

    /// `rows - 1`, the position mask, as a 32-bit lane value, exact: the 2^32 cap is
    /// what makes this cast lossless.
    #[cfg_attr(thermite_creusot, bitwise_proof, ensures(result as usize == self.rows - 1usize))]
    #[inline(always)]
    pub(super) fn mask_u32(&self) -> u32 {
        (self.rows - 1) as u32
    }
}
