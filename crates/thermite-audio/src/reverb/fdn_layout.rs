//! Index state of the feedback delay network's buffer: the lines' ring, the diffuser
//! rings and the in-loop allpass rings, their write rows, and where each sits. These are
//! the integers [`Fdn`](super::fdn::Fdn)'s unchecked stores and 32-bit gathers trust.
//! The file is integer-only so a Creusot harness can include it; the contracts are
//! `cfg_attr(thermite_creusot, ..)` and vanish from every other build.

#[cfg(thermite_creusot)]
use creusot_std::{invariant::Invariant, prelude::*};
// The prelude's `Clone` derive (it emits a contract) over core's.
#[cfg(thermite_creusot)]
use creusot_std::prelude::Clone;

/// The most elements a network's buffer holds, `2^31 - 1`: every element index fits a
/// 32-bit gather index read as signed.
const MAX_ELEMENTS: usize = 2_147_483_647;

/// Rows of `n` elements: the lines' ring (`rows`), then `diff_stages` diffuser rings of
/// `diff_rows`, then `ap_stages` allpass rings of `ap_rows`. Every ring is a power of
/// two, every write row is below its ring, and the whole buffer stays below 2^31
/// elements.
#[derive(Debug, Clone, Copy)]
pub(super) struct FdnLayout {
    n: usize,
    rows: usize,
    i: usize,
    diff_stages: usize,
    diff_rows: usize,
    di: usize,
    ap_stages: usize,
    ap_rows: usize,
    ai: usize,
    total: usize,
}

#[cfg(thermite_creusot)]
impl Invariant for FdnLayout {
    #[logic]
    fn invariant(self) -> bool {
        pearlite! {
            1 <= self.n@
                && self.rows != 0usize && self.rows & (self.rows - 1usize) == 0usize
                && self.diff_rows != 0usize && self.diff_rows & (self.diff_rows - 1usize) == 0usize
                && self.ap_rows != 0usize && self.ap_rows & (self.ap_rows - 1usize) == 0usize
                && self.i < self.rows && self.di < self.diff_rows && self.ai < self.ap_rows
                && self.total@ == (self.rows@ + self.diff_stages@ * self.diff_rows@
                    + self.ap_stages@ * self.ap_rows@) * self.n@
                && self.total@ <= MAX_ELEMENTS@
                && self.diff_rows@ <= MAX_ELEMENTS@ && self.ap_rows@ <= MAX_ELEMENTS@
        }
    }
}

/// A ring of at least `len + 1` rows, a power of two, or `None` if that does not fit.
#[cfg_attr(thermite_creusot, ensures(match result {
    Some(r) => r != 0usize && r & (r - 1usize) == 0usize,
    None => true,
}))]
#[inline(always)]
#[cfg_attr(not(thermite_creusot), thermite::no_panic)]
fn ring(len: usize) -> Option<usize> {
    let Some(len) = len.checked_add(1) else {
        return None;
    };
    len.checked_next_power_of_two()
}

#[cfg_attr(not(thermite_creusot), thermite::no_panic_all)]
impl FdnLayout {
    /// The layout of `n` lines (at least 1) reading up to `max + depth` rows back, with
    /// `diff_stages` diffuser rings for delays up to `diff_longest` and `ap_stages`
    /// allpass rings for delays up to `ap_longest`, all write rows at 0; or `None` when
    /// the buffer would reach 2^31 elements.
    #[inline(always)]
    pub(super) fn new(
        n: usize,
        max: usize,
        depth: usize,
        diff_longest: usize,
        diff_stages: usize,
        ap_longest: usize,
        ap_stages: usize,
    ) -> Option<Self> {
        let Some(line) = max.checked_add(depth) else {
            return None;
        };
        let Some(line) = line.checked_add(2) else {
            return None;
        };
        let (Some(rows), Some(diff_rows), Some(ap_rows)) = (ring(line), ring(diff_longest), ring(ap_longest)) else {
            return None;
        };
        let (Some(d), Some(a)) = (diff_rows.checked_mul(diff_stages), ap_rows.checked_mul(ap_stages)) else {
            return None;
        };
        let Some(sum) = rows.checked_add(d) else {
            return None;
        };
        let Some(sum) = sum.checked_add(a) else {
            return None;
        };
        let Some(total) = sum.checked_mul(n) else {
            return None;
        };
        // A ring with no stages adds nothing to `total`, so bound each ring on its own too
        // (its write row becomes a 32-bit lane value).
        if n == 0 || total > MAX_ELEMENTS || diff_rows > MAX_ELEMENTS || ap_rows > MAX_ELEMENTS {
            return None;
        }
        Some(Self {
            n,
            rows,
            i: 0,
            diff_stages,
            diff_rows,
            di: 0,
            ap_stages,
            ap_rows,
            ai: 0,
            total,
        })
    }

    /// Elements of buffer the network needs, below 2^31.
    #[cfg_attr(thermite_creusot, ensures(result@ == self.total@ && result@ <= MAX_ELEMENTS@))]
    #[inline(always)]
    pub(super) fn buffer_len(&self) -> usize {
        self.total
    }

    /// Diffuser stages.
    #[inline(always)]
    pub(super) fn diff_stages(&self) -> usize {
        self.diff_stages
    }

    /// In-loop allpass stages.
    #[inline(always)]
    pub(super) fn ap_stages(&self) -> usize {
        self.ap_stages
    }

    /// Back to write row 0 in every ring.
    #[inline(always)]
    pub(super) fn rewind(&mut self) {
        (self.i, self.di, self.ai) = (0, 0, 0);
    }

    /// Moves the lines' write row on, wrapping at their ring.
    #[cfg_attr(thermite_creusot, bitwise_proof)]
    #[inline(always)]
    pub(super) fn advance_lines(&mut self) {
        self.i = (self.i + 1) & (self.rows - 1);
    }

    /// Moves the diffuser's write row on, wrapping at its rings.
    #[cfg_attr(thermite_creusot, bitwise_proof)]
    #[inline(always)]
    pub(super) fn advance_diffuser(&mut self) {
        self.di = (self.di + 1) & (self.diff_rows - 1);
    }

    /// Moves the allpasses' write row on, wrapping at their rings.
    #[cfg_attr(thermite_creusot, bitwise_proof)]
    #[inline(always)]
    pub(super) fn advance_allpasses(&mut self) {
        self.ai = (self.ai + 1) & (self.ap_rows - 1);
    }

    /// First element of the lines' write row: its `n` elements end inside the buffer.
    #[cfg_attr(thermite_creusot, ensures(result@ + self.n@ <= self.total@))]
    #[inline(always)]
    pub(super) fn line_row(&self) -> usize {
        // Hint: the lines' ring ends inside the buffer.
        #[cfg(thermite_creusot)]
        proof_assert!(self.i@ * self.n@ + self.n@ <= self.rows@ * self.n@);
        self.i * self.n
    }

    /// First element of diffuser stage `s`'s ring (`s < diff_stages`): its
    /// `diff_rows * n` elements end inside the buffer.
    #[cfg_attr(thermite_creusot,
        requires(s@ < self.diff_stages@),
        ensures(result@ + self.diff_rows@ * self.n@ <= self.total@),
    )]
    #[inline(always)]
    pub(super) fn diff_base(&self, s: usize) -> usize {
        // Hint: stage `s` ends inside the diffuser rings.
        #[cfg(thermite_creusot)]
        proof_assert!(s@ * self.diff_rows@ + self.diff_rows@ <= self.diff_stages@ * self.diff_rows@);
        (self.rows + s * self.diff_rows) * self.n
    }

    /// First element of diffuser stage `s`'s write row: its `n` elements end inside the
    /// buffer.
    #[cfg_attr(thermite_creusot,
        requires(s@ < self.diff_stages@),
        ensures(result@ + self.n@ <= self.total@),
    )]
    #[inline(always)]
    pub(super) fn diff_row(&self, s: usize) -> usize {
        #[cfg(thermite_creusot)]
        proof_assert!(s@ * self.diff_rows@ + self.diff_rows@ <= self.diff_stages@ * self.diff_rows@);
        (self.rows + s * self.diff_rows + self.di) * self.n
    }

    /// First element of allpass stage `s`'s ring (`s < ap_stages`): its `ap_rows * n`
    /// elements end inside the buffer.
    #[cfg_attr(thermite_creusot,
        requires(s@ < self.ap_stages@),
        ensures(result@ + self.ap_rows@ * self.n@ <= self.total@),
    )]
    #[inline(always)]
    pub(super) fn ap_base(&self, s: usize) -> usize {
        #[cfg(thermite_creusot)]
        proof_assert!(s@ * self.ap_rows@ + self.ap_rows@ <= self.ap_stages@ * self.ap_rows@);
        (self.rows + self.diff_stages * self.diff_rows + s * self.ap_rows) * self.n
    }

    /// First element of allpass stage `s`'s write row: its `n` elements end inside the
    /// buffer.
    #[cfg_attr(thermite_creusot,
        requires(s@ < self.ap_stages@),
        ensures(result@ + self.n@ <= self.total@),
    )]
    #[inline(always)]
    pub(super) fn ap_row(&self, s: usize) -> usize {
        #[cfg(thermite_creusot)]
        proof_assert!(s@ * self.ap_rows@ + self.ap_rows@ <= self.ap_stages@ * self.ap_rows@);
        (self.rows + self.diff_stages * self.diff_rows + s * self.ap_rows + self.ai) * self.n
    }

    /// `(write row, row mask)` of the lines' ring as 32-bit lane values, exact.
    #[cfg_attr(thermite_creusot, ensures(result.0@ == self.i@ && result.1@ == self.rows@ - 1))]
    #[inline(always)]
    pub(super) fn lines_u32(&self) -> (u32, u32) {
        (self.i as u32, (self.rows - 1) as u32)
    }

    /// `(write row, row mask)` of the diffuser rings as 32-bit lane values, exact.
    #[cfg_attr(thermite_creusot, ensures(result.0@ == self.di@ && result.1@ == self.diff_rows@ - 1))]
    #[inline(always)]
    pub(super) fn diffuser_u32(&self) -> (u32, u32) {
        (self.di as u32, (self.diff_rows - 1) as u32)
    }

    /// `(write row, row mask)` of the allpass rings as 32-bit lane values, exact.
    #[cfg_attr(thermite_creusot, ensures(result.0@ == self.ai@ && result.1@ == self.ap_rows@ - 1))]
    #[inline(always)]
    pub(super) fn allpasses_u32(&self) -> (u32, u32) {
        (self.ai as u32, (self.ap_rows - 1) as u32)
    }

    /// An element offset below the buffer length as a 32-bit lane value, exact.
    #[cfg_attr(thermite_creusot, requires(x@ <= self.total@), ensures(result@ == x@))]
    #[inline(always)]
    pub(super) fn index_u32(&self, x: usize) -> u32 {
        x as u32
    }
}
