//! Layout of the convolvers' frequency-domain delay lines and response spectra, the
//! integers the multiply-accumulate's unchecked loads trust. The file is integer-only
//! so a Creusot harness can include it; the contracts are `cfg_attr(thermite_creusot,
//! ..)` and vanish from every other build.

#[cfg(thermite_creusot)]
use creusot_std::{invariant::Invariant, prelude::*};
// The prelude's `Clone` derive (it emits a contract) over core's.
#[cfg(thermite_creusot)]
use creusot_std::prelude::Clone;

/// `inputs` lines of `parts` spectra of `2 bins` elements (`[re; bins][im; bins]`),
/// with every size computed without wrapping.
#[derive(Debug, Clone, Copy)]
pub(super) struct MacLayout {
    parts: usize,
    inputs: usize,
    bins: usize,
    /// `2 bins`.
    spectrum: usize,
    /// `parts * spectrum`.
    line: usize,
    /// `inputs * line`.
    total: usize,
}

#[cfg(thermite_creusot)]
impl Invariant for MacLayout {
    #[logic]
    fn invariant(self) -> bool {
        pearlite! {
            self.spectrum@ == 2 * self.bins@ && self.line@ == self.parts@ * self.spectrum@
                && self.total@ == self.inputs@ * self.line@
        }
    }
}

#[cfg_attr(not(thermite_creusot), thermite::no_panic_all)]
impl MacLayout {
    /// The layout, or `None` when a size does not fit in `usize`.
    #[inline(always)]
    pub(super) fn new(parts: usize, inputs: usize, bins: usize) -> Option<Self> {
        let spectrum = bins.checked_mul(2)?;
        let line = parts.checked_mul(spectrum)?;
        let total = inputs.checked_mul(line)?;
        Some(Self { parts, inputs, bins, spectrum, line, total })
    }

    /// Spectra per line.
    #[inline(always)]
    pub(super) fn parts(&self) -> usize {
        self.parts
    }

    /// Lines.
    #[inline(always)]
    pub(super) fn inputs(&self) -> usize {
        self.inputs
    }

    /// Bins per spectrum half.
    #[inline(always)]
    pub(super) fn bins(&self) -> usize {
        self.bins
    }

    /// Elements in all `inputs` lines.
    #[cfg_attr(thermite_creusot, ensures(result@ == self.inputs@ * self.line@))]
    #[inline(always)]
    pub(super) fn total(&self) -> usize {
        self.total
    }

    /// Bin `j` of spectrum `s` of line `i`: the real part's `width` elements from there,
    /// and the imaginary part's `bins` further on, end inside the [`total`](Self::total)
    /// elements.
    #[cfg_attr(thermite_creusot,
        requires(i@ < self.inputs@ && s@ < self.parts@ && j@ + width@ <= self.bins@),
        ensures(result@ + self.bins@ + width@ <= self.inputs@ * self.line@),
    )]
    #[inline(always)]
    pub(super) fn offset(&self, i: usize, s: usize, j: usize, width: usize) -> usize {
        // Nonlinear steps: line `i` ends inside the lines, spectrum `s` inside its line.
        #[cfg(thermite_creusot)]
        proof_assert!(i@ * self.line@ + self.line@ <= self.inputs@ * self.line@);
        #[cfg(thermite_creusot)]
        proof_assert!(s@ * self.spectrum@ + self.spectrum@ <= self.line@);
        debug_assert!(width <= self.bins);
        i * self.line + s * self.spectrum + j
    }
}
