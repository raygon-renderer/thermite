//! Convolution engines: direct-form, sparse, and uniformly or non-uniformly partitioned
//! FFT convolution.
//!
//! All of them are [`BlockSliceNode`](crate::node::BlockSliceNode)s. [`DirectFir`],
//! [`Upols`] and [`Nupols`] take one input and any number of outputs (one impulse
//! response each, sharing the input's history), so a stereo or 16-channel reverb tail
//! costs one input transform. [`MimoUpols`] and [`SparseFir`] also take several inputs.
//! Frames are time-major: output frame `t` holds every output's sample `t`.
//!
//! Filter design for these engines (minimum phase, noise-shaping FIRs) is in
//! [`design`](crate::design). FIRs that run per sample as [`Node`](crate::node::Node)s
//! are [`filter::Fir`](crate::filter::Fir) and [`filter::LaneFir`](crate::filter::LaneFir).
//!
//! - [`DirectFir`]: time in lanes, one FMA per tap per vector of samples. Short
//!   responses, or the head of a long one.
//! - [`Upols`]: uniformly partitioned overlap-save (Wefers 2014), frequency bins in
//!   lanes. Long responses.
//! - [`Nupols`]: non-uniformly partitioned overlap-save, small partitions early and
//!   large ones late ([`Partitioning`]). Very long responses.
//! - [`MimoUpols`]: uniformly partitioned, many inputs to many outputs (a filter
//!   matrix, e.g. an ambisonic bus to two ears).
//! - [`SparseFir`]: a few taps over a long span (velvet noise, early reflections), any
//!   number of inputs, one FMA per tap per vector of samples.
//!
//! The FFT is a [`FftBackend`]: [`RealFft`] (feature `realfft`, needs `std`) wraps the
//! `realfft` crate, [`ThermiteFft`] (feature `thermite-fft`) wraps `thermite-fft`. Any
//! other real FFT can implement the trait.

mod direct;
#[cfg(feature = "thermite-fft")]
mod lane_upols;
mod mimo;
mod nupols;
#[cfg(feature = "realfft")]
mod rfft;
mod segment;
mod sparse;
#[cfg(feature = "thermite-fft")]
mod tfft;
mod upols;

pub use direct::DirectFir;
#[cfg(feature = "thermite-fft")]
pub use lane_upols::LaneUpols;
pub use mimo::MimoUpols;
pub use nupols::{CostModel, MAX_SEGMENTS, Nupols, Partitioning};
#[cfg(feature = "realfft")]
pub use rfft::RealFft;
pub use sparse::{SparseFir, Tap};
#[cfg(feature = "thermite-fft")]
pub use tfft::ThermiteFft;
pub use upols::Upols;

/// A real FFT of one fixed even length, with spectra as split real / imaginary halves.
///
/// A length-`n` transform has `n / 2 + 1` bins. Neither direction normalizes: a forward
/// then inverse transform scales by `n`.
#[allow(clippy::len_without_is_empty)]
pub trait FftBackend<E> {
    /// Transform length `n` in real samples.
    fn len(&self) -> usize;

    /// Spectrum of `input` (`n` samples, left unchanged) into the first `n / 2 + 1`
    /// elements of `re` and `im`.
    fn forward(&mut self, input: &[E], re: &mut [E], im: &mut [E]);

    /// Real signal (`n` samples) of the spectrum in the first `n / 2 + 1` elements of
    /// `re` and `im`. The imaginary parts at DC and Nyquist are taken as zero.
    fn inverse(&mut self, re: &[E], im: &[E], output: &mut [E]);
}

/// A many-to-many convolver whose responses load one (output, input) pair at a time:
/// [`MimoUpols`], and `LaneUpols` (feature `thermite-fft`).
pub trait FilterMatrix<V: thermite::prelude::GenericVector>: crate::node::BlockSliceNode<V> {
    /// Loads the response `ir` from input `input` to output `output` into `buf`.
    fn set_ir(&mut self, buf: &mut [V::Element], output: usize, input: usize, ir: &[V::Element]);
}

/// `n` rounded up to a whole number of `lanes`.
#[inline(always)]
const fn round_up(n: usize, lanes: usize) -> usize {
    n.div_ceil(lanes) * lanes
}
