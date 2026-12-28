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
//! `realfft` crate, [`ThermiteFft`] (feature `thermite-fft`) wraps `thermite-fft`'s planner
//! (any length), and [`ThermiteFixedFft`] (feature `thermite-fft`) one compile-time length
//! of it (a much smaller binary). Any other real FFT can implement the trait, and
//! `Box<dyn FftBackend<E>>` does, for a backend picked at run time.

mod direct;
#[cfg(feature = "thermite-fft")]
mod lane_upols;
mod mac_layout;
mod mimo;
mod nupols;
#[cfg(feature = "realfft")]
mod rfft;
mod segment;
mod sparse;
#[cfg(feature = "thermite-fft")]
mod tfft;
#[cfg(feature = "thermite-fft")]
mod tfixed;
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
#[cfg(feature = "thermite-fft")]
pub use tfixed::ThermiteFixedFft;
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

    /// [`forward`](Self::forward), reporting a buffer of the wrong length instead of
    /// panicking.
    ///
    /// # Errors
    ///
    /// If `input` is not `n` samples, or `re` or `im` holds fewer than `n / 2 + 1`
    /// elements. Nothing is written in that case.
    fn try_forward(&mut self, input: &[E], re: &mut [E], im: &mut [E]) -> Result<(), FftBackendError> {
        let n = self.len();
        if input.len() != n || re.len() < n / 2 + 1 || im.len() < n / 2 + 1 {
            return Err(FftBackendError::Length);
        }
        self.forward(input, re, im);
        Ok(())
    }

    /// [`inverse`](Self::inverse), reporting a buffer of the wrong length instead of
    /// panicking.
    ///
    /// # Errors
    ///
    /// If `re` or `im` holds fewer than `n / 2 + 1` elements, or `output` fewer than `n`.
    /// Nothing is written in that case.
    fn try_inverse(&mut self, re: &[E], im: &[E], output: &mut [E]) -> Result<(), FftBackendError> {
        let n = self.len();
        if re.len() < n / 2 + 1 || im.len() < n / 2 + 1 || output.len() < n {
            return Err(FftBackendError::Length);
        }
        self.inverse(re, im, output);
        Ok(())
    }
}

/// A boxed backend is one, so a backend chosen at run time (`Box<dyn FftBackend<E>>`) can
/// drive the convolvers and detectors.
#[cfg(feature = "alloc")]
impl<E, B: FftBackend<E> + ?Sized> FftBackend<E> for alloc::boxed::Box<B> {
    #[inline(always)]
    fn len(&self) -> usize {
        (**self).len()
    }

    #[inline(always)]
    fn forward(&mut self, input: &[E], re: &mut [E], im: &mut [E]) {
        (**self).forward(input, re, im);
    }

    #[inline(always)]
    fn inverse(&mut self, re: &[E], im: &[E], output: &mut [E]) {
        (**self).inverse(re, im, output);
    }

    #[inline(always)]
    fn try_forward(&mut self, input: &[E], re: &mut [E], im: &mut [E]) -> Result<(), FftBackendError> {
        (**self).try_forward(input, re, im)
    }

    #[inline(always)]
    fn try_inverse(&mut self, re: &[E], im: &[E], output: &mut [E]) -> Result<(), FftBackendError> {
        (**self).try_inverse(re, im, output)
    }
}

/// Why a [`FftBackend`] refused a transform.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum FftBackendError {
    /// A buffer does not have the length the transform needs.
    Length,
}

impl core::fmt::Display for FftBackendError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Length => f.write_str("an FFT buffer does not have the length the transform needs"),
        }
    }
}

impl core::error::Error for FftBackendError {}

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
