//! Changing sample rates.
//!
//! - [`Resample`]: variable-rate playback, each lane reading a table or ring at its own
//!   position and speed (cubic).
//! - [`Oversampler`]: runs a node at twice the rate (43-tap halfband), for saturators
//!   and other aliasing-prone nodes.
//! - [`IirOversampler`], [`HalfbandUp`], [`HalfbandDown`]: polyphase IIR halfbands
//!   (allpass pairs) with designed coefficients ([`halfband_coefs`]): fewer multiplies
//!   and less delay than the FIR halfband, nonlinear phase.
//! - [`Resampler`] / [`resample`]: fixed-ratio Kaiser-windowed sinc resampling of whole
//!   signals at init (e.g. HRIRs to the engine rate). Needs feature `alloc`.
//!
//! With the `alloc` feature, lanes = channels throughout:
//!
//! - [`FirDecimator`], [`FirInterpolator`]: streaming polyphase FIRs by integer factors.
//! - [`upfirdn`], [`resample_poly`], [`decimate`]: whole-signal rational resampling as
//!   in `scipy.signal`, with its edge [`Extend`] modes.
//! - [`CicDecimator`], [`CicInterpolator`]: multiplier-free CIC filters on wrapping integer
//!   lanes, with Hogenauer's register planning ([`cic_register_bits`],
//!   [`cic_pruning`], [`cic_interpolator_bits`]) and a droop [`cic_compensator`].
//! - [`ArbitraryResampler`]: streaming resampling by any ratio from a table of
//!   windowed-sinc offsets.
//! - [`ResamplePlan`], [`MultiStageResampler`]: multi-stage sample-rate conversion
//!   planned for the fewest multiplies per output (halfband and polyphase stages, an
//!   optional arbitrary-ratio stage), with [`Quality`] presets.
//! - [`SharpenedCicDecimator`], [`SharpenedCicInterpolator`]: Kaiser-Hamming sharpened CIC.
//! - [`CicFirDecimator`], [`CicFirInterpolator`]: the non-recursive CIC for any
//!   factorization of the rate.
//!
//! One stream with time in lanes (lanes = consecutive outputs):
//!
//! - [`decimate_stream`], [`interpolate_stream`] and their block-by-block forms
//!   [`StreamDecimator`], [`StreamInterpolator`].
//! - [`CicStreamDecimator`], [`CicStreamInterpolator`]: CIC filters with prefix-sum
//!   integrators.

mod halfband;
#[cfg(feature = "alloc")]
mod kaiser;
mod oversample;
#[cfg(feature = "alloc")]
mod arbitrary;
#[cfg(feature = "alloc")]
mod cic;
#[cfg(feature = "alloc")]
mod polyphase;
#[cfg(feature = "alloc")]
mod upfirdn;
#[cfg(feature = "alloc")]
mod cic_lanes;
#[cfg(feature = "alloc")]
mod cic_variants;
#[cfg(feature = "alloc")]
mod time_lanes;

/// Whether `len >= n * factor` over the integers (`false` when the product overflows).
#[cfg(feature = "alloc")]
#[inline(always)]
#[thermite::no_panic]
fn holds_product(len: usize, n: usize, factor: usize) -> bool {
    match n.checked_mul(factor) {
        Some(need) => len >= need,
        None => false,
    }
}

/// `a * b`, a buffer length.
///
/// # Panics
///
/// Panics if it overflows `usize`.
#[cfg(feature = "alloc")]
#[inline(always)]
const fn checked_len(a: usize, b: usize) -> usize {
    a.checked_mul(b).expect("buffer length overflows usize")
}

#[cfg(feature = "alloc")]
pub use cic_lanes::{CicStreamDecimator, CicStreamInterpolator};
#[cfg(feature = "alloc")]
pub use cic_variants::{CicFirDecimator, CicFirInterpolator, SharpenedCicDecimator, SharpenedCicInterpolator};
#[cfg(feature = "alloc")]
pub use time_lanes::{StreamDecimator, StreamInterpolator, interpolate_stream};
#[cfg(feature = "alloc")]
mod multistage;
#[cfg(feature = "alloc")]
pub use multistage::*;
mod variable;

pub use halfband::*;
#[cfg(feature = "alloc")]
pub use kaiser::{Resampler, resample, resample_with};
pub use oversample::*;
#[cfg(feature = "alloc")]
pub use arbitrary::{ArbitraryResampler, OutputFull};
#[cfg(feature = "alloc")]
pub use cic::{CicDecimator, CicInterpolator, cic_compensator, cic_interpolator_bits, cic_pruning, cic_register_bits};
#[cfg(feature = "alloc")]
pub use polyphase::{FirDecimator, FirInterpolator, decimate_stream};
#[cfg(feature = "alloc")]
pub use upfirdn::{DecimateFilter, Extend, decimate, resample_poly, upfirdn, upfirdn_len};
pub use variable::*;
