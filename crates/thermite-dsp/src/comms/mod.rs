//! Communications building blocks: oscillators and loops for carrier and symbol
//! synchronization, and pulse shaping.
//!
//! - [`Nco`]: numerically controlled oscillator on an integer (wrapping) phase word per
//!   lane, `u32` for `f32` lanes and `u64` for `f64` lanes, so the phase after `n` steps
//!   is exactly `n` times the increment: no drift, frequency resolution `$2^{-W}$`
//!   cycles per sample. Complex mixing up and down.
//! - [`Pll`]: second-order phase-locked loop (proportional plus integral loop filter)
//!   around an [`Nco`], with gains from [`loop_gains`] (damping and noise bandwidth).
//! - [`Agc`]: automatic gain control with a log-domain gain update.
//! - [`pulse`]: raised-cosine, root-raised-cosine and Gaussian (GMSK) pulses and taps,
//!   matched filters.
//! - [`ted`]: timing-error detectors (Gardner, zero crossing, early-late, Mueller and
//!   Muller, maximum likelihood with and without decisions) and their gains for
//!   raised-cosine pulses.
//! - [`SymbolSync`]: interpolator-based symbol timing recovery (Gardner's NCO-controlled
//!   interpolator) with a proportional-plus-integral loop, per lane, down to two (or
//!   fewer) input samples per symbol.
//! - [`MatchedSync`] and [`FarrowBank`]: the same loop with a continuously variable
//!   (piecewise-polynomial) matched filter as the interpolator, whose exact derivative
//!   feeds the maximum-likelihood detectors.
//! - [`CarrierLoop`] and the [`PhaseDetector`]s: Costas and decision-directed carrier
//!   recovery around a [`Pll`].
//! - [`Fll`], [`mth_power_phase`], [`mth_power_frequency`]: carrier acquisition (a
//!   frequency-locked loop and the Viterbi and Viterbi M-th power estimators).
//!
//! Complex baseband samples are `(re, im)` pairs of vectors, lanes are independent
//! channels. Phases and frequencies are in cycles and cycles per sample.

mod agc;
mod nco;
mod pll;
pub mod pulse;
mod sync;
pub mod ted;

pub use agc::Agc;
pub use nco::{Nco, ratio_word};
pub use pll::{LoopGains, Pll, loop_gains};
pub use sync::{CubicLagrange, Interpolant, Interpolator, PiecewiseParabolic, SymbolSync};

mod mfsync;
pub use mfsync::{FarrowBank, MatchedSync};
mod carrier;
pub use carrier::{
    CarrierLoop, CostasBpsk, DecisionAngleBpsk, DecisionAngleQpsk, DecisionBpsk, DecisionQpsk, PhaseDetector,
};
mod acquire;
pub use acquire::{Fll, mth_power_frequency, mth_power_frequency_p, mth_power_phase, mth_power_phase_p};
