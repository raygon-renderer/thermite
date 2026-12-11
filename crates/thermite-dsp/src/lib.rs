#![doc = include_str!("../README.md")]
//!
//! ## How the pieces fit
//!
//! Three node traits cover every processor, all in [`node`]:
//!
//! - [`Node`](node::Node): one sample in and out per lane, state in the node. Tuples chain
//!   nodes in series, and [`process_block`](node::process_block) runs a bank of them over a
//!   `[T][G]` block, keeping a few voice vectors' state in registers at once (the tile
//!   width comes from each node's [`LATENCY`](node::Node::LATENCY) and
//!   [`FMA_OPS`](node::Node::FMA_OPS)).
//! - [`SliceNode`](node::SliceNode): a `Node` whose memory (a delay line, a ring) lives
//!   in a caller's slice. [`Borrowed`](node::Borrowed) attaches a slice and
//!   [`Owned`](node::Owned) allocates one, and either makes it a `Node`.
//! - [`BlockSliceNode`](node::BlockSliceNode): whole blocks of time-major frames per call,
//!   for kernels that cannot run a sample at a time (FFT convolution, time-in-lanes
//!   FIRs). [`BorrowedBlock`](node::BorrowedBlock) and [`OwnedBlock`](node::OwnedBlock)
//!   stream any number of frames through them at one block of latency.
//!
//! Work splits into two rates. At block rate, lanes are channels: gains and filter
//! coefficients are computed once per block, often with transcendentals. At sample
//! rate, nodes ramp their parameters across the block, so nothing zippers.
//!
//! Every `tick` and `process` has a `_p::<P>` form taking a Thermite math
//! [`Policy`](thermite::math::policy::Policy). The plain forms use
//! [`DefaultDspPolicy`](policy::DefaultDspPolicy), which also picks how denormals are
//! flushed from feedback state ([`policy`] explains the choice). Kernels that loop over
//! a block are `#[thermite::dispatch]`ed, so they run at the caller's instruction set
//! when called from dispatched code.
//!
//! ## Module map
//!
//! - [`node`]: the per-lane [`Node`](node::Node) trait (one stream in and out per
//!   lane), tuple chaining, the block driver, block processors
//!   ([`BlockSliceNode`](node::BlockSliceNode)) for kernels that need whole blocks,
//!   [`StreamNode`](node::StreamNode) for one stream with time in lanes,
//!   [`Settle`](node::Settle) (steady states), and impulse / step responses.
//! - [`conv`]: convolution engines: direct-form, uniformly and non-uniformly
//!   partitioned FFT, filter matrices, sparse taps. The FFT is pluggable (feature
//!   `realfft` for the `realfft` crate).
//! - [`filter`]: state-variable (and its control-rate sweep), first-order, biquad and
//!   pinking filters, frequency responses and group delay, FIRs with fixed or per-lane
//!   taps, and zero-phase [`filtfilt`](filter::filtfilt) (feature `alloc`).
//! - [`fir`] (feature `alloc`): linear-phase FIR design: window method, least squares,
//!   Remez exchange, halfbands and Hilbert transformers.
//! - [`iir`] (feature `alloc`): Butterworth, Chebyshev I and II and Bessel designs,
//!   straight to state-variable sections.
//! - [`analysis`] (feature `alloc`): spectral analysis: Goertzel bins and the sliding
//!   DFT, periodogram / Welch / cross spectra / coherence / spectrograms, STFT and its
//!   inverse, the chirp-z transform and zoom FFT, Slepian tapers and multitaper spectra
//!   with the harmonic F-test, correlation and time-delay estimation (GCC), Lomb-Scargle
//!   for uneven sampling, and line spectra (MUSIC, root-MUSIC, ESPRIT, Prony, matrix
//!   pencil) with polynomial roots and nonsymmetric eigenvalues.
//! - [`adaptive`] (feature `alloc`): LMS / NLMS family, inverse-QR RLS, the
//!   least-squares lattice, and the single- and multichannel partitioned-block
//!   frequency-domain adaptive filters.
//! - [`comms`] (feature `alloc`): integer-phase NCO, PLL, AGC, raised-cosine / RRC /
//!   Gaussian pulses, timing error detectors (including maximum likelihood), symbol
//!   timing recovery (interpolating or matched-filter bank) and carrier recovery.
//! - [`transform`] (feature `alloc`): DCT and DST of types I-IV, the MDCT with its
//!   windows, and lifting wavelet transforms (Haar, 5/3, 9/7, db2, decimated and
//!   stationary, MODWT and its multiresolution analysis, streaming analysis and
//!   synthesis).
//! - [`smoothing`] (feature `alloc`): moving mean / variance / RMS, running median, the
//!   Hampel filter, Savitzky-Golay smoothing and differentiation.
//! - [`signal`] (feature `alloc`): peak finding with prominence and width, detrending,
//!   phase unwrapping, sawtooth / square / Gaussian-pulse waveforms.
//! - [`quantize`]: requantization with TPDF dither, error-feedback noise shaping and
//!   sigma-delta modulation.
//! - [`linear`]: linear time-invariant systems in state-space (delta) form and
//!   [`BlockLti`](linear::BlockLti), one stream with time in lanes.
//! - [`scan`]: first-order recurrences with time in lanes (running sums, leaky
//!   integrators, CIC integrators).
//! - [`lpc`]: linear prediction: autocorrelation and Levinson-Durbin, Burg's method, the
//!   covariance method.
//! - [`design`] (feature `alloc`): filter design at init and offline: minimum phase,
//!   Welch spectra, noise-shaping FIRs.
//! - [`noise`]: white / pink / brown, Gaussian, MLS, sample and hold, value and
//!   fractal noise.
//! - [`oscillator`]: sine, ramp, linear and exponential chirps, quadrature (cosine and
//!   sine) pairs, and the [`Phase`](oscillator::Phase) accumulator they share.
//! - [`hilbert`]: Hilbert transformer (analytic signal) and frequency shifter.
//! - [`table`]: table playback, voices reading a shared table at their own positions
//!   and speeds.
//! - [`resample`]: variable-rate playback, 2x oversampling around a node, polyphase
//!   decimators and interpolators, scipy-style `upfirdn` / `resample_poly` / `decimate`,
//!   CIC filters (also sharpened and non-recursive), one-stream time-in-lanes
//!   resampling, streaming resampling by any ratio, planned multi-stage conversion with
//!   quality presets, and fixed-ratio resampling at init.
//! - [`spectral`]: short-time Fourier resynthesis.
//! - [`event`]: Poisson event schedulers per lane, constant rate or time-varying by
//!   thinning.
//! - [`follow`]: smoothers, linear ramps and envelope followers.
//! - [`delay`]: delay lines, fractional delays (cubic, Lagrange of any order, Thiran
//!   allpass, Farrow structure with least-squares, pass-through and minimax designs),
//!   nested allpasses and feedback loops.
//!   Their memory is a caller's slice or, with the `alloc` feature, allocated.
//! - [`math`]: general helper functions (spline interpolation, decibels,
//!   Hz-based sine and cosine, wrapping, hashes), and [`flush`](math::flush) for feedback
//!   state.
//! - [`policy`]: [`DefaultDspPolicy`](policy::DefaultDspPolicy), the policy of every
//!   `tick` / `process`, and how to choose a denormal behavior (read this before
//!   shipping: decaying feedback state is denormal-heavy).
//! - [`random`]: per-lane random words from `thermite-rng`, for the noise sources.
//! - [`window`]: window functions (Hann, Blackman-Harris, flat top, ...) per lane and
//!   as tables.

#![no_std]
// Indexed loops throughout: kernels run under `#[target_feature]`, where std
// combinators are prone to not inlining.
#![allow(clippy::needless_range_loop)]

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(feature = "alloc")]
pub mod analysis;
#[cfg(feature = "alloc")]
pub mod adaptive;
#[cfg(feature = "alloc")]
pub mod comms;
pub mod conv;
pub mod delay;
#[cfg(feature = "alloc")]
pub mod design;
pub mod event;
pub mod filter;
#[cfg(feature = "alloc")]
pub mod fir;
pub mod follow;
pub mod hilbert;
#[cfg(feature = "alloc")]
pub mod iir;
pub mod linear;
pub mod lpc;
pub mod math;
pub mod node;
pub mod noise;
pub mod oscillator;
pub mod policy;
pub mod quantize;
pub mod random;
pub mod resample;
pub mod scan;
#[cfg(feature = "alloc")]
pub mod smoothing;
#[cfg(feature = "alloc")]
pub mod signal;
pub mod spectral;
pub mod table;
#[cfg(feature = "alloc")]
pub mod transform;
pub mod window;
