#![doc = include_str!("../README.md")]
//!
//! ## How the pieces fit
//!
//! General signal processing (nodes, filters, convolution, delays, resampling, spectral
//! processing, windows, oscillators, noise, math helpers) lives in
//! [`thermite-dsp`](thermite_dsp), re-exported here as [`dsp`]. This crate adds what
//! depends on hearing, acoustics or music: spatial audio, reverbs, envelopes, dynamics,
//! musical filters and oscillators, effects, synths, rhythm, key and tuning.
//!
//! Three node traits cover every processor, all in [`dsp::node`]:
//!
//! - [`Node`](thermite_dsp::node::Node): one sample in and out per lane, state in the
//!   node. Tuples chain nodes in series, and
//!   [`process_block`](thermite_dsp::node::process_block) runs a bank of them over a
//!   `[T][G]` block, keeping a few voice vectors' state in registers at once (the tile
//!   width comes from each node's [`LATENCY`](thermite_dsp::node::Node::LATENCY) and
//!   [`FMA_OPS`](thermite_dsp::node::Node::FMA_OPS)).
//! - [`SliceNode`](thermite_dsp::node::SliceNode): a `Node` whose memory (a delay line, a
//!   ring) lives in a caller's slice. [`Borrowed`](thermite_dsp::node::Borrowed) attaches
//!   a slice and [`Owned`](thermite_dsp::node::Owned) allocates one, and either makes it
//!   a `Node`.
//! - [`BlockSliceNode`](thermite_dsp::node::BlockSliceNode): whole blocks of time-major
//!   frames per call, for kernels that cannot run a sample at a time (FFT convolution,
//!   time-in-lanes FIRs). [`BorrowedBlock`](thermite_dsp::node::BorrowedBlock) and
//!   [`OwnedBlock`](thermite_dsp::node::OwnedBlock) stream any number of frames through
//!   them at one block of latency.
//!
//! Stereo reverbs (two outputs) follow the slice pattern without a trait: `buffer_len`,
//! `tick(buf, ..)`, and an `Owned*` wrapper.
//!
//! Work splits into two rates. At block rate, lanes are voices: distances, gains,
//! filter coefficients, HRTF lookups and ambisonic weight rows are computed once per
//! block, often with transcendentals. At audio rate, nodes ramp their parameters across
//! the block, so nothing zippers, and the bus mixes are FMAs only.
//!
//! Every `tick` and `process` has a `_p::<P>` form taking a Thermite math
//! [`Policy`](thermite::math::policy::Policy). The plain forms use
//! [`DefaultAudioPolicy`](policy::DefaultAudioPolicy), which also picks how denormals are
//! flushed from feedback state ([`dsp::policy`] explains the choice). Kernels that loop over
//! a block are `#[thermite::dispatch]`ed, so they run at the caller's instruction set
//! when called from dispatched code.
//!
//! ## Module map
//!
//! - [`dsp`]: the re-exported `thermite-dsp` crate (nodes, convolution, general
//!   filters and design, delays, resampling, spectral processing, windows, tables,
//!   followers, Poisson events, random words, general oscillators and noise, math
//!   helpers, and the default policy).
//! - [`filter`]: Kellett resonant and Moog ladder filters, and virtual-analog models
//!   (nonlinear, Runge-Kutta and diode ladders, Korg 35, Oberheim style, saturating
//!   biquads).
//! - [`noise`]: slow random drift for analog-style pitch and parameter wander.
//! - [`oscillator`]: PolyBLEP saw and pulse, discrete summation formula, hard sync, FM
//!   operators, unison, chaotic (Rossler, Lorenz) and wavetable oscillators.
//! - [`rhythm`] (feature `alloc`): real-time tempo and beat tracking (onset strength,
//!   tempogram, predominant local pulse), with beats predicted ahead of time.
//! - [`tonal`] (feature `alloc`): real-time musical key and tuning estimation from
//!   pitch-class profiles, with pluggable key profiles.
//! - [`pool`] (feature `alloc`): voice slots across lanes (spawn, retire, compact).
//! - [`mpe`]: MIDI Polyphonic Expression zone state (per-note bend, pressure, timbre).
//! - [`modal`]: banks of decaying two-pole resonators (one mode per lane) and random
//!   modal impulse responses with a T60 curve over frequency.
//! - [`synths`]: complete instruments: Karplus-Strong plucked strings (`Pluck`,
//!   Jaffe-Smith strings) and a strummed-chord renderer.
//! - [`envelope`]: control-rate envelopes / LFOs (also driven by their input), a gated
//!   ADSR, and triggered one-shot raised-cosine and exponential-decay shapes.
//! - [`dynamics`]: smoothers, linear ramps, declicking and meters.
//! - [`fx`]: chorus / flanger / vibrato, phaser, diode ring modulator, rotary speaker,
//!   channel vocoder, ping-pong delay.
//! - [`shape`]: clipping, saturating and bit-crushing waveshapers.
//! - [`math`]: music and hearing helpers (MIDI pitch, semitones, timecents,
//!   tempo, A-weighting, dissonance).
//! - [`policy`]: [`DefaultAudioPolicy`](policy::DefaultAudioPolicy), the policy of every
//!   `tick` / `process` (an alias of `thermite_dsp`'s default policy, whose module
//!   explains the denormal choice. Read it before shipping, since feedback tails are
//!   denormal-heavy).
//! - [`spatial`]: stereo panning, ambisonics (ACN / SN3D encoding, block mixing, linear
//!   decoding, rotation for head tracking), binaural decoding from measured HRIRs, a
//!   direct per-source HRTF path, distance (gain laws, air absorption, spread), and
//!   crosstalk cancellation for speakers.
//! - [`reverb`]: reverberators (Schroeder, Moorer, Freeverb, Dattorro's plate, FDNs,
//!   velvet noise, Hadamard FDNs and an allpass loop), synthetic impulse
//!   responses for convolution, and, with the `alloc` feature, metrics for comparing
//!   them.
//! - [`tuning`] (feature `alloc`): Scala scales and keyboard maps, per-lane microtuned
//!   pitch lookup.

#![no_std]
// Indexed loops throughout: kernels run under `#[target_feature]`, where std
// combinators are prone to not inlining.
#![allow(clippy::needless_range_loop)]

#[cfg(feature = "alloc")]
extern crate alloc;

/// The general signal-processing crate this one builds on: nodes, filters, convolution,
/// delays, resampling, spectra, windows, oscillators, noise and math helpers.
pub use thermite_dsp as dsp;

pub mod dynamics;
pub mod envelope;
pub mod filter;
pub mod fx;
pub mod math;
pub mod modal;
pub mod mpe;
pub mod noise;
pub mod oscillator;
pub mod policy;
#[cfg(feature = "alloc")]
pub mod pool;
pub mod reverb;
#[cfg(feature = "alloc")]
pub mod rhythm;
pub mod shape;
pub mod spatial;
mod stream;
mod stream_ring;
#[cfg(feature = "alloc")]
pub mod tonal;
pub mod synths;
#[cfg(feature = "alloc")]
pub mod tuning;
