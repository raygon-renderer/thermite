thermite-dsp
============

SIMD signal processing for [Thermite](https://github.com/raygon-renderer/thermite),
where each lane of a vector is one independent channel.

Most DSP code vectorizes across time: a block of samples fills a register and the
filter runs on all of them at once. That falls apart for recursive processing, since
every output of a filter depends on the one before it. This crate turns it around.
Lanes are independent channels (voices, sensors, antennas, bands), time is the loop,
and the per-sample recursion runs on 4, 8 or 16 channels at once. Kernels are written
against Thermite's vector traits, so `f32`, `f64` and the composite types (`Dual`,
`Compensated`) all run the same code.

Nothing here assumes the samples are sound: the sample rate is just a number, and each
item is specified by its transfer function, spectrum or error bound. Audio-specific
processing (spatial audio, reverbs, synthesis, musical analysis) is in
`thermite-audio`, which builds on this crate.

## What's in it

* **Filters.** State-variable (with a control-rate sweep and a fourth-order cascade),
  biquads (with the Audio EQ Cookbook designs), the first-order family, pinking, FIRs
  with fixed or per-lane taps, per-sample coefficient ramps, frequency response and
  group delay, steady-state starts, and zero-phase filtering.
* **Filter design** (feature `alloc`): Butterworth, Chebyshev I and II and Bessel
  designs as state-variable sections, with order estimation. Linear-phase FIRs by the
  window method, least squares and the Remez exchange (multiband, differentiators,
  Hilbert transformers, halfbands). Minimum phase, Welch spectra, noise-shaping FIRs
  and linear prediction.
* **Time in lanes.** One stream's linear filters and first-order recurrences run with
  consecutive samples in the vector lanes (block state-space evaluation, scans).
* **Convolution.** Direct-form, uniformly and non-uniformly partitioned FFT
  convolution, filter matrices, sparse taps. The FFT is pluggable (`realfft` or
  `thermite-fft`).
* **Resampling.** Variable-rate playback, 2x oversampling around a node, polyphase
  decimation and interpolation, scipy-compatible `upfirdn` / `resample_poly` /
  `decimate`, multiplier-free CIC filters, streaming resampling by any ratio,
  fixed-ratio resampling at init.
* **Spectral analysis** (feature `alloc`). Goertzel bins and the sliding DFT, Welch /
  cross spectra / coherence / spectrograms, STFT with exact inverse, chirp-z and zoom
  FFT, Slepian tapers and multitaper spectra with the F-test, correlation and
  generalized cross-correlation delay estimation, Lomb-Scargle, MUSIC. DCT / DST types
  I-IV, the MDCT and lifting wavelets. Burg and covariance linear prediction.
* **Adaptive filters and communications** (feature `alloc`). LMS / NLMS, inverse-QR
  RLS, frequency-domain block adaptive filters. NCO, PLL, AGC, pulse shaping, timing
  recovery.
* **Smoothing and utilities.** Moving statistics, running median, Hampel and
  Savitzky-Golay filters, peak finding, detrending, unwrapping. TPDF dither, noise
  shaping and sigma-delta requantization.
* **Sources.** Sine and ramp oscillators, linear and exponential chirps, recursive
  quadrature pairs, white / pink / brown / Gaussian noise, MLS, value and fractal noise,
  Poisson event schedulers.
* **Analysis and utilities.** Hilbert transformer and frequency shifter, short-time
  Fourier resynthesis, window functions, delay lines and fractional delays (Lagrange,
  Thiran allpass, Farrow structure), smoothers and followers, table playback, and
  fundsp's general math helpers.

Much of the core follows [fundsp](https://github.com/SamiPerttu/fundsp), ported with
the same names, parameters and formulas.

## Using it

```rust
use thermite::math::TranscendentalMath;
use thermite::prelude::*;
use thermite_dsp::filter::Svf;
use thermite_dsp::node::process_block;
use thermite_dsp::oscillator::Sine;

const CHANNELS: usize = 16;

// Sixteen sines, each through its own lowpass. `V` holds one channel per lane.
#[thermite::dispatch(V)]
fn render<V>(block: &mut [f32])
where
    V: FloatVector<Element = f32> + TranscendentalMath,
{
    let fs = V::splat(48_000.0);
    let groups = CHANNELS / V::LANES;

    // A tuple runs its nodes in series, so each node here is a sine into a lowpass.
    let mut bank: Vec<_> = (0..groups)
        .map(|_| (Sine::new(fs, V::ZERO), Svf::lowpass_v(fs, V::splat(2_000.0), V::splat(0.7))))
        .collect();

    // `[T][CHANNELS]`, time-major. A sine's input is its frequency, so the block starts
    // out holding frequencies and the bank overwrites it with the filtered signal.
    for (i, x) in block.iter_mut().enumerate() {
        *x = 110.0 * (1 + i % CHANNELS) as f32;
    }
    process_block::<V, _>(&mut bank, block);
}

let mut block = vec![0.0f32; 256 * CHANNELS];
let block_ref = block.as_mut_slice();
thermite::dispatch_dyn!(for<S> |block_ref: &mut [f32]| { render::<f32xN>(block_ref) });
assert!(block.iter().any(|x| x.abs() > 0.1));
```

`#[thermite::dispatch]` is not optional: without it the intrinsics never inline. The
kernels themselves are dispatched, so most code only needs it on its own outer loop.

Every node has a `tick_p::<P>` taking a Thermite math `Policy`, and `tick` runs the
crate's `DefaultDspPolicy`. The policy also decides how denormals are flushed from
feedback state. A decaying recursive filter passes through the denormal range, and
arithmetic there is slow enough on x86 that a silent input can cost more than a loud
one. The `policy` module docs cover the choice.

## Features

| Feature | Default | Effect |
|---|---|---|
| `alloc` | on | Allocated buffers (`node::Owned`, `node::OwnedBlock`), filter design (`design`), fixed-ratio resampling (`resample::Resampler`), optimal `conv::Nupols` partitioning. |
| `std` | off | Forwards to `thermite/std`. The crate is `no_std` otherwise. |
| `realfft` | off | `conv::RealFft`, the `realfft` crate as the convolvers' FFT backend. Enables `std`. Any other real FFT can implement `conv::FftBackend`. |
| `thermite-fft` | off | `conv::ThermiteFft` and `conv::LaneUpols` (many-to-many convolution with inputs in lanes) on thermite-fft's lane-batched real FFT. |

Nodes with large memory (delay lines, convolvers) keep it in a caller's slice, so most
sample-rate processing runs without an allocator.

## Limitations

* Long time constants in `f32` stall. A one-pole update `c (x - v)` rounds away once it
  drops under half an ulp of `v`, so a smoother stops slightly short of its target. Use
  `f64` or `Compensated` lanes where that matters.
* The `Crush` denormal mode leaves very slow decays on a tiny normal value (around
  -700 dB for `f32`) rather than exactly 0. Test for silence with a threshold.

## Status

Pre-release (`publish = false`). The API still moves. Breaking changes are expected.

## Credits and licensing

The crate is MIT OR Apache-2.0, at your option.

* Most of the core follows Sami Perttu's [fundsp](https://github.com/SamiPerttu/fundsp)
  (MIT OR Apache-2.0): names, parameters, formulas and constants, rewritten so each
  lane is its own channel. The value noise uses the hashes and generator of his
  `funutd` (MIT OR Apache-2.0).
* Every paper a formula comes from is cited at the item that uses it.
