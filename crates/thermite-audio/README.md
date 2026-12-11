thermite-audio
==============

SIMD audio DSP for [Thermite](https://github.com/raygon-renderer/thermite), where each
lane of a vector is one voice.

Most audio code vectorizes across time: a block of samples fills a register and the
filter runs on all of them at once. That falls apart for recursive processing, since
every output of a filter or reverb depends on the one before it. This crate turns it
around. Lanes are independent voices (or channels), time is the loop, and the
per-sample recursion runs on 4, 8 or 16 voices at once. Kernels are written against
Thermite's vector traits, so `f32`, `f64` and the composite types (`Dual`,
`Compensated`) all run the same code.

General signal processing (the node traits, general filters and filter design,
convolution, delays, resampling, spectral processing, windows, general oscillators and
noise, math helpers) lives in the `thermite-dsp` crate, re-exported here as
`thermite_audio::dsp`. This crate holds what depends on hearing, acoustics or music.

## What's in it

* **The core DSP of [fundsp](https://github.com/SamiPerttu/fundsp)**, ported with the
  same names, parameters and formulas: oscillators (sine, PolyBLEP, DSF, chaotic,
  wavetables), noise (white, pink, brown, MLS, value and fractal noise), filters (SVF,
  biquad, one-pole family, Moog, Kellett resonators, FIR), envelopes and ADSR,
  smoothers, meters, limiter, waveshapers, delay lines and taps, feedback loops,
  2x oversampling, spectral resynthesis, Karplus-Strong strings, and fundsp's
  Hadamard FDN and allpass-loop reverbs. fundsp's graph combinators are not ported.
  Nodes chain as tuples instead. The general half of the port is in `thermite-dsp`.
* **Spatial audio.** Ambisonics in AmbiX (ACN / SN3D) at orders up to 16 (the
  examples use 3rd order), with
  block encoding as a small GEMM and per-block weight ramps for moving sources.
  Binaural decoding from measured HRIRs by MagLS, with an interaural level difference
  correction pass. Head tracking by spherical-harmonic rotation of the bus. A direct
  per-source HRTF path (minimum-phase filters plus per-ear onset delays) for sources
  that need the exact interaural time difference. A distance chain (gain laws, reverb
  send, ISO 9613-1 air absorption, propagation delay with Doppler, near-field shelves,
  source spread), a motion smoother for physics-rate positions, and crosstalk
  cancellation for two speakers.
* **Reverbs.** Schroeder and Moorer, Freeverb, Dattorro's plate, a feedback delay
  network with per-band or octave-band decay times, a feedforward diffuser and a
  stereo coherence mix, velvet-noise reverbs (plain, band-split, dark, interleaved,
  filtered), early reflections, synthetic impulse responses, and partitioned
  convolution (uniform and non-uniform) to run them.
* **Synthesis.** Modal resonator banks, chirps, one-shot envelopes, Poisson event
  schedulers, table playback, and a voice pool that packs live voices into the lowest
  vectors.

The `spatial_scene` example runs the whole chain (12 sources, the direct path for the
near ones and the bus for the rest, propagation, air absorption, an FDN tail and a
turning head) at about 50x real time on an AVX2 machine.

## Using it

```rust
use thermite::math::TranscendentalMath;
use thermite::prelude::*;
use thermite_audio::dsp::filter::Svf;
use thermite_audio::dsp::node::process_block;
use thermite_audio::dsp::oscillator::Sine;
use thermite_audio::spatial::ambisonics::{Encoder, encode_block};
use thermite_special::RealSpecialMath;

const L: usize = 3; // ambisonic order
const N: usize = 16; // (L + 1)^2 channels
const VOICES: usize = 16;

// Sixteen sine voices through their own lowpass, spread around the horizon on a
// 3rd-order bus. `V` holds one voice per lane, `F` one 16-channel bus frame.
#[thermite::dispatch(F)]
fn render<V, F>(bus: &mut [f32])
where
    V: FloatVector<Element = f32> + TranscendentalMath + RealSpecialMath,
    F: FloatVector<Element = f32>,
{
    let fs = V::splat(48_000.0);
    let groups = VOICES / V::LANES;

    // A tuple runs its nodes in series, so each node here is a sine into a lowpass.
    let mut bank: Vec<_> = (0..groups)
        .map(|_| (Sine::new(fs, V::ZERO), Svf::lowpass_v(fs, V::splat(2_000.0), V::splat(0.7))))
        .collect();

    // `[T][VOICES]`, time-major. A sine's input is its frequency, so the block starts
    // out holding frequencies and the bank overwrites it with audio.
    let frames = bus.len() / N;
    let mut src: Vec<f32> = (0..frames * VOICES).map(|i| 110.0 * (1 + i % VOICES) as f32).collect();
    process_block::<V, _>(&mut bank, &mut src);

    // One weight row of N channel gains per voice, a vector of voices per call.
    let enc = Encoder::<V, L, N>::new();
    let mut weights = vec![0.0f32; VOICES * N];
    for g in 0..groups {
        let (mut x, mut y) = ([0.0f32; 16], [0.0f32; 16]);
        for i in 0..V::LANES {
            let angle = core::f32::consts::TAU * (g * V::LANES + i) as f32 / VOICES as f32;
            (y[i], x[i]) = angle.sin_cos();
        }
        let rows = &mut weights[g * V::LANES * N..][..V::LANES * N];
        enc.encode(V::from_slice(&x), V::from_slice(&y), V::ZERO, rows);
    }

    encode_block::<F>(&weights, &src, bus);
}

let mut bus = vec![0.0f32; 256 * N];
let bus_ref = bus.as_mut_slice();
thermite::dispatch_dyn!(for<S> |bus_ref: &mut [f32]| { render::<f32xN, f32x16>(bus_ref) });

// Channel 0 (W) is the plain sum of the voices.
assert!(bus.iter().step_by(N).any(|w| w.abs() > 0.1));
```

`#[thermite::dispatch]` is not optional: without it the intrinsics never inline. The
kernels themselves are dispatched, so most code only needs it on its own outer loop.

The pieces meet in plain memory, each choosing its own lane axis. Voice synthesis writes
`[T][voices]` with lanes as voices, the encoder writes weight rows, and the bus is
`[T][channels]` with lanes as channels. Audio-rate data is never transposed. Control work
(distances, filter coefficients, HRTF lookups, voice spawning) happens once per block
with lanes as voices, and per-sample nodes ramp their parameters across the block.

Every node has a `tick_p::<P>` taking a Thermite math `Policy`, and `tick` runs the
crate's `DefaultAudioPolicy`. The policy also decides how denormals are flushed from
feedback state. A decaying reverb tail passes through the denormal range, and
arithmetic there is slow enough on x86 that silence can cost more than sound. The
`dsp::policy` module docs cover the choice.

## Features

| Feature | Default | Effect |
|---|---|---|
| `alloc` | on | Allocated buffers (`dsp::node::Owned`, the `Owned*` reverbs), filter design, the voice pool, HRIR and binaural design, the direct HRTF path, the distance chain's air table. Pulls in `thermite-dual` for the air filter fit. Forwards to `thermite-dsp/alloc`. |
| `std` | off | Forwards to `thermite/std` and `thermite-dsp/std`. The crate is `no_std` otherwise. |
| `realfft` | off | `dsp::conv::RealFft`, the `realfft` crate as the convolvers' FFT backend. Enables `std`. Any other real FFT can implement `dsp::conv::FftBackend`. |
| `thermite-fft` | off | `dsp::conv::ThermiteFft` and `dsp::conv::LaneUpols` on thermite-fft's real FFT; the beat tracker and key detector examples. Enables `alloc`. |

Nodes with large memory (delay lines, reverbs, convolvers) keep it in a caller's slice,
so most audio-rate processing runs without an allocator. What needs `alloc` is
init-time work (filter and HRTF design, wavetable building, the air table), the
block-rate voice pool, and the modules built around those tables (`spatial::binaural`,
`direct`, `distance`, `near`, `crosstalk`).

## Examples

All write WAV files to `renders/` by default. Each example's header documents its
arguments in full.

| Example | What it does |
|---|---|
| `ambisonic_orbit` | Two moving sources on a 3rd-order AmbiX bus, plus a stereo decode by virtual cardioids. |
| `ambisonic_wav` | Any WAV placed on the bus, orbiting, fixed or stepping through positions, with an optional FDN tail. |
| `binaural_decode` | An AmbiX file decoded to headphones through MagLS filters, with optional simulated head tracking. Prints measured against decoded level differences. |
| `binaural_direct` | A mono WAV through the direct per-source HRTF path, for comparison with the bus. |
| `spatial_scene` | The complete chain: 12 sources, direct and bus paths, Doppler, air absorption, distance gain, reverb send, a turning head. |
| `reverb_tour` | One guitar strum through every reverb in the crate, level-matched for listening side by side. |

```text
cargo run -p thermite-audio --release --example ambisonic_orbit
cargo run -p thermite-audio --release --features realfft --example ambisonic_wav -- in.wav
cargo run -p thermite-audio --release --features realfft --example binaural_decode
cargo run -p thermite-audio --release --features realfft --example binaural_direct -- in.wav out.wav orbit:12
cargo run -p thermite-audio --release --features realfft --example spatial_scene
cargo run -p thermite-audio --release --features realfft --example reverb_tour
```

`spatial_scene` and `binaural_direct` expect a sample to play (`renders/knock_trim.wav`
by default). Any mono or stereo WAV works.

## Limitations

* A 3rd-order bus cannot carry the interaural time difference. On SADIE II the bus
  path is off by about 139 us on average, against 4.7 us for the direct path (with a
  just noticeable difference near 20 us). Sources that need sharp localization go
  through `spatial::direct`.
* Binaural filters are designed for one sample rate. HRIRs are resampled to the engine
  rate at init (about 30 ms) and the MagLS design takes about half a second.
* Front/back confusion is normal without head tracking, and the default HRIR set
  (a KU100 dummy head) has no torso, so sources below the listener sound centred.
* Long time constants in `f32` stall. A one-pole update `c (x - v)` rounds away once it
  drops under half an ulp of `v`, so a smoother stops slightly short of its target. Use
  `f64` or `Compensated` lanes where that matters.
* The `Crush` denormal mode leaves very slow decays on a tiny normal value (around
  -700 dBFS for `f32`) rather than exactly 0. Test for silence with a threshold.

## Status

Pre-release (`publish = false`). The API still moves. Breaking changes are expected.

## Credits and licensing

The crate is MIT OR Apache-2.0, at your option.

* Most of the core DSP follows Sami Perttu's
  [fundsp](https://github.com/SamiPerttu/fundsp) (MIT OR Apache-2.0): names,
  parameters, formulas and constants, rewritten so each lane is its own voice. The value
  noise uses the hashes and generator of his `funutd` (MIT OR Apache-2.0).
* `examples/data/sadie_ii_d1_48k_merge127.hrtp` is the SADIE II database's D1 subject
  (Neumann KU100), Copyright 2018, University of York, under the Apache License 2.0.
  It is repacked (left/right symmetrized, near-losslessly merged), and the license and
  attribution are kept in the file's own text fields. Only the examples use it.
* The near-field path follows Resonance Audio's near-field effect and constants, the
  SH rotation follows the form of Google's `spherical-harmonics` library, the
  equal-area sphere mapping follows pbrt-v4 (Apache-2.0), and several distance
  defaults follow Steam Audio and OpenAL. These are reimplementations from the
  published code and papers, not vendored code. Every paper and engine a formula comes
  from is cited at the item that uses it.
