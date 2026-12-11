//! Bach's Prelude in C (BWV 846, opening) on plucked strings, through the saturation,
//! dynamics, oversampling and in-loop FDN building blocks, for listening side by side.
//!
//! ```text
//! cargo run -p thermite-audio --example saturation_tour --release --features realfft
//! cargo run -p thermite-audio --example saturation_tour --release --features realfft -- path/to/out_dir
//! ```
//!
//! Writes stereo 48 kHz float WAVs (default directory `renders/`), each normalized to a
//! -1 dBFS peak, so they compare character rather than level:
//!
//! - `prelude_dry.wav`: the strings alone (`common/song.rs`).
//! - `prelude_drive_algebraic.wav`: the algebraic sigmoid driven 4x (`Driven`), run at
//!   twice the rate (`IirOversampler`, 12-coefficient halfband).
//! - `prelude_drive_tanh.wav`: the same with `tanh`, for comparison with the algebraic
//!   curve's wider knee.
//! - `prelude_asymmetric_even.wav`: half-waves driven 1x / 2.5x (`Asymmetric`) plus an
//!   even-harmonic term (`OddEven`, `AlgebraicEven`), DC-blocked: warmer, second
//!   harmonic heavy.
//! - `prelude_emphasis_bright.wav` / `prelude_emphasis_dark.wav`: the algebraic drive
//!   between a high (3 kHz) or low (300 Hz) shelf of 4x and its exact inverse
//!   (`Emphasis`): the treble or the bass distorts first, the tone balance stays.
//! - `prelude_comp_feedforward.wav` / `prelude_comp_feedback.wav`: `Compressor`, 4:1
//!   from -24 dB, 6 dB knee, 5 ms attack, 120 ms release, measuring the input or the
//!   previous output.
//! - `prelude_comp_negative.wav`: ratio -1 from -30 dB: louder notes come out quieter.
//! - `riff_dry.wav`, `riff_clean_cab.wav`: an original power-chord riff
//!   (`song::power_riff`), dry and through the cabinet filter alone.
//! - `{prelude,riff}_pedal_overdrive_{algebraic,tanh,asymmetric}.wav`: a drive pedal
//!   into a guitar-cabinet-shaped filter (`pedal`, `cabinet`): 120 Hz highpass, 800 Hz
//!   mid push, 10x drive (oversampled), cabinet. Only the curve changes: the shoot-out.
//! - `{prelude,riff}_pedal_distortion.wav`: the asymmetric curve at 40x.
//!
//! Every single-node stage also writes `{name}_residual.wav`: the output minus the
//! node's small-signal (linear) response, at its true level against the output, so
//! only what the stage adds is heard. The residual levels are printed.
//! - `prelude_fdn_room.wav`: the FDN room preset (reference).
//! - `prelude_fdn_room_allpass.wav`: plus three in-loop allpass stages (g 0.6).
//! - `prelude_fdn_room_allpass_mod.wav`: plus allpass-coefficient modulation (0.3 at
//!   0.7 Hz) and 15% decay-time jitter (0.3 Hz).
//! - `prelude_chain.wav`: asymmetric even-harmonic drive, feed-forward compressor, then
//!   the modulated in-loop-allpass room.
//!
//! The reverbs mix the wet signal at half the dry energy (-3 dB), as `reverb_tour`.

#[path = "common/song.rs"]
mod song;

use std::path::{Path, PathBuf};

use num_traits::NumCast;
use thermite::math::{TranscendentalMath, TranscendentalMathWithPolicy};
use thermite::prelude::*;
use thermite_audio::dynamics::{Compressor, Link, Topology};
use thermite_dsp::filter::{FirstOrder, Svf};
use thermite_dsp::node::Node;
use thermite_dsp::resample::{IirOversampler, halfband_coefs};
use thermite_audio::reverb::fdn::{Fdn, FdnParams, OwnedFdn};
use thermite_audio::shape::{Algebraic, AlgebraicEven, Asymmetric, Driven, Emphasis, OddEven, Tanh};
use thermite_special::RealSpecialMathWithPolicy;

const RATE: u32 = 48_000;
/// Halfband coefficients for the oversamplers (12 at transition 0.02: about 79 dB).
const HB: usize = 12;

fn main() -> Result<(), hound::Error> {
    let dir = std::env::args()
        .nth(1)
        .map_or_else(|| PathBuf::from("renders"), PathBuf::from);
    std::fs::create_dir_all(&dir)?;
    let out_dir: &Path = &dir;
    thermite::dispatch_dyn!(for<S> |out_dir: &Path| -> Result<(), hound::Error> { tour::<f32xN>(out_dir) })
}

/// Writes `left` / `right` as a stereo float WAV, normalized to a -1 dBFS peak.
fn write(dir: &Path, name: &str, left: &[f32], right: &[f32]) -> Result<(), hound::Error> {
    let spec = hound::WavSpec {
        channels: 2,
        sample_rate: RATE,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let peak = left.iter().chain(right).fold(0.0f32, |m, s| m.max(s.abs()));
    let gain = if peak > 0.0 { 10f32.powf(-1.0 / 20.0) / peak } else { 1.0 };
    let path = dir.join(name);
    let mut w = hound::WavWriter::create(&path, spec)?;
    for (l, r) in left.iter().zip(right) {
        w.write_sample(l * gain)?;
        w.write_sample(r * gain)?;
    }
    w.finalize()?;
    println!("wrote {}", path.display());
    Ok(())
}

fn energy(x: &[f32]) -> f64 {
    x.iter().map(|&v| (v as f64).powi(2)).sum()
}

/// `dry + wet`, with the wet pair scaled to half the dry energy (per channel average).
fn mix(dry: &[f32], wet_l: &[f32], wet_r: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let g = (0.5 * energy(dry) / (0.5 * (energy(wet_l) + energy(wet_r))).max(1e-30)).sqrt() as f32;
    let l = dry.iter().zip(wet_l).map(|(d, w)| d + g * w).collect();
    let r = dry.iter().zip(wet_r).map(|(d, w)| d + g * w).collect();
    (l, r)
}

/// Runs a mono node over `x` (one instance in lane 0), writes `{name}.wav` and
/// `{name}_residual.wav`, and returns the output.
///
/// The residual is what the node adds beyond its small-signal response: a copy run on
/// `x` scaled down 60 dB (and back up) is the linear part, and the residual is the
/// output minus it (distortion, or gain change for the compressors). It is written at
/// its true level against the output (only the shared -1 dBFS normalization of the
/// output is applied, so a quiet residual stays quiet), and its level is printed.
fn stage<V: FloatVector<Element = f32>, N: Node<V> + Copy>(
    dir: &Path,
    name: &str,
    node: &mut N,
    x: &[f32],
) -> Result<Vec<f32>, hound::Error> {
    let mut quiet = *node;
    let y: Vec<f32> = x.iter().map(|&s| node.tick(V::splat(s)).extract::<0>()).collect();
    let residual: Vec<f32> = x
        .iter()
        .zip(&y)
        .map(|(&s, &o)| o - quiet.tick(V::splat(s * 1e-3)).extract::<0>() * 1e3)
        .collect();
    let level = 10.0 * (energy(&residual) / energy(&y)).log10();
    println!("{name}: residual {level:.1} dB relative to the output");
    write(dir, &format!("{name}.wav"), &y, &y)?;
    // Scale as the output was scaled, so the residual plays at its real level.
    let peak = y.iter().fold(0.0f32, |m, s| m.max(s.abs())).max(1e-30);
    let scaled: Vec<f32> = residual.iter().map(|r| r * 10f32.powf(-1.0 / 20.0) / peak).collect();
    write_raw(dir, &format!("{name}_residual.wav"), &scaled)?;
    Ok(y)
}

/// Writes mono `x` to both channels as is (no normalization).
fn write_raw(dir: &Path, name: &str, x: &[f32]) -> Result<(), hound::Error> {
    let spec = hound::WavSpec {
        channels: 2,
        sample_rate: RATE,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let path = dir.join(name);
    let mut w = hound::WavWriter::create(&path, spec)?;
    for &s in x {
        w.write_sample(s)?;
        w.write_sample(s)?;
    }
    w.finalize()?;
    println!("wrote {}", path.display());
    Ok(())
}

/// The FDN's stereo output for mono `x`, mixed with `x` at half its energy.
#[inline(always)]
fn room<V>(params: &FdnParams<f32>, x: &[f32]) -> (Vec<f32>, Vec<f32>)
where
    V: FloatVectorWithBits<Element = f32> + TranscendentalMath,
    <V::Bits as GenericVector>::Element: NumCast,
    <V::Unsigned as GenericVector>::Element: NumCast,
    V::Bits: VectorIndices<V>,
{
    let mut net = OwnedFdn::new(Fdn::<V, 2>::new(RATE, params));
    let mut frames = vec![0.0f32; 2 * x.len()];
    net.process_stereo(x, &mut frames);
    let wl: Vec<f32> = frames.iter().step_by(2).copied().collect();
    let wr: Vec<f32> = frames.iter().skip(1).step_by(2).copied().collect();
    mix(x, &wl, &wr)
}

/// A filter in the shape of a 1x12 guitar cabinet's response: 80 Hz highpass, +4 dB
/// low resonance at 110 Hz, -4 dB scoop at 450 Hz, +3 dB presence at 2.2 kHz, and a
/// fourth-order Butterworth lowpass at 4.5 kHz (two SVF lowpasses at Q 0.541 and
/// 1.307, the Butterworth pole pair Qs `$1 / (2 \cos(\pi / 8))$` and
/// `$1 / (2 \cos(3 \pi / 8))$`), 24 dB per octave above it.
#[inline(always)]
fn cabinet<V: TranscendentalMath + FloatVector<Element = f32>>(fs: V) -> impl Node<V> + Copy {
    let db = |d: f32| V::splat(10f32.powf(d / 20.0));
    (
        (
            Svf::highpass_v(fs, V::splat(80.0), V::splat(0.707)),
            Svf::bell_v(fs, V::splat(110.0), V::splat(1.2), db(4.0)),
            Svf::bell_v(fs, V::splat(450.0), V::splat(0.8), db(-4.0)),
            Svf::bell_v(fs, V::splat(2200.0), V::splat(1.0), db(3.0)),
        ),
        Svf::lowpass_v(fs, V::splat(4500.0), V::splat(0.5412)),
        Svf::lowpass_v(fs, V::splat(4500.0), V::splat(1.3066)),
    )
}

/// A drive pedal into [`cabinet`]: 120 Hz highpass (tightens the lows before the
/// clipper), +6 dB mid push at 800 Hz, `shaper` driven `gain` times at twice the rate,
/// then the cabinet (its highpass also removes an asymmetric curve's DC).
#[inline(always)]
fn pedal<V, S>(fs: V, hb: [f32; HB], shaper: S, gain: f32) -> impl Node<V> + Copy
where
    V: TranscendentalMath + FloatVector<Element = f32>,
    S: Node<V> + Copy,
{
    (
        Svf::highpass_v(fs, V::splat(120.0), V::splat(0.707)),
        Svf::bell_v(fs, V::splat(800.0), V::splat(0.7), V::splat(2.0)),
        IirOversampler::new(Driven::new(shaper, V::splat(gain)), hb),
        cabinet(fs),
    )
}

#[thermite::dispatch(V)]
fn tour<V>(dir: &Path) -> Result<(), hound::Error>
where
    V: FloatVectorWithBits<Element = f32> + TranscendentalMathWithPolicy + RealSpecialMathWithPolicy,
    <V::Bits as GenericVector>::Element: NumCast,
    <V::Unsigned as GenericVector>::Element: NumCast,
    V::Bits: VectorIndices<V>,
{
    let notes = song::bach_prelude_c(76.0);
    let mut dry = song::render::<V>(&notes, RATE);
    // A 0.5 peak, so the drives below mean the same whatever the arrangement's density.
    let peak = dry.iter().fold(0.0f32, |m, s| m.max(s.abs()));
    for s in &mut dry {
        *s *= 0.5 / peak;
    }
    let tail = vec![0.0f32; 2 * RATE as usize];
    dry.extend_from_slice(&tail);
    write(dir, "prelude_dry.wav", &dry, &dry)?;

    let hb = halfband_coefs::<f32, HB>(0.02);
    let fs2 = V::splat(2.0 * RATE as f32);
    let one = V::ONE;

    let mut node = IirOversampler::new(Driven::new(Algebraic(one), V::splat(4.0)), hb);
    stage(dir, "prelude_drive_algebraic", &mut node, &dry)?;

    let mut node = IirOversampler::new(Driven::new(Tanh(one), V::splat(4.0)), hb);
    stage(dir, "prelude_drive_tanh", &mut node, &dry)?;

    let warm = || {
        let shaper = OddEven {
            odd: Asymmetric::new(Algebraic(one), V::splat(1.0), V::splat(2.5)),
            even: AlgebraicEven(one),
            amount: V::splat(0.15),
        };
        (
            IirOversampler::new(Driven::new(shaper, V::splat(3.0)), hb),
            FirstOrder::dcblock_v(V::splat(RATE as f32), V::splat(10.0)),
        )
    };
    let mut node = warm();
    let warmed = stage(dir, "prelude_asymmetric_even", &mut node, &dry)?;

    let q = V::splat(0.7);
    let mut node = IirOversampler::new(
        Emphasis::high(fs2, V::splat(3000.0), q, V::splat(4.0), Driven::new(Algebraic(one), V::splat(2.0))),
        hb,
    );
    stage(dir, "prelude_emphasis_bright", &mut node, &dry)?;

    let mut node = IirOversampler::new(
        Emphasis::low(fs2, V::splat(300.0), q, V::splat(4.0), Driven::new(Algebraic(one), V::splat(2.0))),
        hb,
    );
    stage(dir, "prelude_emphasis_dark", &mut node, &dry)?;

    let fs = V::splat(RATE as f32);
    let comp = |threshold: f32, ratio: f32, topology| {
        Compressor::new(
            fs,
            V::splat(threshold),
            V::splat(ratio),
            V::splat(6.0),
            V::splat(0.005),
            V::splat(0.12),
            topology,
            Link::Independent,
        )
    };
    let mut c = comp(-24.0, 4.0, Topology::FeedForward);
    stage(dir, "prelude_comp_feedforward", &mut c, &dry)?;

    let mut c = comp(-24.0, 4.0, Topology::Feedback);
    stage(dir, "prelude_comp_feedback", &mut c, &dry)?;

    let mut c = comp(-30.0, -1.0, Topology::FeedForward);
    stage(dir, "prelude_comp_negative", &mut c, &dry)?;

    // Pedal into a cabinet, on the prelude and on the power-chord riff. Only the shaper
    // and the drive change between files.
    let lopsided = Asymmetric::new(Algebraic(one), V::splat(1.0), V::splat(3.0));
    let mut riff = song::render::<V>(&song::power_riff(132.0), RATE);
    let peak = riff.iter().fold(0.0f32, |m, s| m.max(s.abs()));
    for s in &mut riff {
        *s *= 0.5 / peak;
    }
    riff.extend_from_slice(&tail);
    write(dir, "riff_dry.wav", &riff, &riff)?;
    let mut node = cabinet(fs);
    stage(dir, "riff_clean_cab", &mut node, &riff)?;
    for (piece, x) in [("prelude", &dry), ("riff", &riff)] {
        let mut node = pedal(fs, hb, Algebraic(one), 10.0);
        stage(dir, &format!("{piece}_pedal_overdrive_algebraic"), &mut node, x)?;
        let mut node = pedal(fs, hb, Tanh(one), 10.0);
        stage(dir, &format!("{piece}_pedal_overdrive_tanh"), &mut node, x)?;
        let mut node = pedal(fs, hb, lopsided, 10.0);
        stage(dir, &format!("{piece}_pedal_overdrive_asymmetric"), &mut node, x)?;
        let mut node = pedal(fs, hb, lopsided, 40.0);
        stage(dir, &format!("{piece}_pedal_distortion"), &mut node, x)?;
    }

    let base = FdnParams::<f32>::room();
    let allpass = FdnParams {
        loop_allpass: 3,
        loop_allpass_gain: 0.6,
        ..base
    };
    let moving = FdnParams {
        loop_allpass_depth: 0.3,
        loop_allpass_rate: 0.7,
        decay_jitter: 0.15,
        jitter_rate: 0.3,
        ..allpass
    };
    for (name, params) in [
        ("prelude_fdn_room.wav", &base),
        ("prelude_fdn_room_allpass.wav", &allpass),
        ("prelude_fdn_room_allpass_mod.wav", &moving),
    ] {
        let (l, r) = room::<V>(params, &dry);
        write(dir, name, &l, &r)?;
    }

    let mut c = comp(-24.0, 4.0, Topology::FeedForward);
    let squeezed: Vec<f32> = warmed.iter().map(|&s| c.tick(V::splat(s)).extract::<0>()).collect();
    let (l, r) = room::<V>(&moving, &squeezed);
    write(dir, "prelude_chain.wav", &l, &r)?;
    Ok(())
}
