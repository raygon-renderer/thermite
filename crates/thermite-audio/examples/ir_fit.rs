//! Fits the feedback delay network to a measured impulse response and renders the
//! measurement, the fitted network and a hybrid of the two, for listening side by side.
//!
//! ```text
//! cargo run -p thermite-audio --example ir_fit --release --features realfft
//! cargo run -p thermite-audio --example ir_fit --release --features realfft -- path/to/ir.wav [out_dir]
//! ```
//!
//! The input is a mono or stereo WAV (integer or float, any rate, default
//! `reference/freesound_community-forest-impulse-response_5-84738.wav`), treated as
//! one source to one or two ears. Cleanup: resampled to 48 kHz, cut to start 1 ms
//! before its onset, and a fade-out at the end (blocks more than 6 dB under the
//! response's final floor) trimmed so it does not read as a lower noise floor.
//!
//! Analysis, printed: the mixing time (echo density, at least 20 ms), per octave the
//! late decay fitted from the mixing time on (decay times, noise floor, where the
//! decay meets the noise), the network built from those decay times
//! (`Fdn::set_octave_t30`), its own response fitted the same way, and the tone
//! correction that matches its band energies to the measurement's from the mixing
//! time on (an `OctaveEq` per ear). Octaves reaching past the source's original
//! Nyquist frequency carry no measured content and copy their neighbour's decay and
//! correction. Octaves inside it whose decay is not measurable (at or under the noise
//! floor) copy a neighbour's decay and take the raw late energy ratio as correction.
//!
//! Writes stereo 48 kHz float WAVs (default directory `renders/`):
//! - `irfit_ir.wav`, `irfit_fdn_ir.wav`, `irfit_hybrid_ir.wav`: the cleaned
//!   measurement, the corrected network's impulse response, and the hybrid (the
//!   measurement up to the mixing time, a 20 ms power-complementary crossfade, the
//!   network after: no noise floor, and a tail past the end of the measurement). One
//!   gain for all three, so levels compare.
//! - `irfit_velvet_ir.wav`, `irfit_hybrid_velvet_ir.wav`: filtered velvet noise fitted
//!   through the same band decays (`fit::fit_velvet`), alone and as the hybrid's tail.
//!   Same gain as the three above.
//! - `irfit_strum_ir.wav`, `irfit_strum_fdn.wav`, `irfit_strum_hybrid.wav`,
//!   `irfit_strum_hybrid_velvet.wav`: a guitar strum convolved with the measurement,
//!   through the network and equalizer (tail only), and convolved with the two
//!   hybrids. One gain for all four.
//!
//! Also prints each real-time path's cost (wall clock, one run, so a few percent of
//! noise): the head convolution, the network, the equalizer, the velvet tail, and the
//! whole measurement convolved for scale.

use std::path::{Path, PathBuf};

use num_traits::NumCast;
use thermite::math::TranscendentalMathWithPolicy;
use thermite::prelude::*;
use thermite_dsp::conv::{SparseFir, Tap, Upols};
use thermite_dsp::node::{Node, OwnedBlock, process_block};
use thermite_dsp::resample::resample;
use thermite_audio::reverb::fdn::{Fdn, FdnParams, OCTAVE_BANDS, OwnedFdn, octave_centers};
use thermite_audio::reverb::fit::{
    DecayFit, DecayFitOptions, MixingOptions, fit_octave_decays, fit_velvet, mixing_time, octave_eq_band_gains_db, octave_eq_for_band_gains, onset,
    tone_correction_db,
};
use thermite_audio::reverb::analysis;
use thermite_audio::reverb::geq::{OctaveEq, active_bands};
use thermite_audio::reverb::velvet::fvn::Fvn;
use thermite_audio::synths::pluck::{Strum, render_strum, strum_buffer_len};

const RATE: u32 = 48_000;
const FS: f64 = RATE as f64;
/// Seconds of network response rendered for fitting and for the hybrid.
const RESPONSE: f64 = 2.5;
/// Half the crossfade between measurement and network, in seconds.
const FADE: f64 = 0.01;
/// Shortest mixing time used, in seconds. A stationary background (wind, hiss) reads as
/// diffuse to the echo density, so on a noisy measurement it can report the mixing
/// time far too early.
const MIN_MIX: f64 = 0.08;
/// Filtered velvet segments (a multiple of every backend's f32 lane count) and their
/// coloration order.
const VELVET_SEGMENTS: usize = 16;
const VELVET_ORDER: usize = 12;
/// Velvet pulses per second at the start and end of the tail: sparse, for the
/// forest's scattered texture.
const VELVET_DENSITY: [f64; 2] = [1500.0, 800.0];

type Bands = [Option<DecayFit>; OCTAVE_BANDS];

fn main() -> Result<(), hound::Error> {
    let mut args = std::env::args().skip(1);
    let input = args.next().map_or_else(
        || PathBuf::from("reference/freesound_community-forest-impulse-response_5-84738.wav"),
        PathBuf::from,
    );
    let dir = args.next().map_or_else(|| PathBuf::from("renders"), PathBuf::from);
    std::fs::create_dir_all(&dir)?;
    let (ir, source_rate) = load(&input)?;
    let out_dir: &Path = &dir;
    let ir: &[Vec<f64>; 2] = &ir;
    thermite::dispatch_dyn!(for<S> |ir: &[Vec<f64>; 2], source_rate: f64, out_dir: &Path| -> Result<(), hound::Error> {
        run::<f32xN>(ir, source_rate, out_dir)
    })
}

/// The cleaned impulse response, one `Vec` per ear (a mono file is used for both), and
/// the file's sample rate.
fn load(path: &Path) -> Result<([Vec<f64>; 2], f64), hound::Error> {
    let mut reader = hound::WavReader::open(path)?;
    let spec = reader.spec();
    let samples: Vec<f64> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().map(|s| s.map(|v| v as f64)).collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let scale = 1.0 / (1u64 << (spec.bits_per_sample - 1)) as f64;
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| v as f64 * scale))
                .collect::<Result<_, _>>()?
        }
    };
    let ch = spec.channels as usize;
    let rate = spec.sample_rate as f64;
    let channel = |c: usize| -> Vec<f64> {
        let x: Vec<f64> = samples.iter().skip(c.min(ch - 1)).step_by(ch).copied().collect();
        if spec.sample_rate == RATE { x } else { resample(&x, rate, FS) }
    };
    let mut ears = [channel(0), channel(1)];
    println!(
        "{}: {} channel(s), {} Hz, {:.3} s",
        path.display(),
        ch,
        spec.sample_rate,
        ears[0].len() as f64 / FS
    );

    // Start 1 ms before the earlier ear's onset.
    let start = ears
        .iter()
        .filter_map(|x| onset(x))
        .min()
        .unwrap_or(0)
        .saturating_sub(RATE as usize / 1000);
    // Trim a closing fade: 10 ms blocks more than 6 dB under the median block of the
    // last quarter.
    let block = RATE as usize / 100;
    let end = ears
        .iter()
        .map(|x| {
            let energies: Vec<f64> = x.chunks(block).map(|c| c.iter().map(|v| v * v).sum::<f64>() / c.len() as f64).collect();
            let mut last = energies[energies.len() * 3 / 4..].to_vec();
            last.sort_by(f64::total_cmp);
            let floor = last[last.len() / 2];
            let keep = energies.iter().rposition(|&e| e >= 0.25 * floor).map_or(energies.len(), |i| i + 1);
            (keep * block).min(x.len())
        })
        .max()
        .unwrap_or(0);
    for x in &mut ears {
        let end = end.min(x.len());
        *x = x[start..end].to_vec();
    }
    println!(
        "cleaned: from {:.1} ms, {:.3} s long",
        1e3 * start as f64 / FS,
        ears[0].len() as f64 / FS
    );
    Ok((ears, rate))
}

/// Writes `left` / `right` as a stereo float WAV scaled by `gain`.
fn write(dir: &Path, name: &str, left: &[f64], right: &[f64], gain: f64) -> Result<(), hound::Error> {
    let spec = hound::WavSpec {
        channels: 2,
        sample_rate: RATE,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let path = dir.join(name);
    let mut w = hound::WavWriter::create(&path, spec)?;
    for (l, r) in left.iter().zip(right) {
        w.write_sample((l * gain) as f32)?;
        w.write_sample((r * gain) as f32)?;
    }
    w.finalize()?;
    println!("wrote {}", path.display());
    Ok(())
}

/// Gain putting the loudest of `signals` at -1 dBFS.
fn peak_gain(signals: &[&[f64]]) -> f64 {
    let peak = signals
        .iter()
        .flat_map(|s| s.iter())
        .fold(0.0f64, |m, v| m.max(v.abs()));
    if peak > 0.0 { 10f64.powf(-1.0 / 20.0) / peak } else { 1.0 }
}

/// Band fits with the bands reaching past the source's Nyquist frequency (no measured
/// content) cleared.
fn fit_bands(h: &[f64], from: usize, source_rate: f64) -> Bands {
    let options = DecayFitOptions {
        onset: Some(from),
        ..DecayFitOptions::default()
    };
    let mut fits = fit_octave_decays(h, FS, &options);
    for (b, fc) in octave_centers::<f64>().into_iter().enumerate() {
        if fc * std::f64::consts::SQRT_2 > 0.5 * source_rate {
            fits[b] = None;
        }
    }
    fits
}

/// Mono `x` convolved with the stereo response `ir` (streaming, uniformly partitioned).
#[inline(always)]
fn convolve<V>(ir: &[Vec<f64>; 2], x: &[f32]) -> [Vec<f64>; 2]
where
    V: FloatVectorWithBits<Element = f32> + TranscendentalMathWithPolicy,
    <V::Bits as GenericVector>::Element: NumCast,
{
    const BLOCK: usize = 256;
    let len = ir[0].len();
    let mut frames = vec![0.0f32; 2 * len];
    for t in 0..len {
        frames[2 * t] = ir[0][t] as f32;
        frames[2 * t + 1] = ir[1][t] as f32;
    }
    let mut conv = OwnedBlock::new(Upols::<V, _>::with_real_fft(BLOCK, len, 2));
    let (node, buf) = conv.parts();
    node.set_ir_frames(buf, &frames);
    // The streaming adapter lags one block: pad the input and drop the lead.
    let mut input = x.to_vec();
    input.resize(x.len() + BLOCK, 0.0);
    let mut out = vec![0.0f32; 2 * input.len()];
    conv.process(&input, &mut out);
    let ear = |c: usize| out.iter().skip(2 * BLOCK + c).step_by(2).map(|&v| v as f64).collect();
    [ear(0), ear(1)]
}

/// Seconds `Upols` (realfft) takes to stream `x` through `ir`, setup excluded.
#[inline(always)]
fn time_upols<V>(ir: &[Vec<f64>; 2], x: &[f32]) -> f64
where
    V: FloatVectorWithBits<Element = f32> + TranscendentalMathWithPolicy,
    <V::Bits as GenericVector>::Element: NumCast,
{
    time_upols_with::<V, _>(Upols::<V, _>::with_real_fft(256, ir[0].len(), 2), ir, x)
}

/// [`time_upols`] on thermite-fft's single-transform backend.
#[cfg(feature = "thermite-fft")]
#[inline(always)]
fn time_upols_thermite<V>(ir: &[Vec<f64>; 2], x: &[f32]) -> f64
where
    V: FloatVectorWithBits<Element = f32> + TranscendentalMathWithPolicy,
    <V::Bits as GenericVector>::Element: NumCast,
{
    let fft = thermite_dsp::conv::ThermiteFft::<f32>::new(512);
    time_upols_with::<V, _>(Upols::<V, _>::new(fft, 256, ir[0].len(), 2), ir, x)
}

#[inline(always)]
fn time_upols_with<V, F>(node: Upols<V, F>, ir: &[Vec<f64>; 2], x: &[f32]) -> f64
where
    V: FloatVectorWithBits<Element = f32> + TranscendentalMathWithPolicy,
    F: thermite_dsp::conv::FftBackend<f32>,
{
    let mut conv = OwnedBlock::new(node);
    let (node, buf) = conv.parts();
    for (c, h) in ir.iter().enumerate() {
        let h: Vec<f32> = h.iter().map(|&v| v as f32).collect();
        node.set_ir(buf, c, &h);
    }
    let mut out = vec![0.0f32; 2 * x.len()];
    let clock = std::time::Instant::now();
    conv.process(x, &mut out);
    clock.elapsed().as_secs_f64()
}

/// Seconds `LaneUpols` (thermite-fft, inputs in lanes, lane-batched transforms) takes
/// to stream `inputs` sources, each `x` through its own copy of `ir`, into one stereo
/// pair, setup excluded.
#[cfg(feature = "thermite-fft")]
#[inline(always)]
fn time_lane_upols<V>(ir: &[Vec<f64>; 2], x: &[f32], inputs: usize) -> f64
where
    V: LaneVec<Element = f32>,
{
    let len = ir[0].len();
    let mut conv = OwnedBlock::new(thermite_dsp::conv::LaneUpols::<V>::new(256, len, inputs, 2));
    let (node, buf) = conv.parts();
    for (c, h) in ir.iter().enumerate() {
        let h: Vec<f32> = h.iter().map(|&v| v as f32).collect();
        for i in 0..inputs {
            node.set_ir(buf, c, i, &h);
        }
    }
    let mut frames = vec![0.0f32; inputs * x.len()];
    for (t, &v) in x.iter().enumerate() {
        frames[t * inputs..(t + 1) * inputs].fill(v);
    }
    let mut out = vec![0.0f32; 2 * x.len()];
    let clock = std::time::Instant::now();
    conv.process(&frames, &mut out);
    clock.elapsed().as_secs_f64()
}

/// The vector bounds `LaneUpols` needs, when it is built.
#[cfg(feature = "thermite-fft")]
trait LaneVec: thermite_complex::RealFloatVector {}
#[cfg(feature = "thermite-fft")]
impl<T: thermite_complex::RealFloatVector> LaneVec for T {}
#[cfg(not(feature = "thermite-fft"))]
trait LaneVec {}
#[cfg(not(feature = "thermite-fft"))]
impl<T> LaneVec for T {}

#[thermite::dispatch(V)]
fn run<V>(ir: &[Vec<f64>; 2], source_rate: f64, dir: &Path) -> Result<(), hound::Error>
where
    V: FloatVectorWithBits<Element = f32> + TranscendentalMathWithPolicy + LaneVec,
    <V::Bits as GenericVector>::Element: NumCast,
    V::Bits: VectorIndices<V>,
{
    let fc = octave_centers::<f64>();

    // Mixing time: the later ear's, at least MIN_MIX.
    let detected = ir
        .iter()
        .filter_map(|h| mixing_time(h, FS, &MixingOptions::default()))
        .max()
        .unwrap_or(0);
    let mix = detected.max((MIN_MIX * FS) as usize);
    println!(
        "mixing time {:.1} ms (echo density says {:.1} ms)",
        1e3 * mix as f64 / FS,
        1e3 * detected as f64 / FS
    );

    // Late decay per band and ear, from the mixing time on.
    let ir_fits = [fit_bands(&ir[0], mix, source_rate), fit_bands(&ir[1], mix, source_rate)];
    let mut t30 = [0.0f64; OCTAVE_BANDS];
    let mut have = [false; OCTAVE_BANDS];
    for b in 0..OCTAVE_BANDS {
        let ts: Vec<f64> = ir_fits.iter().filter_map(|f| f[b].and_then(|f| f.t30())).collect();
        if !ts.is_empty() {
            t30[b] = ts.iter().sum::<f64>() / ts.len() as f64;
            have[b] = true;
        }
    }
    // Bands without a measurement copy the nearest measured band.
    for b in 0..OCTAVE_BANDS {
        if !have[b] {
            let near = (0..OCTAVE_BANDS)
                .filter(|&k| have[k])
                .min_by_key(|&k| k.abs_diff(b))
                .expect("some band measured");
            t30[b] = t30[near];
        }
    }
    println!("band     T30 L/R (s)    slopes L | R (T60 s @ level dB)              floor meets decay L/R (ms)");
    for b in 0..OCTAVE_BANDS {
        let desc = |f: &Option<DecayFit>| match f {
            Some(f) => {
                let s: Vec<String> = f
                    .slopes()
                    .iter()
                    .map(|s| format!("{:.2}@{:.0}", s.t60, 10.0 * s.level.log10()))
                    .collect();
                s.join(" ")
            }
            None => "-".into(),
        };
        let cross = |f: &Option<DecayFit>| {
            f.and_then(|f| f.noise_crossing().map(|n| format!("{:.0}", 1e3 * (n + f.onset) as f64 / FS)))
                .unwrap_or_else(|| "-".into())
        };
        let t = |f: &Option<DecayFit>| f.and_then(|f| f.t30()).map_or("-".into(), |t| format!("{t:.2}"));
        println!(
            "{:>7.0}  {:>5}/{:<5}  {:<22} | {:<22}  {}/{}",
            fc[b],
            t(&ir_fits[0][b]),
            t(&ir_fits[1][b]),
            desc(&ir_fits[0][b]),
            desc(&ir_fits[1][b]),
            cross(&ir_fits[0][b]),
            cross(&ir_fits[1][b])
        );
    }

    // The network, with the measured late decays. Total line delay at least the longest
    // decay time keeps the modes overlapping (Carpentier et al. 2014, section 2.5).
    // Under it the tail rings metallic. The diffuser makes the first passes dense,
    // where long lines alone flutter.
    let params = FdnParams::<f32> {
        delay: [0.03, 0.07],
        diffusion: 3,
        diffusion_time: 0.02,
        ..FdnParams::room()
    };
    let lines = 4 * V::LANES;
    let mean_delay = 0.5 * (params.delay[0] + params.delay[1]) as f64;
    println!(
        "network: {lines} lines, total delay about {:.2} s against a longest T30 of {:.2} s",
        lines as f64 * mean_delay,
        t30.iter().fold(0.0f64, |m, &t| m.max(t))
    );
    let make_net = || {
        let mut net = Fdn::<V, 4>::new(RATE, &params);
        net.set_octave_t30(RATE, t30.map(|t| t as f32));
        OwnedFdn::new(net)
    };
    let len = (RESPONSE * FS) as usize;
    let mut owned = make_net();
    let (mut fl, mut fr) = (vec![0.0f64; len], vec![0.0f64; len]);
    for t in 0..len {
        let (l, r) = owned.tick_stereo(if t == 0 { 1.0 } else { 0.0 });
        (fl[t], fr[t]) = (l as f64, r as f64);
    }
    let fdn_fits = [fit_bands(&fl, mix, source_rate), fit_bands(&fr, mix, source_rate)];

    // Tone correction per ear, as an equalizer with one lane per ear.
    let mut eq_gains = [V::ZERO; OCTAVE_BANDS];
    let mut lanes = [[0.0f32; OCTAVE_BANDS]; 2];
    for ear in 0..2 {
        let mut band = tone_correction_db(&ir_fits[ear], &fdn_fits[ear]);
        // Bands the source covers but with no usable decay: the measurement there is
        // background, not reverb, so the decay sits under it. The raw late energy
        // ratio less the 10 dB a fitted decay must clear the noise by.
        let h = [&ir[0], &ir[1]][ear];
        let f = [&fl, &fr][ear];
        for (b, fc) in fc.iter().enumerate() {
            let covered = fc * std::f64::consts::SQRT_2 <= 0.5 * source_rate && b < active_bands::<f64>(RATE);
            if ir_fits[ear][b].is_none() && covered {
                let late = |x: &[f64]| {
                    analysis::band(x, FS, fc / std::f64::consts::SQRT_2, fc * std::f64::consts::SQRT_2)[mix..]
                        .iter()
                        .map(|v| v * v)
                        .sum::<f64>()
                };
                band[b] = 10.0 * (late(h) / late(f)).log10() - 10.0;
            }
        }
        let gains = octave_eq_for_band_gains(RATE, &band, 4);
        let got = octave_eq_band_gains_db(RATE, &gains);
        println!(
            "ear {ear}: band targets {:?}\n       achieved {:?}",
            band.map(|v| (v * 10.0).round() / 10.0),
            got.map(|v| (v * 10.0).round() / 10.0)
        );
        for b in 0..OCTAVE_BANDS {
            lanes[ear][b] = gains[b] as f32;
        }
    }
    let mut lane_buf = vec![0.0f32; V::LANES];
    for b in 0..OCTAVE_BANDS {
        lane_buf[0] = lanes[0][b];
        lane_buf[1] = lanes[1][b];
        eq_gains[b] = V::from_slice(&lane_buf);
    }
    print!("tone correction L (dB):");
    for g in &lanes[0] {
        print!(" {g:+.1}");
    }
    print!("\ntone correction R (dB):");
    for g in &lanes[1] {
        print!(" {g:+.1}");
    }
    println!();
    let eq = OctaveEq::<V>::with_lane_gains(RATE, eq_gains);
    let stereo_eq = |eq: &mut OctaveEq<V>, l: f32, r: f32, buf: &mut [f32]| -> (f32, f32) {
        buf[0] = l;
        buf[1] = r;
        let y = eq.tick(V::from_slice(buf));
        (y.extractv(0), y.extractv(1))
    };

    // The corrected network's impulse response, and the hybrid.
    let mut e = eq;
    let (mut cl, mut cr) = (vec![0.0f64; len], vec![0.0f64; len]);
    for t in 0..len {
        let (l, r) = stereo_eq(&mut e, fl[t] as f32, fr[t] as f32, &mut lane_buf);
        (cl[t], cr[t]) = (l as f64, r as f64);
    }
    let fade = (FADE * FS) as usize;
    let hybrid: [Vec<f64>; 2] = [(&ir[0], &cl), (&ir[1], &cr)].map(|(m, n)| {
        (0..len)
            .map(|t| {
                // Power-complementary: sin^2 + cos^2 = 1 across mix +- fade.
                let x = ((t as f64 - (mix as f64 - fade as f64)) / (2 * fade) as f64).clamp(0.0, 1.0);
                let (w_in, w_out) = ((0.5 * std::f64::consts::PI * x).sin(), (0.5 * std::f64::consts::PI * x).cos());
                w_out * m.get(t).copied().unwrap_or(0.0) + w_in * n[t]
            })
            .collect()
    });
    // Filtered velvet noise through the same band fits, one fit per ear (different
    // seeds), faded in across the same crossfade as the network.
    let velvet_design = |ear: usize| {
        fit_velvet::<f32, VELVET_SEGMENTS, VELVET_ORDER>(
            &ir_fits[ear],
            FS,
            mix - fade,
            len,
            VELVET_DENSITY,
            2 * fade,
            40 + ear as u64,
        )
    };
    let designs = [velvet_design(0), velvet_design(1)];
    let make_velvet = |ear: usize| {
        let d = &designs[ear];
        let taps: [[Vec<Tap<f32>>; 1]; VELVET_SEGMENTS] = core::array::from_fn(|s| [d.taps[s].clone()]);
        OwnedBlock::new(Fvn::<V, _, VELVET_SEGMENTS, VELVET_ORDER>::new(
            RATE,
            SparseFir::new(taps, 64),
            &d.coefs,
            &d.gains,
        ))
    };
    let pulses: usize = designs[0].taps.iter().map(|t| t.len()).sum();
    println!(
        "velvet: {VELVET_SEGMENTS} segments, order {VELVET_ORDER}, {pulses} pulses per ear, {:.0} -> {:.0} pulses/s",
        VELVET_DENSITY[0], VELVET_DENSITY[1]
    );
    let run_velvet = |ear: usize, x: &[f32]| -> Vec<f64> {
        let mut v = make_velvet(ear);
        let lag = v.latency();
        let mut input = x.to_vec();
        input.resize(x.len() + lag, 0.0);
        let mut out = vec![0.0f32; input.len()];
        v.process(&input, &mut out);
        out[lag..].iter().map(|&s| s as f64).collect()
    };
    let mut impulse = vec![0.0f32; len];
    impulse[0] = 1.0;
    let vel = [run_velvet(0, &impulse), run_velvet(1, &impulse)];
    let hybrid_velvet: [Vec<f64>; 2] = [(&ir[0], &vel[0]), (&ir[1], &vel[1])].map(|(m, v)| {
        (0..len)
            .map(|t| {
                let x = ((t as f64 - (mix as f64 - fade as f64)) / (2 * fade) as f64).clamp(0.0, 1.0);
                (0.5 * std::f64::consts::PI * x).cos() * m.get(t).copied().unwrap_or(0.0) + v[t]
            })
            .collect()
    });

    let g = peak_gain(&[&ir[0], &ir[1], &cl, &cr, &hybrid[0], &hybrid[1], &hybrid_velvet[0], &hybrid_velvet[1]]);
    write(dir, "irfit_ir.wav", &ir[0], &ir[1], g)?;
    write(dir, "irfit_fdn_ir.wav", &cl, &cr, g)?;
    write(dir, "irfit_hybrid_ir.wav", &hybrid[0], &hybrid[1], g)?;
    write(dir, "irfit_velvet_ir.wav", &vel[0], &vel[1], g)?;
    write(dir, "irfit_hybrid_velvet_ir.wav", &hybrid_velvet[0], &hybrid_velvet[1], g)?;

    // A strum through each, timing the real-time paths.
    let strum = Strum::<f32>::g_major();
    let slen = strum.len(RATE) + (RESPONSE * FS) as usize;
    let mut dry = vec![0.0f32; slen];
    let mut buf = vec![0.0f32; strum_buffer_len::<V>(&strum, RATE)];
    render_strum::<V>(&strum, RATE, &mut buf, &mut dry);
    let conv_ir = convolve::<V>(ir, &dry);
    let conv_hybrid = convolve::<V>(&hybrid, &dry);
    let conv_hybrid_velvet = convolve::<V>(&hybrid_velvet, &dry);

    let head: [Vec<f64>; 2] = [0, 1].map(|c| ir[c][..(mix + fade).min(ir[c].len())].to_vec());
    let clock = std::time::Instant::now();
    let _ = convolve::<V>(&head, &dry);
    let t_head = clock.elapsed().as_secs_f64();
    // The block paths: the network's stereo frames, then the equalizer over rows of
    // one vector (lane 0 left, lane 1 right).
    let mut net = make_net();
    let mut frames = vec![0.0f32; 2 * slen];
    let clock = std::time::Instant::now();
    net.process_stereo(&dry, &mut frames);
    let t_fdn = clock.elapsed().as_secs_f64();
    let mut rows = vec![0.0f32; V::LANES * slen];
    for t in 0..slen {
        rows[t * V::LANES] = frames[2 * t];
        rows[t * V::LANES + 1] = frames[2 * t + 1];
    }
    let mut eqs = [eq];
    let clock = std::time::Instant::now();
    process_block::<V, _>(&mut eqs, &mut rows);
    let t_eq = clock.elapsed().as_secs_f64();
    let sl: Vec<f64> = (0..slen).map(|t| rows[t * V::LANES] as f64).collect();
    let sr: Vec<f64> = (0..slen).map(|t| rows[t * V::LANES + 1] as f64).collect();
    let clock = std::time::Instant::now();
    let _ = [run_velvet(0, &dry), run_velvet(1, &dry)];
    let t_velvet = clock.elapsed().as_secs_f64();
    let clock = std::time::Instant::now();
    let _ = convolve::<V>(&hybrid, &dry);
    let t_full = clock.elapsed().as_secs_f64();
    let audio = slen as f64 / FS;
    println!("cost per stereo instance ({audio:.2} s of audio; % of one core in real time, ns per sample):");
    for (name, t) in [
        (format!("head convolution ({:.0} ms)", 1e3 * (mix + fade) as f64 / FS), t_head),
        ("network (32 lines)".into(), t_fdn),
        ("tone equalizer".into(), t_eq),
        ("velvet tail (2 ears)".into(), t_velvet),
        (format!("full convolution ({:.1} s, for scale)", len as f64 / FS), t_full),
    ] {
        println!("  {name:<36} {:6.3}%  {:7.1} ns", 100.0 * t / audio, 1e9 * t / slen as f64);
    }
    // Convolution engines, process only (block 256, FFT 512), per source.
    println!("convolution per stereo source, process only (% of one core, ns per sample):");
    let mut rows: Vec<(String, f64)> = Vec::new();
    for (what, h) in [("head", &head), ("full", &hybrid)] {
        rows.push((format!("{what}: Upols, realfft"), time_upols::<V>(h, &dry)));
        #[cfg(feature = "thermite-fft")]
        {
            rows.push((format!("{what}: Upols, thermite-fft"), time_upols_thermite::<V>(h, &dry)));
            rows.push((format!("{what}: LaneUpols, 1 source"), time_lane_upols::<V>(h, &dry, 1)));
            let n = V::LANES;
            rows.push((
                format!("{what}: LaneUpols, {n} sources (per source)"),
                time_lane_upols::<V>(h, &dry, n) / n as f64,
            ));
        }
    }
    for (name, t) in rows {
        println!("  {name:<36} {:6.3}%  {:7.1} ns", 100.0 * t / audio, 1e9 * t / slen as f64);
    }
    let g = peak_gain(&[
        &conv_ir[0],
        &conv_ir[1],
        &sl,
        &sr,
        &conv_hybrid[0],
        &conv_hybrid[1],
        &conv_hybrid_velvet[0],
        &conv_hybrid_velvet[1],
    ]);
    write(dir, "irfit_strum_ir.wav", &conv_ir[0], &conv_ir[1], g)?;
    write(dir, "irfit_strum_fdn.wav", &sl, &sr, g)?;
    write(dir, "irfit_strum_hybrid.wav", &conv_hybrid[0], &conv_hybrid[1], g)?;
    write(
        dir,
        "irfit_strum_hybrid_velvet.wav",
        &conv_hybrid_velvet[0],
        &conv_hybrid_velvet[1],
        g,
    )?;
    Ok(())
}
