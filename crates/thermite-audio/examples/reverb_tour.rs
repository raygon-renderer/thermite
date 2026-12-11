//! A guitar strum through every reverb in the crate, for listening side by side.
//!
//! ```text
//! cargo run -p thermite-audio --example reverb_tour --release --features realfft
//! cargo run -p thermite-audio --example reverb_tour --release --features realfft -- path/to/out_dir
//! ```
//!
//! Writes stereo 48 kHz float WAVs (default directory `renders/`), each one strum of
//! open G major (the anti-flashbang cue: extended Karplus-Strong strings 75 ms apart)
//! followed by the tail:
//!
//! - `tour_dry.wav`: the strum alone.
//! - `tour_pluck.wav`: the same chord on `Pluck` strings, dry.
//! - `tour_schroeder.wav`: Schroeder 1962, four combs (29.7 / 37.1 / 41.1 / 43.7 ms)
//!   and two allpasses (5 / 1.7 ms, gain 0.7), 2 s decay. Mono tail.
//! - `tour_moorer.wav`: Moorer 1979, six lowpass combs and an allpass, 2 s. Mono tail.
//! - `tour_freeverb.wav`: Jezar's Freeverb at its default settings.
//! - `tour_fdn_room.wav`: the feedback delay network ("Freeverb+": parallel combs mixed
//!   by a Hadamard matrix, per-band decay) at its room preset: 1.2 / 1.0 / 0.6 s, 15-40
//!   ms lines, 0.3 ms of modulation. Two vectors of lines: 16 lines at 8 lanes (AVX2).
//! - `tour_fdn_short.wav`: the same network at its short preset (band decays 0.1 / 0.3
//!   / 0.35 s) on 6-18 ms lines, unmodulated.
//! - `tour_fdn_room_diffused.wav`: the room preset with a three-stage feedforward
//!   diffuser (5 / 10 / 20 ms) in front of the lines: dense from the first echoes.
//! - `tour_fdn_room_coherent.wav`: the room preset with its two outputs mixed to SADIE
//!   II D1's diffuse-field interaural coherence (coherent lows, uncorrelated highs, where the
//!   plain FDN is uncorrelated at all frequencies). For headphones.
//! - `tour_fdn_hall_shelves.wav` / `tour_fdn_hall_octave.wav`: 30-70 ms lines with
//!   octave decays 2.2 2.4 2.2 2.0 1.9 1.8 1.6 1.2 0.8 0.5 s (31 Hz to 16 kHz), through
//!   the three shelf bands (DC, median, Nyquist) and through the two-stage octave EQ.
//! - `tour_fdn_hall_all.wav`: the octave hall with the diffuser and the coherence mix.
//! - `tour_plate.wav`: Dattorro's plate at Table 1 settings.
//! - `tour_noise_ir.wav`: convolution with a three-band decaying noise impulse response
//!   (decays 0.1 / 0.3 / 0.35 s), one decorrelated IR per ear.
//! - `tour_noise_ir_hall.wav`: the same with longer decays (1.6 / 1.3 / 0.8 s) and the
//!   power-complementary crossover.
//! - `tour_noise_ir_cathedral.wav`: decays 3.2 / 2.6 / 1.5 s (about 4.8 s of response)
//!   through the non-uniformly partitioned convolver, with 2 s more tail than the other
//!   files. Prints its partitioning and cost.
//! - `tour_velvet.wav`: velvet noise (2400 pulses/s, 1 s decay) as a sparse FIR.
//! - `tour_band_velvet.wav`: the same noise IR rebuilt from velvet noise (band
//!   filters on the input, three sparse sums per ear).
//! - `tour_dark_velvet.wav`: dark velvet noise, rectangular pulses of 1-15 samples.
//! - `tour_ivn.wav`: the interleaved velvet noise reverberator (4 branches per ear,
//!   1.2 / 1.0 / 0.6 s).
//! - `tour_fvn.wav`: filtered velvet noise fitted to the hall noise IR (8 segments,
//!   10th-order coloration, 4 allpasses).
//! - `tour_early_fdn.wav`: random scatterer early reflections over the FDN short tail.
//! - `tour_moorer_early.wav`: Moorer's Boston Symphony Hall taps over his late combs.
//!
//! Every wet signal is scaled to half the dry signal's energy (-3 dB) before mixing, so
//! the files compare the reverbs' character rather than their gain, and each file is
//! normalized to a -1 dBFS peak.

use std::path::{Path, PathBuf};

use num_traits::NumCast;
use thermite::math::{TranscendentalMath, TranscendentalMathWithPolicy};
use thermite::prelude::*;
use thermite_dsp::conv::{CostModel, Nupols, Partitioning, RealFft, SparseFir, Tap, Upols};
use thermite_dsp::node::{BlockSliceNode, Borrowed, Node, Owned, OwnedBlock, SliceNode};
use thermite_audio::reverb::coherence::{CoherenceDesign, CoherenceMix};
use thermite_audio::reverb::early::{moorer_taps, scatter_taps};
use thermite_audio::reverb::fdn::{Fdn, FdnParams, OCTAVE_BANDS, OwnedFdn, octave_centers};
use thermite_audio::reverb::freeverb::{Freeverb, OwnedFreeverb};
use thermite_audio::reverb::ir::{self, Crossover, NoiseIr};
use thermite_audio::reverb::nearest_prime;
use thermite_audio::reverb::plate::{OwnedPlate, Plate, PlateParams};
use thermite_audio::reverb::schroeder::{Schroeder, moorer};
use thermite_audio::reverb::velvet::band::{BandSplit, BandVelvet, band_velvet};
use thermite_audio::reverb::velvet::dark::{DarkVelvet, split_by_width};
use thermite_audio::reverb::velvet::fvn::{Fvn, fit};
use thermite_audio::reverb::velvet::ivn::{Ivn, IvnParams, ivn_taps};
use thermite_audio::reverb::velvet::{VelvetParams, dark_velvet, decay, onset, velvet_reverb};
use thermite_audio::spatial::binaural::{HrirSet, area_weights};
use thermite_audio::synths::pluck::{Pluck, Strum, render_strum, strum_buffer_len};

const RATE: u32 = 48_000;
/// Seconds of tail after the strum.
const TAIL: f32 = 3.0;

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
    let gain = if peak > 0.0 {
        10f32.powf(-1.0 / 20.0) / peak
    } else {
        1.0
    };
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

/// Runs a mono-in, mono-out node over `x`, one instance in lane 0.
#[inline(always)]
fn mono<V: FloatVector<Element = f32>, N: Node<V>>(node: &mut N, x: &[f32]) -> Vec<f32> {
    x.iter().map(|&s| node.tick(V::splat(s)).extract::<0>()).collect()
}

#[thermite::dispatch(V)]
fn tour<V>(dir: &Path) -> Result<(), hound::Error>
where
    V: FloatVectorWithBits<Element = f32> + TranscendentalMathWithPolicy,
    <V::Bits as GenericVector>::Element: NumCast,
    V::Bits: VectorIndices<V>,
{
    let fs = V::splat(RATE as f32);
    let strum = Strum::<f32>::g_major();
    let len = strum.len(RATE) + (TAIL * RATE as f32) as usize;

    // Dry strum.
    let mut dry = vec![0.0f32; len];
    let mut buf = vec![0.0f32; strum_buffer_len::<V>(&strum, RATE)];
    render_strum::<V>(&strum, RATE, &mut buf, &mut dry);
    write(dir, "tour_dry.wav", &dry, &dry)?;

    // `Pluck` strings: the same chord and spacing, each string in its own lane.
    let mut plucked = vec![0.0f32; len];
    let spacing = (strum.spacing * RATE as f32) as usize;
    for (s, &hz) in strum.strings.iter().enumerate() {
        let string = Pluck::new(fs, V::splat(hz), V::splat(0.15), V::splat(0.4));
        let mut sbuf = vec![0.0f32; string.buffer_len()];
        string.excite(&mut sbuf, s as u64);
        let mut node = Borrowed::new(string, &mut sbuf);
        for t in 0..len - s * spacing {
            plucked[t + s * spacing] += node.tick(V::ZERO).extract::<0>();
        }
    }
    write(dir, "tour_pluck.wav", &plucked, &plucked)?;

    // Schroeder: comb lengths from the classic 29.7 / 37.1 / 41.1 / 43.7 ms set, prime.
    let ms = |tenths_of_ms: usize| nearest_prime(tenths_of_ms * RATE as usize / 10_000);
    let combs = [ms(297), ms(371), ms(411), ms(437)];
    let mut schroeder = Owned::new(Schroeder::new(
        fs,
        V::splat(2.0),
        combs,
        [ms(50), ms(17)],
        [V::splat(0.7); 2],
    ));
    let wet = mono(&mut schroeder, &dry);
    let (l, r) = mix(&dry, &wet, &wet);
    write(dir, "tour_schroeder.wav", &l, &r)?;

    let mut moorer_late = Owned::new(moorer::<V>(RATE, V::splat(2.0)));
    let wet = mono(&mut moorer_late, &dry);
    let (l, r) = mix(&dry, &wet, &wet);
    write(dir, "tour_moorer.wav", &l, &r)?;

    // Freeverb with its dry path off. The mix adds the dry signal.
    let mut freeverb = OwnedFreeverb::new(Freeverb::<V>::new(RATE));
    let (mut wl, mut wr) = (Vec::with_capacity(len), Vec::with_capacity(len));
    for &s in &dry {
        let (a, b) = freeverb.tick(V::splat(s), V::splat(s));
        wl.push(a.extract::<0>());
        wr.push(b.extract::<0>());
    }
    let (l, r) = mix(&dry, &wl, &wr);
    write(dir, "tour_freeverb.wav", &l, &r)?;

    // FDN ("Freeverb+"): 2 vectors of lines (16 lines at 8 lanes).
    for (name, params) in [
        ("tour_fdn_room.wav", FdnParams::<f32>::room()),
        ("tour_fdn_short.wav", FdnParams::<f32>::short()),
    ] {
        let mut net = OwnedFdn::new(Fdn::<V, 2>::new(RATE, &params));
        let mut frames = vec![0.0f32; 2 * len];
        net.process_stereo(&dry, &mut frames);
        let wl: Vec<f32> = frames.iter().step_by(2).copied().collect();
        let wr: Vec<f32> = frames.iter().skip(1).step_by(2).copied().collect();
        let (l, r) = mix(&dry, &wl, &wr);
        write(dir, name, &l, &r)?;
    }

    // FDN options: the feedforward diffuser, octave-band decay, stereo coherence.
    let ic = sadie_diffuse_coherence();
    let design = CoherenceDesign::<f32>::fit(RATE, &ic, 6);
    print!("SADIE II D1 diffuse-field coherence (target / fitted):");
    for &(f, c) in ic.iter().step_by(3) {
        print!(" {f:.0} Hz {c:+.2}/{:+.2}", design.coherence(RATE, f));
    }
    println!("; worst fit error {:.3}", design.max_error);
    let room = FdnParams::<f32>::room();
    let hall_rt: [f32; OCTAVE_BANDS] = [2.2, 2.4, 2.2, 2.0, 1.9, 1.8, 1.6, 1.2, 0.8, 0.5];
    let hall = FdnParams::<f32> {
        delay: [0.03, 0.07],
        ..room
    };
    let fc = octave_centers::<f32>();
    let mut sorted = hall_rt;
    sorted.sort_by(f32::total_cmp);
    let hall_shelves = [hall_rt[0], 0.5 * (sorted[4] + sorted[5]), hall_rt[9]];
    let hall_xover = [(fc[0] * fc[1]).sqrt(), (fc[8] * fc[9]).sqrt()];
    for (name, params, octave, coherent) in [
        (
            "tour_fdn_room_diffused.wav",
            FdnParams { diffusion: 3, ..room },
            false,
            false,
        ),
        ("tour_fdn_room_coherent.wav", room, false, true),
        ("tour_fdn_hall_shelves.wav", hall, false, false),
        ("tour_fdn_hall_octave.wav", hall, true, false),
        ("tour_fdn_hall_all.wav", FdnParams { diffusion: 3, ..hall }, true, true),
    ] {
        let mut net = Fdn::<V, 2>::new(RATE, &params);
        if octave {
            net.set_octave_decay(RATE, hall_rt);
        } else if params.delay == hall.delay {
            net.set_decay(RATE, hall_shelves, hall_xover);
        }
        let mut net = OwnedFdn::new(net);
        let mut frames = vec![0.0f32; 2 * len];
        if coherent {
            net.process_stereo_coherent(&mut CoherenceMix::new(&design), &dry, &mut frames);
        } else {
            net.process_stereo(&dry, &mut frames);
        }
        let wl: Vec<f32> = frames.iter().step_by(2).copied().collect();
        let wr: Vec<f32> = frames.iter().skip(1).step_by(2).copied().collect();
        let (l, r) = mix(&dry, &wl, &wr);
        write(dir, name, &l, &r)?;
    }

    let mut plate = OwnedPlate::new(Plate::<V>::new(RATE, PlateParams::default()));
    let (mut wl, mut wr) = (Vec::with_capacity(len), Vec::with_capacity(len));
    for &s in &dry {
        let (a, b) = plate.tick(V::splat(s));
        wl.push(a.extract::<0>());
        wr.push(b.extract::<0>());
    }
    let (l, r) = mix(&dry, &wl, &wr);
    write(dir, "tour_plate.wav", &l, &r)?;

    // Noise impulse responses through the partitioned convolver.
    let bands = NoiseIr::<f32>::three_band(RATE);
    let mut hall = bands;
    hall.rt = [1.6, 1.3, 0.8];
    hall.crossover = Crossover::Complementary;
    hall.seed = 1;
    let mut cathedral = hall;
    cathedral.rt = [3.2, 2.6, 1.5];
    cathedral.seed = 2;
    for (name, spec, nonuniform) in [
        ("tour_noise_ir.wav", bands, false),
        ("tour_noise_ir_hall.wav", hall, false),
        ("tour_noise_ir_cathedral.wav", cathedral, true),
    ] {
        // The cathedral decays past the common tail: 2 s more of silence to ring into.
        let mut dry = dry.clone();
        if nonuniform {
            dry.resize(dry.len() + 2 * RATE as usize, 0.0);
        }
        let (wl, wr) = convolve::<V>(&spec, &dry, nonuniform);
        let (l, r) = mix(&dry, &wl, &wr);
        write(dir, name, &l, &r)?;
    }

    // Velvet noise: a decaying sequence per ear through the sparse FIR.
    let lists = [[velvet_list::<V>(1.0, 3)], [velvet_list::<V>(1.0, 4)]];
    let (wl, wr) = stereo(OwnedBlock::new(SparseFir::<V, _, 1, 2>::new(lists, 64)), &dry);
    let (l, r) = mix(&dry, &wl, &wr);
    write(dir, "tour_velvet.wav", &l, &r)?;

    // Band velvet: the three-band noise IR as three band sequences per ear.
    let taps = [band_lists::<V>(&bands, 0), band_lists::<V>(&bands, 1)];
    let split = BandSplit::new(RATE, bands.xover, bands.crossover);
    let (wl, wr) = stereo(
        OwnedBlock::new(BandVelvet::new(split, SparseFir::<V, _, 3, 2>::new(taps, 64))),
        &dry,
    );
    let (l, r) = mix(&dry, &wl, &wr);
    write(dir, "tour_band_velvet.wav", &l, &r)?;

    // Dark velvet: rectangles of 1, 3, 7 or 15 samples, 1 s decay.
    let widths = [1u32, 3, 7, 15];
    let lists = [dark_lists::<V>(&widths, 40), dark_lists::<V>(&widths, 41)];
    let (wl, wr) = stereo(
        OwnedBlock::new(DarkVelvet::new(widths, SparseFir::<V, _, 4, 2>::new(lists, 64))),
        &dry,
    );
    let (l, r) = mix(&dry, &wl, &wr);
    write(dir, "tour_dark_velvet.wav", &l, &r)?;

    // IVN: four interleaved branches per ear, room-like band decays.
    let params = IvnParams::<f32>::new([1.2, 1.0, 0.6]);
    let mut lists: [Vec<Tap<f32>>; 8] =
        core::array::from_fn(|j| vec![Tap { delay: 0, gain: 0.0 }; params.primes[j % 4] as usize]);
    {
        let [a, b, c, d, e, f, g, h] = &mut lists;
        let counts = ivn_taps::<V>(&params, RATE, [a, b, c, d, e, f, g, h]);
        for (list, n) in lists.iter_mut().zip(counts) {
            list.truncate(n);
        }
    }
    let (wl, wr) = stereo(
        OwnedBlock::new(Ivn::new(
            &params,
            RATE,
            SparseFir::<V, _, 1, 8>::new(lists.map(|l| [l]), 64),
        )),
        &dry,
    );
    let (l, r) = mix(&dry, &wl, &wr);
    write(dir, "tour_ivn.wav", &l, &r)?;

    // FVN fitted to the hall noise IR, one fit per ear (different velvet seeds).
    let mut target = vec![0.0f32; hall.len_to(70.0) * 2];
    ir::render::<V>(&hall, &mut target, 2);
    let ears: Vec<Vec<f32>> = (0..2)
        .map(|c| {
            let column: Vec<f32> = target.iter().skip(c).step_by(2).copied().collect();
            let design = fit::<f32, 8, 10>(&column, RATE, 480, [2000.0, 400.0], 70 + c as u64);
            let taps = [0, 1, 2, 3, 4, 5, 6, 7].map(|s| [design.taps[s].clone()]);
            let mut fvn = OwnedBlock::new(Fvn::<V, _, 8, 10>::new(
                RATE,
                SparseFir::new(taps, 64),
                &design.coefs,
                &design.gains,
            ));
            let mut out = vec![0.0f32; dry.len()];
            fvn.process(&dry, &mut out);
            out
        })
        .collect();
    let (l, r) = mix(&dry, &ears[0], &ears[1]);
    write(dir, "tour_fvn.wav", &l, &r)?;

    // Early reflections into a late tail: scatterer taps (x 0.8) over the FDN's short
    // preset, and Moorer's hall taps over his combs.
    let (mut el, mut er) = (
        vec![Tap { delay: 0, gain: 0.0f32 }; 24],
        vec![Tap { delay: 0, gain: 0.0f32 }; 24],
    );
    let n = scatter_taps::<V>(RATE, 24, 9, &mut el, &mut er);
    let early: [[Vec<Tap<f32>>; 1]; 2] = [[el[..n].to_vec()], [er[..n].to_vec()]];
    let (al, ar) = stereo(OwnedBlock::new(SparseFir::<V, _, 1, 2>::new(early, 64)), &dry);
    let mut net = OwnedFdn::new(Fdn::<V, 2>::new(RATE, &FdnParams::<f32>::short()));
    let mut frames = vec![0.0f32; 2 * len];
    net.process_stereo(&dry, &mut frames);
    let wl: Vec<f32> = al
        .iter()
        .zip(frames.iter().step_by(2))
        .map(|(e, t)| 0.8 * e + t)
        .collect();
    let wr: Vec<f32> = ar
        .iter()
        .zip(frames.iter().skip(1).step_by(2))
        .map(|(e, t)| 0.8 * e + t)
        .collect();
    let (l, r) = mix(&dry, &wl, &wr);
    write(dir, "tour_early_fdn.wav", &l, &r)?;

    let mut mt = vec![Tap { delay: 0, gain: 0.0f32 }; 18];
    let n = moorer_taps(RATE, false, &mut mt);
    let (me, _) = stereo(
        OwnedBlock::new(SparseFir::<V, _, 1, 2>::new(
            [[mt[..n].to_vec()], [mt[..n].to_vec()]],
            64,
        )),
        &dry,
    );
    let mut late = Owned::new(moorer::<V>(RATE, V::splat(2.0)));
    let tail = mono(&mut late, &dry);
    let wet: Vec<f32> = me.iter().zip(&tail).map(|(e, t)| e + 0.5 * t).collect();
    let (l, r) = mix(&dry, &wet, &wet);
    write(dir, "tour_moorer_early.wav", &l, &r)?;
    Ok(())
}

/// SADIE II D1 (as `binaural_decode` embeds it) diffuse-field interaural coherence per
/// third octave, 20 Hz to 20 kHz: `Re sum_d w_d L_d R_d^* / sqrt(sum_d w_d |L_d|^2 sum_d
/// w_d |R_d|^2)` over the measured directions with area weights (objective_evaluation.md
/// 3.3), spectra summed at 8 frequencies across each band.
fn sadie_diffuse_coherence() -> Vec<(f32, f32)> {
    let hrtf = hrtf_pack::decode(include_bytes!("data/sadie_ii_d1_48k_merge127.hrtp")).expect("embedded HRIRs decode");
    let angles: Vec<(f64, f64)> = hrtf.directions().map(|(az, el)| (az as f64, el as f64)).collect();
    let ear = |e: usize| -> Vec<f64> {
        (0..hrtf.len())
            .flat_map(|m| hrtf.ir_f32(m, e).map(|v| v as f64))
            .collect()
    };
    let set = HrirSet::from_spherical_degrees(&angles, ear(0), ear(1), hrtf.taps, hrtf.sample_rate as f64);
    let weights = area_weights(&set.directions);
    let taps = set.taps;
    (0..31)
        .map(|b| {
            let centre = 20.0 * 2f64.powf(b as f64 / 3.0);
            let (mut ll, mut rr, mut lr) = (0.0, 0.0, 0.0);
            for s in 0..8 {
                let f = centre * 2f64.powf((s as f64 - 3.5) / 24.0);
                let w = std::f64::consts::TAU * f / set.sample_rate;
                for (d, &wd) in weights.iter().enumerate() {
                    let dft = |h: &[f64]| -> (f64, f64) {
                        h.iter().enumerate().fold((0.0, 0.0), |(re, im), (n, &v)| {
                            let (sin, cos) = (w * n as f64).sin_cos();
                            (re + v * cos, im - v * sin)
                        })
                    };
                    let (l, r) = (dft(&set.left[d * taps..][..taps]), dft(&set.right[d * taps..][..taps]));
                    ll += wd * (l.0 * l.0 + l.1 * l.1);
                    rr += wd * (r.0 * r.0 + r.1 * r.1);
                    lr += wd * (l.0 * r.0 + l.1 * r.1);
                }
            }
            (centre as f32, (lr / (ll * rr).sqrt()) as f32)
        })
        .collect()
}

/// One ear's decaying velvet sequence (2400 pulses per second, decay `rt` seconds).
#[inline(always)]
fn velvet_list<V: TranscendentalMath<Element = f32>>(rt: f32, seed: u64) -> Vec<Tap<f32>> {
    let mut p = VelvetParams::<f32>::new(rt);
    p.seed = seed;
    let mut taps = vec![Tap { delay: 0, gain: 0.0 }; 20_000];
    let n = velvet_reverb::<V>(&p, RATE, &mut taps);
    taps.truncate(n);
    taps
}

/// One ear's three band sequences for the noise IR `ir`.
#[inline(always)]
fn band_lists<V: TranscendentalMath<Element = f32>>(ir: &NoiseIr<f32>, channel: usize) -> [Vec<Tap<f32>>; 3] {
    let len = ir.len_to(90.0);
    let (mut a, mut b, mut c) = (
        vec![Tap { delay: 0, gain: 0.0 }; len],
        vec![Tap { delay: 0, gain: 0.0 }; len],
        vec![Tap { delay: 0, gain: 0.0 }; len],
    );
    let counts = band_velvet::<V>(ir, 2400.0, len, channel, [&mut a, &mut b, &mut c]);
    a.truncate(counts[0]);
    b.truncate(counts[1]);
    c.truncate(counts[2]);
    [a, b, c]
}

/// One ear's dark velvet tap lists (one per width), 1 s decay with a 10 ms / 20 ms onset.
#[inline(always)]
fn dark_lists<V: TranscendentalMath<Element = f32>>(widths: &[u32; 4], seed: u64) -> [Vec<Tap<f32>>; 4] {
    let mut pairs = vec![(0usize, Tap { delay: 0, gain: 0.0f32 }); 4000];
    let n = dark_velvet(20.0f32, (1.6 * RATE as f32) as usize, widths, seed, &mut pairs);
    pairs.truncate(n);
    let mut lists = split_by_width::<f32, 4>(&pairs);
    for list in &mut lists {
        decay::<V>(list, RATE, 1.0);
        onset::<V>(list, RATE, 0.01, 0.02);
    }
    lists
}

/// Streams `x` through a mono-in, stereo-out block node (one block late).
#[inline(always)]
fn stereo<V: FloatVector<Element = f32>, A: BlockSliceNode<V>>(
    mut node: OwnedBlock<V, A>,
    x: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let mut out = vec![0.0f32; 2 * x.len()];
    node.process(x, &mut out);
    (
        out.iter().step_by(2).copied().collect(),
        out.iter().skip(1).step_by(2).copied().collect(),
    )
}

/// Stereo convolution of `x` with two decorrelated renders of `spec`. The streaming
/// adapter lags one block (256 samples), so the IR's first 256 samples (all inside its
/// 10 ms predelay, so zero) are dropped to keep the reverb on time. `nonuniform` runs
/// the cheapest non-uniform partitioning instead of uniform partitions, and prints the
/// multiply-adds per sample of both.
#[inline(always)]
fn convolve<V>(spec: &NoiseIr<f32>, x: &[f32], nonuniform: bool) -> (Vec<f32>, Vec<f32>)
where
    V: FloatVectorWithBits<Element = f32> + TranscendentalMathWithPolicy,
    <V::Bits as GenericVector>::Element: NumCast,
{
    const BLOCK: usize = 256;
    let frames = spec.len_to(90.0);
    let mut ir_frames = vec![0.0f32; frames * 2];
    ir::render::<V>(spec, &mut ir_frames, 2);
    let ir_frames = &ir_frames[BLOCK * 2..];
    let len = ir_frames.len() / 2;

    let mut out = vec![0.0f32; x.len() * 2];
    if nonuniform {
        let plan = Partitioning::optimal(BLOCK, len, 2, 16_384, CostModel::default());
        let macs = |p: &Partitioning| -> f64 {
            (0..p.count())
                .map(|j| p.segment(j))
                .map(|(_, size, n)| 2.0 * 4.0 * n as f64 * (size + 1) as f64 / size as f64)
                .sum()
        };
        let sizes: Vec<(usize, usize)> = (0..plan.count())
            .map(|j| plan.segment(j))
            .map(|(_, size, n)| (size, n))
            .collect();
        println!(
            "{len} taps: (size, parts) {sizes:?}; multiply-adds per sample (2 ears): {:.0} vs {:.0} uniform",
            macs(&plan),
            macs(&Partitioning::uniform(BLOCK, len))
        );
        let mut conv = OwnedBlock::new(Nupols::<V, _>::new(&plan, 2, RealFft::new));
        let (node, buf) = conv.parts();
        node.set_ir_frames(buf, ir_frames);
        conv.process(x, &mut out);
    } else {
        let mut conv = OwnedBlock::new(Upols::<V, _>::with_real_fft(BLOCK, len, 2));
        let (node, buf) = conv.parts();
        node.set_ir_frames(buf, ir_frames);
        conv.process(x, &mut out);
    }
    (
        out.iter().step_by(2).copied().collect(),
        out.iter().skip(1).step_by(2).copied().collect(),
    )
}
