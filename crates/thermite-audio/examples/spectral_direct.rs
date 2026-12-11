//! `binaural_direct` with distance, rendered twice: once in the time domain (gain, the
//! air-absorption filter and the per-voice HRIR bank, as `spatial_scene` runs a direct
//! voice) and once in the frequency domain, where every filter is one spectrum and the
//! whole chain is one complex multiply per bin.
//!
//! ```text
//! cargo run -p thermite-audio --example spectral_direct --release --features realfft -- renders/knock_trim.wav renders/spectral_direct.wav orbit:12 every:1.5 dist:1.5,200
//! ```
//!
//! Arguments as `binaural_direct` (input, output, motion, `every:`, `taps:`), plus
//! `dist:NEAR,FAR` (metres, default 1.5,200: the source recedes geometrically from NEAR
//! to FAR and back over the render), `fft:N` (transform length, default 512) and
//! `delay:ideal` (onset delays as exact phase ramps instead of the time path's
//! Catmull-Rom kernel, see the end of this comment). Writes
//! the spectral render to the output and the time-domain one beside it with a `_time`
//! suffix, both at the same gain, and prints each render's time and their difference.
//!
//! The spectral path, per 128-sample block (overlap-save):
//!
//! 1. **Control** (block rate, precomputed here as `binaural_direct` precomputes its
//!    filters): the HRIR spectra of both ears at the block's direction, times the air
//!    filter's response ([`AirCoefs`] as a [`FrequencyResponse`], three sections as
//!    `[c; 3]`), times each ear's onset delay, times the distance gain. One spectrum per
//!    ear holds the whole chain.
//! 2. **Forward**: one real FFT of the last `fft` input samples per source.
//! 3. **Multiply**: per ear, the input spectrum times the previous block's and this
//!    block's chain spectra.
//! 4. **Inverse**: per ear, two inverse FFTs. Keep the last 128 samples of each and
//!    crossfade from old to new across the block, as `DirectBank` crossfades filters.
//!
//! With many sources, steps 2 and 3 are per source and the ear spectra sum before step 4,
//! so the inverse FFTs and the crossfade are paid once per ear, not once per source.
//!
//! Overlap-save is exact while the chain's impulse response fits in `fft - 128` samples:
//! HRIR taps, the onset delay and the air filter's tail. By default the delay is the
//! time path's own four-tap Catmull-Rom kernel, convolved into the HRIR before its FFT,
//! so both renders run the same filters. `delay:ideal` uses the exact band-limited delay
//! `$e^{-j\omega\tau}$` (a [`FrequencyResponse`] defined below) instead: flat in
//! magnitude where the spline rolls off, but its sinc tails are not causal and the
//! early ones wrap around the frame into the kept samples.

use std::path::PathBuf;

use thermite::math::TranscendentalMath;
use thermite::math::policy::DefaultPolicy;
use thermite::prelude::*;
use thermite_dsp::conv::{FftBackend, RealFft};
use thermite_dsp::filter::{Bin, FrequencyResponse};
use thermite_dsp::node::Node;
use thermite_dsp::math::spline;
use thermite_dsp::resample::resample;
use thermite_audio::spatial::binaural::HrirSet;
use thermite_audio::spatial::direct::{DirectBank, DirectHrtf};
use thermite_audio::spatial::distance::{AirCoefs, AirFilter, AirTable, DistanceLaw};
use thermite_complex::{Complex, RealValue};

const RATE: f64 = 48_000.0;
const BLOCK: usize = 128;

/// SADIE II D1 (Copyright 2018, University of York, Apache 2.0), packed as in
/// `binaural_decode`.
const SADIE_II_D1: &[u8] = include_bytes!("data/sadie_ii_d1_48k_merge127.hrtp");

/// Control-rate lanes: one `f64`.
type S1 = Vector<f64>;

/// A delay of `D` samples (fractional) as its response `$e^{-j\omega D}$`.
struct PhaseDelay<V>(V);

impl<V: TranscendentalMath + RealValue> FrequencyResponse<V> for PhaseDelay<V> {
    #[inline(always)]
    fn response_at(&self, bin: &Bin<V>) -> Complex<V> {
        let (sin, cos) = (bin.w * self.0).sin_cos();
        Complex { re: cos, im: -sin }
    }
}

/// `y = x h` over split spectra, `LANES` bins at a time (`x.len()` a multiple of `LANES`).
#[inline(always)]
fn mul_split<V: FloatVector<Element = f32> + RealValue>(
    (xr, xi): (&[f32], &[f32]),
    (hr, hi): (&[f32], &[f32]),
    (yr, yi): (&mut [f32], &mut [f32]),
) {
    let lanes = V::LANES;
    let mut i = 0;
    while i + lanes <= xr.len() {
        let x = Complex {
            re: V::from_slice(&xr[i..i + lanes]),
            im: V::from_slice(&xi[i..i + lanes]),
        };
        let h = Complex {
            re: V::from_slice(&hr[i..i + lanes]),
            im: V::from_slice(&hi[i..i + lanes]),
        };
        let y = x * h;
        y.re.copy_to_slice(&mut yr[i..i + lanes]);
        y.im.copy_to_slice(&mut yi[i..i + lanes]);
        i += lanes;
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let input = PathBuf::from(args.get(1).ok_or(
        "usage: spectral_direct in.wav out.wav [orbit:S | at:AZ,EL] [every:S[,T]] [taps:N] [dist:NEAR,FAR] [fft:N]",
    )?);
    let output = args
        .get(2)
        .map_or_else(|| PathBuf::from("renders/spectral_direct.wav"), PathBuf::from);
    let motion = args.get(3).map_or("orbit:12", String::as_str);
    let option = |name: &str| {
        args.iter()
            .skip(4)
            .find_map(|a| a.strip_prefix(name))
            .map(str::to_owned)
    };
    let len: usize = option("taps:").and_then(|n| n.parse().ok()).unwrap_or(64);
    let m: usize = option("fft:").and_then(|n| n.parse().ok()).unwrap_or(512);
    assert!(
        m >= 2 * BLOCK && m.is_power_of_two(),
        "fft must be a power of two of at least {}",
        2 * BLOCK
    );
    let ideal_delay = option("delay:").as_deref() == Some("ideal");
    let (near, far) = option("dist:").map_or((1.5, 200.0), |s| {
        let mut it = s.split(',').map(|v| v.trim().parse::<f64>().unwrap_or(1.0));
        (it.next().unwrap_or(1.5), it.next().unwrap_or(200.0))
    });

    // Read, mix to mono, resample to 48 kHz.
    let mut reader = hound::WavReader::open(&input)?;
    let spec = reader.spec();
    let raw: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let scale = 1.0 / (1i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| v as f32 * scale))
                .collect::<Result<_, _>>()?
        }
    };
    let ch = spec.channels as usize;
    let mono: Vec<f64> = raw
        .chunks_exact(ch)
        .map(|f| f.iter().map(|&v| v as f64).sum::<f64>() / ch as f64)
        .collect();
    let mono = if spec.sample_rate as f64 == RATE {
        mono
    } else {
        resample(&mono, spec.sample_rate as f64, RATE)
    };
    let mono: Vec<f32> = if let Some(s) = option("every:") {
        let mut it = s.split(',').map(|v| v.trim().parse::<f64>().unwrap_or(0.0));
        let (period, total) = (
            it.next().unwrap_or(2.0).max(0.01),
            it.next().filter(|&t| t > 0.0).unwrap_or(24.0),
        );
        let (step, n) = ((period * RATE) as usize, (total * RATE) as usize);
        let mut seq = vec![0.0f32; n + mono.len()];
        for start in (0..n).step_by(step) {
            for (o, v) in seq[start..].iter_mut().zip(&mono) {
                *o += *v as f32;
            }
        }
        seq
    } else {
        mono.iter().map(|&v| v as f32).collect()
    };
    let peak = mono.iter().fold(0.0f32, |p, v| p.max(v.abs())).max(1e-9);

    // HRIRs: minimum-phase filters plus onset delays.
    let hrtf = hrtf_pack::decode(SADIE_II_D1)?;
    let angles: Vec<(f64, f64)> = hrtf.directions().map(|(az, el)| (az as f64, el as f64)).collect();
    let ear = |e: usize| -> Vec<f64> { (0..hrtf.len()).flat_map(|m| hrtf.ir_f32(m, e).map(f64::from)).collect() };
    let set =
        HrirSet::from_spherical_degrees(&angles, ear(0), ear(1), hrtf.taps, hrtf.sample_rate as f64).resampled_to(RATE);
    let direct = DirectHrtf::new(
        &set.as_hrirs(),
        len,
        &mut RealFft::<f64>::new(8 * set.taps.next_power_of_two()),
    );
    let max_delay = direct.max_delay().ceil() as usize + 4;
    assert!(
        len + max_delay + 2 < m - BLOCK,
        "fft {m} too short for {len} taps and {max_delay} samples of delay"
    );

    // Motion: the direction at time t, and the distance receding from `near` to `far`
    // and back over the render.
    let total = mono.len() as f64 / RATE;
    let direction = |t: f64| -> [f64; 3] {
        let (az, el) = if let Some(s) = motion.strip_prefix("orbit:") {
            (std::f64::consts::TAU * t / s.parse::<f64>().unwrap_or(12.0), 0.0)
        } else if let Some(s) = motion.strip_prefix("at:") {
            let mut it = s.split(',').map(|v| v.trim().parse::<f64>().unwrap_or(0.0));
            (
                it.next().unwrap_or(0.0).to_radians(),
                it.next().unwrap_or(0.0).to_radians(),
            )
        } else {
            (0.0, 0.0)
        };
        [el.cos() * az.cos(), el.cos() * az.sin(), el.sin()]
    };
    let distance = |t: f64| -> f64 {
        let u = 1.0 - (2.0 * t / total - 1.0).abs();
        near * (far / near).powf(u)
    };

    // Control, per block: the time path's filters, delays, air coefficients and gain,
    // and the spectral path's chain spectra, layout [block][ear][re | im][bins], bins
    // padded to whole vectors and scaled by 1 / m for the unnormalized inverse.
    let start = std::time::Instant::now();
    let table = AirTable::<3>::new(RATE, 20.0, 50.0, 101.325);
    let law = DistanceLaw::InverseClamped { min: 1.0 };
    let bins = m / 2 + 1;
    let padded = bins.next_multiple_of(16);
    let blocks = mono.len().div_ceil(BLOCK);
    let mut filters = vec![0.0f32; blocks * 2 * len];
    let mut delays = vec![[0.0f32; 2]; blocks];
    let mut air = vec![(0.0f32, 0.0f32); blocks];
    let mut gains = vec![0.0f32; blocks];
    let mut spectra = vec![0.0f32; blocks * 4 * padded];
    let mut fft64 = RealFft::<f64>::new(m);
    let mut frame = vec![0.0f64; m];
    let (mut re, mut im) = (vec![0.0f64; bins], vec![0.0f64; bins]);
    let (mut l, mut r) = (vec![0.0; len], vec![0.0; len]);
    for b in 0..blocks {
        let t = ((b + 1) * BLOCK) as f64 / RATE;
        let tau = direct.lookup(direction(t), &mut l, &mut r);
        let dist = distance(t);
        let c = table.coefs_scalar(dist);
        let g = law.gain_p::<S1, DefaultPolicy>(S1::splat(dist)).extract::<0>();
        for (o, v) in filters[b * 2 * len..][..2 * len].iter_mut().zip(l.iter().chain(&r)) {
            *o = *v as f32;
        }
        delays[b] = tau.map(|v| v as f32);
        air[b] = (c.p as f32, c.b0 as f32);
        gains[b] = g as f32;

        let section = AirCoefs {
            p: S1::splat(c.p),
            b0: S1::splat(c.b0),
        };
        for (e, hrir) in [&l, &r].into_iter().enumerate() {
            frame.fill(0.0);
            if ideal_delay {
                frame[..len].copy_from_slice(hrir);
                fft64.forward(&frame, &mut re, &mut im);
                ([section; 3], PhaseDelay(S1::splat(tau[e]))).apply_split(&mut re, &mut im, m);
            } else {
                // The HRIR through the time path's Catmull-Rom delay: taps at floor - 1
                // ..= floor + 2, each weight the spline of a unit sample at that tap.
                let d = tau[e].max(1.0);
                let (floor, frac) = (d.floor(), S1::splat(d - d.floor()));
                for j in 0..4 {
                    let unit = |i: usize| S1::splat(if i == j { 1.0 } else { 0.0 });
                    let w = spline(unit(0), unit(1), unit(2), unit(3), frac).extract::<0>();
                    let at = floor as usize + j - 1;
                    for (o, h) in frame[at..at + len].iter_mut().zip(hrir) {
                        *o += w * h;
                    }
                }
                fft64.forward(&frame, &mut re, &mut im);
                FrequencyResponse::<S1>::apply_split(&[section; 3], &mut re, &mut im, m);
            }
            let out = &mut spectra[(b * 4 + 2 * e) * padded..][..2 * padded];
            let scale = g / m as f64;
            for k in 0..bins {
                out[k] = (re[k] * scale) as f32;
                out[padded + k] = (im[k] * scale) as f32;
            }
        }
    }
    println!(
        "{} directions, {len}-tap filters, {blocks} blocks of control ({:.0} ms)",
        set.directions.len(),
        start.elapsed().as_secs_f64() * 1e3
    );

    // Time domain: gain and air filter per sample, then the HRIR bank, one source in
    // lane 0.
    let start = std::time::Instant::now();
    let time = thermite::dispatch_dyn!(for<S> |mono: &[f32],
                                               filters: &[f32],
                                               delays: &[[f32; 2]],
                                               air: &[(f32, f32)],
                                               gains: &[f32],
                                               max_delay: usize,
                                               peak: f32|
            -> Vec<f32> {
        let lanes = f32xN::LANES;
        let len = filters.len() / (2 * delays.len());
        let coefs = |(p, b0): (f32, f32)| AirCoefs {
            p: f32xN::splat(p),
            b0: f32xN::splat(b0),
        };
        let mut filter = AirFilter::<f32xN, 3>::new(coefs(air[0]));
        let mut bank = DirectBank::<f32xN>::new(len, max_delay);
        let mut buf = vec![0.0f32; bank.buffer_len()];
        let mut out = vec![0.0f32; mono.len() * 2];
        let mut frames = vec![0.0f32; BLOCK * lanes];
        // Start at block 0's filters and delays, as the spectral path does, instead of
        // fading in from silence: one frame of silence reaches them.
        bank.set(&mut buf, 0, &filters[..len], &filters[len..2 * len], delays[0]);
        bank.process(&mut buf, &frames[..lanes], &mut [0.0f32; 2]);
        let mut g0 = gains[0];
        for (b, (x, o)) in mono.chunks(BLOCK).zip(out.chunks_mut(BLOCK * 2)).enumerate() {
            let f = &filters[b * 2 * len..][..2 * len];
            bank.set(&mut buf, 0, &f[..len], &f[len..], delays[b]);
            filter.ramp(coefs(air[b]), x.len());
            let step = (gains[b] - g0) / x.len() as f32;
            let frames = &mut frames[..x.len() * lanes];
            for (i, (row, v)) in frames.chunks_exact_mut(lanes).zip(x).enumerate() {
                let g = g0 + step * (i + 1) as f32;
                row[0] = filter.tick(f32xN::splat(*v / peak * g)).extract::<0>();
            }
            g0 = gains[b];
            bank.process(&mut buf, frames, o);
        }
        out
    });
    let time_ms = start.elapsed().as_secs_f64() * 1e3;

    // Frequency domain: overlap-save, one forward FFT per block, two inverse FFTs per ear.
    let start = std::time::Instant::now();
    let spectral = thermite::dispatch_dyn!(for<S> |mono: &[f32], spectra: &[f32], m: usize, padded: usize, peak: f32|
            -> Vec<f32> {
        let mut fft = RealFft::<f32>::new(m);
        let mut hist = vec![0.0f32; m];
        let (mut xr, mut xi) = (vec![0.0f32; padded], vec![0.0f32; padded]);
        let (mut yr, mut yi) = (vec![0.0f32; padded], vec![0.0f32; padded]);
        let (mut y_old, mut y_new) = (vec![0.0f32; m], vec![0.0f32; m]);
        let mut out = vec![0.0f32; mono.len() * 2];
        for (b, (x, o)) in mono.chunks(BLOCK).zip(out.chunks_mut(BLOCK * 2)).enumerate() {
            let n = x.len();
            hist.copy_within(BLOCK.., 0);
            let tail = &mut hist[m - BLOCK..];
            for (t, v) in tail.iter_mut().zip(x) {
                *t = *v / peak;
            }
            tail[n..].fill(0.0);
            fft.forward(&hist, &mut xr, &mut xi);

            let cur = &spectra[b * 4 * padded..][..4 * padded];
            let prev = if b == 0 { cur } else { &spectra[(b - 1) * 4 * padded..][..4 * padded] };
            for e in 0..2 {
                for (h, y) in [(prev, &mut y_old), (cur, &mut y_new)] {
                    let h = &h[2 * e * padded..][..2 * padded];
                    mul_split::<f32xN>((&xr, &xi), h.split_at(padded), (&mut yr, &mut yi));
                    fft.inverse(&yr, &yi, y);
                }
                let (old, new) = (&y_old[m - BLOCK..], &y_new[m - BLOCK..]);
                for i in 0..n {
                    let t = (i + 1) as f32 / n as f32;
                    o[2 * i + e] = old[i] + t * (new[i] - old[i]);
                }
            }
        }
        out
    });
    let spectral_ms = start.elapsed().as_secs_f64() * 1e3;
    println!(
        "rendered {total:.1} s ({motion}, {near}-{far} m): time domain {time_ms:.1} ms, spectral {spectral_ms:.1} ms (fft {m})"
    );

    let (mut diff, mut power) = (0.0f64, 0.0f64);
    for (a, b) in spectral.iter().zip(&time) {
        diff += ((a - b) as f64).powi(2);
        power += (*b as f64).powi(2);
    }
    println!(
        "difference: {:.1} dB relative to the time-domain render",
        10.0 * (diff / power.max(1e-30)).log10()
    );

    // Both files at one gain (the time render to -1 dBFS), so they A/B at equal level.
    let peak = time.iter().fold(0.0f32, |p, v| p.max(v.abs()));
    let gain = if peak > 0.0 {
        10f32.powf(-1.0 / 20.0) / peak
    } else {
        1.0
    };
    let time_path = output.with_file_name(format!(
        "{}_time.wav",
        output.file_stem().and_then(|s| s.to_str()).unwrap_or("spectral_direct")
    ));
    for (path, samples) in [(&output, &spectral), (&time_path, &time)] {
        let mut writer = hound::WavWriter::create(
            path,
            hound::WavSpec {
                channels: 2,
                sample_rate: RATE as u32,
                bits_per_sample: 32,
                sample_format: hound::SampleFormat::Float,
            },
        )?;
        for v in samples {
            writer.write_sample(v * gain)?;
        }
        writer.finalize()?;
        println!("wrote {}", path.display());
    }
    Ok(())
}
