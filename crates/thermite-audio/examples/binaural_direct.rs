//! A mono WAV rendered binaurally through the direct per-source path
//! (`spatial::direct`): interpolated minimum-phase HRIRs plus per-ear delays, so the
//! interaural time difference is the measured one. Compare with the same motion through
//! the ambisonic bus (`ambisonic_wav` then `binaural_decode`).
//!
//! ```text
//! cargo run -p thermite-audio --example binaural_direct --release --features realfft -- renders/knock_trim.wav renders/knock_direct.wav orbit:12 every:1.5
//! ```
//!
//! Arguments: input, output, motion (`orbit:SECONDS` from the front turning left, or
//! `at:AZ,EL` in degrees, azimuth counterclockwise from the front), then optionally
//! `every:SECONDS[,TOTAL]` (repeat the input every `SECONDS` for `TOTAL` seconds, default
//! 24) and `taps:N` (filter length, default 64). HRIRs: SADIE II D1 as `binaural_decode`
//! embeds it.

use std::path::PathBuf;

use thermite_dsp::conv::RealFft;
use thermite_dsp::resample::resample;
use thermite_audio::spatial::binaural::HrirSet;
use thermite_audio::spatial::direct::{DirectBank, DirectHrtf};

const RATE: f64 = 48_000.0;
const BLOCK: usize = 128;

/// SADIE II D1 (Copyright 2018, University of York, Apache 2.0), packed as in
/// `binaural_decode`.
const SADIE_II_D1: &[u8] = include_bytes!("data/sadie_ii_d1_48k_merge127.hrtp");

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let input = PathBuf::from(
        args.get(1)
            .ok_or("usage: binaural_direct in.wav out.wav [orbit:S | at:AZ,EL] [every:S[,T]] [taps:N]")?,
    );
    let output = args
        .get(2)
        .map_or_else(|| PathBuf::from("renders/binaural_direct.wav"), PathBuf::from);
    let motion = args.get(3).map_or("orbit:12", String::as_str);
    let option = |name: &str| {
        args.iter()
            .skip(4)
            .find_map(|a| a.strip_prefix(name))
            .map(str::to_owned)
    };
    let len: usize = option("taps:").and_then(|n| n.parse().ok()).unwrap_or(64);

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

    // HRIRs: minimum-phase filters plus onset delays.
    let start = std::time::Instant::now();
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
    println!(
        "{} directions, {len}-tap minimum-phase filters ({:.0} ms)",
        set.directions.len(),
        start.elapsed().as_secs_f64() * 1e3
    );

    // Per block: the direction at the block's end, its filters and delays.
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
    let blocks = mono.len().div_ceil(BLOCK);
    let mut filters = vec![0.0f32; blocks * 2 * len];
    let mut delays = vec![[0.0f32; 2]; blocks];
    let (mut l, mut r) = (vec![0.0; len], vec![0.0; len]);
    for b in 0..blocks {
        let tau = direct.lookup(direction(((b + 1) * BLOCK) as f64 / RATE), &mut l, &mut r);
        for (o, v) in filters[b * 2 * len..][..2 * len].iter_mut().zip(l.iter().chain(&r)) {
            *o = *v as f32;
        }
        delays[b] = tau.map(|v| v as f32);
    }
    let max_delay = direct.max_delay().ceil() as usize + 4;

    // One source in lane 0. The other lanes stay silent.
    let peak = mono.iter().fold(0.0f32, |p, v| p.max(v.abs())).max(1e-9);
    let start = std::time::Instant::now();
    let out = thermite::dispatch_dyn!(for<S> |mono: &[f32],
                                              filters: &[f32],
                                              delays: &[[f32; 2]],
                                              len: usize,
                                              max_delay: usize,
                                              peak: f32|
            -> Vec<f32> {
        let lanes = f32xN::LANES;
        let mut bank = DirectBank::<f32xN>::new(len, max_delay);
        let mut buf = vec![0.0f32; bank.buffer_len()];
        let mut out = vec![0.0f32; mono.len() * 2];
        let mut frames = vec![0.0f32; BLOCK * lanes];
        for (b, (x, o)) in mono.chunks(BLOCK).zip(out.chunks_mut(BLOCK * 2)).enumerate() {
            let f = &filters[b * 2 * len..][..2 * len];
            bank.set(&mut buf, 0, &f[..len], &f[len..], delays[b]);
            let frames = &mut frames[..x.len() * lanes];
            for (row, v) in frames.chunks_exact_mut(lanes).zip(x) {
                row[0] = *v / peak;
            }
            bank.process(&mut buf, frames, o);
        }
        out
    });
    println!(
        "rendered {:.1} s in {:.1} ms ({motion})",
        mono.len() as f64 / RATE,
        start.elapsed().as_secs_f64() * 1e3
    );

    let peak = out.iter().fold(0.0f32, |p, v| p.max(v.abs()));
    let gain = if peak > 0.0 {
        10f32.powf(-1.0 / 20.0) / peak
    } else {
        1.0
    };
    let mut writer = hound::WavWriter::create(
        &output,
        hound::WavSpec {
            channels: 2,
            sample_rate: RATE as u32,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        },
    )?;
    for v in &out {
        writer.write_sample(v * gain)?;
    }
    writer.finalize()?;
    println!("wrote {} (normalized to -1 dBFS)", output.display());
    Ok(())
}
