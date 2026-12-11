//! Places any WAV file (mixed to mono) on a 3rd-order AmbiX bus, orbiting the head or
//! fixed at a direction, for listening through `binaural_decode`.
//!
//! ```text
//! cargo run -p thermite-audio --example ambisonic_wav --release --features realfft -- in.wav
//! cargo run -p thermite-audio --example ambisonic_wav --release --features realfft -- in.wav out_ambix.wav orbit:12
//! cargo run -p thermite-audio --example ambisonic_wav --release --features realfft -- in.wav out_ambix.wav at:135,20
//! cargo run -p thermite-audio --example binaural_decode --release --features realfft -- out_ambix.wav
//! ```
//!
//! Motion: `orbit:SECONDS` circles the head at ear height once per `SECONDS`, starting
//! in front and turning left (default `orbit:12`). `at:AZ,EL` holds the source at
//! azimuth `AZ` degrees (counterclockwise from the front, 90 = left) and elevation `EL`.
//! `steps:AZ,EL;AZ,EL;...` plays the whole input once at each position in turn, 0.5 s
//! apart (e.g. `steps:0,0;270,0;180,0;90,0;0,60;0,-40` = front, right, behind, left,
//! above, below). A 5th argument `every:SECONDS[,TOTAL]` repeats the input every
//! `SECONDS` for `TOTAL` seconds (default 24) under the chosen motion, e.g. `orbit:12
//! every:2` = a short clip six times per lap, two laps.
//! `reverb:RT[,DRR]` (any argument after the motion) adds a diffuse 3rd-order tail: a
//! 16-line FDN (`FdnParams::room` lines and modulation), one line per channel at SN3D
//! diffuse gains, mid-band decay `RT` seconds (default 1.2, low 1.2x, high 0.6x), at a
//! direct-to-reverberant energy ratio of `DRR` dB (default 0, lower = farther away).
//! Default output: `renders/<input stem>_ambix.wav`, 48 kHz (other input rates are
//! resampled with `resample::resample`).

use std::path::PathBuf;

use thermite::prelude::*;
use thermite_dsp::resample::resample;
use thermite_audio::reverb::fdn::{Fdn, FdnParams, OwnedFdn};
use thermite_audio::reverb::ir;
use thermite_audio::spatial::ambisonics::{Encoder, encode_block};

const RATE: u32 = 48_000;
const BLOCK: usize = 128;
const N: usize = 16;
type V = thermite::backend::scalar::f32x4;
type F = thermite::backend::scalar::f32x16;
type R = thermite::backend::scalar::f32x8;

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// Resamples a long signal in chunks without seams. With `to / from = p / q` in lowest
/// terms, `q` input samples map to exactly `p` output samples, so each chunk of `k q`
/// inputs is resampled with `j q` samples of real context on each side (more than the
/// kernel's 32-sample half width) and only its middle `k p` outputs are kept: the same
/// samples a whole-signal resample would give.
fn resample_long(x: &[f64], from: u32, to: u32) -> Vec<f32> {
    let g = gcd(from as usize, to as usize);
    let (p, q) = (to as usize / g, from as usize / g);
    let j = 32usize.div_ceil(q) + 1;
    let k = (from as usize).div_ceil(q).max(1);
    // Zero context before the start and after the end, so every chunk has both sides.
    let mut padded = vec![0.0; j * q];
    padded.extend_from_slice(x);
    padded.resize(padded.len() + (k + j) * q, 0.0);
    let mut out = Vec::with_capacity(x.len() * p / q + p);
    let mut s = j * q;
    while s < j * q + x.len() {
        let slice = &padded[s - j * q..s + (k + j) * q];
        let r = resample(slice, from as f64, to as f64);
        out.extend(r[j * p..(j + k) * p].iter().map(|&v| v as f32));
        s += k * q;
    }
    out.truncate((x.len() * p).div_ceil(q));
    out
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let input = PathBuf::from(
        args.get(1)
            .ok_or("usage: ambisonic_wav in.wav [out_ambix.wav] [orbit:S | at:AZ,EL]")?,
    );
    let output = args.get(2).map_or_else(
        || {
            PathBuf::from(format!(
                "renders/{}_ambix.wav",
                input.file_stem().and_then(|s| s.to_str()).unwrap_or("input")
            ))
        },
        PathBuf::from,
    );
    let motion = args.get(3).map_or("orbit:12", String::as_str);

    // Read and mix to mono.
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
    let mono: Vec<f32> = if spec.sample_rate == RATE {
        mono.iter().map(|&v| v as f32).collect()
    } else {
        resample_long(&mono, spec.sample_rate, RATE)
    };
    println!(
        "{}: {:.1} s, {} ch at {} Hz -> mono {RATE} Hz",
        input.display(),
        mono.len() as f64 / RATE as f64,
        ch,
        spec.sample_rate
    );

    // `steps:AZ,EL;AZ,EL;...`: the whole input once per position, 0.5 s apart.
    let steps: Vec<(f32, f32)> = motion
        .strip_prefix("steps:")
        .map(|s| {
            s.split(';')
                .map(|p| {
                    let mut it = p.split(',').map(|v| v.trim().parse::<f32>().unwrap_or(0.0));
                    (it.next().unwrap_or(0.0), it.next().unwrap_or(0.0))
                })
                .collect()
        })
        .unwrap_or_default();
    let segment = mono.len() + RATE as usize / 2;
    // `every:SECONDS[,TOTAL]` (5th argument): repeat the input every SECONDS for TOTAL
    // seconds (default 24), under the chosen motion.
    let every: Option<(f32, f32)> = args.get(4).and_then(|a| a.strip_prefix("every:")).map(|s| {
        let mut it = s.split(',').map(|v| v.trim().parse::<f32>().unwrap_or(0.0));
        (
            it.next().unwrap_or(2.0).max(0.01),
            it.next().filter(|&t| t > 0.0).unwrap_or(24.0),
        )
    });
    let mono: Vec<f32> = if let Some((period, total)) = every {
        let (step, len) = ((period * RATE as f32) as usize, (total * RATE as f32) as usize);
        let mut seq = vec![0.0f32; len + mono.len()];
        for start in (0..len).step_by(step) {
            for (o, v) in seq[start..].iter_mut().zip(&mono) {
                *o += v;
            }
        }
        seq
    } else if steps.is_empty() {
        mono
    } else {
        let mut seq = Vec::with_capacity(segment * steps.len());
        for _ in &steps {
            seq.extend_from_slice(&mono);
            seq.resize(seq.len() + RATE as usize / 2, 0.0);
        }
        seq
    };
    let direction = |t: f32| -> [f32; 3] {
        let (az, el) = if !steps.is_empty() {
            let (az, el) = steps[((t * RATE as f32) as usize / segment).min(steps.len() - 1)];
            (az.to_radians(), el.to_radians())
        } else if let Some(s) = motion.strip_prefix("orbit:") {
            let period: f32 = s.parse().unwrap_or(12.0);
            (std::f32::consts::TAU * t / period, 0.0)
        } else if let Some(s) = motion.strip_prefix("at:") {
            let mut it = s.split(',').map(|v| v.trim().parse::<f32>().unwrap_or(0.0));
            (
                it.next().unwrap_or(0.0).to_radians(),
                it.next().unwrap_or(0.0).to_radians(),
            )
        } else {
            (0.0, 0.0)
        };
        [el.cos() * az.cos(), el.cos() * az.sin(), el.sin()]
    };

    let peak = mono.iter().fold(0.0f32, |p, v| p.max(v.abs())).max(1e-9);

    // Optional diffuse tail, rendered for the whole signal (padded by the tail length).
    let reverb: Option<(f32, f32)> = args.iter().skip(3).find_map(|a| a.strip_prefix("reverb:")).map(|s| {
        let mut it = s.split(',').map(|v| v.trim().parse::<f32>().ok());
        (
            it.next().flatten().filter(|&t| t > 0.0).unwrap_or(1.2),
            it.next().flatten().unwrap_or(0.0),
        )
    });
    let mut mono = mono;
    let wet: Vec<f32> = if let Some((rt, drr)) = reverb {
        // 16 lines = 16 decorrelated outputs, one per channel, at SN3D diffuse gains.
        let params = FdnParams::<f32> {
            rt: [1.2 * rt, rt, 0.6 * rt],
            ..FdnParams::room()
        };
        let mut net = OwnedFdn::new(Fdn::<R, 2>::new(RATE, &params));
        let tail = (1.2 * rt * RATE as f32) as usize;
        // The W line's impulse-response energy, so the gain below sets the
        // direct-to-reverberant ratio (the direct path's W gain is 1).
        let mut impulse = vec![0.0f32; tail];
        impulse[0] = 1.0;
        let mut ir_lines = vec![0.0f32; tail * N];
        net.process_lines(&impulse, &mut ir_lines);
        ir::apply_sn3d_diffuse::<R>(&mut ir_lines, N);
        let w_energy: f32 = ir_lines.iter().step_by(N).map(|v| v * v).sum();
        net.reset();
        mono.resize(mono.len() + tail, 0.0);
        let g = 10f32.powf(-drr / 20.0) / w_energy.sqrt();
        let src: Vec<f32> = mono.iter().map(|v| 0.5 * v / peak * g).collect();
        let mut out = vec![0.0f32; mono.len() * N];
        net.process_lines(&src, &mut out);
        ir::apply_sn3d_diffuse::<R>(&mut out, N);
        println!("FDN reverb: RT {rt} s (mid), direct-to-reverberant {drr} dB");
        out
    } else {
        Vec::new()
    };

    let enc = Encoder::<V, 3, N>::new();
    let spec_out = hound::WavSpec {
        channels: N as u16,
        sample_rate: RATE,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut writer = hound::WavWriter::create(&output, spec_out)?;
    let mut weights = [0.0f32; N];
    let mut bus = vec![0.0f32; BLOCK * N];
    for (b, src) in mono.chunks(BLOCK).enumerate() {
        let t = (b * BLOCK + src.len() / 2) as f32 / RATE as f32;
        let d = direction(t);
        enc.encode(V::splat(d[0]), V::splat(d[1]), V::splat(d[2]), &mut weights);
        let src: Vec<f32> = src.iter().map(|v| 0.5 * v / peak).collect();
        let bus = &mut bus[..src.len() * N];
        bus.fill(0.0);
        encode_block::<F>(&weights, &src, bus);
        if !wet.is_empty() {
            for (v, w) in bus.iter_mut().zip(&wet[b * BLOCK * N..]) {
                *v += w;
            }
        }
        for v in bus.iter() {
            writer.write_sample(*v)?;
        }
    }
    writer.finalize()?;
    println!("wrote {} ({motion})", output.display());
    Ok(())
}
