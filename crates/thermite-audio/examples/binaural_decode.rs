//! Binaural (headphone) decoding of a 3rd-order AmbiX file through MagLS filters designed
//! from a measured HRIR set.
//!
//! ```text
//! cargo run -p thermite-audio --example ambisonic_orbit --release
//! cargo run -p thermite-audio --example binaural_decode --release --features realfft
//! cargo run -p thermite-audio --example binaural_decode --release --features realfft -- in.wav hrirs.sofa out.wav
//! cargo run -p thermite-audio --example binaural_decode --release --features realfft -- in.wav hrirs.hrtp out.wav
//! cargo run -p thermite-audio --example binaural_decode --release --features realfft -- in.wav - out.wav
//! cargo run -p thermite-audio --example binaural_decode --release --features realfft -- in.wav - out.wav ild:0
//! cargo run -p thermite-audio --example binaural_decode --release --features realfft -- in.wav - out.wav head:30,0.5
//! ```
//!
//! Options after the output: `dfeq` (diffuse-field equalize the HRIRs first, for sets
//! that are not, such as MIT KEMAR), `imagls` (refine the filters for interaural level
//! differences, [`IMagLs`]), `ild:N` (ILD correction passes, default 1), `head:DEG,HZ`
//! (simulated head tracking: the listener turns their head `+-DEG` degrees at `HZ`,
//! applied with [`Rotator`], so a front source swings opposite to a rear one).
//!
//! Defaults: input `renders/ambisonic_orbit_ambix.wav` (16 channels, ACN / SN3D), HRIRs
//! SADIE II D1 (Neumann KU100, 48 kHz, 256 taps, diffuse-field equalized, Copyright 2018,
//! University of York, Apache 2.0) at 5 degree azimuth spacing, made left/right
//! symmetric and near-losslessly packed by `hrtfopt --symmetrize merge --max-error 127`
//! (`examples/data/`, about 300 KB, decoded at startup), output
//! `renders/binaural_decode.wav`. The HRIR argument may instead be a SOFA file (read with
//! `sofar`) or any `hrtf-pack` file. The library itself takes HRIRs from any source
//! ([`HrirSet`]). Only this example knows the file formats.
//!
//! Steps: build an [`HrirSet`] from the chosen source, resample it to the input's rate
//! ([`HrirSet::resampled_to`], sofar resamples SOFA files itself), design the 2 x 16 ear
//! filters ([`magls`]), load them into a [`MimoUpols`] (16 inputs, 2 outputs) and
//! stream the file through it. Prints, for a few directions, the interaural level
//! difference of the decoded plane wave next to the measured HRIR's.

use std::path::{Path, PathBuf};

use thermite::prelude::*;
use thermite_dsp::conv::{MimoUpols, RealFft};
use thermite_dsp::node::OwnedBlock;
use thermite_audio::spatial::ambisonics::Encoder;
use thermite_audio::spatial::binaural::{
    DiffuseFieldEq, HrirSet, IMagLs, MagLs, MidSideDecoder, magls, set_filters, symmetry_error,
};
use thermite_audio::spatial::rotation::{Rotator, ShRotation, head_rotation};

const L: usize = 3;
const N: usize = (L + 1) * (L + 1);
const BLOCK: usize = 256;
const FILTER: usize = 512;
type D = thermite::backend::scalar::f64x4;

/// SOFA source positions as unit vectors (x front, y left, z up), from cartesian or
/// spherical (azimuth and elevation in degrees) storage.
fn unit_directions(values: &[f32], spherical: bool) -> Vec<[f64; 3]> {
    values
        .as_chunks::<3>()
        .0
        .iter()
        .map(|p| {
            let (a, b, c) = (p[0] as f64, p[1] as f64, p[2] as f64);
            let v = if spherical {
                let (az, el) = (a.to_radians(), b.to_radians());
                [el.cos() * az.cos(), el.cos() * az.sin(), el.sin()]
            } else {
                [a, b, c]
            };
            let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            [v[0] / n, v[1] / n, v[2] / n]
        })
        .collect()
}

fn energy(x: &[f64]) -> f64 {
    x.iter().map(|v| v * v).sum()
}

/// A SOFA file's measurements, resampled to `rate` by sofar (rubato), not normalized.
fn load_sofa(path: &Path, rate: f64) -> Result<HrirSet, Box<dyn std::error::Error>> {
    let sofa = sofar::reader::OpenOptions::new()
        .normalized(false)
        .sample_rate(rate as f32)
        .open(path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let hrtf = sofa.hrtf();
    let (m, r, taps) = (hrtf.m() as usize, hrtf.r() as usize, hrtf.n() as usize);
    assert_eq!(r, 2, "two receivers (ears)");
    let spherical = hrtf
        .source_position
        .attributes
        .get("Type")
        .is_some_and(|t| t.eq_ignore_ascii_case("spherical"));
    let directions = unit_directions(&hrtf.source_position.values, spherical);
    assert_eq!(directions.len(), m);
    if hrtf.data_delay.values.iter().any(|&d| d != 0.0) {
        println!("note: the SOFA file has nonzero Data.Delay values, which are ignored");
    }
    let ear = |e: usize| -> Vec<f64> {
        (0..m)
            .flat_map(|d| {
                hrtf.data_ir.values[(d * r + e) * taps..][..taps]
                    .iter()
                    .map(|&v| v as f64)
            })
            .collect()
    };
    Ok(HrirSet {
        directions,
        left: ear(0),
        right: ear(1),
        taps,
        sample_rate: rate,
    })
}

/// SADIE II D1, see the module docs.
const SADIE_II_D1: &[u8] = include_bytes!("data/sadie_ii_d1_48k_merge127.hrtp");

/// An `hrtf-pack` stream, at its own rate.
fn load_pack(bytes: &[u8]) -> Result<HrirSet, Box<dyn std::error::Error>> {
    let hrtf = hrtf_pack::decode(bytes)?;
    if let Some(name) = hrtf.text_field("Title").or_else(|| hrtf.text_field("DatabaseName")) {
        println!("HRIRs: {name}");
    }
    let angles: Vec<(f64, f64)> = hrtf.directions().map(|(az, el)| (az as f64, el as f64)).collect();
    let ear = |e: usize| -> Vec<f64> { (0..hrtf.len()).flat_map(|m| hrtf.ir_f32(m, e).map(f64::from)).collect() };
    Ok(HrirSet::from_spherical_degrees(
        &angles,
        ear(0),
        ear(1),
        hrtf.taps,
        hrtf.sample_rate as f64,
    ))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let input = args
        .get(1)
        .map_or_else(|| PathBuf::from("renders/ambisonic_orbit_ambix.wav"), PathBuf::from);
    // `-` keeps the default HRIRs while naming an output.
    let hrir_path = args.get(2).filter(|a| !a.is_empty() && *a != "-").map(PathBuf::from);
    let output = args
        .get(3)
        .map_or_else(|| PathBuf::from("renders/binaural_decode.wav"), PathBuf::from);

    let mut reader = hound::WavReader::open(&input)
        .map_err(|e| format!("{}: {e} (run the ambisonic_orbit example first)", input.display()))?;
    let spec = reader.spec();
    assert_eq!(spec.channels as usize, N, "input must be 16-channel AmbiX");
    let frames: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let scale = 1.0 / (1i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| v as f32 * scale))
                .collect::<Result<_, _>>()?
        }
    };
    let rate = spec.sample_rate as f64;

    let start = std::time::Instant::now();
    let source = match &hrir_path {
        None => load_pack(SADIE_II_D1)?,
        Some(p) if p.extension().is_some_and(|e| e.eq_ignore_ascii_case("sofa")) => load_sofa(p, rate)?,
        Some(p) => load_pack(&std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?)?,
    };
    let source_rate = source.sample_rate;
    let mut set = source.resampled_to(rate);
    // `dfeq`: diffuse-field equalize the set first (for sets that are not, like MIT KEMAR).
    if args.iter().skip(4).any(|a| a == "dfeq") {
        let eq = DiffuseFieldEq::new(256);
        set = set.diffuse_field_equalized(
            &eq,
            &mut RealFft::<f64>::new(4 * set.taps.max(eq.filter_len).next_power_of_two()),
        );
        println!("diffuse-field equalized: {} taps", set.taps);
    }
    let (m, taps) = (set.directions.len(), set.taps);
    println!(
        "{m} directions, {} taps at {source_rate} Hz -> {taps} taps at {rate} Hz ({:.0} ms)",
        source.taps,
        start.elapsed().as_secs_f64() * 1e3
    );
    let lefts: Vec<&[f64]> = set.left.chunks_exact(taps).collect();
    let rights: Vec<&[f64]> = set.right.chunks_exact(taps).collect();
    let directions = &set.directions;

    // Options after the output: `ild:N` sets the ILD correction passes (default 1).
    let option = |name: &str| {
        args.iter()
            .skip(4)
            .find_map(|a| a.strip_prefix(name))
            .map(str::to_owned)
    };
    let mut params = MagLs::new(FILTER);
    if let Some(n) = option("ild:").and_then(|n| n.parse().ok()) {
        params.ild_passes = n;
    }
    if args.iter().skip(4).any(|a| a == "imagls") {
        params.imagls = Some(IMagLs::new());
    }
    let mut design_fft = RealFft::<f64>::new(2 * taps.max(FILTER).next_power_of_two());
    let start = std::time::Instant::now();
    // Designed at the machine's best f64 vectors.
    let h = set.as_hrirs();
    let filters = thermite::dispatch_dyn!(for<S> |h: &thermite_audio::spatial::binaural::Hrirs<'_>,
                                                   params: &MagLs,
                                                   design_fft: &mut RealFft<f64>|
             -> Vec<f64> {
        magls::<Vector<<S as SizedSimd<f64, i64, u64>>::fxN>, L, N>(h, params, design_fft)
    });
    println!(
        "MagLS design ({} Hz cutoff, {FILTER} taps): {:.0} ms",
        params.cutoff,
        start.elapsed().as_secs_f64() * 1e3
    );

    // Check: a plane wave from a few directions, decoded vs measured, as the interaural
    // level difference over the whole response.
    let enc = Encoder::<D, L, N>::new();
    println!("direction       ILD decoded   ILD measured (nearest)");
    for (name, dir) in [
        ("front", [1.0, 0.0, 0.0]),
        ("left", [0.0, 1.0, 0.0]),
        ("right", [0.0, -1.0, 0.0]),
        ("back", [-1.0, 0.0, 0.0]),
        ("up", [0.0, 0.0, 1.0]),
    ] {
        let mut y = [0.0f64; N];
        enc.encode(D::splat(dir[0]), D::splat(dir[1]), D::splat(dir[2]), &mut y);
        let ear = |e: usize| -> Vec<f64> {
            (0..FILTER)
                .map(|t| (0..N).map(|c| y[c] * filters[(e * N + c) * FILTER + t]).sum())
                .collect()
        };
        let decoded = 10.0 * (energy(&ear(0)) / energy(&ear(1))).log10();
        let nearest = (0..m)
            .max_by(|&a, &b| {
                let dot = |d: usize| directions[d][0] * dir[0] + directions[d][1] * dir[1] + directions[d][2] * dir[2];
                dot(a).total_cmp(&dot(b))
            })
            .expect("directions");
        let measured = 10.0 * (energy(lefts[nearest]) / energy(rights[nearest])).log10();
        println!("{name:<8} {decoded:>12.1} dB {measured:>12.1} dB");
    }

    // Decode the file through the streaming adapter: the full 16 x 2 filter matrix, and
    // (when the design is left-right symmetric) the mid/side decoder with half the
    // multiply-adds. Both outputs and their run times are compared.
    let symmetry = symmetry_error(&filters, N, FILTER);
    println!("filter symmetry error {symmetry:.1e}");
    let filters32: Vec<f32> = filters.iter().map(|&v| v as f32).collect();
    // `head:DEG,HZ`: the listener shakes their head, yaw `DEG sin(2 pi HZ t)` degrees
    // (left positive). The bus is rotated into the head frame block by block.
    let mut frames = frames;
    if let Some(s) = option("head:") {
        let mut it = s.split(',').map(|v| v.trim().parse::<f64>().unwrap_or(0.0));
        let (deg, hz) = (it.next().unwrap_or(30.0), it.next().unwrap_or(0.5));
        let table = ShRotation::<f64, L, N>::new();
        let mut rot = Rotator::<thermite::backend::scalar::f32x16, N>::new();
        let mut out = vec![0.0f32; BLOCK * N];
        for (b, block) in frames.chunks_mut(BLOCK * N).enumerate() {
            let t = ((b + 1) * BLOCK) as f64 / rate;
            let yaw = deg.to_radians() * (std::f64::consts::TAU * hz * t).sin();
            let m = table.matrix(head_rotation(yaw, 0.0, 0.0));
            rot.set(m.map(|row| row.map(|v| v as f32)));
            let out = &mut out[..block.len()];
            rot.process(block, out);
            block.copy_from_slice(out);
        }
        println!("head turning +-{deg} deg at {hz} Hz");
    }
    // Pad so the adapter's one-block latency does not cut the tail.
    let mut input = frames.clone();
    input.resize(frames.len() + (BLOCK + FILTER) * N, 0.0);
    let (full, full_ms) = thermite::dispatch_dyn!(for<S> |input: &[f32], filters32: &[f32]| -> (Vec<f32>, f64) {
        let mut node = OwnedBlock::new(MimoUpols::<f32xN, _>::with_real_fft(BLOCK, FILTER, N, 2));
        let (conv, buf) = node.parts();
        set_filters(conv, buf, filters32, FILTER);
        let mut out = vec![0.0f32; input.len() / N * 2];
        let start = std::time::Instant::now();
        node.process(input, &mut out);
        let ms = start.elapsed().as_secs_f64() * 1e3;
        out.drain(..BLOCK * 2);
        (out, ms)
    });
    let decoded = if symmetry < 1e-6 {
        let (ms_out, ms_ms) = thermite::dispatch_dyn!(for<S> |input: &[f32], filters32: &[f32]| -> (Vec<f32>, f64) {
            let mut node = OwnedBlock::new(MidSideDecoder::<f32xN, _>::with_real_fft(N, BLOCK, FILTER));
            let (dec, buf) = node.parts();
            dec.set_filters(buf, &filters32[..N * FILTER], FILTER);
            let mut out = vec![0.0f32; input.len() / N * 2];
            let start = std::time::Instant::now();
            node.process(input, &mut out);
            let ms = start.elapsed().as_secs_f64() * 1e3;
            out.drain(..BLOCK * 2);
            (out, ms)
        });
        let peak = full.iter().fold(0.0f32, |p, v| p.max(v.abs()));
        let diff = full.iter().zip(&ms_out).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        let secs = frames.len() as f64 / N as f64 / rate;
        println!(
            "decode {secs:.1} s of audio: full matrix {full_ms:.1} ms, mid/side {ms_ms:.1} ms; max difference {:.1e} of peak",
            diff / peak
        );
        ms_out
    } else {
        println!("filters not left-right symmetric: full matrix only ({full_ms:.1} ms)");
        full
    };

    let peak = decoded.iter().fold(0.0f32, |p, v| p.max(v.abs()));
    let gain = if peak > 0.0 {
        10f32.powf(-1.0 / 20.0) / peak
    } else {
        1.0
    };
    let mut writer = hound::WavWriter::create(
        &output,
        hound::WavSpec {
            channels: 2,
            sample_rate: spec.sample_rate,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        },
    )?;
    for v in &decoded {
        writer.write_sample(v * gain)?;
    }
    writer.finalize()?;
    println!("wrote {} (normalized to -1 dBFS)", output.display());
    Ok(())
}
