//! Real-time key and tuning estimation of a WAV file, streamed through
//! [`KeyDetector`](thermite_audio::tonal::KeyDetector) in 512-sample blocks as an audio
//! callback would, on `thermite-fft`.
//!
//! Prints the three key decisions, the tonic and mode with their margins, and the
//! tuning every few seconds, then the final ones, the mean chroma and the analysis
//! cost.
//!
//! ```text
//! cargo run -p thermite-audio --release --features thermite-fft --example key_detect -- <file.wav> [options]
//! ```
//!
//! Options:
//! - `--profile kk|temperley|as`: Krumhansl-Kessler, Temperley (default) or
//!   Albrecht-Shanahan.
//! - `--metric corr|cos|euclid`: correlation (default), cosine or Euclidean.
//! - `--no-whiten`: skip the standardisation across frequency.
//! - `--median <frames>`, `--compression <gamma>`, `--fmin <hz>`, `--fmax <hz>`,
//!   `--key-time <s>`, `--dwell <s>`, `--sharpness <b>`: the `KeyParams` fields.
//! - `--every <s>`: seconds between printed lines (default 5).

use std::path::PathBuf;
use std::time::Instant;

use thermite::math::RealMath;
use thermite::prelude::*;
use thermite_dsp::conv::ThermiteFft;
use thermite_audio::tonal::{KeyDetector, KeyEstimate, KeyParams, KeyProfile, Metric, fft_len};

/// Samples per simulated audio callback.
const BLOCK: usize = 512;
const NAMES: [&str; 12] = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"];

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let mut input = None;
    let mut every = 5.0f32;
    let mut changes: Vec<(String, String)> = Vec::new();
    while let Some(a) = args.next() {
        match a.as_str() {
            "--no-whiten" => changes.push((a, String::new())),
            "--every" => every = args.next().ok_or("--every needs a value")?.parse()?,
            s if s.starts_with("--") => {
                let v = args.next().ok_or_else(|| format!("{s} needs a value"))?;
                changes.push((a, v));
            }
            _ => input = Some(PathBuf::from(a)),
        }
    }
    let input = input.ok_or("usage: key_detect <file.wav> [options]")?;

    let mut reader = hound::WavReader::open(&input)?;
    let spec = reader.spec();
    let channels = spec.channels as usize;
    let interleaved: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let scale = 1.0 / (1i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| v as f32 * scale))
                .collect::<Result<_, _>>()?
        }
    };
    let mono: Vec<f32> = interleaved
        .chunks_exact(channels)
        .map(|f| f.iter().sum::<f32>() / channels as f32)
        .collect();
    let sr = spec.sample_rate as f32;
    println!("{}: {:.1} s, {} Hz, {} ch", input.display(), mono.len() as f32 / sr, spec.sample_rate, channels);

    let n = fft_len(sr);
    let mut params = KeyParams::new(sr, n);
    for (name, v) in &changes {
        match name.as_str() {
            "--profile" => {
                params.profile = match v.as_str() {
                    "kk" => KeyProfile::krumhansl_kessler(),
                    "temperley" => KeyProfile::temperley(),
                    "as" => KeyProfile::albrecht_shanahan(),
                    _ => return Err(format!("unknown profile {v}").into()),
                }
            }
            "--metric" => {
                params.metric = match v.as_str() {
                    "corr" => Metric::Correlation,
                    "cos" => Metric::Cosine,
                    "euclid" => Metric::Euclidean,
                    _ => return Err(format!("unknown metric {v}").into()),
                }
            }
            "--no-whiten" => params.whiten = false,
            "--median" => params.median = v.parse()?,
            "--compression" => params.compression = v.parse()?,
            "--fmin" => params.f_min = v.parse()?,
            "--fmax" => params.f_max = v.parse()?,
            "--key-time" => params.key_time = v.parse()?,
            "--dwell" => params.dwell = v.parse()?,
            "--sharpness" => params.sharpness = v.parse()?,
            _ => return Err(format!("unknown option {name}").into()),
        }
    }
    println!("FFT {n}, hop {} ({:.1} ms)", params.hop, params.hop as f32 / sr * 1000.0);

    let report = thermite::dispatch_dyn!(for<S> |mono: &[f32], params: &KeyParams<f32>, every: f32| -> Report {
        detect::<f32xN>(mono, params, every)
    });
    for line in &report.lines {
        println!("{line}");
    }
    println!("final: {}", report.last);
    let chroma: Vec<String> = (0..12).map(|i| format!("{} {:.2}", NAMES[i], report.chroma[i])).collect();
    println!("track chroma: {}", chroma.join("  "));
    let duration = mono.len() as f64 / sr as f64;
    println!(
        "analysis {:.1} ms for {:.1} s of audio ({:.0}x real time)",
        report.elapsed * 1000.0,
        duration,
        duration / report.elapsed
    );
    Ok(())
}

struct Report {
    lines: Vec<String>,
    last: String,
    chroma: [f32; 12],
    elapsed: f64,
}

fn show(e: Option<KeyEstimate<f32>>) -> String {
    match e {
        Some(e) => format!("{:<9} ({:.2})", e.key.to_string(), e.margin),
        None => "-".into(),
    }
}

#[thermite::dispatch(V)]
fn detect<V: FloatVector<Element = f32> + RealMath>(mono: &[f32], params: &KeyParams<f32>, every: f32) -> Report {
    let sr = params.sample_rate;
    let mut d = KeyDetector::<V, _>::new(ThermiteFft::<f32>::new(fft_len(sr)), params);
    let step = (every * sr) as usize;
    let mut lines = Vec::new();
    let mut elapsed = 0.0;
    let status = |d: &KeyDetector<V, ThermiteFft<f32>>, t: f32| {
        let tonic = match d.tonic() {
            Some(e) => format!("{:<2} ({:.2}) {:?} ({:.2})", NAMES[e.tonic as usize], e.margin, e.mode, e.mode_margin),
            None => "-".into(),
        };
        format!(
            "{t:>6.1} s  avg {}  cum {}  hmm {}  tonic {tonic}  tuning {:+5.1} c ({:.2})",
            show(d.key()),
            show(d.cumulative_key()),
            show(d.hmm_key()),
            d.tuning(),
            d.tuning_confidence()
        )
    };
    for (i, block) in mono.chunks(BLOCK).enumerate() {
        let start = Instant::now();
        d.process(block);
        elapsed += start.elapsed().as_secs_f64();
        let end = i * BLOCK + block.len();
        if end / step != (end - block.len()) / step {
            lines.push(status(&d, end as f32 / sr));
        }
    }
    let last = status(&d, mono.len() as f32 / sr);
    Report { lines, last, chroma: d.track_chroma(), elapsed }
}
