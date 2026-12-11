//! Real-time beat tracking of a WAV file, streamed through
//! [`BeatTracker`](thermite_audio::rhythm::BeatTracker) in 512-sample blocks as an audio
//! callback would, on `thermite-fft`.
//!
//! Prints the tempo once a second, then a summary: the median beat-to-beat tempo after
//! the first 10 s, how many beats were reported before they sounded, and the analysis
//! cost. Writes `renders/beat_<name>.wav`: the input with a click on every reported beat
//! (left and right), to check by ear, and `renders/beat_<name>.txt`, the beat times as an
//! Audacity label track.
//!
//! ```text
//! cargo run -p thermite-audio --release --features thermite-fft --example beat_track -- <file.wav> [options]
//! ```
//!
//! Options:
//! - `--steady`: `TrackerParams::steady` (slower tempo and phase following, evener beats).
//!   Outputs get a `_steady` suffix.
//! - `--plp`: beats from PLP peaks instead of the beat clock.
//! - `--range <min> <max>`: tempo range in BPM. `--prior <bpm>`, `--prior-octaves <o>`:
//!   tempo prior center and width.
//! - `--window <s>`: tempogram window. `--fmax <hz>`: top of the onset filterbank.
//! - `--metrical <p>`, `--harmonic <w>`, `--lookahead <frames>`, `--phase-smoothing <s>`,
//!   `--tempo-smoothing <s>`: the `TrackerParams` fields of those names.
//! - `--debug`: each onset band group's periodicity, the strongest tempo candidates and
//!   the bar-level repeats every second. `--trace <file.csv>`: per-frame tempo and
//!   clock state.

use std::path::{Path, PathBuf};
use std::time::Instant;

use thermite::math::RealMath;
use thermite::prelude::*;
use thermite_dsp::conv::ThermiteFft;
use thermite_audio::rhythm::{Beat, BeatSource, BeatTracker, TrackerParams};

/// Samples per simulated audio callback.
const BLOCK: usize = 512;
/// Onset analysis window.
const WINDOW: usize = 2048;

struct Options {
    input: PathBuf,
    lookahead: Option<usize>,
    window: Option<f32>,
    f_max: Option<f32>,
    metrical: Option<f32>,
    harmonic: Option<f32>,
    prior: Option<f32>,
    prior_octaves: Option<f32>,
    /// Beats from PLP peaks instead of the beat clock.
    plp: bool,
    /// `TrackerParams::steady` instead of the defaults. Outputs get a `_steady` suffix.
    steady: bool,
    phase_smoothing: Option<f32>,
    tempo_smoothing: Option<f32>,
    /// Print each band group's periodicity and the strongest tempo candidates every second.
    debug: bool,
    /// Per-frame CSV: time, bpm, clock phase, clock tempo, strength.
    trace: Option<PathBuf>,
    range: Option<(f32, f32)>,
}

struct Report {
    beats: Vec<Beat<f32>>,
    /// `(second, bpm, strength)` once per second of input.
    timeline: Vec<(usize, f32, f32)>,
    seconds: f64,
    lookahead: usize,
    bins: usize,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let opts = parse_args()?;
    let mut reader = hound::WavReader::open(&opts.input)?;
    let spec = reader.spec();
    let channels = spec.channels as usize;
    let interleaved: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let scale = 1.0 / (1i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|s| s as f32 * scale))
                .collect::<Result<_, _>>()?
        }
    };
    let mono: Vec<f32> = interleaved
        .chunks_exact(channels)
        .map(|f| f.iter().sum::<f32>() / channels as f32)
        .collect();
    let sr = spec.sample_rate as f32;
    let duration = mono.len() as f64 / sr as f64;
    println!(
        "{}: {:.1} s, {} Hz, {} ch",
        opts.input.display(),
        duration,
        spec.sample_rate,
        channels
    );

    let report = thermite::dispatch_dyn!(for<S> |mono: &[f32], sr: f32, opts: &Options| -> Report {
        track::<f32xN>(mono, sr, opts)
    });

    println!(
        "lookahead {} frames ({:.1} ms), {} tempo bins",
        report.lookahead,
        report.lookahead as f32 * BLOCK as f32 / sr * 1000.0,
        report.bins
    );
    for &(s, bpm, strength) in &report.timeline {
        let beats = report
            .beats
            .iter()
            .filter(|b| (b.sample as f64 / sr as f64) as usize == s)
            .count();
        println!("{s:>4} s  {bpm:7.2} BPM  strength {strength:.2}  beats {beats}");
    }

    summarize(&report, sr, duration);
    let out = render(&opts.input, &interleaved, channels, spec.sample_rate, &report.beats, opts.steady)?;
    println!("wrote {}", out.display());
    // Beat times as an Audacity label track: start, end, label (the tempo).
    let labels = out.with_extension("txt");
    let text: String = report
        .beats
        .iter()
        .map(|b| {
            let t = (b.sample as f64 + b.offset as f64) / sr as f64;
            format!("{t:.4}\t{t:.4}\t{:.1}\n", b.bpm)
        })
        .collect();
    std::fs::write(&labels, text)?;
    println!("wrote {}", labels.display());
    Ok(())
}

#[thermite::dispatch(V)]
fn track<V: FloatVector<Element = f32> + RealMath>(mono: &[f32], sr: f32, opts: &Options) -> Report {
    let mut params = if opts.steady {
        TrackerParams::<f32>::steady(sr)
    } else {
        TrackerParams::<f32>::new(sr)
    };
    if opts.plp {
        params.source = BeatSource::Plp;
    }
    if let Some(t) = opts.tempo_smoothing {
        params.tempo_smoothing = t;
    }
    if let Some(p) = opts.phase_smoothing {
        params.phase_smoothing = p;
    }
    if let Some(h) = opts.harmonic {
        params.harmonic = h;
    }
    if let Some(o) = opts.prior_octaves {
        params.prior_octaves = o;
    }
    if let Some(p) = opts.prior {
        params.prior_bpm = p;
    }
    if let Some(m) = opts.metrical {
        params.metrical = m;
    }
    if let Some(f) = opts.f_max {
        params.onset.f_max = f;
    }
    if let Some(w) = opts.window {
        params.tempo.window = w;
    }
    if let Some(l) = opts.lookahead {
        params.lookahead = l;
    }
    if let Some((lo, hi)) = opts.range {
        params.tempo.bpm_min = lo;
        params.tempo.bpm_max = hi;
    }
    let mut tracker = BeatTracker::<V, _>::new(ThermiteFft::<f32>::new(WINDOW), &params);
    let mut beats = Vec::with_capacity(4096);
    let mut timeline = Vec::new();
    let mut trace: Vec<[f32; 5]> = Vec::new();
    let second = sr as usize;
    let mut elapsed = 0.0;
    for (i, block) in mono.chunks(BLOCK).enumerate() {
        let start = Instant::now();
        tracker.process(block, &mut beats);
        elapsed += start.elapsed().as_secs_f64();
        if opts.trace.is_some() {
            let c = tracker.clock();
            let t = (i * BLOCK + block.len()) as f32 / sr;
            let row = [t, tracker.bpm(), c.phase(), c.freq(), tracker.strength()];
            trace.push(row);
        }
        let end = i * BLOCK + block.len();
        if end / second != (end - block.len()) / second {
            timeline.push((end / second - 1, tracker.bpm(), tracker.strength()));
            if opts.debug {
                let t = tracker.tempogram();
                let s: Vec<String> = t
                    .coefficients_at(tracker.bpm())
                    .iter()
                    .enumerate()
                    .map(|(g, &(re, im))| format!("{:.2}", re.hypot(im) / t.spread(g).max(1e-30)))
                    .collect();
                // Local maxima of the tempo score, strongest first.
                let sc = tracker.scores();
                let mut peaks: Vec<(f32, f32)> = (1..sc.len() - 1)
                    .filter(|&j| sc[j] > sc[j - 1] && sc[j] >= sc[j + 1])
                    .map(|j| (sc[j], tracker.tempogram().bpm(j as f32)))
                    .collect();
                peaks.sort_by(|a, b| b.0.total_cmp(&a.0));
                let p: Vec<String> = peaks.iter().take(4).map(|(s, b)| format!("{b:.0}:{s:.3}")).collect();
                // Strongest repeats of the onset pattern, as lag (s): autocorrelation.
                let r = tracker.meter().autocorrelation();
                let rate = sr / BLOCK as f32 / 2.0;
                let mut mp: Vec<(f32, f32)> = (2..r.len() - 1)
                    .filter(|&l| r[l] > r[l - 1] && r[l] >= r[l + 1])
                    .map(|l| (r[l], l as f32 / rate))
                    .collect();
                mp.sort_by(|a, b| b.0.total_cmp(&a.0));
                let mut q: Vec<String> = mp.iter().take(5).map(|(v, t)| format!("{t:.2}s:{v:.2}")).collect();
                let sup = tracker.meter().support();
                let t0 = &tracker.tempogram();
                q.push("| support".into());
                for (j, &v) in sup.iter().enumerate().step_by(4) {
                    q.push(format!("{:.0}:{v:.2}", t0.bpm(j as f32)));
                }
                eprintln!(
                    "{} s: groups {} peaks {} | repeats {}",
                    end / second - 1,
                    s.join(" "),
                    p.join(" "),
                    q.join(" ")
                );
            }
        }
    }
    if let Some(path) = &opts.trace {
        let text: String = core::iter::once("time,bpm,phase,clock_freq,strength\n".to_string())
            .chain(trace.iter().map(|r| {
                let cols: Vec<String> = r.iter().map(|v| format!("{v:.5}")).collect();
                cols.join(",") + "\n"
            }))
            .collect();
        if let Err(e) = std::fs::write(path, text) {
            eprintln!("trace: {e}");
        }
    }
    Report {
        beats,
        timeline,
        seconds: elapsed,
        lookahead: tracker.lookahead(),
        bins: tracker.tempogram().bins(),
    }
}

fn summarize(report: &Report, sr: f32, duration: f64) {
    let beats = &report.beats;
    println!("---");
    println!("{} beats", beats.len());
    let times: Vec<f64> = beats
        .iter()
        .map(|b| (b.sample as f64 + b.offset as f64) / sr as f64)
        .collect();
    let mut tempi: Vec<f64> = times
        .windows(2)
        .filter(|w| w[0] >= 10.0)
        .map(|w| 60.0 / (w[1] - w[0]))
        .collect();
    tempi.sort_by(f64::total_cmp);
    // Beat-time jitter: residual RMS of a straight line through each run of 16 beats.
    let mut jitter: Vec<f64> = times
        .windows(16)
        .filter(|w| w[0] >= 10.0)
        .map(|w| {
            let n = w.len() as f64;
            let mx = (n - 1.0) / 2.0;
            let my = w.iter().sum::<f64>() / n;
            let sxy: f64 = w.iter().enumerate().map(|(i, &y)| (i as f64 - mx) * (y - my)).sum();
            let sxx: f64 = (0..w.len()).map(|i| (i as f64 - mx).powi(2)).sum();
            let slope = sxy / sxx;
            let ss: f64 = w
                .iter()
                .enumerate()
                .map(|(i, &y)| (y - my - slope * (i as f64 - mx)).powi(2))
                .sum();
            (ss / n).sqrt() * 1000.0
        })
        .collect();
    jitter.sort_by(f64::total_cmp);
    if !jitter.is_empty() {
        println!(
            "beat jitter around a 16-beat line fit: median {:.1} ms, 90th percentile {:.1} ms",
            jitter[jitter.len() / 2],
            jitter[jitter.len() * 9 / 10]
        );
    }
    let early = beats.iter().filter(|b| b.sample >= b.emitted as i64).count();
    let lead: Vec<f64> = beats
        .iter()
        .map(|b| (b.sample as f64 + b.offset as f64 - b.emitted as f64) / sr as f64 * 1000.0)
        .collect();
    let mean_lead = lead.iter().sum::<f64>() / lead.len().max(1) as f64;
    if !tempi.is_empty() {
        let q = |p: f64| tempi[((tempi.len() - 1) as f64 * p).round() as usize];
        println!(
            "beat-to-beat tempo after 10 s: median {:.2} BPM (quartiles {:.2} .. {:.2})",
            q(0.5),
            q(0.25),
            q(0.75)
        );
    }
    println!(
        "reported ahead of time: {early} of {} (mean lead {mean_lead:.1} ms)",
        beats.len()
    );
    println!(
        "analysis: {:.1} ms for {:.1} s of audio ({:.0}x real time)",
        report.seconds * 1000.0,
        duration,
        duration / report.seconds
    );
}

/// The input with a short 1.5 kHz click on every beat.
fn render(
    input: &Path,
    interleaved: &[f32],
    channels: usize,
    sample_rate: u32,
    beats: &[Beat<f32>],
    steady: bool,
) -> Result<PathBuf, hound::Error> {
    let frames = interleaved.len() / channels;
    let mut out: Vec<f32> = Vec::with_capacity(frames * 2);
    for f in interleaved.chunks_exact(channels) {
        let (l, r) = if channels >= 2 { (f[0], f[1]) } else { (f[0], f[0]) };
        out.push(0.7 * l);
        out.push(0.7 * r);
    }
    let sr = sample_rate as f32;
    let len = (0.03 * sr) as usize;
    for b in beats {
        let at = (b.sample as f64 + b.offset as f64).round();
        if at < 0.0 {
            continue;
        }
        let at = at as usize;
        for i in 0..len.min(frames.saturating_sub(at)) {
            let t = i as f32 / sr;
            let c = 0.5 * (std::f32::consts::TAU * 1500.0 * t).sin() * (-t / 0.006).exp();
            out[2 * (at + i)] += c;
            out[2 * (at + i) + 1] += c;
        }
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../renders");
    std::fs::create_dir_all(&dir).map_err(hound::Error::IoError)?;
    let stem = input.file_stem().and_then(|s| s.to_str()).unwrap_or("input");
    let suffix = if steady { "_steady" } else { "" };
    let path = dir.join(format!("beat_{stem}{suffix}.wav"));
    let mut writer = hound::WavWriter::create(
        &path,
        hound::WavSpec {
            channels: 2,
            sample_rate,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        },
    )?;
    for s in out {
        writer.write_sample(s)?;
    }
    writer.finalize()?;
    Ok(path)
}

fn parse_args() -> Result<Options, Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let mut input = None;
    let mut lookahead = None;
    let mut window = None;
    let mut f_max = None;
    let mut metrical = None;
    let mut harmonic = None;
    let mut prior = None;
    let mut prior_octaves = None;
    let mut plp = false;
    let mut steady = false;
    let mut phase_smoothing = None;
    let mut tempo_smoothing = None;
    let mut debug = false;
    let mut trace = None;
    let mut range = None;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--lookahead" => lookahead = Some(args.next().ok_or("--lookahead needs a value")?.parse()?),
            "--window" => window = Some(args.next().ok_or("--window needs a value")?.parse()?),
            "--fmax" => f_max = Some(args.next().ok_or("--fmax needs a value")?.parse()?),
            "--metrical" => metrical = Some(args.next().ok_or("--metrical needs a value")?.parse()?),
            "--harmonic" => harmonic = Some(args.next().ok_or("--harmonic needs a value")?.parse()?),
            "--prior" => prior = Some(args.next().ok_or("--prior needs a value")?.parse()?),
            "--prior-octaves" => prior_octaves = Some(args.next().ok_or("--prior-octaves needs a value")?.parse()?),
            "--plp" => plp = true,
            "--steady" => steady = true,
            "--phase-smoothing" => phase_smoothing = Some(args.next().ok_or("--phase-smoothing needs a value")?.parse()?),
            "--tempo-smoothing" => tempo_smoothing = Some(args.next().ok_or("--tempo-smoothing needs a value")?.parse()?),
            "--debug" => debug = true,
            "--trace" => trace = Some(PathBuf::from(args.next().ok_or("--trace needs a path")?)),
            "--range" => {
                let lo = args.next().ok_or("--range needs two values")?.parse()?;
                let hi = args.next().ok_or("--range needs two values")?.parse()?;
                range = Some((lo, hi));
            }
            _ => input = Some(PathBuf::from(a)),
        }
    }
    Ok(Options {
        input: input.ok_or("usage: beat_track <file.wav> [options] (see the example's docs)")?,
        lookahead,
        window,
        f_max,
        metrical,
        harmonic,
        prior,
        prior_octaves,
        plp,
        steady,
        phase_smoothing,
        tempo_smoothing,
        debug,
        trace,
        range,
    })
}
