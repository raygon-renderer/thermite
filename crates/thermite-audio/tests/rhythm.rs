//! Tempo and beat tracking on synthetic pulse trains, whose beat times and tempo are
//! known by construction.
#![cfg(feature = "thermite-fft")]

use thermite::math::RealMath;
use thermite::prelude::*;
use thermite_dsp::conv::ThermiteFft;
use thermite_audio::rhythm::{Beat, BeatSource, BeatTracker, RhythmError, TempoParams, Tempogram, TrackerParams};

const SR: usize = 44_100;

/// Clicks every `period` samples from `first`: 2 ms bursts of decaying pseudo-random
/// noise, each starting exactly on its beat.
fn click_train(len: usize, first: usize, period: f64) -> (Vec<f32>, Vec<f64>) {
    let mut x = vec![0.0f32; len];
    let mut beats = Vec::new();
    let burst = SR / 500;
    let mut state = 0x2545_f491_u32;
    let mut k = 0;
    loop {
        let t = first as f64 + k as f64 * period;
        let at = t.round() as usize;
        if at + burst > len {
            break;
        }
        beats.push(at as f64);
        for i in 0..burst {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let r = (state as f32 / u32::MAX as f32) * 2.0 - 1.0;
            x[at + i] += 0.5 * r * (-(i as f32) / (burst as f32 / 4.0)).exp();
        }
        k += 1;
    }
    (x, beats)
}

#[thermite::dispatch(V, outline)]
fn run<V: FloatVector<Element = f32> + RealMath>(input: &[f32], params: &TrackerParams<f32>) -> (Vec<Beat<f32>>, f32, f32, f32) {
    let mut tracker = BeatTracker::<V, _>::new(ThermiteFft::<f32>::new(2048), params);
    let mut beats = Vec::new();
    // Tempo range over the last two thirds.
    let (mut lo, mut hi) = (f32::INFINITY, 0.0f32);
    for (i, block) in input.chunks(512).enumerate() {
        tracker.process(block, &mut beats);
        if 3 * i * 512 >= input.len() {
            lo = lo.min(tracker.bpm());
            hi = hi.max(tracker.bpm());
        }
    }
    (beats, tracker.bpm(), lo, hi)
}

fn track(input: &[f32], params: &TrackerParams<f32>) -> (Vec<Beat<f32>>, f32, f32, f32) {
    thermite::dispatch_dyn!(for<S> |input: &[f32], params: &TrackerParams<f32>| -> (Vec<Beat<f32>>, f32, f32, f32) {
        run::<f32xN>(input, params)
    })
}

/// Signed distance in samples from each reported beat after `settle` to the nearest
/// true beat.
fn errors(beats: &[Beat<f32>], truth: &[f64], settle: f64) -> Vec<f64> {
    beats
        .iter()
        .map(|b| b.sample as f64 + b.offset as f64)
        .filter(|&t| t >= settle)
        .map(|t| {
            let near = truth
                .iter()
                .copied()
                .min_by(|a, b| (a - t).abs().total_cmp(&(b - t).abs()))
                .expect("nonempty truth");
            t - near
        })
        .collect()
}

/// Click trains at 90, 120 and 150 BPM (none a whole number of hops per beat), with
/// beats from the PLP, the default beat clock and the steady one: once locked (8 s,
/// 12 s for the steady clock, whose phase loop has a 2 s time constant scaled by the
/// onsets' periodicity), the tempo holds within 0.5% (3% for the default preset, whose
/// 1.5 s tempo average follows the frame-to-frame phase noise), in the right octave (90
/// is not reported as 180, nor 150 as 75). Every click gets exactly one beat within
/// 15 ms (the frame stamp alone is uncertain by half a hop, 5.8 ms, and the usual
/// beat-tracking tolerance is 70 ms), and no beat is reported after it happens
/// (lookahead 1).
#[test]
fn click_trains() {
    let ms = SR as f64 / 1000.0;
    let mut plp = TrackerParams::steady(SR as f32);
    plp.source = BeatSource::Plp;
    let presets = [
        ("PLP", plp, 8.0, 0.005),
        ("steady clock", TrackerParams::steady(SR as f32), 12.0, 0.005),
        ("clock", TrackerParams::new(SR as f32), 8.0, 0.03),
    ];
    for (source, params, settle, tol) in presets {
        for bpm in [90.0, 120.0, 150.0] {
            let period = SR as f64 * 60.0 / bpm;
            let (x, truth) = click_train(30 * SR, (0.3 * SR as f64) as usize, period);
            let (beats, _, lo, hi) = track(&x, &params);
            assert!(
                (lo as f64 - bpm).abs() < tol * bpm && (hi as f64 - bpm).abs() < tol * bpm,
                "{source} {bpm} BPM: tempo ranged {lo} .. {hi}"
            );

            let (from, to) = (settle * SR as f64, 28.0 * SR as f64);
            let e = errors(&beats, &truth, from);
            let reported = beats
                .iter()
                .map(|b| b.sample as f64 + b.offset as f64)
                .filter(|&t| t >= from && t < to)
                .count();
            let clicks = truth.iter().filter(|&&t| t >= from && t < to).count();
            assert_eq!(reported, clicks, "{source} {bpm} BPM: beats against clicks");
            for err in e {
                assert!(err.abs() < 15.0 * ms, "{source} {bpm} BPM: beat {:.1} ms off", err / ms);
            }
            for b in &beats {
                assert!(
                    b.sample as f64 + b.offset as f64 >= b.emitted as f64 - 1.0,
                    "{source} {bpm} BPM: beat at {} reported at {}",
                    b.sample,
                    b.emitted
                );
            }
        }
    }
}

/// The tempogram's per-bin magnitudes (Goertzel recurrence over bins in lanes) against
/// its direct sum at the same tempo (lags in lanes), the definition, on two random
/// nonnegative onset functions: within `1e-4` of the bound `spread` (f32).
#[thermite::dispatch(V, outline)]
fn tempogram_gap<V: FloatVector<Element = f32> + RealMath>() -> f32 {
    let mut t = Tempogram::<V, 2>::new(86.0, &TempoParams::new());
    let mut state = 0x9e37_79b9_u32;
    let mut worst = 0.0f32;
    for frame in 0..600 {
        let mut x = [0.0f32; 2];
        for v in &mut x {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            *v = (state >> 8) as f32 / (1u32 << 24) as f32;
        }
        // A pulse every 43 frames on the first function.
        x[0] += if frame % 43 == 0 { 4.0 } else { 0.0 };
        t.push(x);
        if frame % 50 != 49 {
            continue;
        }
        for j in 0..t.bins() {
            let direct = t.coefficients_at(t.bpm(j as f32));
            for (c, &(re, im)) in direct.iter().enumerate() {
                let gap = (t.magnitudes(c)[j] - re.hypot(im)).abs() / t.spread(c);
                worst = worst.max(gap);
            }
        }
    }
    worst
}

#[test]
fn tempogram_bins_match_direct_sum() {
    let worst = thermite::dispatch_dyn!(for<S> || -> f32 { tempogram_gap::<f32xN>() });
    assert!(worst < 1e-4, "worst gap {worst} of the spread");
}

/// A stop-time break: a 120 BPM click train that drops three beats (1.5 s of silence
/// at 15 s) and comes back on the grid. The beat clock keeps time through the gap and
/// after it: once locked (12 s), every grid beat to 28 s, the silent ones included, gets
/// exactly one beat within 15 ms.
#[test]
fn pause_keeps_the_grid() {
    let ms = SR as f64 / 1000.0;
    let period = SR as f64 / 2.0;
    let (mut x, grid) = click_train(30 * SR, (0.3 * SR as f64) as usize, period);
    let (gap0, gap1) = (15 * SR, 15 * SR + 3 * SR / 2);
    x[gap0..gap1].fill(0.0);
    let (beats, _, _, _) = track(&x, &TrackerParams::new(SR as f32));
    let (from, to) = (12.0 * SR as f64, 28.0 * SR as f64);
    let times: Vec<f64> = beats
        .iter()
        .map(|b| b.sample as f64 + b.offset as f64)
        .filter(|&t| t >= from && t < to)
        .collect();
    let expected = grid.iter().filter(|&&t| t >= from && t < to).count();
    assert_eq!(times.len(), expected, "beats against grid beats in 12..28 s");
    for err in errors(&beats, &grid, from) {
        assert!(err.abs() < 15.0 * ms, "beat {:.1} ms off the grid", err / ms);
    }
}

/// Digital silence: no tempo, no beats.
#[test]
fn silence() {
    let (beats, bpm, _, _) = track(&vec![0.0; 10 * SR], &TrackerParams::new(SR as f32));
    assert!(beats.is_empty(), "{} beats in silence", beats.len());
    assert_eq!(bpm, 0.0);
}

#[thermite::dispatch(V, outline)]
fn build_error<V: FloatVector<Element = f32> + RealMath>(params: &TrackerParams<f32>) -> Option<RhythmError> {
    BeatTracker::<V, _>::try_new(ThermiteFft::<f32>::new(2048), params).err()
}

/// The tempogram searches to 2 x 240 BPM, which needs `sample_rate / hop * 30 > 480`:
/// a hop of 512 fails at 8192 Hz and below, and the defaults shorten it there.
#[test]
fn try_new_reports_unusable_rates() {
    let check = |params: &TrackerParams<f32>| {
        thermite::dispatch_dyn!(for<S> |params: &TrackerParams<f32>| -> Option<RhythmError> { build_error::<f32xN>(params) })
    };
    for rate in [0.0, -44_100.0, f32::NAN, f32::INFINITY] {
        assert_eq!(check(&TrackerParams::new(rate)), Some(RhythmError::Rate), "{rate} Hz");
    }
    for rate in [1000.0, 4000.0, 8000.0, 8192.0, 8200.0, 11_025.0, 44_100.0, 192_000.0] {
        let params = TrackerParams::new(rate);
        assert!(rate / params.onset.hop as f32 * 30.0 > 480.0, "{rate} Hz: hop {}", params.onset.hop);
        assert_eq!(params.onset.hop == 512, rate > 8192.0, "{rate} Hz: hop {}", params.onset.hop);
        assert_eq!(check(&params), None, "{rate} Hz");
    }
    let mut params = TrackerParams::new(8192.0);
    params.onset.hop = 512;
    assert_eq!(check(&params), Some(RhythmError::TempoTooFast));
}

/// Key and tuning estimation (`thermite_audio::tonal`) on synthetic chord progressions,
/// whose key and tuning are known by construction, and the key profiles' algebra.
#[allow(clippy::needless_range_loop)]
mod key {
    use thermite::math::RealMath;
    use thermite::prelude::*;
    use thermite_dsp::conv::ThermiteFft;
    use thermite_audio::tonal::{
        Key, KeyDetector, KeyError, KeyEstimate, KeyParams, KeyProfile, KeyScorer, Metric, Mode, TonicEstimate, fft_len,
    };

    use super::SR;

    /// I-IV-V-I in major or i-iv-V-i in minor (with the leading tone) on `tonic`, half a
    /// second per chord, tuned `cents` from A4 = 440 Hz. Each chord is the triad on its
    /// root above C3 + tonic, with the root an octave below and above. Each note has
    /// partials 1, 2 and 4 (octaves of the fundamental, so every partial sits on the
    /// tuned grid), amplitudes 1, 1/2, 1/4 times 0.05, with 10 ms raised-cosine fades.
    fn progression(key: Key, cents: f64, seconds: f64) -> Vec<f32> {
        let third = if key.mode == Mode::Major { 4 } else { 3 };
        let chords: [(i32, i32); 4] = [(0, third), (5, third), (7, 4), (0, third)];
        let len = (seconds * SR as f64) as usize;
        let chord = SR / 2;
        let fade = SR / 100;
        let mut x = vec![0.0f32; len];
        for (c, start) in (0..len).step_by(chord).enumerate() {
            let (offset, third) = chords[c % 4];
            let root = 48 + key.tonic as i32 + offset;
            let notes = [root - 12, root, root + third, root + 7, root + 12];
            let end = (start + chord).min(len);
            for &m in &notes {
                let f = 440.0 * 2f64.powf((m as f64 - 69.0 + cents / 100.0) / 12.0);
                for (h, a) in [(1.0, 1.0), (2.0, 0.5), (4.0, 0.25)] {
                    let w = std::f64::consts::TAU * f * h / SR as f64;
                    for i in start..end {
                        let t = i - start;
                        let g = if t < fade {
                            0.5 - 0.5 * (std::f64::consts::PI * t as f64 / fade as f64).cos()
                        } else if end - i <= fade {
                            0.5 - 0.5 * (std::f64::consts::PI * (end - i) as f64 / fade as f64).cos()
                        } else {
                            1.0
                        };
                        x[i] += (0.05 * a * g * (w * i as f64).sin()) as f32;
                    }
                }
            }
        }
        x
    }

    /// 30 ms bursts of decaying noise at amplitude `level` every half second, on the
    /// chord changes (a drum hit on each beat at 120 BPM).
    fn add_drums(x: &mut [f32], level: f32) {
        let burst = 3 * SR / 100;
        let mut state = 0x9e37_79b9_u32;
        for start in (0..x.len()).step_by(SR / 2) {
            for i in 0..burst.min(x.len() - start) {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                let r = (state as f32 / u32::MAX as f32) * 2.0 - 1.0;
                x[start + i] += level * r * (-(i as f32) / (burst as f32 / 4.0)).exp();
            }
        }
    }

    struct Outcome {
        key: Option<KeyEstimate<f32>>,
        cumulative: Option<KeyEstimate<f32>>,
        hmm: Option<KeyEstimate<f32>>,
        tuning: f32,
        confidence: f32,
        scores: Vec<f32>,
        tonic: Option<TonicEstimate<f32>>,
    }

    #[thermite::dispatch(V, outline)]
    fn run<V: FloatVector<Element = f32> + RealMath>(input: &[f32], params: &KeyParams<f32>) -> Outcome {
        let n = fft_len(SR as f32);
        let mut d = KeyDetector::<V, _>::new(ThermiteFft::<f32>::new(n), params);
        for block in input.chunks(512) {
            d.process(block);
        }
        Outcome {
            key: d.key(),
            cumulative: d.cumulative_key(),
            hmm: d.hmm_key(),
            tuning: d.tuning(),
            confidence: d.tuning_confidence(),
            scores: d.scores().to_vec(),
            tonic: d.tonic(),
        }
    }

    fn detect(input: &[f32], params: &KeyParams<f32>) -> Outcome {
        thermite::dispatch_dyn!(for<S> |input: &[f32], params: &KeyParams<f32>| -> Outcome {
            run::<f32xN>(input, params)
        })
    }

    fn params() -> KeyParams<f32> {
        KeyParams::new(SR as f32, fft_len(SR as f32))
    }

    fn assert_key(o: &Outcome, want: Key, what: &str) {
        for (name, e) in [("averaged", o.key), ("cumulative", o.cumulative), ("forward filter", o.hmm)] {
            let e = e.unwrap_or_else(|| panic!("{what}: no {name} key"));
            assert_eq!(e.key, want, "{what}: {name} key {} (margin {})", e.key, e.margin);
        }
    }

    /// The FFT covers 0.3 s with a power of two.
    #[test]
    fn fft_lengths() {
        assert_eq!(fft_len(44_100.0f32), 16384);
        assert_eq!(fft_len(48_000.0f32), 16384);
        assert_eq!(fft_len(96_000.0f32), 32768);
        assert_eq!(fft_len(22_050.0f32), 8192);
        assert_eq!(fft_len(f32::INFINITY), 1 << 24);
        assert_eq!(fft_len(f32::NAN), 2);
    }

    /// Index, relative, parallel and transposition identities, and the MIREX weights.
    #[test]
    fn key_relations() {
        for i in 0..24 {
            let k = Key::from_index(i);
            assert_eq!(k.index(), i);
            assert_eq!(k.relative().relative(), k);
            assert_eq!(k.parallel().parallel(), k);
            assert_eq!(k.transposed(12), k);
            assert_eq!(k.transposed(-5).transposed(5), k);
        }
        let c = Key::new(0, Mode::Major);
        assert_eq!(c.relative(), Key::new(9, Mode::Minor));
        assert_eq!(c.to_string(), "C major");
        assert_eq!(Key::new(10, Mode::Minor).to_string(), "Bb minor");
        let score = |e: Key| e.mirex_score::<f32>(c);
        assert_eq!(score(c), 1.0);
        assert_eq!(score(Key::new(7, Mode::Major)), 0.5);
        assert_eq!(score(Key::new(5, Mode::Major)), 0.5);
        assert_eq!(score(Key::new(9, Mode::Minor)), 0.3);
        assert_eq!(score(Key::new(0, Mode::Minor)), 0.2);
        assert_eq!(score(Key::new(2, Mode::Major)), 0.0);
        assert_eq!(score(Key::new(7, Mode::Minor)), 0.0);
    }

    #[thermite::dispatch(V, outline)]
    fn own_profile<V: FloatVector<Element = f32>>() {
        let profiles = [
            ("Krumhansl-Kessler", KeyProfile::<f32>::krumhansl_kessler()),
            ("Temperley", KeyProfile::temperley()),
            ("Albrecht-Shanahan", KeyProfile::albrecht_shanahan()),
        ];
        for (name, p) in profiles {
            for metric in [Metric::Correlation, Metric::Cosine, Metric::Euclidean] {
                let s = KeyScorer::<V>::new(&p, metric);
                for i in 0..24 {
                    let k = Key::from_index(i);
                    let w = p.mode(k.mode);
                    let mut chroma = [0.0f32; 12];
                    for d in 0..12 {
                        chroma[(k.tonic as usize + d) % 12] = 3.0 * w[d];
                    }
                    let r = s.scores(&chroma);
                    let mut best = 0;
                    for j in 1..24 {
                        if r[j] > r[best] {
                            best = j;
                        }
                    }
                    assert_eq!(best, i, "{name} {metric:?}: {k} scored best as {}", Key::from_index(best));
                    let want = if metric == Metric::Euclidean { 0.0 } else { 1.0 };
                    assert!((r[i] - want).abs() < 1e-5, "{name} {metric:?} {k}: {}", r[i]);
                }
            }
        }
    }

    /// A profile rotated to a key, as a chroma vector, scores highest on that key:
    /// correlation exactly 1, cosine 1, Euclidean distance 0, at 1 lane and native width.
    #[test]
    fn scorer_finds_its_own_profile() {
        own_profile::<Vector<f32>>();
        thermite::dispatch_dyn!(for<S> || { own_profile::<f32xN>() });
    }

    /// Training on profile-shaped chroma (any scale, any tonic) returns the profile
    /// normalized to unit sum, by mean and by median. One mode alone is not enough.
    #[test]
    fn training_recovers_a_profile() {
        let p = KeyProfile::<f32>::krumhansl_kessler();
        let mut examples = Vec::new();
        for i in 0..24 {
            let k = Key::from_index(i);
            let w = p.mode(k.mode);
            let mut chroma = [0.0f32; 12];
            for d in 0..12 {
                chroma[(k.tonic as usize + d) % 12] = (1 + i % 5) as f32 * w[d];
            }
            examples.push((chroma, k));
        }
        let mean = KeyProfile::mean_of(examples.iter().map(|(c, k)| (c, *k))).expect("both modes");
        let median = KeyProfile::median_of(&examples).expect("both modes");
        for mode in [Mode::Major, Mode::Minor] {
            let w = p.mode(mode);
            let sum: f32 = w.iter().sum();
            for d in 0..12 {
                let want = w[d] / sum;
                assert!((mean.mode(mode)[d] - want).abs() < 1e-6, "mean {mode:?} degree {d}");
                assert!((median.mode(mode)[d] - want).abs() < 1e-6, "median {mode:?} degree {d}");
            }
        }
        assert!(KeyProfile::<f32>::mean_of(examples[..12].iter().map(|(c, k)| (c, *k))).is_none());
    }

    /// Every major and minor key from its progression, in tune: the three decisions
    /// agree on the key, and the tuning reads within 2 cents of 0 (the parabolic peak
    /// interpolation on a Hann window is biased by under 0.02 bins, 0.4 cents at the
    /// lowest tuning bin used).
    #[test]
    fn progressions_in_every_key() {
        for i in 0..24 {
            let k = Key::from_index(i);
            let o = detect(&progression(k, 0.0, 12.0), &params());
            assert_key(&o, k, &format!("{k}"));
            assert!(o.tuning.abs() < 2.0, "{k}: tuning {} cents", o.tuning);
            assert!(o.confidence > 0.9, "{k}: tuning confidence {}", o.confidence);
        }
    }

    /// Detuned progressions: the tuning follows within 2 cents and the key is
    /// unchanged. A shift by a whole semitone is a different key, in tune.
    #[test]
    fn tuning_and_transposition() {
        let k = Key::new(2, Mode::Minor);
        for cents in [-40.0, -17.0, 30.0, 45.0] {
            let o = detect(&progression(k, cents, 20.0), &params());
            assert_key(&o, k, &format!("{cents} cents"));
            assert!((o.tuning as f64 - cents).abs() < 2.0, "{cents} cents: tuning {}", o.tuning);
        }
        let o = detect(&progression(k, 100.0, 20.0), &params());
        assert_key(&o, k.transposed(1), "+100 cents");
        assert!(o.tuning.abs() < 2.0, "+100 cents: tuning {}", o.tuning);
    }

    /// Loud noise bursts on every beat do not change the key.
    #[test]
    fn drums_do_not_change_the_key() {
        for k in [Key::new(7, Mode::Major), Key::new(4, Mode::Minor)] {
            let mut x = progression(k, 0.0, 20.0);
            add_drums(&mut x, 0.5);
            let o = detect(&x, &params());
            assert_key(&o, k, &format!("{k} with drums"));
        }
    }

    /// Equal-amplitude notes `midi`, held for `seconds`, with partials 1, 2 and 4 at
    /// amplitudes 1, 1/2, 1/4 times 0.05.
    fn held(midi: &[i32], seconds: f64) -> Vec<f32> {
        let len = (seconds * SR as f64) as usize;
        let mut x = vec![0.0f32; len];
        for &m in midi {
            let f = 440.0 * 2f64.powf((m as f64 - 69.0) / 12.0);
            for (h, a) in [(1.0, 1.0), (2.0, 0.5), (4.0, 0.25)] {
                let w = std::f64::consts::TAU * f * h / SR as f64;
                for (i, s) in x.iter_mut().enumerate() {
                    *s += (0.05 * a * (w * i as f64).sin()) as f32;
                }
            }
        }
        x
    }

    /// An E power chord (E and B only, three octaves from E3, so every fundamental is
    /// above the 100 Hz band floor and both notes reach the chroma alike) has tonic E:
    /// under Temperley's profile, E as tonic puts the two notes on degrees weighted 5
    /// and 4.5, any other tonic on less (B: 5 and 4). Adding G (the E minor triad) makes the mode minor and
    /// widens the mode margin over the power chord's, which has no third to decide it.
    #[test]
    fn power_chords_have_a_tonic_but_no_mode() {
        let power = detect(&held(&[52, 59, 64, 71, 76, 83], 12.0), &params()).tonic.expect("a tonic");
        let triad = detect(&held(&[52, 59, 64, 67, 71, 76, 79, 83], 12.0), &params()).tonic.expect("a tonic");
        assert_eq!(power.tonic, 4, "power chord tonic {}", power.tonic);
        assert_eq!(triad.tonic, 4, "triad tonic {}", triad.tonic);
        assert_eq!(triad.mode, Mode::Minor);
        assert!(power.margin > 0.0);
        assert!(
            power.mode_margin < triad.mode_margin,
            "mode margins: power chord {}, triad {}",
            power.mode_margin,
            triad.mode_margin
        );
    }

    /// Silence gives no key and no tuning.
    #[test]
    fn silence_has_no_key() {
        let o = detect(&vec![0.0f32; 10 * SR], &params());
        assert!(o.key.is_none() && o.cumulative.is_none() && o.hmm.is_none());
        assert_eq!(o.tuning, 0.0);
    }

    /// One lane and native width agree: same key, scores within float rounding.
    #[test]
    fn lane_widths_agree() {
        let x = progression(Key::new(9, Mode::Minor), 20.0, 12.0);
        let one = run::<Vector<f32>>(&x, &params());
        let wide = detect(&x, &params());
        assert_eq!(one.key.map(|e| e.key), wide.key.map(|e| e.key));
        for (a, b) in one.scores.iter().zip(&wide.scores) {
            assert!((a - b).abs() < 1e-3, "scores {a} vs {b}");
        }
        assert!((one.tuning - wide.tuning).abs() < 0.05);
    }

    #[thermite::dispatch(V, outline)]
    fn build_error<V: FloatVector<Element = f32> + RealMath>(sample_rate: f32) -> Option<KeyError> {
        // An infinite rate asks for the longest FFT there is.
        let n = fft_len(sample_rate).min(4096);
        KeyDetector::<V, _>::try_new(ThermiteFft::<f32>::new(n), &KeyParams::new(sample_rate, n)).err()
    }

    /// At 150 Hz the Nyquist rate (75 Hz) is below the lowest band (100 Hz): no bands.
    #[test]
    fn try_new_reports_unusable_rates() {
        let check = |sample_rate: f32| {
            thermite::dispatch_dyn!(for<S> |sample_rate: f32| -> Option<KeyError> { build_error::<f32xN>(sample_rate) })
        };
        for rate in [0.0, -44_100.0, f32::NAN, f32::INFINITY] {
            assert_eq!(check(rate), Some(KeyError::Rate), "{rate} Hz");
        }
        assert_eq!(check(150.0), Some(KeyError::Bands));
        for rate in [8000.0, 44_100.0] {
            assert_eq!(check(rate), None, "{rate} Hz");
        }
    }
}
