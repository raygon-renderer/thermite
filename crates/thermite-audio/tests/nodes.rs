//! Sources, smoothers, delays, shapes, meters and math helpers against fundsp:
//! transcriptions of its per-sample code (`reference/fundsp/src`), its documented
//! properties, and its doc examples.

#![allow(clippy::needless_range_loop)]

use thermite::prelude::*;
use thermite_dsp::delay::{AllNest, Delay, Feedback};
use thermite_audio::dynamics::{Compressor, Declick, Limiter, Link, PeakMeter, RmsMeter, Topology};
use thermite_audio::envelope::{Adsr, Envelope, ads};
use thermite_dsp::filter::{FirstOrder, FirstOrderCoefs};
use thermite_dsp::follow::{AFollow, Follow, halfway_coeff};
use thermite_audio::math::*;
use thermite_dsp::math::*;
use thermite_dsp::node::{Borrowed, Gain, Node, Owned};
use thermite_dsp::noise::{Hold, Noise};
use thermite_audio::oscillator::{PolyPulse, PolySaw};
use thermite_dsp::oscillator::{Ramp, Sine};
use thermite_audio::shape::{
    Adaptive, Algebraic, AlgebraicEven, Asymmetric, Atan, Clip, ClipTo, Crush, Driven, Emphasis, OddEven, SoftCrush,
    Softsign, Tanh,
};
use thermite_audio::spatial::pan::pan_weights;

type V4 = thermite::backend::scalar::f64x4;
type F8 = thermite::backend::scalar::f32x8;
const FS: f64 = 48000.0;

/// Deterministic values in [-1, 1).
fn noise_input(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 52) as f64 - 1.0
        })
        .collect()
}

/// fundsp's oscillator ticks, transcribed in f64, over a chirp per lane.
#[test]
fn oscillators_match_fundsp() {
    let start = [0.0, 0.25, 0.6, 0.95];
    let hz = |t: usize, lane: usize| 50.0 + 400.0 * lane as f64 + 3.0 * t as f64;
    let sr = V4::splat(FS);
    let (mut sine, mut ramp) = (
        Sine::new(sr, V4::from_slice(&start)),
        Ramp::new(sr, V4::from_slice(&start)),
    );
    let (mut saw, mut pulse) = (
        PolySaw::new(sr, V4::from_slice(&start)),
        PolyPulse::new(sr, V4::from_slice(&start), V4::from_slice(&[0.5, 0.1, 0.3, 0.8])),
    );
    let width = [0.5, 0.1, 0.3, 0.8];

    fn polyblep(t: f64, dt: f64) -> f64 {
        if t < dt {
            let z = t / dt;
            z + z - z * z - 1.0
        } else if t > 1.0 - dt {
            let z = (t - 1.0) / dt;
            z + z + z * z + 1.0
        } else {
            0.0
        }
    }

    let mut phase = start;
    let dt = 1.0 / FS;
    for t in 0..20_000 {
        let f = V4::from_slice(&[hz(t, 0), hz(t, 1), hz(t, 2), hz(t, 3)]);
        let (s, r, w, p) = (sine.tick(f), ramp.tick(f), saw.tick(f), pulse.tick(f));
        for lane in 0..4 {
            let ph = phase[lane];
            let delta = hz(t, lane) * dt;
            phase[lane] += delta;
            phase[lane] -= phase[lane].floor();

            assert!(
                (s.extractv(lane) - (ph * std::f64::consts::TAU).sin()).abs() < 1e-13,
                "sine t {t} lane {lane}"
            );
            assert_eq!(r.extractv(lane), ph, "ramp t {t} lane {lane}");
            let want_saw = 2.0 * ph - 1.0 - polyblep(ph, delta);
            assert!((w.extractv(lane) - want_saw).abs() < 1e-12, "saw t {t} lane {lane}");
            let sq = if ph < width[lane] { 1.0 } else { -1.0 };
            let half = ph - width[lane];
            let want_pulse = sq + polyblep(ph, delta) - polyblep(half - half.floor(), delta);
            assert!((p.extractv(lane) - want_pulse).abs() < 1e-12, "pulse t {t} lane {lane}");
        }
    }
}

/// fundsp's `halfway_coeff`, transcribed.
fn fundsp_halfway_coeff(samples: f64) -> f64 {
    let r0 = samples.max(1.0).ln() - 0.861624594696583;
    let r1 = 1.0 / (1.0 + (-r0).exp());
    let r2 = r1 * 1.13228543863477 - 0.1322853859;
    1.0 - r2.min(0.9999999)
}

/// Declick: gain `smooth5(t / duration)` for `duration` seconds, then unity.
#[test]
fn declick_matches_fundsp() {
    let duration = [0.001, 0.002, 0.005, 0.010];
    let mut d = Declick::new(V4::splat(FS), V4::from_slice(&duration));
    let smooth5 = |x: f64| ((x * 6.0 - 15.0) * x + 10.0) * x * x * x;
    let mut t = [0.0f64; 4];
    for n in 0..1000 {
        let x = 0.3 + 0.001 * n as f64;
        let got = d.tick(V4::splat(x));
        for lane in 0..4 {
            let want = if t[lane] < duration[lane] {
                let w = x * smooth5(t[lane] / duration[lane]);
                t[lane] += 1.0 / FS;
                w
            } else {
                x
            };
            assert!((got.extractv(lane) - want).abs() < 1e-14, "n {n} lane {lane}");
        }
    }
}

/// fundsp's doc examples and the documented properties of its helpers.
#[test]
fn math_helpers_match_fundsp() {
    type S = Vector<f64>;
    let s = |x: f64| S::splat(x);
    let e = |v: S| v.extract::<0>();

    // Doc examples in fundsp's math.rs.
    assert_eq!(e(s(0.5).mix(s(0.0), s(5.0))), 2.5);
    assert_eq!(e(s(1.0).mix(s(0.0), s(5.0))), 5.0);
    assert_eq!(e(delerp(s(2.0), s(4.0), s(3.0))), 0.5);
    let db3 = e(db_amp(s(3.0)));
    assert!(db3 > 1.4125 && db3 < 1.4126, "db_amp(3) = {db3}");
    let w = e(a_weight(s(1000.0)));
    assert!(w > 0.9999 && w < 1.0001, "a_weight(1000) = {w}");
    let dm = e(dissonance_max(s(60.0)));
    assert!(dm > 78.625 && dm < 78.626, "dissonance_max(60) = {dm}");
    let dm = e(dissonance_max(s(440.0)));
    assert!(dm > 465.959 && dm < 465.960, "dissonance_max(440) = {dm}");

    // Exact or near-exact identities.
    assert!((e(amp_db(db_amp(s(-17.5)))) + 17.5).abs() < 1e-12);
    assert_eq!(e(midi_hz(s(69.0))), 440.0);
    assert!((e(midi_hz(s(81.0))) - 880.0).abs() < 1e-12);
    assert!((e(semitone_ratio(s(12.0))) - 2.0).abs() < 1e-15);
    assert_eq!(e(bpm_hz(s(120.0))), 2.0);
    assert!(e(dissonance(s(440.0), s(440.0))).abs() < 1e-15, "unison is consonant");
    assert_eq!(e(wrap(s(-0.25))), 0.75);
    assert_eq!(e(mirror(s(0.25))), 0.25);
    assert_eq!(e(mirror(s(1.25))), 0.75);
    // Smoothstep orders 2..5 are fundsp's smooth3/5/7/9 on [0, 1]. The Horner forms from
    // fundsp (exact coefficients) agree to a few ulps (sum of |terms| <= 700 at x = 1, so
    // 1e-12 is generous).
    let horner: [(&str, usize, fn(f64) -> f64); 4] = [
        ("smooth3", 2, |x| (3.0 - 2.0 * x) * x * x),
        ("smooth5", 3, |x| ((x * 6.0 - 15.0) * x + 10.0) * x * x * x),
        ("smooth7", 4, |x| x.powi(4) * (35.0 - 84.0 * x + x * x * (70.0 - 20.0 * x))),
        ("smooth9", 5, |x| ((((70.0 * x - 315.0) * x + 540.0) * x - 420.0) * x + 126.0) * x.powi(5)),
    ];
    for (name, order, f) in horner {
        for i in 0..=40 {
            let x = i as f64 / 40.0;
            let got = match order {
                2 => e(s(x).smoothstep::<2>(None)),
                3 => e(s(x).smoothstep::<3>(None)),
                4 => e(s(x).smoothstep::<4>(None)),
                _ => e(s(x).smoothstep::<5>(None)),
            };
            assert!((got - f(x)).abs() < 1e-12, "{name} at {x}: {got} vs {}", f(x));
        }
    }

    // Catmull-Rom: through y1 and y2, exact on lines, max overshoot 1/8 of the range.
    assert_eq!(e(spline(s(3.0), s(1.0), s(2.0), s(7.0), s(0.0))), 1.0);
    assert_eq!(e(spline(s(3.0), s(1.0), s(2.0), s(7.0), s(1.0))), 2.0);
    assert!((e(spline(s(0.0), s(1.0), s(2.0), s(3.0), s(0.3))) - 1.3).abs() < 1e-15);
    assert!((e(spline(s(-1.0), s(1.0), s(1.0), s(-1.0), s(0.5))) - 1.25).abs() < 1e-15);

    // Scalar seeding hashes.
    for i in 0..100u64 {
        let r = rnd1(i);
        assert!((0.0..1.0).contains(&r));
    }
    assert_ne!(hash1(0), hash1(1));
}

/// Waveshapers against fundsp's `shape.rs` formulas, transcribed, with per-lane parameters.
#[test]
fn shapes_match_fundsp() {
    let h = [0.5, 1.0, 2.0, 7.0];
    let hv = V4::from_slice(&h);
    let pi = std::f64::consts::PI;
    let smooth9 = |x: f64| ((((70.0 * x - 315.0) * x + 540.0) * x - 420.0) * x + 126.0) * x.powi(5);
    for xi in noise_input(400, 31).into_iter().map(|v| 2.5 * v) {
        let x = V4::splat(xi);
        let got = [
            Clip(hv).tick(x),
            ClipTo {
                lo: V4::splat(-0.3),
                hi: hv * V4::splat(0.2),
            }
            .tick(x),
            Tanh(hv).tick(x),
            Atan(hv).tick(x),
            Softsign(hv).tick(x),
            Crush(hv).tick(x),
            SoftCrush(hv).tick(x),
        ];
        for lane in 0..4 {
            let hl = h[lane];
            let want = [
                (xi * hl).clamp(-1.0, 1.0),
                xi.clamp(-0.3, 0.2 * hl),
                (xi * hl).tanh(),
                (xi * (hl * pi * 0.5)).atan() * (2.0 / pi),
                xi * hl / (1.0 + xi.abs() * hl),
                // Thermite rounds ties to even, as `round_ties_even`.
                (xi * hl).round_ties_even() / hl,
                {
                    // `y + smooth9(f)` cancels when `y` is -1 and `f` is near 1, so the
                    // upper half uses `smooth9(f) = 1 - smooth9(1 - f)`: `y + 1` and
                    // `1 - f` are both exact there.
                    let y = (xi * hl).floor();
                    let f = xi * hl - y;
                    if f > 0.5 { ((y + 1.0) - smooth9(1.0 - f)) / hl } else { (y + smooth9(f)) / hl }
                },
            ];
            for (k, name) in ["clip", "clip_to", "tanh", "atan", "softsign", "crush", "soft_crush"]
                .iter()
                .enumerate()
            {
                assert!(
                    (got[k].extractv(lane) - want[k]).abs() < 1e-14,
                    "{name} x {xi} lane {lane}: {} vs {}",
                    got[k].extractv(lane),
                    want[k]
                );
            }
        }
    }

    // Adaptive: running RMS normalization ahead of the inner shape.
    let mut a = Adaptive::new(V4::splat(FS), V4::splat(0.01), Tanh(V4::ONE));
    let c = 0.5f64.powf(1.0 / (0.01 * FS));
    let mut s = 1.0e-3;
    for (n, xi) in noise_input(2000, 3).into_iter().enumerate() {
        s = c * s + (1.0 - c) * (1.0e-6 + xi * xi);
        let want = (xi / s.sqrt()).tanh();
        assert!(
            (a.tick(V4::splat(xi)).extract::<0>() - want).abs() < 1e-12,
            "adaptive sample {n}"
        );
    }
}

/// The algebraic shapes and the saturation combinators against their closed forms.
#[test]
fn saturation_blocks_closed_forms() {
    let h = [0.5, 1.0, 2.0, 7.0];
    let hv = V4::from_slice(&h);
    let alg = |u: f64| u / (1.0 + u * u).sqrt();
    let (kp, kn) = ([1.0, 2.0, 0.5, 3.0], [1.0, 0.25, 4.0, 1.5]);
    let mut asym = Asymmetric::new(Algebraic(V4::ONE), V4::from_slice(&kp), V4::from_slice(&kn));
    let mut oe = OddEven {
        odd: Algebraic(V4::ONE),
        even: AlgebraicEven(hv),
        amount: V4::from_slice(&[0.0, 0.1, -0.3, 1.0]),
    };
    let mut driven = Driven::new(Algebraic(V4::ONE), hv);
    for xi in noise_input(400, 57).into_iter().map(|v| 4.0 * v) {
        let x = V4::splat(xi);
        let got = [
            Algebraic(hv).tick(x),
            AlgebraicEven(hv).tick(x),
            asym.tick(x),
            oe.tick(x),
            driven.tick(x),
            driven.tick_gain_p::<thermite_audio::policy::DefaultAudioPolicy>(x, hv * V4::splat(3.0)),
        ];
        for lane in 0..4 {
            let (hl, a) = (h[lane], [0.0, 0.1, -0.3, 1.0][lane]);
            let k = if xi > 0.0 { kp[lane] } else { kn[lane] };
            let u2 = (xi * hl) * (xi * hl);
            let want = [
                alg(xi * hl),
                alg(u2),
                alg(k * xi) / k,
                alg(xi) + a * alg(u2),
                alg(hl * xi) / hl,
                alg(3.0 * hl * xi) / (3.0 * hl),
            ];
            for (j, name) in ["algebraic", "even", "asymmetric", "odd_even", "driven", "driven_gain"]
                .iter()
                .enumerate()
            {
                let g = got[j].extractv(lane);
                assert!(
                    (g - want[j]).abs() < 1e-14 * want[j].abs().max(1.0),
                    "{name} x {xi} lane {lane}: {g} vs {}",
                    want[j]
                );
            }
        }
    }

    // Unit gain for small signals on both half-waves, whatever the drives.
    for xi in [1e-7, -1e-7] {
        let y = asym.tick(V4::splat(xi)) / V4::splat(xi);
        let d = driven.tick(V4::splat(xi)) / V4::splat(xi);
        for lane in 0..4 {
            assert!((y.extractv(lane) - 1.0).abs() < 1e-12, "asymmetric slope at 0, lane {lane}");
            assert!((d.extractv(lane) - 1.0).abs() < 1e-12, "driven slope at 0, lane {lane}");
        }
    }
}

/// Emphasis: the post-shelf inverts the pre-shelf exactly, so a linear inner node gives
/// the identity, while a saturating one changes high and low emphasis differently.
#[test]
fn emphasis_shelves_are_inverse() {
    let (fs, q) = (V4::splat(FS), V4::splat(0.7));
    let cut = V4::from_slice(&[200.0, 1000.0, 3000.0, 9000.0]);
    let gain = V4::from_slice(&[0.25, 2.0, 4.0, 10.0]);
    let mut hi = Emphasis::high(fs, cut, q, gain, Gain(V4::ONE));
    let mut lo = Emphasis::low(fs, cut, q, gain, Gain(V4::ONE));
    for (n, xi) in noise_input(4000, 77).into_iter().enumerate() {
        let x = V4::splat(xi);
        let (a, b) = (hi.tick(x), lo.tick(x));
        for lane in 0..4 {
            assert!((a.extractv(lane) - xi).abs() < 1e-11, "high shelf pair, sample {n} lane {lane}");
            assert!((b.extractv(lane) - xi).abs() < 1e-11, "low shelf pair, sample {n} lane {lane}");
        }
    }

    // A tone above the shelf saturates more with high emphasis than with low.
    let mut hi = Emphasis::high(fs, V4::splat(1000.0), q, V4::splat(8.0), Algebraic(V4::ONE));
    let mut lo = Emphasis::low(fs, V4::splat(1000.0), q, V4::splat(8.0), Algebraic(V4::ONE));
    let (mut eh, mut el) = (0.0, 0.0);
    for n in 0..9600 {
        let xi = 0.5 * (std::f64::consts::TAU * 6000.0 * n as f64 / FS).sin();
        let (a, b) = (hi.tick(V4::splat(xi)).extract::<0>(), lo.tick(V4::splat(xi)).extract::<0>());
        if n >= 4800 {
            eh += (a - xi) * (a - xi);
            el += (b - xi) * (b - xi);
        }
    }
    assert!(eh > 10.0 * el, "high emphasis deviates {eh}, low {el}");
}

/// Compressor: static curve (soft knee with feed-forward, hard knee with feedback), one-pole
/// attack and release, and linked lanes.
#[test]
fn compressor_curve_and_ballistics() {
    let fs = V4::splat(FS);
    let (t, r, w) = (-20.0, 4.0, 6.0);
    // Giannoulis et al. 2012, eq. 4, written out.
    let curve = |l: f64| {
        let o = l - t;
        let s = 1.0 / r - 1.0;
        if 2.0 * o < -w {
            0.0
        } else if 2.0 * o.abs() <= w {
            s * (o + w / 2.0) * (o + w / 2.0) / (2.0 * w)
        } else {
            s * o
        }
    };
    let ff = Compressor::new(
        fs,
        V4::splat(t),
        V4::splat(r),
        V4::splat(w),
        V4::splat(0.001),
        V4::splat(0.05),
        Topology::FeedForward,
        Link::Independent,
    );
    for l in [-40.0, -24.0, -23.0, -21.0, -20.0, -18.0, -17.0, -10.0, 0.0] {
        let got = ff.static_reduction(V4::splat(l)).extract::<0>();
        assert!((got - curve(l)).abs() < 1e-12, "static curve at {l} dB: {got} vs {}", curve(l));
    }

    // A constant level settles on the static curve. The reduction moves as a one-pole
    // at the attack rate while deepening.
    let alpha_a = 1.0 - (-1.0 / (0.001 * FS)).exp();
    let levels = [-30.0, -20.0, -12.0, -3.0];
    let amp: Vec<f64> = levels.iter().map(|l: &f64| 10f64.powf(l / 20.0)).collect();
    let x = V4::from_slice(&amp);
    let mut c = ff;
    for n in 1..=2000 {
        let y = c.tick(x);
        for lane in 0..4 {
            let g = curve(levels[lane]);
            let want = g * (1.0 - (1.0 - alpha_a).powi(n));
            let got = c.reduction().extractv(lane);
            assert!((got - want).abs() < 1e-9, "attack step {n} lane {lane}: {got} vs {want}");
            if n == 2000 {
                let out = 20.0 * (y.extractv(lane) / amp[lane]).log10();
                assert!((out - g).abs() < 1e-9, "settled gain lane {lane}: {out} vs {g}");
            }
        }
    }
    // Release toward 0 dB at the release rate.
    let alpha_r = 1.0 - (-1.0 / (0.05 * FS)).exp();
    let start = c.reduction();
    for n in 1..=500 {
        c.tick(V4::splat(1e-9));
        for lane in 0..4 {
            let want = start.extractv(lane) * (1.0 - alpha_r).powi(n);
            assert!((c.reduction().extractv(lane) - want).abs() < 1e-9, "release step {n} lane {lane}");
        }
    }

    // Feedback, hard knee: the settled output level obeys y - T = (x - T) / R above T.
    let mut fb = Compressor::new(
        fs,
        V4::splat(t),
        V4::splat(r),
        V4::ZERO,
        V4::splat(0.001),
        V4::splat(0.05),
        Topology::Feedback,
        Link::Independent,
    );
    let levels = [-15.0, -10.0, -5.0, 0.0];
    let x = V4::from_slice(&levels.map(|l: f64| 10f64.powf(l / 20.0)));
    let mut y = V4::ZERO;
    for _ in 0..20000 {
        y = fb.tick(x);
    }
    for lane in 0..4 {
        let out = 20.0 * y.extractv(lane).log10();
        let want = t + (levels[lane] - t) / r;
        assert!((out - want).abs() < 1e-6, "feedback lane {lane}: {out} vs {want} dB");
    }

    // Linked: every lane gets the loudest lane's gain.
    let mut linked = Compressor::new(
        fs,
        V4::splat(t),
        V4::splat(r),
        V4::splat(w),
        V4::splat(0.001),
        V4::splat(0.05),
        Topology::FeedForward,
        Link::Max,
    );
    let x = V4::from_slice(&[0.01, 0.5, 0.1, 0.02]);
    for _ in 0..5000 {
        linked.tick(x);
    }
    let g = curve(20.0 * 0.5f64.log10());
    for lane in 0..4 {
        assert!((linked.reduction().extractv(lane) - g).abs() < 1e-9, "linked lane {lane}");
    }

    // Negative ratio (feed-forward, hard knee): the settled output level falls as the
    // input rises above the threshold, by (1/R) dB per dB.
    let mut neg = Compressor::new(
        fs,
        V4::splat(t),
        V4::splat(-1.0),
        V4::ZERO,
        V4::splat(0.001),
        V4::splat(0.05),
        Topology::FeedForward,
        Link::Independent,
    );
    let levels = [-30.0, -15.0, -10.0, -5.0];
    let x = V4::from_slice(&levels.map(|l: f64| 10f64.powf(l / 20.0)));
    let mut y = V4::ZERO;
    for _ in 0..5000 {
        y = neg.tick(x);
    }
    for lane in 0..4 {
        let out = 20.0 * y.extractv(lane).log10();
        let want = if levels[lane] > t { t - (levels[lane] - t) } else { levels[lane] };
        assert!((out - want).abs() < 1e-9, "negative ratio lane {lane}: {out} vs {want} dB");
    }

    // Key (side-chain): a quiet signal is turned down by a loud key's level.
    let mut duck = ff;
    duck.reset();
    let (quiet, key) = (V4::splat(0.01), V4::splat(0.5));
    let mut y = V4::ZERO;
    for _ in 0..5000 {
        y = duck.tick_key_p::<thermite_audio::policy::DefaultAudioPolicy>(quiet, key);
    }
    let g = curve(20.0 * 0.5f64.log10());
    let out = 20.0 * (y.extract::<0>() / 0.01).log10();
    assert!((out - g).abs() < 1e-9, "keyed gain {out} vs {g}");
}

/// Meters against fundsp's `MeterState::tick` (peak and RMS), transcribed. A level
/// halves in `timescale`.
#[test]
fn meters_match_fundsp() {
    let ts = 0.05;
    let mut peak = PeakMeter::<V4>::splat(FS, ts);
    let mut rms = RmsMeter::<V4>::splat(FS, ts);
    let c = 0.5f64.powf(1.0 / (ts * FS));
    let (mut sp, mut sr) = (0.0f64, 0.0f64);
    for (n, xi) in noise_input(3000, 41).into_iter().enumerate() {
        sp = (sp * c).max(xi.abs());
        sr = sr * c + xi * xi * (1.0 - c);
        assert!(
            (peak.tick(V4::splat(xi)).extract::<0>() - sp).abs() < 1e-14,
            "peak sample {n}"
        );
        // fundsp forms 1 - c by subtraction, and one ulp of c is ulp / (1 - c) ~ 4e-13 of it.
        let got = rms.tick(V4::splat(xi)).extract::<0>();
        assert!(
            (got - sr.sqrt()).abs() < 1e-11 * sr.sqrt(),
            "rms sample {n}: {got} vs {} (state {sr})",
            sr.sqrt()
        );
    }
    let start = peak.level().extract::<0>();
    for _ in 0..(ts * FS).round() as usize {
        peak.tick(V4::ZERO);
    }
    assert!(
        (peak.level().extract::<0>() / start - 0.5).abs() < 1e-9,
        "peak halves in timescale"
    );
}

/// Long time constants in f32: an increment `c (x - v)` below half an ulp of `v`
/// rounds away, so each stage stalls within `2^-25 / c` of its input (for `v` in
/// 0.5...1). Plain f32 lanes stop exactly that short, and the same smoothers over
/// `Compensated<f32x8>` lanes settle on the input.
#[test]
fn smoothers_in_f32_stall_and_compensated_settles() {
    use thermite_compensated::Compensated;
    type C = Compensated<F8>;
    let samples = 100_000.0f32;
    let c = halfway_coeff(F8::splat(samples)).extract::<0>() as f64;
    let rc = 1.0 - 0.5f64.powf(1.0 / FS);

    let fs = F8::splat(FS as f32);
    let mut follow = Follow::new(fs, F8::splat(samples / FS as f32));
    let mut rms = RmsMeter::new(fs, F8::splat(1.0));
    let cfs = C::new(fs);
    let mut cfollow = Follow::new(cfs, C::new(F8::splat(samples / FS as f32)));
    let mut crms = RmsMeter::new(cfs, C::new(F8::ONE));
    let (mut f, mut r, mut cf, mut cr) = (F8::ZERO, F8::ZERO, C::new(F8::ZERO), C::new(F8::ZERO));
    follow.tick(F8::ZERO);
    cfollow.tick(C::new(F8::ZERO));
    for _ in 0..(60.0 / c) as usize {
        f = follow.tick(F8::splat(0.8));
        r = rms.tick(F8::splat(0.9));
        cf = cfollow.tick(C::new(F8::splat(0.8)));
        cr = crms.tick(C::new(F8::splat(0.9)));
    }

    let half_ulp = 2f64.powi(-25);
    let (f, r) = (f.extract::<0>() as f64, r.extract::<0>() as f64);
    // Three stages, each stalling up to half_ulp / c short, RMS state 0.81 likewise.
    assert!(
        0.8 - f <= 3.0 * half_ulp / c * 1.01 && 0.8 - f > 0.0,
        "follow stalls within the bound: {f}"
    );
    assert!(
        (0.81 - r * r) <= half_ulp / rc * 1.01,
        "rms stalls within the bound: {r}"
    );
    let (cf, cr) = (cf.value().extract::<0>() as f64, cr.value().extract::<0>() as f64);
    assert!((cf - 0.8).abs() < 1e-6, "compensated follow settles: {cf}");
    assert!((cr - 0.9).abs() < 1e-6, "compensated rms settles: {cr}");
}

/// Equal-power pan: cos^2 + sin^2 = 1, hard left / center / hard right.
#[test]
fn pan_weights_equal_power() {
    let (l, r) = pan_weights(V4::from_slice(&[-1.0, 0.0, 1.0, 0.3]));
    for lane in 0..4 {
        let (a, b) = (l.extractv(lane), r.extractv(lane));
        assert!((a * a + b * b - 1.0).abs() < 1e-15, "lane {lane} power");
    }
    assert!(
        (l.extractv(0) - 1.0).abs() < 1e-15 && r.extractv(0).abs() < 1e-15,
        "hard left"
    );
    assert!(
        (l.extractv(1) - 0.5f64.sqrt()).abs() < 1e-15 && (r.extractv(1) - 0.5f64.sqrt()).abs() < 1e-15,
        "center"
    );
    assert!(
        l.extractv(2).abs() < 1e-15 && (r.extractv(2) - 1.0).abs() < 1e-15,
        "hard right"
    );
}

/// `Limiter::from_attack` looks ahead `round(attack fs)` samples, as fundsp's
/// `limiter`: the same output as `new` given that look-ahead.
#[test]
fn limiter_from_attack() {
    for (attack, release) in [(0.001, 0.05), (0.00051, 0.01), (1e-6, 0.01)] {
        let lookahead = (attack * FS).round() as usize;
        let mut a = Owned::<V4, _>::new(Limiter::<V4>::from_attack(FS, attack, release));
        let mut b = Owned::<V4, _>::new(Limiter::new(
            V4::splat(FS),
            lookahead,
            V4::splat(attack),
            V4::splat(release),
        ));
        let x = noise_input(4 * 2000, 73);
        for t in 0..2000 {
            let xin = V4::from_slice(&x[4 * t..][..4]) * V4::splat(if (t / 200) % 2 == 1 { 4.0 } else { 0.5 });
            assert_eq!(a.tick(xin), b.tick(xin), "attack {attack} sample {t}");
        }
    }
}

/// fundsp's `Limiter` tick, transcribed with the window peak as a plain max over the
/// last `L` amplitudes (not a tree) and the outgoing sample (which fundsp leaves out), on a four-channel bus with loud bursts, and a
/// constant input `a > 1` settles to `a / (1.1 a)` (fundsp's 10% headroom).
#[test]
fn limiter_matches_fundsp() {
    let (lookahead, attack, release) = (48usize, 0.001, 0.05);
    let mut lim = Owned::<V4, _>::new(Limiter::new(
        V4::splat(FS),
        lookahead,
        V4::splat(attack),
        V4::splat(release),
    ));
    let (a, r) = (
        fundsp_halfway_coeff(0.4 * attack * FS),
        fundsp_halfway_coeff(0.4 * release * FS),
    );
    let pole = |input: f64, current: f64, af: f64, rf: f64| {
        current + (input - current).max(0.0) * af - (current - input).max(0.0) * rf
    };
    let (mut amps, mut frames) = (vec![0.0f64; lookahead], vec![[0.0f64; 4]; lookahead]);
    let (mut v, mut an, mut rn, mut index, mut filled) = ([0.0f64; 3], 1.0, 1.0, 0usize, 0usize);
    let x = noise_input(4 * 3000, 71);
    for t in 0..3000 {
        let burst = if (t / 300) % 3 == 1 { 4.0 } else { 0.5 };
        let frame: [f64; 4] = core::array::from_fn(|c| burst * x[4 * t + c]);
        let got = lim.tick(V4::from_slice(&frame));

        let outgoing = amps[index];
        amps[index] = frame.iter().fold(0.0f64, |m, s| m.max(s.abs()));
        let total = amps.iter().fold(0.0f64, |m, &s| m.max(s));
        let want = if filled < lookahead {
            frames[index] = frame;
            filled += 1;
            if filled == lookahead {
                v = [total; 3];
            }
            [0.0; 4]
        } else {
            let out = frames[index];
            frames[index] = frame;
            let target = (total.max(outgoing) * 1.10).max(1.0);
            v[0] = pole(target, v[0], an, rn);
            v[1] = pole(v[0], v[1], an, rn);
            v[2] = pole(v[1], v[2], an, rn);
            (an, rn) = (a, r);
            out.map(|s| s * (1.0 / v[2]))
        };
        index = (index + 1) % lookahead;
        for c in 0..4 {
            assert!(
                (got.extractv(c) - want[c]).abs() < 1e-12,
                "t {t} channel {c}: {} vs {}",
                got.extractv(c),
                want[c]
            );
        }
    }

    let mut lim = Owned::<V4, _>::new(Limiter::new(
        V4::splat(FS),
        lookahead,
        V4::splat(attack),
        V4::splat(release),
    ));
    let mut y = V4::ZERO;
    for _ in 0..20_000 {
        y = lim.tick(V4::from_slice(&[3.0, -3.0, 1.5, 0.0]));
    }
    let g = 1.0 / 1.1;
    for (c, want) in [g, -g, 0.5 * g, 0.0].into_iter().enumerate() {
        assert!(
            (y.extractv(c) - want).abs() < 1e-12,
            "steady channel {c}: {}",
            y.extractv(c)
        );
    }
}

/// Envelope: a linear control comes out exactly (linear ramps reproduce it). A curved
/// one is hit exactly at every segment boundary and ramps linearly between.
#[test]
fn envelope_ramps_between_samples() {
    let dt = 1.0 / FS;
    let mut lin = Envelope::new(V4::splat(FS), 32, |t: V4| {
        t * V4::from_slice(&[2.0, -1.0, 0.5, 10.0]) + V4::splat(0.25)
    });
    let mut sq = Envelope::new(V4::splat(FS), 32, |t: V4| t * t * V4::splat(1000.0));
    for n in 0..640 {
        let t = n as f64 * dt;
        let (a, b) = (lin.tick(V4::ZERO), sq.tick(V4::ZERO));
        for (lane, k) in [2.0, -1.0, 0.5, 10.0].into_iter().enumerate() {
            assert!(
                (a.extractv(lane) - (k * t + 0.25)).abs() < 1e-12,
                "linear n {n} lane {lane}"
            );
        }
        let (n0, n1) = ((n / 32 * 32) as f64 * dt, ((n / 32 + 1) * 32) as f64 * dt);
        let want = 1000.0 * (n0 * n0 + (n1 * n1 - n0 * n0) * (t - n0) / (n1 - n0));
        assert!(
            (b.extract::<0>() - want).abs() < 1e-12,
            "square n {n}: {} vs {want}",
            b.extract::<0>()
        );
    }
}

/// ADSR against fundsp's `ads` and release formula at known event times: gate on at
/// sample 0 (attacks here, see the type's docs), off at 0.4 s, on again at 0.8 s.
#[test]
fn adsr_follows_gate() {
    let (a, d, s, r) = (0.01, 0.05, 0.6, 0.1);
    let mut env = Adsr::<V4>::splat(FS, a, d, s, r);
    let ads_ref = |t: f64| {
        if t < a {
            t / a
        } else if t - a < d {
            1.0 + (s - 1.0) * (t - a) / d
        } else {
            s
        }
    };
    let dt = 1.0 / FS;
    let (off, on2) = (0.4 * FS, 0.8 * FS);
    for n in 0..(1.2 * FS) as usize {
        let gate = if (n as f64) < off || n as f64 >= on2 { 1.0 } else { 0.0 };
        let got = env.tick(V4::splat(gate)).extract::<0>();
        let nf = n as f64;
        let want = if nf < off {
            ads_ref(nf * dt)
        } else if nf < on2 {
            ads_ref(nf * dt) * (1.0 - (nf - off) * dt / r).clamp(0.0, 1.0)
        } else {
            ads_ref((nf - on2) * dt)
        };
        assert!((got - want).abs() < 1e-9, "n {n}: {got} vs {want}");
    }
    // The shape helper on its own, per lane.
    let t = V4::from_slice(&[0.005, 0.03, 0.2, 0.0]);
    let shape = ads(V4::splat(a), V4::splat(d), V4::splat(s), t);
    for (lane, tl) in [0.005, 0.03, 0.2, 0.0].into_iter().enumerate() {
        assert!((shape.extractv(lane) - ads_ref(tl)).abs() < 1e-15, "ads lane {lane}");
    }
}

// ---- plucked strings ----

use thermite_dsp::node::SliceNode;
use thermite_audio::synths::pluck::{KsString, Pluck, Strum, render_strum, strum_buffer_len};

/// Fundamental of `x` from the autocorrelation peak near `fs / f0` (immune to strong
/// upper harmonics), refined by a parabola through the peak and its neighbors.
fn measured_pitch(x: &[f64], fs: f64, f0: f64) -> f64 {
    let ac = |lag: usize| -> f64 { x.iter().zip(&x[lag..]).map(|(a, b)| a * b).sum() };
    let p = fs / f0;
    let best = ((p * 0.9) as usize..=(p * 1.1) as usize)
        .max_by(|&a, &b| ac(a).total_cmp(&ac(b)))
        .expect("non-empty range");
    let (a, b, c) = (ac(best - 1), ac(best), ac(best + 1));
    fs / (best as f64 + 0.5 * (a - c) / (a - 2.0 * b + c))
}

/// Both strings' loops are one period long, so each lane sounds at its frequency
/// (within 5 cents, measured after the first quarter second).
#[test]
fn plucked_strings_are_in_tune() {
    let fs = 48_000.0;
    let freqs = V4::from_slice(&[98.0, 196.0, 392.0, 440.0]);
    let fsv = V4::splat(fs);

    let pluck = Pluck::new(fsv, freqs, V4::splat(0.5), V4::splat(0.3));
    let mut pbuf = vec![0.0; pluck.buffer_len()];
    pluck.excite(&mut pbuf, 1);
    let mut ks = KsString::new(fsv, freqs, V4::splat(4.0));
    let mut kbuf = vec![0.0; ks.buffer_len()];
    ks.excite(&mut kbuf, 2, fsv, V4::splat(0.13), V4::splat(3000.0));

    let (mut p, mut k) = (Borrowed::new(pluck, &mut pbuf), Borrowed::new(ks, &mut kbuf));
    let (mut py, mut ky) = (vec![[0.0; 4]; 48_000], vec![[0.0; 4]; 48_000]);
    for t in 0..48_000 {
        p.tick(V4::splat(0.0)).copy_to_slice(&mut py[t]);
        k.tick(V4::splat(0.0)).copy_to_slice(&mut ky[t]);
    }
    for (name, y) in [("Pluck", &py), ("KsString", &ky)] {
        for lane in 0..4 {
            let f0 = freqs.extractv(lane);
            let tail: Vec<f64> = y[12_000..].iter().map(|v| v[lane]).collect();
            let cents = 1200.0 * (measured_pitch(&tail, fs, f0) / f0).log2();
            assert!(cents.abs() < 5.0, "{name} {f0} Hz: {cents:.2} cents");
        }
    }
}

/// fundsp's `Pluck::tick`, transcribed per lane from the same delay line, with its
/// constants from `Pluck::new`, `initialize_line`, `fir3` and `Allpole::set_delay`.
#[test]
fn pluck_matches_fundsp_transcription() {
    let fs = 44_100.0;
    let freqs = [110.0, 233.1, 441.0, 1000.0];
    let (gps, damping) = (0.4, 0.6);
    let pluck = Pluck::new(
        V4::splat(fs),
        V4::from_slice(&freqs),
        V4::splat(gps),
        V4::splat(damping),
    );
    let mut buf = vec![0.0; pluck.buffer_len()];
    let mut lines = Vec::new();
    for lane in 0..4 {
        let line: Vec<f64> = (0..pluck.loop_len(lane))
            .map(|k| ((k * 7 + lane) % 13) as f64 / 6.5 - 1.0)
            .collect();
        pluck.set_line(&mut buf, lane, &line);
        lines.push(line);
    }
    let input = |t: usize| if t == 100 { 0.25 } else { 0.0 };
    let mut node = Borrowed::new(pluck, &mut buf);
    let got: Vec<V4> = (0..3000).map(|t| node.tick(V4::splat(input(t)))).collect();

    for lane in 0..4 {
        let f = freqs[lane];
        let total = fs / f - 1.0;
        let loop_delay = (total - 0.2).floor();
        let d = total - loop_delay;
        assert_eq!(lines[lane].len(), loop_delay as usize, "line length");
        let eta = (1.0 - d) / (1.0 + d);
        let gain = gps.powf(1.0 / f);
        let alpha = ((1.0 - damping) + 1.0) / 2.0;
        let beta = (1.0 - alpha) / 2.0;
        let (mut line, mut pos) = (lines[lane].clone(), 0);
        let (mut v, mut x1, mut y1) = ([0.0; 3], 0.0, 0.0);
        for t in 0..3000 {
            let out = line[pos] * gain + input(t);
            v = [out, v[0], v[1]];
            let fir = beta * v[0] + alpha * v[1] + beta * v[2];
            let y = eta * (fir - y1) + x1;
            (x1, y1) = (fir, y);
            line[pos] = y;
            pos = (pos + 1) % line.len();
            let g = got[t].extractv(lane);
            assert!((g - y).abs() <= 1e-12, "lane {lane} t {t}: {g} vs {y}");
        }
    }
}

/// The anti-flashbang strum's string (`cue.rs` `pluck`), transcribed per lane: its
/// excitation from the same noise, and its loop from the same delay line.
#[test]
fn ks_string_matches_anti_flashbang_transcription() {
    let fs = 48_000.0;
    let freqs = [98.0, 146.83, 246.94, 392.0];
    let decay = 1.5;
    let mut ks = KsString::new(V4::splat(fs), V4::from_slice(&freqs), V4::splat(decay));
    let mut buf = vec![0.0; ks.buffer_len()];

    // Excitation: noise -> one-pole lowpass -> pick-position comb.
    let (seed, pick_pos, bw) = (9u64, 0.13, 3000.0);
    ks.excite(&mut buf, seed, V4::splat(fs), V4::splat(pick_pos), V4::splat(bw));
    let mut noise = Noise::<V4>::seeded(seed);
    let r = (-std::f64::consts::PI * bw / fs).exp();
    let max_n = (0..4).map(|l| ks.loop_len(l)).max().expect("four lanes");
    let raw: Vec<V4> = (0..max_n).map(|_| noise.tick(V4::splat(0.0))).collect();
    for lane in 0..4 {
        let n = ks.loop_len(lane);
        assert_eq!(n, (fs / freqs[lane] + 0.5 - 0.1).floor() as usize, "line length");
        let mut lp = 0.0;
        let mut want = Vec::with_capacity(n);
        for v in &raw[..n] {
            lp = (1.0 - r) * v.extractv(lane) + r * lp;
            want.push(lp);
        }
        let pick = ((pick_pos * n as f64).round_ties_even() as usize).clamp(1, n - 1);
        for i in (pick..n).rev() {
            want[i] -= want[i - pick];
        }
        let mut got = vec![0.0; n];
        ks.read_line(&buf, lane, &mut got);
        for k in 0..n {
            assert!(
                (got[k] - want[k]).abs() <= 1e-12,
                "lane {lane} slot {k}: {} vs {}",
                got[k],
                want[k]
            );
        }
    }

    // Loop, from a known line.
    let mut lines = Vec::new();
    for lane in 0..4 {
        let line: Vec<f64> = (0..ks.loop_len(lane))
            .map(|k| ((k * 5 + 3 * lane) % 11) as f64 / 5.5 - 1.0)
            .collect();
        ks.set_line(&mut buf, lane, &line);
        lines.push(line);
    }
    let mut node = Borrowed::new(ks, &mut buf);
    let got: Vec<V4> = (0..4000).map(|_| node.tick(V4::splat(0.0))).collect();
    for lane in 0..4 {
        let f0 = freqs[lane];
        let total = fs / f0 + 0.5;
        let mut n = total.floor() as usize;
        let mut d = total - n as f64;
        if d < 0.1 {
            n -= 1;
            d += 1.0;
        }
        assert_eq!(n, lines[lane].len());
        let c = (1.0 - d) / (1.0 + d);
        let rho = 10f64.powf(-3.0 / (decay * f0));
        let (mut line, mut i) = (lines[lane].clone(), 0);
        let (mut ap_x1, mut ap_y1) = (0.0, 0.0);
        for t in 0..4000 {
            let y = line[i];
            let avg = 0.5 * (y + line[(i + 1) % n]);
            let ap = c * avg + ap_x1 - c * ap_y1;
            (ap_x1, ap_y1) = (avg, ap);
            line[i] = rho * ap;
            i = (i + 1) % n;
            let g = got[t].extractv(lane);
            assert!((g - y).abs() <= 1e-12, "lane {lane} t {t}: {g} vs {y}");
        }
    }
}

/// String `s` always uses noise seed `seed + s`, so a strum renders the same at any
/// vector width (two groups of four strings, or one group of eight with two idle).
/// Before the second string's onset (75 ms) only the first string sounds.
#[test]
fn strum_is_width_invariant() {
    type D8 = thermite::backend::scalar::f64x8;
    let fs = 48_000u32;
    let strum = Strum::<f64>::g_major();
    let len = strum.len(fs);
    assert_eq!(len, ((0.075 * 6.0 + 1.5) * 48_000.0f64) as usize);
    let (mut a, mut b) = (vec![0.0; len], vec![0.0; len]);
    let mut buf = vec![0.0; strum_buffer_len::<V4>(&strum, fs)];
    render_strum::<V4>(&strum, fs, &mut buf, &mut a);
    let mut buf = vec![0.0; strum_buffer_len::<D8>(&strum, fs)];
    render_strum::<D8>(&strum, fs, &mut buf, &mut b);
    if let Some(t) = (0..len).find(|&t| a[t] != b[t]) {
        panic!("render depends on vector width: sample {t}: {} vs {}", a[t], b[t]);
    }
    assert!(a.iter().all(|v| v.is_finite()));

    let mut solo = KsString::new(V4::splat(48_000.0), V4::splat(98.0), V4::splat(1.5));
    let mut sbuf = vec![0.0; solo.buffer_len()];
    solo.excite(
        &mut sbuf,
        strum.seed,
        V4::splat(48_000.0),
        V4::splat(0.13),
        V4::splat(3000.0),
    );
    let mut solo = Borrowed::new(solo, &mut sbuf);
    let onset = (0.075f64 * 48_000.0).floor() as usize;
    for t in 0..onset {
        assert_eq!(a[t], solo.tick(V4::splat(0.0)).extractv(0), "sample {t}");
    }
}

// ---- Synthesis primitives: modal banks, one-shot shapes, events ----

use thermite_audio::envelope::{CosineShot, ExpDecay};
use thermite_dsp::event::PoissonEvents;
use thermite_audio::modal::{ModalBank, ModalIr, modal_ir, render_modes, t60_at};

/// Unit roundoff of f64.
const U64: f64 = f64::EPSILON / 2.0;

/// The impulse response is `g r^n sin((n + 1) theta) / sin(theta)` with `r = 10^(-3 /
/// (t60 fs))`, evaluated independently in f64.
///
/// Tolerance: each step rounds at most `2u (|a1 y1| + |a2 y2| + |y|) <= 8u A` (`A = g /
/// sin(theta)` bounds the response), and the response to that error is bounded by `1 /
/// sin(theta)`, so `n` steps add up to `8 u n A / sin(theta)`. Coefficient errors of a
/// few ulps move the poles by `|delta a| / (2 r sin(theta))`, a phase drift of at most
/// another `8 u n A / sin(theta)` after `n` samples. Doubled for the oracle's own
/// rounding.
#[test]
fn modal_bank_impulse_response_is_closed_form() {
    let f = [100.0, 1000.0, 5000.0, 15000.0];
    let t60 = [0.5, 0.1, 1.0, 0.05];
    let g = [1.0, 0.5, 2.0, 1.0];
    let n_len = 9600;
    let mut bank = ModalBank::new(
        V4::splat(FS),
        V4::from_slice(&f),
        V4::from_slice(&t60),
        V4::from_slice(&g),
    );
    let mut summed = bank;
    let mut ys = vec![[0.0; 4]; n_len];
    for n in 0..n_len {
        let y = bank.tick(V4::splat(if n == 0 { 1.0 } else { 0.0 }));
        for lane in 0..4 {
            let theta = std::f64::consts::TAU * f[lane] / FS;
            let r = 10f64.powf(-3.0 / (t60[lane] * FS));
            let a = g[lane] / theta.sin();
            let want = g[lane] * r.powi(n as i32) * ((n + 1) as f64 * theta).sin() / theta.sin();
            let tol = 32.0 * U64 * (n + 1) as f64 * a / theta.sin();
            let got = y.extractv(lane);
            assert!(
                (got - want).abs() <= tol,
                "lane {lane} n {n}: {got} vs {want} (tol {tol})"
            );
            ys[n][lane] = got;
        }
    }

    // -60 dB at T60: lane 1 has 48 samples per cycle and T60 = 4800 samples, a whole
    // number of cycles, so y[n + 4800] / y[n] = r^4800 = 10^-3. At n = 11 the sine is 1,
    // so y[11] = A and the ratio is off by the two samples' errors over A.
    let a1 = 0.5 / (std::f64::consts::TAU / 48.0).sin();
    let err = |n: f64| 32.0 * U64 * (n + 1.0) * a1 / (std::f64::consts::TAU / 48.0).sin();
    let ratio = ys[11 + 4800][1] / ys[11][1];
    assert!(
        (ratio - 1e-3).abs() <= (err(4811.0) + 1e-3 * err(11.0)) / (a1 - err(11.0)),
        "decay at T60 {ratio}"
    );

    // render_modes sums the lanes of the same bank driven the same way.
    let mut out = vec![0.0; 2000];
    render_modes::<V4>(std::slice::from_mut(&mut summed), &[1.0], &mut out);
    for n in 0..out.len() {
        let want: f64 = ys[n].iter().sum();
        assert!(
            (out[n] - want).abs() <= 4.0 * U64 * ys[n].iter().map(|v| v.abs()).sum::<f64>(),
            "sum at {n}: {} vs {want}",
            out[n]
        );
    }
}

/// A ringing bank's free response is `amplitude r^n sin(n theta + 2 pi phase)`.
#[test]
fn modal_bank_ringing_starts_at_phase() {
    let (f, t60, amp, phase) = (
        [440.0, 3000.0, 60.0, 9000.0],
        [0.3, 1.0, 2.0, 0.2],
        [1.0, 0.25, 3.0, 0.5],
        [0.0, 0.25, 0.6, 0.95],
    );
    let mut bank = ModalBank::ringing(
        V4::splat(FS),
        V4::from_slice(&f),
        V4::from_slice(&t60),
        V4::from_slice(&amp),
        V4::from_slice(&phase),
    );
    for n in 0..4800 {
        let y = bank.tick(V4::ZERO);
        for lane in 0..4 {
            let theta = std::f64::consts::TAU * f[lane] / FS;
            let r = 10f64.powf(-3.0 / (t60[lane] * FS));
            let want = amp[lane] * r.powi(n) * (n as f64 * theta + std::f64::consts::TAU * phase[lane]).sin();
            // As for the impulse response (amplitude bound `amp`), counted from the
            // state's start two samples back.
            let tol = 32.0 * U64 * (n + 3) as f64 * amp[lane] / theta.sin();
            assert!(
                (y.extractv(lane) - want).abs() <= tol,
                "lane {lane} n {n}: {} vs {want}",
                y.extractv(lane)
            );
        }
    }
}

/// Goertzel power of DFT bin `k` of `x` (already windowed).
fn goertzel(x: &[f64], k: usize) -> f64 {
    let c = 2.0 * (std::f64::consts::TAU * k as f64 / x.len() as f64).cos();
    let (mut s1, mut s2) = (0.0, 0.0);
    for &v in x {
        let s = v + c * s1 - s2;
        (s2, s1) = (s1, s);
    }
    s1 * s1 + s2 * s2 - c * s1 * s2
}

/// `modal_ir`'s energy in each flat band of its T60 curve falls 60 dB per that band's
/// T60.
///
/// Band energy per frame: the power of the DFT bins inside the band, Blackman-Harris
/// windowed (sidelobes under -92 dB, main lobe 4 bins), summed over 8 seeds. Every mode
/// in a flat band has the same `r`, and a windowed frame of `r^n` sinusoids has energy
/// proportional to `r^(2 start)` whatever the window, so the dB level falls on a line
/// of slope `-60 / T60` per second, fitted by least squares over the frames
/// starting in the first `T60 / 2` (30 dB). Bands keep two main lobes away from any
/// T60 change.
///
/// Tolerance: random phases and amplitudes make each frame's energy fluctuate around
/// the line. Each resolved bin's power is roughly exponential (relative deviation 1),
/// so with `B` bins and `M` modes in the band and `K` seeds the relative deviation is
/// `sigma = 1 / sqrt(min(B, M) K)`. Taking 3 sigma at both ends of the fit as worst
/// case, the slope (and so the T60) is within `2 * 10 log10(1 + 3 sigma) / 30` of
/// requested.
#[test]
fn modal_ir_band_decay_follows_t60_curve() {
    let fs = 16_000.0;
    let anchors = [
        (150.0, 0.4),
        (400.0, 0.4),
        (900.0, 0.2),
        (2000.0, 0.2),
        (3500.0, 0.1),
        (8000.0, 0.1),
    ];
    let (modes, low, high) = (600, 50.0, 7500.0);
    let seeds = 8;
    let (frame, hop) = (4096usize, 128usize);
    let len = 7600;
    let window: Vec<f64> = (0..frame)
        .map(|i| {
            let x = std::f64::consts::TAU * i as f64 / frame as f64;
            0.35875 - 0.48829 * x.cos() + 0.14128 * (2.0 * x).cos() - 0.01168 * (3.0 * x).cos()
        })
        .collect();
    // (band low, band high, T60)
    let bands: [(f64, f64, f64); 3] = [(180.0, 370.0, 0.4), (1000.0, 1900.0, 0.2), (3800.0, 7000.0, 0.1)];

    let irs: Vec<Vec<f64>> = (0..seeds)
        .map(|s| {
            let ir = ModalIr {
                modes,
                low,
                high,
                decay: &anchors,
                seed: 1000 * s as u64,
            };
            let mut out = vec![0.0; len];
            modal_ir::<V4>(&ir, fs, &mut out);
            out
        })
        .collect();

    for &(fa, fb, t60) in &bands {
        // The curve itself is flat here.
        let mid = V4::splat((fa * fb).sqrt());
        assert_eq!(t60_at(&anchors, mid).extractv(0), t60);

        let (ka, kb) = (
            (fa * frame as f64 / fs).ceil() as usize,
            (fb * frame as f64 / fs).floor() as usize,
        );
        let frames = (t60 / 2.0 * fs / hop as f64).floor() as usize + 1;
        assert!((frames - 1) * hop + frame <= len);
        let (mut ts, mut db) = (vec![], vec![]);
        for j in 0..frames {
            let start = j * hop;
            let mut e = 0.0;
            for ir in &irs {
                let x: Vec<f64> = (0..frame).map(|i| ir[start + i] * window[i]).collect();
                for k in ka..=kb {
                    e += goertzel(&x, k);
                }
            }
            ts.push(start as f64 / fs);
            db.push(10.0 * e.log10());
        }
        let n = ts.len() as f64;
        let (mt, md) = (ts.iter().sum::<f64>() / n, db.iter().sum::<f64>() / n);
        let slope = ts.iter().zip(&db).map(|(t, d)| (t - mt) * (d - md)).sum::<f64>()
            / ts.iter().map(|t| (t - mt).powi(2)).sum::<f64>();
        let measured = -60.0 / slope;

        let bins = (kb - ka + 1) as f64;
        let band_modes = modes as f64 * (fb / fa).ln() / (high / low).ln();
        let sigma = 1.0 / (bins.min(band_modes) * seeds as f64).sqrt();
        let tol = 2.0 * 10.0 * (1.0 + 3.0 * sigma).log10() / 30.0;
        assert!(
            (measured / t60 - 1.0).abs() <= tol,
            "band {fa}-{fb} Hz: T60 {measured} vs {t60} (tol {tol})"
        );
    }

    // The f32 instantiation runs and stays finite.
    let ir = ModalIr {
        modes: 37,
        low: 50.0f32,
        high: 7500.0,
        decay: &[(1000.0f32, 0.2f32)],
        seed: 3,
    };
    let mut out = vec![0.0f32; 4000];
    modal_ir::<F8>(&ir, 16_000.0, &mut out);
    assert!(out.iter().all(|v| v.is_finite()) && out.iter().any(|&v| v != 0.0));
}

/// `CosineShot` is the raised-cosine attack, hold and release from each lane's last
/// trigger (the input or `trigger`), and 0 before any.
#[test]
fn cosine_shot_is_closed_form() {
    let attack = [0.01, 0.0, 0.002, 0.005];
    let hold = [0.005, 0.01, 0.0, 0.001];
    let release = [0.02, 0.003, 0.004, 0.0];
    let mut shot = CosineShot::new(
        V4::splat(FS),
        V4::from_slice(&attack),
        V4::from_slice(&hold),
        V4::from_slice(&release),
    );
    let pi = std::f64::consts::PI;
    let mut since: [Option<usize>; 4] = [None; 4];
    for n in 0..3000 {
        // Input triggers lane i at sample 10 i, lane 0 again at 700 (mid-release).
        let mut x = [0.0; 4];
        for lane in 0..4 {
            if n == 10 * lane || (lane == 0 && n == 700) {
                x[lane] = 1.0;
                since[lane] = Some(0);
            }
        }
        // `trigger` restarts lane 2 at 1500.
        if n == 1500 {
            shot.trigger(V4::from_slice(&[0.0, 0.0, 1.0, 0.0]).cmp_gt(V4::ZERO));
            since[2] = Some(0);
        }
        let y = shot.tick(V4::from_slice(&x));
        for lane in 0..4 {
            let want = match since[lane] {
                None => 0.0,
                Some(m) => {
                    let m = m as f64;
                    let (a, h, r) = (FS * attack[lane], FS * hold[lane], FS * release[lane]);
                    let (he, end) = (a + h, a + h + r);
                    if m < a {
                        (1.0 - (pi * m / a).cos()) / 2.0
                    } else if m < he {
                        1.0
                    } else if m < end {
                        (1.0 + (pi * (m - he) / r).cos()) / 2.0
                    } else {
                        0.0
                    }
                }
            };
            assert!(
                (y.extractv(lane) - want).abs() <= 1e-14,
                "lane {lane} n {n}: {} vs {want}",
                y.extractv(lane)
            );
            if let Some(m) = &mut since[lane] {
                *m += 1;
            }
        }
    }
}

/// `ExpDecay` is the raised-cosine attack, then `d^m` on the `m`-th sample after it
/// (`d = 10^(-3 / (t60 fs))`), from each lane's last trigger.
///
/// Tolerance: `m` multiplies round by `u` each and `d` is off by a couple of ulps (its
/// exponent is tiny), so `d^m` is within `(m + 2) * 4u` relative, oracle included.
#[test]
fn exp_decay_is_closed_form() {
    let attack = [0.0, 0.001, 0.0005, 0.0];
    let t60 = [0.1, 0.5, 1.0, 2.0];
    let mut env = ExpDecay::new(V4::splat(FS), V4::from_slice(&attack), V4::from_slice(&t60));
    let pi = std::f64::consts::PI;
    let mut since: [Option<usize>; 4] = [None; 4];
    let mut at_t60 = 0.0;
    for n in 0..48_000 {
        let x = if n == 5 { 1.0 } else { 0.0 };
        if n == 5 {
            since = [Some(0); 4];
        }
        if n == 30_000 {
            env.trigger(V4::from_slice(&[0.0, 0.0, 0.0, 1.0]).cmp_gt(V4::ZERO));
            since[3] = Some(0);
        }
        let y = env.tick(V4::splat(x));
        for lane in 0..4 {
            let got = y.extractv(lane);
            match since[lane] {
                None => assert_eq!(got, 0.0, "lane {lane} n {n} before trigger"),
                Some(m) => {
                    let a = FS * attack[lane];
                    if (m as f64) < a {
                        let want = (1.0 - (pi * m as f64 / a).cos()) / 2.0;
                        assert!((got - want).abs() <= 1e-14, "attack lane {lane} n {n}");
                    } else {
                        let k = m - a.ceil() as usize;
                        let want = 10f64.powf(-3.0 / (t60[lane] * FS)).powi(k as i32);
                        let tol = (k + 2) as f64 * 4.0 * U64 * want;
                        assert!((got - want).abs() <= tol, "decay lane {lane} n {n}: {got} vs {want}");
                        if lane == 0 && k == 4800 {
                            at_t60 = got;
                        }
                    }
                }
            }
            if let Some(m) = &mut since[lane] {
                *m += 1;
            }
        }
    }
    // Lane 0 reaches -60 dB at T60 = 4800 samples.
    assert!(
        (at_t60 / 1e-3 - 1.0).abs() <= 4802.0 * 4.0 * U64,
        "level at T60 {at_t60}"
    );
}

/// Events chain into a triggered envelope: the shot restarts (output 0, then rising)
/// exactly on the samples with events.
#[test]
fn poisson_triggers_cosine_shot() {
    let sr = V4::splat(FS);
    let rate = V4::splat(300.0);
    let mut chain = (
        PoissonEvents::<V4>::seeded(2, sr, rate),
        CosineShot::new(sr, V4::splat(0.001), V4::splat(0.0), V4::splat(0.001)),
    );
    let mut events = PoissonEvents::<V4>::seeded(2, sr, rate);
    let mut seen = 0;
    let mut prev_event = [false; 4];
    for _ in 0..20_000 {
        let y = chain.tick(V4::ZERO);
        let c = events.tick(V4::ZERO);
        for lane in 0..4 {
            if c.extractv(lane) > 0.0 {
                assert_eq!(y.extractv(lane), 0.0);
                seen += 1;
            } else if prev_event[lane] {
                assert!(y.extractv(lane) > 0.0);
            }
            prev_event[lane] = c.extractv(lane) > 0.0;
        }
    }
    assert!(seen > 100);
}

/// `Dsf` against the sum it is a closed form of (Moorer 1976, fundsp `oscillator.rs:105-112`):
/// `sum_{k=0}^{n} r^k sin(f + k d)` with `f = 2 pi phase`, `d = spacing f`, over every
/// partial `hz (1 + k spacing)` up to 22050 Hz, the phase advanced before the output as in fundsp's
/// tick (`oscillator.rs:177-190`). The phase is tracked with the same FMA, so only the
/// closed form's rounding differs: its terms are O(1 / (1 - r)^2) before cancelling,
/// hence 1e-10 for r up to 0.9.
#[test]
fn dsf_is_the_discrete_summation() {
    use thermite_audio::oscillator::Dsf;
    let hz = [220.0, 1000.0, 50.0, 3000.0];
    let spacing = [1.0, 2.0, 1.0, 1.5];
    let r = [0.5, 0.3, 0.9, 0.7];
    let phase0 = [0.0, 0.25, 0.7, 0.1];
    let mut dsf = Dsf::new(
        V4::splat(FS),
        V4::from_slice(&phase0),
        V4::from_slice(&spacing),
        V4::from_slice(&r),
    );
    let dt = 1.0 / FS;
    let mut phase = phase0;
    for t in 0..400 {
        let y = dsf.tick(V4::from_slice(&hz));
        for lane in 0..4 {
            let p = hz[lane].mul_add(dt, phase[lane]);
            phase[lane] = p - p.floor();
            let f = std::f64::consts::TAU * phase[lane];
            let d = f * spacing[lane];
            let want: f64 = (0i32..)
                .take_while(|&k| hz[lane] * (1.0 + k as f64 * spacing[lane]) <= 22050.0)
                .map(|k| r[lane].powi(k) * (f + k as f64 * d).sin())
                .sum();
            assert!(
                (y.extractv(lane) - want).abs() < 1e-10,
                "t {t} lane {lane}: {} vs {want}",
                y.extractv(lane)
            );
        }
    }
    // 0 Hz holds its phase: at a quarter cycle and r = 1/2 the sum is that of
    // (1/2)^k cos(k pi / 2), which is 1 / (1 + 1/4).
    let mut still = Dsf::new(V4::splat(FS), V4::splat(0.25), V4::ONE, V4::splat(0.5));
    assert!((still.tick(V4::ZERO).extractv(0) - 0.8).abs() < 1e-12);
    // Roughness clamps to fundsp's 0.0001...0.9999.
    let clamped = Dsf::new(V4::splat(FS), V4::ZERO, V4::ONE, V4::from_slice(&[-1.0, 0.0, 1.0, 2.0])).roughness();
    assert_eq!(clamped.into_array().as_slice(), &[0.0001, 0.0001, 0.9999, 0.9999]);
}

/// `Rossler` and `Lorenz` against fundsp's ticks (`oscillator.rs:357-366`, `:416-425`)
/// transcribed in f64. Forward Euler on a chaotic system amplifies the last-bit
/// differences (FMAs, `dt` as `hz (1 / fs) 2.91` vs `2.91 hz / fs`) by the Lyapunov
/// growth, at most `e^8` over these 2000 steps, so 1e-9.
#[test]
fn chaotic_oscillators_match_fundsp() {
    use thermite_audio::oscillator::{Lorenz, Rossler};
    let x0 = [0.0, 0.3, 0.7, 0.99];
    let hz = [200.0, 440.0, 50.0, 1000.0];
    let mut ross = Rossler::new(V4::splat(FS), V4::from_slice(&x0));
    let mut lor = Lorenz::new(V4::splat(FS), V4::from_slice(&x0));
    let mut rs = x0.map(|x| (x, 1.0, 1.0));
    let mut ls = rs;
    for t in 0..2000 {
        let (yr, yl) = (ross.tick(V4::from_slice(&hz)), lor.tick(V4::from_slice(&hz)));
        for lane in 0..4 {
            let (x, y, z) = rs[lane];
            let (dx, dy, dz) = (-y - z, x + 0.15 * y, 0.2 + z * (x - 10.0));
            let dt = 2.91 * hz[lane] / FS;
            rs[lane] = (x + dx * dt, y + dy * dt, z + dz * dt);
            let want = rs[lane].0 * 0.05757;
            assert!((yr.extractv(lane) - want).abs() < 1e-9, "rossler t {t} lane {lane}");

            let (x, y, z) = ls[lane];
            let (dx, dy, dz) = (10.0 * (y - x), x * (28.0 - z) - y, x * y - (8.0 / 3.0) * z);
            let dt = hz[lane] / FS;
            ls[lane] = (x + dx * dt, y + dy * dt, z + dz * dt);
            let want = ls[lane].0 * 0.05107;
            assert!((yl.extractv(lane) - want).abs() < 1e-9, "lorenz t {t} lane {lane}");
        }
    }
}

/// `EnvelopeIn` from fundsp's segment rule (`envelope.rs:233-260`, no jitter): segment
/// `s` (samples `16 s .. 16 s + 16`) starts at `f(0, x_0)` for `s = 0`, else at the
/// previous segment's end, ends at `f(t_{16(s+1)}, x_{16 s})` (the input on its first
/// sample) and is linear in between. `f(t, x) = x + 3 t` per lane. 1e-12 covers the
/// accumulated time and slope roundings.
#[test]
fn envelope_in_samples_input_at_segment_starts() {
    use thermite_audio::envelope::EnvelopeIn;
    let scale = [1.0, -2.0, 0.5, 3.0];
    let mut env = EnvelopeIn::new(V4::splat(FS), 16, |t: V4, x: V4| x + t * V4::splat(3.0));
    let input = noise_input(160, 3);
    let dt = 1.0 / FS;
    let f = |t: f64, x: f64| x + 3.0 * t;
    for (n, &xn) in input.iter().enumerate() {
        let y = env.tick(V4::splat(xn) * V4::from_slice(&scale));
        let (s, j) = (n / 16, (n % 16) as f64);
        for lane in 0..4 {
            let x = |m: usize| input[m] * scale[lane];
            let start = if s == 0 {
                f(0.0, x(0))
            } else {
                f((16 * s) as f64 * dt, x(16 * (s - 1)))
            };
            let end = f((16 * (s + 1)) as f64 * dt, x(16 * s));
            let want = start + j * (end - start) / 16.0;
            assert!(
                (y.extractv(lane) - want).abs() < 1e-12,
                "n {n} lane {lane}: {} vs {want}",
                y.extractv(lane)
            );
        }
    }
}

/// `WavetableRef::new` accepts a well-formed layout and refuses each way a layout can
/// send a table read out of bounds. `read` gathers unchecked on the strength of it.
#[test]
fn wavetable_ref_new_checks_the_layout() {
    use thermite_audio::oscillator::WavetableRef;

    let pitch = [100.0f64, 200.0, 400.0];
    let search = [100.0f64];
    let (base, len) = ([0.0f64, 4.0, 8.0], [4.0f64, 4.0, 4.0]);
    let data = [0.0f64; 12];
    let ok = WavetableRef::new(&pitch, &search, &base, &len, &data).expect("a well-formed layout");
    assert_eq!((ok.tables(), ok.pitch()), (3, &pitch[..]));
    assert_eq!(ok.table(2).len(), 4);

    let refused = |pitch: &[f64], search: &[f64], base: &[f64], len: &[f64], data: &[f64], why: &str| {
        assert!(WavetableRef::new(pitch, search, base, len, data).is_none(), "accepted: {why}");
    };
    refused(&pitch[..2], &search, &base[..2], &len[..2], &data, "fewer than three tables");
    refused(&pitch, &search, &base[..2], &len, &data, "a table without a base");
    refused(&pitch, &search, &base, &len[..2], &data, "a table without a length");
    refused(&pitch, &[], &base, &len, &data, "an empty search");
    refused(&pitch, &search, &base, &len, &data[..11], "the last table past the data");
    refused(&pitch, &search, &[0.0, 4.0, 9.0], &len, &data, "a base past the data");
    refused(&pitch, &search, &base, &[4.0, 4.0, 3.0], &data, "a length that is not a power of two");
    refused(&pitch, &search, &base, &[4.0, 4.0, 0.0], &data, "an empty table");
    refused(&pitch, &search, &[0.0, 4.5, 8.0], &len, &data, "a fractional base");
    refused(&pitch, &search, &[0.0, -4.0, 8.0], &len, &data, "a negative base");
    refused(&pitch, &search, &[0.0, f64::NAN, 8.0], &len, &data, "a base that is not a number");
    refused(&pitch, &search, &base, &[4.0, f64::INFINITY, 4.0], &data, "an infinite length");
}

/// A wavetable's spectrum is the partials it was built from (fundsp `make_wave`,
/// `wavetable.rs:44-79`): bin `i` of `w[k] = s sum_l a_l sin(2 pi (l k / N + phi_l))`
/// is `s a_i (N / 2) e^{j (2 pi phi_i - pi / 2)}`, with `a_i` the amplitude times
/// `smooth5(clamp01((22000 - i p) / 2000))` up to `floor(22000 / p)` partials and 0
/// above. Checked by direct DFT on a few saw tables (`a_i = 1 / i`, even partials at
/// half a cycle) relative to the largest bin, and the shared scale peaks at 1.
#[test]
fn wavetable_spectrum_is_its_partials() {
    use thermite_audio::oscillator::Wavetable;
    let saw = Wavetable::<f64>::saw::<V4>();
    let view = saw.view();
    let peak = (0..view.tables())
        .flat_map(|t| view.table(t).iter())
        .fold(0.0f64, |m, &x| m.max(x.abs()));
    assert!((peak - 1.0).abs() < 1e-15, "shared scale peaks at 1: {peak}");
    for t in [0usize, 13, 30, view.tables() - 1] {
        let (w, p) = (view.table(t), view.pitch()[t]);
        let n = w.len();
        let harmonics = (22000.0 / p).floor() as usize;
        assert_eq!(
            n,
            (4 * harmonics).next_power_of_two().clamp(32, 8192),
            "table {t} length"
        );
        let bin = |i: usize| {
            let (mut re, mut im) = (0.0, 0.0);
            for (k, &x) in w.iter().enumerate() {
                let a = -std::f64::consts::TAU * ((i * k) % n) as f64 / n as f64;
                re += x * a.cos();
                im += x * a.sin();
            }
            (re * 2.0 / n as f64, im * 2.0 / n as f64)
        };
        let amp = |i: usize| {
            let f = p * i as f64;
            let u = ((22000.0 - f) / 2000.0).clamp(0.0, 1.0);
            u * u * u * (u * (6.0 * u - 15.0) + 10.0) / i as f64
        };
        let (re1, im1) = bin(1);
        let scale = re1.hypot(im1) / amp(1);
        for i in 1..(harmonics + 3).min(n / 2) {
            let (re, im) = bin(i);
            let want = if i <= harmonics { amp(i) * scale } else { 0.0 };
            let phi = if i % 2 == 1 { 0.0 } else { 0.5 };
            let ang = std::f64::consts::TAU * phi - std::f64::consts::FRAC_PI_2;
            assert!(
                (re - want * ang.cos()).abs() < 1e-12 && (im - want * ang.sin()).abs() < 1e-12,
                "table {t} bin {i}: ({re}, {im}) vs {want}"
            );
        }
    }
}

/// fundsp's `Wavetable::at` / `table_index` / `read` (`wavetable.rs:24-38`, `:160-225`)
/// transcribed in f64 over the same table data, with its `f64` interpolator literals.
fn fundsp_read(
    view: &thermite_audio::oscillator::WavetableRef<'_, f64>,
    hint: &mut usize,
    frequency: f64,
    phase: f64,
) -> f64 {
    fn optimal4x44(a0: f64, a1: f64, a2: f64, a3: f64, x: f64) -> f64 {
        let z = x - 0.5;
        let (even1, odd1, even2, odd2) = (a2 + a1, a2 - a1, a3 + a0, a3 - a0);
        let c0 = even1 * 0.4656725512077848 + even2 * 0.03432729708429672;
        let c1 = odd1 * 0.5374383075356016 + odd2 * 0.1542946255730746;
        let c2 = even1 * -0.25194210134021744 + even2 * 0.2519474493593906;
        let c3 = odd1 * -0.46896069955075126 + odd2 * 0.15578800670302476;
        let c4 = even1 * 0.00986988334359864 + even2 * -0.00989340017126506;
        (((c4 * z + c3) * z + c2) * z + c1) * z + c0
    }
    let at = |i: usize, phase: f64| {
        let table = view.table(i);
        let p = table.len() as f64 * phase;
        let i1 = p as usize;
        let w = p - i1 as f64;
        let mask = table.len() - 1;
        let i0 = i1.wrapping_sub(1) & mask;
        let i1 = i1 & mask;
        let (i2, i3) = ((i1 + 1) & mask, (i1 + 2) & mask);
        optimal4x44(table[i0], table[i1], table[i2], table[i3], w)
    };
    let pitch = view.pitch();
    let table = if frequency >= pitch[*hint] && frequency <= pitch[*hint + 1] {
        *hint
    } else {
        let (mut i0, mut i1) = (0, pitch.len() - 3);
        while i0 < i1 {
            let i = (i0 + i1) >> 1;
            if pitch[i] > frequency {
                i1 = i;
            } else if pitch[i + 1] > frequency {
                i0 = i;
                break;
            } else {
                i0 = i + 1;
            }
        }
        i0
    };
    *hint = table;
    let w = ((frequency - pitch[table]) / (pitch[table + 1] - pitch[table])).clamp(0.0, 1.0);
    (1.0 - w) * at(table + 1, phase) + w * at(table + 2, phase)
}

/// `WaveSynth`, `PhaseSynth` (through `PulseWave`) against fundsp's ticks
/// (`wavetable.rs:310-324`, `:400-427`, `:452-460`) transcribed over the same tables,
/// lanes sweeping from below the lowest table to above the highest (every lane its own
/// table pair, the binary search and the clamped crossfade). The reads are checked at
/// the node's own phase, since an ulp of phase moves a steep saw edge by ~1e-12 and
/// whether the accumulator fuses its multiply-add is the backend's choice. The phase is
/// checked against the accumulator to 1e-12. Same operations otherwise: 1e-13. f32
/// lanes on an f32 table stay within 2e-5 of the f64 transcription at their own phase
/// (f32 table data and interpolation, a few f32 ulps times the steepest slopes).
#[test]
fn wave_synths_match_fundsp() {
    use thermite_audio::oscillator::{PulseWave, WaveSynth, Wavetable};
    let saw = Wavetable::<f64>::saw::<V4>();
    let view = saw.view();
    let f0 = [10.0, 100.0, 1500.0, 9000.0];
    let rate = [1.0005, 1.001, 1.002, 0.9995];
    let width = [0.5, 0.1, 0.3, 0.9];
    let mut synth = WaveSynth::new(view, V4::splat(FS), V4::from_slice(&[0.0, 0.25, 0.5, 0.9]));
    let mut pulse = PulseWave::new(view, V4::splat(FS), V4::splat(0.1), V4::from_slice(&width));
    let (mut phase, mut pphase, mut prev) = ([0.0, 0.25, 0.5, 0.9], [0.1; 4], [None::<f64>; 4]);
    let (mut hint, mut hint1, mut hint2) = ([0usize; 4], [0usize; 4], [0usize; 4]);
    let mut f = f0;
    for n in 0..5000 {
        let hz = V4::from_slice(&f);
        let (y, z) = (synth.tick(hz), pulse.tick(hz));
        for lane in 0..4 {
            let p = f[lane].mul_add(1.0 / FS, phase[lane]);
            phase[lane] = p - p.floor();
            let own = synth.phase().extractv(lane);
            let wrap = (own - phase[lane]).abs();
            assert!(wrap.min(1.0 - wrap) < 1e-12, "phase n {n} lane {lane}");
            let want = fundsp_read(&view, &mut hint[lane], f[lane].abs(), own);
            assert!(
                (y.extractv(lane) - want).abs() < 1e-13,
                "wave n {n} lane {lane}: {} vs {want}",
                y.extractv(lane)
            );

            pphase[lane] = pulse.phase().extractv(lane);
            let a = fundsp_read(&view, &mut hint1[lane], f[lane].abs(), pphase[lane]);
            let q = pphase[lane] + width[lane];
            let q = q - q.floor();
            let delta = match prev[lane] {
                Some(r) => (q - r).abs().min((q - 1.0 - r).abs().min((q + 1.0 - r).abs())),
                None => 0.5,
            };
            prev[lane] = Some(q);
            let b = fundsp_read(&view, &mut hint2[lane], delta * FS, q);
            assert!(
                (z.extractv(lane) - (a - b)).abs() < 1e-13,
                "pulse n {n} lane {lane}: {} vs {} (delta {delta})",
                z.extractv(lane),
                a - b
            );
            f[lane] *= rate[lane];
        }
    }

    let saw32 = Wavetable::<f32>::saw::<F8>();
    let mut synth32 = WaveSynth::new(saw32.view(), F8::splat(FS as f32), F8::ZERO);
    let mut hint = 0;
    for n in 0..2000 {
        let hz = (30.0 * 1.002f64.powi(n)) as f32;
        let a = synth32.tick(F8::splat(hz)).extract::<0>();
        let b = fundsp_read(&view, &mut hint, hz as f64, synth32.phase().extract::<0>() as f64);
        assert!((a as f64 - b).abs() < 2e-5, "f32 n {n}: {a} vs {b}");
    }
}

// ---- voice pool, reset ----

/// `VoicePool`: spawns fill the lowest free slot in (group, lane) order. Retiring
/// frees exactly the live lanes named. `compact` leaves the live voices on exactly the
/// first `len()` slots, and replaying its moves with `move_lane` on a state array
/// tagged with each slot's own index carries every surviving voice's tag along (the
/// multiset of live tags is unchanged and each lands where the pool says it lives).
#[test]
fn voice_pool_spawn_retire_compact() {
    use thermite_audio::pool::{Slot, VoicePool, move_lane};
    let mut pool = VoicePool::new(3, 8);
    let mut state = [F8::ZERO; 3];
    for k in 0..20 {
        let s = pool.spawn().expect("room");
        assert_eq!(
            s,
            Slot {
                group: k / 8,
                lane: k % 8
            }
        );
        state[s.group] = state[s.group].insertv(s.lane, k as f32);
    }
    assert_eq!((pool.len(), pool.groups_in_use()), (20, 3));
    pool.retire(0, 0b1010_0101);
    pool.retire(1, 0b0001_0000);
    pool.retire(2, 0b1111_0000);
    assert_eq!(pool.len(), 15);
    let live_tags = |pool: &VoicePool, state: &[F8; 3]| -> Vec<f32> {
        let mut t: Vec<f32> = (0..24)
            .map(|k| Slot {
                group: k / 8,
                lane: k % 8,
            })
            .filter(|&s| pool.is_live(s))
            .map(|s| state[s.group].extractv(s.lane))
            .collect();
        t.sort_by(f32::total_cmp);
        t
    };
    let before = live_tags(&pool, &state);
    let mut moves = Vec::new();
    pool.compact(&mut moves);
    for &(from, to) in &moves {
        move_lane(&mut state, from, to);
    }
    for k in 0..24 {
        assert_eq!(
            pool.is_live(Slot {
                group: k / 8,
                lane: k % 8
            }),
            k < 15,
            "slot {k}"
        );
    }
    assert_eq!(pool.groups_in_use(), 2);
    assert_eq!(live_tags(&pool, &state), before);
    // A freed slot is reused before any higher one.
    pool.retire_slot(Slot { group: 0, lane: 3 });
    assert_eq!(pool.spawn(), Some(Slot { group: 0, lane: 3 }));
}

/// `n` frames of four-lane test input from `seed`, scaled by `scale` and offset by
/// `offset`.
fn reset_input(n: usize, seed: u64, scale: f64, offset: f64) -> Vec<V4> {
    let raw = noise_input(4 * n, seed);
    let mut out = Vec::with_capacity(n);
    for t in 0..n {
        let mut v = [0.0; 4];
        for lane in 0..4 {
            v[lane] = raw[4 * t + lane] * scale + offset;
        }
        out.push(V4::from_slice(&v));
    }
    out
}

/// Runs `first`, then `other`, resets, reruns `first`: the rerun must match the fresh
/// run bit for bit (the defining property of [`Node::reset`]).
fn check_reset<N: Node<V4>>(node: &mut N, scale: f64, offset: f64, what: &str) {
    let first = reset_input(300, 11, scale, offset);
    let other = reset_input(217, 23, scale, offset);
    let mut fresh = Vec::with_capacity(first.len());
    for &x in &first {
        fresh.push(node.tick(x));
    }
    for &x in &other {
        node.tick(x);
    }
    node.reset();
    for (t, &x) in first.iter().enumerate() {
        let y = node.tick(x);
        for lane in 0..4 {
            assert_eq!(
                y.extractv(lane).to_bits(),
                fresh[t].extractv(lane).to_bits(),
                "{what}: t {t} lane {lane}"
            );
        }
    }
}

#[test]
fn reset_restores_filters_and_shapes() {
    use thermite_audio::filter::Moog;
    use thermite_dsp::filter::{Biquad, BiquadCoefs, Svf, SvfCoefs};
    let fs = V4::splat(FS);
    check_reset(
        &mut Svf::new(SvfCoefs::<V4>::lowpass_v(fs, V4::splat(900.0), V4::splat(2.0))),
        1.0,
        0.0,
        "Svf",
    );
    check_reset(
        &mut Biquad::new(BiquadCoefs::<V4>::lowpass_v(fs, V4::splat(700.0), V4::splat(0.7))),
        1.0,
        0.0,
        "Biquad",
    );
    check_reset(&mut Moog::new(fs, V4::splat(1200.0), V4::splat(0.6)), 1.0, 0.0, "Moog");
    check_reset(
        &mut Adaptive::new(fs, V4::splat(0.01), Tanh(V4::splat(2.0))),
        1.0,
        0.0,
        "Adaptive",
    );
    let chain = (
        FirstOrder::new(FirstOrderCoefs::<V4>::lowpole_coeff_v(V4::splat(0.3))),
        Clip(V4::splat(3.0)),
        Follow::<V4>::splat(FS, 0.002),
    );
    check_reset(&mut { chain }, 1.0, 0.0, "chain tuple");
}

#[test]
fn reset_restores_sources() {
    use thermite_dsp::noise::procedural::{FractalNoise, Spline};
    use thermite_dsp::noise::{GaussNoise, WhiteNoise};
    let fs = V4::splat(FS);
    let phase = V4::from_slice(&[0.1, 0.4, 0.7, 0.95]);
    check_reset(&mut Sine::new(fs, phase), 500.0, 600.0, "Sine");
    check_reset(&mut PolySaw::new(fs, phase), 500.0, 600.0, "PolySaw");
    check_reset(&mut Noise::<V4>::seeded(7), 1.0, 0.0, "Noise");
    check_reset(&mut WhiteNoise::<V4>::seeded(7), 1.0, 0.0, "White");
    check_reset(&mut GaussNoise::<V4>::seeded(7), 1.0, 0.0, "Gauss");
    check_reset(
        &mut Hold::new(fs, V4::splat(300.0), V4::splat(0.5), 3),
        1.0,
        0.0,
        "Hold",
    );
    let seeds = [1u64, 2, 3, 4];
    check_reset(
        &mut FractalNoise::<V4, 3>::new(Spline, &seeds, V4::splat(0.5)),
        20.0,
        0.0,
        "FractalNoise",
    );
    check_reset(
        &mut PoissonEvents::<V4>::seeded(5, fs, V4::splat(2000.0)),
        1.0,
        0.0,
        "Poisson",
    );
}

#[test]
fn reset_restores_envelopes_and_dynamics() {
    let fs = V4::splat(FS);
    check_reset(&mut Adsr::<V4>::splat(FS, 0.001, 0.002, 0.5, 0.003), 1.0, 0.0, "Adsr");
    check_reset(&mut AFollow::<V4>::splat(FS, 0.001, 0.004), 1.0, 0.0, "AFollow");
    check_reset(&mut Declick::new(fs, V4::splat(0.004)), 1.0, 0.0, "Declick");
    check_reset(&mut RmsMeter::<V4>::splat(FS, 0.003), 1.0, 0.0, "RmsMeter");
    check_reset(&mut SoftCrush(V4::splat(4.0)), 1.0, 0.0, "SoftCrush");
}

#[test]
fn reset_restores_delays_and_resonators() {
    let fs = V4::splat(FS);
    check_reset(&mut Owned::<V4, _>::new(Delay::new(37)), 1.0, 0.0, "Owned<Delay>");
    check_reset(&mut AllNest::<V4, _>::schroeder(0.6, 23), 1.0, 0.0, "AllNest");
    check_reset(&mut Feedback::<V4, _, _>::comb(19, 0.7), 1.0, 0.0, "Feedback");
    let freqs = V4::from_slice(&[98.0, 196.0, 392.0, 440.0]);
    check_reset(
        &mut ModalBank::new(fs, freqs, V4::splat(0.3), V4::splat(0.01)),
        1.0,
        0.0,
        "ModalBank",
    );
    check_reset(
        &mut ModalBank::ringing(fs, freqs, V4::splat(0.3), V4::ONE, V4::splat(0.2)),
        1.0,
        0.0,
        "ModalBank::ringing",
    );
    check_reset(
        &mut Owned::<V4, _>::new(Pluck::new(fs, freqs, V4::splat(0.5), V4::splat(0.3))),
        1.0,
        0.0,
        "Owned<Pluck>",
    );
}

/// A stereo reverb's `tick` must replay bit for bit after its `reset`.
fn check_reverb_reset(tick: &mut dyn FnMut(f64, f64) -> (f64, f64), reset: &mut dyn FnMut(), what: &str) {
    let first = noise_input(2 * 2000, 31);
    let other = noise_input(2 * 900, 37);
    let mut fresh = Vec::with_capacity(first.len());
    for t in 0..first.len() / 2 {
        fresh.push(tick(first[2 * t], first[2 * t + 1]));
    }
    for t in 0..other.len() / 2 {
        tick(other[2 * t], other[2 * t + 1]);
    }
    reset();
    for t in 0..first.len() / 2 {
        let (l, r) = tick(first[2 * t], first[2 * t + 1]);
        assert_eq!(
            (l.to_bits(), r.to_bits()),
            (fresh[t].0.to_bits(), fresh[t].1.to_bits()),
            "{what}: t {t}"
        );
    }
}

#[test]
fn reset_clears_reverb_loop_filters() {
    use std::cell::RefCell;
    use thermite_audio::reverb::allpass_loop::{AllpassLoop, OwnedAllpassLoop};
    use thermite_audio::reverb::hadamard::{DiffuseHadamardReverb, OwnedDiffuseHadamardReverb};
    let filter = FirstOrder::new(FirstOrderCoefs::<V4>::lowpole_coeff_v(V4::splat(0.4)));

    let rev = RefCell::new(OwnedDiffuseHadamardReverb::new(DiffuseHadamardReverb::<V4, _, 8>::new(
        FS as u32, 14.0, 1.2, 0.6, 0.8, filter,
    )));
    check_reverb_reset(
        &mut |l, r| rev.borrow_mut().tick(l, r),
        &mut || rev.borrow_mut().reset(),
        "DiffuseHadamardReverb",
    );

    let ap = RefCell::new(OwnedAllpassLoop::new(AllpassLoop::new(
        44_100,
        V4::splat(0.3),
        V4::splat(0.5),
        filter,
    )));
    let mut tick = |l: f64, r: f64| {
        let (yl, yr) = ap.borrow_mut().tick(V4::splat(l), V4::splat(r));
        (yl.extractv(0) + yl.extractv(3), yr.extractv(1) + yr.extractv(2))
    };
    check_reverb_reset(&mut tick, &mut || ap.borrow_mut().reset(), "AllpassLoop");
}

/// Waveshapers, helpers and pan laws.
mod shapers_helpers_pan {
    use super::*;
    use thermite_audio::shape::{CubicClip, FastTanh, HardTanh, PadeTanh, SineFold};
    use thermite_audio::spatial::pan::{balance_keep, from_mid_side, mid_side, pan_quadratic, stereo_width};

    fn lane0<N: Node<V4>>(n: &mut N, x: f64) -> f64 {
        n.tick(V4::splat(x)).extractv(0)
    }

    #[test]
    fn rational_and_cubic_shapers() {
        for i in -800..=800 {
            let x = i as f64 / 100.0;
            // Cubic: u - 4/27 u^3 on the clamped input, 1 with zero slope at 3/2.
            let u = x.clamp(-1.5, 1.5);
            assert!((lane0(&mut CubicClip(V4::ONE), x) - (u - 4.0 / 27.0 * u * u * u)).abs() < 1e-15);
            // Pade [3/2].
            let u = x.clamp(-3.0, 3.0);
            let want = u * (27.0 + u * u) / (27.0 + 9.0 * u * u);
            assert!((lane0(&mut PadeTanh(V4::ONE), x) - want).abs() < 1e-15);
            assert!((lane0(&mut PadeTanh(V4::ONE), x) - x.tanh()).abs() < 0.0236);
            // Lambert [7/6]: close to tanh, bounded by 1.
            let f = lane0(&mut FastTanh(V4::ONE), x);
            let tol = if x.abs() < 3.0 { 1e-6 } else { 1e-4 };
            assert!((f - x.tanh()).abs() < tol, "FastTanh({x}) = {f}");
            assert!(f.abs() <= 1.0);
        }
        assert_eq!(lane0(&mut CubicClip(V4::ONE), 1.5), 1.0);
        assert_eq!(lane0(&mut PadeTanh(V4::ONE), 3.0), 1.0);
        assert_eq!(lane0(&mut PadeTanh(V4::ONE), -7.0), -1.0);
    }

    #[test]
    fn fold_and_hard_tanh() {
        for i in -300..=300 {
            let x = i as f64 / 100.0;
            let want = (std::f64::consts::FRAC_PI_2 * x * 0.7).sin();
            assert!((lane0(&mut SineFold(V4::splat(0.7)), x) - want).abs() < 1e-14);
            assert!((lane0(&mut HardTanh::<V4, 1>(V4::ONE), x) - x.tanh()).abs() < 1e-14);
            let want = x.signum() * x.abs().powi(5).tanh().powf(0.2);
            assert!((lane0(&mut HardTanh::<V4, 5>(V4::ONE), x) - want).abs() < 1e-13, "{x}");
        }
        assert_eq!(lane0(&mut HardTanh::<V4, 5>(V4::ONE), 0.0), 0.0);
    }

    #[test]
    fn sinc_timecent_bend() {
        assert_eq!(V4::ZERO.sinc_pi().extractv(0), 1.0);
        for k in 1..6 {
            assert!(V4::splat(k as f64).sinc_pi().extractv(0).abs() < 1e-15);
        }
        assert!((V4::splat(0.5).sinc_pi().extractv(0) - 2.0 / std::f64::consts::PI).abs() < 1e-15);
        assert!((timecent_seconds(V4::splat(1200.0)).extractv(0) - 2.0).abs() < 1e-15);
        assert!((timecent_seconds(V4::splat(-2400.0)).extractv(0) - 0.25).abs() < 1e-15);
        assert!((seconds_timecent(V4::splat(0.5)).extractv(0) + 1200.0).abs() < 1e-12);
        for &b in &[-1.0, -0.3, 0.5] {
            for &x in &[-1.0, 0.0, 1.0] {
                assert_eq!(bend(V4::splat(x), V4::splat(b)).extractv(0), x);
            }
            let x = 0.4;
            assert!((bend(V4::splat(x), V4::splat(b)).extractv(0) - ((1.0 + b) * x - b * x * x * x)).abs() < 1e-15);
        }
    }

    #[test]
    fn pan_laws_and_mid_side() {
        fn arr(v: V4) -> [f64; 4] {
            [v.extractv(0), v.extractv(1), v.extractv(2), v.extractv(3)]
        }
        // 1 -+ 3p/4 - p^2/4 at p = -2, -1, 0, 1.
        let (l, r) = pan_quadratic(V4::from_slice(&[-2.0, -1.0, 0.0, 1.0]));
        assert_eq!(arr(l), [1.5, 1.5, 1.0, 0.0]);
        assert_eq!(arr(r), [-1.5, 0.0, 1.0, 1.5]);
        let (a, b) = (V4::from_slice(&[0.3, -0.2, 1.0, 0.5]), V4::from_slice(&[0.1, 0.4, -1.0, 0.25]));
        for &x in &[-1.0, -0.4, 0.0, 0.7, 1.0] {
            let (l, r) = balance_keep(a, b, V4::splat(x));
            // The sum of the channels is unchanged at every balance.
            for q in 0..4 {
                assert!((l.extractv(q) + r.extractv(q) - a.extractv(q) - b.extractv(q)).abs() < 1e-15);
            }
        }
        let (l, r) = balance_keep(a, b, V4::splat(1.0));
        assert_eq!(arr(l), [0.0; 4]);
        assert_eq!(arr(r), arr(a + b));
        let (m, s) = mid_side(a, b);
        let (l, r) = from_mid_side(m, s);
        for q in 0..4 {
            assert!((arr(l)[q] - arr(a)[q]).abs() < 1e-15 && (arr(r)[q] - arr(b)[q]).abs() < 1e-15);
        }
        let (l, r) = stereo_width(a, b, V4::ZERO);
        assert_eq!(arr(l), arr(r));
    }
}

/// Hard sync, FM operators, unison stacks and drift.
mod oscillators_extra {
    use super::*;
    use std::f64::consts::{PI, TAU};
    use thermite_audio::noise::Drift;
    use thermite_audio::oscillator::{FmOperator, SyncSaw, Unison};

    #[test]
    fn sync_saw_without_sync_is_polysaw() {
        let hz = V4::from_slice(&[110.0, 1234.5, 5000.0, 17000.0]);
        let phase = V4::from_slice(&[0.0, 0.3, 0.77, 0.5]);
        let mut a = SyncSaw::new(V4::splat(FS), V4::ZERO, phase, V4::ZERO);
        let mut b = PolySaw::new(V4::splat(FS), phase);
        // PolySaw corrects the first sample from the phase alone. The sync saw only
        // corrects jumps it has seen, so compare from the second sample.
        a.tick(hz);
        b.tick(hz);
        for n in 0..5000 {
            let (x, y) = (a.tick(hz), b.tick(hz));
            for q in 0..4 {
                assert!((x.extractv(q) - y.extractv(q)).abs() < 1e-9, "sample {n} lane {q}");
            }
        }
    }

    /// Fourier coefficient `k` of one master period of the naive synced saw `2 frac(r t)
    /// - 1`, `t` in 0...1, by the midpoint rule on `m` points.
    fn sync_coefficient(r: f64, k: i64, m: usize) -> (f64, f64) {
        let (mut re, mut im) = (0.0, 0.0);
        for i in 0..m {
            let t = (i as f64 + 0.5) / m as f64;
            let x = 2.0 * (r * t).fract() - 1.0;
            let (s, c) = (TAU * k as f64 * t).sin_cos();
            re += x * c;
            im -= x * s;
        }
        (re / m as f64, im / m as f64)
    }

    #[test]
    fn sync_saw_is_closer_to_band_limited_than_naive() {
        // Master 300 Hz, slave 2.37 times faster: the ideal output is the master-periodic
        // naive waveform keeping only harmonics below Nyquist.
        let (fm, ratio) = (300.0, 2.37);
        let fs_hz = fm * ratio;
        let kmax = ((FS / 2.0) / fm) as i64;
        let coefs: Vec<(f64, f64)> = (0..=kmax).map(|k| sync_coefficient(ratio, k, 400_000)).collect();
        let ideal = |n: usize| {
            let t = n as f64 * fm / FS;
            let mut y = coefs[0].0;
            for k in 1..=kmax as usize {
                let (s, c) = (TAU * k as f64 * t).sin_cos();
                y += 2.0 * (coefs[k].0 * c - coefs[k].1 * s);
            }
            y
        };
        let mut osc = SyncSaw::new(V4::splat(FS), V4::splat(fm), V4::ZERO, V4::ZERO);
        let (mut err_blep, mut err_naive) = (0.0, 0.0);
        for n in 0..4000 {
            let y = osc.tick(V4::splat(fs_hz)).extractv(0);
            let t = n as f64 * fm / FS;
            let naive = 2.0 * (ratio * t.fract()).fract() - 1.0;
            if n >= 100 {
                let i = ideal(n);
                err_blep += (y - i) * (y - i);
                err_naive += (naive - i) * (naive - i);
            }
        }
        assert!(err_blep < 0.5 * err_naive, "blep {err_blep} naive {err_naive}");
    }

    #[test]
    fn fm_operator_recurrence() {
        let hz = V4::from_slice(&[100.0, 440.0, 3000.0, 9000.0]);
        // No modulation, no feedback: the plain sine.
        let mut op = FmOperator::new(V4::splat(FS), V4::splat(0.1), V4::ZERO);
        let mut sine = Sine::new(V4::splat(FS), V4::splat(0.1));
        for _ in 0..1000 {
            let (a, b) = (op.tick(hz), sine.tick(hz));
            for q in 0..4 {
                assert!((a.extractv(q) - b.extractv(q)).abs() < 1e-12);
            }
        }
        // Feedback and modulation against the recurrence in f64.
        let (beta, depth) = (0.4, 0.25);
        let mut op = FmOperator::new(V4::splat(FS), V4::ZERO, V4::splat(beta));
        let (mut phase, mut y1, mut y2) = (0.0f64, 0.0f64, 0.0f64);
        for n in 0..2000 {
            let pm = depth * (TAU * 50.0 * n as f64 / FS).sin();
            let got = op.tick_pm(V4::splat(440.0), V4::splat(pm)).extractv(0);
            let want = (TAU * (phase + pm + beta * (y1 + y2) / 2.0)).sin();
            assert!((got - want).abs() < 1e-9, "sample {n}");
            (y2, y1) = (y1, want);
            phase = (phase + 440.0 / FS).fract();
        }
    }

    #[test]
    fn unison_is_detuned_panned_voices() {
        let (spread, width) = (30.0, 0.8);
        let s = V4::splat(FS);
        let voices = [
            Sine::new(s, V4::splat(0.0)),
            Sine::new(s, V4::splat(0.21)),
            Sine::new(s, V4::splat(0.47)),
            Sine::new(s, V4::splat(0.73)),
            Sine::new(s, V4::splat(0.9)),
        ];
        let mut refs = voices;
        let mut stack = Unison::<V4, Sine<V4>, 5>::new(voices, V4::splat(spread), V4::splat(width));
        let norm = 1.0 / 5f64.sqrt();
        for _ in 0..500 {
            let (l, r) = stack.tick_stereo(V4::splat(220.0));
            let (mut wl, mut wr) = (0.0, 0.0);
            for u in 0..5 {
                let p = 2.0 * u as f64 / 4.0 - 1.0;
                let y = refs[u].tick(V4::splat(220.0 * 2f64.powf(p * spread / 1200.0))).extractv(0);
                let angle = (p * width + 1.0) * PI / 4.0;
                wl += angle.cos() * norm * y;
                wr += angle.sin() * norm * y;
            }
            assert!((l.extractv(0) - wl).abs() < 1e-12 && (r.extractv(0) - wr).abs() < 1e-12);
        }
    }

    #[test]
    fn drift_has_unit_variance_and_one_pole_correlation() {
        let rate = 2.0;
        let mut d = Drift::<V4>::seeded(V4::splat(FS), V4::splat(rate), 9);
        let a = (-TAU * rate / FS).exp();
        let n = 2_000_000;
        let (mut sum, mut sum2, mut lag, mut prev) = (0.0, 0.0, 0.0, 0.0);
        for _ in 0..n {
            let y = d.tick(V4::ZERO);
            let y = (0..4).map(|q| y.extractv(q)).sum::<f64>() / 2.0;
            sum += y;
            sum2 += y * y;
            lag += y * prev;
            prev = y;
        }
        let var = sum2 / n as f64 - (sum / n as f64).powi(2);
        // Four independent unit-variance lanes summed and halved: variance 1. The time
        // constant is ~4000 samples, so 2e6 samples give ~250 effective draws: 10%.
        assert!((var - 1.0).abs() < 0.2, "variance {var}");
        assert!((lag / sum2 - a).abs() < 1e-3, "lag-1 correlation {}", lag / sum2);
    }
}

/// Chorus, phaser, ring modulator, rotary, vocoder, ping-pong and the Householder
/// matrix.
mod effects {
    use super::*;
    use std::f64::consts::{PI, TAU};
    use thermite_audio::fx::{Chorus, DiodeRing, LfoShape, PingPong, Phaser, Rotary, RotorSpeed, Vocoder};
    use thermite_dsp::filter::Svf;
    use thermite_audio::reverb::householder;

    #[test]
    fn chorus_static_delay_and_feedback() {
        // Vibrato at zero depth: a pure delay of `center` samples.
        let mut c = Owned::new(Chorus::<V4, 1>::new(
            V4::splat(FS),
            64,
            V4::ZERO,
            V4::ZERO,
            LfoShape::Sine,
            V4::splat(5.0),
            V4::ZERO,
            V4::ZERO,
            V4::ONE,
            V4::ZERO,
        ));
        let x = noise_input(200, 4);
        for n in 0..200 {
            let y = c.tick(V4::splat(x[n])).extractv(0);
            let want = if n >= 5 { x[n - 5] } else { 0.0 };
            assert!((y - want).abs() < 1e-15, "sample {n}");
        }
        // Blend b, feedforward w, feedback f at a fixed delay D: H = (b + w z^-D) / (1 - f z^-D).
        let (b, w, f, d) = (0.6, 1.0, -0.6, 7usize);
        let mut c = Owned::new(Chorus::<V4, 1>::new(
            V4::splat(FS),
            64,
            V4::ZERO,
            V4::ZERO,
            LfoShape::Sine,
            V4::splat(d as f64),
            V4::ZERO,
            V4::splat(b),
            V4::splat(w),
            V4::splat(f),
        ));
        let mut xh = vec![0.0; 400];
        for n in 0..400 {
            let back = if n >= d { xh[n - d] } else { 0.0 };
            xh[n] = x[n % 200] + f * back;
            let want = b * xh[n] + w * back;
            let y = c.tick(V4::splat(x[n % 200])).extractv(0);
            assert!((y - want).abs() < 1e-12, "sample {n}");
        }
    }

    #[test]
    fn chorus_taps_follow_their_lfos() {
        // A ramp input is reproduced exactly by the cubic read, so each tap returns n - d_t.
        let (center, width, rate) = (20.0, 6.0, 300.0);
        let mut c = Owned::new(Chorus::<V4, 3>::new(
            V4::splat(FS),
            64,
            V4::splat(rate),
            V4::splat(0.1),
            LfoShape::Sine,
            V4::splat(center),
            V4::splat(width),
            V4::ZERO,
            V4::ONE,
            V4::ZERO,
        ));
        for n in 0..500usize {
            let y = c.tick(V4::splat(n as f64)).extractv(0);
            if n < 40 {
                continue;
            }
            let phase = 0.1 + n as f64 * rate / FS;
            let mut want = 0.0;
            for t in 0..3 {
                let d = center + width * (TAU * (phase + t as f64 / 3.0)).sin();
                want += (n as f64 - d) / 3.0;
            }
            assert!((y - want).abs() < 1e-9, "sample {n}: {y} vs {want}");
        }
    }

    #[test]
    fn phaser_notches_where_the_chain_is_pi() {
        // Static sweep (rate 0, min = max): H = (1 + prod_i (g + z^-1) / (1 + g z^-1)) / 2.
        let fb = 1000.0;
        let mut p = Phaser::<V4, 4>::new(
            V4::splat(FS),
            V4::ZERO,
            V4::ZERO,
            LfoShape::Sine,
            V4::splat(fb),
            V4::splat(fb),
            V4::ZERO,
            V4::splat(0.5),
            8,
        );
        let t = (PI * fb / FS).tan();
        let g = (t - 1.0) / (t + 1.0);
        let mut h = vec![0.0; 1 << 14];
        for n in 0..h.len() {
            h[n] = p.tick(V4::splat(if n == 0 { 1.0 } else { 0.0 })).extractv(0);
        }
        for &w in &[0.01f64, 0.1, 0.13, 0.5, 1.5, 3.0] {
            let z1 = (-w).sin_cos();
            let (mut ar, mut ai) = (1.0f64, 0.0f64);
            for _ in 0..4 {
                // (g + e^{-jw}) / (1 + g e^{-jw}).
                let (nr, ni) = (g + z1.1, z1.0);
                let (dr, di) = (1.0 + g * z1.1, g * z1.0);
                let den = dr * dr + di * di;
                let (sr, si) = ((nr * dr + ni * di) / den, (ni * dr - nr * di) / den);
                (ar, ai) = (ar * sr - ai * si, ar * si + ai * sr);
            }
            let want = (0.5 * (1.0 + ar), 0.5 * ai);
            let (mut gr, mut gi) = (0.0, 0.0);
            for (n, &v) in h.iter().enumerate() {
                gr += v * (w * n as f64).cos();
                gi -= v * (w * n as f64).sin();
            }
            assert!((gr - want.0).abs() < 1e-9 && (gi - want.1).abs() < 1e-9, "w {w}");
        }
    }

    #[test]
    fn diode_ring_cancels_and_switches() {
        let ring = DiodeRing::<V4>::new();
        for i in -20..=20 {
            let v = V4::splat(i as f64 / 10.0);
            assert_eq!(ring.tick(v, V4::ZERO).extractv(0), 0.0);
            assert_eq!(ring.tick(V4::ZERO, v).extractv(0), 0.0);
        }
        // Carrier past the knee: y = h sgn(c) x.
        for &x in &[-0.5, -0.1, 0.3, 0.5] {
            assert!((ring.tick(V4::splat(x), V4::splat(1.0)).extractv(0) - x).abs() < 1e-15);
            assert!((ring.tick(V4::splat(x), V4::splat(-1.0)).extractv(0) + x).abs() < 1e-15);
        }
    }

    #[test]
    fn rotor_glide_and_static_rotary() {
        let mut r = RotorSpeed::new(V4::splat(FS), V4::ZERO, V4::splat(0.5), V4::splat(2.0));
        r.target = V4::splat(6.0);
        for _ in 0..(0.5 * FS) as usize {
            r.step();
        }
        // One time constant: 1 - 1/e of the way.
        assert!((r.hz.extractv(0) - 6.0 * (1.0 - (-1.0f64).exp())).abs() < 1e-6);

        // Rotors stopped, no amplitude modulation: the crossover's low band plus the high
        // band delayed by `center - depth` samples (the horn faces the left microphone).
        let mut rot = Rotary::<V4>::new(FS);
        (rot.horn.hz, rot.horn.target, rot.drum.hz, rot.drum.target) = (V4::ZERO, V4::ZERO, V4::ZERO, V4::ZERO);
        (rot.horn_am, rot.drum_am) = (V4::ZERO, V4::ZERO);
        let mut buf = vec![0.0; rot.buffer_len()];
        let q = std::f64::consts::FRAC_1_SQRT_2;
        let s = V4::splat(FS);
        let (mut lo, mut hi) = (
            (Svf::lowpass_v(s, V4::splat(800.0), V4::splat(q)), Svf::lowpass_v(s, V4::splat(800.0), V4::splat(q))),
            (Svf::highpass_v(s, V4::splat(800.0), V4::splat(q)), Svf::highpass_v(s, V4::splat(800.0), V4::splat(q))),
        );
        let delay = FS / 1000.0 - FS * 0.15 / 343.0;
        let (k, frac) = (delay.floor() as usize, delay - delay.floor());
        let x = noise_input(600, 8);
        let mut high = vec![0.0; 600];
        for n in 0..600 {
            let l = lo.1.tick(lo.0.tick(V4::splat(x[n]))).extractv(0);
            high[n] = hi.1.tick(hi.0.tick(V4::splat(x[n]))).extractv(0);
            let (yl, _) = rot.tick_p::<thermite_audio::policy::DefaultAudioPolicy>(&mut buf, V4::splat(x[n]));
            if n >= k + 3 {
                let at = |j: usize| high[n - j];
                let want = l + spline(V4::splat(at(k - 1)), V4::splat(at(k)), V4::splat(at(k + 1)), V4::splat(at(k + 2)), V4::splat(frac)).extractv(0);
                assert!((yl.extractv(0) - want).abs() < 1e-12, "sample {n}");
            }
        }
    }

    #[test]
    fn vocoder_silent_modulator_is_silent() {
        let mut v = Vocoder::<V4, 4>::new(FS, 180.0, 7500.0, 5.0, 0.002, 0.02);
        let mut energy = 0.0;
        for n in 0..4000 {
            let y = v.tick_p::<thermite_audio::policy::DefaultAudioPolicy>(0.0, (TAU * 440.0 * n as f64 / FS).sin());
            energy += y * y;
        }
        assert_eq!(energy, 0.0);
        // A modulator at one band's center opens mostly that band: the carrier comes
        // through, and a sine carrier at a far band stays far quieter.
        let ratio = 7500.0f64 / 180.0;
        let center = 180.0 * ratio.powf(5.0 / 15.0);
        let far = 180.0 * ratio.powf(14.0 / 15.0);
        fn run(center: f64, carrier: f64) -> f64 {
            let mut v = Vocoder::<V4, 4>::new(FS, 180.0, 7500.0, 5.0, 0.002, 0.02);
            let mut e = 0.0;
            for n in 0..20000 {
                let t = n as f64 / FS;
                let y = v.tick_p::<thermite_audio::policy::DefaultAudioPolicy>((TAU * center * t).sin(), (TAU * carrier * t).sin());
                if n > 10000 {
                    e += y * y;
                }
            }
            e
        }
        let (near, away) = (run(center, center), run(center, far));
        assert!(near > 1e4 * away, "near {near} far {away}");
    }

    #[test]
    fn ping_pong_alternates_sides() {
        let (d, f) = (10usize, 0.5);
        let mut p = PingPong::<V4>::new(32, V4::splat(d as f64), V4::splat(f), V4::ONE);
        let mut buf = vec![0.0; p.buffer_len()];
        for n in 0..50 {
            let x = if n == 0 { 1.0 } else { 0.0 };
            let (l, r) = p.tick_p::<thermite_audio::policy::DefaultAudioPolicy>(&mut buf, V4::splat(x), V4::ZERO);
            let (l, r) = (l.extractv(0), r.extractv(0));
            let want_l = match n {
                10 => 1.0,
                30 => f * f,
                _ => 0.0,
            };
            let want_r = if n == 20 { f } else if n == 40 { f * f * f } else { 0.0 };
            assert!((l - want_l).abs() < 1e-15 && (r - want_r).abs() < 1e-15, "sample {n}: {l} {r}");
        }
    }

    #[test]
    fn householder_is_an_involution() {
        let x = [V4::splat(0.3), V4::splat(-1.2), V4::splat(2.0), V4::splat(0.25)];
        let y = householder(x);
        // N = 4: y_i = x_i - (sum x) / 2.
        let s: f64 = 0.3 - 1.2 + 2.0 + 0.25;
        for i in 0..4 {
            assert!((y[i].extractv(0) - (x[i].extractv(0) - s / 2.0)).abs() < 1e-15);
        }
        let z = householder(y);
        for i in 0..4 {
            assert!((z[i].extractv(0) - x[i].extractv(0)).abs() < 1e-15);
        }
    }
}

/// Exponential ADSR, LFO, step sequencer, portamento, tuning, MPE and voice stealing.
mod control {
    use super::*;
    use std::f64::consts::TAU;
    use thermite_audio::envelope::{ExpAdsr, Lfo, LfoWave, Portamento, StepSeq};
    use thermite_audio::mpe::MpeZone;
    use thermite_audio::pool::{Steal, VoicePool};
    use thermite_audio::tuning::{KeyboardMap, Scale, Tuning};

    #[test]
    fn exp_adsr_segments_take_their_times() {
        // 100-sample attack from 0 reaches 1 on sample 100. A 200-sample release from 1
        // (sustain 1) reaches 0 on sample 200 of the release.
        let mut e = ExpAdsr::new(
            V4::splat(FS),
            V4::splat(100.0 / FS),
            V4::splat(0.01),
            V4::ONE,
            V4::splat(200.0 / FS),
            V4::splat(0.3),
            V4::splat(1e-4),
        );
        for n in 1..=100 {
            let y = e.tick(V4::ONE).extractv(0);
            if n < 100 {
                assert!(y < 1.0, "attack ended early at {n}");
            } else {
                assert!((y - 1.0).abs() < 1e-9, "attack at 100: {y}");
            }
        }
        for _ in 0..50 {
            assert_eq!(e.tick(V4::ONE).extractv(0), 1.0);
        }
        for n in 1..=201 {
            let y = e.tick(V4::ZERO).extractv(0);
            if n < 200 {
                assert!(y > 0.0, "release ended early at {n}");
            } else if n == 201 {
                assert_eq!(y, 0.0);
            }
        }
        assert!(e.idle().all());
    }

    #[test]
    fn lfo_waves() {
        let rate = 37.0;
        let mut sine = Lfo::<V4>::seeded(V4::splat(FS), V4::splat(rate), V4::splat(0.1), LfoWave::Sine, 1);
        let mut saw = Lfo::<V4>::seeded(V4::splat(FS), V4::splat(rate), V4::splat(0.1), LfoWave::SawUp, 1);
        let mut sh = Lfo::<V4>::seeded(V4::splat(FS), V4::splat(rate), V4::ZERO, LfoWave::SampleHold, 3);
        let mut held = sh.tick(V4::ZERO).extractv(0);
        // Phase after the first tick.
        let mut phase = rate / FS;
        for n in 0..5000 {
            let p = (0.1 + n as f64 * rate / FS).fract();
            assert!((sine.tick(V4::ZERO).extractv(0) - (TAU * p).sin()).abs() < 1e-9);
            assert!((saw.tick(V4::ZERO).extractv(0) - (2.0 * p - 1.0)).abs() < 1e-9);
            // Sample and hold changes only on the first sample of a cycle.
            let v = sh.tick(V4::ZERO).extractv(0);
            if phase >= 1.0 {
                phase -= 1.0;
                held = v;
            } else {
                assert_eq!(v, held);
            }
            phase += rate / FS;
        }
        // The glide's slope is at most pi / 2 times the distance (up to 2) per cycle.
        let mut smooth = Lfo::<V4>::seeded(V4::splat(FS), V4::splat(rate), V4::ZERO, LfoWave::SmoothRandom, 3);
        let mut last = smooth.tick(V4::ZERO).extractv(0);
        for _ in 0..10_000 {
            let v = smooth.tick(V4::ZERO).extractv(0);
            assert!((v - last).abs() <= std::f64::consts::PI * rate / FS + 1e-12);
            last = v;
        }
        // Skew keeps the ends and moves the peak: a = 0.9 puts the sine's peak earlier.
        let mut skewed = Lfo::<V4>::seeded(V4::splat(FS), V4::splat(FS / 1000.0), V4::ZERO, LfoWave::Sine, 1);
        skewed.skew = V4::splat(0.9);
        let mut best = (0, -2.0);
        for n in 0..1000 {
            let v = skewed.tick(V4::ZERO).extractv(0);
            if v > best.1 {
                best = (n, v);
            }
        }
        assert!(best.0 < 250 && (best.1 - 1.0).abs() < 1e-5, "{best:?}");
    }

    #[test]
    fn step_sequencer_order_swing_and_probability() {
        let steps = [V4::splat(1.0), V4::splat(2.0), V4::splat(3.0), V4::splat(4.0)];
        // One step per 8 samples (a step size exact in binary).
        let mut seq = StepSeq::<V4, 4>::seeded(V4::splat(FS), V4::splat(FS / 8.0), steps, 5);
        for n in 0..80 {
            let want = [1.0, 2.0, 3.0, 4.0][(n / 8) % 4];
            assert_eq!(seq.tick(V4::ZERO).extractv(0), want, "sample {n}");
        }
        // Swing 1/2: even steps last 12 samples, odd ones 4.
        let mut seq = StepSeq::<V4, 4>::seeded(V4::splat(FS), V4::splat(FS / 8.0), steps, 5);
        seq.swing = V4::splat(0.5);
        let mut changes = vec![];
        let mut last = 0.0;
        for n in 0..32 {
            let v = seq.tick(V4::ZERO).extractv(0);
            if v != last {
                changes.push(n);
                last = v;
            }
        }
        assert_eq!(changes, vec![0, 12, 16, 28]);
        // A step that never fires holds the previous value with the gate low.
        let mut seq = StepSeq::<V4, 4>::seeded(V4::splat(FS), V4::splat(FS / 8.0), steps, 5);
        seq.probability[1] = V4::ZERO;
        for n in 0..32 {
            let v = seq.tick(V4::ZERO).extractv(0);
            let g = seq.gate().extractv(0);
            match n / 8 {
                1 => assert!(v == 1.0 && g == 0.0, "sample {n}"),
                k => assert!(v == [1.0, 2.0, 3.0, 4.0][k] && g == 1.0, "sample {n}"),
            }
        }
        // Loop over steps 2..4 only.
        let mut seq = StepSeq::<V4, 4>::seeded(V4::splat(FS), V4::splat(FS / 8.0), steps, 5);
        (seq.start, seq.end) = (2, 4);
        for n in 0..60 {
            assert_eq!(seq.tick(V4::ZERO).extractv(0), [3.0, 4.0][(n / 8) % 2]);
        }
    }

    #[test]
    fn portamento_glides_linearly_in_pitch() {
        let mut p = Portamento::new(V4::splat(FS), V4::splat(100.0 / FS), V4::splat(60.0));
        let glide_lanes = V4::from_slice(&[1.0, 1.0, 0.0, 0.0]).cmp_gt(V4::ZERO);
        p.set_target(V4::ONE.cmp_gt(V4::ZERO), V4::splat(72.0), glide_lanes);
        for n in 1..=120 {
            let v = p.tick(V4::ZERO);
            let want = if n >= 100 { 72.0 } else { 60.0 + 12.0 * n as f64 / 100.0 };
            assert!((v.extractv(0) - want).abs() < 1e-9, "sample {n}");
            assert_eq!(v.extractv(2), 72.0);
        }
    }

    #[test]
    fn scala_tunings() {
        // 12-TET: 440 Hz at 69, 261.6256 at 60.
        let t = Tuning::<f64>::equal(440.0);
        assert!((t.key_hz(69) - 440.0).abs() < 1e-9);
        assert!((t.key_hz(60) - 440.0 * 2f64.powf(-9.0 / 12.0)).abs() < 1e-9);
        // Per lane, a half-key bend is halfway in pitch.
        let hz = t.hz(V4::from_slice(&[69.0, 69.5, 0.0, 127.0]));
        assert!((hz.extractv(1) - 440.0 * 2f64.powf(0.5 / 12.0)).abs() < 1e-9);
        assert!((hz.extractv(3) - t.key_hz(127)).abs() < 1e-9);
        // Out-of-range notes clamp to the end keys. A NaN note reads in bounds: NaN, or an
        // end key where the clamp's `max` or `min` resolves the NaN to its bound.
        let hz = t.hz(V4::from_slice(&[-5.0, 1e9, f64::NAN, 0.0]));
        assert!((hz.extractv(0) - t.key_hz(0)).abs() < 1e-9);
        assert!((hz.extractv(1) - t.key_hz(127)).abs() < 1e-9);
        let nan = hz.extractv(2);
        let end = |k: u8| (nan - t.key_hz(k)).abs() < 1e-9;
        assert!(nan.is_nan() || end(0) || end(127), "NaN note gave {nan}");

        let scl = "! just.scl\n!\nJust major\n 7\n!\n9/8\n5/4\n4/3\n3/2 fifth\n5/3\n15/8\n2/1\n";
        let s = Scale::<f64>::parse_scl(scl).unwrap();
        assert_eq!(s.description, "Just major");
        assert!((s.cents[3] - 1200.0 * 1.5f64.log2()).abs() < 1e-9);
        assert_eq!(s.cents[6], 1200.0);
        let t = Tuning::new(&s, &KeyboardMap::linear(60, 60, 264.0)).unwrap();
        // Seven keys per octave: key 64 is degree 4 (3/2), key 67 the octave.
        assert!((t.key_hz(64) - 396.0).abs() < 1e-9);
        assert!((t.key_hz(67) - 528.0).abs() < 1e-9);
        assert!((t.key_hz(53) - 132.0).abs() < 1e-9);

        // A keyboard map placing the seven degrees on the white keys, 62 at 286 Hz.
        let kbm = "! white keys\n12\n0\n127\n60\n62\n286\n7\n0\nx\n1\nx\n2\n3\nx\n4\nx\n5\nx\n6\n";
        let map = KeyboardMap::<f64>::parse_kbm(kbm).unwrap();
        assert_eq!(map.map[1], None);
        let t = Tuning::new(&s, &map).unwrap();
        assert!((t.key_hz(62) - 286.0).abs() < 1e-9);
        // Key 60 is degree 0, a 9/8 below key 62, key 72 its octave.
        assert!((t.key_hz(60) - 286.0 / 1.125).abs() < 1e-9);
        assert!((t.key_hz(72) - 2.0 * 286.0 / 1.125).abs() < 1e-9);
        assert!(Scale::<f64>::parse_scl("x\n2\n3/2\n").is_err());
        assert!(Scale::<f64>::parse_scl("x\n9999999999999999999\n3/2\n").is_err());

        // Unmapped keys may be left out at the end.
        let map = KeyboardMap::<f64>::parse_kbm("4\n0\n127\n60\n60\n286\n0\n0\n1\n").unwrap();
        assert_eq!(map.map, vec![Some(0), Some(1), None, None]);
        // Out-of-range anchors and pitches are errors.
        assert!(KeyboardMap::<f64>::parse_kbm("0\n0\n127\n-9223372036854775808\n60\n286\n0\n").is_err());
        assert!(Tuning::new(&s, &KeyboardMap::linear(60, 60, -440.0)).is_err());
        let empty = Scale::<f64> { description: String::new(), cents: vec![] };
        assert!(Tuning::new(&empty, &KeyboardMap::linear(60, 60, 440.0)).is_err());
    }

    #[test]
    fn mpe_pitch_and_expression() {
        let mut z = MpeZone::lower(15);
        assert!(z.is_member(1) && z.is_member(15) && !z.is_member(0));
        z.pitch_bend(3, 8192 + 4096);
        assert!((z.pitch(60, 3) - 84.0).abs() < 1e-4);
        z.pitch_bend(0, 0);
        assert!((z.pitch(60, 3) - 82.0).abs() < 1e-4);
        z.pressure(3, 127);
        z.timbre(3, 0);
        assert_eq!((z.channel(3).pressure, z.channel(3).timbre), (1.0, 0.0));
        z.reset_channel(3);
        assert_eq!(z.channel(3).bend, 0.0);
    }

    #[test]
    fn voice_stealing() {
        let mut pool = VoicePool::new(1, 4);
        let first = pool.spawn().unwrap();
        for _ in 0..3 {
            pool.spawn().unwrap();
        }
        let levels = [0.5f32, 0.1, 0.9, 0.2];
        let (s, stolen) = pool.spawn_or_steal(Steal::Oldest, &levels).unwrap();
        assert!(stolen && s == first);
        // The stolen slot is now the newest, and the next oldest is lane 1.
        let (s, _) = pool.spawn_or_steal(Steal::Oldest, &levels).unwrap();
        assert_eq!(s.lane, 1);
        let (s, _) = pool.spawn_or_steal(Steal::Quietest, &levels).unwrap();
        assert_eq!(s.lane, 1);
        let (s, _) = pool.spawn_or_steal(Steal::Newest, &levels).unwrap();
        assert_eq!(s.lane, 1);
    }
}

/// One stream with time in lanes (`process_stream`: a vector holds consecutive samples)
/// against the 1-lane `tick` on the same input, for the ping-pong delay and the RMS
/// meter. Their one-poles run as an `AffineScan` across the lanes, so the two forms agree
/// within rounding bounds derived below (exactly where the stream falls back to
/// ticking). Inputs are split at random, empty and 1-sample blocks included, with some
/// stretches ticked on the streaming instance. A reset must reproduce the first run.
mod time_lanes {
    use super::noise_input;
    use thermite::generic_array::typenum::U1;
    use thermite::prelude::*;
    use thermite_audio::dynamics::RmsMeter;
    use thermite_audio::fx::PingPong;
    use thermite_audio::policy::DefaultAudioPolicy as P;
    use thermite_dsp::node::Node;

    type S4 = thermite::backend::scalar::f64x4;
    type S8 = thermite::backend::scalar::f32x8;
    type O32 = Vector<f32>;
    type O64 = Vector<f64>;

    pub trait El: thermite::element::FloatElementWithBits + Into<f64> {
        /// Unit roundoff.
        const U: f64;
        /// Smallest normal: a denormal flush moves a value by at most two of these.
        const TINY: f64;
        fn of(x: f64) -> Self;
    }

    impl El for f32 {
        const U: f64 = f32::EPSILON as f64 / 2.0;
        const TINY: f64 = f32::MIN_POSITIVE as f64;
        fn of(x: f64) -> f32 {
            x as f32
        }
    }

    impl El for f64 {
        const U: f64 = f64::EPSILON / 2.0;
        const TINY: f64 = f64::MIN_POSITIVE;
        fn of(x: f64) -> f64 {
            x
        }
    }

    /// Segment lengths covering `n`: empty, 1, `W - 1`, `W`, `W + 1` first, then
    /// pseudo-random lengths up to `4 W` (0 included). `true` marks a ticked stretch.
    fn segments(n: usize, w: usize, seed: u64) -> Vec<(usize, bool)> {
        let fixed = [0, 1, 0, w - 1, w, w + 1, 1, 0, 2 * w + 3];
        let r = noise_input(2 * n + 2 * fixed.len(), seed);
        let (mut out, mut done, mut k) = (Vec::new(), 0, 0);
        while done < n {
            let want = if k < fixed.len() {
                fixed[k]
            } else {
                ((r[2 * k] + 1.0) / 2.0 * (4 * w + 1) as f64) as usize
            };
            let tick = k >= fixed.len() && r[2 * k + 1] < -0.7;
            let len = want.min(n - done);
            out.push((len, tick));
            done += len;
            k += 1;
        }
        out
    }

    fn input<E: El>(n: usize, seed: u64) -> Vec<E> {
        noise_input(n, seed).into_iter().map(E::of).collect()
    }

    fn max_abs<E: El>(x: &[E]) -> f64 {
        x.iter().fold(0.0f64, |m, &v| m.max(v.into().abs()))
    }

    /// `gamma` of the delta-form scan over `w` lanes: two roundings per ladder stage, two
    /// for the carry, and the absolute errors of the powers `a^n - 1` it applies (at most
    /// `3 n u` in the lane table, `3 (2^s) u` in the stage table, for `|a| <= 1`), each
    /// times a term of the block sum `S`: the scan's lane `t` is the exact recurrence
    /// from the computed carry within `gamma S`.
    fn gamma(w: usize, u: f64) -> f64 {
        (2.0 * (w as f64).log2() + 2.0 + 6.0 * w as f64) * u
    }

    /// Bound on |stream - tick| for the ping-pong delay (feedback `f`, one-pole `c / (1 -
    /// (1 - c) z^-1)`, mix `m`), input at most `mx`, a cubic read with fraction `frac`.
    ///
    /// The Catmull-Rom weights sum in magnitude to at most `k = 5/4` (1 at fraction 0,
    /// where the read is one sample, exact), and the one-pole's impulse response is
    /// nonnegative with sum 1, so the lines hold at most `Yw = mx / (1 - k f)` and the
    /// reads at most `Yd = k Yw`. Local errors: the spline's dozen operations on terms up
    /// to `22 Yw` (at most `300 u Yw` per form, 0 at fraction 0). The one-pole state gets
    /// per sample, from the tick's `lp + c (d - lp)`, at most `5 u Yd`, and from the scan
    /// `(1 + a) gamma S` (`S <= 2 Yd`, `a = 1 - c`, the scan's lane error `rho_t` is the
    /// injection `rho_t - a rho_{t-1}`) plus `c u Yd` for `c d`. A flush moves at most `2
    /// TINY`. The one-pole passes an injection with gain `1 / c` and a read error with gain
    /// 1. The line writes `f lp + x` round (`2 u Yw` per form). Around the loop: `dw <= f
    /// (k dw + 2 sp + inj / c) + 4 u Yw`, so `dw <= (f (2 sp + inj / c) + 4 u Yw) / (1 - k
    /// f)`, and the output `m (d - x) + x` differs by `m (k dw + 2 sp)` plus its own
    /// roundings, at most `4 u (Yd + mx)` per form.
    #[allow(clippy::too_many_arguments)]
    fn pingpong_tol(f: f64, c: f64, m: f64, frac: f64, mx: f64, w: usize, u: f64, tiny: f64) -> f64 {
        let k = if frac == 0.0 { 1.0 } else { 1.25 };
        let yw = mx / (1.0 - k * f);
        let yd = k * yw;
        let sp = if frac == 0.0 { 0.0 } else { 300.0 * u * yw };
        let a = 1.0 - c;
        let inj = 5.0 * u * yd + (1.0 + a) * gamma(w, u) * 2.0 * yd + c * u * yd + 8.0 * tiny;
        let dw = (f * (2.0 * sp + inj / c) + 4.0 * u * yw) / (1.0 - k * f);
        m * (k * dw + 2.0 * sp) + 8.0 * u * (yd + mx)
    }

    #[allow(clippy::too_many_arguments)]
    fn pingpong<V, W, E>(delay: f64, f: f64, damping: f64, m: f64, exact: bool, seed: u64) -> f64
    where
        V: FloatVectorWithBits<Lanes = U1, Element = E>,
        <V::Bits as GenericVector>::Element: num_traits::NumCast,
        V::Bits: VectorIndices<V>,
        W: FloatVector<Element = E>,
        E: El,
    {
        let n = 4000;
        let (xl, xr) = (input::<E>(n, seed), input::<E>(n, seed + 1));
        let mut a = PingPong::<V>::new(64, V::splat(E::of(delay)), V::splat(E::of(f)), V::splat(E::of(m)));
        a.damping = V::splat(E::of(damping));
        let mut b = a;
        let (mut ba, mut bb) = (vec![E::ZERO; a.buffer_len()], vec![E::ZERO; a.buffer_len()]);
        let tol = (!exact).then(|| {
            let c = (E::ONE - E::of(damping)).into();
            let frac = delay - delay.floor();
            let mx = max_abs(&xl).max(max_abs(&xr));
            // Slack 1.001 on f and m covers their rounding to E.
            pingpong_tol(f * 1.001, c, m * 1.001, frac, mx, W::LANES, E::U, E::TINY)
        });
        let mut worst = 0.0f64;
        let mut first = (Vec::new(), Vec::new());
        for round in 0..2 {
            let (mut wl, mut wr) = (Vec::new(), Vec::new());
            for t in 0..n {
                let (yl, yr) = a.tick_p::<P>(&mut ba, V::splat(xl[t]), V::splat(xr[t]));
                wl.push(yl.extractv(0));
                wr.push(yr.extractv(0));
            }
            let (mut gl, mut gr) = (xl.clone(), xr.clone());
            let mut at = 0;
            for (len, tick) in segments(n, W::LANES, seed) {
                if tick {
                    for t in at..at + len {
                        let (yl, yr) = b.tick_p::<P>(&mut bb, V::splat(gl[t]), V::splat(gr[t]));
                        (gl[t], gr[t]) = (yl.extractv(0), yr.extractv(0));
                    }
                } else {
                    b.process_stream::<W>(&mut bb, &mut gl[at..at + len], &mut gr[at..at + len]);
                }
                at += len;
            }
            for (want, got) in [(&wl, &gl), (&wr, &gr)] {
                for t in 0..n {
                    let (p, q): (f64, f64) = (want[t].into(), got[t].into());
                    match tol {
                        None => assert!(p == q, "delay {delay} W {}: sample {t}: {p:e} vs {q:e}", W::LANES),
                        Some(tol) => {
                            assert!((p - q).abs() <= tol, "delay {delay} W {}: sample {t}: {p:e} vs {q:e}, tol {tol:e}", W::LANES);
                            worst = worst.max((p - q).abs() / tol);
                        }
                    }
                }
            }
            if round == 0 {
                first = (gl, gr);
            } else {
                assert!(first == (gl, gr), "reset did not restore the stream's start");
            }
            a.reset(&mut ba);
            b.reset(&mut bb);
        }
        worst
    }

    #[test]
    fn ping_pong_stream() {
        let mut worst = 0.0f64;
        for (i, &(delay, f, damping, m)) in [(37.0, 0.6, 0.3, 0.8), (37.37, 0.5, 0.0, 1.0), (9.5, 0.7, 0.6, 0.5)]
            .iter()
            .enumerate()
        {
            let s = 50 + i as u64;
            worst = worst.max(pingpong::<O32, S8, f32>(delay, f, damping, m, false, s));
            worst = worst.max(pingpong::<O64, S4, f64>(delay, f, damping, m, false, s));
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                worst = worst.max(pingpong::<O32, thermite::backend::x86_v3::f32x8, f32>(delay, f, damping, m, false, s));
                worst = worst.max(pingpong::<O64, thermite::backend::x86_v3::f64x4, f64>(delay, f, damping, m, false, s));
            }
        }
        // Whole delay below the vector width: the stream ticks, so exact.
        pingpong::<O32, S8, f32>(5.25, 0.6, 0.3, 0.8, true, 60);
        pingpong::<O64, S4, f64>(4.25, 0.6, 0.3, 0.8, true, 61);
        println!("ping-pong: worst error / bound {worst:.2e}");
    }

    /// Bound on |stream - tick| for the RMS meter's mean square (`rc = 1 - c`), inputs
    /// with `x^2 <= m2`. The state is a convex average of `x^2`, so at most `m2`. Per
    /// sample the tick's `s + rc (x x - s)` injects at most `u m2 (1 + 5 rc)`, and the scan
    /// injects `(1 + a) gamma S` (`a = 1 - rc`, block sum `S <= (W rc + 1) m2`) plus `2 u
    /// rc m2` for `rc x x`; flushes `2 TINY` each. The recurrence passes an injection with
    /// gain `1 / rc`.
    fn rms_tol(rc: f64, m2: f64, w: usize, u: f64, tiny: f64) -> f64 {
        let a = 1.0 - rc;
        let tick = u * m2 * (1.0 + 5.0 * rc) + 2.0 * tiny;
        let stream = (1.0 + a) * gamma(w, u) * (w as f64 * rc + 1.0) * m2 + 2.0 * u * rc * m2 + 4.0 * tiny;
        (tick + stream) / rc
    }

    fn rms<V: thermite::math::TranscendentalMath<Lanes = U1, Element = E>, W: FloatVector<Element = E>, E: El>(
        timescale: f64,
        seed: u64,
    ) -> f64 {
        let (fs, n) = (48_000.0, 6000);
        let x = input::<E>(n, seed);
        let mut a = RmsMeter::<V>::splat(E::of(fs), E::of(timescale));
        let mut b = a;
        // rc = 1 - 0.5^(1 / (timescale fs)), and 0.1% under it covers its rounding to E.
        let rc = -(-(2f64.ln()) / (timescale * fs)).exp_m1() * 0.999;
        let m2 = max_abs(&x).powi(2);
        let tol_s = rms_tol(rc, m2, W::LANES, E::U, E::TINY);
        let u = E::U;
        let mut worst = 0.0f64;
        let mut first = Vec::new();
        for round in 0..2 {
            let want: Vec<E> = x.iter().map(|&v| a.tick(V::splat(v)).extractv(0)).collect();
            let mut got = x.clone();
            let mut at = 0;
            for (len, tick) in segments(n, W::LANES, seed) {
                let seg = &mut got[at..at + len];
                if tick {
                    for e in seg.iter_mut() {
                        *e = b.tick(V::splat(*e)).extractv(0);
                    }
                } else {
                    b.process_stream::<W>(seg);
                }
                at += len;
            }
            for t in 0..n {
                let (l1, l2): (f64, f64) = (want[t].into(), got[t].into());
                // |sqrt p - sqrt q| <= min(sqrt |p - q|, |p - q| / (sqrt p + sqrt q)), and
                // each computed square root is within u of the true one.
                let sum = l1 + l2;
                let root = if sum > 0.0 { tol_s.sqrt().min(tol_s * (1.0 + u) / sum) } else { tol_s.sqrt() };
                let tol = root + 1.001 * u * sum;
                assert!((l1 - l2).abs() <= tol, "rms {timescale} W {}: sample {t}: {l1:e} vs {l2:e}, tol {tol:e}", W::LANES);
                worst = worst.max((l1 - l2).abs() / tol);
            }
            if round == 0 {
                first = got;
            } else {
                assert!(first == got, "reset did not restore the stream's start");
            }
            a.reset();
            b.reset();
        }
        worst
    }

    #[test]
    fn rms_meter_stream() {
        let mut worst = 0.0f64;
        for (i, &ts) in [0.003, 0.0003, 0.05].iter().enumerate() {
            let s = 70 + i as u64;
            worst = worst.max(rms::<O32, S8, f32>(ts, s));
            worst = worst.max(rms::<O64, S4, f64>(ts, s));
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                worst = worst.max(rms::<O32, thermite::backend::x86_v3::f32x8, f32>(ts, s));
                worst = worst.max(rms::<O64, thermite::backend::x86_v3::f64x4, f64>(ts, s));
            }
        }
        println!("rms meter: worst error / bound {worst:.2e}");
    }
}
