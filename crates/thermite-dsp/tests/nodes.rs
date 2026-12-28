//! Sources, smoothers, delays, resamplers, spectral tools and filter designs against
//! fundsp: transcriptions of its per-sample code (`reference/fundsp/src`), its
//! documented properties, and its doc examples.

#![allow(clippy::needless_range_loop)]

use thermite::prelude::*;
use thermite_dsp::delay::{AllNest, Delay, Feedback, Tap, TapLinear};
use thermite_dsp::filter::{FirstOrder, FirstOrderCoefs};
use thermite_dsp::follow::{AFollow, Follow, halfway_coeff};
use thermite_dsp::math::*;
use thermite_dsp::node::{Borrowed, Gain, Owned, SliceNode};
use thermite_dsp::node::{Node, process_block};
use thermite_dsp::noise::{Hold, Mls};
use thermite_dsp::noise::{Noise, brown, pink};
use thermite_dsp::oscillator::Sine;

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

/// fundsp `noise.rs` `hash32x`, transcribed.
fn fundsp_hash32x(x: u32) -> u32 {
    const MUL_X: u32 = 0x45d9f3b;
    let x = (x ^ (x >> 16)).wrapping_mul(MUL_X);
    let x = (x ^ (x >> 16)).wrapping_mul(MUL_X);
    (x ^ (x >> 16)).wrapping_mul(MUL_X)
}

/// Lane states including ones about to wrap the 32-bit counter.
const NOISE_STATES: [u32; 8] = [0, 1, 12345, 0x7fff_ffff, u32::MAX - 3, u32::MAX - 1, 0xdead_beef, 42];

/// fundsp's `Noise::tick` in f32, transcribed. Our f32 lanes must match bit for bit.
#[test]
fn noise_matches_fundsp_f32() {
    const NOISE_Z: f32 = 2.0 / ((1 << 24) - 1) as f32;
    type B = <F8 as FloatVectorWithBits>::Bits;
    let mut n = Noise::<F8>::new(B::from_slice(&NOISE_STATES));
    let mut state = NOISE_STATES;
    for t in 0..64 {
        let got = n.tick(F8::ZERO);
        for lane in 0..8 {
            state[lane] = state[lane].wrapping_add(1);
            let want = (fundsp_hash32x(state[lane]) >> 8) as f32 * NOISE_Z - 1.0;
            assert_eq!(got.extractv(lane).to_bits(), want.to_bits(), "sample {t} lane {lane}");
        }
    }
}

/// 64-bit lanes follow the same 32-bit counter and hash, including the wrap.
#[test]
fn noise_matches_fundsp_f64() {
    type B = <V4 as FloatVectorWithBits>::Bits;
    let states = [NOISE_STATES[0], NOISE_STATES[3], NOISE_STATES[4], NOISE_STATES[5]];
    let mut n = Noise::<V4>::new(B::from_slice(&states.map(u64::from)));
    let mut state = states;
    for t in 0..64 {
        let got = n.tick(V4::ZERO);
        for lane in 0..4 {
            state[lane] = state[lane].wrapping_add(1);
            let want = (fundsp_hash32x(state[lane]) >> 8) as f64 * (2.0 / ((1u64 << 24) - 1) as f64) - 1.0;
            assert_eq!(got.extractv(lane), want, "sample {t} lane {lane}");
        }
    }
}

/// Uniform on -1...1: mean 0 and variance 1/3, and `seeded` gives every lane its own
/// stream.
#[test]
fn noise_statistics() {
    let mut n = Noise::<V4>::seeded(7);
    let count = 200_000;
    let (mut sum, mut sq) = ([0.0; 4], [0.0; 4]);
    let mut first = [0.0; 4];
    for t in 0..count {
        let v = n.tick(V4::ZERO);
        for lane in 0..4 {
            let x = v.extractv(lane);
            assert!((-1.0..=1.0).contains(&x));
            sum[lane] += x;
            sq[lane] += x * x;
            if t == 0 {
                first[lane] = x;
            }
        }
    }
    for lane in 0..4 {
        let mean = sum[lane] / count as f64;
        let var = sq[lane] / count as f64 - mean * mean;
        // Standard error of the mean is sqrt(1/3 / n) ~ 0.0013, of the variance ~0.0006.
        assert!(mean.abs() < 0.007, "lane {lane} mean {mean}");
        assert!((var - 1.0 / 3.0).abs() < 0.004, "lane {lane} variance {var}");
    }
    for a in 0..4 {
        for b in a + 1..4 {
            assert_ne!(first[a], first[b], "lanes {a} and {b} start equal");
        }
    }
}

/// `pink()` and `brown()` are fundsp's pipes: the same noise through Pinkpass, and
/// through a 10 Hz one-pole scaled by 13.7.
#[test]
fn pink_and_brown_are_fundsp_pipes() {
    let (mut white, mut pinkpass) = pink::<V4>(3);
    let mut p = pink::<V4>(3);
    let (mut white2, mut lowpole) = brown::<V4>(V4::splat(FS), 3);
    let c = (-std::f64::consts::TAU * 10.0 / FS).exp();
    let mut y = [0.0; 4];
    for _ in 0..256 {
        let w = white.tick(V4::ZERO);
        assert_eq!(p.tick(V4::ZERO), pinkpass.tick(w), "pink");
        let w2 = white2.tick(V4::ZERO);
        let b = lowpole.tick(V4::ZERO + w2);
        for lane in 0..4 {
            y[lane] = (1.0 - c) * w2.extractv(lane) + c * y[lane];
            assert!((b.extractv(lane) - 13.7 * y[lane]).abs() < 1e-12, "brown");
        }
    }
}

/// Sines through the block driver (frequencies in, sine out) match each voice alone,
/// and a looser policy stays close to the default.
#[test]
fn sine_bank_through_process_block() {
    use thermite::math::policy::policies::HighPerformance;
    type V = F8;
    let (nv, rows) = (3, 50);
    let g = nv * V::LANES;
    let freq = |voice: usize, t: usize| (100.0 + 70.0 * voice as f64 + t as f64) as f32;
    let mut bank: Vec<Sine<V>> = (0..nv).map(|_| Sine::new(V::splat(FS as f32), V::ZERO)).collect();
    let mut buf: Vec<f32> = (0..rows * g).map(|i| freq(i % g, i / g)).collect();
    process_block::<V, _>(&mut bank, &mut buf);

    for voice in 0..g {
        let mut one = Sine::new(Vector::<f32>::splat(FS as f32), Vector::<f32>::ZERO);
        let mut fast = Sine::new(Vector::<f32>::splat(FS as f32), Vector::<f32>::ZERO);
        for t in 0..rows {
            let f = Vector::<f32>::splat(freq(voice, t));
            let want = one.tick(f).extract::<0>();
            assert!((buf[t * g + voice] - want).abs() < 1e-6, "voice {voice} t {t}");
            assert!(
                (fast.tick_p::<HighPerformance>(f).extract::<0>() - want).abs() < 1e-4,
                "HighPerformance voice {voice} t {t}"
            );
        }
    }
}

/// The sine over `Dual`: d(output)/d(frequency) through the phase accumulator, against
/// a central difference.
#[test]
fn dual_sine_frequency_derivative() {
    use thermite_dual::Dual;
    type D = Dual<V4, 1>;
    let f0 = [110.0, 440.0, 1000.0, 3000.0];
    let run = |df: f64| -> Vec<V4> {
        let mut s = Sine::new(V4::splat(FS), V4::ZERO);
        let f = V4::from_slice(&f0.map(|v| v + df));
        (0..400).map(|_| s.tick(f)).collect()
    };
    let constant = |v: V4| D {
        re: v,
        dual: [V4::ZERO],
    };
    let mut s = Sine::new(constant(V4::splat(FS)), constant(V4::ZERO));
    let f = D {
        re: V4::from_slice(&f0),
        dual: [V4::ONE],
    };
    let ys: Vec<D> = (0..400).map(|_| s.tick(f)).collect();
    let h = 1e-4;
    let (hi, lo) = (run(h), run(-h));
    for n in 0..400 {
        for lane in 0..4 {
            let want = (hi[n].extractv(lane) - lo[n].extractv(lane)) / (2.0 * h);
            let got = ys[n].dual[0].extractv(lane);
            // d/df = 2 pi n / fs cos(...): up to ~0.05 here.
            assert!((got - want).abs() < 1e-8, "n {n} lane {lane}: {got} vs {want}");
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

/// Follow: the coefficient and tick match fundsp, and a step reaches halfway in the
/// response time (fundsp: "accurate to 0.5%", measured within 0.2% for 10 to 100k
/// samples, but 0.77% at 500k, so the test stops at 100k).
#[test]
fn follow_matches_fundsp() {
    let samples = [10.0, 300.0, 10_000.0, 100_000.0];
    let c = halfway_coeff(V4::from_slice(&samples));
    for lane in 0..4 {
        assert!(
            (c.extractv(lane) - fundsp_halfway_coeff(samples[lane])).abs() < 1e-15,
            "coeff lane {lane}"
        );
    }

    let mut f = Follow::from_samples(V4::from_slice(&samples));
    // First sample jumps to the input (0), then a unit step.
    f.tick(V4::ZERO);
    let mut crossed = [0usize; 4];
    for n in 1..=200_000 {
        let v = f.tick(V4::ONE);
        for lane in 0..4 {
            if crossed[lane] == 0 && v.extractv(lane) >= 0.5 {
                crossed[lane] = n;
            }
        }
    }
    for lane in 0..4 {
        let err = (crossed[lane] as f64 - samples[lane]).abs() / samples[lane];
        assert!(
            err <= 0.005,
            "lane {lane}: halfway after {} samples, wanted {}",
            crossed[lane],
            samples[lane]
        );
    }

    // Tick against the transcription on a noisy input.
    let x = noise_input(500, 21);
    let mut g = Follow::<V4>::splat(FS, 0.001);
    let cf = fundsp_halfway_coeff(0.001 * FS);
    let (mut v1, mut v2, mut v3, mut cn) = (0.0, 0.0, 0.0, 1.0);
    for (n, &xi) in x.iter().enumerate() {
        let got = g.tick(V4::splat(xi)).extract::<0>();
        let rc = 1.0 - cn;
        v1 = cn * xi + rc * v1;
        v2 = cn * v1 + rc * v2;
        v3 = cn * v2 + rc * v3;
        cn = cf;
        assert!((got - v3).abs() < 1e-12, "sample {n}");
    }
}

/// `set_value` before the first sample starts the response there: three equal one-pole stages
/// from 0 take `c^3` of the first step.
#[test]
fn follow_set_value_starts_the_response() {
    let c = fundsp_halfway_coeff(0.1 * FS);
    let mut f = Follow::<V4>::splat(FS, 0.1);
    f.set_value(V4::ZERO);
    assert!((f.tick(V4::ONE).extract::<0>() - c * c * c).abs() < 1e-15);
    let mut g = AFollow::<V4>::splat(FS, 0.1, 0.2);
    g.set_value(V4::ZERO);
    assert!((g.tick(V4::ONE).extract::<0>() - c * c * c).abs() < 1e-15);
}

/// AFollow: the tick matches fundsp's `filter_pole` stages, and rising and falling
/// steps reach halfway in the attack and release times.
#[test]
fn afollow_matches_fundsp() {
    let (attack, release) = (0.002, 0.02);
    let x = noise_input(2000, 5);
    let mut f = AFollow::<V4>::splat(FS, attack, release);
    let (a, r) = (fundsp_halfway_coeff(attack * FS), fundsp_halfway_coeff(release * FS));
    let pole = |input: f64, current: f64, af: f64, rf: f64| {
        current + (input - current).max(0.0) * af - (current - input).max(0.0) * rf
    };
    let (mut v1, mut v2, mut v3, mut an, mut rn) = (0.0, 0.0, 0.0, 1.0, 1.0);
    for (n, &xi) in x.iter().enumerate() {
        let got = f.tick(V4::splat(xi)).extract::<0>();
        v1 = pole(xi, v1, an, rn);
        v2 = pole(v1, v2, an, rn);
        v3 = pole(v2, v3, an, rn);
        (an, rn) = (a, r);
        assert!((got - v3).abs() < 1e-12, "sample {n}");
    }

    let mut g = AFollow::new(V4::splat(FS), V4::splat(attack), V4::splat(release));
    g.tick(V4::ZERO);
    let rise = (1..).find(|_| g.tick(V4::ONE).extract::<0>() >= 0.5).unwrap() as f64;
    g.set_value(V4::ONE);
    let fall = (1..).find(|_| g.tick(V4::ZERO).extract::<0>() <= 0.5).unwrap() as f64;
    assert!((rise - attack * FS).abs() <= 1.0, "rise {rise}");
    assert!((fall - release * FS).abs() / (release * FS) < 0.005, "fall {fall}");
}

/// Integer delays are exact. The borrowed (caller's slice) and owned (allocated)
/// adapters run the same algorithm.
#[test]
fn delay_is_exact() {
    for n in [0usize, 1, 5, 37] {
        let mut owned = Owned::<V4, _>::new(Delay::new(n));
        let mut storage = vec![0.0f64; 4 * (n + 1)];
        let mut borrowed = Borrowed::<V4, _>::new(Delay::new(n), &mut storage);
        let mut unchecked = Owned::<V4, _>::new(Delay::new(n));
        let mut storage_u = vec![0.0f64; 4 * (n + 1)];
        let mut unchecked_b = Borrowed::<V4, _>::new(Delay::new(n), &mut storage_u);
        let x = noise_input(4 * 200, 51);
        for t in 0..200 {
            let xin = V4::from_slice(&x[4 * t..][..4]);
            let (a, b) = (owned.tick(xin), borrowed.tick(xin));
            assert_eq!(a, b, "n {n} t {t}: borrowed and owned differ");
            // SAFETY: both buffers were sized by `new` for the node they still hold.
            let (u, ub) = unsafe {
                (
                    unchecked.tick_unchecked_p::<thermite_dsp::policy::DefaultDspPolicy>(xin),
                    unchecked_b.tick_unchecked_p::<thermite_dsp::policy::DefaultDspPolicy>(xin),
                )
            };
            assert_eq!((u, ub), (a, a), "n {n} t {t}: the unchecked tick differs");
            for lane in 0..4 {
                let want = if t >= n { x[4 * (t - n) + lane] } else { 0.0 };
                assert_eq!(a.extractv(lane), want, "n {n} t {t} lane {lane}");
            }
        }
    }
}

/// `from_seconds` sizes: a `Delay` of `round(t fs)` samples, and taps whose longest
/// delay is `ceil(t fs)` (a far-too-long requested delay clamps there).
#[test]
fn delays_from_seconds() {
    for (t, fs) in [
        (0.0125, FS),
        (1.3e-4, FS),
        (1.1e-5, FS),
        (0.0, 44_100.0),
        (0.02, 44_100.0),
    ] {
        let n = (t * fs).round() as usize;
        let mut a = Owned::<V4, _>::new(Delay::from_seconds(t, fs));
        let mut b = Owned::<V4, _>::new(Delay::new(n));
        let x = noise_input(4 * 2000, 57);
        for k in 0..2000 {
            let xin = V4::from_slice(&x[4 * k..][..4]);
            assert_eq!(a.tick(xin), b.tick(xin), "Delay t {t} fs {fs} sample {k}");
        }
    }
    // f32 seconds and rate.
    let n = (0.0125f64 * 48_000.0).round() as usize;
    assert_eq!(
        SliceNode::<F8>::buffer_len(&Delay::from_seconds(0.0125f32, 48_000.0)),
        8 * (n + 1)
    );

    for t in [5.0e-4, 5.1e-4, 1.0e-3] {
        let n = (t * FS).ceil() as usize;
        let mut cubic = (
            Owned::<V4, _>::new(Tap::<V4>::from_seconds(t, FS)),
            Owned::<V4, _>::new(Tap::<V4>::new(n)),
        );
        let mut linear = (
            Owned::<V4, _>::new(TapLinear::<V4>::from_seconds(t, FS)),
            Owned::<V4, _>::new(TapLinear::<V4>::new(n)),
        );
        let far = V4::splat(1e6);
        (
            cubic.0.node.delay,
            cubic.1.node.delay,
            linear.0.node.delay,
            linear.1.node.delay,
        ) = (far, far, far, far);
        let x = noise_input(4 * 500, 59);
        for k in 0..500 {
            let xin = V4::from_slice(&x[4 * k..][..4]);
            assert_eq!(cubic.0.tick(xin), cubic.1.tick(xin), "Tap t {t} sample {k}");
            assert_eq!(linear.0.tick(xin), linear.1.tick(xin), "TapLinear t {t} sample {k}");
        }
    }
}

/// fundsp's `Tap` / `TapLinear` ticks, transcribed per lane with a scalar ring, under
/// per-lane delays that move every sample, at 1, 2, 4 and 8 lanes (the lane-major reads
/// take different paths below and above four lanes).
#[test]
fn taps_match_fundsp() {
    taps_match_fundsp_at::<thermite::Vector<f64>>();
    taps_match_fundsp_at::<thermite::backend::scalar::f64x2>();
    taps_match_fundsp_at::<V4>();
    taps_match_fundsp_at::<thermite::backend::scalar::f64x8>();
}

fn taps_match_fundsp_at<V>()
where
    V: FloatVectorWithBits<Element = f64>,
    <V::Bits as GenericVector>::Element: num_traits::NumCast,
    V::Bits: VectorIndices<V>,
{
    let (l, max) = (V::LANES, 40usize);
    let delay = |t: usize, lane: usize| 0.3 + lane as f64 * 4.1 + 2.5 * (1.0 + (t as f64 * 0.013 + lane as f64).sin());
    fn spline(y0: f64, y1: f64, y2: f64, y3: f64, x: f64) -> f64 {
        y1 + x * 0.5 * (y2 - y0 + x * (2.0 * y0 - 5.0 * y1 + 4.0 * y2 - y3 + x * (3.0 * (y1 - y2) + y3 - y0)))
    }
    let mut cubic = Owned::<V, _>::new(Tap::<V>::new(max));
    let mut linear = Owned::<V, _>::new(TapLinear::<V>::new(max));
    let len = 64usize;
    let mask = len - 1;
    let (mut ring, mut i) = (vec![vec![0.0f64; l]; len], 0usize);
    let x = noise_input(l * 2000, 53);
    for t in 0..2000 {
        let dl: Vec<f64> = (0..l).map(|lane| delay(t, lane)).collect();
        let d = V::from_slice(&dl);
        (cubic.node.delay, linear.node.delay) = (d, d);
        let xin = V::from_slice(&x[l * t..][..l]);
        let (yc, yl) = (cubic.tick(xin), linear.tick(xin));
        for lane in 0..l {
            ring[i][lane] = x[l * t + lane];
            let b = |k: usize| ring[k & mask][lane];
            let tap = delay(t, lane).clamp(1.00001, max as f64);
            let f = tap.floor() as usize;
            let i1 = i.wrapping_sub(f);
            let want_c = spline(
                b(i1.wrapping_add(1)),
                b(i1),
                b(i1.wrapping_sub(1)),
                b(i1.wrapping_sub(2)),
                tap - f as f64,
            );
            let tap = delay(t, lane).clamp(0.0, max as f64);
            let f = tap.floor() as usize;
            let i1 = i.wrapping_sub(f);
            let want_l = b(i1) * (1.0 - (tap - f as f64)) + b(i1.wrapping_sub(1)) * (tap - f as f64);
            assert!((yc.extractv(lane) - want_c).abs() < 1e-14, "cubic t {t} lane {lane}");
            assert!((yl.extractv(lane) - want_l).abs() < 1e-14, "linear t {t} lane {lane}");
        }
        i = (i + 1) & mask;
    }
}

/// A Schroeder allpass (AllNest around a delay) has unit gain at every frequency, and
/// its tick matches fundsp's `v = x - eta z; y = eta v + z; z = delay(v)`.
#[test]
fn allnest_is_allpass() {
    let (eta, d) = ([0.3, 0.5, 0.6, 0.7], [7usize, 13, 37, 50]);
    let mut nests: Vec<_> = (0..4)
        .map(|lane| AllNest::<V4, _>::schroeder(eta[lane], d[lane]))
        .collect();
    let n = 1 << 15;
    let mut h = vec![vec![0.0; n]; 4];
    for lane in 0..4 {
        for t in 0..n {
            h[lane][t] = nests[lane]
                .tick(V4::splat(if t == 0 { 1.0 } else { 0.0 }))
                .extract::<0>();
        }
        for w in [0.01, 0.3, 1.0, 2.0, 3.1] {
            let (mut re, mut im) = (0.0, 0.0);
            for (t, &v) in h[lane].iter().enumerate() {
                re += v * (w * t as f64).cos();
                im -= v * (w * t as f64).sin();
            }
            assert!(
                (re.hypot(im) - 1.0).abs() < 1e-9,
                "lane {lane} w {w}: |H| = {}",
                re.hypot(im)
            );
        }
        // Transcription: z holds the delay line's output.
        let (mut line, mut z) = (vec![0.0; d[lane] - 1 + 1], 0.0);
        let mut idx = 0;
        for (t, &want) in h[lane].iter().enumerate().take(400) {
            let x = if t == 0 { 1.0 } else { 0.0 };
            let v = x - eta[lane] * z;
            let y = eta[lane] * v + z;
            line[idx] = v;
            idx = (idx + 1) % line.len();
            z = line[idx];
            assert!((y - want).abs() < 1e-14, "lane {lane} t {t}");
        }
    }
}

/// A feedback comb: `Feedback(delay(D - 1), gain g)` ([`Feedback::comb`]) is `y[n] =
/// x[n - D + 1] + g y[n - D]`.
#[test]
fn feedback_comb() {
    let (d, g) = (10usize, 0.7);
    let mut comb = Feedback::<V4, _, _>::comb(d, g);
    let x = noise_input(500, 61);
    let mut y = vec![0.0f64; 500];
    for t in 0..500 {
        let got = comb.tick(V4::splat(x[t])).extract::<0>();
        let xd = if t + 1 >= d { x[t + 1 - d] } else { 0.0 };
        y[t] = xd + if t >= d { g * y[t - d] } else { 0.0 };
        assert!((got - y[t]).abs() < 1e-14, "t {t}: {got} vs {}", y[t]);
    }
}

/// `Gain::from_db` is amplitude `10^(db / 20)`, and `Gain::splat` is the gain on every lane.
#[test]
fn gain_constructors() {
    for db in [-60.0, -6.0, 0.0, 3.0, 20.0] {
        let want = 10f64.powf(db / 20.0);
        let got = Gain::<V4>::from_db(db).0;
        for lane in 0..4 {
            assert!(
                (got.extractv(lane) - want).abs() <= 4.0 * f64::EPSILON * want,
                "{db} dB lane {lane}: {}",
                got.extractv(lane)
            );
        }
    }
    assert_eq!(Gain::<V4>::splat(0.25).0, V4::splat(0.25));
}

/// The block driver runs non-`Copy` nodes in place: a bank of owned delays over a
/// `[T][G]` block delays every voice.
#[test]
fn block_driver_runs_owned_delays() {
    type V = F8;
    let (nv, rows, n) = (3, 40, 6);
    let g = nv * V::LANES;
    let mut bank: Vec<_> = (0..nv).map(|_| Owned::<V, _>::new(Delay::new(n))).collect();
    let input: Vec<f32> = (0..rows * g).map(|i| i as f32).collect();
    let mut buf = input.clone();
    process_block::<V, _>(&mut bank, &mut buf);
    for t in 0..rows {
        for voice in 0..g {
            let want = if t >= n { input[(t - n) * g + voice] } else { 0.0 };
            assert_eq!(buf[t * g + voice], want, "t {t} voice {voice}");
        }
    }
}

/// MLS: fundsp's `MlsState::next` transcribed per lane from the documented seeding, the
/// exact period `2^n - 1`, and the defining balance of `2^(n-1)` ones per period.
#[test]
fn mls_matches_fundsp() {
    const POLY: [u32; 10] = [
        0b1,
        0b11,
        0b110,
        0b1100,
        0b10100,
        0b110000,
        0b1001000,
        0b10111000,
        0b100010000,
        0b1001000000,
    ];
    for n in [3u32, 5, 8, 10] {
        let len = (1u32 << n) - 1;
        let mut mls = Mls::<V4>::new(n, 99);
        let mut s: [u32; 4] = core::array::from_fn(|i| {
            let h = hash1(99 + i as u64);
            1 + ((h ^ (h >> 32)) as u32) % len
        });
        let mut seq = vec![[0.0f64; 4]; 2 * len as usize];
        for t in 0..2 * len as usize {
            let got = mls.tick(V4::ZERO);
            for lane in 0..4 {
                let want = ((s[lane] >> (n - 1)) & 1) as f64 * 2.0 - 1.0;
                let parity = (POLY[(n - 1) as usize] & s[lane]).count_ones() & 1;
                s[lane] = ((s[lane] << 1) | parity) & len;
                assert_eq!(got.extractv(lane), want, "n {n} t {t} lane {lane}");
                seq[t][lane] = want;
            }
        }
        for lane in 0..4 {
            let ones = (0..len as usize).filter(|&t| seq[t][lane] > 0.0).count();
            assert_eq!(ones, 1 << (n - 1), "n {n} lane {lane}: ones per period");
            assert!(
                (0..len as usize).all(|t| seq[t][lane] == seq[t + len as usize][lane]),
                "n {n} lane {lane}: period"
            );
            // No shorter period divides it (2^n - 1 is the order of a primitive polynomial).
            for p in 1..len as usize {
                if (len as usize).is_multiple_of(p) {
                    assert!(
                        (0..len as usize - p).any(|t| seq[t][lane] != seq[t + p][lane]),
                        "n {n} lane {lane}: period {p}"
                    );
                }
            }
        }
    }
}

/// Lanes that had no pending event (rate 0) get one when the rate rises, and an infinite rate
/// still returns from the tick.
#[test]
fn schedulers_leave_a_zero_rate() {
    let mut p = PoissonEvents::<V4>::seeded(1, V4::splat(FS), V4::ZERO);
    assert_eq!(p.tick(V4::ZERO).extract::<0>(), 0.0);
    p.set_rate(V4::splat(FS), V4::splat(1000.0));
    // 1000 expected events in a second, standard deviation 32.
    let count: f64 = (0..FS as usize).map(|_| p.tick(V4::ZERO).extract::<0>()).sum();
    assert!((count - 1000.0).abs() < 200.0, "{count}");
    p.set_rate(V4::splat(FS), V4::INFINITY);
    for _ in 0..200 {
        assert!(p.tick(V4::ZERO).extract::<0>().is_finite());
    }

    let mut hold = Hold::new(V4::splat(FS), V4::ZERO, V4::ZERO, 5);
    assert_eq!(hold.tick(V4::splat(3.0)).extract::<0>(), 3.0);
    assert_eq!(hold.tick(V4::splat(4.0)).extract::<0>(), 3.0);
    hold.frequency = V4::splat(100.0);
    assert_eq!(hold.tick(V4::splat(5.0)).extract::<0>(), 5.0);
}

/// A looping start a hair below 0 wraps to the first entry, not past the last.
#[test]
fn table_player_wraps_a_tiny_negative_start() {
    let table: Vec<f64> = (0..100).map(f64::from).collect();
    let mut p = TablePlayer::new(&table, V4::splat(-1e-17), V4::ONE, true);
    assert_eq!(p.tick(V4::ZERO).extract::<0>(), 0.0);
}

/// Hold: samples its input (a ramp, so the held value tells when it sampled) at gaps
/// within `[(1 - v) / f, (1 + v) / f]` (to the sample), exactly periodic when `v = 0`.
#[test]
fn hold_gaps_follow_frequency_and_variability() {
    let (f, v) = ([100.0, 250.0, 600.0, 1000.0], [0.0, 0.2, 0.5, 0.9]);
    let mut hold = Hold::new(V4::splat(FS), V4::from_slice(&f), V4::from_slice(&v), 5);
    let mut last = [-1.0f64; 4];
    let mut changes: [Vec<usize>; 4] = Default::default();
    for t in 0..48_000 {
        let y = hold.tick(V4::splat(t as f64));
        for lane in 0..4 {
            let yl = y.extractv(lane);
            if yl != last[lane] {
                assert_eq!(yl, t as f64, "lane {lane}: holds the input at the sampling instant");
                changes[lane].push(t);
                last[lane] = yl;
            }
        }
    }
    for lane in 0..4 {
        let (lo, hi) = ((1.0 - v[lane]) * FS / f[lane], (1.0 + v[lane]) * FS / f[lane]);
        for w in changes[lane].windows(2) {
            let gap = (w[1] - w[0]) as f64;
            assert!(
                gap >= lo.floor() && gap <= hi.ceil(),
                "lane {lane}: gap {gap} outside [{lo}, {hi}]"
            );
        }
        if v[lane] == 0.0 {
            assert!(
                changes[lane].windows(2).all(|w| w[1] - w[0] == 480),
                "lane {lane}: exact period"
            );
        }
    }
}

/// OU: impulse-response energy `s^2 / (1 - a^2)` is exactly 1, so unit-variance white
/// input gives unit stationary variance.
#[test]
fn ou_has_unit_stationary_variance() {
    let tau = [0.001, 0.005, 0.02, 0.05];
    let mut ou = FirstOrder::ou_v(V4::splat(FS), V4::from_slice(&tau));
    let mut energy = [0.0f64; 4];
    for n in 0..200_000 {
        let h = ou.tick(V4::splat(if n == 0 { 1.0 } else { 0.0 }));
        for lane in 0..4 {
            energy[lane] += h.extractv(lane).powi(2);
        }
    }
    for lane in 0..4 {
        assert!((energy[lane] - 1.0).abs() < 1e-12, "lane {lane}: {}", energy[lane]);
    }
}

// ---- Synthesis primitives: chirps, events, tables ----

use thermite_dsp::event::{PoissonEvents, ThinnedEvents};
use thermite_dsp::oscillator::{Chirp, ExpChirp};
use thermite_dsp::table::TablePlayer;

/// The linear chirp follows `sin(2 pi (phi0 + f0 t + k t^2 / 2))`.
///
/// Tolerance: the increment `d0 + n dd` comes from an exact counter with at most two
/// roundings (`<= eps` for increments under 1) and the phase add rounds by at most
/// `eps / 2` (the wrap subtraction is exact), so `n` samples drift at most `2 eps n`
/// cycles. `d0` and `dd` carry a few ulps of relative error, at most `8 eps` of the
/// total phase together with the oracle's own rounding.
#[test]
fn chirp_follows_closed_form_phase() {
    let (f0, k, ph) = (
        [20.0, 100.0, 1000.0, 5000.0],
        [1000.0, 5000.0, -200.0, 10000.0],
        [0.0, 0.25, 0.5, 0.9],
    );
    let mut chirp = Chirp::new(
        V4::splat(FS),
        V4::from_slice(&f0),
        V4::from_slice(&k),
        V4::from_slice(&ph),
    );
    let eps = f64::EPSILON;
    for n in 0..96_000 {
        let y = chirp.tick(V4::ZERO);
        let t = n as f64 / FS;
        for lane in 0..4 {
            let phi = ph[lane] + f0[lane] * t + k[lane] * t * t / 2.0;
            let want = (std::f64::consts::TAU * (phi - phi.floor())).sin();
            let total = (f0[lane] * t).abs() + (k[lane] * t * t / 2.0).abs() + 1.0;
            let tol = std::f64::consts::TAU * (2.0 * eps * n as f64 + 8.0 * eps * total) + 4.0 * eps;
            assert!(
                (y.extractv(lane) - want).abs() <= tol,
                "lane {lane} n {n}: {} vs {want}",
                y.extractv(lane)
            );
        }
    }
}

/// The exponential chirp follows `sin(2 pi (phi0 + f0 T (e^(L t / T) - 1) / L))`.
///
/// Tolerance: each increment `d0 e^(a n)` is off by the exponential's few ulps plus the
/// exponent's rounding (`u |a n| <= u |L|`) and `a`'s and `d0`'s few ulps, at most `eps
/// (4 |L| + 8)` relative in total, so the summed phase is off by that times the total
/// phase, plus `eps` per sample for the phase adds.
#[test]
fn exp_chirp_follows_closed_form_phase() {
    let (f0, f1, ph) = (
        [20.0, 100.0, 50.0, 1000.0],
        [20000.0, 1000.0, 50.0, 100.0],
        [0.0, 0.25, 0.5, 0.9],
    );
    let dur = 2.0;
    let mut chirp = ExpChirp::new(
        V4::splat(FS),
        V4::from_slice(&f0),
        V4::from_slice(&f1),
        V4::splat(dur),
        V4::from_slice(&ph),
    );
    let eps = f64::EPSILON;
    for n in 0..120_000 {
        let y = chirp.tick(V4::ZERO);
        let t = n as f64 / FS;
        for lane in 0..4 {
            let l = (f1[lane] / f0[lane]).ln();
            let sweep = if l == 0.0 {
                f0[lane] * t
            } else {
                f0[lane] * dur * (l * t / dur).exp_m1() / l
            };
            let phi = ph[lane] + sweep;
            let want = (std::f64::consts::TAU * (phi - phi.floor())).sin();
            let tol = std::f64::consts::TAU
                * (2.0 * eps * n as f64 + eps * (4.0 * l.abs() + 8.0) * (sweep.abs() + 1.0))
                + 4.0 * eps;
            assert!(
                (y.extractv(lane) - want).abs() <= tol,
                "lane {lane} n {n}: {} vs {want} (tol {tol})",
                y.extractv(lane)
            );
        }
    }
}

/// Sample mean and unbiased variance.
fn mean_var(x: &[f64]) -> (f64, f64) {
    let n = x.len() as f64;
    let m = x.iter().sum::<f64>() / n;
    (m, x.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (n - 1.0))
}

/// Checks `k` window counts against Poisson with mean `lam`: the sample mean has standard
/// error `sqrt(lam / k)`, and the sample variance `sqrt((mu4 - sigma^4) / k)` with the
/// Poisson `mu4 = lam (1 + 3 lam)`, `sigma^4 = lam^2`. Both within 5 sigma.
fn assert_poisson(counts: &[f64], lam: f64, what: &str) {
    let k = counts.len() as f64;
    let (m, v) = mean_var(counts);
    let se_mean = (lam / k).sqrt();
    let se_var = ((lam + 2.0 * lam * lam) / k).sqrt();
    assert!(
        (m - lam).abs() <= 5.0 * se_mean,
        "{what}: mean {m} vs {lam} (se {se_mean})"
    );
    assert!(
        (v - lam).abs() <= 5.0 * se_var,
        "{what}: variance {v} vs {lam} (se {se_var})"
    );
}

/// Poisson counts per window have mean and variance `rate T`, and the gaps between
/// events (timed to the sub-sample by `first`) have mean `1 / rate` and second moment
/// `2 / rate^2`.
///
/// Windows are disjoint, so their counts are independent. Several events in one sample
/// are timed at its first event: the gaps still telescope (their sum is exact to a
/// sample), and the second moment, checked only where the per-sample rate `l` is at
/// most 0.01, is off by about `l^2` relative. Gap tolerances are 5 standard errors:
/// `(1 / l) / sqrt(N)` for the mean, `sqrt(20) / l^2 / sqrt(N)` for the second moment
/// (exponential moments `E g^4 = 24 / l^4`).
#[test]
fn poisson_counts_and_gaps() {
    let rate = [480.0, 2000.0, 100.0, 9600.0];
    let (window, windows) = (4800usize, 400usize);
    let mut p = PoissonEvents::<V4>::seeded(11, V4::splat(FS), V4::from_slice(&rate));
    let mut counts = vec![vec![0.0; windows]; 4];
    let mut times: Vec<Vec<f64>> = vec![vec![]; 4];
    for w in 0..windows {
        for i in 0..window {
            let n = w * window + i;
            let e = p.step_p::<thermite::math::policy::DefaultPolicy>();
            for lane in 0..4 {
                let c = e.count.extractv(lane);
                counts[lane][w] += c;
                for _ in 0..c as usize {
                    times[lane].push(n as f64 + e.first.extractv(lane));
                }
                if c == 0.0 {
                    assert_eq!(e.first.extractv(lane), 1.0);
                } else {
                    assert!((0.0..1.0).contains(&e.first.extractv(lane)));
                }
            }
        }
    }
    for lane in 0..4 {
        let lam = rate[lane] * window as f64 / FS;
        assert_poisson(&counts[lane], lam, &format!("lane {lane} counts"));

        let l = rate[lane] / FS;
        let gaps: Vec<f64> = times[lane].windows(2).map(|w| w[1] - w[0]).collect();
        let n = gaps.len() as f64;
        let mean = gaps.iter().sum::<f64>() / n;
        assert!(
            (mean - 1.0 / l).abs() <= 5.0 / l / n.sqrt() + 1.0 / n,
            "lane {lane} gap mean {mean} vs {}",
            1.0 / l
        );
        if l <= 0.01 {
            let m2 = gaps.iter().map(|g| g * g).sum::<f64>() / n;
            let want = 2.0 / (l * l);
            assert!(
                (m2 - want).abs() <= 5.0 * 20f64.sqrt() / (l * l) / n.sqrt() + want * l * l,
                "lane {lane} gap second moment {m2} vs {want}"
            );
        }
    }
}

/// Thinning a `rate_max` process by `rate(t) / rate_max` gives Poisson counts with mean
/// and variance `sum(rate[n]) / fs`. The rate is periodic and the windows are whole
/// periods, so the window counts are independent and identically distributed.
#[test]
fn thinned_counts_match_rate_integral() {
    let rate_max = [2000.0, 500.0, 8000.0, 100.0];
    let (period, periods) = (4800usize, 300usize);
    let rate_at = |n: usize, lane: usize| {
        rate_max[lane] * (0.5 + 0.5 * (std::f64::consts::TAU * (n % period) as f64 / period as f64).sin())
    };
    let mut t = ThinnedEvents::<V4>::seeded(5, V4::splat(FS), V4::from_slice(&rate_max));
    let mut counts = vec![vec![0.0; periods]; 4];
    for w in 0..periods {
        for i in 0..period {
            let n = w * period + i;
            let r = [rate_at(n, 0), rate_at(n, 1), rate_at(n, 2), rate_at(n, 3)];
            let c = t.tick(V4::from_slice(&r));
            for lane in 0..4 {
                counts[lane][w] += c.extractv(lane);
            }
        }
    }
    for lane in 0..4 {
        let lam: f64 = (0..period).map(|n| rate_at(n, lane)).sum::<f64>() / FS;
        assert_poisson(&counts[lane], lam, &format!("lane {lane} thinned counts"));
    }
}

/// Linear interpolation of the table at `p` (one-shot: zero past the end).
fn table_at(table: &[f64], p: f64, looping: bool) -> f64 {
    let len = table.len() as f64;
    let p = if looping { p.rem_euclid(len) } else { p };
    if p >= len {
        return 0.0;
    }
    let i = p.floor() as usize;
    let j = if i + 1 < table.len() {
        Some(i + 1)
    } else if looping {
        Some(0)
    } else {
        None
    };
    let s1 = j.map_or(0.0, |j| table[j]);
    table[i] + (p - i as f64) * (s1 - table[i])
}

/// Voices read the table at `start + n speed`, interpolated linearly, as a scalar
/// transcription computes it.
///
/// Tolerance: the voice's fraction accumulates one rounding per tick, at most half an
/// ulp of a sum under 4 (`2 eps`), and the oracle's `start + n speed` rounds by an ulp of
/// its value. The output moves by at most the table's largest step per unit of
/// position.
#[test]
fn table_player_matches_scalar_transcription() {
    let table = noise_input(37, 9);
    let max_step = (0..37)
        .map(|i| (table[(i + 1) % 37] - table[i]).abs())
        .fold(0.0, f64::max);
    let eps = f64::EPSILON;
    let start = [0.0, 5.5, 36.75, 100.25];
    let speed = [1.0, 0.75, 2.3, 0.1];
    for looping in [true, false] {
        let mut player = TablePlayer::<V4>::new(&table, V4::from_slice(&start), V4::from_slice(&speed), looping);
        let mut origin = start;
        let mut since = [0usize; 4];
        for n in 0..2000 {
            if n == 500 {
                player.restart(V4::from_slice(&[0.0, 1.0, 0.0, 0.0]).cmp_gt(V4::ZERO), V4::splat(3.25));
                origin[1] = 3.25;
                since[1] = 0;
            }
            let y = player.tick(V4::ZERO);
            for lane in 0..4 {
                let p = origin[lane] + since[lane] as f64 * speed[lane];
                let want = table_at(&table, p, looping);
                let tol = max_step * (2.0 * eps * since[lane] as f64 + 2.0 * eps * p.abs() + eps) + 4.0 * eps;
                assert!(
                    (y.extractv(lane) - want).abs() <= tol,
                    "looping {looping} lane {lane} n {n}: {} vs {want}",
                    y.extractv(lane)
                );
                since[lane] += 1;
            }
        }
    }

    // f32 voices at dyadic speeds hold their positions exactly. Only the interpolation
    // rounds (a few f32 ulps).
    let t32: Vec<f32> = table.iter().map(|&v| v as f32).collect();
    let speeds = [0.5f32, 0.25, 1.0, 1.75, 0.125, 3.0, 0.0, 2.5];
    let mut player = TablePlayer::<F8>::new(&t32, F8::splat(1.5), F8::from_slice(&speeds), true);
    let t64: Vec<f64> = t32.iter().map(|&v| v as f64).collect();
    for n in 0..500 {
        let y = player.tick(F8::ZERO);
        for lane in 0..8 {
            let want = table_at(&t64, 1.5 + n as f64 * speeds[lane] as f64, true);
            assert!(
                (y.extractv(lane) as f64 - want).abs() <= 4.0 * f32::EPSILON as f64,
                "f32 lane {lane} n {n}"
            );
        }
    }
}

/// Positions outside the table never reach an out-of-range gather. A one-shot voice
/// below 0 holds the first sample until its position reaches 0 (the read clamps to entry
/// 0 and both interpolation ends are it), then plays as usual. A NaN speed turns its lane
/// NaN after the first read (one-shot lanes may park at 0 instead, as `min` with a NaN
/// allows), a NaN start from the first read, and the other lanes match a run without the
/// bad ones, bit for bit.
#[test]
fn table_player_bad_positions_stay_in_bounds() {
    let table = noise_input(37, 9);
    let max_step = (0..37)
        .map(|i| (table[(i + 1) % 37] - table[i]).abs())
        .fold(0.0, f64::max);
    let eps = f64::EPSILON;
    // Dyadic starts and speeds: every position is exact.
    let start = [-2.5, -0.25, 0.5, -7.0];
    let speed = [1.0, 0.5, 1.0, 0.75];
    let mut player = TablePlayer::<V4>::new(&table, V4::from_slice(&start), V4::from_slice(&speed), false);
    for n in 0..100 {
        let y = player.tick(V4::ZERO);
        for lane in 0..4 {
            let p = start[lane] + n as f64 * speed[lane];
            let want = if p < 0.0 { table[0] } else { table_at(&table, p, false) };
            let tol = max_step * (2.0 * eps * n as f64 + 2.0 * eps * p.abs() + eps) + 4.0 * eps;
            assert!(
                (y.extractv(lane) - want).abs() <= tol,
                "negative start lane {lane} n {n}: {} vs {want}",
                y.extractv(lane)
            );
        }
    }

    let nan = f64::NAN;
    for looping in [true, false] {
        let bad = |y: f64| y.is_nan() || (!looping && y == 0.0);
        let mut player = TablePlayer::<V4>::new(
            &table,
            V4::from_slice(&[1.5, nan, 3.25, 0.0]),
            V4::from_slice(&[nan, 0.75, 1.25, 0.5]),
            looping,
        );
        let mut clean = TablePlayer::<V4>::new(
            &table,
            V4::from_slice(&[1.5, 0.0, 3.25, 0.0]),
            V4::from_slice(&[0.0, 0.75, 1.25, 0.5]),
            looping,
        );
        for n in 0..100 {
            let (y, c) = (player.tick(V4::ZERO), clean.tick(V4::ZERO));
            if n == 0 {
                assert_eq!(y.extractv(0).to_bits(), c.extractv(0).to_bits(), "looping {looping}: first read");
                assert!(y.extractv(1).is_nan(), "looping {looping}: NaN start");
            } else {
                assert!(bad(y.extractv(0)), "looping {looping} n {n}: NaN speed gave {}", y.extractv(0));
                assert!(bad(y.extractv(1)), "looping {looping} n {n}: NaN start gave {}", y.extractv(1));
            }
            for lane in 2..4 {
                assert_eq!(
                    y.extractv(lane).to_bits(),
                    c.extractv(lane).to_bits(),
                    "looping {looping} n {n} lane {lane}"
                );
            }
        }
    }
}

/// fundsp's `HALFBAND_MIN` (`oversample.rs:344-388`) from the crate's exact decimal
/// numerators.
fn halfband() -> [f64; 43] {
    thermite_dsp::resample::HALFBAND_MIN_E14.map(|n| n as f64 / 1e14)
}

/// `Oversampler::max_phase` against fundsp's tick (`oversample.rs:138-170`) transcribed in
/// f64 with its 128-sample rings, `& 0x7f` indexing, start offsets (`:595-596`) and
/// coefficient groupings (`:398-490`), around a stateful inner node (a one-pole, so
/// the order of the two inner ticks matters). Sums differ only in association: 1e-13.
#[test]
fn oversampler_matches_fundsp_tick() {
    use thermite_dsp::resample::Oversampler;
    let h = halfband();
    let mut dec = [0.0; 48];
    dec[5..].copy_from_slice(&h);
    let (mut even, mut odd) = ([0.0; 24], [0.0; 24]);
    for j in 0..22 {
        even[2 + j] = h[2 * j];
    }
    for j in 0..21 {
        odd[3 + j] = h[2 * j + 1];
    }
    let c = 0.3;
    let mut node = Oversampler::max_phase(FirstOrder::new(FirstOrderCoefs::<V4>::lowpole_coeff_v(V4::splat(c))));
    let (mut inv, mut outv) = ([0.0f64; 128], [0.0f64; 128]);
    let (mut ii, mut oi, mut lp) = (0usize, 0usize, 0.0f64);
    let input = noise_input(400, 11);
    for (n, &x) in input.iter().enumerate() {
        inv[ii] = x;
        let start = ii + 129 - 24;
        let e: f64 = (0..24).map(|p| inv[(start + p) & 0x7f] * even[p]).sum::<f64>() * 2.0;
        let o: f64 = (0..24).map(|p| inv[(start + p) & 0x7f] * odd[p]).sum::<f64>() * 2.0;
        ii = (ii + 1) & 0x7f;
        lp = (1.0 - c) * e + c * lp;
        outv[oi] = lp;
        oi = (oi + 1) & 0x7f;
        lp = (1.0 - c) * o + c * lp;
        outv[oi] = lp;
        let start = oi + 129 - 48;
        let want: f64 = (0..48).map(|p| outv[(start + p) & 0x7f] * dec[p]).sum();
        oi = (oi + 1) & 0x7f;
        let got = node.tick(V4::splat(x)).extract::<0>();
        assert!((got - want).abs() < 1e-13, "n {n}: {got} vs {want}");
    }
}

/// `Oversampler::new` with a pass-through inner node: zero stuffing (times 2), `h`, then
/// keeping every odd inner sample after `h` again, so an impulse comes out as
/// `2 (h * h)[2n + 1]` (the full convolution, computed here directly). The minimum-phase
/// pair puts its peak within the first few outer samples, while fundsp's reversed taps put it
/// near sample 41.
#[test]
fn oversampler_impulse_is_halfband_squared() {
    use thermite_dsp::resample::Oversampler;
    let h = halfband();
    let mut hh = [0.0; 85];
    for i in 0..43 {
        for j in 0..43 {
            hh[i + j] += h[i] * h[j];
        }
    }
    let (mut min, mut max) = (Oversampler::new(Gain(V4::ONE)), Oversampler::max_phase(Gain(V4::ONE)));
    let (mut peak_min, mut peak_max) = ((0, 0.0f64), (0, 0.0f64));
    for n in 0..64 {
        let x = if n == 0 { V4::ONE } else { V4::ZERO };
        let (a, b) = (min.tick(x).extract::<0>(), max.tick(x).extract::<0>());
        let want = if 2 * n + 1 < 85 { 2.0 * hh[2 * n + 1] } else { 0.0 };
        assert!((a - want).abs() < 1e-15, "n {n}: {a} vs {want}");
        if a.abs() > peak_min.1 {
            peak_min = (n, a.abs());
        }
        if b.abs() > peak_max.1 {
            peak_max = (n, b.abs());
        }
    }
    assert!(peak_min.0 <= 4, "minimum phase peaks early: {peak_min:?}");
    assert!(peak_max.0 >= 36, "fundsp's reversed taps peak late: {peak_max:?}");
}

/// The designed IIR halfband against its definition, `G = (A0(z^2) + z^-1 A1(z^2)) / 2`
/// with sections `(a + z^-2) / (1 + a z^-2)`, evaluated on the unit circle: the stopband
/// stays below the attenuation `halfband_attenuation` promises, the passband within the
/// power-complementary ripple, and `halfband_len` picks enough coefficients.
#[test]
fn iir_halfband_design_meets_spec() {
    use thermite_dsp::resample::{halfband_attenuation, halfband_coefs, halfband_len};
    fn response(a: &[f64], f: f64) -> f64 {
        // Complex as (re, im), z^-2 = e^{-2 i w}.
        let w = std::f64::consts::TAU * f;
        let mul = |p: (f64, f64), q: (f64, f64)| (p.0 * q.0 - p.1 * q.1, p.0 * q.1 + p.1 * q.0);
        let div = |p: (f64, f64), q: (f64, f64)| {
            let d = q.0 * q.0 + q.1 * q.1;
            ((p.0 * q.0 + p.1 * q.1) / d, (p.1 * q.0 - p.0 * q.1) / d)
        };
        let z2 = ((2.0 * w).cos(), -(2.0 * w).sin());
        let (mut b0, mut b1) = ((1.0, 0.0), (1.0, 0.0));
        for (i, &c) in a.iter().enumerate() {
            let s = div((c + z2.0, z2.1), (1.0 + c * z2.0, c * z2.1));
            if i % 2 == 0 { b0 = mul(b0, s) } else { b1 = mul(b1, s) }
        }
        let b1 = mul(b1, (w.cos(), -w.sin()));
        let g = ((b0.0 + b1.0) / 2.0, (b0.1 + b1.1) / 2.0);
        (g.0 * g.0 + g.1 * g.1).sqrt()
    }
    fn check<const N: usize>(w: f64) {
        let a: [f64; N] = halfband_coefs(w);
        assert!(a.windows(2).all(|p| p[0] < p[1]) && a[0] > 0.0 && a[N - 1] < 1.0, "{a:?}");
        let att = halfband_attenuation(N, w);
        let ripple = 10.0 * (1.0 + 1.0 / (10f64.powf(att / 10.0) - 1.0)).log10();
        let (mut stop, mut pass) = (0.0f64, 0.0f64);
        for i in 0..=2000 {
            let t = i as f64 / 2000.0;
            let s = 0.25 + w / 2.0 + t * (0.25 - w / 2.0);
            stop = stop.max(response(&a, s));
            let p = t * (0.25 - w / 2.0);
            pass = pass.max((20.0 * response(&a, p).log10()).abs());
        }
        let stop_db = -20.0 * stop.log10();
        assert!(stop_db > att - 0.5, "N {N} w {w}: stopband {stop_db} dB vs promised {att}");
        assert!(pass < ripple + 1e-9, "N {N} w {w}: passband deviation {pass} dB vs {ripple}");
        assert!(halfband_len(att - 0.5, w) <= N, "N {N} w {w}: halfband_len wants more");
    }
    check::<4>(0.1);
    check::<6>(0.05);
    check::<8>(0.02);
    check::<12>(0.01);
    // Composite orders 27 and 33, where some sines in the series are zero.
    check::<13>(0.01);
    check::<16>(0.01);

    // The f32 design agrees with the f64 one to f32 precision.
    let (a, b): ([f32; 12], [f64; 12]) = (halfband_coefs(0.02f32), halfband_coefs(0.02f64));
    for i in 0..12 {
        assert!((a[i] as f64 - b[i]).abs() < 1e-6, "coefficient {i}: {} vs {}", a[i], b[i]);
    }
    assert_eq!(halfband_len(80.0f32, 0.02), halfband_len(80.0f64, 0.02));
}

/// `IirOversampler` with a pass-through inner node is up then down: the impulse comes
/// out as `2 (g * g)[2n + 1]` with `g` the halfband's high-rate impulse response,
/// simulated here from the definition (sections at the high rate, `z^-2` taps).
#[test]
fn iir_oversampler_impulse_is_halfband_squared() {
    use thermite_dsp::resample::{IirOversampler, halfband_coefs};
    const N: usize = 6;
    let a: [f64; N] = halfband_coefs(0.05);
    const L: usize = 600;
    let mut g = [0.0f64; L];
    for branch in 0..2 {
        let mut x = [0.0f64; L];
        x[branch] = 0.5;
        for (i, &c) in a.iter().enumerate() {
            if i % 2 != branch {
                continue;
            }
            let mut y = [0.0f64; L];
            for n in 0..L {
                let (x2, y2) = if n >= 2 { (x[n - 2], y[n - 2]) } else { (0.0, 0.0) };
                y[n] = c * (x[n] - y2) + x2;
            }
            x = y;
        }
        for n in 0..L {
            g[n] += x[n];
        }
    }
    let mut node = IirOversampler::new(Gain(V4::ONE), a);
    for n in 0..200 {
        let x = if n == 0 { V4::ONE } else { V4::ZERO };
        let got = node.tick(x).extract::<0>();
        let mut want = 0.0;
        for i in 0..=2 * n + 1 {
            want += g[i] * g[2 * n + 1 - i];
        }
        want *= 2.0;
        assert!((got - want).abs() < 1e-14, "n {n}: {got} vs {want}");
    }
}

/// The Krull64 port against its definition (funutd `rnd.rs`): a 128-bit LCG `s <- s M +
/// (2 stream + 1)` with the full 65-bit multiplier `LCG_M65_1`, state `!seed` at
/// stream `seed`, output `hash64g(s >> 64)`. The port multiplies by the low 64 bits and
/// adds the `2^64` term by hand. Plain `u128` arithmetic here must agree exactly. And
/// `hash64a` against funutd's `hash64a_inverse` (multiplier `0xcfee444d8b59a89b`),
/// which undoes it only if the port's multiplier is right.
#[test]
fn funutd_generator_and_hashes() {
    use thermite_dsp::noise::procedural::{Krull64, hash64a, hash64g};
    const M: u128 = 0x1df77a66a374e300d;
    for seed in [0u64, 1, 42, u64::MAX, 0x0123_4567_89ab_cdef] {
        let mut rnd = Krull64::from_u64(seed);
        let mut s = (!seed) as u128;
        let inc = ((seed as u128) << 1) | 1;
        for _ in 0..100 {
            s = s.wrapping_mul(M).wrapping_add(inc);
            assert_eq!(rnd.u64(), hash64g((s >> 64) as u64), "seed {seed}");
        }
    }
    let inverse = |x: u64| {
        let x = (x ^ (x >> 32)).wrapping_mul(0xcfee444d8b59a89b);
        let x = (x ^ (x >> 32)).wrapping_mul(0xcfee444d8b59a89b);
        x ^ (x >> 32)
    };
    for x in [0u64, 1, 12345, u64::MAX, 0xdead_beef_cafe_f00d] {
        assert_eq!(inverse(hash64a(x)), x);
    }
}

/// fundsp's lattice value `AttoHash::new(seed).hash(i).hash11()` (`math.rs:629-671`),
/// written out: FxHasher step `(seed.rotl(5) ^ i) * 0x517cc1b727220a95`, `hash64a`,
/// top 54 bits over `2^53` minus 1.
fn lattice(seed: u64, i: i64) -> f64 {
    let s = (seed.rotate_left(5) ^ i as u64).wrapping_mul(0x517cc1b727220a95);
    (thermite_dsp::noise::procedural::hash64a(s) >> 10) as f64 / (1u64 << 53) as f64 - 1.0
}

/// Value noise against its defining properties: `spline_noise` passes through `0.8`
/// times the lattice values where `x + rnd2(seed)` is an integer (the spline
/// interpolates its middle points), Linear `ease_noise` through the lattice values at
/// integers and their mean half-way, and everything stays in -1...1.
#[test]
fn value_noise_interpolates_the_lattice() {
    use thermite_dsp::noise::procedural::{Linear, ease_noise, fractal_noise, rnd2, spline_noise};
    for seed in [0u64, 7, 99, 0xfedcba] {
        for i in -20i64..20 {
            let x = i as f64 - rnd2(seed);
            let got = spline_noise(seed, x);
            assert!((got - 0.8 * lattice(seed, i)).abs() < 1e-15, "spline seed {seed} i {i}");
            let at = ease_noise::<V4, _>(&Linear, seed, i as f64);
            assert_eq!(at, lattice(seed, i), "ease seed {seed} i {i}");
            let mid = ease_noise::<V4, _>(&Linear, seed, i as f64 + 0.5);
            assert!((mid - 0.5 * (lattice(seed, i) + lattice(seed, i + 1))).abs() < 1e-15);
        }
        for k in 0..2000 {
            let x = k as f64 * 0.0173 - 17.0;
            assert!(spline_noise(seed, x).abs() <= 1.0 && fractal_noise(seed, 6, 0.5, x).abs() <= 1.0);
        }
    }
}

/// The per-lane nodes reproduce the scalar functions (bit for bit for eased noise, to
/// fused-vs-unfused spline rounding for spline noise), including jumps
/// backwards and across many cells (lattice refreshes), in f64 and f32.
#[test]
fn value_noise_nodes_match_scalar_functions() {
    use thermite_dsp::noise::procedural::{
        Eased, FractalEaseNoise, FractalNoise, SineEase, Smooth5, Spline, ValueNoise, fractal_ease_noise,
        fractal_noise, spline_noise,
    };
    let seeds = [1u64, 2, 0xabcdef, u64::MAX];
    let r = [0.5, 0.45, 0.7, 0.3];
    let mut frac = FractalNoise::<V4, 6>::new(Spline, &seeds, V4::from_slice(&r));
    let mut single = ValueNoise::<V4, Spline, 1>::single(Spline, &seeds);
    let ease = (Smooth5, SineEase);
    let mut eased = FractalEaseNoise::<V4, _, 3>::new(Eased(ease), &seeds, V4::from_slice(&r));
    let pos = |n: usize, lane: usize| ((n as f64 * 0.37 + lane as f64).sin() * 40.0) + n as f64 * 0.011;
    for n in 0..600 {
        let x: [f64; 4] = core::array::from_fn(|lane| pos(n, lane));
        let xv = V4::from_slice(&x);
        let (a, b, c) = (frac.tick(xv), single.tick(xv), eased.tick(xv));
        for lane in 0..4 {
            // The node's spline is fused, the scalar reference unfused: they differ by
            // rounding only. Spline coefficients are at most ~10 in magnitude on |y| <= 1
            // data, so a few dozen ulps per octave, and octave weights sum to < 2 for r < 1/2
            // (and r = 0.7 sums to < 3.4), so 3e-14 bounds f64.
            let tol = 3e-14;
            let (fa, fb) = (a.extractv(lane), fractal_noise(seeds[lane], 6, r[lane], x[lane]));
            assert!((fa - fb).abs() < tol, "fractal n {n} lane {lane}: {fa} vs {fb}");
            let (sa, sb) = (b.extractv(lane), spline_noise(seeds[lane], x[lane]));
            assert!((sa - sb).abs() < tol, "single n {n} lane {lane}: {sa} vs {sb}");
            let want = fractal_ease_noise::<V4, _>(&ease, seeds[lane], 3, r[lane], x[lane]);
            assert_eq!(c.extractv(lane), want, "eased n {n} lane {lane}");
        }
    }
    let seeds8: [u64; 8] = core::array::from_fn(|i| i as u64 * 977);
    let mut frac32 = FractalNoise::<F8, 4>::new(Spline, &seeds8, F8::splat(0.5));
    for n in 0..300 {
        let x: [f32; 8] = core::array::from_fn(|lane| pos(n, lane) as f32);
        let y = frac32.tick(F8::from_slice(&x));
        for lane in 0..8 {
            // Fused vs unfused, as above, at f32 (eps 1.2e-7): 100 eps over weights < 2.
            let (ya, yb) = (y.extractv(lane), fractal_noise(seeds8[lane], 4, 0.5f32, x[lane]));
            assert!((ya - yb).abs() < 2.4e-5, "f32 n {n} lane {lane}: {ya} vs {yb}");
        }
    }
}

/// `Resample` against fundsp's tick (`resample.rs:281-302`) transcribed in f64 around a
/// generator that plays the table once (then zeros) or cycles it: `consumer` from 1,
/// `+= max(0, speed)`, then `spline(b[i - 1], b[i], b[i + 1], b[i + 2], frac)`. Speeds
/// are dyadic (including negative, clamped to 0), so both positions are exact and the
/// outputs agree to rounding of the identical spline (1e-15).
#[test]
fn resample_matches_fundsp() {
    use thermite_dsp::resample::Resample;
    let table = noise_input(97, 5);
    let speeds = [[0.25, 1.0, 1.375, 0.0], [2.5, -1.0, 0.125, 3.0]];
    for looping in [false, true] {
        let mut r = Resample::<V4>::new(&table, V4::ONE, looping);
        let mut consumer = [1.0f64; 4];
        let source = |k: usize| {
            if looping {
                table[k % table.len()]
            } else {
                table.get(k).copied().unwrap_or(0.0)
            }
        };
        for n in 0..400 {
            let s = speeds[(n / 37) % 2];
            let y = r.tick(V4::from_slice(&s));
            for lane in 0..4 {
                consumer[lane] += s[lane].max(0.0);
                let d = consumer[lane] - consumer[lane].floor();
                let i = consumer[lane].floor() as usize;
                let (y0, y1, y2, y3) = (source(i - 1), source(i), source(i + 1), source(i + 2));
                // fundsp's `spline` (`math.rs:360-366`).
                let want = y1
                    + d * 0.5 * (y2 - y0 + d * (2.0 * y0 - 5.0 * y1 + 4.0 * y2 - y3 + d * (3.0 * (y1 - y2) + y3 - y0)));
                assert!(
                    (y.extractv(lane) - want).abs() < 1e-15,
                    "looping {looping} n {n} lane {lane}: {} vs {want}",
                    y.extractv(lane)
                );
            }
        }
    }
}

/// Looping reads never reach an out-of-range gather. A speed above the table length
/// carries the position past one wrap, where every read is entry 0 and (at a zero
/// fraction) the output is exactly it. A NaN start is NaN throughout, and the other lanes
/// match a run without the bad ones, bit for bit.
#[test]
fn resample_bad_positions_stay_in_bounds() {
    use thermite_dsp::resample::Resample;
    let table = noise_input(97, 5);
    // Lane 0: tick k (from 1) leaves the index at 1 + 203 k (one wrap of 97 per tick), so
    // its lowest read, index - 1 >= 203, stays past the table after the one wrap the read
    // does.
    let speed = V4::from_slice(&[300.0, 0.5, 1.25, 0.25]);
    let mut r = Resample::<V4>::new(&table, V4::from_slice(&[1.0, f64::NAN, 1.0, 1.0]), true);
    let mut clean = Resample::<V4>::new(&table, V4::ONE, true);
    for n in 0..100 {
        let (y, c) = (r.tick(speed), clean.tick(speed));
        assert_eq!(y.extractv(0).to_bits(), table[0].to_bits(), "n {n}: speed past the length");
        assert!(y.extractv(1).is_nan(), "n {n}: NaN start gave {}", y.extractv(1));
        for lane in 2..4 {
            assert_eq!(y.extractv(lane).to_bits(), c.extractv(lane).to_bits(), "n {n} lane {lane}");
        }
    }
}

/// `Resynth` (fundsp `resynth.rs:339-373`): with a processor that scales each lane's
/// spectrum by `g_lane`, the output is `g_lane x[n - N]` once the four windows overlap
/// (`n >= 2N`): squared Hann windows at quarter offsets sum to 3/2, which fundsp's `z =
/// 2/3` cancels, and the transforms round-trip. Rounding only: 1e-12. The processor
/// runs once per lane every `N / 4` samples from sample `N` on.
#[cfg(feature = "realfft")]
#[test]
fn resynth_reconstructs_scaled_input() {
    use thermite_dsp::conv::RealFft;
    use thermite_dsp::spectral::{Resynth, SpectralWindow};
    let n = 64;
    let gains = [1.0, 0.5, -2.0, 0.0];
    let mut calls = Vec::new();
    {
        let processor = |w: &mut SpectralWindow<'_, f64>| {
            w.forward();
            for b in 0..w.bins() {
                w.output_re[b] *= gains[w.lane];
                w.output_im[b] *= gains[w.lane];
            }
            calls.push((w.lane, w.samples));
        };
        let mut node = Owned::new(Resynth::<V4, _, _>::new(RealFft::<f64>::new(n), processor));
        let x: Vec<[f64; 4]> = (0..1000)
            .map(|t| core::array::from_fn(|lane| noise_input(1, (t * 4 + lane) as u64)[0]))
            .collect();
        for t in 0..x.len() {
            let y = node.tick(V4::from_slice(&x[t]));
            if t >= 2 * n {
                for lane in 0..4 {
                    let want = gains[lane] * x[t - n][lane];
                    assert!(
                        (y.extractv(lane) - want).abs() < 1e-12,
                        "t {t} lane {lane}: {} vs {want}",
                        y.extractv(lane)
                    );
                }
            }
        }
    }
    let expected: Vec<(usize, u64)> = (0..)
        .map(|k| (n + k * n / 4) as u64)
        .take_while(|&s| s <= 1000)
        .flat_map(|s| (0..4).map(move |lane| (lane, s)))
        .collect();
    assert_eq!(calls, expected);
}

// ---- spectral tools, per-lane FIR, filter designs ----

/// `welch_psd` against its definition and Parseval: per Hann segment, `sum_k c_k |X_k|^2
/// / n = sum (w x)^2` (`c_k` = 1 at DC and Nyquist, 2 between), so `sum_k c_k psd_k / n`
/// equals the mean over segments of `sum (w x)^2 / sum w^2`, computed here directly in
/// the time domain. f64 sums of a few hundred terms: `1e-12` relative.
#[cfg(feature = "realfft")]
#[test]
fn welch_psd_parseval() {
    use thermite_dsp::conv::RealFft;
    use thermite_dsp::design::welch_psd;
    let n = 64;
    let x = noise_input(1000, 77);
    let mut psd = vec![0.0; n / 2 + 1];
    let segments = welch_psd(&x, &mut RealFft::<f64>::new(n), &mut psd);
    assert_eq!(segments, (1000 - n) / (n / 2) + 1);
    let w: Vec<f64> = (0..n)
        .map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / n as f64).cos())
        .collect();
    let w2: f64 = w.iter().map(|v| v * v).sum();
    let mut want = 0.0;
    for s in 0..segments {
        want += (0..n).map(|i| (w[i] * x[s * n / 2 + i]).powi(2)).sum::<f64>() / w2;
    }
    want /= segments as f64;
    let got: f64 = psd
        .iter()
        .enumerate()
        .map(|(k, p)| if k == 0 || k == n / 2 { *p } else { 2.0 * p })
        .sum::<f64>()
        / n as f64;
    assert!((got - want).abs() < 1e-12 * want, "{got} vs {want}");
}

/// `fir_from_psd` recovers a minimum-phase filter from its power response: for `g[t]
/// = a^t` (`t < 20`; zeros of `1 - a^20 z^-20` inside the unit circle) the power
/// response `|G|^2` on the transform grid gives back `g` (the fade covers taps 48..64,
/// where `g` is zero). The cepstrum decays like `a^t`, so with 1024 points its aliasing
/// is far below f64 rounding: `1e-9`.
#[cfg(feature = "realfft")]
#[test]
fn fir_from_psd_recovers_minimum_phase() {
    use thermite_dsp::conv::{FftBackend, RealFft};
    use thermite_dsp::design::fir_from_psd;
    let (n, a) = (1024, 0.6f64);
    let mut fft = RealFft::<f64>::new(n);
    let mut g = vec![0.0; n];
    for t in 0..20 {
        g[t] = a.powi(t as i32);
    }
    let (mut re, mut im) = (vec![0.0; n / 2 + 1], vec![0.0; n / 2 + 1]);
    fft.forward(&g, &mut re, &mut im);
    let psd: Vec<f64> = re.iter().zip(&im).map(|(r, i)| r * r + i * i).collect();
    let mut h = vec![0.0; 64];
    fir_from_psd(&mut fft, &psd, &mut h);
    for t in 0..64 {
        assert!((h[t] - g[t]).abs() < 1e-9, "tap {t}: {} vs {}", h[t], g[t]);
    }
}

/// `LaneFir` against the direct f64 convolution `y_lane[t] = sum_k h_lane[k] x_lane[t -
/// k]`, a different filter (and length) per lane, across the history wrap. Sums of 13
/// products of values below 1: `1e-12`.
#[test]
fn lane_fir_matches_convolution() {
    use thermite_dsp::filter::LaneFir;
    use thermite_dsp::node::SliceNode;
    let len = 13;
    let mut fir = LaneFir::new(len);
    let mut buf = vec![0.0; <LaneFir as SliceNode<V4>>::buffer_len(&fir)];
    let taps: Vec<Vec<f64>> = (0..4).map(|lane| noise_input(len - lane, 90 + lane as u64)).collect();
    for (lane, t) in taps.iter().enumerate() {
        fir.set_taps::<V4>(&mut buf, lane, t);
    }
    let x: Vec<Vec<f64>> = (0..4).map(|lane| noise_input(60, 95 + lane as u64)).collect();
    for t in 0..60 {
        let input = V4::from_slice(&[x[0][t], x[1][t], x[2][t], x[3][t]]);
        let y = fir.tick_p::<thermite::math::policy::DefaultPolicy>(&mut buf, input);
        for lane in 0..4 {
            let want: f64 = (0..taps[lane].len())
                .filter(|&k| k <= t)
                .map(|k| taps[lane][k] * x[lane][t - k])
                .sum();
            let got = y.extractv(lane);
            assert!((got - want).abs() < 1e-12, "t {t} lane {lane}: {got} vs {want}");
        }
    }
}

/// Reset clears signal state, not design: after running noise through filters whose
/// taps live in the buffer, the wrappers' `reset` (`Owned`, `Borrowed`, `OwnedBlock`)
/// must leave a filter whose impulse response is exactly its taps. An impulse times
/// each tap plus zeros is exact, so any stale history or lost tap shows as a mismatch.
#[test]
fn reset_keeps_taps_and_clears_history() {
    use thermite_dsp::conv::DirectFir;
    use thermite_dsp::filter::LaneFir;
    use thermite_dsp::node::{Borrowed, Node, Owned, OwnedBlock, SliceNode};
    let len = 9;
    let taps: Vec<Vec<f64>> = (0..4).map(|lane| noise_input(len, 200 + lane as u64)).collect();
    let noise: Vec<Vec<f64>> = (0..4).map(|lane| noise_input(25, 210 + lane as u64)).collect();
    let run_noise = |node: &mut dyn FnMut(V4) -> V4| {
        for t in 0..25 {
            node(V4::from_slice(&[noise[0][t], noise[1][t], noise[2][t], noise[3][t]]));
        }
    };
    let check = |node: &mut dyn FnMut(V4) -> V4, what: &str| {
        for t in 0..len + 3 {
            let y = node(if t == 0 { V4::ONE } else { V4::ZERO });
            for lane in 0..4 {
                let want = if t < len { taps[lane][t] } else { 0.0 };
                assert_eq!(y.extractv(lane), want, "{what}: t {t} lane {lane}");
            }
        }
    };

    let mut owned = Owned::<V4, _>::new(LaneFir::new(len));
    {
        let (fir, buf) = owned.parts();
        for (lane, t) in taps.iter().enumerate() {
            fir.set_taps::<V4>(buf, lane, t);
        }
    }
    run_noise(&mut |x| owned.tick(x));
    owned.reset();
    check(&mut |x| owned.tick(x), "Owned<LaneFir>");

    // The unchecked tick: the same impulse responses, after the same noise and reset.
    owned.reset();
    // SAFETY: the buffer was sized by `new` for the node it still holds.
    run_noise(&mut |x| unsafe { owned.tick_unchecked_p::<thermite_dsp::policy::DefaultDspPolicy>(x) });
    owned.reset();
    check(
        &mut |x| unsafe { owned.tick_unchecked_p::<thermite_dsp::policy::DefaultDspPolicy>(x) },
        "Owned<LaneFir> unchecked",
    );

    let fir = LaneFir::new(len);
    let mut mem = vec![0.0; <LaneFir as SliceNode<V4>>::buffer_len(&fir)];
    for (lane, t) in taps.iter().enumerate() {
        fir.set_taps::<V4>(&mut mem, lane, t);
    }
    let mut borrowed = Borrowed::<V4, _>::new(fir, &mut mem);
    run_noise(&mut |x| borrowed.tick(x));
    borrowed.reset();
    check(&mut |x| borrowed.tick(x), "Borrowed<LaneFir>");

    // DirectFir (block node, one output): taps `taps[0]`, one block of latency.
    let block = 8;
    let mut direct = OwnedBlock::<V4, _>::new(DirectFir::<V4>::new(len, 1, block));
    {
        let (fir, buf) = direct.parts();
        fir.set_taps(buf, 0, &taps[0]);
    }
    let mut y = vec![0.0; 4 * block];
    direct.process(&noise[1][..20], &mut y[..20]);
    direct.reset();
    let mut x = vec![0.0; 4 * block];
    x[0] = 1.0;
    direct.process(&x, &mut y);
    let lat = direct.latency();
    for t in 0..4 * block - lat {
        let want = if t < len { taps[0][t] } else { 0.0 };
        assert_eq!(y[lat + t], want, "OwnedBlock<DirectFir>: t {t}");
    }
}

/// `iir::butterworth` against the bilinear Butterworth power response `1 / (1 + (tan(pi f /
/// rate) / tan(pi fc / rate))^(2 N))` (the ratio inverted for highpass), the cascade's
/// response evaluated by its sections, orders 1-5. `1e-12`.
#[test]
fn butterworth_power_response() {
    use thermite_dsp::filter::FrequencyResponse;
    use thermite_dsp::iir::{Band, butterworth};
    type S = Vector<f64>;
    let (rate, fc) = (48_000.0f64, 1000.0f64);
    let k = (std::f64::consts::PI * fc / rate).tan();
    for order in 1..=5 {
        for low in [true, false] {
            let band = if low { Band::Lowpass(S::splat(fc)) } else { Band::Highpass(S::splat(fc)) };
            let d = butterworth(order, band, S::splat(rate));
            for f in [50.0, 700.0, 1000.0, 3000.0, 20_000.0] {
                let w = 2.0 * std::f64::consts::PI * f / rate;
                let h = d.response(S::splat(w));
                let h2 = h.re.extract::<0>().powi(2) + h.im.extract::<0>().powi(2);
                let r = (std::f64::consts::PI * f / rate).tan() / k;
                let ratio = if low { r } else { 1.0 / r };
                let want = 1.0 / (1.0 + ratio.powi(2 * order as i32));
                assert!((h2 - want).abs() < 1e-12, "order {order} low {low} {f} Hz: {h2} vs {want}");
            }
        }
    }
}

/// `filtfilt` is zero phase with power response `|H|^2`: an impulse in the middle of
/// a long buffer comes out symmetric about it (the autocorrelation of the impulse
/// response), and a sine far from the ends comes out scaled by `|H(f)|^2` with no
/// shift. Order 4 lowpass at 0.05 of the rate: its slowest pole decays by far more
/// than 1e-12 over the 2000 samples to either end, so `1e-12` holds.
#[test]
fn filtfilt_zero_phase() {
    use thermite_dsp::filter::filtfilt;
    use thermite_dsp::iir::{Band, butterworth};
    type S = Vector<f64>;
    let (rate, fc) = (1.0f64, 0.05f64);
    let f4 = butterworth(4, Band::Lowpass(S::splat(fc)), S::splat(rate)).filter();
    let n = 4001;
    let mut y = vec![S::ZERO; n];
    y[n / 2] = S::ONE;
    filtfilt(&f4, &mut y, 12);
    let y: Vec<f64> = y.iter().map(|v| v.extract::<0>()).collect();
    for k in 1..500 {
        assert!((y[n / 2 + k] - y[n / 2 - k]).abs() < 1e-12, "lag {k}: {} vs {}", y[n / 2 + k], y[n / 2 - k]);
    }
    let f = 0.04;
    let x: Vec<f64> = (0..n).map(|t| (2.0 * std::f64::consts::PI * f * t as f64).sin()).collect();
    let mut y: Vec<S> = x.iter().map(|&v| S::splat(v)).collect();
    filtfilt(&f4, &mut y, 12);
    let r = (std::f64::consts::PI * f).tan() / (std::f64::consts::PI * fc).tan();
    let h2 = 1.0 / (1.0 + r.powi(8));
    for t in 1800..2200 {
        let yt = y[t].extract::<0>();
        assert!((yt - h2 * x[t]).abs() < 1e-12, "t {t}: {yt} vs {}", h2 * x[t]);
    }
}

/// `SvfSweep` is an `Svf` whose coefficients are redesigned every `refresh` samples
/// from the cutoff `c0 + t step` reached at that sample (`step = (target - c0) /
/// frames`): replaying that schedule on a plain `Svf` gives the same output bit for
/// bit, and the cutoff lands exactly on the target.
#[test]
fn svf_sweep_matches_scheduled_svf() {
    use thermite_dsp::filter::{Svf, SvfCoefs, SvfMode, SvfSweep};
    let (rate, q, refresh, frames) = (V4::splat(48_000.0), V4::splat(0.9), 16usize, 100usize);
    let (c0, target) = (
        V4::from_slice(&[200.0, 800.0, 3000.0, 9000.0]),
        V4::from_slice(&[2000.0, 400.0, 3000.0, 15000.0]),
    );
    let mut sweep = SvfSweep::new(SvfMode::Lowpass, rate, c0, q, refresh);
    let mut plain = Svf::new(SvfCoefs::<V4>::lowpass_v(rate, c0, q));
    sweep.sweep(target, frames);
    let step = (target - c0) / V4::splat(frames as f64);
    let x = noise_input(frames + 20, 123);
    let mut cutoff = c0;
    for (t, &v) in x.iter().enumerate() {
        if t % refresh == 0 {
            plain.coefs = SvfCoefs::lowpass_v(rate, cutoff, q);
        }
        if t + 1 < frames {
            cutoff = step.mul_adde(V4::splat((t + 1) as f64), c0);
        } else {
            cutoff = target;
        }
        let (a, b) = (sweep.tick(V4::splat(v)), plain.tick(V4::splat(v)));
        for lane in 0..4 {
            assert_eq!(a.extractv(lane), b.extractv(lane), "t {t} lane {lane}");
        }
    }
    for lane in 0..4 {
        assert_eq!(sweep.cutoff().extractv(lane), target.extractv(lane), "lane {lane}");
    }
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
fn reset_restores_table_readers() {
    use thermite_dsp::resample::Resample;
    let table = noise_input(97, 5);
    let start = V4::from_slice(&[0.0, 3.5, 10.25, 50.0]);
    check_reset(&mut Resample::<V4>::new(&table, start, true), 0.5, 0.6, "Resample");
    check_reset(
        &mut TablePlayer::<V4>::new(&table, start, V4::splat(0.7), true),
        1.0,
        0.0,
        "TablePlayer",
    );
}

/// Windows and the linear ramp.
mod windows_and_ramps {
    use super::*;
    use thermite_dsp::follow::LinearRamp;
    use thermite_dsp::window::{Window, fill, window};

    #[test]
    fn windows_match_their_definitions() {
        use std::f64::consts::TAU;
        let sums: [(Window, &[f64]); 6] = [
            (Window::Hann, &[0.5, 0.5]),
            (Window::Hamming, &[0.54, 0.46]),
            (Window::Blackman, &[0.42, 0.5, 0.08]),
            (Window::BlackmanHarris, &[0.35875, 0.48829, 0.14128, 0.01168]),
            (Window::Nuttall, &[0.355768, 0.487396, 0.144232, 0.012604]),
            (Window::FlatTop, &[0.21557895, 0.41663158, 0.277263158, 0.083578947, 0.006947368]),
        ];
        for (w, a) in sums {
            for i in 0..=64 {
                let t = i as f64 / 64.0;
                let want: f64 = a
                    .iter()
                    .enumerate()
                    .map(|(k, &ak)| if k % 2 == 0 { ak } else { -ak } * (TAU * k as f64 * t).cos())
                    .sum();
                assert!((window(w, V4::splat(t)).extractv(0) - want).abs() < 1e-14, "{w:?} at {t}");
            }
        }
        assert_eq!(window(Window::Triangle, V4::splat(0.25)).extractv(0), 0.5);
        // Symmetric tables include both zero ends, and periodic ones repeat with period N.
        let mut sym = [0.0; 9];
        fill::<V4>(Window::Hann, &mut sym, false);
        assert!(sym[0].abs() < 1e-15 && sym[8].abs() < 1e-15 && (sym[4] - 1.0).abs() < 1e-15);
        let mut per = [0.0; 8];
        fill::<V4>(Window::Hann, &mut per, true);
        for n in 0..8 {
            assert!((per[n] - (0.5 - 0.5 * (TAU * n as f64 / 8.0).cos())).abs() < 1e-15);
        }
    }

    #[test]
    fn linear_ramp_lands_exactly() {
        let mut r = LinearRamp::new(V4::splat(0.1));
        r.set_target(V4::from_slice(&[0.7, -3.0, 0.1, 1e6]), 7);
        for n in 1..=10 {
            let v = r.tick(V4::ZERO);
            for q in 0..4 {
                let target = [0.7, -3.0, 0.1, 1e6][q];
                let want = if n >= 7 { target } else { 0.1 + (target - 0.1) * n as f64 / 7.0 };
                assert!((v.extractv(q) - want).abs() < 1e-9 * want.abs().max(1.0));
                if n >= 7 {
                    assert_eq!(v.extractv(q), target);
                }
            }
        }
        r.set_target(V4::splat(2.0), 4);
        assert_eq!(r.crossfade(V4::ZERO, V4::splat(10.0)).extractv(0), r.value().extractv(0) * 10.0);
    }
}

/// The quadrature oscillator.
mod oscillators_extra {
    use super::*;
    use std::f64::consts::TAU;
    use thermite_dsp::oscillator::Quadrature;

    #[test]
    fn quadrature_tracks_sin_cos() {
        let hz = V4::from_slice(&[1.0, 440.0, 7919.0, 23000.0]);
        let mut q = Quadrature::new(V4::splat(FS), hz, V4::splat(0.125));
        for n in 0..200_000 {
            let (c, s) = q.tick_iq();
            if n % 997 == 0 {
                for lane in 0..4 {
                    let w = TAU * (0.125 + n as f64 * hz.extractv(lane) / FS);
                    let (cc, ss) = (c.extractv(lane), s.extractv(lane));
                    assert!((cc - w.cos()).abs() < 1e-8 && (ss - w.sin()).abs() < 1e-8, "n {n} lane {lane}");
                    assert!((cc * cc + ss * ss - 1.0).abs() < 1e-14);
                }
            }
        }
    }
}

/// The Hilbert transformer and frequency shifter.
mod hilbert {
    use super::*;
    use std::f64::consts::TAU;
    use thermite_dsp::hilbert::{FrequencyShifter, Hilbert};

    #[test]
    fn hilbert_quadrature_and_frequency_shift() {
        for &f in &[300.0, 2000.0, 9000.0] {
            let mut h = Hilbert::<V4>::new();
            for n in 0..20000 {
                let x = (TAU * f * n as f64 / FS).cos();
                let (i, q) = h.tick::<thermite_dsp::policy::DefaultDspPolicy>(V4::splat(x));
                if n > 5000 {
                    // Envelope of i + jq within the 0.7 degree phase error's ripple.
                    let r = i.extractv(0).hypot(q.extractv(0));
                    assert!((r - 1.0).abs() < 7e-3, "f {f} n {n}: {r}");
                }
            }
        }
        // A 1 kHz sine shifted up by 300 Hz: energy at 1.3 kHz, the 0.7 kHz image 40 dB down.
        let mut s = FrequencyShifter::<V4>::new(V4::splat(FS), V4::splat(300.0));
        let n_total = 48000;
        let (mut up, mut image) = ((0.0f64, 0.0f64), (0.0f64, 0.0f64));
        for n in 0..n_total {
            let y = s.tick(V4::splat((TAU * 1000.0 * n as f64 / FS).sin())).extractv(0);
            if n >= 4000 {
                let t = n as f64 / FS;
                up.0 += y * (TAU * 1300.0 * t).cos();
                up.1 += y * (TAU * 1300.0 * t).sin();
                image.0 += y * (TAU * 700.0 * t).cos();
                image.1 += y * (TAU * 700.0 * t).sin();
            }
        }
        let ratio = (image.0.hypot(image.1) / up.0.hypot(up.1)).log10() * 20.0;
        assert!(ratio < -40.0, "image at {ratio} dB");
    }
}

/// Noise moments over `n` samples per lane, within 5 standard errors: the mean's error is
/// `sigma / sqrt(n)`, the mean square's `sqrt(Var(x^2) / n)` with `Var(x^2) = E x^4 -
/// (E x^2)^2`: uniform on [-1, 1) has `E x^2 = 1/3`, `E x^4 = 1/5`. Box-Muller normals
/// `1` and `3`, the Irwin-Hall approximation `1` and `3 - 0.3` (excess kurtosis -0.3,
/// thermite-rng's `normal_fast` docs), and it never exceeds `2 sqrt 3`.
#[test]
fn noise_moments() {
    use thermite_dsp::noise::{GaussFastNoise, GaussNoise, WhiteNoise};
    let n = 1 << 16;
    let nf = n as f64;
    let check = |name: &str, mut tick: Box<dyn FnMut() -> V4>, ex2: f64, ex4: f64, bound: f64| {
        let (mut sum, mut sq, mut peak) = (V4::splat(0.0), V4::splat(0.0), 0.0f64);
        for _ in 0..n {
            let x = tick();
            sum += x;
            sq += x * x;
            for lane in 0..4 {
                peak = peak.max(x.extractv(lane).abs());
            }
        }
        for lane in 0..4 {
            let (mean, ms) = (sum.extractv(lane) / nf, sq.extractv(lane) / nf);
            assert!(mean.abs() <= 5.0 * (ex2 / nf).sqrt(), "{name} lane {lane} mean {mean}");
            assert!(
                (ms - ex2).abs() <= 5.0 * ((ex4 - ex2 * ex2) / nf).sqrt(),
                "{name} lane {lane} mean square {ms}"
            );
        }
        assert!(peak <= bound, "{name} peak {peak}");
    };
    let mut w = WhiteNoise::<V4>::seeded(3);
    check(
        "white",
        Box::new(move || w.tick(V4::splat(0.0))),
        1.0 / 3.0,
        1.0 / 5.0,
        1.0,
    );
    let mut g = GaussNoise::<V4>::seeded(4);
    check(
        "gauss",
        Box::new(move || g.tick(V4::splat(0.0))),
        1.0,
        3.0,
        f64::INFINITY,
    );
    let mut f = GaussFastNoise::<V4>::seeded(5);
    check(
        "gauss fast",
        Box::new(move || f.tick(V4::splat(0.0))),
        1.0,
        2.7,
        2.0 * 3f64.sqrt() + 1e-9,
    );
}

/// Seeding lane `i` from `seed + i` makes a lane's noise the same at any vector width:
/// lanes 0..4 of an f64x8 source equal an f64x4 source's.
#[test]
fn noise_is_width_invariant() {
    use thermite_dsp::noise::{GaussNoise, WhiteNoise};
    type D8 = thermite::backend::scalar::f64x8;
    let (mut w4, mut w8) = (WhiteNoise::<V4>::seeded(9), WhiteNoise::<D8>::seeded(9));
    let (mut g4, mut g8) = (GaussNoise::<V4>::seeded(9), GaussNoise::<D8>::seeded(9));
    for t in 0..1000 {
        let (a, b) = (w4.tick(V4::splat(0.0)), w8.tick(D8::splat(0.0)));
        let (c, d) = (g4.tick(V4::splat(0.0)), g8.tick(D8::splat(0.0)));
        for lane in 0..4 {
            assert_eq!(a.extractv(lane), b.extractv(lane), "white t {t} lane {lane}");
            assert_eq!(c.extractv(lane), d.extractv(lane), "gauss t {t} lane {lane}");
        }
    }
}

/// First-order recurrences with time in lanes (`thermite_dsp::scan`), against the same
/// recurrence run sample by sample in double-double on the same (rounded) coefficients.
/// The ladder reorders the arithmetic, so its error is bounded by a small multiple of the
/// best serial form's own error in the element type, plus a few ulps of the signal scale.
mod scan {
    use super::noise_input;
    use thermite::prelude::*;
    use thermite_compensated::Compensated;
    use thermite_dsp::scan::{AffineScan, prefix_sum_carry, scan_affine};

    type D = Compensated<Vector<f64>>;

    fn dd(v: f64) -> D {
        D::new(Vector::splat(v))
    }

    fn val(v: D) -> f64 {
        v.value().extract::<0>()
    }

    /// Leaky integrators `x += c (u - x)`, i.e. `d = a - 1 = -c`, `b = c u`, from a nonzero
    /// state, in place over several blocks.
    fn leaky<W: FloatVector<Element = E>, E: FloatElement + Into<f64>>(eps: f64, from: fn(f64) -> E) {
        let n = 64 * W::LANES;
        let u = noise_input(n, 11);
        let mut worst = 0.0f64;
        for &c in &[1e-6, 1e-4, 1e-2, 0.3, 1.0, 1.7] {
            let d = from(-c);
            let cc = from(c);
            let b: Vec<E> = u.iter().map(|&v| cc * from(v)).collect();
            let start = from(0.625);

            // Exact recurrence on the rounded d and b, and the best serial form in E.
            let (mut xe, mut xs) = (dd(start.into()), start);
            let dd_d = dd(d.into());
            let (mut want, mut serial) = (Vec::with_capacity(n), Vec::with_capacity(n));
            for &bt in &b {
                xe = xe + (dd_d * xe + dd(bt.into()));
                xs = xs + d.mul_add(xs, bt);
                want.push(val(xe));
                serial.push(xs.into());
            }
            let scale = want.iter().chain(u.iter()).fold(0.0f64, |m, v| m.max(v.abs()));
            let serial_err = serial.iter().zip(&want).map(|(s, w): (&f64, &f64)| (s - w).abs()).fold(0.0, f64::max);

            let s = AffineScan::<W>::new(d);
            let mut buf = b.clone();
            let mut carry = start;
            s.process(&mut buf, &mut carry);
            let err = buf.iter().zip(&want).map(|(&g, &w)| (g.into() - w).abs()).fold(0.0, f64::max);
            let bound = 4.0 * serial_err + 16.0 * eps * scale;
            worst = worst.max(err / bound);
            assert!(err <= bound, "{} lanes c {c}: scan {err:e} vs serial {serial_err:e}", W::LANES);
            assert_eq!(carry.into(), buf[n - 1].into(), "carry is the last state");
        }
        println!("{} lanes: worst error / bound {worst:.3}", W::LANES);
    }

    #[test]
    fn leaky_integrators() {
        leaky::<thermite::backend::scalar::f64x4, f64>(f64::EPSILON, |v| v);
        leaky::<thermite::backend::scalar::f32x4, f32>(f32::EPSILON as f64, |v| v as f32);
        leaky::<thermite::backend::scalar::f32x8, f32>(f32::EPSILON as f64, |v| v as f32);
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            leaky::<thermite::backend::x86_v3::f32x8, f32>(f32::EPSILON as f64, |v| v as f32);
            leaky::<thermite::backend::x86_v3::f64x4, f64>(f64::EPSILON, |v| v);
            leaky::<thermite::backend::x86_v2::f32x4, f32>(f32::EPSILON as f64, |v| v as f32);
        }
    }

    /// Time-varying coefficients: per-sample `a_t` in (0.5, 1.5) and `b_t`, block by block with
    /// the carry, against the double-double recurrence on the same values.
    fn varying<W: FloatVector<Element = E>, E: FloatElement + Into<f64>>(eps: f64, from: fn(f64) -> E) {
        let n = 32 * W::LANES;
        let (ua, ub) = (noise_input(n, 5), noise_input(n, 6));
        let a: Vec<E> = ua.iter().map(|&v| from(1.0 + 0.5 * v.clamp(-0.98, 0.98))).collect();
        let b: Vec<E> = ub.iter().map(|&v| from(v)).collect();
        let mut xe = dd(0.25);
        let mut want = Vec::with_capacity(n);
        let mut xs = from(0.25);
        let mut serial_err = 0.0f64;
        for t in 0..n {
            xe = dd(a[t].into()) * xe + dd(b[t].into());
            xs = a[t].mul_add(xs, b[t]);
            want.push(val(xe));
            serial_err = serial_err.max((xs.into() - val(xe)).abs());
        }
        let scale = want.iter().fold(1.0f64, |m, v| m.max(v.abs()));
        let mut carry = from(0.25);
        let mut err = 0.0f64;
        for blk in 0..n / W::LANES {
            let r = blk * W::LANES..(blk + 1) * W::LANES;
            let (pa, pb) = scan_affine(W::from_slice(&a[r.clone()]), W::from_slice(&b[r.clone()]));
            let x = pb + pa * W::splat(carry);
            for (l, t) in r.enumerate() {
                err = err.max((x.extractv(l).into() - want[t]).abs());
            }
            carry = x.extractv(W::LANES - 1);
        }
        let bound = 4.0 * serial_err + 16.0 * eps * scale;
        assert!(err <= bound, "{} lanes: scan {err:e} vs serial {serial_err:e}", W::LANES);
    }

    #[test]
    fn time_varying_pairs() {
        varying::<thermite::backend::scalar::f64x4, f64>(f64::EPSILON, |v| v);
        varying::<thermite::backend::scalar::f32x8, f32>(f32::EPSILON as f64, |v| v as f32);
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            varying::<thermite::backend::x86_v3::f32x8, f32>(f32::EPSILON as f64, |v| v as f32);
            varying::<thermite::backend::x86_v3::f64x4, f64>(f64::EPSILON, |v| v);
        }
    }

    /// Integer running sums wrap exactly like a sample-by-sample wrapping accumulator.
    #[test]
    fn integer_prefix_sums_wrap() {
        fn run<W: NumericVector<Element = i32>>() {
            let n = 16 * W::LANES;
            let v: Vec<i32> = noise_input(n, 9).iter().map(|&x| (x * 2.0e9) as i32).collect();
            let mut acc = i32::MAX - 5;
            let mut carry = acc;
            for blk in 0..n / W::LANES {
                let r = blk * W::LANES..(blk + 1) * W::LANES;
                let s = prefix_sum_carry(W::from_slice(&v[r.clone()]), carry);
                for (l, t) in r.enumerate() {
                    acc = acc.wrapping_add(v[t]);
                    assert_eq!(s.extractv(l), acc, "{} lanes sample {t}", W::LANES);
                }
                carry = s.extractv(W::LANES - 1);
            }
        }
        run::<thermite::backend::scalar::i32x4>();
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        run::<thermite::backend::x86_v3::i32x8>();
    }
}

/// Linear prediction (`thermite_dsp::lpc`).
mod lpc {
    use super::noise_input;
    use thermite_dsp::lpc::{autocorrelation, levinson, lpc};

    /// AR(1) and AR(2) processes have closed-form autocorrelations (`rho_k = phi rho_(k-1)`,
    /// `rho_1 = phi_1 / (1 - phi_2)`, `rho_k = phi_1 rho_(k-1) + phi_2 rho_(k-2)`). Levinson at
    /// any order above the model's recovers the model exactly: `a = -phi`, zero beyond, and
    /// the error `1 - sum phi_q rho_q`.
    #[test]
    fn levinson_recovers_ar_models() {
        for &rho in &[0.9f64, -0.5, 0.2] {
            let r: Vec<f64> = (0..=6).map(|k| rho.powi(k)).collect();
            // The rounded lags are an AR(1) only to a few ulps. Levinson amplifies that by
            // about the condition number 1 / (1 - rho^2) of the Toeplitz matrix.
            let tol = 16.0 * f64::EPSILON / (1.0 - rho * rho);
            let p = levinson::<f64, 6>(&r);
            assert!((p.a[0] + rho).abs() < tol && (p.reflection[0] + rho).abs() < tol, "AR(1) {rho}");
            for q in 1..6 {
                assert!(p.a[q].abs() < tol && p.reflection[q].abs() < tol, "AR(1) {rho} a_{q} = {}, k = {}", p.a[q], p.reflection[q]);
            }
            assert!((p.error - (1.0 - rho * rho)).abs() < tol, "AR(1) {rho} error");
        }
        for &(p1, p2) in &[(1.5, -0.7), (0.3, 0.4), (-0.9, -0.2)] {
            let mut r = vec![1.0, p1 / (1.0 - p2)];
            for k in 2..=8 {
                r.push(p1 * r[k - 1] + p2 * r[k - 2]);
            }
            let p = levinson::<f64, 8>(&r);
            assert!((p.a[0] + p1).abs() < 1e-13 && (p.a[1] + p2).abs() < 1e-13, "AR(2) {p1} {p2}: {:?}", p.a);
            for q in 2..8 {
                assert!(p.a[q].abs() < 1e-13, "AR(2) {p1} {p2} a_{q} = {}", p.a[q]);
            }
            assert!((p.reflection[1] + p2).abs() < 1e-13, "AR(2) k_2 = -phi_2");
            let want = 1.0 - p1 * r[1] - p2 * r[2];
            assert!((p.error - want).abs() < 1e-13, "AR(2) error {} vs {want}", p.error);
        }
    }

    /// Levinson-Durbin equals a direct solve of the Toeplitz normal equations
    /// `sum_j a_j r_|i-j| = -r_i` (Gaussian elimination, f64) on a sampled AR(2) signal.
    #[test]
    fn lpc_matches_normal_equations() {
        let e = noise_input(4000, 71);
        let mut x = vec![0.0f64; 4000];
        for n in 2..x.len() {
            x[n] = 1.5 * x[n - 1] - 0.7 * x[n - 2] + e[n];
        }
        let a = lpc::<f64, 6>(&x).a;
        let mut r = [0.0; 7];
        autocorrelation(&x, &mut r);
        let mut m: Vec<Vec<f64>> = (0..6)
            .map(|i| {
                (0..6)
                    .map(|j| r[(i as i64 - j as i64).unsigned_abs() as usize])
                    .chain([-r[i + 1]])
                    .collect()
            })
            .collect();
        for col in 0..6 {
            let pivot = m[col][col];
            for row in col + 1..6 {
                let f = m[row][col] / pivot;
                for k in col..7 {
                    m[row][k] -= f * m[col][k];
                }
            }
        }
        let mut sol = [0.0; 6];
        for row in (0..6).rev() {
            sol[row] = (m[row][6] - (row + 1..6).map(|k| m[row][k] * sol[k]).sum::<f64>()) / m[row][row];
        }
        for q in 0..6 {
            assert!((a[q] - sol[q]).abs() < 1e-9, "a_{q}: {} vs {}", a[q], sol[q]);
        }
    }

    /// Silence gives the zero predictor with zero error.
    #[test]
    fn silence() {
        let p = lpc::<f32, 4>(&[0.0; 64]);
        assert_eq!((p.a, p.reflection, p.error), ([0.0; 4], [0.0; 4], 0.0));
    }
}

mod fractional_delay {
    use thermite::prelude::*;
    use thermite_dsp::delay::{FarrowCoefs, TapFarrow, TapLagrange, TapLinear, Thiran, lagrange, thiran};
    use thermite_dsp::node::{Node, Owned, Settle};

    type S = Vector<f64>;
    type V4 = thermite::backend::scalar::f64x4;

    fn x(v: S) -> f64 {
        v.extract::<0>()
    }

    /// `prod_{k != n} (d - k) / (n - k)`, term by term.
    fn lagrange_direct(d: f64, taps: usize) -> Vec<f64> {
        (0..taps)
            .map(|n| (0..taps).filter(|&k| k != n).map(|k| (d - k as f64) / (n as f64 - k as f64)).product())
            .collect()
    }

    fn lagrange_n<const T: usize>(d: f64) -> Vec<f64> {
        lagrange::<S, T>(S::splat(d)).iter().map(|&v| x(v)).collect()
    }

    #[test]
    fn lagrange_taps() {
        // Laakso et al. 1996: N = 3, D = 1.5 is [-1/16, 9/16, 9/16, -1/16], and N = 1 is
        // [1 - D, D].
        assert_eq!(lagrange_n::<4>(1.5), vec![-1.0 / 16.0, 9.0 / 16.0, 9.0 / 16.0, -1.0 / 16.0]);
        assert_eq!(lagrange_n::<2>(0.3), vec![0.7, 0.3]);
        let mut worst = 0.0f64;
        for d in [0.0, 0.25, 0.5, 1.0, 1.37, 2.5, 3.0, 3.9] {
            for (got, taps) in [
                (lagrange_n::<3>(d), 3),
                (lagrange_n::<4>(d), 4),
                (lagrange_n::<6>(d), 6),
                (lagrange_n::<8>(d), 8),
            ] {
                let want = lagrange_direct(d, taps);
                for (g, w) in got.iter().zip(&want) {
                    worst = worst.max((g - w).abs());
                }
                assert!((got.iter().sum::<f64>() - 1.0).abs() < 1e-13);
                if d.fract() == 0.0 && (d as usize) < taps {
                    for (n, g) in got.iter().enumerate() {
                        assert_eq!(*g, if n == d as usize { 1.0 } else { 0.0 }, "{d} {taps} {n}");
                    }
                }
            }
        }
        println!("lagrange worst {worst:.2e}");
        assert!(worst < 1e-13, "{worst}");
    }

    /// Per-lane moving delays through `TapLagrange<TAPS>` against the direct formula on
    /// a scalar ring, at lane counts on both sides of `TAPS` (the ring reads by one load
    /// and a transpose when `LANES >= TAPS`, sample by sample otherwise).
    fn lagrange_tap_at<V, const TAPS: usize>()
    where
        V: FloatVectorWithBits<Element = f64>,
        <V::Bits as GenericVector>::Element: num_traits::NumCast,
    {
        let (l, max) = (V::LANES, 40usize);
        let delay = |t: usize, lane: usize| 0.2 + lane as f64 * 4.1 + 6.0 * (1.0 + (t as f64 * 0.017 + lane as f64).sin());
        let mut tap = Owned::<V, _>::new(TapLagrange::<V, TAPS>::new(max));
        let len = 128usize;
        let mask = len - 1;
        let (mut ring, mut i) = (vec![vec![0.0f64; l]; len], 0usize);
        let centre = (TAPS - 1) as f64 / 2.0;
        let mut worst = 0.0f64;
        for t in 0..1500 {
            let dl: Vec<f64> = (0..l).map(|lane| delay(t, lane)).collect();
            tap.node.delay = V::from_slice(&dl);
            let xin: Vec<f64> = (0..l).map(|lane| ((t * 7 + lane * 13) % 17) as f64 / 17.0 - 0.5).collect();
            let y = tap.tick(V::from_slice(&xin));
            for lane in 0..l {
                ring[i][lane] = xin[lane];
                let d = delay(t, lane).clamp(centre - 0.5, max as f64);
                let skip = (d - centre + 0.5).floor();
                let h = lagrange_direct(d - skip, TAPS);
                let want: f64 = (0..TAPS).map(|n| h[n] * ring[i.wrapping_sub(skip as usize + n) & mask][lane]).sum();
                worst = worst.max((y.extractv(lane) - want).abs());
            }
            i = (i + 1) & mask;
        }
        assert!(worst < 1e-13, "{} lanes {TAPS} taps: {worst}", l);
    }

    #[test]
    fn lagrange_tap_matches_the_direct_formula() {
        lagrange_tap_at::<S, 4>();
        lagrange_tap_at::<thermite::backend::scalar::f64x2, 5>();
        lagrange_tap_at::<V4, 4>();
        lagrange_tap_at::<V4, 8>();
        lagrange_tap_at::<thermite::backend::scalar::f64x8, 6>();
        lagrange_tap_at::<thermite::backend::scalar::f64x8, 2>();
    }

    #[test]
    fn two_tap_lagrange_is_linear_interpolation() {
        let mut lin = Owned::<V4, _>::new(TapLinear::<V4>::new(30));
        let mut lag = Owned::<V4, _>::new(TapLagrange::<V4, 2>::new(30));
        for t in 0..600 {
            let d = V4::from_slice(&[0.0, 1.5, 7.25 + (t as f64 * 0.01).sin(), 29.9]);
            (lin.node.delay, lag.node.delay) = (d, d);
            let xin = V4::splat((t as f64 * 0.3).sin());
            let (a, b) = (lin.tick(xin), lag.tick(xin));
            for lane in 0..4 {
                assert!((a.extractv(lane) - b.extractv(lane)).abs() < 1e-15, "{t} {lane}");
            }
        }
    }

    /// Thiran's eq. 7 term by term: `(-1)^k C(N, k) prod_i (D - N + i) / (D - N + k + i)`.
    fn thiran_direct(delay: f64, order: usize) -> Vec<f64> {
        let binom = |n: usize, k: usize| (0..k).fold(1.0, |b, i| b * (n - i) as f64 / (i + 1) as f64);
        (1..=order)
            .map(|k| {
                let p: f64 = (0..=order).map(|i| (delay - order as f64 + i as f64) / (delay - order as f64 + (k + i) as f64)).product();
                if k % 2 == 1 { -binom(order, k) * p } else { binom(order, k) * p }
            })
            .collect()
    }

    fn thiran_n<const N: usize>(d: f64) -> Vec<f64> {
        thiran::<S, N>(S::splat(d)).iter().map(|&v| x(v)).collect()
    }

    #[test]
    fn thiran_coefficients() {
        // N = 1, D = 1.5: a1 = -0.2. N = 2, D = 2.5: -2/7, 1/21 (exact rationals). N = 3,
        // D = 3.3: [-0.209302, 0.051338, -0.006248] (6 decimals).
        assert!((thiran_n::<1>(1.5)[0] + 0.2).abs() < 1e-16);
        let a = thiran_n::<2>(2.5);
        assert!((a[0] + 2.0 / 7.0).abs() < 1e-16 && (a[1] - 1.0 / 21.0).abs() < 1e-16, "{a:?}");
        let a = thiran_n::<3>(3.3);
        for (g, w) in a.iter().zip([-0.209302, 0.051338, -0.006248]) {
            assert!((g - w).abs() < 5e-7, "{a:?}");
        }
        let mut worst = 0.0f64;
        for d in [0.6, 1.0, 1.5, 2.2, 3.3, 4.9, 7.7] {
            for (got, n) in [(thiran_n::<1>(d), 1), (thiran_n::<2>(d), 2), (thiran_n::<4>(d), 4), (thiran_n::<6>(d), 6)] {
                if d <= n as f64 - 1.0 {
                    continue;
                }
                for (g, w) in got.iter().zip(thiran_direct(d, n)) {
                    worst = worst.max((g - w).abs() / w.abs().max(1e-300));
                }
            }
        }
        println!("thiran worst relative {worst:.2e}");
        assert!(worst < 1e-13, "{worst}");
    }

    /// The impulse response of `Thiran<N>` at `delay`, long enough to have decayed.
    fn thiran_impulse<const N: usize>(delay: f64) -> Vec<f64> {
        let mut f = Thiran::<S, N>::new(S::splat(delay));
        (0..4000).map(|t| x(f.tick(S::splat(if t == 0 { 1.0 } else { 0.0 })))).collect()
    }

    #[test]
    fn thiran_is_an_allpass_with_flat_delay() {
        // |H| = 1 everywhere, group delay at DC, sum n h / sum h, equals the delay.
        let mut worst_gain = 0.0f64;
        let mut worst_delay = 0.0f64;
        for (h, delay) in [
            (thiran_impulse::<1>(0.6), 0.6),
            (thiran_impulse::<1>(1.4), 1.4),
            (thiran_impulse::<2>(1.6), 1.6),
            (thiran_impulse::<2>(2.5), 2.5),
            (thiran_impulse::<3>(3.3), 3.3),
            (thiran_impulse::<5>(4.6), 4.6),
            (thiran_impulse::<8>(8.4), 8.4),
        ] {
            for w in [0.01, 0.3, 1.0, 2.0, 3.0] {
                let (re, im) = h.iter().enumerate().fold((0.0, 0.0), |(a, b), (n, &v)| {
                    (a + v * (w * n as f64).cos(), b - v * (w * n as f64).sin())
                });
                worst_gain = worst_gain.max((re.hypot(im) - 1.0).abs());
            }
            let s: f64 = h.iter().sum();
            let m: f64 = h.iter().enumerate().map(|(n, &v)| n as f64 * v).sum();
            worst_delay = worst_delay.max((m / s - delay).abs());
        }
        println!("thiran gain {worst_gain:.2e} delay {worst_delay:.2e}");
        assert!(worst_gain < 1e-12 && worst_delay < 1e-10, "{worst_gain} {worst_delay}");
    }

    #[test]
    fn thiran_settles_and_tracks_per_lane_delays() {
        let mut f = Thiran::<V4, 3>::new(V4::from_slice(&[2.6, 3.0, 3.3, 3.5]));
        let y = f.settle(V4::splat(0.75));
        assert_eq!(y, V4::splat(0.75));
        assert_eq!(f.tick(V4::splat(0.75)), V4::splat(0.75));
        // Each lane equals a one-lane filter at its delay.
        let mut lanes: Vec<Thiran<S, 3>> = [2.6, 3.0, 3.3, 3.5].iter().map(|&d| Thiran::new(S::splat(d))).collect();
        f.reset();
        for t in 0..200 {
            let xin = ((t * 5) % 11) as f64 - 5.0;
            let y = f.tick(V4::splat(xin));
            for (lane, g) in lanes.iter_mut().enumerate() {
                assert!((y.extractv(lane) - x(g.tick(S::splat(xin)))).abs() < 1e-13);
            }
        }
    }

    #[test]
    fn farrow_lagrange_matches_lagrange() {
        let mut worst = 0.0f64;
        for taps in [2, 3, 4, 6, 8] {
            let c = FarrowCoefs::<f64>::lagrange(taps);
            let centre = (taps - 1) as f64 / 2.0;
            for mu in [-0.5, -0.31, 0.0, 0.2, 0.49] {
                for (g, w) in c.taps_at(mu).iter().zip(lagrange_direct(centre + mu, taps)) {
                    worst = worst.max((g - w).abs());
                }
            }
            for n in 0..taps {
                for m in 0..taps {
                    let (a, b) = (c.coefficient(n, m), c.coefficient(taps - 1 - n, m));
                    let sign = if m % 2 == 0 { 1.0 } else { -1.0 };
                    assert!((a - sign * b).abs() < 1e-13, "{taps} {n} {m}");
                }
            }
        }
        println!("farrow lagrange worst {worst:.2e}");
        assert!(worst < 1e-13, "{worst}");
        // The Farrow tap with Lagrange branches is the Lagrange tap.
        let c = FarrowCoefs::<f64>::lagrange(4);
        let mut far = Owned::<V4, _>::new(TapFarrow::<V4, 4, 4>::new(&c, 30));
        let mut lag = Owned::<V4, _>::new(TapLagrange::<V4, 4>::new(30));
        for t in 0..600 {
            let d = V4::from_slice(&[1.0, 2.5, 6.25 + 3.0 * (t as f64 * 0.01).sin(), 29.9]);
            (far.node.delay, lag.node.delay) = (d, d);
            let xin = V4::splat((t as f64 * 0.3).sin());
            let (a, b) = (far.tick(xin), lag.tick(xin));
            for lane in 0..4 {
                assert!((a.extractv(lane) - b.extractv(lane)).abs() < 1e-14, "{t} {lane}");
            }
        }
    }

    /// The fractional-delay error `H(w, mu) - e^{-j w (c + mu)}` of Farrow taps.
    fn farrow_error(c: &FarrowCoefs<f64>, w: f64, mu: f64) -> (f64, f64) {
        let h = c.taps_at(mu);
        let centre = (c.taps() - 1) as f64 / 2.0;
        let (mut re, mut im) = (0.0, 0.0);
        for (n, &v) in h.iter().enumerate() {
            re += v * (w * n as f64).cos();
            im -= v * (w * n as f64).sin();
        }
        let ph = w * (centre + mu);
        (re - ph.cos(), im + ph.sin())
    }

    #[test]
    fn farrow_least_squares_is_optimal() {
        // The LS optimum's error is orthogonal to every basis function mu^m e^{-j w n}
        // over the band and the delays: checked by 2-D Simpson quadrature, against the
        // scale of the target's own projection.
        for (taps, degree, band) in [(4, 3, 0.5), (8, 3, 0.6), (8, 5, 0.75), (12, 4, 0.8)] {
            let c = FarrowCoefs::<f64>::least_squares(taps, degree, band, 2.0);
            let wp = std::f64::consts::PI * band;
            let (nw, nm) = (200, 200);
            let simpson = |i: usize, n: usize| if i == 0 || i == n { 1.0 } else if i % 2 == 1 { 4.0 } else { 2.0 };
            let mut worst = 0.0f64;
            for n in 0..taps {
                for m in 0..=degree {
                    let (mut r, mut scale) = (0.0, 0.0);
                    for i in 0..=nw {
                        let w = wp * i as f64 / nw as f64;
                        for j in 0..=nm {
                            let mu = j as f64 / nm as f64 - 0.5;
                            let wt = simpson(i, nw) * simpson(j, nm);
                            let (er, ei) = farrow_error(&c, w, mu);
                            // Re[(E) conj(mu^m e^{-j w n})] = mu^m (er cos wn - ei sin wn).
                            let (cs, sn) = ((w * n as f64).cos(), (w * n as f64).sin());
                            r += wt * mu.powi(m as i32) * (er * cs - ei * sn);
                            scale += wt * mu.abs().powi(m as i32);
                        }
                    }
                    worst = worst.max((r / scale).abs());
                }
            }
            // Symmetric branches.
            for n in 0..taps {
                for m in 0..=degree {
                    let sign = if m % 2 == 0 { 1.0 } else { -1.0 };
                    let (a, b) = (c.coefficient(n, m), c.coefficient(taps - 1 - n, m));
                    assert!((a - sign * b).abs() < 1e-9 * a.abs().max(1.0), "{taps} {n} {m}");
                }
            }
            println!("farrow LS {taps}x{degree} band {band}: orthogonality {worst:.2e}");
            assert!(worst < 1e-7, "{worst}");
        }
    }

    /// The integrated squared delay error over the band `[0, wp]` and `mu` in
    /// `[-1/2, 1/2]` (2-D Simpson) of taps `h(mu)` centred at `centre`.
    fn farrow_cost(h: impl Fn(f64) -> Vec<f64>, centre: f64, wp: f64) -> f64 {
        let (nw, nm) = (200, 100);
        let simpson = |i: usize, n: usize| if i == 0 || i == n { 1.0 } else if i % 2 == 1 { 4.0 } else { 2.0 };
        let mut j = 0.0;
        for b in 0..=nm {
            let mu = b as f64 / nm as f64 - 0.5;
            let taps = h(mu);
            for a in 0..=nw {
                let w = wp * a as f64 / nw as f64;
                let (mut re, mut im) = (-(w * (centre + mu)).cos(), (w * (centre + mu)).sin());
                for (n, &v) in taps.iter().enumerate() {
                    re += v * (w * n as f64).cos();
                    im -= v * (w * n as f64).sin();
                }
                j += simpson(a, nw) * simpson(b, nm) * (re * re + im * im);
            }
        }
        j * (wp / nw as f64 / 3.0) * (1.0 / nm as f64 / 3.0)
    }

    #[test]
    fn farrow_least_squares_beats_farrow_1988() {
        // Farrow 1988, Table I: 8 taps, cubic, band 3150 Hz at 9600 Hz, delay 3.5 + mu,
        // designed by least squares with pass-through constraints at mu = +-1/2. The
        // unconstrained least-squares design over the same region can only do better.
        let table: [[f64; 4]; 8] = [
            [-0.013824, 0.003143, 0.055298, -0.012573],
            [0.054062, -0.019287, -0.216248, 0.077148],
            [-0.157959, 0.100800, 0.631836, -0.403198],
            [0.616394, -1.226364, -0.465576, 0.905457],
            [0.616394, 1.226364, -0.465576, -0.905457],
            [-0.157959, -0.100800, 0.631836, 0.403198],
            [0.054062, 0.019287, -0.216248, -0.077148],
            [-0.013824, -0.003143, 0.055298, 0.012573],
        ];
        let wp = 2.0 * std::f64::consts::PI * 3150.0 / 9600.0;
        let ls = FarrowCoefs::<f64>::least_squares(8, 3, 3150.0, 9600.0);
        let ours = farrow_cost(|mu| ls.taps_at(mu), 3.5, wp);
        let theirs = farrow_cost(|mu| table.iter().map(|r| r.iter().rev().fold(0.0, |acc, &v| acc * mu + v)).collect(), 3.5, wp);
        println!("farrow cost: least squares {ours:.4e}, Table I {theirs:.4e}");
        assert!(ours < theirs, "{ours} {theirs}");
        // And it falls with more taps and a higher degree.
        let cost = |taps: usize, degree: usize| {
            let c = FarrowCoefs::<f64>::least_squares(taps, degree, 3150.0, 9600.0);
            farrow_cost(|mu| c.taps_at(mu), (taps - 1) as f64 / 2.0, wp)
        };
        let (a, b, c) = (cost(4, 3), cost(8, 4), cost(16, 6));
        println!("farrow cost 4x3 {a:.2e}, 8x4 {b:.2e}, 16x6 {c:.2e}");
        assert!(a > b && b > c);
    }
}

mod multirate {
    #![allow(clippy::excessive_precision, clippy::approx_constant)]
    use thermite::prelude::*;
    use thermite_dsp::resample::{
        DecimateFilter, Extend, FirDecimator, FirInterpolator, decimate, resample_poly, upfirdn, upfirdn_len,
    };

    type S = Vector<f64>;
    type V4 = thermite::backend::scalar::f64x4;

    fn sv(v: &[f64]) -> Vec<S> {
        v.iter().map(|&a| S::splat(a)).collect()
    }

    fn unv(v: &[S]) -> Vec<f64> {
        v.iter().map(|a| a.extract::<0>()).collect()
    }

    /// The test signal given to scipy: `((7 i + 3) mod 11) / 11 - 0.4 + 0.3 sin(0.21 i)`.
    fn sig(n: usize) -> Vec<f64> {
        (0..n).map(|i| ((i * 7 + 3) % 11) as f64 / 11.0 - 0.4 + 0.3 * (0.21 * i as f64).sin()).collect()
    }

    fn check(name: &str, got: &[f64], want: &[f64], tol: f64) {
        assert_eq!(got.len(), want.len(), "{name} length");
        let worst = got.iter().zip(want).fold(0.0f64, |m, (g, w)| m.max((g - w).abs()));
        println!("{name}: worst {worst:.2e}");
        assert!(worst < tol, "{name}: {worst}");
    }

    // scipy 1.18.1 on sig(37) (upfirdn with h = [1, 2, 3, 0.5, -1], up 3, down 2, and
    // resample_poly) and sig(200) (decimate).
    const UPFIRDN_CONST: [f64; 57] = [-0.12727272727272732, -0.38181818181818195, 1.270530485362205, 0.5535971208947859, 0.8033480441172494, -0.35065946297069117, 0.6208555587735073, 1.924724262519228, -0.012029909725756793, 0.13392240449807544, -0.07039141984126307, 1.2749638710257574, 0.5747243403987872, 0.7855479728873591, -0.4921579553770082, 0.437749288587993, 1.4859793390748952, -0.30646873406807057, 0.7310045320206905, 2.0513703118444004, -0.1528393264835911, -0.02537512839915143, -0.4743384682958611, 0.9894321107086342, 0.19737275241507743, -0.03137120871227811, -0.8569783126738064, -0.06836128543074332, 0.44549268039119433, -0.6713618297956221, -0.7921887991403824, -1.9844181951722295, 0.5614233414552193, -0.4510056267586152, -1.2779798375742026, 0.8483200218096578, -0.03300790156867306, -0.41576876166971183, -0.8131347451963542, -0.03974382522177661, 0.5945617736493638, -0.43438157690934254, -0.4858445560449005, -1.2803879288650357, 0.9661498807958268, 0.10351900990853893, -0.09395839865499439, -0.6337555663787483, 0.19701149735726542, 1.0898407665196062, -0.2562371689988066, 0.7625798331349574, 2.2074571845240754, 0.08049005755679506, 0.27302477930051194, 0.2068424986029207, -0.0689474995343069];
    const UPFIRDN_SYMMETRIC: [f64; 57] = [-0.19090909090909097, -0.38181818181818195, 1.270530485362205, 0.5535971208947859, 0.8033480441172494, -0.35065946297069117, 0.6208555587735073, 1.924724262519228, -0.012029909725756793, 0.13392240449807544, -0.07039141984126307, 1.2749638710257574, 0.5747243403987872, 0.7855479728873591, -0.4921579553770082, 0.437749288587993, 1.4859793390748952, -0.30646873406807057, 0.7310045320206905, 2.0513703118444004, -0.1528393264835911, -0.02537512839915143, -0.4743384682958611, 0.9894321107086342, 0.19737275241507743, -0.03137120871227811, -0.8569783126738064, -0.06836128543074332, 0.44549268039119433, -0.6713618297956221, -0.7921887991403824, -1.9844181951722295, 0.5614233414552193, -0.4510056267586152, -1.2779798375742026, 0.8483200218096578, -0.03300790156867306, -0.41576876166971183, -0.8131347451963542, -0.03974382522177661, 0.5945617736493638, -0.43438157690934254, -0.4858445560449005, -1.2803879288650357, 0.9661498807958268, 0.10351900990853893, -0.09395839865499439, -0.6337555663787483, 0.19701149735726542, 1.0898407665196062, -0.2562371689988066, 0.7625798331349574, 2.2074571845240754, 0.08049005755679506, 0.27302477930051194, 0.2068424986029207, 0.0689474995343069];
    const UPFIRDN_REFLECT: [f64; 57] = [0.15854171224964214, -0.38181818181818195, 1.270530485362205, 0.5535971208947859, 0.8033480441172494, -0.35065946297069117, 0.6208555587735073, 1.924724262519228, -0.012029909725756793, 0.13392240449807544, -0.07039141984126307, 1.2749638710257574, 0.5747243403987872, 0.7855479728873591, -0.4921579553770082, 0.437749288587993, 1.4859793390748952, -0.30646873406807057, 0.7310045320206905, 2.0513703118444004, -0.1528393264835911, -0.02537512839915143, -0.4743384682958611, 0.9894321107086342, 0.19737275241507743, -0.03137120871227811, -0.8569783126738064, -0.06836128543074332, 0.44549268039119433, -0.6713618297956221, -0.7921887991403824, -1.9844181951722295, 0.5614233414552193, -0.4510056267586152, -1.2779798375742026, 0.8483200218096578, -0.03300790156867306, -0.41576876166971183, -0.8131347451963542, -0.03974382522177661, 0.5945617736493638, -0.43438157690934254, -0.4858445560449005, -1.2803879288650357, 0.9661498807958268, 0.10351900990853893, -0.09395839865499439, -0.6337555663787483, 0.19701149735726542, 1.0898407665196062, -0.2562371689988066, 0.7625798331349574, 2.2074571845240754, 0.08049005755679506, 0.27302477930051194, 0.2068424986029207, 0.7473616195305133];
    const UPFIRDN_ANTISYMMETRIC: [f64; 57] = [-0.06363636363636366, -0.38181818181818195, 1.270530485362205, 0.5535971208947859, 0.8033480441172494, -0.35065946297069117, 0.6208555587735073, 1.924724262519228, -0.012029909725756793, 0.13392240449807544, -0.07039141984126307, 1.2749638710257574, 0.5747243403987872, 0.7855479728873591, -0.4921579553770082, 0.437749288587993, 1.4859793390748952, -0.30646873406807057, 0.7310045320206905, 2.0513703118444004, -0.1528393264835911, -0.02537512839915143, -0.4743384682958611, 0.9894321107086342, 0.19737275241507743, -0.03137120871227811, -0.8569783126738064, -0.06836128543074332, 0.44549268039119433, -0.6713618297956221, -0.7921887991403824, -1.9844181951722295, 0.5614233414552193, -0.4510056267586152, -1.2779798375742026, 0.8483200218096578, -0.03300790156867306, -0.41576876166971183, -0.8131347451963542, -0.03974382522177661, 0.5945617736493638, -0.43438157690934254, -0.4858445560449005, -1.2803879288650357, 0.9661498807958268, 0.10351900990853893, -0.09395839865499439, -0.6337555663787483, 0.19701149735726542, 1.0898407665196062, -0.2562371689988066, 0.7625798331349574, 2.2074571845240754, 0.08049005755679506, 0.27302477930051194, 0.2068424986029207, -0.2068424986029207];
    const UPFIRDN_ANTIREFLECT: [f64; 57] = [-0.540359894067824, -0.38181818181818195, 1.270530485362205, 0.5535971208947859, 0.8033480441172494, -0.35065946297069117, 0.6208555587735073, 1.924724262519228, -0.012029909725756793, 0.13392240449807544, -0.07039141984126307, 1.2749638710257574, 0.5747243403987872, 0.7855479728873591, -0.4921579553770082, 0.437749288587993, 1.4859793390748952, -0.30646873406807057, 0.7310045320206905, 2.0513703118444004, -0.1528393264835911, -0.02537512839915143, -0.4743384682958611, 0.9894321107086342, 0.19737275241507743, -0.03137120871227811, -0.8569783126738064, -0.06836128543074332, 0.44549268039119433, -0.6713618297956221, -0.7921887991403824, -1.9844181951722295, 0.5614233414552193, -0.4510056267586152, -1.2779798375742026, 0.8483200218096578, -0.03300790156867306, -0.41576876166971183, -0.8131347451963542, -0.03974382522177661, 0.5945617736493638, -0.43438157690934254, -0.4858445560449005, -1.2803879288650357, 0.9661498807958268, 0.10351900990853893, -0.09395839865499439, -0.6337555663787483, 0.19701149735726542, 1.0898407665196062, -0.2562371689988066, 0.7625798331349574, 2.2074571845240754, 0.08049005755679506, 0.27302477930051194, 0.2068424986029207, -0.6094666204618995];
    const UPFIRDN_SMOOTH: [f64; 57] = [-0.540359894067824, -0.38181818181818195, 1.270530485362205, 0.5535971208947859, 0.8033480441172494, -0.35065946297069117, 0.6208555587735073, 1.924724262519228, -0.012029909725756793, 0.13392240449807544, -0.07039141984126307, 1.2749638710257574, 0.5747243403987872, 0.7855479728873591, -0.4921579553770082, 0.437749288587993, 1.4859793390748952, -0.30646873406807057, 0.7310045320206905, 2.0513703118444004, -0.1528393264835911, -0.02537512839915143, -0.4743384682958611, 0.9894321107086342, 0.19737275241507743, -0.03137120871227811, -0.8569783126738064, -0.06836128543074332, 0.44549268039119433, -0.6713618297956221, -0.7921887991403824, -1.9844181951722295, 0.5614233414552193, -0.4510056267586152, -1.2779798375742026, 0.8483200218096578, -0.03300790156867306, -0.41576876166971183, -0.8131347451963542, -0.03974382522177661, 0.5945617736493638, -0.43438157690934254, -0.4858445560449005, -1.2803879288650357, 0.9661498807958268, 0.10351900990853893, -0.09395839865499439, -0.6337555663787483, 0.19701149735726542, 1.0898407665196062, -0.2562371689988066, 0.7625798331349574, 2.2074571845240754, 0.08049005755679506, 0.27302477930051194, 0.2068424986029207, -0.6094666204618995];
    const UPFIRDN_LINE: [f64; 57] = [-0.19363437183696647, -0.38181818181818195, 1.270530485362205, 0.5535971208947859, 0.8033480441172494, -0.35065946297069117, 0.6208555587735073, 1.924724262519228, -0.012029909725756793, 0.13392240449807544, -0.07039141984126307, 1.2749638710257574, 0.5747243403987872, 0.7855479728873591, -0.4921579553770082, 0.437749288587993, 1.4859793390748952, -0.30646873406807057, 0.7310045320206905, 2.0513703118444004, -0.1528393264835911, -0.02537512839915143, -0.4743384682958611, 0.9894321107086342, 0.19737275241507743, -0.03137120871227811, -0.8569783126738064, -0.06836128543074332, 0.44549268039119433, -0.6713618297956221, -0.7921887991403824, -1.9844181951722295, 0.5614233414552193, -0.4510056267586152, -1.2779798375742026, 0.8483200218096578, -0.03300790156867306, -0.41576876166971183, -0.8131347451963542, -0.03974382522177661, 0.5945617736493638, -0.43438157690934254, -0.4858445560449005, -1.2803879288650357, 0.9661498807958268, 0.10351900990853893, -0.09395839865499439, -0.6337555663787483, 0.19701149735726542, 1.0898407665196062, -0.2562371689988066, 0.7625798331349574, 2.2074571845240754, 0.08049005755679506, 0.27302477930051194, 0.2068424986029207, 0.0798486232458088];
    const UPFIRDN_WRAP: [f64; 57] = [-0.09279897750557387, -0.38181818181818195, 1.270530485362205, 0.5535971208947859, 0.8033480441172494, -0.35065946297069117, 0.6208555587735073, 1.924724262519228, -0.012029909725756793, 0.13392240449807544, -0.07039141984126307, 1.2749638710257574, 0.5747243403987872, 0.7855479728873591, -0.4921579553770082, 0.437749288587993, 1.4859793390748952, -0.30646873406807057, 0.7310045320206905, 2.0513703118444004, -0.1528393264835911, -0.02537512839915143, -0.4743384682958611, 0.9894321107086342, 0.19737275241507743, -0.03137120871227811, -0.8569783126738064, -0.06836128543074332, 0.44549268039119433, -0.6713618297956221, -0.7921887991403824, -1.9844181951722295, 0.5614233414552193, -0.4510056267586152, -1.2779798375742026, 0.8483200218096578, -0.03300790156867306, -0.41576876166971183, -0.8131347451963542, -0.03974382522177661, 0.5945617736493638, -0.43438157690934254, -0.4858445560449005, -1.2803879288650357, 0.9661498807958268, 0.10351900990853893, -0.09395839865499439, -0.6337555663787483, 0.19701149735726542, 1.0898407665196062, -0.2562371689988066, 0.7625798331349574, 2.2074571845240754, 0.08049005755679506, 0.27302477930051194, 0.2068424986029207, -0.32349295407976153];
    const UPFIRDN_EDGE: [f64; 57] = [-0.19090909090909097, -0.38181818181818195, 1.270530485362205, 0.5535971208947859, 0.8033480441172494, -0.35065946297069117, 0.6208555587735073, 1.924724262519228, -0.012029909725756793, 0.13392240449807544, -0.07039141984126307, 1.2749638710257574, 0.5747243403987872, 0.7855479728873591, -0.4921579553770082, 0.437749288587993, 1.4859793390748952, -0.30646873406807057, 0.7310045320206905, 2.0513703118444004, -0.1528393264835911, -0.02537512839915143, -0.4743384682958611, 0.9894321107086342, 0.19737275241507743, -0.03137120871227811, -0.8569783126738064, -0.06836128543074332, 0.44549268039119433, -0.6713618297956221, -0.7921887991403824, -1.9844181951722295, 0.5614233414552193, -0.4510056267586152, -1.2779798375742026, 0.8483200218096578, -0.03300790156867306, -0.41576876166971183, -0.8131347451963542, -0.03974382522177661, 0.5945617736493638, -0.43438157690934254, -0.4858445560449005, -1.2803879288650357, 0.9661498807958268, 0.10351900990853893, -0.09395839865499439, -0.6337555663787483, 0.19701149735726542, 1.0898407665196062, -0.2562371689988066, 0.7625798331349574, 2.2074571845240754, 0.08049005755679506, 0.27302477930051194, 0.2068424986029207, 0.0689474995343069];
    const RP_3_2: [f64; 56] = [-0.12734987663411715, 0.3405482097163642, 0.6437292146160822, 0.267945004152024, -0.10638159976956364, 0.17782764560427536, 0.6419636598218268, 0.5489418554558391, 0.08153153230710039, -0.023478029752794567, 0.4096131657994644, 0.6917602233333089, 0.2620080504312489, -0.19515097350941774, 0.13883569024493653, 0.49562670015056726, 0.19962912836701946, 0.18814484559475655, 0.6842045994254815, 0.5860650502724685, -0.045618172257314196, -0.15820866657696042, 0.2686715289335766, 0.40926685234331117, -0.010463408369783175, -0.42908982783321215, -0.28468815540621956, 0.14858757542414963, 0.04439118512826044, -0.5765346180030115, -0.6618736990005925, -0.15160590109362093, -0.14725157152497836, -0.4262515050513336, -0.05192542512041426, 0.3004926318625734, -0.1386735965658409, -0.5526059854433557, -0.2481394689291797, 0.1983073937575457, 0.10181760876297685, -0.3364877973646838, -0.42705468872202973, 0.029695972630710176, 0.360802147038083, -0.03133845125047146, -0.44654543456475587, -0.04198744259314051, 0.36350046639003286, 0.11203617197920904, 0.19970657612332013, 0.7362650955634764, 0.6560863117868426, 0.1956742367616374, 0.06898929368512365, 0.04297260902223071];
    const RP_2_5: [f64; 15] = [0.11979167212599831, 0.2998304366430047, 0.3162719519319936, 0.2578426015527221, 0.23562241282433566, 0.3747581579418869, 0.04147519919825152, -0.1061471883405804, -0.38161492424167326, -0.1026647721736084, -0.16013866202883772, -0.07507936999325193, -0.09209379726319471, 0.22573126140697677, 0.41524613062058024];
    const RP_7_3_EDGE: [f64; 87] = [-0.12735705885895487, 0.15809934244626878, 0.49244224575106327, 0.6381271265791907, 0.4834474788599026, 0.15453819456127163, -0.0844254939019916, -0.041465848097348, 0.2518446984345437, 0.5730330037135049, 0.6868522801853775, 0.5212744134661085, 0.20770343599844965, -0.02873868164329915, -0.023479353856852528, 0.22488013528908107, 0.5464028133924883, 0.6943297092774582, 0.5188593273900635, 0.12323391256169769, -0.17376913508115407, -0.11523061740275042, 0.22074236186373916, 0.47960940623641424, 0.4171708681813429, 0.1752874719813595, 0.10885602834982623, 0.36004882506695585, 0.6842431869090186, 0.7281529608443023, 0.41201857353172155, -0.007958674270872932, -0.2096077692240809, -0.08676092187236087, 0.20661814465968772, 0.4159350622632279, 0.37719346626398287, 0.10588313155950474, -0.23500563402395427, -0.4400935270509006, -0.38639708675576034, -0.1199269766858268, 0.1485959554038009, 0.17480400627465856, -0.11951373771262498, -0.537634545945314, -0.7412294394011052, -0.5674429884519048, -0.21524082806238534, -0.050057841763574036, -0.19888645171887084, -0.4073371674316088, -0.34715642710702604, -0.009523408265381724, 0.2776386419311896, 0.2189585384100139, -0.13868141742107779, -0.4802295031189281, -0.5328331759714714, -0.2859631736715888, 0.049490905658108784, 0.2312938401720154, 0.15094934591338585, -0.11817541131932334, -0.38497461475200323, -0.46138092961192606, -0.2753352320581878, 0.06909599705672792, 0.3324595962533058, 0.2975318214288682, -0.03134021866327857, -0.3762050792403003, -0.41023512485174995, -0.08898543949695098, 0.2749734808771119, 0.3479248386806642, 0.15781183528674164, 0.05355700691317826, 0.27104132622715155, 0.6436625801467385, 0.8084621683096741, 0.6278029658588153, 0.3035586269865122, 0.0991412350473679, 0.06899318451432379, 0.09266449296722469, 0.07969534914580481];
    const DEC_IIR_ZP: [f64; 50] = [-0.12883485268951783, 0.3770394528856312, 0.22111711330768496, 0.3174558634226825, -0.0019330371676788902, -0.30486336134284503, -0.09832018147729141, -0.1355943658893585, 0.15142177846114993, 0.4448465239253185, 0.1987175206705017, 0.14510621650020428, -0.06662406720549849, -0.3571254866544425, -0.07288402931678699, 0.06475399615932047, 0.19220524512093218, 0.46507243275473514, 0.1557366691612254, -0.05487390458591961, -0.1009971511395854, -0.33274771883345855, -0.020117566088817887, 0.25344101415540193, 0.22308137350593535, 0.39274690296697, 0.09893188997242817, -0.22551407344667165, -0.12489363734419194, -0.21812985987479114, 0.039923198864048826, 0.397519912930309, 0.23687030062311476, 0.2454881711534702, 0.033520533963934604, -0.3324146161546203, -0.12898233094163208, -0.04712381753659129, 0.11152155468691342, 0.4575989343167792, 0.23546236812491864, 0.05445615678925515, -0.03614972308407256, -0.34551956611273754, -0.12760863932369962, 0.16359146739700572, 0.15824134518653388, 0.4479498743455804, 0.2024581446613238, -0.17060867288959258];
    const DEC_IIR: [f64; 50] = [-5.136637277351774e-07, 0.000366322039012359, 0.03554308059578084, 0.2238675751972214, 0.3469547902463274, 0.23401571864707726, 0.17653732755464055, -0.16270333248359198, -0.31040547275741875, -0.0320478434257943, -0.01767764533165912, 0.29872291239138515, 0.43682484784736425, 0.08082112661198473, 0.04747416065291554, -0.1988484548881468, -0.3229223451807465, 0.07559340931528903, 0.15217822017101132, 0.29621729068315567, 0.4099404710460562, -0.01255130101787557, -0.13229522357269682, -0.1643317197074153, -0.26269091911649944, 0.16294751701472757, 0.31899699908191054, 0.2426398062184026, 0.31324964124806326, -0.0895061988958527, -0.2741736252537128, -0.09971685798310478, -0.13009930779746076, 0.22437966290068004, 0.4289757261025775, 0.17040836078378668, 0.1513560654350833, -0.13319912818024204, -0.34663600126237526, -0.022694776486100694, 0.05153164402705773, 0.2507875088317869, 0.45878257945181694, 0.0917959559238874, -0.03892738691031312, -0.1438429054908274, -0.3310669134214179, 0.05449968105599398, 0.23941602954567504, 0.24716721926353097];
    const DEC_FIR_ZP: [f64; 67] = [0.11106138514731538, 0.3210104253247305, 0.29111760997381814, 0.23469707546629276, 0.3323575554148731, 0.10718160472798474, -0.2259055165721529, -0.27119619798003686, -0.10753552217261562, -0.11834594686084822, -0.062324549574355646, 0.2742238117432861, 0.4440558067413002, 0.28084353134036105, 0.12483067148958871, 0.14726148613067155, -0.07133488537692009, -0.33568555874882805, -0.26671526750832414, 0.007973429437688216, 0.06463194964405006, 0.11741781065746257, 0.3819754180940836, 0.43844597050201545, 0.1640261209926265, -0.058342854292642535, -0.031939598774730085, -0.17776017184058104, -0.3284735919287042, -0.1486350458852738, 0.19158559713560422, 0.24327909274247989, 0.22250925476936415, 0.37316183045698464, 0.3191112838747222, -0.020011710351600754, -0.2364234282578455, -0.13568977235030444, -0.16734558635782734, -0.20789287523766312, 0.03581544074868343, 0.3690870146881638, 0.34568066240226203, 0.210494407575698, 0.2513436067159044, 0.1342611794753537, -0.19692142514864636, -0.3374691559458174, -0.12207551269185908, -0.04429846605119898, -0.022656218843407332, 0.21212094827070385, 0.4687697581833638, 0.3304679525765325, 0.08622708805017881, 0.06573349141996275, -0.041427658959349536, -0.2953358606280442, -0.32057666441406807, 0.0031057878783667834, 0.14217588506988316, 0.15170753035456683, 0.31040694802234836, 0.4483914467302129, 0.20763321329829615, -0.10670928021869422, -0.0910281621740618];
    const DEC_FIR: [f64; 67] = [1.324836834109577e-19, -0.0007178304779609533, 0.00041760114185030096, -0.001659940050549288, 0.002256365701856143, -0.003809953536432289, 0.006329314414313969, -0.009196870393262073, 0.015637885816716452, -0.03134882366446226, 0.11106138514731538, 0.3210104253247305, 0.29111760997381814, 0.23469707546629276, 0.3323575554148731, 0.10718160472798474, -0.2259055165721529, -0.27119619798003686, -0.10753552217261562, -0.11834594686084822, -0.062324549574355646, 0.2742238117432861, 0.4440558067413002, 0.28084353134036105, 0.12483067148958871, 0.14726148613067155, -0.07133488537692009, -0.33568555874882805, -0.26671526750832414, 0.007973429437688216, 0.06463194964405006, 0.11741781065746257, 0.3819754180940836, 0.43844597050201545, 0.1640261209926265, -0.058342854292642535, -0.031939598774730085, -0.17776017184058104, -0.3284735919287042, -0.1486350458852738, 0.19158559713560422, 0.24327909274247989, 0.22250925476936415, 0.37316183045698464, 0.3191112838747222, -0.020011710351600754, -0.2364234282578455, -0.13568977235030444, -0.16734558635782734, -0.20789287523766312, 0.03581544074868343, 0.3690870146881638, 0.34568066240226203, 0.210494407575698, 0.2513436067159044, 0.1342611794753537, -0.19692142514864636, -0.3374691559458174, -0.12207551269185908, -0.04429846605119898, -0.022656218843407332, 0.21212094827070385, 0.4687697581833638, 0.3304679525765325, 0.08622708805017881, 0.06573349141996275, -0.041427658959349536];
    const DEC_IIR5_ZP: [f64; 40] = [-0.11776738447911911, 0.3337831389148045, 0.2832955944099032, 0.0925293310080703, -0.26127257238424384, -0.1338665130646306, -0.013554179693464386, 0.3885551438362143, 0.2408193444946964, 0.10375751296218698, -0.24783097989298644, -0.17713653488108105, 0.06459494262660363, 0.296027122750504, 0.34715870018210676, -0.015320611564355656, -0.1404380706364519, -0.27085393711447536, 0.14470584803555844, 0.25064494928942954, 0.360839151261937, -0.004023911930024906, -0.1903243577983899, -0.19300281916070305, 0.05318254857925593, 0.362977009668135, 0.24322963922435695, 0.10128369871798353, -0.28948727985878675, -0.11425017733231903, 0.009199825578483388, 0.38339888383613313, 0.25421424668523696, 0.05135178644710472, -0.21817419142140487, -0.20985051964353393, 0.13411528570341166, 0.2549569594968864, 0.39570401747896505, -0.12501752868608798];

    #[test]
    fn upfirdn_matches_matlab_and_the_length_formula() {
        // scipy test_upfirdn: delta filters on ones, expected arrays from MATLAB. The
        // output length "computed by hand".
        for (len_h, len_x, up, down, want) in [
            (2, 2, 5, 2, vec![1.0, 0.0, 0.0, 0.0]),
            (2, 3, 6, 3, vec![1.0, 0.0, 1.0, 0.0, 1.0]),
            (2, 4, 4, 3, vec![1.0, 0.0, 0.0, 0.0, 1.0]),
            (3, 2, 6, 2, vec![1.0, 0.0, 0.0, 1.0, 0.0]),
            (4, 11, 3, 5, vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0]),
        ] {
            let mut h = vec![0.0; len_h];
            h[0] = 1.0;
            let y = upfirdn(&h, &sv(&vec![1.0; len_x]), up, down, Extend::Constant(S::ZERO));
            assert_eq!(unv(&y), want);
        }
        assert_eq!(upfirdn_len(100_000_000, 1001, 320, 441), 72_562_360);
    }

    #[test]
    fn upfirdn_extensions_match_scipy() {
        // Hand-computed extensions of [1, 2, 3, 1] by six samples each side (scipy
        // test_extensions), read through a delayed unit impulse. Line: the slope from the
        // first to the last sample is 0 here, so the end values repeat.
        let x = sv(&[1.0, 2.0, 3.0, 1.0]);
        let mut h = vec![0.0; 13];
        h[6] = 1.0;
        for (mode, want) in [
            (Extend::Antisymmetric, [3.0, 1.0, -1.0, -3.0, -2.0, -1.0, 1.0, 2.0, 3.0, 1.0, -1.0, -3.0, -2.0, -1.0, 1.0, 2.0]),
            (Extend::Antireflect, [1.0, 2.0, 3.0, 1.0, -1.0, 0.0, 1.0, 2.0, 3.0, 1.0, -1.0, 0.0, 1.0, 2.0, 3.0, 1.0]),
            (Extend::Smooth, [-5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 1.0, -1.0, -3.0, -5.0, -7.0, -9.0, -11.0]),
            (Extend::Line, [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 3.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
        ] {
            let y = unv(&upfirdn(&h, &x, 1, 1, mode));
            assert_eq!(y, want, "{mode:?}");
        }
        let h = [1.0, 2.0, 3.0, 0.5, -1.0];
        let x = sv(&sig(37));
        for (mode, want) in [
            (Extend::Constant(S::ZERO), &UPFIRDN_CONST[..]),
            (Extend::Symmetric, &UPFIRDN_SYMMETRIC[..]),
            (Extend::Reflect, &UPFIRDN_REFLECT[..]),
            (Extend::Antisymmetric, &UPFIRDN_ANTISYMMETRIC[..]),
            (Extend::Antireflect, &UPFIRDN_ANTIREFLECT[..]),
            (Extend::Smooth, &UPFIRDN_SMOOTH[..]),
            (Extend::Line, &UPFIRDN_LINE[..]),
            (Extend::Wrap, &UPFIRDN_WRAP[..]),
            (Extend::Edge, &UPFIRDN_EDGE[..]),
        ] {
            check(&format!("upfirdn {mode:?}"), &unv(&upfirdn(&h, &x, 3, 2, mode)), want, 1e-14);
        }
    }

    #[test]
    fn upfirdn_is_stuff_convolve_keep() {
        // The definition, literally: zero-stuff, full convolution, keep every down-th.
        let x = sig(23);
        for (h, up, down) in [(sig(7), 1, 1), (sig(9), 3, 1), (sig(5), 1, 4), (sig(11), 4, 3), (sig(3), 2, 7), (sig(17), 5, 2)] {
            let mut u = vec![0.0; (x.len() - 1) * up + 1];
            for (i, &v) in x.iter().enumerate() {
                u[i * up] = v;
            }
            let full: Vec<f64> = (0..u.len() + h.len() - 1)
                .map(|k| (0..h.len()).filter(|&j| k >= j && k - j < u.len()).map(|j| h[j] * u[k - j]).sum())
                .collect();
            let want: Vec<f64> = full.iter().copied().step_by(down).collect();
            check(&format!("naive {up}/{down}"), &unv(&upfirdn(&h, &sv(&x), up, down, Extend::Constant(S::ZERO))), &want, 1e-14);
        }
    }

    #[test]
    fn streaming_polyphase_matches_upfirdn() {
        // Four lanes, four signals, cut into blocks of uneven sizes.
        let lanes: Vec<Vec<f64>> = (0..4).map(|l| sig(97 + l).into_iter().skip(l).collect()).collect();
        let x: Vec<V4> = (0..97).map(|i| V4::from_slice(&[lanes[0][i], lanes[1][i], lanes[2][i], lanes[3][i]])).collect();
        let h = sig(29);
        for m in [1, 2, 3, 5] {
            let mut d = FirDecimator::<V4>::new(&h, m);
            let mut y = vec![V4::ZERO; 97];
            let (mut got, mut at) = (0, 0);
            for len in [1, 5, 13, 2, 40, 36] {
                got += d.process(&x[at..at + len], &mut y[got..]);
                at += len;
            }
            assert_eq!(got, 97usize.div_ceil(m));
            for lane in 0..4 {
                let want = unv(&upfirdn(&h, &sv(&lanes[lane]), 1, m, Extend::Constant(S::ZERO)));
                let mine: Vec<f64> = y[..got].iter().map(|v| v.extractv(lane)).collect();
                check(&format!("decimator {m} lane {lane}"), &mine, &want[..got], 1e-14);
            }
        }
        for l in [1, 2, 3, 4] {
            let mut d = FirInterpolator::<V4>::new(&h, l);
            let mut y = vec![V4::ZERO; 97 * l];
            let mut at = 0;
            for len in [3, 1, 50, 43] {
                d.process(&x[at..at + len], &mut y[at * l..]);
                at += len;
            }
            for lane in 0..4 {
                let want = unv(&upfirdn(&h, &sv(&lanes[lane]), l, 1, Extend::Constant(S::ZERO)));
                let mine: Vec<f64> = y.iter().map(|v| v.extractv(lane)).collect();
                check(&format!("interpolator {l} lane {lane}"), &mine, &want[..97 * l], 1e-14);
            }
        }
    }

    #[test]
    fn resample_poly_matches_scipy() {
        let x = sv(&sig(37));
        check("resample_poly 3/2", &unv(&resample_poly(&x, 3, 2, None, Extend::Constant(S::ZERO))), &RP_3_2, 1e-14);
        check("resample_poly 2/5", &unv(&resample_poly(&x, 2, 5, None, Extend::Constant(S::ZERO))), &RP_2_5, 1e-14);
        check("resample_poly 7/3 edge", &unv(&resample_poly(&x, 7, 3, None, Extend::Edge)), &RP_7_3_EDGE, 1e-14);
        assert_eq!(unv(&resample_poly(&x, 4, 4, None, Extend::Edge)), sig(37));
    }

    #[test]
    fn decimate_matches_scipy() {
        let x = sv(&sig(200));
        check("decimate fir zero phase", &unv(&decimate(&x, 3, DecimateFilter::Fir(60), true)), &DEC_FIR_ZP, 1e-14);
        check("decimate fir", &unv(&decimate(&x, 3, DecimateFilter::Fir(60), false)), &DEC_FIR, 1e-14);
        // The IIR runs as state-variable sections, scipy's as direct-form sections: the
        // same filter with different rounding.
        check("decimate iir zero phase", &unv(&decimate(&x, 4, DecimateFilter::Iir(8), true)), &DEC_IIR_ZP, 1e-13);
        check("decimate iir", &unv(&decimate(&x, 4, DecimateFilter::Iir(8), false)), &DEC_IIR, 1e-13);
        check("decimate iir order 5", &unv(&decimate(&x, 5, DecimateFilter::Iir(5), true)), &DEC_IIR5_ZP, 1e-13);
    }
}

mod cic {
    use thermite::prelude::*;
    use thermite_dsp::resample::{CicDecimator, CicInterpolator, cic_interpolator_bits, cic_pruning, cic_register_bits};

    type I4 = thermite::backend::scalar::i64x4;
    type I32 = thermite::backend::scalar::i32x4;

    /// `(boxcar of rm)^n` as exact integers.
    fn boxcar_power(rm: usize, n: usize) -> Vec<i128> {
        let mut h = vec![1i128];
        for _ in 0..n {
            let mut next = vec![0i128; h.len() + rm - 1];
            for (i, &c) in h.iter().enumerate() {
                for k in 0..rm {
                    next[i + k] += c;
                }
            }
            h = next;
        }
        h
    }

    /// Deterministic integers in `-2^(bits-1) .. 2^(bits-1)`.
    fn ints(n: usize, bits: u32, seed: u64) -> Vec<i64> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((s >> 33) as i64 % (1 << (bits - 1)) as i64).clamp(-(1 << (bits - 1)), (1 << (bits - 1)) - 1)
            })
            .collect()
    }

    fn check_decimator<const N: usize>(r: usize, m: usize) {
        let h = boxcar_power(r * m, N);
        let lanes: Vec<Vec<i64>> = (0..4).map(|l| ints(300, 12, 7 + l as u64)).collect();
        let x: Vec<I4> = (0..300).map(|i| I4::from_slice(&[lanes[0][i], lanes[1][i], lanes[2][i], lanes[3][i]])).collect();
        let mut d = CicDecimator::<I4, N>::new(r, m);
        let mut y = vec![I4::ZERO; 300];
        let (mut got, mut at) = (0, 0);
        for len in [7, 100, 1, 192] {
            got += d.process(&x[at..at + len], &mut y[got..]);
            at += len;
        }
        assert_eq!(got, 300usize.div_ceil(r));
        for lane in 0..4 {
            for k in 0..got {
                let t = k * r;
                let want: i128 = (0..h.len()).filter(|&j| j <= t).map(|j| h[j] * lanes[lane][t - j] as i128).sum();
                assert_eq!(y[k].extractv(lane) as i128, want, "N {N} R {r} M {m} lane {lane} k {k}");
            }
        }
    }

    #[test]
    fn decimator_is_the_boxcar_cascade() {
        // Exact against the integer convolution with (boxcar RM)^N, then every R-th:
        // the integrators wrap, the combs undo it.
        check_decimator::<1>(4, 1);
        check_decimator::<2>(5, 2);
        check_decimator::<3>(8, 1);
        check_decimator::<4>(25, 1);
        check_decimator::<5>(16, 2);
        check_decimator::<6>(64, 2);
    }

    #[test]
    fn decimator_wraps_safely_at_full_scale() {
        // 16-bit full-scale DC, N = 4, R = 16: (RM)^N = 2^16, so the output needs 32
        // bits. i32 lanes wrap inside the integrators and still end exact.
        assert_eq!(cic_register_bits(4, 16, 1, 16), 32);
        let x = vec![I32::splat(-32768); 200];
        let mut d = CicDecimator::<I32, 4>::new(16, 1);
        let mut y = vec![I32::ZERO; 200];
        let got = d.process(&x, &mut y);
        // After the filter fills (N (RM - 1) inputs), every output is the DC gain times x.
        let full = (4usize * 15).div_ceil(16);
        for k in full..got {
            assert_eq!(y[k].extractv(0) as i64, -32768i64 * 65536, "{k}");
        }
    }

    #[test]
    fn interpolator_is_the_boxcar_cascade() {
        for (r, m) in [(2usize, 1usize), (5, 1), (8, 2)] {
            let h = boxcar_power(r * m, 3);
            let lanes: Vec<Vec<i64>> = (0..4).map(|l| ints(60, 12, 11 + l as u64)).collect();
            let x: Vec<I4> = (0..60).map(|i| I4::from_slice(&[lanes[0][i], lanes[1][i], lanes[2][i], lanes[3][i]])).collect();
            let mut d = CicInterpolator::<I4, 3>::new(r, m);
            let mut y = vec![I4::ZERO; 60 * r];
            d.process(&x[..17], &mut y);
            d.process(&x[17..], &mut y[17 * r..]);
            for lane in 0..4 {
                for t in 0..60 * r {
                    // upfirdn(h, x, R, 1): the stuffed sample t - j is x[(t - j) / R] when R divides it.
                    let want: i128 = (0..h.len())
                        .filter(|&j| j <= t && (t - j) % r == 0)
                        .map(|j| h[j] * lanes[lane][(t - j) / r] as i128)
                        .sum();
                    assert_eq!(y[t].extractv(lane) as i128, want, "R {r} M {m} lane {lane} t {t}");
                }
            }
        }
    }

    #[test]
    fn hogenauer_register_planning() {
        // Hogenauer 1981 decimator example: R = 25, N = 4, M = 1, 16 bits in and out:
        // B_max = 34, the stages drop 1, 6, 9, 13, 14, 15, 16, 17 bits and the output 19.
        assert_eq!(cic_register_bits(4, 25, 1, 16), 35);
        assert_eq!(cic_pruning::<f64>(4, 25, 1, 16, 16), vec![1, 6, 9, 13, 14, 15, 16, 17, 19]);
        // Lyons: 12-bit input, N = 3, R = 8: 21-bit registers.
        assert_eq!(cic_register_bits(3, 8, 1, 12), 21);
        // Hogenauer interpolator example: N = 4, M = 2, R = 512, 8 bits in.
        assert_eq!(cic_interpolator_bits(4, 512, 2, 8), vec![9, 10, 11, 12, 12, 21, 30, 39]);
    }
}

mod arbitrary_resampler {
    use thermite::prelude::*;
    use thermite_dsp::resample::ArbitraryResampler;

    type S = Vector<f64>;
    type V4 = thermite::backend::scalar::f64x4;
    const PI: f64 = std::f64::consts::PI;

    /// Runs `x` through a resampler in uneven blocks.
    fn run(r: &mut ArbitraryResampler<S>, x: &[f64]) -> Vec<f64> {
        let xs: Vec<S> = x.iter().map(|&v| S::splat(v)).collect();
        let mut y = vec![S::ZERO; r.max_outputs(x.len())];
        let (mut got, mut at) = (0, 0);
        let mut len = 1;
        while at < xs.len() {
            let n = len.min(xs.len() - at);
            got += r.process(&xs[at..at + n], &mut y[got..]);
            at += n;
            len = len * 3 % 97 + 1;
        }
        y[..got].iter().map(|v| v.extract::<0>()).collect()
    }

    #[test]
    fn tones_come_out_at_the_new_rate() {
        // A tone inside the passband, read at t_m = m / ratio input samples, against the
        // tone itself: the error is the design's ripple plus the table's interpolation
        // error, each about 10^(-A/20) (Kaiser's formula can miss A by a dB, so 3x).
        let att = 100.0;
        let bound = 3.0 * 10f64.powf(-att / 20.0);
        for ratio in [48000.0 / 44100.0, 44100.0 / 48000.0, 3.0, 1.0 / 3.3, 1.0, 0.5] {
            let mut r = ArbitraryResampler::<S>::new(ratio, att, 0.9);
            let low = 0.5 * f64::min(1.0, ratio);
            let f0 = 0.3 * low;
            let n = 4000;
            let x: Vec<f64> = (0..n).map(|i| (2.0 * PI * f0 * i as f64 + 0.4).sin()).collect();
            let y = run(&mut r, &x);
            let half = r.taps() / 2;
            // Output m needs inputs up to floor(t_m) + K/2, so the ones with t_m < n - K/2
            // exist (give or take the rounding of t_m at the boundary).
            let want_len = ((n - half) as f64 * ratio).ceil() as usize;
            assert!(y.len().abs_diff(want_len) <= 1, "{ratio}: {} {want_len}", y.len());
            let mut worst = 0.0f64;
            for (m, &v) in y.iter().enumerate() {
                let t = m as f64 / ratio;
                if t < r.taps() as f64 {
                    continue;
                }
                worst = worst.max((v - (2.0 * PI * f0 * t + 0.4).sin()).abs());
            }
            println!("ratio {ratio:.4}: {} taps, {} phases, worst {worst:.2e}", r.taps(), r.phases());
            assert!(worst < bound, "{ratio}: {worst}");
        }
    }

    #[test]
    fn downsampling_rejects_aliases() {
        // A tone above the output's Nyquist rate (ratio 1 / 3.3: Nyquist 0.1515 cycles per
        // input sample) leaves less than the stopband attenuation.
        let att = 90.0;
        let mut r = ArbitraryResampler::<S>::new(1.0 / 3.3, att, 0.9);
        for f in [0.16, 0.25, 0.4] {
            r.reset();
            let x: Vec<f64> = (0..6000).map(|i| (2.0 * PI * f * i as f64).sin()).collect();
            let y = run(&mut r, &x);
            let skip = r.taps();
            let peak = y[skip..].iter().fold(0.0f64, |m, v| m.max(v.abs()));
            println!("alias at {f}: {peak:.2e}");
            assert!(peak < 3.0 * 10f64.powf(-att / 20.0), "{f}: {peak}");
        }
    }

    #[test]
    fn lanes_and_blocks_do_not_matter() {
        let mut one = ArbitraryResampler::<S>::new(0.73, 80.0, 0.85);
        let mut four = ArbitraryResampler::<V4>::new(0.73, 80.0, 0.85);
        let sigs: Vec<Vec<f64>> = (0..4).map(|l| (0..900).map(|i| ((i * (7 + l) + 3) % 13) as f64 / 13.0 - 0.5).collect()).collect();
        let x: Vec<V4> = (0..900).map(|i| V4::from_slice(&[sigs[0][i], sigs[1][i], sigs[2][i], sigs[3][i]])).collect();
        let mut y = vec![V4::ZERO; four.max_outputs(900)];
        let got = four.process(&x, &mut y);
        for lane in 0..4 {
            one.reset();
            let want = run(&mut one, &sigs[lane]);
            assert_eq!(want.len(), got);
            for m in 0..got {
                assert_eq!(y[m].extractv(lane), want[m], "lane {lane} output {m}");
            }
        }
    }
}

mod cic_compensation {
    use thermite_dsp::resample::cic_compensator;
    const PI: f64 = std::f64::consts::PI;

    #[test]
    fn compensator_flattens_the_droop() {
        // N = 4, R = 16, M = 1: against the CIC's exact normalized response on a dense
        // grid, the compensator is within its deviation of the inverse over the passband,
        // so the cascade (CIC gain <= 1 there) is within it of 1.
        let (n, r, m) = (4, 16, 1);
        let c = cic_compensator::<thermite::Vector<f64>>(n, r, m, 31, 0.2, 0.3).expect("converges");
        let cic = |f: f64| -> f64 {
            if f == 0.0 {
                return 1.0;
            }
            ((PI * m as f64 * f).sin() / ((r * m) as f64 * (PI * m as f64 * f / r as f64).sin())).abs().powi(n as i32)
        };
        let amp = |f: f64| -> f64 {
            let a = (c.taps.len() - 1) as f64 / 2.0;
            c.taps.iter().enumerate().map(|(i, &h)| h * (2.0 * PI * f * (i as f64 - a)).cos()).sum()
        };
        let droop = -20.0 * cic(0.2).log10();
        let (mut fit, mut cascade) = (0.0f64, 0.0f64);
        for k in 0..=2000 {
            let f = 0.2 * k as f64 / 2000.0;
            fit = fit.max((amp(f) - 1.0 / cic(f)).abs());
            cascade = cascade.max((amp(f) * cic(f) - 1.0).abs());
        }
        println!("cic droop at 0.2: {droop:.3} dB; fit {fit:.2e}, cascade {cascade:.2e}, deviation {:.2e}", c.deviation);
        assert!(droop > 1.0);
        assert!(fit <= c.deviation * (1.0 + 1e-6) && cascade <= c.deviation * (1.0 + 1e-6), "{fit} {cascade}");
    }
}

mod arbitrary_resampler_f32 {
    use thermite::prelude::*;
    use thermite_dsp::resample::ArbitraryResampler;

    type F = Vector<f32>;

    #[test]
    fn f32_tones_come_out_at_the_new_rate() {
        // f32 lanes: the offset row is found by an exact ladder below the phase count, so
        // nothing passes 2^24. 70 dB design, f32 rounding over 2 K taps adds about 1e-6.
        let att = 70.0f32;
        let bound = 3.0 * 10f64.powf(-70.0 / 20.0) + 1e-5;
        for ratio in [44100.0f32 / 48000.0, 3.0, 0.4] {
            let mut r = ArbitraryResampler::<F>::new(ratio, att, 0.9);
            let low = 0.5 * f64::min(1.0, ratio as f64);
            let f0 = 0.3 * low;
            let x: Vec<F> = (0..3000).map(|i| F::splat((2.0 * std::f64::consts::PI * f0 * i as f64).sin() as f32)).collect();
            let mut y = vec![F::ZERO; r.max_outputs(x.len())];
            let got = r.process(&x, &mut y);
            assert!(got > 1000, "{ratio}: {got}");
            let mut worst = 0.0f64;
            for (m, v) in y[..got].iter().enumerate() {
                let t = m as f64 / ratio as f64;
                if t < r.taps() as f64 {
                    continue;
                }
                worst = worst.max((v.extract::<0>() as f64 - (2.0 * std::f64::consts::PI * f0 * t).sin()).abs());
            }
            println!("f32 ratio {ratio}: {} phases, worst {worst:.2e}", r.phases());
            assert!(worst < bound, "{ratio}: {worst}");
        }
    }
}

mod burg_covariance {
    use thermite_dsp::lpc::{burg, covariance};

    // statsmodels 0.14 `regression.linear_model.burg(x, order=4, demean=False)` on the
    // signal below: AR coefficients rho (x_t = sum rho_i x_{t-i} + e, so a = -rho). Its
    // error variance uses another normalization (see below).
    const BURG_RHO: [f64; 4] = [0.014162120224298327, 0.24553666908302313, 0.21048458734100028, -0.19845219747715168];

    fn sig() -> Vec<f64> {
        (0..400)
            .map(|i| {
                let t = i as f64;
                ((i * 7 + 3) % 17) as f64 / 17.0 - 0.5 + 0.4 * (0.37 * t).sin() + 0.2 * (1.9 * t + 1.0).sin()
            })
            .collect()
    }

    #[test]
    fn burg_matches_statsmodels_and_its_first_order_closed_form() {
        let x = sig();
        let p = burg::<f64, 4>(&x);
        for q in 0..4 {
            assert!((p.a[q] + BURG_RHO[q]).abs() < 1e-13, "{q}: {} {}", p.a[q], -BURG_RHO[q]);
            assert!(p.reflection[q].abs() < 1.0);
        }
        // The error follows MATLAB's arburg, mean(x^2) prod (1 - k^2). statsmodels reports the
        // final stage's mean squared residual over its N - P valid samples instead.
        let prod: f64 = p.reflection.iter().map(|k| 1.0 - k * k).product();
        let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
        assert!((p.error - ms * prod).abs() < 1e-15);
        // Order 1: k = -2 sum x_n x_{n-1} / sum (x_n^2 + x_{n-1}^2).
        let (mut num, mut den) = (0.0, 0.0);
        for n in 1..x.len() {
            num += x[n] * x[n - 1];
            den += x[n] * x[n] + x[n - 1] * x[n - 1];
        }
        let p1 = burg::<f64, 1>(&x);
        assert!((p1.a[0] + 2.0 * num / den).abs() < 1e-15);
    }

    #[test]
    fn covariance_recovers_an_exact_autoregression() {
        // x_n = -sum a_q x_{n-q} exactly after four free starting samples: the covariance
        // method's residual is zero, so it returns a exactly (to rounding).
        let a = [-1.2, 0.9, -0.35, 0.08];
        let mut x = vec![0.3, -0.7, 1.1, 0.2];
        for n in 4..200 {
            let v = -(0..4).map(|q| a[q] * x[n - 1 - q]).sum::<f64>();
            x.push(v);
        }
        let p = covariance::<f64, 4>(&x).expect("nonsingular");
        for q in 0..4 {
            assert!((p.a[q] - a[q]).abs() < 1e-10, "{q}: {}", p.a[q]);
        }
        assert!(p.error < 1e-20 * x.iter().map(|v| v * v).sum::<f64>());
        // Order 1: a = -sum x_n x_{n-1} / sum x_{n-1}^2 over n >= 1.
        let y = sig();
        let (mut num, mut den) = (0.0, 0.0);
        for n in 1..y.len() {
            num += y[n] * y[n - 1];
            den += y[n - 1] * y[n - 1];
        }
        let p1 = covariance::<f64, 1>(&y).expect("nonsingular");
        assert!((p1.a[0] + num / den).abs() < 1e-14);
    }
}

mod requantization {
    use thermite::prelude::*;
    use thermite_dsp::node::Node;
    use thermite_dsp::quantize::{NoiseShaper, Tpdf, quantize, sigma_delta_ntf};

    type S = Vector<f64>;

    #[test]
    fn tpdf_error_moments_do_not_depend_on_the_signal() {
        // Lipshitz-Wannamaker-Vanderkooy: total error mean 0, variance step^2 / 4, at any
        // input. N samples: the mean's standard error is (step / 2) / sqrt(N), and the sample
        // variance's relative standard error is below sqrt(2 / N) (kurtosis <= 3), 0.32%
        // here, with 5 sigma bounds.
        let step = 1.0 / 64.0;
        let n = 200_000usize;
        for frac in [0.0, 0.25, 0.37, 0.5, 0.9] {
            let x = frac * step + 0.3;
            let mut q = NoiseShaper::<S, 0>::new(S::splat(step), [], Some(Tpdf::seeded(S::splat(step), 11)));
            let (mut s1, mut s2) = (0.0, 0.0);
            for _ in 0..n {
                let e = q.tick(S::splat(x)).extract::<0>() - x;
                s1 += e;
                s2 += e * e;
            }
            let mean = s1 / n as f64;
            let var = s2 / n as f64 - mean * mean;
            let sigma = step / 2.0;
            println!("tpdf at {frac}: mean {:.2e} sigma, var / (step^2 / 4) - 1 = {:.2e}", mean / sigma, var / (sigma * sigma) - 1.0);
            assert!(mean.abs() < 5.0 * sigma / (n as f64).sqrt());
            assert!((var / (sigma * sigma) - 1.0).abs() < 5.0 * (2.0 / n as f64).sqrt());
        }
        // Without dither the error is a fixed function of the input.
        let mut q = NoiseShaper::<S, 0>::new(S::splat(step), [], None);
        let x = 0.3 + 0.25 * step;
        let e = q.tick(S::splat(x)).extract::<0>() - x;
        assert_eq!(e, quantize(S::splat(x), S::splat(step)).extract::<0>() - x);
    }

    #[test]
    fn error_feedback_shapes_a_bounded_error() {
        // y = x + NTF e with |e| <= step / 2 (+ the dither's step): recover e from y - x by
        // inverting the monic NTF recursively.
        let step = 1.0 / 32.0;
        for dither in [false, true] {
            let c = [-1.6, 0.9, -0.2];
            let d = dither.then(|| Tpdf::seeded(S::splat(step), 3));
            let mut q = NoiseShaper::<S, 3>::new(S::splat(step), c.map(S::splat), d);
            let mut e = vec![0.0f64; 0];
            let bound = step / 2.0 + if dither { step } else { 0.0 };
            for t in 0..5000 {
                let x = 0.7 * (0.013 * t as f64).sin();
                let y = q.tick(S::splat(x)).extract::<0>();
                let mut et = y - x;
                for k in 0..3 {
                    if t > k {
                        et -= c[k] * e[t - 1 - k];
                    }
                }
                assert!(et.abs() <= bound * (1.0 + 1e-9), "{dither} {t} {et}");
                e.push(et);
            }
        }
    }

    #[cfg(feature = "realfft")]
    #[test]
    fn sigma_delta_in_band_noise_follows_the_ntf() {
        // Orders 1 and 2, TPDF-dithered multi-level quantizer (white error, variance
        // step^2 / 4), oversampling R = 16: in-band noise power = sigma^2 (1 / pi)
        // int_0^{pi / R} (2 sin(w / 2))^{2L} dw (Simpson below). Welch over ~32 segments
        // and ~128 in-band bins: about 2% statistical error, 10% bound.
        use thermite_dsp::analysis::{Segments, welch};
        use thermite_dsp::conv::RealFft;
        use thermite_dsp::window::{Window, fill};
        let (step, r, n, seg) = (1.0 / 32.0, 16usize, 1usize << 16, 4096usize);
        let sigma2 = step * step / 4.0;
        let mut w = vec![0.0; seg];
        fill::<S>(Window::BlackmanHarris, &mut w, true);
        let mut fft = RealFft::<f64>::new(seg);
        for order in [1usize, 2] {
            let mut err = vec![0.0; n];
            if order == 1 {
                let mut q = NoiseShaper::<S, 1>::new(S::splat(step), sigma_delta_ntf::<S, 1>(), Some(Tpdf::seeded(S::splat(step), 5)));
                for t in 0..n {
                    let x = 0.5 * (2.0 * std::f64::consts::PI * 0.003 * t as f64).sin();
                    err[t] = q.tick(S::splat(x)).extract::<0>() - x;
                }
            } else {
                let mut q = NoiseShaper::<S, 2>::new(S::splat(step), sigma_delta_ntf::<S, 2>(), Some(Tpdf::seeded(S::splat(step), 5)));
                for t in 0..n {
                    let x = 0.5 * (2.0 * std::f64::consts::PI * 0.003 * t as f64).sin();
                    err[t] = q.tick(S::splat(x)).extract::<0>() - x;
                }
            }
            let mut psd = vec![0.0; seg / 2 + 1];
            welch(&err, &mut fft, &Segments::welch(&w, 1.0), &mut psd);
            let band = seg / (2 * r);
            let df = 1.0 / seg as f64;
            let measured: f64 = psd[..band].iter().sum::<f64>() * df;
            let m = 2000;
            let h = std::f64::consts::PI / r as f64 / m as f64;
            let f = |w: f64| (2.0 * (w / 2.0).sin()).powi(2 * order as i32);
            let mut s = f(0.0) + f(h * m as f64);
            for i in 1..m {
                s += f(i as f64 * h) * if i % 2 == 1 { 4.0 } else { 2.0 };
            }
            let theory = sigma2 * s * h / 3.0 / std::f64::consts::PI;
            let approx = sigma2 * std::f64::consts::PI.powi(2 * order as i32) / ((2 * order + 1) as f64 * (r as f64).powi(2 * order as i32 + 1));
            println!("sigma-delta order {order}: measured {measured:.3e}, theory {theory:.3e}, large-R formula {approx:.3e}");
            assert!((measured / theory - 1.0).abs() < 0.1, "{measured} {theory}");
        }
        // The NTF coefficients are the binomials of (1 - z^-1)^L.
        let c = sigma_delta_ntf::<S, 3>();
        assert_eq!(c.map(|v| v.extract::<0>()), [-3.0, 3.0, -1.0]);
    }
}

mod mls_taps_are_primitive {
    use thermite::prelude::*;
    use thermite_dsp::node::Node;
    use thermite_dsp::noise::{Mls, mls_taps};

    /// The register's recurrence: the new bit is the parity of the tapped bits, and bit i
    /// holds the bit inserted i + 1 steps ago, so b_t = sum_{i in taps} b_{t-1-i}: the
    /// characteristic polynomial x^n + sum_{i in taps} x^{n-1-i} over GF(2).
    fn poly(n: u32) -> u64 {
        let taps = mls_taps(n);
        let mut p = 1u64 << n;
        for i in 0..n {
            if taps >> i & 1 == 1 {
                p ^= 1 << (n - 1 - i);
            }
        }
        p
    }

    fn mulmod(a: u64, b: u64, p: u64, n: u32) -> u64 {
        let (mut r, mut a, mut b) = (0u64, a, b);
        while b != 0 {
            if b & 1 == 1 {
                r ^= a;
            }
            b >>= 1;
            a <<= 1;
            if a >> n & 1 == 1 {
                a ^= p;
            }
        }
        r
    }

    /// x^e mod p.
    fn powx(e: u64, p: u64, n: u32) -> u64 {
        let (mut r, mut base, mut e) = (1u64, 2u64 % p.max(2), e);
        if n == 1 {
            base = 1; // x = 1 mod (x + 1)
        }
        while e > 0 {
            if e & 1 == 1 {
                r = mulmod(r, base, p, n);
            }
            base = mulmod(base, base, p, n);
            e >>= 1;
        }
        r
    }

    fn prime_factors(mut v: u64) -> Vec<u64> {
        let mut f = Vec::new();
        let mut d = 2;
        while d * d <= v {
            if v.is_multiple_of(d) {
                f.push(d);
                while v.is_multiple_of(d) {
                    v /= d;
                }
            }
            d += 1;
        }
        if v > 1 {
            f.push(v);
        }
        f
    }

    #[test]
    fn every_tap_set_has_full_period() {
        // x has order 2^n - 1 modulo the polynomial (x^(2^n - 1) = 1 and x^((2^n - 1)/q)
        // != 1 for every prime q dividing it): the register cycles through every
        // nonzero state.
        for n in 1..=31u32 {
            let period = (1u64 << n) - 1;
            let p = poly(n);
            assert_eq!(powx(period, p, n), 1, "n {n}");
            for q in prime_factors(period) {
                if q != period {
                    assert_ne!(powx(period / q, p, n), 1, "n {n}, q {q}");
                }
            }
        }
        // The polynomial model against the node itself: for small n, the output repeats
        // after 2^n - 1 samples and not after any proper divisor.
        for n in 2..=14u32 {
            let period = (1usize << n) - 1;
            let mut m = Mls::<Vector<f64>>::new(n, 7);
            let out: Vec<f64> = (0..2 * period).map(|_| m.tick(Vector::<f64>::ZERO).extract::<0>()).collect();
            assert_eq!(out[..period], out[period..], "n {n}");
            for q in prime_factors(period as u64) {
                let d = period / q as usize;
                if d > 0 && d < period {
                    assert!((0..period).any(|t| out[t] != out[t + d]), "n {n} repeats after {d}");
                }
            }
        }
    }
}

mod decimate_stream_lanes {
    use thermite::prelude::*;
    use thermite_dsp::resample::{Extend, decimate_stream, upfirdn};

    #[test]
    fn time_in_lanes_decimation_equals_upfirdn() {
        let x: Vec<f64> = (0..503).map(|i| ((i * 13 + 5) % 29) as f64 / 29.0 - 0.5).collect();
        for (taps, m) in [(1usize, 1usize), (7, 2), (31, 3), (64, 4), (65, 5), (12, 7)] {
            let h: Vec<f64> = (0..taps).map(|k| ((k * 7 + 3) % 11) as f64 / 11.0 - 0.3).collect();
            let xs: Vec<Vector<f64>> = x.iter().map(|&v| Vector::<f64>::splat(v)).collect();
            let want: Vec<f64> = upfirdn(&h, &xs, 1, m, Extend::Constant(Vector::<f64>::ZERO)).iter().map(|v| v.extract::<0>()).collect();
            for got in [decimate_stream::<thermite::backend::scalar::f64x4>(&h, m, &x), decimate_stream::<Vector<f64>>(&h, m, &x)] {
                assert_eq!(got.len(), want.len());
                let worst = got.iter().zip(&want).fold(0.0f64, |a, (g, w)| a.max((g - w).abs()));
                assert!(worst < 1e-14, "{taps} {m}: {worst}");
            }
        }
    }
}

#[cfg(feature = "realfft")]
mod adaptive {
//! Adaptive filters (LMS family, inverse QR-RLS, partitioned-block FDAF) against
//! closed-form updates, steady-state theory, a direct least-squares solve, direct
//! convolution and a direct block-LMS implementation.

#![allow(clippy::needless_range_loop)]

use thermite::prelude::*;
use thermite_dsp::adaptive::{Constraint, Fdaf, Lms, LmsKind, Normalization, Rls};
use thermite_dsp::conv::RealFft;
use thermite_dsp::node::BlockSliceNode;

type S = Vector<f64>;
type S32 = Vector<f32>;
type V4 = thermite::backend::scalar::f64x4;
type F8 = thermite::backend::scalar::f32x8;

/// xorshift64 uniform in (0, 1].
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) + 1) as f64 / (1u64 << 53) as f64
    }

    /// Standard normal by Box-Muller.
    fn normal(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }

    fn normals(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.normal()).collect()
    }
}

/// `y[n] = sum_k h[k] x[n - k]`, zero history.
fn fir(x: &[f64], h: &[f64]) -> Vec<f64> {
    (0..x.len())
        .map(|n| (0..h.len().min(n + 1)).map(|k| h[k] * x[n - k]).sum())
        .collect()
}

fn norm2(v: &[f64]) -> f64 {
    v.iter().map(|a| a * a).sum()
}

/// `10 log10(||w - wo||^2 / ||wo||^2)`.
fn misalign_db(w: &[f64], wo: &[f64]) -> f64 {
    let d: Vec<f64> = w.iter().zip(wo).map(|(a, b)| a - b).collect();
    10.0 * (norm2(&d) / norm2(wo)).log10()
}

/// Interleaves `L` channels of length `n` into time-major rows.
fn interleave(ch: &[Vec<f64>]) -> Vec<f64> {
    let n = ch[0].len();
    (0..n * ch.len()).map(|i| ch[i % ch.len()][i / ch.len()]).collect()
}

// ---------------------------------------------------------------------------------------
// LMS family

/// One update of every rule from a known state against the rule written out here.
#[test]
fn lms_one_step_matches_update_rules() {
    let m = 5;
    let w0 = [0.3, -0.7, 0.2, 0.05, -0.4];
    let xs = [0.9, -1.3, 0.4, 2.1, -0.6, 0.75];
    let (d, mu, gamma, delta) = (0.37, 0.3, 0.2, 0.01);
    let sign = |v: f64| if v > 0.0 { 1.0 } else if v < 0.0 { -1.0 } else { 0.0 };
    for kind in [LmsKind::Lms, LmsKind::Nlms, LmsKind::SignError, LmsKind::SignData, LmsKind::SignSign] {
        let mut f = Lms::<S>::new(m, kind, mu);
        let mut buf = vec![0.0; f.buffer_len()];
        f.set_taps(&mut buf, 0, &w0);
        f.set_leakage(S::splat(gamma));
        f.set_regularization(S::splat(delta));
        for &x in &xs[..5] {
            f.filter(&mut buf, S::splat(x));
        }
        let (y, e) = f.adapt(&mut buf, S::splat(xs[5]), S::splat(d));
        // Regressor, newest first: u[k] = x(n - k).
        let u: Vec<f64> = (0..m).map(|k| xs[5 - k]).collect();
        let y_ref: f64 = (0..m).map(|k| w0[k] * u[k]).sum();
        let e_ref = d - y_ref;
        let p = norm2(&u);
        let g = match kind {
            LmsKind::Lms | LmsKind::SignData => mu * e_ref,
            LmsKind::Nlms => mu * e_ref / (p + delta),
            LmsKind::SignError | LmsKind::SignSign => mu * sign(e_ref),
        };
        let mut w = vec![0.0; m];
        f.taps(&buf, 0, &mut w);
        // A handful of roundings on O(1) terms.
        let tol = 1e-15;
        assert!((y.extractv(0) - y_ref).abs() < tol && (e.extractv(0) - e_ref).abs() < tol);
        for k in 0..m {
            let s = if matches!(kind, LmsKind::SignData | LmsKind::SignSign) { sign(u[k]) } else { u[k] };
            let w_ref = (1.0 - mu * gamma) * w0[k] + g * s;
            assert!((w[k] - w_ref).abs() < tol, "{kind:?} tap {k}: {} vs {w_ref}", w[k]);
        }
    }
}

/// Noiseless identification with NLMS: the misalignment contracts by about
/// `1 - mu (2 - mu) / M` per sample (white input), so after `n` samples it sits at the
/// rounding floor. Lanes with different signals equal one-lane runs.
#[test]
fn nlms_noiseless_identification_and_lanes() {
    let (m, n, mu) = (16, 3000, 1.0);
    let mut rng = Rng::new(1);
    let wo: Vec<Vec<f64>> = (0..4).map(|_| rng.normals(m)).collect();
    let xs: Vec<Vec<f64>> = (0..4).map(|_| rng.normals(n)).collect();
    let ds: Vec<Vec<f64>> = (0..4).map(|c| fir(&xs[c], &wo[c])).collect();

    let mut f4 = Lms::<V4>::new(m, LmsKind::Nlms, mu);
    let mut buf4 = vec![0.0; f4.buffer_len()];
    let mut e4 = vec![0.0; 4 * n];
    f4.run(&mut buf4, &interleave(&xs), &interleave(&ds), &mut e4);
    for c in 0..4 {
        let mut f = Lms::<S>::new(m, LmsKind::Nlms, mu);
        let mut buf = vec![0.0; f.buffer_len()];
        let mut e = vec![0.0; n];
        f.run(&mut buf, &xs[c], &ds[c], &mut e);
        let (mut w, mut w4) = (vec![0.0; m], vec![0.0; m]);
        f.taps(&buf, 0, &mut w);
        f4.taps(&buf4, c, &mut w4);
        // Contraction (1 - 1/16)^3000 ~ 1e-84: only rounding is left, a few ulps of
        // the O(1) taps.
        let worst = w.iter().zip(&wo[c]).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        println!("lane {c}: max tap error {worst:.2e}");
        assert!(worst < 1e-13);
        // Same arithmetic per lane.
        assert_eq!(w, w4, "lane {c} differs from its one-lane run");
        for t in 0..n {
            assert_eq!(e[t], e4[4 * t + c]);
        }
    }
}

/// Steady-state excess MSE of NLMS in white Gaussian input and noise: `zeta = mu
/// sigma_v^2 / (2 - mu)` (energy conservation with the separation assumption, A. H.
/// Sayed, "Fundamentals of Adaptive Filtering", 2003, ch. 6).
#[test]
fn nlms_steady_state_excess_mse() {
    let (m, n, skip, mu, sv) = (32, 200_000, 20_000, 0.5, 0.1);
    let zeta = excess_mse(LmsKind::Nlms, m, n, skip, mu, sv, 7);
    let zeta_th = mu * sv * sv / (2.0 - mu);
    println!("NLMS EMSE {zeta:.4e}, theory {zeta_th:.4e}, ratio {:.4}", zeta / zeta_th);
    // Sampling error: e_a^2 decorrelates over about M / (mu (2 - mu)) = 43 samples, so
    // 4 lanes x 180k samples give ~17k independent squares of a Gaussian: relative
    // standard error sqrt(2 / 17k) = 1.1%, 3 sigma 3.3%. The separation assumption
    // is O(1 / M) = 3%. 10% covers both.
    assert!((zeta / zeta_th - 1.0).abs() < 0.10);
}

/// Steady-state excess MSE of LMS (`w += mu e x`) in white Gaussian input: misadjustment
/// `eta / (1 - eta)`, `eta = sum_i mu lambda_i / (2 - 2 mu lambda_i)` (A. Feuer, E.
/// Weinstein, "Convergence analysis of LMS filters with uncorrelated Gaussian data",
/// IEEE Trans. ASSP 33(1), 1985, with their `2 mu` = our `mu`).
#[test]
fn lms_steady_state_excess_mse() {
    let (m, n, skip, sv) = (16, 200_000, 20_000, 0.1);
    let mu = 0.1 / m as f64;
    let eta = m as f64 * mu / (2.0 - 2.0 * mu);
    let zeta = excess_mse(LmsKind::Lms, m, n, skip, mu, sv, 11);
    let zeta_th = eta / (1.0 - eta) * sv * sv;
    println!("LMS EMSE {zeta:.4e}, theory {zeta_th:.4e}, ratio {:.4}", zeta / zeta_th);
    // e_a^2 decorrelates over 1 / (2 mu) = 80 samples: ~9k independent squares,
    // relative standard error 1.5%, 3 sigma 4.5%. The independence theory is accurate to
    // O(mu) = 1% here. 10% covers both.
    assert!((zeta / zeta_th - 1.0).abs() < 0.10);
}

/// Mean of `e_a^2 = (d_clean - y)^2` over 4 lanes after `skip` samples.
fn excess_mse(kind: LmsKind, m: usize, n: usize, skip: usize, mu: f64, sv: f64, seed: u64) -> f64 {
    let mut rng = Rng::new(seed);
    let wo = rng.normals(m);
    let xs: Vec<Vec<f64>> = (0..4).map(|_| rng.normals(n)).collect();
    let vs: Vec<Vec<f64>> = (0..4).map(|_| rng.normals(n).iter().map(|v| v * sv).collect()).collect();
    let ds: Vec<Vec<f64>> = (0..4)
        .map(|c| fir(&xs[c], &wo).iter().zip(&vs[c]).map(|(a, b)| a + b).collect())
        .collect();
    let mut f = Lms::<V4>::new(m, kind, mu);
    let mut buf = vec![0.0; f.buffer_len()];
    let mut e = vec![0.0; 4 * n];
    f.run(&mut buf, &interleave(&xs), &interleave(&ds), &mut e);
    let v = interleave(&vs);
    let ea: f64 = (4 * skip..4 * n).map(|i| (e[i] - v[i]).powi(2)).sum();
    ea / (4 * (n - skip)) as f64
}

/// Leakage with silent input: every update scales the taps by exactly `1 - mu gamma`.
#[test]
fn leaky_nlms_decays_geometrically_in_silence() {
    let (m, mu, gamma, steps) = (4, 0.5, 0.01, 1000usize);
    let w0 = [1.0, -2.0, 0.5, 3.0];
    let mut f = Lms::<S>::new(m, LmsKind::Nlms, mu);
    f.set_leakage(S::splat(gamma));
    let mut buf = vec![0.0; f.buffer_len()];
    f.set_taps(&mut buf, 0, &w0);
    let mut rng = Rng::new(3);
    for _ in 0..steps {
        let (_, e) = f.adapt(&mut buf, S::ZERO, S::splat(rng.normal()));
        assert!(e.extractv(0).is_finite());
    }
    let mut w = vec![0.0; m];
    f.taps(&buf, 0, &mut w);
    let a = (1.0 - mu * gamma).powi(steps as i32);
    for k in 0..m {
        // One rounding per step on each tap: relative error <= steps * eps.
        assert!((w[k] / (w0[k] * a) - 1.0).abs() < steps as f64 * f64::EPSILON);
    }
}

/// Silent and denormal-scale input, every rule, f32 with zero regularization: no NaN or
/// infinity, and silent input leaves the taps at zero.
#[test]
fn lms_zero_input_safety_f32() {
    for kind in [LmsKind::Lms, LmsKind::Nlms, LmsKind::SignError, LmsKind::SignData, LmsKind::SignSign] {
        let mut f = Lms::<F8>::new(8, kind, 0.5);
        f.set_regularization(F8::ZERO);
        let mut buf = vec![0.0f32; f.buffer_len()];
        let mut rng = Rng::new(5);
        for t in 0..2000 {
            let x = if t < 1000 { 0.0 } else { 1e-30 * rng.normal() as f32 };
            let d = 1e3 * rng.normal() as f32;
            let (y, e) = f.adapt(&mut buf, F8::splat(x), F8::splat(d));
            for l in 0..8 {
                assert!(y.extractv(l).is_finite() && e.extractv(l).is_finite(), "{kind:?} at {t}");
            }
            if t == 999 {
                assert!(buf[..8 * 8].iter().all(|&w| w == 0.0), "{kind:?} moved on silence");
            }
        }
        assert!(buf.iter().all(|w| w.is_finite()));
    }
}

/// NLMS identification in f32: the taps reach the f32 rounding floor.
#[test]
fn nlms_f32_identification() {
    let (m, n) = (12, 2000);
    let mut rng = Rng::new(9);
    let wo = rng.normals(m);
    let x = rng.normals(n);
    let d = fir(&x, &wo);
    let mut f = Lms::<S32>::new(m, LmsKind::Nlms, 1.0);
    let mut buf = vec![0.0f32; f.buffer_len()];
    let (x32, d32): (Vec<f32>, Vec<f32>) = (x.iter().map(|&v| v as f32).collect(), d.iter().map(|&v| v as f32).collect());
    let mut e = vec![0.0f32; n];
    f.run(&mut buf, &x32, &d32, &mut e);
    let mut w = vec![0.0f32; m];
    f.taps(&buf, 0, &mut w);
    let worst = w.iter().zip(&wo).map(|(&a, b)| (a as f64 - b).abs()).fold(0.0, f64::max);
    println!("f32 NLMS max tap error {worst:.2e}");
    // d was rounded to f32 (relative 6e-8 of |d| ~ ||wo||): the exact solution of the
    // rounded data is within ~ eps_f32 ||wo|| sqrt(M) ~ 1e-6 of wo, plus rounding in the
    // recursion of the same order.
    assert!(worst < 1e-5);
}

// ---------------------------------------------------------------------------------------
// RLS

/// Solves `a x = b` (dense, partial pivoting).
fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for c in 0..n {
        let p = (c..n).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs())).unwrap();
        a.swap(c, p);
        b.swap(c, p);
        for r in c + 1..n {
            let f = a[r][c] / a[c][c];
            for k in c..n {
                a[r][k] -= f * a[c][k];
            }
            b[r] -= f * b[c];
        }
    }
    let mut x = vec![0.0; n];
    for r in (0..n).rev() {
        let s: f64 = (r + 1..n).map(|k| a[r][k] * x[k]).sum();
        x[r] = (b[r] - s) / a[r][r];
    }
    x
}

/// The regularized exponentially weighted least squares taps after the first `n`
/// samples.
fn ls_taps(x: &[f64], d: &[f64], m: usize, n: usize, lambda: f64, delta: f64) -> Vec<f64> {
    let mut a = vec![vec![0.0; m]; m];
    let mut b = vec![0.0; m];
    let reg = delta * lambda.powi(n as i32);
    for i in 0..m {
        a[i][i] = reg;
    }
    for t in 0..n {
        let wgt = lambda.powi((n - 1 - t) as i32);
        let u: Vec<f64> = (0..m).map(|k| if t >= k { x[t - k] } else { 0.0 }).collect();
        for i in 0..m {
            for j in 0..m {
                a[i][j] += wgt * u[i] * u[j];
            }
            b[i] += wgt * u[i] * d[t];
        }
    }
    solve(a, b)
}

/// Inverse QR-RLS equals the direct solve of its least squares problem at every
/// checkpoint, from the underdetermined start (`n < M`, regularization decides) on,
/// with `lambda < 1` and `lambda = 1`. Four lanes equal one-lane runs.
#[test]
fn rls_equals_exponentially_weighted_least_squares() {
    let (m, n) = (6, 600);
    for (lambda, delta) in [(0.98, 0.5), (1.0, 2.0)] {
        let mut rng = Rng::new(21);
        let wo = rng.normals(m);
        let xs: Vec<Vec<f64>> = (0..4).map(|_| rng.normals(n)).collect();
        let ds: Vec<Vec<f64>> = (0..4)
            .map(|c| fir(&xs[c], &wo).iter().map(|v| v + 0.3 * rng.normal()).collect())
            .collect();
        let mut f4 = Rls::<V4>::new(m, lambda, delta);
        let mut buf4 = vec![0.0; f4.buffer_len()];
        let mut fs: Vec<(Rls<S>, Vec<f64>)> = (0..4)
            .map(|_| {
                let f = Rls::<S>::new(m, lambda, delta);
                let len = f.buffer_len();
                (f, vec![0.0; len])
            })
            .collect();
        let checkpoints = [1, 2, 3, 5, 10, 40, 200, 600];
        let mut worst: f64 = 0.0;
        for t in 0..n {
            let x4 = V4::from_slice(&[xs[0][t], xs[1][t], xs[2][t], xs[3][t]]);
            let d4 = V4::from_slice(&[ds[0][t], ds[1][t], ds[2][t], ds[3][t]]);
            let (_, e4) = f4.adapt(&mut buf4, x4, d4);
            for c in 0..4 {
                let (f, buf) = &mut fs[c];
                let (_, e) = f.adapt(buf, S::splat(xs[c][t]), S::splat(ds[c][t]));
                assert_eq!(e.extractv(0), e4.extractv(c), "lane {c} differs at {t}");
            }
            if checkpoints.contains(&(t + 1)) {
                for c in 0..4 {
                    let mut w = vec![0.0; m];
                    f4.taps(&buf4, c, &mut w);
                    let r = ls_taps(&xs[c], &ds[c], m, t + 1, lambda, delta);
                    let err = w.iter().zip(&r).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
                    worst = worst.max(err / norm2(&r).sqrt().max(1.0));
                }
            }
        }
        println!("lambda {lambda}: worst relative tap error {worst:.2e}");
        // The recursion is backward stable per step, and errors decay with lambda^k, so the
        // total is about M eps cond(Phi) / (1 - lambda) ~ 6 * 2.2e-16 * 10 * 50 ~ 7e-13
        // (cond(Phi) <= ~10 for this white input and delta. lambda = 1 over 600 steps
        // is the same order). 1e-10 leaves two orders for the constants.
        assert!(worst < 1e-10);
    }
}

/// f32 RLS over a long run stays at the f64 least squares solution, and long silence
/// (which grows the inverse correlation as `lambda^{-n}`, past f32 range after ~18k
/// samples at `lambda = 0.99`) leaves everything finite and still converging.
#[test]
fn rls_f32_long_run_and_silence() {
    let (m, lambda, delta) = (8, 0.99f64, 0.1f64);
    let mut rng = Rng::new(31);
    let wo = rng.normals(m);
    let n = 20_000;
    let x = rng.normals(n);
    let d: Vec<f64> = fir(&x, &wo).iter().map(|v| v + 0.1 * rng.normal()).collect();
    let (x32, d32): (Vec<f32>, Vec<f32>) = (x.iter().map(|&v| v as f32).collect(), d.iter().map(|&v| v as f32).collect());
    let mut f = Rls::<S32>::new(m, lambda as f32, delta as f32);
    let mut buf = vec![0.0f32; f.buffer_len()];
    let mut e = vec![0.0f32; n];
    f.run(&mut buf, &x32, &d32, &mut e);
    let mut w = vec![0.0f32; m];
    f.taps(&buf, 0, &mut w);
    // The reference solves the f32-rounded data in f64, over the last ~3000 samples
    // (older weights are below lambda^3000 = 1e-13).
    let (xr, dr): (Vec<f64>, Vec<f64>) = (x32.iter().map(|&v| v as f64).collect(), d32.iter().map(|&v| v as f64).collect());
    let k0 = n - 3000;
    let r = ls_taps(&xr[k0..], &dr[k0..], m, 3000, lambda, 0.0);
    let worst = w.iter().zip(&r).map(|(&a, b)| (a as f64 - b).abs()).fold(0.0, f64::max);
    println!("f32 RLS max tap error vs f64 LS {worst:.2e}");
    // M eps_f32 cond(Phi) / (1 - lambda) ~ 8 * 1.2e-7 * 2 * 100 ~ 2e-4.
    assert!(worst < 2e-4);
    // Ignoring the first k0 samples' prewindow: the solve above starts with zero
    // history, which changes only the first M rows at weight lambda^3000.

    let mut silent = Rls::<S32>::new(m, lambda as f32, delta as f32);
    let mut sbuf = vec![0.0f32; silent.buffer_len()];
    for _ in 0..40_000 {
        let (y, e) = silent.adapt(&mut sbuf, S32::ZERO, S32::splat(rng.normal() as f32));
        assert!(y.extractv(0).is_finite() && e.extractv(0).is_finite());
    }
    assert!(sbuf.iter().all(|v| v.is_finite()), "silence overflowed the factor");
    let n2 = 2000;
    let x2 = rng.normals(n2);
    let d2 = fir(&x2, &wo);
    for t in 0..n2 {
        silent.adapt(&mut sbuf, S32::splat(x2[t] as f32), S32::splat(d2[t] as f32));
    }
    silent.taps(&sbuf, 0, &mut w);
    let worst = w.iter().zip(&wo).map(|(&a, b)| (a as f64 - b).abs()).fold(0.0, f64::max);
    println!("f32 RLS after 40k silent samples: max tap error {worst:.2e}");
    // Noiseless data rounded to f32: the LS solution is wo to ~ eps_f32 ||wo|| sqrt(M),
    // the clamped factor acts as a regularization of delta eps_f32, negligible.
    assert!(worst < 2e-4);
}

// ---------------------------------------------------------------------------------------
// FDAF

type Fd4 = Fdaf<V4, RealFft<f64>>;

/// Runs whole blocks and returns (e, y).
fn fdaf_run<V: FloatVector<Element = f64>>(
    f: &mut Fdaf<V, RealFft<f64>>,
    buf: &mut [f64],
    x: &[f64],
    d: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let b = f.block();
    let mut e = vec![0.0; x.len()];
    let mut y = vec![0.0; x.len()];
    let (mut inp, mut out) = (vec![0.0; 2 * b], vec![0.0; 2 * b]);
    for k in 0..x.len() / b {
        for t in 0..b {
            inp[2 * t] = x[k * b + t];
            inp[2 * t + 1] = d[k * b + t];
        }
        f.process(buf, &inp, &mut out);
        for t in 0..b {
            e[k * b + t] = out[2 * t];
            y[k * b + t] = out[2 * t + 1];
        }
    }
    (e, y)
}

/// Frozen (`mu = 0`) filters of lengths that are not whole partitions, P = 1..4, and
/// an adapting one checked block by block: the output is the direct convolution of
/// the input with the weights held during the block.
#[test]
fn fdaf_output_is_direct_convolution() {
    let b = 16;
    let mut rng = Rng::new(41);
    for len in [5, 16, 23, 40, 61] {
        let h = rng.normals(len);
        let mut f = Fd4::with_real_fft(b, len, Constraint::Full, Normalization::PerBin, 0.0);
        let mut buf = vec![0.0; f.buffer_len()];
        f.set_weights(&mut buf, &h);
        let n = 20 * b;
        let x = rng.normals(n);
        let d = rng.normals(n);
        let (e, y) = fdaf_run(&mut f, &mut buf, &x, &d);
        let r = fir(&x, &h);
        let scale: f64 = h.iter().map(|v| v.abs()).sum::<f64>() * x.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        let worst = (0..n).map(|t| (y[t] - r[t]).abs()).fold(0.0, f64::max);
        println!("len {len} (P = {}): worst {:.2e} of scale {scale:.1}", f.parts(), worst);
        // Each output goes through two size-2B FFTs and a P-term product sum: error
        // <~ eps log2(2B) sum|h| max|x| ~ 1e-15 scale, 100x margin.
        assert!(worst < 1e-13 * scale);
        assert!((0..n).all(|t| (e[t] - (d[t] - y[t])).abs() <= 1e-15 * (1.0 + d[t].abs())));
    }

    // Adapting: compare each block with the weights read before it.
    let (len, n_blocks) = (48, 60);
    let wo = rng.normals(len);
    let x = rng.normals(n_blocks * b);
    let d = fir(&x, &wo);
    let mut f = Fd4::with_real_fft(b, len, Constraint::Full, Normalization::PerBin, 0.5);
    let mut buf = vec![0.0; f.buffer_len()];
    let mut w = vec![0.0; len];
    let mut worst: f64 = 0.0;
    for k in 0..n_blocks {
        f.weights(&mut buf, &mut w);
        let (_, y) = fdaf_run(&mut f, &mut buf, &x[k * b..(k + 1) * b], &d[k * b..(k + 1) * b]);
        let scale: f64 = w.iter().map(|v| v.abs()).sum::<f64>() * 5.0;
        for t in 0..b {
            let n = k * b + t;
            let r: f64 = (0..len.min(n + 1)).map(|j| w[j] * x[n - j]).sum();
            worst = worst.max((y[t] - r).abs() / scale.max(1e-300));
        }
    }
    println!("adapting: worst relative {worst:.2e}");
    // As above, plus the weight read-back's own inverse FFT (same order).
    assert!(worst < 1e-13);
}

/// Constrained, unnormalized: exactly block LMS (Shynk 1992, Table I), against a direct
/// time-domain block LMS: errors and final weights.
#[test]
fn fdaf_constrained_is_block_lms() {
    let (b, len, n_blocks) = (8, 32, 200);
    let mu = 0.2 / len as f64;
    let mut rng = Rng::new(43);
    let wo = rng.normals(len);
    let x = rng.normals(n_blocks * b);
    let d: Vec<f64> = fir(&x, &wo).iter().map(|v| v + 0.05 * rng.normal()).collect();

    let mut f = Fd4::with_real_fft(b, len, Constraint::Full, Normalization::None, mu);
    let mut buf = vec![0.0; f.buffer_len()];
    let (e, _) = fdaf_run(&mut f, &mut buf, &x, &d);
    let mut w = vec![0.0; len];
    f.weights(&mut buf, &mut w);

    let mut wr = vec![0.0; len];
    let mut er = vec![0.0; x.len()];
    for k in 0..n_blocks {
        for t in 0..b {
            let n = k * b + t;
            let y: f64 = (0..len.min(n + 1)).map(|j| wr[j] * x[n - j]).sum();
            er[n] = d[n] - y;
        }
        for j in 0..len {
            let g: f64 = (0..b)
                .filter(|&t| k * b + t >= j)
                .map(|t| er[k * b + t] * x[k * b + t - j])
                .sum();
            wr[j] += mu * g;
        }
    }
    let ew = (0..x.len()).map(|t| (e[t] - er[t]).abs()).fold(0.0, f64::max);
    let ww = w.iter().zip(&wr).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    println!("block LMS: max error diff {ew:.2e}, max weight diff {ww:.2e}");
    // FFT rounding ~ eps log2(2B) |w| per block, accumulated by the error recursion
    // with contraction ~ mu B sigma^2 = 0.05 per block: ~ 20 x 4 x 2.2e-16 x |w| (|w|
    // ~ 3) ~ 5e-14. 1e-11 leaves room for the constants.
    assert!(ew < 1e-11 && ww < 1e-11);
}

/// Misalignment of a noiseless identification at `checks` samples for NLMS and the
/// constrained, normalized FDAF, both against their white-input theory: per sample
/// `1 - mu (2 - mu) / M` for NLMS, and per block `1 - 2 mu B / M + mu^2 B (M + B + 1) / M^2`
/// for block NLMS (independence theory with `E[(sum_m x_m x_m^T)^2] = B (M + B + 1)
/// sigma^4 I`).
#[test]
fn fdaf_convergence_matches_nlms() {
    let (b, m, mu) = (16, 64, 0.1);
    let checks = [1024, 2048, 4096];
    let runs = 4;
    let mut nl = [0.0; 3];
    let mut fd = [0.0; 3];
    for seed in 0..runs {
        let mut rng = Rng::new(100 + seed);
        let wo = rng.normals(m);
        let n = *checks.last().unwrap();
        let x = rng.normals(n);
        let d = fir(&x, &wo);

        let mut f = Lms::<S>::new(m, LmsKind::Nlms, mu);
        let mut buf = vec![0.0; f.buffer_len()];
        let mut w = vec![0.0; m];
        let mut at = 0;
        for (i, &c) in checks.iter().enumerate() {
            let mut e = vec![0.0; c - at];
            f.run(&mut buf, &x[at..c], &d[at..c], &mut e);
            at = c;
            f.taps(&buf, 0, &mut w);
            nl[i] += misalign_db(&w, &wo) / runs as f64;
        }

        let mut g = Fd4::with_real_fft(b, m, Constraint::Full, Normalization::PerBin, mu);
        g.set_power_smoothing(1.0 - 1.0 / 64.0);
        let mut gbuf = vec![0.0; g.buffer_len()];
        let mut at = 0;
        for (i, &c) in checks.iter().enumerate() {
            fdaf_run(&mut g, &mut gbuf, &x[at..c], &d[at..c]);
            at = c;
            g.weights(&mut gbuf, &mut w);
            fd[i] += misalign_db(&w, &wo) / runs as f64;
        }
    }
    let (mf, bf) = (m as f64, b as f64);
    let per_sample = (1.0 - mu * (2.0 - mu) / mf).ln();
    let per_block = (1.0 - 2.0 * mu * bf / mf + mu * mu * bf * (mf + bf + 1.0) / (mf * mf)).ln() / bf;
    for i in 0..3 {
        let n = checks[i] as f64;
        let (tn, tf) = (10.0 * per_sample * n / 10f64.ln(), 10.0 * per_block * n / 10f64.ln());
        println!("n {n}: NLMS {:.2} dB (theory {tn:.2}), FDAF {:.2} dB (theory {tf:.2})", nl[i], fd[i]);
        // The theory neglects the spread of 1 / ||x||^2 and of the per-bin power estimate
        // (relative variance ~ (1 - beta) = 1.6%, which raises the effective step by about
        // that much) and O(mu^2) independence-theory terms: 5% of the exponent. The
        // misalignment of one run fluctuates by a fraction of a dB (64 modes, averaged
        // over 4 runs): 1 dB.
        assert!((nl[i] - tn).abs() < 0.05 * tn.abs() + 1.0);
        assert!((fd[i] - tf).abs() < 0.05 * tf.abs() + 1.0);
    }
}

/// Alternating constraint (4 partitions) and unconstrained (one partition, system no
/// longer than `B`, where Mansour-Gray's unconstrained filter has the true taps as its
/// unique zero-error point): noiseless identification reaches the true taps.
/// (Unconstrained with several partitions converges far more slowly: adjacent
/// partitions share a tap position and the circular wrap couples them.)
#[test]
fn fdaf_unconstrained_and_alternating_identify() {
    let (m, n_blocks) = (64, 1500);
    let mut rng = Rng::new(51);
    let wo = rng.normals(m);
    let x = rng.normals(n_blocks * 16);
    let d = fir(&x, &wo);
    for (c, b) in [(Constraint::Alternating, 16), (Constraint::None, 64)] {
        let n_blocks = n_blocks * 16 / b;
        let mut f = Fd4::with_real_fft(b, m, c, Normalization::PerBin, 0.5);
        let mut buf = vec![0.0; f.buffer_len()];
        let (e, _) = fdaf_run(&mut f, &mut buf, &x, &d);
        let tail = n_blocks * b - 50 * b..;
        let erle = 10.0 * (norm2(&d[tail.clone()]) / norm2(&e[tail])).log10();
        let mut w = vec![0.0; m];
        f.weights(&mut buf, &mut w);
        let mis = misalign_db(&w, &wo);
        println!("{c:?}: ERLE {erle:.1} dB, misalignment {mis:.1} dB");
        // Noiseless, system inside the model: the error decays geometrically to the
        // f64 rounding floor (~ -300 dB) at a rate ~ mu B / M per block (0.125 or
        // 0.5). 200 dB after 1500 or 375 blocks is far inside.
        assert!(erle > 200.0 && mis < -200.0);
    }
}

/// Silent and then denormal-scale input, every variant, f32 bins in 8 lanes: finite
/// outputs and weights. Silence leaves the weights at zero.
#[test]
fn fdaf_zero_input_safety_f32() {
    let (b, m) = (16, 48);
    for c in [Constraint::Full, Constraint::Alternating, Constraint::None] {
        for norm in [Normalization::PerBin, Normalization::None] {
            let mut f = Fdaf::<F8, RealFft<f32>>::with_real_fft(b, m, c, norm, 0.5).with_foreground();
            f.set_regularization(0.0);
            let mut buf = vec![0.0f32; f.buffer_len()];
            let mut rng = Rng::new(61);
            let (mut inp, mut out) = (vec![0.0f32; 2 * b], vec![0.0f32; 2 * b]);
            let mut w = vec![0.0f32; m];
            for k in 0..80 {
                for t in 0..b {
                    inp[2 * t] = if k < 40 { 0.0 } else { 1e-30 * rng.normal() as f32 };
                    inp[2 * t + 1] = 1e3 * rng.normal() as f32;
                }
                f.process(&mut buf, &inp, &mut out);
                assert!(out.iter().all(|v| v.is_finite()), "{c:?} {norm:?} block {k}");
                if k == 39 {
                    f.weights(&mut buf, &mut w);
                    assert!(w.iter().all(|&v| v == 0.0), "{c:?} {norm:?} moved on silence");
                }
            }
            assert!(buf.iter().all(|v| v.is_finite()), "{c:?} {norm:?}");
        }
    }
}

/// f32 instance: output equals the direct convolution (f64) of the f32 weights.
#[test]
fn fdaf_f32_output_is_direct_convolution() {
    let (b, len) = (32, 75);
    let mut rng = Rng::new(71);
    let h: Vec<f32> = rng.normals(len).iter().map(|&v| v as f32).collect();
    let mut f = Fdaf::<F8, RealFft<f32>>::with_real_fft(b, len, Constraint::Full, Normalization::PerBin, 0.0);
    let mut buf = vec![0.0f32; f.buffer_len()];
    f.set_weights(&mut buf, &h);
    let n = 10 * b;
    let x: Vec<f32> = rng.normals(n).iter().map(|&v| v as f32).collect();
    let (mut inp, mut out) = (vec![0.0f32; 2 * b], vec![0.0f32; 2 * b]);
    let hd: Vec<f64> = h.iter().map(|&v| v as f64).collect();
    let xd: Vec<f64> = x.iter().map(|&v| v as f64).collect();
    let r = fir(&xd, &hd);
    let scale: f64 = hd.iter().map(|v| v.abs()).sum::<f64>() * xd.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    let mut worst: f64 = 0.0;
    for k in 0..n / b {
        for t in 0..b {
            inp[2 * t] = x[k * b + t];
            inp[2 * t + 1] = 0.0;
        }
        f.process(&mut buf, &inp, &mut out);
        for t in 0..b {
            worst = worst.max((out[2 * t + 1] as f64 - r[k * b + t]).abs());
        }
    }
    println!("f32: worst {worst:.2e} of scale {scale:.1}");
    // eps_f32 log2(2B) sum|h| max|x| ~ 1.2e-7 * 6 = 7e-7 scale, 10x margin.
    assert!(worst < 7e-6 * scale);
}

/// Two filters: noiseless convergence reaches the foreground (copied from the
/// background), and a near-end burst in `d` disturbs only the background, so the foreground
/// keeps its taps through it while the background's misalignment jumps.
#[test]
fn fdaf_foreground_background() {
    let (b, m) = (16, 32);
    let mut rng = Rng::new(81);
    let wo = rng.normals(m);
    let n1 = 400 * b;
    let x = rng.normals(n1 + 40 * b);
    let mut d = fir(&x, &wo);
    let mut f = Fd4::with_real_fft(b, m, Constraint::Full, Normalization::PerBin, 0.5).with_foreground();
    let mut buf = vec![0.0; f.buffer_len()];
    fdaf_run(&mut f, &mut buf, &x[..n1], &d[..n1]);
    let (mut wb, mut wf) = (vec![0.0; m], vec![0.0; m]);
    f.weights(&mut buf, &mut wb);
    f.foreground_weights(&mut buf, &mut wf);
    let (mb, mf) = (misalign_db(&wb, &wo), misalign_db(&wf, &wo));
    println!("converged: background {mb:.1} dB, foreground {mf:.1} dB");
    // The foreground is a copy of the background from at most a few blocks earlier, at
    // a rate of ~ mu B / M = 0.25 per block: both far below -100 dB.
    assert!(mb < -100.0 && mf < -100.0);

    // A loud near-end burst (100x the echo) for 20 blocks.
    for t in n1..n1 + 20 * b {
        d[t] += 100.0 * rng.normal();
    }
    fdaf_run(&mut f, &mut buf, &x[n1..n1 + 20 * b], &d[n1..n1 + 20 * b]);
    f.weights(&mut buf, &mut wb);
    f.foreground_weights(&mut buf, &mut wf);
    let (mb2, mf2) = (misalign_db(&wb, &wo), misalign_db(&wf, &wo));
    println!("after burst: background {mb2:.1} dB, foreground {mf2:.1} dB");
    // During the burst the background's error is the burst plus its own misadjustment,
    // never below the foreground's (the burst alone), so no copy happens: the
    // foreground keeps its converged taps while the background, stepping on a
    // 40 dB louder error, is far off.
    assert!(mf2 < -100.0);
    assert!(mb2 > -20.0);
}
}

mod comms {
#![allow(clippy::needless_range_loop)]
// The mpmath tables keep every printed digit.
#![allow(clippy::excessive_precision)]

//! Phase 8 (comms) tests. Every expected value is derived: integer arithmetic, closed
//! forms of the linear loops, mpmath at 60 digits (values marked so), published tables
//! (Mueller and Muller 1976 Table I), or exact identities.

use thermite::prelude::*;
use thermite_dsp::comms::pulse::{
    gaussian_taps, gmsk_frequency_pulse, matched_filter, raised_cosine, raised_cosine_derivative, raised_cosine_taps,
    root_raised_cosine, root_raised_cosine_taps,
};
use thermite_dsp::comms::ted::{
    EarlyLate, Gardner, History, MuellerMuller, TimingErrorDetector, ZeroCrossing, gardner_gain, mueller_muller_gain,
    zero_crossing_gain,
};
use thermite_dsp::comms::{
    Agc, CubicLagrange, Interpolant, Interpolator, Nco, PiecewiseParabolic, Pll, SymbolSync, loop_gains, ratio_word,
};
use thermite_dsp::node::Node;

type V1 = Vector<f64>;
type F1 = Vector<f32>;
type V4 = thermite::backend::scalar::f64x4;

const TAU: f64 = 2.0 * std::f64::consts::PI;

// ---------------------------------------------------------------------------------
// Helpers: random numbers, complex arithmetic, textbook pulses.

struct SplitMix(u64);

impl SplitMix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn uniform(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn sign(&mut self) -> f64 {
        if self.next() >> 63 == 0 { 1.0 } else { -1.0 }
    }
    fn gauss(&mut self) -> f64 {
        let u = 1.0 - self.uniform();
        let v = self.uniform();
        (-2.0 * u.ln()).sqrt() * (TAU * v).cos()
    }
}

#[derive(Debug, Clone, Copy)]
struct C(f64, f64);

impl C {
    fn add(self, o: C) -> C {
        C(self.0 + o.0, self.1 + o.1)
    }
    fn sub(self, o: C) -> C {
        C(self.0 - o.0, self.1 - o.1)
    }
    fn mul(self, o: C) -> C {
        C(self.0 * o.0 - self.1 * o.1, self.0 * o.1 + self.1 * o.0)
    }
    fn div(self, o: C) -> C {
        let d = o.0 * o.0 + o.1 * o.1;
        C((self.0 * o.0 + self.1 * o.1) / d, (self.1 * o.0 - self.0 * o.1) / d)
    }
    fn powi(self, n: usize) -> C {
        let mut r = C(1.0, 0.0);
        for _ in 0..n {
            r = r.mul(self);
        }
        r
    }
}

fn sinc(x: f64) -> f64 {
    if x == 0.0 { 1.0 } else { (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x) }
}

/// Textbook raised cosine (T = 1), with its limit only at the exact singular point.
fn rc_ref(t: f64, b: f64) -> f64 {
    let den = 1.0 - (2.0 * b * t).powi(2);
    if den == 0.0 {
        std::f64::consts::FRAC_PI_4 * sinc(1.0 / (2.0 * b))
    } else {
        sinc(t) * (std::f64::consts::PI * b * t).cos() / den
    }
}

/// Textbook root raised cosine (T = 1, unit energy), limits only at the exact points.
fn rrc_ref(t: f64, b: f64) -> f64 {
    use std::f64::consts::PI;
    if t == 0.0 {
        return 1.0 - b + 4.0 * b / PI;
    }
    let den = 1.0 - (4.0 * b * t).powi(2);
    if den == 0.0 {
        let a = PI / (4.0 * b);
        return b / 2f64.sqrt() * ((1.0 + 2.0 / PI) * a.sin() + (1.0 - 2.0 / PI) * a.cos());
    }
    ((PI * t * (1.0 - b)).sin() + 4.0 * b * t * (PI * t * (1.0 + b)).cos()) / (PI * t * den)
}

/// Closed-loop poles of the second-order loop designed by `loop_gains`: the bilinear
/// images `z = (1 + q) / (1 - q)` of the analog poles, `q = s T / 2 = theta (-zeta +-
/// sqrt(zeta^2 - 1))`, `theta = Bn T / (zeta + 1 / (4 zeta)) = wn T / 2`.
fn bilinear_poles(bn_t: f64, zeta: f64) -> (C, C) {
    let theta = bn_t / (zeta + 1.0 / (4.0 * zeta));
    let disc = zeta * zeta - 1.0;
    let (q1, q2) = if disc >= 0.0 {
        let r = disc.sqrt();
        (C(theta * (-zeta + r), 0.0), C(theta * (-zeta - r), 0.0))
    } else {
        let r = (-disc).sqrt();
        (C(-theta * zeta, theta * r), C(-theta * zeta, -theta * r))
    };
    let one = C(1.0, 0.0);
    (one.add(q1).div(one.sub(q1)), one.add(q2).div(one.sub(q2)))
}

// ---------------------------------------------------------------------------------
// 8.1 NCO

#[test]
fn nco_u32_phase_is_exact_over_1e7_steps() {
    // round(7 * 2^32 / 1000), by integer arithmetic here.
    let want_inc = (((7u128 << 32) * 2 + 1000) / 2000) as u32;
    let inc = ratio_word::<F1>(7, 1000);
    assert_eq!(inc, want_inc);
    let p0 = 0x9E37_79B9u32;
    let mut nco = Nco::<F1>::from_words(Vector::splat(inc), Vector::splat(p0));
    let mut want = p0;
    let mut worst = 0f64;
    for n in 0..10_000_000u32 {
        assert_eq!(nco.phase_word().extract::<0>(), want, "step {n}");
        if n % 9973 == 0 {
            let (c, s) = nco.cos_sin();
            let a = TAU * want as f64 / 2f64.powi(32);
            worst = worst.max((c.extract::<0>() as f64 - a.cos()).abs()).max((s.extract::<0>() as f64 - a.sin()).abs());
        }
        nco.step();
        want = want.wrapping_add(inc);
    }
    // The f32 output reads the top 24 bits: phase error <= 2^-24 cycles = 3.7e-7 rad,
    // plus a few f32 ulps of the sine.
    println!("f32 NCO worst sin/cos error {worst:e}");
    assert!(worst < 6e-7);
}

#[test]
fn nco_u64_phase_is_exact_over_1e7_steps() {
    // round(-3 * 2^64 / 7) mod 2^64.
    let q = ((-3i128 << 64) * 2 + 7).div_euclid(14);
    let want_inc = q.rem_euclid(1i128 << 64) as u64;
    let inc = ratio_word::<V1>(-3, 7);
    assert_eq!(inc, want_inc);
    let p0 = 0x0123_4567_89AB_CDEFu64;
    let mut nco = Nco::<V1>::from_words(Vector::splat(inc), Vector::splat(p0));
    let mut want = p0;
    let mut worst = 0f64;
    for n in 0..10_000_000u64 {
        assert_eq!(nco.phase_word().extract::<0>(), want, "step {n}");
        if n % 9973 == 0 {
            let (c, s) = nco.cos_sin();
            // Exact angle reduced first: word / 2^64 cycles.
            let a = TAU * ((want >> 11) as f64 / 2f64.powi(53));
            worst = worst.max((c.extract::<0>() - a.cos()).abs()).max((s.extract::<0>() - a.sin()).abs());
        }
        nco.step();
        want = want.wrapping_add(inc);
    }
    // Both sides use the top 53 bits. The rest is a few ulps of each sine.
    println!("f64 NCO worst sin/cos error {worst:e}");
    assert!(worst < 4e-15);
}

#[test]
fn nco_frequency_rounding_and_mixing() {
    // 0.1 = m 2^-56 in f64, so 0.1 * 2^64 is the integer m 2^8: the word is exact.
    let nco = Nco::<V1>::new(V1::splat(0.1), V1::splat(-0.25));
    assert_eq!(nco.increment().extract::<0>(), (0.1f64 * 2f64.powi(64)) as u64);
    assert_eq!(nco.phase_word().extract::<0>(), 3u64 << 62);
    assert_eq!(nco.frequency().extract::<0>(), 0.1);
    assert_eq!(nco.phase().extract::<0>(), 0.75);
    // f32: 0.1f32 = m 2^-27, times 2^32 an integer.
    let nco = Nco::<F1>::new(F1::splat(0.1), F1::splat(0.5));
    assert_eq!(nco.increment().extract::<0>(), (0.1f32 as f64 * 2f64.powi(32)) as u32);
    assert_eq!(nco.phase_word().extract::<0>(), 1u32 << 31);
    // A negative frequency wraps: -0.375 cycles = 2^64 - 3 2^61.
    let nco = Nco::<V1>::new(V1::splat(-0.375), V1::splat(0.0));
    assert_eq!(nco.increment().extract::<0>(), (5u64) << 61);
    assert_eq!(nco.frequency().extract::<0>(), -0.375);

    // Mixing e^{j 2 pi (f n + theta)} down by an NCO at f leaves e^{j 2 pi theta},
    // mixing up again restores the input. f = 3/64 is exact in the word.
    let f = 3.0 / 64.0;
    let theta = 0.123;
    let mut down = Nco::<V1>::new(V1::splat(f), V1::splat(0.0));
    let mut up = Nco::<V1>::new(V1::splat(f), V1::splat(0.0));
    let mut worst = 0f64;
    for n in 0..5000 {
        let ph = TAU * ((f * n as f64) % 1.0 + theta);
        let (re, im) = (ph.cos(), ph.sin());
        let (yr, yi) = down.mix_down(V1::splat(re), V1::splat(im));
        worst = worst
            .max((yr.extract::<0>() - (TAU * theta).cos()).abs())
            .max((yi.extract::<0>() - (TAU * theta).sin()).abs());
        let (zr, zi) = up.mix_up(yr, yi);
        worst = worst.max((zr.extract::<0>() - re).abs()).max((zi.extract::<0>() - im).abs());
    }
    println!("mixing worst error {worst:e}");
    assert!(worst < 1e-14);
}

#[test]
fn nco_lanes_match_one_lane_runs() {
    let incs = [ratio_word::<V1>(1, 3), ratio_word::<V1>(-5, 17), ratio_word::<V1>(1, 1 << 20), 0x8000_0000_0000_0001];
    let phases = [0u64, 1 << 63, 12345, u64::MAX];
    type B4 = <V4 as FloatVectorWithBits>::Bits;
    let mut lanes = Nco::<V4>::from_words(B4::new(incs), B4::new(phases));
    let mut ones: Vec<Nco<V1>> = (0..4).map(|i| Nco::from_words(Vector::splat(incs[i]), Vector::splat(phases[i]))).collect();
    for _ in 0..20_000 {
        let (c, s) = lanes.tick_iq();
        for i in 0..4 {
            let (c1, s1) = ones[i].tick_iq();
            assert_eq!(c.extractv(i), c1.extract::<0>());
            assert_eq!(s.extractv(i), s1.extract::<0>());
        }
    }
    let mut node = lanes;
    node.reset();
    assert_eq!(node.phase_word().extractv(1), phases[1]);
    let x = Node::tick(&mut node, V4::ZERO);
    assert_eq!(x.extractv(1), -1.0);
}

// ---------------------------------------------------------------------------------
// 8.1 Loop gains and PLL

#[test]
fn loop_gains_make_the_bilinear_characteristic_polynomial() {
    // z^2 + (k1 + k2 - 2) z + 1 - k1 must have the bilinear poles of the analog loop.
    for &(bn, zeta) in &[(0.001, 0.5), (0.01, 0.7071), (0.05, 1.0), (0.1, 2.0), (0.02, 1.5)] {
        let g = loop_gains(bn, zeta, 1.0, 1.0);
        let (z1, z2) = bilinear_poles(bn, zeta);
        let sum = z1.add(z2);
        let prod = z1.mul(z2);
        assert!((sum.0 - (2.0 - g.proportional - g.integral)).abs() < 1e-14 && sum.1.abs() < 1e-14);
        assert!((prod.0 - (1.0 - g.proportional)).abs() < 1e-14 && prod.1.abs() < 1e-14);
        // Detector and oscillator gains divide both.
        let g2 = loop_gains(bn, zeta, 2.5, 0.5);
        assert!((g2.proportional * 1.25 - g.proportional).abs() < 1e-15);
        assert!((g2.integral * 1.25 - g.integral).abs() < 1e-15);
    }
}

/// Runs a PLL against `phase(n)` (cycles) and returns its errors.
fn pll_errors<V: FloatVectorWithBits + thermite::math::RealMathWithPolicy>(
    pll: &mut Pll<V>,
    n: usize,
    phase: impl Fn(usize) -> f64,
) -> Vec<f64>
where
    V::Element: Into<f64> + Lossy,
{
    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        let p = TAU * (phase(k) % 1.0);
        let re = V::splat(<V::Element as Lossy>::from_f64_lossy(p.cos()));
        let im = V::splat(<V::Element as Lossy>::from_f64_lossy(p.sin()));
        let (_, _, e) = pll.tick(re, im);
        out.push(e.extractv(0).into());
    }
    out
}

trait Lossy {
    fn from_f64_lossy(x: f64) -> Self;
}
impl Lossy for f64 {
    fn from_f64_lossy(x: f64) -> Self {
        x
    }
}
impl Lossy for f32 {
    fn from_f64_lossy(x: f64) -> Self {
        x as f32
    }
}

#[test]
fn pll_phase_step_matches_closed_form() {
    // Step of `delta` cycles at n = 0 against a loop at the input frequency: e_0 = delta,
    // e_1 = delta (1 - k1 - k2) = delta (z1 + z2 - 1), then e_n = c1 z1^n + c2 z2^n.
    let f0 = 3.0 / 256.0;
    let delta = 0.1;
    for &(bn, zeta) in &[(0.02, 0.7071), (0.05, 1.5), (0.01, 0.5)] {
        let (z1, z2) = bilinear_poles(bn, zeta);
        let e0 = C(delta, 0.0);
        let e1 = C(delta, 0.0).mul(z1.add(z2).sub(C(1.0, 0.0)));
        // c1 + c2 = e0, c1 z1 + c2 z2 = e1.
        let c1 = e1.sub(e0.mul(z2)).div(z1.sub(z2));
        let c2 = e0.sub(c1);
        let mut pll = Pll::<V1>::with_bandwidth(V1::splat(f0), V1::splat(0.0), bn, zeta);
        let errs = pll_errors(&mut pll, 2000, |n| f0 * n as f64 + delta);
        let mut worst = 0f64;
        for (n, &e) in errs.iter().enumerate() {
            let want = c1.mul(z1.powi(n)).add(c2.mul(z2.powi(n))).0;
            worst = worst.max((e - want).abs());
        }
        println!("PLL step bn={bn} zeta={zeta}: worst |e - closed form| = {worst:e}");
        // Rounding only: atan2 and the derotation to ~1e-16 per sample, summed through
        // a stable loop (sum |h| < 10).
        assert!(worst < 1e-13);
        // Locked: the error has decayed with the pole radius.
        let abs = |c: C| c.0.hypot(c.1);
        let left = abs(c1) * abs(z1).powi(1999) + abs(c2) * abs(z2).powi(1999);
        assert!(errs[1999].abs() <= left + 1e-13 && left < 1e-6);
        // f32: the derotation reads 24 bits of phase (6e-8 cycles), and the loop sums
        // errors with gain < 10.
        let mut pll = Pll::<F1>::with_bandwidth(F1::splat(f0 as f32), F1::splat(0.0), bn as f32, zeta as f32);
        let errs = pll_errors(&mut pll, 2000, |n| f0 * n as f64 + delta);
        let mut worst = 0f64;
        for (n, &e) in errs.iter().enumerate() {
            let want = c1.mul(z1.powi(n)).add(c2.mul(z2.powi(n))).0;
            worst = worst.max((e - want).abs());
        }
        println!("  f32: worst {worst:e}");
        assert!(worst < 2e-6);
    }
}

#[test]
fn pll_frequency_step_matches_closed_form_and_locks() {
    // Input at f0 + w against a loop at f0: E(z) = w z / ((z - z1)(z - z2)), so
    // e_n = w (z1^n - z2^n) / (z1 - z2), and the integrator ends at w.
    let f0 = 5.0 / 512.0;
    let w = 0.002;
    for &(bn, zeta) in &[(0.02, 0.7071), (0.04, 1.2)] {
        let (z1, z2) = bilinear_poles(bn, zeta);
        let mut pll = Pll::<V1>::with_bandwidth(V1::splat(f0), V1::splat(0.0), bn, zeta);
        let errs = pll_errors(&mut pll, 3000, |n| (f0 + w) * n as f64);
        let mut worst = 0f64;
        for (n, &e) in errs.iter().enumerate() {
            let want = C(w, 0.0).mul(z1.powi(n).sub(z2.powi(n))).div(z1.sub(z2)).0;
            worst = worst.max((e - want).abs());
        }
        println!("PLL ramp bn={bn} zeta={zeta}: worst {worst:e}");
        assert!(worst < 1e-13);
        // Locked: the tracked frequency is the input's (type 2, zero steady error).
        assert!((pll.frequency().extract::<0>() - (f0 + w)).abs() < 1e-13);
    }
}

#[test]
fn pll_lanes_match_one_lane_runs() {
    let f0 = [0.01, -0.03, 0.2, 0.0];
    let off = [0.1, -0.2, 0.3, 0.45];
    let mut lanes = Pll::<V4>::with_bandwidth(V4::new(f0), V4::ZERO, 0.03, 0.8);
    let mut ones: Vec<Pll<V1>> = (0..4).map(|i| Pll::with_bandwidth(V1::splat(f0[i]), V1::ZERO, 0.03, 0.8)).collect();
    for n in 0..3000 {
        let mut re = [0.0; 4];
        let mut im = [0.0; 4];
        for i in 0..4 {
            let p = TAU * (((f0[i] + 0.001 * i as f64) * n as f64 + off[i]) % 1.0);
            re[i] = p.cos();
            im[i] = p.sin();
        }
        let (yr, yi, e) = lanes.tick(V4::new(re), V4::new(im));
        for i in 0..4 {
            let (yr1, yi1, e1) = ones[i].tick(V1::splat(re[i]), V1::splat(im[i]));
            assert_eq!(yr.extractv(i), yr1.extract::<0>());
            assert_eq!(yi.extractv(i), yi1.extract::<0>());
            assert_eq!(e.extractv(i), e1.extract::<0>());
        }
    }
    for i in 0..4 {
        assert!((lanes.frequency().extractv(i) - (f0[i] + 0.001 * i as f64)).abs() < 1e-12);
    }
}

// ---------------------------------------------------------------------------------
// 8.1 AGC

#[test]
fn agc_log_gain_error_decays_geometrically() {
    // a = 1 and |x| = A: ln g_{n+1} - ln(R/A) = (1 - mu)(ln g_n - ln(R/A)) exactly.
    let (amp, target, mu) = (3.0f64, 0.5f64, 0.05f64);
    let mut agc = Agc::<V1>::new(V1::splat(target), V1::splat(mu), V1::ONE, V1::ONE, V1::splat(1e6));
    let goal = (target / amp).ln();
    let d0 = 0.0 - goal;
    let mut worst = 0f64;
    for n in 0..400 {
        let lg = agc.log_gain().extract::<0>();
        let want = goal + (1.0 - mu).powi(n) * d0;
        worst = worst.max((lg - want).abs());
        let p = TAU * 0.0731 * n as f64;
        let _ = agc.tick_iq(V1::splat(amp * p.cos()), V1::splat(amp * p.sin()));
    }
    println!("AGC log-gain worst error {worst:e}");
    // ln of a power formed from rounded samples: a few ulps per step, contracting.
    assert!(worst < 1e-13);
}

#[test]
fn agc_real_sinusoid_settles_to_target_rms() {
    // Real input A cos: power averaged by a one-pole (a = 0.01) settles where the mean
    // of y^2 is R^2, i.e. g = R / (A / sqrt 2). Ripple: the 2f component of y^2 passes
    // the one-pole with gain a / |1 - (1-a) e^{-j w}| ~ 0.016 at w = 2 pi / 10, so ln P
    // swings +-0.016, and the log-domain integrator (mu / 2 = 0.001 per sample) turns that
    // into ~3e-5 of log gain, and Jensen's bias of E[ln P] is ~ 0.016^2 / 4 = 7e-5.
    let (amp, target) = (2.0f64, 0.7f64);
    let mut agc = Agc::<V1>::new(V1::splat(target), V1::splat(0.002), V1::splat(0.01), V1::ONE, V1::splat(100.0));
    let mut tail = Vec::new();
    for n in 0..40_000 {
        let x = amp * (TAU * n as f64 / 20.0).cos();
        let y = Node::tick(&mut agc, V1::splat(x)).extract::<0>();
        if n >= 30_000 {
            tail.push(y * y);
        }
    }
    let rms = (tail.iter().sum::<f64>() / tail.len() as f64).sqrt();
    let g = agc.gain().extract::<0>();
    println!("AGC rms {rms} gain {g} want {}", target / (amp / 2f64.sqrt()));
    assert!((rms / target - 1.0).abs() < 2e-4);
    assert!((g * amp / 2f64.sqrt() / target - 1.0).abs() < 2e-4);
}

// ---------------------------------------------------------------------------------
// 8.2 Pulses

/// (beta, t, value) from mpmath at 60 digits, textbook formulas at the exact doubles.
const RRC_MP: &[(f64, f64, f64)] = &[
    (0.35, 0.7142857142857143, 0.26060346093755054047),
    (0.35, 0.7142857152857143, 0.26060345940344610415),
    (0.35, 0.7142857132857143, 0.26060346247165497834),
    (0.35, 0.7143857142857143, 0.26045005822713729952),
    (0.35, 0.7141857142857143, 0.26075687912007602089),
    (0.35, 0.1, 1.0726684532835676752),
    (0.35, 1.7, -0.04436088548239088035),
    (0.35, 3.3, -0.0051722246796856515624),
    (0.22, 1.1363636363636365, -0.15718426207720729586),
    (0.22, 1.1363636373636365, -0.15718426261421102714),
    (0.22, 1.1363636353636364, -0.1571842615402035617),
    (0.22, 1.1364636363636365, -0.15723794800782227574),
    (0.22, 1.1362636363636365, -0.15713054727006456825),
    (0.22, 0.1, 1.0400607315887408528),
    (0.22, 1.7, -0.090969258049984514176),
    (0.22, 3.3, -0.05018574379146112222),
    (0.5, 0.5, 0.57863246963255027959),
    (0.5, 0.500000001, 0.57863246784659235825),
    (0.5, 0.499999999, 0.57863247141850829969),
    (0.5, 0.5001, 0.57845387195166321281),
    (0.5, 0.4999, 0.57881106354100266173),
    (0.5, 0.1, 1.1095611856548013465),
    (0.5, 1.7, 0.001381021651670443407),
    (0.5, 3.3, 0.016793379350013697274),
];

/// (beta, t, value) from mpmath at 60 digits.
const RC_MP: &[(f64, f64, f64)] = &[
    (0.35, 1.4285714285714286, -0.17061238463181913484),
    (0.35, 1.4285714295714287, -0.17061238457501339841),
    (0.35, 1.4285714275714285, -0.17061238468862486955),
    (0.35, 1.4286714285714286, -0.17060669547470614702),
    (0.35, 1.4284714285714286, -0.17061805661950143087),
    (0.35, 0.3, 0.84958018985370940323),
    (0.35, 2.7, 0.036529235982948780564),
    (0.22, 2.272727272727273, 0.083132453178968445611),
    (0.22, 2.272727273727273, 0.083132453350404663957),
    (0.22, 2.272727271727273, 0.083132453007532226189),
    (0.22, 2.272827272727273, 0.083149591418827683678),
    (0.22, 2.2726272727272727, 0.083115304177991222364),
    (0.22, 0.3, 0.85490351355319351894),
    (0.22, 2.7, 0.067481667021994745439),
    (0.75, 0.6666666666666666, 0.32475952641916454138),
    (0.75, 0.6666666676666666, 0.32475952509940702241),
    (0.75, 0.6666666656666667, 0.32475952773892206174),
    (0.75, 0.6667666666666666, 0.32462755767472687244),
    (0.75, 0.6665666666666666, 0.32489150918328210147),
    (0.75, 0.3, 0.81846731501430905947),
    (0.75, 2.7, -0.0061732226013682318144),
];

/// (beta, t, g'(t)) from mpmath (numerical differentiation at 60 digits of a
/// singularity-free form where t is singular).
const DRC_MP: &[(f64, f64, f64)] = &[
    (0.0, 0.5, -1.2732395447351626862),
    (0.0, 1.0, -1.0),
    (0.0, 0.03, -0.098608403636004571645),
    (0.0, 1.3, -0.29976492342010233969),
    (0.0, -0.7, 1.3652403755203533241),
    (0.35, 0.5, -1.3085560557009883291),
    (0.35, 1.0, -0.89017745046969960465),
    (0.35, 0.03, -0.10545835310048458643),
    (0.35, 1.3, -0.19462570382983724012),
    (0.35, -0.7, 1.3467867214320389392),
    (0.35, 1.4285714285714286, 0.056805730870668178825),
    (0.5, 0.5, -1.3429496265407771746),
    (0.5, 1.0, -0.78539816339744830962),
    (0.5, 0.03, -0.11258679498877649992),
    (0.5, 1.3, -0.1079196358571302715),
    (0.5, -0.7, 1.3259173252469855782),
    (1.0, 1.0, -0.33333333333333333333),
    (1.0, 0.03, -0.1544961545227602649),
    (1.0, 1.3, 0.093316027858212395957),
    (1.0, -0.7, 1.1758686466600158419),
    (1.0, 0.5, -1.5),
    (0.22, 0.5, -1.2874632568058581458),
    (0.22, 1.0, -0.95549757288664339093),
    (0.22, 0.03, -0.10131495612413452871),
    (0.22, 1.3, -0.25544757211731311417),
    (0.22, -0.7, 1.3581447570117032441),
    (0.22, 2.272727272727273, 0.17143620469944267711),
];

#[test]
fn pulses_match_mpmath_at_and_near_singular_points() {
    let mut worst = [0f64; 3];
    for &(b, t, v) in RRC_MP {
        worst[0] = worst[0].max((root_raised_cosine(t, b) - v).abs());
        worst[0] = worst[0].max((root_raised_cosine(-t, b) - v).abs());
    }
    for &(b, t, v) in RC_MP {
        worst[1] = worst[1].max((raised_cosine(t, b) - v).abs());
        worst[1] = worst[1].max((raised_cosine(-t, b) - v).abs());
    }
    for &(b, t, v) in DRC_MP {
        worst[2] = worst[2].max((raised_cosine_derivative(t, b) - v).abs());
        worst[2] = worst[2].max((raised_cosine_derivative(-t, b) + v).abs());
    }
    println!("worst |err| rrc {:e} rc {:e} rc' {:e}", worst[0], worst[1], worst[2]);
    // Values below 1.2 from a handful of rounded operations (no cancellation): a few ulps.
    assert!(worst[0] < 2e-15);
    assert!(worst[1] < 2e-15);
    // The derivative's two-term sums cancel mildly near the sinc' series switch.
    assert!(worst[2] < 2e-14);
    // The textbook limits.
    use std::f64::consts::PI;
    for &b in &[0.0, 0.2, 0.35, 1.0] {
        assert!((root_raised_cosine(0.0, b) - (1.0 - b + 4.0 * b / PI)).abs() < 1e-15);
        assert_eq!(raised_cosine(0.0, b), 1.0);
    }
    // f32 instance at the same points: the inputs round to f32 (relative 6e-8), the
    // pulse slopes are below 1.5.
    let mut w32 = 0f64;
    for &(b, t, v) in RRC_MP {
        w32 = w32.max((root_raised_cosine(t as f32, b as f32) as f64 - v).abs());
    }
    for &(b, t, v) in RC_MP {
        w32 = w32.max((raised_cosine(t as f32, b as f32) as f64 - v).abs());
    }
    println!("f32 worst {w32:e}");
    assert!(w32 < 1e-6);
}

#[test]
fn raised_cosine_taps_have_exact_nyquist_zeros() {
    for &b in &[0.0, 0.22, 0.25, 0.35, 0.5, 1.0] {
        for &sps in &[2usize, 4, 8, 5] {
            let span = 12;
            let h = raised_cosine_taps(b, sps, span);
            let h32 = raised_cosine_taps(b as f32, sps, span);
            assert_eq!(h.len(), span * sps + 1);
            let c = span * sps / 2;
            assert_eq!(h[c], 1.0);
            assert_eq!(h32[c], 1.0);
            for k in 1..=span / 2 {
                assert_eq!(h[c + k * sps], 0.0, "beta {b} sps {sps} k {k}");
                assert_eq!(h[c - k * sps], 0.0);
                assert_eq!(h32[c + k * sps], 0.0);
            }
            for n in 0..h.len() {
                let t = (n as f64 - c as f64) / sps as f64;
                let r = rc_ref(t, b);
                // The textbook form cancels near 1/(2 beta). Away from there both agree.
                if (1.0 - (2.0 * b * t).abs()).abs() > 1e-3 {
                    assert!((h[n] - r).abs() < 4e-15, "beta {b} t {t}");
                }
            }
        }
    }
}

#[test]
fn rrc_self_convolution_is_raised_cosine_to_truncation() {
    // Sampled at sps > 1 + beta the RRC sequence is alias free, so sum_n h(n/sps)^2 =
    // sps int h^2 = sps, and the infinite unit-energy sequence g = h / sqrt(sps)
    // satisfies (g * g)[n] = rc(n / sps) exactly. Truncating to |n| <= L/2 and
    // renormalizing changes it by at most (2 s + s^2 + eps) / (1 - eps), eps = tail
    // energy fraction, s = sqrt(eps) (Cauchy-Schwarz on the tail terms).
    for &b in &[0.22, 0.35, 0.5, 1.0] {
        let (sps, span) = (8usize, 16usize);
        let h = root_raised_cosine_taps(b, sps, span);
        let energy: f64 = h.iter().map(|x| x * x).sum();
        assert!((energy - 1.0).abs() < 1e-14);
        assert_eq!(matched_filter(&h), h.iter().rev().copied().collect::<Vec<_>>());
        let half = (span * sps / 2) as i64;
        let mut inside = 0.0;
        for n in -half..=half {
            inside += rrc_ref(n as f64 / sps as f64, b).powi(2);
        }
        // Tail out to 4000 symbols plus the remainder bound sps / (3 pi^2 b^2 (M-1)^3)
        // from |h| <= 1 / (pi b t^2) there.
        let mut tail = 0.0;
        let m = 4000i64;
        for n in half + 1..=m * sps as i64 {
            tail += 2.0 * rrc_ref(n as f64 / sps as f64, b).powi(2);
        }
        tail += 2.0 * sps as f64 / (3.0 * std::f64::consts::PI.powi(2) * b * b * ((m - 1) as f64).powi(3));
        // Parseval check of the alias-free argument.
        assert!(((inside + tail) / sps as f64 - 1.0).abs() < 1e-9);
        let eps = tail / sps as f64;
        let s = eps.sqrt();
        let bound = (2.0 * s + s * s + eps) / (1.0 - eps) + 1e-14;
        let len = h.len();
        let mut worst = 0f64;
        for k in 0..2 * len - 1 {
            let mut acc = 0.0;
            for i in 0..len {
                if k >= i && k - i < len {
                    acc += h[i] * h[k - i];
                }
            }
            let t = (k as f64 - (len - 1) as f64) / sps as f64;
            worst = worst.max((acc - rc_ref(t, b)).abs());
        }
        println!("beta {b}: worst |h*h - rc| {worst:e}, bound {bound:e}");
        assert!(worst <= bound);
    }
}

#[test]
fn gaussian_and_gmsk_pulses() {
    // Gaussian lowpass: unit DC gain, |H(B)| / |H(0)| = 2^{-1/2} for the continuous
    // filter, and sampling at sps = 8 aliases by exp(-2 pi^2 sigma^2 sps^2 ...) ~ 0.
    for &bt in &[0.3, 0.5] {
        let (sps, span) = (8usize, 8usize);
        let h = gaussian_taps(bt, sps, span);
        let sum: f64 = h.iter().sum();
        assert!((sum - 1.0).abs() < 1e-14);
        let w = TAU * bt / sps as f64;
        let (mut re, mut im) = (0.0, 0.0);
        for (n, &x) in h.iter().enumerate() {
            re += x * (w * n as f64).cos();
            im -= x * (w * n as f64).sin();
        }
        let mag = re.hypot(im);
        println!("BT {bt}: |H(B)| = {mag}");
        // Truncation at +-4 symbols drops exp(-16 / (2 sigma^2)) < 1e-12 of the area.
        assert!((mag - 0.5f64.sqrt()).abs() < 1e-10);
    }
    // GMSK frequency pulse against mpmath erfc values at 60 digits.
    let mp: &[(f64, f64, f64)] = &[
        (0.3, 0.0, 0.37118934135034310859),
        (0.3, 0.25, 0.33477947383982991574),
        (0.3, 0.5, 0.24410743073334674007),
        (0.3, 1.0, 0.064234441874842595782),
        (0.3, 1.5, 0.0058910815308449205856),
        (0.3, 2.0, 0.00017088366909955970618),
        (0.5, 0.0, 0.47040091227041103346),
        (0.5, 0.25, 0.4124622995030148065),
        (0.5, 0.5, 0.24995974658103102813),
        (0.5, 1.0, 0.014799540083908193056),
        (0.5, 1.5, 0.000040253418957826193713),
        (0.5, 2.0, 3.7808862902140686726e-9),
    ];
    let (sps, span) = (4usize, 8usize);
    let mut worst = 0f64;
    for &bt in &[0.3, 0.5] {
        let g = gmsk_frequency_pulse(bt, sps, span);
        let c = span * sps / 2;
        for &(b, t, v) in mp {
            if b == bt {
                let n = c + (t * sps as f64) as usize;
                worst = worst.max((g[n] - v).abs());
                worst = worst.max((g[2 * c - n] - v).abs());
            }
        }
        // Shifts by whole symbols sum to 1/2 at every phase. Truncation at +-4 symbols
        // drops at most 2 Q(3.5 / sigma) / 2 <= exp(-(3.5/sigma)^2 / 2) / 2 < 1e-12.
        for p in 0..sps {
            let s: f64 = (0..=span).filter_map(|k| g.get(p + k * sps)).sum();
            assert!((s - 0.5).abs() < 2e-14, "phase {p}: {s}");
        }
    }
    println!("GMSK worst {worst:e}");
    // Romberg to 8 eps absolute.
    assert!(worst < 5e-15);
}

// ---------------------------------------------------------------------------------
// 8.3 Interpolators

fn weights<I: Interpolator>(mu: f64) -> [f64; 4] {
    let mut w = [0.0; 4];
    for i in 0..4 {
        let mut x = [V1::ZERO; 4];
        x[i] = V1::ONE;
        w[i] = I::interpolate(&x, V1::splat(mu)).extract::<0>();
    }
    w
}

#[test]
fn interpolator_properties() {
    for k in 0..=10 {
        let mu = k as f64 / 10.0;
        // Cubic Lagrange through nodes -1, 0, 1, 2 (textbook product form).
        let want = [
            -mu * (mu - 1.0) * (mu - 2.0) / 6.0,
            (mu + 1.0) * (mu - 1.0) * (mu - 2.0) / 2.0,
            -(mu + 1.0) * mu * (mu - 2.0) / 2.0,
            (mu + 1.0) * mu * (mu - 1.0) / 6.0,
        ];
        let w = weights::<CubicLagrange>(mu);
        // The crate's general Lagrange weights at delay 2 - mu from the newest sample.
        let lag = thermite_dsp::delay::lagrange::<V1, 4>(V1::splat(2.0 - mu));
        for i in 0..4 {
            assert!((w[i] - want[i]).abs() < 1e-15, "mu {mu}");
            assert!((lag[3 - i].extract::<0>() - want[i]).abs() < 1e-15);
        }
        // Piecewise parabolic, alpha = 1/2.
        let p = weights::<PiecewiseParabolic>(mu);
        let q = weights::<PiecewiseParabolic>(1.0 - mu);
        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-15);
        for i in 0..4 {
            assert!((p[i] - q[3 - i]).abs() < 1e-15, "symmetry");
        }
        // Exact on lines, cubic exact on cubics.
        let line = |t: f64| 0.3 - 1.7 * t;
        let cubic = |t: f64| 0.3 - 1.7 * t + 0.4 * t * t - 0.9 * t * t * t;
        let xs = |f: &dyn Fn(f64) -> f64| [V1::splat(f(-1.0)), V1::splat(f(0.0)), V1::splat(f(1.0)), V1::splat(f(2.0))];
        let pl = PiecewiseParabolic::interpolate(&xs(&line), V1::splat(mu)).extract::<0>();
        let cc = CubicLagrange::interpolate(&xs(&cubic), V1::splat(mu)).extract::<0>();
        assert!((pl - line(mu)).abs() < 1e-14);
        assert!((cc - cubic(mu)).abs() < 1e-14);
    }
    assert_eq!(weights::<PiecewiseParabolic>(0.0), [0.0, 1.0, 0.0, 0.0]);
    assert_eq!(weights::<PiecewiseParabolic>(1.0), [0.0, 0.0, 1.0, 0.0]);
    assert_eq!(weights::<CubicLagrange>(0.0), [0.0, 1.0, 0.0, 0.0]);
}

// ---------------------------------------------------------------------------------
// 8.3 Timing-error detectors

/// The noise-free sample of `sum_j a_j g(t - j)` (complex symbols), symbols within
/// `reach` of `t`.
fn pam(a: &[(f64, f64)], t: f64, b: f64, reach: i64) -> (f64, f64) {
    let c = t.round() as i64;
    let (mut re, mut im) = (0.0, 0.0);
    for j in (c - reach).max(0)..=(c + reach).min(a.len() as i64 - 1) {
        let g = rc_ref(t - j as f64, b);
        re += a[j as usize].0 * g;
        im += a[j as usize].1 * g;
    }
    (re, im)
}

/// Sum over |t| > reach of |g|: the truncation of `pam`, from |g| <= 1 / (pi t (4 b^2 t^2 - 1)).
fn pam_truncation(b: f64, reach: i64) -> f64 {
    let mut s = 0.0;
    for j in reach..20_000 {
        let t = j as f64;
        s += 2.0 / (std::f64::consts::PI * t * (4.0 * b * b * t * t - 1.0));
    }
    s
}

fn hist(y: [(f64, f64); 4]) -> History<V1> {
    let v = |p: (f64, f64)| (V1::splat(p.0), V1::splat(p.1));
    History {
        prev_mid: v(y[0]),
        prev: v(y[1]),
        mid: v(y[2]),
        cur: v(y[3]),
        ..History::zero()
    }
}

/// Exact Gardner S-curve sum_q g(tau + q - 1/2) [g(tau + q) - g(tau + q - 1)].
fn gardner_s(tau: f64, b: f64) -> f64 {
    (-400..=400)
        .map(|q| {
            let q = q as f64;
            rc_ref(tau + q - 0.5, b) * (rc_ref(tau + q, b) - rc_ref(tau + q - 1.0, b))
        })
        .sum()
}

#[test]
fn ted_s_curves_match_their_formulas() {
    let mut rng = SplitMix(7);
    let nsym = 6000;
    let reach = 40;
    for &b in &[0.35, 0.5, 1.0] {
        for &qpsk in &[false, true] {
            let a: Vec<(f64, f64)> = (0..nsym).map(|_| (rng.sign(), if qpsk { rng.sign() } else { 0.0 })).collect();
            let arms = if qpsk { 2.0 } else { 1.0 };
            for &tau in &[0.05, 0.1, 0.25, -0.15] {
                let mut sums = [[0.0f64; 2]; 4];
                let mut count = 0.0;
                for k in reach as usize + 2..nsym - reach as usize - 2 {
                    let k = k as f64;
                    let y = [
                        pam(&a, k - 1.5 + tau, b, reach),
                        pam(&a, k - 1.0 + tau, b, reach),
                        pam(&a, k - 0.5 + tau, b, reach),
                        pam(&a, k + tau, b, reach),
                    ];
                    let h = hist(y);
                    let e = [
                        Gardner.error(&h).extract::<0>(),
                        ZeroCrossing.error(&h).extract::<0>(),
                        EarlyLate.error(&h).extract::<0>(),
                        MuellerMuller.error(&h).extract::<0>(),
                    ];
                    for d in 0..4 {
                        sums[d][0] += e[d];
                        sums[d][1] += e[d] * e[d];
                    }
                    count += 1.0;
                }
                let g = |t: f64| rc_ref(t, b);
                let want = [
                    arms * gardner_s(tau, b),
                    arms * (g(tau - 0.5) - g(tau + 0.5)),
                    arms * (g(tau - 0.5) - g(tau + 0.5)),
                    arms * 0.5 * (g(tau - 1.0) - g(tau + 1.0)),
                ];
                let trunc = pam_truncation(b, reach);
                for d in 0..4 {
                    let mean = sums[d][0] / count;
                    let sd = (sums[d][1] / count - mean * mean).max(0.0).sqrt();
                    // Five standard errors of the mean, plus the truncation of the
                    // samples (each detector is at most quadratic in samples below 3).
                    let tol = 5.0 * sd / count.sqrt() + 12.0 * arms * trunc + 1e-12;
                    assert!(
                        (mean - want[d]).abs() <= tol,
                        "detector {d} beta {b} qpsk {qpsk} tau {tau}: {mean} vs {} (tol {tol:e})",
                        want[d]
                    );
                }
            }
        }
    }
}

#[test]
fn gardner_is_carrier_phase_independent() {
    // Appendix B: rotating I/Q by a fixed angle leaves every detector output unchanged.
    let mut rng = SplitMix(11);
    let a: Vec<(f64, f64)> = (0..400).map(|_| (rng.sign(), rng.sign())).collect();
    let (c, s) = (0.7f64.cos(), 0.7f64.sin());
    let rot = |p: (f64, f64)| (p.0 * c - p.1 * s, p.0 * s + p.1 * c);
    for k in 50..350 {
        let k = k as f64;
        let y = [
            pam(&a, k - 1.5 + 0.17, 0.5, 30),
            pam(&a, k - 1.0 + 0.17, 0.5, 30),
            pam(&a, k - 0.5 + 0.17, 0.5, 30),
            pam(&a, k + 0.17, 0.5, 30),
        ];
        let e0 = Gardner.error(&hist(y)).extract::<0>();
        let e1 = Gardner.error(&hist(y.map(rot))).extract::<0>();
        assert!((e0 - e1).abs() < 1e-14);
    }
}

#[test]
fn ted_gains_match_slopes_and_published_values() {
    // Gardner: K_D = 8 pi G_R, the slope of the exact S-curve at 0 and the exact-sum
    // slopes tabulated from Gardner's Appendix A (0.777516, 1.078011, 1.508494, 2.666667
    // at six decimals). Five-point difference with h = 1e-3: truncation h^4 S^(5) / 30 ~
    // 1e-11. At beta = 1 the textbook pulse is evaluated 2h from its 0/0 point, where it
    // loses eps / h of relative accuracy, ~1e-10 in the slope.
    for &(b, tab) in &[(0.25, 0.777516), (0.35, 1.078011), (0.5, 1.508494), (1.0, 2.666667)] {
        let h = 1e-3;
        let s = |t: f64| gardner_s(t, b);
        let slope = (8.0 * (s(h) - s(-h)) - (s(2.0 * h) - s(-2.0 * h))) / (12.0 * h);
        let k = gardner_gain(b);
        assert!((k - slope).abs() < 1e-8, "beta {b}: {k} vs slope {slope}");
        assert!((k - tab).abs() < 6e-7);
    }
    // Zero crossing: -2 g'(1/2), mpmath values of the closed form.
    for &(b, want) in &[(0.25f64, 2.58308055644169), (0.35, 2.61711211140198), (0.5, 2.68589925308155), (1.0, 3.0)] {
        assert!((zero_crossing_gain(b) - want).abs() < 1e-13);
    }
    // Mueller and Muller 1976, Table I: s(0) at three decimals.
    for &(b, s0) in &[(0.0f64, 1.000), (0.2, 0.963), (0.4, 0.858), (0.6, 0.702), (0.8, 0.519), (1.0, 0.333)] {
        let k = mueller_muller_gain(b);
        assert!((k - s0).abs() <= 5e-4, "beta {b}: {k} vs {s0}");
    }
    // The table's secant s(0.5) = |f(1/2)| / (1/2) of the S-curve f = (g(t-1) - g(t+1)) / 2.
    for &(b, s5) in &[(0.0f64, 0.849), (0.2, 0.826), (0.4, 0.762), (0.6, 0.675), (0.8, 0.582), (1.0, 0.500)] {
        let secant = raised_cosine(-0.5, b) - raised_cosine(1.5, b);
        assert!((secant - s5).abs() <= 6e-4, "beta {b}: secant {secant} vs {s5}");
    }
    // f32 instances.
    assert!((gardner_gain(0.35f32) - 1.078011).abs() < 1e-6);
    assert!((mueller_muller_gain(0.5f32) as f64 - std::f64::consts::FRAC_PI_4).abs() < 1e-6);
}

// ---------------------------------------------------------------------------------
// 8.3 Timing loop

/// A received stream: `sum_j a_j g(t - j)` sampled at `t_n = t0 + n / (sps (1 + eps))`,
/// plus white Gaussian noise of standard deviation `sigma` per arm.
struct Stream {
    re: Vec<f64>,
    im: Vec<f64>,
    t0: f64,
    ts: f64,
}

#[allow(clippy::too_many_arguments)]
fn stream(nsym: usize, b: f64, sps: f64, eps: f64, t0: f64, sigma: f64, qpsk: bool, seed: u64, reach: i64) -> Stream {
    let mut rng = SplitMix(seed);
    let a: Vec<(f64, f64)> = (0..nsym).map(|_| (rng.sign(), if qpsk { rng.sign() } else { 0.0 })).collect();
    let ts = 1.0 / (sps * (1.0 + eps));
    let n = ((nsym as f64 - 1.0 - t0) / ts) as usize;
    let mut re = Vec::with_capacity(n);
    let mut im = Vec::with_capacity(n);
    for i in 0..n {
        let (r, q) = pam(&a, t0 + i as f64 * ts, b, reach);
        re.push(r + sigma * rng.gauss());
        im.push(if qpsk { q + sigma * rng.gauss() } else { 0.0 });
    }
    Stream { re, im, t0, ts }
}

/// The timing error (symbols, wrapped to [-1/2, 1/2)) of each strobe.
fn run_sync<D: TimingErrorDetector<V1>>(sync: &mut SymbolSync<V1, D, CubicLagrange>, s: &Stream) -> Vec<f64> {
    let mut taus = Vec::new();
    for n in 0..s.re.len() {
        let outs: [Interpolant<V1>; 2] = sync.tick(V1::splat(s.re[n]), V1::splat(s.im[n]));
        for out in outs {
            if out.strobe.select(V1::ONE, V1::ZERO).extract::<0>() == 1.0 {
                let p = n as f64 - 2.0 + out.mu.extract::<0>();
                let t = s.t0 + p * s.ts;
                taus.push(t - t.round());
            }
        }
    }
    taus
}

/// Worst error of a cubic-Lagrange interpolant of `sum_j a_j g(t - j)` over unit
/// symbols: `max over mu and sampling phase of sum_j |L_mu g - g|`, plus the truncation.
fn interpolation_bound(b: f64, ts: f64, reach: i64) -> f64 {
    let mut worst = 0f64;
    for si in 0..64 {
        let s = si as f64 / 64.0;
        for mi in 0..=32 {
            let mu = mi as f64 / 32.0;
            let w = [
                -mu * (mu - 1.0) * (mu - 2.0) / 6.0,
                (mu + 1.0) * (mu - 1.0) * (mu - 2.0) / 2.0,
                -(mu + 1.0) * mu * (mu - 2.0) / 2.0,
                (mu + 1.0) * mu * (mu - 1.0) / 6.0,
            ];
            let mut e = 0.0;
            for j in -reach..=reach {
                let j = j as f64;
                let mut y = 0.0;
                for i in 0..4 {
                    y += w[i] * rc_ref(s + (i as f64 - 1.0) * ts - j, b);
                }
                e += (y - rc_ref(s + mu * ts - j, b)).abs();
            }
            worst = worst.max(e);
        }
    }
    worst + pam_truncation(b, reach)
}

/// The closed-loop response from input-referred detector noise to the timing error of
/// the linear loop model `tau_{k+1} = tau_k + w_k`, `w_k = -(K1 e_k + I_k)`, `e_k = K_D
/// (tau_k + n_k)`: `H(z) = ((k1 + k2) z - k1) / (z^2 + (k1 + k2 - 2) z + 1 - k1)`.
/// Returns (sum |h|, sum h^2).
fn loop_norms(k1: f64, k2: f64) -> (f64, f64) {
    let (mut h1, mut h2) = (0.0, 0.0);
    let (mut l1, mut l2) = (0.0, 0.0);
    for n in 0..200_000 {
        let x1 = if n == 1 { k1 + k2 } else { 0.0 };
        let x2 = if n == 2 { -k1 } else { 0.0 };
        let h = -(k1 + k2 - 2.0) * h1 - (1.0 - k1) * h2 + x1 + x2;
        l1 += f64::abs(h);
        l2 += h * h;
        h2 = h1;
        h1 = h;
    }
    (l1, l2)
}

#[test]
fn timing_loop_noiseless_recovers_offset_and_rate() {
    // Detectors with no self noise at lock for these pulses: Gardner and zero crossing
    // at full roll-off (the midpoint is (a_{k-1} + a_k) / 2 exactly), Mueller and Muller
    // with any Nyquist pulse. The only error left is interpolation (each sample within
    // E of the truth), which moves the detector by at most c E (c from the detector
    // formula, decisions correct). A linear loop turns that into |tau| <= sum|h| c E / K_D.
    let bn = 0.01;
    let zeta = 0.7071;
    let reach = 60;
    let cases: &[(&str, f64, f64)] = &[("gardner", 1.0, 8.0), ("zc", 1.0, 8.0), ("mm", 0.5, 8.0), ("mm", 0.5, 4.0)];
    for &(det, b, sps) in cases {
        for &(eps, t0) in &[(1e-3, -0.3), (-5e-4, 0.35), (0.0, 0.2)] {
            let s = stream(3000, b, sps, eps, t0, 0.0, false, 21, reach);
            let e_int = interpolation_bound(b, s.ts, reach);
            let (kd, c) = match det {
                "gardner" => (gardner_gain(b), 4.0 * e_int + 2.0 * e_int * e_int),
                "zc" => (zero_crossing_gain(b), 2.0 * e_int),
                _ => (mueller_muller_gain(b), e_int),
            };
            let g = loop_gains(bn, zeta, kd, 1.0);
            let (l1, _) = loop_norms(g.proportional * kd, g.integral * kd);
            let bound = l1 * c / kd;
            fn run<D: TimingErrorDetector<V1>>(d: D, sps: f64, bn: f64, zeta: f64, kd: f64, s: &Stream) -> (Vec<f64>, f64) {
                let mut sync = SymbolSync::<V1, D, CubicLagrange>::with_bandwidth(d, V1::splat(sps), V1::ZERO, bn, zeta, kd, V1::splat(0.2));
                let taus = run_sync(&mut sync, s);
                (taus, sync.rate_correction().extract::<0>())
            }
            let (taus, w) = match det {
                "gardner" => run(Gardner, sps, bn, zeta, kd, &s),
                "zc" => run(ZeroCrossing, sps, bn, zeta, kd, &s),
                _ => run(MuellerMuller, sps, bn, zeta, kd, &s),
            };
            let tail = &taus[taus.len() - 1200..];
            let worst = tail.iter().fold(0f64, |m, t| m.max(t.abs()));
            println!("{det} beta {b} sps {sps} eps {eps} t0 {t0}: max |tau| {worst:e}, bound {bound:e} (E {e_int:e}, sum|h| {l1:.3}), w {w:e}");
            assert!(worst <= bound, "{det}: {worst} > {bound}");
            // Strobe spacing is (1 + w) / (1 + eps) symbols, so w = (1 + eps)(1 + dtau) - 1
            // with |dtau| <= 2 max |tau|.
            assert!((w - eps).abs() <= (1.0 + eps) * 2.0 * bound + 1e-15, "{det}: w {w} eps {eps}");
        }
    }
}

#[test]
fn timing_loop_noisy_bpsk_qpsk_within_noise_bound() {
    // Mueller and Muller at sps = 4 (strobes four samples apart: the interpolants use
    // disjoint samples, so their noise is independent). Each strobe's noise has variance
    // sigma^2 sum w_i^2, between 0.64 sigma^2 (mu = 1/2) and sigma^2. The detector noise
    // (n_{k-1} a_k - n_k a_{k-1}) / 2 per arm is white (consecutive errors share n_k with
    // independent symbols a_{k-1}, a_{k+1}) with variance <= sigma^2 / 2. Through the
    // loop: var(tau) = sum h^2 var(z) / K_D^2, and the mean of N strobes has standard error
    // sqrt(var(z)) / (K_D sqrt N) (the loop has unit DC gain).
    let (b, sps, bn, zeta, sigma, reach) = (0.5, 4.0, 0.01, 0.7071, 0.1, 60);
    for &qpsk in &[false, true] {
        let arms = if qpsk { 2.0 } else { 1.0 };
        let kd = arms * mueller_muller_gain(b);
        let g = loop_gains(bn, zeta, kd, 1.0);
        let (l1, l2) = loop_norms(g.proportional * kd, g.integral * kd);
        for seed in [1u64, 2, 3] {
            let s = stream(5000, b, sps, 2e-4 * seed as f64, -0.25, sigma, qpsk, 100 + seed, reach);
            let e_int = interpolation_bound(b, s.ts, reach);
            let det = l1 * arms * e_int / kd;
            let var_z = arms * sigma * sigma / 2.0;
            let sd_pred = (l2 * var_z).sqrt() / kd;
            let mut sync = SymbolSync::<V1, _, CubicLagrange>::with_bandwidth(MuellerMuller, V1::splat(sps), V1::ZERO, bn, zeta, kd, V1::splat(0.2));
            let taus = run_sync(&mut sync, &s);
            let tail = &taus[taus.len() - 3000..];
            let n = tail.len() as f64;
            let mean = tail.iter().sum::<f64>() / n;
            let rms = (tail.iter().map(|t| (t - mean).powi(2)).sum::<f64>() / n).sqrt();
            let se = var_z.sqrt() / (kd * n.sqrt());
            println!("qpsk {qpsk} seed {seed}: mean {mean:+.2e} rms {rms:.3e}, predicted sd {sd_pred:.3e}, det bound {det:.1e}, rate {:.2e}", sync.rate_correction().extract::<0>());
            // The sample variance of a correlated series (correlation ~1/(4 Bn T) = 25
            // symbols, ~120 independent blocks) scatters by ~13%: allow 1.5x, and no
            // less than half the low-noise end (sqrt 0.64).
            assert!(rms <= 1.5 * sd_pred + det);
            assert!(rms >= 0.5 * 0.8 * sd_pred);
            assert!(mean.abs() <= det + 4.0 * se);
        }
    }
}

#[test]
fn timing_loop_lanes_match_one_lane_runs() {
    let (b, sps, reach) = (0.5, 4.0, 40);
    let params = [(1e-3, -0.3), (-2e-3, 0.1), (0.0, 0.45), (5e-4, -0.05)];
    let streams: Vec<Stream> = params.iter().enumerate().map(|(i, &(e, t0))| stream(800, b, sps, e, t0, 0.05, true, 40 + i as u64, reach)).collect();
    let n = streams.iter().map(|s| s.re.len()).min().unwrap();
    let kd = 2.0 * mueller_muller_gain(b);
    let offsets = V4::new([0.0, 0.5, 1.25, 2.0]);
    let mut lanes = SymbolSync::<V4, _, CubicLagrange>::with_bandwidth(MuellerMuller, V4::splat(sps), offsets, 0.02, 0.8, kd, V4::splat(0.2));
    let mut ones: Vec<SymbolSync<V1, _, CubicLagrange>> = (0..4)
        .map(|i| SymbolSync::with_bandwidth(MuellerMuller, V1::splat(sps), V1::splat(offsets.extractv(i)), 0.02, 0.8, kd, V1::splat(0.2)))
        .collect();
    let mut strobes = [0usize; 4];
    for k in 0..n {
        let re = V4::new([streams[0].re[k], streams[1].re[k], streams[2].re[k], streams[3].re[k]]);
        let im = V4::new([streams[0].im[k], streams[1].im[k], streams[2].im[k], streams[3].im[k]]);
        // sps = 4: the second slot never fills.
        let [o, o_second] = lanes.tick(re, im);
        assert!(o_second.valid.none());
        let valid = o.valid.select(V4::ONE, V4::ZERO);
        let strobe = o.strobe.select(V4::ONE, V4::ZERO);
        for i in 0..4 {
            let [o1, _] = ones[i].tick(V1::splat(streams[i].re[k]), V1::splat(streams[i].im[k]));
            assert_eq!(valid.extractv(i), o1.valid.select(V1::ONE, V1::ZERO).extract::<0>());
            assert_eq!(strobe.extractv(i), o1.strobe.select(V1::ONE, V1::ZERO).extract::<0>());
            assert_eq!(o.mu.extractv(i), o1.mu.extract::<0>());
            assert_eq!(o.re.extractv(i), o1.re.extract::<0>());
            assert_eq!(o.im.extractv(i), o1.im.extract::<0>());
            assert_eq!(o.error.extractv(i), o1.error.extract::<0>());
            strobes[i] += (strobe.extractv(i) == 1.0) as usize;
        }
    }
    // Every lane produced about one strobe per symbol.
    for i in 0..4 {
        assert!(strobes[i] > 700 && strobes[i] < 800, "lane {i}: {}", strobes[i]);
    }
    lanes.reset();
    let [o, _] = lanes.tick(V4::ZERO, V4::ZERO);
    assert!(o.valid.none());
}

#[test]
fn timing_loop_f32_instance() {
    // The noiseless Mueller-Muller case in f32: the same bound plus f32 rounding of the
    // samples and interpolants (~1e-7 relative, through 1 / K_D and sum |h|: < 1e-5).
    let (b, sps, bn, zeta, reach) = (0.5, 8.0, 0.01, 0.7071, 60);
    let s = stream(2500, b, sps, 1e-3, -0.3, 0.0, false, 5, reach);
    let kd = mueller_muller_gain(b);
    let e_int = interpolation_bound(b, s.ts, reach);
    let g = loop_gains(bn, zeta, kd, 1.0);
    let (l1, _) = loop_norms(g.proportional * kd, g.integral * kd);
    let bound = l1 * e_int / kd + 1e-5;
    let mut sync = SymbolSync::<F1, _, CubicLagrange>::with_bandwidth(MuellerMuller, F1::splat(sps as f32), F1::ZERO, bn as f32, zeta as f32, kd as f32, F1::splat(0.2));
    let mut taus = Vec::new();
    for n in 0..s.re.len() {
        let [out, _] = sync.tick(F1::splat(s.re[n] as f32), F1::ZERO);
        if out.strobe.select(F1::ONE, F1::ZERO).extract::<0>() == 1.0 {
            let p = n as f64 - 2.0 + out.mu.extract::<0>() as f64;
            let t = s.t0 + p * s.ts;
            taus.push(t - t.round());
        }
    }
    let worst = taus[taus.len() - 1000..].iter().fold(0f64, |m, t| m.max(t.abs()));
    println!("f32 MM: max |tau| {worst:e}, bound {bound:e}");
    assert!(worst <= bound);
}

#[test]
fn early_late_loop_locks() {
    // Early-late has self noise at every roll-off below 1 and a symbol of extra delay,
    // with a narrow loop (Bn T = 0.005) it must still pull in from 0.3 T. Its mean
    // timing at lock is zero by the odd symmetry of the S-curve. The bound here is the
    // pull-in, not the jitter: |mean tau| < 0.02 T, rms < 0.05 T.
    let (b, sps) = (0.5, 4.0);
    let s = stream(5000, b, sps, 3e-4, 0.3, 0.0, false, 77, 60);
    let kd = zero_crossing_gain(b);
    let mut sync = SymbolSync::<V1, _, CubicLagrange>::with_bandwidth(EarlyLate, V1::splat(sps), V1::ZERO, 0.005, 0.7071, kd, V1::splat(0.2));
    let taus = run_sync(&mut sync, &s);
    let tail = &taus[taus.len() - 2000..];
    let mean = tail.iter().sum::<f64>() / tail.len() as f64;
    let rms = (tail.iter().map(|t| (t - mean).powi(2)).sum::<f64>() / tail.len() as f64).sqrt();
    println!("early-late: mean {mean:e} rms {rms:e}");
    assert!(mean.abs() < 0.02 && rms < 0.05);
}
}

mod time_lanes {
    //! Time-in-lanes polyphase and CIC resampling, CIC sharpening and the non-recursive CIC,
    //! against `upfirdn`, the lanes = channels CIC filters, exact integer convolutions and the
    //! closed-form sharpened response.

    #![allow(clippy::needless_range_loop)]

    use thermite::prelude::*;
    use thermite_dsp::resample::{
        CicDecimator, CicFirDecimator, CicFirInterpolator, CicInterpolator, CicStreamDecimator, CicStreamInterpolator, Extend, SharpenedCicDecimator,
        StreamDecimator, StreamInterpolator, decimate_stream, interpolate_stream, upfirdn,
    };

    type S = Vector<f64>;
    type F4 = thermite::backend::scalar::f64x4;
    type F8 = thermite::backend::scalar::f32x8;
    type I4 = thermite::backend::scalar::i64x4;
    type W4 = thermite::backend::scalar::i32x4;
    type W8 = thermite::backend::scalar::i32x8;
    type W1 = Vector<i32>;

    fn signal(n: usize) -> Vec<f64> {
        (0..n).map(|i| ((i * 13 + 5) % 29) as f64 / 29.0 - 0.5).collect()
    }

    fn taps(k: usize) -> Vec<f64> {
        (0..k).map(|k| ((k * 7 + 3) % 11) as f64 / 11.0 - 0.3).collect()
    }

    /// `upfirdn(h, x, up, down)` in f64 through the lanes = channels reference.
    fn reference(h: &[f64], x: &[f64], up: usize, down: usize) -> Vec<f64> {
        let xs: Vec<S> = x.iter().map(|&v| S::splat(v)).collect();
        upfirdn(h, &xs, up, down, Extend::Constant(S::ZERO)).iter().map(|v| v.extract::<0>()).collect()
    }

    fn worst(a: &[f64], b: &[f64]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).fold(0.0f64, |w, (g, r)| w.max((g - r).abs()))
    }

    const SHAPES: [(usize, usize); 9] = [(1, 1), (7, 2), (31, 3), (64, 4), (65, 5), (12, 7), (5, 8), (16, 16), (40, 3)];

    // Each output sums at most ceil(K / L) <= 32 products of |h| <= 0.7 and |x| <= 0.5, so
    // the rounding error is below 32 * 2 eps * 0.35 ~ 5e-15 in f64, so 1e-14 leaves margin. In
    // f32 against an f64 reference of the f32-rounded data: 32 * 2 * 6e-8 * 0.35 ~ 1.3e-6.
    const TOL64: f64 = 1e-14;
    const TOL32: f64 = 2e-6;

    #[test]
    fn interpolate_stream_equals_upfirdn() {
        let x = signal(503);
        let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        let x32_64: Vec<f64> = x32.iter().map(|&v| v as f64).collect();
        let mut w64 = 0.0f64;
        let mut w32 = 0.0f64;
        for (k, l) in SHAPES {
            let h = taps(k);
            let want = reference(&h, &x, l, 1);
            for got in [interpolate_stream::<F4>(&h, l, &x), interpolate_stream::<S>(&h, l, &x)] {
                let e = worst(&got, &want);
                w64 = w64.max(e);
                assert!(e < TOL64, "{k} {l}: {e}");
            }
            let h32: Vec<f32> = h.iter().map(|&v| v as f32).collect();
            let want32 = reference(&h32.iter().map(|&v| v as f64).collect::<Vec<_>>(), &x32_64, l, 1);
            let got: Vec<f64> = interpolate_stream::<F8>(&h32, l, &x32).iter().map(|&v| v as f64).collect();
            let e = worst(&got, &want32);
            w32 = w32.max(e);
            assert!(e < TOL32, "f32 {k} {l}: {e}");
        }
        println!("interpolate_stream worst: f64 {w64:e}, f32 {w32:e}");
    }

    /// Block lengths that cross vector and phase boundaries, including empty blocks.
    fn blocks(total: usize) -> Vec<usize> {
        let mut out = Vec::new();
        let mut left = total;
        for len in [1usize, 2, 0, 17, 5, 100, 3, 64].iter().cycle() {
            if left == 0 {
                break;
            }
            let len = (*len).min(left);
            out.push(len);
            left -= len;
        }
        out
    }

    fn stream_decimate<V: FloatVector<Element = E>, E: Copy + Default>(h: &[E], m: usize, x: &[E]) -> Vec<E> {
        let mut d = StreamDecimator::<V>::new(h, m);
        // Flush with K - 1 zeros so the whole convolution comes out.
        let mut input = x.to_vec();
        input.extend(core::iter::repeat_n(E::default(), h.len() - 1));
        let mut y = vec![E::default(); input.len()];
        let (mut got, mut at) = (0, 0);
        for len in blocks(input.len()) {
            assert!(d.outputs_for(len) <= y.len() - got);
            got += d.process(&input[at..at + len], &mut y[got..]);
            at += len;
        }
        y.truncate(got);
        y
    }

    #[test]
    fn stream_decimator_in_blocks_equals_upfirdn() {
        let x = signal(503);
        let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        let x32_64: Vec<f64> = x32.iter().map(|&v| v as f64).collect();
        let mut w64 = 0.0f64;
        let mut w32 = 0.0f64;
        for (k, m) in SHAPES {
            let h = taps(k);
            let want = reference(&h, &x, 1, m);
            for got in [stream_decimate::<F4, f64>(&h, m, &x), stream_decimate::<S, f64>(&h, m, &x), decimate_stream::<F4>(&h, m, &x)] {
                let e = worst(&got, &want);
                w64 = w64.max(e);
                assert!(e < TOL64, "{k} {m}: {e}");
            }
            let h32: Vec<f32> = h.iter().map(|&v| v as f32).collect();
            let want32 = reference(&h32.iter().map(|&v| v as f64).collect::<Vec<_>>(), &x32_64, 1, m);
            let got: Vec<f64> = stream_decimate::<F8, f32>(&h32, m, &x32).iter().map(|&v| v as f64).collect();
            let e = worst(&got, &want32);
            w32 = w32.max(e);
            assert!(e < TOL32, "f32 {k} {m}: {e}");
        }
        println!("StreamDecimator worst: f64 {w64:e}, f32 {w32:e}");
    }

    fn stream_interpolate<V: FloatVector<Element = E>, E: Copy + Default>(h: &[E], l: usize, x: &[E]) -> Vec<E> {
        let mut d = StreamInterpolator::<V>::new(h, l);
        // ceil(K / L) - 1 trailing zeros complete the (n - 1) L + K outputs.
        let mut input = x.to_vec();
        input.extend(core::iter::repeat_n(E::default(), h.len().div_ceil(l) - 1));
        let mut y = vec![E::default(); input.len() * l];
        let mut at = 0;
        for len in blocks(input.len()) {
            d.process(&input[at..at + len], &mut y[at * l..]);
            at += len;
        }
        y
    }

    #[test]
    fn stream_interpolator_in_blocks_equals_upfirdn() {
        let x = signal(503);
        let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        let x32_64: Vec<f64> = x32.iter().map(|&v| v as f64).collect();
        let mut w64 = 0.0f64;
        let mut w32 = 0.0f64;
        for (k, l) in SHAPES {
            let h = taps(k);
            let want = reference(&h, &x, l, 1);
            for got in [stream_interpolate::<F4, f64>(&h, l, &x), stream_interpolate::<S, f64>(&h, l, &x)] {
                // Past the convolution's end the outputs are exactly zero (zero input).
                assert!(got[want.len()..].iter().all(|&v| v == 0.0), "{k} {l}");
                let e = worst(&got[..want.len()], &want);
                w64 = w64.max(e);
                assert!(e < TOL64, "{k} {l}: {e}");
            }
            let h32: Vec<f32> = h.iter().map(|&v| v as f32).collect();
            let want32 = reference(&h32.iter().map(|&v| v as f64).collect::<Vec<_>>(), &x32_64, l, 1);
            let got: Vec<f64> = stream_interpolate::<F8, f32>(&h32, l, &x32).iter().map(|&v| v as f64).collect();
            let e = worst(&got[..want32.len()], &want32);
            w32 = w32.max(e);
            assert!(e < TOL32, "f32 {k} {l}: {e}");
        }
        println!("StreamInterpolator worst: f64 {w64:e}, f32 {w32:e}");
    }

    // ---------------------------------------------------------------------------------------
    // CIC

    /// `(boxcar of rm)^n` as exact integers.
    fn boxcar_power(rm: usize, n: usize) -> Vec<i128> {
        let mut h = vec![1i128];
        for _ in 0..n {
            let mut next = vec![0i128; h.len() + rm - 1];
            for (i, &c) in h.iter().enumerate() {
                for k in 0..rm {
                    next[i + k] += c;
                }
            }
            h = next;
        }
        h
    }

    /// Deterministic integers in `-2^(bits-1) .. 2^(bits-1)`.
    fn ints(n: usize, bits: u32, seed: u64) -> Vec<i64> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let half = 1i64 << (bits - 1);
                ((s >> 20) as i64).rem_euclid(2 * half) - half
            })
            .collect()
    }

    /// `(h * x)_t` exactly, zero history.
    fn conv_at(h: &[i128], x: &[i64], t: usize) -> i128 {
        (0..h.len()).filter(|&j| j <= t && t - j < x.len()).map(|j| h[j] * x[t - j] as i128).sum()
    }

    /// The lanes = channels decimator on one stream (lane 0 of 1-lane i32 vectors).
    fn channel_decimate<const N: usize>(r: usize, m: usize, x: &[i32]) -> Vec<i32> {
        let xs: Vec<W1> = x.iter().map(|&v| W1::splat(v)).collect();
        let mut d = CicDecimator::<W1, N>::new(r, m);
        let mut y = vec![W1::ZERO; x.len()];
        let got = d.process(&xs, &mut y);
        y[..got].iter().map(|v| v.extract::<0>()).collect()
    }

    fn lane_decimate<V: NumericVector<Element = i32>, const N: usize>(r: usize, m: usize, x: &[i32]) -> Vec<i32> {
        let mut d = CicStreamDecimator::<V, N>::new(r, m);
        let mut y = vec![0i32; x.len()];
        let (mut got, mut at) = (0, 0);
        for len in blocks(x.len()) {
            assert!(d.outputs_for(len) <= y.len() - got);
            got += d.process(&x[at..at + len], &mut y[got..]);
            at += len;
        }
        y.truncate(got);
        y
    }

    fn check_lane_decimator<const N: usize>(r: usize, m: usize, bits: u32) {
        let x: Vec<i32> = ints(700, bits, 3 + r as u64).iter().map(|&v| v as i32).collect();
        let want = channel_decimate::<N>(r, m, &x);
        assert_eq!(want.len(), x.len().div_ceil(r));
        for got in [lane_decimate::<W8, N>(r, m, &x), lane_decimate::<W4, N>(r, m, &x), lane_decimate::<W1, N>(r, m, &x)] {
            assert_eq!(got, want, "N {N} R {r} M {m}");
        }
        // And the exact convolution, modulo 2^32.
        let h = boxcar_power(r * m, N);
        let x64: Vec<i64> = x.iter().map(|&v| v as i64).collect();
        for (k, &g) in want.iter().enumerate() {
            assert_eq!(g, conv_at(&h, &x64, k * r) as i32, "N {N} R {r} M {m} k {k}");
        }
    }

    #[test]
    fn time_in_lanes_cic_decimator_is_bit_identical() {
        // 12-bit data fits the registers for the small cases. The wide ones (N = 6, RM = 26
        // needs 6 log2 26 + 12 = 41 bits, and 16-bit full-scale N = 4, R = 16 needs exactly 32)
        // wrap, and every result still agrees modulo 2^32.
        check_lane_decimator::<1>(4, 1, 12);
        check_lane_decimator::<2>(1, 1, 12);
        check_lane_decimator::<3>(3, 2, 12);
        check_lane_decimator::<4>(16, 1, 16);
        check_lane_decimator::<5>(7, 1, 12);
        check_lane_decimator::<6>(13, 2, 12);
        check_lane_decimator::<2>(3, 1, 12);
    }

    fn check_lane_interpolator<const N: usize>(r: usize, m: usize) {
        let x: Vec<i32> = ints(150, 12, 9 + r as u64).iter().map(|&v| v as i32).collect();
        let xs: Vec<W1> = x.iter().map(|&v| W1::splat(v)).collect();
        let mut c = CicInterpolator::<W1, N>::new(r, m);
        let mut yc = vec![W1::ZERO; x.len() * r];
        c.process(&xs, &mut yc);
        let want: Vec<i32> = yc.iter().map(|v| v.extract::<0>()).collect();
        // upfirdn(h, x, R, 1) exactly, modulo 2^32.
        let h = boxcar_power(r * m, N);
        for t in 0..want.len() {
            let e: i128 = (0..h.len()).filter(|&j| j <= t && (t - j) % r == 0).map(|j| h[j] * x[(t - j) / r] as i128).sum();
            assert_eq!(want[t], e as i32, "reference N {N} R {r} t {t}");
        }
        fn run<V: NumericVector<Element = i32>, const N: usize>(r: usize, m: usize, x: &[i32]) -> Vec<i32> {
            let mut d = CicStreamInterpolator::<V, N>::new(r, m);
            let mut y = vec![0i32; x.len() * r];
            let mut at = 0;
            for len in blocks(x.len()) {
                d.process(&x[at..at + len], &mut y[at * r..]);
                at += len;
            }
            y
        }
        for got in [run::<W8, N>(r, m, &x), run::<W4, N>(r, m, &x), run::<W1, N>(r, m, &x)] {
            assert_eq!(got, want, "N {N} R {r} M {m}");
        }
    }

    #[test]
    fn time_in_lanes_cic_interpolator_is_bit_identical() {
        check_lane_interpolator::<1>(3, 1);
        check_lane_interpolator::<3>(2, 1);
        check_lane_interpolator::<3>(5, 1);
        check_lane_interpolator::<4>(8, 2);
        check_lane_interpolator::<2>(1, 1);
        check_lane_interpolator::<5>(9, 1);
    }

    /// Four channels of the same length as `I4` frames.
    fn frames(lanes: &[Vec<i64>]) -> Vec<I4> {
        (0..lanes[0].len()).map(|i| I4::from_slice(&[lanes[0][i], lanes[1][i], lanes[2][i], lanes[3][i]])).collect()
    }

    fn check_fir_form(n: usize, factors: &[usize], m: usize, bits: u32) {
        let r: usize = factors.iter().product();
        // i32 lanes: compare with the recursive CIC (any wrapping agrees modulo 2^32).
        let x: Vec<i32> = ints(600, bits, 21 + r as u64).iter().map(|&v| v as i32).collect();
        let xs: Vec<W4> = x.as_chunks::<4>().0.iter().map(|c| W4::from_slice(c)).collect();
        // Each 4-lane frame here is four channels. Run the same frames through both.
        macro_rules! recursive {
            ($n:literal) => {{
                let mut d = CicDecimator::<W4, $n>::new(r, m);
                let mut y = vec![W4::ZERO; xs.len()];
                let got = d.process(&xs, &mut y);
                y.truncate(got);
                y
            }};
        }
        let want = match n {
            2 => recursive!(2),
            3 => recursive!(3),
            4 => recursive!(4),
            5 => recursive!(5),
            6 => recursive!(6),
            _ => unreachable!(),
        };
        let mut d = CicFirDecimator::<W4>::new(n, factors, m);
        assert_eq!(d.factor(), r);
        let mut y = vec![W4::ZERO; xs.len()];
        let (mut got, mut at) = (0, 0);
        for len in blocks(xs.len()) {
            got += d.process(&xs[at..at + len], &mut y[got..]);
            at += len;
        }
        assert_eq!(got, want.len(), "N {n} {factors:?}");
        for k in 0..got {
            for lane in 0..4 {
                assert_eq!(y[k].extractv(lane), want[k].extractv(lane), "N {n} {factors:?} M {m} k {k} lane {lane}");
            }
        }
    }

    #[test]
    fn non_recursive_cic_equals_recursive() {
        // Power-of-two binomial stages, mixed factors, and the delay folded into the last.
        check_fir_form(4, &[2, 2, 2, 2], 1, 16);
        check_fir_form(3, &[3, 5], 1, 12);
        check_fir_form(5, &[4, 2, 2], 2, 12);
        check_fir_form(2, &[7], 1, 12);
        check_fir_form(6, &[2, 3, 2], 2, 12);
    }

    #[test]
    fn non_recursive_cic_is_the_boxcar_cascade() {
        // Exact integers (i64 lanes, no wrap: 4 log2 32 + 12 = 32 bits) against the
        // convolution with (boxcar 32)^4, every 16th sample.
        let (n, r, m) = (4usize, 16usize, 2usize);
        let h = boxcar_power(r * m, n);
        let lanes: Vec<Vec<i64>> = (0..4).map(|l| ints(400, 12, 40 + l)).collect();
        let mut d = CicFirDecimator::<I4>::new(n, &[2, 2, 2, 2], m);
        let mut y = vec![I4::ZERO; 400];
        let got = d.process(&frames(&lanes), &mut y);
        assert_eq!(got, 25);
        for lane in 0..4 {
            for k in 0..got {
                assert_eq!(y[k].extractv(lane) as i128, conv_at(&h, &lanes[lane], k * r), "lane {lane} k {k}");
            }
        }
    }

    /// The sharpened taps `3 G z^-tau h^2 - 2 h^3`, written out from the definition.
    fn sharpened_taps(n: usize, r: usize, m: usize) -> Vec<i128> {
        let rm = r * m;
        let g = (rm as i128).pow(n as u32);
        let h2 = boxcar_power(rm, 2 * n);
        let h3 = boxcar_power(rm, 3 * n);
        let tau = n * (rm - 1) / 2;
        let mut hs: Vec<i128> = h3.iter().map(|&c| -2 * c).collect();
        for (i, &c) in h2.iter().enumerate() {
            hs[i + tau] += 3 * g * c;
        }
        hs
    }

    fn run_sharpened<const N: usize>(r: usize, m: usize, x: &[I4]) -> Vec<I4> {
        let mut d = SharpenedCicDecimator::<I4, N>::new(r, m);
        let mut y = vec![I4::ZERO; x.len()];
        let (mut got, mut at) = (0, 0);
        for len in blocks(x.len()) {
            got += d.process(&x[at..at + len], &mut y[got..]);
            at += len;
        }
        y.truncate(got);
        y
    }

    fn check_sharpened<const N: usize>(r: usize, m: usize) {
        let hs = sharpened_taps(N, r, m);
        // DC gain G^3: 3 G G^2 - 2 G^3.
        assert_eq!(hs.iter().sum::<i128>(), ((r * m) as i128).pow(3 * N as u32));
        let lanes: Vec<Vec<i64>> = (0..4).map(|l| ints(300, 12, 60 + l)).collect();
        let y = run_sharpened::<N>(r, m, &frames(&lanes));
        assert_eq!(y.len(), 300usize.div_ceil(r));
        for lane in 0..4 {
            for k in 0..y.len() {
                // Modulo 2^64 (the i64 lanes may wrap for the larger filters).
                assert_eq!(y[k].extractv(lane), conv_at(&hs, &lanes[lane], k * r) as i64, "N {N} R {r} M {m} lane {lane} k {k}");
            }
        }
    }

    #[test]
    fn sharpened_cic_is_the_sharpened_filter() {
        check_sharpened::<1>(5, 1);
        check_sharpened::<2>(8, 1);
        check_sharpened::<3>(5, 1);
        check_sharpened::<2>(3, 2);
        check_sharpened::<4>(16, 1);
    }

    fn check_sharpened_response<const N: usize>(r: usize, m: usize) {
        // Recover every tap from impulses at the R input phases: an impulse at input j gives
        // outputs y_k = hs_{kR - j}.
        let rm = r * m;
        let len = 3 * N * (rm - 1) + 1;
        let mut hs = vec![0i64; len];
        for j in 0..r {
            let mut x = vec![I4::ZERO; len + r];
            x[j] = I4::ONE;
            let y = run_sharpened::<N>(r, m, &x);
            for (k, v) in y.iter().enumerate() {
                if k * r >= j && k * r - j < len {
                    hs[k * r - j] = v.extractv(0);
                }
            }
        }
        let g3 = (rm as f64).powi(3 * N as i32);
        let tau = (N * (rm - 1) / 2) as f64;
        let pi = std::f64::consts::PI;
        let mut worst_err = 0.0f64;
        // Passband, transition, the first null 1 / RM, and the stopband.
        for f in [0.0, 0.003, 0.01, 0.4 / rm as f64, 1.0 / rm as f64, 0.7 / r as f64, 0.21, 0.37, 0.5] {
            let (mut re, mut im) = (0.0f64, 0.0f64);
            for (t, &c) in hs.iter().enumerate() {
                let w = 2.0 * pi * f * t as f64;
                re += c as f64 * w.cos();
                im -= c as f64 * w.sin();
            }
            // A = (sin(pi RM f) / (RM sin(pi f)))^N, closed form.
            let a = if f == 0.0 { 1.0 } else { ((pi * rm as f64 * f).sin() / (rm as f64 * (pi * f).sin())).powi(N as i32) };
            let amp = 3.0 * a * a - 2.0 * a * a * a;
            let ph = -2.0 * pi * f * 3.0 * tau;
            let (wr, wi) = (amp * ph.cos(), amp * ph.sin());
            let e = (re / g3 - wr).hypot(im / g3 - wi);
            worst_err = worst_err.max(e);
            // sum |hs| <= 5 G^3 and len <= 200 terms, each rounded twice: about 5 * 200 * 2
            // eps ~ 5e-13 relative to G^3, and 1e-11 leaves room for the phase arguments
            // (2 pi f t up to ~600, cos / sin of an argument with absolute error t eps).
            assert!(e < 1e-11, "N {N} R {r} M {m} f {f}: {e}");
        }
        println!("sharpened response N {N} R {r} M {m}: worst {worst_err:e}");
    }

    #[test]
    fn sharpened_cic_response_is_the_closed_form() {
        check_sharpened_response::<2>(8, 1);
        check_sharpened_response::<3>(5, 1);
        check_sharpened_response::<2>(3, 2);
        check_sharpened_response::<4>(4, 1);
    }

    #[test]
    fn native_width_paths_agree() {
        // The same checks at the runtime-dispatched native widths (real prefix-sum ladders and
        // unaligned loads, not the portable lane loops above).
        let x: Vec<i32> = ints(700, 16, 77).iter().map(|&v| v as i32).collect();
        let native = thermite::dispatch_dyn!(for<S> |x: &[i32]| -> Vec<i32> { lane_decimate::<i32xN, 4>(16, 1, x) });
        assert_eq!(native, channel_decimate::<4>(16, 1, &x));
        let native = thermite::dispatch_dyn!(for<S> |x: &[i32]| -> Vec<i32> { lane_decimate::<i32xN, 3>(3, 2, x) });
        assert_eq!(native, channel_decimate::<3>(3, 2, &x));
        let xs: Vec<W1> = x[..150].iter().map(|&v| W1::splat(v)).collect();
        let mut c = CicInterpolator::<W1, 4>::new(5, 1);
        let mut yc = vec![W1::ZERO; 150 * 5];
        c.process(&xs, &mut yc);
        let want: Vec<i32> = yc.iter().map(|v| v.extract::<0>()).collect();
        let x = &x[..150];
        let native = thermite::dispatch_dyn!(for<S> |x: &[i32]| -> Vec<i32> {
            let mut d = CicStreamInterpolator::<i32xN, 4>::new(5, 1);
            let mut y = vec![0i32; x.len() * 5];
            let mut at = 0;
            for len in blocks(x.len()) {
                d.process(&x[at..at + len], &mut y[at * 5..]);
                at += len;
            }
            y
        });
        assert_eq!(native, want);

        let xf = signal(503);
        for (k, l) in SHAPES {
            let h = taps(k);
            let up = reference(&h, &xf, l, 1);
            let down = reference(&h, &xf, 1, l);
            let (a, b, c) = thermite::dispatch_dyn!(for<S> |h: &[f64], xf: &[f64], l: usize| -> (Vec<f64>, Vec<f64>, Vec<f64>) {
                (interpolate_stream::<f64xN>(h, l, xf), stream_interpolate::<f64xN, f64>(h, l, xf), stream_decimate::<f64xN, f64>(h, l, xf))
            });
            assert!(worst(&a, &up) < TOL64 && worst(&b[..up.len()], &up) < TOL64 && worst(&c, &down) < TOL64, "{k} {l}");
        }
    }

    fn check_fir_interpolator<const N: usize>(factors: &[usize], m: usize) {
        let r: usize = factors.iter().product();
        let lanes: Vec<Vec<i64>> = (0..4).map(|l| ints(90, 12, 80 + l + r as u64)).collect();
        let xs = frames(&lanes);
        let mut d = CicFirInterpolator::<I4>::new(N, factors, m);
        assert_eq!(d.factor(), r);
        let mut y = vec![I4::ZERO; xs.len() * r];
        let mut c = CicInterpolator::<I4, N>::new(r, m);
        let mut yc = vec![I4::ZERO; xs.len() * r];
        let mut at = 0;
        for len in blocks(xs.len()) {
            d.process(&xs[at..at + len], &mut y[at * r..]);
            at += len;
        }
        c.process(&xs, &mut yc);
        // upfirdn(h, x, R, 1) exactly, and the recursive interpolator bit for bit.
        let h = boxcar_power(r * m, N);
        for lane in 0..4 {
            for t in 0..y.len() {
                let e: i128 = (0..h.len()).filter(|&j| j <= t && (t - j) % r == 0).map(|j| h[j] * lanes[lane][(t - j) / r] as i128).sum();
                assert_eq!(y[t].extractv(lane) as i128, e, "{factors:?} M {m} lane {lane} t {t}");
                assert_eq!(y[t].extractv(lane), yc[t].extractv(lane));
            }
        }
    }

    #[test]
    fn non_recursive_cic_interpolator_equals_recursive() {
        check_fir_interpolator::<4>(&[2, 2, 2], 1);
        check_fir_interpolator::<3>(&[3, 5], 2);
        check_fir_interpolator::<2>(&[7], 1);
        check_fir_interpolator::<5>(&[2, 3, 2], 1);
    }
}

#[cfg(feature = "realfft")]
mod adaptive_lattice_multichannel {
    //! Least squares lattice (against a direct regularized least squares solve at every order
    //! and time, and the inverse QR-RLS) and the multichannel FDAF (against a direct
    //! multichannel block LMS, a direct-definition implementation over a naive DFT with
    //! explicit per-bin solves, and the single-channel FDAF).

    #![allow(clippy::needless_range_loop)]

    use thermite::prelude::*;
    use thermite_dsp::adaptive::{Constraint, Fdaf, Lsl, McFdaf, McNormalization, Normalization, Rls};
    use thermite_dsp::conv::RealFft;
    use thermite_dsp::node::BlockSliceNode;

    type S = Vector<f64>;
    type S32 = Vector<f32>;
    type V4 = thermite::backend::scalar::f64x4;
    type F8 = thermite::backend::scalar::f32x8;

    /// xorshift64 uniform in (0, 1].
    struct Rng(u64);

    impl Rng {
        fn new(seed: u64) -> Self {
            Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
        }

        fn uniform(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 11) + 1) as f64 / (1u64 << 53) as f64
        }

        fn normal(&mut self) -> f64 {
            let (u, v) = (self.uniform(), self.uniform());
            (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
        }

        fn normals(&mut self, n: usize) -> Vec<f64> {
            (0..n).map(|_| self.normal()).collect()
        }
    }

    /// `y[n] = sum_k h[k] x[n - k]`, zero history.
    fn fir(x: &[f64], h: &[f64]) -> Vec<f64> {
        (0..x.len())
            .map(|n| (0..h.len().min(n + 1)).map(|k| h[k] * x[n - k]).sum())
            .collect()
    }

    fn norm2(v: &[f64]) -> f64 {
        v.iter().map(|a| a * a).sum()
    }

    /// Real dense solve, partial pivoting.
    fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
        let n = b.len();
        for c in 0..n {
            let p = (c..n).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs())).unwrap();
            a.swap(c, p);
            b.swap(c, p);
            for r in c + 1..n {
                let f = a[r][c] / a[c][c];
                for k in c..n {
                    a[r][k] -= f * a[c][k];
                }
                b[r] -= f * b[c];
            }
        }
        let mut x = vec![0.0; n];
        for r in (0..n).rev() {
            let s: f64 = (r + 1..n).map(|k| a[r][k] * x[k]).sum();
            x[r] = (b[r] - s) / a[r][r];
        }
        x
    }

    // ---------------------------------------------------------------------------------------
    // Least squares lattice

    /// Every order's a priori error `d(n) - w_m(n-1)^T x_m(n)` at every time, with `w_m` the
    /// direct solve of the regularized problem `Phi_m(n) = sum lambda^{n-i} u u^T + lambda^n
    /// delta diag(lambda^{-k})` (the leading `m x m` block of the order-`M` matrix).
    fn ls_errors(x: &[f64], d: &[f64], m_max: usize, lambda: f64, delta: f64) -> Vec<Vec<f64>> {
        let n = x.len();
        let mut phi = vec![vec![0.0; m_max]; m_max];
        for k in 0..m_max {
            phi[k][k] = delta * lambda.powi(-(k as i32));
        }
        let mut z = vec![0.0; m_max];
        let mut out = vec![vec![0.0; m_max]; n];
        for t in 0..n {
            let u: Vec<f64> = (0..m_max).map(|k| if t >= k { x[t - k] } else { 0.0 }).collect();
            for m in 1..=m_max {
                let a: Vec<Vec<f64>> = (0..m).map(|i| phi[i][..m].to_vec()).collect();
                let w = solve(a, z[..m].to_vec());
                out[t][m - 1] = d[t] - (0..m).map(|k| w[k] * u[k]).sum::<f64>();
            }
            for i in 0..m_max {
                for j in 0..m_max {
                    phi[i][j] = lambda * phi[i][j] + u[i] * u[j];
                }
                z[i] = lambda * z[i] + u[i] * d[t];
            }
        }
        out
    }

    /// The lattice equals the direct solve of its least squares problem at every order and
    /// every time from the first sample (underdetermined start included), for `lambda < 1`
    /// and `lambda = 1`. Four lanes equal one-lane runs bit for bit, and `adapt` equals the
    /// last order of `adapt_orders`.
    #[test]
    fn lsl_equals_least_squares_every_order() {
        let (m, n) = (6, 300);
        for (lambda, delta) in [(0.98, 0.5), (1.0, 2.0), (0.9, 1e-3)] {
            let mut rng = Rng::new(7);
            let wo = rng.normals(m);
            let xs: Vec<Vec<f64>> = (0..4).map(|_| rng.normals(n)).collect();
            let ds: Vec<Vec<f64>> = (0..4)
                .map(|c| fir(&xs[c], &wo).iter().map(|v| v + 0.3 * rng.normal()).collect())
                .collect();
            let mut f4 = Lsl::<V4>::new(m, lambda, delta);
            let mut buf4 = vec![0.0; f4.buffer_len()];
            let mut fs: Vec<(Lsl<S>, Vec<f64>)> = (0..4)
                .map(|_| {
                    let f = Lsl::<S>::new(m, lambda, delta);
                    let len = f.buffer_len();
                    (f, vec![0.0; len])
                })
                .collect();
            let refs: Vec<Vec<Vec<f64>>> = (0..4).map(|c| ls_errors(&xs[c], &ds[c], m, lambda, delta)).collect();
            let mut errs = vec![0.0; m];
            let mut worst: f64 = 0.0;
            for t in 0..n {
                let x4 = V4::from_slice(&[xs[0][t], xs[1][t], xs[2][t], xs[3][t]]);
                let d4 = V4::from_slice(&[ds[0][t], ds[1][t], ds[2][t], ds[3][t]]);
                let (y4, e4) = f4.adapt(&mut buf4, x4, d4);
                for c in 0..4 {
                    let (f, buf) = &mut fs[c];
                    let (_, e) = f.adapt_orders(buf, S::splat(xs[c][t]), S::splat(ds[c][t]), &mut errs);
                    assert_eq!(e.extractv(0), e4.extractv(c), "lane {c} differs at {t}");
                    assert_eq!(errs[m - 1], e.extractv(0));
                    assert_eq!(y4.extractv(c), ds[c][t] - e4.extractv(c));
                    for k in 0..m {
                        let r = refs[c][t][k];
                        worst = worst.max((errs[k] - r).abs() / (1.0 + r.abs()));
                    }
                }
            }
            println!("lambda {lambda}, delta {delta}: worst relative a priori error {worst:.2e}");
            // Both sides are backward stable per step: ~ M eps cond(Phi) / (1 - lambda) with
            // cond(Phi) <~ 10 (white input, and at small n the regularization bounds it, delta =
            // 1e-3 gives cond ~ 1e3 for the first few samples only): ~ 6 * 2.2e-16 * 10 * 50
            // ~ 7e-13. 1e-10 leaves two orders for the constants (the numpy prototype of the
            // same recursion measured 7e-15).
            assert!(worst < 1e-10);
        }
    }

    /// With `lambda = 1` the lattice's regularization `delta diag(lambda^{-k})` is the
    /// `delta I` of the inverse QR-RLS, so the a priori errors agree at every time. With
    /// `lambda = 0.99` they differ by `delta lambda^n (lambda^{1-M} - 1)` in the correlation,
    /// below `1e-15` relative after 3000 samples, and agree from there.
    #[test]
    fn lsl_equals_rls() {
        let m = 8;
        for (lambda, from, n) in [(1.0, 0, 1500), (0.99, 3000, 4000)] {
            let delta = 0.5;
            let mut rng = Rng::new(11);
            let wo = rng.normals(m);
            let x = rng.normals(n);
            let d: Vec<f64> = fir(&x, &wo).iter().map(|v| v + 0.2 * rng.normal()).collect();
            let mut lsl = Lsl::<S>::new(m, lambda, delta);
            let mut lbuf = vec![0.0; lsl.buffer_len()];
            let mut el = vec![0.0; n];
            lsl.run(&mut lbuf, &x, &d, &mut el);
            let mut rls = Rls::<S>::new(m, lambda, delta);
            let mut rbuf = vec![0.0; rls.buffer_len()];
            let mut er = vec![0.0; n];
            rls.run(&mut rbuf, &x, &d, &mut er);
            let worst = (from..n).map(|t| (el[t] - er[t]).abs() / (1.0 + er[t].abs())).fold(0.0, f64::max);
            println!("lambda {lambda}: worst a priori error difference {worst:.2e}");
            // Each side is within ~ M eps cond / (1 - lambda) of the exact solution (see the
            // test above. lambda = 1 has 1 / (1 - lambda) replaced by the run length's
            // rounding growth sqrt(n)-ish): 1e-10.
            assert!(worst < 1e-10);
        }
    }

    /// f32 lattice over a long run tracks the f64 RLS on the same (f32-rounded) data, and
    /// long silence leaves everything finite and still converging.
    #[test]
    fn lsl_f32_long_run_and_silence() {
        let (m, lambda, delta) = (8, 0.99f64, 0.1f64);
        let mut rng = Rng::new(31);
        let wo = rng.normals(m);
        let n = 20_000;
        let x = rng.normals(n);
        let d: Vec<f64> = fir(&x, &wo).iter().map(|v| v + 0.1 * rng.normal()).collect();
        let (x32, d32): (Vec<f32>, Vec<f32>) = (x.iter().map(|&v| v as f32).collect(), d.iter().map(|&v| v as f32).collect());
        let mut f = Lsl::<S32>::new(m, lambda as f32, delta as f32);
        let mut buf = vec![0.0f32; f.buffer_len()];
        let mut e = vec![0.0f32; n];
        f.run(&mut buf, &x32, &d32, &mut e);
        let (xr, dr): (Vec<f64>, Vec<f64>) = (x32.iter().map(|&v| v as f64).collect(), d32.iter().map(|&v| v as f64).collect());
        let mut rls = Rls::<S>::new(m, lambda, delta);
        let mut rbuf = vec![0.0; rls.buffer_len()];
        let mut er = vec![0.0; n];
        rls.run(&mut rbuf, &xr, &dr, &mut er);
        let worst = (1000..n).map(|t| (e[t] as f64 - er[t]).abs()).fold(0.0, f64::max);
        println!("f32 LSL vs f64 RLS: max a priori error difference {worst:.2e}");
        // Tap error ~ M eps_f32 cond(Phi) / (1 - lambda) ~ 8 * 6e-8 * 2 * 100 ~ 1e-4,
        // times ||x_M(n)|| <= ~ 3 sqrt(8) ~ 9 in the output: 1e-3.
        assert!(worst < 1e-3);

        let mut silent = Lsl::<S32>::new(m, lambda as f32, delta as f32);
        let mut sbuf = vec![0.0f32; silent.buffer_len()];
        for _ in 0..40_000 {
            let (y, e) = silent.adapt(&mut sbuf, S32::ZERO, S32::splat(rng.normal() as f32));
            assert!(y.extractv(0).is_finite() && e.extractv(0).is_finite());
        }
        assert!(sbuf.iter().all(|v| v.is_finite()), "silence broke the lattice");
        let n2 = 3000;
        let x2 = rng.normals(n2);
        let d2 = fir(&x2, &wo);
        let mut tail: f64 = 0.0;
        for t in 0..n2 {
            let (_, e) = silent.adapt(&mut sbuf, S32::splat(x2[t] as f32), S32::splat(d2[t] as f32));
            if t >= n2 - 500 {
                tail = tail.max((e.extractv(0) as f64).abs());
            }
        }
        println!("f32 LSL after 40k silent samples: max |e| over the last 500 {tail:.2e}");
        // Noiseless data rounded to f32 (|d| ~ 3): the residual is the rounding of d and of
        // the recursion, ~ eps_f32 |d| times the tap-error growth above: 1e-4 * 9 ~ 1e-3.
        assert!(tail < 2e-3);
    }

    // ---------------------------------------------------------------------------------------
    // Multichannel FDAF

    type Mc<V> = McFdaf<V, RealFft<f64>>;

    /// Runs whole blocks of `C` references and `d`, returning (e, y).
    fn mc_run<V: FloatVector<Element = f64>>(f: &mut Mc<V>, buf: &mut [f64], x: &[Vec<f64>], d: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let (b, c) = (f.block(), f.channels());
        let n = d.len();
        let mut e = vec![0.0; n];
        let mut y = vec![0.0; n];
        let (mut inp, mut out) = (vec![0.0; (c + 1) * b], vec![0.0; 2 * b]);
        for k in 0..n / b {
            for t in 0..b {
                for ch in 0..c {
                    inp[(c + 1) * t + ch] = x[ch][k * b + t];
                }
                inp[(c + 1) * t + c] = d[k * b + t];
            }
            f.process(buf, &inp, &mut out);
            for t in 0..b {
                e[k * b + t] = out[2 * t];
                y[k * b + t] = out[2 * t + 1];
            }
        }
        (e, y)
    }

    fn fdaf_run(f: &mut Fdaf<V4, RealFft<f64>>, buf: &mut [f64], x: &[f64], d: &[f64]) -> Vec<f64> {
        let b = f.block();
        let mut e = vec![0.0; x.len()];
        let (mut inp, mut out) = (vec![0.0; 2 * b], vec![0.0; 2 * b]);
        for k in 0..x.len() / b {
            for t in 0..b {
                inp[2 * t] = x[k * b + t];
                inp[2 * t + 1] = d[k * b + t];
            }
            f.process(buf, &inp, &mut out);
            for t in 0..b {
                e[k * b + t] = out[2 * t];
            }
        }
        e
    }

    fn mc_weights<V: FloatVector<Element = f64>>(f: &mut Mc<V>, buf: &mut [f64]) -> Vec<Vec<f64>> {
        (0..f.channels())
            .map(|c| {
                let mut w = vec![0.0; f.len()];
                f.weights(buf, c, &mut w);
                w
            })
            .collect()
    }

    /// `10 log10(sum_c ||w_c - wo_c||^2 / sum_c ||wo_c||^2)`.
    fn mc_misalign_db(w: &[Vec<f64>], wo: &[Vec<f64>]) -> f64 {
        let (mut num, mut den) = (0.0, 0.0);
        for c in 0..w.len() {
            num += w[c].iter().zip(&wo[c]).map(|(a, b)| (a - b) * (a - b)).sum::<f64>();
            den += norm2(&wo[c]);
        }
        10.0 * (num / den).log10()
    }

    /// One channel: both normalizations equal the single-channel FDAF's per-bin
    /// normalization and the unnormalized one its fixed step, for every constraint.
    #[test]
    fn mcfdaf_one_channel_equals_fdaf() {
        let (b, len, nb) = (16, 40, 120);
        let mut rng = Rng::new(3);
        let wo = rng.normals(len);
        let x = rng.normals(nb * b);
        let d: Vec<f64> = fir(&x, &wo).iter().map(|v| v + 0.1 * rng.normal()).collect();
        let mut worst: f64 = 0.0;
        for c in [Constraint::Full, Constraint::Alternating, Constraint::None] {
            for (mn, n, mu) in [
                (McNormalization::None, Normalization::None, 0.3 / len as f64),
                (McNormalization::Diagonal, Normalization::PerBin, 0.5),
                (McNormalization::Full, Normalization::PerBin, 0.5),
            ] {
                let mut f = Fdaf::<V4, RealFft<f64>>::with_real_fft(b, len, c, n, mu);
                let mut fb = vec![0.0; f.buffer_len()];
                let ef = fdaf_run(&mut f, &mut fb, &x, &d);
                let mut g = Mc::<V4>::with_real_fft(1, b, len, c, mn, mu);
                let mut gb = vec![0.0; g.buffer_len()];
                let (eg, _) = mc_run(&mut g, &mut gb, std::slice::from_ref(&x), &d);
                let diff = (0..x.len()).map(|t| (ef[t] - eg[t]).abs()).fold(0.0, f64::max);
                worst = worst.max(diff);
            }
        }
        println!("one channel vs Fdaf: worst error difference {worst:.2e}");
        // Same kernels and order of operations except `mu * (1 / p)` against `mu / p` in the
        // Full normalization (one rounding per bin per block), carried by a contracting
        // recursion: ~ 1e3 eps |d| ~ 1e-12 with |d| ~ 6.
        assert!(worst < 1e-11);
    }

    /// With a foreground filter, one channel is still the single-channel FDAF (with its
    /// foreground): the echo path changes halfway, so both copy rules fire.
    #[test]
    fn mcfdaf_one_channel_foreground_equals_fdaf() {
        let (b, len, nb) = (16, 40, 160);
        let mut rng = Rng::new(5);
        let (w1, w2) = (rng.normals(len), rng.normals(len));
        let x = rng.normals(nb * b);
        let half = nb * b / 2;
        let (d1, d2) = (fir(&x, &w1), fir(&x, &w2));
        let d: Vec<f64> = (0..x.len()).map(|t| if t < half { d1[t] } else { d2[t] } + 0.01 * rng.normal()).collect();
        let mut worst: f64 = 0.0;
        for c in [Constraint::Full, Constraint::Alternating] {
            let mut f = Fdaf::<V4, RealFft<f64>>::with_real_fft(b, len, c, Normalization::PerBin, 0.5).with_foreground();
            let mut fb = vec![0.0; f.buffer_len()];
            let ef = fdaf_run(&mut f, &mut fb, &x, &d);
            let mut g = Mc::<V4>::with_real_fft(1, b, len, c, McNormalization::Diagonal, 0.5).with_foreground();
            let mut gb = vec![0.0; g.buffer_len()];
            let (eg, _) = mc_run(&mut g, &mut gb, std::slice::from_ref(&x), &d);
            let diff = (0..x.len()).map(|t| (ef[t] - eg[t]).abs()).fold(0.0, f64::max);
            let (mut wf, mut wg) = (vec![0.0; f.len()], vec![0.0; g.len()]);
            f.foreground_weights(&mut fb, &mut wf);
            g.foreground_weights(&mut gb, 0, &mut wg);
            let wdiff = wf.iter().zip(&wg).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            // The foreground must have tracked the second path.
            let mis = wf.iter().zip(w2.iter().chain(std::iter::repeat(&0.0))).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / w2.iter().map(|v| v * v).sum::<f64>();
            assert!(mis < 1e-2, "foreground misalignment {mis:.2e}");
            worst = worst.max(diff).max(wdiff);
        }
        println!("one channel with foreground vs Fdaf: worst difference {worst:.2e}");
        // Same argument as the test above (the per-channel normalization is the same
        // kernel). The copy decisions compare energies that agree to ~1e-12 relative, far
        // from their thresholds except by coincidence.
        assert!(worst < 1e-11);
    }

    /// Unnormalized and fully constrained: exactly multichannel block LMS, `w_c[j] += mu
    /// sum_t e(t) x_c(t - j)` per block, against a direct time-domain implementation.
    #[test]
    fn mcfdaf_none_is_multichannel_block_lms() {
        let (ch, b, len, nb) = (3, 8, 24, 150);
        let mu = 0.2 / (ch * len) as f64;
        let mut rng = Rng::new(5);
        let wo: Vec<Vec<f64>> = (0..ch).map(|_| rng.normals(len)).collect();
        let x: Vec<Vec<f64>> = (0..ch).map(|_| rng.normals(nb * b)).collect();
        let n = nb * b;
        let d: Vec<f64> = (0..n)
            .map(|t| (0..ch).map(|c| fir(&x[c], &wo[c])[t]).sum::<f64>() + 0.05 * rng.normal())
            .collect();
        let mut f = Mc::<V4>::with_real_fft(ch, b, len, Constraint::Full, McNormalization::None, mu);
        let mut buf = vec![0.0; f.buffer_len()];
        let (e, y) = mc_run(&mut f, &mut buf, &x, &d);
        let w = mc_weights(&mut f, &mut buf);

        let mut wr = vec![vec![0.0; len]; ch];
        let mut er = vec![0.0; n];
        for k in 0..nb {
            for t in 0..b {
                let i = k * b + t;
                let yv: f64 = (0..ch).map(|c| (0..len.min(i + 1)).map(|j| wr[c][j] * x[c][i - j]).sum::<f64>()).sum();
                er[i] = d[i] - yv;
            }
            for c in 0..ch {
                for j in 0..len {
                    let g: f64 = (0..b)
                        .filter(|&t| k * b + t >= j)
                        .map(|t| er[k * b + t] * x[c][k * b + t - j])
                        .sum();
                    wr[c][j] += mu * g;
                }
            }
        }
        let ew = (0..n).map(|t| (e[t] - er[t]).abs()).fold(0.0, f64::max);
        let ww = (0..ch).flat_map(|c| (0..len).map(move |j| (c, j))).map(|(c, j)| (w[c][j] - wr[c][j]).abs()).fold(0.0, f64::max);
        println!("multichannel block LMS: max error diff {ew:.2e}, max weight diff {ww:.2e}");
        // FFT rounding ~ eps log2(2B) sum|w| |x| per block, carried by a contracting error
        // recursion (as the single-channel test): ~ 1e-13, so 1e-11 leaves room.
        assert!(ew < 1e-11 && ww < 1e-11);
        assert!((0..n).all(|t| (e[t] - (d[t] - y[t])).abs() <= 1e-15 * (1.0 + d[t].abs())));
    }

    #[derive(Clone, Copy)]
    struct C64(f64, f64);

    impl C64 {
        fn add(self, o: C64) -> C64 {
            C64(self.0 + o.0, self.1 + o.1)
        }
        fn sub(self, o: C64) -> C64 {
            C64(self.0 - o.0, self.1 - o.1)
        }
        fn mul(self, o: C64) -> C64 {
            C64(self.0 * o.0 - self.1 * o.1, self.0 * o.1 + self.1 * o.0)
        }
        fn conj(self) -> C64 {
            C64(self.0, -self.1)
        }
        fn div(self, o: C64) -> C64 {
            let m = o.0 * o.0 + o.1 * o.1;
            self.mul(o.conj()).scale(1.0 / m)
        }
        fn scale(self, s: f64) -> C64 {
            C64(self.0 * s, self.1 * s)
        }
        fn abs(self) -> f64 {
            self.0.hypot(self.1)
        }
    }

    /// Naive DFT, `sign = -1` forward, `+1` inverse (unnormalized).
    fn dft(x: &[C64], sign: f64) -> Vec<C64> {
        let n = x.len();
        (0..n)
            .map(|k| {
                (0..n).fold(C64(0.0, 0.0), |acc, t| {
                    let th = sign * std::f64::consts::TAU * ((k * t) % n) as f64 / n as f64;
                    acc.add(x[t].mul(C64(th.cos(), th.sin())))
                })
            })
            .collect()
    }

    /// Complex dense solve, partial pivoting.
    fn csolve(mut a: Vec<Vec<C64>>, mut b: Vec<C64>) -> Vec<C64> {
        let n = b.len();
        for c in 0..n {
            let p = (c..n).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs())).unwrap();
            a.swap(c, p);
            b.swap(c, p);
            for r in c + 1..n {
                let f = a[r][c].div(a[c][c]);
                for k in c..n {
                    a[r][k] = a[r][k].sub(f.mul(a[c][k]));
                }
                b[r] = b[r].sub(f.mul(b[c]));
            }
        }
        let mut x = vec![C64(0.0, 0.0); n];
        for r in (0..n).rev() {
            let mut s = b[r];
            for k in r + 1..n {
                s = s.sub(a[r][k].mul(x[k]));
            }
            x[r] = s.div(a[r][r]);
        }
        x
    }

    /// The normalized, fully constrained filter against its definition, implemented
    /// directly: time-domain taps and output, naive DFTs of the `2B` input windows and the
    /// zero-padded error, the cross-power average over all `2B` bins, and per bin and
    /// partition the normalized gradient `mu A^{-1} conj(x_{-p}) E` by a pivoted complex
    /// solve (`Full`) or division by the diagonal (`Diagonal`), `A = C P S / (2 (1 -
    /// beta^n)) + delta I`; the first `B` samples of its inverse DFT (divided by `2B`) are
    /// added to each partition's taps.
    #[test]
    fn mcfdaf_normalized_matches_direct_definition() {
        let (b, len, nb) = (8, 24, 80);
        let parts = len / b;
        for (ch, norm) in [(2, McNormalization::Full), (3, McNormalization::Full), (3, McNormalization::Diagonal)] {
            let (mu, beta, delta) = (0.4, 0.8, 1e-3);
            let mut rng = Rng::new(9 + ch as u64);
            let wo: Vec<Vec<f64>> = (0..ch).map(|_| rng.normals(len)).collect();
            // Mutually correlated references: x_c = s + 0.7 n_c.
            let s = rng.normals(nb * b);
            let x: Vec<Vec<f64>> = (0..ch).map(|_| s.iter().map(|v| v + 0.7 * rng.normal()).collect()).collect();
            let n = nb * b;
            let d: Vec<f64> = (0..n)
                .map(|t| (0..ch).map(|c| fir(&x[c], &wo[c])[t]).sum::<f64>() + 0.05 * rng.normal())
                .collect();
            let mut f = Mc::<V4>::with_real_fft(ch, b, len, Constraint::Full, norm, mu);
            f.set_power_smoothing(beta);
            f.set_regularization(delta);
            let mut buf = vec![0.0; f.buffer_len()];
            let (e, _) = mc_run(&mut f, &mut buf, &x, &d);
            let w = mc_weights(&mut f, &mut buf);

            let nn = 2 * b;
            let mut wr = vec![vec![0.0; len]; ch];
            let mut er = vec![0.0; n];
            let mut sp = vec![vec![vec![C64(0.0, 0.0); ch]; ch]; nn];
            let mut wsum = 0.0;
            let mut cond_max: f64 = 1.0;
            let window = |c: usize, k: isize| -> Vec<C64> {
                // The 2B samples ending with block k (zeros before time 0).
                (0..nn)
                    .map(|t| {
                        let i = k * b as isize + b as isize - nn as isize + t as isize;
                        C64(if i >= 0 { x[c][i as usize] } else { 0.0 }, 0.0)
                    })
                    .collect()
            };
            for k in 0..nb {
                for t in 0..b {
                    let i = k * b + t;
                    let yv: f64 = (0..ch).map(|c| (0..len.min(i + 1)).map(|j| wr[c][j] * x[c][i - j]).sum::<f64>()).sum();
                    er[i] = d[i] - yv;
                }
                let mut ez = vec![C64(0.0, 0.0); nn];
                for t in 0..b {
                    ez[b + t] = C64(er[k * b + t], 0.0);
                }
                let ef = dft(&ez, -1.0);
                let xs: Vec<Vec<Vec<C64>>> = (0..parts)
                    .map(|p| (0..ch).map(|c| dft(&window(c, k as isize - p as isize), -1.0)).collect())
                    .collect();
                wsum = beta * wsum + (1.0 - beta);
                for q in 0..nn {
                    for i in 0..ch {
                        for j in 0..ch {
                            let v = xs[0][i][q].conj().mul(xs[0][j][q]);
                            sp[q][i][j] = sp[q][i][j].scale(beta).add(v.scale(1.0 - beta));
                        }
                    }
                }
                let c_scale = (ch * parts) as f64 / 2.0 / wsum;
                for p in 0..parts {
                    let mut g = vec![vec![C64(0.0, 0.0); nn]; ch];
                    for q in 0..nn {
                        let u: Vec<C64> = (0..ch).map(|c| xs[p][c][q].conj().mul(ef[q])).collect();
                        let a: Vec<Vec<C64>> = (0..ch)
                            .map(|i| {
                                (0..ch)
                                    .map(|j| sp[q][i][j].scale(c_scale).add(C64(if i == j { delta } else { 0.0 }, 0.0)))
                                    .collect()
                            })
                            .collect();
                        let tr: f64 = (0..ch).map(|i| a[i][i].0).sum();
                        cond_max = cond_max.max(tr / delta);
                        let v = match norm {
                            McNormalization::Full => csolve(a, u),
                            _ => (0..ch).map(|c| u[c].div(a[c][c])).collect(),
                        };
                        for c in 0..ch {
                            g[c][q] = v[c].scale(mu);
                        }
                    }
                    for c in 0..ch {
                        let gt = dft(&g[c], 1.0);
                        for j in 0..b {
                            wr[c][p * b + j] += gt[j].0 / nn as f64;
                        }
                    }
                }
            }
            let ew = (0..n).map(|t| (e[t] - er[t]).abs()).fold(0.0, f64::max);
            let ww = (0..ch).flat_map(|c| (0..len).map(move |j| (c, j))).map(|(c, j)| (w[c][j] - wr[c][j]).abs()).fold(0.0, f64::max);
            let dmax = d.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            let tol = 10.0 * f64::EPSILON * cond_max * dmax;
            println!("C = {ch} {norm:?}: max error diff {ew:.2e}, max weight diff {ww:.2e}, tolerance {tol:.2e} (cond bound {cond_max:.1e})");
            // A per-bin solve has forward error ~ eps cond(A), and cond(A) <= (tr A) / delta,
            // largest in the first blocks, where the bias-corrected average rests on a
            // rank-one estimate. That error enters a step of size ~ |e| <= max|d| and is
            // carried by a contracting recursion. FFT and naive-DFT rounding (~ eps 2B) is
            // far below it. Tolerance 10 eps max(cond) max|d|.
            assert!(ew < tol && ww < tol, "C = {ch} {norm:?}");
        }
    }

    /// Builds `C` references (`x_c = s * g_c + noise * n_c`, `g_c` short filters, or
    /// independent white when `noise` is `None`) and the noiseless desired signal.
    fn mimo_data(rng: &mut Rng, ch: usize, n: usize, noise: Option<f64>, wo: &[Vec<f64>]) -> (Vec<Vec<f64>>, Vec<f64>) {
        let x: Vec<Vec<f64>> = match noise {
            None => (0..ch).map(|_| rng.normals(n)).collect(),
            Some(sig) => {
                let s = rng.normals(n);
                (0..ch)
                    .map(|c| {
                        let g = [1.0, 0.5 * (c as f64 + 1.0) / ch as f64, -0.25];
                        fir(&s, &g).iter().map(|v| v + sig * rng.normal()).collect()
                    })
                    .collect()
            }
        };
        let mut d = vec![0.0; n];
        for c in 0..ch {
            for (dv, yv) in d.iter_mut().zip(fir(&x[c], &wo[c])) {
                *dv += yv;
            }
        }
        (x, d)
    }

    /// Noiseless identification of a two-input system in the model, independent white
    /// references: every constrained variant reaches the rounding floor.
    #[test]
    fn mcfdaf_identifies_mimo_system() {
        let (ch, b, len, nb) = (2, 16, 64, 1200);
        let mut rng = Rng::new(13);
        let wo: Vec<Vec<f64>> = (0..ch).map(|_| rng.normals(len)).collect();
        let (x, d) = mimo_data(&mut rng, ch, nb * b, None, &wo);
        for (c, norm) in [
            (Constraint::Full, McNormalization::Full),
            (Constraint::Full, McNormalization::Diagonal),
            (Constraint::Alternating, McNormalization::Full),
        ] {
            let mut f = Mc::<V4>::with_real_fft(ch, b, len, c, norm, 0.5);
            let mut buf = vec![0.0; f.buffer_len()];
            mc_run(&mut f, &mut buf, &x, &d);
            let mis = mc_misalign_db(&mc_weights(&mut f, &mut buf), &wo);
            println!("{c:?} / {norm:?}: misalignment {mis:.1} dB");
            // White-input block NLMS theory on the stacked 128-tap regressor: per block
            // 1 - 2 mu B / CM + mu^2 B (CM + B + 1) / (CM)^2 = 0.91, -0.41 dB per block,
            // -490 dB over 1200 blocks. The rounding floor (~ -300 dB) is reached first.
            assert!(mis < -200.0, "{c:?} / {norm:?}: {mis:.1} dB");
        }
    }

    /// Strongly correlated references (a common source through 3-tap filters plus
    /// independent noise of 9% of the power, coherence |gamma|^2 ~ 0.9): the full
    /// cross-power normalization converges at the rate it has on independent white
    /// references, while the diagonal one barely moves along the weak direction.
    ///
    /// Theory: per bin the full normalization is a Newton step, and in independence theory
    /// a Newton step's rate does not depend on the input covariance. The per-bin model
    /// holds while the references' spectra over one `2B` window are products `G_c(k) S(k)`,
    /// the window edge adds a share ~ (filter length - 1) / 2B of apparently independent
    /// power, so `2B` is chosen with that share (2/128) well below the true noise share
    /// (9%). The diagonal normalization moves the weak direction at a rate ~ 1 - |gamma|
    /// ~ 0.05 of the strong one.
    #[test]
    fn mcfdaf_full_normalization_removes_coherence() {
        let (ch, b, len, mu) = (2, 64, 64, 0.3);
        let nb = 60;
        let mut rng = Rng::new(17);
        let wo: Vec<Vec<f64>> = (0..ch).map(|_| rng.normals(len)).collect();
        let (xw, dw) = mimo_data(&mut rng, ch, nb * b, None, &wo);
        let (xc, dc) = mimo_data(&mut rng, ch, nb * b, Some(0.3), &wo);
        let run = |x: &[Vec<f64>], d: &[f64], norm| {
            let mut f = Mc::<V4>::with_real_fft(ch, b, len, Constraint::Full, norm, mu);
            f.set_power_smoothing(1.0 - 1.0 / 32.0);
            let mut buf = vec![0.0; f.buffer_len()];
            mc_run(&mut f, &mut buf, x, d);
            mc_misalign_db(&mc_weights(&mut f, &mut buf), &wo)
        };
        let white = run(&xw, &dw, McNormalization::Full);
        let full = run(&xc, &dc, McNormalization::Full);
        let diag = run(&xc, &dc, McNormalization::Diagonal);
        // White theory, block NLMS on the stacked regressor (N = CM = 128): per block
        // 1 - 2 mu B / N + mu^2 B (N + B + 1) / N^2.
        let (bf, nf) = (b as f64, (ch * len) as f64);
        let per_block = 1.0 - 2.0 * mu * bf / nf + mu * mu * bf * (nf + bf + 1.0) / (nf * nf);
        let theory = nb as f64 * 10.0 * per_block.log10();
        println!("white {white:.1} dB, correlated full {full:.1} dB, correlated diagonal {diag:.1} dB (theory {theory:.1})");
        // Same rate up to the estimate's fluctuation (the inverse of a ~32-block average
        // inflates the step by ~ N / (N - C)), the edge share above and the transient of
        // the bias-corrected start: within 20% of the exponent.
        assert!((white - theory).abs() < 0.2 * theory.abs(), "white {white:.1} vs theory {theory:.1}");
        assert!((full - theory).abs() < 0.2 * theory.abs(), "full {full:.1} vs theory {theory:.1}");
        // The weak direction carries about half the misalignment energy (the channels'
        // difference mode) and decays ~ 20 times slower (a few dB over the run): the
        // diagonal run stays above -10 dB.
        assert!(diag > -10.0, "diagonal {diag:.1}");
    }

    /// Silent input, and collinear references (`x_2 = x_1`, a singular cross-power matrix)
    /// with `delta = 0`, through every constraint and normalization in f32: outputs and
    /// buffer stay finite (weights zero in silence).
    #[test]
    fn mcfdaf_zero_input_and_collinear_safety_f32() {
        let (b, len, ch) = (8, 16, 2);
        let mut rng = Rng::new(19);
        for c in [Constraint::Full, Constraint::Alternating, Constraint::None] {
            for norm in [McNormalization::None, McNormalization::Diagonal, McNormalization::Full] {
                for collinear in [false, true] {
                    let mut f = McFdaf::<F8, RealFft<f32>>::with_real_fft(ch, b, len, c, norm, 0.5);
                    f.set_regularization(0.0);
                    if norm == McNormalization::None {
                        f.set_step(0.01);
                    }
                    let mut buf = vec![0.0f32; f.buffer_len()];
                    let mut inp = vec![0.0f32; (ch + 1) * b];
                    let mut out = vec![0.0f32; 2 * b];
                    for _ in 0..200 {
                        for t in 0..b {
                            let s = if collinear { rng.normal() as f32 } else { 0.0 };
                            inp[(ch + 1) * t] = s;
                            inp[(ch + 1) * t + 1] = s;
                            inp[(ch + 1) * t + 2] = if collinear { 0.5 * s } else { rng.normal() as f32 };
                        }
                        f.process(&mut buf, &inp, &mut out);
                        assert!(out.iter().all(|v| v.is_finite()), "{c:?} {norm:?} collinear {collinear}");
                    }
                    assert!(buf.iter().all(|v| v.is_finite()), "{c:?} {norm:?} collinear {collinear}");
                    if !collinear {
                        let mut w = vec![0.0f32; len];
                        for k in 0..ch {
                            f.weights(&mut buf, k, &mut w);
                            assert!(w.iter().all(|&v| v == 0.0), "{c:?} {norm:?}: silence moved the weights");
                        }
                    }
                }
            }
        }
    }
}

mod farrow_minimax_vibrato {
    //! Minimax and pass-through-constrained Farrow designs, and the vibrato comparison of the
    //! fractional-delay interpolators against the analytic output of a modulated delay.

    #![allow(clippy::needless_range_loop, clippy::excessive_precision)]

    use std::f64::consts::PI;

    use thermite::prelude::*;
    use thermite_dsp::delay::{FarrowCoefs, FarrowMinimax, TapFarrow, TapLagrange, TapLinear, TapThiran, Thiran};
    use thermite_dsp::node::{Node, Owned};

    type S = Vector<f64>;
    type V4 = thermite::backend::scalar::f64x4;

    /// `prod_{k != n} (d - k) / (n - k)`, term by term.
    fn lagrange_direct(d: f64, taps: usize) -> Vec<f64> {
        (0..taps)
            .map(|n| (0..taps).filter(|&k| k != n).map(|k| (d - k as f64) / (n as f64 - k as f64)).product())
            .collect()
    }

    /// Farrow 1988, Table I (8 taps, cubic, 3150 Hz at 9600 Hz, pass-through at mu = +-1/2).
    const TABLE_I: [[f64; 4]; 8] = [
        [-0.013824, 0.003143, 0.055298, -0.012573],
        [0.054062, -0.019287, -0.216248, 0.077148],
        [-0.157959, 0.100800, 0.631836, -0.403198],
        [0.616394, -1.226364, -0.465576, 0.905457],
        [0.616394, 1.226364, -0.465576, -0.905457],
        [-0.157959, -0.100800, 0.631836, 0.403198],
        [0.054062, 0.019287, -0.216248, -0.077148],
        [-0.013824, -0.003143, 0.055298, 0.012573],
    ];

    /// `|sum_n h_n e^{-j w n} - e^{-j w (c + mu)}|` for Farrow taps at `mu`.
    fn error_modulus(h: &[f64], w: f64, centre: f64, mu: f64) -> f64 {
        let (mut re, mut im) = (-(w * (centre + mu)).cos(), (w * (centre + mu)).sin());
        for (n, &v) in h.iter().enumerate() {
            re += v * (w * n as f64).cos();
            im -= v * (w * n as f64).sin();
        }
        re.hypot(im)
    }

    /// Integrated squared error over `[0, wp] x [-1/2, 1/2]` (2-D Simpson).
    fn cost(h: impl Fn(f64) -> Vec<f64>, centre: f64, wp: f64) -> f64 {
        let (nw, nm) = (400, 200);
        let simpson = |i: usize, n: usize| if i == 0 || i == n { 1.0 } else if i % 2 == 1 { 4.0 } else { 2.0 };
        let mut j = 0.0;
        for b in 0..=nm {
            let mu = b as f64 / nm as f64 - 0.5;
            let taps = h(mu);
            for a in 0..=nw {
                let w = wp * a as f64 / nw as f64;
                j += simpson(a, nw) * simpson(b, nm) * error_modulus(&taps, w, centre, mu).powi(2);
            }
        }
        j * (wp / nw as f64 / 3.0) * (1.0 / nm as f64 / 3.0)
    }

    fn table_taps(mu: f64) -> Vec<f64> {
        TABLE_I.iter().map(|r| r.iter().rev().fold(0.0, |acc, &v| acc * mu + v)).collect()
    }

    #[test]
    fn constrained_least_squares_matches_an_independent_kkt_solve() {
        // Oracle: mpmath at 40 digits. The normal
        // equations from exact integrals (the right side by mpmath quad) and the constraints
        // through a dense KKT solve, not the closed-form projection. Ours solves in f64 with
        // cond(K) cond(M) = 613 * 2.9e3 = 1.8e6 (8x3) and 1.2e4 * 4.6e4 = 5.4e8 (7x4):
        // forward errors up to 1.1e-16 times that times the coefficients' size (~2), so
        // 4e-10 and 1.2e-7.
        let fs = 9600.0;
        let c = FarrowCoefs::<f64>::constrained_least_squares(8, 3, 3150.0, fs, &[-0.5, 0.5]);
        let want_8x3 = [
            -0.013956952789329242, 0.0031584469643786376, 0.055827811157316969, -0.012633787857514551,
            0.054208968526087639, -0.01935003059965181, -0.21683587410435056, 0.077400122398607241,
            -0.15814357329395352, 0.1008941328786168, 0.63257429317581407, -0.40357653151446721, 0.6164318779264012,
            -1.2264835862921074, -0.46572751170560478, 0.9059343451684294, 0.6164318779264012, 1.2264835862921074,
            -0.46572751170560478, -0.9059343451684294, -0.15814357329395352, -0.1008941328786168, 0.63257429317581407,
            0.40357653151446721, 0.054208968526087639, 0.01935003059965181, -0.21683587410435056,
            -0.077400122398607241, -0.013956952789329242, -0.0031584469643786376, 0.055827811157316969,
            0.012633787857514551,
        ];
        let c7 = FarrowCoefs::<f64>::constrained_least_squares(7, 4, 0.5, 2.0, &[0.0]);
        let want_7x4 = [
            0.0, -0.039320748532630987, 0.011682430719733604, 0.049041283381402665, -0.014356993403484085, 0.0,
            0.21583277665697362, -0.10311859261394137, -0.24729287671847966, 0.11673274309662588, 0.0,
            -0.81963782422517245, 0.81085368755252011, 0.35519332632509604, -0.34224094179645813, 1.0, 0.0,
            -1.4386212385898135, 0.0, 0.4794553563982867, 0.0, 0.81963782422517245, 0.81085368755252011,
            -0.35519332632509604, -0.34224094179645813, 0.0, -0.21583277665697362, -0.10311859261394137,
            0.24729287671847966, 0.11673274309662588, 0.0, 0.039320748532630987, 0.011682430719733604,
            -0.049041283381402665, -0.014356993403484085,
        ];
        for (coefs, want, pow, tol) in [(&c, &want_8x3[..], 4, 1e-9), (&c7, &want_7x4[..], 5, 2e-7)] {
            let mut worst = 0.0f64;
            for (i, &w) in want.iter().enumerate() {
                worst = worst.max((coefs.coefficient(i / pow, i % pow) - w).abs());
            }
            println!("constrained LS {}x{} vs KKT oracle: {worst:.2e}", coefs.taps(), pow - 1);
            assert!(worst < tol, "{worst}");
        }

        // Exact pass-through: the Horner sum of O(1) coefficients at mu = +-1/2 (exact
        // powers) rounds to a few ulps.
        let mut pass = 0.0f64;
        for (coefs, mu, tap) in [(&c, 0.5, 4), (&c, -0.5, 3), (&c7, 0.0, 3)] {
            for (n, h) in coefs.taps_at(mu).iter().enumerate() {
                pass = pass.max((h - if n == tap { 1.0 } else { 0.0 }).abs());
            }
        }
        println!("pass-through defect {pass:.2e}");
        assert!(pass < 1e-14, "{pass}");

        // Optimality on the same feasible set: Table I meets the constraints (to its 6
        // printed decimals), so its cost is no lower, and the unconstrained optimum is no higher.
        let wp = 2.0 * PI * 3150.0 / fs;
        let ours = cost(|mu| c.taps_at(mu), 3.5, wp);
        let table = cost(table_taps, 3.5, wp);
        let free = FarrowCoefs::<f64>::least_squares(8, 3, 3150.0, fs);
        let free = cost(|mu| free.taps_at(mu), 3.5, wp);
        let table_dev = (0..32).map(|i| (c.coefficient(i / 4, i % 4) - TABLE_I[i / 4][i % 4]).abs()).fold(0.0, f64::max);
        println!("cost: unconstrained {free:.6e} <= constrained {ours:.6e} <= Table I {table:.6e}; |C - Table I| {table_dev:.2e}");
        assert!(free <= ours && ours <= table, "{free} {ours} {table}");

        // f32: the pass-through index work holds and the design follows the f64 one.
        let c32 = FarrowCoefs::<f32>::constrained_least_squares(8, 3, 3150.0, 9600.0, &[-0.5, 0.5]);
        let mut d32 = 0.0f64;
        for n in 0..8 {
            for m in 0..4 {
                d32 = d32.max((c32.coefficient(n, m) as f64 - c.coefficient(n, m)).abs());
            }
        }
        let h = c32.taps_at(0.5);
        // f32 normal equations: 6e-8 * cond 1.8e6 * size 2 bounds the difference by 0.2
        // (the design belongs in f64), but pass-through still holds to f32 rounding.
        println!("f32 vs f64 {d32:.2e}, f32 tap 4 at mu = 1/2: {}", h[4]);
        assert!(d32 < 0.2, "{d32}");
        for (n, &v) in h.iter().enumerate() {
            assert!((v - if n == 4 { 1.0 } else { 0.0 }).abs() < 1e-6, "{n} {v}");
        }
    }

    #[test]
    #[should_panic(expected = "whole number of samples")]
    fn pass_through_needs_a_whole_sample_delay() {
        // 8 taps: c = 3.5, so mu = 0 puts the delay between taps.
        let _ = FarrowCoefs::<f64>::constrained_least_squares(8, 3, 0.4, 2.0, &[0.0]);
    }

    /// The peak error modulus of `c` over the design grid of `FarrowMinimax`.
    fn grid_peak(c: &FarrowCoefs<f64>, wp: f64, nw: usize, nm: usize) -> f64 {
        let centre = (c.taps() - 1) as f64 / 2.0;
        let mut peak = 0.0f64;
        for j in 0..nm {
            let mu = j as f64 / (nm - 1) as f64 - 0.5;
            let h = c.taps_at(mu);
            for i in 0..nw {
                peak = peak.max(error_modulus(&h, wp * i as f64 / (nw - 1) as f64, centre, mu));
            }
        }
        peak
    }

    #[test]
    fn minimax_matches_an_lp_oracle() {
        // Oracle: scipy 1.18.1's HiGHS LP solver. The same
        // grid problem (41 frequencies x 21 delays) as an LP with |E| replaced by its
        // 128-gon, so its optimum t and the true peak of its solution bracket the minimax
        // error E*: t <= E* <= LP peak (<= t / cos(pi/128)). Lawson's certificate brackets it
        // too: lower_bound <= E* <= peak. So peak >= t, lower_bound <= LP peak, and with the
        // stop rule peak <= (1 + tol) lower_bound <= (1 + tol) LP peak. Slack 1e-6 covers
        // the LP solver's feasibility tolerance.
        // (name, taps, degree, band, fs, pass-through, LP t, LP peak).
        type Case = (&'static str, usize, usize, f64, f64, &'static [f64], f64, f64);
        let cases: [Case; 3] = [
            ("8x3 band fs/4", 8, 3, 0.5, 2.0, &[], 1.9210792137e-03, 1.9216584722e-03),
            ("8x3 Farrow 1988 region, pass-through +-1/2", 8, 3, 3150.0, 9600.0, &[-0.5, 0.5], 8.8033388882e-03, 8.8059910880e-03),
            ("5x3 band 0.3 fs, pass-through 0", 5, 3, 0.6, 2.0, &[0.0], 2.5343849163e-02, 2.5351484557e-02),
        ];
        for (name, taps, degree, band, fs, pass, t_lp, lp_peak) in cases {
            let mut spec = FarrowMinimax::new(taps, degree, band, fs);
            spec.pass_through = pass.to_vec();
            (spec.band_points, spec.delay_points) = (41, 21);
            spec.max_iterations = 5000;
            let tol = spec.tolerance;
            let d = spec.design();
            let wp = 2.0 * PI * band / fs;
            let peak = grid_peak(&d.coefs, wp, 41, 21);
            let ls = FarrowCoefs::<f64>::constrained_least_squares(taps, degree, band, fs, pass);
            let ls_peak = grid_peak(&ls, wp, 41, 21);
            println!(
                "{name}: peak {:.8e} lower {:.8e} ({} iterations); LP [{t_lp:.8e}, {lp_peak:.8e}]; LS peak {ls_peak:.4e}",
                d.peak, d.lower_bound, d.iterations
            );
            assert!((peak - d.peak).abs() < 1e-14, "{peak} {}", d.peak);
            assert!(d.peak <= d.lower_bound * (1.0 + tol), "did not converge");
            assert!(d.peak >= t_lp * (1.0 - 1e-6), "{} {t_lp}", d.peak);
            assert!(d.lower_bound <= lp_peak * (1.0 + 1e-6), "{} {lp_peak}", d.lower_bound);
            assert!(d.peak < ls_peak, "{} {ls_peak}", d.peak);
            let centre = (taps - 1) as f64 / 2.0;
            for &mu in pass {
                for (n, h) in d.coefs.taps_at(mu).iter().enumerate() {
                    let want = if n as f64 == centre + mu { 1.0 } else { 0.0 };
                    assert!((h - want).abs() < 1e-13, "{name} pass-through {n}: {h}");
                }
            }
        }
    }

    // ---------------------------------------------------------------------------------
    // Vibrato: a sinusoid x_n = sin(w n) read at a delay d_n = D0 + A sin(W n). The ideal
    // output is the phase-modulated sinusoid sin(w (n - d_n)). An FIR interpolator with
    // taps h_k(d) on samples k back outputs sum_k h_k(d_n) sin(w (n - k)) = Im(e^{j w n}
    // H(w, d_n)), so its error is exactly Im(e^{j w n} E(w, d_n)) with E(w, d) = H(w, d) -
    // e^{-j w d}: memoryless, bounded by |E| at the input frequency.

    const D0: f64 = 12.0;
    const DEPTH: f64 = 4.0;
    const RATE: f64 = 2.0 * PI * 0.003;

    fn lfo(n: usize) -> f64 {
        D0 + DEPTH * (RATE * n as f64).sin()
    }

    /// `(sum_k h_k e^{-j w (skip + k)}) - e^{-j w d}` as (re, im).
    fn response_error(h: &[f64], skip: f64, w: f64, d: f64) -> (f64, f64) {
        let (mut re, mut im) = (-(w * d).cos(), (w * d).sin());
        for (k, &v) in h.iter().enumerate() {
            let a = w * (skip + k as f64);
            re += v * a.cos();
            im -= v * a.sin();
        }
        (re, im)
    }

    /// Runs a fractional tap per lane (`w` per lane) along the LFO and checks every sample
    /// against `Im(e^{j w n} E(w, d_n))`, with the taps from `taps(d) -> (skip, h)`.
    /// Returns the worst identity defect and each lane's error-to-signal ratio.
    fn check_fir<X: Node<V4>>(
        node: &mut X, set: impl Fn(&mut X, V4), w: [f64; 4], taps: impl Fn(f64) -> (f64, Vec<f64>),
    ) -> (f64, [f64; 4]) {
        let (mut defect, mut err2, mut sig2) = (0.0f64, [0.0; 4], [0.0; 4]);
        for n in 0..4000 {
            let d = lfo(n);
            set(node, V4::splat(d));
            let x = V4::from_slice(&[(w[0] * n as f64).sin(), (w[1] * n as f64).sin(), (w[2] * n as f64).sin(), (w[3] * n as f64).sin()]);
            let y = node.tick(x);
            if n < 64 {
                continue;
            }
            let (skip, h) = taps(d);
            for l in 0..4 {
                let ideal = (w[l] * (n as f64 - d)).sin();
                let (re, im) = response_error(&h, skip, w[l], d);
                // Im(e^{j w n} (re + j im)).
                let predicted = (w[l] * n as f64).sin() * re + (w[l] * n as f64).cos() * im;
                let err = y.extractv(l) - ideal;
                defect = defect.max((err - predicted).abs());
                assert!(err.abs() <= re.hypot(im) + 1e-12);
                err2[l] += err * err;
                sig2[l] += ideal * ideal;
            }
        }
        (defect, core::array::from_fn(|l| (err2[l] / sig2[l]).sqrt()))
    }

    /// `sup_d |E(w, d)|` over the LFO's delays (dense sampling of one LFO period).
    fn sup_error(w: f64, taps: impl Fn(f64) -> (f64, Vec<f64>)) -> f64 {
        (0..=4000)
            .map(|i| {
                let d = D0 + DEPTH * (2.0 * PI * i as f64 / 4000.0).sin();
                let (skip, h) = taps(d);
                let (re, im) = response_error(&h, skip, w, d);
                re.hypot(im)
            })
            .fold(0.0, f64::max)
    }

    #[test]
    fn vibrato_fir_error_is_the_frequency_response_error() {
        // Lanes at 1, 4, 8 and 12 kHz for 48 kHz.
        let w = [1.0, 4.0, 8.0, 12.0].map(|f| 2.0 * PI * f / 48.0);
        // The documented node placement: Lagrange over TAPS samples starting `skip` back,
        // skip = floor(d - c + 1/2), c = (TAPS - 1) / 2, and linear is the 2-tap case.
        fn lagrange_taps(d: f64, taps: usize) -> (f64, Vec<f64>) {
            let skip = (d - (taps - 1) as f64 / 2.0 + 0.5).floor();
            (skip, lagrange_direct(d - skip, taps))
        }
        let mut lin = Owned::<V4, _>::new(TapLinear::<V4>::new(40));
        let (d_lin, r_lin) = check_fir(&mut lin, |x, d| x.node.delay = d, w, |d| lagrange_taps(d, 2));
        let mut lag = Owned::<V4, _>::new(TapLagrange::<V4, 4>::new(40));
        let (d_lag, r_lag) = check_fir(&mut lag, |x, d| x.node.delay = d, w, |d| lagrange_taps(d, 4));
        // A minimax Farrow design for the band to 12.5 kHz at 48 kHz, 8 taps, quartic.
        let mut spec = FarrowMinimax::new(8, 4, 12.5, 48.0);
        (spec.band_points, spec.delay_points) = (64, 21);
        let far_c = spec.design().coefs;
        let mut far = Owned::<V4, _>::new(TapFarrow::<V4, 8, 5>::new(&far_c, 40));
        let farrow_taps = |d: f64| {
            let skip = (d - 3.5 + 0.5).floor();
            (skip, far_c.taps_at(d - skip - 3.5))
        };
        let (d_far, r_far) = check_fir(&mut far, |x, d| x.node.delay = d, w, farrow_taps);
        println!("identity defects: linear {d_lin:.2e}, lagrange-3 {d_lag:.2e}, farrow {d_far:.2e}");
        // The outputs round at ~1e-15, but the test's sine arguments reach w n ~ 6.3e3 rad,
        // where one ulp is 9.1e-13, and the prediction sums a few such terms.
        assert!(d_lin < 5e-12 && d_lag < 5e-12 && d_far < 5e-12);
        for l in 0..4 {
            let s_lin = sup_error(w[l], |d| lagrange_taps(d, 2));
            let s_lag = sup_error(w[l], |d| lagrange_taps(d, 4));
            let s_far = sup_error(w[l], farrow_taps);
            let db = |r: f64| 20.0 * r.log10();
            println!(
                "lane {l}: error/signal dB linear {:.1} (sup|E| {:.1}), lagrange-3 {:.1} ({:.1}), farrow 8x4 {:.1} ({:.1})",
                db(r_lin[l]), db(s_lin), db(r_lag[l]), db(s_lag), db(r_far[l]), db(s_far)
            );
            // rms(error) <= sup|E| and rms(ideal) = 1/sqrt(2) (to the LFO's averaging):
            // ratio <= sqrt(2) sup|E| (2% slack for the finite average of sin^2).
            for (r, s) in [(r_lin[l], s_lin), (r_lag[l], s_lag), (r_far[l], s_far)] {
                assert!(r <= 2f64.sqrt() * s * 1.02, "{l} {r} {s}");
            }
        }
    }

    /// Thiran allpass coefficients `a_1..a_N` by the defining product formula.
    fn thiran_direct(delay: f64, order: usize) -> Vec<f64> {
        let binom = |n: usize, k: usize| (0..k).fold(1.0, |acc, i| acc * (n - i) as f64 / (i + 1) as f64);
        (1..=order)
            .map(|k| {
                let sign = if k % 2 == 1 { -1.0 } else { 1.0 };
                let prod: f64 = (0..=order).map(|i| (delay - order as f64 + i as f64) / (delay - order as f64 + k as f64 + i as f64)).product();
                sign * binom(order, k) * prod
            })
            .collect()
    }

    /// Steady-state response `H(w) = e^{-j w N} conj(A) / A`, `A = sum_k a_k e^{-j w k}`.
    fn allpass_response(a: &[f64], w: f64) -> (f64, f64) {
        let (mut ar, mut ai) = (1.0, 0.0);
        for (k, &v) in a.iter().enumerate() {
            ar += v * (w * (k + 1) as f64).cos();
            ai -= v * (w * (k + 1) as f64).sin();
        }
        let den = ar * ar + ai * ai;
        // conj(A) / A = conj(A)^2 / |A|^2.
        let (qr, qi) = ((ar * ar - ai * ai) / den, -2.0 * ar * ai / den);
        let n = a.len() as f64;
        let (cr, ci) = ((w * n).cos(), -(w * n).sin());
        (cr * qr - ci * qi, cr * qi + ci * qr)
    }

    /// Vibrato through an integer delay line and a Thiran allpass of order `N`: the allpass
    /// takes the local delay `D_n = d_n - K_n` in `[N - 1/2, N + 1/2)` and its input is
    /// `u_n = x_{n - K_n}`. With the frozen-filter (quasi-static) output `q_n = Im(e^{j w
    /// (n - K_n)} H(w, D_n))`, the deviation `e_n = y_n - q_n` obeys `e_n = -sum_k a_k(n)
    /// e_{n-k} - r_n` with the residual `r_n = q_n - sum_k b_k(n) u_{n-k} + sum_k a_k(n)
    /// q_{n-k}` (`b_k = a_{N-k}`, `a_0 = 1`), zero for a constant delay. So `|e_n| <=
    /// beta_n = alpha_n max_k beta_{n-k} + |r_n|`, `alpha_n = sum_k |a_k(n)|` (below 1
    /// over the safe range for orders 1-3), starting from `e_{-k} = -q_{-k}` (at rest).
    ///
    /// With `line`, the feed-forward samples come from the line at the current `K_n`
    /// ([`TapThiran`]). Then the frozen filter at `n` driven by `x_{m - K_n}` has the steady
    /// output `p_m = Im(e^{j w (m - K_n)} H(w, D_n))` with `p_n = q_n`, so `r_n = sum_k
    /// a_k(n) (q_{n-k} - p_{n-k})` and by the triangle inequality through `e^{-j w d}`,
    /// `|r_n| <= sum_k |a_k(n)| (s_{n-k} + s_n + w |d_n - d_{n-k}|)` with `s_m = |e^{-j w
    /// K_m} H(w, D_m) - e^{-j w d_m}|` the quasi-static error: no click term. Without
    /// `line` ([`Thiran`] after an integer tap) the stale feed-forward history breaks that
    /// bound at the crossings.
    struct ThiranRun {
        /// Worst `|e_n| - beta_n`.
        violation: f64,
        /// Worst `|r_n|` minus its no-click bound, and the same restricted to crossings.
        excess: f64,
        /// Worst `|r_n|` away from crossings and at them.
        r_smooth: f64,
        r_cross: f64,
        /// Worst `|y_n - ideal_n|` at crossings.
        e_cross: f64,
        /// Worst quasi-static error `|q_n - ideal_n|`.
        quasi: f64,
        /// rms(y - ideal) / rms(ideal).
        ratio: f64,
    }

    fn thiran_vibrato<const N: usize>(w: f64, rate: f64, line: bool) -> ThiranRun {
        let lfo = |n: i64| D0 + DEPTH * (rate * n as f64).sin();
        let split = |n: i64| {
            let d = lfo(n);
            let k = (d - N as f64 + 0.5).floor();
            (k, d - k)
        };
        let q = |n: i64| {
            let (k, dl) = split(n);
            let (hr, hi) = allpass_response(&thiran_direct(dl, N), w);
            let ph = w * (n as f64 - k);
            ph.sin() * hr + ph.cos() * hi
        };
        // Quasi-static error modulus s_m.
        let s = |n: i64| {
            let (k, dl) = split(n);
            let (hr, hi) = allpass_response(&thiran_direct(dl, N), w);
            let (gr, gi) = ((w * k).cos() * hr + (w * k).sin() * hi, (w * k).cos() * hi - (w * k).sin() * hr);
            (gr - (w * lfo(n)).cos()).hypot(gi + (w * lfo(n)).sin())
        };
        let u = |m: i64, k: f64| if m < 0 { 0.0 } else { (w * (m as f64 - k)).sin() };
        let mut naive = Thiran::<S, N>::new(S::splat(split(0).1));
        let mut tap = Owned::<S, _>::new(TapThiran::<S, N>::new(40));
        // History of beta for n - 1 .. n - N, at rest: e = -q.
        let mut beta: Vec<f64> = (1..=N as i64).map(|k| q(-k).abs()).collect();
        let mut run = ThiranRun { violation: 0.0, excess: f64::MIN, r_smooth: 0.0, r_cross: 0.0, e_cross: 0.0, quasi: 0.0, ratio: 0.0 };
        let (mut err2, mut sig2) = (0.0, 0.0);
        let mut ks: Vec<f64> = (1..=N as i64).map(|k| split(-k).0).collect();
        for n in 0..6000i64 {
            let (k, dl) = split(n);
            let y = if line {
                tap.node.delay = S::splat(lfo(n));
                tap.tick(S::splat(u(n, 0.0))).extract::<0>()
            } else {
                naive.set_delay(S::splat(dl));
                naive.tick(S::splat(u(n, k))).extract::<0>()
            };
            let a = thiran_direct(dl, N);
            // r_n with the feed-forward samples actually used: x_{n-i-K} at K = K_n (line)
            // or K_{n-i} (fed by an integer tap).
            let mut r = q(n);
            for i in 0..=N {
                let b = if i == N { 1.0 } else { a[N - 1 - i] };
                r -= b * if line {
                    // The line holds zeros before time 0.
                    u(n - i as i64 - k as i64, 0.0)
                } else {
                    u(n - i as i64, if i == 0 { k } else { ks[i - 1] })
                };
            }
            for i in 1..=N {
                r += a[i - 1] * q(n - i as i64);
            }
            let alpha: f64 = a.iter().map(|v| v.abs()).sum();
            assert!(alpha < 1.0, "{alpha}");
            let b_now = alpha * beta.iter().cloned().fold(0.0, f64::max) + r.abs();
            let e = y - q(n);
            run.violation = run.violation.max(e.abs() - b_now);
            let crossed = ks[0] != k;
            if n > 200 {
                let mut bound = 0.0;
                for i in 1..=N {
                    bound += a[i - 1].abs() * (s(n - i as i64) + s(n) + w * (lfo(n) - lfo(n - i as i64)).abs());
                }
                run.excess = run.excess.max(r.abs() - bound);
                let ideal = (w * (n as f64 - lfo(n))).sin();
                if crossed {
                    run.r_cross = run.r_cross.max(r.abs());
                    run.e_cross = run.e_cross.max((y - ideal).abs());
                } else if ks.iter().all(|&kk| kk == k) {
                    run.r_smooth = run.r_smooth.max(r.abs());
                }
                run.quasi = run.quasi.max((q(n) - ideal).abs());
                err2 += (y - ideal).powi(2);
                sig2 += ideal * ideal;
            }
            beta.rotate_right(1);
            beta[0] = b_now;
            ks.rotate_right(1);
            ks[0] = k;
        }
        run.ratio = (err2 / sig2).sqrt();
        run
    }

    #[test]
    fn vibrato_thiran_transients_are_bounded() {
        let db = |r: f64| 20.0 * r.log10();
        for f in [1.0, 4.0, 8.0] {
            let w = 2.0 * PI * f / 48.0;
            for line in [false, true] {
                for (order, run) in [
                    (1, thiran_vibrato::<1>(w, RATE, line)),
                    (2, thiran_vibrato::<2>(w, RATE, line)),
                    (3, thiran_vibrato::<3>(w, RATE, line)),
                ] {
                    let name = if line { "TapThiran" } else { "integer tap + Thiran" };
                    println!(
                        "{f} kHz {name} {order}: error/signal {:.1} dB; quasi-static {:.2e}; residual smooth {:.2e}, at crossings {:.2e} (excess over the no-click bound {:.2e}); |y - ideal| at crossings {:.2e}",
                        db(run.ratio), run.quasi, run.r_smooth, run.r_cross, run.excess, run.e_cross
                    );
                    // The bounds are proofs. What is left is rounding in the test's sines,
                    // whose arguments reach w n ~ 6.3e3 rad (ulp 9.1e-13), summed a few times.
                    assert!(run.violation < 5e-12, "{order} {}", run.violation);
                    if line {
                        // No click: every residual within the derived bound.
                        assert!(run.excess < 5e-12, "{order} {}", run.excess);
                    } else {
                        // The stale history's click: the crossing residual breaks that bound
                        // and dwarfs the smooth one.
                        assert!(run.excess > 0.0 && run.r_cross > 10.0 * run.r_smooth, "{order}");
                    }
                }
            }
        }
        // The smooth residual is first order in the LFO's slope: halving the rate halves it
        // (to the second-order terms, which shrink 4x).
        let w = 2.0 * PI * 4.0 / 48.0;
        let a = thiran_vibrato::<2>(w, RATE, false).r_smooth;
        let b = thiran_vibrato::<2>(w, RATE / 2.0, false).r_smooth;
        println!("smooth residual ratio at half rate {:.4}", a / b);
        assert!((a / b - 2.0).abs() < 0.05, "{}", a / b);
    }

    #[test]
    fn tap_thiran_at_a_fixed_delay_is_the_allpass_after_an_integer_tap() {
        // At a constant delay d = K + D the tap is the recursion of `Thiran` at D fed by
        // x_{n-K}: the same arithmetic up to the order of the sums.
        for (d, order3) in [(7.3, false), (9.5, true), (12.0, true)] {
            let x = |n: i64| if n < 0 { 0.0 } else { ((n * 7 % 13) as f64 - 6.0) / 6.0 };
            let mut worst = 0.0f64;
            if order3 {
                let k = (d - 3.0f64 + 0.5).floor();
                let dl = d - k;
                let mut tap = Owned::<S, _>::new(TapThiran::<S, 3>::new(20));
                tap.node.delay = S::splat(d);
                let mut f = Thiran::<S, 3>::new(S::splat(dl));
                for n in 0..300i64 {
                    let a = tap.tick(S::splat(x(n))).extract::<0>();
                    let b = f.tick(S::splat(x(n - k as i64))).extract::<0>();
                    worst = worst.max((a - b).abs());
                }
            } else {
                let k = (d - 1.0f64 + 0.5).floor();
                let mut tap = Owned::<S, _>::new(TapThiran::<S, 1>::new(20));
                tap.node.delay = S::splat(d);
                let mut f = Thiran::<S, 1>::new(S::splat(d - k));
                for n in 0..300i64 {
                    let a = tap.tick(S::splat(x(n))).extract::<0>();
                    let b = f.tick(S::splat(x(n - k as i64))).extract::<0>();
                    worst = worst.max((a - b).abs());
                }
            }
            println!("fixed delay {d}: {worst:.2e}");
            // O(1) signals through a stable recursion with sum |a_k| < 1/2: a few ulps.
            assert!(worst < 1e-14, "{d} {worst}");
        }
    }

    #[test]
    fn tap_thiran_lanes_are_independent() {
        // Four lanes on different LFOs (crossing whole samples at different times) against
        // one-lane taps, in f64 and f32.
        type F8 = thermite::backend::scalar::f32x8;
        let lfo = |lane: usize, n: usize| 6.0 + (lane as f64 + 1.0) * 1.3 * (0.01 * (lane + 1) as f64 * n as f64).sin();
        let x = |lane: usize, n: usize| (0.05 * (lane + 2) as f64 * n as f64).sin();
        let mut wide = Owned::<V4, _>::new(TapThiran::<V4, 2>::new(16));
        let mut wide32 = Owned::<F8, _>::new(TapThiran::<F8, 2>::new(16));
        let mut one: Vec<_> = (0..4).map(|_| Owned::<S, _>::new(TapThiran::<S, 2>::new(16))).collect();
        let (mut worst, mut worst32) = (0.0f64, 0.0f64);
        for n in 0..2000 {
            let d: [f64; 4] = core::array::from_fn(|l| lfo(l, n));
            let xs: [f64; 4] = core::array::from_fn(|l| x(l, n));
            wide.node.delay = V4::from_slice(&d);
            let y = wide.tick(V4::from_slice(&xs));
            let d32: [f32; 8] = core::array::from_fn(|l| d[l % 4] as f32);
            let x32: [f32; 8] = core::array::from_fn(|l| xs[l % 4] as f32);
            wide32.node.delay = F8::from_slice(&d32);
            let y32 = wide32.tick(F8::from_slice(&x32));
            for l in 0..4 {
                one[l].node.delay = S::splat(d[l]);
                let want = one[l].tick(S::splat(xs[l])).extract::<0>();
                worst = worst.max((y.extractv(l) - want).abs());
                worst32 = worst32.max((y32.extractv(l) as f64 - want).abs()).max((y32.extractv(l + 4) as f64 - want).abs());
            }
        }
        println!("lanes: f64 {worst:.2e}, f32 {worst32:.2e}");
        // Same arithmetic per lane in f64. In f32 the inputs and delays round at 6e-8
        // relative (delays up to 11: 6.6e-7 absolute, times |d a/d D| < 1 per coefficient),
        // and the recursion (sum |a_k| < 1/2) at most doubles per-sample rounding: 1e-5.
        assert!(worst < 1e-14, "{worst}");
        assert!(worst32 < 1e-5, "{worst32}");
    }
}

mod multistage_planner {
    #![allow(clippy::excessive_precision, clippy::approx_constant)]

    use thermite::prelude::*;
    use thermite_dsp::resample::{Extend, resample_poly};

    type S = Vector<f64>;
    type V4 = thermite::backend::scalar::f64x4;

    fn check(name: &str, got: &[f64], want: &[f64], tol: f64) {
        assert_eq!(got.len(), want.len(), "{name} length");
        let worst = got.iter().zip(want).fold(0.0f64, |m, (g, w)| m.max((g - w).abs()));
        println!("{name}: worst {worst:.2e}");
        assert!(worst < tol, "{name}: {worst}");
    }

    /// The signal given to scipy:
    /// `sin(0.7 i) + 0.01 i^2 - 0.3`.
    fn pad_sig(n: usize) -> Vec<f64> {
        (0..n).map(|i| (0.7 * i as f64).sin() + 0.01 * (i * i) as f64 - 0.3).collect()
    }

    #[test]
    fn resample_poly_statistic_padtypes_match_scipy() {
        // Values are O(10) and resample_poly already matches scipy to 5.6e-16 on O(1)
        // signals. Subtracting and re-adding the background adds a few ulps of O(10), and
        // numpy's pairwise mean differs from a plain sum by a few ulps: 1e-13 absolute.
        type Case<'a> = (usize, usize, usize, Extend<S>, &'a [f64]);
        let cases: [Case; 16] = [
            (37, 3, 2, Extend::Mean, &PAD_MEAN_37_3_2),
            (37, 3, 2, Extend::Median, &PAD_MEDIAN_37_3_2),
            (37, 3, 2, Extend::Maximum, &PAD_MAXIMUM_37_3_2),
            (37, 3, 2, Extend::Minimum, &PAD_MINIMUM_37_3_2),
            (37, 2, 5, Extend::Mean, &PAD_MEAN_37_2_5),
            (37, 2, 5, Extend::Median, &PAD_MEDIAN_37_2_5),
            (37, 2, 5, Extend::Maximum, &PAD_MAXIMUM_37_2_5),
            (37, 2, 5, Extend::Minimum, &PAD_MINIMUM_37_2_5),
            (36, 3, 2, Extend::Mean, &PAD_MEAN_36_3_2),
            (36, 3, 2, Extend::Median, &PAD_MEDIAN_36_3_2),
            (36, 3, 2, Extend::Maximum, &PAD_MAXIMUM_36_3_2),
            (36, 3, 2, Extend::Minimum, &PAD_MINIMUM_36_3_2),
            (36, 2, 5, Extend::Mean, &PAD_MEAN_36_2_5),
            (36, 2, 5, Extend::Median, &PAD_MEDIAN_36_2_5),
            (36, 2, 5, Extend::Maximum, &PAD_MAXIMUM_36_2_5),
            (36, 2, 5, Extend::Minimum, &PAD_MINIMUM_36_2_5),
        ];
        for (n, up, down, mode, want) in cases {
            let x = pad_sig(n);
            let xs: Vec<S> = x.iter().map(|&a| S::splat(a)).collect();
            let y: Vec<f64> = resample_poly(&xs, up, down, None, mode).iter().map(|v| v.extractv(0)).collect();
            check(&format!("{mode:?} n={n} {up}/{down}"), &y, want, 1e-13);
            // Four lanes, lane l the signal times (l + 1): the statistics scale with it.
            let x4: Vec<V4> = x.iter().map(|&a| V4::from_slice(&[a, 2.0 * a, 3.0 * a, 4.0 * a])).collect();
            let mode4 = match mode {
                Extend::Mean => Extend::Mean,
                Extend::Median => Extend::Median,
                Extend::Maximum => Extend::Maximum,
                _ => Extend::Minimum,
            };
            let y4 = resample_poly(&x4, up, down, None, mode4);
            for l in 0..4 {
                let got: Vec<f64> = y4.iter().map(|v| v.extractv(l)).collect();
                let scaled: Vec<f64> = want.iter().map(|w| w * (l + 1) as f64).collect();
                check(&format!("{mode:?} n={n} {up}/{down} lane {l}"), &got, &scaled, 4e-13);
            }
        }
    }

    #[test]
    fn statistic_extension_in_upfirdn_is_a_constant_pad() {
        // numpy.pad(mode='mean' / 'median' / 'maximum' / 'minimum') with the whole signal:
        // [1, 2, 3, 1] has mean 7/4, median 3/2, maximum 3, minimum 1 (all exact).
        use thermite_dsp::resample::upfirdn;
        let x: Vec<S> = [1.0, 2.0, 3.0, 1.0].iter().map(|&a| S::splat(a)).collect();
        let h = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        for (mode, c) in [(Extend::Mean, 1.75), (Extend::Median, 1.5), (Extend::Maximum, 3.0), (Extend::Minimum, 1.0)] {
            // h = delta at 0: output k = x[k], the constant past the end.
            let y: Vec<f64> = upfirdn(&h, &x, 1, 1, mode).iter().map(|v| v.extractv(0)).collect();
            assert_eq!(y, [1.0, 2.0, 3.0, 1.0, c, c, c, c, c, c], "{mode:?}");
            let h2 = [0.0, 0.0, 0.0, 1.0];
            let y: Vec<f64> = upfirdn(&h2, &x, 1, 1, mode).iter().map(|v| v.extractv(0)).collect();
            // Output k = x[k - 3]: the first three reach before the start.
            assert_eq!(&y[..4], &[c, c, c, 1.0], "{mode:?}");
        }
    }

    const PAD_MEAN_37_3_2: [f64; 56] = [
        -0.3026556414418753, -0.33716977457645747, 0.8359077841816096, 0.7234156890536321, 0.5649191692071978, 0.6534746860072045, 0.19263255744008756, -0.2745601637711337, -0.5263694994293591, -0.8145415175594533, -0.8804577845207069, -0.6612584718700312, -0.2939169853810393, 0.22829703955872604, 0.8192661653969213, 1.3553353787320206, 1.7632781117425664, 1.9817833913223235, 1.993334191821016, 1.8334951997805433, 1.5693697663876072, 1.2918311795154382, 1.104343839763942, 1.0855153575861451, 1.2791248820606183, 1.693351929789848, 2.285071633422657, 2.9729517894955224, 3.662581064710311, 4.261082707535847, 4.690976888449304, 4.915600210349913, 4.950391709938223, 4.843580337635634, 4.677698985524223, 4.558616769897532, 4.572730864983417, 4.781957804278504, 5.218811409321518, 5.856242635713976, 6.626213929160521, 7.465687630022094, 8.224473767598994, 8.8272361731288, 9.349101260870654, 9.539962717599874, 9.511886160141533, 9.710157390731897, 9.545754904886106, 9.368347277024085, 10.160390497305507, 10.291964200578512, 10.335501677255177, 12.769431228192275, 12.732449180096715, 6.844807580830857,
    ];
    const PAD_MEDIAN_37_3_2: [f64; 56] = [
        -0.301984383716261, -0.22521086980200566, 0.7638219219227307, 0.7240869467792459, 0.6021736848313974, 0.6260894598116504, 0.1933038151657014, -0.25920116105680524, -0.537271903706801, -0.813870259833839, -0.8748686518602224, -0.664647662359537, -0.293245727655425, 0.22964763165601498, 0.8189305365341135, 1.3560066364576346, 1.7629424828797595, 1.9814477624595161, 1.9940054495466297, 1.8331595709177348, 1.5690341375247991, 1.2925024372410518, 1.1040082109011342, 1.0851797287233378, 1.2797961397862319, 1.6930163009270407, 2.28473600455985, 2.9736230472211367, 3.6622454358475034, 4.260747078673039, 4.691648146174918, 4.915264581487105, 4.950056081075416, 4.844251595361248, 4.677363356661415, 4.558281141034724, 4.573402122709032, 4.781622175415697, 5.218475780458711, 5.8569138934395895, 6.625878300297712, 7.467038222119383, 8.225145025324608, 8.823846982639294, 9.354690393531138, 9.540633975325488, 9.500983755864091, 9.725516393446226, 9.546426162611722, 9.340962050828532, 10.197645012929707, 10.292635458304126, 10.263415814996296, 12.881390132966725, 12.73312043782233, 6.078785191445647,
    ];
    const PAD_MAXIMUM_37_3_2: [f64; 56] = [
        -0.3078967490131195, -1.2113327690428317, 1.3987463840934282, 0.7181745814823888, 0.2740399488267098, 0.867295564154146, 0.18739144986884604, -0.39448159236872904, -0.44124470842456454, -0.8197826251306974, -0.9240971265882472, -0.6347960398456038, -0.2991580929522826, 0.21775176283913744, 0.8218867191825421, 1.3500942711607777, 1.7658986655281907, 1.9844039451079496, 1.9880930842497726, 1.8361157535661707, 1.5719903201732333, 1.286590071944195, 1.1069643935495677, 1.0881359113717703, 1.2738837744893754, 1.695972483575476, 2.2876921872082807, 2.967710681924279, 3.6652016184959404, 4.263703261321474, 4.68573578087806, 4.918220764135538, 4.9530122637238465, 4.838339230064391, 4.680319539309849, 4.5612373236831605, 4.567489757412176, 4.78457835806413, 5.221431963107142, 5.851001528142732, 6.628834482946145, 7.45514235330251, 8.219232660027751, 8.85369860515323, 9.305461918803115, 9.534721610028631, 9.597010951146329, 9.590235962134303, 9.540513797314864, 9.58216815517103, 9.869511276925019, 10.28672309300727, 10.898340277166994, 11.8952682337259, 12.727208072525473, 12.825827376284163,
    ];
    const PAD_MINIMUM_37_3_2: [f64; 56] = [
        -0.29968989629600973, 0.1574861015514425, 0.5174186436890695, 0.7263814341994974, 0.7295167517124406, 0.5324815136998133, 0.19559830258595312, -0.20670114925672478, -0.5745384088218085, -0.8115757724135877, -0.8557639263721578, -0.6762325643223317, -0.29095124023517416, 0.2342642140190474, 0.8177832928239865, 1.3583011238778862, 1.7617952391696328, 1.980300518749389, 1.9962999369668815, 1.8320123272076083, 1.5678868938146722, 1.2947969246613034, 1.1028609671910075, 1.084032485013211, 1.2820906272064834, 1.691869057216913, 2.2835887608497227, 2.975917534641388, 3.661098192137377, 4.259599834962912, 4.69394263359517, 4.914117337776978, 4.94890883736529, 4.846546082781499, 4.676216112951288, 4.557133897324598, 4.575696610129283, 4.780474931705569, 5.217328536748582, 5.859208380859841, 6.624731056587585, 7.471654804482415, 8.227439512744862, 8.8122620806765, 9.373795119019206, 9.542928462745742, 9.463717250749085, 9.778016405246309, 9.54872065003197, 9.247354104716695, 10.324988079810748, 10.29492994572438, 10.017012536762635, 13.264087104320176, 12.735414925242583, 3.4603740074738782,
    ];
    const PAD_MEAN_37_2_5: [f64; 15] = [
        1.1895868576951778, 0.3844028566490536, -0.22429354926986722, -0.7108252941430475, 1.422807130447017, 1.8399753894385218, 1.0998508327460326, 2.4258418558752286, 4.714950537118316, 4.691049860383558, 5.017651659258106, 7.592041865182375, 9.637747487762702, 9.437593617380788, 11.492000556112814,
    ];
    const PAD_MEDIAN_37_2_5: [f64; 15] = [
        0.8575619096005105, 0.46679148337349785, -0.2659657396617878, -0.6849233619612671, 1.406825133183396, 1.8512057302997302, 1.0941782178181003, 2.429951981620481, 4.714594398553695, 4.690909165964002, 5.021068563556264, 7.587667147662884, 9.64515371325538, 9.428261031613522, 11.494231200937156,
    ];
    const PAD_MAXIMUM_37_2_5: [f64; 15] = [
        3.782001667831935, -0.2588786116048958, 0.10107839691307596, -0.9130647733886139, 1.5475928329658633, 1.7522901051291644, 1.1441419953100649, 2.393750439508292, 4.7177312284328785, 4.692148387163105, 4.990972840819319, 7.626199185446337, 9.57992048179641, 9.51046143559376, 11.47458392307975,
    ];
    const PAD_MINIMUM_37_2_5: [f64; 15] = [
        -0.27736293005915613, 0.748411583042514, -0.40840926467465305, -0.5963855987691467, 1.352195606739845, 1.8895931854423966, 1.0747881339569954, 2.4440011783124165, 4.713377048756131, 4.690428245501635, 5.032748196622914, 7.57271352562979, 9.670469609931203, 9.39636046671228, 11.50185597200974,
    ];
    const PAD_MEAN_36_3_2: [f64; 54] = [
        -0.3025100551204516, -0.3128874691746133, 0.8202733786285039, 0.7235612753750553, 0.5729991475510987, 0.6475352171697875, 0.1927781437615108, -0.27122901297675783, -0.5287340769572704, -0.8143959312380296, -0.8792455805743873, -0.6619935394262666, -0.29377139905961647, 0.22858996391204833, 0.8191933722362088, 1.3554809650534438, 1.7632053185818548, 1.9817105981616114, 1.9934797781424392, 1.8334224066198308, 1.5692969732268942, 1.291976765836861, 1.1042710466032295, 1.0854425644254326, 1.279270468382041, 1.6932791366291355, 2.284998840261946, 2.973097375816946, 3.662508271549599, 4.261009914375134, 4.691122474770728, 4.915527417189201, 4.950318916777511, 4.843725923957058, 4.677626192363511, 4.5585439767368205, 4.5728764513048406, 4.781885011117792, 5.218738616160806, 5.856388222035399, 6.645260064025569, 7.431967965285289, 8.224619353920417, 8.909708787077507, 9.229642808521753, 9.540108303921297, 9.742232463030506, 9.398706795463925, 9.545900491207531, 9.932536200672054, 9.386262848403417, 10.292109786899935, 12.086389984846269, 9.15334529868451,
    ];
    const PAD_MEDIAN_36_3_2: [f64; 54] = [
        -0.301687654445435, -0.17571947043553626, 0.7319563887173308, 0.7243836760500719, 0.6186420319867765, 0.6139838290079584, 0.1936005444365274, -0.2524117186382959, -0.5420913081591454, -0.813573530563013, -0.8723979774893942, -0.6661458529713791, -0.2929489983845994, 0.23024466047656977, 0.8187821718987003, 1.3563033657284604, 1.7627941182443463, 1.981299397824103, 1.9943021788174558, 1.8330112062823223, 1.5688857728893861, 1.2927991665118779, 1.103859846265721, 1.0850313640879248, 1.2800928690570579, 1.6928679362916275, 2.2845876399244367, 2.9739197764919627, 3.6620970712120906, 4.260598714037625, 4.691944875445744, 4.915116216851693, 4.949907716440003, 4.844548324632074, 4.677214992026002, 4.558132776399312, 4.573698851979858, 4.781473810780283, 5.218327415823296, 5.857210622710415, 6.6477678005401035, 7.428429870727067, 8.225441754595435, 8.918260008353519, 9.218067306234637, 9.540930704596315, 9.76440381187271, 9.369465535594024, 9.546722891882547, 9.98602780848674, 9.312484044236005, 10.292932187574953, 12.267772647573553, 8.734728737663412,
    ];
    const PAD_MAXIMUM_36_3_2: [f64; 54] = [
        -0.30706716073833995, -1.0729659523734938, 1.309657523250074, 0.7190041697571665, 0.3200817419637847, 0.8334509442904423, 0.1882210381436238, -0.3754998390452329, -0.45471867886890394, -0.8189530368559179, -0.9171896769688352, -0.6389846436914794, -0.2983285046775048, 0.21942092108516675, 0.8214719250451541, 1.3509238594355555, 1.765483871390801, 1.9839891509705598, 1.9889226725245504, 1.8357009594287756, 1.57157552603584, 1.2874196602189727, 1.106549599412178, 1.0877211172343824, 1.2747133627641531, 1.6955576894380808, 2.2872773930708874, 2.9685402701990586, 3.664786824358546, 4.26328846718408, 4.68656536915284, 4.917805969998147, 4.9525974695864585, 4.83916881833917, 4.6799047451724585, 4.560822529545767, 4.568319345686953, 4.784163563926738, 5.221017168969752, 5.851831116417511, 6.631364136522426, 7.451573336581433, 8.22006224830253, 8.862324562209347, 9.293785249189646, 9.53555119830341, 9.619376072667103, 9.560739140129225, 9.541343385589643, 9.63612726779118, 9.795087662349038, 10.287552681282047, 11.081308184195535, 11.47299305667286,
    ];
    const PAD_MINIMUM_36_3_2: [f64; 54] = [
        -0.29968989629600973, 0.1574861015514425, 0.5174186436890695, 0.7263814341994974, 0.7295167517124406, 0.5324815136998133, 0.19559830258595312, -0.20670114925672478, -0.5745384088218085, -0.8115757724135877, -0.8557639263721578, -0.6762325643223317, -0.29095124023517416, 0.2342642140190474, 0.8177832928239865, 1.3583011238778862, 1.7617952391696328, 1.980300518749389, 1.9962999369668815, 1.8320123272076083, 1.5678868938146722, 1.2947969246613034, 1.1028609671910075, 1.084032485013211, 1.2820906272064834, 1.691869057216913, 2.2835887608497227, 2.975917534641388, 3.661098192137377, 4.259599834962912, 4.69394263359517, 4.914117337776978, 4.94890883736529, 4.846546082781499, 4.676216112951288, 4.557133897324598, 4.575696610129283, 4.780474931705569, 5.217328536748582, 5.859208380859841, 6.653859540504228, 7.419835207016479, 8.227439512744862, 8.939032452383124, 9.189948343385652, 9.542928462745742, 9.818261978796482, 9.29843329184813, 9.54872065003197, 10.11596847935925, 9.133262149412836, 10.29492994572438, 12.708383536688675, 7.717834331238566,
    ];
    const PAD_MEAN_36_2_5: [f64; 15] = [
        1.117575335191379, 0.40227178632277427, -0.23333165888606144, -0.7052075308306684, 1.4193408609326053, 1.8502791473941373, 1.0803575911188399, 2.461875213118425, 4.653946824241657, 4.7901374294280785, 4.862720868786061, 7.834056428004285, 9.245510425997269, 10.171611833521427, 8.810157590439195,
    ];
    const PAD_MEDIAN_36_2_5: [f64; 15] = [
        0.7107903835759506, 0.5032113504371223, -0.284386918587368, -0.6734734208194331, 1.3997602962162858, 1.8652393913041636, 1.0706194589532447, 2.472276000859232, 4.644208692076061, 4.805097673338104, 4.843140304069742, 7.865790538015522, 9.194455166295961, 10.272551397635775, 8.403372638823766,
    ];
    const PAD_MAXIMUM_36_2_5: [f64; 15] = [
        3.3716615058304154, -0.15705685805536262, 0.049576925549233763, -0.8810533142840651, 1.5278411384504498, 1.7673810982577027, 1.1343187540260509, 2.404242127830477, 4.70790798714887, 4.707239380291647, 4.971221146303904, 7.65821064455089, 9.528419010432566, 9.612283189143291, 11.06424376107823,
    ];
    const PAD_MINIMUM_36_2_5: [f64; 15] = [
        -0.27736293005915613, 0.748411583042514, -0.40840926467465305, -0.5963855987691467, 1.352195606739845, 1.9015804961896197, 1.0469637963486296, 2.497541372229729, 4.620553029471447, 4.841438778223561, 4.7955756145933, 7.9428783600658095, 9.070432820208676, 10.517751630241168, 7.415219325188661,
    ];

    mod planner {
        use thermite::prelude::*;
        use thermite_dsp::resample::{
            Extend, MultiStageResampler, Quality, ResamplePlan, ResampleSpec, StageFilter, StageKind, resample_poly,
        };

        type S = super::S;
        type V4 = super::V4;

        /// Every chain of stage factor pairs (u | rest of L, d | rest of M, not (1, 1)) of
        /// at most `max` stages that multiplies to L / M.
        fn chains(l: usize, m: usize, max: usize, prefix: &mut Vec<(usize, usize)>, out: &mut Vec<Vec<(usize, usize)>>) {
            if l == 1 && m == 1 {
                out.push(prefix.clone());
                return;
            }
            if prefix.len() == max {
                return;
            }
            for u in (1..=l).filter(|u| l.is_multiple_of(*u)) {
                for d in (1..=m).filter(|d| m.is_multiple_of(*d)) {
                    if u == 1 && d == 1 {
                        continue;
                    }
                    prefix.push((u, d));
                    chains(l / u, m / d, max, prefix, out);
                    prefix.pop();
                }
            }
        }

        #[test]
        fn planner_cost_equals_exhaustive_search() {
            // Oracle: brute force over every ordered factorization into (u, d) stages, each
            // costed by `with_factors`, and the dynamic program must find the same minimum
            // (to the rounding of summing the stage costs in another order).
            let ratios = [(1, 8), (8, 1), (1, 12), (3, 2), (2, 9), (1, 30), (5, 12), (12, 5), (16, 3), (1, 64)];
            for q in [Quality::Fast, Quality::High] {
                let spec: ResampleSpec<f64> = q.spec();
                for (l, m) in ratios {
                    let plan = ResamplePlan::new(l, m, spec, 4);
                    let mut all = Vec::new();
                    chains(l, m, 4, &mut Vec::new(), &mut all);
                    let mut best = f64::INFINITY;
                    let mut arg = Vec::new();
                    for c in &all {
                        if let Some(p) = ResamplePlan::with_factors(l, m, spec, c)
                            && p.cost < best
                        {
                            best = p.cost;
                            arg = c.clone();
                        }
                    }
                    let chain: Vec<(usize, usize)> = plan.stages.iter().map(|s| (s.up, s.down)).collect();
                    println!("{q:?} {l}/{m}: planner {chain:?} {:.3}, exhaustive {arg:?} {best:.3} ({} chains)", plan.cost, all.len());
                    assert!((plan.cost - best).abs() <= 1e-12 * best, "{q:?} {l}/{m}");
                }
            }
        }

        #[test]
        fn halfbands_are_chosen_for_relaxed_octaves() {
            // Decimating by 8 at 80 % passband: the stages before the last have transitions
            // from fs to F_i - fs, centred on a quarter of their rate (Crochiere-Rabiner), so
            // a halfband's half-zero taps beat a full polyphase filter there.
            let plan = ResamplePlan::<f64>::new(1, 8, Quality::Fast.spec(), 4);
            let kinds: Vec<_> = plan.stages.iter().map(|s| (s.up, s.down, s.kind)).collect();
            println!("{kinds:?} cost {:.2}", plan.cost);
            assert!(plan.stages.len() >= 2);
            for s in &plan.stages[..plan.stages.len() - 1] {
                if (s.up, s.down) == (1, 2) {
                    assert_eq!(s.kind, StageKind::Halfband);
                }
            }
            assert_eq!(plan.stages.last().unwrap().kind, StageKind::Polyphase);
        }

        /// Streams `x` then enough zeros to flush, in blocks of uneven sizes.
        fn run<V: FloatVector>(r: &mut MultiStageResampler<V>, x: &[V], flush: usize) -> Vec<V> {
            let mut input = x.to_vec();
            input.extend(core::iter::repeat_n(V::ZERO, flush));
            let mut out = Vec::new();
            let mut at = 0;
            let sizes = [1, 7, 64, 3, 129, 30];
            let mut i = 0;
            while at < input.len() {
                let n = sizes[i % sizes.len()].min(input.len() - at);
                i += 1;
                let mut y = vec![V::ZERO; r.max_outputs(n)];
                let k = r.process(&input[at..at + n], &mut y);
                out.extend_from_slice(&y[..k]);
                at += n;
            }
            out
        }

        fn test_signal(n: usize) -> Vec<f64> {
            (0..n).map(|i| ((i * 7 + 3) % 11) as f64 / 11.0 - 0.4 + 0.3 * (0.21 * i as f64).sin()).collect()
        }

        #[test]
        fn single_stage_plan_equals_resample_poly() {
            // Oracle: resample_poly (itself checked against scipy) with the stage's taps and
            // zero padding. The stream, delayed by floor(c / M) outputs and flushed with zeros,
            // computes the same terms grouped differently (symmetric pairs folded): both are
            // within the dot-product bound of the exact sum (`round_off`).
            for (l, m) in [(3, 2), (2, 5), (1, 3), (4, 1), (5, 7)] {
                let plan = ResamplePlan::<f64>::new(l, m, Quality::Fast.spec(), 1);
                assert_eq!(plan.stages.len(), 1);
                let filters: Vec<StageFilter<f64>> = plan.design::<S>();
                let mut r = MultiStageResampler::<S>::new(&filters);
                let (dn, dd) = r.delay();
                assert_eq!(dd, 1, "single stage delay is whole");
                let x = test_signal(150);
                let xs: Vec<S> = x.iter().map(|&a| S::splat(a)).collect();
                let want: Vec<f64> =
                    resample_poly(&xs, l, m, Some(&filters[0].taps), Extend::Constant(S::ZERO)).iter().map(|v| v.extractv(0)).collect();
                let got = run(&mut r, &xs, filters[0].taps.len() + 2 * m);
                let got: Vec<f64> = got[dn..dn + want.len()].iter().map(|v| v.extractv(0)).collect();
                let amp = x.iter().fold(0.0f64, |a, v| a.max(v.abs()));
                let (stream_err, _) = round_off(&filters, amp);
                super::check(&format!("single stage {l}/{m}"), &got, &want, 2.0 * stream_err);
            }
        }

        /// `gamma_n = n u / (1 - n u)`, Higham's bound factor for `n` roundings, `u = 2^-53`.
        fn gamma(n: usize) -> f64 {
            let nu = n as f64 * f64::EPSILON * 0.5;
            nu / (1.0 - nu)
        }

        /// A bound on the round-off of a cascade with inputs up to `amp` (Higham,
        /// "Accuracy and Stability of Numerical Algorithms", 2nd ed., 2002, eq. 3.5: a
        /// dot product of `n` terms is off by at most `gamma_n sum |t_i w_i|`, and folding
        /// a symmetric pair adds one rounding to a term). Each stage's error is its own
        /// dot bound plus the incoming error times its largest branch gain `S`. Returns the
        /// error bound and the output magnitude bound.
        fn round_off(filters: &[StageFilter<f64>], amp: f64) -> (f64, f64) {
            let (mut err, mut a) = (0.0, amp);
            for f in filters {
                let u = f.up;
                let s = (0..u)
                    .map(|p| f.taps.iter().skip(p).step_by(u).map(|t| (t * u as f64).abs()).sum::<f64>())
                    .fold(0.0f64, f64::max);
                let b = f.taps.len().div_ceil(u);
                err = err * s + gamma(b + 2) * s * a;
                a *= s;
            }
            (err, a)
        }

        /// The cascade's equivalent filter G (at L times the input rate), read off impulse
        /// responses: an impulse at input k gives outputs y_m = g[m M - k L + phase], and
        /// k = 0 .. M covers every residue mod M (L, M coprime). Stored at index m M - k L +
        /// M L.
        fn equivalent_filter(filters: &[StageFilter<f64>], l: usize, m: usize) -> Vec<f64> {
            // Length bound in input samples: each stage's taps span taps / filter rate.
            let (mut a, mut b) = (1usize, 1usize);
            let mut span = 0.0;
            for f in filters {
                span += f.taps.len() as f64 * b as f64 / (a * f.up) as f64;
                a *= f.up;
                b *= f.down;
            }
            let n_in = span.ceil() as usize + 2 * m + 8;
            let mut g = vec![0.0; (n_in + 2 * m) * l + m * l + 8 * m];
            let mut top = 0;
            for k in 0..m {
                let mut r = MultiStageResampler::<S>::new(filters);
                let mut x = vec![S::ZERO; n_in + k];
                x[k] = S::ONE;
                let y = run(&mut r, &x, 0);
                for (mi, v) in y.iter().enumerate() {
                    let idx = mi * m + m * l - k * l;
                    if idx < g.len() {
                        g[idx] = v.extractv(0);
                        if v.extractv(0) != 0.0 {
                            top = top.max(idx + 1);
                        }
                    }
                }
            }
            g.truncate(top);
            g
        }

        /// [`equivalent_filter`] without its leading zeros (for the symmetry check).
        fn trimmed(mut g: Vec<f64>) -> Vec<f64> {
            let first = g.iter().position(|&v| v != 0.0).unwrap_or(0);
            g.drain(..first);
            g
        }

        /// |G(f)| by the direct DTFT at f (units of the input rate, G runs at L).
        fn dtft_mag(g: &[f64], f: f64, l: usize) -> f64 {
            let w = 2.0 * core::f64::consts::PI * f / l as f64;
            let (mut re, mut im) = (0.0, 0.0);
            for (n, &v) in g.iter().enumerate() {
                let (s, c) = (w * n as f64).sin_cos();
                re += v * c;
                im -= v * s;
            }
            re.hypot(im)
        }

        #[test]
        fn cascade_response_meets_its_spec() {
            // Oracle: the composite filter measured from the streaming cascade's own impulse
            // responses, its DTFT evaluated densely on the passband and stopband: within
            // `ripple` dB of L on [0, fp], `attenuation` dB below L from fs to L/2 (the
            // specification itself, no tolerance beyond it).
            let fast: ResampleSpec<f64> = Quality::Fast.spec();
            let spec80 = ResampleSpec { attenuation: 80.0, ..fast };
            let cases: [(usize, usize, ResampleSpec<f64>); 6] =
                [(1, 8, fast), (8, 1, fast), (2, 9, spec80), (9, 2, spec80), (3, 2, spec80), (1, 12, Quality::Medium.spec())];
            for (l, m, spec) in cases {
                let plan = ResamplePlan::<f64>::new(l, m, spec, 4);
                let filters = plan.design::<S>();
                let g = trimmed(equivalent_filter(&filters, l, m));
                let half_low = 0.5 * (l as f64 / m as f64).min(1.0);
                let (fp, fs) = (spec.passband * half_low, spec.stopband * half_low);
                // Linear-phase check: G is symmetric (the stages are, and G is their
                // upsampled convolution).
                let asym = (0..g.len()).fold(0.0f64, |w, i| w.max((g[i] - g[g.len() - 1 - i]).abs()));
                let points = (6 * g.len()).clamp(2000, 30000);
                let (mut pass_db, mut stop_db) = (0.0f64, f64::NEG_INFINITY);
                for i in 0..=points / 4 {
                    let f = fp * i as f64 / (points / 4) as f64;
                    pass_db = pass_db.max((20.0 * (dtft_mag(&g, f, l) / l as f64).log10()).abs());
                }
                let top = 0.5 * l as f64;
                for i in 0..=points {
                    let f = fs + (top - fs) * i as f64 / points as f64;
                    stop_db = stop_db.max(20.0 * (dtft_mag(&g, f, l) / l as f64).log10());
                }
                let chain: Vec<_> = plan.stages.iter().map(|s| (s.up, s.down, s.kind)).collect();
                println!(
                    "{l}/{m} {chain:?}: {} taps in G, asym {asym:.1e}, passband {pass_db:.2e} dB (spec {}), stopband {stop_db:.1} dB (spec -{})",
                    g.len(),
                    spec.ripple,
                    spec.attenuation
                );
                assert!(asym < 1e-13, "{l}/{m} asymmetric");
                assert!(pass_db <= spec.ripple, "{l}/{m} passband");
                assert!(stop_db <= -spec.attenuation, "{l}/{m} stopband");
            }
        }

        #[test]
        fn cascade_is_upfirdn_of_its_equivalent_filter() {
            // Oracle: the noble-identity model. The stream equals upfirdn(g, x, L, M) with g
            // measured from impulses. A random-ish signal exercises every phase at once.
            // Tolerance: the stream's round-off bound, plus upfirdn's own dot bound on g,
            // plus g's taps each carrying the impulse runs' bound (amplitude 1) times the
            // input size, over the taps one output sums.
            for (l, m) in [(1, 8), (8, 1), (2, 9), (9, 2)] {
                let plan = ResamplePlan::<f64>::new(l, m, Quality::Fast.spec(), 4);
                let filters = plan.design::<S>();
                let g = equivalent_filter(&filters, l, m);
                let x = test_signal(300);
                let xs: Vec<S> = x.iter().map(|&a| S::splat(a)).collect();
                let mut r = MultiStageResampler::<S>::new(&filters);
                let got: Vec<f64> = run(&mut r, &xs, 0).iter().map(|v| v.extractv(0)).collect();
                let want: Vec<f64> = thermite_dsp::resample::upfirdn(&g, &xs, l, m, Extend::Constant(S::ZERO))
                    .iter()
                    .map(|v| v.extractv(0))
                    .collect();
                // Stream output j sits at upfirdn index j + L.
                let n = got.len().min(want.len() - l);
                let amp = x.iter().fold(0.0f64, |a, v| a.max(v.abs()));
                let (stream_err, _) = round_off(&filters, amp);
                let (imp_err, _) = round_off(&filters, 1.0);
                let terms = g.len().div_ceil(l);
                let sg = (0..l).map(|p| g.iter().skip(p).step_by(l).map(|t| t.abs()).sum::<f64>()).fold(0.0f64, f64::max);
                let tol = stream_err + gamma(terms) * sg * amp + terms as f64 * imp_err * amp;
                super::check(&format!("upfirdn model {l}/{m} (bound {tol:.1e})"), &got[..n], &want[l..l + n], tol);
            }
        }

        #[test]
        fn lanes_are_independent_channels() {
            // Four lanes carry four different signals, and each must equal its own one-lane run
            // bit for bit (same operations in the same order).
            let plan = ResamplePlan::<f64>::new(2, 9, Quality::Fast.spec(), 4);
            let filters = plan.design::<S>();
            let sigs: Vec<Vec<f64>> = (0..4).map(|l| test_signal(260 + l).into_iter().skip(l).take(250).map(|v| v * (l + 1) as f64).collect()).collect();
            let x4: Vec<V4> = (0..250).map(|i| V4::from_slice(&[sigs[0][i], sigs[1][i], sigs[2][i], sigs[3][i]])).collect();
            let mut r4 = MultiStageResampler::<V4>::new(&filters);
            let y4 = run(&mut r4, &x4, 64);
            for (lane, s) in sigs.iter().enumerate() {
                let xs: Vec<S> = s.iter().map(|&a| S::splat(a)).collect();
                let mut r = MultiStageResampler::<S>::new(&filters);
                let y = run(&mut r, &xs, 64);
                assert_eq!(y.len(), y4.len());
                for (a, b) in y.iter().zip(&y4) {
                    assert_eq!(a.extractv(0), b.extractv(lane), "lane {lane}");
                }
            }
            // After a reset the same input gives the same output.
            r4.reset();
            let again = run(&mut r4, &x4, 64);
            assert!(again.iter().zip(&y4).all(|(a, b)| (0..4).all(|l| a.extractv(l) == b.extractv(l))), "reset");
        }

        #[test]
        fn stricter_presets_cost_more() {
            // Each preset narrows the transition and deepens the stopband of the one before,
            // so every stage needs at least as many taps: the planned cost cannot fall.
            // Printed for the common audio conversions (planning only, no design).
            for (l, m, name) in [(160, 147, "44.1k -> 48k"), (147, 160, "48k -> 44.1k"), (1, 2, "96k -> 48k"), (2, 1, "48k -> 96k"), (147, 320, "96k -> 44.1k")] {
                let mut last = 0.0;
                for q in [Quality::Fast, Quality::Medium, Quality::High, Quality::VeryHigh] {
                    let plan = ResamplePlan::<f64>::new(l, m, q.spec(), 4);
                    let chain: Vec<_> = plan.stages.iter().map(|s| (s.up, s.down, s.kind, s.taps)).collect();
                    println!("{name} {q:?}: {:.1} multiplies/output, {chain:?}", plan.cost);
                    assert!(plan.cost >= last, "{name} {q:?}");
                    last = plan.cost;
                }
            }
        }

        #[test]
        fn audio_rates_pass_a_tone_with_the_planned_delay() {
            // 96 kHz -> 44.1 kHz (147 / 320) and 44.1 -> 48 kHz (160 / 147) at Medium: a tone
            // at 0.3 of the lower rate, compared in steady state with the ideal tone at the
            // input time (k - delay) M / L of output k. The amplitude error is at most the
            // passband deviation (0.05 dB: 5.8e-3) plus the stopband leakage of the tone's
            // own spectrum (none: one tone). The phase is exact for linear-phase stages.
            for (l, m) in [(147, 320), (160, 147)] {
                let plan = ResamplePlan::<f64>::new(l, m, Quality::Medium.spec(), 3);
                let chain: Vec<_> = plan.stages.iter().map(|s| (s.up, s.down, s.kind, s.taps)).collect();
                let mut r = MultiStageResampler::<S>::from_plan(&plan);
                let (dn, dd) = r.delay();
                let delay = dn as f64 / dd as f64;
                let f0 = 0.3 * (l as f64 / m as f64).min(1.0);
                let n = 6000;
                let xs: Vec<S> = (0..n).map(|i| S::splat((2.0 * core::f64::consts::PI * f0 * i as f64).sin())).collect();
                let y: Vec<f64> = run(&mut r, &xs, 0).iter().map(|v| v.extractv(0)).collect();
                let ratio = m as f64 / l as f64;
                let mut worst = 0.0f64;
                let lo = (delay as usize) + y.len() / 4;
                for (k, &v) in y.iter().enumerate().take(y.len() * 3 / 4).skip(lo) {
                    let t = (k as f64 - delay) * ratio;
                    worst = worst.max((v - (2.0 * core::f64::consts::PI * f0 * t).sin()).abs());
                }
                println!("{l}/{m} {chain:?} cost {:.1}/output, delay {delay:.3}: worst {worst:.2e}", plan.cost);
                assert!(worst < 5.8e-3, "{l}/{m}");
            }
        }
    }

    mod arbitrary_and_f32 {
        use thermite::prelude::*;
        use thermite_dsp::resample::{ArbitraryPlan, MultiStageResampler, Quality, ResamplePlan, ResampleSpec};

        type S = super::S;

        fn run<V: FloatVector>(r: &mut MultiStageResampler<V>, x: &[V]) -> Vec<V> {
            let mut out = Vec::new();
            for chunk in x.chunks(97) {
                let mut y = vec![V::ZERO; r.max_outputs(chunk.len())];
                let k = r.process(chunk, &mut y);
                out.extend_from_slice(&y[..k]);
            }
            out
        }

        /// Worst error against `sin(2 pi f0 t)` at t = (k - delay) / ratio over the middle
        /// half of the output (steady state).
        fn tone_error(y: &[f64], f0: f64, ratio: f64, delay: f64, amp: f64) -> f64 {
            let mut worst = 0.0f64;
            for (k, &v) in y.iter().enumerate().take(y.len() * 3 / 4).skip(y.len() / 4) {
                let t = (k as f64 - delay) / ratio;
                worst = worst.max((v - amp * (2.0 * core::f64::consts::PI * f0 * t).sin()).abs());
            }
            worst
        }

        #[test]
        fn arbitrary_ratios_pass_tones_and_reject_aliases() {
            // Medium: 0.05 dB in the passband (amplitude within 5.8e-3 of the tone, the
            // phase exact for linear-phase stages and the arbitrary stage's exact output
            // times). 97 dB stopband, so a tone above the new Nyquist rate comes out below
            // 3 x 10^(-97/20) = 4.2e-5 (the stopband plus the table interpolation error at
            // the same level by Smith's rule, as for ArbitraryResampler alone).
            let spec: ResampleSpec<f64> = Quality::Medium.spec();
            for ratio in [48000.0 / 44100.0, core::f64::consts::FRAC_PI_2, core::f64::consts::FRAC_1_SQRT_2, 0.3] {
                let plan = ArbitraryPlan::new(ratio, spec, 3, 3);
                let direct = ArbitraryPlan::new(ratio, spec, 0, 3);
                assert!(plan.cost <= direct.cost);
                let chain: Vec<_> = plan.integer.stages.iter().map(|s| (s.up, s.down, s.kind)).collect();
                let mut r = MultiStageResampler::<S>::from_arbitrary_plan(&plan);
                let delay = r.delay_samples();
                let low = ratio.min(1.0);
                let n = 8000;
                let f0 = 0.3 * low;
                let x: Vec<S> = (0..n).map(|i| S::splat((2.0 * core::f64::consts::PI * f0 * i as f64).sin())).collect();
                let y: Vec<f64> = run(&mut r, &x).iter().map(|v| v.extractv(0)).collect();
                let pass = tone_error(&y, f0, ratio, delay, 1.0);
                print!(
                    "ratio {ratio:.6}: integer {chain:?}, arbitrary {} taps x {} phases, cost {:.1} (direct {:.1}), delay {delay:.3}, passband error {pass:.2e}",
                    plan.taps, plan.phases, plan.cost, direct.cost
                );
                assert!(pass < 5.8e-3, "ratio {ratio}");
                if ratio < 1.0 {
                    // Above the stopband edge (the new Nyquist rate), below the old one.
                    let fa = 0.5 * (0.5 * ratio + 0.5);
                    let mut r = MultiStageResampler::<S>::from_arbitrary_plan(&plan);
                    let x: Vec<S> = (0..n).map(|i| S::splat((2.0 * core::f64::consts::PI * fa * i as f64).sin())).collect();
                    let y: Vec<f64> = run(&mut r, &x).iter().map(|v| v.extractv(0)).collect();
                    let leak = y[y.len() / 4..y.len() * 3 / 4].iter().fold(0.0f64, |m, v| m.max(v.abs()));
                    print!(", alias at {fa:.3}: {leak:.2e}");
                    assert!(leak < 4.2e-5, "ratio {ratio} alias");
                }
                println!();
            }
        }

        #[test]
        fn f32_cascade_plans_and_runs() {
            // f32 planning (index ladders, rate checks) and f32 lanes: decimation by 8 and
            // interpolation by 3/2 at Fast (0.1 dB: 1.16e-2 on the tone) on a tone, plus the
            // f32 rounding of a few hundred products (well under 1e-4).
            for (l, m) in [(1usize, 8usize), (3, 2), (2, 9)] {
                let plan = ResamplePlan::<f32>::new(l, m, Quality::Fast.spec(), 4);
                let p64 = ResamplePlan::<f64>::new(l, m, Quality::Fast.spec(), 4);
                let c32: Vec<_> = plan.stages.iter().map(|s| (s.up, s.down, s.kind)).collect();
                let c64: Vec<_> = p64.stages.iter().map(|s| (s.up, s.down, s.kind)).collect();
                assert_eq!(c32, c64, "{l}/{m}: f32 and f64 plans differ");
                let filters = plan.design::<Vector<f32>>();
                for (st, f) in plan.stages.iter().zip(&filters) {
                    println!("  f32 stage {:?}: {} taps, deviation {:.2e} (target {:.2e})", st.kind, f.taps.len(), f.deviation, st.deviation);
                }
                let mut r = MultiStageResampler::<Vector<f32>>::new(&filters);
                let (dn, dd) = r.delay();
                let ratio = l as f64 / m as f64;
                let f0 = 0.3 * ratio.min(1.0);
                let x: Vec<Vector<f32>> = (0..4000).map(|i| Vector::<f32>::splat((2.0 * core::f64::consts::PI * f0 * i as f64).sin() as f32)).collect();
                let y: Vec<f64> = run(&mut r, &x).iter().map(|v| v.extractv(0) as f64).collect();
                let err = tone_error(&y, f0, ratio, dn as f64 / dd as f64, 1.0);
                println!("f32 {l}/{m} {c32:?}: tone error {err:.2e}");
                assert!(err < 1.16e-2 + 1e-4, "{l}/{m}");
            }
        }
    }
}

mod comms_ml_carrier {
    #![allow(clippy::needless_range_loop)]
    #![allow(clippy::excessive_precision)]

    //! Maximum-likelihood timing detectors and the two-slot (2 samples per symbol)
    //! symbol synchronizer. Every expected value is derived: mpmath at 40 digits (marked),
    //! closed forms of the S-curves, the linear loop model, interpolation-error bounds
    //! computed from the textbook Lagrange weights, or an independent reimplementation of
    //! the loop in absolute time.

    use thermite::prelude::*;
    use thermite_dsp::comms::pulse::{raised_cosine, raised_cosine_derivative, root_raised_cosine};
    use thermite_dsp::comms::ted::{
        Gardner, History, MaximumLikelihood, MaximumLikelihoodDd, MuellerMuller, TimingErrorDetector, gardner_gain,
        ml_dd_gain, ml_gain, mueller_muller_gain,
    };
    use thermite_dsp::comms::{
        CarrierLoop, CostasBpsk, CubicLagrange, DecisionAngleBpsk, DecisionAngleQpsk, DecisionBpsk, DecisionQpsk, FarrowBank, Interpolant,
        Interpolator, MatchedSync, PhaseDetector, PiecewiseParabolic, SymbolSync, loop_gains,
    };

    type V1 = Vector<f64>;
    type F1 = Vector<f32>;
    type V4 = thermite::backend::scalar::f64x4;

    const PI: f64 = std::f64::consts::PI;

    // ---------------------------------------------------------------------------------
    // Helpers

    struct SplitMix(u64);

    impl SplitMix {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn uniform(&mut self) -> f64 {
            (self.next() >> 11) as f64 / (1u64 << 53) as f64
        }
        fn sign(&mut self) -> f64 {
            if self.next() >> 63 == 0 { 1.0 } else { -1.0 }
        }
        fn gauss(&mut self) -> f64 {
            let u = 1.0 - self.uniform();
            let v = self.uniform();
            (-2.0 * u.ln()).sqrt() * (2.0 * PI * v).cos()
        }
    }

    /// `sum_j a_j g(t - j)` and its time derivative, symbols within `reach` of `t`. The
    /// pulse and its derivative are the crate's, checked against mpmath to 2e-16 in
    /// `tests/nodes.rs`.
    fn pam(a: &[(f64, f64)], t: f64, b: f64, reach: i64) -> ((f64, f64), (f64, f64)) {
        let c = t.round() as i64;
        let (mut y, mut d) = ((0.0, 0.0), (0.0, 0.0));
        for j in (c - reach).max(0)..=(c + reach).min(a.len() as i64 - 1) {
            let g = raised_cosine(t - j as f64, b);
            let gp = raised_cosine_derivative(t - j as f64, b);
            let aj = a[j as usize];
            y = (y.0 + aj.0 * g, y.1 + aj.1 * g);
            d = (d.0 + aj.0 * gp, d.1 + aj.1 * gp);
        }
        (y, d)
    }

    /// Bound on the omitted tails of `pam`: `|g| <= 1 / (pi t (4 b^2 t^2 - 1))` and
    /// `|g'| <= |g| (pi + 3 / t)` loosely, so `(pi + 1) sum |g|` covers both for t >= 3.
    fn pam_truncation(b: f64, reach: i64) -> f64 {
        let mut s = 0.0;
        for j in reach..20_000 {
            let t = j as f64;
            s += 2.0 / (PI * t * (4.0 * b * b * t * t - 1.0));
        }
        (PI + 1.0) * s
    }

    /// Cubic Lagrange weights through nodes -1, 0, 1, 2 (textbook product form) and their
    /// derivatives in mu.
    fn lagrange(mu: f64) -> ([f64; 4], [f64; 4]) {
        let w = [
            -mu * (mu - 1.0) * (mu - 2.0) / 6.0,
            (mu + 1.0) * (mu - 1.0) * (mu - 2.0) / 2.0,
            -(mu + 1.0) * mu * (mu - 2.0) / 2.0,
            (mu + 1.0) * mu * (mu - 1.0) / 6.0,
        ];
        let dw = [
            -(3.0 * mu * mu - 6.0 * mu + 2.0) / 6.0,
            (3.0 * mu * mu - 4.0 * mu - 1.0) / 2.0,
            -(3.0 * mu * mu - 2.0 * mu - 2.0) / 2.0,
            (3.0 * mu * mu - 1.0) / 6.0,
        ];
        (w, dw)
    }

    /// Worst error over unit symbols of the cubic-Lagrange interpolant (`deriv = false`)
    /// or of its derivative scaled to per symbol by `sps` (`deriv = true`) of `sum_j a_j
    /// g(t - j)`: `max over mu and sampling phase of sum_j |L g - g|`, plus truncation.
    fn interpolation_bound(b: f64, ts: f64, sps: f64, reach: i64, deriv: bool) -> f64 {
        let mut worst = 0f64;
        for si in 0..64 {
            let s = si as f64 / 64.0;
            for mi in 0..=32 {
                let mu = mi as f64 / 32.0;
                let (w, dw) = lagrange(mu);
                let mut e = 0.0;
                for j in -reach..=reach {
                    let j = j as f64;
                    let (mut y, mut want) = (0.0, 0.0);
                    for i in 0..4 {
                        let t = s + (i as f64 - 1.0) * ts - j;
                        y += if deriv { sps * dw[i] } else { w[i] } * raised_cosine(t, b);
                    }
                    let t = s + mu * ts - j;
                    want += if deriv { raised_cosine_derivative(t, b) } else { raised_cosine(t, b) };
                    e += (y - want).abs();
                }
                worst = worst.max(e);
            }
        }
        worst + pam_truncation(b, reach)
    }

    /// The impulse response from input-referred detector noise to the timing error of the
    /// linear loop `tau_{k+1} = tau_k + w_k`, `w_k = -(K1 e_k + I_k)`, `e_k = K_D (tau_k +
    /// n_k)`: `H(z) = ((k1 + k2) z - k1) / (z^2 + (k1 + k2 - 2) z + 1 - k1)`, until it is
    /// below 1e-14 of its peak for a long stretch.
    fn loop_impulse(k1: f64, k2: f64) -> Vec<f64> {
        let (mut h1, mut h2) = (0.0, 0.0);
        let mut out = Vec::new();
        let mut quiet = 0;
        for n in 0..1_000_000 {
            let x1 = if n == 1 { k1 + k2 } else { 0.0 };
            let x2 = if n == 2 { -k1 } else { 0.0 };
            let h = -(k1 + k2 - 2.0) * h1 - (1.0 - k1) * h2 + x1 + x2;
            out.push(h);
            quiet = if h.abs() < 1e-14 && n > 2 { quiet + 1 } else { 0 };
            if quiet > 200 {
                break;
            }
            h2 = h1;
            h1 = h;
        }
        out
    }

    fn norms(h: &[f64]) -> (f64, f64) {
        (h.iter().map(|x| x.abs()).sum(), h.iter().map(|x| x * x).sum())
    }

    /// A received stream `sum_j a_j g(t - j) + nu(t)` sampled at `t_n = t0 + n ts`, `ts =
    /// 1 / (sps (1 + eps))`. `nu` is white noise of two-sided density `s^2` through the
    /// root-raised-cosine matched filter (so its spectrum is `s^2 G(f)`): `nu_i = s sqrt(ts)
    /// sum_m z_{i-m} h_R(m ts)`, whose sample autocovariance is exactly `s^2 g(r ts)` by
    /// Poisson summation (the product of two shifted RRC pulses has band `1 + b < 1 / ts`),
    /// up to the truncation of `h_R` at `rrc_span` symbols.
    struct Stream {
        re: Vec<f64>,
        im: Vec<f64>,
        t0: f64,
        ts: f64,

    }

    #[allow(clippy::too_many_arguments)]
    fn stream(nsym: usize, b: f64, sps: f64, eps: f64, t0: f64, s: f64, qpsk: bool, seed: u64, reach: i64) -> Stream {
        let mut rng = SplitMix(seed);
        let a: Vec<(f64, f64)> = (0..nsym).map(|_| (rng.sign(), if qpsk { rng.sign() } else { 0.0 })).collect();
        let ts = 1.0 / (sps * (1.0 + eps));
        let n = ((nsym as f64 - 1.0 - t0) / ts) as usize;
        let mut re = Vec::with_capacity(n);
        let mut im = Vec::with_capacity(n);
        for i in 0..n {
            let (y, _) = pam(&a, t0 + i as f64 * ts, b, reach);
            re.push(y.0);
            im.push(y.1);
        }
        if s > 0.0 {
            let half = (20.0 / ts) as i64;
            let taps: Vec<f64> = (-half..=half).map(|m| s * ts.sqrt() * root_raised_cosine(m as f64 * ts, b)).collect();
            for arm in 0..(if qpsk { 2 } else { 1 }) {
                let z: Vec<f64> = (0..n + taps.len()).map(|_| rng.gauss()).collect();
                let x = if arm == 0 { &mut re } else { &mut im };
                for i in 0..n {
                    let mut acc = 0.0;
                    for (m, t) in taps.iter().enumerate() {
                        acc += t * z[i + m];
                    }
                    x[i] += acc;
                }
            }
        }
        Stream { re, im, t0, ts }
    }

    /// Timing errors (symbols, wrapped to [-1/2, 1/2)) of each strobe, the strobe
    /// positions in input samples, and the number of ticks that produced two interpolants.
    fn run<D: TimingErrorDetector<V1>>(sync: &mut SymbolSync<V1, D, CubicLagrange>, s: &Stream) -> (Vec<f64>, Vec<f64>, usize) {
        let mut taus = Vec::new();
        let mut pos = Vec::new();
        let mut doubles = 0;
        for n in 0..s.re.len() {
            let outs: [Interpolant<V1>; 2] = sync.tick(V1::splat(s.re[n]), V1::splat(s.im[n]));
            doubles += outs[1].valid.any() as usize;
            assert!(!outs[1].valid.any() || outs[0].valid.any());
            for out in outs {
                if out.strobe.any() {
                    let p = n as f64 - 2.0 + out.mu.extract::<0>();
                    let t = s.t0 + p * s.ts;
                    taus.push(t - t.round());
                    pos.push(p);
                }
            }
        }
        (taus, pos, doubles)
    }

    fn mean_rms(x: &[f64]) -> (f64, f64) {
        let n = x.len() as f64;
        let m = x.iter().sum::<f64>() / n;
        (m, (x.iter().map(|t| (t - m).powi(2)).sum::<f64>() / n).sqrt())
    }

    /// `sum_{q != 0} g'(q)^2` for the raised cosine, `g'(q) = (-1)^q c(q) / q`, `c(q) =
    /// cos(pi b q) / (1 - 4 b^2 q^2)` (sinc vanishes at the integers, so only its slope
    /// `(-1)^q / q` survives the product rule), with the removable point `2 b q = 1` taken
    /// from the crate's derivative.
    fn rc_slope_energy(b: f64) -> f64 {
        let mut s = 0.0;
        for q in 1..200_000 {
            let gp = raised_cosine_derivative(q as f64, b);
            s += 2.0 * gp * gp;
        }
        s
    }

    /// The jitter variance the ML self noise `-a_k sum_{q != 0} a_{k-q} g'(q)` (BPSK, lock)
    /// puts through the loop: its autocovariance is `R(0) = sum g'(q)^2`, `R(r) = -g'(r)^2`
    /// (the pairs a_{k-q} = a_{k+r}, a_{k+r-p} = a_k, with g' odd), so `var tau = sum_r R(r)
    /// sum_n h_n h_{n+r} / K_D^2`.
    fn self_noise_var(b: f64, h: &[f64], kd: f64) -> f64 {
        let r0 = rc_slope_energy(b);
        let auto = |r: usize| h.iter().zip(&h[r..]).map(|(x, y)| x * y).sum::<f64>();
        let mut v = r0 * auto(0);
        for r in 1..400usize.min(h.len()) {
            let gp = raised_cosine_derivative(r as f64, b);
            v -= 2.0 * gp * gp * auto(r);
        }
        v / (kd * kd)
    }

    /// `g''(t)` by a central difference of the crate's `g'` (h = 1e-5: truncation h^2
    /// g'''' / 6 ~ 1e-10, rounding eps / h ~ 1e-11).
    fn rc_second(t: f64, b: f64) -> f64 {
        let h = 1e-5;
        (raised_cosine_derivative(t + h, b) - raised_cosine_derivative(t - h, b)) / (2.0 * h)
    }

    /// The mean timing offset the self noise induces, to first order in the loop gains
    /// (BPSK). With `e_k = K_D tau_k + v_k`, `v_k = -a_k s_k`, `s_k = sum_{q != 0} a_{k-q}
    /// g'(q)`, and `tau_k = taubar + sum_{m >= 1} r_m v_{k-m}` (r the loop's response from v
    /// to tau, simulated below), the next term of `e` in tau correlates with the past
    /// noise:
    /// - DD, `e = -a_k y'_k`: the term `-tau a_k sum_{q != 0} a_{k-q} g''(q)`, and
    ///   `E[a_k a_{k-q} v_{k-m}] = g'(m) [q = m]` (the only pairing of four +-1 symbols),
    ///   so `K_D taubar = sum_{m >= 1} r_m g'(m) g''(m)`.
    /// - NDA, `e = -y_k y'_k` with `y_k = a_k + tau s_k`: additionally `-tau s_k^2`, and
    ///   `E[s_k^2 v_{k-m}] = -2 g'(m) C_m`, `C_m = sum_{r != 0, -m} g'(r) g'(m + r)`, so
    ///   `K_D taubar = sum_m r_m g'(m) (g''(m) - 2 C_m)`.
    fn self_noise_bias(b: f64, kd: f64, k1: f64, k2: f64, nda: bool) -> f64 {
        // tau_{k+1} = tau_k - K1 e_k - I_k, I_k = I_{k-1} + K2 e_k, e_k = K_D tau_k + v_k.
        let (mut tau, mut integ) = (0.0, 0.0);
        let mut r = vec![0.0];
        for k in 0..200_000 {
            let e = kd * tau + if k == 0 { 1.0 } else { 0.0 };
            integ += k2 * e;
            tau -= k1 * e + integ;
            r.push(tau);
            if k > 10 && tau.abs() < 1e-16 && r[k].abs() < 1e-16 {
                break;
            }
        }
        let gp = |t: i64| raised_cosine_derivative(t as f64, b);
        let mut acc = 0.0;
        for m in 1..r.len().min(400) as i64 {
            let mut term = rc_second(m as f64, b);
            if nda {
                let mut c = 0.0;
                for j in -3000i64..=3000 {
                    if j != 0 && j != -m {
                        c += gp(j) * gp(m + j);
                    }
                }
                term -= 2.0 * c;
            }
            acc += r[m as usize] * gp(m) * term;
        }
        acc / kd
    }

    // ---------------------------------------------------------------------------------
    // Interpolator slopes

    #[test]
    fn interpolator_slopes() {
        for k in 0..=20 {
            let mu = k as f64 / 20.0;
            let (_, dw) = lagrange(mu);
            for i in 0..4 {
                let mut x = [V1::ZERO; 4];
                x[i] = V1::ONE;
                let s = CubicLagrange::slope(&x, V1::splat(mu)).extract::<0>();
                assert!((s - dw[i]).abs() < 1e-15, "cubic mu {mu} i {i}: {s} vs {}", dw[i]);
                // Piecewise parabolic: quadratic in mu, so the central difference is exact up
                // to rounding (eps / h ~ 2e-13 at h = 1e-3).
                let p = |m: f64| PiecewiseParabolic::interpolate(&x, V1::splat(m)).extract::<0>();
                let fd = (p(mu + 1e-3) - p(mu - 1e-3)) / 2e-3;
                let ps = PiecewiseParabolic::slope(&x, V1::splat(mu)).extract::<0>();
                assert!((ps - fd).abs() < 1e-11, "parabolic mu {mu} i {i}: {ps} vs {fd}");
            }
            // Exact on cubics.
            let c = |t: f64| 0.3 - 1.7 * t + 0.4 * t * t - 0.9 * t * t * t;
            let cp = |t: f64| -1.7 + 0.8 * t - 2.7 * t * t;
            let x = [V1::splat(c(-1.0)), V1::splat(c(0.0)), V1::splat(c(1.0)), V1::splat(c(2.0))];
            assert!((CubicLagrange::slope(&x, V1::splat(mu)).extract::<0>() - cp(mu)).abs() < 1e-14);
        }
    }

    // ---------------------------------------------------------------------------------
    // ML detectors: S-curves and gains

    #[test]
    fn ml_s_curves_match_closed_forms() {
        // NDA: S(tau) = (pi b / 4) sin(2 pi tau) (Poisson summation, R(1) = b / 8), checked
        // against mpmath sums of -g g' to 1e-13. DD: -g'(tau), mpmath values (40 digits).
        let dd_mpmath: &[(f64, [f64; 4])] = &[
            (0.35, [0.175442828376857715, 0.347887312642341432, 0.818601179409615488, -0.5144001965440888]),
            (0.5, [0.187256171078694546, 0.370887171180473816, 0.865693230552478654, -0.54736009995279639]),
            (1.0, [0.256642029563512946, 0.505363011437205101, 1.1317684842090335, -0.738580808177526774]),
        ];
        let taus = [0.05, 0.1, 0.25, -0.15];
        let mut rng = SplitMix(7);
        let nsym = 6000;
        let reach = 40;
        for &(b, dd) in dd_mpmath {
            for &qpsk in &[false, true] {
                let a: Vec<(f64, f64)> = (0..nsym).map(|_| (rng.sign(), if qpsk { rng.sign() } else { 0.0 })).collect();
                let arms = if qpsk { 2.0 } else { 1.0 };
                for (ti, &tau) in taus.iter().enumerate() {
                    let mut sums = [[0.0f64; 2]; 2];
                    let mut count = 0.0;
                    for k in reach as usize + 2..nsym - reach as usize - 2 {
                        let (y, d) = pam(&a, k as f64 + tau, b, reach);
                        let h = History {
                            cur: (V1::splat(y.0), V1::splat(y.1)),
                            slope: (V1::splat(d.0), V1::splat(d.1)),
                            ..History::zero()
                        };
                        let e = [MaximumLikelihood.error(&h).extract::<0>(), MaximumLikelihoodDd.error(&h).extract::<0>()];
                        for i in 0..2 {
                            sums[i][0] += e[i];
                            sums[i][1] += e[i] * e[i];
                        }
                        count += 1.0;
                    }
                    let want = [arms * PI * b / 4.0 * (2.0 * PI * tau).sin(), arms * dd[ti]];
                    let trunc = pam_truncation(b, reach);
                    for i in 0..2 {
                        let mean = sums[i][0] / count;
                        let sd = (sums[i][1] / count - mean * mean).max(0.0).sqrt();
                        // Five standard errors, plus the sample truncation through a product
                        // of two quantities each below ~3.
                        let tol = 5.0 * sd / count.sqrt() + 8.0 * arms * trunc + 1e-12;
                        println!("ml {i} b {b} qpsk {qpsk} tau {tau}: {mean:.6} vs {:.6} (tol {tol:.1e})", want[i]);
                        assert!((mean - want[i]).abs() <= tol, "detector {i} b {b} tau {tau}: {mean} vs {}", want[i]);
                    }
                }
            }
        }
    }

    #[test]
    fn ml_nda_s_curve_exact_expectation() {
        // The NDA error is bilinear in (y, y'), so its expectation over independent unit
        // symbols is the sum over j of the detector applied to one pulse, (g(tau - j),
        // g'(tau - j)), once per arm. Against (pi b / 4) sin(2 pi tau): the tail beyond
        // 3000 symbols is ~1/t^7, rounding of ~6000 terms below 1e-14.
        let mut worst = 0f64;
        for &b in &[0.25, 0.35, 0.5, 0.8, 1.0] {
            for k in -10..=10 {
                let tau = k as f64 / 21.0;
                let mut sum = 0.0;
                for j in -3000i64..=3000 {
                    let (g, gp) = (raised_cosine(tau - j as f64, b), raised_cosine_derivative(tau - j as f64, b));
                    for arm in 0..2 {
                        let iq = |x: f64| if arm == 0 { (V1::splat(x), V1::ZERO) } else { (V1::ZERO, V1::splat(x)) };
                        let h = History { cur: iq(g), slope: iq(gp), ..History::zero() };
                        sum += MaximumLikelihood.error(&h).extract::<0>();
                    }
                }
                let want = 2.0 * PI * b / 4.0 * (2.0 * PI * tau).sin();
                worst = worst.max((sum - want).abs());
                assert!((sum - want).abs() < 1e-13, "b {b} tau {tau}: {sum} vs {want}");
            }
        }
        println!("NDA S-curve worst {worst:e}");
    }

    #[test]
    fn ml_gains() {
        // DD: -g''(0), mpmath second derivative at 40 digits.
        for &(b, want) in &[(0.25f64, 3.4067184087645377866), (0.35, 3.5188946728298993038), (0.5, 3.7572692339687925277), (1.0, 5.1594725347858114918)] {
            assert!((ml_dd_gain(b) - want).abs() < 2e-15, "b {b}: {} vs {want}", ml_dd_gain(b));
            // NDA: -g''(0) - sum g'(q)^2 (the slope of -sum g g' at 0, product rule, g(q) =
            // delta_q), summed directly. The tail of g'(q)^2 ~ 1/q^6 is far below 1e-12.
            let nda = want - rc_slope_energy(b);
            assert!((ml_gain(b) - nda).abs() < 1e-12, "b {b}: {} vs {nda}", ml_gain(b));
        }
        assert!((ml_gain(0.5f32) as f64 - PI * PI / 4.0).abs() < 1e-6);
        assert!((ml_dd_gain(1.0f32) as f64 - 5.1594725347858114918).abs() < 2e-6);
    }

    // ---------------------------------------------------------------------------------
    // ML loops

    #[test]
    fn ml_loops_noiseless_converge_with_self_noise_jitter() {
        // At lock both ML detectors see the self noise -a_k sum a_{k-q} g'(q) (zero mean,
        // zero spectrum at DC). Its jitter through the loop is computed exactly by
        // `self_noise_var`. Interpolation adds a bounded disturbance: the strobe value is
        // off by at most E and the slope by E' (computed), so the detector by at most c =
        // E' (DD) or (1 + E) E' + D E (NDA, D = sum |g'(q)| the largest slope at lock),
        // through the loop at most sum|h| c / K_D. Expected: rms within [0.6, 1.5] of the
        // self-noise prediction (the sample variance of a correlated series of ~1000
        // independent blocks scatters by a few percent, and the band covers the change of gain
        // and noise from the interpolated slope) plus the bound. The mean is not zero: the
        // self noise correlates with the loop's own past corrections and biases the lock
        // point by `self_noise_bias` (first order in the gains). The mean must match it
        // within the bound, four white-noise standard errors, and 15% of the bias for the
        // neglected second order (the gains here are ~0.05). Sixteen samples per symbol
        // keep the interpolation bound well below the bias.
        let (zeta, reach, sps) = (0.7071, 60, 16.0);
        for &(b, bn) in &[(0.5, 0.02), (1.0, 0.02), (0.5, 0.01)] {
            let dsum: f64 = (1..20_000).map(|q| 2.0 * raised_cosine_derivative(q as f64, b).abs()).sum();
            for &nda in &[false, true] {
                for &(eps, t0) in &[(1e-3, -0.3), (-5e-4, 0.35)] {
                    let s = stream(6000, b, sps, eps, t0, 0.0, false, 21, reach);
                    let e0 = interpolation_bound(b, s.ts, sps, reach, false);
                    let e1 = interpolation_bound(b, s.ts, sps, reach, true);
                    let (kd, c) = if nda { (ml_gain(b), (1.0 + e0) * e1 + dsum * e0) } else { (ml_dd_gain(b), e1) };
                    let g = loop_gains(bn, zeta, kd, 1.0);
                    let h = loop_impulse(g.proportional * kd, g.integral * kd);
                    let (l1, _) = norms(&h);
                    let det = l1 * c / kd;
                    let sd = self_noise_var(b, &h, kd).sqrt();
                    let (taus, _, _) = if nda {
                        let mut sync = SymbolSync::<V1, _, CubicLagrange>::with_bandwidth(MaximumLikelihood, V1::splat(sps), V1::ZERO, bn, zeta, kd, V1::splat(0.2));
                        run(&mut sync, &s)
                    } else {
                        let mut sync = SymbolSync::<V1, _, CubicLagrange>::with_bandwidth(MaximumLikelihoodDd, V1::splat(sps), V1::ZERO, bn, zeta, kd, V1::splat(0.2));
                        run(&mut sync, &s)
                    };
                    let tail = &taus[taus.len() - 4000..];
                    let (mean, rms) = mean_rms(tail);
                    let bias = self_noise_bias(b, kd, g.proportional, g.integral, nda);
                    println!("ml nda {nda} b {b} bn {bn} eps {eps} t0 {t0}: mean {mean:+.3e} (bias {bias:+.3e}) rms {rms:.3e}, self-noise sd {sd:.3e}, det {det:.1e} (E {e0:.1e}, E' {e1:.1e})");
                    assert!(rms <= 1.5 * sd + det, "rms {rms}");
                    assert!(rms >= 0.6 * sd - det, "rms {rms}");
                    let tol = det + 4.0 * sd / (tail.len() as f64).sqrt() + 0.15 * bias.abs();
                    assert!((mean - bias).abs() <= tol, "mean {mean} vs bias {bias} (tol {tol:e})");
                }
            }
        }
    }

    #[test]
    fn ml_dd_loop_jitter_matches_loop_noise_expression() {
        // Matched-filter noise of density s^2 G(f) (see `stream`). The DD error's thermal
        // part -a_k nu'_k is white (independent symbols) with variance s^2 var of the
        // interpolated slope: sum_{i,l} sps^2 w'_i w'_l g((i - l) ts), averaged over mu
        // (exact for the simulated samples, and for a perfect differentiator it is s^2 (-g''(0))
        // and var tau = s^2 sum h^2 / (-g''(0)), the modified Cramer-Rao form of Mengali and
        // D'Andrea). Self noise adds `self_noise_var`. Decisions at s = 0.1 are wrong with
        // probability below 1e-20. Expected rms within [0.8, 1.25] of the prediction plus the
        // deterministic bound (a correlated series of ~200 independent blocks scatters by
        // ~7% in sd).
        let (b, sps, bn, zeta, s_noise, reach) = (0.5, 8.0, 0.01, 0.7071, 0.1, 60);
        let kd = ml_dd_gain(b);
        let g = loop_gains(bn, zeta, kd, 1.0);
        let h = loop_impulse(g.proportional * kd, g.integral * kd);
        let (l1, l2) = norms(&h);
        for seed in [1u64, 2] {
            let s = stream(9000, b, sps, 3e-4, -0.2, s_noise, false, 300 + seed, reach);
            let mut var_slope = 0.0;
            for mi in 0..64 {
                let (_, dw) = lagrange((mi as f64 + 0.5) / 64.0);
                for i in 0..4 {
                    for l in 0..4 {
                        var_slope += sps * sps * dw[i] * dw[l] * raised_cosine((i as f64 - l as f64) * s.ts, b);
                    }
                }
            }
            var_slope *= s_noise * s_noise / 64.0;
            let thermal = l2 * var_slope / (kd * kd);
            let ideal = l2 * s_noise * s_noise / kd;
            let sd = (thermal + self_noise_var(b, &h, kd)).sqrt();
            let det = l1 * interpolation_bound(b, s.ts, sps, reach, true) / kd;
            let mut sync = SymbolSync::<V1, _, CubicLagrange>::with_bandwidth(MaximumLikelihoodDd, V1::splat(sps), V1::ZERO, bn, zeta, kd, V1::splat(0.2));
            let (taus, _, _) = run(&mut sync, &s);
            let tail = &taus[taus.len() - 6000..];
            let (mean, rms) = mean_rms(tail);
            println!("ml dd noisy seed {seed}: mean {mean:+.2e} rms {rms:.3e}, predicted {sd:.3e} (thermal {:.3e}, MCRB form {:.3e}), det {det:.1e}", thermal.sqrt(), ideal.sqrt());
            assert!(rms <= 1.25 * sd + det && rms >= 0.8 * sd - det, "rms {rms} vs {sd}");
            // The self-noise bias (thermal noise adds none: E[a_k a_{k-q} a_{k-m} nu'] = 0),
            // within the bound, four standard errors of the white thermal part (the loop
            // has unit DC gain) and 15% for second order.
            let bias = self_noise_bias(b, kd, g.proportional, g.integral, false);
            let tol = det + 4.0 * (var_slope / (kd * kd) / tail.len() as f64).sqrt() + 0.15 * bias.abs();
            println!("  bias {bias:+.3e}, tol {tol:.1e}");
            assert!((mean - bias).abs() <= tol, "mean {mean}");
        }
    }

    // ---------------------------------------------------------------------------------
    // Two samples per symbol

    /// The loop in absolute time, written independently of `SymbolSync`'s bookkeeping:
    /// interpolant positions `p` (input-sample units) from `offset` on, each computed from
    /// the samples around `floor(p)`, strobes and midpoints alternating, Gardner's detector,
    /// and `p += (sps / 2)(1 + w)`. Returns the strobe positions and errors.
    fn reference_loop(x: &[f64], sps: f64, offset: f64, k1: f64, k2: f64, max_dev: f64) -> Vec<(f64, f64)> {
        let at = |i: i64| if i < 0 || i as usize >= x.len() { 0.0 } else { x[i as usize] };
        let mut p = offset;
        let mut strobe = true;
        let (mut prev, mut mid, mut integ) = (0.0, 0.0, 0.0);
        let mut ti = sps / 2.0;
        let mut out = Vec::new();
        while (p.floor() as usize) + 2 < x.len() {
            let base = p.floor() as i64;
            let (w, _) = lagrange(p - p.floor());
            let y: f64 = (0..4).map(|i| w[i] * at(base - 1 + i as i64)).sum();
            if strobe {
                let e = mid * (y - prev);
                integ += k2 * e;
                let wc = (-(k1 * e + integ)).clamp(-max_dev, max_dev);
                ti = sps / 2.0 * (1.0 + wc);
                out.push((p, e));
                prev = y;
            } else {
                mid = y;
            }
            strobe = !strobe;
            p += ti;
        }
        out
    }

    #[test]
    fn two_sps_matches_absolute_time_reference() {
        // Gardner at exactly 2 samples per symbol with slow receiver clocks (eps < 0, so
        // the interpolant period dips below one sample and some ticks yield two). Strobe
        // positions agree up to the rounding of p (absolute, ulp ~2e-12 near 1e4) versus d
        // (incremental): 1e-9, errors likewise.
        let (b, sps, reach) = (1.0, 2.0, 60);
        let kd = gardner_gain(b);
        let g = loop_gains(0.01, 0.7071, kd, 1.0);
        for &(eps, t0, offset) in &[(-3e-3, 0.3, 0.0), (-8e-3, -0.2, 0.7), (2e-3, 0.1, 1.3)] {
            let s = stream(4000, b, sps, eps, t0, 0.0, false, 9, reach);
            let mut sync = SymbolSync::<V1, _, CubicLagrange>::new(Gardner, V1::splat(sps), V1::splat(offset), V1::splat(g.proportional), V1::splat(g.integral), V1::splat(0.4));
            let mut got = Vec::new();
            let mut doubles = 0;
            for n in 0..s.re.len() {
                let outs = sync.tick(V1::splat(s.re[n]), V1::ZERO);
                doubles += outs[1].valid.any() as usize;
                for o in outs {
                    if o.strobe.any() {
                        got.push((n as f64 - 2.0 + o.mu.extract::<0>(), o.error.extract::<0>()));
                    }
                }
            }
            let want = reference_loop(&s.re, sps, offset, g.proportional, g.integral, 0.4);
            println!("eps {eps}: {} strobes, {} reference, {doubles} double ticks", got.len(), want.len());
            assert_eq!(got.len(), want.len());
            if eps < 0.0 {
                assert!(doubles > 0);
            } else {
                assert_eq!(doubles, 0);
            }
            let mut worst = (0f64, 0f64);
            for (a, r) in got.iter().zip(&want) {
                worst = (worst.0.max((a.0 - r.0).abs()), worst.1.max((a.1 - r.1).abs()));
            }
            println!("  worst position {:.1e}, error {:.1e}", worst.0, worst.1);
            assert!(worst.0 < 1e-9 && worst.1 < 1e-9);
        }
    }

    #[test]
    fn two_sps_loops_lock_with_negative_clock_offset() {
        // Noiseless, 2 samples per symbol, receiver clock slower (eps < 0). Detectors with
        // no self noise at lock: Gardner at b = 1, Mueller and Muller at b = 0.5. The only
        // disturbance is interpolation (E computed at ts), so |tau| <= sum|h| c E / K_D as
        // in tests/nodes.rs. The rate settles to w = (1 + eps)(1 + dtau) - 1.
        let (bn, zeta, reach, sps) = (0.01, 0.7071, 60, 2.0);
        for &(det, b) in &[("gardner", 1.0), ("mm", 0.5)] {
            for &(eps, t0) in &[(-2e-3, -0.3), (-6e-3, 0.35), (-1e-2, 0.1)] {
                let s = stream(5000, b, sps, eps, t0, 0.0, false, 31, reach);
                let e = interpolation_bound(b, s.ts, sps, reach, false);
                let (kd, c) = if det == "gardner" { (gardner_gain(b), 4.0 * e + 2.0 * e * e) } else { (mueller_muller_gain(b), e) };
                let g = loop_gains(bn, zeta, kd, 1.0);
                let (l1, _) = norms(&loop_impulse(g.proportional * kd, g.integral * kd));
                let bound = l1 * c / kd;
                let (taus, pos, doubles, w) = if det == "gardner" {
                    let mut sync = SymbolSync::<V1, _, CubicLagrange>::with_bandwidth(Gardner, V1::splat(sps), V1::ZERO, bn, zeta, kd, V1::splat(0.2));
                    let r = run(&mut sync, &s);
                    (r.0, r.1, r.2, sync.rate_correction().extract::<0>())
                } else {
                    let mut sync = SymbolSync::<V1, _, CubicLagrange>::with_bandwidth(MuellerMuller, V1::splat(sps), V1::ZERO, bn, zeta, kd, V1::splat(0.2));
                    let r = run(&mut sync, &s);
                    (r.0, r.1, r.2, sync.rate_correction().extract::<0>())
                };
                let tail = &taus[taus.len() - 2000..];
                let worst = tail.iter().fold(0f64, |m, t| m.max(t.abs()));
                println!("{det} b {b} eps {eps} t0 {t0}: max |tau| {worst:.2e}, bound {bound:.2e} (E {e:.1e}), w {w:.3e}, {doubles} double ticks");
                assert!(doubles > 0);
                assert!(worst <= bound, "{det}: {worst} > {bound}");
                assert!((w - eps).abs() <= (1.0 + eps) * 2.0 * bound + 1e-15);
                // No slips: consecutive strobes one symbol apart (in symbols, (dp ts)).
                let tp = &pos[pos.len() - 2000..];
                for k in 1..tp.len() {
                    let d = (tp[k] - tp[k - 1]) * s.ts;
                    assert!((d - 1.0).abs() <= 2.0 * bound + 1e-12, "{det}: strobe spacing {d}");
                }
                // And one strobe per transmitted symbol over the locked tail (pull-in may
                // add or drop one strobe before lock).
                let first = (s.t0 + tp[0] * s.ts).round();
                let last = (s.t0 + tp[tp.len() - 1] * s.ts).round();
                assert_eq!((last - first) as usize + 1, tp.len(), "{det}: slip");
            }
        }
    }

    #[test]
    fn two_sps_lanes_match_one_lane_runs() {
        let (b, sps, reach) = (0.5, 2.0, 40);
        let params = [(-4e-3, -0.3), (-1e-2, 0.1), (3e-3, 0.45), (-7e-4, -0.05)];
        let streams: Vec<Stream> = params.iter().enumerate().map(|(i, &(e, t0))| stream(1500, b, sps, e, t0, 0.02, true, 40 + i as u64, reach)).collect();
        let n = streams.iter().map(|s| s.re.len()).min().unwrap();
        let kd = 2.0 * mueller_muller_gain(b);
        let offsets = V4::new([0.0, 0.5, 1.25, 2.0]);
        let mut lanes = SymbolSync::<V4, _, CubicLagrange>::with_bandwidth(MuellerMuller, V4::splat(sps), offsets, 0.02, 0.8, kd, V4::splat(0.3));
        let mut ones: Vec<SymbolSync<V1, _, CubicLagrange>> = (0..4)
            .map(|i| SymbolSync::with_bandwidth(MuellerMuller, V1::splat(sps), V1::splat(offsets.extractv(i)), 0.02, 0.8, kd, V1::splat(0.3)))
            .collect();
        let mut doubles = [0usize; 4];
        for k in 0..n {
            let re = V4::new([streams[0].re[k], streams[1].re[k], streams[2].re[k], streams[3].re[k]]);
            let im = V4::new([streams[0].im[k], streams[1].im[k], streams[2].im[k], streams[3].im[k]]);
            let o = lanes.tick(re, im);
            for i in 0..4 {
                let o1 = ones[i].tick(V1::splat(streams[i].re[k]), V1::splat(streams[i].im[k]));
                for slot in 0..2 {
                    let valid = o[slot].valid.select(V4::ONE, V4::ZERO).extractv(i);
                    assert_eq!(valid, o1[slot].valid.select(V1::ONE, V1::ZERO).extract::<0>());
                    if valid == 1.0 {
                        assert_eq!(o[slot].strobe.select(V4::ONE, V4::ZERO).extractv(i), o1[slot].strobe.select(V1::ONE, V1::ZERO).extract::<0>());
                        assert_eq!(o[slot].mu.extractv(i), o1[slot].mu.extract::<0>());
                        assert_eq!(o[slot].re.extractv(i), o1[slot].re.extract::<0>());
                        assert_eq!(o[slot].im.extractv(i), o1[slot].im.extract::<0>());
                        assert_eq!(o[slot].error.extractv(i), o1[slot].error.extract::<0>());
                        doubles[i] += slot;
                    }
                }
            }
        }
        println!("double ticks per lane {doubles:?}");
        // The slow-clock lanes needed the second slot.
        assert!(doubles[0] > 0 && doubles[1] > 0 && doubles[3] > 0);
    }

    #[test]
    fn two_sps_f32_instance() {
        // Mueller and Muller at 2 samples per symbol, slow clock, f32: the f64 bound plus
        // f32 rounding of samples and interpolants (~1e-7 relative through 1 / K_D and
        // sum|h|: < 1e-5).
        let (b, sps, bn, zeta, reach) = (0.5, 2.0, 0.01, 0.7071, 60);
        let s = stream(3000, b, sps, -4e-3, -0.3, 0.0, false, 5, reach);
        let kd = mueller_muller_gain(b);
        let e = interpolation_bound(b, s.ts, sps, reach, false);
        let g = loop_gains(bn, zeta, kd, 1.0);
        let (l1, _) = norms(&loop_impulse(g.proportional * kd, g.integral * kd));
        let bound = l1 * e / kd + 1e-5;
        let mut sync = SymbolSync::<F1, _, CubicLagrange>::with_bandwidth(MuellerMuller, F1::splat(sps as f32), F1::ZERO, bn as f32, zeta as f32, kd as f32, F1::splat(0.2));
        let mut taus = Vec::new();
        for n in 0..s.re.len() {
            for out in sync.tick(F1::splat(s.re[n] as f32), F1::ZERO) {
                if out.strobe.any() {
                    let p = n as f64 - 2.0 + out.mu.extract::<0>() as f64;
                    let t = s.t0 + p * s.ts;
                    taus.push(t - t.round());
                }
            }
        }
        let worst = taus[taus.len() - 1000..].iter().fold(0f64, |m, t| m.max(t.abs()));
        println!("f32 MM 2 sps: max |tau| {worst:e}, bound {bound:e}");
        assert!(worst <= bound);
    }

    #[test]
    #[should_panic(expected = "sps (1 - max_dev) >= 1")]
    fn too_few_samples_per_symbol_panics() {
        let _ = SymbolSync::<V1, _, CubicLagrange>::new(Gardner, V1::splat(1.5), V1::ZERO, V1::splat(0.01), V1::splat(1e-4), V1::splat(0.5));
    }

    // ---------------------------------------------------------------------------------
    // Matched-filter synchronizer

    /// Unfiltered received samples: `sum_j a_j h_R(t - j) + sigma z` at `t_n = t0 + n ts`,
    /// symbols within `reach` (the omitted RRC tail is bounded by `rrc_tail_sd`).
    #[allow(clippy::too_many_arguments)]
    fn raw_stream(nsym: usize, b: f64, sps: f64, eps: f64, t0: f64, sigma: f64, seed: u64, reach: i64) -> Stream {
        let mut rng = SplitMix(seed);
        let a: Vec<f64> = (0..nsym).map(|_| rng.sign()).collect();
        let ts = 1.0 / (sps * (1.0 + eps));
        let n = ((nsym as f64 - 1.0 - t0) / ts) as usize;
        let mut re = Vec::with_capacity(n);
        for i in 0..n {
            let t = t0 + i as f64 * ts;
            let c = t.round() as i64;
            let mut x = 0.0;
            for j in (c - reach).max(0)..=(c + reach).min(nsym as i64 - 1) {
                x += a[j as usize] * root_raised_cosine(t - j as f64, b);
            }
            re.push(x + sigma * rng.gauss());
        }
        let im = vec![0.0; n];
        Stream { re, im, t0, ts }
    }

    /// `run` for the matched-filter synchronizer (basepoint `L/2` ticks back).
    fn run_mf<D: TimingErrorDetector<V1>>(sync: &mut MatchedSync<V1, D>, taps: usize, s: &Stream) -> (Vec<f64>, Vec<f64>) {
        let mut taus = Vec::new();
        let mut pos = Vec::new();
        for n in 0..s.re.len() {
            for out in sync.tick(V1::splat(s.re[n]), V1::ZERO) {
                if out.strobe.any() {
                    let p = n as f64 - (taps / 2) as f64 + out.mu.extract::<0>();
                    let t = s.t0 + p * s.ts;
                    taus.push(t - t.round());
                    pos.push(p);
                }
            }
        }
        (taus, pos)
    }

    /// The bank's polynomial for interval `k` and its mu-derivative.
    fn bank_poly(bank: &FarrowBank<f64>, k: usize, mu: f64) -> (f64, f64) {
        let (mut y, mut d) = (0.0, 0.0);
        for m in (0..=bank.degree()).rev() {
            d = d * mu + y;
            y = y * mu + bank.coefficient(m, k);
        }
        (y, d)
    }

    /// The scaled matched filter `h(u) = h_R(u / sps) / sps` and its derivative per symbol
    /// (`dh/du * sps`, central difference with step 1e-5: error ~1e-10).
    fn mf_ref(u: f64, b: f64, sps: f64) -> (f64, f64) {
        let h = |u: f64| root_raised_cosine(u / sps, b) / sps;
        let e = 1e-5;
        (h(u), (h(u + e) - h(u - e)) / (2.0 * e) * sps)
    }

    /// The standard deviation of the RRC tail `raw_stream` omits: `sqrt(sum_{|j| > reach}
    /// h_R(j + s)^2)`, worst over the phase `s`.
    fn rrc_tail_sd(b: f64, reach: i64) -> f64 {
        let mut worst = 0f64;
        for si in 0..16 {
            let s = si as f64 / 16.0 - 0.5;
            let v: f64 = (reach + 1..200_000).map(|j| root_raised_cosine(j as f64 + s, b).powi(2) + root_raised_cosine(-(j as f64) + s, b).powi(2)).sum();
            worst = worst.max(v.sqrt());
        }
        worst
    }

    /// `max_s sum_j |h_R(s - j)|`, the largest noiseless unfiltered sample of unit symbols.
    fn rrc_peak(b: f64) -> f64 {
        let mut worst = 0f64;
        for si in 0..64 {
            let s = si as f64 / 64.0;
            worst = worst.max((-20_000i64..20_000).map(|j| root_raised_cosine(s - j as f64, b).abs()).sum());
        }
        worst
    }

    /// Error bounds of the matched-filter output and slope per unit of input magnitude
    /// (`max_mu sum_k`): the fit error summed over the taps (on a 64-point mu grid) plus the
    /// filter tail outside the taps (summed on the sample grid out to 1e5 samples, where the
    /// rest, under `1 / (4 pi b t^2)`, is below 1e-6, evaluated at every fourth mu with a
    /// 10% margin for the points between), and the plain sums `sum |h|`,
    /// `sum |h'|` that scale input errors. Returns `([fit_y, fit_d], [tail_y, tail_d], sy, sd)`.
    fn mf_error_bounds(bank: &FarrowBank<f64>, b: f64, sps: f64) -> ([f64; 2], [f64; 2], f64, f64) {
        let l = bank.taps();
        let half = (l / 2) as f64;
        let (mut ey, mut ed, mut sy, mut sd) = (0f64, 0f64, 0f64, 0f64);
        let (mut tail_y, mut tail_d) = (0f64, 0f64);
        for mi in 0..=64 {
            let mu = mi as f64 / 64.0;
            let (mut fy, mut fd, mut ay, mut ad) = (0.0, 0.0, 0.0, 0.0);
            for k in 0..l {
                let (p, dp) = bank_poly(bank, k, mu);
                let (h, dh) = mf_ref(k as f64 - half + mu, b, sps);
                fy += (p - h).abs();
                fd += (dp * sps - dh).abs();
                ay += p.abs();
                ad += (dp * sps).abs();
            }
            if mi % 4 == 0 {
                // The tail is smooth in mu: every fourth grid point, worst kept separately
                // (bound = worst fit + worst tail).
                let (mut ty, mut td) = (0.0, 0.0);
                for k in 0..50_000i64 {
                    for u in [(l as i64 + k) as f64 - half + mu, -(k as f64) - 1.0 - half + mu] {
                        let (h, dh) = mf_ref(u, b, sps);
                        ty += h.abs();
                        td += dh.abs();
                    }
                }
                tail_y = tail_y.max(ty);
                tail_d = tail_d.max(td);
            }
            ey = ey.max(fy);
            ed = ed.max(fd);
            sy = sy.max(ay);
            sd = sd.max(ad);
        }
        ([ey, ed], [tail_y * 1.1 + 1e-6, tail_d * 1.1 + 1e-6], sy, sd)
    }

    #[test]
    fn farrow_bank_fits_response() {
        // Chebyshev interpolation of degree M on a unit interval errs by at most
        // 2 max|h^(M+1)| / (4^(M+1) (M+1)!). For h(u) = h_R(u / sps) / sps with |H_R| <= 1 on
        // |f| <= B = (1 + b) / 2, |h^(n)| <= sps^-(n+1) 2 (2 pi)^n B^(n+1) / (n + 1).
        let (b, sps) = (0.5f64, 2.0f64);
        for degree in [3usize, 5, 7] {
            let bank = FarrowBank::root_raised_cosine(b, sps, 16, degree);
            assert_eq!(bank.taps(), 32);
            let n = degree + 1;
            let big_b = (1.0 + b) / 2.0;
            let fact: f64 = (1..=n).map(|i| i as f64).product();
            let deriv = sps.powi(-(n as i32 + 1)) * 2.0 * (2.0 * PI).powi(n as i32) * big_b.powi(n as i32 + 1) / (n as f64 + 1.0);
            let bound = 2.0 * deriv / (4f64.powi(n as i32) * fact);
            let mut worst = 0f64;
            for k in 0..bank.taps() {
                for mi in 0..=200 {
                    let mu = mi as f64 / 200.0;
                    let (p, _) = bank_poly(&bank, k, mu);
                    let (h, _) = mf_ref(k as f64 - 16.0 + mu, b, sps);
                    worst = worst.max((p - h).abs());
                }
            }
            println!("degree {degree}: worst fit {worst:.2e}, bound {bound:.2e}");
            assert!(worst <= bound + 1e-15);
        }
    }

    #[test]
    fn matched_sync_open_loop_is_the_matched_filter() {
        // Zero gains: interpolants exactly every sps / 2 samples from `offset`. Each must be
        // (1) the bank's filter at that phase, sum_k x[n-k] p_k(mu), against the truncated
        // matched filter sum_k x[n-k] h(k - L/2 + mu): within the summed fit error, and (2)
        // the raised-cosine signal sum_j a_j g(t - j) (the sampled convolution of two RRC
        // pulses is exact above the Nyquist rate, Poisson): within `mf_error_bounds` plus the
        // RRC tail of the input, and likewise the slope against sum_j a_j g'(t - j).
        let (b, sps, reach) = (0.5, 2.0, 200);
        let bank = FarrowBank::root_raised_cosine(b, sps, 24, 6);
        let l = bank.taps();
        let s = raw_stream(600, b, sps, 0.0, 0.0, 0.0, 3, reach);
        let mut rng = SplitMix(3);
        let a: Vec<f64> = (0..600).map(|_| rng.sign()).collect();
        let xmax = s.re.iter().fold(0f64, |m, x| m.max(x.abs()));
        let ([fy, fd], [ty, td], sy, sd) = mf_error_bounds(&bank, b, sps);
        let (ey, ed) = (xmax * (fy + ty), xmax * (fd + td));
        // The input's omitted RRC tail: at most 6 standard deviations over ~1200 samples.
        let dx = 6.0 * rrc_tail_sd(b, reach);
        let (tail, tail_d) = (dx * sy, dx * sd);
        let mut sync = MatchedSync::<V1, _>::new(&bank, MaximumLikelihood, V1::splat(sps), V1::splat(0.37), V1::ZERO, V1::ZERO, V1::splat(0.2));
        let (mut w_y, mut w_d) = (0f64, 0f64);
        let mut count = 0;
        for n in 0..s.re.len() {
            for out in sync.tick(V1::splat(s.re[n]), V1::ZERO) {
                if !out.valid.any() {
                    continue;
                }
                let mu = out.mu.extract::<0>();
                let p = n as f64 - (l / 2) as f64 + mu;
                assert!((p - (0.37 + count as f64 * sps / 2.0)).abs() < 1e-12);
                count += 1;
                let y = out.re.extract::<0>();
                let (mut fit, mut sumx) = (0.0, 0.0);
                for k in 0..l.min(n + 1) {
                    fit += s.re[n - k] * bank_poly(&bank, k, mu).0;
                    sumx += s.re[n - k].abs();
                }
                assert!((y - fit).abs() <= 1e-14 * sumx.max(1.0));
                // Away from both ends of the record.
                let t = s.t0 + p * s.ts;
                if t > 30.0 && t < 560.0 {
                    let (mut g, mut gp) = (0.0, 0.0);
                    for j in 0..600 {
                        g += a[j] * raised_cosine(t - j as f64, b);
                        gp += a[j] * raised_cosine_derivative(t - j as f64, b);
                    }
                    w_y = w_y.max((y - g).abs());
                    assert!((y - g).abs() <= ey + tail, "t {t}: {y} vs {g}");
                    if out.strobe.any() {
                        // The strobe slope is recorded in the history. Recompute it from
                        // the bank instead (the detector reads the same quantity).
                        let mut d = 0.0;
                        for k in 0..l {
                            d += s.re[n - k] * bank_poly(&bank, k, mu).1 * sps;
                        }
                        w_d = w_d.max((d - gp).abs());
                        assert!((d - gp).abs() <= ed + tail_d, "t {t}: slope {d} vs {gp}");
                    }
                }
            }
        }
        println!("|y - rc| {w_y:.2e} (bound {:.2e}), |y' - rc'| {w_d:.2e} (bound {:.2e})", ey + tail, ed + tail_d);
    }

    #[test]
    fn matched_sync_ml_two_sps_jitter_and_bias() {
        // Two samples per symbol, slow clock (eps < 0), unfiltered input through the bank.
        // Noiseless: the ML self noise gives jitter `self_noise_var` and lock offset
        // `self_noise_bias`, as for the four-point synchronizer but now with an accurate
        // slope at 2 sps. The remaining disturbance is bounded through the loop by sum|h| c /
        // K_D with c from `mf_error_bounds`. Noisy (DD, white noise sigma per raw sample, so
        // N0 / 2 = sigma^2 / sps): the thermal part -a_k nu'_k is white with variance
        // (N0 / 2)(-g''(0)), so var tau = sum h^2 sigma^2 / (sps K_D) (the modified Cramer-Rao
        // form, K_D = -g''(0)), plus self noise. Bands as in the four-point tests.
        let (b, sps, zeta, reach) = (0.5, 2.0, 0.7071, 200);
        let bank = FarrowBank::root_raised_cosine(b, sps, 96, 6);
        let l = bank.taps();
        // The fit error (scaled by the largest noiseless input) is deterministic: through the
        // loop at most sum|h| c / K_D. The truncations (filter tail, and the input's
        // omitted RRC tail at 6 sd through sum|h|) are sums over far symbols: multiplied by
        // a_k in the detector they are zero mean, and their spectrum is at most twice a
        // white one of the same worst-case size T (the a_k pairing leaves -r'(q)^2 terms,
        // as for the self noise), so they enter the rms as 2 sqrt(sum h^2) T / K_D and the
        // mean as 4 T / (K_D sqrt N). A 96-symbol filter keeps T (~1 / (pi b span)) small,
        // real receivers use 8 to 16 symbols at the cost of that much more truncation noise.
        let ([fy, fd], [ty, td], sy, sdd) = mf_error_bounds(&bank, b, sps);
        let (xpk, dx) = (rrc_peak(b), 6.0 * rrc_tail_sd(b, reach));
        let (ey, ed) = (xpk * fy, xpk * fd);
        let (tey, ted) = (xpk * ty + dx * sy, xpk * td + dx * sdd);
        let dsum: f64 = (1..20_000).map(|q| 2.0 * raised_cosine_derivative(q as f64, b).abs()).sum();
        for &(nda, bn, sigma, eps, t0, seed) in &[
            (false, 0.02, 0.0, -4e-3, 0.3, 1u64),
            (true, 0.02, 0.0, -7e-3, -0.2, 2),
            (false, 0.01, 0.15, -3e-3, 0.1, 3),
            (false, 0.01, 0.15, 2e-3, -0.4, 4),
        ] {
            let s = raw_stream(7000, b, sps, eps, t0, sigma, seed, reach);
            let kd = if nda { ml_gain(b) } else { ml_dd_gain(b) };
            let g = loop_gains(bn, zeta, kd, 1.0);
            let h = loop_impulse(g.proportional * kd, g.integral * kd);
            let (l1, l2) = norms(&h);
            let c = if nda { (1.0 + ey) * ed + dsum * ey } else { ed };
            let ct = if nda { (1.0 + tey) * ted + dsum * tey } else { ted };
            let det = l1 * c / kd;
            let thermal = l2 * sigma * sigma / (sps * kd);
            let sd = (thermal + self_noise_var(b, &h, kd)).sqrt();
            let bias = self_noise_bias(b, kd, g.proportional, g.integral, nda);
            let (taus, pos) = if nda {
                let mut sync = MatchedSync::<V1, _>::with_bandwidth(&bank, MaximumLikelihood, V1::splat(sps), V1::ZERO, bn, zeta, kd, V1::splat(0.2));
                run_mf(&mut sync, l, &s)
            } else {
                let mut sync = MatchedSync::<V1, _>::with_bandwidth(&bank, MaximumLikelihoodDd, V1::splat(sps), V1::ZERO, bn, zeta, kd, V1::splat(0.2));
                run_mf(&mut sync, l, &s)
            };
            let tail = &taus[taus.len() - 5000..];
            let (mean, rms) = mean_rms(tail);
            let se = if sigma > 0.0 { (sigma * sigma / (sps * kd) / tail.len() as f64).sqrt() } else { sd / (tail.len() as f64).sqrt() };
            let n_tail = tail.len() as f64;
            let tol = det + 4.0 * se + 4.0 * ct / (kd * n_tail.sqrt()) + 0.15 * bias.abs();
            let tr = 2.0 * l2.sqrt() * ct / kd;
            println!(
                "mf nda {nda} bn {bn} sigma {sigma} eps {eps}: mean {mean:+.3e} (bias {bias:+.3e}, tol {tol:.1e}) rms {rms:.3e} vs {sd:.3e} (thermal {:.3e}), det {det:.1e}, trunc {tr:.1e}",
                thermal.sqrt()
            );
            assert!(rms <= 1.25 * sd + det + tr && rms >= 0.8 * sd - det - tr, "rms {rms} vs {sd}");
            assert!((mean - bias).abs() <= tol, "mean {mean} vs {bias}");
            // No slips over the tail.
            let tp = &pos[pos.len() - 5000..];
            let first = (s.t0 + tp[0] * s.ts).round();
            let last = (s.t0 + tp[tp.len() - 1] * s.ts).round();
            assert_eq!((last - first) as usize + 1, tp.len());
        }
    }

    #[test]
    fn matched_sync_lanes_and_f32() {
        // Four lanes with their own clocks equal four one-lane runs bit for bit, and an f32
        // instance tracks the f64 run: the interpolants differ by f32 rounding of the
        // inputs and of ~L (M + 1) products (relative 6e-8 each, inputs and taps bounded:
        // < 1e-5 with L = 48), until the loops part ways by at most that much in timing.
        let (b, sps, reach) = (0.35, 2.0, 100);
        let bank = FarrowBank::root_raised_cosine(b, sps, 24, 5);
        let bank32 = FarrowBank::root_raised_cosine(b as f32, sps as f32, 24, 5);
        let kd = ml_gain(b);
        let params = [(-4e-3, -0.3), (-1e-2, 0.1), (3e-3, 0.45), (-7e-4, -0.05)];
        let streams: Vec<Stream> = params.iter().enumerate().map(|(i, &(e, t0))| raw_stream(1500, b, sps, e, t0, 0.05, 40 + i as u64, reach)).collect();
        let n = streams.iter().map(|s| s.re.len()).min().unwrap();
        let offsets = V4::new([0.0, 0.5, 1.25, 2.0]);
        let mut lanes = MatchedSync::<V4, _>::with_bandwidth(&bank, MaximumLikelihood, V4::splat(sps), offsets, 0.02, 0.8, kd, V4::splat(0.3));
        let mut ones: Vec<MatchedSync<V1, _>> = (0..4)
            .map(|i| MatchedSync::with_bandwidth(&bank, MaximumLikelihood, V1::splat(sps), V1::splat(offsets.extractv(i)), 0.02, 0.8, kd, V1::splat(0.3)))
            .collect();
        let mut sync32 = MatchedSync::<F1, _>::with_bandwidth(&bank32, MaximumLikelihood, F1::splat(sps as f32), F1::ZERO, 0.02, 0.8, kd as f32, F1::splat(0.3));
        let mut worst32 = 0f64;
        let mut doubles = 0;
        for k in 0..n {
            let re = V4::new([streams[0].re[k], streams[1].re[k], streams[2].re[k], streams[3].re[k]]);
            let o = lanes.tick(re, V4::ZERO);
            for i in 0..4 {
                let o1 = ones[i].tick(V1::splat(streams[i].re[k]), V1::ZERO);
                for slot in 0..2 {
                    let valid = o[slot].valid.select(V4::ONE, V4::ZERO).extractv(i);
                    assert_eq!(valid, o1[slot].valid.select(V1::ONE, V1::ZERO).extract::<0>());
                    if valid == 1.0 {
                        assert_eq!(o[slot].strobe.select(V4::ONE, V4::ZERO).extractv(i), o1[slot].strobe.select(V1::ONE, V1::ZERO).extract::<0>());
                        assert_eq!(o[slot].mu.extractv(i), o1[slot].mu.extract::<0>());
                        assert_eq!(o[slot].re.extractv(i), o1[slot].re.extract::<0>());
                        assert_eq!(o[slot].error.extractv(i), o1[slot].error.extract::<0>());
                        doubles += slot;
                    }
                }
                if i == 0 {
                    let o32 = sync32.tick(F1::splat(streams[0].re[k] as f32), F1::ZERO);
                    for slot in 0..2 {
                        if o32[slot].valid.any() && o1[slot].valid.any() && k > 100 {
                            worst32 = worst32.max((o32[slot].re.extract::<0>() as f64 - o1[slot].re.extract::<0>()).abs());
                        }
                    }
                }
            }
        }
        println!("double ticks {doubles}, f32 worst {worst32:.2e}");
        assert!(doubles > 0);
        // Interpolant difference: rounding (< 1e-5) plus slope (< 3) times the timing
        // difference the rounding feeds through the loop (sum|h| 1e-5 / K_D < 1e-4).
        assert!(worst32 < 5e-4, "{worst32}");
    }

    // ---------------------------------------------------------------------------------
    // Carrier recovery

    /// The constellation points: BPSK `+-1`, QPSK `+-1 +- j`.
    fn constellation(qpsk: bool) -> Vec<(f64, f64)> {
        if qpsk { vec![(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)] } else { vec![(1.0, 0.0), (-1.0, 0.0)] }
    }

    fn rotate(p: (f64, f64), phi: f64) -> (f64, f64) {
        let (s, c) = (2.0 * PI * phi).sin_cos();
        (p.0 * c - p.1 * s, p.0 * s + p.1 * c)
    }

    #[test]
    fn phase_detector_s_curves() {
        // Exact averages over the constellation at phase phi (cycles) against the closed
        // forms in the detectors' docs (amplitude a, unit arms for QPSK). f64 rounding of
        // a few products: 1e-15.
        let mut worst = 0f64;
        for k in -40..=40 {
            let phi = k as f64 / 170.0;
            for &a in &[1.0, 0.6] {
                let avg = |qpsk: bool, f: &dyn Fn(V1, V1) -> V1| {
                    let pts = constellation(qpsk);
                    pts.iter().map(|&p| {
                        let (r, i) = rotate((a * p.0, a * p.1), phi);
                        f(V1::splat(r), V1::splat(i)).extract::<0>()
                    }).sum::<f64>() / pts.len() as f64
                };
                let th = 2.0 * PI * phi;
                let checks = [
                    (avg(false, &|r, i| CostasBpsk.error(r, i)), a * a * (2.0 * th).sin() / (4.0 * PI)),
                    (avg(false, &|r, i| DecisionBpsk.error(r, i)), a * th.cos().signum() * th.sin() / (2.0 * PI)),
                ];
                for (got, want) in checks {
                    worst = worst.max((got - want).abs());
                    assert!((got - want).abs() < 1e-15, "phi {phi} a {a}: {got} vs {want}");
                }
                if phi.abs() < 0.125 {
                    let q = avg(true, &|r, i| DecisionQpsk.error(r, i));
                    let want = a * th.sin() / (2.0 * PI);
                    assert!((q - want).abs() < 1e-15, "qpsk phi {phi}: {q} vs {want}");
                    for qpsk in [false, true] {
                        let d = if qpsk { avg(true, &|r, i| DecisionAngleQpsk.error(r, i)) } else { avg(false, &|r, i| DecisionAngleBpsk.error(r, i)) };
                        // atan2 to a few ulps of 1/8: 1e-16.
                        assert!((d - phi).abs() < 1e-15, "angle qpsk {qpsk} phi {phi}: {d}");
                    }
                }
            }
        }
        // Unit gains: the slope at 0 by symmetric difference, h = 1e-4 (error h^2 S''' / 6
        // ~ 4e-7 relative for sin(4 pi phi)).
        let h = 1e-4;
        let slope = |f: &dyn Fn(f64) -> f64| (f(h) - f(-h)) / (2.0 * h);
        let one = |qpsk: bool, d: &dyn Fn(V1, V1) -> V1, phi: f64| {
            let pts = constellation(qpsk);
            pts.iter().map(|&p| { let (r, i) = rotate(p, phi); d(V1::splat(r), V1::splat(i)).extract::<0>() }).sum::<f64>() / pts.len() as f64
        };
        for s in [
            slope(&|p| one(false, &|r, i| CostasBpsk.error(r, i), p)),
            slope(&|p| one(false, &|r, i| DecisionBpsk.error(r, i), p)),
            slope(&|p| one(true, &|r, i| DecisionQpsk.error(r, i), p)),
            slope(&|p| one(true, &|r, i| DecisionAngleQpsk.error(r, i), p)),
            slope(&|p| one(false, &|r, i| DecisionAngleBpsk.error(r, i), p)),
        ] {
            assert!((s - 1.0).abs() < 1e-6, "slope {s}");
        }
        // f32 instance of the exact detector.
        let (r, i) = rotate((1.0, -1.0), 0.05);
        let d = DecisionAngleQpsk.error(F1::splat(r as f32), F1::splat(i as f32)).extract::<0>();
        assert!((d as f64 - 0.05).abs() < 1e-7);
        println!("S-curve worst {worst:e}");
    }

    /// The linear carrier loop driven by the true phase error: `e_n = phi_in(n) -
    /// phihat_n`, `I_n = I_{n-1} + K2 e_n`, `phihat_{n+1} = phihat_n + K1 e_n + I_n`.
    fn linear_carrier(k1: f64, k2: f64, phi_in: &dyn Fn(usize) -> f64, n: usize) -> Vec<f64> {
        let (mut ph, mut integ) = (0.0, 0.0);
        (0..n)
            .map(|k| {
                let e = phi_in(k) - ph;
                integ += k2 * e;
                ph += k1 * e + integ;
                e
            })
            .collect()
    }

    #[test]
    fn decision_angle_loop_is_the_linear_loop() {
        // Noiseless QPSK with a phase offset and a frequency offset: the exact detector
        // returns the true phase error while it stays inside +-1/8 cycle, so the loop
        // follows the linear difference equation step for step. Differences: NCO phase
        // quantization (2^-53 cycles per step on the word) and atan2 / sincos rounding
        // (~1e-16 per step) accumulate through the stable loop: < 1e-12.
        let (bn, zeta) = (0.02, 0.7071);
        let g = loop_gains(bn, zeta, 1.0, 1.0);
        for &(phi0, f) in &[(0.1, 0.0), (-0.08, 1e-3), (0.05, -2e-3)] {
            let mut rng = SplitMix(5);
            let n = 3000;
            let syms: Vec<(f64, f64)> = (0..n).map(|_| (rng.sign(), rng.sign())).collect();
            let mut lp = CarrierLoop::<V1, _>::new(DecisionAngleQpsk, V1::ZERO, V1::ZERO, V1::splat(g.proportional), V1::splat(g.integral));
            let want = linear_carrier(g.proportional, g.integral, &|k| phi0 + f * k as f64, n);
            let mut worst = 0f64;
            for k in 0..n {
                let (r, i) = rotate(syms[k], phi0 + f * k as f64);
                let (_, _, e) = lp.tick(V1::splat(r), V1::splat(i));
                assert!(want[k].abs() < 0.125);
                worst = worst.max((e.extract::<0>() - want[k]).abs());
            }
            println!("phi0 {phi0} f {f}: worst {worst:e}, frequency {:e}", lp.frequency().extract::<0>());
            assert!(worst < 1e-12);
            // Type 2: the integrator holds the frequency offset.
            assert!((lp.frequency().extract::<0>() - f).abs() < 1e-12);
        }
    }

    #[test]
    fn costas_and_decision_loops_lock() {
        // Noiseless BPSK / QPSK with phase and frequency offsets: each loop settles to a
        // stable point of its S-curve (phi = 0 mod 1/2 for BPSK, mod 1/4 for QPSK), with no
        // steady-state error (type 2) and the integrator equal to the frequency offset. The
        // S-curves are smooth and the gains unit, so the settling is the linear loop's: by
        // 4000 samples at Bn = 0.01 the transient is below 1e-10.
        let g = loop_gains(0.01, 0.7071, 1.0, 1.0);
        for &(phi0, f) in &[(0.2, 1e-3), (-0.15, -5e-4)] {
            for det in 0..3 {
                let qpsk = det == 2;
                let mut rng = SplitMix(9);
                let mut costas = CarrierLoop::<V1, _>::new(CostasBpsk, V1::ZERO, V1::ZERO, V1::splat(g.proportional), V1::splat(g.integral));
                let mut dbpsk = CarrierLoop::<V1, _>::new(DecisionBpsk, V1::ZERO, V1::ZERO, V1::splat(g.proportional), V1::splat(g.integral));
                let mut dqpsk = CarrierLoop::<V1, _>::new(DecisionQpsk, V1::ZERO, V1::ZERO, V1::splat(g.proportional), V1::splat(g.integral));
                let mut last = (0.0, 0.0, 0.0);
                for k in 0..6000 {
                    let p = if qpsk { (rng.sign(), rng.sign()) } else { (rng.sign(), 0.0) };
                    let (r, i) = rotate(p, phi0 + f * k as f64);
                    let (yr, yi, e) = match det {
                        0 => costas.tick(V1::splat(r), V1::splat(i)),
                        1 => dbpsk.tick(V1::splat(r), V1::splat(i)),
                        _ => dqpsk.tick(V1::splat(r), V1::splat(i)),
                    };
                    last = (yr.extract::<0>(), yi.extract::<0>(), e.extract::<0>());
                }
                let freq = match det {
                    0 => costas.frequency(),
                    1 => dbpsk.frequency(),
                    _ => dqpsk.frequency(),
                }
                .extract::<0>();
                // The derotated point sits on the constellation (up to the ambiguity).
                let on_axis = if qpsk { (last.0.abs() - 1.0).abs().max((last.1.abs() - 1.0).abs()) } else { (last.0.abs() - 1.0).abs().max(last.1.abs()) };
                println!("det {det} phi0 {phi0} f {f}: e {:e}, off-constellation {on_axis:e}, freq err {:e}", last.2, freq - f);
                assert!(last.2.abs() < 1e-10 && on_axis < 1e-9 && (freq - f).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn decision_angle_loop_jitter_matches_loop_noise() {
        // QPSK with unit arms (|a|^2 = 2) and complex Gaussian noise sigma per arm: the
        // detector noise is atan(n_perp / |a|) / (2 pi) ~ n_perp / (2 pi sqrt 2), variance
        // sigma^2 / (8 pi^2) (first order, the next term is O(sigma^3)), white. Through the
        // loop (unit gain, impulse response h from detector noise to phase error): var =
        // sum h^2 sigma^2 / (8 pi^2). Expected rms within [0.85, 1.15] (the sample variance
        // of 40000 correlated samples at Bn = 0.01: ~400 independent blocks, 5% in sd).
        let (bn, zeta, sigma) = (0.01, 0.7071, 0.1);
        let g = loop_gains(bn, zeta, 1.0, 1.0);
        let h = loop_impulse(g.proportional, g.integral);
        let (_, l2) = norms(&h);
        let pred = (l2 * sigma * sigma / (8.0 * PI * PI)).sqrt();
        for seed in [1u64, 2] {
            let mut rng = SplitMix(seed);
            let mut lp = CarrierLoop::<V1, _>::with_bandwidth(DecisionAngleQpsk, V1::ZERO, V1::splat(0.03), bn, zeta);
            let (phi0, f) = (0.03, 2e-4);
            let mut errs = Vec::new();
            for k in 0..50_000 {
                let p = (rng.sign(), rng.sign());
                let (r, i) = rotate(p, phi0 + f * k as f64);
                let (r, i) = (r + sigma * rng.gauss(), i + sigma * rng.gauss());
                // True phase minus the oscillator phase this sample is derotated by, wrapped.
                let d = phi0 + f * k as f64 - lp.pll().nco().phase().extract::<0>();
                lp.tick(V1::splat(r), V1::splat(i));
                if k >= 10_000 {
                    errs.push(d - d.round());
                }
            }
            let (mean, rms) = mean_rms(&errs);
            println!("carrier seed {seed}: mean {mean:+.2e} rms {rms:.3e} vs {pred:.3e}");
            assert!(rms >= 0.85 * pred && rms <= 1.15 * pred, "rms {rms}");
            // The loop passes the noise at DC with unit gain: the mean has standard error
            // sigma_e / sqrt(N).
            assert!(mean.abs() < 4.0 * sigma / (2.0 * PI * 2f64.sqrt()) / (errs.len() as f64).sqrt());
        }
    }

    #[test]
    fn carrier_loop_lanes_match_one_lane_runs() {
        let g = loop_gains(0.02, 0.8, 1.0, 1.0);
        let offs = [(0.1, 1e-3), (-0.05, -2e-3), (0.0, 5e-4), (0.07, 0.0)];
        let mut rng = SplitMix(77);
        let mut lanes = CarrierLoop::<V4, _>::new(DecisionQpsk, V4::ZERO, V4::new([0.0, 0.1, -0.1, 0.02]), V4::splat(g.proportional), V4::splat(g.integral));
        let mut ones: Vec<CarrierLoop<V1, _>> = [0.0, 0.1, -0.1, 0.02].iter().map(|&p| CarrierLoop::new(DecisionQpsk, V1::ZERO, V1::splat(p), V1::splat(g.proportional), V1::splat(g.integral))).collect();
        for k in 0..2000 {
            let mut re = [0.0; 4];
            let mut im = [0.0; 4];
            for i in 0..4 {
                let (r, q) = rotate((rng.sign(), rng.sign()), offs[i].0 + offs[i].1 * k as f64);
                re[i] = r + 0.05 * rng.gauss();
                im[i] = q + 0.05 * rng.gauss();
            }
            let (yr, yi, e) = lanes.tick(V4::new(re), V4::new(im));
            for i in 0..4 {
                let (r1, i1, e1) = ones[i].tick(V1::splat(re[i]), V1::splat(im[i]));
                assert_eq!(yr.extractv(i), r1.extract::<0>());
                assert_eq!(yi.extractv(i), i1.extract::<0>());
                assert_eq!(e.extractv(i), e1.extract::<0>());
            }
        }
    }
}

mod comms_acquisition {
    //! Carrier acquisition: M-th power (Viterbi and Viterbi) phase and frequency estimators
    //! and the frequency-locked loop. Expected values are derived: exact recovery on
    //! noiseless data, the second-order perturbation variance of the M-th power, and the
    //! closed-form response and noise of the first-order loop.

    #![allow(clippy::needless_range_loop)]

    use thermite::prelude::*;
    use thermite_dsp::comms::{Fll, mth_power_frequency, mth_power_phase};

    type V1 = Vector<f64>;
    type F1 = Vector<f32>;
    type V4 = thermite::backend::scalar::f64x4;

    const PI: f64 = std::f64::consts::PI;

    struct SplitMix(u64);

    impl SplitMix {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn uniform(&mut self) -> f64 {
            (self.next() >> 11) as f64 / (1u64 << 53) as f64
        }
        fn gauss(&mut self) -> f64 {
            let u = 1.0 - self.uniform();
            let v = self.uniform();
            (-2.0 * u.ln()).sqrt() * (2.0 * PI * v).cos()
        }
    }

    /// A random point of the reference M-PSK constellation of `mth_power_phase`: `+-1`
    /// (M = 2), `+-1 +- j` (M = 4), `e^{j 2 pi m / M}` otherwise.
    fn symbol(m: usize, rng: &mut SplitMix) -> (f64, f64) {
        let k = (rng.next() % m as u64) as f64;
        if m == 4 {
            let t = 2.0 * PI * (k / 4.0 + 0.125);
            (2f64.sqrt() * t.cos(), 2f64.sqrt() * t.sin())
        } else {
            let t = 2.0 * PI * k / m as f64;
            (t.cos(), t.sin())
        }
    }

    fn rotate(p: (f64, f64), phi: f64) -> (f64, f64) {
        let (s, c) = (2.0 * PI * phi).sin_cos();
        (p.0 * c - p.1 * s, p.0 * s + p.1 * c)
    }

    fn phase_v1<const M: usize>(y: &[(f64, f64)]) -> f64 {
        let re: Vec<V1> = y.iter().map(|p| V1::splat(p.0)).collect();
        let im: Vec<V1> = y.iter().map(|p| V1::splat(p.1)).collect();
        mth_power_phase::<V1, M>(&re, &im).extract::<0>()
    }

    fn freq_v1<const M: usize>(y: &[(f64, f64)]) -> f64 {
        let re: Vec<V1> = y.iter().map(|p| V1::splat(p.0)).collect();
        let im: Vec<V1> = y.iter().map(|p| V1::splat(p.1)).collect();
        mth_power_frequency::<V1, M>(&re, &im).extract::<0>()
    }

    #[test]
    fn mth_power_noiseless_is_exact() {
        // Every constellation point has the same M-th power, so the estimates are the
        // true phase (wrapped to +-1/(2M)) and frequency (wrapped to +-1/(2M)), up to the
        // rounding of M - 1 complex products and the atan2 (~M eps): 1e-14.
        fn check<const M: usize>() {
            let mut rng = SplitMix(M as u64);
            let half = 0.5 / M as f64;
            for k in -9..=9 {
                let phi = 0.98 * half * k as f64 / 9.0;
                let f = 0.9 * half * k as f64 / 9.0 * 0.5;
                let y: Vec<(f64, f64)> = (0..40).map(|n| rotate(symbol(M, &mut rng), phi + f * n as f64)).collect();
                let fy = freq_v1::<M>(&y);
                assert!((fy - f).abs() < 1e-14, "M {M} f {f}: {fy}");
                let y0: Vec<(f64, f64)> = (0..40).map(|_| rotate(symbol(M, &mut rng), phi)).collect();
                let p = phase_v1::<M>(&y0);
                assert!((p - phi).abs() < 1e-14, "M {M} phi {phi}: {p}");
                // Outside the unambiguous range the phase aliases by 1/M.
                let y1: Vec<(f64, f64)> = (0..40).map(|_| rotate(symbol(M, &mut rng), phi + 1.0 / M as f64)).collect();
                assert!((phase_v1::<M>(&y1) - phi).abs() < 1e-14);
            }
        }
        check::<2>();
        check::<4>();
        check::<8>();
        // Lanes are independent channels, f32 instance within 1e-6 (f32 rounding of ~M
        // products and sums of 40 terms, relative 2e-6 of 1/(2 pi M) cycles).
        let mut rng = SplitMix(99);
        let phis = [0.02, -0.1, 0.11, 0.0];
        let mut re4 = Vec::new();
        let mut im4 = Vec::new();
        let mut lanes1: Vec<Vec<(f64, f64)>> = vec![Vec::new(); 4];
        for _ in 0..32 {
            let mut r = [0.0; 4];
            let mut i = [0.0; 4];
            for l in 0..4 {
                let p = rotate(symbol(4, &mut rng), phis[l]);
                (r[l], i[l]) = (p.0 + 0.05 * rng.gauss(), p.1 + 0.05 * rng.gauss());
                lanes1[l].push((r[l], i[l]));
            }
            re4.push(V4::new(r));
            im4.push(V4::new(i));
        }
        let p4 = mth_power_phase::<V4, 4>(&re4, &im4);
        for l in 0..4 {
            assert_eq!(p4.extractv(l), phase_v1::<4>(&lanes1[l]));
            let re: Vec<F1> = lanes1[l].iter().map(|p| F1::splat(p.0 as f32)).collect();
            let im: Vec<F1> = lanes1[l].iter().map(|p| F1::splat(p.1 as f32)).collect();
            let p32 = mth_power_phase::<F1, 4>(&re, &im).extract::<0>() as f64;
            assert!((p32 - p4.extractv(l)).abs() < 1e-6, "f32 {p32}");
        }
    }

    #[test]
    fn mth_power_phase_variance() {
        // var(phi_hat) = (s^2 + (M - 1)^2 s^4) / ((2 pi)^2 N) at high SNR, s = sigma / |a|
        // (second-order perturbation of y^M, the next terms are O(s^6) relative s^2, ~3% at
        // M = 4, s = 0.07). 6000 trials: the sample variance scatters by sqrt(2 / 6000) =
        // 1.8%, band [0.92, 1.08]. Mean within 4 standard errors of zero.
        fn run<const M: usize>(sigma: f64, amp: f64) {
            let n = 64;
            let trials = 6000;
            let mut rng = SplitMix(1000 + M as u64);
            let phi = 0.3 / (2.0 * M as f64);
            let mut est = Vec::with_capacity(trials);
            for _ in 0..trials {
                let y: Vec<(f64, f64)> = (0..n)
                    .map(|_| {
                        let p = rotate(symbol(M, &mut rng), phi);
                        (p.0 + sigma * rng.gauss(), p.1 + sigma * rng.gauss())
                    })
                    .collect();
                est.push(phase_v1::<M>(&y) - phi);
            }
            let mean = est.iter().sum::<f64>() / trials as f64;
            let var = est.iter().map(|e| (e - mean).powi(2)).sum::<f64>() / trials as f64;
            let s2 = (sigma / amp).powi(2);
            let pred = (s2 + ((M - 1) as f64).powi(2) * s2 * s2) / ((2.0 * PI).powi(2) * n as f64);
            println!("M {M} sigma {sigma}: var {var:.4e} vs {pred:.4e} (ratio {:.3}), mean {mean:+.2e}", var / pred);
            assert!(var >= 0.92 * pred && var <= 1.08 * pred);
            assert!(mean.abs() <= 4.0 * (pred / trials as f64).sqrt());
        }
        run::<2>(0.1, 1.0);
        run::<4>(0.1, 2f64.sqrt());
    }

    #[test]
    fn fll_noiseless_decays_geometrically_and_aliases_outside_pull_in() {
        // The arctangent discriminator returns the exact residual offset while |M df| < 1/2,
        // so after tick n (the first tick has no previous sample) f_hat = f + (f0 - f)(1 -
        // K)^n. Differences: NCO word rounding (2^-64 cycles/sample) and phase readout
        // (2^-53 cycles) through the stable loop: 1e-14.
        let k = 0.1;
        for &(f, f0, want_lock) in &[(0.06, 0.0, 0.06), (-0.11, 0.0, -0.11), (0.1, 0.05, 0.1), (0.2, 0.0, 0.2 - 0.25)] {
            // M = 4: the last case starts with M df = 0.8 > 1/2: the discriminator sees
            // 0.8 - 1 and the loop locks a quarter cycle per sample away (false lock).
            let mut rng = SplitMix(4);
            let mut fll = Fll::<V1, 4>::new(V1::splat(f0), V1::splat(k));
            let mut worst = 0f64;
            for n in 0..400i32 {
                let (r, i) = rotate(symbol(4, &mut rng), 0.37 + f * n as f64);
                fll.tick(V1::splat(r), V1::splat(i));
                let want = want_lock + (f0 - want_lock) * (1.0 - k).powi(n);
                worst = worst.max((fll.frequency().extract::<0>() - want).abs());
            }
            println!("f {f} f0 {f0}: worst {worst:.1e}");
            assert!(worst < 1e-14, "f {f}: {worst}");
        }
        // Lanes equal one-lane runs, and M = 1 on a bare tone.
        let fs = [0.3, -0.2, 0.45, 0.01];
        let mut lanes = Fll::<V4, 1>::new(V4::ZERO, V4::splat(0.2));
        let mut ones: Vec<Fll<V1, 1>> = (0..4).map(|_| Fll::new(V1::ZERO, V1::splat(0.2))).collect();
        for n in 0..200 {
            let p: Vec<(f64, f64)> = fs.iter().map(|&f| rotate((1.0, 0.0), f * n as f64)).collect();
            let (_, _, e) = lanes.tick(V4::new([p[0].0, p[1].0, p[2].0, p[3].0]), V4::new([p[0].1, p[1].1, p[2].1, p[3].1]));
            for l in 0..4 {
                let (_, _, e1) = ones[l].tick(V1::splat(p[l].0), V1::splat(p[l].1));
                assert_eq!(e.extractv(l), e1.extract::<0>());
            }
        }
        for l in 0..4 {
            assert!((lanes.frequency().extractv(l) - fs[l]).abs() < 1e-14);
        }
    }

    #[test]
    fn fll_frequency_jitter() {
        // QPSK, sigma per arm: the phase of z_n / M carries white noise of variance
        // sigma_phi^2 = (s^2 + 9 s^4) / (2 pi)^2 cycles^2 (s = sigma / sqrt 2, second order),
        // the discriminator is its first difference, so var(f_hat) = 2 K^2 sigma_phi^2 / (2 -
        // K). 200000 samples with correlation time ~1/K = 20: ~1e4 independent blocks, 1.4%
        // scatter in the variance, band [0.93, 1.07].
        let (k, sigma, f) = (0.05, 0.07, 0.013);
        let mut rng = SplitMix(17);
        let mut fll = Fll::<V1, 4>::new(V1::splat(f), V1::splat(k));
        let mut dev = Vec::new();
        for n in 0..201_000 {
            let p = rotate(symbol(4, &mut rng), 0.1 + f * n as f64);
            fll.tick(V1::splat(p.0 + sigma * rng.gauss()), V1::splat(p.1 + sigma * rng.gauss()));
            if n >= 1000 {
                dev.push(fll.frequency().extract::<0>() - f);
            }
        }
        let mean = dev.iter().sum::<f64>() / dev.len() as f64;
        let var = dev.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / dev.len() as f64;
        let s2 = sigma * sigma / 2.0;
        let pred = 2.0 * k * k / (2.0 - k) * (s2 + 9.0 * s2 * s2) / (2.0 * PI).powi(2);
        println!("fll: var {var:.4e} vs {pred:.4e} (ratio {:.3}), mean {mean:+.2e}", var / pred);
        assert!(var >= 0.93 * pred && var <= 1.07 * pred);
        // The differenced noise has zero DC spectrum: the mean is far below sqrt(var / N).
        assert!(mean.abs() < 4.0 * (pred / dev.len() as f64).sqrt());
    }
}

mod time_lanes_wave2 {
    //! Sharpened CIC interpolation, half-sample delay alignment, and the streaming
    //! time-in-lanes forms with a carried tail, against exact integer convolutions, the
    //! closed-form sharpened response and the whole-signal kernels.

    #![allow(clippy::needless_range_loop)]

    use thermite::prelude::*;
    use thermite_dsp::resample::{
        SharpenedCicDecimator, SharpenedCicInterpolator, StreamDecimator, StreamInterpolator, decimate_stream, interpolate_stream,
    };

    type I4 = thermite::backend::scalar::i64x4;
    type F4 = thermite::backend::scalar::f64x4;
    type F8 = thermite::backend::scalar::f32x8;
    type S = Vector<f64>;

    /// `(boxcar of rm)^n` as exact integers.
    fn boxcar_power(rm: usize, n: usize) -> Vec<i128> {
        let mut h = vec![1i128];
        for _ in 0..n {
            let mut next = vec![0i128; h.len() + rm - 1];
            for (i, &c) in h.iter().enumerate() {
                for k in 0..rm {
                    next[i + k] += c;
                }
            }
            h = next;
        }
        h
    }

    /// Deterministic integers in `-2^(bits-1) .. 2^(bits-1)`.
    fn ints(n: usize, bits: u32, seed: u64) -> Vec<i64> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let half = 1i64 << (bits - 1);
                ((s >> 20) as i64).rem_euclid(2 * half) - half
            })
            .collect()
    }

    fn frames(lanes: &[Vec<i64>]) -> Vec<I4> {
        (0..lanes[0].len()).map(|i| I4::from_slice(&[lanes[0][i], lanes[1][i], lanes[2][i], lanes[3][i]])).collect()
    }

    /// Block lengths that cross vector and phase boundaries, including empty and one-sample
    /// blocks (shorter than any history).
    fn blocks(total: usize) -> Vec<usize> {
        let mut out = Vec::new();
        let mut left = total;
        for len in [1usize, 2, 0, 17, 1, 5, 100, 3, 64].iter().cycle() {
            if left == 0 {
                break;
            }
            let len = (*len).min(left);
            out.push(len);
            left -= len;
        }
        out
    }

    /// The sharpened taps written from the definition: `3G z^-tau h^2 - 2 h^3` when
    /// `N (RM - 1)` is even, else `3G z^-(tau - 1/2) (1 + z^-1) h^2 - 4 h^3`.
    fn sharpened_taps(n: usize, rm: usize) -> Vec<i128> {
        let g = (rm as i128).pow(n as u32);
        let h2 = boxcar_power(rm, 2 * n);
        let h3 = boxcar_power(rm, 3 * n);
        let twice = n * (rm - 1);
        let odd = twice % 2 == 1;
        let mut hs: Vec<i128> = h3.iter().map(|&c| if odd { -4 * c } else { -2 * c }).collect();
        let d = twice / 2;
        for (i, &c) in h2.iter().enumerate() {
            hs[i + d] += 3 * g * c;
            if odd {
                hs[i + d + 1] += 3 * g * c;
            }
        }
        hs
    }

    fn conv_at(h: &[i128], x: &[i64], t: usize) -> i128 {
        (0..h.len()).filter(|&j| j <= t && t - j < x.len()).map(|j| h[j] * x[t - j] as i128).sum()
    }

    fn run_decimator<const N: usize>(r: usize, m: usize, x: &[I4]) -> Vec<I4> {
        let mut d = SharpenedCicDecimator::<I4, N>::new(r, m);
        let mut y = vec![I4::ZERO; x.len()];
        let (mut got, mut at) = (0, 0);
        for len in blocks(x.len()) {
            got += d.process(&x[at..at + len], &mut y[got..]);
            at += len;
        }
        y.truncate(got);
        y
    }

    fn check_decimator<const N: usize>(r: usize, m: usize) {
        let hs = sharpened_taps(N, r * m);
        let g3 = ((r * m) as i128).pow(3 * N as u32);
        let odd = (N * (r * m - 1)) % 2 == 1;
        let dc = if odd { 2 * g3 } else { g3 };
        assert_eq!(hs.iter().sum::<i128>(), dc);
        assert_eq!(SharpenedCicDecimator::<I4, N>::new(r, m).dc_gain().extractv(0) as i128, dc);
        let lanes: Vec<Vec<i64>> = (0..4).map(|l| ints(300, 12, 90 + l)).collect();
        let y = run_decimator::<N>(r, m, &frames(&lanes));
        assert_eq!(y.len(), 300usize.div_ceil(r));
        for lane in 0..4 {
            for k in 0..y.len() {
                // Modulo 2^64.
                assert_eq!(y[k].extractv(lane), conv_at(&hs, &lanes[lane], k * r) as i64, "N {N} R {r} M {m} lane {lane} k {k}");
            }
        }
    }

    #[test]
    fn sharpened_decimator_half_sample_alignment_is_exact() {
        // Odd N (RM - 1): 1 * 5, 3 * 3, 5 * 1, 3 * 7, and even cases unchanged.
        check_decimator::<1>(3, 2);
        check_decimator::<3>(4, 1);
        check_decimator::<5>(2, 1);
        check_decimator::<3>(8, 1);
        check_decimator::<2>(8, 1);
        check_decimator::<3>(5, 1);
    }

    fn check_response<const N: usize>(r: usize, m: usize) {
        // Taps from impulses at the R input phases: an impulse at input j gives y_k = hs_{kR - j}.
        let rm = r * m;
        let len = 3 * N * (rm - 1) + 2;
        let mut hs = vec![0i64; len];
        for j in 0..r {
            let mut x = vec![I4::ZERO; len + r];
            x[j] = I4::ONE;
            for (k, v) in run_decimator::<N>(r, m, &x).iter().enumerate() {
                if k * r >= j && k * r - j < len {
                    hs[k * r - j] = v.extractv(0);
                }
            }
        }
        let g3 = (rm as f64).powi(3 * N as i32);
        let tau = (N * (rm - 1)) as f64 / 2.0;
        let odd = (N * (rm - 1)) % 2 == 1;
        let pi = std::f64::consts::PI;
        let mut worst = 0.0f64;
        for f in [0.0, 0.003, 0.01, 0.4 / rm as f64, 1.0 / rm as f64, 0.7 / r as f64, 0.21, 0.37, 0.5] {
            let (mut re, mut im) = (0.0f64, 0.0f64);
            for (t, &c) in hs.iter().enumerate() {
                let w = 2.0 * pi * f * t as f64;
                re += c as f64 * w.cos();
                im -= c as f64 * w.sin();
            }
            // A = (sin(pi RM f) / (RM sin(pi f)))^N. The odd form scales by 2 and weights the
            // square by cos(pi f), the half-sample average.
            let a = if f == 0.0 { 1.0 } else { ((pi * rm as f64 * f).sin() / (rm as f64 * (pi * f).sin())).powi(N as i32) };
            let amp = if odd { 2.0 * (3.0 * (pi * f).cos() * a * a - 2.0 * a * a * a) } else { 3.0 * a * a - 2.0 * a * a * a };
            let ph = -2.0 * pi * f * 3.0 * tau;
            let e = (re / g3 - amp * ph.cos()).hypot(im / g3 - amp * ph.sin());
            worst = worst.max(e);
            // sum |hs| <= 10 G^3 over <= 100 terms, each rounded twice: ~10 * 100 * 2 eps ~
            // 5e-13 relative to G^3, and 1e-11 leaves room for the cos / sin arguments.
            assert!(e < 1e-11, "N {N} R {r} M {m} f {f}: {e}");
        }
        println!("sharpened response N {N} R {r} M {m}: worst {worst:e}");
    }

    #[test]
    fn sharpened_half_sample_response_is_the_closed_form() {
        check_response::<1>(3, 2);
        check_response::<3>(4, 1);
        check_response::<5>(2, 1);
        check_response::<2>(8, 1);
    }

    fn check_interpolator<const N: usize>(r: usize, m: usize) {
        let hs = sharpened_taps(N, r * m);
        let lanes: Vec<Vec<i64>> = (0..4).map(|l| ints(80, 12, 120 + l)).collect();
        let x = frames(&lanes);
        let mut d = SharpenedCicInterpolator::<I4, N>::new(r, m);
        assert_eq!(d.dc_gain().extractv(0) as i128, hs.iter().sum::<i128>());
        let mut y = vec![I4::ZERO; x.len() * r];
        let mut at = 0;
        for len in blocks(x.len()) {
            d.process(&x[at..at + len], &mut y[at * r..]);
            at += len;
        }
        for lane in 0..4 {
            for t in 0..y.len() {
                // upfirdn(hs, x, R, 1), modulo 2^64.
                let e: i128 = (0..hs.len())
                    .filter(|&j| j <= t && (t - j) % r == 0)
                    .map(|j| hs[j] * lanes[lane][(t - j) / r] as i128)
                    .sum();
                assert_eq!(y[t].extractv(lane), e as i64, "N {N} R {r} M {m} lane {lane} t {t}");
            }
        }
    }

    #[test]
    fn sharpened_interpolator_is_the_sharpened_filter() {
        check_interpolator::<1>(5, 1);
        check_interpolator::<2>(8, 1);
        check_interpolator::<3>(5, 1);
        check_interpolator::<2>(3, 2);
        // Odd N (RM - 1).
        check_interpolator::<1>(3, 2);
        check_interpolator::<3>(4, 1);
        check_interpolator::<5>(2, 1);
        check_interpolator::<1>(1, 1);
    }

    fn signal(n: usize) -> Vec<f64> {
        (0..n).map(|i| ((i * 13 + 5) % 29) as f64 / 29.0 - 0.5).collect()
    }

    fn taps(k: usize) -> Vec<f64> {
        (0..k).map(|k| ((k * 7 + 3) % 11) as f64 / 11.0 - 0.3).collect()
    }

    fn streamed_decimation<V: FloatVector<Element = E>, E: Copy + Default>(h: &[E], m: usize, x: &[E]) -> Vec<E> {
        let mut d = StreamDecimator::<V>::new(h, m);
        let mut input = x.to_vec();
        input.extend(core::iter::repeat_n(E::default(), h.len() - 1));
        let mut y = vec![E::default(); input.len()];
        let (mut got, mut at) = (0, 0);
        for len in blocks(input.len()) {
            got += d.process(&input[at..at + len], &mut y[got..]);
            at += len;
        }
        y.truncate(got);
        y
    }

    fn streamed_interpolation<V: FloatVector<Element = E>, E: Copy + Default>(h: &[E], l: usize, x: &[E]) -> Vec<E> {
        let mut d = StreamInterpolator::<V>::new(h, l);
        let mut input = x.to_vec();
        input.extend(core::iter::repeat_n(E::default(), h.len().div_ceil(l) - 1));
        let mut y = vec![E::default(); input.len() * l];
        let mut at = 0;
        for len in blocks(input.len()) {
            d.process(&input[at..at + len], &mut y[at * l..]);
            at += len;
        }
        y.truncate((x.len() - 1) * l + h.len());
        y
    }

    #[test]
    fn streaming_forms_are_bit_identical_to_whole_signal() {
        // The carried tail feeds the same samples into the same kernels in the same order as
        // the whole-signal functions, so every output agrees bit for bit (blocks of 1 and 2
        // samples are shorter than the 64-sample history of the 65-tap filters).
        let x = signal(503);
        let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        for (k, m) in [(1usize, 1usize), (7, 2), (31, 3), (64, 4), (65, 5), (12, 7), (5, 8), (16, 16), (65, 2)] {
            let h = taps(k);
            let h32: Vec<f32> = h.iter().map(|&v| v as f32).collect();
            assert_eq!(streamed_decimation::<F4, f64>(&h, m, &x), decimate_stream::<F4>(&h, m, &x), "{k} {m}");
            assert_eq!(streamed_decimation::<S, f64>(&h, m, &x), decimate_stream::<S>(&h, m, &x), "{k} {m}");
            assert_eq!(streamed_decimation::<F8, f32>(&h32, m, &x32), decimate_stream::<F8>(&h32, m, &x32), "{k} {m}");
            assert_eq!(streamed_interpolation::<F4, f64>(&h, m, &x), interpolate_stream::<F4>(&h, m, &x), "{k} {m}");
            assert_eq!(streamed_interpolation::<S, f64>(&h, m, &x), interpolate_stream::<S>(&h, m, &x), "{k} {m}");
            assert_eq!(streamed_interpolation::<F8, f32>(&h32, m, &x32), interpolate_stream::<F8>(&h32, m, &x32), "{k} {m}");
        }
    }
}

mod lsl_run_wavefront {
    use thermite::prelude::*;
    use thermite_dsp::adaptive::Lsl;

    /// `run` (two samples as a wavefront through the stages) is bit-identical to `adapt`
    /// sample by sample: every stage sees the same operations in the same order.
    fn check<V: FloatVector>(m: usize, rows: usize, lambda: V::Element) {
        let l = V::LANES;
        let n = rows * l;
        let mut s = 0x2545_f491_4f6c_dd1du64;
        let mut r = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            V::Element::from_int((s >> 40) as thermite::LargeInt - (1 << 23)) / V::Element::from_int(1 << 23)
        };
        let x: Vec<V::Element> = (0..n).map(|_| r()).collect();
        let d: Vec<V::Element> = (0..n).map(|_| r()).collect();
        let delta = V::Element::from_int(1) / V::Element::from_int(100);
        let mut a = Lsl::<V>::new(m, lambda, delta);
        let mut ab = vec![V::Element::ZERO; a.buffer_len()];
        let mut ea = vec![V::Element::ZERO; n];
        a.run(&mut ab, &x, &d, &mut ea);
        let mut b = Lsl::<V>::new(m, lambda, delta);
        let mut bb = vec![V::Element::ZERO; b.buffer_len()];
        for t in (0..n).step_by(l) {
            let (_, err) = b.adapt(&mut bb, V::from_slice(&x[t..][..l]), V::from_slice(&d[t..][..l]));
            for k in 0..l {
                assert!(err.extractv(k) == ea[t + k], "m {m} rows {rows} sample {}", t + k);
            }
        }
        assert!(ab == bb, "stage state differs (m {m}, rows {rows})");
    }

    #[test]
    fn run_equals_adapt_bitwise() {
        for (m, rows) in [(1, 7), (3, 40), (8, 41), (16, 2)] {
            check::<thermite::backend::scalar::f64x4>(m, rows, 0.99);
            check::<thermite::backend::scalar::f32x8>(m, rows, 0.98);
            check::<Vector<f64>>(m, rows, 1.0);
        }
    }
}

mod policy_gating {
    //! Speed-versus-accuracy trade-offs gated by the math policy: the default tier takes the
    //! fast path within a derived tolerance of the accurate one, `Best` takes the accurate one.

    use thermite::math::policy::policies::BestPrecision;
    use thermite::prelude::*;
    use thermite_dsp::adaptive::Lsl;
    use thermite_dsp::node::Node;
    use thermite_dsp::policy::{DefaultDspPolicy, accurate};
    use thermite_dsp::quantize::NoiseShaper;
    use thermite_dsp::smoothing::MovingStats;

    type F8 = thermite::backend::scalar::f32x8;
    type Best = BestPrecision<DefaultDspPolicy>;

    const EPS: f64 = f32::EPSILON as f64;

    fn lcg(s: &mut u64) -> f64 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*s >> 11) as f64) / (1u64 << 52) as f64 - 1.0
    }

    #[test]
    fn rule_tiers() {
        assert!(!accurate::<DefaultDspPolicy>());
        assert!(accurate::<Best>());
    }

    fn shaper_run<P: thermite::math::policy::Policy>(step: f32, x: &[f32]) -> Vec<f32> {
        let mut s = NoiseShaper::<F8, 0>::new(F8::splat(step), [], None);
        x.iter().map(|&v| s.tick_p::<P>(F8::splat(v)).extractv(0)).collect()
    }

    #[test]
    fn noise_shaper_reciprocal_step() {
        let mut seed = 7;
        let x: Vec<f32> = (0..20000).map(|_| (lcg(&mut seed) * 40.0) as f32).collect();
        // Power-of-two step: 1/step is exact, so both paths agree bit for bit.
        let (a, b) = (shaper_run::<DefaultDspPolicy>(0.0625, &x), shaper_run::<Best>(0.0625, &x));
        assert_eq!(a, b);
        // Other steps: x * (1/step) differs from x / step by at most ~2 eps relative, so the
        // levels can differ (by one step) only when x / step is within that of a tie.
        let step = 0.1f32;
        let (a, b) = (shaper_run::<DefaultDspPolicy>(step, &x), shaper_run::<Best>(step, &x));
        let (mut flips, mut worst) = (0, 0.0f64);
        for i in 0..x.len() {
            let q = x[i] as f64 / step as f64;
            // Best is the correctly rounded level (within the rounding of the final multiply).
            let level = q.round_ties_even() * step as f64;
            if (b[i] as f64 - level).abs() > level.abs() * 2.0 * EPS + 1e-30 {
                // only allowed when q itself is a tie within the f32 division's rounding
                assert!((q - q.trunc()).abs() - 0.5 < 2.0 * EPS * q.abs() + 1e-12, "Best off at {i}");
            }
            if a[i] != b[i] {
                flips += 1;
                let tie = ((q - q.floor()) - 0.5).abs();
                assert!(tie <= 4.0 * EPS * q.abs(), "flip away from a tie at {i}: frac distance {tie}");
                assert!((a[i] - b[i]).abs() as f64 <= step as f64 * (1.0 + 4.0 * EPS), "flip bigger than one step");
            }
            worst = worst.max((a[i] - b[i]).abs() as f64);
        }
        println!("noise shaper: {flips} flips of {}, worst diff {worst}", x.len());
        assert!(flips < x.len() / 100);
    }

    fn stats_run<P: thermite::math::policy::Policy>(w: usize, x: &[f32]) -> Vec<f32> {
        let mut s = MovingStats::<F8>::new(w);
        x.iter()
            .map(|&v| {
                s.push_p::<P>(F8::splat(v));
                s.mean().extractv(0)
            })
            .collect()
    }

    #[test]
    fn moving_stats_cached_reciprocal() {
        let w = 17;
        let mut seed = 11;
        let x: Vec<f32> = (0..6000).map(|_| (lcg(&mut seed) + 0.5) as f32).collect();
        let (fast, best) = (stats_run::<DefaultDspPolicy>(w, &x), stats_run::<Best>(w, &x));
        // Between resyncs each of the <= W steps adds ~3 roundings of size eps * (|mean| + |x|),
        // all bounded by eps * 1.5 after the 0.5 offset, so the drift is <= 3 W eps * 1.5.
        let bound = 3.0 * w as f64 * EPS * 1.5;
        let (mut ef, mut eb) = (0.0f64, 0.0f64);
        for i in w..x.len() {
            let exact: f64 = x[i + 1 - w..=i].iter().map(|&v| v as f64).sum::<f64>() / w as f64;
            ef = ef.max((fast[i] as f64 - exact).abs());
            eb = eb.max((best[i] as f64 - exact).abs());
        }
        let differ = fast.iter().zip(&best).filter(|(a, b)| a != b).count();
        println!("moving mean worst error: fast {ef:e}, best {eb:e}, bound {bound:e}, {differ} outputs differ");
        assert!(differ > 0, "fast path not taken");
        assert!(ef <= bound && eb <= bound);
    }

    fn lsl_run<V: FloatVector<Element = f32>, P: thermite::math::policy::Policy>(x: &[f32], d: &[f32]) -> Vec<f32> {
        let mut l = Lsl::<V>::new(4, 1.0, 1e-6);
        let mut buf = vec![0.0f32; l.buffer_len()];
        let mut out = vec![0.0f32; x.len()];
        // Pad rows: lanes carry the same signal.
        let n = V::LANES;
        let rx: Vec<f32> = x.iter().flat_map(|&v| core::iter::repeat_n(v, n)).collect();
        let rd: Vec<f32> = d.iter().flat_map(|&v| core::iter::repeat_n(v, n)).collect();
        let mut re = vec![0.0f32; rx.len()];
        l.run_p::<P>(&mut buf, &rx, &rd, &mut re);
        for (o, r) in out.iter_mut().zip(re.chunks(n)) {
            *o = r[0];
        }
        out
    }

    #[test]
    fn lsl_stored_reciprocal() {
        let h = [0.5f64, -0.3, 0.2, 0.1];
        let mut seed = 3;
        let x: Vec<f32> = (0..400).map(|_| lcg(&mut seed) as f32).collect();
        let d: Vec<f32> = (0..x.len())
            .map(|n| h.iter().enumerate().map(|(k, &c)| if n >= k { c * x[n - k] as f64 } else { 0.0 }).sum::<f64>() as f32)
            .collect();
        let (fast, best) = (lsl_run::<F8, DefaultDspPolicy>(&x, &d), lsl_run::<F8, Best>(&x, &d));
        // Noise-free identification of an order-4 FIR: the a priori error is the roundoff
        // floor once the 4 stages have converged, ~ eps times the conditioning (<= 1e3 here)
        // times |d| (<= 1.1).
        let floor = 1e3 * EPS * 1.1;
        let (mut ff, mut fb, mut gap) = (0.0f64, 0.0f64, 0.0f64);
        for n in 40..x.len() {
            ff = ff.max(fast[n].abs() as f64);
            fb = fb.max(best[n].abs() as f64);
        }
        // Before convergence the errors are O(|d|): both paths agree to the same roundoff.
        for n in 0..40 {
            gap = gap.max((fast[n] - best[n]).abs() as f64);
        }
        let differ = fast.iter().zip(&best).filter(|(a, b)| a != b).count();
        assert!(differ > 0, "fast path not taken");
        println!("lsl converged error: fast {ff:e}, best {fb:e}, floor {floor:e}; early gap {gap:e}");
        assert!(ff <= floor && fb <= floor);
        assert!(gap <= 1e3 * EPS, "early gap {gap}");
    }

    #[test]
    fn moving_stats_crude_resync() {
        use thermite::math::policy::policies::MediumPrecision;
        let w = 17;
        let mut seed = 5;
        let x: Vec<f32> = (0..6000).map(|_| (lcg(&mut seed) + 0.5) as f32).collect();
        let crude = stats_run::<MediumPrecision<DefaultDspPolicy>>(w, &x);
        // Documented bound: 3 * (16 W) * eps * 1.5 (see `push_p`).
        let bound = 3.0 * 16.0 * w as f64 * EPS * 1.5;
        let mut e = 0.0f64;
        for i in w..x.len() {
            let exact: f64 = x[i + 1 - w..=i].iter().map(|&v| v as f64).sum::<f64>() / w as f64;
            e = e.max((crude[i] as f64 - exact).abs());
        }
        println!("crude moving mean worst error {e:e}, bound {bound:e}");
        assert!(e <= bound);
    }
}

mod moving_stats_compensated {
    use thermite::math::policy::policies::BestPrecision;
    use thermite::prelude::*;
    use thermite_dsp::policy::DefaultDspPolicy;
    use thermite_dsp::smoothing::MovingStats;

    type F8 = thermite::backend::scalar::f32x8;
    type Best = BestPrecision<DefaultDspPolicy>;

    fn run<P: thermite::math::policy::Policy>(w: usize, x: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let mut s = MovingStats::<F8>::new(w);
        let (mut m, mut v) = (Vec::new(), Vec::new());
        for &e in x {
            s.push_p::<P>(F8::splat(e));
            m.push(s.mean().extractv(0));
            v.push(s.variance(0).extractv(0));
        }
        (m, v)
    }

    /// `Best` keeps the window sum as a compensated pair, so its mean is the exact window
    /// mean rounded a few times, independent of `W`. The default's drift grows with `W`.
    /// Data: a large offset (100) plus unit noise, where the sliding update cancels most.
    #[test]
    fn best_mean_is_within_ulps_of_exact() {
        let w = 1000;
        let mut s = 7u64;
        let x: Vec<f32> = (0..8000)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                100.0 + (((s >> 40) as f64) / (1u64 << 24) as f64 - 0.5) as f32
            })
            .collect();
        let (fast, _) = run::<DefaultDspPolicy>(w, &x);
        let (best, best_var) = run::<Best>(w, &x);
        let u = f32::EPSILON as f64 / 2.0;
        let (mut ef, mut eb, mut ev) = (0.0f64, 0.0f64, 0.0f64);
        for i in 0..x.len() {
            let win = &x[i.saturating_sub(w - 1)..=i];
            // Exact: at most 1000 f32 values near 100 sum exactly in f64.
            let n = win.len() as f64;
            let mean = win.iter().map(|&v| v as f64).sum::<f64>() / n;
            let var = win.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n;
            ef = ef.max((fast[i] as f64 - mean).abs() / mean);
            eb = eb.max((best[i] as f64 - mean).abs() / mean);
            if win.len() > 1 {
                ev = ev.max((best_var[i] as f64 - var).abs() / var);
            }
        }
        println!("relative mean error: default {ef:.2e}, best {eb:.2e}; best variance {ev:.2e}");
        // Best: the pair holds the window sum to <= 2u |S| (Neumaier) plus O(W u^2). The
        // final add and the division round once each: <= 4u relative.
        assert!(eb <= 4.0 * u, "best mean {eb:e}");
        // Variance: each sliding increment has relative error <= ~4u of its own size, and
        // the increments (each <= |x - o| (|x - mean| + |o - mean|) ~ 2) sum within one
        // resync period of W steps, against a variance of 1/12: <= W 4u 2 / (1/12) relative,
        // a loose worst case. The compensated sum adds no drift of its own.
        assert!(ev <= w as f64 * 4.0 * u * 2.0 * 12.0, "best variance {ev:e}");
    }
}

mod compensated_best_2 {
    //! Best-precision paths: welch_p / coherence_p and Dot2 resampler dot products.
    #![allow(clippy::needless_range_loop)]

    use thermite::math::policy::{Policy, PolicyParameters, PrecisionPolicy};
    use thermite::prelude::*;
    use thermite_dsp::analysis::{Average, Detrend, Scaling, Segments, coherence, coherence_p, welch, welch_p};
    use thermite_dsp::conv::FftBackend;
    use thermite_dsp::policy::DefaultDspPolicy;
    use thermite_dsp::resample::{FirDecimator, FirInterpolator, MultiStageResampler, StageFilter, StageKind};

    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    struct BestDsp;
    impl Policy for BestDsp {
        const POLICY: PolicyParameters = PolicyParameters { precision: PrecisionPolicy::Best, ..DefaultDspPolicy::POLICY };
    }

    /// Exact `sum a_i b_i` of f32-valued operands: products are exact in f64 and, scaled by
    /// 2^80, integers (operand lsbs are above 2^-40 here), summed in i128. Returns the sum
    /// rounded to f64 and `sum |a_i b_i|`.
    fn exact_dot(a: &[f64], b: &[f64]) -> (f64, f64) {
        let (mut s, mut abs) = (0i128, 0.0f64);
        for (&x, &y) in a.iter().zip(b) {
            let p = x * y;
            assert_eq!(p, (x as f32 as f64) * (y as f32 as f64), "operands must be f32-valued");
            s += (p * 2f64.powi(80)) as i128;
            abs += p.abs();
        }
        (s as f64 * 2f64.powi(-80), abs)
    }

    /// Symmetric taps of odd length summing to about zero (f32-valued): they cancel against
    /// a constant offset in the data.
    fn sym_taps(n: usize) -> Vec<f64> {
        let c = (n - 1) as f64 / 2.0;
        let mut h: Vec<f64> = (0..n).map(|j| (1.7 * (j as f64 - c)).cos() * (0.5 + 0.5 * (-((j as f64 - c) / 6.0).powi(2)).exp())).collect();
        let mean = h.iter().sum::<f64>() / n as f64;
        for v in &mut h {
            *v = (*v - mean) as f32 as f64;
        }
        h
    }

    /// Data for lane `l`: offset 1000 plus a ripple, f32-valued.
    fn sig(n: usize, l: usize) -> Vec<f64> {
        (0..n).map(|i| (1000.0 + 0.3 * (0.21 * i as f64 + l as f64).sin() + 0.01 * ((i * 7 + 3 + l) % 17) as f64) as f32 as f64).collect()
    }

    macro_rules! suite {
        ($m:ident, $V:ty, $E:ty, $lanes:expr, $u:expr) => {
            mod $m {
                use super::*;
                type V = $V;
                type E = $E;
                const U: f64 = $u;

                fn gamma(n: usize) -> f64 {
                    n as f64 * U / (1.0 - n as f64 * U)
                }

                fn pack(d: &[Vec<f64>], i: usize) -> V {
                    let mut a = [0 as E; $lanes];
                    for l in 0..$lanes {
                        a[l] = d[l][i] as E;
                    }
                    V::from_slice(&a)
                }

                fn taps(h: &[f64]) -> Vec<E> {
                    h.iter().map(|&v| v as E).collect()
                }

                #[thermite::dispatch(V, outline)]
                fn old_dot(a: &[V], b: &[V]) -> V {
                    let ((ca, ra), (cb, rb)) = (a.as_chunks::<4>(), b.as_chunks::<4>());
                    let mut acc = [V::ZERO; 4];
                    for (a, b) in ca.iter().zip(cb) {
                        acc[0] = a[0].mul_adde(b[0], acc[0]);
                        acc[1] = a[1].mul_adde(b[1], acc[1]);
                        acc[2] = a[2].mul_adde(b[2], acc[2]);
                        acc[3] = a[3].mul_adde(b[3], acc[3]);
                    }
                    for (a, b) in ra.iter().zip(rb) {
                        acc[0] = a.mul_adde(*b, acc[0]);
                    }
                    (acc[0] + acc[1]) + (acc[2] + acc[3])
                }

                fn check(name: &str, got: &[V], want: impl Fn(usize, usize) -> (f64, f64), slack: f64) -> (f64, usize) {
                    let g = gamma(64);
                    let mut worst = 0.0f64;
                    for (i, y) in got.iter().enumerate() {
                        for l in 0..$lanes {
                            let (r, abs) = want(i, l);
                            let err = (y.extractv(l) as f64 - r).abs();
                            // Dot2: u |r| + gamma_n^2 sum|ab|, and the oracle rounds r once more.
                            let bound = 2.0 * U * r.abs() + g * g * abs + slack * abs;
                            assert!(err <= bound, "{name} out {i} lane {l}: err {err:e} > bound {bound:e}");
                            worst = worst.max(err);
                        }
                    }
                    (worst, got.len())
                }

                #[test]
                fn decimator_best_is_compensated_default_unchanged() {
                    let (n, k, f) = (300, 31, 3);
                    let h = sym_taps(k);
                    let data: Vec<Vec<f64>> = (0..$lanes).map(|l| sig(n, l)).collect();
                    let xs: Vec<V> = (0..n).map(|i| pack(&data, i)).collect();
                    let mut d = FirDecimator::<V>::new(&taps(&h), f);
                    let mut b = FirDecimator::<V>::new(&taps(&h), f);
                    let mut yd = vec![V::ZERO; d.outputs_for(n)];
                    let mut yb = vec![V::ZERO; d.outputs_for(n)];
                    assert_eq!(d.process(&xs, &mut yd), yd.len());
                    assert_eq!(b.process_p::<BestDsp>(&xs, &mut yb), yb.len());
                    // Default: the original four-chain dot over the same reversed taps and zero-padded window.
                    let rev: Vec<V> = h.iter().rev().map(|&t| V::splat(t as E)).collect();
                    let mut padded = vec![V::ZERO; k - 1];
                    padded.extend_from_slice(&xs);
                    for (o, y) in yd.iter().enumerate() {
                        let w = &padded[o * f..o * f + k];
                        let want = old_dot(&rev, w);
                        for l in 0..$lanes {
                            assert_eq!(y.extractv(l).to_bits(), want.extractv(l).to_bits(), "default changed at {o}");
                        }
                    }
                    let oracle = |o: usize, l: usize| {
                        let nn = o * f;
                        let (hh, xx): (Vec<f64>, Vec<f64>) = (0..k).filter(|&j| j <= nn).map(|j| (h[j], data[l][nn - j])).unzip();
                        exact_dot(&hh, &xx)
                    };
                    let (wb, _) = check("decimator best", &yb, oracle, 31.0 * 2f64.powi(-53));
                    let wd = yd.iter().enumerate().map(|(o, y)| (0..$lanes).map(|l| (y.extractv(l) as f64 - oracle(o, l).0).abs()).fold(0.0, f64::max)).fold(0.0, f64::max);
                    println!("decimator {}: best {wb:.3e} default {wd:.3e}", stringify!($m));
                    assert!(wb < wd, "Best should beat the default on a cancelling filter");
                }

                #[test]
                fn interpolator_best_is_compensated_default_unchanged() {
                    let (n, k, l_up) = (120, 30, 3);
                    let h = sym_taps(k + 1)[..k].to_vec();
                    let data: Vec<Vec<f64>> = (0..$lanes).map(|l| sig(n, l)).collect();
                    let xs: Vec<V> = (0..n).map(|i| pack(&data, i)).collect();
                    let mut d = FirInterpolator::<V>::new(&taps(&h), l_up);
                    let mut b = FirInterpolator::<V>::new(&taps(&h), l_up);
                    let mut yd = vec![V::ZERO; n * l_up];
                    let mut yb = vec![V::ZERO; n * l_up];
                    d.process(&xs, &mut yd);
                    b.process_p::<BestDsp>(&xs, &mut yb);
                    // Default: original dot over branch p (taps h[p + j L], j descending) and the
                    // zero-padded window.
                    let len = k.div_ceil(l_up);
                    let mut padded = vec![V::ZERO; len - 1];
                    padded.extend_from_slice(&xs);
                    for i in 0..n {
                        for p in 0..l_up {
                            let br: Vec<V> = (0..len).map(|a| V::splat(h.get(p + (len - 1 - a) * l_up).copied().unwrap_or(0.0) as E)).collect();
                            let want = old_dot(&br, &padded[i..i + len]);
                            for l in 0..$lanes {
                                assert_eq!(yd[i * l_up + p].extractv(l).to_bits(), want.extractv(l).to_bits(), "default changed at {i},{p}");
                            }
                        }
                    }
                    let oracle = |o: usize, l: usize| {
                        let (i, p) = (o / l_up, o % l_up);
                        let (hh, xx): (Vec<f64>, Vec<f64>) = (0..len).filter(|&j| j <= i && p + j * l_up < k).map(|j| (h[p + j * l_up], data[l][i - j])).unzip();
                        exact_dot(&hh, &xx)
                    };
                    let (wb, _) = check("interpolator best", &yb, oracle, 11.0 * 2f64.powi(-53));
                    let wd = yd.iter().enumerate().map(|(o, y)| (0..$lanes).map(|l| (y.extractv(l) as f64 - oracle(o, l).0).abs()).fold(0.0, f64::max)).fold(0.0, f64::max);
                    println!("interpolator {}: best {wb:.3e} default {wd:.3e}", stringify!($m));
                    assert!(wb < wd, "Best should beat the default on a cancelling filter");
                }

                fn run(r: &mut MultiStageResampler<V>, xs: &[V], best: bool) -> Vec<V> {
                    let mut y = vec![V::ZERO; r.max_outputs(xs.len())];
                    let k = if best { r.process_p::<BestDsp>(xs, &mut y) } else { r.process(xs, &mut y) };
                    y.truncate(k);
                    y
                }

                #[test]
                fn multistage_rational_folded_best() {
                    // One polyphase stage by 1/3 with symmetric taps: the folded dot. Output j is
                    // centred on input index phi + 3 j, phi = ((k - 1) / 2) % 3 = 0 for k = 31.
                    let (n, k, f) = (300, 31, 3);
                    let h = sym_taps(k);
                    let data: Vec<Vec<f64>> = (0..$lanes).map(|l| sig(n, l)).collect();
                    let xs: Vec<V> = (0..n).map(|i| pack(&data, i)).collect();
                    let filt = [StageFilter::<E> { up: 1, down: f, kind: StageKind::Polyphase, taps: taps(&h), deviation: 0 as E }];
                    let yd = run(&mut MultiStageResampler::<V>::new(&filt), &xs, false);
                    let yb = run(&mut MultiStageResampler::<V>::new(&filt), &xs, true);
                    let yp = run(&mut MultiStageResampler::<V>::new(&filt), &xs, false);
                    assert_eq!(yd.len(), yb.len());
                    for (a, b) in yd.iter().zip(&yp) {
                        for l in 0..$lanes {
                            assert_eq!(a.extractv(l).to_bits(), b.extractv(l).to_bits());
                        }
                    }
                    let oracle = |o: usize, l: usize| {
                        let nn = o * f;
                        let (hh, xx): (Vec<f64>, Vec<f64>) = (0..k).filter(|&j| j <= nn).map(|j| (h[j], data[l][nn - j])).unzip();
                        exact_dot(&hh, &xx)
                    };
                    // Pair sums w[i] + w[n-1-i] are split exactly, so the folded form meets the same bound.
                    let (wb, _) = check("rational best", &yb, oracle, 31.0 * 2f64.powi(-53));
                    let wd = yd.iter().enumerate().map(|(o, y)| (0..$lanes).map(|l| (y.extractv(l) as f64 - oracle(o, l).0).abs()).fold(0.0, f64::max)).fold(0.0, f64::max);
                    println!("multistage rational {}: best {wb:.3e} default {wd:.3e}", stringify!($m));
                    assert!(wb < wd, "Best should beat the default");
                }

                #[test]
                fn multistage_halfband_best() {
                    // 4m - 1 = 15 taps: symmetric even-indexed taps, centre 1/2 at index 7, zeros between.
                    let m = 4;
                    let n_taps = 4 * m - 1;
                    let mut h = vec![0.0f64; n_taps];
                    for i in (0..n_taps).step_by(2) {
                        let v = (0.2 * (1.3 * (i as f64 - 7.0)).cos() / (1.0 + (i as f64 - 7.0).abs())) as f32 as f64;
                        h[i] = v;
                        h[n_taps - 1 - i] = v;
                    }
                    h[7] = 0.5;
                    let n = 200;
                    // Offset-free data so the centre product is not a cancellation partner.
                    let data: Vec<Vec<f64>> = (0..$lanes).map(|l| sig(n, l).iter().map(|v| ((v - 1000.0) * 10.0) as f32 as f64).collect()).collect();
                    let xs: Vec<V> = (0..n).map(|i| pack(&data, i)).collect();
                    let filt = [StageFilter::<E> { up: 1, down: 2, kind: StageKind::Halfband, taps: taps(&h), deviation: 0 as E }];
                    let yd = run(&mut MultiStageResampler::<V>::new(&filt), &xs, false);
                    let yb = run(&mut MultiStageResampler::<V>::new(&filt), &xs, true);
                    // Outputs sit at odd input indices (the centre 2m - 1 is odd), n = 2 j + 1.
                    let oracle = |o: usize, l: usize| {
                        let nn = 2 * o + 1;
                        let (hh, xx): (Vec<f64>, Vec<f64>) = (0..n_taps).filter(|&j| j <= nn).map(|j| (h[j], data[l][nn - j])).unzip();
                        exact_dot(&hh, &xx)
                    };
                    // The centre term is a mul_adde onto the compensated sum: one extra rounding of
                    // |c b| and of the total, covered by `slack` (relative to sum|ab|).
                    let (wb, _) = check("halfband best", &yb, oracle, 4.0 * U);
                    let wd = yd.iter().enumerate().map(|(o, y)| (0..$lanes).map(|l| (y.extractv(l) as f64 - oracle(o, l).0).abs()).fold(0.0, f64::max)).fold(0.0, f64::max);
                    println!("multistage halfband {}: best {wb:.3e} default {wd:.3e}", stringify!($m));
                }
            }
        };
    }

    suite!(f32x1, Vector<f32>, f32, 1, 5.960464477539063e-8);
    suite!(f64x4, thermite::backend::scalar::f64x4, f64, 4, 1.1102230246251565e-16);

    /// An FFT stand-in: bin 0 is the first input sample (imaginary parts zero).
    struct Pick(usize);
    impl FftBackend<f32> for Pick {
        fn len(&self) -> usize {
            self.0
        }
        fn forward(&mut self, input: &[f32], re: &mut [f32], im: &mut [f32]) {
            re.fill(0.0);
            im.fill(0.0);
            re[0] = input[0];
        }
        fn inverse(&mut self, _re: &[f32], _im: &[f32], _out: &mut [f32]) {
            unreachable!()
        }
    }

    #[test]
    fn welch_and_coherence_best_average_exactly() {
        // Segments of length 1: x = 1 then many 2^-24 values. The Welch bin is the mean of x^2
        // (= x^2 each, since the stand-in's bin is the sample). The plain sum drops every small
        // term.
        let count = 1000usize;
        let mut x = vec![f32::from_bits(0x39800000); count]; // 2^-12
        x[0] = 1.0;
        let win = [1.0f32];
        let seg = Segments { window: &win, hop: 1, detrend: Detrend::None, scaling: Scaling::Spectrum, average: Average::Mean, sample_rate: 1.0 };
        let mut fft = Pick(4);
        let (mut pd, mut pb) = ([0.0f32; 3], [0.0f32; 3]);
        welch(&x, &mut fft, &seg, &mut pd);
        welch_p::<f32, BestDsp>(&x, &mut fft, &seg, &mut pb);
        // Default: plain sequential f32 sum of x_i^2, then the scale 1/count.
        let mut plain = 0.0f32;
        for &v in &x {
            plain += v * v;
        }
        assert_eq!(pd[0].to_bits(), (plain * (1.0f32 / count as f32)).to_bits(), "default changed");
        // x_i^2 = 2^-24 for the small terms (half an ulp of 1): sum exact in f64.
        let exact = x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / count as f64;
        let u = 2f64.powi(-24);
        let (eb, ed) = ((pb[0] as f64 - exact).abs(), (pd[0] as f64 - exact).abs());
        println!("welch: default err {ed:.3e} best err {eb:.3e}");
        // Compensated sum rounds once, the scale RN(1/count) once, the product once.
        assert!(eb <= 3.0 * u * exact);
        // The small terms (2^-24) are half an ulp of 1, so the plain sum loses all of them and
        // the default misses the exact mean by their total (about 6e-5 relative).
        assert!(ed > 10.0 * eb);

        // Coherence of x with itself is 1 in every bin with power, and Best must still return it
        // to within rounding of the three spectra.
        let mut c = [0.0f32; 3];
        let n = coherence_p::<f32, BestDsp>(&x, &x, &mut fft, &seg, &mut c);
        assert_eq!(n, count);
        assert!((c[0] as f64 - 1.0).abs() <= 8.0 * u, "coherence {}", c[0]);
        let mut cd = [0.0f32; 3];
        coherence(&x, &x, &mut fft, &seg, &mut cd);
    }
}
