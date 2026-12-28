//! Reverbs and the metrics that judge them. The metrics are tested first against
//! signals whose answers are known in closed form.

use thermite::prelude::*;
use thermite_dsp::node::{Node, Owned};
use thermite_audio::reverb::analysis::*;
use thermite_audio::reverb::freeverb::*;
use thermite_audio::reverb::schroeder::*;
use thermite_audio::reverb::*;

type V4 = thermite::backend::scalar::f64x4;
const FS: f64 = 48000.0;

/// Impulse response of a mono node, lane 0.
fn impulse<N: Node<V4>>(node: &mut N, len: usize) -> Vec<f64> {
    (0..len)
        .map(|n| node.tick(V4::splat(if n == 0 { 1.0 } else { 0.0 })).extract::<0>())
        .collect()
}

/// xorshift64 uniform in (0, 1].
struct Rng(u64);

impl Rng {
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
}

/// A geometric decay `r^n` with `r = 10^(-3 / (fs T60))` has a geometric EDC, so every
/// fitted decay time equals T60.
#[test]
fn decay_times_of_exact_exponential() {
    for t60 in [0.1, 0.35, 1.0, 2.5] {
        let r = 10f64.powf(-3.0 / (FS * t60));
        let h: Vec<f64> = (0..(2.5 * FS * t60) as usize).map(|n| r.powi(n as i32)).collect();
        for (name, got) in [("t20", t20(&h, FS)), ("t30", t30(&h, FS)), ("edt", edt(&h, FS))] {
            let got = got.expect("decays past the fit range");
            assert!((got / t60 - 1.0).abs() < 1e-6, "{name} for T60 {t60}: {got}");
        }
    }
}

/// Echo density: about 1 for Gaussian noise. For velvet noise (one +-1 pulse per `Td`
/// samples) every pulse exceeds the window RMS `1 / sqrt(Td)` and nothing else does,
/// so it is `(1 / Td) / erfc(1 / sqrt 2)`.
#[test]
fn echo_density_of_noise_and_velvet() {
    let mut rng = Rng(9);
    let gauss: Vec<f64> = (0..48_000).map(|_| rng.normal()).collect();
    let ned = echo_density(&gauss, FS, 0.02);
    let mid = &ned[2_000..46_000];
    let mean = mid.iter().sum::<f64>() / mid.len() as f64;
    assert!((mean - 1.0).abs() < 0.03, "Gaussian NED {mean}");

    let td = 20usize;
    let mut velvet = vec![0.0; 48_000];
    for cell in 0..velvet.len() / td {
        let pos = cell * td + (rng.uniform() * td as f64) as usize % td;
        velvet[pos] = if rng.uniform() < 0.5 { -1.0 } else { 1.0 };
    }
    let ned = echo_density(&velvet, FS, 0.02);
    let mid = &ned[2_000..46_000];
    let mean = mid.iter().sum::<f64>() / mid.len() as f64;
    let want = (1.0 / td as f64) / 0.317_310_507_862_914_1;
    assert!((mean / want - 1.0).abs() < 0.03, "velvet NED {mean} vs {want}");
}

/// Coherence: 1 for identical signals, about 1 for a copy shifted within the lag
/// window (less the shifted-out edge), near 0 for independent noise (expected max
/// ~3 / sqrt(N) over the lags).
#[test]
fn coherence_of_copies_and_independent_noise() {
    let mut rng = Rng(3);
    let a: Vec<f64> = (0..48_000).map(|_| rng.normal()).collect();
    let b: Vec<f64> = (0..48_000).map(|_| rng.normal()).collect();
    assert!((coherence(&a, &a, FS, 0.001) - 1.0).abs() < 1e-12);
    let mut shifted = vec![0.0; 10];
    shifted.extend_from_slice(&a[..a.len() - 10]);
    assert!(coherence(&a, &shifted, FS, 0.001) > 0.999, "shifted copy");
    assert!(coherence(&a, &b, FS, 0.001) < 0.05, "independent noise");
}

/// Band decay times: a sum of decaying sines, each read back in its own band.
#[test]
fn band_decay_times_of_decaying_sines() {
    let bands = [
        (250.0, 0.5, 100.0, 700.0),
        (2_000.0, 0.3, 1_000.0, 4_000.0),
        (9_000.0, 0.15, 6_000.0, 14_000.0),
    ];
    let n = (1.5 * FS) as usize;
    let h: Vec<f64> = (0..n)
        .map(|i| {
            let t = i as f64 / FS;
            bands
                .iter()
                .map(|&(f, t60, _, _)| (-6.907755278982137 * t / t60).exp() * (std::f64::consts::TAU * f * t).sin())
                .sum()
        })
        .collect();
    for (f, t60, lo, hi) in bands {
        let got = band_t30(&h, FS, lo, hi).expect("decays");
        assert!((got / t60 - 1.0).abs() < 0.05, "band at {f} Hz: T30 {got} vs {t60}");
    }
}

/// Jezar's Freeverb in f64, transcribed from `comb.h`, `allpass.h`, `revmodel.cpp`.
struct FreeverbRef {
    combs: Vec<(Vec<f64>, usize, f64)>,
    allpasses: Vec<(Vec<f64>, usize)>,
}

impl FreeverbRef {
    fn new(spread: usize) -> Self {
        let combs = [1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617]
            .iter()
            .map(|&l| (vec![0.0; l + spread], 0, 0.0))
            .collect();
        let allpasses = [556, 441, 341, 225]
            .iter()
            .map(|&l| (vec![0.0; l + spread], 0))
            .collect();
        Self { combs, allpasses }
    }

    fn process(&mut self, input: f64, feedback: f64, damp1: f64) -> f64 {
        let damp2 = 1.0 - damp1;
        let mut out = 0.0;
        for (buf, idx, store) in &mut self.combs {
            let output = buf[*idx];
            *store = output * damp2 + *store * damp1;
            buf[*idx] = input + *store * feedback;
            *idx = (*idx + 1) % buf.len();
            out += output;
        }
        for (buf, idx) in &mut self.allpasses {
            let bufout = buf[*idx];
            let output = -out + bufout;
            buf[*idx] = out + bufout * 0.5;
            *idx = (*idx + 1) % buf.len();
            out = output;
        }
        out
    }
}

/// Freeverb against the transcription, with Jezar's defaults and then width 0.5,
/// dry 0.4, room 0.9, damping 0.3.
#[test]
fn freeverb_matches_reference() {
    let mut fv = OwnedFreeverb::new(Freeverb::<V4>::new(44_100));
    let (mut rl, mut rr) = (FreeverbRef::new(0), FreeverbRef::new(23));
    let mut rng = Rng(77);
    let (mut feedback, mut damp1, mut wet1, mut wet2, mut dry) = (0.5 * 0.28 + 0.7, 0.5 * 0.4, 1.0, 0.0, 0.0);
    for n in 0..20_000 {
        if n == 10_000 {
            fv.reverb.set_width(V4::splat(0.5));
            fv.reverb.set_dry(V4::splat(0.4));
            fv.reverb.set_room_size(V4::splat(0.9));
            fv.reverb.set_damp(V4::splat(0.3));
            (feedback, damp1, dry) = (0.9 * 0.28 + 0.7, 0.3 * 0.4, 0.8);
            (wet1, wet2) = (0.5 / 2.0 + 0.5, (1.0 - 0.5) / 2.0);
        }
        let (l, r) = (rng.normal() * 0.3, rng.normal() * 0.3);
        let (gl, gr) = fv.tick(V4::splat(l), V4::splat(r));
        let input = (l + r) * 0.015;
        let (ol, or) = (rl.process(input, feedback, damp1), rr.process(input, feedback, damp1));
        let (wl, wr) = (ol * wet1 + or * wet2 + l * dry, or * wet1 + ol * wet2 + r * dry);
        assert!(
            (gl.extract::<0>() - wl).abs() < 1e-12 && (gr.extract::<0>() - wr).abs() < 1e-12,
            "n {n}: ({}, {}) vs ({wl}, {wr})",
            gl.extract::<0>(),
            gr.extract::<0>()
        );
    }
}

/// Freeverb's allpass is `(-1 + (1 + g) z^-D) / (1 - g z^-D)`: gain `g / g = 1` where
/// `z^-D = 1` and `(2 + g) / (1 + g)`, 5/3 at `g = 1/2`, where `z^-D = -1`.
#[test]
fn freeverb_allpass_transfer_function() {
    let d = 37usize;
    let mut ap = Owned::<V4, _>::new(FreeverbAllpass::new(d, V4::splat(0.5)));
    let h = impulse(&mut ap, 1 << 14);
    let dtft = |w: f64| -> (f64, f64) {
        h.iter().enumerate().fold((0.0, 0.0), |(re, im), (n, &v)| {
            (re + v * (w * n as f64).cos(), im - v * (w * n as f64).sin())
        })
    };
    let pi = std::f64::consts::PI;
    for k in 0..4 {
        let w1 = 2.0 * pi * k as f64 / d as f64;
        let w2 = pi * (2 * k + 1) as f64 / d as f64;
        let (a, b) = (dtft(w1), dtft(w2));
        assert!((a.0.hypot(a.1) - 1.0).abs() < 1e-9, "k {k}: |H| at z^-D = 1");
        assert!((b.0.hypot(b.1) - 5.0 / 3.0).abs() < 1e-9, "k {k}: |H| at z^-D = -1");
    }
    for w in [0.1, 0.77, 2.0] {
        let zd = (-(w * d as f64)).sin_cos();
        let zd = (zd.1, zd.0);
        let num = (-1.0 + 1.5 * zd.0, 1.5 * zd.1);
        let den = (1.0 - 0.5 * zd.0, -0.5 * zd.1);
        let want = num.0.hypot(num.1) / den.0.hypot(den.1);
        let got = dtft(w);
        assert!((got.0.hypot(got.1) - want).abs() < 1e-9, "w {w}");
    }
}

/// A plain comb (no damping) decays in `3 tau / -log10 g`, and `loop_gain` inverts it.
#[test]
fn comb_decay_time() {
    for (len, t60) in [(1559usize, 0.8), (2131, 2.0)] {
        let g = loop_gain(len, V4::splat(FS), V4::splat(t60));
        let want_g = 10f64.powf(-3.0 * len as f64 / (FS * t60));
        assert!((g.extract::<0>() - want_g).abs() < 1e-15, "loop gain");
        let mut comb = Owned::<V4, _>::new(LowpassComb::new(len, g, V4::ZERO));
        let h = impulse(&mut comb, (2.5 * FS * t60) as usize);
        let got = t30(&h, FS).expect("decays");
        assert!((got / t60 - 1.0).abs() < 0.02, "comb {len}: T30 {got} vs {t60}");
    }
}

/// Schroeder's reverberator: combs sharing one decay time, then lossless allpasses, so
/// the whole decays in that time.
#[test]
fn schroeder_decay_time() {
    let rev = Schroeder::<V4, 4, 2>::new(
        V4::splat(FS),
        V4::splat(1.0),
        [1559, 1801, 1949, 2131],
        [241, 83],
        [V4::splat(0.7); 2],
    );
    let mut rev = Owned::<V4, _>::new(rev);
    let h = impulse(&mut rev, (2.5 * FS) as usize);
    let got = t30(&h, FS).expect("decays");
    assert!((got - 1.0).abs() < 0.05, "Schroeder T30 {got}");
}

/// Moorer: delays are Table 2 rounded to the nearest prime (48 kHz 2399 2687 2927 3259
/// 3457 3739, allpass 283, and 44.1 kHz 2203 2467 2689 2999 3169 3433, allpass 263), and the
/// lowpass combs keep the design decay at low frequencies while the highs die faster.
#[test]
fn moorer_delays_and_decay() {
    let m48 = moorer::<V4>(48_000, V4::splat(1.5));
    assert_eq!(
        (m48.comb_lengths(), m48.allpass_lengths()),
        ([2399, 2687, 2927, 3259, 3457, 3739], [283])
    );
    let m44 = moorer::<V4>(44_100, V4::splat(1.5));
    assert_eq!(
        (m44.comb_lengths(), m44.allpass_lengths()),
        ([2203, 2467, 2689, 2999, 3169, 3433], [263])
    );

    let mut rev = Owned::<V4, _>::new(m48);
    let h = impulse(&mut rev, (4.0 * FS) as usize);
    let low = band_t30(&h, FS, 30.0, 250.0).expect("low band decays");
    let high = band_t30(&h, FS, 4_000.0, 12_000.0).expect("high band decays");
    assert!((low / 1.5 - 1.0).abs() < 0.1, "low band T30 {low}");
    assert!(high < 0.5 * low, "highs decay faster: {high} vs {low}");
}

/// Above 50 kHz the damping keeps its cutoff in Hz, so the mids ring as long at 96 kHz as at 48.
#[test]
fn moorer_keeps_its_tone_at_high_rates() {
    let mids = |rate: u32| {
        let fs = f64::from(rate);
        let mut rev = Owned::<V4, _>::new(moorer::<V4>(rate, V4::splat(1.5)));
        let h = impulse(&mut rev, (4.0 * fs) as usize);
        band_t30(&h, fs, 500.0, 2_000.0).expect("mid band decays")
    };

    // Per pass the damping costs about `g w^2 / (1 - g)^2` at `w = 2 pi f / fs`. For the darkest
    // comb that is 5.6% more at 96 kHz (`g = 0.55^(50/96)`) than at 48 kHz (`g = 0.5316`).
    let (at48, at96) = (mids(48_000), mids(96_000));
    assert!((at96 / at48 - 1.0).abs() < 0.1, "mid band T30: {at48} s at 48 kHz, {at96} s at 96 kHz");
}

/// A delay ring for the plate transcription: `push` returns the sample `len` pushes ago,
/// `tap(k)` (after a push) the sample pushed `k` before the latest, `ago(k)` (before a
/// push) the sample pushed `k` pushes ago.
struct RefLine {
    buf: Vec<f64>,
    i: usize,
}

impl RefLine {
    fn new(len: usize) -> Self {
        Self {
            buf: vec![0.0; len],
            i: 0,
        }
    }
    fn push(&mut self, x: f64) -> f64 {
        let out = self.buf[self.i];
        self.buf[self.i] = x;
        self.i = (self.i + 1) % self.buf.len();
        out
    }
    fn tap(&self, k: usize) -> f64 {
        let n = self.buf.len();
        self.buf[(self.i + 2 * n - 1 - k) % n]
    }
    fn ago(&self, k: usize) -> f64 {
        let n = self.buf.len();
        self.buf[(self.i + n - k) % n]
    }
    fn allpass(&mut self, x: f64, g: f64) -> f64 {
        let z = self.ago(self.buf.len());
        let w = x - g * z;
        self.push(w);
        z + g * w
    }
}

/// Dattorro's plate against an f64 transcription of the paper's Fig. 1 topology (JAES
/// 45(9), 1997) and Table 2 taps at 48 kHz, with modulation on. Then the tail decays.
#[test]
fn plate_matches_transcription() {
    use thermite_audio::reverb::plate::*;
    let fs = 48_000u32;
    let s = |len: usize| (len * 48_000 + 29_761 / 2) / 29_761;
    let mut plate = OwnedPlate::new(Plate::<V4>::new(fs, PlateParams::default()));

    let ratio = 29_761.0 / 48_000.0;
    let bandwidth = 1.0 - 0.0005f64.powf(ratio);
    let damping = 0.0005f64.powf(ratio);
    let (decay, dd1, dd2, id1, id2) = (0.5, 0.7, 0.5, 0.75, 0.625);
    let exc = s(16) as f64;
    let theta = std::f64::consts::TAU * 1.0 / 48_000.0;

    let mut input: Vec<RefLine> = [142, 107, 379, 277].iter().map(|&l| RefLine::new(s(l))).collect();
    let (lm_nom, rm_nom) = (s(672), s(908));
    let mut lm = RefLine::new(lm_nom + s(16) + 2);
    let mut rm = RefLine::new(rm_nom + s(16) + 2);
    let mut l: Vec<RefLine> = [4453, 1800, 3720].iter().map(|&n| RefLine::new(s(n))).collect();
    let mut r: Vec<RefLine> = [4217, 2656, 3163].iter().map(|&n| RefLine::new(s(n))).collect();
    let (tl, tr) = (
        [266, 2974, 1913, 1996, 1990, 187, 1066].map(s),
        [353, 3627, 1228, 2673, 2111, 335, 121].map(s),
    );
    let (mut bw, mut dl, mut dr) = (0.0, 0.0, 0.0);
    let modap = |line: &mut RefLine, x: f64, g: f64, delay: f64| {
        let k = delay.floor() as usize;
        let frac = delay - k as f64;
        let z = line.ago(k) + frac * (line.ago(k + 1) - line.ago(k));
        let w = x - g * z;
        line.push(w);
        z + g * w
    };

    let mut rng = Rng(5);
    for n in 0..40_000usize {
        let x = if n < 4_000 {
            rng.normal()
        } else if n == 4_000 {
            1.0
        } else {
            0.0
        };
        let (gl, gr) = plate.tick(V4::splat(x));

        bw += bandwidth * (x - bw);
        let mut d = bw;
        for (k, ap) in input.iter_mut().enumerate() {
            d = ap.allpass(d, if k < 2 { id1 } else { id2 });
        }
        let (lc, ls) = (((n + 1) as f64 * theta).cos(), ((n + 1) as f64 * theta).sin());
        let r_end = r[2].ago(r[2].buf.len());
        let l1 = modap(&mut lm, d + decay * r_end, -dd1, lm_nom as f64 + exc * ls);
        let l2 = l[0].push(l1);
        dl = l2 + damping * (dl - l2);
        let l4 = l[1].allpass(decay * dl, dd2);
        let l_end = l[2].push(l4);
        let r1 = modap(&mut rm, d + decay * l_end, -dd1, rm_nom as f64 + exc * lc);
        let r2 = r[0].push(r1);
        dr = r2 + damping * (dr - r2);
        let r4 = r[1].allpass(decay * dr, dd2);
        r[2].push(r4);

        let yl = 0.6
            * (r[0].tap(tl[0]) + r[0].tap(tl[1]) - r[1].tap(tl[2]) + r[2].tap(tl[3])
                - l[0].tap(tl[4])
                - l[1].tap(tl[5])
                - l[2].tap(tl[6]));
        let yr = 0.6
            * (l[0].tap(tr[0]) + l[0].tap(tr[1]) - l[1].tap(tr[2]) + l[2].tap(tr[3])
                - r[0].tap(tr[4])
                - r[1].tap(tr[5])
                - r[2].tap(tr[6]));
        assert!(
            (gl.extract::<0>() - yl).abs() < 1e-9 && (gr.extract::<0>() - yr).abs() < 1e-9,
            "n {n}: ({}, {}) vs ({yl}, {yr})",
            gl.extract::<0>(),
            gr.extract::<0>()
        );
    }
    let mut plate = OwnedPlate::new(Plate::<V4>::new(fs, PlateParams::default()));
    let tail: Vec<f64> = (0..(8 * 48_000))
        .map(|n| plate.tick(V4::splat(if n == 0 { 1.0 } else { 0.0 })).0.extract::<0>())
        .collect();
    let edc = edc_db(&tail);
    assert!(edc.iter().any(|&d| d < -60.0), "plate tail decays past -60 dB in 8 s");
}

// ---- synthetic impulse responses ----

use thermite_dsp::node::{BlockSliceNode, OwnedBlock};
use thermite_audio::reverb::ir::{self, Crossover, NoiseIr};

type F8 = thermite::backend::scalar::f32x8;
type D8 = thermite::backend::scalar::f64x8;

/// `y_c[n] = sum_k h_c[k] x[n - k]` in f64, with `x` zero before the start.
fn convolve(h: &[f64], x: &[f64]) -> Vec<f64> {
    (0..x.len())
        .map(|n| (0..h.len().min(n + 1)).map(|k| h[k] * x[n - k]).sum())
        .collect()
}

/// `sum_k |h[k] x[n - k]|`, the scale of the rounding error in output `n`.
fn convolve_abs(h: &[f64], x: &[f64]) -> Vec<f64> {
    (0..x.len())
        .map(|n| (0..h.len().min(n + 1)).map(|k| (h[k] * x[n - k]).abs()).sum())
        .collect()
}

/// Runs a block node over whole blocks of mono `input`, returning `[T][outputs]` frames.
fn run_blocks<V: GenericVector, A: BlockSliceNode<V>>(
    node: &mut A,
    buf: &mut [V::Element],
    input: &[V::Element],
) -> Vec<V::Element> {
    let (b, c) = (node.block(), node.outputs());
    let mut out = vec![V::Element::ZERO; input.len() * c];
    for (x, y) in input.chunks_exact(b).zip(out.chunks_exact_mut(b * c)) {
        node.process(buf, x, y);
    }
    out
}

/// Noise IR structure: silent before the predelay, unit energy per channel (each a sum
/// of `T` squares, error under `2 T eps`), and the same render at any vector width
/// (channel `c` depends only on `seed + c`), including a ragged last lane group.
#[test]
fn noise_ir_structure() {
    let spec = NoiseIr::<f64>::three_band(48_000);
    let (channels, frames) = (6, 26_000);
    let mut a = vec![0.0; channels * frames];
    let mut b = vec![0.0; channels * frames];
    ir::render::<V4>(&spec, &mut a, channels);
    ir::render::<D8>(&spec, &mut b, channels);
    assert_eq!(a, b, "render depends on vector width");
    for c in 0..channels {
        let col: Vec<f64> = (0..frames).map(|t| a[t * channels + c]).collect();
        assert!(
            col[..480].iter().all(|&v| v == 0.0),
            "channel {c} sounds before the predelay"
        );
        let e = energy(&col);
        assert!(
            (e - 1.0).abs() <= 2.0 * frames as f64 * f64::EPSILON,
            "channel {c} energy {e}"
        );
    }
    assert_eq!(
        spec.len_to(90.0),
        ((0.01 + 90.0 / 60.0 * 0.35) * 48_000.0f64).ceil() as usize
    );

    let mut f = vec![0f32; channels * frames];
    ir::render::<F8>(&NoiseIr::<f32>::three_band(48_000), &mut f, channels);
    for c in 0..channels {
        let e: f64 = (0..frames).map(|t| (f[t * channels + c] as f64).powi(2)).sum();
        assert!(
            (e - 1.0).abs() <= 2.0 * frames as f64 * f32::EPSILON as f64,
            "f32 channel {c} energy {e}"
        );
    }
}

/// With equal band decay times and the power-complementary crossover the response is
/// white noise under one exponential, so its T30 is that decay time (5%, averaged over
/// channels). Independent channels: zero-lag correlation within `4 / sqrt(N_eff)`, with
/// `N_eff = (sum h^2)^2 / sum h^4` the effective sample count.
#[test]
fn noise_ir_decay_and_decorrelation() {
    let mut spec = NoiseIr::<f64>::three_band(48_000);
    spec.rt = [0.3; 3];
    spec.crossover = Crossover::Complementary;
    let (channels, frames) = (8, 72_000);
    let mut out = vec![0.0; channels * frames];
    ir::render::<V4>(&spec, &mut out, channels);
    let cols: Vec<Vec<f64>> = (0..channels)
        .map(|c| (0..frames).map(|t| out[t * channels + c]).collect())
        .collect();

    let mean_t30 = cols.iter().map(|h| t30(h, FS).expect("decays 35 dB")).sum::<f64>() / channels as f64;
    assert!((mean_t30 / 0.3 - 1.0).abs() < 0.05, "T30 {mean_t30}");

    for i in 0..channels {
        for j in i + 1..channels {
            let (a, b) = (&cols[i], &cols[j]);
            let rho = a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>() / (energy(a) * energy(b)).sqrt();
            let n_eff = energy(a).powi(2) / a.iter().map(|x| x.powi(4)).sum::<f64>();
            assert!(
                rho.abs() <= 4.0 / n_eff.sqrt(),
                "channels {i}, {j}: correlation {rho}, bound {}",
                4.0 / n_eff.sqrt()
            );
        }
    }
}

/// Diffuse ambisonic tail: after SN3D scaling, unit-energy channels have energy `1 / (2l
/// + 1)` by degree.
#[test]
fn sn3d_diffuse_energies() {
    let (channels, frames) = (16, 4_000);
    let mut spec = NoiseIr::<f64>::three_band(48_000);
    spec.seed = 7;
    let mut out = vec![0.0; channels * frames];
    ir::render::<D8>(&spec, &mut out, channels);
    ir::apply_sn3d_diffuse::<D8>(&mut out, channels);
    for acn in 0..channels {
        let l = (acn as f64).sqrt().floor();
        let e: f64 = (0..frames).map(|t| out[t * channels + acn].powi(2)).sum();
        assert!(
            (e * (2.0 * l + 1.0) - 1.0).abs() <= 4.0 * frames as f64 * f64::EPSILON,
            "ACN {acn}: energy {e}"
        );
    }
}

// ---- feedback delay network ----

use thermite_audio::reverb::fdn::{Fdn, FdnParams, Hadamard, OwnedFdn, cluster_score, delay_lengths};

/// Sylvester Hadamard entry `(-1)^popcount(i & j)`.
fn sylvester(i: usize, j: usize) -> f64 {
    if (i & j).count_ones() % 2 == 0 { 1.0 } else { -1.0 }
}

/// The butterfly Hadamard against the explicit matrix, for 16 values as 4 x f64x4 and
/// 2 x f32x8 (each output a sum of 16 terms: error under `16 eps sum |x|`), and `H H =
/// 16 I`.
#[test]
fn hadamard_matches_sylvester() {
    let mut rng = Rng(31);
    let x: Vec<f64> = (0..16).map(|_| rng.normal()).collect();
    let scale: f64 = x.iter().map(|v| v.abs()).sum();
    let want: Vec<f64> = (0..16).map(|i| (0..16).map(|j| sylvester(i, j) * x[j]).sum()).collect();

    let h4 = Hadamard::<V4>::new();
    let mut v4 = [0, 1, 2, 3].map(|k| V4::from_slice(&x[4 * k..4 * k + 4]));
    h4.apply(&mut v4);
    let h8 = Hadamard::<F8>::new();
    let xf: Vec<f32> = x.iter().map(|&v| v as f32).collect();
    let mut v8 = [0, 1].map(|k| F8::from_slice(&xf[8 * k..8 * k + 8]));
    h8.apply(&mut v8);
    for i in 0..16 {
        let got = v4[i / 4].extractv(i % 4);
        assert!(
            (got - want[i]).abs() <= 16.0 * f64::EPSILON * scale,
            "f64 entry {i}: {got} vs {}",
            want[i]
        );
        let got = v8[i / 8].extractv(i % 8) as f64;
        assert!(
            (got - want[i]).abs() <= 16.0 * f32::EPSILON as f64 * scale,
            "f32 entry {i}: {got} vs {}",
            want[i]
        );
    }
    h4.apply(&mut v4);
    for i in 0..16 {
        let got = v4[i / 4].extractv(i % 4) / 16.0;
        assert!((got - x[i]).abs() <= 32.0 * f64::EPSILON * scale, "H H entry {i}");
    }
}

/// Pair-sum clusters by hand: `[10, 20, 30]` sums to 20, 30, 40, 40, 50, 60, so a
/// 1-sample window holds at most the two 40s. Generated delays are distinct primes
/// within a quarter step of the range, and bunch less than a
/// near-arithmetic set (whose pair sums, the second-pass echo times, arrive in periodic
/// clusters and buzz).
#[test]
fn fdn_delay_lengths() {
    assert_eq!(cluster_score(&[10, 20, 30], 1), 2);
    let mut d = [0usize; 16];
    delay_lengths::<V4>(288, 864, 48_000, 0, &mut d);
    let step = (864.0f64 / 288.0).powf(1.0 / 15.0);
    for (k, &m) in d.iter().enumerate() {
        assert!((2..m).take_while(|q| q * q <= m).all(|q| m % q != 0), "{m} is prime");
        assert!(!d[..k].contains(&m), "{m} repeats");
        assert!(
            m as f64 >= 288.0 / step.powf(0.25) - 2.0 && m as f64 <= 864.0 * step.powf(0.25) + 2.0,
            "{m} in range"
        );
    }
    let arithmetic = [1103, 1327, 1559, 1787, 2011, 2269, 2503, 2789];
    let mut ours = [0usize; 8];
    delay_lengths::<V4>(1103, 2789, 48_000, 0, &mut ours);
    assert!(
        cluster_score(&ours, 48) < cluster_score(&arithmetic, 48),
        "{ours:?} bunches less than the arithmetic set"
    );
}

/// First-order shelf coefficients `(b0, b1, a1)` of `(n1 s + n0) / (s + d0)` through
/// `s = (1 - z^-1) / (1 + z^-1)`.
fn bilinear(n1: f64, n0: f64, d0: f64) -> (f64, f64, f64) {
    ((n1 + n0) / (1.0 + d0), (n0 - n1) / (1.0 + d0), (d0 - 1.0) / (1.0 + d0))
}

/// A plain f64 FDN from the module docs: one ring per line, the absorption as two
/// direct-form-I shelves from the stated analog prototypes, an explicit Hadamard matvec.
/// Lines `delays`, input gains `b`. Returns every line's absorbed output per sample.
fn fdn_reference(delays: &[usize], b: &[f64], rt: [f64; 3], xover: [f64; 2], input: &[f64]) -> Vec<Vec<f64>> {
    let n = delays.len();
    let (wl, wh) = (
        (std::f64::consts::PI * xover[0] / FS).tan(),
        (std::f64::consts::PI * xover[1] / FS).tan(),
    );
    let shelves: Vec<_> = delays
        .iter()
        .map(|&m| {
            let g = rt.map(|t| 10f64.powf(-3.0 * m as f64 / (FS * t)));
            let rl = (g[0] / g[1]).sqrt();
            let (b0, b1, a1) = bilinear(1.0, wl * rl, wl / rl);
            let big = g[2] / g[1];
            (
                (b0 * g[1], b1 * g[1], a1),
                bilinear(big, wh * big.sqrt(), wh * big.sqrt()),
            )
        })
        .collect();
    let mut rings: Vec<Vec<f64>> = delays.iter().map(|&m| vec![0.0; m]).collect();
    let mut state = vec![[0.0f64; 4]; n]; // x1, y1 of each shelf
    let mut pos = vec![0usize; n];
    let mut out = Vec::with_capacity(input.len());
    for &x in input {
        let mut a = vec![0.0; n];
        for i in 0..n {
            let s = rings[i][pos[i]];
            let ((b0, b1, a1), (c0, c1, e1)) = shelves[i];
            let st = &mut state[i];
            let lo = b0 * s + b1 * st[0] - a1 * st[1];
            (st[0], st[1]) = (s, lo);
            let hi = c0 * lo + c1 * st[2] - e1 * st[3];
            (st[2], st[3]) = (lo, hi);
            a[i] = hi;
        }
        for i in 0..n {
            let mixed: f64 = (0..n).map(|j| sylvester(i, j) * a[j]).sum::<f64>() / (n as f64).sqrt();
            rings[i][pos[i]] = mixed + b[i] * x;
            pos[i] = (pos[i] + 1) % delays[i];
        }
        out.push(a);
    }
    out
}

/// The lane-per-line network against the plain transcription, 16 lines as 4 x f64x4,
/// with three distinct band decay times.
#[test]
fn fdn_matches_reference_transcription() {
    let delays = [
        293, 311, 337, 359, 397, 421, 449, 479, 503, 523, 557, 571, 601, 631, 653, 677,
    ];
    let mut params = FdnParams::<f64>::short();
    params.rt = [0.2, 0.5, 0.3];
    let mut net = Fdn::<V4, 4>::with_delays(48_000, &params, &delays);
    let b: Vec<f64> = net
        .input_gains()
        .iter()
        .flat_map(|v| (0..4).map(move |j| v.extractv(j)))
        .collect();
    let mut rng = Rng(41);
    let input: Vec<f64> = (0..4000).map(|t| if t < 200 { rng.normal() } else { 0.0 }).collect();
    let want = fdn_reference(&delays, &b, params.rt, params.xover, &input);

    let mut buf = vec![0.0; net.buffer_len()];
    for (t, &x) in input.iter().enumerate() {
        let a = net.tick(&mut buf, x);
        for i in 0..16 {
            let got = a[i / 4].extractv(i % 4);
            assert!(
                (got - want[t][i]).abs() <= 1e-12,
                "t {t} line {i}: {got} vs {}",
                want[t][i]
            );
        }
    }
}

#[test]
fn primes_and_crowded_delay_lengths() {
    let near: Vec<usize> = [0, 1, 2, 4, 8, 9, 26, 90].map(nearest_prime).to_vec();
    assert_eq!(near, [2, 2, 2, 3, 7, 7, 23, 89]);
    assert_eq!([0, 24, 90, 97].map(next_prime), [2, 29, 97, 97]);
    // Only 21 primes lie in 100..200, so 32 lines must collide and move up.
    let mut out = [0usize; 32];
    delay_lengths::<V4>(100, 200, 48_000, 0, &mut out);
    for (k, &m) in out.iter().enumerate() {
        assert_eq!(next_prime(m), m, "{m} is not prime");
        assert!(!out[..k].contains(&m), "{m} repeats");
    }
}

/// With infinite decay times the absorption is the identity and the Hadamard is
/// orthogonal, so after the input stops the energy held in the lines, `sum_i` of
/// `a_i^2` over the next `m_i` samples, stays constant (to rounding: 1e-12 relative).
#[test]
fn fdn_is_lossless_without_absorption() {
    let delays = [
        293, 311, 337, 359, 397, 421, 449, 479, 503, 523, 557, 571, 601, 631, 653, 677,
    ];
    let mut params = FdnParams::<f64>::short();
    params.rt = [f64::INFINITY; 3];
    let mut net = OwnedFdn::new(Fdn::<V4, 4>::with_delays(48_000, &params, &delays));
    let mut rng = Rng(43);
    let lines: Vec<[f64; 16]> = (0..12_000)
        .map(|t| {
            let a = net.tick(if t < 100 { rng.normal() } else { 0.0 });
            std::array::from_fn(|i| a[i / 4].extractv(i % 4))
        })
        .collect();
    let held = |t: usize| -> f64 {
        (0..16)
            .map(|i| (t..t + delays[i]).map(|u| lines[u][i].powi(2)).sum::<f64>())
            .sum()
    };
    let (e0, e1) = (held(1000), held(11_000));
    assert!((e1 / e0 - 1.0).abs() < 1e-12, "energy {e0} -> {e1}");
}

/// A comb of `usize::MAX` samples clamps to a `2^(BITS - 2)`-row ring, so its buffer
/// length saturates rather than wrapping: an empty buffer fails the length check
/// instead of being trusted by the unchecked reads.
#[test]
#[should_panic(expected = "buffer shorter than the comb needs")]
fn huge_comb_rejects_every_buffer() {
    let mut comb = LowpassComb::<V4>::new(usize::MAX, V4::splat(0.5), V4::ZERO);
    let _ = thermite_dsp::node::SliceNode::<V4>::tick_p::<thermite::math::policy::DefaultPolicy>(
        &mut comb,
        &mut [],
        V4::ONE,
    );
}

/// 64 lines of `2^24 - 1` samples (the longest f32 holds exactly) ring in 2^25 rows (the
/// next power of two above the delay plus the 4-row read margin), 2^31 elements: one past
/// what a signed 32-bit gather index reaches.
#[test]
#[should_panic(expected = "below 2^31 elements")]
fn fdn_rejects_a_buffer_past_32_bit_indices() {
    let params = FdnParams::<f32>::short();
    let _ = Fdn::<F8, 8>::with_delays(48_000, &params, &[(1 << 24) - 1; 64]);
}

/// A 2-line network has only Hadamard rows 0 and 1, so its stereo pair is rows 1 and 0
/// of the feedback mix: `((a0 - a1) / sqrt(2), (a0 + a1) / sqrt(2))` from the line
/// outputs `a` of an identical network fed the same input. Each entry is one rounded
/// sum (the butterfly's `+-1 * a_j` is exact) times the same `1 / sqrt(2)`, so exact.
#[test]
fn fdn_two_lines_stereo() {
    let params = FdnParams::<f64>::short();
    let delays = [293, 311];
    let mut lines = OwnedFdn::new(Fdn::<V2, 1>::with_delays(48_000, &params, &delays));
    let mut stereo = OwnedFdn::new(Fdn::<V2, 1>::with_delays(48_000, &params, &delays));
    let s = 1.0 / 2f64.sqrt();
    let mut rng = Rng(47);
    for t in 0..2000 {
        let x = if t < 100 { rng.normal() } else { 0.0 };
        let a = lines.tick(x)[0];
        let (a0, a1) = (a.extractv(0), a.extractv(1));
        assert_eq!(stereo.tick_stereo(x), ((a0 - a1) * s, (a0 + a1) * s), "sample {t}");
    }
}

/// Equal band decay times: every loop loses exactly `10^(-3 m / (fs T60))` per pass, so
/// the network's T30 is T60 (5%), modulated or not. Distinct bands: each line's decay at
/// frequency `w` is `T = -3 m / (fs log10 |A(w)|)` from its shelf magnitudes (averaged
/// over lines). It is monotonic across a band, and a band's energy decay curve lies
/// between its fastest and slowest components, so the band T30 falls between the
/// decays at the band edges (5% margin).
#[test]
fn fdn_decay_times() {
    let impulse_stereo = |params: &FdnParams<f64>, len: usize| -> Vec<f64> {
        let mut net = OwnedFdn::new(Fdn::<V4, 4>::new(48_000, params));
        (0..len)
            .map(|t| net.tick_stereo(if t == 0 { 1.0 } else { 0.0 }).0)
            .collect()
    };
    for depth in [0.0, 14.0] {
        let mut p = FdnParams::<f64>::room();
        p.rt = [0.8; 3];
        p.depth = depth;
        p.rate = 0.5;
        let got = t30(&impulse_stereo(&p, 96_000), FS).expect("decays 35 dB");
        assert!((got / 0.8 - 1.0).abs() < 0.05, "depth {depth}: T30 {got}");
    }

    let mut p = FdnParams::<f64>::room();
    p.rt = [0.4, 1.0, 0.25];
    p.depth = 0.0;
    let h = impulse_stereo(&p, 96_000);
    let mut delays = [0usize; 16];
    delay_lengths::<V4>(
        (p.delay[0] * FS) as usize,
        (p.delay[1] * FS) as usize,
        48_000,
        p.seed,
        &mut delays,
    );
    let (wl, wh) = (
        (std::f64::consts::PI * p.xover[0] / FS).tan(),
        (std::f64::consts::PI * p.xover[1] / FS).tan(),
    );
    let predicted = |f: f64| -> f64 {
        let w = (std::f64::consts::PI * f / FS).tan();
        let rts: f64 = delays
            .iter()
            .map(|&m| {
                let g = p.rt.map(|t| 10f64.powf(-3.0 * m as f64 / (FS * t)));
                let (gl, gh) = (g[0] / g[1], g[2] / g[1]);
                let ls = (w * w + wl * wl * gl) / (w * w + wl * wl / gl);
                let hs = (gh * gh * w * w + wh * wh * gh) / (w * w + wh * wh * gh);
                let mag = g[1] * (ls * hs).sqrt();
                -3.0 * m as f64 / (FS * mag.log10())
            })
            .sum();
        rts / delays.len() as f64
    };
    for (lo, hi) in [(50.0, 200.0), (10_000.0, 20_000.0)] {
        let (a, b) = (predicted(lo), predicted(hi));
        let (min, max) = (a.min(b), a.max(b));
        let got = band_t30(&h, FS, lo, hi).expect("band decays 35 dB");
        assert!(
            got >= 0.95 * min && got <= 1.05 * max,
            "{lo}-{hi} Hz: T30 {got}, predicted {min}..{max}"
        );
    }
}

/// In-loop allpasses in the orthogonal form are lossless even with `g` modulated: with
/// infinite decay times, the energy flowing out of the lines per second stays put
/// (1 s windows at 1 s and 9 s, within 1%).
#[test]
fn fdn_loop_allpass_lossless_when_modulated() {
    let mut p = FdnParams::<f64>::short();
    p.rt = [f64::INFINITY; 3];
    p.loop_allpass = 3;
    p.loop_allpass_gain = 0.6;
    p.loop_allpass_depth = 0.35;
    p.loop_allpass_rate = 1.3;
    let mut net = OwnedFdn::new(Fdn::<V4, 4>::new(48_000, &p));
    let mut rng = Rng(7);
    let mut window = [0.0f64; 10];
    for t in 0..480_000 {
        let a = net.tick(if t < 100 { rng.normal() } else { 0.0 });
        let e: f64 = (0..16).map(|i| a[i / 4].extractv(i % 4).powi(2)).sum();
        window[t / 48_000] += e;
    }
    assert!((window[9] / window[1] - 1.0).abs() < 0.01, "energy per second {window:?}");
}

/// The absorption is designed for each line plus its allpasses (mean group delay =
/// length), so the decay time holds with in-loop allpasses, with their coefficients
/// modulated, and with decay-time jitter (T30 within 5% of T60), and the allpasses make
/// the early response denser (normalized echo density at 20-40 ms).
#[test]
fn fdn_loop_allpass_and_jitter_keep_decay() {
    let impulse_stereo = |params: &FdnParams<f64>, len: usize| -> Vec<f64> {
        let mut net = OwnedFdn::new(Fdn::<V4, 4>::new(48_000, params));
        (0..len)
            .map(|t| net.tick_stereo(if t == 0 { 1.0 } else { 0.0 }).0)
            .collect()
    };
    let mut base = FdnParams::<f64>::room();
    base.rt = [0.8; 3];
    base.depth = 0.0;
    let dense = FdnParams {
        loop_allpass: 3,
        loop_allpass_gain: 0.6,
        ..base
    };
    let moving = FdnParams {
        loop_allpass_depth: 0.3,
        loop_allpass_rate: 0.7,
        decay_jitter: 0.2,
        jitter_rate: 0.4,
        ..dense
    };
    let mut density = [0.0; 2];
    for (n, p) in [base, dense, moving].iter().enumerate() {
        let h = impulse_stereo(p, 96_000);
        let got = t30(&h, FS).expect("decays 35 dB");
        assert!((got / 0.8 - 1.0).abs() < 0.05, "case {n}: T30 {got}");
        if n < 2 {
            let ed = echo_density(&h[..4800], FS, 0.02);
            density[n] = ed[960..1920].iter().sum::<f64>() / 960.0;
        }
    }
    assert!(density[1] > density[0], "echo density 20-40 ms: plain {} vs allpass {}", density[0], density[1]);
}

// ---- octave-band decay (two-stage graphic-EQ absorption) ----

use thermite_audio::reverb::fdn::{OCTAVE_BANDS, octave_centers};

/// Octave decay targets (31.25 Hz ... 16 kHz) with a mid-band dip and bump that three
/// shelf bands cannot follow.
const OCTAVE_RT: [f64; OCTAVE_BANDS] = [1.0, 1.1, 0.9, 0.7, 0.85, 0.75, 0.8, 0.55, 0.4, 0.25];

/// Lines of the default room network at 48 kHz.
fn room_delays() -> [usize; 16] {
    let p = FdnParams::<f64>::room();
    let mut d = [0usize; 16];
    delay_lengths::<V4>(
        (p.delay[0] * FS) as usize,
        (p.delay[1] * FS) as usize,
        48_000,
        p.seed,
        &mut d,
    );
    d
}

/// Equal decay times over most bands leave the peak filters there with gains near 0 dB,
/// which in f32 round to the identity filter. Every line of an f32 network must still
/// have a finite loop response, and every band centre 62.5 Hz-8 kHz its target decay
/// within the 5% JND.
#[test]
fn fdn_octave_decay_flat_targets_f32() {
    // Values from a measured response (the forest IR of the ir_fit example) that hit it.
    let rt = [1.2559424f32, 1.2559424, 1.2559424, 1.2559424, 1.2559424, 1.2559424, 1.3190112, 1.0776946, 0.6656976, 0.6656976];
    let p = FdnParams::<f32> {
        delay: [0.03, 0.07],
        depth: 0.0,
        ..FdnParams::room()
    };
    let mut delays = [0usize; 16];
    delay_lengths::<F8>((0.03 * FS) as usize, (0.07 * FS) as usize, 48_000, p.seed, &mut delays);
    let mut net = Fdn::<F8, 2>::with_delays(48_000, &p, &delays);
    net.set_octave_decay(48_000, rt);
    let fc = octave_centers::<f64>();
    for b in 1..=8 {
        let db = net.loop_response_db(48_000, fc[b] as f32);
        for i in 0..16 {
            let d = db[i / 8].extractv(i % 8) as f64;
            assert!(d.is_finite(), "line {i} at {} Hz: {d}", fc[b]);
            let t = -60.0 * delays[i] as f64 / (FS * d);
            assert!((t / rt[b] as f64 - 1.0).abs() < 0.05, "line {i} at {} Hz: {t} s", fc[b]);
        }
    }
    // The modulated preset on the same span: a finite response.
    let p = FdnParams::<f32> {
        delay: [0.03, 0.07],
        ..FdnParams::room()
    };
    let mut net = Fdn::<F8, 2>::new(48_000, &p);
    net.set_octave_decay(48_000, rt);
    let mut owned = OwnedFdn::new(net);
    let energy: f32 = (0..48_000)
        .map(|t| {
            let (l, r) = owned.tick_stereo(if t == 0 { 1.0 } else { 0.0 });
            l * l + r * r
        })
        .sum();
    assert!(energy.is_finite() && energy > 0.0, "modulated response energy {energy}");
}

/// Gains with neighbouring steps up to 7 dB, for the octave equalizer tests.
const EQ_GAINS: [f64; OCTAVE_BANDS] = [3.0, 0.0, -2.0, 4.0, -3.0, 2.0, -4.0, 1.0, -2.0, 0.0];

/// `OctaveEq`, the absorption's two-stage design on plain dB gains:
/// - exact at DC and Nyquist (the shelves set them, the peak filters have unit gain
///   there), to 1e-9 dB.
/// - within 1 dB (about the level JND) of each gain at the centres 62.5 Hz-8 kHz.
/// - per lane: lane `j` of a 4-lane equalizer with gains `(j + 1) / 2` times
///   `EQ_GAINS` matches a 1-lane design with those gains.
/// - its filters realize `response_db`: a steady 1 kHz sine comes out at that gain
///   within 0.01 dB.
#[test]
fn octave_eq_meets_gains() {
    use thermite_audio::reverb::geq::OctaveEq;
    let fc = octave_centers::<f64>();
    let eq = OctaveEq::<V4>::new(48_000, EQ_GAINS);
    for (f, want) in [(0.0, EQ_GAINS[0]), (24_000.0, EQ_GAINS[9])] {
        let got = eq.response_db(48_000, f).extract::<0>();
        assert!((got - want).abs() < 1e-9, "{f} Hz: {got} dB vs {want}");
    }
    let mut worst = 0.0f64;
    for b in 1..=8 {
        worst = worst.max((eq.response_db(48_000, fc[b]).extract::<0>() - EQ_GAINS[b]).abs());
    }
    println!("octave EQ worst centre error 62.5 Hz-8 kHz: {worst:.3} dB");
    assert!(worst < 1.0, "worst centre error {worst} dB");

    let mut lanes = [V4::ZERO; OCTAVE_BANDS];
    for (k, l) in lanes.iter_mut().enumerate() {
        *l = V4::from_slice(&[0.5, 1.0, 1.5, 2.0]) * V4::splat(EQ_GAINS[k]);
    }
    let multi = OctaveEq::<V4>::with_lane_gains(48_000, lanes);
    for j in 0..4 {
        let single = OctaveEq::<V4>::new(48_000, EQ_GAINS.map(|g| g * 0.5 * (j + 1) as f64));
        for (b, &f) in fc.iter().enumerate() {
            let (a, s) = (
                multi.response_db(48_000, f).extractv(j),
                single.response_db(48_000, f).extract::<0>(),
            );
            assert!((a - s).abs() < 1e-9, "lane {j}, band {b}: {a} vs {s}");
        }
    }

    let mut eq = eq;
    let w = std::f64::consts::TAU * 1000.0 / FS;
    let (mut e_in, mut e_out) = (0.0, 0.0);
    for n in 0..96_000 {
        let x = (w * n as f64).sin();
        let y = eq.tick(V4::splat(x)).extract::<0>();
        if n >= 48_000 {
            (e_in, e_out) = (e_in + x * x, e_out + y * y);
        }
    }
    let got = 10.0 * (e_out / e_in).log10();
    let want = eq.response_db(48_000, 1000.0).extract::<0>();
    assert!((got - want).abs() < 0.01, "1 kHz sine: {got} dB vs response {want} dB");
}

/// Worst relative error of each line's decay `-60 m / (fs dB(f))` against `rt` over the
/// band centres from `first` to `last`.
fn worst_decay_error(
    net: &Fdn<V4, 4>,
    delays: &[usize; 16],
    rt: &[f64; OCTAVE_BANDS],
    first: usize,
    last: usize,
) -> f64 {
    let fc = octave_centers::<f64>();
    let mut worst = 0.0f64;
    for b in first..=last {
        let db = net.loop_response_db(48_000, fc[b]);
        for i in 0..16 {
            let t = -60.0 * delays[i] as f64 / (FS * db[i / 4].extractv(i % 4));
            worst = worst.max((t / rt[b] - 1.0).abs());
        }
    }
    worst
}

/// Per line and band centre, the realized decay `-60 m / (fs dB)` from the absorption's
/// magnitude: the two-stage filter puts every band from 62.5 Hz to 8 kHz within the 5%
/// decay-time JND (ISO 3382-1; Prawda et al. 2019 report <= 4.5% up to 8 kHz for this
/// design on a real hall). The three-band shelves alone, fitted the same way (DC,
/// median, Nyquist), miss by much more. DC and Nyquist stay exact in both (shelves fix
/// them, peak filters have unit gain there): checked at 0 Hz and fs/2 to 1e-6.
#[test]
fn fdn_octave_decay_meets_targets() {
    let delays = room_delays();
    let mut p = FdnParams::<f64>::room();
    p.depth = 0.0;
    let mut net = Fdn::<V4, 4>::with_delays(48_000, &p, &delays);
    let fc = octave_centers::<f64>();
    let mut sorted = OCTAVE_RT;
    sorted.sort_by(f64::total_cmp);
    let median = 0.5 * (sorted[4] + sorted[5]);
    net.set_decay(
        48_000,
        [OCTAVE_RT[0], median, OCTAVE_RT[9]],
        [(fc[0] * fc[1]).sqrt(), (fc[8] * fc[9]).sqrt()],
    );
    let shelves = worst_decay_error(&net, &delays, &OCTAVE_RT, 1, 8);
    net.set_octave_decay(48_000, OCTAVE_RT);
    let geq = worst_decay_error(&net, &delays, &OCTAVE_RT, 1, 8);
    let all = worst_decay_error(&net, &delays, &OCTAVE_RT, 0, 9);
    println!("worst decay error 62.5 Hz-8 kHz: shelves {shelves:.4}, two-stage {geq:.4}; all bands {all:.4}");
    assert!(geq < 0.05, "two-stage: {geq}");
    assert!(shelves > 2.0 * geq, "shelves {shelves} vs two-stage {geq}");
    // The same design in f32 lanes (8 x 2 vectors): within the JND too.
    let pf = FdnParams::<f32> {
        depth: 0.0,
        ..FdnParams::room()
    };
    let mut net32 = Fdn::<F8, 2>::with_delays(48_000, &pf, &delays);
    net32.set_octave_decay(48_000, OCTAVE_RT.map(|t| t as f32));
    let mut worst32 = 0.0f64;
    for b in 1..=8 {
        let db = net32.loop_response_db(48_000, fc[b] as f32);
        for i in 0..16 {
            let t = -60.0 * delays[i] as f64 / (FS * db[i / 8].extractv(i % 8) as f64);
            worst32 = worst32.max((t / OCTAVE_RT[b] - 1.0).abs());
        }
    }
    println!("f32 worst decay error 62.5 Hz-8 kHz: {worst32:.4}");
    assert!(worst32 < 0.05, "f32 two-stage: {worst32}");
    for (f, rt) in [(0.0, OCTAVE_RT[0]), (24_000.0, OCTAVE_RT[9])] {
        let db = net.loop_response_db(48_000, f);
        for i in 0..16 {
            let want = -60.0 * delays[i] as f64 / (FS * rt);
            let got = db[i / 4].extractv(i % 4);
            assert!((got / want - 1.0).abs() < 1e-6, "{f} Hz line {i}: {got} vs {want}");
        }
    }
}

/// Stereo impulse response of a network.
fn fdn_impulse(net: Fdn<V4, 4>, len: usize) -> Vec<f64> {
    let mut net = OwnedFdn::new(net);
    (0..len)
        .map(|t| net.tick_stereo(if t == 0 { 1.0 } else { 0.0 }).0)
        .collect()
}

/// Measured octave decays of the two-stage network: each band's T30 (analysis band
/// filters, octave edges) lies between the slowest and fastest realized decays across
/// the band (sampled at its edges and centre from the absorption magnitudes, averaged
/// over lines), with the 5% margin of `fdn_decay_times`, and a flat target reproduces
/// the shelf network sample for sample (its peak filters round to the identity, the
/// shelves see equal gains: 1e-9 of the peak).
#[test]
fn fdn_octave_decay_measured() {
    let delays = room_delays();
    let mut p = FdnParams::<f64>::room();
    p.depth = 0.0;
    let mut net = Fdn::<V4, 4>::with_delays(48_000, &p, &delays);
    net.set_octave_decay(48_000, OCTAVE_RT);
    let decay = |f: f64| -> f64 {
        let db = net.loop_response_db(48_000, f);
        (0..16)
            .map(|i| -60.0 * delays[i] as f64 / (FS * db[i / 4].extractv(i % 4)))
            .sum::<f64>()
            / 16.0
    };
    let fc = octave_centers::<f64>();
    let bounds: Vec<(f64, f64)> = (2..9)
        .map(|b| {
            let t = [decay(fc[b] / 2f64.sqrt()), decay(fc[b]), decay(fc[b] * 2f64.sqrt())];
            (
                t.iter().copied().fold(f64::MAX, f64::min),
                t.iter().copied().fold(0.0, f64::max),
            )
        })
        .collect();
    let h = fdn_impulse(net, 80_000);
    for (b, (min, max)) in (2..9).zip(bounds) {
        let got = band_t30(&h, FS, fc[b] / 2f64.sqrt(), fc[b] * 2f64.sqrt()).expect("band decays 35 dB");
        println!(
            "{} Hz: T30 {got:.3}, target {}, realized {min:.3}..{max:.3}",
            fc[b], OCTAVE_RT[b]
        );
        assert!(
            got >= 0.95 * min && got <= 1.05 * max,
            "{} Hz: T30 {got}, realized {min}..{max}",
            fc[b]
        );
    }

    let mut shelves = Fdn::<V4, 4>::with_delays(48_000, &p, &delays);
    shelves.set_decay(48_000, [0.8; 3], p.xover);
    let mut flat = Fdn::<V4, 4>::with_delays(48_000, &p, &delays);
    flat.set_octave_decay(48_000, [0.8; OCTAVE_BANDS]);
    let (a, b) = (fdn_impulse(shelves, 48_000), fdn_impulse(flat, 48_000));
    let peak = a.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let diff = a.iter().zip(&b).fold(0.0f64, |m, (x, y)| m.max((x - y).abs()));
    assert!(diff <= 1e-9 * peak, "flat octave target differs by {diff}");
}

// ---- feedforward diffuser ----

/// The diffuser is orthogonal: one impulse puts exactly its energy (`sum b_i^2 = 1`) into
/// lossless lines when the diffuser's echoes all land before the shortest line first
/// returns (stages of 0.5, 1 and 2 ms: at most 168 samples, lines from 293), so nothing
/// feeds back while it is still injecting. Held energy 1 to 1e-12.
#[test]
fn fdn_diffuser_keeps_energy() {
    let delays = [
        293, 311, 337, 359, 397, 421, 449, 479, 503, 523, 557, 571, 601, 631, 653, 677,
    ];
    let mut params = FdnParams::<f64>::short();
    params.rt = [f64::INFINITY; 3];
    params.diffusion = 3;
    params.diffusion_time = 0.002;
    let mut net = OwnedFdn::new(Fdn::<V4, 4>::with_delays(48_000, &params, &delays));
    let lines: Vec<[f64; 16]> = (0..3000)
        .map(|t| {
            let a = net.tick(if t == 0 { 1.0 } else { 0.0 });
            std::array::from_fn(|i| a[i / 4].extractv(i % 4))
        })
        .collect();
    let held: f64 = (0..16)
        .map(|i| (1000..1000 + delays[i]).map(|u| lines[u][i].powi(2)).sum::<f64>())
        .sum();
    assert!((held - 1.0).abs() < 1e-12, "held energy {held}");
}

/// Echo density (Abel and Huang, 20 ms windows) of the room network's impulse response
/// with and without three diffuser stages (5, 10 and 20 ms): without, the first pass is
/// 16 echoes in 15-40 ms. With, it is 16^4 echoes spread over the same span plus 35 ms,
/// so the normalized density reaches the Gaussian level (0.9 here) much earlier. The
/// loop is unchanged, so T30 stays at the 0.8 s target (5%) either way.
#[test]
fn fdn_diffuser_densifies_early() {
    let mut p = FdnParams::<f64>::room();
    p.rt = [0.8; 3];
    p.depth = 0.0;
    let mut times = [0.0; 2];
    for (s, stages) in [0usize, 3].into_iter().enumerate() {
        p.diffusion = stages;
        let h = fdn_impulse(Fdn::<V4, 4>::new(48_000, &p), 96_000);
        let t = t30(&h, FS).expect("decays 35 dB");
        assert!((t / 0.8 - 1.0).abs() < 0.05, "{stages} stages: T30 {t}");
        let ned = echo_density(&h[..24_000], FS, 0.02);
        times[s] = ned.iter().position(|&v| v >= 0.9).expect("reaches 0.9") as f64 / FS;
        println!("{stages} stages: T30 {t:.3}, density 0.9 at {:.1} ms", 1e3 * times[s]);
    }
    assert!(
        times[1] < 0.5 * times[0],
        "diffused {} s vs plain {} s",
        times[1],
        times[0]
    );
}

// ---- stereo coherence ----

use thermite_audio::reverb::coherence::{CoherenceDesign, CoherenceMix, diffuse_coherence};

type V2 = thermite::backend::scalar::f64x2;

/// A coherence target: the free-field diffuse model `sin(kd) / (kd)` at `d = 0.3` m
/// (falls to 0 at `c / 2d` = 572 Hz, then rings around 0), sampled every third octave.
fn sphere_target() -> Vec<(f64, f64)> {
    (0..31)
        .map(|k| 20.0 * 2f64.powf(k as f64 / 3.0))
        .map(|f| (f, diffuse_coherence(f, 0.3, 343.0)))
        .collect()
}

/// One first-order allpass chain `(a + z^-1) / (1 + a z^-1)`, transcribed from the
/// difference equation `y = a x + x[n-1] - a y[n-1]` (direct form I).
fn allpass_chain(a: &[f64], x: &[f64]) -> Vec<f64> {
    let mut y = x.to_vec();
    for &c in a {
        let (mut x1, mut y1) = (0.0, 0.0);
        for v in &mut y {
            let out = c * *v + x1 - c * y1;
            (x1, y1) = (*v, out);
            *v = out;
        }
    }
    y
}

/// Complex response of a chain at `w`: the product of `(a + e^-jw) / (1 + a e^-jw)`.
fn chain_phase(a: &[f64], w: f64) -> f64 {
    a.iter()
        .map(|&c| (-w.sin()).atan2(c + w.cos()) - (-c * w.sin()).atan2(1.0 + c * w.cos()))
        .sum()
}

/// The mix against its definition: `L = (P u + Q w) / 2`, `R = (P w + Q u) / 2` with `u =
/// r1 + r2`, `w = r1 - r2` and `P`, `Q` the direct-form-I chains above. Branches in one
/// vector (f64x4) and over two (f64x2). Six sections of 50 sample-adds deep at most: 1e-12.
#[test]
fn coherence_mix_matches_transcription() {
    let design = CoherenceDesign::<f64>::fit(48_000, &sphere_target(), 6);
    let (p, q) = (&design.p[..6], &design.q[..6]);
    let mut rng = Rng(51);
    let r1: Vec<f64> = (0..3000).map(|_| rng.normal()).collect();
    let r2: Vec<f64> = (0..3000).map(|_| rng.normal()).collect();
    let u: Vec<f64> = r1.iter().zip(&r2).map(|(a, b)| a + b).collect();
    let w: Vec<f64> = r1.iter().zip(&r2).map(|(a, b)| a - b).collect();
    let (pu, qw, pw, qu) = (
        allpass_chain(p, &u),
        allpass_chain(q, &w),
        allpass_chain(p, &w),
        allpass_chain(q, &u),
    );
    let mut m4 = CoherenceMix::<V4>::new(&design);
    let mut m2 = CoherenceMix::<V2>::new(&design);
    for t in 0..r1.len() {
        let want = (0.5 * (pu[t] + qw[t]), 0.5 * (pw[t] + qu[t]));
        for got in [m4.tick(r1[t], r2[t]), m2.tick(r1[t], r2[t])] {
            assert!(
                (got.0 - want.0).abs() < 1e-12 && (got.1 - want.1).abs() < 1e-12,
                "t {t}: {got:?} vs {want:?}"
            );
        }
    }
}

/// The fitted mix keeps power and follows the target:
/// - `|A|^2 + |B|^2 = 1` at every frequency, so by Parseval an impulse on `r1` plus one
///   on `r2` put total energy `2 (|A|^2 + |B|^2) = 2` into L and R (the allpass tails
///   die well inside 2^15 samples: 1e-9).
/// - The realized coherence `cos(theta_P - theta_Q)` (phases from the complex section
///   responses, not the design's formula) matches the design's report to 1e-9, and the
///   target within the interaural-coherence JNDs (Gabriel and Colburn, JASA 69(5), 1981)
///   scaled to a reverb tail: 0.05 where the target is above 0.9 (JND there 0.002-0.04
///   for a single source, and tails are judged less finely), 0.2 elsewhere (JND near 0 ~0.3).
///   First-order sections change phase over about a decade, so they smooth the
///   model's ripples above its first zero (the -0.22 lobe at `kd = 4.49`) rather than
///   follow them: that is where the error peaks.
/// - Two independent white noises through the mix: per octave band the measured
///   zero-lag coherence matches the band average of the realized coherence (white input:
///   cross-spectrum `c(f)`, weighted by the analysis band filters' power, warped
///   fourth-order Butterworth edges) within 4 standard deviations of the estimate,
///   `(1 - c^2) / sqrt(B T)` for bandwidth B over T seconds.
#[test]
fn coherence_mix_follows_target() {
    let target = sphere_target();
    let fs = 48_000u32;
    let design = CoherenceDesign::<f64>::fit(fs, &target, 6);
    let n = design.sections;
    let (p, q) = (&design.p[..n], &design.q[..n]);
    println!("max fit error {:.4}, p {p:?}, q {q:?}", design.max_error);

    let mut mix = CoherenceMix::<V4>::new(&design);
    let mut e = 0.0;
    for (a, b) in [(1.0, 0.0), (0.0, 1.0)] {
        mix.reset();
        for t in 0..1 << 15 {
            let (l, r) = if t == 0 { mix.tick(a, b) } else { mix.tick(0.0, 0.0) };
            e += l * l + r * r;
        }
    }
    assert!((e - 2.0).abs() < 1e-9, "energy {e}");

    let interp = |f: f64| -> f64 {
        let j = target
            .iter()
            .position(|&(g, _)| g > f)
            .unwrap_or(target.len() - 1)
            .max(1);
        let ((f0, c0), (f1, c1)) = (target[j - 1], target[j]);
        c0 + (c1 - c0) * ((f / f0).ln() / (f1 / f0).ln()).clamp(0.0, 1.0)
    };
    let mut worst = 0.0f64;
    for k in 0..200 {
        let f = 40.0 * (16_000.0f64 / 40.0).powf(k as f64 / 199.0);
        let wv = std::f64::consts::TAU * f / FS;
        let c = (chain_phase(p, wv) - chain_phase(q, wv)).cos();
        assert!(
            (c - design.coherence(fs, f)).abs() < 1e-9,
            "{f} Hz: {c} vs the design's {}",
            design.coherence(fs, f)
        );
        let want = interp(f);
        worst = worst.max((c - want).abs());
        let tol = if want > 0.9 { 0.05 } else { 0.2 };
        assert!((c - want).abs() <= tol, "{f:.0} Hz: coherence {c:.3}, target {want:.3}");
    }
    println!("worst |c - target| 40 Hz-16 kHz: {worst:.4}");

    let len = 1 << 19;
    let mut rng = Rng(53);
    let (mut l, mut r) = (Vec::with_capacity(len), Vec::with_capacity(len));
    mix.reset();
    for _ in 0..len {
        let (a, b) = mix.tick(rng.normal(), rng.normal());
        l.push(a);
        r.push(b);
    }
    let butter = |x: f64| x.powi(4) / (1.0 + x.powi(4));
    for centre in [125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0] {
        let (lo, hi) = (centre / 2f64.sqrt(), centre * 2f64.sqrt());
        let (bl, br) = (band(&l, FS, lo, hi), band(&r, FS, lo, hi));
        let skip = 4800;
        let (bl, br) = (&bl[skip..], &br[skip..]);
        let got = bl.iter().zip(br).map(|(a, b)| a * b).sum::<f64>() / (energy(bl) * energy(br)).sqrt();
        let warp = |f: f64| (std::f64::consts::PI * f / FS).tan();
        let (mut num, mut den) = (0.0, 0.0);
        for k in 1..20_000 {
            let f = k as f64 * 1.2;
            let (xh, xl) = (warp(f) / warp(lo), warp(hi) / warp(f));
            let wgt = (butter(xh) * butter(xl)).powi(2);
            num += wgt * design.coherence(fs, f);
            den += wgt;
        }
        let want = num / den;
        let sigma = (1.0 - want * want) / ((hi - lo) * (len - skip) as f64 / FS).sqrt();
        println!("{centre} Hz: coherence {got:.4}, expected {want:.4} (sigma {sigma:.4})");
        assert!(
            (got - want).abs() <= 4.0 * sigma.max(1e-3),
            "{centre} Hz: {got} vs {want}"
        );
    }
}

/// Zero-lag normalized correlation of `a` and `b` within `lo...hi` Hz, after `skip`
/// samples of band-filter settling.
fn band_coherence(a: &[f64], b: &[f64], lo: f64, hi: f64, skip: usize) -> f64 {
    let (x, y) = (band(a, FS, lo, hi), band(b, FS, lo, hi));
    let (x, y) = (&x[skip..], &y[skip..]);
    x.iter().zip(y).map(|(p, q)| p * q).sum::<f64>() / (energy(x) * energy(y)).sqrt()
}

/// The room network driven by white noise, plain and through the coherence mix. Plain,
/// the two Hadamard rows are near-uncorrelated in every octave. Mixed, each octave's
/// coherence is the band average of the design's (as in `coherence_mix_follows_target`)
/// up to the estimate's 4 sigma plus the rows' own measured correlation (the mix turns
/// a residual row correlation into at most that much extra cross-spectrum). Each
/// output's power is the rows' mean power (5%: the rows' powers differ by a few percent
/// over 5 s).
#[test]
fn fdn_stereo_coherence_end_to_end() {
    let fs = 48_000u32;
    let design = CoherenceDesign::<f64>::fit(fs, &sphere_target(), 6);
    let len = 1 << 18;
    let mut rng = Rng(57);
    let input: Vec<f64> = (0..len).map(|_| rng.normal()).collect();
    let mut p = FdnParams::<f64>::room();
    p.rt = [1.0; 3];
    let mut plain = vec![0.0; 2 * len];
    OwnedFdn::new(Fdn::<V4, 4>::new(fs, &p)).process_stereo(&input, &mut plain);
    let mut mixed = vec![0.0; 2 * len];
    let mut mix = CoherenceMix::<V4>::new(&design);
    OwnedFdn::new(Fdn::<V4, 4>::new(fs, &p)).process_stereo_coherent(&mut mix, &input, &mut mixed);
    let ch = |v: &[f64], c: usize| -> Vec<f64> { v.iter().skip(c).step_by(2).copied().collect() };
    let (pl, pr, ml, mr) = (ch(&plain, 0), ch(&plain, 1), ch(&mixed, 0), ch(&mixed, 1));
    let skip = 24_000;
    let rows = 0.5 * (energy(&pl[skip..]) + energy(&pr[skip..]));
    for e in [energy(&ml[skip..]), energy(&mr[skip..])] {
        assert!((e / rows - 1.0).abs() < 0.05, "output power {e} vs rows {rows}");
    }
    let butter = |x: f64| x.powi(4) / (1.0 + x.powi(4));
    let warp = |f: f64| (std::f64::consts::PI * f / FS).tan();
    for centre in [125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0] {
        let (lo, hi) = (centre / 2f64.sqrt(), centre * 2f64.sqrt());
        let before = band_coherence(&pl, &pr, lo, hi, skip);
        let after = band_coherence(&ml, &mr, lo, hi, skip);
        let (mut num, mut den) = (0.0, 0.0);
        for k in 1..20_000 {
            let f = k as f64 * 1.2;
            let wgt = (butter(warp(f) / warp(lo)) * butter(warp(hi) / warp(f))).powi(2);
            num += wgt * design.coherence(fs, f);
            den += wgt;
        }
        let want = num / den;
        let sigma = (1.0 - want * want) / ((hi - lo) * (len - skip) as f64 / FS).sqrt();
        println!("{centre} Hz: plain {before:+.3}, mixed {after:+.3}, expected {want:+.3}");
        assert!(
            (after - want).abs() <= 4.0 * sigma + before.abs(),
            "{centre} Hz: {after} vs {want} (plain {before})"
        );
    }
}

// ---- sparse FIR, velvet noise, early reflections ----

use thermite_dsp::conv::{SparseFir, Tap};
use thermite_audio::reverb::early::{encode_taps, moorer_taps, random_directions, scatter_taps};
use thermite_audio::reverb::velvet::band::{BandSplit, BandVelvet, band_velvet};
use thermite_audio::reverb::velvet::dark::{DarkVelvet, split_by_width};
use thermite_audio::reverb::velvet::fvn::{Fvn, fit};
use thermite_audio::reverb::velvet::ivn::{Ivn, IvnParams, ivn_taps};
use thermite_audio::reverb::velvet::{dark_velvet, pulse_count, velvet};

/// Impulse response of a mono-in block node, `len` samples of each output.
fn block_impulse<V: GenericVector, A: BlockSliceNode<V>>(node: &mut A, len: usize) -> Vec<Vec<V::Element>> {
    let (b, c) = (node.block(), node.outputs());
    let mut buf = vec![V::Element::ZERO; node.buffer_len()];
    let blocks = len.div_ceil(b);
    let mut x = vec![V::Element::ZERO; blocks * b];
    x[0] = V::Element::ONE;
    let y = run_blocks(node, &mut buf, &x);
    (0..c).map(|ch| (0..len).map(|t| y[t * c + ch]).collect()).collect()
}

/// Velvet structure: one pulse per cell (integer grid 20: exactly `floor(len / 20)`
/// pulses, pulse `m` in `[20 m, 20 m + 19]`. Extended form, `delta = 1/4`: in `[20 m, 20
/// m + 4]`), gains `+-sqrt(td)`, signs balanced within 4 sigma of a fair coin. Fractional
/// grid (48000 / 2205): pulse `m` within `[m td - 1/2, (m + 1) td - 1/2]`, strictly
/// increasing.
#[test]
fn velvet_structure() {
    let len = 48_000;
    let mut taps = vec![Tap { delay: 0, gain: 0.0 }; 3000];
    let n = velvet(20.0f64, len, 1.0, 7, &mut taps);
    assert_eq!(n, 2400);
    assert_eq!(pulse_count(20.0f64, len), 2400);
    let positive = taps[..n].iter().filter(|t| t.gain > 0.0).count() as f64;
    assert!(
        (2.0 * positive - n as f64).abs() <= 4.0 * (n as f64).sqrt(),
        "signs {positive} of {n}"
    );
    for (m, t) in taps[..n].iter().enumerate() {
        let k = t.delay as usize;
        assert!(k >= 20 * m && k <= 20 * m + 19, "pulse {m} at {k}");
        assert!((t.gain.abs() - 20f64.sqrt()).abs() < 1e-12);
    }
    let n = velvet(20.0f64, len, 0.25, 8, &mut taps);
    for (m, t) in taps[..n].iter().enumerate() {
        let k = t.delay as usize;
        assert!(k >= 20 * m && k <= 20 * m + 4, "extended pulse {m} at {k}");
    }
    let td = 48_000.0 / 2205.0;
    let n = velvet(td, len, 1.0, 9, &mut taps);
    for (m, t) in taps[..n].iter().enumerate() {
        let k = t.delay as f64;
        assert!(
            k >= m as f64 * td - 0.5 - 1e-9 && k <= (m + 1) as f64 * td - 0.5 + 1e-9,
            "fractional pulse {m} at {k}"
        );
        if m > 0 {
            assert!(taps[m - 1].delay < t.delay, "pulses collide at {m}");
        }
    }
}

/// Dark velvet: each rectangle `[k, k + w)` lies inside its cell `[20 m, 20 m + 20)`,
/// with `g^2 w = 20` (velvet's energy per cell). The node equals dense convolution with
/// the expanded rectangles (f64, each output a sum of at most `sum w` products).
#[test]
fn dark_velvet_structure_and_convolution() {
    let widths = [1u32, 3, 7, 15];
    let mut pairs = vec![(0usize, Tap { delay: 0, gain: 0.0f64 }); 400];
    let n = dark_velvet(20.0f64, 8000, &widths, 3, &mut pairs);
    assert_eq!(n, 400);
    for (m, &(j, t)) in pairs[..n].iter().enumerate() {
        let (k, w) = (t.delay as usize, widths[j] as usize);
        assert!(k >= 20 * m && k + w <= 20 * m + 20, "rectangle {m} at {k}, width {w}");
        assert!((t.gain * t.gain * w as f64 - 20.0).abs() < 1e-9);
    }
    let lists = split_by_width::<f64, 4>(&pairs[..n]);
    let mut node = DarkVelvet::new(widths, SparseFir::<V4, _, 4, 1>::new([lists], 64));
    let mut rng = Rng(61);
    let x: Vec<f64> = (0..64 * 200).map(|_| rng.normal()).collect();
    let mut buf = vec![0.0; node.buffer_len()];
    let y = run_blocks(&mut node, &mut buf, &x);
    let mut h = vec![0.0f64; 8100];
    for &(j, t) in &pairs[..n] {
        for i in 0..widths[j] as usize {
            h[t.delay as usize + i] += t.gain;
        }
    }
    let (want, scale) = (convolve(&h, &x), convolve_abs(&h, &x));
    for t in 0..x.len() {
        assert!(
            (y[t] - want[t]).abs() <= 1e-12 * scale[t].max(1.0),
            "sample {t}: {} vs {}",
            y[t],
            want[t]
        );
    }
}

/// The band split's lanes against Butterworth theory, from each lane's impulse response
/// (1 s, the IIR tails long gone) at many frequencies: complementary bands sum to unit
/// power. The Butterworth split's low band is `1 / (1 + (w / wc)^8)` with prewarped `w`.
#[test]
fn band_split_responses() {
    let dft_power = |h: &[f64], f: f64| -> f64 {
        let (mut re, mut im) = (0.0, 0.0);
        for (n, v) in h.iter().enumerate() {
            let a = std::f64::consts::TAU * f * n as f64 / FS;
            re += v * a.cos();
            im -= v * a.sin();
        }
        re * re + im * im
    };
    for crossover in [Crossover::Complementary, Crossover::Butterworth] {
        let mut split = BandSplit::<V4>::new(48_000, [500.0, 4000.0], crossover);
        let lanes: Vec<V4> = (0..48_000)
            .map(|t| split.tick(if t == 0 { 1.0 } else { 0.0 }))
            .collect();
        let band = |j: usize| -> Vec<f64> { lanes.iter().map(|v| v.extractv(j)).collect() };
        let (lo, mid, hi) = (band(0), band(1), band(2));
        for f in [50.0, 200.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0, 16_000.0] {
            if crossover == Crossover::Complementary {
                let total = dft_power(&lo, f) + dft_power(&mid, f) + dft_power(&hi, f);
                assert!((total - 1.0).abs() < 1e-6, "{f} Hz: band powers sum to {total}");
            } else {
                let w = (std::f64::consts::PI * f / FS).tan() / (std::f64::consts::PI * 500.0 / FS).tan();
                let want = 1.0 / (1.0 + w.powi(8));
                let got = dft_power(&lo, f);
                assert!((got - want).abs() < 1e-6, "{f} Hz: low band {got} vs {want}");
            }
        }
    }
}

/// Band velvet with equal band decays and the complementary split is white velvet noise
/// under one exponential: T30 = rt (5%, averaged over two channels, as for the noise IR).
#[test]
fn band_velvet_decay() {
    let mut ir = NoiseIr::<f64>::three_band(48_000);
    ir.rt = [0.3; 3];
    ir.crossover = Crossover::Complementary;
    let len = 48_000;
    let mut lists: Vec<Vec<Tap<f64>>> = Vec::new();
    for c in 0..2 {
        let mut bands: [Vec<Tap<f64>>; 3] = std::array::from_fn(|_| vec![Tap { delay: 0, gain: 0.0 }; 2400]);
        let [a, b, d] = &mut bands;
        let counts = band_velvet::<V4>(&ir, 2400.0, len, c, [a, b, d]);
        for (list, n) in bands.iter_mut().zip(counts) {
            list.truncate(n);
        }
        lists.extend(bands);
    }
    let taps: [[Vec<Tap<f64>>; 3]; 2] = std::array::from_fn(|c| std::array::from_fn(|b| lists[3 * c + b].clone()));
    let mut node = BandVelvet::new(
        BandSplit::new(48_000, ir.xover, ir.crossover),
        SparseFir::<V4, _, 3, 2>::new(taps, 64),
    );
    let h = block_impulse(&mut node, len);
    let mean = h.iter().map(|c| t30(c, FS).expect("decays 35 dB")).sum::<f64>() / 2.0;
    assert!((mean / 0.3 - 1.0).abs() < 0.05, "T30 {mean}");
}

/// IVN with equal band decays: each loop is a pure gain `g_i = 10^(-3 L_i / (fs rt))`,
/// so the left output is `sum_i sum_p g_i^p u_i[n - p L_i]` with `u_i` branch `i`'s
/// pulse list (f64 reference built from the same lists), and its T30 is rt (5%).
#[test]
fn ivn_matches_construction() {
    let params = IvnParams::<f64>::new([0.8; 3]);
    let mut lists: [Vec<Tap<f64>>; 8] =
        std::array::from_fn(|j| vec![Tap { delay: 0, gain: 0.0 }; params.primes[j % 4] as usize]);
    {
        let [a, b, c, d, e, f, g, h] = &mut lists;
        let counts = ivn_taps::<V4>(&params, 48_000, [a, b, c, d, e, f, g, h]);
        for (list, n) in lists.iter_mut().zip(counts) {
            list.truncate(n);
        }
    }
    let len = 96_000;
    let mut want = vec![0.0f64; len];
    for i in 0..4 {
        let l = params.primes[i] as usize * 4 * 20;
        let g = 10f64.powf(-3.0 * l as f64 / (FS * 0.8));
        for t in &lists[i] {
            let (mut at, mut gain) = (t.delay as usize, t.gain);
            while at < len {
                want[at] += gain;
                at += l;
                gain *= g;
            }
        }
    }
    let mut ivn = Ivn::new(
        &params,
        48_000,
        SparseFir::<V4, _, 1, 8>::new(lists.clone().map(|l| [l]), 64),
    );
    let h = block_impulse(&mut ivn, len);
    let peak = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    for t in 0..len {
        assert!(
            (h[0][t] - want[t]).abs() <= 1e-9 * peak,
            "sample {t}: {} vs {}",
            h[0][t],
            want[t]
        );
    }
    let got = t30(&h[0], FS).expect("decays");
    assert!((got / 0.8 - 1.0).abs() < 0.05, "IVN T30 {got}");
}

/// FVN fitted to a noise IR (0.5 s, all bands): the allpasses keep energy, and each
/// segment matches its target segment's energy, so the decay follows the target's T30
/// (10%: segment gains are piecewise constant and the allpasses smear ~35 ms) and the
/// total energy the target's (20%: coloration tails run past their segments).
#[test]
fn fvn_follows_its_target() {
    let mut ir = NoiseIr::<f64>::three_band(48_000);
    ir.rt = [0.5; 3];
    ir.crossover = Crossover::Complementary;
    let len = ir.len_to(70.0);
    let mut target = vec![0.0; len];
    thermite_audio::reverb::ir::render::<V4>(&ir, &mut target, 1);
    let design = fit::<f64, 8, 10>(&target, 48_000, 480, [2000.0, 500.0], 5);
    let mut fvn = Fvn::<V4, _, 8, 10>::new(
        48_000,
        SparseFir::new([0, 1, 2, 3, 4, 5, 6, 7].map(|s| [design.taps[s].clone()]), 64),
        &design.coefs,
        &design.gains,
    );
    let h = &block_impulse(&mut fvn, len + 4800)[0];
    let (want, got) = (
        t30(&target, FS).expect("target decays"),
        t30(h, FS).expect("FVN decays"),
    );
    assert!((got / want - 1.0).abs() < 0.10, "T30 {got} vs target {want}");
    let ratio = energy(h) / energy(&target);
    assert!((ratio - 1.0).abs() < 0.20, "energy ratio {ratio}");
}

/// Scatter taps: at most 24, delays in 3 ... 80 ms (rounded), strictly increasing after
/// merging, unit energy per channel. Moorer's Table 3 at 48 kHz (`round(t fs)`): 18 taps
/// without the direct sound.
#[test]
fn early_tap_sets() {
    let (mut l, mut r) = (
        vec![Tap { delay: 0, gain: 0.0f64 }; 24],
        vec![Tap { delay: 0, gain: 0.0f64 }; 24],
    );
    let n = scatter_taps::<V4>(48_000, 24, 11, &mut l, &mut r);
    assert!(n <= 24 && n > 20);
    for k in 0..n {
        assert!(l[k].delay >= 144 && l[k].delay <= 3840, "delay {}", l[k].delay);
        assert_eq!(l[k].delay, r[k].delay);
        if k > 0 {
            assert!(l[k - 1].delay < l[k].delay);
        }
    }
    for side in [&l[..n], &r[..n]] {
        let e: f64 = side.iter().map(|t| t.gain * t.gain).sum();
        assert!((e - 1.0).abs() < 1e-12, "energy {e}");
    }
    let mut m = vec![Tap { delay: 0, gain: 0.0f64 }; 19];
    assert_eq!(moorer_taps(48_000, false, &mut m), 18);
    let delays = [
        206, 1032, 1080, 1286, 1296, 1430, 2198, 2328, 2746, 2818, 2856, 2938, 3394, 3398, 3485, 3557, 3614, 3826,
    ];
    let gains = [
        0.841, 0.504, 0.491, 0.379, 0.380, 0.346, 0.289, 0.272, 0.192, 0.193, 0.217, 0.181, 0.180, 0.181, 0.176, 0.142,
        0.167, 0.134,
    ];
    for k in 0..18 {
        assert_eq!(m[k].delay, delays[k]);
        assert!((m[k].gain - gains[k]).abs() < 1e-12);
    }
    assert_eq!(moorer_taps(48_000, true, &mut m), 19);
    assert_eq!((m[0].delay, m[0].gain), (0, 1.0));
}

/// Ambisonic taps: unit directions (within the elevation limit), and first-order SN3D
/// gains `W = 1, Y = y, Z = z, X = x` times the tap gain (ACN 0..3).
#[test]
fn encoded_taps() {
    let mut dirs = [[0.0f64; 3]; 10];
    random_directions::<V4>(13, 0.5, &mut dirs);
    for d in &dirs {
        assert!((d[0] * d[0] + d[1] * d[1] + d[2] * d[2] - 1.0).abs() < 1e-12 && d[2].abs() <= 0.5);
    }
    let taps: Vec<Tap<f64>> = (0..10)
        .map(|k| Tap {
            delay: 100 + 10 * k,
            gain: 0.5 + k as f64 / 20.0,
        })
        .collect();
    let mut out = vec![Tap { delay: 0, gain: 0.0 }; 16 * 10];
    encode_taps::<V4, 3, 16>(&taps, &dirs, &mut out);
    for k in 0..10 {
        let (g, d) = (taps[k].gain, dirs[k]);
        let want = [g, g * d[1], g * d[2], g * d[0]];
        for c in 0..4 {
            let t = out[c * 10 + k];
            assert_eq!(t.delay, taps[k].delay);
            assert!(
                (t.gain - want[c]).abs() < 1e-12,
                "tap {k} channel {c}: {} vs {}",
                t.gain,
                want[c]
            );
        }
    }
}

/// fundsp's `Delay` (`delay.rs:105-124`): `n + 1` slots, write, advance, read, so the
/// output is the input `n` samples ago.
struct FDelay {
    buf: Vec<f64>,
    i: usize,
}

impl FDelay {
    fn new(n: usize) -> Self {
        Self {
            buf: vec![0.0; n + 1],
            i: 0,
        }
    }
    fn tick(&mut self, x: f64) -> f64 {
        self.buf[self.i] = x;
        self.i = (self.i + 1) % self.buf.len();
        self.buf[self.i]
    }
}

/// fundsp's `AllNest` (`delay.rs:350-358`) around an `FDelay`.
struct FAllNest {
    eta: f64,
    z: f64,
    d: FDelay,
}

impl FAllNest {
    fn new(eta: f64, n: usize) -> Self {
        Self {
            eta,
            z: 0.0,
            d: FDelay::new(n),
        }
    }
    fn tick(&mut self, x: f64) -> f64 {
        let v = x - self.eta * self.z;
        let y = self.eta * v + self.z;
        self.z = self.d.tick(v);
        y
    }
}

/// `AllpassLoop` against fundsp's `Reverb::tick` (`reverb.rs:249-274`, constructor
/// `:162-211`) transcribed in f64 at 44.1 kHz (where fundsp's delays are exactly its
/// sample counts), with a one-pole lowpass `y = (1 - c) x + c y` as the loop filter
/// and a different input per lane. 120k samples pass the loop (about 55k samples
/// round trip) twice. Only association and FMA rounding differ, so 1e-12 of the peak.
#[test]
fn allpass_loop_matches_fundsp() {
    use thermite_dsp::filter::{FirstOrder, FirstOrderCoefs};
    use thermite_audio::reverb::allpass_loop::*;
    let (time, diffusion, c) = (2.0, 0.5, 0.4);
    let coeff = 0.5 * (1.0 - diffusion) + 0.9 * diffusion;
    let a = 10f64.powf(-3.0 * 0.035 / time);
    let filter = FirstOrder::new(FirstOrderCoefs::<V4>::lowpole_coeff_v(V4::splat(c)));
    let mut rev = thermite_audio::reverb::allpass_loop::OwnedAllpassLoop::new(AllpassLoop::new(
        44_100,
        V4::splat(time),
        V4::splat(diffusion),
        filter,
    ));
    assert!((rev.reverb.loop_gain().extract::<0>() - a).abs() < 1e-15);

    struct Block {
        ap0: Vec<FAllNest>,
        ap1: Vec<FAllNest>,
        f: [f64; 2],
        delay: FDelay,
    }
    let mut refs: Vec<(Vec<FAllNest>, Vec<Block>, f64)> = (0..4)
        .map(|_| {
            let pre = ALLPASS_LOOP_PRE.iter().map(|&d| FAllNest::new(coeff, d - 1)).collect();
            let blocks = (0..8)
                .map(|i| Block {
                    ap0: (0..4)
                        .map(|j| FAllNest::new(coeff, ALLPASS_LOOP_LEFT[i + j * 8] - 1))
                        .collect(),
                    ap1: (0..4)
                        .map(|j| FAllNest::new(coeff, ALLPASS_LOOP_RIGHT[i + j * 8] - 1))
                        .collect(),
                    f: [0.0; 2],
                    delay: FDelay::new(ALLPASS_LOOP_BLOCKS[7 - i]),
                })
                .collect();
            (pre, blocks, 0.0)
        })
        .collect();
    let mut rng = Rng(77);
    let mut peak = 0.0f64;
    for n in 0..120_000 {
        let burst = n < 2000;
        let x: [[f64; 2]; 4] = core::array::from_fn(|_| if burst { [rng.normal(), rng.normal()] } else { [0.0; 2] });
        let l = V4::from_slice(&x.map(|v| v[0]));
        let r = V4::from_slice(&x.map(|v| v[1]));
        let (yl, yr) = rev.tick(l, r);
        for lane in 0..4 {
            let (pre, blocks, feedback) = &mut refs[lane];
            let i0 = pre[0].tick(x[lane][0] * 0.5);
            let i0 = pre[1].tick(i0);
            let i1 = pre[2].tick(x[lane][1] * 0.5);
            let i1 = pre[3].tick(i1);
            let (mut v, mut o0, mut o1) = (*feedback, 0.0, 0.0);
            for b in blocks.iter_mut() {
                v = b.delay.tick(v);
                v = b.ap0[0].tick(a * v + i0);
                for k in 1..4 {
                    v = b.ap0[k].tick(v);
                }
                b.f[0] = (1.0 - c) * v + c * b.f[0];
                v = b.f[0];
                o0 = v;
                v = b.ap1[0].tick(a * v + i1);
                for k in 1..4 {
                    v = b.ap1[k].tick(v);
                }
                b.f[1] = (1.0 - c) * v + c * b.f[1];
                v = b.f[1];
                o1 = v;
            }
            *feedback = v;
            peak = peak.max(o0.abs()).max(o1.abs());
            let tol = 1e-12 * peak.max(1.0);
            assert!(
                (yl.extractv(lane) - o0).abs() < tol && (yr.extractv(lane) - o1).abs() < tol,
                "n {n} lane {lane}: ({}, {}) vs ({o0}, {o1})",
                yl.extractv(lane),
                yr.extractv(lane)
            );
        }
    }
}

/// fundsp's `FrameHadamard` (`feedback.rs:35-57`): Sylvester butterflies, then `1 / sqrt(N)`.
fn fundsp_hadamard(x: &mut [f64]) {
    let n = x.len();
    let mut h = 1;
    while h < n {
        let mut i = 0;
        while i < n {
            for j in i..i + h {
                let (a, b) = (x[j], x[j + h]);
                x[j] = a + b;
                x[j + h] = a - b;
            }
            i += 2 * h;
        }
        h *= 2;
    }
    let s = 1.0 / (n as f64).sqrt();
    x.iter_mut().for_each(|v| *v *= s);
}

/// fundsp's S-curve panning `sumf(|x| pan(lerp(-1, 1, smooth9(x))))` (`prelude.rs:1603-1622`,
/// `math.rs:431-437`, `pan.rs:14-17`): line `k` of `n` at `x = k / (n - 1)`.
fn s_curve(n: usize) -> Vec<(f64, f64)> {
    (0..n)
        .map(|k| {
            let x = k as f64 / (n - 1) as f64;
            let x2 = x * x;
            let s = ((((70.0 * x - 315.0) * x + 540.0) * x - 420.0) * x + 126.0) * x2 * x2 * x;
            // lerp(-1, 1, s) in fundsp's form `a (1 - t) + b t`.
            let p = -(1.0 - s) + s;
            let angle = (p.clamp(-1.0, 1.0) + 1.0) * (std::f64::consts::PI * 0.25);
            (angle.cos(), angle.sin())
        })
        .collect()
}

/// fundsp's `fdn` of `delay(d) >> fir(w)` lines (`prelude.rs:1336-1344`, `fir.rs:57-69`,
/// `feedback.rs:130-134`) in f64: `y = line(x + fb)`, `fb = H y / sqrt(N)`.
struct FundspFdn {
    lines: Vec<(FDelay, [f64; 3])>,
    w: [f64; 3],
    fb: Vec<f64>,
}

impl FundspFdn {
    fn new(delays: &[usize], w: [f64; 3]) -> Self {
        Self {
            lines: delays.iter().map(|&d| (FDelay::new(d), [0.0; 3])).collect(),
            w,
            fb: vec![0.0; delays.len()],
        }
    }
    fn tick(&mut self, x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0; x.len()];
        for (k, (d, v)) in self.lines.iter_mut().enumerate() {
            let s = d.tick(x[k] + self.fb[k]);
            *v = [v[1], v[2], s];
            y[k] = self.w[0] * v[0] + self.w[1] * v[1] + self.w[2] * v[2];
        }
        self.fb = y.clone();
        fundsp_hadamard(&mut self.fb);
        y
    }
}

/// A network swapped in at row 0 sizes the buffer (lines of 100 samples ring in
/// `next_power_of_two(100 + 3) = 128` rows of 32) and ticks.
#[test]
fn hadamard_reverb_set_fdn() {
    use thermite_audio::reverb::hadamard::*;
    let mut rev = HadamardReverb::<V4, 8>::new(48_000, 12.0, 1.5, 0.3);
    rev.set_fdn(HadamardFdn::new(&[100; 32], &[[0.25, 0.5, 0.25]; 32], 0));
    assert_eq!(rev.buffer_len(), 128 * 32);
    assert_eq!(rev.fdn().rows(), 128);
    let mut buf = vec![0.0; rev.buffer_len()];
    let (l, r) = rev.tick(&mut buf, 1.0, -1.0);
    assert!(l.is_finite() && r.is_finite());
}

/// The unchecked tick reads the buffer from row 0, so a network based elsewhere is refused.
#[test]
#[should_panic(expected = "starts at row 0")]
fn hadamard_reverb_set_fdn_rejects_an_offset_network() {
    use thermite_audio::reverb::hadamard::*;
    let mut rev = HadamardReverb::<V4, 8>::new(48_000, 12.0, 1.5, 0.3);
    rev.set_fdn(HadamardFdn::new(&[100; 32], &[[0.25, 0.5, 0.25]; 32], 7));
}

/// The second network must start right after the first's rows.
#[test]
#[should_panic(expected = "starts after the first")]
fn cascade_hadamard_set_networks_rejects_overlap() {
    use thermite_audio::reverb::hadamard::*;
    let mut rev = CascadeHadamardReverb::<V4, 4>::new(48_000, 12.0, 1.5);
    let first = HadamardFdn::new(&[100; 16], &[[0.25, 0.5, 0.25]; 16], 0);
    let second = HadamardFdn::new(&[100; 16], &[[0.25, 0.5, 0.25]; 16], 0);
    rev.set_networks(first, second);
}

/// `HadamardReverb` against fundsp's `reverb_stereo` (`prelude.rs:1732-1762`) transcribed in
/// f64 at 48 kHz: 32 lines `delay(DELAYS[i] room / 10) >> fir3(1 - damping) * a` in a
/// Hadamard FDN, left input on even lines, S-curve pan, 1/16. 30k samples circle the
/// loop (36 to 83 ms lines) about ten times. Association and FMA rounding only, 1e-12
/// of the peak.
#[test]
fn reverb_stereo_matches_fundsp() {
    use thermite_audio::reverb::hadamard::*;
    let (room, time, damping) = (12.0, 1.5, 0.3);
    let delays: Vec<usize> = REVERB_STEREO_DELAYS_US
        .iter()
        .map(|&us| (us as f64 / 1e6 * room / 10.0 * FS).round() as usize)
        .collect();
    let a = 10f64.powf(-3.0 * 0.03 * room / 10.0 / time);
    let alpha = (1.0 - damping + 1.0) / 2.0;
    let beta = (1.0 - alpha) / 2.0;
    let mut fdn = FundspFdn::new(&delays, [beta * a, alpha * a, beta * a]);
    let pan = s_curve(32);
    let mut rev = OwnedHadamardReverb::new(HadamardReverb::<V4, 8>::new(FS as u32, room, time, damping));
    let mut rng = Rng(5);
    let mut peak = 0.0f64;
    for n in 0..30_000 {
        let (l, r) = if n < 500 {
            (rng.normal(), rng.normal())
        } else {
            (0.0, 0.0)
        };
        let x: Vec<f64> = (0..32).map(|k| if k % 2 == 0 { l } else { r }).collect();
        let y = fdn.tick(&x);
        let want_l: f64 = (0..32).map(|k| y[k] * pan[k].0).sum::<f64>() / 16.0;
        let want_r: f64 = (0..32).map(|k| y[k] * pan[k].1).sum::<f64>() / 16.0;
        let (gl, gr) = rev.tick(l, r);
        peak = peak.max(want_l.abs()).max(want_r.abs());
        assert!(
            (gl - want_l).abs() < 1e-12 * peak.max(1.0) && (gr - want_r).abs() < 1e-12 * peak.max(1.0),
            "n {n}: ({gl}, {gr}) vs ({want_l}, {want_r})"
        );
    }
}

/// `CascadeHadamardReverb` against fundsp's `reverb4_stereo` (`prelude.rs:1873-1946`) in f64 at 48
/// kHz: two 16-line FDNs with lines `delay(d_i max(room, 15) / 10) >> fir(-a/4, -a/2,
/// -a/4)`, joined by `multijoin::<U2, U8>` (mean of even / odd lines) and split again,
/// S-curve pan over 16, 1/4. Rounding only: 1e-12 of the peak.
#[test]
fn reverb4_matches_fundsp() {
    use thermite_audio::reverb::hadamard::*;
    let (room, time) = (12.0f64, 2.0);
    let delays: Vec<usize> = REVERB4_DELAYS_NS
        .iter()
        .map(|&ns| (ns as f64 / 1e9 * room.max(15.0) / 10.0 * FS).round() as usize)
        .collect();
    let a = 10f64.powf(-3.0 * 0.03 / time);
    let w = [-a / 4.0, -a / 2.0, -a / 4.0];
    let (mut first, mut second) = (FundspFdn::new(&delays[..16], w), FundspFdn::new(&delays[16..], w));
    let pan = s_curve(16);
    let mut rev = OwnedCascadeHadamardReverb::new(CascadeHadamardReverb::<V4, 4>::new(FS as u32, room, time));
    let mut rng = Rng(6);
    let mut peak = 0.0f64;
    for n in 0..30_000 {
        let (l, r) = if n < 500 {
            (rng.normal(), rng.normal())
        } else {
            (0.0, 0.0)
        };
        let split = |l: f64, r: f64| (0..16).map(|k| if k % 2 == 0 { l } else { r }).collect::<Vec<f64>>();
        let y = first.tick(&split(l, r));
        let ml = (0..8).map(|i| y[2 * i]).sum::<f64>() / 8.0;
        let mr = (0..8).map(|i| y[2 * i + 1]).sum::<f64>() / 8.0;
        let y = second.tick(&split(ml, mr));
        let want_l: f64 = (0..16).map(|k| y[k] * pan[k].0).sum::<f64>() / 4.0;
        let want_r: f64 = (0..16).map(|k| y[k] * pan[k].1).sum::<f64>() / 4.0;
        let (gl, gr) = rev.tick(l, r);
        peak = peak.max(want_l.abs()).max(want_r.abs());
        assert!(
            (gl - want_l).abs() < 1e-12 * peak.max(1.0) && (gr - want_r).abs() < 1e-12 * peak.max(1.0),
            "n {n}: ({gl}, {gr}) vs ({want_l}, {want_r})"
        );
    }
}

/// `DiffuseHadamardReverb` against fundsp's `reverb2_stereo` (`prelude.rs:1783-1841`) in f64 at 48 kHz
/// with its 10 ms LFO segments unjittered (the documented departure): pre-diffusing
/// allpasses, 32 lines `(lowpole(u) a | lfo) >> tap_linear >> allnest(coeff, delay)`
/// (`delay.rs:448-463` for the tap), Hadamard feedback, S-curve pan, 1/8. The LFO
/// samples `spline_noise(i, t speed / 2)` at the same times as the node, so the taps
/// read the same positions. Rounding only, 1e-11 of the peak.
#[test]
fn reverb2_matches_fundsp() {
    use thermite_dsp::filter::{FirstOrder, FirstOrderCoefs};
    use thermite_dsp::noise::procedural::spline_noise;
    use thermite_audio::reverb::hadamard::*;
    let (room, time, diffusion, speed, c) = (14.0f64, 1.2, 0.6, 0.8, 0.35);
    let sr = FS;
    let d_min = 0.010 + room * 0.003;
    let d_max = (d_min * 2.0).max(d_min + 0.062);
    let d_step = (d_max - d_min) / 32.0;
    let a = 10f64.powf(-3.0 * 0.5 * d_min / time);
    let coeff = 0.5 * (1.0 - diffusion) + 0.9 * diffusion;
    let filter = FirstOrder::new(FirstOrderCoefs::<V4>::lowpole_coeff_v(V4::splat(c)));
    let mut rev = OwnedDiffuseHadamardReverb::new(DiffuseHadamardReverb::<V4, _, 8>::new(
        sr as u32, room, time, diffusion, speed, filter,
    ));

    let mut pre = [224usize, 340, 247, 366].map(|d| FAllNest::new(0.618, (d as f64 / 44100.0 * sr).round() as usize));
    struct Line {
        lo: f64,
        hi: f64,
        lp: f64,
        nest: FAllNest,
        value: f64,
        next: f64,
        slope: f64,
    }
    let dt = 1.0 / sr;
    let rate = speed * 0.5;
    let lfo = |i: usize, t: f64, lo: f64, hi: f64| {
        let u = spline_noise(i as u64, t * rate) * 0.5 + 0.5;
        lo * (1.0 - u) + hi * u
    };
    let mut lines: Vec<Line> = (0..32)
        .map(|i| {
            let j = if i < 16 { i * 2 } else { (31 - i) * 2 + 1 };
            let ap = REVERB2_ALLPASS[j] as f64 / 44100.0;
            let d = d_min + j as f64 * d_step - ap;
            let m = ((REVERB2_ALLPASS[j] - 1) as f64 / 44100.0 * sr).round() as usize;
            let v0 = lfo(i, 0.0, d - 0.001, d + 0.001);
            Line {
                lo: d - 0.001,
                hi: d + 0.001,
                lp: 0.0,
                nest: FAllNest::new(coeff, m),
                value: v0,
                next: v0,
                slope: 0.0,
            }
        })
        .collect();
    let ring_len = ((d_max * sr).ceil() as usize + 2).next_power_of_two();
    let mut ring = vec![vec![0.0f64; ring_len]; 32];
    let mut fb = vec![0.0f64; 32];
    let pan = s_curve(32);
    let interval = (0.01 * sr).round() as usize;
    let mut rng = Rng(8);
    let mut peak = 0.0f64;
    for n in 0..40_000 {
        let (l, r) = if n < 500 {
            (rng.normal(), rng.normal())
        } else {
            (0.0, 0.0)
        };
        let pl = pre[0].tick(l);
        let pl = pre[1].tick(pl);
        let pr = pre[2].tick(r);
        let pr = pre[3].tick(pr);
        if n % interval == 0 {
            let t1 = dt * n as f64 + dt * interval as f64;
            for (i, line) in lines.iter_mut().enumerate() {
                line.value = line.next;
                line.next = lfo(i, t1, line.lo, line.hi);
                line.slope = (line.next - line.value) * (1.0 / interval as f64);
            }
        }
        let i0 = n & (ring_len - 1);
        let mut y = vec![0.0; 32];
        for (k, line) in lines.iter_mut().enumerate() {
            let u = (if k % 2 == 0 { pl } else { pr }) + fb[k];
            line.lp = (1.0 - c) * u + c * line.lp;
            ring[k][i0] = line.lp * a;
            let tap = line.value.clamp(line.lo, line.hi) * sr;
            line.value += line.slope;
            let fl = tap.floor();
            let i1 = n.wrapping_sub(fl as usize) & (ring_len - 1);
            let i2 = i1.wrapping_sub(1) & (ring_len - 1);
            let d = tap - fl;
            let s = ring[k][i1] * (1.0 - d) + ring[k][i2] * d;
            y[k] = line.nest.tick(s);
        }
        fb = y.clone();
        fundsp_hadamard(&mut fb);
        let want_l: f64 = (0..32).map(|k| y[k] * pan[k].0).sum::<f64>() / 8.0;
        let want_r: f64 = (0..32).map(|k| y[k] * pan[k].1).sum::<f64>() / 8.0;
        let (gl, gr) = rev.tick(l, r);
        peak = peak.max(want_l.abs()).max(want_r.abs());
        assert!(
            (gl - want_l).abs() < 1e-11 * peak.max(1.0) && (gr - want_r).abs() < 1e-11 * peak.max(1.0),
            "n {n}: ({gl}, {gr}) vs ({want_l}, {want_r})"
        );
    }
}

// ---- quality (objective metric regression tests) ----

/// Objective quality metrics of the FDN against its physical targets (decay times per
/// ISO 3382-1, coherence per Gabriel and Colburn 1981, echo density per Abel and Huang
/// 2006; JNDs cited per test). The tests above check the network against its own
/// design. These check the rendered result against what the design was asked for.
/// Bounds are JNDs where the code meets them, otherwise regression baselines (a measured
/// value plus an explicit margin) that only guard against silent degradation.
mod quality {
    use super::*;

    /// Measured band T30 of the room network with `set_octave_decay(OCTAVE_RT)` (no
    /// modulation), 62.5 Hz-8 kHz, averaged over 4 seeds x 2 output channels (one
    /// impulse response's band T30 scatters 1-3% at 1 kHz and up, more below, with the
    /// few modes per band).
    ///
    /// An octave T30 is not the decay at the band centre: the design's decay curve
    /// moves between the band targets (the GEQ design points interpolate the dB targets
    /// between centres, Valimaki and Liski 2017), so an octave holds a range of decays and
    /// the -5...-35 dB Schroeder fit leans toward the slowest (4 kHz: 0.55 s at the
    /// centre, 0.66 s at the lower edge, beside the 0.8 s 2 kHz band). Two checks, both
    /// at the 5% decay-time JND (ISO 3382-1; Seraphim 1958):
    /// - octave T30 against `predicted_band_t30` of the network's own decay curve
    ///   (from `loop_response_db`, line-mean dB per sample) through the same octave
    ///   filter: the rendered network decays as its absorption says, all bands.
    /// - third-octave T30 with sharp edges (6 sections per edge) against the band target,
    ///   500 Hz-8 kHz: the decay at the centre is the target. Below 500 Hz a
    ///   third-octave holds too few modes and the sharp filters ring too long for 5%.
    #[test]
    fn fdn_octave_t30_meets_targets() {
        const SEEDS: u64 = 4;
        let fc = octave_centers::<f64>();
        // A single decay rate: the prediction is exact.
        let flat = predicted_band_t30(|_| 0.7, FS, 1000.0 / 2f64.sqrt(), 1000.0 * 2f64.sqrt(), 2).unwrap();
        assert!((flat / 0.7 - 1.0).abs() < 1e-9, "flat prediction {flat}");
        let (mut octave, mut predicted, mut third) = ([0.0f64; 8], [0.0f64; 8], [0.0f64; 8]);
        for seed in 0..SEEDS {
            let mut p = FdnParams::<f64>::room();
            p.depth = 0.0;
            p.seed = 100 * seed;
            let mut delays = [0usize; 16];
            delay_lengths::<V4>(
                (p.delay[0] * FS) as usize,
                (p.delay[1] * FS) as usize,
                48_000,
                p.seed,
                &mut delays,
            );
            let mut net = Fdn::<V4, 4>::with_delays(48_000, &p, &delays);
            net.set_octave_decay(48_000, OCTAVE_RT);
            let t60 = |f: f64| {
                let db = net.loop_response_db(48_000, f);
                let gamma: f64 = (0..16)
                    .map(|i| db[i / 4].extractv(i % 4) / delays[i] as f64)
                    .sum::<f64>()
                    / 16.0;
                -60.0 / (FS * gamma)
            };
            for b in 1..=8 {
                let (lo, hi) = (fc[b] / 2f64.sqrt(), fc[b] * 2f64.sqrt());
                predicted[b - 1] +=
                    predicted_band_t30(t60, FS, lo, hi, 2).expect("prediction decays 35 dB") / SEEDS as f64;
            }
            let mut net = OwnedFdn::new(net);
            let (mut l, mut r) = (vec![0.0; 96_000], vec![0.0; 96_000]);
            for t in 0..l.len() {
                (l[t], r[t]) = net.tick_stereo(if t == 0 { 1.0 } else { 0.0 });
            }
            for h in [&l, &r] {
                for b in 1..=8 {
                    let (lo, hi) = (fc[b] / 2f64.sqrt(), fc[b] * 2f64.sqrt());
                    octave[b - 1] += band_t30(h, FS, lo, hi).expect("band decays 35 dB") / (2 * SEEDS) as f64;
                    let (lo, hi) = (fc[b] / 2f64.powf(1.0 / 6.0), fc[b] * 2f64.powf(1.0 / 6.0));
                    third[b - 1] +=
                        t30(&band_sharp(h, FS, lo, hi, 6), FS).expect("band decays 35 dB") / (2 * SEEDS) as f64;
                }
            }
        }
        let (mut worst_octave, mut worst_third) = (0.0f64, 0.0f64);
        for b in 1..=8 {
            let (o, p, t, want) = (octave[b - 1], predicted[b - 1], third[b - 1], OCTAVE_RT[b]);
            println!(
                "{} Hz: target {want}, octave {o:.3} (predicted {p:.3}, {:+.1}%), third-octave {t:.3} ({:+.1}%)",
                fc[b],
                100.0 * (o / p - 1.0),
                100.0 * (t / want - 1.0)
            );
            worst_octave = worst_octave.max((o / p - 1.0).abs());
            if fc[b] >= 500.0 {
                worst_third = worst_third.max((t / want - 1.0).abs());
            }
        }
        println!(
            "worst: octave vs predicted {:.2}%, third-octave vs target {:.2}%",
            100.0 * worst_octave,
            100.0 * worst_third
        );
        assert!(worst_octave <= 0.05, "octave T30 vs predicted: {worst_octave}");
        assert!(worst_third <= 0.05, "third-octave T30 vs target: {worst_third}");
    }

    /// `geq::octave_t30` (generic, fixed grid) against `predicted_band_t30` (f64, 64 points
    /// per octave) on a sloped decay curve, log-linear between the `OCTAVE_RT` centres:
    /// two quadratures of the same integral agree to 1%, in f64 and f32.
    #[test]
    fn octave_t30_predictors_agree() {
        use thermite_audio::reverb::geq::{CURVE_POINTS, curve_frequencies, octave_t30};
        let fc = octave_centers::<f64>();
        let curve = |f: f64| {
            let x = (f / fc[0]).log2().clamp(0.0, 9.0);
            let k = (x as usize).min(8);
            let u = x - k as f64;
            OCTAVE_RT[k] * (OCTAVE_RT[k + 1] / OCTAVE_RT[k]).powf(u)
        };
        let freq = curve_frequencies::<f64>(48_000);
        let freq32 = curve_frequencies::<f32>(48_000);
        let mut t60 = [0.0f64; CURVE_POINTS];
        let mut t60_32 = [0.0f32; CURVE_POINTS];
        for i in 0..CURVE_POINTS {
            t60[i] = curve(freq[i]);
            t60_32[i] = curve(freq32[i] as f64) as f32;
        }
        for b in 0..OCTAVE_BANDS {
            let (lo, hi) = (fc[b] / 2f64.sqrt(), fc[b] * 2f64.sqrt());
            let want = predicted_band_t30(curve, FS, lo, hi, 2).expect("analysis prediction");
            let got = octave_t30(48_000, &freq, &t60, b).expect("geq prediction");
            let got32 = octave_t30(48_000, &freq32, &t60_32, b).expect("geq prediction f32") as f64;
            println!(
                "{} Hz: analysis {want:.4}, geq {got:.4} ({:+.3}%), f32 {got32:.4}",
                fc[b],
                100.0 * (got / want - 1.0)
            );
            assert!((got / want - 1.0).abs() < 0.01, "band {b}: {got} vs {want}");
            assert!((got32 / want - 1.0).abs() < 0.01, "band {b} f32: {got32} vs {want}");
        }
    }

    /// Octave T30s (`geq::octave_t30`) of a network's line-mean loop response.
    fn octave_t30s<V: FloatVectorWithBits + thermite::math::TranscendentalMath, const K: usize>(
        net: &Fdn<V, K>,
        delays: &[usize; 16],
    ) -> [f64; OCTAVE_BANDS]
    where
        V::Element: Into<f64> + thermite::math::ScalarMath,
        <V::Bits as GenericVector>::Element: num_traits::NumCast,
        <V::Unsigned as GenericVector>::Element: num_traits::NumCast,
    {
        use thermite_audio::reverb::geq::{CURVE_POINTS, curve_frequencies, octave_t30};
        let freq_e = curve_frequencies::<V::Element>(48_000);
        let freq = freq_e.map(|f| f.into());
        let mut t60 = [0.0; CURVE_POINTS];
        for i in 0..CURVE_POINTS {
            let db = net.loop_response_db(48_000, freq_e[i]);
            let gamma: f64 = (0..16)
                .map(|l| db[l / V::LANES].extractv(l % V::LANES).into() / delays[l] as f64)
                .sum::<f64>()
                / 16.0;
            t60[i] = -60.0 / (FS * gamma);
        }
        let mut out = [0.0; OCTAVE_BANDS];
        for (b, o) in out.iter_mut().enumerate() {
            *o = octave_t30(48_000, &freq, &t60, b).expect("prediction decays 35 dB");
        }
        out
    }

    /// `set_octave_t30` against predicted octave T30s, all ten bands (room network, no
    /// modulation, the predictor matches the f64 analysis one per
    /// `octave_t30_predictors_agree`, and rendered octave T30s match predictions per
    /// `fdn_octave_t30_meets_targets`):
    /// - reachable targets (the octave T30s that `set_octave_decay(OCTAVE_RT)` produces)
    ///   are met within 1% and the design decays return to `OCTAVE_RT` within 2%: the
    ///   fixed point recovers a known solution.
    /// - `OCTAVE_RT` itself as T30 targets (250 Hz is a dip below both neighbours, not
    ///   fully reachable) ends closer than `set_octave_decay` in every band where that was
    ///   off by more than the 5% JND, and no band moves past the JND.
    /// - the f32 network (8 x 2 vectors) lands within 1% of the f64 one.
    #[test]
    fn fdn_octave_t30_targets() {
        let p = FdnParams::<f64> {
            depth: 0.0,
            ..FdnParams::room()
        };
        let mut delays = [0usize; 16];
        delay_lengths::<V4>(
            (p.delay[0] * FS) as usize,
            (p.delay[1] * FS) as usize,
            48_000,
            p.seed,
            &mut delays,
        );
        let mut net = Fdn::<V4, 4>::with_delays(48_000, &p, &delays);
        net.set_octave_decay(48_000, OCTAVE_RT);
        let reachable = octave_t30s(&net, &delays);
        let plain = reachable;

        let mut fresh = Fdn::<V4, 4>::with_delays(48_000, &p, &delays);
        fresh.set_octave_t30(48_000, reachable);
        let got = octave_t30s(&fresh, &delays);
        let fc = octave_centers::<f64>();
        for b in 0..OCTAVE_BANDS {
            let db = fresh.loop_response_db(48_000, fc[b]);
            let gamma: f64 = (0..16)
                .map(|l| db[l / 4].extractv(l % 4) / delays[l] as f64)
                .sum::<f64>()
                / 16.0;
            let centre = -60.0 / (FS * gamma);
            let reference = {
                let db = net.loop_response_db(48_000, fc[b]);
                let g: f64 = (0..16)
                    .map(|l| db[l / 4].extractv(l % 4) / delays[l] as f64)
                    .sum::<f64>()
                    / 16.0;
                -60.0 / (FS * g)
            };
            println!(
                "{} Hz: target {:.4}, got {:.4} ({:+.2}%), centre decay {centre:.4} vs {reference:.4}",
                fc[b],
                reachable[b],
                got[b],
                100.0 * (got[b] / reachable[b] - 1.0)
            );
            assert!(
                (got[b] / reachable[b] - 1.0).abs() < 0.01,
                "reachable band {b}: {} vs {}",
                got[b],
                reachable[b]
            );
            assert!(
                (centre / reference - 1.0).abs() < 0.02,
                "band {b} centre decay {centre} vs {reference}"
            );
        }

        net.set_octave_t30(48_000, OCTAVE_RT);
        let got = octave_t30s(&net, &delays);
        for b in 0..OCTAVE_BANDS {
            let (before, after) = (
                (plain[b] / OCTAVE_RT[b] - 1.0).abs(),
                (got[b] / OCTAVE_RT[b] - 1.0).abs(),
            );
            println!(
                "{} Hz: target {}, set_octave_decay {:+.2}%, set_octave_t30 {:+.2}%",
                fc[b],
                OCTAVE_RT[b],
                100.0 * (plain[b] / OCTAVE_RT[b] - 1.0),
                100.0 * (got[b] / OCTAVE_RT[b] - 1.0)
            );
            if before > 0.05 {
                assert!(after < before, "band {b}: {after} not below {before}");
            } else {
                assert!(after <= 0.05, "band {b}: {after} past the JND");
            }
        }

        let pf = FdnParams::<f32> {
            depth: 0.0,
            ..FdnParams::room()
        };
        let mut net32 = Fdn::<F8, 2>::with_delays(48_000, &pf, &delays);
        net32.set_octave_t30(48_000, OCTAVE_RT.map(|t| t as f32));
        let got32 = octave_t30s(&net32, &delays);
        for b in 0..OCTAVE_BANDS {
            assert!(
                (got32[b] / got[b] - 1.0).abs() < 0.01,
                "band {b} f32 {} vs f64 {}",
                got32[b],
                got[b]
            );
        }
    }

    /// The room network driven by white noise through the coherence mix fitted to the
    /// free-field diffuse model `sin(kd) / (kd)`, `d = 0.3` m (`sphere_target`): per
    /// octave 125 Hz-4 kHz, the measured zero-lag L/R coherence against the model's band
    /// average (the same Butterworth-weighted average as `fdn_stereo_coherence_end_to_end`,
    /// but of the TARGET, not of the fitted design).
    ///
    /// Bound: the interaural-coherence JNDs scaled to a reverb tail, as in
    /// `coherence_mix_follows_target` (0.05 where the target is above 0.9, 0.2
    /// elsewhere), plus the estimate's 4 sigma and the plain network's own residual
    /// coherence in that band (the mix turns a residual row correlation into at most that
    /// much extra). That bound is loose, so the worst |error| over the octaves also has a
    /// REGRESSION BASELINE: 0.087 measured (500 Hz, where first-order sections smooth the
    /// model's lobe), bounded at +15% = 0.10.
    #[test]
    fn fdn_coherent_mix_meets_diffuse_target() {
        let fs = 48_000u32;
        let target = sphere_target();
        let design = CoherenceDesign::<f64>::fit(fs, &target, 6);
        let len = 1 << 18;
        let mut rng = Rng(59);
        let input: Vec<f64> = (0..len).map(|_| rng.normal()).collect();
        let mut p = FdnParams::<f64>::room();
        p.rt = [1.0; 3];
        let mut plain = vec![0.0; 2 * len];
        OwnedFdn::new(Fdn::<V4, 4>::new(fs, &p)).process_stereo(&input, &mut plain);
        let mut mixed = vec![0.0; 2 * len];
        let mut mix = CoherenceMix::<V4>::new(&design);
        OwnedFdn::new(Fdn::<V4, 4>::new(fs, &p)).process_stereo_coherent(&mut mix, &input, &mut mixed);
        let ch = |v: &[f64], c: usize| -> Vec<f64> { v.iter().skip(c).step_by(2).copied().collect() };
        let (pl, pr, ml, mr) = (ch(&plain, 0), ch(&plain, 1), ch(&mixed, 0), ch(&mixed, 1));
        let skip = 24_000;
        let butter = |x: f64| x.powi(4) / (1.0 + x.powi(4));
        let warp = |f: f64| (std::f64::consts::PI * f / FS).tan();
        let mut worst = 0.0f64;
        for centre in [125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0] {
            let (lo, hi) = (centre / 2f64.sqrt(), centre * 2f64.sqrt());
            let before = band_coherence(&pl, &pr, lo, hi, skip);
            let got = band_coherence(&ml, &mr, lo, hi, skip);
            let (mut num, mut den) = (0.0, 0.0);
            for k in 1..20_000 {
                let f = k as f64 * 1.2;
                let wgt = (butter(warp(f) / warp(lo)) * butter(warp(hi) / warp(f))).powi(2);
                num += wgt * diffuse_coherence(f, 0.3, 343.0);
                den += wgt;
            }
            let want = num / den;
            let sigma = (1.0 - want * want) / ((hi - lo) * (len - skip) as f64 / FS).sqrt();
            let jnd = if want > 0.9 { 0.05 } else { 0.2 };
            println!("{centre} Hz: coherence {got:+.3}, diffuse target {want:+.3} (plain {before:+.3})");
            worst = worst.max((got - want).abs());
            assert!(
                (got - want).abs() <= jnd + 4.0 * sigma + before.abs(),
                "{centre} Hz: {got} vs target {want} (plain {before})"
            );
        }
        println!("worst |coherence - diffuse target| {worst:.3}");
        assert!(worst <= 0.10, "worst coherence error {worst}");
    }

    /// Echo density (Abel and Huang, 20 ms windows) of the room network's impulse
    /// response (0.8 s, no modulation) with three diffuser stages (5, 10, 20 ms): the time
    /// at which the normalized density first reaches 0.9 (Gaussian-like).
    ///
    /// Bound: REGRESSION BASELINE, 19.69 ms measured (74.7 ms without the diffuser), bounded at +15% = 22.7 ms. `fdn_diffuser_densifies_early`
    /// checks the relative gain, and this pins the absolute onset.
    #[test]
    fn fdn_diffuser_echo_density_onset() {
        let mut p = FdnParams::<f64>::room();
        p.rt = [0.8; 3];
        p.depth = 0.0;
        p.diffusion = 3;
        let h = fdn_impulse(Fdn::<V4, 4>::new(48_000, &p), 24_000);
        let ned = echo_density(&h, FS, 0.02);
        let t = ned.iter().position(|&v| v >= 0.9).expect("reaches 0.9") as f64 / FS;
        println!("diffused echo density 0.9 at {:.2} ms", 1e3 * t);
        assert!(t <= 0.0227, "density 0.9 at {t} s");
    }

    /// Round trip: a room network's impulse response with a noise floor added 60 dB
    /// under its onset level, fitted per octave, configures a second network with other
    /// delays. Averaged over 4 seeds x 2 channels (one response's octave T30 scatters
    /// 1-3%, see `fdn_octave_t30_meets_targets`), 62.5 Hz-8 kHz:
    /// - the fits' noise-free T30s match the first network's predicted octave T30s
    ///   (`octave_t30s`) within the 5% JND.
    /// - the second network, set with `set_octave_t30` from those fits, predicts octave
    ///   T30s within the JND of the first's.
    #[test]
    fn fdn_round_trip_through_decay_fit() {
        use thermite_audio::reverb::fit::{DecayFitOptions, fit_octave_decays};
        const SEEDS: u64 = 4;
        let mut rng = Rng(0x5851_f42d_4c95_7f2d);
        let (mut truth, mut fitted, mut refit) = ([0.0f64; 8], [0.0f64; 8], [0.0f64; 8]);
        for seed in 0..SEEDS {
            let make = |seed: u64| {
                let p = FdnParams::<f64> {
                    depth: 0.0,
                    seed,
                    ..FdnParams::room()
                };
                let mut delays = [0usize; 16];
                delay_lengths::<V4>(
                    (p.delay[0] * FS) as usize,
                    (p.delay[1] * FS) as usize,
                    48_000,
                    p.seed,
                    &mut delays,
                );
                (Fdn::<V4, 4>::with_delays(48_000, &p, &delays), delays)
            };
            let (mut net, delays) = make(100 * seed);
            net.set_octave_decay(48_000, OCTAVE_RT);
            let want = octave_t30s(&net, &delays);

            let mut owned = OwnedFdn::new(net);
            let (mut l, mut r) = (vec![0.0; 144_000], vec![0.0; 144_000]);
            for t in 0..l.len() {
                (l[t], r[t]) = owned.tick_stereo(if t == 0 { 1.0 } else { 0.0 });
            }
            let mut t30 = [0.0f64; OCTAVE_BANDS];
            for h in [&mut l, &mut r] {
                let onset: f64 = h[..2400].iter().map(|v| v * v).sum::<f64>() / 2400.0;
                let sd = (onset * 1e-6).sqrt();
                for v in h.iter_mut() {
                    *v += sd * rng.normal();
                }
                let fits = fit_octave_decays(h, FS, &DecayFitOptions::default());
                for b in 0..OCTAVE_BANDS {
                    let got = fits[b].and_then(|f| f.t30()).unwrap_or(want[b]);
                    t30[b] += got / 2.0;
                }
            }
            let (mut second, delays2) = make(100 * seed + 7);
            second.set_octave_t30(48_000, t30);
            let again = octave_t30s(&second, &delays2);
            for b in 1..=8 {
                truth[b - 1] += want[b] / SEEDS as f64;
                fitted[b - 1] += t30[b] / SEEDS as f64;
                refit[b - 1] += again[b] / SEEDS as f64;
            }
        }
        let fc = octave_centers::<f64>();
        for b in 0..8 {
            println!(
                "{} Hz: network {:.3}, fitted {:.3} ({:+.1}%), second network {:.3} ({:+.1}%)",
                fc[b + 1],
                truth[b],
                fitted[b],
                100.0 * (fitted[b] / truth[b] - 1.0),
                refit[b],
                100.0 * (refit[b] / truth[b] - 1.0)
            );
        }
        for b in 0..8 {
            assert!((fitted[b] / truth[b] - 1.0).abs() < 0.05, "{} Hz fitted", fc[b + 1]);
            assert!((refit[b] / truth[b] - 1.0).abs() < 0.05, "{} Hz second network", fc[b + 1]);
        }
    }

    /// Tone correction round trip on one network's response `h`. The "measurement" is
    /// `h` through an `OctaveEq` of `EQ_GAINS` plus a floor 60 dB under its onset level.
    /// From 100 ms on, 62.5 Hz-8 kHz:
    /// - the correction from the two responses' octave fits is the octave energy ratio
    ///   of the noise-free filtered `h` to `h`, measured directly, within 0.1 dB (only
    ///   the floor's removal and the tail past the end come from the fits).
    /// - it is near the equalizer's flat-spectrum band gains (`octave_eq_band_gains_db`),
    ///   within 0.5 dB: `h`'s own spectrum is not flat across a band, so it weights
    ///   `|E|^2` unevenly.
    /// - `h` through an `OctaveEq` set by `octave_eq_for_band_gains(correction)` has the
    ///   measurement's octave energies within 1 dB (about the level JND), and closer
    ///   than an `OctaveEq` of the raw correction.
    #[test]
    fn fdn_tone_correction_round_trip() {
        use thermite_audio::reverb::fit::{
            DecayFitOptions, fit_octave_decays, octave_eq_band_gains_db, octave_eq_for_band_gains, tone_correction_db,
        };
        use thermite_audio::reverb::geq::OctaveEq;
        const AT: usize = 4800;
        let mut rng = Rng(0x2c1b_3c6d_8e74_9a5f);
        let p = FdnParams::<f64> {
            depth: 0.0,
            ..FdnParams::room()
        };
        let mut net = Fdn::<V4, 4>::new(48_000, &p);
        net.set_octave_decay(48_000, OCTAVE_RT);
        let mut owned = OwnedFdn::new(net);
        let h: Vec<f64> = (0..144_000)
            .map(|t| owned.tick_stereo(if t == 0 { 1.0 } else { 0.0 }).0)
            .collect();
        let filter = |gains: [f64; OCTAVE_BANDS], x: &[f64]| {
            let mut eq = OctaveEq::<V4>::new(48_000, gains);
            x.iter().map(|&v| eq.tick(V4::splat(v)).extract::<0>()).collect::<Vec<f64>>()
        };
        let mut measured = filter(EQ_GAINS, &h);
        let onset: f64 = measured[..2400].iter().map(|v| v * v).sum::<f64>() / 2400.0;
        let sd = (onset * 1e-6).sqrt();
        for v in &mut measured {
            *v += sd * rng.normal();
        }
        // The late part only, from the correction time: one decay per band.
        let options = DecayFitOptions {
            max_slopes: 1,
            onset: Some(AT),
            ..DecayFitOptions::default()
        };
        let (fm, fh) = (fit_octave_decays(&measured, FS, &options), fit_octave_decays(&h, FS, &options));
        let correction = tone_correction_db(&fm, &fh);

        let flat = octave_eq_band_gains_db(48_000, &EQ_GAINS);
        let clean = filter(EQ_GAINS, &h);
        let fc = octave_centers::<f64>();
        let raw = fit_octave_decays(&filter(correction, &h), FS, &options);
        let corrected = fit_octave_decays(&filter(octave_eq_for_band_gains(48_000, &correction, 4), &h), FS, &options);
        let level = |f: &[Option<thermite_audio::reverb::fit::DecayFit>; OCTAVE_BANDS], b: usize| {
            10.0 * (f[b].expect("band fits").measured_remaining() / fm[b].expect("band fits").measured_remaining()).log10()
        };
        let (mut worst_raw, mut worst) = (0.0f64, 0.0f64);
        for b in 1..=8 {
            let (lo, hi) = (fc[b] / 2f64.sqrt(), fc[b] * 2f64.sqrt());
            let e = |x: &[f64]| band(x, FS, lo, hi)[AT..].iter().map(|v| v * v).sum::<f64>();
            let direct = 10.0 * (e(&clean) / e(&h)).log10();
            let (r, c) = (level(&raw, b), level(&corrected, b));
            println!(
                "{} Hz: correction {:+.3} dB (direct {direct:+.3}, flat-spectrum EQ {:+.2}); corrected {c:+.2} dB, raw gains {r:+.2} dB",
                fc[b], correction[b], flat[b]
            );
            assert!((correction[b] - direct).abs() < 0.1, "{} Hz correction vs direct", fc[b]);
            assert!((correction[b] - flat[b]).abs() < 0.5, "{} Hz correction vs flat", fc[b]);
            (worst_raw, worst) = (worst_raw.max(r.abs()), worst.max(c.abs()));
        }
        println!("worst corrected level {worst:.2} dB (raw gains {worst_raw:.2} dB)");
        assert!(worst < 1.0 && worst < worst_raw, "corrected {worst} dB, raw {worst_raw} dB");
    }
}

mod fit {
    use super::*;
    use thermite_audio::reverb::fit::{DecayFitOptions, MixingOptions, fit_decay, fit_octave_decays, mixing_time};

    /// Sparse pulses every 5 ms for 50 ms, then Gaussian noise. A window wholly in the
    /// pulses reads near 0. A window half in each has RMS `sigma / sqrt 2` and, of its
    /// noise half, `erfc(1/2) = 0.48` beyond that, a density of about 0.76. A noise
    /// fraction `q` gives `q erfc(1 / sqrt(2 q)) / erfc(1 / sqrt 2)`, 0.9 at `q` about
    /// 0.94: the default threshold is met once the 20 ms window is nearly all noise, so
    /// the mixing time lies within half a window of 50 ms.
    #[test]
    fn mixing_time_of_sparse_then_diffuse() {
        let mut rng = Rng(0x1405_7b7e_f767_814f);
        let switch = (0.05 * FS) as usize;
        let h: Vec<f64> = (0..(0.3 * FS) as usize)
            .map(|n| {
                if n < switch {
                    if n % 240 == 0 { 10.0 * 0.9f64.powi((n / 240) as i32) } else { 0.0 }
                } else {
                    0.3 * rng.normal()
                }
            })
            .collect();
        let t = mixing_time(&h, FS, &MixingOptions::default()).expect("turns diffuse") as f64 / FS;
        println!("mixing time {:.2} ms", 1e3 * t);
        assert!((t - 0.05).abs() <= 0.01, "mixing time {t} s");
    }

    /// Per-sample energy ratio of a decay of `t60` seconds.
    fn ratio(t60: f64) -> f64 {
        10f64.powf(-6.0 / (FS * t60))
    }

    /// A response whose energy per sample is exactly `sum a_k r_k^n + noise` has the
    /// model's EDC with `A_k = a_k / (1 - r_k)`, so the fit recovers every parameter up
    /// to rounding.
    #[test]
    fn decay_fit_recovers_exact_model() {
        // One decay, noise 70 dB under the first sample.
        let (a, t60, noise) = (1.0, 0.8, 1e-7);
        let r = ratio(t60);
        let h: Vec<f64> = (0..(2.5 * FS) as usize)
            .map(|n| (a * r.powi(n as i32) + noise).sqrt())
            .collect();
        let fit = fit_decay(&h, FS, &DecayFitOptions::default()).expect("fits");
        assert_eq!((fit.onset, fit.count), (0, 1), "{fit:?}");
        let s = fit.slopes()[0];
        assert!((s.t60 / t60 - 1.0).abs() < 1e-6, "{fit:?}");
        assert!((s.level * (1.0 - r) / a - 1.0).abs() < 1e-6, "{fit:?}");
        assert!((fit.noise / noise - 1.0).abs() < 1e-6, "{fit:?}");
        // The decay's energy per sample, a r^n, meets the noise at ln(noise / a) / ln r.
        let crossing = (noise / a).ln() / r.ln();
        let got = fit.noise_crossing().expect("sinks into the noise") as f64;
        assert!((got - crossing.ceil()).abs() <= 1.0, "crossing {got} vs {crossing}");

        // Two decays, the slow one 25 dB under the fast one at the onset.
        let (a1, t1, a2, t2, noise) = (1.0, 0.25, 10f64.powf(-2.5), 1.5, 1e-9);
        let (r1, r2) = (ratio(t1), ratio(t2));
        let h: Vec<f64> = (0..(4.0 * FS) as usize)
            .map(|n| (a1 * r1.powi(n as i32) + a2 * r2.powi(n as i32) + noise).sqrt())
            .collect();
        let fit = fit_decay(&h, FS, &DecayFitOptions::default()).expect("fits");
        assert_eq!(fit.count, 2, "{fit:?}");
        let s = fit.slopes();
        assert!((s[0].t60 / t1 - 1.0).abs() < 1e-6, "{fit:?}");
        assert!((s[1].t60 / t2 - 1.0).abs() < 1e-6, "{fit:?}");
        assert!((s[0].level * (1.0 - r1) / a1 - 1.0).abs() < 1e-6, "{fit:?}");
        assert!((s[1].level * (1.0 - r2) / a2 - 1.0).abs() < 1e-6, "{fit:?}");
        assert!((fit.noise / noise - 1.0).abs() < 1e-6, "{fit:?}");
    }

    /// Gaussian noise under decaying envelopes plus a noise floor, as a measurement
    /// looks: decay times within the 5% JND (ISO 3382-1) and the floor's energy within
    /// 5%. One decay with a floor 60 dB down, where the plain T30 already reads long.
    /// then two decays (the slow one 20 dB down) over a floor 80 dB down.
    #[test]
    fn decay_fit_on_noisy_responses() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let (t60, noise) = (1.0, 1e-6f64);
        let r = ratio(t60);
        let h: Vec<f64> = (0..(3.0 * FS) as usize)
            .map(|n| rng.normal() * r.powi(n as i32).sqrt() + rng.normal() * noise.sqrt())
            .collect();
        let fit = fit_decay(&h, FS, &DecayFitOptions::default()).expect("fits");
        println!("one decay: {fit:?}, plain T30 {:?}", t30(&h, FS));
        assert_eq!(fit.count, 1, "{fit:?}");
        assert!((fit.slopes()[0].t60 / t60 - 1.0).abs() < 0.05, "{fit:?}");
        assert!((fit.noise / noise - 1.0).abs() < 0.05, "{fit:?}");

        let (t1, a2, t2, noise) = (0.3, 1e-2, 2.0, 1e-8f64);
        let (r1, r2) = (ratio(t1), ratio(t2));
        let h: Vec<f64> = (0..(5.0 * FS) as usize)
            .map(|n| {
                let e = r1.powi(n as i32) + a2 * r2.powi(n as i32);
                rng.normal() * e.sqrt() + rng.normal() * noise.sqrt()
            })
            .collect();
        let fit = fit_decay(&h, FS, &DecayFitOptions::default()).expect("fits");
        println!("two decays: {fit:?}");
        assert_eq!(fit.count, 2, "{fit:?}");
        assert!((fit.slopes()[0].t60 / t1 - 1.0).abs() < 0.05, "{fit:?}");
        assert!((fit.slopes()[1].t60 / t2 - 1.0).abs() < 0.05, "{fit:?}");
        assert!((fit.noise / noise - 1.0).abs() < 0.05, "{fit:?}");
    }

    /// White noise decaying at one rate everywhere: every octave from 250 Hz to 8 kHz
    /// reads that decay time within the 5% JND despite a floor 70 dB down (lower bands
    /// hold too few independent samples in 3 s for 5%), and the floor within three
    /// standard deviations of the white floor's share through the band filter,
    /// `N (2 / fs) int |H(f)|^2 df`.
    #[test]
    fn octave_decay_fits() {
        let mut rng = Rng(0x2545_f491_4f6c_dd1d);
        let (t60, noise) = (1.2, 1e-7f64);
        let r = ratio(t60);
        let h: Vec<f64> = (0..(3.0 * FS) as usize)
            .map(|n| rng.normal() * r.powi(n as i32).sqrt() + rng.normal() * noise.sqrt())
            .collect();
        let options = DecayFitOptions {
            max_slopes: 1,
            ..DecayFitOptions::default()
        };
        let fits = fit_octave_decays(&h, FS, &options);
        let fc = octave_centers::<f64>();
        for (b, fit) in fits.iter().enumerate().take(9).skip(3) {
            let fit = fit.expect("band fits");
            let (lo, hi) = (fc[b] / 2f64.sqrt(), fc[b] * 2f64.sqrt());
            const STEPS: usize = 200_000;
            let df = 0.5 * FS / STEPS as f64;
            let mut power = 0.0;
            for i in 0..=STEPS {
                let w = if i == 0 || i == STEPS { 0.5 } else { 1.0 };
                power += w * band_power(FS, lo, hi, 2, i as f64 * df);
            }
            let floor = noise * 2.0 / FS * power * df;
            println!("band {b}: T {:.4} noise {:.3e} (expected {floor:.3e}) rms {:.3} dB", fit.slopes()[0].t60, fit.noise, fit.rms_db);
            assert!((fit.slopes()[0].t60 / t60 - 1.0).abs() < 0.05, "band {b}: {fit:?}");
            // The floor is measured past the crossing: about `B T` independent squared
            // samples in bandwidth `B` over `T` seconds, relative scatter `1 / sqrt(B T)`.
            let after = (fit.len - fit.noise_crossing().expect("reaches the floor")) as f64 / FS;
            let tol = 3.0 / ((hi - lo) * after).sqrt();
            assert!((fit.noise / floor - 1.0).abs() < tol, "band {b}: {fit:?} vs floor {floor}, tol {tol}");
        }
    }
}

mod fit_velvet {
    use super::*;
    use thermite_audio::reverb::fit::{DecayFitOptions, fit_octave_decays, fit_velvet};

    /// Filtered velvet noise fitted through the band decays of a noisy measurement
    /// (Gaussian noise, one 0.8 s decay, a floor 60 dB under the onset level, 2 s),
    /// from 50 ms to 2.5 s (past the measurement). Its own octave fits from 50 ms,
    /// 250 Hz-8 kHz: decay within the 5% JND of 0.8 s, energy from 50 ms within 1 dB
    /// (about the level JND) of the measurement's noise-free energy, and no floor: its
    /// fitted noise at least 30 dB under the measurement's.
    #[test]
    fn velvet_fit_follows_band_decays() {
        const START: usize = 2400;
        let mut rng = Rng(0x7a64_1c33_9b0e_55d1);
        let r = 10f64.powf(-6.0 / (FS * 0.8));
        let h: Vec<f64> = (0..(2.0 * FS) as usize)
            .map(|n| rng.normal() * r.powi(n as i32).sqrt() + rng.normal() * 1e-3)
            .collect();
        let options = DecayFitOptions {
            onset: Some(START),
            ..DecayFitOptions::default()
        };
        let target = fit_octave_decays(&h, FS, &options);
        let design = fit_velvet::<f64, 8, 12>(&target, FS, START, (2.5 * FS) as usize, [2000.0, 1000.0], 480, 7);
        let taps = [0, 1, 2, 3, 4, 5, 6, 7].map(|s| [design.taps[s].clone()]);
        let mut fvn = OwnedBlock::new(thermite_audio::reverb::velvet::fvn::Fvn::<V4, _, 8, 12>::new(
            48_000,
            SparseFir::new(taps, 64),
            &design.coefs,
            &design.gains,
        ));
        let lag = fvn.latency();
        let len = (2.5 * FS) as usize;
        let mut x = vec![0.0; len + lag];
        x[0] = 1.0;
        let mut y = vec![0.0; len + lag];
        fvn.process(&x, &mut y);
        let y = &y[lag..];
        let got = fit_octave_decays(y, FS, &options);
        for b in 3..=8 {
            let (t, g) = (target[b].expect("target band"), got[b].expect("velvet band"));
            let level = 10.0 * (g.measured_remaining() / t.measured_remaining()).log10();
            println!(
                "band {b}: T30 {:.3} (target {:.3}), energy {level:+.2} dB, noise {:.1} dB under",
                g.t30().unwrap_or(f64::NAN),
                t.t30().unwrap_or(f64::NAN),
                10.0 * (t.noise / g.noise).log10()
            );
            assert!((g.t30().expect("decays") / 0.8 - 1.0).abs() < 0.05, "band {b} decay");
            assert!(level.abs() < 1.0, "band {b} energy {level} dB");
            assert!(g.noise < 1e-3 * t.noise, "band {b} noise");
        }
    }
}

/// One stream with time in lanes (`process_stream`: a vector holds consecutive samples)
/// against the 1-lane `tick` on the same input. Where both run the same operations in
/// the same order (no comb damping) they must agree exactly. A damped comb's one-pole
/// runs as an `AffineScan` across the lanes, so there the two agree within a rounding
/// bound derived below. Every run splits the input at random (empty and 1-sample blocks
/// included) and hands some stretches to `tick` on the streaming instance, so the state
/// passes both ways. A reset must then reproduce the first run.
mod time_lanes {
    use super::Rng;
    use thermite::generic_array::typenum::U1;
    use thermite::math::TranscendentalMath;
    use thermite::prelude::*;
    use thermite_audio::policy::DefaultAudioPolicy as P;
    use thermite_audio::reverb::allpass_loop::AllpassLoop;
    use thermite_audio::reverb::freeverb::*;
    use thermite_audio::reverb::schroeder::*;
    use thermite_dsp::filter::{FirstOrder, FirstOrderCoefs};
    use thermite_dsp::node::SliceNode;

    type S4 = thermite::backend::scalar::f64x4;
    type S8 = thermite::backend::scalar::f32x8;
    type O32 = Vector<f32>;
    type O64 = Vector<f64>;

    pub trait El: FloatElement + Into<f64> {
        /// Unit roundoff.
        const U: f64;
        /// Smallest normal: a denormal flush moves a value by at most two of these (the
        /// `Crush` constant has an ulp of `2^-125` in f32, `2^-1021` in f64).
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

    /// Segment lengths covering `n`: empty, 1, `W - 1`, `W`, `W + 1` first, then random
    /// lengths up to `4 W` (0 included). `true` marks a stretch run by `tick`.
    fn segments(n: usize, w: usize, seed: u64) -> Vec<(usize, bool)> {
        let fixed = [0, 1, 0, w - 1, w, w + 1, 1, 0, 2 * w + 3];
        let mut rng = Rng(seed);
        let (mut out, mut done, mut k) = (Vec::new(), 0, 0);
        while done < n {
            let want = if k < fixed.len() {
                fixed[k]
            } else {
                (rng.uniform() * (4 * w + 1) as f64) as usize
            };
            let tick = k >= fixed.len() && rng.uniform() < 0.15;
            let len = want.min(n - done);
            out.push((len, tick));
            done += len;
            k += 1;
        }
        out
    }

    fn input<E: El>(n: usize, seed: u64) -> Vec<E> {
        let mut rng = Rng(seed);
        (0..n).map(|_| E::of(2.0 * rng.uniform() - 1.0)).collect()
    }

    fn max_abs<E: El>(x: &[E]) -> f64 {
        x.iter().fold(0.0f64, |m, &v| m.max(v.into().abs()))
    }

    /// Exact agreement (`tol` None), or within `tol`. Returns the worst error over `tol`.
    fn compare<E: El>(want: &[E], got: &[E], tol: Option<f64>, what: &str) -> f64 {
        assert_eq!(want.len(), got.len());
        let mut worst = 0.0f64;
        for (t, (&a, &b)) in want.iter().zip(got).enumerate() {
            let (a, b): (f64, f64) = (a.into(), b.into());
            match tol {
                None => assert!(a == b, "{what}: sample {t}: tick {a:e} stream {b:e}"),
                Some(tol) => {
                    assert!((a - b).abs() <= tol, "{what}: sample {t}: tick {a:e} stream {b:e} tol {tol:e}");
                    worst = worst.max((a - b).abs() / tol);
                }
            }
        }
        worst
    }

    /// Bound on |stream - tick| for a lowpass comb (damping `a`, `c = 1 - a` as rounded,
    /// feedback `f`), input at most `mx`, `w` lanes, unit roundoff `u`.
    ///
    /// Magnitudes: the loop filter `c / (1 - a z^-1)` has a nonnegative impulse response
    /// of sum 1, so the comb output `y`, the one-pole state `s` and the ring `r = f s + x`
    /// stay below `Y = mx / (1 - f)`.
    ///
    /// Errors: each form computes the exact recurrence plus a local error injected into
    /// `s` per sample. Tick: `s a`, `y c` and their sum round, and its `a = damp` differs
    /// from the scan's `1 - c` by at most `u`: at most `4 u Y`. Stream: the scan's lane
    /// `t` is the exact block recurrence from the computed carry plus `rho_t`, which is
    /// the same as injecting `rho_t - a rho_{t-1}`, at most `(1 + a) |rho|`. The delta
    /// form's ladder rounds twice per stage (`2 log2 W`), the carry's FMA and add twice,
    /// and the powers `a^n - 1` it applies carry absolute errors of at most `3 n u` (the
    /// lane table: two roundings per step, propagated by `|a| <= 1`) and `3 (2^s) u` (the
    /// stage table: three roundings, propagated by `2 a^(2^s) <= 2`), each times a term
    /// of the block sum `S <= 2 Y`: `|rho| <= gamma S`, `gamma = (2 log2 W + 2 + 6 W) u`.
    /// Plus the rounding of `c y`, `c u Y`. Each flush moves a value by at most `2 TINY`.
    /// Both forms also round the ring write (`2 u Y` each), which reaches `s` through `c`
    /// a delay later and the output directly.
    ///
    /// Propagation: the error obeys `e_t = a e_{t-1} + c f e_{t-D} + inj_t`, whose
    /// impulse response is nonnegative with sum `G = 1 / (1 - a - c f)`. The output is `f`
    /// times the state error a delay earlier, plus the ring write's rounding.
    fn comb_tol(a: f64, c: f64, f: f64, mx: f64, w: usize, u: f64, tiny: f64) -> f64 {
        let y = mx / (1.0 - f);
        let gamma = (2.0 * (w as f64).log2() + 2.0 + 6.0 * w as f64) * u;
        let stream = 2.0 * (1.0 + a) * gamma * y + c * u * y + 4.0 * tiny;
        let tick = 4.0 * u * y + 4.0 * tiny;
        let g = 1.0 / (1.0 - a.max(1.0 - c) - c * f);
        f * g * (stream + tick + 4.0 * c * u * y) + 4.0 * u * y
    }

    /// Bound for a Freeverb channel: 8 combs ([`comb_tol`] each), summed (7 adds per form
    /// on sums up to `8 Y`), then 4 allpasses with `g = 1/2`. An allpass passes an input
    /// error with l1 gain `1 + (1 + g) / (1 - g) = 4` and adds its own roundings: the
    /// stored `x + g d` (at most `2 z` for an input bound `z`, two roundings) re-enters
    /// with gain `1 / (1 - g) = 2`, and `d - x` (at most `4 z`) rounds once, in both forms.
    /// Returns the bound and the output magnitude bound.
    fn channel_tol(a: f64, c: f64, f: f64, mx: f64, w: usize, u: f64, tiny: f64) -> (f64, f64) {
        let y = mx / (1.0 - f);
        let mut err = 8.0 * comb_tol(a, c, f, mx, w, u, tiny) + 2.0 * 7.0 * u * 8.0 * y;
        let mut z = 8.0 * y;
        for _ in 0..4 {
            err = 4.0 * err + 2.0 * (2.0 * (2.0 * u * 2.0 * z) + u * 4.0 * z);
            z *= 4.0;
        }
        (err, z)
    }

    /// Runs `x` through `seg` by [`segments`]: `seg(block, true)` ticks it.
    fn drive<E: El>(x: &[E], w: usize, seed: u64, seg: &mut dyn FnMut(&mut [E], bool)) -> Vec<E> {
        let mut got = x.to_vec();
        let mut at = 0;
        for (n, tick) in segments(x.len(), w, seed) {
            seg(&mut got[at..at + n], tick);
            at += n;
        }
        got
    }

    /// A mono slice node ticked against its stream form, twice with a reset between.
    fn mono<V: FloatVector<Lanes = U1, Element = E>, W: FloatVector<Element = E>, E: El, N: SliceNode<V> + Copy>(
        node: N,
        stream: fn(&mut N, &mut [E], &mut [E]),
        x: &[E],
        tol: Option<f64>,
        seed: u64,
        what: &str,
    ) -> f64 {
        let (mut a, mut b) = (node, node);
        let (mut ba, mut bb) = (vec![E::ZERO; a.buffer_len()], vec![E::ZERO; a.buffer_len()]);
        let mut first = Vec::new();
        let mut worst = 0.0f64;
        for round in 0..2 {
            let want: Vec<E> = x.iter().map(|&v| a.tick_p::<P>(&mut ba, V::splat(v)).extractv(0)).collect();
            let got = drive(x, W::LANES, seed, &mut |seg, tick| {
                if tick {
                    for e in seg.iter_mut() {
                        *e = b.tick_p::<P>(&mut bb, V::splat(*e)).extractv(0);
                    }
                } else {
                    stream(&mut b, &mut bb, seg);
                }
            });
            worst = worst.max(compare(&want, &got, tol, &format!("{what} W {}", W::LANES)));
            if round == 0 {
                first = got;
            } else {
                assert!(first == got, "{what}: reset did not restore the stream's start");
            }
            a.reset(&mut ba);
            b.reset(&mut bb);
        }
        worst
    }

    /// A lone comb: damped against [`comb_tol`], undamped exactly when `W` rounds its
    /// multiply-adds as the 1-lane type does (`same_fma`, the scalar backend's composites
    /// do, a hardware FMA does not).
    fn comb<V: FloatVector<Lanes = U1, Element = E>, W: FloatVector<Element = E>, E: El>(
        len: usize,
        damp: f64,
        fb: f64,
        seed: u64,
        same_fma: bool,
    ) -> f64 {
        let x = input::<E>(5000, seed);
        let node = LowpassComb::<V>::new(len, V::splat(E::of(fb)), V::splat(E::of(damp)));
        let tol = (damp != 0.0 || !same_fma).then(|| {
            let c = (E::ONE - E::of(damp)).into();
            comb_tol(E::of(damp).into(), c, E::of(fb).into(), max_abs(&x), W::LANES, E::U, E::TINY)
        });
        let what = format!("comb {len} damp {damp}");
        mono::<V, W, E, _>(node, |c, buf, io| c.process_stream::<W>(buf, io), &x, tol, seed, &what)
    }

    #[test]
    fn lowpass_comb() {
        let mut worst = 0.0f64;
        for (i, &(len, damp, fb)) in [(1116, 0.2, 0.84), (225, 0.0, 0.9), (557, 0.4, 0.98), (31, 0.05, 0.5)]
            .iter()
            .enumerate()
        {
            let s = 3 + i as u64;
            worst = worst.max(comb::<O32, S8, f32>(len, damp, fb, s, true));
            worst = worst.max(comb::<O64, S4, f64>(len, damp, fb, s, true));
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                worst = worst.max(comb::<O32, thermite::backend::x86_v3::f32x8, f32>(len, damp, fb, s, false));
                worst = worst.max(comb::<O64, thermite::backend::x86_v3::f64x4, f64>(len, damp, fb, s, false));
            }
        }
        // A comb shorter than the vector runs sample by sample: exact.
        let x = input::<f32>(500, 9);
        let node = LowpassComb::<O32>::new(5, O32::splat(0.7), O32::splat(0.3));
        mono::<O32, S8, f32, _>(node, |c, buf, io| c.process_stream::<S8>(buf, io), &x, None, 9, "short comb");
        println!("lowpass comb: worst error / bound {worst:.2e}");
    }

    /// Freeverb's allpass: the same operations either way, so exact.
    #[test]
    fn freeverb_allpass_exact() {
        for (len, seed) in [(225, 1), (556, 2), (6, 3)] {
            let x = input::<f32>(3000, seed);
            let node = FreeverbAllpass::<O32>::new(len, O32::HALF);
            mono::<O32, S8, f32, _>(node, |a, buf, io| a.process_stream::<S8>(buf, io), &x, None, seed, "allpass");
            let x = input::<f64>(3000, seed);
            let node = FreeverbAllpass::<O64>::new(len, O64::HALF);
            mono::<O64, S4, f64, _>(node, |a, buf, io| a.process_stream::<S4>(buf, io), &x, None, seed, "allpass");
        }
    }

    /// One Freeverb channel and a 4-comb Schroeder reverb, undamped: exact.
    #[test]
    fn channel_and_schroeder_undamped_exact() {
        fn channel<V: FloatVector<Lanes = U1, Element = E>, W: FloatVector<Element = E>, E: El>(seed: u64) {
            let x = input::<E>(7000, seed);
            for rate in [44_100, 48_000] {
                let mut ch = FreeverbChannel::<V>::new(rate, FREEVERB_STEREO_SPREAD);
                ch.set_comb(V::splat(E::of(0.84)), V::ZERO);
                mono::<V, W, E, _>(ch, |c, buf, io| c.process_stream::<W>(buf, io), &x, None, seed, "channel");
            }
        }
        fn schroeder<V: TranscendentalMath<Lanes = U1, Element = E>, W: FloatVector<Element = E>, E: El>(seed: u64) {
            let x = input::<E>(7000, seed);
            let s = Schroeder::<V, 4, 2>::new(
                V::splat(E::of(48_000.0)),
                V::splat(E::of(1.5)),
                [1427, 1601, 1867, 2053],
                [241, 83],
                [V::splat(E::of(0.7)), V::splat(E::of(0.7))],
            );
            mono::<V, W, E, _>(s, |r, buf, io| r.process_stream::<W>(buf, io), &x, None, seed, "schroeder");
        }
        channel::<O32, S8, f32>(21);
        channel::<O64, S4, f64>(22);
        schroeder::<O32, S8, f32>(23);
        schroeder::<O64, S4, f64>(24);
    }

    /// Stereo Freeverb undamped (frozen from the middle on, feedback 1): exact. Damped
    /// (Jezar's defaults: damping 0.5 -> 0.2, room 0.5 -> 0.84): within [`channel_tol`]
    /// through the output mix.
    fn freeverb<V: FloatVector<Lanes = U1, Element = E>, W: FloatVector<Element = E>, E: El>(damped: bool, seed: u64) -> f64 {
        let n = 9000;
        let half = n / 2;
        let (xl, xr) = (input::<E>(n, seed), input::<E>(n, seed + 100));
        let mut a = OwnedFreeverb::new(Freeverb::<V>::new(48_000));
        a.reverb.set_dry(V::splat(E::of(0.25)));
        a.reverb.set_width(V::splat(E::of(0.7)));
        if !damped {
            a.reverb.set_damp(V::ZERO);
        }
        let mut b = OwnedFreeverb::new(a.reverb);
        let tol = damped.then(|| {
            // Jezar's mappings: damping 0.4 v, room 0.28 v + 0.7, wet 3 v (v = 1/3), dry
            // 2 v, wet1 = wet (w / 2 + 1/2), wet2 = wet (1 - w) / 2, input gain 0.015.
            let (damp, room, wet, width, dry) = (0.5 * 0.4, 0.5 * 0.28 + 0.7, 1.0, 0.7, 0.5);
            let (wet1, wet2) = (wet * (width / 2.0 + 0.5), wet * (1.0 - width) / 2.0);
            let mx = 0.015 * (max_abs(&xl) + max_abs(&xr)) * 1.001;
            let (damp_e, room_e) = (E::of(damp), E::of(room));
            let c = (E::ONE - damp_e).into();
            let (err, z) = channel_tol(damp_e.into(), c, room_e.into(), mx, W::LANES, E::U, E::TINY);
            // Slack 1.001 on the gains covers their rounding to E.
            let out = 1.001 * ((wet1 + wet2) * z + dry);
            1.001 * (wet1 + wet2) * err + 8.0 * E::U * out
        });
        let mut worst = 0.0f64;
        let mut first = (Vec::new(), Vec::new());
        for round in 0..2 {
            let (mut wl, mut wr) = (Vec::with_capacity(n), Vec::with_capacity(n));
            for t in 0..n {
                if !damped && t == half {
                    a.reverb.set_freeze(true);
                }
                let (yl, yr) = a.tick(V::splat(xl[t]), V::splat(xr[t]));
                wl.push(yl.extractv(0));
                wr.push(yr.extractv(0));
            }
            let (mut gl, mut gr) = (xl.clone(), xr.clone());
            let mut at = 0;
            for (len, tick) in segments(n, W::LANES, seed) {
                let end = at + len;
                // Freeze at sample `half`, as the tick run does (split the block there).
                let cut = if !damped && at <= half && half < end { half } else { end };
                if tick {
                    for t in at..end {
                        if !damped && t == half {
                            b.reverb.set_freeze(true);
                        }
                        let (yl, yr) = b.tick(V::splat(gl[t]), V::splat(gr[t]));
                        (gl[t], gr[t]) = (yl.extractv(0), yr.extractv(0));
                    }
                } else {
                    b.process_stream::<W>(&mut gl[at..cut], &mut gr[at..cut]);
                    if cut < end {
                        b.reverb.set_freeze(true);
                        b.process_stream::<W>(&mut gl[cut..end], &mut gr[cut..end]);
                    }
                }
                at = end;
            }
            let what = format!("freeverb damped {damped} W {}", W::LANES);
            worst = worst.max(compare(&wl, &gl, tol, &what));
            worst = worst.max(compare(&wr, &gr, tol, &what));
            if round == 0 {
                first = (gl, gr);
            } else {
                assert!(first == (gl, gr), "{what}: reset did not restore the stream's start");
            }
            for r in [&mut a, &mut b] {
                r.reset();
                r.reverb.set_freeze(false);
            }
        }
        worst
    }

    #[test]
    fn freeverb_stereo() {
        freeverb::<O32, S8, f32>(false, 31);
        freeverb::<O64, S4, f64>(false, 32);
        // Damped in f64 only: the bound's l1 gains (4 per allpass, 4^4 for the chain)
        // leave no useful f32 bound. F32 damping is covered comb by comb above.
        let mut worst = freeverb::<O64, S4, f64>(true, 33);
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            worst = worst.max(freeverb::<O64, thermite::backend::x86_v3::f64x4, f64>(true, 34));
            worst = worst.max(freeverb::<O64, thermite::backend::x86_v3::f64x4, f64>(true, 35));
        }
        println!("freeverb damped: worst error / bound {worst:.2e}");
    }

    /// The allpass loop reverb: every operation in the order `tick` runs it, so exact.
    #[test]
    fn allpass_loop_exact() {
        fn run<V: TranscendentalMath<Lanes = U1, Element = E>, W: FloatVector<Element = E>, E: El>(seed: u64) {
            let n = 6000;
            let (xl, xr) = (input::<E>(n, seed), input::<E>(n, seed + 7));
            let filter = FirstOrder::new(FirstOrderCoefs::<V>::lowpole_coeff_v(V::splat(E::of(0.4))));
            let mut a = AllpassLoop::new(44_100, V::splat(E::of(0.3)), V::splat(E::of(0.5)), filter);
            let mut b = a.clone();
            let (mut ba, mut bb) = (vec![E::ZERO; a.buffer_len()], vec![E::ZERO; a.buffer_len()]);
            let mut first = (Vec::new(), Vec::new());
            for round in 0..2 {
                let (mut wl, mut wr) = (Vec::new(), Vec::new());
                for t in 0..n {
                    let (yl, yr) = a.tick(&mut ba, V::splat(xl[t]), V::splat(xr[t]));
                    wl.push(yl.extractv(0));
                    wr.push(yr.extractv(0));
                }
                let (mut gl, mut gr) = (xl.clone(), xr.clone());
                let mut at = 0;
                for (len, tick) in segments(n, W::LANES, seed) {
                    if tick {
                        for t in at..at + len {
                            let (yl, yr) = b.tick(&mut bb, V::splat(gl[t]), V::splat(gr[t]));
                            (gl[t], gr[t]) = (yl.extractv(0), yr.extractv(0));
                        }
                    } else {
                        b.process_stream::<W>(&mut bb, &mut gl[at..at + len], &mut gr[at..at + len]);
                    }
                    at += len;
                }
                compare(&wl, &gl, None, "allpass loop left");
                compare(&wr, &gr, None, "allpass loop right");
                if round == 0 {
                    first = (gl, gr);
                } else {
                    assert!(first == (gl, gr), "allpass loop: reset did not restore the stream's start");
                }
                a.reset();
                b.reset();
                ba.fill(E::ZERO);
                bb.fill(E::ZERO);
            }
        }
        run::<O32, S8, f32>(41);
        run::<O64, S4, f64>(42);
    }
}
