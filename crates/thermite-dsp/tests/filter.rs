#![allow(clippy::needless_range_loop)]

use thermite::prelude::*;
use thermite_dsp::filter::{
    Biquad, BiquadCoefs, FirstOrder, FirstOrderCoefs, FrequencyResponse, Pinkpass, Svf, SvfCoefs,
};
use thermite_dsp::node::{Node, process_block};
use thermite_complex::Complex;

type V4 = thermite::backend::scalar::f64x4;

/// Minimal complex arithmetic for frequency responses.
#[derive(Debug, Clone, Copy)]
struct C(f64, f64);

impl C {
    fn re(x: f64) -> C {
        C(x, 0.0)
    }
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
    fn scale(self, s: f64) -> C {
        C(self.0 * s, self.1 * s)
    }
    fn dist(self, o: C) -> f64 {
        (self.0 - o.0).hypot(self.1 - o.1)
    }
    fn abs(self) -> f64 {
        self.0.hypot(self.1)
    }
}

/// `sum_n h[n] e^{-j w n}`.
fn dtft(h: &[f64], w: f64) -> C {
    let mut acc = C(0.0, 0.0);
    for (n, &v) in h.iter().enumerate() {
        let (s, c) = (w * n as f64).sin_cos();
        acc = acc.add(C(v * c, -v * s));
    }
    acc
}

/// Impulse responses of a 4-lane filter, one `Vec` per lane.
fn impulse_responses<F: Node<V4>>(mut f: F, len: usize) -> [Vec<f64>; 4] {
    let mut h: [Vec<f64>; 4] = Default::default();
    for n in 0..len {
        let y = f.tick(V4::splat(if n == 0 { 1.0 } else { 0.0 }));
        for q in 0..4 {
            h[q].push(y.extractv(q));
        }
    }
    h
}

/// Deterministic values in [-1, 1).
fn noise(n: usize, seed: u64) -> Vec<f64> {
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

const FREQS: [f64; 7] = [0.0, 0.02, 0.2, 0.7, 1.5, 2.5, 3.1];
const FS: f64 = 48000.0;

/// fundsp's closed-form SVF responses (`svf.rs`, each mode's `response`), transcribed:
/// `H(z)` at `z = e^{jw}` for `g = tan(pi cutoff / fs)`, `k = 1/q`, `a = sqrt(gain)`.
fn fundsp_svf_response(mode: &str, cutoff: f64, q: f64, gain: f64, w: f64) -> C {
    let g = (std::f64::consts::PI * cutoff / FS).tan();
    let k = 1.0 / q;
    let z = C(w.cos(), w.sin());
    let one = C::re(1.0);
    let zm1 = z.sub(one);
    let zp1 = z.add(one);
    let zm1sq = zm1.mul(zm1);
    let zp1sq = zp1.mul(zp1);
    let z2m1 = z.mul(z).sub(one);
    let den = zm1sq.add(zp1sq.scale(g * g)).add(z2m1.scale(g * k));
    let a = gain.sqrt();
    let sqrt_a = a.sqrt();
    match mode {
        "lowpass" => zp1sq.scale(g * g).div(den),
        "highpass" => zm1sq.div(den),
        "bandpass" => z2m1.scale(g).div(den),
        "notch" => zm1sq.add(zp1sq.scale(g * g)).div(den),
        // fundsp: "the negation of the transfer function reported in the derivation".
        "peak" => C(1.0 + g, 0.0)
            .add(z.scale(g - 1.0))
            .mul(C(g - 1.0, 0.0).add(z.scale(1.0 + g)))
            .scale(-1.0)
            .div(den),
        "allpass" => zm1sq.add(zp1sq.scale(g * g)).sub(z2m1.scale(g * k)).div(den),
        "bell" => {
            let num = z2m1.scale(g * k).add(
                zp1.scale(g)
                    .mul(zm1.scale((a * a - 1.0) * k / a))
                    .add(zm1sq)
                    .add(zp1sq.scale(g * g))
                    .scale(a),
            );
            num.div(z2m1.scale(g * k).add(zm1sq.add(zp1sq.scale(g * g)).scale(a)))
        }
        "lowshelf" => {
            let num = zm1sq
                .scale(a)
                .add(zp1sq.scale(g * g * a * a))
                .add(z2m1.scale(sqrt_a * g * a * k));
            num.div(zm1sq.scale(a).add(zp1sq.scale(g * g)).add(z2m1.scale(sqrt_a * g * k)))
        }
        "highshelf" => {
            let inner = zm1.scale(-(a - 1.0) * a * k).add(zp1.scale(sqrt_a * g * (1.0 - a * a)));
            let d = zm1sq.add(zp1sq.scale(a * g * g)).add(z2m1.scale(sqrt_a * g * k));
            zp1.scale(sqrt_a * g).mul(inner).add(d.scale(a * a)).div(d)
        }
        _ => unreachable!(),
    }
}

/// Each SVF design against fundsp's response for that mode. Lanes carry different
/// cutoffs, resonances and gains, so lane independence is checked too.
#[test]
fn svf_modes_match_fundsp_response() {
    type Ctor = fn(V4, V4, V4, V4) -> SvfCoefs<V4>;
    let modes: [(&str, Ctor); 9] = [
        ("lowpass", |fs, f, q, _| SvfCoefs::lowpass_v(fs, f, q)),
        ("highpass", |fs, f, q, _| SvfCoefs::highpass_v(fs, f, q)),
        ("bandpass", |fs, f, q, _| SvfCoefs::bandpass_v(fs, f, q)),
        ("notch", |fs, f, q, _| SvfCoefs::notch_v(fs, f, q)),
        ("peak", |fs, f, q, _| SvfCoefs::peak_v(fs, f, q)),
        ("allpass", |fs, f, q, _| SvfCoefs::allpass_v(fs, f, q)),
        ("bell", SvfCoefs::bell_v),
        ("lowshelf", SvfCoefs::lowshelf_v),
        ("highshelf", SvfCoefs::highshelf_v),
    ];
    let cutoff = [100.0, 500.0, 2500.0, 9000.0];
    let gain = [0.25, 0.5, 2.0, 4.0];
    let lane_sets = [[0.5, 0.707, 2.0, 5.0], [5.0, 2.0, 0.707, 0.5]];

    for q in lane_sets {
        for (name, ctor) in modes {
            let coefs = ctor(
                V4::splat(FS),
                V4::from_slice(&cutoff),
                V4::from_slice(&q),
                V4::from_slice(&gain),
            );
            let h = impulse_responses(Svf::new(coefs), 1 << 15);
            for lane in 0..4 {
                for w in FREQS {
                    let want = fundsp_svf_response(name, cutoff[lane], q[lane], gain[lane], w);
                    let got = dtft(&h[lane], w);
                    assert!(
                        got.dist(want) < 1e-9 * want.abs().max(1.0),
                        "{name} cutoff {} q {} gain {} w {w}: {got:?} vs {want:?}",
                        cutoff[lane],
                        q[lane],
                        gain[lane]
                    );
                    // The closed-form `FrequencyResponse` of the coefficients agrees too.
                    let r = coefs.response(V4::splat(w));
                    let r = C(r.re.extractv(lane), r.im.extractv(lane));
                    assert!(
                        r.dist(want) < 1e-12 * want.abs().max(1.0),
                        "{name} response cutoff {} q {} w {w}: {r:?} vs {want:?}",
                        cutoff[lane],
                        q[lane]
                    );
                }
            }
        }
    }
}

/// A reference SVF recurrence (TPT, normalized band output),
/// transcribed: normalized band `k * v1` and low `v2` against the ported modes.
#[test]
fn svf_matches_reference_recurrence() {
    let (fs, fc, q) = (48000.0, 1200.0, 4.0);
    let x = noise(2000, 3);

    // prims.svf_coefs and the per-sample update, as written there.
    let g = (std::f64::consts::PI * fc / fs).tan();
    let k = 1.0 / q;
    let a1 = 1.0 / (1.0 + g * (g + k));
    let (a2, a3) = (g * a1, g * g * a1);
    let (mut s1, mut s2) = (0.0, 0.0);
    let (mut band, mut low) = (vec![], vec![]);
    for &xi in &x {
        let v3 = xi - s2;
        let v1 = a1 * s1 + a2 * v3;
        let v2 = s2 + a2 * s1 + a3 * v3;
        s1 = 2.0 * v1 - s1;
        s2 = 2.0 * v2 - s2;
        band.push(k * v1);
        low.push(v2);
    }

    // The reference band output is unit-peak (k v1), while fundsp's bandpass has gain q.
    type S = Vector<f64>;
    let (fsv, f, qv) = (S::splat(fs), S::splat(fc), S::splat(q));
    let mut bp = Svf::bandpass_v(fsv, f, qv);
    let mut lp = Svf::lowpass_v(fsv, f, qv);
    for (n, &xi) in x.iter().enumerate() {
        let (b, l) = (
            bp.tick(S::splat(xi)).extract::<0>() * k,
            lp.tick(S::splat(xi)).extract::<0>(),
        );
        assert!((b - band[n]).abs() < 1e-12, "band sample {n}: {b} vs {}", band[n]);
        assert!((l - low[n]).abs() < 1e-12, "low sample {n}: {l} vs {}", low[n]);
    }
}

/// Per-lane mix of four coefficient sets: lane `q` from `c[q]`.
fn pick<T>(c: [&T; 4], field: fn(&T) -> V4) -> V4 {
    V4::from_slice(&(0..4).map(|q| field(c[q]).extractv(q)).collect::<Vec<_>>())
}

/// First-order designs against fundsp's responses (`filter.rs` `route`, transcribed):
/// Lowpole `(1-c)/(1-c z^-1)`, Highpole `c(1-z^-1)/(1-c z^-1)`, DCBlock
/// `(1-z^-1)/(1-c z^-1)`, Allpole `(eta + z^-1)/(1 + eta z^-1)`, one design per lane.
#[test]
fn first_order_matches_fundsp_response() {
    let (f_lp, f_hp, f_dc, delay) = (500.0, 200.0, 10.0, 0.6);
    let sr = V4::splat(FS);
    let lp = FirstOrderCoefs::lowpole_v(sr, V4::splat(f_lp));
    let hp = FirstOrderCoefs::highpole_v(sr, V4::splat(f_hp));
    let dc = FirstOrderCoefs::dcblock_v(sr, V4::splat(f_dc));
    let ap = FirstOrderCoefs::allpole_v(V4::splat(delay));
    let lanes = [&lp, &hp, &dc, &ap];
    let mixed = FirstOrderCoefs::new(pick(lanes, |c| c.b0), pick(lanes, |c| c.b1), pick(lanes, |c| c.p));
    let h = impulse_responses(FirstOrder::new(mixed), 1 << 15);

    let tau = std::f64::consts::TAU;
    let (c_lp, c_hp) = ((-tau * f_lp / FS).exp(), (-tau * f_hp / FS).exp());
    let c_dc = 1.0 - tau * f_dc / FS;
    let eta = (1.0 - delay) / (1.0 + delay);
    for w in FREQS {
        let z1 = C(w.cos(), -w.sin());
        let one = C::re(1.0);
        let want = [
            C::re(1.0 - c_lp).div(one.sub(z1.scale(c_lp))),
            one.sub(z1).scale(c_hp).div(one.sub(z1.scale(c_hp))),
            one.sub(z1).div(one.sub(z1.scale(c_dc))),
            C::re(eta).add(z1).div(one.add(z1.scale(eta))),
        ];
        for lane in 0..4 {
            let got = dtft(&h[lane], w);
            assert!(
                got.dist(want[lane]) < 1e-9,
                "lane {lane} w {w}: {got:?} vs {:?}",
                want[lane]
            );
        }
    }

    let pi = std::f64::consts::PI;
    assert!((dtft(&h[0], 0.0).0 - 1.0).abs() < 1e-12, "lowpole DC gain");
    assert!(
        (dtft(&h[0], pi).0 - (1.0 - c_lp) / (1.0 + c_lp)).abs() < 1e-12,
        "lowpole Nyquist gain"
    );
    assert!(dtft(&h[1], 0.0).abs() < 1e-12, "highpole DC gain");
    assert!(
        (dtft(&h[1], pi).0 - 2.0 * c_hp / (1.0 + c_hp)).abs() < 1e-12,
        "highpole Nyquist gain"
    );
    assert!(dtft(&h[2], 0.0).abs() < 1e-9, "dcblock DC gain");
    for w in FREQS {
        assert!((dtft(&h[3], w).abs() - 1.0).abs() < 1e-12, "allpole magnitude at w {w}");
    }

    let h = impulse_responses(FirstOrder::new(FirstOrderCoefs::<V4>::bypass_v()), 16);
    assert!(
        h.iter().all(|h| h[0] == 1.0 && h[1..].iter().all(|&v| v == 0.0)),
        "bypass impulse"
    );
}

/// The biquad's Direct Form I against `H(z)` of its coefficients (fundsp's
/// `BiquadCoefs::response`), and each design against the property that defines it:
/// Butterworth -3 dB at the cutoff, cookbook lowpass / highpass gain `q` at the
/// cutoff, bell gain `gain` at the center, resonator white-noise power gain 1/2.
#[test]
fn biquad_designs() {
    let sr = V4::splat(FS);
    let (fc, q, gain) = (
        [150.0, 1000.0, 6000.0, 15000.0],
        [0.6, 1.0, 3.0, 8.0],
        [0.3, 0.7, 1.5, 5.0],
    );
    let (fcv, qv, gv) = (V4::from_slice(&fc), V4::from_slice(&q), V4::from_slice(&gain));
    let designs: [(&str, BiquadCoefs<V4>); 5] = [
        ("butter_lowpass", BiquadCoefs::butter_lowpass_v(sr, fcv)),
        ("lowpass", BiquadCoefs::lowpass_v(sr, fcv, qv)),
        ("highpass", BiquadCoefs::highpass_v(sr, fcv, qv)),
        ("bell", BiquadCoefs::bell_v(sr, fcv, qv, gv)),
        ("resonator", BiquadCoefs::resonator_v(sr, fcv, qv)),
    ];
    let pi = std::f64::consts::PI;
    for (name, c) in designs {
        let h = impulse_responses(Biquad::new(c), 1 << 15);
        for lane in 0..4 {
            let at = |w: f64| dtft(&h[lane], w);
            let e = |v: V4| v.extractv(lane);
            for w in FREQS {
                let (z1, z2) = (C(w.cos(), -w.sin()), C((2.0 * w).cos(), -(2.0 * w).sin()));
                let want = C::re(e(c.b0))
                    .add(z1.scale(e(c.b1)))
                    .add(z2.scale(e(c.b2)))
                    .div(C::re(1.0).add(z1.scale(e(c.a1))).add(z2.scale(e(c.a2))));
                assert!(
                    at(w).dist(want) < 1e-9 * want.abs().max(1.0),
                    "{name} lane {lane} w {w}: DF1 vs H(z)"
                );
            }
            let wc = 2.0 * pi * fc[lane] / FS;
            let tol = 1e-9;
            match name {
                "butter_lowpass" => {
                    assert!(
                        (at(0.0).abs() - 1.0).abs() < tol && at(pi).abs() < tol,
                        "{name} lane {lane}: DC / Nyquist"
                    );
                    assert!(
                        (at(wc).abs() - 0.5f64.sqrt()).abs() < tol,
                        "{name} lane {lane}: -3 dB at cutoff"
                    );
                }
                "lowpass" => assert!(
                    (at(0.0).abs() - 1.0).abs() < tol && (at(wc).abs() - q[lane]).abs() < tol * q[lane],
                    "{name} lane {lane}"
                ),
                "highpass" => assert!(
                    (at(pi).abs() - 1.0).abs() < tol && (at(wc).abs() - q[lane]).abs() < tol * q[lane],
                    "{name} lane {lane}"
                ),
                "bell" => {
                    assert!(
                        (at(wc).abs() - gain[lane]).abs() < tol * gain[lane],
                        "{name} lane {lane}: gain at center"
                    );
                    assert!(
                        (at(0.0).abs() - 1.0).abs() < tol && (at(pi).abs() - 1.0).abs() < tol,
                        "{name} lane {lane}: unity far away"
                    );
                }
                "resonator" => {
                    let power: f64 = h[lane].iter().map(|v| v * v).sum();
                    assert!((power - 0.5).abs() < 1e-9, "{name} lane {lane}: power gain {power}");
                }
                _ => unreachable!(),
            }
        }
    }
}

/// Pinkpass against a reference Kellett filter (
/// scaled by 0.11 where fundsp uses 0.115830421), and
/// against Kellett's accuracy claim: within 0.05 dB of a -3 dB/octave slope from
/// 9.2 Hz to 20 kHz at 44.1 kHz.
#[test]
fn pinkpass_matches_kellett() {
    let x = noise(4000, 13);
    let (mut b0, mut b1, mut b2, mut b3, mut b4, mut b5, mut b6) = (0.0f64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let mut pink = Pinkpass::<Vector<f64>>::new();
    for (n, &w) in x.iter().enumerate() {
        b0 = 0.99886 * b0 + w * 0.0555179;
        b1 = 0.99332 * b1 + w * 0.0750759;
        b2 = 0.96900 * b2 + w * 0.1538520;
        b3 = 0.86650 * b3 + w * 0.3104856;
        b4 = 0.55000 * b4 + w * 0.5329522;
        b5 = -0.7616 * b5 - w * 0.0168980;
        let want = (b0 + b1 + b2 + b3 + b4 + b5 + b6 + w * 0.5362) * 0.11 * (0.115830421 / 0.11);
        b6 = w * 0.115926;
        let got = pink.tick(Vector::<f64>::splat(w)).extract::<0>();
        assert!((got - want).abs() < 1e-13, "sample {n}: {got} vs {want}");
    }

    let h = impulse_responses(Pinkpass::<V4>::new(), 1 << 16);
    let fs = 44100.0;
    let dev: Vec<f64> = (0..64)
        .map(|i| {
            let f = 9.2 * (20000.0f64 / 9.2).powf(i as f64 / 63.0);
            20.0 * (dtft(&h[0], std::f64::consts::TAU * f / fs).abs() * f.sqrt()).log10()
        })
        .collect();
    let mean = dev.iter().sum::<f64>() / dev.len() as f64;
    assert!(
        dev.iter().all(|d| (d - mean).abs() < 0.05),
        "pink slope deviation: {:?}",
        dev.iter().map(|d| d - mean).collect::<Vec<_>>()
    );
}

/// A reference direct path, transcribed:
/// ground highpass, then the two air-table sections, against a three-section chain.
#[test]
fn chain_matches_reference_direct_path() {
    let ah = (-2.0 * std::f64::consts::PI * 150.0 / 48000.0).exp();
    let c = [0.6, 0.1, 0.3, 0.7, 0.05, 0.25];
    let x = noise(3000, 5);

    let (mut y, mut hp, mut xp, mut s1, mut hp1) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let mut want = vec![];
    for &xi in &x {
        hp = ah * (hp + xi - xp);
        xp = xi;
        let s1n = c[0] * hp + c[1] * hp1 + c[2] * s1;
        hp1 = hp;
        y = c[3] * s1n + c[4] * s1 + c[5] * y;
        s1 = s1n;
        want.push(y);
    }

    type S = Vector<f64>;
    let sp = S::splat;
    let mut chain = (
        FirstOrder::new(FirstOrderCoefs::<S>::highpole_coeff_v(sp(ah))),
        FirstOrder::new(FirstOrderCoefs::new(sp(c[0]), sp(c[1]), sp(c[2]))),
        FirstOrder::new(FirstOrderCoefs::new(sp(c[3]), sp(c[4]), sp(c[5]))),
    );
    for (n, &xi) in x.iter().enumerate() {
        let got = chain.tick(sp(xi)).extract::<0>();
        assert!((got - want[n]).abs() < 1e-13, "sample {n}: {got} vs {}", want[n]);
    }
}

/// `process_block` over `[T][G]` against each voice run alone through the same filter at
/// one lane. Five filter vectors, so each tile width also leaves a remainder: an SVF
/// (tile 4), two one-poles (tile 2), three one-poles (tile 1).
macro_rules! block_suite {
    ($name:ident, $v:ty, $e:ty, $tol:expr) => {
        #[test]
        fn $name() {
            type V = $v;
            type S = Vector<$e>;
            let lanes = V::LANES;
            let (nv, rows) = (5, 37);
            let g = nv * lanes;
            let freq = |voice: usize| (200.0 + 450.0 * voice as f64) as $e;
            let res = |voice: usize| (0.6 + 0.05 * voice as f64) as $e;
            let col = |j: usize, f: &dyn Fn(usize) -> $e| V::from_slice(&(0..lanes).map(|q| f(j * lanes + q)).collect::<Vec<$e>>());
            let input: Vec<$e> = noise(rows * g, 9).into_iter().map(|v| v as $e).collect();
            let fs = FS as $e;

            // Runs the bank, then each voice alone. `make` builds one filter from the
            // sample rate and per-lane parameter vectors.
            macro_rules! check {
                ($make:expr) => {{
                    let mut filters: Vec<_> = (0..nv).map(|j| $make(V::splat(fs), col(j, &freq), col(j, &res))).collect();
                    let mut buf = input.clone();
                    process_block::<V, _>(&mut filters, &mut buf);
                    for voice in 0..g {
                        let mut one = $make(S::splat(fs), S::splat(freq(voice)), S::splat(res(voice)));
                        for t in 0..rows {
                            let want = one.tick(S::splat(input[t * g + voice])).extract::<0>() as f64;
                            let got = buf[t * g + voice] as f64;
                            assert!((got - want).abs() < $tol, "voice {voice} row {t}: {got} vs {want}");
                        }
                    }
                }};
            }

            fn svf<W: thermite::math::TranscendentalMath>(fs: W, f: W, q: W) -> Svf<W> {
                Svf::new(SvfCoefs::bandpass_v(fs, f, q))
            }
            fn pair<W: thermite::math::TranscendentalMath>(fs: W, f: W, _: W) -> (FirstOrder<W>, FirstOrder<W>) {
                (FirstOrder::highpole_v(fs, f), FirstOrder::lowpole_v(fs, f + f))
            }
            fn triple<W: thermite::math::TranscendentalMath>(fs: W, f: W, q: W) -> (FirstOrder<W>, FirstOrder<W>, FirstOrder<W>) {
                let (a, b) = pair(fs, f, q);
                (a, b, FirstOrder::new(FirstOrderCoefs::lowpole_v(fs, f * q)))
            }
            assert_eq!(<Svf<V> as Node<V>>::TILE, 4);
            assert_eq!(<(FirstOrder<V>, FirstOrder<V>) as Node<V>>::TILE, 2);
            assert_eq!(<(FirstOrder<V>, FirstOrder<V>, FirstOrder<V>) as Node<V>>::TILE, 1);
            check!(svf);
            check!(pair);
            check!(triple);
        }
    };
}

block_suite!(block_scalar_f32x4, thermite::backend::scalar::f32x4, f32, 1e-5);
block_suite!(block_scalar_f64x4, thermite::backend::scalar::f64x4, f64, 1e-13);
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
block_suite!(block_x86_v3_f32x8, thermite::backend::x86_v3::f32x8, f32, 1e-5);
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
block_suite!(block_x86_v3_f64x4, thermite::backend::x86_v3::f64x4, f64, 1e-13);

/// Every design in scalar storage (`lowpass::<I>`, computed in ISA `I`'s 1-lane register)
/// against the same design in vector storage (`lowpass_v`, the same scalars broadcast into
/// `V` of that ISA): both evaluate the same per-lane arithmetic, so the coefficients agree
/// bitwise and so does the filter output on a vector run.
macro_rules! storage_suite {
    ($name:ident, $v:ty, $isa:ty, $e:ty) => {
        #[test]
        fn $name() {
            use thermite_dsp::filter::{Comb, CombCoefs, Svf4};
            use thermite_dsp::node::Owned;
            type V = $v;
            type I = $isa;
            type E = $e;
            let lanes = V::LANES;
            let input: Vec<V> = noise(64 * lanes, 23)
                .chunks(lanes)
                .map(|c| V::from_slice(&c.iter().map(|&v| v as E).collect::<Vec<E>>()))
                .collect();
            fn same<A: Node<V>, B: Node<V>>(mut a: A, mut b: B, input: &[V], what: &str) {
                for (n, &x) in input.iter().enumerate() {
                    let (ya, yb) = (a.tick(x), b.tick(x));
                    for lane in 0..V::LANES {
                        let (p, q) = (ya.extractv(lane), yb.extractv(lane));
                        assert!(p.to_bits() == q.to_bits(), "{what} sample {n} lane {lane}: {p} vs {q}");
                    }
                }
            }
            let (sr, fc, q, g, bw): (E, E, E, E, E) = (48000.0, 1234.5, 0.9, 1.7, 300.0);

            same(Biquad::<V, E>::lowpass::<I>(sr, fc, q), Biquad::<V>::lowpass_v(sr, fc, q), &input, "biquad lowpass");
            same(Biquad::<V, E>::highpass::<I>(sr, fc, q), Biquad::<V>::highpass_v(sr, fc, q), &input, "biquad highpass");
            same(Biquad::<V, E>::butter_lowpass::<I>(sr, fc), Biquad::<V>::butter_lowpass_v(sr, fc), &input, "biquad butter_lowpass");
            same(Biquad::<V, E>::resonator::<I>(sr, fc, q), Biquad::<V>::resonator_v(sr, fc, q), &input, "biquad resonator");
            same(Biquad::<V, E>::bell::<I>(sr, fc, q, g), Biquad::<V>::bell_v(sr, fc, q, g), &input, "biquad bell");
            same(Biquad::<V, E>::bandpass::<I>(sr, fc, q), Biquad::<V>::bandpass_v(sr, fc, q), &input, "biquad bandpass");
            same(Biquad::<V, E>::notch::<I>(sr, fc, q), Biquad::<V>::notch_v(sr, fc, q), &input, "biquad notch");
            same(Biquad::<V, E>::allpass::<I>(sr, fc, q), Biquad::<V>::allpass_v(sr, fc, q), &input, "biquad allpass");
            same(Biquad::<V, E>::lowshelf::<I>(sr, fc, q, g), Biquad::<V>::lowshelf_v(sr, fc, q, g), &input, "biquad lowshelf");
            same(Biquad::<V, E>::highshelf::<I>(sr, fc, q, g), Biquad::<V>::highshelf_v(sr, fc, q, g), &input, "biquad highshelf");
            let [s0, s1] = BiquadCoefs::<E>::butter_bandpass::<I>(sr, fc, 2.0 * fc);
            let [v0, v1] = BiquadCoefs::<V>::butter_bandpass_v(sr, fc, 2.0 * fc);
            same((Biquad::<V, E>::new(s0), Biquad::<V, E>::new(s1)), (Biquad::new(v0), Biquad::new(v1)), &input, "biquad butter_bandpass");
            let (wq, wv) = (BiquadCoefs::<E>::bandwidth_q::<I>(sr, fc, 1.5), BiquadCoefs::<V>::bandwidth_q_v(sr, fc, 1.5));
            assert!(wq.to_bits() == wv.extract::<0>().to_bits(), "bandwidth_q: {wq} vs {}", wv.extract::<0>());

            same(Svf::<V, E>::lowpass::<I>(sr, fc, q), Svf::<V>::lowpass_v(sr, fc, q), &input, "svf lowpass");
            same(Svf::<V, E>::highpass::<I>(sr, fc, q), Svf::<V>::highpass_v(sr, fc, q), &input, "svf highpass");
            same(Svf::<V, E>::bandpass::<I>(sr, fc, q), Svf::<V>::bandpass_v(sr, fc, q), &input, "svf bandpass");
            same(Svf::<V, E>::notch::<I>(sr, fc, q), Svf::<V>::notch_v(sr, fc, q), &input, "svf notch");
            same(Svf::<V, E>::peak::<I>(sr, fc, q), Svf::<V>::peak_v(sr, fc, q), &input, "svf peak");
            same(Svf::<V, E>::allpass::<I>(sr, fc, q), Svf::<V>::allpass_v(sr, fc, q), &input, "svf allpass");
            same(Svf::<V, E>::bell::<I>(sr, fc, q, g), Svf::<V>::bell_v(sr, fc, q, g), &input, "svf bell");
            same(Svf::<V, E>::lowshelf::<I>(sr, fc, q, g), Svf::<V>::lowshelf_v(sr, fc, q, g), &input, "svf lowshelf");
            same(Svf::<V, E>::highshelf::<I>(sr, fc, q, g), Svf::<V>::highshelf_v(sr, fc, q, g), &input, "svf highshelf");
            same(
                Svf::<V, E>::new(SvfCoefs::notch_bw::<I>(sr, fc, bw)),
                Svf::new(SvfCoefs::<V>::notch_bw_v(sr, fc, bw)),
                &input,
                "svf notch_bw",
            );
            same(
                Svf::<V, E>::new(SvfCoefs::bandpass_bw::<I>(sr, fc, bw)),
                Svf::new(SvfCoefs::<V>::bandpass_bw_v(sr, fc, bw)),
                &input,
                "svf bandpass_bw",
            );
            same(
                Svf::<V, E>::new(SvfCoefs::general::<I>(0.3, 0.7, 0.25, -0.5, 1.5)),
                Svf::new(SvfCoefs::<V>::general_v(0.3 as E, 0.7 as E, 0.25 as E, -0.5 as E, 1.5 as E)),
                &input,
                "svf general",
            );
            same(Svf4::<V, E>::lowpass::<I>(sr, fc, q), Svf4::<V>::lowpass_v(sr, fc, q), &input, "svf4 lowpass");
            same(Svf4::<V, E>::highpass::<I>(sr, fc, q), Svf4::<V>::highpass_v(sr, fc, q), &input, "svf4 highpass");
            same(Svf4::<V, E>::bandpass::<I>(sr, fc, q), Svf4::<V>::bandpass_v(sr, fc, q), &input, "svf4 bandpass");

            same(FirstOrder::<V, E>::lowpole::<I>(sr, fc), FirstOrder::<V>::lowpole_v(sr, fc), &input, "lowpole");
            same(FirstOrder::<V, E>::highpole::<I>(sr, fc), FirstOrder::<V>::highpole_v(sr, fc), &input, "highpole");
            same(FirstOrder::<V, E>::dcblock::<I>(sr, fc), FirstOrder::<V>::dcblock_v(sr, fc), &input, "dcblock");
            same(FirstOrder::<V, E>::ou::<I>(sr, 0.01), FirstOrder::<V>::ou_v(sr, 0.01 as E), &input, "ou");
            let c: E = 0.6;
            same(
                FirstOrder::<V, E>::new(FirstOrderCoefs::lowpole_coeff::<I>(c)),
                FirstOrder::new(FirstOrderCoefs::<V>::lowpole_coeff_v(c)),
                &input,
                "lowpole_coeff",
            );
            same(
                FirstOrder::<V, E>::new(FirstOrderCoefs::highpole_coeff::<I>(c)),
                FirstOrder::new(FirstOrderCoefs::<V>::highpole_coeff_v(c)),
                &input,
                "highpole_coeff",
            );
            same(
                FirstOrder::<V, E>::new(FirstOrderCoefs::dcblock_coeff::<I>(c)),
                FirstOrder::new(FirstOrderCoefs::<V>::dcblock_coeff_v(c)),
                &input,
                "dcblock_coeff",
            );
            same(
                FirstOrder::<V, E>::new(FirstOrderCoefs::allpole::<I>(c)),
                FirstOrder::new(FirstOrderCoefs::<V>::allpole_v(c)),
                &input,
                "allpole",
            );
            same(
                FirstOrder::<V, E>::new(FirstOrderCoefs::bypass()),
                FirstOrder::new(FirstOrderCoefs::<V>::bypass_v()),
                &input,
                "bypass",
            );

            for pass_zero in [false, true] {
                let n = 7;
                same(
                    Owned::<V, _>::new(Comb::<V, E>::new(CombCoefs::notch::<I>(q * 20.0, pass_zero), n)),
                    Owned::<V, _>::new(Comb::new(CombCoefs::<V>::notch_v(q * 20.0, pass_zero), n)),
                    &input,
                    "comb notch",
                );
                same(
                    Owned::<V, _>::new(Comb::<V, E>::new(CombCoefs::peak::<I>(q * 20.0, pass_zero), n)),
                    Owned::<V, _>::new(Comb::new(CombCoefs::<V>::peak_v(q * 20.0, pass_zero), n)),
                    &input,
                    "comb peak",
                );
            }
        }
    };
}

storage_suite!(storage_scalar_f64x4, thermite::backend::scalar::f64x4, thermite::backend::scalar::Scalar, f64);
storage_suite!(storage_scalar_f32x4, thermite::backend::scalar::f32x4, thermite::backend::scalar::Scalar, f32);
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
storage_suite!(storage_x86_v3_f64x4, thermite::backend::x86_v3::f64x4, thermite::backend::x86_v3::X86V3, f64);
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
storage_suite!(storage_x86_v3_f32x8, thermite::backend::x86_v3::f32x8, thermite::backend::x86_v3::X86V3, f32);

/// Scalar coefficients promoted to `Dual` storage run the same filter: the value part of a
/// `Dual` run matches the plain run exactly (the primal part takes the same operations,
/// the coefficients' derivative parts are zero), and the derivative part, with the input's
/// derivative set to a second signal `u`, is the filter's response to `u` (the filter is
/// linear in its input), checked against a central difference of plain runs.
#[test]
fn promoted_coefficients_run_on_dual() {
    use thermite::into_vector::Promote;
    use thermite_dsp::filter::Svf4;
    use thermite_dual::Dual;
    type I = thermite::backend::scalar::Scalar;
    type D = Dual<V4, 1>;
    let to_v = |v: Vec<f64>| -> Vec<V4> { v.chunks(4).map(V4::from_slice).collect() };
    let (x, u) = (to_v(noise(4 * 400, 31)), to_v(noise(4 * 400, 32)));
    let h = 1e-3;
    fn check<N: Node<V4> + Copy, M: Node<D>>(plain: N, mut dual: M, x: &[V4], u: &[V4], h: f64, what: &str) {
        let run = |s: f64| -> Vec<V4> {
            let mut f = plain;
            x.iter().zip(u).map(|(&x, &u)| f.tick(V4::splat(s).mul_adde(u, x))).collect()
        };
        let (at, hi, lo) = (run(0.0), run(h), run(-h));
        let scale = hi.iter().chain(&lo).fold(0.0f64, |m, v| (0..4).fold(m, |m, l| m.max(v.extractv(l).abs())));
        for n in 0..x.len() {
            let y = dual.tick(D { re: x[n], dual: [u[n]] });
            for l in 0..4 {
                assert!(y.re.extractv(l).to_bits() == at[n].extractv(l).to_bits(), "{what} value, sample {n} lane {l}");
                let want = (hi[n].extractv(l) - lo[n].extractv(l)) / (2.0 * h);
                // A linear filter has no truncation error. Each run's rounding is ~1e-16 of
                // `scale`, divided by 2h.
                assert!(
                    (y.dual[0].extractv(l) - want).abs() <= 1e-12 * scale / h,
                    "{what} derivative, sample {n} lane {l}: {} vs {want}",
                    y.dual[0].extractv(l)
                );
            }
        }
    }

    let b = BiquadCoefs::<f64>::bell::<I>(FS, 900.0, 1.2, 2.5);
    let bd: BiquadCoefs<D> = Promote::<V4>::promote::<D>(&b);
    check(Biquad::<V4, f64>::new(b), Biquad::<D>::new(bd), &x, &u, h, "biquad");

    let s = SvfCoefs::<f64>::lowshelf::<I>(FS, 400.0, 0.7, 0.5);
    let sd: SvfCoefs<D> = Promote::<V4>::promote::<D>(&s);
    check(Svf::<V4, f64>::new(s), Svf::<D>::new(sd), &x, &u, h, "svf");
    let s4 = Svf4::<V4, f64>::lowpass::<I>(FS, 2000.0, 1.0);
    let s4d = Svf4::<D>::new(
        Promote::<V4>::promote::<D>(&s4.stages[0].coefs),
        Promote::<V4>::promote::<D>(&s4.stages[1].coefs),
    );
    check(s4, s4d, &x, &u, h, "svf4");

    let f = FirstOrderCoefs::<f64>::highpole::<I>(FS, 300.0);
    let fd: FirstOrderCoefs<D> = Promote::<V4>::promote::<D>(&f);
    check(FirstOrder::<V4, f64>::new(f), FirstOrder::<D>::new(fd), &x, &u, h, "first order");
}

/// The SVF lowpass over `Dual`: each output sample's derivative with respect to the
/// cutoff, against a central difference of plain runs.
#[test]
fn dual_cutoff_derivative() {
    use thermite_dual::Dual;
    type D = Dual<V4, 1>;

    let (f, q) = ([300.0, 1200.0, 4000.0, 9000.0], [0.7, 1.5, 3.0, 0.5]);
    let x = noise(300, 11);
    let run = |df: f64| -> Vec<V4> {
        let fv = V4::from_slice(&f.map(|v| v + df));
        let mut s = Svf::new(SvfCoefs::<V4>::lowpass_v(V4::splat(FS), fv, V4::from_slice(&q)));
        x.iter().map(|&xi| s.tick(V4::splat(xi))).collect()
    };

    let constant = |v: V4| D {
        re: v,
        dual: [V4::ZERO],
    };
    let fd = D {
        re: V4::from_slice(&f),
        dual: [V4::ONE],
    };
    let mut s = Svf::new(SvfCoefs::<D>::lowpass_v(
        constant(V4::splat(FS)),
        fd,
        constant(V4::from_slice(&q)),
    ));
    let ys: Vec<D> = x.iter().map(|&xi| s.tick(constant(V4::splat(xi)))).collect();

    // Derivatives are per Hz (~1e-4 here). h = 1e-3 Hz keeps the central difference's
    // rounding near 1e-13 and its truncation far below that.
    let h = 1e-3;
    let (hi, lo, at) = (run(h), run(-h), run(0.0));
    for n in 0..x.len() {
        for lane in 0..4 {
            let want = (hi[n].extractv(lane) - lo[n].extractv(lane)) / (2.0 * h);
            let (re, d) = (ys[n].re.extractv(lane), ys[n].dual[0].extractv(lane));
            assert!(
                (re - at[n].extractv(lane)).abs() < 1e-14,
                "sample {n} lane {lane} value"
            );
            assert!(
                (d - want).abs() < 1e-7 * want.abs() + 1e-10,
                "sample {n} lane {lane}: d/dcutoff {d} vs {want}"
            );
        }
    }
}

/// The impulse response of a one-pole at `p` (`y = p y1 + x`) in f32 is `p^n` until it
/// underflows. With `p = 1/2` that is exact: `2^-n`, normal up to `n = 126` and
/// subnormal for `127 <= n <= 149`. The flushed state must never be subnormal under
/// `FlushToZero` (which then reaches exactly 0 from `n = 127`) or `Crush` (whose grid
/// step is `2^-125`, so values stay normal or zero), and must pass through every
/// subnormal power under `Preserve` and `Ignore` (no hardware flush on this thread).
#[test]
fn denormal_policies_on_feedback_state() {
    use thermite::math::policy::policies::{CrushDenormals, IgnoreDenormals, PreserveDenormals};
    use thermite::math::policy::{DefaultPolicy, DenormalBehavior, Policy, PolicyParameters};

    type F8 = thermite::backend::scalar::f32x8;
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    struct FlushToZero;
    impl Policy for FlushToZero {
        const POLICY: PolicyParameters = PolicyParameters {
            denormal_behavior: DenormalBehavior::FlushToZero,
            ..DefaultPolicy::POLICY
        };
    }

    fn run<P: Policy>() -> Vec<f32> {
        let mut f = FirstOrder::new(FirstOrderCoefs::new(F8::ONE, F8::ZERO, F8::splat(0.5)));
        (0..200)
            .map(|n| f.tick_p::<P>(F8::splat(if n == 0 { 1.0 } else { 0.0 })).extractv(0))
            .collect()
    }
    let subnormal = |y: &[f32]| y.iter().filter(|v| v.is_subnormal()).count();

    let ftz = run::<FlushToZero>();
    assert_eq!(subnormal(&ftz), 0);
    for (n, &y) in ftz.iter().enumerate() {
        let want = if n <= 126 { (-(n as f32)).exp2() } else { 0.0 };
        assert_eq!(y, want, "FlushToZero sample {n}");
    }
    assert_eq!(subnormal(&run::<CrushDenormals<DefaultPolicy>>()), 0, "Crush");
    for (name, y) in [
        ("Preserve", run::<PreserveDenormals<DefaultPolicy>>()),
        ("Ignore", run::<IgnoreDenormals<DefaultPolicy>>()),
    ] {
        assert_eq!(subnormal(&y), 149 - 127 + 1, "{name}");
        assert_eq!(y[149], f32::from_bits(1), "{name}: 2^-149");
    }
}

/// Deterministic values in [-1, 1) (xorshift).
fn fir_input(n: usize, seed: u64) -> Vec<f64> {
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

/// `Fir` against fundsp's `Fir::tick` (`fir.rs:57-69`) transcribed in f64: shift the
/// register left, append the input, sum `w[i] v[i]`. Per-lane weights. The only
/// difference is FMA rounding in the 5-term sum (a few ulps of the sum of |w v|).
#[test]
fn fir_matches_fundsp() {
    let w = [
        [0.1, -0.3, 0.5, 0.25, 0.05],
        [1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 1.0],
        [0.2, 0.2, 0.2, 0.2, 0.2],
    ];
    let weights: [V4; 5] = core::array::from_fn(|i| V4::from_slice(&[w[0][i], w[1][i], w[2][i], w[3][i]]));
    let mut fir = thermite_dsp::filter::Fir::new(weights);
    let x = fir_input(300, 7);
    let mut v = [[0.0f64; 5]; 4];
    for (n, &xn) in x.iter().enumerate() {
        let got = fir.tick(V4::splat(xn));
        for lane in 0..4 {
            for i in 0..4 {
                v[lane][i] = v[lane][i + 1];
            }
            v[lane][4] = xn;
            let want: f64 = (0..5).map(|i| w[lane][i] * v[lane][i]).sum();
            assert!((got.extractv(lane) - want).abs() < 1e-15, "n {n} lane {lane}");
        }
    }
}

/// fundsp's `fir3(gain)` (`prelude.rs:863-867`): its response
/// `beta + alpha e^-jw + beta e^-2jw` has magnitude `alpha + 2 beta cos(w)`, so 1 at DC
/// (`alpha + 2 beta = 1`) and `alpha - 2 beta = gain` at Nyquist, where the one-sample
/// group delay flips the sign: an alternating input `s_n` comes out as `s_{n-1} gain`.
/// Both settle exactly once the 2-sample history fills.
#[test]
fn fir3_gains_at_dc_and_nyquist() {
    let gain = V4::from_slice(&[0.0, 0.5, -0.25, 1.0]);
    let (mut dc, mut ny) = (thermite_dsp::filter::fir3(gain), thermite_dsp::filter::fir3(gain));
    for n in 0..8 {
        let s = if n % 2 == 0 { 1.0 } else { -1.0 };
        let (d, y) = (dc.tick(V4::ONE), ny.tick(V4::splat(s)));
        if n >= 2 {
            for lane in 0..4 {
                assert!((d.extractv(lane) - 1.0).abs() < 1e-15, "dc n {n} lane {lane}");
                assert!(
                    (y.extractv(lane) + s * gain.extractv(lane)).abs() < 1e-15,
                    "nyquist n {n} lane {lane}"
                );
            }
        }
    }
}

/// The filter shortcuts (`Svf::lowpass`, `Biquad::bell`, `FirstOrder::lowpole`, ...)
/// hold exactly the coefficients of the design they name.
#[test]
fn filter_shortcuts_match_designs() {
    let fs = V4::splat(48_000.0);
    let f = V4::from_slice(&[40.0, 440.0, 3000.0, 15_000.0]);
    let q = V4::from_slice(&[0.5, 0.707, 2.0, 10.0]);
    let g = V4::from_slice(&[0.25, 0.5, 2.0, 4.0]);
    let svf = |a: Svf<V4>, b: SvfCoefs<V4>| {
        let c = a.coefs;
        assert_eq!(
            [c.a1, c.a2, c.a3, c.m0, c.m1, c.m2],
            [b.a1, b.a2, b.a3, b.m0, b.m1, b.m2]
        );
    };
    svf(Svf::lowpass_v(fs, f, q), SvfCoefs::lowpass_v(fs, f, q));
    svf(Svf::highpass_v(fs, f, q), SvfCoefs::highpass_v(fs, f, q));
    svf(Svf::bandpass_v(fs, f, q), SvfCoefs::bandpass_v(fs, f, q));
    svf(Svf::notch_v(fs, f, q), SvfCoefs::notch_v(fs, f, q));
    svf(Svf::peak_v(fs, f, q), SvfCoefs::peak_v(fs, f, q));
    svf(Svf::allpass_v(fs, f, q), SvfCoefs::allpass_v(fs, f, q));
    svf(Svf::bell_v(fs, f, q, g), SvfCoefs::bell_v(fs, f, q, g));
    svf(Svf::lowshelf_v(fs, f, q, g), SvfCoefs::lowshelf_v(fs, f, q, g));
    svf(Svf::highshelf_v(fs, f, q, g), SvfCoefs::highshelf_v(fs, f, q, g));

    let biquad = |a: Biquad<V4>, b: BiquadCoefs<V4>| {
        let c = a.coefs;
        assert_eq!([c.a1, c.a2, c.b0, c.b1, c.b2], [b.a1, b.a2, b.b0, b.b1, b.b2]);
    };
    biquad(Biquad::lowpass_v(fs, f, q), BiquadCoefs::lowpass_v(fs, f, q));
    biquad(Biquad::highpass_v(fs, f, q), BiquadCoefs::highpass_v(fs, f, q));
    biquad(Biquad::butter_lowpass_v(fs, f), BiquadCoefs::butter_lowpass_v(fs, f));
    biquad(Biquad::resonator_v(fs, f, q), BiquadCoefs::resonator_v(fs, f, q));
    biquad(Biquad::bell_v(fs, f, q, g), BiquadCoefs::bell_v(fs, f, q, g));

    let first = |a: FirstOrder<V4>, b: FirstOrderCoefs<V4>| {
        let c = a.coefs;
        assert_eq!([c.b0, c.b1, c.p], [b.b0, b.b1, b.p]);
    };
    first(FirstOrder::lowpole_v(fs, f), FirstOrderCoefs::lowpole_v(fs, f));
    first(FirstOrder::highpole_v(fs, f), FirstOrderCoefs::highpole_v(fs, f));
    first(FirstOrder::dcblock_v(fs, f), FirstOrderCoefs::dcblock_v(fs, f));
    first(FirstOrder::ou_v(fs, g), FirstOrderCoefs::ou_v(fs, g));
}

/// `c`'s response at `w` in `lane`, as a [`C`].
fn response_lane<F: FrequencyResponse<V4>>(c: &F, w: f64, lane: usize) -> C {
    let h = c.response(V4::splat(w));
    C(h.re.extractv(lane), h.im.extractv(lane))
}

/// [`FrequencyResponse`] against the DTFT of each filter's own impulse response, a
/// different design per lane.
#[test]
fn frequency_response_matches_impulse_response() {
    let sr = V4::splat(FS);
    let fc = V4::from_slice(&[150.0, 1000.0, 6000.0, 15000.0]);
    let q = V4::from_slice(&[0.6, 1.0, 3.0, 8.0]);
    let g = V4::from_slice(&[0.3, 0.7, 1.5, 5.0]);
    let biquads = [
        ("lowpass", BiquadCoefs::<V4>::lowpass_v(sr, fc, q)),
        ("highpass", BiquadCoefs::highpass_v(sr, fc, q)),
        ("bell", BiquadCoefs::bell_v(sr, fc, q, g)),
        ("resonator", BiquadCoefs::resonator_v(sr, fc, q)),
    ];
    for (name, c) in biquads {
        let h = impulse_responses(Biquad::new(c), 1 << 15);
        for w in FREQS {
            for lane in 0..4 {
                let (got, want) = (response_lane(&c, w, lane), dtft(&h[lane], w));
                assert!(
                    got.dist(want) < 1e-9 * want.abs().max(1.0),
                    "{name} lane {lane} w {w}: {got:?} vs {want:?}"
                );
            }
        }
    }

    let lp = FirstOrderCoefs::lowpole_v(sr, V4::splat(500.0));
    let hp = FirstOrderCoefs::highpole_v(sr, V4::splat(200.0));
    let dc = FirstOrderCoefs::dcblock_v(sr, V4::splat(10.0));
    let ap = FirstOrderCoefs::allpole_v(V4::splat(0.6));
    let lanes = [&lp, &hp, &dc, &ap];
    let c = FirstOrderCoefs::new(pick(lanes, |c| c.b0), pick(lanes, |c| c.b1), pick(lanes, |c| c.p));
    let h = impulse_responses(FirstOrder::new(c), 1 << 15);
    for w in FREQS {
        for lane in 0..4 {
            let (got, want) = (response_lane(&c, w, lane), dtft(&h[lane], w));
            assert!(
                got.dist(want) < 1e-9 * want.abs().max(1.0),
                "first order lane {lane} w {w}: {got:?} vs {want:?}"
            );
        }
    }
}

/// Cascades multiply: the two Butterworth bandpass sections as an array against the
/// closed-form magnitude on [`BiquadCoefs::butter_bandpass`], and a (first-order,
/// biquad) pair against the DTFT of the same pair chained in the time domain.
#[test]
fn frequency_response_cascades() {
    let pi = std::f64::consts::PI;
    let sr = V4::splat(FS);
    let (lo, hi) = (300.0, 3000.0);
    let sections = BiquadCoefs::<V4>::butter_bandpass_v(sr, V4::splat(lo), V4::splat(hi));
    let (wl, wh) = ((pi * lo / FS).tan(), (pi * hi / FS).tan());
    for w in FREQS {
        let t = (w / 2.0).tan();
        let x = (t * t - wl * wh) / (t * (wh - wl));
        let want = (1.0 / (1.0 + x.powi(4))).sqrt();
        let got = response_lane(&sections, w, 0).abs();
        assert!((got - want).abs() < 1e-12, "bandpass w {w}: {got} vs {want}");
    }

    let pair = (
        FirstOrderCoefs::<V4>::lowpole_v(sr, V4::splat(2000.0)),
        BiquadCoefs::<V4>::bell_v(sr, V4::splat(700.0), V4::splat(2.0), V4::splat(3.0)),
    );
    let h = impulse_responses((FirstOrder::new(pair.0), Biquad::new(pair.1)), 1 << 15);
    for w in FREQS {
        let (got, want) = (response_lane(&pair, w, 0), dtft(&h[0], w));
        assert!(
            got.dist(want) < 1e-9 * want.abs().max(1.0),
            "pair w {w}: {got:?} vs {want:?}"
        );
    }
}

/// `apply_bins` (lanes as channels, a different filter per lane) and `apply_split`
/// (lanes as consecutive bins, one filter) against each bin times the DTFT of the
/// impulse response at `$\omega_k = 2\pi k / n$`. 33 bins leave a ragged tail of one.
#[test]
fn apply_spectra_match_bin_products() {
    let tau = std::f64::consts::TAU;
    let n = 64;
    let bins = n / 2 + 1;
    let sr = V4::splat(FS);
    let (xr, xi) = (noise(4 * bins, 1), noise(4 * bins, 2));

    let mixed = BiquadCoefs::<V4>::bell_v(
        sr,
        V4::from_slice(&[150.0, 1000.0, 6000.0, 15000.0]),
        V4::from_slice(&[0.6, 1.0, 3.0, 8.0]),
        V4::from_slice(&[0.3, 0.7, 1.5, 5.0]),
    );
    let h = impulse_responses(Biquad::new(mixed), 1 << 15);
    let mut spectrum = Vec::new();
    for k in 0..bins {
        let lane = |x: &[f64]| V4::from_slice(&[x[k], x[bins + k], x[2 * bins + k], x[3 * bins + k]]);
        spectrum.push(Complex { re: lane(&xr), im: lane(&xi) });
    }
    mixed.apply_bins(&mut spectrum, n);
    for k in 0..bins {
        for q in 0..4 {
            let x = C(xr[q * bins + k], xi[q * bins + k]);
            let want = x.mul(dtft(&h[q], tau * k as f64 / n as f64));
            let got = C(spectrum[k].re.extractv(q), spectrum[k].im.extractv(q));
            assert!(got.dist(want) < 1e-9 * want.abs().max(1.0), "apply_bins bin {k} lane {q}");
        }
    }

    let uniform = BiquadCoefs::<V4>::bell_v(sr, V4::splat(1000.0), V4::splat(1.0), V4::splat(0.7));
    let h = impulse_responses(Biquad::new(uniform), 1 << 15);
    let (mut re, mut im) = (xr[..bins].to_vec(), xi[..bins].to_vec());
    FrequencyResponse::<V4>::apply_split(&uniform, &mut re, &mut im, n);
    for k in 0..bins {
        let want = C(xr[k], xi[k]).mul(dtft(&h[0], tau * k as f64 / n as f64));
        assert!(
            C(re[k], im[k]).dist(want) < 1e-9 * want.abs().max(1.0),
            "apply_split bin {k}"
        );
    }
}

/// Bin multiplication through a real FFT equals time-domain filtering when the frame is
/// zero-padded past the decay of the impulse response.
#[cfg(feature = "realfft")]
#[test]
fn split_spectrum_filtering_matches_time_domain() {
    use thermite_dsp::conv::{FftBackend, RealFft};

    let (len, n) = (256, 4096);
    let x = noise(len, 3);
    let c = BiquadCoefs::<V4>::lowpass_v(V4::splat(FS), V4::splat(1000.0), V4::splat(0.707));

    let mut frame = x.clone();
    frame.resize(n, 0.0);
    let mut f = Biquad::new(c);
    let want: Vec<f64> = frame.iter().map(|&v| f.tick(V4::splat(v)).extractv(0)).collect();

    let mut fft = RealFft::<f64>::new(n);
    let (mut re, mut im) = (vec![0.0; n / 2 + 1], vec![0.0; n / 2 + 1]);
    fft.forward(&frame, &mut re, &mut im);
    FrequencyResponse::<V4>::apply_split(&c, &mut re, &mut im, n);
    let mut out = vec![0.0; n];
    fft.inverse(&re, &im, &mut out);
    for i in 0..n {
        let got = out[i] / n as f64;
        assert!((got - want[i]).abs() < 1e-9, "sample {i}: {got} vs {}", want[i]);
    }
}

/// Cookbook designs, the SVF morph and cascade, and per-sample coefficient ramps.
mod designs_and_ramps {
    use super::*;
    use std::f64::consts::{FRAC_1_SQRT_2, LN_2, PI, TAU};
    use thermite_dsp::filter::{BiquadRamp, Svf4, SvfRamp};

    /// `H(e^{jw})` of lane 0 from a long impulse response.
    fn response<F: Node<V4>>(f: F, w: f64) -> C {
        let h = impulse_responses(f, 1 << 14);
        dtft(&h[0], w)
    }

    /// `H(e^{jw})` of lane 0 of biquad coefficients.
    fn biquad_h(c: &BiquadCoefs<V4>, w: f64) -> C {
        let l = |v: V4| v.extractv(0);
        let z1 = C(w.cos(), -w.sin());
        let z2 = z1.mul(z1);
        let num = C::re(l(c.b0)).add(z1.scale(l(c.b1))).add(z2.scale(l(c.b2)));
        let den = C::re(1.0).add(z1.scale(l(c.a1))).add(z2.scale(l(c.a2)));
        num.div(den)
    }

    #[test]
    fn cookbook_bandpass_notch_allpass() {
        let (fc, q) = (1000.0, 2.0);
        let wc = TAU * fc / FS;
        let s = V4::splat(FS);
        let bp = BiquadCoefs::bandpass_v(s, V4::splat(fc), V4::splat(q));
        let notch = BiquadCoefs::notch_v(s, V4::splat(fc), V4::splat(q));
        let ap = BiquadCoefs::allpass_v(s, V4::splat(fc), V4::splat(q));
        assert!((biquad_h(&bp, wc).abs() - 1.0).abs() < 1e-12, "bandpass peak");
        assert!(biquad_h(&notch, wc).abs() < 1e-12, "notch at center");
        assert!(biquad_h(&ap, wc).dist(C::re(-1.0)) < 1e-12, "allpass at center");
        for &w in &FREQS[1..] {
            assert!((biquad_h(&ap, w).abs() - 1.0).abs() < 1e-12, "allpass gain at {w}");
            // Same denominator, numerators summing to it: bandpass + notch = 1.
            let sum = biquad_h(&bp, w).add(biquad_h(&notch, w));
            assert!(sum.dist(C::re(1.0)) < 1e-12, "bp + notch at {w}");
        }
        // The filter itself runs the coefficients.
        let got = response(Biquad::bandpass_v(s, V4::splat(fc), V4::splat(q)), 0.7);
        assert!(got.dist(biquad_h(&bp, 0.7)) < 1e-9);
    }

    #[test]
    fn cookbook_shelves() {
        let s = V4::splat(FS);
        for &gain in &[0.25, 2.0, 8.0] {
            let lo = BiquadCoefs::lowshelf_v(s, V4::splat(500.0), V4::splat(FRAC_1_SQRT_2), V4::splat(gain));
            let hi = BiquadCoefs::highshelf_v(s, V4::splat(500.0), V4::splat(FRAC_1_SQRT_2), V4::splat(gain));
            let tol = 1e-12 * gain.max(1.0);
            assert!((biquad_h(&lo, 0.0).abs() - gain).abs() < tol, "lowshelf DC");
            assert!((biquad_h(&lo, PI).abs() - 1.0).abs() < tol, "lowshelf Nyquist");
            assert!((biquad_h(&hi, 0.0).abs() - 1.0).abs() < tol, "highshelf DC");
            assert!((biquad_h(&hi, PI).abs() - gain).abs() < tol, "highshelf Nyquist");
            // Cookbook: the shelf midpoint gain is sqrt(gain) at the cutoff.
            let wc = TAU * 500.0 / FS;
            assert!((biquad_h(&lo, wc).abs() - gain.sqrt()).abs() < tol, "lowshelf midpoint");
            assert!((biquad_h(&hi, wc).abs() - gain.sqrt()).abs() < tol, "highshelf midpoint");
        }
    }

    #[test]
    fn bandwidth_q_matches_measured_edges() {
        // As w0 -> 0 the cookbook relation is the analog one, 1/Q = 2 sinh(ln2/2 BW).
        let q = BiquadCoefs::<V4>::bandwidth_q_v(V4::splat(FS), V4::splat(1e-3), V4::splat(1.0)).extractv(0);
        let analog = 1.0 / (2.0 * (LN_2 / 2.0).sinh());
        assert!((q - analog).abs() < 1e-9, "{q} vs {analog}");
        // At 1 kHz the bandpass's -3 dB edges span one octave within 0.5%.
        let fc = 1000.0;
        let q = BiquadCoefs::<V4>::bandwidth_q_v(V4::splat(FS), V4::splat(fc), V4::splat(1.0));
        let c = BiquadCoefs::bandpass_v(V4::splat(FS), V4::splat(fc), q);
        let mag = |f: f64| biquad_h(&c, TAU * f / FS).abs() - FRAC_1_SQRT_2;
        let edge = |mut a: f64, mut b: f64| {
            for _ in 0..200 {
                let m = 0.5 * (a + b);
                if mag(m) * mag(a) > 0.0 {
                    a = m;
                } else {
                    b = m;
                }
            }
            0.5 * (a + b)
        };
        let octaves = (edge(fc, 20000.0) / edge(10.0, fc)).log2();
        assert!((octaves - 1.0).abs() < 5e-3, "{octaves} octaves");
    }

    #[test]
    fn svf4_butterworth_and_morph() {
        let fc = 2000.0;
        let g = (PI * fc / FS).tan();
        let lp = Svf4::<V4>::lowpass_v(V4::splat(FS), V4::splat(fc), Svf4::<V4>::q2());
        let hp = Svf4::<V4>::highpass_v(V4::splat(FS), V4::splat(fc), Svf4::<V4>::q2());
        for &w in &FREQS[1..] {
            // Analog fourth-order Butterworth at the warped frequency.
            let r = (w / 2.0).tan() / g;
            let lo = 1.0 / (1.0 + r.powi(8)).sqrt();
            assert!((response(lp, w).abs() - lo).abs() < 1e-9, "Svf4 lowpass at {w}");
            assert!((response(hp, w).abs() - r.powi(4) * lo).abs() < 1e-9, "Svf4 highpass at {w}");
        }
        let bp = Svf4::<V4>::bandpass_v(V4::splat(FS), V4::splat(fc), V4::splat(3.0));
        assert!((response(bp, TAU * fc / FS).abs() - 1.0).abs() < 1e-9, "Svf4 bandpass peak");

        let k = 0.7;
        for &m in &[0.0, 0.3, 0.5, 1.0] {
            let c = SvfCoefs::<V4>::morph(V4::splat(g), V4::splat(k), V4::splat(m));
            for &w in &FREQS[1..] {
                // The trapezoidal SVF is the bilinear transform: s = j tan(w / 2) / g.
                let s = C(0.0, (w / 2.0).tan() / g);
                let d = s.mul(s).add(s.scale(k)).add(C::re(1.0));
                let n = C::re((1.0 - m) * (1.0 - m))
                    .add(s.scale(2.0 * m * (1.0 - m) * k))
                    .add(s.mul(s).scale(m * m));
                let want = n.div(d);
                assert!(response(Svf::new(c), w).dist(want) < 1e-8 * want.abs().max(1.0), "morph {m} at {w}");
            }
        }
    }

    #[test]
    fn svf_ramp_lands_on_target() {
        let s = V4::splat(FS);
        let from = SvfCoefs::lowpass_v(s, V4::splat(200.0), V4::splat(0.7));
        let to = SvfCoefs::lowpass_v(s, V4::from_slice(&[400.0, 2000.0, 8000.0, 15000.0]), V4::splat(4.0));
        let mut ramp = SvfRamp::new(from);
        let mut reference = Svf::new(from);
        ramp.set_target(to, 64);
        for (n, &xn) in noise(300, 3).iter().enumerate() {
            // Sample n of the ramp uses t = (n + 1) / 64, and the target from the 64th on.
            reference.coefs = if n + 1 >= 64 { to } else { from.lerp(&to, V4::splat((n + 1) as f64 / 64.0)) };
            let (a, b) = (ramp.tick(V4::splat(xn)), reference.tick(V4::splat(xn)));
            for q in 0..4 {
                assert!((a.extractv(q) - b.extractv(q)).abs() < 1e-12, "sample {n} lane {q}");
            }
        }
        for q in 0..4 {
            assert_eq!(ramp.svf.coefs.a1.extractv(q), to.a1.extractv(q));
            assert_eq!(ramp.svf.coefs.m2.extractv(q), to.m2.extractv(q));
        }
    }

    #[test]
    fn biquad_ramp_lands_on_target_and_stays_stable() {
        let s = V4::splat(FS);
        let from = BiquadCoefs::<V4>::lowpass_v(s, V4::splat(50.0), V4::splat(20.0));
        let to = BiquadCoefs::highpass_v(s, V4::splat(18000.0), V4::splat(20.0));
        let mut ramp = BiquadRamp::new(from);
        ramp.set_target(to, 1000);
        for n in 0..1000 {
            let c = ramp.biquad.coefs;
            for q in 0..4 {
                let (a1, a2) = (c.a1.extractv(q), c.a2.extractv(q));
                assert!(a2.abs() < 1.0 && a1.abs() < 1.0 + a2, "outside the stability triangle at {n}");
            }
            ramp.tick(V4::splat(if n == 0 { 1.0 } else { 0.0 }));
        }
        let c = ramp.biquad.coefs;
        assert_eq!(
            [c.a1, c.a2, c.b0, c.b1, c.b2].map(|v| v.extractv(1)),
            [to.a1, to.a2, to.b0, to.b1, to.b2].map(|v| v.extractv(1))
        );
    }
}

/// The 4th-order Butterworth bandpass against its analytic magnitude
/// `1 / (1 + ((w^2 - w0^2) / (w b))^4)` with `w = tan(omega / 2)`, evaluated from the
/// section coefficients.
#[test]
fn butter_bandpass_magnitude() {
    use thermite_dsp::filter::BiquadCoefs;
    let (lo, hi) = (500.0, 4000.0);
    let sections = BiquadCoefs::<V4>::butter_bandpass_v(V4::splat(FS), V4::splat(lo), V4::splat(hi));
    let (wl, wh) = (
        (std::f64::consts::PI * lo / FS).tan(),
        (std::f64::consts::PI * hi / FS).tan(),
    );
    for f in [20.0, 100.0, 500.0, 1000.0, 1414.2, 2000.0, 4000.0, 8000.0, 20000.0] {
        let omega = std::f64::consts::TAU * f / FS;
        let mut power = 1.0;
        for s in &sections {
            let c = |k: f64| ((k * omega).cos(), -(k * omega).sin());
            let (num, den) = ([s.b0, s.b1, s.b2], [1.0, s.a1.extract::<0>(), s.a2.extract::<0>()]);
            let num = [num[0].extract::<0>(), num[1].extract::<0>(), num[2].extract::<0>()];
            let eval = |p: [f64; 3]| {
                (0..3).fold((0.0, 0.0), |(re, im), k| {
                    (re + p[k] * c(k as f64).0, im + p[k] * c(k as f64).1)
                })
            };
            let ((nr, ni), (dr, di)) = (eval(num), eval(den));
            power *= (nr * nr + ni * ni) / (dr * dr + di * di);
        }
        let w = (omega / 2.0).tan();
        let want = 1.0 / (1.0 + ((w * w - wl * wh) / (w * (wh - wl))).powi(4));
        assert!(
            (power - want).abs() <= 1e-12 * want.max(1e-6),
            "{f} Hz: {power} vs {want}"
        );
    }
}

/// `BlockLti` (time in lanes) built from each linear filter's `LinearSystem` description,
/// against the sample-at-a-time filter. Both run in element type `E`, and the oracle is the
/// exact output of the system (its recursion in double-double). The block form evaluates
/// the same linear map in a different order, so its
/// error must stay within a small multiple of the serial form's own rounding error
/// (plus a few ulps of the input and output peaks), across modes, cutoffs from near DC to near
/// Nyquist, and resonances up to Q = 30.
mod linear_block {
    use super::{FS, noise};
    use thermite::generic_array::ArrayLength;
    use thermite::generic_array::typenum::U2;
    use thermite::prelude::*;
    use thermite_compensated::Compensated;
    use thermite_dsp::filter::{Biquad, BiquadCoefs, FirstOrder, Svf, SvfCoefs};
    use thermite_dsp::linear::{BlockLti, LinearSystem, StateSpace};
    use thermite_dsp::node::StreamNode;
    use thermite_dsp::node::Node;

    const CUTOFFS: [f64; 6] = [5.0, 40.0, 300.0, 3000.0, 15000.0, 22000.0];
    const QS: [f64; 4] = [0.5, std::f64::consts::FRAC_1_SQRT_2, 4.0, 30.0];
    const LEN: usize = 4096;

    /// The exact output of `sys` for `input`: its delta-form recursion in double-double.
    fn exact<E: Copy + Into<f64>, K: ArrayLength>(sys: &StateSpace<E, K>, input: &[f64]) -> Vec<f64> {
        type O = Compensated<Vector<f64>>;
        let o = |v: E| O::new(Vector::splat(v.into()));
        let k_n = K::USIZE;
        let mut x: Vec<O> = vec![O::new(Vector::splat(0.0)); k_n];
        let mut out = Vec::with_capacity(input.len());
        for &u in input {
            let u = O::new(Vector::splat(u));
            let mut y = o(sys.d[0][0]) * u;
            for k in 0..k_n {
                y += o(sys.c[0][k]) * x[k];
            }
            let mut next = x.clone();
            for i in 0..k_n {
                let mut d = o(sys.b[i][0]) * u;
                for j in 0..k_n {
                    d += o(sys.a_delta[i][j]) * x[j];
                }
                next[i] = x[i] + d;
            }
            x = next;
            out.push(y.value().extract::<0>());
        }
        out
    }

    macro_rules! suite {
        ($name:ident, $w:ty, $e:ty) => {
            #[test]
            fn $name() {
                type W = $w;
                type S = Vector<$e>;
                let eps = <$e>::EPSILON as f64;
                let input_e: Vec<$e> = noise(LEN, 31).iter().map(|&v| v as $e).collect();
                let input: Vec<f64> = input_e.iter().map(|&v| v as f64).collect();
                let peak_in = input.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                let fs = S::splat(FS as $e);
                let mut worst = 0.0f64;
                let mut failures: Vec<String> = Vec::new();

                // One filter: serial in E and as a BlockLti from its lane 0, both against
                // the exact output of the system the E coefficients define.
                macro_rules! case {
                    ($make:expr, $what:expr) => {{
                        case!($make, |s: &_| BlockLti::<W, _>::from_lane(s, 0), $what)
                    }};
                    ($make:expr, $to_block:expr, $what:expr) => {{
                        let mut serial = $make;
                        let want = exact(&serial.system(0), &input);
                        let scale = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                        let mut block = ($to_block)(&serial);
                        let serial_err = input_e
                            .iter()
                            .zip(&want)
                            .map(|(&x, &w)| (serial.tick(S::splat(x)).extract::<0>() as f64 - w).abs())
                            .fold(0.0f64, f64::max);
                        let mut got = input_e.clone();
                        block.process(&mut got);
                        let block_err = got.iter().zip(&want).map(|(&g, &w)| (g as f64 - w).abs()).fold(0.0f64, f64::max);
                        let bound = 4.0 * serial_err + 16.0 * eps * (scale + peak_in);
                        worst = worst.max(block_err / bound);
                        if block_err > bound {
                            failures.push(format!(
                                "{}: block {block_err:e} vs serial {serial_err:e} (scale {scale:e}, ratio {:.1})",
                                $what,
                                block_err / bound
                            ));
                        }
                    }};
                }

                for &f in &CUTOFFS {
                    let fe = S::splat(f as $e);
                    for &q in &QS {
                        let qe = S::splat(q as $e);
                        case!(Svf::new(SvfCoefs::<S>::lowpass_v(fs, fe, qe)), format!("svf lowpass {f} {q}"));
                        case!(Svf::new(SvfCoefs::<S>::bandpass_v(fs, fe, qe)), format!("svf bandpass {f} {q}"));
                        case!(Svf::new(SvfCoefs::<S>::highpass_v(fs, fe, qe)), format!("svf highpass {f} {q}"));
                        case!(Svf::new(SvfCoefs::<S>::bell_v(fs, fe, qe, S::TWO)), format!("svf bell {f} {q}"));
                        let designs = [
                            BiquadCoefs::<S>::lowpass_v(fs, fe, qe),
                            BiquadCoefs::bandpass_v(fs, fe, qe),
                            BiquadCoefs::highpass_v(fs, fe, qe),
                            BiquadCoefs::bell_v(fs, fe, qe, S::TWO),
                        ];
                        for (i, c) in designs.iter().enumerate() {
                            case!(Svf::new(SvfCoefs::from_biquad(c)), format!("svf from biquad {f} {q} design {i}"));
                        }
                    }
                    case!(FirstOrder::lowpole_v(fs, fe), format!("lowpole {f}"));
                    case!(FirstOrder::highpole_v(fs, fe), format!("highpole {f}"));
                    if f < 3000.0 {
                        // Higher cutoffs put the pole past -1: not a valid DC blocker.
                        case!(FirstOrder::dcblock_v(fs, fe), format!("dcblock {f}"));
                    }
                }
                println!("worst block error / bound: {worst:.3}");
                assert!(failures.is_empty(), "{} cases over the bound:
{}", failures.len(), failures.join("
"));
            }
        };
    }

    suite!(lti_block_scalar_f64x1, Vector<f64>, f64);
    suite!(lti_block_scalar_f32x4, thermite::backend::scalar::f32x4, f32);
    suite!(lti_block_scalar_f64x4, thermite::backend::scalar::f64x4, f64);
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    suite!(lti_block_x86_v3_f32x8, thermite::backend::x86_v3::f32x8, f32);
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    suite!(lti_block_x86_v3_f64x4, thermite::backend::x86_v3::f64x4, f64);

    /// A stream that starts in the serial `Svf` and continues in `BlockLti` from the
    /// state `LinearSystem::state` hands over matches the serial filter run throughout.
    #[test]
    fn svf_state_handoff() {
        type W = thermite::backend::scalar::f64x4;
        type S = Vector<f64>;
        let input = noise(LEN, 5);
        let fs = S::splat(FS);
        let mut whole = Svf::new(SvfCoefs::<S>::bandpass_v(fs, S::splat(700.0), S::splat(8.0)));
        let want: Vec<f64> = input.iter().map(|&x| whole.tick(S::splat(x)).extract::<0>()).collect();

        let split = 1000;
        let mut first = Svf::new(SvfCoefs::<S>::bandpass_v(fs, S::splat(700.0), S::splat(8.0)));
        for &x in &input[..split] {
            first.tick(S::splat(x));
        }
        let mut block = BlockLti::<W, U2>::new(&first.system(0));
        block.set_state(&first.state(0));
        let mut got = vec![0.0; LEN - split];
        block.process_into(&input[split..], &mut got);
        let scale = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        for (n, (&g, &w)) in got.iter().zip(&want[split..]).enumerate() {
            assert!((g - w).abs() <= 1e-12 * scale, "sample {n}: {g} vs {w}");
        }

        // And back: the block's final state continues the serial filter.
        let mut back = Svf::new(SvfCoefs::<S>::bandpass_v(fs, S::splat(700.0), S::splat(8.0)));
        back.set_state(0, block.state());
        let mut tail = Svf::new(SvfCoefs::<S>::bandpass_v(fs, S::splat(700.0), S::splat(8.0)));
        for &x in &input {
            tail.tick(S::splat(x));
        }
        for &x in &input[..64] {
            let (a, b) = (back.tick(S::splat(x)).extract::<0>(), tail.tick(S::splat(x)).extract::<0>());
            assert!((a - b).abs() <= 1e-12 * scale, "{a} vs {b}");
        }
    }

    /// The four RBJ designs at one grid point.
    fn rbj<V: thermite::math::TranscendentalMath>(fs: V, f: V, q: V) -> [BiquadCoefs<V>; 4] {
        [
            BiquadCoefs::lowpass_v(fs, f, q),
            BiquadCoefs::bandpass_v(fs, f, q),
            BiquadCoefs::highpass_v(fs, f, q),
            BiquadCoefs::bell_v(fs, f, q, V::TWO),
        ]
    }

    /// `SvfCoefs::from_biquad` inverts the bilinear SVF's biquad coefficients: mapping
    /// back through `alpha1 = 2 (a3 - a1)`, `alpha2 = 1 - 2 k a2`, `b0 = m0 + m1 a2 + m2 a3`,
    /// `b1 = m0 alpha1 + 2 m2 a3`, `b2 = m0 alpha2 - m1 a2 + m2 a3` (in f64) returns the
    /// biquad to within a few roundings of the coefficients and the mix.
    macro_rules! round_trip {
        ($name:ident, $e:ty) => {
            #[test]
            fn $name() {
                type S = Vector<$e>;
                let eps = <$e>::EPSILON as f64;
                let x = |v: S| v.extract::<0>() as f64;
                let fs = S::splat(FS as $e);
                for &f in &CUTOFFS {
                    for &q in &QS {
                        for (i, b) in rbj(fs, S::splat(f as $e), S::splat(q as $e)).iter().enumerate() {
                            let s = SvfCoefs::from_biquad(b);
                            let (a1, a2, a3, k) = (x(s.a1), x(s.a2), x(s.a3), x(s.k));
                            let (m0, m1, m2) = (x(s.m0), x(s.m1), x(s.m2));
                            let al1 = 2.0 * (a3 - a1);
                            let al2 = 1.0 - 2.0 * k * a2;
                            let got = [al1, al2, m0 + m1 * a2 + m2 * a3, m0 * al1 + 2.0 * m2 * a3, m0 * al2 - m1 * a2 + m2 * a3];
                            let want = [x(b.a1), x(b.a2), x(b.b0), x(b.b1), x(b.b2)];
                            let big = want.iter().fold(1.0f64, |m, v| m.max(v.abs())) + 2.0 * m0.abs();
                            for (j, (g, w)) in got.iter().zip(&want).enumerate() {
                                assert!(
                                    (g - w).abs() <= 16.0 * eps * big,
                                    "{f} Hz q {q} design {i} coefficient {j}: {g} vs {w}"
                                );
                            }
                        }
                    }
                }
            }
        };
    }

    round_trip!(svf_from_biquad_round_trip_f32, f32);
    round_trip!(svf_from_biquad_round_trip_f64, f64);

    /// The direct form I biquad as a state space, state `(x1, x2, y1, y2)`.
    fn df1(b: &BiquadCoefs<Vector<f64>>) -> StateSpace<f64, thermite::generic_array::typenum::U4> {
        let x = |v: Vector<f64>| v.extract::<0>();
        let (a1, a2, b0, b1, b2) = (x(b.a1), x(b.a2), x(b.b0), x(b.b1), x(b.b2));
        let mut s = StateSpace::default();
        s.a_delta[0][0] = -1.0;
        s.a_delta[1][0] = 1.0;
        s.a_delta[1][1] = -1.0;
        s.a_delta[2] = [b1, b2, -a1 - 1.0, -a2].into();
        s.a_delta[3][2] = 1.0;
        s.a_delta[3][3] = -1.0;
        s.b[0][0] = 1.0;
        s.b[2][0] = b0;
        s.c[0] = [b1, b2, -a1, -a2].into();
        s.d[0][0] = b0;
        s
    }

    /// `Biquad::to_svf` mid-stream continues the biquad's output. Oracle: the exact DF1
    /// recursion over the whole input. The SVF tail may be off by the biquad's own serial
    /// error (it continues the exact trajectory only as well as the biquad tracked it) plus
    /// the state solve's rounding, `eps` times the condition number `kappa` of `[C; C (A -
    /// I)]`.
    #[test]
    fn biquad_to_svf_continues() {
        type S = Vector<f64>;
        let eps = f64::EPSILON;
        let input = noise(1536, 77);
        let peak_in = input.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let split = 1024;
        let fs = S::splat(FS);
        let x = |v: S| v.extract::<0>();
        let (mut worst, mut kmax) = (0.0f64, 0.0f64);
        for &f in &CUTOFFS {
            for &q in &QS {
                for (i, c) in rbj(fs, S::splat(f), S::splat(q)).iter().enumerate() {
                    let want = exact(&df1(c), &input);
                    let scale = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                    let mut bq = Biquad::new(*c);
                    let mut serial_err = 0.0f64;
                    for n in 0..split {
                        serial_err = serial_err.max((bq.tick(S::splat(input[n])).extract::<0>() - want[n]).abs());
                    }
                    let mut sv = bq.to_svf();
                    let sc = &sv.coefs;
                    let (c0, c1) = (
                        x(sc.m1) * x(sc.a1) + x(sc.m2) * x(sc.a2),
                        x(sc.m2) * (1.0 - x(sc.a3)) - x(sc.m1) * x(sc.a2),
                    );
                    let d0 = 2.0 * (c0 * (x(sc.a1) - 1.0) + c1 * x(sc.a2));
                    let d1 = -2.0 * (c0 * x(sc.a2) + c1 * x(sc.a3));
                    let det = (c0 * d1 - c1 * d0).abs();
                    let kappa = (c0 * c0 + c1 * c1 + d0 * d0 + d1 * d1) / det;
                    let mut tail_err = 0.0f64;
                    for n in split..input.len() {
                        let a = sv.tick(S::splat(input[n])).extract::<0>();
                        let b = bq.tick(S::splat(input[n])).extract::<0>();
                        tail_err = tail_err.max((a - want[n]).abs());
                        serial_err = serial_err.max((b - want[n]).abs());
                    }
                    let bound = 4.0 * serial_err + 64.0 * eps * kappa * (scale + peak_in);
                    worst = worst.max(tail_err / bound);
                    kmax = kmax.max(kappa);
                    assert!(
                        tail_err <= bound,
                        "{f} Hz q {q} design {i}: svf tail {tail_err:e} vs biquad {serial_err:e}, kappa {kappa:e}"
                    );
                }
            }
        }
        println!("worst tail error / bound: {worst:.3}, largest kappa: {kmax:e}");
    }
}

/// IIR designs against their defining magnitude responses. With `t = tan(w / 2)` (the
/// bilinear transform's prewarped frequency) the prototype frequency is `x = t / tc`
/// (lowpass), `tc / t` (highpass), `(t^2 - w0^2) / (bw t)` (bandpass) or `bw t / (w0^2 -
/// t^2)` (bandstop), with `tc = tan(pi fc / fs)`, `w0^2 = t1 t2`, `bw = t2 - t1`, then
/// Butterworth `1 / (1 + x^2N)`, Chebyshev I `1 / (1 + eps^2 T_N(x)^2)` and Chebyshev II
/// `1 / (1 + 1 / (eps^2 T_N(1 / x)^2))`.
mod iir_design {
    use super::{FS, dtft};
    use thermite::prelude::*;
    use thermite_dsp::filter::FrequencyResponse;
    use thermite_dsp::iir::{Band, BesselNorm, SvfCascade, bessel, butterworth, chebyshev1, chebyshev2};
    use thermite_dsp::node::Node;

    type S = Vector<f64>;

    /// `T_N(y)`.
    fn cheb(n: usize, y: f64) -> f64 {
        if y.abs() <= 1.0 {
            (n as f64 * y.acos()).cos()
        } else {
            let v = (n as f64 * y.abs().acosh()).cosh();
            if y < 0.0 && n % 2 == 1 { -v } else { v }
        }
    }

    #[derive(Clone, Copy, Debug)]
    enum Family {
        Butter,
        Cheby1(f64),
        Cheby2(f64),
    }

    fn design(family: Family, order: usize, band: Band<S>) -> SvfCascade<S> {
        let fs = S::splat(FS);
        match family {
            Family::Butter => butterworth(order, band, fs),
            Family::Cheby1(r) => chebyshev1(order, S::splat(r), band, fs),
            Family::Cheby2(a) => chebyshev2(order, S::splat(a), band, fs),
        }
    }

    fn want(family: Family, order: usize, x: f64) -> f64 {
        match family {
            Family::Butter => 1.0 / (1.0 + x.abs().powi(2 * order as i32)),
            Family::Cheby1(r) => {
                let e2 = (r * std::f64::consts::LN_10 / 10.0).exp_m1();
                1.0 / (1.0 + e2 * cheb(order, x).powi(2))
            }
            Family::Cheby2(a) => {
                let e2 = 1.0 / (a * std::f64::consts::LN_10 / 10.0).exp_m1();
                let t = cheb(order, 1.0 / x);
                1.0 / (1.0 + 1.0 / (e2 * t * t))
            }
        }
    }

    /// Edges in Hz for each band type, from near DC to near Nyquist.
    fn bands() -> Vec<(Band<S>, [f64; 2])> {
        let mut v = Vec::new();
        for &f in &[8.0, 200.0, 3000.0, 18000.0] {
            v.push((Band::Lowpass(S::splat(f)), [f, 0.0]));
            v.push((Band::Highpass(S::splat(f)), [f, 0.0]));
        }
        for &(lo, hi) in &[(10.0, 40.0), (300.0, 3400.0), (8000.0, 9000.0), (1000.0, 20000.0)] {
            v.push((Band::Bandpass(S::splat(lo), S::splat(hi)), [lo, hi]));
            v.push((Band::Bandstop(S::splat(lo), S::splat(hi)), [lo, hi]));
        }
        v
    }

    fn proto_x(band: &Band<S>, edges: [f64; 2], w: f64) -> f64 {
        let t = (w / 2.0).tan();
        let tan = |f: f64| (std::f64::consts::PI * f / FS).tan();
        match band {
            Band::Lowpass(_) => t / tan(edges[0]),
            Band::Highpass(_) => tan(edges[0]) / t,
            Band::Bandpass(..) => {
                let (t1, t2) = (tan(edges[0]), tan(edges[1]));
                (t * t - t1 * t2) / ((t2 - t1) * t)
            }
            Band::Bandstop(..) => {
                let (t1, t2) = (tan(edges[0]), tan(edges[1]));
                (t2 - t1) * t / (t1 * t2 - t * t)
            }
        }
    }

    /// `|H|^2` of every design matches its defining formula to within a few roundings
    /// per section, scaled by the sharpest section's Q (its response's condition).
    #[test]
    fn magnitudes() {
        let families = [Family::Butter, Family::Cheby1(0.5), Family::Cheby1(3.0), Family::Cheby2(40.0), Family::Cheby2(80.0)];
        let ws: Vec<f64> = (1..64).map(|i| std::f64::consts::PI * (i as f64 / 64.0).powi(3)).collect();
        let (mut worst, mut tol_max) = (0.0f64, 0.0f64);
        for family in families {
            for order in 1..=9 {
                for (band, edges) in bands() {
                    let d = design(family, order, band);
                    // Each section's response sums its mix weights over the input, band
                    // and low outputs (gains up to 1 / k): its relative rounding is about
                    // eps (|m0| + |m1| + |m2|) (1 + 2 / k), summed over the cascade. The
                    // first-order section is a direct form, conditioned like 1 / (1 - p)
                    // at z = 1. The design itself (tan, sinh, the band transforms) adds
                    // a few roundings per section.
                    let mut cond = d.first.map_or(0.0, |f| 1.0 / (1.0 - f.p.extract::<0>().abs()));
                    for s in &d.sections {
                        let mix = s.m0.extract::<0>().abs() + s.m1.extract::<0>().abs() + s.m2.extract::<0>().abs();
                        cond += mix.max(1.0) * (1.0 + 2.0 / s.k.extract::<0>());
                    }
                    let tol = 32.0 * f64::EPSILON * cond;
                    tol_max = tol_max.max(tol);
                    for &w in &ws {
                        let x = proto_x(&band, edges, w);
                        if !x.is_finite() || x == 0.0 {
                            continue;
                        }
                        let want = want(family, order, x);
                        let h = d.response(S::splat(w));
                        let got = h.re.extract::<0>().powi(2) + h.im.extract::<0>().powi(2);
                        // Relative to |H|^2, plus an absolute error in H (the SVF mix sums
                        // O(1) terms, so stopbands are accurate to an absolute floor).
                        let err = (got - want).abs() / (want + 2.0 * want.sqrt());
                        worst = worst.max(err / tol);
                        assert!(
                            err <= tol,
                            "{family:?} order {order} {band:?} w {w}: |H|^2 {got:e} vs {want:e} (rel {err:e}, tol {tol:e})"
                        );
                    }
                }
            }
        }
        println!("worst relative error / tol: {worst:.3}, largest tol: {tol_max:e}");
    }

    /// The running cascade's impulse response has the design's frequency response (an
    /// independent check of the sections' time-domain coefficients).
    #[test]
    fn cascade_runs_its_response() {
        let fs = S::splat(FS);
        let designs = [
            butterworth(5, Band::Bandpass(S::splat(300.0), S::splat(3000.0)), fs),
            chebyshev1(4, S::splat(1.0), Band::Lowpass(S::splat(2000.0)), fs),
            chebyshev2(7, S::splat(60.0), Band::Highpass(S::splat(500.0)), fs),
            butterworth(6, Band::Bandstop(S::splat(900.0), S::splat(1100.0)), fs),
        ];
        for d in designs {
            let mut f = d.filter();
            let h: Vec<f64> = (0..1 << 15).map(|n| f.tick(S::splat(if n == 0 { 1.0 } else { 0.0 })).extract::<0>()).collect();
            for w in [0.01, 0.1, 0.3, 1.0, 2.0, 3.0] {
                let got = dtft(&h, w);
                let r = d.response(S::splat(w));
                let (re, im) = (r.re.extract::<0>(), r.im.extract::<0>());
                let err = (got.0 - re).hypot(got.1 - im);
                assert!(err < 1e-9, "w {w}: dtft ({}, {}) vs response ({re}, {im})", got.0, got.1);
            }
        }
    }

    /// Lanes are independent designs: a vector of cutoffs gives each lane its scalar
    /// design.
    #[test]
    fn lanes_are_designs() {
        type V4 = thermite::backend::scalar::f64x4;
        let cut = [50.0, 400.0, 2500.0, 12000.0];
        let d4 = chebyshev1(5, V4::splat(1.0), Band::Lowpass(V4::from_slice(&cut)), V4::splat(FS));
        for (lane, &c) in cut.iter().enumerate() {
            let d1 = chebyshev1(5, S::splat(1.0), Band::Lowpass(S::splat(c)), S::splat(FS));
            for w in [0.001, 0.05, 0.5, 2.0] {
                let a = d4.response(V4::splat(w));
                let b = d1.response(S::splat(w));
                let (ar, ai) = (a.re.extractv(lane), a.im.extractv(lane));
                let (br, bi) = (b.re.extract::<0>(), b.im.extract::<0>());
                assert!((ar - br).hypot(ai - bi) <= 1e-14 * br.hypot(bi).max(1.0), "lane {lane} w {w}");
            }
        }
    }

    /// Reverse Bessel coefficients `a_k = (2N - k)! / (2^(N - k) k! (N - k)!)`, exact in
    /// integers (OEIS A001498).
    fn theta(n: usize) -> Vec<f64> {
        let fact = |m: usize| (1..=m).fold(1u128, |p, i| p * i as u128);
        (0..=n).map(|k| (fact(2 * n - k) / (fact(n - k) * fact(k) * (1u128 << (n - k)))) as f64).collect()
    }

    /// `sum_k a_k s^k` at complex `s = (re, im)`.
    fn theta_at(a: &[f64], s: (f64, f64)) -> (f64, f64) {
        let mut f = (0.0, 0.0);
        for &c in a.iter().rev() {
            f = (f.0 * s.0 - f.1 * s.1 + c, f.0 * s.1 + f.1 * s.0);
        }
        f
    }

    /// The largest relative condition number of the roots of `sum a_k s^k`,
    /// `sum |a_k| |p|^k / (|p| |theta'(p)|)`, at roots found by Durand-Kerner iteration (an
    /// independent root finder, used only to size tolerances).
    fn root_cond(a: &[f64]) -> f64 {
        let n = a.len() - 1;
        let mul = |x: (f64, f64), y: (f64, f64)| (x.0 * y.0 - x.1 * y.1, x.0 * y.1 + x.1 * y.0);
        let mut r: Vec<(f64, f64)> = (0..n).map(|k| {
            let t = 0.4 + 2.0 * std::f64::consts::PI * k as f64 / n as f64;
            (2.0 * t.cos(), 2.0 * t.sin())
        }).collect();
        for _ in 0..2000 {
            for k in 0..n {
                let mut den = (1.0, 0.0);
                for j in 0..n {
                    if j != k {
                        den = mul(den, (r[k].0 - r[j].0, r[k].1 - r[j].1));
                    }
                }
                let f = theta_at(a, r[k]);
                let q = cdiv(f, den);
                r[k] = (r[k].0 - q.0, r[k].1 - q.1);
            }
        }
        let mut worst = 1.0f64;
        for &p in &r {
            let m = p.0.hypot(p.1);
            let scale: f64 = a.iter().enumerate().map(|(k, c)| c.abs() * m.powi(k as i32)).sum();
            // theta'(p) = prod_{j != k} (p - p_j) for a monic polynomial.
            let mut d = (1.0, 0.0);
            for &q in &r {
                if q != p {
                    d = mul(d, (p.0 - q.0, p.1 - q.1));
                }
            }
            worst = worst.max(scale / (m * d.0.hypot(d.1)));
        }
        worst
    }

    fn cdiv(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
        let d = b.0 * b.0 + b.1 * b.1;
        ((a.0 * b.0 + a.1 * b.1) / d, (a.1 * b.0 - a.0 * b.1) / d)
    }

    /// The prototype frequency the band transform maps digital `w` to, as a complex `s`.
    fn proto_s(band: &Band<S>, edges: [f64; 2], w: f64) -> (f64, f64) {
        let t = (w / 2.0).tan();
        let tan = |f: f64| (std::f64::consts::PI * f / FS).tan();
        match band {
            Band::Lowpass(_) => (0.0, t / tan(edges[0])),
            Band::Highpass(_) => (0.0, -tan(edges[0]) / t),
            Band::Bandpass(..) => {
                let (t1, t2) = (tan(edges[0]), tan(edges[1]));
                (0.0, (t * t - t1 * t2) / ((t2 - t1) * t))
            }
            Band::Bandstop(..) => {
                let (t1, t2) = (tan(edges[0]), tan(edges[1]));
                (0.0, (t2 - t1) * t / (t1 * t2 - t * t))
            }
        }
    }

    /// The normalization's frequency scale `ws` (prototype `theta(0) / theta(s * ws)`),
    /// from its definition and not from the design: 1 for delay, `a_0^(1/N)` for phase
    /// (unit product of the poles), and for magnitude the half-power frequency of the
    /// delay prototype, by bisection.
    fn scale(norm: BesselNorm, a: &[f64]) -> f64 {
        let n = a.len() - 1;
        match norm {
            BesselNorm::Delay => 1.0,
            BesselNorm::Phase => a[0].powf(1.0 / n as f64),
            BesselNorm::Magnitude => {
                let p = |w: f64| {
                    let h = cdiv((a[0], 0.0), theta_at(a, (0.0, w)));
                    h.0 * h.0 + h.1 * h.1 - 0.5
                };
                let (mut lo, mut hi) = (1e-3, 100.0);
                for _ in 0..200 {
                    let mid = 0.5 * (lo + hi);
                    if p(mid) > 0.0 { lo = mid } else { hi = mid }
                }
                0.5 * (lo + hi)
            }
        }
    }

    /// Bessel designs equal `theta(0) / theta(s * ws)` at the band-transformed frequency,
    /// in magnitude and phase, for every normalization, order 1-12 and band type. The
    /// bound adds the sections' condition and the roots' condition (the Aberth iteration
    /// solves the polynomial to a few roundings of `sum |a_k| |p|^k / |p theta'(p)|`).
    #[test]
    fn bessel_matches_its_polynomial() {
        let ws: Vec<f64> = (1..48).map(|i| std::f64::consts::PI * (i as f64 / 48.0).powi(3)).collect();
        let mut worst = 0.0f64;
        for norm in [BesselNorm::Phase, BesselNorm::Delay, BesselNorm::Magnitude] {
            for order in 1..=12 {
                let a = theta(order);
                let k = scale(norm, &a);
                let kappa = root_cond(&a);
                for (band, edges) in bands() {
                    let d = bessel(order, norm, band, S::splat(FS));
                    let mut cond = 0.0f64;
                    for s in &d.sections {
                        let mix = s.m0.extract::<0>().abs() + s.m1.extract::<0>().abs() + s.m2.extract::<0>().abs();
                        cond += mix.max(1.0) * (1.0 + 2.0 / s.k.extract::<0>());
                    }
                    cond += d.first.map_or(0.0, |f| 1.0 / (1.0 - f.p.extract::<0>().abs()));
                    // The roots solve the polynomial to a few roundings of their condition.
                    let tol = 32.0 * f64::EPSILON * (cond + order as f64 * kappa);
                    for &w in &ws {
                        let sp = proto_s(&band, edges, w);
                        if !sp.1.is_finite() {
                            continue;
                        }
                        let want = cdiv((a[0], 0.0), theta_at(&a, (sp.0 * k, sp.1 * k)));
                        let h = d.response(S::splat(w));
                        let got = (h.re.extract::<0>(), h.im.extract::<0>());
                        let mag = want.0.hypot(want.1);
                        // Relative to |H|, with an absolute floor of the passband level 1.
                        let err = (got.0 - want.0).hypot(got.1 - want.1) / (mag + 1.0);
                        worst = worst.max(err / tol);
                        assert!(err <= tol, "{norm:?} order {order} {band:?} w {w}: {got:?} vs {want:?} (rel {err:e}, tol {tol:e})");
                    }
                }
            }
        }
        println!("worst error / tol: {worst:.3}");
    }

    /// The normalizations' defining properties, read off the digital lowpass at its
    /// cutoff `fc` (prewarped, so the prototype sees exactly 1 rad/s there): phase
    /// `-N pi / 4`, half power, and a DC group delay of `1 / (2 tan(pi fc / fs))` samples
    /// for delay normalization (the prototype's unit delay through `d(t / tc) / dw`).
    #[test]
    fn bessel_normalizations() {
        let fc = 1000.0;
        let wc = 2.0 * std::f64::consts::PI * fc / FS;
        for order in 1..=12 {
            let lp = |norm| bessel(order, norm, Band::Lowpass(S::splat(fc)), S::splat(FS));
            let at = |d: &SvfCascade<S>, w: f64| {
                let h = d.response(S::splat(w));
                (h.re.extract::<0>(), h.im.extract::<0>())
            };
            // Phase: the Butterworth asymptote, |H| (t / tc)^N -> 1 as t -> infinity. Near
            // Nyquist the next term of 1 / theta is a_{N-1} / (ws t / tc), so the gap is
            // within a few times tc / t.
            let d = lp(BesselNorm::Phase);
            let w = std::f64::consts::PI - 1e-4;
            let (t, tc) = ((w / 2.0).tan(), (wc / 2.0).tan());
            let h = at(&d, w);
            let asym = h.0.hypot(h.1) * (t / tc).powi(order as i32);
            let gap = 4.0 * order as f64 * order as f64 * tc / t;
            assert!((asym - 1.0).abs() < gap, "order {order} asymptote {asym}");

            let h = at(&lp(BesselNorm::Magnitude), wc);
            let p = h.0 * h.0 + h.1 * h.1;
            let kappa = root_cond(&theta(order));
            let tol = 32.0 * f64::EPSILON * order as f64 * kappa;
            assert!((p - 0.5).abs() < tol, "order {order} half power {p} (tol {tol:e})");

            let d = lp(BesselNorm::Delay);
            let dw = 1e-5;
            let (a, b) = (at(&d, dw), at(&d, -dw));
            let delay = -(a.1.atan2(a.0) - b.1.atan2(b.0)) / (2.0 * dw);
            let want = 1.0 / (2.0 * (std::f64::consts::PI * fc / FS).tan());
            assert!((delay - want).abs() < 1e-6 * want, "order {order} delay {delay} vs {want}");
        }
    }
}

/// Group delay, response grids, impulse and step responses, steady states and zero-phase
/// filtering.
mod response_and_settle {
    use super::{FS, noise};
    use thermite::generic_array::typenum::U2;
    use thermite::prelude::*;
    use thermite_compensated::Compensated;
    use thermite_dsp::filter::{
        Biquad, BiquadCoefs, FirstOrder, FirstOrderCoefs, FrequencyResponse, GroupDelay, Svf, SvfCoefs, filtfilt,
        freqz, group_delay_grid,
    };
    use thermite_dsp::iir::{Band, BesselNorm, bessel, butterworth, chebyshev1};
    use thermite_dsp::linear::{BlockLti, LinearSystem};
    use thermite_dsp::node::{Node, Settle, StreamNode, impulse_response, step_response};

    type S = Vector<f64>;
    type D = Compensated<Vector<f64>>;
    const PI: f64 = std::f64::consts::PI;
    const CUTOFFS: [f64; 6] = [5.0, 40.0, 300.0, 3000.0, 15000.0, 22000.0];
    const QS: [f64; 4] = [0.5, std::f64::consts::FRAC_1_SQRT_2, 4.0, 30.0];
    const WS: [f64; 9] = [1e-4, 1e-3, 0.01, 0.05, 0.2, 0.7, 1.5, 2.5, 3.1];

    fn x(v: S) -> f64 {
        v.extract::<0>()
    }

    fn dd(v: S) -> D {
        D::new(v)
    }

    fn svf_dd(c: &SvfCoefs<S>) -> SvfCoefs<D> {
        SvfCoefs {
            g: dd(c.g),
            k: dd(c.k),
            a1: dd(c.a1),
            a2: dd(c.a2),
            a3: dd(c.a3),
            m0: dd(c.m0),
            m1: dd(c.m1),
            m2: dd(c.m2),
        }
    }

    fn biquad_dd(c: &BiquadCoefs<S>) -> BiquadCoefs<D> {
        BiquadCoefs {
            a1: dd(c.a1),
            a2: dd(c.a2),
            b0: dd(c.b0),
            b1: dd(c.b1),
            b2: dd(c.b2),
        }
    }

    fn first_dd(c: &FirstOrderCoefs<S>) -> FirstOrderCoefs<D> {
        FirstOrderCoefs::new(dd(c.b0), dd(c.b1), dd(c.p))
    }

    /// `-d arg H / dw` at `w` by a central difference of the double-double response:
    /// the phase change is `arg(H(w + h) conj(H(w - h)))`, small, so its f64 rounding is
    /// relative. The step `h` only sets the truncation error (relative `(h tau)^2 / 6`).
    fn slope<F: FrequencyResponse<D>>(f: &F, w: f64, h: f64) -> f64 {
        let (wp, wm) = (w + h, w - h);
        let hp = f.response(dd(S::splat(wp)));
        let hm = f.response(dd(S::splat(wm)));
        let r = hp * hm.conj();
        let (re, im) = (r.re.value().extract::<0>(), r.im.value().extract::<0>());
        -im.atan2(re) / (wp - wm)
    }

    /// A step small against the response's features at `w` (width about `1 / tau`) and
    /// against the distance to DC and Nyquist.
    fn step_for(tau: f64, w: f64) -> f64 {
        1e-6 * w.min(PI - w).min(1.0 / tau.abs().max(1.0))
    }

    /// Each closed-form group delay against the phase slope of the same coefficients'
    /// response, evaluated in double-double. Relative to `max(|tau|, 1)` sample.
    #[test]
    fn group_delay_matches_phase_slope() {
        let fs = S::splat(FS);
        let mut worst = 0.0f64;
        let mut check = |what: &str, tau: f64, want: f64| {
            let err = (tau - want).abs() / want.abs().max(1.0);
            worst = worst.max(err);
            assert!(err < 1e-9, "{what}: delay {tau} vs phase slope {want}");
        };
        for &f in &CUTOFFS {
            for &q in &QS {
                let (fe, qe) = (S::splat(f), S::splat(q));
                let svfs = [
                    ("lowpass", SvfCoefs::lowpass_v(fs, fe, qe)),
                    ("bandpass", SvfCoefs::bandpass_v(fs, fe, qe)),
                    ("highpass", SvfCoefs::highpass_v(fs, fe, qe)),
                    ("bell", SvfCoefs::bell_v(fs, fe, qe, S::TWO)),
                    ("allpass", SvfCoefs::allpass_v(fs, fe, qe)),
                    // m0 = 0, both other mixes: a numerator zero at infinity, none at DC.
                    ("mix", {
                        let l = SvfCoefs::<S>::lowpass_v(fs, fe, qe);
                        SvfCoefs::general_v(l.g, l.k, S::ZERO, S::splat(0.3), S::splat(0.7))
                    }),
                ];
                for (name, c) in svfs {
                    let cd = svf_dd(&c);
                    for &w in &WS {
                        let tau = x(c.group_delay(S::splat(w)));
                        check(&format!("svf {name} {f} Hz q {q} w {w}"), tau, slope(&cd, w, step_for(tau, w)));
                    }
                }
                // Direct forms lose their poles near z = 1, so check them away from DC.
                if f >= 300.0 && q <= 4.0 {
                    let bqs = [
                        ("lowpass", BiquadCoefs::lowpass_v(fs, fe, qe)),
                        ("bandpass", BiquadCoefs::bandpass_v(fs, fe, qe)),
                        ("highpass", BiquadCoefs::highpass_v(fs, fe, qe)),
                        ("bell", BiquadCoefs::bell_v(fs, fe, qe, S::TWO)),
                    ];
                    for (name, c) in bqs {
                        let cd = biquad_dd(&c);
                        for &w in &WS[2..] {
                            let tau = x(c.group_delay(S::splat(w)));
                            check(&format!("biquad {name} {f} Hz q {q} w {w}"), tau, slope(&cd, w, step_for(tau, w)));
                        }
                    }
                }
            }
            if (40.0..20000.0).contains(&f) {
                for (name, c) in [
                    ("lowpole", FirstOrderCoefs::lowpole_v(fs, S::splat(f))),
                    ("highpole", FirstOrderCoefs::highpole_v(fs, S::splat(f))),
                ] {
                    let cd = first_dd(&c);
                    for &w in &WS[2..] {
                        let tau = x(c.group_delay(S::splat(w)));
                        check(&format!("first-order {name} {f} Hz w {w}"), tau, slope(&cd, w, step_for(tau, w)));
                    }
                }
            }
        }
        println!("worst relative error: {worst:e}");
    }

    /// Delays at DC from their definitions, independent of the code: the analog sections
    /// `1 / (s^2 + k s + 1)` and `(s^2 - k s + 1) / (s^2 + k s + 1)` have delay `k` and `2k`
    /// at DC, and the bilinear map's `dx / dw = 1 / (2 g)` there. A Bessel design
    /// normalized for delay has DC delay `1 / (2 tan(pi fc / fs))` samples. A cascade's
    /// delay is the sum of its sections'.
    #[test]
    fn group_delay_at_dc() {
        let fs = S::splat(FS);
        for &f in &CUTOFFS[..5] {
            for &q in &QS {
                let lp = SvfCoefs::lowpass_v(fs, S::splat(f), S::splat(q));
                let ap = SvfCoefs::<S>::allpass_v(fs, S::splat(f), S::splat(q));
                let (k, g) = (x(lp.k), x(lp.g));
                let want_lp = k / (2.0 * g);
                let got_lp = x(lp.group_delay(S::ZERO));
                assert!((got_lp - want_lp).abs() <= 1e-14 * want_lp, "lowpass {f} {q}: {got_lp} vs {want_lp}");
                let got_ap = x(ap.group_delay(S::ZERO));
                assert!((got_ap - 2.0 * want_lp).abs() <= 1e-14 * want_lp, "allpass {f} {q}: {got_ap}");
            }
            for order in 1..=8 {
                let d = bessel(order, BesselNorm::Delay, Band::Lowpass(S::splat(f)), fs);
                let want = 1.0 / (2.0 * (PI * f / FS).tan());
                let got = x(d.group_delay(S::ZERO));
                assert!((got - want).abs() <= 1e-12 * want, "bessel {order} {f}: {got} vs {want}");
                let mut sum = d.first.map_or(0.0, |c| x(c.group_delay(S::ZERO)));
                for s in &d.sections {
                    sum += x(s.group_delay(S::ZERO));
                }
                assert!((sum - got).abs() <= 1e-14 * want, "cascade delay is the sum: {sum} vs {got}");
            }
        }
    }

    /// SVF delays stay finite at DC and Nyquist even where the numerator has a zero there
    /// (bandpass, highpass, the zero-at-infinity mix), and equal the limits of the phase
    /// slope just inside the band.
    #[test]
    fn svf_delay_finite_at_band_ends() {
        let fs = S::splat(FS);
        for &f in &CUTOFFS[1..5] {
            for &q in &QS {
                let (fe, qe) = (S::splat(f), S::splat(q));
                let l = SvfCoefs::lowpass_v(fs, fe, qe);
                for (name, c) in [
                    ("lowpass", l),
                    ("bandpass", SvfCoefs::bandpass_v(fs, fe, qe)),
                    ("highpass", SvfCoefs::highpass_v(fs, fe, qe)),
                    ("bell", SvfCoefs::bell_v(fs, fe, qe, S::TWO)),
                    ("mix", SvfCoefs::general_v(l.g, l.k, S::ZERO, S::splat(0.3), S::splat(0.7))),
                ] {
                    let cd = svf_dd(&c);
                    for (end, inside) in [(0.0, 1e-7), (PI, PI - 1e-7)] {
                        let at = x(c.group_delay(S::splat(end)));
                        let near = slope(&cd, inside, 1e-9);
                        assert!(at.is_finite(), "{name} {f} {q} at {end}: {at}");
                        assert!((at - near).abs() <= 1e-6 * near.abs().max(1.0), "{name} {f} {q} at {end}: {at} vs {near}");
                    }
                }
            }
        }
    }

    /// `freqz` and `group_delay_grid` sample `w = pi k / n` exactly as single evaluations do.
    #[test]
    fn grids_sample_the_half_circle() {
        let fs = S::splat(FS);
        let d = chebyshev1(5, S::splat(1.0), Band::Bandpass(S::splat(300.0), S::splat(3000.0)), fs);
        let n = 37;
        let mut h = vec![thermite_complex::Complex::<S>::ZERO; n];
        let mut t = vec![S::ZERO; n];
        freqz(&d, &mut h);
        group_delay_grid(&d, &mut t);
        for k in 0..n {
            let w = S::splat(k as f64) * (S::PI / S::splat(n as f64));
            let r = d.response(w);
            assert_eq!((x(h[k].re), x(h[k].im)), (x(r.re), x(r.im)), "bin {k}");
            assert_eq!(x(t[k]), x(d.group_delay(w)), "bin {k}");
        }
    }

    /// The step response is the running sum of the impulse response and settles at the
    /// DC gain. Both start from rest.
    #[test]
    fn impulse_and_step() {
        let fs = S::splat(FS);
        for (name, d) in [
            ("butter lowpass", butterworth(4, Band::Lowpass(S::splat(2000.0)), fs)),
            ("cheby1 highpass", chebyshev1(5, S::splat(0.5), Band::Highpass(S::splat(1000.0)), fs)),
            ("bessel bandpass", bessel(3, BesselNorm::Phase, Band::Bandpass(S::splat(500.0), S::splat(4000.0)), fs)),
        ] {
            let n = 1 << 14;
            let (mut h, mut st) = (vec![S::ZERO; n], vec![S::ZERO; n]);
            impulse_response(&mut d.filter(), &mut h);
            step_response(&mut d.filter(), &mut st);
            let (mut sum, mut abs) = (0.0, 0.0);
            for i in 0..n {
                sum += x(h[i]);
                abs += x(h[i]).abs();
                assert!((x(st[i]) - sum).abs() <= 1e-13 * abs.max(1.0), "{name} sample {i}: {} vs {sum}", x(st[i]));
            }
            let dc = x(d.response(S::ZERO).re);
            assert!((x(st[n - 1]) - dc).abs() <= 1e-10 * dc.abs().max(1.0), "{name}: step ends at {} vs {dc}", x(st[n - 1]));
        }
    }

    /// The Svf's steady state is exact: `ic1eq = 0`, `ic2eq = x`, and ticking the same
    /// input leaves it bit for bit.
    #[test]
    fn svf_settles_exactly() {
        type V4 = thermite::backend::scalar::f64x4;
        let fs = V4::splat(FS);
        let level = V4::from_slice(&[1.0, -3.5, 1e-3, 250.0]);
        for &f in &CUTOFFS {
            for &q in &QS {
                for c in [
                    SvfCoefs::<V4>::lowpass_v(fs, V4::splat(f), V4::splat(q)),
                    SvfCoefs::highpass_v(fs, V4::splat(f), V4::splat(q)),
                    SvfCoefs::bell_v(fs, V4::splat(f), V4::splat(q), V4::TWO),
                ] {
                    let mut s = Svf::new(c);
                    let y = s.settle(level);
                    let dc = c.response(V4::ZERO).re;
                    for lane in 0..4 {
                        let (yl, dl, xl) = (y.extractv(lane), dc.extractv(lane), level.extractv(lane));
                        assert!((yl - dl * xl).abs() <= 4.0 * f64::EPSILON * (dl * xl).abs().max(xl.abs()), "{f} {q}");
                    }
                    for _ in 0..64 {
                        let out = s.tick(level);
                        for lane in 0..4 {
                            let st = s.state(lane);
                            assert_eq!((st[0], st[1]), (0.0, level.extractv(lane)), "{f} {q} lane {lane}");
                            let (ol, yl) = (out.extractv(lane), y.extractv(lane));
                            assert!((ol - yl).abs() <= 4.0 * f64::EPSILON * yl.abs().max(level.extractv(lane).abs()));
                        }
                    }
                }
            }
        }
    }

    /// Settled output `y` must be the DC gain times the input, then stay put.
    fn hold<N: Settle<S>>(mut n: N, level: S, dc: f64, tol: f64, what: &str) {
        let y = x(n.settle(level));
        let want = dc * x(level);
        assert!((y - want).abs() <= tol * want.abs().max(x(level).abs()), "{what}: settle {y} vs {want}");
        for i in 0..256 {
            let out = x(n.tick(level));
            assert!((out - y).abs() <= tol * y.abs().max(x(level).abs()), "{what} sample {i}: {out} vs {y}");
        }
    }

    /// Cascades, first-order sections and biquads: the settled output is the DC gain times
    /// the input and stays there.
    #[test]
    fn filters_stay_settled() {
        let fs = S::splat(FS);
        let level = S::splat(0.75);
        for &f in &CUTOFFS[..5] {
            for order in 1..=8 {
                for band in [
                    Band::Lowpass(S::splat(f)),
                    Band::Highpass(S::splat(f)),
                    Band::Bandpass(S::splat(f * 0.5), S::splat(f)),
                    Band::Bandstop(S::splat(f * 0.5), S::splat(f)),
                ] {
                    for d in [butterworth(order, band, fs), chebyshev1(order, S::splat(1.0), band, fs)] {
                        let dc = x(d.response(S::ZERO).re);
                        hold(d.filter(), level, dc, 1e-12, &format!("{order} {band:?}"));
                    }
                }
            }
            if f >= 40.0 {
                for c in [FirstOrderCoefs::<S>::lowpole_v(fs, S::splat(f)), FirstOrderCoefs::dcblock_v(fs, S::splat(f))] {
                    hold(FirstOrder::new(c), level, x(c.response(S::ZERO).re), 1e-13, &format!("first order {f}"));
                }
            }
            if f >= 300.0 {
                let c = BiquadCoefs::lowpass_v(fs, S::splat(f), S::splat(0.7));
                // The direct form's DC gain has the 1 + a1 + a2 cancellation.
                let cond = (1.0 + x(c.a1).abs() + x(c.a2).abs()) / (1.0 + x(c.a1) + x(c.a2)).abs();
                hold(Biquad::new(c), level, x(c.response(S::ZERO).re), 1e-14 * cond, &format!("biquad {f}"));
            }
        }
    }

    /// `BlockLti::settle` solves `(A - I) x = -B` for the steady state. For an SVF the
    /// exact answer is `(0, 1)` per unit input. Gaussian elimination's error is a few
    /// rounding units times the condition number of `A - I` (Frobenius, from its explicit
    /// 2x2 inverse). Then a constant input keeps the block at the DC gain.
    #[test]
    fn block_settles_to_the_svf_state() {
        fn run<W: thermite::math::TranscendentalMath<Element = E>, E: FloatElement + Into<f64>>(eps: f64) {
            let fs = W::splat(E::from_int(48000));
            let mut worst = 0.0f64;
            for &f in &CUTOFFS {
                for &q in &QS {
                    let fe = W::splat(E::from_int(f as thermite::LargeInt));
                    let qe = W::splat(E::from_int((q * 1000.0) as thermite::LargeInt))
                        / W::splat(E::from_int(1000));
                    let sys = Svf::new(SvfCoefs::lowpass_v(fs, fe, qe)).system(0);
                    let a: [[f64; 2]; 2] = [
                        [sys.a_delta[0][0].into(), sys.a_delta[0][1].into()],
                        [sys.a_delta[1][0].into(), sys.a_delta[1][1].into()],
                    ];
                    let det = a[0][0] * a[1][1] - a[0][1] * a[1][0];
                    let norm2 = a[0][0].powi(2) + a[0][1].powi(2) + a[1][0].powi(2) + a[1][1].powi(2);
                    let kappa = norm2 / det.abs();
                    let mut b = BlockLti::<W, U2>::new(&sys);
                    let u = E::from_int(3);
                    let y: f64 = b.settle(u).into();
                    let st = b.state();
                    let (s0, s1): (f64, f64) = (st[0].into(), st[1].into());
                    let bound = 16.0 * eps * kappa * 3.0;
                    let err = s0.abs().max((s1 - 3.0).abs());
                    worst = worst.max(err / bound);
                    assert!(err <= bound, "{f} Hz q {q}: state ({s0}, {s1}) vs (0, 3), kappa {kappa:e}");
                    assert!((y - 3.0).abs() <= bound + 4.0 * eps * 3.0, "{f} Hz q {q}: gain {y}");
                    let mut buf = vec![u; 4 * W::LANES];
                    b.process(&mut buf);
                    for (i, &o) in buf.iter().enumerate() {
                        let o: f64 = o.into();
                        assert!((o - y).abs() <= 2.0 * bound + 8.0 * eps * 3.0, "{f} Hz q {q} sample {i}: {o} vs {y}");
                    }
                }
            }
            println!("worst state error / bound: {worst:.3}");
        }
        run::<thermite::backend::scalar::f64x4, f64>(f64::EPSILON);
        run::<thermite::backend::scalar::f32x8, f32>(f32::EPSILON as f64);
    }

    /// Zero-phase filtering: a constant input comes out at `|H(0)|^2` times itself at every
    /// sample (both passes start settled), a passband sinusoid comes out in phase, scaled by
    /// `|H(w)|^2`, away from the ends, and away from the ends filtering commutes with time
    /// reversal (forward-backward and backward-forward agree once the start-up of each
    /// end has decayed).
    #[test]
    fn filtfilt_is_zero_phase() {
        let fs = S::splat(FS);
        for d in [
            butterworth(4, Band::Lowpass(S::splat(2000.0)), fs),
            chebyshev1(3, S::splat(0.5), Band::Lowpass(S::splat(1500.0)), fs),
            bessel(5, BesselNorm::Phase, Band::Lowpass(S::splat(3000.0)), fs),
        ] {
            let f = d.filter();
            let dc = x(d.response(S::ZERO).re);
            let mut c = vec![S::splat(0.6); 512];
            filtfilt(&f, &mut c, 24);
            for (i, v) in c.iter().enumerate() {
                assert!((x(*v) - dc * dc * 0.6).abs() <= 1e-13, "constant sample {i}: {}", x(*v));
            }

            let n = 8192;
            let w0 = 2.0 * PI * 500.0 / FS;
            let sig: Vec<S> = (0..n).map(|i| S::splat((w0 * i as f64 + 0.3).sin())).collect();
            let mut y = sig.clone();
            filtfilt(&f, &mut y, 24);
            let h = d.response(S::splat(w0));
            let g2 = x(h.re).powi(2) + x(h.im).powi(2);
            for i in n / 4..3 * n / 4 {
                assert!((x(y[i]) - g2 * x(sig[i])).abs() <= 1e-9, "sinusoid sample {i}");
            }

            let mut r: Vec<S> = noise(n, 3).into_iter().map(S::splat).collect();
            let mut fwd = r.clone();
            filtfilt(&f, &mut fwd, 24);
            r.reverse();
            filtfilt(&f, &mut r, 24);
            r.reverse();
            for i in n / 4..3 * n / 4 {
                assert!((x(fwd[i]) - x(r[i])).abs() <= 1e-10, "reversal symmetry sample {i}");
            }
        }
    }
}

/// Order estimation (`iir::{butterworth,chebyshev1,chebyshev2}_order`).
// scipy's and MATLAB's values are kept as printed.
#[allow(clippy::excessive_precision)]
mod iir_order {
    use thermite::prelude::*;
    use thermite_dsp::filter::FrequencyResponse;
    use thermite_dsp::iir::{
        Band, Edges, Order, butterworth, butterworth_order, chebyshev1, chebyshev1_order, chebyshev2, chebyshev2_order,
    };

    type S = Vector<f64>;
    const PI: f64 = std::f64::consts::PI;

    fn specs() -> Vec<(Edges<f64>, f64, f64)> {
        vec![
            (Edges::Lowpass { pass: 0.2, stop: 0.3 }, 3.0, 60.0),
            (Edges::Highpass { pass: 0.3, stop: 0.2 }, 3.0, 70.0),
            (Edges::Bandpass { pass: [0.2, 0.5], stop: [0.1, 0.6] }, 3.0, 80.0),
            (Edges::Bandstop { pass: [0.1, 0.6], stop: [0.2, 0.5] }, 3.0, 90.0),
            (Edges::Lowpass { pass: 0.01, stop: 0.013 }, 0.1, 40.0),
            (Edges::Highpass { pass: 0.5, stop: 0.45 }, 0.5, 50.0),
            (Edges::Bandpass { pass: [0.05, 0.06], stop: [0.04, 0.08] }, 1.0, 60.0),
            (Edges::Bandstop { pass: [0.05, 0.3], stop: [0.1, 0.2] }, 1.0, 45.0),
        ]
    }

    /// scipy's results for the same specifications (`fs = 2`), as a cross-check: they come
    /// from the same formulas (scipy's own tests pin them as known values).
    #[test]
    fn matches_scipy() {
        let close = |a: f64, b: f64, rtol: f64, what: &str| assert!((a - b).abs() <= rtol * b.abs(), "{what}: {a} vs {b}");
        let s = specs();
        let fs = 2.0;
        let check = |o: Order<f64>, n: usize, wn: &[f64], rtol: f64, what: &str| {
            assert_eq!(o.order, n, "{what} order");
            match (o.band, wn) {
                (Band::Lowpass(w) | Band::Highpass(w), [x]) => close(w, *x, rtol, what),
                (Band::Bandpass(a, b) | Band::Bandstop(a, b), [x, y]) => {
                    close(a, *x, rtol, what);
                    close(b, *y, rtol, what);
                }
                _ => panic!("{what}: band type"),
            }
        };
        let o = |i: usize, f: fn(Edges<f64>, f64, f64, f64) -> Order<f64>| f(s[i].0, s[i].1, s[i].2, fs);
        check(o(0, butterworth_order), 16, &[2.0002776782743284e-01], 1e-13, "buttord low");
        check(o(1, butterworth_order), 18, &[2.9996603079132672e-01], 1e-13, "buttord high");
        check(o(2, butterworth_order), 18, &[1.9998742411409134e-01, 5.0002139595676276e-01], 1e-13, "buttord band");
        // Bandstop: scipy finds the moved passband edges with fminbound at its default
        // xtol = 1e-5, so its edges sit within about 1e-5 of the optimum this searches to
        // full precision.
        check(o(3, butterworth_order), 20, &[1.4759432329294042e-01, 5.9997365985276407e-01], 1e-4, "buttord stop");
        check(o(0, chebyshev1_order), 8, &[0.2], 1e-13, "cheb1ord low");
        check(o(1, chebyshev1_order), 9, &[0.3], 1e-13, "cheb1ord high");
        check(o(2, chebyshev1_order), 9, &[0.2, 0.5], 1e-13, "cheb1ord band");
        check(o(3, chebyshev1_order), 10, &[0.14758232569947785, 0.6], 1e-5, "cheb1ord stop");
        check(o(0, chebyshev2_order), 8, &[0.28647639976553163], 1e-13, "cheb2ord low");
        check(o(1, chebyshev2_order), 9, &[0.20697492182903282], 1e-13, "cheb2ord high");
        check(o(2, chebyshev2_order), 9, &[0.14876937565923479, 0.59748447842351482], 1e-13, "cheb2ord band");
        check(o(3, chebyshev2_order), 10, &[0.19926249974781743, 0.50125246585567362], 1e-4, "cheb2ord stop");
    }

    /// The defining property: the design at the returned order and band meets the
    /// specification at every passband and stopband frequency (sampled densely), and one
    /// order less cannot, by the continuous order recomputed here from the prewarped
    /// edges and the lowpass prototype's magnitude (`1 / (1 + G x^2N)` for Butterworth,
    /// `1 / (1 + G_p T_N(x)^2)` for Chebyshev I. Chebyshev II's minimum order is the same as
    /// type I's).
    #[test]
    fn designs_meet_their_specifications() {
        let fs = 2.0;
        for (edges, rp, rs) in specs() {
            let gp = (rp * std::f64::consts::LN_10 / 10.0).exp_m1();
            let gs = (rs * std::f64::consts::LN_10 / 10.0).exp_m1();
            let (pass_ok, stop_ok) = (1.0 / (1.0 + gp), 1.0 / (1.0 + gs));
            // Frequencies in the passband and stopband.
            let grid: Vec<f64> = (1..2000).map(|i| i as f64 / 2000.0).collect();
            let in_pass = |f: f64| match edges {
                Edges::Lowpass { pass, .. } => f <= pass,
                Edges::Highpass { pass, .. } => f >= pass,
                Edges::Bandpass { pass, .. } => pass[0] <= f && f <= pass[1],
                Edges::Bandstop { pass, .. } => f <= pass[0] || f >= pass[1],
            };
            let in_stop = |f: f64| match edges {
                Edges::Lowpass { stop, .. } => f >= stop,
                Edges::Highpass { stop, .. } => f <= stop,
                Edges::Bandpass { stop, .. } => f <= stop[0] || f >= stop[1],
                Edges::Bandstop { stop, .. } => stop[0] <= f && f <= stop[1],
            };
            let splat = |b: Band<f64>| match b {
                Band::Lowpass(w) => Band::Lowpass(S::splat(w)),
                Band::Highpass(w) => Band::Highpass(S::splat(w)),
                Band::Bandpass(a, b) => Band::Bandpass(S::splat(a), S::splat(b)),
                Band::Bandstop(a, b) => Band::Bandstop(S::splat(a), S::splat(b)),
            };
            let designs = [
                ("butter", butterworth_order(edges, rp, rs, fs), 0),
                ("cheby1", chebyshev1_order(edges, rp, rs, fs), 1),
                ("cheby2", chebyshev2_order(edges, rp, rs, fs), 2),
            ];
            for (name, o, kind) in designs {
                let band = splat(o.band);
                let d = match kind {
                    0 => butterworth(o.order, band, S::splat(fs)),
                    1 => chebyshev1(o.order, S::splat(rp), band, S::splat(fs)),
                    _ => chebyshev2(o.order, S::splat(rs), band, S::splat(fs)),
                };
                for &f in &grid {
                    let h = d.response(S::splat(PI * f));
                    let h2 = h.re.extract::<0>().powi(2) + h.im.extract::<0>().powi(2);
                    if in_pass(f) {
                        assert!(h2 >= pass_ok * (1.0 - 1e-9), "{name} {edges:?} order {} at {f}: |H|^2 {h2}", o.order);
                    }
                    if in_stop(f) {
                        assert!(h2 <= stop_ok * (1.0 + 1e-6), "{name} {edges:?} order {} at {f}: |H|^2 {h2}", o.order);
                    }
                }
            }

            // The continuous order from the prototype stopband edge: the returned orders
            // are its ceiling (so one less fails).
            let t = |f: f64| (PI * f / fs).tan();
            let nat = match edges {
                Edges::Lowpass { pass, stop } => t(stop) / t(pass),
                Edges::Highpass { pass, stop } => t(pass) / t(stop),
                Edges::Bandpass { pass, stop } => {
                    let (p0, p1) = (t(pass[0]), t(pass[1]));
                    let f = |s: f64| ((s * s - p0 * p1) / (s * (p0 - p1))).abs();
                    f(t(stop[0])).min(f(t(stop[1])))
                }
                Edges::Bandstop { .. } => continue,
            };
            let nb = (gs / gp).ln() / (2.0 * nat.ln());
            let nc = (gs / gp).sqrt().acosh() / nat.acosh();
            assert_eq!(butterworth_order(edges, rp, rs, fs).order, nb.ceil() as usize, "{edges:?} butter");
            assert_eq!(chebyshev1_order(edges, rp, rs, fs).order, nc.ceil() as usize, "{edges:?} cheby1");
            assert_eq!(chebyshev2_order(edges, rp, rs, fs).order, nc.ceil() as usize, "{edges:?} cheby2");
        }
    }
}

/// Notch and peak designs with digital bandwidths, and group delay, against MATLAB values
/// recorded in scipy's tests (`iirnotch(0.06, 30)`, `iirpeak(0.06, 30)`: "Compare
/// coefficients with Matlab", and `grpdelay` of `butter(4, 0.1)`), and the defining -3 dB
/// bandwidth.
#[allow(clippy::excessive_precision)]
mod notch_peak {
    use thermite::prelude::*;
    use thermite_dsp::filter::{FrequencyResponse, GroupDelay, SvfCoefs};
    use thermite_dsp::iir::{Band, butterworth};

    type S = Vector<f64>;
    const PI: f64 = std::f64::consts::PI;

    fn x(v: S) -> f64 {
        v.extract::<0>()
    }

    /// The biquad `[b0, b1, b2, 1, a1, a2]` of an SVF under the bilinear map:
    /// `a1 = 2 (a3 - a1)`, `a2 = 1 - 2 k a2`, `b0 = m0 + m1 a2 + m2 a3`, `b1 = m0 a1' + 2 m2 a3`,
    /// `b2 = m0 a2' - m1 a2 + m2 a3` (primes: the biquad's feedback).
    fn biquad(c: &SvfCoefs<S>) -> [f64; 5] {
        let (a1, a2, a3, k) = (x(c.a1), x(c.a2), x(c.a3), x(c.k));
        let (m0, m1, m2) = (x(c.m0), x(c.m1), x(c.m2));
        let (f1, f2) = (2.0 * (a3 - a1), 1.0 - 2.0 * k * a2);
        [m0 + m1 * a2 + m2 * a3, m0 * f1 + 2.0 * m2 * a3, m0 * f2 - m1 * a2 + m2 * a3, f1, f2]
    }

    #[test]
    fn matches_matlab_iirnotch_iirpeak() {
        // fs = 2: w0 = 0.06 of Nyquist, Q = 30 -> bandwidth 0.06 / 30.
        let (fs, f0, bw) = (S::splat(2.0), S::splat(0.06), S::splat(0.06 / 30.0));
        let notch = biquad(&SvfCoefs::notch_bw_v(fs, f0, bw));
        let want = [9.9686824e-01, -1.9584219e+00, 9.9686824e-01, -1.9584219e+00, 9.9373647e-01];
        for (i, (g, w)) in notch.iter().zip(&want).enumerate() {
            assert!((g - w).abs() <= 1e-8 * w.abs(), "notch coefficient {i}: {g} vs {w}");
        }
        let peak = biquad(&SvfCoefs::bandpass_bw_v(fs, f0, bw));
        let want = [3.131764229e-03, 0.0, -3.131764229e-03, -1.958421917e+00, 9.9373647e-01];
        for (i, (g, w)) in peak.iter().zip(&want).enumerate() {
            assert!((g - w).abs() <= 1e-8 * w.abs().max(1e-3), "peak coefficient {i}: {g} vs {w}");
        }
    }

    /// `|H|^2 = 1/2` exactly `bandwidth` apart (bisection for the two -3 dB points on each
    /// side of the center), a zero (notch) or unit (peak) response at the center.
    #[test]
    fn digital_bandwidth_is_exact() {
        let fs = 48000.0;
        for &(f0, b) in &[(50.0, 5.0), (1000.0, 100.0), (1000.0, 900.0), (12000.0, 300.0), (20000.0, 2000.0)] {
            let (w0, bw) = (2.0 * PI * f0 / fs, 2.0 * PI * b / fs);
            for (name, c) in [
                ("notch", SvfCoefs::<S>::notch_bw_v(S::splat(fs), S::splat(f0), S::splat(b))),
                ("peak", SvfCoefs::bandpass_bw_v(S::splat(fs), S::splat(f0), S::splat(b))),
            ] {
                let h2 = |w: f64| {
                    let h = c.response(S::splat(w));
                    x(h.re).powi(2) + x(h.im).powi(2)
                };
                let center = h2(w0);
                let want_center = if name == "notch" { 0.0 } else { 1.0 };
                assert!((center - want_center).abs() < 1e-12, "{name} {f0}: center {center}");
                let edge = |mut lo: f64, mut hi: f64| {
                    for _ in 0..200 {
                        let mid = 0.5 * (lo + hi);
                        // The -3 dB point: notch |H|^2 rises through 1/2 going away from w0,
                        // the peak's falls.
                        let above = h2(mid) > 0.5;
                        let toward_center = if name == "notch" { above } else { !above };
                        if toward_center == (mid > w0) { hi = mid } else { lo = mid }
                    }
                    0.5 * (lo + hi)
                };
                let w1 = edge((w0 - bw).max(1e-9), w0);
                let w2 = edge(w0, (w0 + bw).min(PI - 1e-9));
                assert!(((w2 - w1) - bw).abs() < 1e-10 * bw.max(1e-3), "{name} {f0} {b}: edges {w1} {w2}, width {} vs {bw}", w2 - w1);
            }
        }
    }

    /// MATLAB `iircomb(60, 35, 'notch' / 'peak')` at 600 Hz (period 10), and the comb's
    /// impulse response against its closed form: `h[0] = b0`, `h[kN] = (bN - aN b0)
    /// (-aN)^(k-1)`, zero elsewhere.
    #[test]
    fn comb_matches_matlab_iircomb() {
        use thermite_dsp::filter::{Comb, CombCoefs};
        use thermite_dsp::node::{Node, Owned};
        let q = S::splat(35.0);
        for (c, want) in [
            (CombCoefs::notch_v(q, false), [0.957020174408697, -0.957020174408697, -0.914040348817395]),
            (CombCoefs::peak_v(q, false), [0.0429798255913026, -0.0429798255913026, 0.914040348817395]),
        ] {
            let got = [x(c.b0), x(c.bn), x(c.an)];
            for i in 0..3 {
                assert!((got[i] - want[i]).abs() <= 1e-14 * want[i].abs(), "coefficient {i}: {} vs {}", got[i], want[i]);
            }
            let n = 10;
            let mut comb = Owned::<S, _>::new(Comb::new(c, n));
            let mut comb_u = Owned::<S, _>::new(Comb::new(c, n));
            let (b0, bn, an) = (got[0], got[1], got[2]);
            for t in 0..8 * n {
                let input = if t == 0 { S::ONE } else { S::ZERO };
                let y = x(comb.tick(input));
                // SAFETY: the buffer was sized by `new` for the node it still holds.
                let y_u = x(unsafe { comb_u.tick_unchecked_p::<thermite_dsp::policy::DefaultDspPolicy>(input) });
                assert_eq!(y_u, y, "sample {t}: the unchecked tick differs");
                let want = if t == 0 {
                    b0
                } else if t % n == 0 {
                    (bn - an * b0) * (-an).powi((t / n - 1) as i32)
                } else {
                    0.0
                };
                assert!((y - want).abs() <= 1e-15, "sample {t}: {y} vs {want}");
            }
        }
    }

    /// MATLAB `grpdelay(butter(4, 0.1))` at `w = pi k / 10`: the design's group delay (the
    /// same transfer function as MATLAB's direct form, as SVF sections).
    #[test]
    fn group_delay_matches_matlab_butter() {
        let want = [
            8.249313898506037,
            11.958947880907104,
            2.452325615326005,
            1.048918665702008,
            0.611382575635897,
            0.418293269460578,
            0.317932917836572,
            0.261371844762525,
            0.229038045801298,
            0.212185774208521,
        ];
        let d = butterworth(4, Band::Lowpass(S::splat(0.1)), S::splat(2.0));
        for (k, w) in want.iter().enumerate() {
            let got = x(d.group_delay(S::splat(PI * k as f64 / 10.0)));
            assert!((got - w).abs() <= 1e-12 * w, "w = pi {k} / 10: {got} vs {w}");
        }
    }
}

/// Interop outputs of designs: direct-form sections and zeros / poles / gain.
mod iir_interop {
    use thermite::prelude::*;
    use thermite_complex::Complex;
    use thermite_dsp::filter::FrequencyResponse;
    use thermite_dsp::iir::{Band, SvfCascade, bessel, BesselNorm, butterworth, chebyshev1, chebyshev2};

    type S = Vector<f64>;
    type C = (f64, f64);
    const PI: f64 = std::f64::consts::PI;

    fn x(v: S) -> f64 {
        v.extract::<0>()
    }

    fn mul(a: C, b: C) -> C {
        (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
    }

    fn div(a: C, b: C) -> C {
        let d = b.0 * b.0 + b.1 * b.1;
        ((a.0 * b.0 + a.1 * b.1) / d, (a.1 * b.0 - a.0 * b.1) / d)
    }

    fn c(z: &Complex<S>) -> C {
        (x(z.re), x(z.im))
    }

    fn designs(f: f64) -> Vec<(String, SvfCascade<S>)> {
        let fs = S::splat(48000.0);
        let mut v = Vec::new();
        for order in 1..=8 {
            for band in [
                Band::Lowpass(S::splat(f)),
                Band::Highpass(S::splat(f)),
                Band::Bandpass(S::splat(f), S::splat(2.5 * f)),
                Band::Bandstop(S::splat(f), S::splat(2.5 * f)),
            ] {
                v.push((format!("butter {order} {band:?}"), butterworth(order, band, fs)));
                v.push((format!("cheby1 {order} {band:?}"), chebyshev1(order, S::splat(1.0), band, fs)));
                v.push((format!("cheby2 {order} {band:?}"), chebyshev2(order, S::splat(50.0), band, fs)));
                v.push((format!("bessel {order} {band:?}"), bessel(order, BesselNorm::Phase, band, fs)));
            }
        }
        v
    }

    const WS: [f64; 7] = [0.001, 0.01, 0.05, 0.2, 0.8, 2.0, 3.0];

    /// The product of the direct-form sections' responses is the cascade's response
    /// (away from DC, where the direct form is well conditioned).
    #[test]
    fn sos_has_the_cascade_response() {
        for (name, d) in designs(1500.0) {
            let sos = d.to_sos();
            for &w in &WS {
                let want = d.response(S::splat(w));
                let mut h: C = (1.0, 0.0);
                for s in &sos {
                    h = mul(h, c(&s.response(S::splat(w))));
                }
                let err = (h.0 - x(want.re)).hypot(h.1 - x(want.im));
                let scale = x(want.re).hypot(x(want.im)).max(1e-3);
                assert!(err <= 1e-9 * scale, "{name} w {w}: {h:?} vs {:?}", c(&want));
            }
        }
    }

    /// `K prod(z - z_i) / prod(z - p_i)` at `z = e^{jw}` is the cascade's response, down
    /// to low cutoffs (the roots come from the analog sections, not from polynomials in z).
    #[test]
    fn zpk_has_the_cascade_response() {
        for &f in &[40.0, 1500.0] {
            for (name, d) in designs(f) {
                let zpk = d.zpk();
                assert_eq!(zpk.zeros.len(), zpk.poles.len(), "{name}");
                for &w in &WS {
                    let z = (w.cos(), w.sin());
                    let mut h: C = (x(zpk.gain), 0.0);
                    for (zi, pi) in zpk.zeros.iter().zip(&zpk.poles) {
                        let (zi, pi) = (c(zi), c(pi));
                        h = mul(h, div((z.0 - zi.0, z.1 - zi.1), (z.0 - pi.0, z.1 - pi.1)));
                    }
                    let want = d.response(S::splat(w));
                    let err = (h.0 - x(want.re)).hypot(h.1 - x(want.im));
                    let scale = x(want.re).hypot(x(want.im)).max(1e-3);
                    assert!(err <= 1e-9 * scale, "{name} {f} Hz w {w}: {h:?} vs {:?}", c(&want));
                }
            }
        }
    }

    /// Butterworth lowpass poles in closed form: the analog prototype's `exp(j pi (2k + N +
    /// 1) / 2N)` scaled by `wc = tan(pi fc / fs)` and mapped by `z = (1 + s) / (1 - s)`.
    #[test]
    fn butterworth_poles_closed_form() {
        let (fs, fc) = (48000.0, 30.0);
        let wc = (PI * fc / fs).tan();
        for order in 1..=10 {
            let zpk = butterworth(order, Band::Lowpass(S::splat(fc)), S::splat(fs)).zpk();
            let mut want: Vec<C> = (0..order)
                .map(|k| {
                    let t = PI * (2 * k + order + 1) as f64 / (2 * order) as f64;
                    let s = (wc * t.cos(), wc * t.sin());
                    div((1.0 + s.0, s.1), (1.0 - s.0, -s.1))
                })
                .collect();
            let mut got: Vec<C> = zpk.poles.iter().map(c).collect();
            let key = |p: &C| (p.1.atan2(p.0) * 1e12).round() as i64;
            want.sort_by_key(key);
            got.sort_by_key(key);
            for (g, w) in got.iter().zip(&want) {
                assert!((g.0 - w.0).hypot(g.1 - w.1) <= 1e-14, "order {order}: {g:?} vs {w:?}");
            }
            for z in &zpk.zeros {
                assert_eq!(c(z), (-1.0, 0.0), "order {order}: lowpass zeros at z = -1");
            }
        }
    }
}

mod fir_design {
    #![allow(clippy::excessive_precision)]
    use thermite::prelude::*;
    use thermite_dsp::fir::{
        DesignWindow, Remez, RemezOptions, Symmetry, bessel_i0, firls, firwin, firwin2, halfband, hilbert, kaiser,
        kaiser_atten, kaiser_beta, kaiserord, remez_with,
    };
    use thermite_dsp::window::{Window, fill};

    type S = Vector<f64>;
    const PI: f64 = std::f64::consts::PI;

    fn x(v: S) -> f64 {
        v.extract::<0>()
    }

    fn sv(v: &[f64]) -> Vec<S> {
        v.iter().map(|&a| S::splat(a)).collect()
    }

    fn unv(v: &[S]) -> Vec<f64> {
        v.iter().map(|&a| x(a)).collect()
    }

    /// The real amplitude `A` at `w` (rad/sample): `H = e^{-j w a} A` (even) or
    /// `j e^{-j w a} A` (odd), straight from the definition of the DTFT.
    fn amplitude(h: &[f64], sym: Symmetry, w: f64) -> f64 {
        let a = (h.len() - 1) as f64 / 2.0;
        h.iter()
            .enumerate()
            .map(|(n, &c)| match sym {
                Symmetry::Even => c * (w * (n as f64 - a)).cos(),
                Symmetry::Odd => -c * (w * (n as f64 - a)).sin(),
            })
            .sum()
    }

    /// Composite Simpson's rule on `[a, b]` with `n` (even) intervals.
    fn simpson(f: impl Fn(f64) -> f64, a: f64, b: f64, n: usize) -> f64 {
        let h = (b - a) / n as f64;
        let mut s = f(a) + f(b);
        for i in 1..n {
            s += f(a + i as f64 * h) * if i % 2 == 1 { 4.0 } else { 2.0 };
        }
        s * h / 3.0
    }

    #[test]
    fn kaiser_formulas() {
        // Oppenheim-Schafer 7.5.3, as scipy's tests.
        assert!((kaiser_beta(58.7f64) - 0.1102 * 50.0).abs() < 1e-14);
        assert!((kaiser_beta(22.0f64) - (0.5842 + 0.07886)).abs() < 1e-14);
        assert_eq!(kaiser_beta(21.0f64), 0.0);
        assert!((kaiser_atten(1, 1.0f64, 2.0) - 7.95).abs() < 1e-14);
        assert!((kaiser_atten(2, 1.0 / PI, 2.0) - (2.285 + 7.95)).abs() < 1e-13);
        assert_eq!(kaiserord(2.285 + 7.95 - 0.001, 1.0 / PI, 2.0), (2, 0.0));
        // The length is the least one reaching the attenuation.
        for (a, w) in [(60.0, 0.05), (80.0, 0.01), (30.0, 0.2), (120.0, 0.003)] {
            let (n, _) = kaiserord(a, w, 2.0);
            assert!(kaiser_atten(n, w, 2.0) >= a && kaiser_atten(n - 1, w, 2.0) < a, "{a} {w} {n}");
        }
    }

    #[test]
    fn bessel_i0_matches_its_integral() {
        // I0(x) = (1 / pi) int_0^pi exp(x cos t) dt: the trapezoid rule on a periodic
        // integrand converges geometrically.
        let mut worst = 0.0f64;
        for xv in [0.0, 1e-3, 0.5, 1.0, 2.7, 5.0, 10.0, 20.0, 40.0] {
            let n = 400;
            let mut s = 0.0;
            for i in 0..n {
                s += (xv * (PI * (i as f64 + 0.5) / n as f64).cos()).exp();
            }
            let want = s / n as f64;
            let got = x(bessel_i0(S::splat(xv)));
            worst = worst.max(((got - want) / want).abs() / f64::EPSILON);
        }
        println!("bessel_i0 worst {worst:.1} eps");
        assert!(worst < 16.0, "{worst}");
    }

    #[test]
    fn kaiser_window_matches_scipy() {
        // scipy test_windows: kaiser(6, 2.7), kaiser(7, 2.7), kaiser(6, 0.5) (I0 ratios).
        let cases: [(usize, f64, &[f64]); 3] = [
            (6, 2.7, &[0.2603047507678832, 0.6648106293528054, 0.9582099802511439]),
            (7, 2.7, &[0.2603047507678832, 0.5985765418119844, 0.8868495172060835, 1.0]),
            (6, 0.5, &[0.9403061933191572, 0.9782962393705389, 0.9975765035372042]),
        ];
        for (m, beta, want) in cases {
            for (i, &w) in want.iter().enumerate() {
                let t = i as f64 / (m - 1) as f64;
                let got = x(kaiser(S::splat(beta), S::splat(t)));
                assert!((got - w).abs() < 1e-14, "{m} {beta} {i}: {got} {w}");
            }
        }
    }

    /// The ideal response's impulse response by quadrature: `int_0^1 D(f) cos(pi f m) df`
    /// over the passbands (Nyquist units).
    fn ideal(passbands: &[(f64, f64)], m: f64) -> f64 {
        passbands.iter().map(|&(l, r)| simpson(|f| (PI * f * m).cos(), l, r, 20000)).sum()
    }

    #[test]
    fn firwin_is_the_truncated_ideal_response() {
        // Rectangular window, no scaling: exactly the ideal taps.
        let fs = 2.0;
        type Case<'a> = (usize, &'a [f64], bool, &'a [(f64, f64)]);
        let cases: [Case; 5] = [
            (21, &[0.3], true, &[(0.0, 0.3)]),
            (21, &[0.3], false, &[(0.3, 1.0)]),
            (30, &[0.2, 0.45], false, &[(0.2, 0.45)]),
            (31, &[0.2, 0.45], true, &[(0.0, 0.2), (0.45, 1.0)]),
            (41, &[0.1, 0.2, 0.5, 0.7], false, &[(0.1, 0.2), (0.5, 0.7)]),
        ];
        let mut worst = 0.0f64;
        for (n, cut, pass_zero, bands) in cases {
            let mut taps = vec![S::ZERO; n];
            let cut: Vec<S> = sv(cut);
            firwin(&mut taps, &cut, pass_zero, DesignWindow::Shape(Window::Rectangular), false, S::splat(fs));
            for (i, &t) in taps.iter().enumerate() {
                let want = ideal(bands, i as f64 - (n - 1) as f64 / 2.0);
                worst = worst.max((x(t) - want).abs());
            }
        }
        println!("firwin vs quadrature worst {worst:.2e}");
        assert!(worst < 1e-12, "{worst}");
    }

    #[test]
    fn firwin_window_and_scale() {
        let n = 31;
        let fs = 48000.0;
        for (cut, pass_zero, f0) in [(&[6000.0][..], true, 0.0), (&[6000.0][..], false, 24000.0), (&[4000.0, 9000.0][..], false, 6500.0)] {
            let cut = sv(cut);
            let mut rect = vec![S::ZERO; n];
            firwin(&mut rect, &cut, pass_zero, DesignWindow::Shape(Window::Rectangular), false, S::splat(fs));
            let mut hamm = vec![S::ZERO; n];
            firwin(&mut hamm, &cut, pass_zero, DesignWindow::Shape(Window::Hamming), false, S::splat(fs));
            let mut w = vec![0.0; n];
            fill::<S>(Window::Hamming, &mut w, false);
            for i in 0..n {
                assert!((x(hamm[i]) - x(rect[i]) * w[i]).abs() < 1e-15);
            }
            let mut scaled = vec![S::ZERO; n];
            firwin(&mut scaled, &cut, pass_zero, DesignWindow::Kaiser(S::splat(6.0)), true, S::splat(fs));
            let h = unv(&scaled);
            let g = amplitude(&h, Symmetry::Even, 2.0 * PI * f0 / fs);
            assert!((g - 1.0).abs() < 1e-13, "{g}");
            for i in 0..n {
                assert_eq!(h[i], h[n - 1 - i]);
            }
        }
    }

    #[test]
    fn firwin_kaiserord_meets_the_spec() {
        // 60 dB, transition 0.05 of Nyquist around 0.3. scipy 1.18.1 gives 147 taps, beta
        // 5.65326 and the taps below. Kaiser's length formula is an empirical fit, and
        // this design (scipy's too) reaches 58.9 dB rather than 60.
        let (n, beta) = kaiserord(60.0f64, 0.05, 2.0);
        assert_eq!(n, 147);
        assert!((beta - 5.65326).abs() < 1e-12);
        let mut taps = vec![S::ZERO; n];
        firwin(&mut taps, &[S::splat(0.3)], true, DesignWindow::Kaiser(S::splat(beta)), true, S::splat(2.0));
        let h = unv(&taps);
        let scipy = [
            -2.7476360540993175e-05, -1.0541537755393041e-04, -1.0951407076702663e-04, -1.5957403092198018e-19,
            1.5609113687972763e-04, 2.1527936064947328e-04, 8.1310030517075906e-05, -1.7835874753709772e-04,
        ];
        for i in 0..8 {
            assert!((h[i] - scipy[i]).abs() < 1e-17, "{i}: {} {}", h[i], scipy[i]);
        }
        let delta = 10f64.powf(-58.8 / 20.0);
        for k in 0..=2000 {
            let f = k as f64 / 2000.0;
            let a = amplitude(&h, Symmetry::Even, PI * f);
            if f <= 0.275 {
                assert!((a - 1.0).abs() < delta, "{f} {a}");
            } else if f >= 0.325 {
                assert!(a.abs() < delta, "{f} {a}");
            }
        }
    }

    #[test]
    fn firwin_per_lane_cutoffs() {
        type V4 = thermite::backend::scalar::f64x4;
        let cut = [V4::from_slice(&[0.1, 0.2, 0.3, 0.4])];
        let mut taps = vec![V4::ZERO; 25];
        firwin(&mut taps, &cut, true, DesignWindow::Shape(Window::Hann), true, V4::splat(2.0));
        for (lane, c) in [0.1, 0.2, 0.3, 0.4].into_iter().enumerate() {
            let mut one = vec![S::ZERO; 25];
            firwin(&mut one, &[S::splat(c)], true, DesignWindow::Shape(Window::Hann), true, S::splat(2.0));
            for i in 0..25 {
                assert_eq!(taps[i].extractv(lane), x(one[i]));
            }
        }
    }

    #[test]
    fn firwin2_matches_scipy_closed_form() {
        // scipy test04: ideal lowpass at half Nyquist, no window, 8193 points: 0.5 sinc(0.5 m)
        // up to the frequency sampling (a trapezoid rule, error O(1 / nfreqs^2)).
        let mut taps = vec![S::ZERO; 5];
        firwin2(&mut taps, &sv(&[0.0, 0.5, 0.5, 1.0]), &sv(&[1.0, 1.0, 0.0, 0.0]), Symmetry::Even, None, Some(8193), S::splat(2.0));
        for (i, t) in taps.iter().enumerate() {
            let m = i as f64 - 2.0;
            let want = if m == 0.0 { 0.5 } else { (0.5 * PI * m).sin() / (PI * m) };
            assert!((x(*t) - want).abs() < 1e-6, "{i}");
        }
    }

    #[test]
    fn firwin2_inverts_sampled_amplitudes() {
        // Gains sampled exactly on the design grid from a known linear-phase filter's
        // amplitude: the frequency-sampling inverse returns that filter.
        let mut worst = 0.0f64;
        for (n, sym) in [(15, Symmetry::Even), (16, Symmetry::Even), (15, Symmetry::Odd), (16, Symmetry::Odd)] {
            let mut h = vec![0.0; n];
            for i in 0..n / 2 {
                let v = ((i * 7 + 3) % 11) as f64 / 11.0 - 0.4;
                h[i] = v;
                h[n - 1 - i] = if sym == Symmetry::Even { v } else { -v };
            }
            if n % 2 == 1 {
                h[n / 2] = if sym == Symmetry::Even { 0.7 } else { 0.0 };
            }
            let nfreqs = 33;
            let m = nfreqs - 1;
            let freq: Vec<f64> = (0..nfreqs).map(|k| k as f64 / m as f64).collect();
            let mut gain: Vec<f64> = freq.iter().map(|&f| amplitude(&h, sym, PI * f)).collect();
            // The forced zeros, exactly.
            if sym == Symmetry::Odd {
                gain[0] = 0.0;
            }
            if (n % 2 == 0) == (sym == Symmetry::Even) || (sym == Symmetry::Odd && n % 2 == 1) {
                gain[m] = 0.0;
            }
            let mut taps = vec![S::ZERO; n];
            firwin2(&mut taps, &sv(&freq), &sv(&gain), sym, None, Some(nfreqs), S::splat(2.0));
            for i in 0..n {
                worst = worst.max((x(taps[i]) - h[i]).abs());
            }
        }
        println!("firwin2 round trip worst {worst:.2e}");
        assert!(worst < 1e-14, "{worst}");
    }

    fn check_close(name: &str, got: &[f64], want: &[f64], rtol: f64) {
        let scale = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let worst = got.iter().zip(want).fold(0.0f64, |m, (g, w)| m.max((g - w).abs() / scale));
        println!("{name}: worst {worst:.2e} (rtol {rtol:.0e})");
        assert_eq!(got.len(), want.len(), "{name}");
        assert!(worst < rtol, "{name}: {worst}");
    }

    fn mirror(half: &[f64], n: usize, sign: f64) -> Vec<f64> {
        let mut h = vec![0.0; n];
        for (i, &v) in half.iter().enumerate() {
            h[i] = v;
            if n - 1 - i != i {
                h[n - 1 - i] = sign * v;
            }
        }
        h
    }

    fn ls(n: usize, bands: &[[f64; 2]], desired: &[[f64; 2]], weight: &[f64], sym: Symmetry, fs: f64) -> Vec<f64> {
        let mut taps = vec![S::ZERO; n];
        let b: Vec<[S; 2]> = bands.iter().map(|&[a, c]| [S::splat(a), S::splat(c)]).collect();
        let d: Vec<[S; 2]> = desired.iter().map(|&[a, c]| [S::splat(a), S::splat(c)]).collect();
        firls(&mut taps, &b, &d, &sv(weight), sym, S::splat(fs));
        unv(&taps)
    }

    #[test]
    fn firls_matches_octave_and_matlab() {
        // scipy test_fir_filter_design test_compare: Octave firls(8, ...), MATLAB
        // firls(10, ...), Octave firls(6, (0:5)/10, ...). Printed to 15 digits, the
        // normal equations' conditioning costs a few more.
        let h = ls(9, &[[0.0, 0.5], [0.55, 1.0]], &[[1.0, 1.0], [0.0, 0.0]], &[1.0, 2.0], Symmetry::Even, 2.0);
        let want = mirror(
            &[-6.26930101730182e-04, -1.03354450635036e-01, -9.81576747564301e-03, 3.17271686090449e-01, 5.11409425599933e-01],
            9,
            1.0,
        );
        check_close("firls octave 9", &h, &want, 1e-12);
        let h = ls(11, &[[0.0, 0.5], [0.5, 1.0]], &[[1.0, 1.0], [0.0, 0.0]], &[1.0, 2.0], Symmetry::Even, 2.0);
        let want = mirror(
            &[0.058545300496815, -0.014233383714318, -0.104688258464392, 0.012403323025279, 0.317930861136062, 0.488047220029700],
            11,
            1.0,
        );
        check_close("firls matlab 11", &h, &want, 1e-12);
        let h = ls(7, &[[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]], &[[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]], &[1.0, 1.0, 1.0], Symmetry::Even, 20.0);
        let want = mirror(&[1.156090832768218, -4.1385894727395849, 7.5288619164321826, -8.5530572592947856], 7, 1.0);
        check_close("firls octave 7", &h, &want, 1e-12);
    }

    #[test]
    fn firls_halfband_properties() {
        // scipy: 11 taps on [0, .1], [.4, .5] (fs 1) is a halfband.
        let h = ls(11, &[[0.0, 0.1], [0.4, 0.5]], &[[1.0, 1.0], [0.0, 0.0]], &[1.0, 1.0], Symmetry::Even, 1.0);
        assert!((h[5] - 0.5).abs() < 1e-12);
        for i in [1, 3, 7, 9] {
            assert!(h[i].abs() < 1e-12, "{i} {}", h[i]);
        }
    }

    #[test]
    fn firls_residual_is_orthogonal_to_the_basis() {
        // The least-squares optimum: sum_b W_b int (A - D) phi_k = 0 for every basis
        // function, here by quadrature. Measured against the scale of the terms.
        let bands = [[0.0, 0.18], [0.24, 0.31], [0.36, 0.5]];
        let desired = [[0.0, 0.2], [1.0, 1.0], [0.3, 0.0]];
        let weight = [3.0, 1.0, 0.5];
        let mut worst = 0.0f64;
        for (n, sym) in [(21, Symmetry::Even), (22, Symmetry::Even), (21, Symmetry::Odd), (22, Symmetry::Odd)] {
            let h = ls(n, &bands, &desired, &weight, sym, 1.0);
            let a = (n - 1) as f64 / 2.0;
            // Basis: cos or sin of w (k - a) for each tap offset.
            for k in 0..n / 2 {
                let d = a - k as f64;
                let phi = |w: f64| if sym == Symmetry::Even { (w * d).cos() } else { (w * d).sin() };
                let mut r = 0.0;
                let mut scale = 0.0;
                for (b, &[f1, f2]) in bands.iter().enumerate() {
                    let [d1, d2] = desired[b];
                    let target = |f: f64| d1 + (d2 - d1) * (f - f1) / (f2 - f1);
                    let e = |f: f64| (amplitude(&h, sym, 2.0 * PI * f) - target(f)) * phi(2.0 * PI * f);
                    r += weight[b] * simpson(e, f1, f2, 4000);
                    scale += weight[b] * simpson(|f| target(f).abs(), f1, f2, 4000);
                }
                worst = worst.max(r.abs() / scale);
            }
        }
        println!("firls orthogonality worst {worst:.2e}");
        assert!(worst < 1e-11, "{worst}");
    }

    fn pm_with(
        n: usize,
        bands: &[[f64; 2]],
        desired: &[f64],
        weight: &[f64],
        sym: Symmetry,
        fs: f64,
        refine: bool,
    ) -> Remez<f64> {
        let opts = RemezOptions { refine, ..RemezOptions::default() };
        let spec = |b: usize, _: f64| (desired[b], weight[b]);
        // The design on the widest native f64 vector of this machine.
        let spec: &dyn Fn(usize, f64) -> (f64, f64) = &spec;
        let res = thermite::dispatch_dyn!(
            for<S> |n: usize, bands: &[[f64; 2]], sym: Symmetry, fs: f64, opts: RemezOptions, spec: &dyn Fn(usize, f64) -> (f64, f64)|
                -> Result<Remez<f64>, thermite_dsp::fir::RemezError<f64>> { remez_with::<f64xN>(n, bands, sym, fs, opts, spec) }
        );
        match res {
            Ok(r) => r,
            Err(e) => panic!("{n} {bands:?}: {e:?}"),
        }
    }

    /// The minimax design on the bands (the default).
    fn pm(n: usize, bands: &[[f64; 2]], desired: &[f64], weight: &[f64], sym: Symmetry, fs: f64) -> Remez<f64> {
        pm_with(n, bands, desired, weight, sym, fs, true)
    }

    /// The minimax design on scipy's and MATLAB's grid.
    fn pm_grid(n: usize, bands: &[[f64; 2]], desired: &[f64], weight: &[f64], sym: Symmetry, fs: f64) -> Remez<f64> {
        pm_with(n, bands, desired, weight, sym, fs, false)
    }

    #[test]
    fn remez_matches_matlab() {
        // scipy test_fir_filter_design test_compare: MATLAB remez values (15 digits), on
        // the same grid.
        let r = pm_grid(12, &[[0.0, 0.3], [0.5, 1.0]], &[1.0, 0.0], &[1.0, 1.0], Symmetry::Even, 2.0);
        let want = mirror(
            &[0.024590270518440, -0.041314581814658, -0.075943803756711, -0.003530911231040, 0.193140296954975, 0.373400753484939],
            12,
            1.0,
        );
        check_close("remez matlab 12", &r.taps, &want, 1e-12);
        let r = pm_grid(21, &[[0.0, 0.8], [0.9, 1.0]], &[0.0, 1.0], &[1.0, 1.0], Symmetry::Even, 2.0);
        let want = mirror(
            &[
                -0.038976016082299, 0.018704846485491, -0.014644062687875, 0.002879152556419, 0.016849978528150,
                -0.043276706138248, 0.073641298245579, -0.103908158578635, 0.129770906801075, -0.147163447297124,
                0.153302248456347,
            ],
            21,
            1.0,
        );
        check_close("remez matlab 21", &r.taps, &want, 1e-12);
    }

    #[test]
    fn remez_matches_parks_mcclellan_1972() {
        // Table I: length 29, Fp 0.17265, Fs 0.26265, stopband weight 10, printed to 5
        // digits from a single-precision run on a coarser grid.
        let r = pm_grid(29, &[[0.0, 0.17265], [0.26265, 0.5]], &[1.0, 0.0], &[1.0, 10.0], Symmetry::Even, 1.0);
        let table = [
            -0.003357, -0.0060291, -0.00082454, 0.0097418, 0.0083190, -0.011334, -0.021844, 0.0047995, 0.039882, 0.017773,
            -0.058361, -0.073620, 0.072385, 0.306583, 0.422443,
        ];
        let worst = table.iter().enumerate().fold(0.0f64, |m, (i, &t)| m.max((r.taps[i] - t).abs()));
        println!("1972 table worst {worst:.2e}");
        assert!(worst < 2e-5, "{worst}");
    }

    #[test]
    fn remez_matches_mcclellan_1973_and_scipy() {
        // Figs. 7 and 9 of the 1973 program paper (from liquid-dsp's autotests), printed
        // to 8 digits from a single-precision run (scipy's double-precision design differs
        // from them by up to 3e-6 too), and scipy 1.18.1's `remez` on the same grid.
        let r = pm_grid(24, &[[0.0, 0.08], [0.16, 0.5]], &[1.0, 0.0], &[1.0, 1.0], Symmetry::Even, 1.0);
        let fig7 = [
            0.33740917e-2, 0.14938299e-1, 0.10569360e-1, 0.25415067e-2, -0.15929392e-1, -0.34085343e-1, -0.38112177e-1,
            -0.14629169e-1, 0.40089541e-1, 0.11540713e-0, 0.18850752e-0, 0.23354606e-0,
        ];
        check_close("1973 fig 7", &r.taps, &mirror(&fig7, 24, 1.0), 1e-5);
        let scipy7 = [
            0.00337409145796175, 0.01493829779227792, 0.01056935811624974, 0.00254150654526731, -0.01592999263167659,
            -0.03408534201730703, -0.03811217458069606, -0.01462916802338323, 0.04008954153733546, 0.11540712726816663,
            0.1885075162200366, 0.23354605770111203,
        ];
        check_close("scipy fig 7", &r.taps, &mirror(&scipy7, 24, 1.0), 1e-12);
        let r = pm_grid(32, &[[0.0, 0.1], [0.2, 0.35], [0.425, 0.5]], &[0.0, 1.0, 0.0], &[10.0, 1.0, 10.0], Symmetry::Even, 1.0);
        let fig9 = [
            -0.57534121e-2, 0.99027198e-3, 0.75733545e-2, -0.65141192e-2, 0.13960525e-1, 0.22951469e-2, -0.19994067e-1,
            0.71369560e-2, -0.39657363e-1, 0.11260114e-1, 0.66233643e-1, -0.10497223e-1, 0.85136133e-1, -0.12024993e+0,
            -0.29678577e+0, 0.30410917e+0,
        ];
        check_close("1973 fig 9", &r.taps, &mirror(&fig9, 32, 1.0), 1e-5);
        let scipy9 = [
            -0.00575341182696818, 0.00099027299580901, 0.00757335371616114, -0.00651412024130877, 0.01396052560984545,
            0.0022951462664076, -0.01999406501701296, 0.00713695775469283, -0.03965736341432646, 0.01126011347275651,
            0.06623364022994002, -0.01049722140128804, 0.08513613715163665, -0.12024992805899788, -0.29678576607569507,
            0.30410917003995364,
        ];
        check_close("scipy fig 9", &r.taps, &mirror(&scipy9, 32, 1.0), 1e-12);
    }

    /// The weighted error alternates at the extremal frequencies with magnitude
    /// `deviation`, and nowhere on a sampling of the bands 8x denser than the design grid
    /// exceeds it by more than `overshoot`.
    fn check_equiripple(
        name: &str,
        r: &Remez<f64>,
        bands: &[[f64; 2]],
        target: impl Fn(usize, f64) -> (f64, f64),
        sym: Symmetry,
        fs: f64,
        overshoot: f64,
    ) {
        let band_of = |f: f64| bands.iter().position(|&[a, b]| f >= a - 1e-12 && f <= b + 1e-12).expect("in a band");
        let err = |f: f64| {
            let b = band_of(f);
            let (d, w) = target(b, f);
            w * (d - amplitude(&r.taps, sym, 2.0 * PI * f / fs))
        };
        let mut worst_level = 0.0f64;
        let mut sign = 0.0;
        for &f in &r.extremal {
            let e = err(f);
            worst_level = worst_level.max((e.abs() - r.deviation).abs());
            assert!(e * sign <= 0.0, "{name}: no alternation at {f}");
            sign = e.signum();
        }
        let mut peak = 0.0f64;
        for &[a, b] in bands {
            let n = 8 * 16 * r.taps.len();
            for k in 0..=n {
                peak = peak.max(err(a + (b - a) * k as f64 / n as f64).abs());
            }
        }
        println!(
            "{name}: delta {:.3e}, |E| - delta at the reference {worst_level:.1e}, dense peak / delta - 1 = {:.1e}, {} iterations",
            r.deviation,
            peak / r.deviation - 1.0,
            r.iterations
        );
        assert!(worst_level < 1e-8 * r.deviation + NOISE, "{name}: {worst_level}");
        assert!(peak <= r.deviation * (1.0 + overshoot) + NOISE, "{name}: {peak} {}", r.deviation);
    }

    /// Off-grid peaks of a grid design: near a ripple peak the error falls off
    /// quadratically, and a grid of 16 points per coefficient lands within half a spacing
    /// of every peak. Where the ripples crowd together at band edges that misses the peak
    /// by a few percent of the deviation.
    const GRID_OVERSHOOT: f64 = 0.05;

    /// What the refinement levels the peaks to.
    const REFINED: f64 = 1e-9;

    /// Absolute floor of the error at the peaks: the taps come from the polynomial sampled
    /// across the transition bands too, where the reference's Lebesgue function (up to
    /// about 1e5 for the long, narrow-transition designs here) multiplies the rounding.
    const NOISE: f64 = 1e-10;

    #[test]
    fn remez_is_equiripple() {
        type Case<'a> = (usize, &'a [[f64; 2]], &'a [f64], &'a [f64]);
        let cases: [Case; 5] = [
            (29, &[[0.0, 0.17265], [0.26265, 0.5]], &[1.0, 0.0], &[1.0, 10.0]),
            (30, &[[0.0, 0.2], [0.25, 0.5]], &[1.0, 0.0], &[1.0, 1.0]),
            (55, &[[0.0, 0.1], [0.15, 0.25], [0.3, 0.5]], &[0.0, 1.0, 0.0], &[3.0, 1.0, 3.0]),
            (101, &[[0.0, 0.2], [0.23, 0.33], [0.36, 0.5]], &[1.0, 0.0, 1.0], &[1.0, 5.0, 1.0]),
            (65, &[[0.0, 0.1], [0.12, 0.5]], &[0.0, 1.0], &[1.0, 1.0]),
        ];
        for (n, bands, des, wt) in cases {
            let r = pm_grid(n, bands, des, wt, Symmetry::Even, 1.0);
            check_equiripple(&format!("remez grid {n}"), &r, bands, |b, _| (des[b], wt[b]), Symmetry::Even, 1.0, GRID_OVERSHOOT);
            let refined = pm(n, bands, des, wt, Symmetry::Even, 1.0);
            check_equiripple(&format!("remez {n}"), &refined, bands, |b, _| (des[b], wt[b]), Symmetry::Even, 1.0, REFINED);
            // The grid problem is a relaxation: its optimum cannot beat the continuous one.
            assert!(r.deviation <= refined.deviation * (1.0 + 1e-12));
        }
    }

    #[test]
    fn remez_long_designs_converge() {
        // Long lowpass designs, where an equispaced start fails in double precision
        // (Filip 2016). Reference scaling starts from the half-length design.
        for (n, fp, fsb) in [(301, 0.1, 0.11), (1001, 0.2, 0.203), (2001, 0.0625, 0.066)] {
            let bands = [[0.0, fp], [fsb, 0.5]];
            let r = pm(n, &bands, &[1.0, 0.0], &[1.0, 1.0], Symmetry::Even, 1.0);
            check_equiripple(&format!("remez long {n}"), &r, &bands, |b, _| ([1.0, 0.0][b], 1.0), Symmetry::Even, 1.0, REFINED);
        }
    }

    #[test]
    fn remez_differentiator() {
        // 1973 paper, prologue example 2: N = 32 full-band differentiator, peak relative
        // error 0.0062 (on its grid). Desired f, weight 1 / f (relative error), as scipy's
        // type 'differentiator', and scipy 1.18.1's taps for the same grid.
        let bands = [[0.0, 0.5]];
        let spec = |_: usize, f: f64| (f, if f > 0.0 { 1.0 / f } else { 1.0 });
        let grid = RemezOptions { refine: false, ..RemezOptions::default() };
        let r = remez_with::<thermite::Vector<f64>>(32, &bands, Symmetry::Odd, 1.0, grid, spec).expect("converges");
        assert!((r.deviation - 0.0062).abs() < 0.00005, "{}", r.deviation);
        let scipy = [
            -0.00062713069210967, 0.00085633410561692, -0.00042418557439164, 0.00039901533467198, -0.00043437281904805,
            0.0004996948261121, -0.00059634992961199, 0.00073277052988143, -0.00093002701375515, 0.00122700393626819,
            -0.0017012817603737, 0.00252723421463497, -0.00416011585362514, 0.00812945531789958, -0.02253909705813611,
            0.20266535417976278,
        ];
        check_close("scipy differentiator", &r.taps, &mirror(&scipy, 32, -1.0), 1e-12);
        let r = remez_with::<thermite::Vector<f64>>(32, &bands, Symmetry::Odd, 1.0, RemezOptions::default(), spec).expect("converges");
        // Q(f) = sin(pi f) vanishes at 0, so the design starts one grid spacing up
        // (0.5 / (16 r), r = 16 coefficients), as scipy and the 1973 program do.
        let designed = [[0.5 / (16.0 * 16.0), 0.5]];
        check_equiripple("differentiator", &r, &designed, |_, f| (f, 1.0 / f), Symmetry::Odd, 1.0, REFINED);
    }

    #[test]
    fn remez_hilbert() {
        // 1973 paper: N = 20 Hilbert transformer on [0.05, 0.5], peak error 0.02 (as
        // printed), and scipy 1.18.1's taps on the same grid.
        let r = pm_grid(20, &[[0.05, 0.5]], &[1.0], &[1.0], Symmetry::Odd, 1.0);
        assert!((r.deviation - 0.02).abs() < 0.001, "{}", r.deviation);
        let scipy = [
            0.01602619739137702, 0.01417328575747131, 0.02045243854552225, 0.02873688748298309, 0.03985258209689889,
            0.05533329900907392, 0.07854275629479199, 0.1182375564816, 0.20664125464275573, 0.6347561803482324,
        ];
        check_close("scipy hilbert 20", &r.taps, &mirror(&scipy, 20, -1.0), 1e-12);
        let r = pm(20, &[[0.05, 0.5]], &[1.0], &[1.0], Symmetry::Odd, 1.0);
        check_equiripple("hilbert 20", &r, &[[0.05, 0.5]], |_, _| (1.0, 1.0), Symmetry::Odd, 1.0, REFINED);
        // scipy's 11-tap type III on [0.1, 0.4]: the band is symmetric about 1/4, so the
        // even offsets from the centre vanish.
        let r = pm(11, &[[0.1, 0.4]], &[1.0], &[1.0], Symmetry::Odd, 1.0);
        for i in [1, 3, 5, 7, 9] {
            assert!(r.taps[i].abs() < 1e-14, "{i} {}", r.taps[i]);
        }
        check_equiripple("hilbert 11", &r, &[[0.1, 0.4]], |_, _| (1.0, 1.0), Symmetry::Odd, 1.0, REFINED);
    }

    #[test]
    fn remez_reports_non_convergence() {
        let opts = RemezOptions { max_iterations: 1, ..RemezOptions::default() };
        let res = remez_with::<thermite::Vector<f64>>(41, &[[0.0, 0.2], [0.25, 0.5]], Symmetry::Even, 1.0, opts, |b, _| ([1.0, 0.0][b], 1.0));
        assert!(matches!(res, Err(thermite_dsp::fir::RemezError::NotConverged(_))));
    }

    #[test]
    fn halfband_matches_the_two_band_design() {
        // The optimal two-band design with equal weights and edges symmetric about 1/4 is
        // a halfband (Vaidyanathan-Nguyen), and the trick reaches it from a one-band design.
        for (n, fp) in [(11, 0.2), (31, 0.22), (63, 0.2), (127, 0.24)] {
            let hb = halfband::<thermite::Vector<f64>>(n, fp, 1.0).expect("converges");
            let direct = pm(n, &[[0.0, fp], [0.5 - fp, 0.5]], &[1.0, 0.0], &[1.0, 1.0], Symmetry::Even, 1.0);
            assert_eq!(hb.taps[n / 2], 0.5);
            for i in 0..n {
                if (i as isize - (n / 2) as isize) % 2 == 0 && i != n / 2 {
                    assert_eq!(hb.taps[i], 0.0);
                }
            }
            check_close(&format!("halfband {n}"), &hb.taps, &direct.taps, 1e-9);
            // Off-grid refinement may stop once the peaks are level to half the precision
            // (it stalls on round-off), so two routes to the same optimum agree to about
            // sqrt(eps) relative, not to the last digits.
            let tol = 2.0 * f64::EPSILON.sqrt();
            assert!((hb.deviation / direct.deviation - 1.0).abs() < tol, "{n}: hb {:e} direct {:e}", hb.deviation, direct.deviation);
        }
    }

    #[test]
    fn hilbert_matches_the_direct_design() {
        // The shifted halfband is the minimax Hilbert transformer: the odd-symmetric
        // design with A = -1 on [low, 1/2 - low].
        for (n, low) in [(11, 0.05), (31, 0.03), (63, 0.02)] {
            let h = hilbert::<thermite::Vector<f64>>(n, low, 1.0).expect("converges");
            let direct = pm(n, &[[low, 0.5 - low]], &[-1.0], &[1.0], Symmetry::Odd, 1.0);
            check_close(&format!("hilbert {n}"), &h.taps, &direct.taps, 1e-9);
            assert!((h.deviation / direct.deviation - 1.0).abs() < 1e-9);
            // -j sgn: the first tap after the centre is positive (2 / pi ideally).
            assert!(h.taps[n / 2 + 1] > 0.0);
        }
    }
}


mod smoothing_and_peaks {
    #![allow(clippy::excessive_precision)]
    use thermite::prelude::*;
    use thermite_dsp::signal::{PeakSpec, Range, detrend, find_peaks, unwrap};
    use thermite_dsp::smoothing::{MovingMedian, MovingStats, SavgolEdge, hampel, savgol_coeffs, savgol_filter};

    type S = Vector<f64>;
    type V4 = thermite::backend::scalar::f64x4;

    fn sig() -> Vec<f64> {
        (0..120)
            .map(|i| {
                let t = i as f64;
                ((i * 7 + 3) % 13) as f64 / 13.0 - 0.5 + (0.15 * t).sin() + 0.3 * (0.9 * t + 1.0).sin()
            })
            .collect()
    }

    fn check(name: &str, got: &[f64], want: &[f64], tol: f64) {
        assert_eq!(got.len(), want.len(), "{name} length");
        let worst = got.iter().zip(want).fold(0.0f64, |m, (g, w)| m.max((g - w).abs()));
        println!("{name}: worst {worst:.2e}");
        assert!(worst < tol, "{name}: {worst}");
    }

    fn filt(x: &[f64], half: usize, order: usize, deriv: usize, delta: f64, edge: SavgolEdge<f64>) -> Vec<f64> {
        let xs: Vec<S> = x.iter().map(|&v| S::splat(v)).collect();
        let mut out = vec![S::ZERO; x.len()];
        savgol_filter(&xs, &mut out, half, order, deriv, delta, edge);
        out.iter().map(|v| v.extract::<0>()).collect()
    }

    // scipy 1.18.1 on sig() (savgol_coeffs with use="dot", savgol_filter, find_peaks,
    // numpy unwrap, detrend).
    const SG_C_11_3_0: [f64; 11] = [-0.08391608391608424, 0.02097902097902106, 0.10256410256410292, 0.16083916083916133, 0.19580419580419633, 0.20745920745920804, 0.19580419580419633, 0.16083916083916128, 0.10256410256410284, 0.020979020979021018, -0.08391608391608417];
    const SG_C_11_3_1_POS2: [f64; 11] = [-0.40792540792540793, -0.135198135198134, 0.03807303807303965, 0.12975912975913145, 0.15773115773115892, 0.1398601398601404, 0.09401709401709397, 0.038073038073037455, -0.010101010101010777, -0.032634032634033014, -0.0116550116550109];
    const SG_C_21_6_2: [f64; 21] = [0.015341336065810965, -0.027053335284894158, -0.01572072620419974, 0.0100711462448616, 0.02911312342667063, 0.033215245740225954, 0.022839047812058862, 0.003401808274850937, -0.017747245868240568, -0.033678780293554166, -0.039563239821186785, -0.03367878029355318, -0.017747245868238753, 0.0034018082748533567, 0.02283904781206116, 0.03321524574022774, 0.02911312342667141, 0.01007114624486128, -0.01572072620420116, -0.027053335284895168, 0.015341336065811909];
    const SG_INTERP: [f64; 120] = [0.2346328930054434, 0.28419948219883606, 0.3494191902230609, 0.430292017078118, 0.5268179627640069, 0.6213319317215753, 0.7626421576170503, 0.8725387612520235, 0.8836752717138324, 0.80552964557032, 0.7325471429767956, 0.7883266101196835, 0.7623907594865096, 0.9744011173748159, 0.9722601101194823, 1.0262621578487532, 0.8652600724275046, 0.5881864997767928, 0.3215409883355742, 0.14197926446932518, 0.036829729464187576, -0.0676307222392965, -0.23159191978427487, -0.4373151148667595, -0.5837155861937929, -0.8297924854620303, -0.7670914254791155, -0.787051717140671, -0.6315848850571303, -0.6470940844742566, -0.8160348164396345, -1.0384798759742524, -1.1906616871201665, -1.2019183603984978, -1.0918198269250454, -0.9393770315847729, -0.8076270742902955, -0.6806497026039156, -0.7463693503496299, -0.5511242831966301, -0.40530640271614604, 0.0006523529507503623, 0.2993282393522561, 0.42686775777201835, 0.39951133309600584, 0.31522401599390815, 0.2935400733729542, 0.39919973416652854, 0.60741954166136, 0.8371265393431577, 1.0270480349300468, 0.9113963870377533, 0.9249040463155436, 0.8127827935310912, 0.9744975869634693, 1.1011475660933527, 1.114575938608, 0.9579630187297925, 0.6563275301082163, 0.315410537492235, 0.05975435167728786, -0.04320159453452055, -0.015609334746090456, 0.06625261218084816, -0.13720779122019264, -0.26451333458255893, -0.5845826947022255, -0.6395523882346699, -0.6493678995018286, -0.6383085012836248, -0.684058302541096, -0.8409063338050299, -1.0809471976991043, -1.2978104181758578, -1.3701188373168833, -1.23666683541519, -0.9264316677793061, -0.8064185907054853, -0.5997980267913214, -0.6569076971775973, -0.5403050593046682, -0.4179148340613496, -0.23300636049706974, -0.018637577053293344, 0.1414158114964221, 0.1900159337748773, 0.15381639615804027, 0.1370166518943779, 0.2564988031791335, 0.567487632696041, 0.7503294844190362, 1.0554441274106554, 1.0518343315882508, 1.1032124061749755, 1.0313968002280847, 0.955435792480982, 0.9319039141081475, 0.9285614097717698, 0.8655943480211447, 0.6932153304486823, 0.44687974609728015, 0.23830501288719844, 0.18905623742872904, 0.0712057401826531, 0.18693103305391892, 0.08180326145507333, 0.04239134767070088, -0.17850299333865843, -0.46739807388025745, -0.7029644221989051, -0.8292058731359566, -0.8793725684271549, -0.9325557702908609, -1.035854476032205, -1.1510524795470847, -1.1661887855494026, -1.122960135959315, -1.0315858450482889, -0.8920659128163245, -0.704400339263422];
    const SG_MIRROR_D1: [f64; 120] = [-3.3306690738754696e-16, -0.15565614413644122, -0.0017924474665462764, 1.263834174032417, 0.20862319777114358, 1.9604994646479326, 0.9940106242034767, 1.2540330396450332, -0.9274613206115211, -0.40776754905428936, -1.1425221630729272, 0.08022621140410657, 1.4462087995592727, 1.7586223129766756, 0.6236019557898611, -1.2481738662397022, -1.852074968426494, -3.6705112066644032, -2.0248595209101476, -1.8826988015356816, -0.0760933626341261, -1.3423747261356804, -1.093547655286626, -2.9086683540696736, -2.5567572510078316, -0.9663109173839683, 0.7429567339127476, 1.3817015838872155, 0.5886812175815357, -0.1747014515377605, -3.0004208676778226, -2.187287456766987, -1.8278856525294256, 1.3054629687999653, 1.6696719451550466, 2.786809827689197, 0.5546212204509675, -0.3834468653405917, 0.07792114545023493, 1.6905066123461503, 3.314231080745847, 3.778141695271107, 3.489171525922548, -0.14356260097867218, -0.9815130805951652, -2.070729773884772, 0.6847386887697814, 1.7798461817909477, 3.9212488296770154, 1.960804225416841, 0.06318454670324991, -1.2094962534508138, -1.0527316366210542, 0.2511998412730827, 1.5505323648827312, 2.4232570059848157, -0.7668359546564055, -2.348095691889177, -4.898738384588364, -3.2721692357888807, -2.133844501508504, 1.21637437749691, 0.7820642230089541, -0.3216788472505743, -1.9916804211625387, -2.9476063425162033, -2.4251705837264517, -0.7554493096202679, 1.6081328097736454, 0.1640302609088493, -0.4663976141294235, -3.3078614680971565, -2.724698553455605, -2.333892343374055, 1.3732969648581688, 2.3517877183137026, 2.8426074258354928, 1.9065476824433383, 0.39840919552077536, -0.4070881111508361, 0.21701660836251685, 2.621045346826625, 2.2443699694186194, 2.83178991452555, 0.3294644312801103, -0.02740495474324295, -1.3213033744689415, 1.0254419702010722, 1.76679661225206, 3.0734232074378993, 3.1251977016209023, 1.7580320568952021, -0.13304779411618373, -1.2681042162159424, -0.22361794359973142, -0.7731772669697332, 0.7387146920921097, -0.6349015665556317, -0.6755194720931282, -2.832831211953661, -1.9661163870017944, -2.252180970697067, -0.7529822164777741, 0.5963775095269486, 0.7207960251094198, -0.5039072608959003, -2.1563396979728378, -2.242799124255777, -3.4734780395131084, -1.4456880347819916, -1.2460652355668977, 0.417425447016351, -0.9229710323068547, -0.47183776792982046, -1.823335295537831, -0.9757828330764743, 1.1379348441287824, 2.499753292523693, 1.9965039147899195, -4.440892098500626e-16];
    const SG_NEAREST: [f64; 120] = [0.15938527320200738, 0.36127830648069953, 0.3821372637112441, 0.46405205173934827, 0.4976084588309932, 0.6027890468053305, 0.7725228473230054, 0.9036104743889246, 0.9091838996193293, 0.819097031363509, 0.7923046479629636, 0.603314052591766, 0.8098916042430346, 0.8818142930317094, 1.146901894264904, 0.9992791527148929, 0.9033646178061476, 0.5946592972129789, 0.27902314773866677, 0.08629199945248646, 0.010205950563429989, -0.04850945120895597, -0.1685640226976589, -0.3100344116588483, -0.7346493219654975, -0.8078974852136618, -0.9260740399640928, -0.6698542323413115, -0.6641045198318527, -0.5589443574815374, -0.7423118537053608, -1.0479162357905274, -1.2729173151761866, -1.2950553525298139, -1.129168804196579, -0.8803277465123827, -0.6290416845583029, -0.7639685501296465, -0.6917897580305368, -0.7370811212867434, -0.35424459435337047, -0.08695504360802762, 0.38535846760106496, 0.5533411417781021, 0.45813245918428147, 0.26523791975149025, 0.1729159712561092, 0.2958935168484237, 0.6124630722091011, 1.0150449313575944, 0.9974212056361639, 1.0338965719971942, 0.7701738636669265, 0.8351891353243777, 0.8204371391549465, 1.1335623274694102, 1.2411298104299973, 1.0705149975397616, 0.6734514113786914, 0.22435462945186158, -0.07391295454560212, -0.10555986907280301, 0.10871153664635726, 0.03715916670675634, 0.039251814971447585, -0.3530542187179872, -0.534260096094365, -0.8255504399078559, -0.6850611843188044, -0.5649976793651614, -0.5701081264346115, -0.7693162071938321, -1.1061893284284348, -1.4045997296325234, -1.4653168956399316, -1.1804468937293056, -1.0076913294250538, -0.6269917357887944, -0.6326951083449852, -0.5405132276720649, -0.6998673128556222, -0.48679924793129326, -0.22730282449970932, 0.04462046814459894, 0.21783054128358287, 0.2217687185128618, 0.11342355125691223, 0.0677838850308203, 0.279059268323435, 0.4189043450840819, 0.8802259605425178, 1.0288107434974243, 1.22606095133005, 1.0097849891928037, 0.9873754308345397, 0.926353698663953, 0.9274457688915662, 0.9559139354614592, 0.9043441413025342, 0.7107908861545786, 0.44285160838758686, 0.28401871601001216, 0.00403330738358032, 0.13254982378016802, 0.11134001250792488, 0.26347452572052127, 0.0068686487330823776, -0.15834764481968044, -0.4750164957797676, -0.7453736798773218, -0.870987836549317, -0.8891300663481536, -0.9066683447478077, -0.9815559678762248, -1.041637118572443, -1.3308164916859686, -1.226439672081169, -1.1036091586772874, -0.8271746807641407, -0.7413740094027008];
    const SG_WRAP: [f64; 120] = [0.007613200678029126, 0.3060772555034654, 0.4515511856068814, 0.46405205173934827, 0.4976084588309932, 0.6027890468053305, 0.7725228473230054, 0.9036104743889246, 0.9091838996193293, 0.819097031363509, 0.7923046479629636, 0.603314052591766, 0.8098916042430346, 0.8818142930317094, 1.146901894264904, 0.9992791527148929, 0.9033646178061476, 0.5946592972129789, 0.27902314773866677, 0.08629199945248646, 0.010205950563429989, -0.04850945120895597, -0.1685640226976589, -0.3100344116588483, -0.7346493219654975, -0.8078974852136618, -0.9260740399640928, -0.6698542323413115, -0.6641045198318527, -0.5589443574815374, -0.7423118537053608, -1.0479162357905274, -1.2729173151761866, -1.2950553525298139, -1.129168804196579, -0.8803277465123827, -0.6290416845583029, -0.7639685501296465, -0.6917897580305368, -0.7370811212867434, -0.35424459435337047, -0.08695504360802762, 0.38535846760106496, 0.5533411417781021, 0.45813245918428147, 0.26523791975149025, 0.1729159712561092, 0.2958935168484237, 0.6124630722091011, 1.0150449313575944, 0.9974212056361639, 1.0338965719971942, 0.7701738636669265, 0.8351891353243777, 0.8204371391549465, 1.1335623274694102, 1.2411298104299973, 1.0705149975397616, 0.6734514113786914, 0.22435462945186158, -0.07391295454560212, -0.10555986907280301, 0.10871153664635726, 0.03715916670675634, 0.039251814971447585, -0.3530542187179872, -0.534260096094365, -0.8255504399078559, -0.6850611843188044, -0.5649976793651614, -0.5701081264346115, -0.7693162071938321, -1.1061893284284348, -1.4045997296325234, -1.4653168956399316, -1.1804468937293056, -1.0076913294250538, -0.6269917357887944, -0.6326951083449852, -0.5405132276720649, -0.6998673128556222, -0.48679924793129326, -0.22730282449970932, 0.04462046814459894, 0.21783054128358287, 0.2217687185128618, 0.11342355125691223, 0.0677838850308203, 0.279059268323435, 0.4189043450840819, 0.8802259605425178, 1.0288107434974243, 1.22606095133005, 1.0097849891928037, 0.9873754308345397, 0.926353698663953, 0.9274457688915662, 0.9559139354614592, 0.9043441413025342, 0.7107908861545786, 0.44285160838758686, 0.28401871601001216, 0.00403330738358032, 0.13254982378016802, 0.11134001250792488, 0.26347452572052127, 0.0068686487330823776, -0.15834764481968044, -0.4750164957797676, -0.7453736798773218, -0.870987836549317, -0.8891300663481536, -0.9066683447478077, -0.9815559678762248, -1.041637118572443, -1.3308164916859686, -1.226439672081169, -1.1730230805729247, -0.8609770914162261, -0.41666107614800174];
    const SG_CONST: [f64; 120] = [0.24831509779814087, 0.37398256713729006, 0.35672874239806307, 0.46405205173934827, 0.4976084588309932, 0.6027890468053305, 0.7725228473230054, 0.9036104743889246, 0.9091838996193293, 0.819097031363509, 0.7923046479629636, 0.603314052591766, 0.8098916042430346, 0.8818142930317094, 1.146901894264904, 0.9992791527148929, 0.9033646178061476, 0.5946592972129789, 0.27902314773866677, 0.08629199945248646, 0.010205950563429989, -0.04850945120895597, -0.1685640226976589, -0.3100344116588483, -0.7346493219654975, -0.8078974852136618, -0.9260740399640928, -0.6698542323413115, -0.6641045198318527, -0.5589443574815374, -0.7423118537053608, -1.0479162357905274, -1.2729173151761866, -1.2950553525298139, -1.129168804196579, -0.8803277465123827, -0.6290416845583029, -0.7639685501296465, -0.6917897580305368, -0.7370811212867434, -0.35424459435337047, -0.08695504360802762, 0.38535846760106496, 0.5533411417781021, 0.45813245918428147, 0.26523791975149025, 0.1729159712561092, 0.2958935168484237, 0.6124630722091011, 1.0150449313575944, 0.9974212056361639, 1.0338965719971942, 0.7701738636669265, 0.8351891353243777, 0.8204371391549465, 1.1335623274694102, 1.2411298104299973, 1.0705149975397616, 0.6734514113786914, 0.22435462945186158, -0.07391295454560212, -0.10555986907280301, 0.10871153664635726, 0.03715916670675634, 0.039251814971447585, -0.3530542187179872, -0.534260096094365, -0.8255504399078559, -0.6850611843188044, -0.5649976793651614, -0.5701081264346115, -0.7693162071938321, -1.1061893284284348, -1.4045997296325234, -1.4653168956399316, -1.1804468937293056, -1.0076913294250538, -0.6269917357887944, -0.6326951083449852, -0.5405132276720649, -0.6998673128556222, -0.48679924793129326, -0.22730282449970932, 0.04462046814459894, 0.21783054128358287, 0.2217687185128618, 0.11342355125691223, 0.0677838850308203, 0.279059268323435, 0.4189043450840819, 0.8802259605425178, 1.0288107434974243, 1.22606095133005, 1.0097849891928037, 0.9873754308345397, 0.926353698663953, 0.9274457688915662, 0.9559139354614592, 0.9043441413025342, 0.7107908861545786, 0.44285160838758686, 0.28401871601001216, 0.00403330738358032, 0.13254982378016802, 0.11134001250792488, 0.26347452572052127, 0.0068686487330823776, -0.15834764481968044, -0.4750164957797676, -0.7453736798773218, -0.870987836549317, -0.8891300663481536, -0.9066683447478077, -0.9815559678762248, -1.041637118572443, -1.3308164916859686, -1.226439672081169, -1.1984316018861056, -0.7797634591597316, -0.40949545817183686];
    const FP_ALL: [usize; 55] = [1, 3, 5, 8, 10, 12, 14, 16, 18, 21, 23, 25, 27, 29, 31, 34, 36, 38, 40, 42, 44, 47, 49, 51, 53, 55, 57, 60, 62, 64, 66, 68, 70, 73, 75, 77, 79, 81, 83, 86, 88, 90, 92, 94, 96, 99, 101, 103, 105, 107, 109, 112, 114, 116, 118];
    const FP_PROM: [f64; 55] = [0.5514083710902121, 0.4184595785921096, 0.2704993736465535, 0.9006394851245372, 0.30129732526731745, 0.2583992395536676, 1.406978154124992, 0.24631851249107406, 0.2765033628775067, 0.6042643503281376, 0.2001429450715042, 0.281573751153097, 0.3317686566437356, 0.8455009882004723, 0.2609742788831053, 0.18440786426774813, 0.6062375385323431, 0.4008561185226749, 0.0619915206133172, 0.30711497870726306, 1.0276747436044102, 0.10774609332850854, 0.7191970256668804, 0.3758000437362812, 0.37227827794820034, 0.32735676979436756, 3.1275944573884997, 0.2986421075874139, 0.6474286848707247, 0.3813861201265366, 0.1482195748987568, 0.30374231185664113, 0.8967465331971528, 0.2693734744441765, 0.1556258429781423, 0.39005345468575015, 0.5912886360726906, 0.19006876008752283, 0.45484129014868635, 0.5725422687499447, 0.2137153205851335, 0.19404462713512305, 3.0356301739671414, 0.3080853651608588, 0.6482660360447545, 0.4193816207559289, 0.17192734158365153, 0.3491638299628103, 0.7592573093979682, 0.16998516809908204, 0.3323997738703752, 0.6378818330237868, 0.2746896280734201, 0.28353009578293276, 0.21518794530886287];
    const FP_LB: [usize; 55] = [0, 2, 0, 0, 9, 11, 0, 15, 17, 20, 22, 24, 26, 26, 30, 33, 33, 37, 33, 33, 33, 46, 33, 50, 52, 33, 33, 59, 61, 63, 65, 67, 67, 72, 74, 74, 74, 80, 74, 74, 74, 74, 74, 93, 95, 98, 100, 102, 102, 106, 108, 111, 113, 115, 115];
    const FP_RB: [usize; 55] = [4, 4, 7, 11, 11, 13, 33, 33, 33, 33, 33, 26, 28, 33, 33, 35, 39, 39, 41, 43, 46, 48, 52, 52, 54, 56, 74, 61, 74, 74, 67, 69, 74, 74, 76, 78, 80, 82, 85, 87, 89, 91, 115, 95, 115, 115, 102, 104, 115, 115, 115, 115, 115, 117, 119];
    const FP_W: [f64; 55] = [0.9359489065122273, 0.94420764748683, 1.3223493858944488, 1.4597437179375916, 0.7520924309837635, 0.7131945391029149, 4.956217335864093, 0.6470261399379851, 0.7728125154837393, 1.0099005543942816, 0.6166047581018717, 0.793923450657342, 0.7409990632792507, 1.4689917267192314, 0.7235701169551625, 0.6102448818389234, 1.0227772187668975, 0.9446628386382301, 0.5394534640687851, 0.6714407484485108, 3.266035321019551, 0.570452342017191, 1.3382807908390149, 0.7697390708725891, 0.9399981184607498, 0.7193728286679217, 12.796062502466462, 0.8087475698896398, 1.2860417785841065, 0.7336865517767563, 0.6068539435677991, 0.7779260940343704, 1.5235001975260616, 0.7416452815834305, 0.6125044675509628, 0.7434193908447497, 1.1885381345220054, 0.6654464006225567, 1.5594209230057885, 1.11372065963117, 0.6863404988816484, 0.6083902592946231, 14.505164661698899, 0.7774674905397063, 1.7079026954780119, 0.7656311922410879, 0.6267749891708547, 0.8243041637883408, 1.254867481592001, 0.6008519737224844, 0.8871111276676373, 1.0705963124896556, 0.6908444269877378, 0.8016773874175698, 0.6266167615186049];
    const FP_LIPS: [f64; 55] = [0.6167306622832454, 2.5, 4.817698969237083, 7.285394573895481, 9.5, 11.786805460897085, 11.552161120248012, 15.5, 17.5, 20.5, 22.5, 24.5, 26.75900093672075, 28.13539160629852, 30.5, 33.88975511816108, 35.522055481716905, 37.5, 39.960546535931215, 41.82855925155149, 41.62246498565753, 46.92954765798281, 48.56433075261328, 50.5, 52.56000188153925, 54.78062717133208, 46.15240427613667, 59.5, 61.5, 63.5, 65.5, 67.72207390596563, 69.3144605605599, 72.5, 74.88749553244904, 76.75658060915525, 78.311461865478, 80.83455359937744, 82.75901244531835, 85.38627934036883, 87.81365950111835, 89.89160974070538, 87.20230368659901, 93.5, 95.5, 98.5, 100.5, 102.67569583621166, 104.33409397602787, 106.5, 108.5, 111.5, 113.5, 115.69832261258243, 117.8733832384814];
    const FP_RIPS: [f64; 55] = [1.5526795687954726, 3.44420764748683, 6.1400483551315315, 8.745138291833072, 10.252092430983764, 12.5, 16.508378456112105, 16.147026139937985, 18.27281251548374, 21.50990055439428, 23.11660475810187, 25.293923450657342, 27.5, 29.60438333301775, 31.223570116955162, 34.5, 36.5448327004838, 38.44466283863823, 40.5, 42.5, 44.88850030667708, 47.5, 49.902611543452295, 51.26973907087259, 53.5, 55.5, 58.948466778603134, 60.30874756988964, 62.78604177858411, 64.23368655177676, 66.1068539435678, 68.5, 70.83796075808596, 73.24164528158343, 75.5, 77.5, 79.5, 81.5, 84.31843336832414, 86.5, 88.5, 90.5, 101.70746834829791, 94.2774674905397, 97.20790269547801, 99.26563119224109, 101.12677498917085, 103.5, 105.58896145761987, 107.10085197372248, 109.38711112766764, 112.57059631248966, 114.19084442698774, 116.5, 118.5];
    const FP_SEL: [usize; 12] = [1, 8, 14, 21, 44, 49, 57, 62, 86, 92, 99, 105];
    const FP_SEL_PROM: [f64; 12] = [0.5514083710902121, 0.9006394851245372, 1.0381083740284323, 0.6042643503281376, 1.0276747436044102, 0.7191970256668804, 0.9172128857793495, 0.6474286848707247, 0.5725422687499447, 0.889082254140696, 0.4193816207559289, 0.7592573093979682];
    const FP_SEL_W: [f64; 12] = [1.3103284691171182, 5.912848665800144, 5.022158376365375, 1.4138607761519957, 3.9209064201488744, 3.3002048842336364, 3.530262194073295, 3.2180723833797344, 1.559208923483638, 3.2413205503652165, 1.0718836691375344, 1.756814474228804];
    const WRAPPED: [f64; 120] = [1.3, 2.6449812523436105, -2.2483539798538303, -0.813859660627591, 0.6649427370879637, 2.1876063004170336, -2.529610820767346, -0.9210027940574403, 0.7294737140203451, 2.4209426947204515, -2.1307596277153538, -0.3603411216777602, 1.4478371043777714, -2.990680437639381, -1.1108845191254604, 0.8025903648955389, 2.748210846705109, -1.5588220958482153, 0.4461721228165191, 2.4782460771269528, -1.7476153437255293, 0.33306555930908954, 2.4351521833643788, -1.7265455775807386, 0.41228959978976404, 2.566375757209789, -1.5496071830943257, 0.6285438389496656, 2.8154485959392783, -1.2742950193064808, 0.9234504686371685, 3.1232558564075865, -0.9603132080346437, 1.2368653175738846, -2.8538216601984727, -0.668234308011928, 1.5082285597784493, -2.609809064723368, -0.45813898580469764, 1.677924757698787, -2.48689286533769, -0.3882667335676576, 1.6886216964163236, -2.5413546990446214, -0.513707935606991, 1.4865579415921355, -2.8254926746284035, -0.8851666571166384, 1.0227502053793989, 2.8967384373004457, -1.547821940185575, 0.25409340546670084, 2.0180446401060226, -2.5403131799126695, -0.8556712877022191, 0.7878236051448824, 2.389312940285197, -2.335142155786106, -0.8198177594935218, 0.6515626231314071, 2.078570630385282, -2.8222964987851045, -1.4848739025951379, -0.19244042522556737, 1.055022845689609, 2.2576472246125143, -2.8675092072960005, -1.7537209818020663, -0.6837079736262175, 0.34310466493620106, 1.3273997600155476, 2.269966409458187, -3.111487296686759, -2.24959528047688, -1.4264478072945204, -0.6408529941626265, 0.10847490398893651, 0.8229122806302789, 1.5039227373646915, 2.1530534256868368, 2.7719311799097017, -2.92092685625345, -2.3573762562114293, -1.8187615871793437, -1.3031797823515685, -0.8086702047572968, -0.3332195478318081, 0.12523313236557415, 0.5687912658650108, 0.9995955113064472, 1.4198184054078613, 1.8316589327549568, 2.237337029484829, 2.6390880346018353, 3.0391571027941584, -2.8433917144632646, -2.439939862415527, -2.031431744785563, -1.6156390961474598, -1.1903518586091038, -0.7533837058059148, -0.30257750757821916, 0.16418927832681765, 0.648999301004993, 1.153890110856865, 1.6808490667729232, 2.231808368771412, 2.808640228504474, -2.8700331174754923, -2.2361026969154865, -1.5710889899288305, -0.8734048614774738, -0.1415448355625758, 0.6259111418695168, 1.4302941535316562, 2.272842983782334, -3.128484284869642, -2.206271900925514, -1.2427608992727233, -0.23711023265548092];
    const UNWRAPPED: [f64; 120] = [1.3, 2.6449812523436105, 4.034831327325756, 5.4693256465519955, 6.94812804426755, 8.47079160759662, 10.036759793591827, 11.645367820301733, 13.295844328379518, 14.987313309079624, 16.718796293823406, 18.489214799861, 20.29739302591653, 22.142060791078965, 24.021856709592885, 25.935331593613885, 27.880952075423455, 29.857104440049717, 31.86209865871445, 33.894172613024885, 35.95149649935199, 38.03217740238661, 40.1342640264419, 42.25575157267637, 44.39458675004687, 46.548672907466894, 48.715875274342366, 50.89402629638636, 53.08093105337597, 55.2743727453098, 57.47211823325345, 59.671923621023865, 61.87153986376122, 64.06871838936975, 66.26121671877696, 68.44680407096351, 70.62326693875389, 72.78841462143167, 74.94008470035034, 77.07614844385382, 79.19451612799693, 81.29314225976697, 83.37003068975095, 85.4232396014696, 87.45088636490723, 89.45115224210636, 91.42228693306541, 93.36261295057717, 95.27052981307321, 97.14451804499426, 98.98314297468784, 100.78505832034011, 102.54900955497943, 104.27383704214033, 105.95847893435078, 107.60197382719788, 109.2034631623382, 110.7621933734465, 112.27751776973908, 113.748898152364, 115.17590615961788, 116.55822433762708, 117.89564693381705, 119.18808041118662, 120.4355436821018, 121.6381680610247, 122.79619693629579, 123.90998516178972, 124.97999816996557, 126.00681080852799, 126.99110590360733, 127.93367255304997, 128.8354041540846, 129.6972961702945, 130.52044364347685, 131.30603845660875, 132.0553663547603, 132.76980373140165, 133.45081418813606, 134.0999448764582, 134.71882263068107, 135.3091499016975, 135.87270050173953, 136.41131517077162, 136.9268969755994, 137.42140655319366, 137.89685721011915, 138.35530989031653, 138.79886802381597, 139.2296722692574, 139.64989516335882, 140.06173569070592, 140.4674137874358, 140.8691647925528, 141.26923386074512, 141.6698703506673, 142.07332220271505, 142.481830320345, 142.89762296898311, 143.32291020652147, 143.75987835932466, 144.21068455755236, 144.6774513434574, 145.16226136613557, 145.66715217598744, 146.1941111319035, 146.745070433902, 147.32190229363505, 147.92641425483467, 148.56034467539467, 149.22535838238133, 149.9230425108327, 150.65490253674758, 151.42235851417968, 152.22674152584182, 153.0692903560925, 153.9511483946201, 154.87336077856423, 155.83687178021702, 156.84252244683427];
    const DETREND_LIN: [f64; 120] = [-0.29553730984002863, 0.4287348437907121, -0.06519137298771444, 0.35819195743614274, -0.10790227180425738, 0.6389245085362493, 0.5306248075599499, 0.3782726385531909, 1.0133619700350487, 0.41394187388864134, 0.7201629509877063, 0.1274937404057543, 0.7384349836820934, 0.4849594959601733, 1.1803733699294292, 0.6613424626622189, 0.9125847269850405, 0.07983936570884798, 0.3612664804181022, -0.14057420703406875, -0.49418962845792425, 0.11499847370196095, -0.4726093427501812, -0.26754264584692944, -1.1208297780712544, -0.8343322750864097, -1.3084001629543414, -0.6151570207287222, -0.9420019255407104, -0.4481279192586264, -1.1426782776565534, -0.8767802469417004, -1.4555084662171702, -1.785062121859117, -0.943782698944229, -1.1232668113802295, -0.48412976141284286, -1.0355580218538685, -0.629778151499446, -1.0755960444499433, -0.28504393175698245, -0.3421117005385521, 0.5585004494323981, 0.2563092225568826, 0.7440315926602329, 0.17063548580345, -0.27379564728068234, 0.4958017139977123, 0.3929793725009513, 1.2232965047248743, 0.829822390451285, 1.2105461860193139, 0.5188707345532366, 0.946839793090548, 0.5794852669740952, 1.330528699584319, 1.008095681621699, 1.4607023794913239, 0.6930169759311552, -0.13623511387022724, 0.16733074554893418, -0.3113802526744558, 0.34097218402801643, -0.06593248249538772, 0.3203773894628964, -0.4907195437358124, -0.33757621700530804, -1.0262140219574045, -0.4748458764965303, -0.7736644365214238, -0.11469623326500904, -0.644849168822222, -1.3534007164985502, -1.079103490222626, -1.6315534902784745, -0.9349867914337705, -1.0856888825801652, -0.27956878124618334, -0.664698484100186, -0.2303950026452003, -0.8167598868861432, -0.23742424282730648, -0.42256925108308174, 0.5260573628104379, 0.409813209464171, 0.08106357632524669, 0.5524391737686667, -0.015179343149530428, 0.5631981717336747, 0.3544066029802887, 1.2544505823948906, 1.0653297070915153, 1.6432663133521643, 1.0061962512200426, 1.319205368212649, 0.768955314706711, 1.422145102583213, 1.175128100180681, 0.8328112180124041, 1.2571165906000805, 0.4726345177286682, 0.6494856111440672, -0.02367131645514997, 0.5195801365754857, 0.17534005844442296, 0.7503572484380608, 0.11070799844189452, 0.28561691837272407, -0.552205196955426, -0.21488167125330326, -0.639291707722986, -0.9327543533175038, -0.28994876846196943, -0.8439857206001997, -0.564372340695032, -1.2791175684847833, -0.8042711316781734, -1.0828774756293587, -0.2281928282891449, -0.4384570217662602];

    #[test]
    fn savgol_matches_the_classic_tables_and_scipy() {
        // Savitzky-Golay 1964 tables: 5-point quadratic smoothing [-3, 12, 17, 12, -3] / 35,
        // 7-point quadratic [-2, 3, 6, 7, 6, 3, -2] / 21, 5-point first derivative
        // [-2, -1, 0, 1, 2] / 10.
        let c = savgol_coeffs::<f64>(2, 2, 0, 0, 1.0);
        check("sg 5/2", &c, &[-3.0 / 35.0, 12.0 / 35.0, 17.0 / 35.0, 12.0 / 35.0, -3.0 / 35.0], 1e-16);
        let c = savgol_coeffs::<f64>(3, 2, 0, 0, 1.0);
        check("sg 7/2", &c, &[-2.0 / 21.0, 3.0 / 21.0, 6.0 / 21.0, 7.0 / 21.0, 6.0 / 21.0, 3.0 / 21.0, -2.0 / 21.0], 1e-16);
        let c = savgol_coeffs::<f64>(2, 2, 1, 0, 1.0);
        check("sg 5/2 d1", &c, &[-0.2, -0.1, 0.0, 0.1, 0.2], 1e-16);
        // scipy's coefficients come from a Vandermonde least-squares solve: agreement to
        // its conditioning (small windows here).
        check("sg 11/3", &savgol_coeffs::<f64>(5, 3, 0, 0, 1.0), &SG_C_11_3_0, 1e-14);
        check("sg 11/3 d1 pos 2", &savgol_coeffs::<f64>(5, 3, 1, 2 - 5, 0.5), &SG_C_11_3_1_POS2, 1e-13);
        // 21 points, order 6, second derivative: exact rationals (sympy least squares in
        // fractions) arbitrate. scipy's Vandermonde solve is off by ~1e-12 here.
        let exact = [
            0.015341336065973748, -0.027053335285219342, -0.015720726204326508, 0.010071146245059288, 0.029113123427028393,
            0.03321524574048467, 0.02283904781199168, 0.003401808274334859, -0.017747245869200373, -0.033678780294834496,
            -0.039563239822583834, -0.033678780294834496, -0.017747245869200373, 0.003401808274334859, 0.02283904781199168,
            0.03321524574048467, 0.029113123427028393, 0.010071146245059288, -0.015720726204326508, -0.027053335285219342,
            0.015341336065973748,
        ];
        check("sg 21/6 d2 exact", &savgol_coeffs::<f64>(10, 6, 2, 0, 1.0), &exact, 1e-16);
        check("sg 21/6 d2 scipy", &savgol_coeffs::<f64>(10, 6, 2, 0, 1.0), &SG_C_21_6_2, 1e-11);
        let x = sig();
        check("savgol interp", &filt(&x, 4, 2, 0, 1.0, SavgolEdge::Interp), &SG_INTERP, 1e-13);
        check("savgol mirror d1", &filt(&x, 4, 3, 1, 0.1, SavgolEdge::Mirror), &SG_MIRROR_D1, 1e-12);
        check("savgol nearest", &filt(&x, 3, 2, 0, 1.0, SavgolEdge::Nearest), &SG_NEAREST, 1e-13);
        check("savgol wrap", &filt(&x, 3, 2, 0, 1.0, SavgolEdge::Wrap), &SG_WRAP, 1e-13);
        check("savgol constant", &filt(&x, 3, 2, 0, 1.0, SavgolEdge::Constant(0.25)), &SG_CONST, 1e-13);
    }

    #[test]
    fn savgol_reproduces_polynomials() {
        // A polynomial of degree <= order comes through exactly, its derivatives too, at
        // every position of the window, and large windows stay accurate (Gram polynomials).
        for (half, order) in [(3usize, 2usize), (10, 5), (40, 8)] {
            let p = |t: f64| 0.3 - 0.2 * t + 0.05 * t * t - 0.001 * t.powi(3) * if order >= 3 { 1.0 } else { 0.0 };
            let dp = |t: f64| -0.2 + 0.1 * t - 0.003 * t * t * if order >= 3 { 1.0 } else { 0.0 };
            let x: Vec<f64> = (0..(2 * half + 1)).map(|i| p(i as f64 - half as f64)).collect();
            let mut worst = 0.0f64;
            for t in -(half as isize)..=(half as isize) {
                let h = savgol_coeffs::<f64>(half, order, 0, t, 1.0);
                let y: f64 = h.iter().zip(&x).map(|(a, b)| a * b).sum();
                worst = worst.max((y - p(t as f64)).abs());
                let h = savgol_coeffs::<f64>(half, order, 1, t, 1.0);
                let y: f64 = h.iter().zip(&x).map(|(a, b)| a * b).sum();
                worst = worst.max((y - dp(t as f64)).abs() / 10.0);
            }
            println!("savgol {half}/{order} polynomial worst {worst:.2e}");
            assert!(worst < 1e-10, "{half} {order}: {worst}");
        }
    }

    #[test]
    fn find_peaks_matches_scipy() {
        let x = sig();
        let spec = PeakSpec {
            prominence: Some(Range::at_least(0.0)),
            width: Some(Range::at_least(0.0)),
            plateau_size: Some(Range::at_least(0)),
            ..PeakSpec::default()
        };
        let p = find_peaks(&x, &spec);
        assert_eq!(p.iter().map(|p| p.index).collect::<Vec<_>>(), FP_ALL.to_vec());
        check("prominence", &p.iter().map(|p| p.prominence).collect::<Vec<_>>(), &FP_PROM, 1e-15);
        assert_eq!(p.iter().map(|p| p.bases.0).collect::<Vec<_>>(), FP_LB.to_vec());
        assert_eq!(p.iter().map(|p| p.bases.1).collect::<Vec<_>>(), FP_RB.to_vec());
        check("widths", &p.iter().map(|p| p.width).collect::<Vec<_>>(), &FP_W, 1e-13);
        check("left ips", &p.iter().map(|p| p.crossings.0).collect::<Vec<_>>(), &FP_LIPS, 1e-13);
        check("right ips", &p.iter().map(|p| p.crossings.1).collect::<Vec<_>>(), &FP_RIPS, 1e-13);
        let spec = PeakSpec {
            height: Some(Range::at_least(0.2)),
            distance: Some(5),
            prominence: Some(Range::at_least(0.3)),
            wlen: Some(15),
            width: Some(Range::between(1.0, 6.0)),
            rel_height: 0.7,
            ..PeakSpec::default()
        };
        let p = find_peaks(&x, &spec);
        assert_eq!(p.iter().map(|p| p.index).collect::<Vec<_>>(), FP_SEL.to_vec());
        check("selected prominence", &p.iter().map(|p| p.prominence).collect::<Vec<_>>(), &FP_SEL_PROM, 1e-15);
        check("selected widths", &p.iter().map(|p| p.width).collect::<Vec<_>>(), &FP_SEL_W, 1e-13);
        // Plateaus: the middle (rounding down) of a flat top, and ends are never peaks.
        let flat = [0.0, 1.0, 2.0, 2.0, 2.0, 2.0, 1.0, 3.0, 3.0, 0.0, 5.0];
        let p = find_peaks(&flat, &PeakSpec::default());
        assert_eq!(p.iter().map(|p| (p.index, p.plateau)).collect::<Vec<_>>(), vec![(3, (2, 5)), (7, (7, 8))]);
    }

    #[test]
    fn unwrap_and_detrend_match_numpy_scipy() {
        let mut w = WRAPPED.to_vec();
        unwrap(&mut w, std::f64::consts::PI, 2.0 * std::f64::consts::PI);
        check("unwrap", &w, &UNWRAPPED, 1e-12);
        let mut x = sig();
        detrend(&mut x, true);
        check("detrend linear", &x, &DETREND_LIN, 1e-14);
    }

    #[test]
    fn moving_stats_and_median() {
        // Against two-pass statistics of each window, per lane.
        let lanes: Vec<Vec<f64>> = (0..4).map(|l| sig().iter().map(|v| v * (l + 1) as f64 + 100.0 * l as f64).collect()).collect();
        let w = 9;
        let mut m = MovingStats::<V4>::new(w);
        let mut worst = 0.0f64;
        for t in 0..120 {
            m.push(V4::from_slice(&[lanes[0][t], lanes[1][t], lanes[2][t], lanes[3][t]]));
            for (l, lane) in lanes.iter().enumerate() {
                let win = &lane[t + 1 - (t + 1).min(w)..=t];
                let n = win.len() as f64;
                let mean = win.iter().sum::<f64>() / n;
                let var = win.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
                worst = worst.max((m.mean().extractv(l) - mean).abs() / (1.0 + mean.abs()));
                worst = worst.max((m.variance(0).extractv(l) - var).abs() / (1.0 + var));
                let rms = (win.iter().map(|v| v * v).sum::<f64>() / n).sqrt();
                worst = worst.max((m.rms().extractv(l) - rms).abs() / rms);
            }
        }
        // Lane 3 sits at 300: the sliding update loses ~eps 300^2 / var per step until
        // the per-window resync.
        println!("moving stats worst {worst:.2e}");
        assert!(worst < 1e-11, "{worst}");
        let x = sig();
        let mut med = MovingMedian::<f64>::new(6);
        for t in 0..120 {
            let got = med.push(x[t]);
            let mut win: Vec<f64> = x[t + 1 - (t + 1).min(6)..=t].to_vec();
            win.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let n = win.len();
            let want = if n % 2 == 1 { win[n / 2] } else { 0.5 * (win[n / 2 - 1] + win[n / 2]) };
            assert_eq!(got, want, "{t}");
        }
        assert!(med.push(f64::NAN).is_nan());
        for _ in 0..5 {
            assert!(med.push(1.0).is_nan());
        }
        assert_eq!(med.push(1.0), 1.0);
    }

    #[test]
    fn hampel_replaces_only_outliers() {
        // A smooth signal with planted spikes: exactly the spikes are replaced, by the
        // window median.
        let mut x: Vec<f64> = (0..80).map(|i| (0.1 * i as f64).sin()).collect();
        for &i in &[10usize, 33, 34, 70] {
            x[i] += 5.0;
        }
        let (y, idx) = hampel(&x, 4, 3.0);
        assert_eq!(idx, vec![10, 33, 34, 70]);
        for &i in &idx {
            let mut win: Vec<f64> = x[i - 4..=i + 4].to_vec();
            win.sort_by(|a, b| a.partial_cmp(b).unwrap());
            assert_eq!(y[i], win[4]);
        }
    }
}

mod waveforms {
    #![allow(clippy::excessive_precision)]
    use thermite::prelude::*;
    use thermite_dsp::signal::{gausspulse, sawtooth, square};

    type S = Vector<f64>;

    // scipy 1.18.1: sawtooth / square at 2 pi t for t = linspace(-0.37, 2.9, 41),
    // gausspulse(linspace(-1e-3, 1e-3, 41), fc=5000, bw=0.4, bwr=-8).
    const SAW_07: [f64; 41] = [0.7999999999999998, 0.9216666666666667, 0.37666666666666676, -0.1683333333333332, -0.7133333333333332, -0.8892857142857142, -0.6557142857142856, -0.42214285714285704, -0.1885714285714285, 0.04499999999999993, 0.2785714285714287, 0.5121428571428572, 0.745714285714286, 0.9792857142857143, 0.5033333333333331, -0.0416666666666669, -0.5866666666666669, -0.9435714285714281, -0.7099999999999995, -0.47642857142857087, -0.24285714285714266, -0.00928571428571412, 0.22428571428571487, 0.45785714285714296, 0.691428571428572, 0.9250000000000003, 0.6300000000000003, 0.08499999999999941, -0.45999999999999963, -0.9978571428571426, -0.7642857142857145, -0.5307142857142855, -0.29714285714285726, -0.06357142857142828, 0.16999999999999993, 0.403571428571428, 0.637142857142857, 0.8707142857142853, 0.7566666666666685, 0.21166666666666573, -0.3333333333333333];
    const SAW_1: [f64; 41] = [0.26, 0.4235, 0.587, 0.7505, 0.9139999999999999, -0.9225, -0.7589999999999999, -0.5954999999999999, -0.43199999999999994, -0.26849999999999996, -0.10499999999999998, 0.058499999999999996, 0.2220000000000002, 0.38549999999999995, 0.5490000000000002, 0.7125000000000001, 0.8760000000000001, -0.9604999999999997, -0.7969999999999996, -0.6334999999999996, -0.46999999999999986, -0.3064999999999999, -0.14299999999999957, 0.020500000000000185, 0.18400000000000039, 0.34750000000000014, 0.5109999999999999, 0.6745000000000001, 0.8379999999999999, -0.9984999999999998, -0.8350000000000001, -0.6714999999999998, -0.508, -0.3444999999999998, -0.18100000000000005, -0.017500000000000293, 0.1459999999999999, 0.30949999999999966, 0.4729999999999994, 0.6365000000000003, 0.8];
    const SQ_03: [f64; 41] = [-1.0, -1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0];
    const GP: [f64; 41] = [2.2191819568431344e-05, 3.8668627201162013e-20, -0.00016998721524701343, -3.192656347850683e-19, 0.0010509050140186172, 2.0685016656670527e-18, -0.005243660036617857, 2.7803608661997445e-17, 0.021116865247003357, -9.580186058084485e-17, -0.06863540934398402, 6.292560942502588e-17, 0.18004906318478464, -5.933540628626729e-16, -0.38120392369686146, 1.5670682711949237e-16, 0.6513999434219313, -8.4223572786096e-16, -0.898383835511715, -5.889116227719192e-16, 1.0, -4.047713535028534e-15, -0.8983838355117147, -8.4223572786096e-16, 0.6513999434219311, 1.5670682711949237e-16, -0.3812039236968612, 3.626700362063202e-16, 0.18004906318478464, -3.42736339630718e-16, -0.06863540934398402, 1.820501603174488e-16, 0.021116865247003357, 2.7803608661997445e-17, -0.005243660036617848, 2.0685016656670527e-18, 0.0010509050140186163, -3.192656347850683e-19, -0.00016998721524701343, 2.627982766322851e-19, 2.2191819568431344e-05];

    #[test]
    fn waveforms_match_scipy() {
        let t = |i: usize| -0.37 + (2.9 + 0.37) * i as f64 / 40.0;
        let mut worst = 0.0f64;
        for i in 0..41 {
            let p = S::splat(t(i));
            // scipy computes mod(2 pi t, 2 pi) / (2 pi), so rounding differs in the last bits.
            worst = worst.max((sawtooth(p, S::splat(0.7)).extract::<0>() - SAW_07[i]).abs());
            worst = worst.max((sawtooth(p, S::splat(1.0)).extract::<0>() - SAW_1[i]).abs());
            assert_eq!(square(p, S::splat(0.3)).extract::<0>(), SQ_03[i], "{i}");
            let tt = -1e-3 + 2e-3 * i as f64 / 40.0;
            let g = gausspulse(S::splat(tt), S::splat(5000.0), S::splat(0.4), S::splat(-8.0)).extract::<0>();
            worst = worst.max((g - GP[i]).abs());
        }
        println!("waveforms worst {worst:.2e}");
        assert!(worst < 1e-12, "{worst}");
    }
}

#[allow(clippy::excessive_precision)]
mod chebwin_window {
    use thermite_dsp::window::chebwin;

    // Oracle: the defining inverse DFT of T_{M-1}(beta cos(pi k / M)) in 50-digit mpmath.
    // scipy 1.18.1's chebwin agrees with
    // it to 1.3e-14 on these cases.
    const M11_50: [f64; 6] = [
        0.062285832520764191917, 0.2011385740200469927, 0.42847524935252827102, 0.69573493726658164984,
        0.91497505930750619036, 1.0,
    ];
    const M12_60: [f64; 6] = [
        0.033256789774487063201, 0.13109104688651149834, 0.3189937572293416569, 0.57775492404313436634,
        0.83653467790839130271, 1.0,
    ];
    const M31_100: [f64; 16] = [
        0.0006401365803811810831, 0.0028585327807982631417, 0.0086026887300093665219, 0.020782611011708639177,
        0.043235675505421927776, 0.080306193483123046438, 0.13607371442510574362, 0.21331012651401189817,
        0.3123661850010038229, 0.43027014883491980469, 0.56033346650849345211, 0.69248195137641734312,
        0.81437403170599580487, 0.91316741261850402117, 0.97760814227324520843, 1.0,
    ];
    // Periodic 64 = the first 64 points of the symmetric 65-point window.
    const P64_100: [f64; 33] = [
        0.00037926080859965033179, 0.00086192008064404740298, 0.0017954234641276466312, 0.0033395550432026677072,
        0.0057438503597203981908, 0.0093125117505064175827, 0.014403769122725327203, 0.021425520646418539608,
        0.030826739239908894076, 0.043084353025868371834, 0.058685589454174607405, 0.078106098561405300951,
        0.10178452025863167377, 0.13009450857250867032, 0.16331554468234013753, 0.2016041321214124887,
        0.24496714519659084357, 0.29323917331993082912, 0.34606565380623893645, 0.40289340634236375265,
        0.46296987589641026021, 0.52535196947924514115, 0.58892485779811567042, 0.65243053591856307527,
        0.71450533465397967482, 0.77372498761732712969, 0.82865532972804967257, 0.87790627117512251612,
        0.92018639056689794571, 0.95435534802054924727, 0.97947134835419263241, 0.99483108929549216327, 1.0,
    ];
    const P7_40: [f64; 7] = [
        0.1460971336957620348, 0.41790421965700608481, 0.75944594875821008899, 1.0, 1.0, 0.75944594875821008899,
        0.41790421965700608481,
    ];

    /// The full symmetric window of length `m` from its first half (centre included).
    fn mirror(half: &[f64], m: usize) -> Vec<f64> {
        (0..m).map(|i| half[if i < half.len() { i } else { m - 1 - i }]).collect()
    }

    #[test]
    fn chebwin_matches_the_defining_dft() {
        // Each sample is a sum of about M / 2 products of p_k (up to 10^(A/20), the same
        // size as the unnormalized peak) with table cosines. Each p_k = cos((M-1) acos x)
        // carries an absolute error of a few (M - 1) eps. Normalized: 16 M eps covers it.
        let cases: [(usize, f64, bool, Vec<f64>); 6] = [
            (11, 50.0, false, mirror(&M11_50, 11)),
            (12, 60.0, false, mirror(&M12_60, 12)),
            (31, 100.0, false, mirror(&M31_100, 31)),
            (31, -100.0, false, mirror(&M31_100, 31)),
            (64, 100.0, true, mirror(&P64_100, 65)[..64].to_vec()),
            (7, 40.0, true, P7_40.to_vec()),
        ];
        for (n, at, periodic, want) in cases {
            let mut w = vec![0.0f64; n];
            chebwin(&mut w, at, periodic);
            let worst = w.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            let tol = 16.0 * n as f64 * f64::EPSILON;
            println!("chebwin {n} {at} periodic {periodic}: worst {worst:.2e} (tol {tol:.1e})");
            assert!(worst <= tol, "{n} {at}: {worst}");
        }
        // Degenerate lengths: scipy returns ones.
        for n in [0usize, 1, 2] {
            let mut w = vec![0.0f64; n];
            chebwin(&mut w, 50.0, false);
            assert!(w.iter().all(|&x| x == 1.0));
        }
    }

    #[test]
    fn chebwin_f32() {
        // Same oracle, f32 rounding scaled as above (16 M eps_32 = 5.9e-5).
        let mut w = [0.0f32; 31];
        chebwin(&mut w, 100.0, false);
        let want = mirror(&M31_100, 31);
        let worst = w.iter().zip(&want).map(|(&a, b)| (a as f64 - b).abs()).fold(0.0, f64::max);
        println!("chebwin f32 31: worst {worst:.2e}");
        assert!(worst <= 16.0 * 31.0 * f32::EPSILON as f64, "{worst}");
    }

    /// T_n(x) by its trigonometric / hyperbolic definition.
    fn cheb(n: f64, x: f64) -> f64 {
        if x.abs() <= 1.0 {
            (n * x.acos()).cos()
        } else {
            x.signum().powi(n as i32) * (n * x.abs().acosh()).cosh()
        }
    }

    #[test]
    fn chebwin_spectrum_is_a_chebyshev_polynomial() {
        // Dolph 1946: the DTFT about the centre is W(f) = c T_{M-1}(beta cos(pi f)), with
        // T_{M-1}(beta) = 10^(A/20). So |W(f)| / W(0) = |T(beta cos pi f)| / 10^(A/20) at
        // every f, and at the Chebyshev extrema beta cos(pi f_j) = cos(j pi / (M - 1))
        // outside the main lobe every sidelobe peaks at exactly 10^(-A/20). The window is
        // accurate to ~M eps (test above) and the DTFT sums M of them: 64 M eps absolute.
        for (m, at) in [(51usize, 80.0f64), (40, 60.0), (16, 45.0), (129, 120.0)] {
            let mut w = vec![0.0f64; m];
            chebwin(&mut w, at, false);
            let c = (m - 1) as f64 / 2.0;
            let dtft = |f: f64| -> f64 {
                w.iter().enumerate().map(|(n, &x)| x * (2.0 * std::f64::consts::PI * f * (n as f64 - c)).cos()).sum()
            };
            let order = (m - 1) as f64;
            let r = 10f64.powf(at / 20.0);
            let beta = (r.acosh() / order).cosh();
            let w0 = dtft(0.0);
            let tol = 64.0 * m as f64 * f64::EPSILON;
            let mut worst = 0.0f64;
            for k in 0..=4000 {
                let f = 0.5 * k as f64 / 4000.0;
                let got = dtft(f).abs() / w0;
                let want = cheb(order, beta * (std::f64::consts::PI * f).cos()).abs() / r;
                worst = worst.max((got - want).abs());
            }
            // Sidelobe peaks: beta cos(pi f) = cos(j pi / (M - 1)), j = 1..(M-1)/2.
            let mut worst_peak = 0.0f64;
            for j in 1..=(m - 1) / 2 {
                let f = ((j as f64 * std::f64::consts::PI / order).cos() / beta).acos() / std::f64::consts::PI;
                worst_peak = worst_peak.max((dtft(f).abs() / w0 - 1.0 / r).abs());
            }
            println!("chebwin spectrum {m} {at} dB: worst {worst:.2e}, sidelobe peaks off by {worst_peak:.2e} (tol {tol:.1e})");
            assert!(worst <= tol && worst_peak <= tol, "{m} {at}: {worst} {worst_peak}");
        }
    }
}

mod remez_f32 {
    use thermite_dsp::fir::{Symmetry, remez};

    #[test]
    fn remez_f32_matches_f64() {
        // The f32 instance runs the f32 vector kernel, and a short design is well conditioned
        // (taps ~0.3, error amplification small), so it matches the f64 design to a few
        // hundred f32 ulps of the largest tap.
        let bands64 = [[0.0f64, 0.2], [0.25, 0.5]];
        let bands32 = [[0.0f32, 0.2], [0.25, 0.5]];
        let r64 = remez::<thermite::Vector<f64>>(41, &bands64, &[[1.0, 1.0], [0.0, 0.0]], &[1.0, 1.0], Symmetry::Even, 1.0).expect("f64");
        let r32 = remez::<thermite::Vector<f32>>(41, &bands32, &[[1.0, 1.0], [0.0, 0.0]], &[1.0, 1.0], Symmetry::Even, 1.0).expect("f32");
        let worst = r64.taps.iter().zip(&r32.taps).map(|(&a, &b)| (a - b as f64).abs()).fold(0.0, f64::max);
        println!("remez f32 vs f64, 41 taps: {worst:.2e}");
        assert!(worst < 256.0 * f32::EPSILON as f64, "{worst}");
    }
}

#[cfg(feature = "alloc")]
mod remez_precision_floor {
    use thermite_dsp::fir::halfband;

    /// Peak of |A - 1| on [0, fp] and |A| on [1/2 - fp, 1/2] (dense, in f64).
    fn band_error(h: &[f64], fp: f64) -> f64 {
        let c = (h.len() - 1) as f64 / 2.0;
        let a = |f: f64| -> f64 { h.iter().enumerate().map(|(n, &x)| x * (2.0 * std::f64::consts::PI * f * (n as f64 - c)).cos()).sum() };
        (0..=4000).fold(0.0f64, |m, k| {
            let f = fp * k as f64 / 4000.0;
            m.max((a(f) - 1.0).abs()).max(a(0.5 - f).abs())
        })
    }

    #[test]
    fn halfband_below_round_off() {
        // Wide transitions: the one-band prototype's minimax error is far below the
        // working precision (for 47 taps at fp = 1/16 about rho^-12 with rho ~ 25, under
        // 1e-16), so the exchange runs on round-off and the taps, determined by values
        // on a short band, amplify it geometrically. The f32 design once measured 6.1e-2.
        // Oracles: the f64 design bounds the f32 optimum from above (it is a design of
        // the same spec), so f32 must reach it up to its own round-off: the exchange takes a
        // design as levelled once its grid error is within 16 round-off floors (4 eps |W D|,
        // |W D| <= 1 here) of the level, so 64 eps_32 of the unit passband. The f64 design's
        // measured error must equal its reported ripple up
        // to 64 eps_64 (its taps are honest), and halfband structure holds in both.
        for (n, fp) in [(47usize, 0.0625f64), (47, 0.1), (23, 0.05), (95, 0.1), (31, 0.22)] {
            let d64 = halfband::<thermite::Vector<f64>>(n, fp, 1.0).expect("f64 design");
            let d32 = halfband::<thermite::Vector<f32>>(n, fp as f32, 1.0).expect("f32 design");
            let e64 = band_error(&d64.taps, fp);
            let h32: Vec<f64> = d32.taps.iter().map(|&x| x as f64).collect();
            let e32 = band_error(&h32, fp);
            println!("halfband {n} {fp}: f64 ripple {:.2e} measured {e64:.2e}; f32 ripple {:.2e} measured {e32:.2e}", d64.deviation, d32.deviation);
            assert!(e64 <= d64.deviation * (1.0 + 1e-6) + 64.0 * f64::EPSILON, "{n} {fp}: f64 {e64}");
            assert!(e32 <= e64 + 64.0 * f32::EPSILON as f64, "{n} {fp}: f32 {e32}");
            assert_eq!(d32.taps[n / 2], 0.5);
            for i in (0..n).filter(|&i| i != n / 2 && (i as isize - (n / 2) as isize) % 2 == 0) {
                assert_eq!(d32.taps[i], 0.0);
                assert_eq!(d64.taps[i], 0.0);
            }
        }
    }
}

mod compensated_best {
    //! Compensated (Best-precision) paths: savgol_filter_p, csd_p, shared two_sum helpers.
    #![allow(clippy::needless_range_loop)]

    use thermite::math::policy::{Policy, PolicyParameters, PrecisionPolicy};
    use thermite::prelude::*;
    use thermite_dsp::analysis::{Average, Detrend, Scaling, Segments, csd, csd_p};
    use thermite_dsp::conv::FftBackend;
    use thermite_dsp::policy::DefaultDspPolicy;
    use thermite_dsp::smoothing::{SavgolEdge, savgol_coeffs, savgol_filter, savgol_filter_p};

    type S = Vector<f32>;

    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    struct BestDsp;
    impl Policy for BestDsp {
        const POLICY: PolicyParameters = PolicyParameters { precision: PrecisionPolicy::Best, ..DefaultDspPolicy::POLICY };
    }

    const U: f64 = 1.0 / 16777216.0; // 2^-24, f32 unit roundoff

    /// Window data: a large offset plus a small ripple, so a derivative filter (coefficients
    /// summing to zero) cancels almost everything.
    fn data(n: usize) -> Vec<f32> {
        (0..n).map(|i| 1000.0 + ((i * 7 + 3) % 17) as f32 * 0.01 - 0.08 + (i as f32 * 0.37).sin() * 0.02).collect()
    }

    #[test]
    fn savgol_best_is_compensated_and_default_unchanged() {
        let (half, order, deriv) = (5usize, 3usize, 1usize);
        let n = 400;
        let xs: Vec<S> = data(n).into_iter().map(S::splat).collect();
        let h = savgol_coeffs::<f32>(half, order, deriv, 0, 1.0);
        let len = 2 * half + 1;

        let mut def = vec![S::splat(0.0); n];
        let mut best = vec![S::splat(0.0); n];
        savgol_filter(&xs, &mut def, half, order, deriv, 1.0, SavgolEdge::Mirror);
        savgol_filter_p::<S, BestDsp>(&xs, &mut best, half, order, deriv, 1.0, SavgolEdge::Mirror);

        let (mut worst_best, mut worst_def, mut bound_max) = (0.0f64, 0.0f64, 0.0f64);
        for i in half..n - half {
            // Default path: the original single mul_adde chain, bit for bit.
            let mut acc = S::splat(0.0);
            for j in 0..len {
                acc = S::splat(h[j]).mul_adde(xs[i - half + j], acc);
            }
            assert_eq!(def[i].extractv(0).to_bits(), acc.extractv(0).to_bits(), "default changed at {i}");

            // Exact dot of the f32 operands: f32 products are exact in f64, and the f64 sum of
            // 11 terms errs by at most 11 * 2^-53 * sum|h x|, negligible against f32.
            let (mut r, mut abs) = (0.0f64, 0.0f64);
            for j in 0..len {
                let p = h[j] as f64 * xs[i - half + j].extractv(0) as f64;
                r += p;
                abs += p.abs();
            }
            // Ogita-Rump-Oishi Dot2: |res - r| <= u |r| + gamma_n^2 sum|h x|.
            let g = len as f64 * U / (1.0 - len as f64 * U);
            let bound = U * r.abs() + g * g * abs + 11.0 * 2f64.powi(-53) * abs;
            bound_max = bound_max.max(bound);
            worst_best = worst_best.max((best[i].extractv(0) as f64 - r).abs());
            worst_def = worst_def.max((def[i].extractv(0) as f64 - r).abs());
            assert!((best[i].extractv(0) as f64 - r).abs() <= bound, "best at {i}: err {:e} > {:e}", (best[i].extractv(0) as f64 - r).abs(), bound);
        }
        println!("savgol worst err: best {worst_best:.3e} default {worst_def:.3e} bound(max) {bound_max:.3e}");
        assert!(worst_best < worst_def, "Best should beat the default on a cancelling filter");
    }

    /// An FFT stand-in whose bin 0 is the first input sample (imaginary parts zero), so a
    /// segment of length 1 contributes exactly that sample to bin 0.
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
    fn csd_best_averages_exactly_and_default_unchanged() {
        // One big sample then many half-ulp ones: a plain f32 sum drops every small term.
        let count = 1000usize;
        let mut x = vec![f32::from_bits(0x33800000); count]; // 2^-24
        x[0] = 1.0;
        let y = vec![1.0f32; count];
        let win = [1.0f32];
        let seg = Segments { window: &win, hop: 1, detrend: Detrend::None, scaling: Scaling::Spectrum, average: Average::Mean, sample_rate: 1.0 };
        let mut fft = Pick(4);
        let (mut re, mut im) = ([0.0f32; 3], [0.0f32; 3]);
        let (mut bre, mut bim) = ([0.0f32; 3], [0.0f32; 3]);
        csd(&x, &y, &mut fft, &seg, &mut re, &mut im);
        csd_p::<f32, BestDsp>(&x, &y, &mut fft, &seg, &mut bre, &mut bim);

        // Default: the plain sequential f32 sum, then the scale.
        let mut plain = 0.0f32;
        for &v in &x {
            plain += v;
        }
        let s = 1.0f32 / (count as f32 * 1.0);
        assert_eq!(re[0].to_bits(), (plain * s).to_bits(), "default changed");

        // Oracle: the exact sum (every term is a multiple of 2^-24, so f64 holds it exactly).
        let exact: f64 = x.iter().map(|&v| v as f64).sum::<f64>() / count as f64;
        // Compensated sum rounds once (u), the scale s = RN(1/count) adds u, the product u.
        let bound = 3.0 * U * exact;
        let err = (bre[0] as f64 - exact).abs();
        println!("csd: default err {:.3e} best err {err:.3e} bound {bound:.3e}", (re[0] as f64 - exact).abs());
        assert!(err <= bound);
        assert!(err < (re[0] as f64 - exact).abs());
        assert_eq!(bim[0], 0.0);
    }
}
