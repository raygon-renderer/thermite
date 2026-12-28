#![allow(clippy::needless_range_loop)]

use thermite::prelude::*;
use thermite_audio::filter::{Moog, Rez};
use thermite_dsp::filter::{Biquad, BiquadCoefs};
use thermite_dsp::node::Node;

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

/// Rez against fundsp's tick (`rez.rs`, transcribed), lowpass and bandpass lanes side
/// by side. At DC the lowpass settles to the input and the bandpass to zero.
#[test]
fn rez_matches_fundsp() {
    let (cutoff, q) = ([200.0, 900.0, 3000.0, 8000.0], [0.2, 0.5, 0.8, 0.95]);
    let mix = [0.0, 1.0, 0.0, 1.0];
    let mut rez = Rez::lowrez(V4::splat(FS), V4::from_slice(&cutoff), V4::from_slice(&q));
    rez.bandpass = V4::from_slice(&mix);
    let f: [f64; 4] = core::array::from_fn(|i| 2.0 * (std::f64::consts::PI * cutoff[i] / FS).sin());
    let fb: [f64; 4] = core::array::from_fn(|i| q[i] + q[i] / (1.0 - f[i]));
    let (mut b0, mut b1) = ([0.0f64; 4], [0.0f64; 4]);
    let x = noise(3000, 17);
    for (n, &xi) in x.iter().enumerate() {
        let got = rez.tick(V4::splat(xi));
        for lane in 0..4 {
            let hp = xi - b0[lane];
            let bp = b0[lane] - b1[lane];
            b0[lane] += f[lane] * (hp + fb[lane] * bp.tanh());
            b1[lane] += f[lane] * (b0[lane] - b1[lane]);
            let want = b1[lane] - mix[lane] * b0[lane];
            assert!(
                (got.extractv(lane) - want).abs() < 1e-10,
                "sample {n} lane {lane}: {} vs {want}",
                got.extractv(lane)
            );
        }
    }

    let mut rez = Rez::lowrez(V4::splat(FS), V4::from_slice(&cutoff), V4::from_slice(&q));
    rez.bandpass = V4::from_slice(&mix);
    let mut y = V4::ZERO;
    for _ in 0..20_000 {
        y = rez.tick(V4::splat(0.7));
    }
    for lane in 0..4 {
        let want = if mix[lane] == 0.0 { 0.7 } else { 0.0 };
        assert!(
            (y.extractv(lane) - want).abs() < 1e-9,
            "DC lane {lane}: {}",
            y.extractv(lane)
        );
    }
}

/// Moog ladder against fundsp's coefficients and tick (`moog.rs`, transcribed).
#[test]
fn moog_matches_fundsp() {
    let (cutoff, q) = ([150.0, 800.0, 2500.0, 7000.0], [0.1, 0.4, 0.7, 0.9]);
    let mut moog = Moog::new(V4::splat(FS), V4::from_slice(&cutoff), V4::from_slice(&q));
    let coef = |lane: usize| {
        let c = 2.0 * cutoff[lane] / FS;
        let p = c * (1.8 - 0.8 * c);
        let k = 2.0 * (c * std::f64::consts::PI * 0.5).sin() - 1.0;
        let t1 = (1.0 - p) * 1.386249;
        let t2 = 12.0 + t1 * t1;
        (p, k, q[lane] * (t2 + 6.0 * t1) / (t2 - 6.0 * t1))
    };
    let mut st = [[0.0f64; 8]; 4];
    let x = noise(3000, 23);
    for (n, &xi) in x.iter().enumerate() {
        let got = moog.tick(V4::splat(xi));
        for lane in 0..4 {
            let (p, k, rez) = coef(lane);
            let [s0, s1, s2, s3, px, ps0, ps1, ps2] = &mut st[lane];
            let xx = -rez * *s3 + xi;
            *s0 = (xx + *px) * p - k * *s0;
            *s1 = (*s0 + *ps0) * p - k * *s1;
            *s2 = (*s1 + *ps1) * p - k * *s2;
            *s3 = ((*s2 + *ps2) * p - k * *s3).tanh();
            (*px, *ps0, *ps1, *ps2) = (xx, *s0, *s1, *s2);
            assert!(
                (got.extractv(lane) - *s3).abs() < 1e-10,
                "sample {n} lane {lane}: {} vs {}",
                got.extractv(lane),
                *s3
            );
        }
    }
}

/// Virtual-analog filters against their linear (small-signal) responses and defining
/// properties.
mod va_filters {
    use super::*;
    use std::f64::consts::PI;
    use thermite_audio::filter::{
        DiodeLadder, DiodePairSvf, Huovilainen, K35, NlBiquad, NlPlacement, PoleMixLadder, PoleMode, RkLadder,
    };
    use thermite_dsp::node::Gain;

    /// `H(e^{jw})` of lane 0 from the impulse response at amplitude `amp`, divided by it.
    fn response<F: Node<V4>>(mut f: F, w: f64, amp: f64, len: usize) -> C {
        let mut acc = C(0.0, 0.0);
        for n in 0..len {
            let y = f.tick(V4::splat(if n == 0 { amp } else { 0.0 })).extractv(0) / amp;
            let (s, c) = (w * n as f64).sin_cos();
            acc = acc.add(C(y * c, -y * s));
        }
        acc
    }

    /// The bilinear frequency at prewarped cutoff `fc`: `s = j tan(w / 2) / tan(pi fc / fs)`.
    fn s_of(w: f64, fc: f64) -> C {
        C(0.0, (w / 2.0).tan() / (PI * fc / FS).tan())
    }

    fn poly(s: C, coefs: &[f64]) -> C {
        // Horner, highest power first.
        let mut acc = C(0.0, 0.0);
        for &c in coefs {
            acc = acc.mul(s).add(C::re(c));
        }
        acc
    }

    #[test]
    fn diode_ladder_is_bilinear_of_its_ode() {
        let fc = 1500.0;
        for &k in &[0.0, 5.0, 16.0] {
            let f = DiodeLadder::<V4>::new(V4::splat(FS), V4::splat(fc), V4::splat(k));
            for &w in &FREQS[1..] {
                // 8 (1 + s)^4 - 8 (1 + s)^2 + 1 + k = 8 s^4 + 32 s^3 + 40 s^2 + 16 s + 1 + k.
                let want = C::re(1.0).div(poly(s_of(w, fc), &[8.0, 32.0, 40.0, 16.0, 1.0 + k]));
                let got = response(f, w, 1.0, 1 << 15);
                assert!(got.dist(want) < 1e-9 * want.abs().max(1.0), "k {k} w {w}");
            }
        }
    }

    #[test]
    fn k35_lowpass_and_highpass_are_sallen_key() {
        let fc = 2500.0;
        for &k in &[0.0, 1.0, 1.9] {
            let lp = K35::<V4>::lowpass(V4::splat(FS), V4::splat(fc), V4::splat(k));
            let hp = K35::<V4>::highpass(V4::splat(FS), V4::splat(fc), V4::splat(k));
            for &w in &FREQS[1..] {
                let s = s_of(w, fc);
                let d = poly(s, &[1.0, 2.0 - k, 1.0]);
                let (wl, wh) = (C::re(1.0).div(d), s.mul(s).div(d));
                let tol = 1e-9 * wl.abs().max(wh.abs()).max(1.0);
                assert!(response(lp, w, 1.0, 1 << 15).dist(wl) < tol, "lp k {k} w {w}");
                assert!(response(hp, w, 1.0, 1 << 15).dist(wh) < tol, "hp k {k} w {w}");
            }
        }
    }

    #[test]
    fn pole_mix_ladder_small_signal() {
        let (fc, k) = (1200.0, 2.5);
        for mode in [PoleMode::Lp4, PoleMode::Hp2, PoleMode::Bp4, PoleMode::Notch] {
            let f = PoleMixLadder::<V4>::new(V4::splat(FS), V4::splat(fc), V4::splat(k), mode);
            let wts = mode.weights();
            for &w in &FREQS[1..] {
                // y0 = x (1 + s)^4 / (k + (1 + s)^4), y_i = y0 / (1 + s)^i.
                let p = C::re(1.0).add(s_of(w, fc));
                let p4 = p.mul(p).mul(p).mul(p);
                let y0 = p4.div(p4.add(C::re(k)));
                let (mut want, mut yi) = (C(0.0, 0.0), y0);
                for &wi in &wts {
                    want = want.add(yi.scale(wi as f64));
                    yi = yi.div(p);
                }
                // The first pole's arctan is linear to ~1e-12 at this level.
                let got = response(f, w, 1e-6, 1 << 15);
                assert!(got.dist(want) < 1e-6 * want.abs().max(1.0), "{mode:?} w {w}");
            }
        }
    }

    #[test]
    fn diode_pair_svf_small_signal_is_the_linear_svf() {
        let (fc, res) = (900.0, 0.8);
        let r = 1.0 - res;
        let f = DiodePairSvf::<V4>::new(V4::splat(FS), V4::splat(fc), V4::splat(res), V4::ZERO);
        for &w in &FREQS[1..] {
            let want = C::re(1.0).div(poly(s_of(w, fc), &[1.0, 2.0 * r, 1.0]));
            let got = response(f, w, 1e-7, 1 << 15);
            assert!(got.dist(want) < 1e-6 * want.abs().max(1.0), "w {w}");
        }
    }

    #[test]
    fn huovilainen_dc_gain_and_small_signal_recursion() {
        let (fc, r) = (1000.0, 0.6);
        // DC: every stage settles on its input at any level, so y = x / (1 + 4 r a).
        let mut f = Huovilainen::<V4>::new(V4::splat(FS), V4::splat(fc), V4::splat(r), V4::splat(2.0));
        let mut y = 0.0;
        for _ in 0..200_000 {
            y = f.tick(V4::splat(0.5)).extractv(0);
        }
        let want = 0.5 * f.dc_gain().extractv(0);
        assert!((y - want).abs() < 1e-9, "{y} vs {want}");

        // Small signal: the linear recursion with the same coefficients.
        let fcn = fc / FS;
        let fcr = 1.8730 * fcn.powi(3) + 0.4955 * fcn * fcn - 0.6490 * fcn + 0.9988;
        let acr = -3.9364 * fcn * fcn + 1.8409 * fcn + 0.9968;
        let t = 1.0 - (-PI * fcn * fcr).exp();
        let rq = 4.0 * r * acr;
        let mut f = Huovilainen::<V4>::new(V4::splat(FS), V4::splat(fc), V4::splat(r), V4::ONE);
        let (mut st, mut d4, mut d5) = ([0.0f64; 4], 0.0, 0.0);
        let amp = 1e-7;
        for n in 0..3000 {
            let x = if n == 0 { amp } else { 0.0 };
            for _ in 0..2 {
                let input = x - rq * d5;
                st[0] += t * (input - st[0]);
                st[1] += t * (st[0] - st[1]);
                st[2] += t * (st[1] - st[2]);
                st[3] += t * (st[2] - st[3]);
                d5 = 0.5 * (st[3] + d4);
                d4 = st[3];
            }
            let got = f.tick(V4::splat(x)).extractv(0);
            assert!((got - d5).abs() < 1e-12 * amp, "sample {n}");
        }
    }

    /// Changing the drive leaves the tuning alone: the filter is then the one built with it.
    #[test]
    fn huovilainen_set_drive_keeps_the_cutoff() {
        let ladder = |drive| Huovilainen::<V4>::new(V4::splat(FS), V4::splat(1000.0), V4::splat(0.6), V4::splat(drive));
        let (mut set, mut built) = (ladder(1.0), ladder(4.0));
        set.set_drive(V4::splat(4.0));
        assert_eq!(set.drive().extractv(0), 4.0);
        for n in 0..500 {
            let x = V4::splat(if n < 10 { 0.5 } else { 0.0 });
            assert_eq!(set.tick(x).extractv(0), built.tick(x).extractv(0), "sample {n}");
        }
    }

    #[test]
    fn rk_ladder_dc_and_low_frequency_response() {
        let (fc, r) = (1000.0, 2.0);
        let mut f = RkLadder::<V4>::new(V4::splat(FS), V4::splat(fc), V4::splat(r));
        let mut y = 0.0;
        for _ in 0..20000 {
            y = f.tick(V4::splat(0.9)).extractv(0);
        }
        assert!((y - 0.9 / (1.0 + r)).abs() < 1e-12, "DC {y}");
        let f = RkLadder::<V4>::new(V4::splat(FS), V4::splat(fc), V4::splat(r));
        for &hz in &[50.0, 300.0, 1000.0, 2000.0] {
            let w = 2.0 * PI * hz / FS;
            // Analog response at s = j hz / fc (the integrator is not bilinear).
            let s = C(0.0, hz / fc);
            let p = C::re(1.0).add(s);
            let want = C::re(1.0).div(p.mul(p).mul(p).mul(p).add(C::re(r)));
            let got = response(f, w, 1e-6, 1 << 15);
            assert!(got.abs() / want.abs() - 1.0 < 0.02 && 1.0 - got.abs() / want.abs() < 0.02, "{hz} Hz");
        }
    }

    #[test]
    fn nl_biquad_with_a_linear_shaper_is_the_biquad() {
        let c = BiquadCoefs::<V4>::lowpass_v(V4::splat(FS), V4::splat(3000.0), V4::splat(4.0));
        let x = noise(500, 12);
        for placement in [NlPlacement::States, NlPlacement::Feedback] {
            let mut nl = NlBiquad::new(c, Gain(V4::ONE), placement);
            let mut lin = Biquad::new(c);
            for &v in &x {
                let (a, b) = (nl.tick(V4::splat(v)).extractv(0), lin.tick(V4::splat(v)).extractv(0));
                assert!((a - b).abs() < 1e-12);
            }
        }
    }
}
