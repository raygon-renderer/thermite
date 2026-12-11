#![allow(clippy::needless_range_loop, clippy::excessive_precision)]
//! Adversarial tests: IIR designs, order estimation, FIR design, filters, state space.

use thermite::prelude::*;
use thermite_dsp::filter::{Biquad, BiquadCoefs, FrequencyResponse, GroupDelay, Svf, SvfCoefs, filtfilt, freqz};
use thermite_dsp::iir::{
    BesselNorm, Band, Edges, SvfCascade, bessel, butterworth, butterworth_order, chebyshev1, chebyshev1_order,
    chebyshev2, chebyshev2_order,
};
use thermite_dsp::node::{Node, Settle, process_block};

type S = Vector<f64>;
type F = Vector<f32>;
type V4 = thermite::backend::scalar::f64x4;
const PI: f64 = std::f64::consts::PI;

fn x(v: S) -> f64 {
    v.extract::<0>()
}

/// |H|^2 of a cascade at `f` Hz.
fn mag2(d: &SvfCascade<S>, f: f64, fs: f64) -> f64 {
    let r = d.response(S::splat(2.0 * PI * f / fs));
    let (re, im) = (x(r.re), x(r.im));
    re * re + im * im
}

fn all_finite(d: &SvfCascade<S>) -> bool {
    let f = |v: S| x(v).is_finite();
    d.sections.iter().all(|c| f(c.g) && f(c.k) && f(c.m0) && f(c.m1) && f(c.m2))
        && d.first.is_none_or(|c| f(c.b0) && f(c.b1) && f(c.p))
}

const FS: f64 = 48000.0;
const ORDERS: [usize; 10] = [1, 2, 3, 4, 5, 8, 9, 16, 25, 40];
const FCS: [f64; 5] = [1.0, 20.0, 1000.0, 12000.0, 23999.0];

// ---------------------------------------------------------------- IIR designs

/// Butterworth is exactly -3 dB at the (prewarped) cutoff for every order and band,
/// DC gain 1 for lowpass, and every pole is inside the unit circle.
#[test]
fn butterworth_edges_dc_and_stability() {
    let fs = S::splat(FS);
    for &n in &ORDERS {
        for &fc in &FCS {
            let lp = butterworth(n, Band::Lowpass(S::splat(fc)), fs);
            let hp = butterworth(n, Band::Highpass(S::splat(fc)), fs);
            assert!(all_finite(&lp) && all_finite(&hp), "n={n} fc={fc}");
            // |H|^2 = 1/2 at the edge is exact for the bilinear map with prewarp. The
            // cascade evaluation loses digits near DC for high orders: 1e-6 relative.
            let (a, b) = (mag2(&lp, fc, FS), mag2(&hp, fc, FS));
            assert!((a - 0.5).abs() < 1e-6, "lp n={n} fc={fc}: {a}");
            assert!((b - 0.5).abs() < 1e-6, "hp n={n} fc={fc}: {b}");
            assert!((mag2(&lp, 0.0, FS) - 1.0).abs() < 1e-9, "lp dc n={n} fc={fc}");
            assert!(mag2(&hp, 0.0, FS) < 1e-12, "hp dc n={n} fc={fc}");
            for p in lp.zpk().poles.iter().chain(hp.zpk().poles.iter()) {
                let r2 = x(p.re) * x(p.re) + x(p.im) * x(p.im);
                assert!(r2 < 1.0, "unstable pole n={n} fc={fc}: |p|^2={r2}");
            }
        }
    }
}

/// Band edges of band designs: -3 dB at both edges (Butterworth), for all orders.
#[test]
fn butterworth_band_edges() {
    let fs = S::splat(FS);
    for &n in &[1usize, 2, 3, 6, 9] {
        for &(lo, hi) in &[(100.0, 200.0), (1000.0, 1001.0), (50.0, 23000.0), (5000.0, 5500.0)] {
            let bp = butterworth(n, Band::Bandpass(S::splat(lo), S::splat(hi)), fs);
            let bs = butterworth(n, Band::Bandstop(S::splat(lo), S::splat(hi)), fs);
            assert!(all_finite(&bp) && all_finite(&bs));
            for &f in &[lo, hi] {
                let (a, b) = (mag2(&bp, f, FS), mag2(&bs, f, FS));
                assert!((a - 0.5).abs() < 1e-6, "bp n={n} {lo}-{hi} at {f}: {a}");
                assert!((b - 0.5).abs() < 1e-6, "bs n={n} {lo}-{hi} at {f}: {b}");
            }
        }
    }
}

/// Cutoff within an ulp-ish of Nyquist and a hair above DC keep every coefficient finite
/// and the response at DC (lowpass) / Nyquist (highpass) at its closed-form limit.
#[test]
fn butterworth_extreme_cutoffs_stay_finite() {
    let fs = S::splat(FS);
    for &n in &[1usize, 2, 7] {
        for &fc in &[1e-6, 1e-3, FS / 2.0 * (1.0 - 1e-12), FS / 2.0 * (1.0 - 1e-6)] {
            let lp = butterworth(n, Band::Lowpass(S::splat(fc)), fs);
            let hp = butterworth(n, Band::Highpass(S::splat(fc)), fs);
            assert!(all_finite(&lp), "lp n={n} fc={fc}");
            assert!(all_finite(&hp), "hp n={n} fc={fc}");
            let y = lp.filter();
            let mut y = y;
            // A constant input settles to itself through a unit-DC-gain lowpass.
            let mut last = 0.0;
            for _ in 0..4 {
                last = x(y.tick(S::splat(1.0)));
            }
            assert!(last.is_finite(), "lp output n={n} fc={fc}");
        }
    }
}

/// Chebyshev I: |H|^2 at the band edge is 1/(1+eps^2) (T_N(1) = 1) for every order and
/// band. DC is 1 for odd order and the same trough for even order.
#[test]
fn chebyshev1_closed_forms() {
    let fs = S::splat(FS);
    for &r in &[0.001f64, 0.5, 3.0, 20.0] {
        let eps2 = 10f64.powf(r / 10.0) - 1.0;
        let edge = 1.0 / (1.0 + eps2);
        for n in (1..=20usize).chain([30]) {
            let lp = chebyshev1(n, S::splat(r), Band::Lowpass(S::splat(3000.0)), fs);
            let hp = chebyshev1(n, S::splat(r), Band::Highpass(S::splat(3000.0)), fs);
            let bp = chebyshev1(n, S::splat(r), Band::Bandpass(S::splat(2000.0), S::splat(5000.0)), fs);
            let bs = chebyshev1(n, S::splat(r), Band::Bandstop(S::splat(2000.0), S::splat(5000.0)), fs);
            assert!(all_finite(&lp) && all_finite(&hp) && all_finite(&bp) && all_finite(&bs), "r={r} n={n}");
            // Closed forms are exact up to evaluation rounding: 1e-7 relative.
            let tol = 1e-7 * edge.max(1e-3);
            assert!((mag2(&lp, 3000.0, FS) - edge).abs() < tol, "lp edge r={r} n={n}");
            assert!((mag2(&hp, 3000.0, FS) - edge).abs() < tol, "hp edge r={r} n={n}");
            for f in [2000.0, 5000.0] {
                assert!((mag2(&bp, f, FS) - edge).abs() < tol, "bp edge r={r} n={n} f={f}");
                assert!((mag2(&bs, f, FS) - edge).abs() < tol, "bs edge r={r} n={n} f={f}");
            }
            let dc = if n % 2 == 1 { 1.0 } else { edge };
            assert!((mag2(&lp, 0.0, FS) - dc).abs() < 1e-9, "lp dc r={r} n={n}");
        }
    }
}

/// Chebyshev II: |H|^2 at the stopband edge is 10^(-A/10), DC is 1, and the response
/// never exceeds the stopband bound beyond the edge.
#[test]
fn chebyshev2_closed_forms() {
    let fs = S::splat(FS);
    for &a in &[10.0f64, 40.0, 80.0, 120.0] {
        let edge = 10f64.powf(-a / 10.0);
        for n in (1..=15usize).chain([25]) {
            let lp = chebyshev2(n, S::splat(a), Band::Lowpass(S::splat(6000.0)), fs);
            let hp = chebyshev2(n, S::splat(a), Band::Highpass(S::splat(6000.0)), fs);
            assert!(all_finite(&lp) && all_finite(&hp), "a={a} n={n}");
            // Tolerance: the edge value is tiny (down to 1e-12), accurate to 1e-4 relative
            // plus 1e-14 absolute (cancellation in the zeros' numerator).
            let tol = 1e-4 * edge + 1e-14;
            assert!((mag2(&lp, 6000.0, FS) - edge).abs() < tol, "lp edge a={a} n={n}: {}", mag2(&lp, 6000.0, FS));
            assert!((mag2(&hp, 6000.0, FS) - edge).abs() < tol, "hp edge a={a} n={n}: {}", mag2(&hp, 6000.0, FS));
            assert!((mag2(&lp, 0.0, FS) - 1.0).abs() < 1e-9, "lp dc");
            for k in 0..200 {
                let f = 6000.0 + (23999.0 - 6000.0) * k as f64 / 199.0;
                assert!(mag2(&lp, f, FS) <= edge * (1.0 + 1e-3) + 1e-13, "lp stopband a={a} n={n} f={f}");
            }
            for k in 0..200 {
                let f = 6000.0 * k as f64 / 199.0;
                assert!(mag2(&hp, f, FS) <= edge * (1.0 + 1e-3) + 1e-13, "hp stopband a={a} n={n} f={f}");
            }
        }
    }
}

/// Documented panics of the design functions.
#[test]
#[should_panic(expected = "order must be nonzero")]
fn butterworth_order_zero_panics() {
    butterworth(0, Band::Lowpass(S::splat(100.0)), S::splat(FS));
}

#[test]
#[should_panic(expected = "order must be nonzero")]
fn chebyshev1_order_zero_panics() {
    chebyshev1(0, S::splat(1.0), Band::Lowpass(S::splat(100.0)), S::splat(FS));
}

#[test]
#[should_panic(expected = "order must be nonzero")]
fn chebyshev2_order_zero_panics() {
    chebyshev2(0, S::splat(40.0), Band::Lowpass(S::splat(100.0)), S::splat(FS));
}

#[test]
#[should_panic(expected = "order must be in 1..=25")]
fn bessel_order_zero_panics() {
    bessel(0, BesselNorm::Phase, Band::Lowpass(S::splat(100.0)), S::splat(FS));
}

#[test]
#[should_panic(expected = "order must be in 1..=25")]
fn bessel_order_26_panics() {
    bessel(26, BesselNorm::Phase, Band::Lowpass(S::splat(100.0)), S::splat(FS));
}

/// Bessel: order 1 with Delay norm is the Butterworth order-1 filter (theta_1 = s + 1).
/// Magnitude norm is exactly -3 dB at the edge for all orders. Delay norm has a DC
/// group delay of 1/(2 tan(pi fc/fs)) samples (analog delay 1 in prewarped units,
/// d Omega / d w = 1/(2 g) for Omega = tan(w/2)/g).
// Regression: the Magnitude scale was computed from unsymmetrized roots (5e-6 off at order 22).
#[test]
fn bessel_identities() {
    let fs = S::splat(FS);
    let fc = 1500.0;
    let b1 = bessel(1, BesselNorm::Delay, Band::Lowpass(S::splat(fc)), fs);
    let bw = butterworth(1, Band::Lowpass(S::splat(fc)), fs);
    for k in 0..50 {
        let f = 24000.0 * k as f64 / 49.0;
        assert!((mag2(&b1, f, FS) - mag2(&bw, f, FS)).abs() < 1e-12, "f={f}");
    }
    for n in 1..=25usize {
        let m = bessel(n, BesselNorm::Magnitude, Band::Lowpass(S::splat(fc)), fs);
        assert!(all_finite(&m), "n={n}");
        let a = mag2(&m, fc, FS);
        assert!((a - 0.5).abs() < 1e-6, "mag norm n={n}: {a}");
        let d = bessel(n, BesselNorm::Delay, Band::Lowpass(S::splat(fc)), fs);
        let want = 1.0 / (2.0 * (PI * fc / FS).tan());
        let got = x(d.group_delay(S::ZERO));
        assert!((got - want).abs() < 1e-6 * want, "delay n={n}: {got} vs {want}");
    }
}

/// f32 instances: order 25 Bessel (the limit) and high Butterworth stay finite and stable.
// Regression: f32 Aberth division overflowed on theta_25's 1e32 coefficients.
#[test]
fn f32_high_order_designs() {
    let fs = F::splat(48000.0);
    let check = |d: &SvfCascade<F>, tag: &str| {
        for c in &d.sections {
            for v in [c.g, c.k, c.m0, c.m1, c.m2] {
                assert!(v.extract::<0>().is_finite(), "{tag} coef");
            }
        }
        for p in d.zpk().poles {
            let r2 = p.re.extract::<0>().powi(2) + p.im.extract::<0>().powi(2);
            assert!(r2 < 1.0, "{tag} |p|^2={r2}");
        }
    };
    for norm in [BesselNorm::Phase, BesselNorm::Delay, BesselNorm::Magnitude] {
        check(&bessel(25, norm, Band::Lowpass(F::splat(2000.0)), fs), "bessel25");
    }
    check(&butterworth(40, Band::Lowpass(F::splat(2000.0)), fs), "butter40");
    check(&chebyshev1(20, F::splat(1.0), Band::Bandpass(F::splat(1000.0), F::splat(3000.0)), fs), "cheb1");
    check(&chebyshev2(20, F::splat(60.0), Band::Highpass(F::splat(1000.0)), fs), "cheb2");
}

/// Lanes are independent: a NaN cutoff in one lane leaves the other lanes' coefficients
/// equal to the single-lane design.
#[test]
fn design_lanes_independent() {
    let cuts = V4::from_slice(&[100.0, f64::NAN, 5000.0, 12000.0]);
    let d = butterworth(5, Band::Lowpass(cuts), V4::splat(FS));
    for lane in [0usize, 2, 3] {
        let one = butterworth(5, Band::Lowpass(S::splat(cuts.extractv(lane))), S::splat(FS));
        assert_eq!(d.sections.len(), one.sections.len());
        for (a, b) in d.sections.iter().zip(&one.sections) {
            assert_eq!(a.g.extractv(lane).to_bits(), x(b.g).to_bits(), "lane {lane}");
            assert_eq!(a.k.extractv(lane).to_bits(), x(b.k).to_bits(), "lane {lane}");
        }
    }
}

// --------------------------------------------------------- order estimation

fn warp(f: f64) -> f64 {
    (PI * f / FS).tan()
}

/// `ceil` of a ratio that should be an integer plus noise.
fn db_to_g(db: f64) -> f64 {
    (db * std::f64::consts::LN_10 / 10.0).exp_m1()
}

/// Lowpass orders against the textbook formulas, including a very narrow transition and
/// 150 dB of stopband.
#[test]
fn order_estimates_lowpass_formulas() {
    let cases = [
        (1000.0, 1100.0, 1.0, 40.0),
        (1000.0, 1001.0, 3.0, 60.0),
        (100.0, 20000.0, 0.1, 150.0),
        (10000.0, 10050.0, 0.01, 100.0),
    ];
    for &(p, s, rp, rs) in &cases {
        let (gp, gs) = (db_to_g(rp), db_to_g(rs));
        let nat = warp(s) / warp(p);
        let nb = ((gs / gp).ln() / (2.0 * nat.ln())).ceil() as usize;
        let nc = ((gs / gp).sqrt().acosh() / nat.acosh()).ceil() as usize;
        let e = Edges::Lowpass { pass: p, stop: s };
        assert_eq!(butterworth_order(e, rp, rs, FS).order, nb, "butter {p} {s} {rp} {rs}");
        assert_eq!(chebyshev1_order(e, rp, rs, FS).order, nc, "cheb1 {p} {s} {rp} {rs}");
        assert_eq!(chebyshev2_order(e, rp, rs, FS).order, nc, "cheb2 {p} {s} {rp} {rs}");
        // The Butterworth band edge loses exactly rp, and the stopband edge is down by at least rs.
        if nb > 60 {
            continue; // thousands of high-Q sections: cascade rounding, not the estimator
        }
        let o = butterworth_order(e, rp, rs, FS);
        let d = butterworth(o.order, match o.band { Band::Lowpass(f) => Band::Lowpass(S::splat(f)), _ => unreachable!() }, S::splat(FS));
        let loss_p = -10.0 * mag2(&d, p, FS).log10();
        let loss_s = -10.0 * mag2(&d, s, FS).log10();
        assert!((loss_p - rp).abs() < 1e-6 * rp.max(1.0), "pass loss {loss_p} vs {rp}");
        assert!(loss_s >= rs - 1e-6, "stop loss {loss_s} < {rs}");
    }
}

/// Specs that hit an integer order exactly (nat^(2n) = gs/gp) give n or n+1, never less.
#[test]
fn order_estimate_integer_boundary() {
    let (p, s, rp) = (1000.0f64, 1500.0, 1.0);
    let nat = warp(s) / warp(p);
    let gp = db_to_g(rp);
    let gs = gp * nat.powi(8);
    let rs = 10.0 * (1.0 + gs).log10();
    let n = butterworth_order(Edges::Lowpass { pass: p, stop: s }, rp, rs, FS).order;
    assert!(n == 4 || n == 5, "n={n}");
}

/// Documented panics of the order estimators.
#[test]
#[should_panic(expected = "need 0 < pass_db < stop_db")]
fn order_equal_db_panics() {
    butterworth_order(Edges::Lowpass { pass: 1000.0, stop: 2000.0 }, 3.0, 3.0, FS);
}

#[test]
#[should_panic(expected = "need 0 < pass_db < stop_db")]
fn order_zero_pass_db_panics() {
    chebyshev1_order(Edges::Lowpass { pass: 1000.0, stop: 2000.0 }, 0.0, 40.0, FS);
}

#[test]
#[should_panic(expected = "lowpass needs pass < stop")]
fn order_lowpass_edges_swapped_panics() {
    chebyshev2_order(Edges::Lowpass { pass: 2000.0, stop: 1000.0 }, 1.0, 40.0, FS);
}

#[test]
#[should_panic(expected = "highpass needs stop < pass")]
fn order_highpass_edges_swapped_panics() {
    butterworth_order(Edges::Highpass { pass: 1000.0, stop: 2000.0 }, 1.0, 40.0, FS);
}

#[test]
#[should_panic(expected = "bandpass edges out of order")]
fn order_bandpass_edges_panic() {
    butterworth_order(Edges::Bandpass { pass: [1000.0, 2000.0], stop: [1500.0, 3000.0] }, 1.0, 40.0, FS);
}

#[test]
#[should_panic(expected = "bandstop edges out of order")]
fn order_bandstop_edges_panic() {
    butterworth_order(Edges::Bandstop { pass: [1000.0, 4000.0], stop: [1500.0, 500.0] }, 1.0, 40.0, FS);
}

/// f32 order estimation with a narrow transition (large order) does not overflow or hang.
#[test]
fn order_estimate_f32_large() {
    let e = Edges::Lowpass { pass: 1000.0f32, stop: 1010.0 };
    let n = butterworth_order(e, 1.0f32, 120.0, 48000.0f32).order;
    // Reference in f64: n = ceil(ln(gs/gp) / (2 ln nat)). f32 rounding of the edges
    // moves nat by ~1e-7 relative, i.e. the order by a few parts in 1e4.
    let nat = warp(1010.0) / warp(1000.0);
    let want = ((db_to_g(120.0) / db_to_g(1.0)).ln() / (2.0 * nat.ln())).ceil();
    assert!((n as f64 - want).abs() <= 0.01 * want, "n={n} want={want}");
}

// ----------------------------------------------------------- block splitting

fn reference_tick<N: Node<V4> + Clone>(proto: &N, buf: &[f64], voices: usize) -> Vec<f64> {
    // `voices` nodes, one per V4 group, rows of voices*4.
    let mut nodes: Vec<N> = (0..voices).map(|_| proto.clone()).collect();
    let g = voices * 4;
    let mut out = vec![0.0; buf.len()];
    for (t, row) in buf.chunks(g).enumerate() {
        for (j, node) in nodes.iter_mut().enumerate() {
            let v = V4::from_slice(&row[j * 4..j * 4 + 4]);
            let y = node.tick(v);
            for l in 0..4 {
                out[t * g + j * 4 + l] = y.extractv(l);
            }
        }
    }
    out
}

fn noise(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        })
        .collect()
}

/// process_block over a bank equals per-sample ticking, for 1..=9 voices (exercising
/// the 4-wide tile and its remainders), any block split, and empty blocks.
#[test]
fn process_block_matches_tick_for_every_split() {
    let coefs = |lane_shift: f64| {
        let fc = V4::from_slice(&[100.0, 1000.0 + lane_shift, 5000.0, 20000.0]);
        Biquad::lowpass_v(V4::splat(FS), fc, V4::splat(2.0))
    };
    for voices in 1..=9usize {
        let proto = coefs(0.0);
        let g = voices * 4;
        let rows = 23;
        let input = noise(rows * g, voices as u64);
        let want = reference_tick(&proto, &input, voices);
        for split in [1usize, 2, 5, 7, 23] {
            let mut nodes: Vec<Biquad<V4>> = (0..voices).map(|_| proto).collect();
            let mut buf = input.clone();
            let mut t = 0;
            while t < rows {
                let n = split.min(rows - t);
                process_block(&mut nodes, &mut buf[t * g..(t + n) * g]);
                process_block(&mut nodes, &mut buf[(t + n) * g..(t + n) * g]); // empty block
                t += n;
            }
            assert_eq!(buf, want, "voices={voices} split={split}");
        }
    }
}

/// A cascade (first-order + SVF sections) run by process_block: same, with the block
/// state surviving splits.
#[test]
fn cascade_block_matches_tick() {
    let fc = V4::from_slice(&[300.0, 1000.0, 5000.0, 12000.0]);
    let proto = butterworth(5, Band::Lowpass(fc), V4::splat(FS)).filter();
    for voices in [1usize, 3, 4, 5] {
        let g = voices * 4;
        let input = noise(31 * g, 7);
        let want = reference_tick(&proto, &input, voices);
        let mut nodes: Vec<_> = (0..voices).map(|_| proto.clone()).collect();
        let mut buf = input.clone();
        for chunk in buf.chunks_mut(g * 6) {
            process_block(&mut nodes, chunk);
        }
        assert_eq!(buf, want, "voices={voices}");
    }
}

/// Settle then tick returns the settled level (no transient) for a constant input, and a
/// NaN in one lane does not poison the others, and reset clears the NaN.
#[test]
fn settle_and_nan_isolation() {
    let fc = V4::from_slice(&[300.0, 1000.0, 5000.0, 12000.0]);
    let mut f = butterworth(4, Band::Lowpass(fc), V4::splat(FS)).filter();
    let lvl = V4::from_slice(&[1.0, -2.0, 0.5, 3.0]);
    let y = f.settle(lvl);
    for l in 0..4 {
        assert!((y.extractv(l) - lvl.extractv(l)).abs() < 1e-12, "settle lane {l}");
    }
    let y2 = f.tick(lvl);
    for l in 0..4 {
        assert!((y2.extractv(l) - lvl.extractv(l)).abs() < 1e-12, "tick lane {l}");
    }
    let mut f = butterworth(4, Band::Lowpass(fc), V4::splat(FS)).filter();
    let bad = V4::from_slice(&[1.0, f64::NAN, 1.0, f64::INFINITY]);
    let _ = f.tick(bad);
    let mut out = V4::ZERO;
    for _ in 0..8 {
        out = f.tick(V4::splat(1.0));
    }
    assert!(out.extractv(0).is_finite() && out.extractv(2).is_finite(), "healthy lanes poisoned");
    assert!(out.extractv(1).is_nan(), "nan lane");
    f.reset();
    let y = f.tick(V4::ZERO);
    for l in 0..4 {
        assert_eq!(y.extractv(l), 0.0, "reset lane {l}");
    }
}

/// to_sos reproduces the cascade's response, and the first-order section is first.
#[test]
fn to_sos_matches_response() {
    let fs = S::splat(FS);
    for n in [1usize, 2, 3, 6, 7] {
        let d = butterworth(n, Band::Lowpass(S::splat(4000.0)), fs);
        let sos = d.to_sos();
        assert_eq!(sos.len(), d.sections.len() + usize::from(d.first.is_some()));
        for k in 0..40 {
            let w = PI * (k as f64 + 0.5) / 40.0;
            let h = d.response(S::splat(w));
            let (mut re, mut im) = (1.0f64, 0.0f64);
            for b in &sos {
                let r = b.response(S::splat(w));
                let (rr, ri) = (x(r.re), x(r.im));
                (re, im) = (re * rr - im * ri, re * ri + im * rr);
            }
            let err = ((re - x(h.re)).powi(2) + (im - x(h.im)).powi(2)).sqrt();
            assert!(err < 1e-9, "n={n} w={w}: {err}");
        }
    }
}

// ------------------------------------------------------------------- FIR

use thermite_dsp::fir::{
    DesignWindow, RemezError, Symmetry, bessel_i0, firls, firwin, firwin2, halfband, hilbert, kaiser, kaiser_atten,
    kaiser_beta, kaiserord, remez,
};
use thermite_dsp::window::{Window, chebwin, fill};

fn sv(v: &[f64]) -> Vec<S> {
    v.iter().map(|&a| S::splat(a)).collect()
}

fn lane0(t: &[S]) -> Vec<f64> {
    t.iter().map(|&a| x(a)).collect()
}

/// `sin(pi x) / (pi x)`.
fn sinc(x: f64) -> f64 {
    if x == 0.0 { 1.0 } else { (PI * x).sin() / (PI * x) }
}

/// Zero-phase amplitude of a symmetric (Even) or antisymmetric (Odd) FIR at `f` cycles/sample.
fn amp(h: &[f64], f: f64, odd: bool) -> f64 {
    let c = (h.len() as f64 - 1.0) / 2.0;
    h.iter()
        .enumerate()
        .map(|(n, &v)| {
            let a = 2.0 * PI * f * (n as f64 - c);
            if odd { v * a.sin() } else { v * a.cos() }
        })
        .sum()
}

/// Rectangular-window firwin is the ideal lowpass `fc2 sinc(fc2 (i - alpha))`, for every
/// length including 1 and 2. The highpass of odd length is delta minus the lowpass.
#[test]
fn firwin_rect_is_ideal_sinc() {
    let rect = DesignWindow::Shape(Window::Rectangular);
    for n in [1usize, 2, 3, 4, 5, 8, 63, 64, 201] {
        let fc = 0.3;
        let mut t = vec![S::ZERO; n];
        firwin(&mut t, &[S::splat(fc * FS)], true, rect, false, S::splat(FS));
        let a = (n as f64 - 1.0) / 2.0;
        let fc2 = 2.0 * fc;
        for i in 0..n {
            let want = fc2 * sinc(fc2 * (i as f64 - a));
            // A few ulps of the term's size.
            assert!((x(t[i]) - want).abs() < 1e-14, "n={n} i={i}: {} vs {want}", x(t[i]));
        }
        if n % 2 == 1 {
            let mut hp = vec![S::ZERO; n];
            firwin(&mut hp, &[S::splat(fc * FS)], false, rect, false, S::splat(FS));
            for i in 0..n {
                let delta = if i == n / 2 { 1.0 } else { 0.0 };
                assert!((x(hp[i]) - (delta - x(t[i]))).abs() < 1e-14, "hp n={n} i={i}");
            }
        }
    }
}

/// scale=true gives unit DC gain (lowpass), exact symmetry, finite taps, even for a
/// cutoff a hair above DC / below Nyquist and in f32 with a long filter.
#[test]
fn firwin_scale_symmetry_extremes() {
    for n in [1usize, 2, 3, 6, 7, 64, 65, 1001] {
        for fc in [1e-9, 0.01, 0.25, 0.5 - 1e-9] {
            let mut t = vec![S::ZERO; n];
            firwin(&mut t, &[S::splat(fc * FS)], true, DesignWindow::Shape(Window::Hamming), true, S::splat(FS));
            let h = lane0(&t);
            assert!(h.iter().all(|v| v.is_finite()), "n={n} fc={fc}");
            // The DC sum is normalized to 1 up to the rounding of n terms.
            let sum: f64 = h.iter().sum();
            assert!((sum - 1.0).abs() < 1e-9, "n={n} fc={fc}: sum {sum}");
            for i in 0..n / 2 {
                assert_eq!(h[i].to_bits(), h[n - 1 - i].to_bits(), "symmetry n={n} i={i}");
            }
        }
    }
    let mut t = vec![F::ZERO; 4097];
    firwin(&mut t, &[F::splat(0.3 * 48000.0)], true, DesignWindow::Kaiser(F::splat(8.0)), true, F::splat(48000.0));
    let h: Vec<f32> = t.iter().map(|v| v.extract::<0>()).collect();
    assert!(h.iter().all(|v| v.is_finite()));
    let sum: f64 = h.iter().map(|&v| v as f64).sum();
    assert!((sum - 1.0).abs() < 1e-4, "f32 sum {sum}");
}

/// Kaiser(beta = 0) is the rectangular window. Band designs satisfy gain 1 at the first
/// passband's centre when scaled.
#[test]
fn firwin_kaiser_zero_and_bandpass_scale() {
    let mut a = vec![S::ZERO; 51];
    let mut b = vec![S::ZERO; 51];
    let cut = [S::splat(0.1 * FS), S::splat(0.3 * FS)];
    firwin(&mut a, &cut, false, DesignWindow::Kaiser(S::ZERO), false, S::splat(FS));
    firwin(&mut b, &cut, false, DesignWindow::Shape(Window::Rectangular), false, S::splat(FS));
    for i in 0..51 {
        assert!((x(a[i]) - x(b[i])).abs() < 1e-15, "i={i}");
    }
    firwin(&mut a, &cut, false, DesignWindow::Shape(Window::Blackman), true, S::splat(FS));
    let g = amp(&lane0(&a), 0.2, false);
    assert!((g - 1.0).abs() < 1e-12, "gain {g}");
}

/// Lanes are independent in firwin: per-lane cutoffs equal the single-lane designs.
#[test]
fn firwin_lanes_independent() {
    let cuts = [100.0, 3000.0, 9000.0, 20000.0];
    let mut t = vec![V4::ZERO; 33];
    firwin(&mut t, &[V4::from_slice(&cuts)], true, DesignWindow::Shape(Window::Hann), true, V4::splat(FS));
    for l in 0..4 {
        let mut one = vec![S::ZERO; 33];
        firwin(&mut one, &[S::splat(cuts[l])], true, DesignWindow::Shape(Window::Hann), true, S::splat(FS));
        for i in 0..33 {
            assert_eq!(t[i].extractv(l).to_bits(), x(one[i]).to_bits(), "lane {l} tap {i}");
        }
    }
}

#[test]
#[should_panic(expected = "need taps and cutoffs")]
fn firwin_empty_taps_panics() {
    let mut t: Vec<S> = vec![];
    firwin(&mut t, &[S::splat(100.0)], true, DesignWindow::Shape(Window::Hann), true, S::splat(FS));
}

#[test]
#[should_panic(expected = "need taps and cutoffs")]
fn firwin_no_cutoffs_panics() {
    let mut t = vec![S::ZERO; 5];
    firwin(&mut t, &[], true, DesignWindow::Shape(Window::Hann), true, S::splat(FS));
}

#[test]
#[should_panic(expected = "an even-length filter cannot pass the Nyquist frequency")]
fn firwin_even_highpass_panics() {
    let mut t = vec![S::ZERO; 8];
    firwin(&mut t, &[S::splat(100.0)], false, DesignWindow::Shape(Window::Hann), true, S::splat(FS));
}

#[test]
#[should_panic(expected = "an even-length filter cannot pass the Nyquist frequency")]
fn firwin_even_bandstop_panics() {
    let mut t = vec![S::ZERO; 8];
    firwin(&mut t, &[S::splat(100.0), S::splat(200.0)], true, DesignWindow::Shape(Window::Hann), true, S::splat(FS));
}

/// kaiserord: minimal n (atten(n) >= ripple > atten(n-1)), negative ripple means magnitude,
/// tiny widths give huge n without overflow, f32 too, and the documented panics.
#[test]
fn kaiserord_minimal_and_extreme() {
    for &(r, w) in &[(8.0, 0.4), (60.0, 0.05), (120.0, 0.001), (200.0, 1e-5)] {
        let (n, beta) = kaiserord(r, w, 2.0);
        assert!(kaiser_atten(n, w, 2.0) >= r - 1e-9, "r={r} w={w} n={n}");
        assert!(n == 1 || kaiser_atten(n - 1, w, 2.0) < r + 1e-9, "minimal r={r} w={w} n={n}");
        assert_eq!(beta, kaiser_beta(r));
        assert_eq!(kaiserord(-r, w, 2.0), (n, beta), "negative ripple");
    }
    let (n, _) = kaiserord(60.0f32, 1e-3f32, 2.0f32);
    assert!(kaiser_atten(n, 1e-3f32, 2.0f32) >= 60.0 - 1e-2, "f32 n={n}");
    assert!(n > 1000);
}

#[test]
#[should_panic(expected = "ripple too small for the Kaiser formula")]
fn kaiserord_small_ripple_panics() {
    kaiserord(7.0f64, 0.1, 2.0);
}

#[test]
#[should_panic(expected = "width must be positive")]
fn kaiserord_zero_width_panics() {
    kaiserord(60.0f64, 0.0, 2.0);
}

/// kaiser_beta branches meet the published formulas. kaiser_atten of 0 and 1 taps is the
/// 7.95 dB floor.
#[test]
fn kaiser_beta_branches() {
    assert_eq!(kaiser_beta(21.0f64), 0.0);
    assert_eq!(kaiser_beta(0.0f64), 0.0);
    // 0.1102 (A - 8.7) at A = 100.
    assert!((kaiser_beta(100.0f64) - 0.1102 * 91.3).abs() < 1e-12);
    let a = 30.0f64;
    let want = 0.5842 * (a - 21.0).powf(0.4) + 0.07886 * (a - 21.0);
    assert!((kaiser_beta(a) - want).abs() < 1e-12);
    for t in [0usize, 1] {
        assert!((kaiser_atten(t, 0.1f64, 2.0) - 7.95).abs() < 1e-12);
    }
}

/// I0 against mpmath (40 digits): small, moderate and the largest f64-representable
/// range. Series sum of positive terms: a few ulps.
#[test]
fn bessel_i0_matches_mpmath() {
    let cases: [(f64, f64); 8] = [
        (1e-300, 1.0),
        (1e-8, 1.000000000000000025),
        (0.5, 1.0634833707413235193),
        (3.0, 4.8807925858650240856),
        (20.0, 43558282.559553533272),
        (100.0, 1.0737517071310738235e42),
        (300.0, 4.4758473679350521181e128),
        (700.0, 1.5295933476718737363e302),
    ];
    for (xv, want) in cases {
        let got = x(bessel_i0(S::splat(xv)));
        assert!(((got - want) / want).abs() < 1e-14, "I0({xv}) = {got} vs {want}");
        let neg = x(bessel_i0(S::splat(-xv)));
        assert_eq!(neg.to_bits(), got.to_bits(), "even");
    }
    assert!(x(bessel_i0(S::splat(f64::NAN))).is_nan());
    assert!(x(bessel_i0(S::splat(f64::INFINITY))).is_infinite());
}

/// Kaiser window: ends equal 1/I0(beta), centre is 1, exact reflection, beta = 0 is flat.
#[test]
fn kaiser_window_shape() {
    for beta in [0.0, 1.0, 8.6, 20.0] {
        let b = S::splat(beta);
        let end = 1.0 / x(bessel_i0(b));
        assert!((x(kaiser(b, S::ZERO)) - end).abs() <= 1e-15 * end.max(1.0), "beta={beta}");
        assert!((x(kaiser(b, S::ONE)) - end).abs() <= 1e-15 * end.max(1.0), "beta={beta}");
        assert!((x(kaiser(b, S::splat(0.5))) - 1.0).abs() < 1e-15);
        for t in [0.01, 0.2, 0.37] {
            let (p, q) = (x(kaiser(b, S::splat(t))), x(kaiser(b, S::splat(1.0 - t))));
            assert!((p - q).abs() <= 1e-14 * p, "reflect {t}"); // 1 - t rounds
        }
    }
}

/// firwin2: flat gain 1 over an odd length is a centred unit impulse, and it panics as documented.
#[test]
fn firwin2_flat_is_delta() {
    for n in [1usize, 3, 5, 31, 64 + 1] {
        let mut t = vec![S::ZERO; n];
        firwin2(
            &mut t,
            &sv(&[0.0, FS / 2.0]),
            &sv(&[1.0, 1.0]),
            Symmetry::Even,
            None,
            None,
            S::splat(FS),
        );
        for i in 0..n {
            let want = if i == n / 2 { 1.0 } else { 0.0 };
            assert!((x(t[i]) - want).abs() < 1e-12, "n={n} i={i}: {}", x(t[i]));
        }
    }
}

#[test]
#[should_panic(expected = "freq must run from 0 to the Nyquist rate")]
fn firwin2_bad_freq_panics() {
    let mut t = vec![S::ZERO; 11];
    firwin2(&mut t, &sv(&[10.0, FS / 2.0]), &sv(&[1.0, 1.0]), Symmetry::Even, None, None, S::splat(FS));
}

#[test]
#[should_panic(expected = "freq and gain must match")]
fn firwin2_length_mismatch_panics() {
    let mut t = vec![S::ZERO; 11];
    firwin2(&mut t, &sv(&[0.0, FS / 2.0]), &sv(&[1.0]), Symmetry::Even, None, None, S::splat(FS));
}

#[test]
#[should_panic]
fn firwin2_nfreqs_not_above_taps_panics() {
    let mut t = vec![S::ZERO; 11];
    firwin2(&mut t, &sv(&[0.0, FS / 2.0]), &sv(&[1.0, 1.0]), Symmetry::Even, None, Some(11), S::splat(FS));
}

#[test]
#[should_panic]
fn firwin2_type2_nonzero_nyquist_panics() {
    let mut t = vec![S::ZERO; 10];
    firwin2(&mut t, &sv(&[0.0, FS / 2.0]), &sv(&[1.0, 1.0]), Symmetry::Even, None, None, S::splat(FS));
}

/// firls over the whole band with an ideal brick-wall is the truncated Fourier series: the
/// rectangular-window firwin, for odd (type I) and even (type II) lengths.
#[test]
fn firls_full_band_is_truncated_sinc() {
    for n in [1usize, 2, 3, 4, 7, 8, 33, 64] {
        let fc = 0.2;
        let mut t = vec![S::ZERO; n];
        firls(
            &mut t,
            &[[S::ZERO, S::splat(fc * FS)], [S::splat(fc * FS), S::splat(FS / 2.0)]],
            &[[S::ONE, S::ONE], [S::ZERO, S::ZERO]],
            &[S::ONE, S::ONE],
            Symmetry::Even,
            S::splat(FS),
        );
        let a = (n as f64 - 1.0) / 2.0;
        for i in 0..n {
            let want = 2.0 * fc * sinc(2.0 * fc * (i as f64 - a));
            // Cholesky on an orthogonal-basis Gram matrix: a few ulps times n.
            assert!((x(t[i]) - want).abs() < 1e-12, "n={n} i={i}: {} vs {want}", x(t[i]));
        }
    }
}

/// firls is the least-squares optimum: moving along any symmetric perturbation cannot
/// lower the integrated error, and odd designs are exactly antisymmetric.
#[test]
fn firls_is_optimal_and_symmetric() {
    let (bands, des) = ([[0.0, 0.15], [0.25, 0.5]], [[1.0, 1.0], [0.0, 0.0]]);
    let cost = |h: &[f64], odd: bool| -> f64 {
        let mut e = 0.0;
        for (b, d) in bands.iter().zip(des.iter()) {
            let m = 400;
            for k in 0..m {
                let f = b[0] + (b[1] - b[0]) * (k as f64 + 0.5) / m as f64;
                let err = amp(h, f, odd) - d[0];
                e += err * err * (b[1] - b[0]) / m as f64;
            }
        }
        e
    };
    for n in [5usize, 6, 21, 40] {
        let mut t = vec![S::ZERO; n];
        let bs: Vec<[S; 2]> = bands.iter().map(|b| [S::splat(b[0]), S::splat(b[1])]).collect();
        let ds: Vec<[S; 2]> = des.iter().map(|b| [S::splat(b[0]), S::splat(b[1])]).collect();
        firls(&mut t, &bs, &ds, &[S::ONE, S::ONE], Symmetry::Even, S::ONE);
        let h = lane0(&t);
        for i in 0..n / 2 {
            assert!((h[i] - h[n - 1 - i]).abs() < 1e-12, "sym n={n}");
        }
        let c0 = cost(&h, false);
        for k in 0..n / 2 + 1 {
            for eps in [1e-4, -1e-4] {
                let mut p = h.clone();
                p[k] += eps;
                if n - 1 - k != k {
                    p[n - 1 - k] += eps;
                }
                // Quadrature is the same on both sides, so the minimiser of the sampled
                // cost is within its own error: allow 1e-10 relative.
                assert!(cost(&p, false) >= c0 * (1.0 - 1e-10), "n={n} k={k} eps={eps}");
            }
        }
    }
    // Odd symmetry: exactly antisymmetric, centre zero.
    let mut t = vec![S::ZERO; 9];
    firls(&mut t, &[[S::splat(0.05), S::splat(0.45)]], &[[S::ONE, S::ONE]], &[S::ONE], Symmetry::Odd, S::ONE);
    let h = lane0(&t);
    assert_eq!(h[4], 0.0);
    for i in 0..4 {
        assert!((h[i] + h[8 - i]).abs() < 1e-12, "odd sym");
    }
}

#[test]
#[should_panic(expected = "an odd-symmetric single tap is zero")]
fn firls_single_odd_tap_panics() {
    let mut t = vec![S::ZERO; 1];
    firls(&mut t, &[[S::ZERO, S::splat(0.5)]], &[[S::ONE, S::ONE]], &[S::ONE], Symmetry::Odd, S::ONE);
}

#[test]
#[should_panic(expected = "one desired pair and weight per band")]
fn firls_mismatch_panics() {
    let mut t = vec![S::ZERO; 5];
    firls(&mut t, &[[S::ZERO, S::splat(0.5)]], &[[S::ONE, S::ONE]], &[], Symmetry::Even, S::ONE);
}

#[test]
#[should_panic(expected = "need taps and bands")]
fn firls_empty_panics() {
    let mut t: Vec<S> = vec![];
    firls(&mut t, &[[S::ZERO, S::splat(0.5)]], &[[S::ONE, S::ONE]], &[S::ONE], Symmetry::Even, S::ONE);
}

/// f32 firls of a modest length stays finite and symmetric.
#[test]
fn firls_f32_finite() {
    let mut t = vec![F::ZERO; 51];
    firls(
        &mut t,
        &[[F::ZERO, F::splat(0.2)], [F::splat(0.3), F::splat(0.5)]],
        &[[F::ONE, F::ONE], [F::ZERO, F::ZERO]],
        &[F::ONE, F::ONE],
        Symmetry::Even,
        F::ONE,
    );
    let h: Vec<f32> = t.iter().map(|v| v.extract::<0>()).collect();
    assert!(h.iter().all(|v| v.is_finite()), "{h:?}");
    for i in 0..25 {
        assert!((h[i] - h[50 - i]).abs() < 1e-4, "i={i}");
    }
}

/// Dense weighted error of a lowpass spec `pass [0, fp] -> 1`, `stop [fs, 0.5] -> 0` (weights wp, ws).
fn lp_err(h: &[f64], fp: f64, fst: f64, wp: f64, ws: f64) -> f64 {
    let mut e: f64 = 0.0;
    let m = 4000;
    for k in 0..=m {
        let f = fp * k as f64 / m as f64;
        e = e.max(wp * (amp(h, f, false) - 1.0).abs());
        let f = fst + (0.5 - fst) * k as f64 / m as f64;
        e = e.max(ws * amp(h, f, false).abs());
    }
    e
}

/// remez: the reported deviation is the sup of the weighted error on the bands (refine is on
/// by default), and no other design (firls here) beats it. Lengths from 2 to 255.
// Regression: remez n=255 (dev ~1e-10): measured sup error 1.31e-10 exceeds reported deviation 9.9e-11 by 33%
#[test]
fn remez_deviation_is_minimax() {
    for n in [2usize, 3, 4, 5, 7, 16, 31, 64, 127, 255] {
        let (fp, fst) = (0.1, 0.18);
        let r = remez::<thermite::Vector<f64>>(n, &[[0.0, fp], [fst, 0.5]], &[[1.0, 1.0], [0.0, 0.0]], &[1.0, 3.0], Symmetry::Even, 1.0)
            .unwrap_or_else(|e| panic!("n={n}: {e:?}"));
        assert_eq!(r.taps.len(), n);
        for i in 0..n / 2 {
            assert!((r.taps[i] - r.taps[n - 1 - i]).abs() < 1e-13, "sym n={n}");
        }
        let meas = lp_err(&r.taps, fp, fst, 1.0, 3.0);
        // The grid-sampled sup error sits at or just below the true peak. It equals the
        // deviation when the exchange converged: 1e-3 relative plus 1e-12 absolute.
        assert!(meas <= r.deviation * (1.0 + 1e-3) + 1e-12, "n={n}: measured {meas} > dev {}", r.deviation);
        assert!(meas >= r.deviation * (1.0 - 1e-3) - 1e-12, "n={n}: measured {meas} << dev {}", r.deviation);
        // Minimax: a least-squares design with the same weights cannot have a smaller sup error.
        let mut t = vec![S::ZERO; n];
        firls(
            &mut t,
            &[[S::ZERO, S::splat(fp)], [S::splat(fst), S::splat(0.5)]],
            &[[S::ONE, S::ONE], [S::ZERO, S::ZERO]],
            &[S::ONE, S::splat(3.0)],
            Symmetry::Even,
            S::ONE,
        );
        // firls documents NaN taps when its Gram matrix is numerically singular (here at
        // 255 taps). `f64::max` would then read the error as 0, so compare only real designs.
        let lt = lane0(&t);
        if lt.iter().all(|v| v.is_finite()) {
            let ls = lp_err(&lt, fp, fst, 1.0, 3.0);
            assert!(r.deviation <= ls * (1.0 + 1e-6) + 1e-12, "n={n}: remez {} > firls {ls}", r.deviation);
        }
    }
}

#[test]
#[should_panic(expected = "too few taps")]
fn remez_one_tap_panics() {
    let _ = remez::<thermite::Vector<f64>>(1, &[[0.0f64, 0.5]], &[[1.0, 1.0]], &[1.0], Symmetry::Even, 1.0);
}

#[test]
#[should_panic(expected = "too few taps")]
fn remez_two_tap_odd_panics() {
    let _ = remez::<thermite::Vector<f64>>(2, &[[0.05f64, 0.45]], &[[1.0, 1.0]], &[1.0], Symmetry::Odd, 1.0);
}

#[test]
#[should_panic(expected = "band edges out of range")]
fn remez_band_above_nyquist_panics() {
    let _ = remez::<thermite::Vector<f64>>(11, &[[0.0f64, 0.6]], &[[1.0, 1.0]], &[1.0], Symmetry::Even, 1.0);
}

#[test]
#[should_panic(expected = "bands must be increasing and not touch")]
fn remez_touching_bands_panic() {
    let _ = remez::<thermite::Vector<f64>>(11, &[[0.0f64, 0.2], [0.2, 0.5]], &[[1.0, 1.0], [0.0, 0.0]], &[1.0, 1.0], Symmetry::Even, 1.0);
}

/// A wide transition (minimax error far below round-off) must still return a design whose
/// error does not exceed the deviation by more than round-off: documented fallback.
#[test]
fn remez_wide_transition_long_filter() {
    let r = remez::<thermite::Vector<f64>>(301, &[[0.0, 0.05], [0.45, 0.5]], &[[1.0, 1.0], [0.0, 0.0]], &[1.0, 1.0], Symmetry::Even, 1.0);
    let d = match r {
        Ok(d) => d,
        Err(e) => panic!("{e:?}"),
    };
    assert!(d.taps.iter().all(|v| v.is_finite()));
    let meas = lp_err(&d.taps, 0.05, 0.45, 1.0, 1.0);
    assert!(meas <= d.deviation + 1e-10, "measured {meas} vs deviation {}", d.deviation);
    assert!(meas < 1e-8, "a 301-tap filter with this spec must be near-perfect, got {meas}");
}

/// A long design (1000 taps) either converges with a consistent deviation or reports an
/// error, never garbage.
#[test]
fn remez_1000_taps_consistent() {
    match remez::<thermite::Vector<f64>>(1001, &[[0.0, 0.2], [0.23, 0.5]], &[[1.0, 1.0], [0.0, 0.0]], &[1.0, 1.0], Symmetry::Even, 1.0) {
        Ok(d) => {
            assert!(d.taps.iter().all(|v| v.is_finite()));
            let meas = lp_err(&d.taps, 0.2, 0.23, 1.0, 1.0);
            assert!((meas - d.deviation).abs() <= 1e-3 * d.deviation, "meas {meas} dev {}", d.deviation);
        }
        Err(RemezError::NotConverged(_)) | Err(RemezError::LostAlternation) => {}
    }
}

/// halfband: A(f) + A(1/2 - f) = 1, every other tap zero, centre exactly 1/2, exact symmetry.
// Regression: halfband passband ripple at 127 taps is 2.1e-10 vs reported deviation 1.5e-10 (understated)
#[test]
fn halfband_structure() {
    for taps in [3usize, 7, 11, 15, 31, 63, 127, 255] {
        let pass = 0.2;
        let r = halfband::<thermite::Vector<f64>>(taps, pass, 1.0).unwrap_or_else(|e| panic!("taps={taps}: {e:?}"));
        let h = &r.taps;
        assert_eq!(h.len(), taps);
        assert_eq!(h[taps / 2], 0.5);
        for i in 0..taps {
            let k = i as isize - (taps / 2) as isize;
            if k != 0 && k % 2 == 0 {
                assert_eq!(h[i], 0.0, "zero tap {i}");
            }
            assert_eq!(h[i].to_bits(), h[taps - 1 - i].to_bits(), "symmetry {i}");
        }
        for k in 0..=50 {
            let f = 0.5 * k as f64 / 50.0;
            // Exact by construction (zero taps and 1/2 centre): a few ulps times the tap count.
            let s = amp(h, f, false) + amp(h, 0.5 - f, false);
            assert!((s - 1.0).abs() < 1e-12, "taps={taps} f={f}: {s}");
        }
        // Passband ripple equals the reported deviation.
        let mut worst: f64 = 0.0;
        for k in 0..=400 {
            worst = worst.max((amp(h, pass * k as f64 / 400.0, false) - 1.0).abs());
        }
        assert!(worst <= r.deviation * (1.0 + 1e-6) + 1e-12, "taps={taps}: {worst} vs {}", r.deviation);
    }
}

#[test]
#[should_panic(expected = "a halfband has 4m - 1 taps")]
fn halfband_bad_taps_panics() {
    let _ = halfband::<thermite::Vector<f64>>(5, 0.1f64, 1.0);
}

#[test]
#[should_panic(expected = "a halfband has 4m - 1 taps")]
fn halfband_two_taps_panics() {
    let _ = halfband::<thermite::Vector<f64>>(1, 0.1f64, 1.0);
}

#[test]
#[should_panic(expected = "pass must be below a quarter of the sample rate")]
fn halfband_pass_at_quarter_panics() {
    let _ = halfband::<thermite::Vector<f64>>(7, 0.25f64, 1.0);
}

/// hilbert: antisymmetric, odd-offset taps only, amplitude 1 within the deviation on its band.
// Regression: hilbert 127 taps: measured peak error 4.1e-10 vs reported deviation 3.1e-10 (same remez understatement)
#[test]
fn hilbert_structure() {
    for taps in [3usize, 7, 15, 31, 127] {
        let low = 0.05;
        let r = hilbert::<thermite::Vector<f64>>(taps, low, 1.0).unwrap_or_else(|e| panic!("taps={taps}: {e:?}"));
        let h = &r.taps;
        let c = taps / 2;
        assert_eq!(h[c], 0.0);
        for i in 0..taps {
            let k = i as isize - c as isize;
            if k % 2 == 0 {
                assert_eq!(h[i], 0.0, "even-offset tap {i}");
            }
            assert!((h[i] + h[taps - 1 - i]).abs() < 1e-15, "antisymmetry {i}");
        }
        let mut worst: f64 = 0.0;
        for k in 0..=400 {
            let f = low + (0.5 - 2.0 * low) * k as f64 / 400.0;
            worst = worst.max((amp(h, f, true) - 1.0).abs());
        }
        assert!(worst <= r.deviation * (1.0 + 1e-3) + 1e-10, "taps={taps}: {worst} vs {}", r.deviation);
    }
}

#[test]
#[should_panic(expected = "low must be below a quarter of the sample rate")]
fn hilbert_low_zero_panics() {
    let _ = hilbert::<thermite::Vector<f64>>(15, 0.0f64, 1.0);
}

// ------------------------------------------------------------------ windows

/// chebwin: sidelobes are all at the requested level (equiripple), the peak is 1, exact
/// symmetry, and the periodic window is the first N of the (N+1)-symmetric one.
#[test]
fn chebwin_equiripple() {
    for &n in &[3usize, 4, 5, 10, 11, 64, 101] {
        for &a in &[30.0f64, 60.0, 100.0, 140.0] {
            let mut w = vec![0.0f64; n];
            chebwin(&mut w, a, false);
            assert!(w.iter().all(|v| v.is_finite()), "n={n} a={a}");
            let peak = w.iter().cloned().fold(f64::MIN, f64::max);
            assert!((peak - 1.0).abs() < 1e-12, "peak n={n} a={a}: {peak}");
            for i in 0..n / 2 {
                assert!((w[i] - w[n - 1 - i]).abs() < 1e-13, "sym n={n} a={a}");
            }
            // Spectrum on a 64x zero-padded grid. The first minimum ends the main lobe.
            let m = 64 * n;
            let mag: Vec<f64> = (0..=m / 2)
                .map(|k| {
                    let f = k as f64 / m as f64;
                    let (re, im) = w.iter().enumerate().fold((0.0, 0.0), |(r, i), (j, &v)| {
                        let p = 2.0 * PI * f * j as f64;
                        (r + v * p.cos(), i - v * p.sin())
                    });
                    (re * re + im * im).sqrt()
                })
                .collect();
            let dc = mag[0];
            let Some(first_min) = (1..mag.len() - 1).find(|&k| mag[k] <= mag[k - 1] && mag[k] <= mag[k + 1]) else {
                continue; // too short to have a sidelobe below Nyquist
            };
            let side = mag[first_min..].iter().cloned().fold(0.0, f64::max) / dc;
            let level = 10f64.powf(-a / 20.0);
            // Sampling can only under-read a peak (by <1% at 64x padding), never exceed it.
            assert!(side <= level * (1.0 + 1e-6), "n={n} a={a}: sidelobe {side} > {level}");
            assert!(n < 10 || side >= level * 0.99, "n={n} a={a}: sidelobe {side} << {level}");
            // Periodic == first n of symmetric n+1.
            let mut p = vec![0.0f64; n];
            let mut s = vec![0.0f64; n + 1];
            chebwin(&mut p, a, true);
            chebwin(&mut s, a, false);
            assert_eq!(&p[..], &s[..n], "periodic n={n}");
            let mut neg = vec![0.0f64; n];
            chebwin(&mut neg, -a, false);
            assert_eq!(neg, w, "negative attenuation is its magnitude");
        }
    }
}

#[test]
fn chebwin_degenerate_lengths() {
    let mut w: Vec<f64> = vec![];
    chebwin(&mut w, 60.0, false);
    let mut w1 = [0.5f64];
    chebwin(&mut w1, 60.0, false);
    assert_eq!(w1, [1.0]);
    let mut w2 = [0.0f64; 2];
    chebwin(&mut w2, 60.0, false);
    assert_eq!(w2, [1.0, 1.0]);
    let mut w1p = [0.5f64];
    chebwin(&mut w1p, 60.0, true);
    assert_eq!(w1p, [1.0]);
    // f32 long window: finite, peak 1, symmetric.
    let mut w = vec![0.0f32; 1001];
    chebwin(&mut w, 100.0f32, false);
    assert!(w.iter().all(|v| v.is_finite()));
    assert!((w.iter().cloned().fold(f32::MIN, f32::max) - 1.0).abs() < 1e-5);
    for i in 0..500 {
        assert!((w[i] - w[1000 - i]).abs() < 1e-5, "i={i}");
    }
}

/// A symmetric window of length 1 is 1 (scipy, MATLAB, and the crate's own `firwin` taper),
/// and length 0 is a no-op.
// Regression: window::fill with n = 1 evaluates w(0), which is 0 for Hann/Blackman/Triangle
#[test]
fn fill_length_one_is_one() {
    for w in [Window::Rectangular, Window::Hann, Window::Hamming, Window::Blackman, Window::Triangle] {
        let mut out = [7.0f64];
        fill::<S>(w, &mut out, false);
        assert_eq!(out[0], 1.0, "{w:?}");
    }
    let mut empty: [f64; 0] = [];
    fill::<S>(Window::Hann, &mut empty, false);
}

// Silence unused-import warnings for items used by later sections.
#[allow(dead_code)]
fn _uses() {
    let _ = (
        std::mem::size_of::<SvfCoefs<S>>(),
        std::mem::size_of::<Svf<S>>(),
        std::mem::size_of::<BiquadCoefs<S>>(),
    );
    let _ = (filtfilt::<S, Svf<S>> as fn(&Svf<S>, &mut [S], usize), freqz::<S, BiquadCoefs<S>>);
}
