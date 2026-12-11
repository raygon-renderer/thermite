//! Adversarial tests: signal utilities, smoothing, quantization, transforms.
//! Expected values are derived (closed forms, exact identities, exact integer arithmetic).
#![allow(clippy::excessive_precision, clippy::needless_range_loop)]

use thermite::math::policy::{Policy, PolicyParameters, PrecisionPolicy};
use thermite::prelude::*;
use thermite_dsp::policy::DefaultDspPolicy;

type S = Vector<f64>;
type S32 = Vector<f32>;
type V4 = thermite::backend::scalar::f64x4;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct BestDsp;
impl Policy for BestDsp {
    const POLICY: PolicyParameters = PolicyParameters { precision: PrecisionPolicy::Best, ..DefaultDspPolicy::POLICY };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct WorstDsp;
impl Policy for WorstDsp {
    const POLICY: PolicyParameters = PolicyParameters { precision: PrecisionPolicy::Worst, ..DefaultDspPolicy::POLICY };
}

/// Deterministic pseudo-random sequence (SplitMix64), values in [0, 1).
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    }
}

// ---------------------------------------------------------------------------------------
// signal: find_peaks, detrend, unwrap, waveforms
// ---------------------------------------------------------------------------------------
mod signal {
    use super::*;
    use thermite_dsp::signal::{PeakSpec, Range, detrend, find_peaks, gausspulse, sawtooth, square, unwrap};

    fn idx(x: &[f64], spec: &PeakSpec<f64>) -> Vec<usize> {
        find_peaks(x, spec).iter().map(|p| p.index).collect()
    }

    #[test]
    fn find_peaks_short_and_degenerate_inputs() {
        let d = PeakSpec::<f64>::default();
        assert!(idx(&[], &d).is_empty());
        assert!(idx(&[1.0], &d).is_empty());
        assert!(idx(&[0.0, 1.0], &d).is_empty());
        // The end samples are never peaks, and a plateau running into the end is not one.
        assert!(idx(&[1.0, 0.0, 0.0], &d).is_empty());
        assert!(idx(&[0.0, 1.0, 1.0], &d).is_empty());
        assert!(idx(&[3.0, 3.0, 3.0, 3.0], &d).is_empty());
        let p = find_peaks(&[0.0, 1.0, 0.0], &d);
        assert_eq!(p.len(), 1);
        assert_eq!((p[0].index, p[0].bases, p[0].plateau), (1, (0, 2), (1, 1)));
        assert_eq!(p[0].prominence, 1.0);
        // NaN never forms a peak (all comparisons false) and must not panic.
        let _ = idx(&[0.0, f64::NAN, 0.0], &d);
        let _ = idx(&[0.0, 1.0, f64::NAN, 1.0, 0.0], &d);
        let _ = idx(&[f64::NAN; 7], &d);
        // A plateau that ends in a rise is not a peak.
        assert_eq!(idx(&[0.0, 1.0, 1.0, 2.0, 0.0], &d), vec![3]);
    }

    #[test]
    fn find_peaks_zigzag_closed_form() {
        // 0 1 0 1 0 ... : every odd sample is a peak, prominence 1, bases its neighbours,
        // width 1 at height 1/2 (crossings at i -+ 1/2).
        for k in [1usize, 2, 3, 10, 101] {
            let x: Vec<f64> = (0..2 * k + 1).map(|i| (i % 2) as f64).collect();
            let p = find_peaks(&x, &PeakSpec::default());
            assert_eq!(p.len(), k);
            for (j, p) in p.iter().enumerate() {
                let i = 2 * j + 1;
                assert_eq!(p.index, i);
                assert_eq!(p.prominence, 1.0);
                assert_eq!(p.bases, (i - 1, i + 1));
                assert_eq!(p.width_height, 0.5);
                assert_eq!(p.crossings, (i as f64 - 0.5, i as f64 + 0.5));
                assert_eq!(p.width, 1.0);
            }
        }
    }

    #[test]
    fn find_peaks_tent_prominence_width_rel_height_and_wlen() {
        // 0 1 .. 10 .. 1 0: one peak, prominence 10, bases at the ends.
        let x: Vec<f64> = (0..=20i32).map(|i| (10 - (i - 10).abs()) as f64).collect();
        for rel in [0.0, 0.25, 0.5, 1.0, 1.5] {
            let spec = PeakSpec { rel_height: rel, ..PeakSpec::default() };
            let p = find_peaks(&x, &spec);
            assert_eq!(p.len(), 1);
            let p = p[0];
            assert_eq!((p.index, p.prominence, p.bases), (10, 10.0, (0, 20)));
            // Height 10 - 10 rel. The tent has slope 1, so the crossings are 10 -+ 10 rel,
            // clamped to the bases for rel > 1.
            let half = (10.0 * rel).clamp(0.0, 10.0);
            assert_eq!(p.crossings, (10.0 - half, 10.0 + half), "rel {rel}");
            assert_eq!(p.width, 2.0 * half, "rel {rel}");
        }
        // wlen = 5: window 8..=12, bases at the window edges, prominence 10 - 8 = 2.
        let spec = PeakSpec { wlen: Some(5), ..PeakSpec::default() };
        let p = find_peaks(&x, &spec)[0];
        assert_eq!((p.prominence, p.bases), (2.0, (8, 12)));
        // wlen 0 and 1 mean the whole signal, and usize::MAX must not overflow.
        for w in [0usize, 1, usize::MAX, usize::MAX - 1] {
            let spec = PeakSpec { wlen: Some(w), ..PeakSpec::default() };
            assert_eq!(find_peaks(&x, &spec)[0].prominence, 10.0, "wlen {w}");
        }
        let spec = PeakSpec { distance: Some(usize::MAX), ..PeakSpec::default() };
        assert_eq!(find_peaks(&x, &spec).len(), 1);
    }

    #[test]
    fn find_peaks_prominence_of_a_lower_peak() {
        // [0 3 1 2 0]: peak 1 has prominence 3, and peak 3 is bounded by the dip 1 on the left.
        let x = [0.0, 3.0, 1.0, 2.0, 0.0];
        let p = find_peaks(&x, &PeakSpec::default());
        assert_eq!(p.iter().map(|p| p.index).collect::<Vec<_>>(), vec![1, 3]);
        assert_eq!((p[0].prominence, p[1].prominence), (3.0, 1.0));
        assert_eq!(p[1].bases, (2, 4));
        let s = PeakSpec { prominence: Some(Range::at_least(2.0)), ..PeakSpec::default() };
        assert_eq!(idx(&x, &s), vec![1]);
    }

    #[test]
    fn find_peaks_plateaus() {
        let d = PeakSpec::<f64>::default();
        let p = find_peaks(&[0.0, 2.0, 2.0, 2.0, 0.0], &d);
        assert_eq!((p[0].index, p[0].plateau), (2, (1, 3)));
        // Even plateau: the middle rounds down.
        let p = find_peaks(&[0.0, 2.0, 2.0, 0.0], &d);
        assert_eq!((p[0].index, p[0].plateau), (1, (1, 2)));
        let s = PeakSpec { plateau_size: Some(Range::at_least(3)), ..d };
        assert_eq!(idx(&[0.0, 2.0, 2.0, 0.0, 5.0, 5.0, 5.0, 0.0], &s), vec![5]);
        let s = PeakSpec { plateau_size: Some(Range::between(1, 2)), ..d };
        assert_eq!(idx(&[0.0, 2.0, 2.0, 0.0, 5.0, 5.0, 5.0, 0.0, 1.0, 0.0], &s), vec![1, 8]);
    }

    #[test]
    fn find_peaks_distance_height_threshold() {
        let x = [0.0, 1.0, 0.0, 2.0, 0.0, 1.0, 0.0];
        let d = PeakSpec::<f64>::default();
        let with = |dist| PeakSpec { distance: Some(dist), ..d };
        assert_eq!(idx(&x, &with(0)), vec![1, 3, 5]);
        assert_eq!(idx(&x, &with(1)), vec![1, 3, 5]);
        assert_eq!(idx(&x, &with(2)), vec![1, 3, 5]);
        assert_eq!(idx(&x, &with(3)), vec![3]);
        // Equal heights: the earlier one wins (documented).
        assert_eq!(idx(&[0.0, 1.0, 0.0, 1.0, 0.0], &with(3)), vec![1]);
        assert_eq!(idx(&[0.0, 1.0, 0.0, 1.0, 0.0], &with(2)), vec![1, 3]);
        let s = PeakSpec { height: Some(Range::between(1.5, 2.5)), ..d };
        assert_eq!(idx(&x, &s), vec![3]);
        // Threshold: min neighbour drop and max neighbour drop. Peak at 1 drops 5 and 1.
        let y = [0.0, 5.0, 4.0, 0.0];
        let s = PeakSpec { threshold: Some(Range::at_least(1.0)), ..d };
        assert_eq!(idx(&y, &s), vec![1]);
        let s = PeakSpec { threshold: Some(Range::at_least(1.5)), ..d };
        assert!(idx(&y, &s).is_empty());
        let s = PeakSpec { threshold: Some(Range::between(0.0, 4.0)), ..d };
        assert!(idx(&y, &s).is_empty());
    }

    #[test]
    fn find_peaks_reversal_symmetry_f32_and_f64() {
        // Distinct values: reversing the signal mirrors the peaks and keeps their
        // prominence and width.
        let mut r = Lcg(5);
        let x: Vec<f64> = (0..400).map(|_| r.next()).collect();
        let rev: Vec<f64> = x.iter().rev().copied().collect();
        let spec = PeakSpec::<f64>::default();
        let a = find_peaks(&x, &spec);
        let b = find_peaks(&rev, &spec);
        assert_eq!(a.len(), b.len());
        for (p, q) in a.iter().zip(b.iter().rev()) {
            assert_eq!(p.index, 399 - q.index);
            assert_eq!(p.prominence, q.prominence);
            assert_eq!(p.bases, (399 - q.bases.1, 399 - q.bases.0));
            assert!((p.width - q.width).abs() <= 1e-12 * p.width.abs().max(1.0));
        }
        // f32 finds the same peaks on f32-rounded data (compare with f64 on the same data).
        let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        let x64: Vec<f64> = x32.iter().map(|&v| v as f64).collect();
        let p32 = find_peaks(&x32, &PeakSpec::default());
        let p64 = find_peaks(&x64, &PeakSpec::default());
        assert_eq!(p32.len(), p64.len());
        for (p, q) in p32.iter().zip(&p64) {
            assert_eq!((p.index, p.bases), (q.index, q.bases));
            assert!((p.prominence as f64 - q.prominence).abs() < 1e-6);
            assert!((p.width as f64 - q.width).abs() < 1e-3 * q.width.max(1.0));
        }
    }

    #[test]
    fn find_peaks_infinite_peak_does_not_panic() {
        let x = [0.0, f64::INFINITY, 0.0, 1.0, f64::NEG_INFINITY, 0.5, 0.0];
        let p = find_peaks(&x, &PeakSpec::default());
        assert_eq!(p.iter().map(|p| p.index).collect::<Vec<_>>(), vec![1, 3, 5]);
        assert_eq!(p[0].prominence, f64::INFINITY);
    }

    #[test]
    fn detrend_edges_and_invariants() {
        let mut e: [f64; 0] = [];
        detrend(&mut e, true);
        detrend(&mut e, false);
        let mut one = [7.5];
        detrend(&mut one, true);
        assert_eq!(one, [0.0]);
        let mut one = [7.5];
        detrend(&mut one, false);
        assert_eq!(one, [0.0]);
        // Two points always lie on their line.
        let mut two = [3.0f64, 11.0];
        detrend(&mut two, true);
        assert!(two[0].abs() < 1e-14 && two[1].abs() < 1e-14, "{two:?}");
        // A ramp on a large offset: error scales as n eps max|x| (the mean's naive sum).
        let n = 1000;
        let mut x: Vec<f64> = (0..n).map(|t| 1e6 + 3.0 * t as f64).collect();
        detrend(&mut x, true);
        let tol = 4.0 * n as f64 * f64::EPSILON * 4e6;
        let worst = x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        println!("detrend ramp worst {worst:.2e} tol {tol:.2e}");
        assert!(worst < tol);
        // Random data: residual is orthogonal to 1 and t. Detrending is idempotent and
        // invariant to adding a line.
        let mut r = Lcg(9);
        let base: Vec<f64> = (0..257).map(|_| r.next() - 0.5).collect();
        let mut a = base.clone();
        detrend(&mut a, true);
        let (s0, s1): (f64, f64) = a.iter().enumerate().fold((0.0, 0.0), |(s0, s1), (t, v)| (s0 + v, s1 + v * t as f64));
        assert!(s0.abs() < 1e-12 && s1.abs() < 1e-10, "{s0} {s1}");
        let mut b = a.clone();
        detrend(&mut b, true);
        for (u, v) in a.iter().zip(&b) {
            assert!((u - v).abs() < 1e-13);
        }
        let mut c: Vec<f64> = base.iter().enumerate().map(|(t, v)| v + 4.0 - 0.01 * t as f64).collect();
        detrend(&mut c, true);
        for (u, v) in a.iter().zip(&c) {
            assert!((u - v).abs() < 1e-12);
        }
        // Mean removal.
        let mut m = base.clone();
        detrend(&mut m, false);
        assert!(m.iter().sum::<f64>().abs() < 1e-12);
    }

    // Regression: detrend sums naively in E, so the mean of a constant f32 signal is off by far more than 8 eps (n = 1000: residual 9.5e-7 for 0.1).
    #[test]
    fn detrend_f32_constant_is_zero() {
        // A constant must detrend to (nearly) zero in any length: the mean of a constant is
        // the constant. 1e5 samples of 0.1: a naive f32 running sum is off by hundreds of
        // ulps, far above 8 eps of the signal.
        for n in [10usize, 1000, 100_000] {
            for linear in [false, true] {
                let mut x = vec![0.1f32; n];
                detrend(&mut x, linear);
                let worst = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                assert!(worst < 8.0 * f32::EPSILON * 0.1, "n {n} linear {linear}: {worst:e}");
            }
        }
    }

    fn wrap(a: f64, period: f64) -> f64 {
        // Principal value in (-period/2, period/2].
        let mut m = a - (a / period).round() * period;
        if m <= -period / 2.0 {
            m += period;
        }
        m
    }

    #[test]
    fn unwrap_recovers_a_ramp_and_special_steps() {
        use std::f64::consts::PI;
        for (period, step) in [(2.0 * PI, 0.9), (2.0 * PI, -2.9), (1.0, 0.37), (1.0, -0.49), (360.0, 170.0)] {
            let phi: Vec<f64> = (0..2000).map(|t| step * t as f64).collect();
            let mut w: Vec<f64> = phi.iter().map(|&v| wrap(v, period)).collect();
            unwrap(&mut w, period / 2.0, period);
            // Each correction is a multiple of the period: error grows as k eps period.
            let worst = w.iter().zip(&phi).fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
            println!("unwrap period {period} step {step}: {worst:.2e}");
            assert!(worst < 1e-9 * period.max(1.0) * 10.0, "{worst}");
        }
        // Steps already smooth are untouched bit for bit.
        let mut s: Vec<f64> = (0..100).map(|t| (t as f64 * 0.1).sin()).collect();
        let c = s.clone();
        unwrap(&mut s, PI, 2.0 * PI);
        assert_eq!(s, c);
        // Empty and single.
        let mut e: [f64; 0] = [];
        unwrap(&mut e, PI, 2.0 * PI);
        let mut o = [5.0];
        unwrap(&mut o, PI, 2.0 * PI);
        assert_eq!(o, [5.0]);
        // A step of exactly one period collapses, three half-periods lands on a half period.
        let mut a = [0.0, 2.0 * PI];
        unwrap(&mut a, PI, 2.0 * PI);
        assert!(a[1].abs() < 1e-15, "{a:?}");
        let mut a = [0.0, 3.0 * PI];
        unwrap(&mut a, PI, 2.0 * PI);
        assert!((a[1] - PI).abs() < 1e-14, "{a:?}");
        // Exactly half a period keeps its sign in both directions.
        let mut a = [0.0, PI];
        unwrap(&mut a, PI, 2.0 * PI);
        assert_eq!(a, [0.0, PI]);
        let mut a = [0.0, -PI];
        unwrap(&mut a, PI, 2.0 * PI);
        assert_eq!(a, [0.0, -PI]);
        // discont above the step: no correction. 4 < 5, but 6 >= 5 wraps (6 - 2 pi).
        let mut a = [0.0, 4.0];
        unwrap(&mut a, 5.0, 2.0 * PI);
        assert_eq!(a, [0.0, 4.0]);
        let mut a = [0.0, 6.0];
        unwrap(&mut a, 5.0, 2.0 * PI);
        assert!((a[1] - (6.0 - 2.0 * PI)).abs() < 1e-14, "{a:?}");
        // A smaller discont than half a period is raised to half a period (documented).
        let mut a = [0.0, 3.0];
        unwrap(&mut a, 0.1, 2.0 * PI);
        assert_eq!(a, [0.0, 3.0]);
    }

    #[test]
    fn unwrap_f32_long() {
        use std::f32::consts::PI;
        let n = 5000;
        let step = 1.3f32;
        let phi: Vec<f64> = (0..n).map(|t| step as f64 * t as f64).collect();
        let mut w: Vec<f32> = phi.iter().map(|&v| wrap(v, 2.0 * std::f64::consts::PI) as f32).collect();
        unwrap(&mut w, PI, 2.0 * PI);
        // phi reaches 6500: f32 spacing there is 5e-4, and each wrap adds a rounded 2 pi.
        let worst = w.iter().zip(&phi).fold(0.0f64, |m, (a, b)| m.max((*a as f64 - b).abs()));
        println!("unwrap f32 worst {worst:.2e}");
        assert!(worst < 0.05, "{worst}");
    }

    #[test]
    fn waveforms_closed_forms_and_periodicity() {
        let w = 0.3f64;
        for k in -50..50 {
            let phase = k as f64 / 37.0;
            let p = phase - phase.floor();
            let want = if p < w { -1.0 + 2.0 * p / w } else { 1.0 - 2.0 * (p - w) / (1.0 - w) };
            let got = sawtooth(S::splat(phase), S::splat(w)).extract::<0>();
            assert!((got - want).abs() < 1e-14, "{phase}: {got} vs {want}");
            let sq = square(S::splat(phase), S::splat(0.25)).extract::<0>();
            assert_eq!(sq, if p < 0.25 { 1.0 } else { -1.0 }, "{phase}");
            // Integer shifts of the phase do not change the wave (phases that are exact).
            let g2 = sawtooth(S::splat(phase + 1000.0), S::splat(w)).extract::<0>();
            assert!((g2 - got).abs() < 1e-11);
        }
        // Width 1 is a rising ramp, 0 a falling ramp, 1/2 a triangle.
        for k in 0..99 {
            let p = k as f64 / 100.0;
            assert!((sawtooth(S::splat(p), S::splat(1.0)).extract::<0>() - (2.0 * p - 1.0)).abs() < 1e-15);
            assert!((sawtooth(S::splat(p), S::splat(0.0)).extract::<0>() - (1.0 - 2.0 * p)).abs() < 1e-15);
        }
        // Lanes independent.
        let ph = V4::from_slice(&[0.1, 0.4, 0.9, -0.3]);
        let got = sawtooth(ph, V4::splat(0.5));
        for l in 0..4 {
            let want = sawtooth(S::splat(ph.extractv(l)), S::splat(0.5)).extract::<0>();
            assert_eq!(got.extractv(l), want);
        }
    }

    // Regression: sawtooth(width = 1) is NaN just below a cycle boundary, where phase - floor(phase)
    // rounds to 1.0 (falling branch divides by 1 - width = 0).
    #[test]
    fn sawtooth_width_one_is_never_nan() {
        for phase in [-1e-17f64, -1e-300, -f64::MIN_POSITIVE / 2.0] {
            let y = sawtooth(S::splat(phase), S::splat(1.0)).extract::<0>();
            assert!(y.is_finite() && (y - 1.0).abs() < 1e-12, "sawtooth({phase:e}, 1) = {y}");
        }
        let y = sawtooth(S32::splat(-1e-9), S32::splat(1.0)).extract::<0>();
        assert!(y.is_finite() && (y - 1.0).abs() < 1e-5, "f32: {y}");
    }

    #[test]
    fn gausspulse_closed_form() {
        let (fc, bw, bwr) = (5.0f64, 0.5f64, -6.0f64);
        let a = -(std::f64::consts::PI * fc * bw).powi(2) / (4.0 * (10f64.powf(bwr / 20.0)).ln());
        for k in -40..40 {
            let t = k as f64 * 0.013;
            let want = (-a * t * t).exp() * (2.0 * std::f64::consts::PI * fc * t).cos();
            let got = gausspulse(S::splat(t), S::splat(fc), S::splat(bw), S::splat(bwr)).extract::<0>();
            assert!((got - want).abs() < 1e-14, "t {t}: {got} vs {want}");
        }
        assert_eq!(gausspulse(S::splat(0.0), S::splat(fc), S::splat(bw), S::splat(bwr)).extract::<0>(), 1.0);
        // Far tail underflows to zero, never NaN, in f32 too.
        let tail = gausspulse(S32::splat(1000.0), S32::splat(5.0), S32::splat(0.5), S32::splat(-6.0)).extract::<0>();
        assert!(tail == 0.0, "{tail}");
        let l = gausspulse(V4::from_slice(&[0.0, 0.1, 1e6, -0.1]), V4::splat(fc), V4::splat(bw), V4::splat(bwr));
        assert_eq!(l.extractv(0), 1.0);
        assert!(l.extractv(2) == 0.0 && l.extractv(1) == l.extractv(3));
    }
}

// ---------------------------------------------------------------------------------------
// smoothing: MovingStats, MovingMedian, hampel, savgol
// ---------------------------------------------------------------------------------------
mod smoothing {
    use super::*;
    use thermite_dsp::smoothing::{MovingMedian, MovingStats, SavgolEdge, hampel, savgol_coeffs, savgol_filter, savgol_filter_p};

    /// Exact mean and population variance of x_i = OFF + k_i / 64 (integers k).
    fn exact_stats(off: i64, ks: &[i64]) -> (f64, f64) {
        let n = ks.len() as i128;
        let s: i128 = ks.iter().map(|&k| k as i128).sum();
        let s2: i128 = ks.iter().map(|&k| (k as i128) * (k as i128)).sum();
        let mean = off as f64 + s as f64 / (64.0 * n as f64);
        let var = (n * s2 - s * s) as f64 / ((n * n) as f64 * 4096.0);
        (mean, var)
    }

    fn stats_run<P: Policy>(w: usize, steps: usize, off: i64, tol_mean: f64, tol_var: f64) -> (f64, f64) {
        let mut r = Lcg(w as u64 * 31 + steps as u64);
        let mut ks: Vec<i64> = Vec::new();
        let mut m = MovingStats::<S>::new(w);
        let (mut wm, mut wv) = (0.0f64, 0.0f64);
        for t in 0..steps {
            let k = (r.next() * 33.0) as i64;
            ks.push(k);
            m.push_p::<P>(S::splat(off as f64 + k as f64 / 64.0));
            let win = &ks[ks.len() - ks.len().min(w)..];
            let (mean, var) = exact_stats(off, win);
            let (gm, gv) = (m.mean().extract::<0>(), m.variance(0).extract::<0>());
            wm = wm.max((gm - mean).abs());
            wv = wv.max((gv - var).abs());
            assert!((gm - mean).abs() <= tol_mean, "w {w} t {t}: mean {gm} vs {mean}");
            assert!((gv - var).abs() <= tol_var, "w {w} t {t}: var {gv} vs {var}");
            assert_eq!(m.len(), win.len());
            let rms = (var + mean * mean).sqrt();
            assert!((m.rms().extract::<0>() - rms).abs() <= tol_mean + 1e-9 * rms.abs() + tol_var, "rms");
        }
        (wm, wv)
    }

    #[test]
    fn moving_stats_cancellation_stress_all_tiers() {
        // Data 1e6 + k/64 (spread 0.5): the naive sum x^2 - n mean^2 would lose everything.
        // Tolerances per the documented bounds: Best a few ulps of the mean (ulp(1e6) =
        // 1.2e-10) and, since each sliding step carries the mean's error times |x - old|
        // <= 0.5 through at most W steps between resyncs, a variance error below 2e-9 at
        // W = 64. Average is about 3 W eps scale (x2 slack). Worst resyncs 16x less often.
        let eps = f64::EPSILON;
        for w in [1usize, 2, 3, 7, 64] {
            let steps = 5 * w + 11;
            let best = stats_run::<BestDsp>(w, steps, 1_000_000, 4.8e-10, 2e-9);
            let avg = stats_run::<DefaultDspPolicy>(w, steps, 1_000_000, (6.0 * w as f64 * eps * 1e6).max(1e-9), (3.0 * w as f64 * eps * 1e6).max(1e-9));
            let worst = stats_run::<WorstDsp>(w, steps, 1_000_000, (96.0 * w as f64 * eps * 1e6).max(1e-9), (48.0 * w as f64 * eps * 1e6).max(1e-9));
            println!("w {w}: best {best:?} avg {avg:?} worst {worst:?}");
        }
    }

    #[test]
    fn moving_stats_long_run_does_not_drift() {
        // 100k samples, W = 1000, offset 1e4: errors stay at the per-window bound.
        let w = 1000;
        let eps = f64::EPSILON;
        let (wm, wv) = {
            let mut r = Lcg(77);
            let mut ks: Vec<i64> = Vec::new();
            let mut m = MovingStats::<S>::new(w);
            let (mut wm, mut wv) = (0.0f64, 0.0f64);
            for t in 0..100_000 {
                let k = (r.next() * 33.0) as i64;
                ks.push(k);
                m.push(S::splat(1e4 + k as f64 / 64.0));
                if t % 997 == 0 || t > 99_990 {
                    let win = &ks[ks.len() - ks.len().min(w)..];
                    let (mean, var) = exact_stats(10_000, win);
                    wm = wm.max((m.mean().extract::<0>() - mean).abs());
                    wv = wv.max((m.variance(0).extract::<0>() - var).abs());
                }
            }
            (wm, wv)
        };
        println!("long run: mean {wm:.2e} var {wv:.2e}");
        assert!(wm < 6.0 * w as f64 * eps * 1e4, "{wm}");
        assert!(wv < 3.0 * w as f64 * eps * 1e4, "{wv}");
    }

    #[test]
    fn moving_stats_window_one_and_empty() {
        let mut m = MovingStats::<S>::new(1);
        assert!(m.is_empty());
        assert!(m.variance(0).extract::<0>().is_nan(), "no samples: no variance");
        assert_eq!(m.mean().extract::<0>(), 0.0);
        m.resync();
        assert_eq!(m.mean().extract::<0>(), 0.0);
        assert!(!m.mean().extract::<0>().is_nan());
        for &x in &[3.5, -2.0, 1e300, 5e-300, 0.0] {
            m.push(S::splat(x));
            assert_eq!(m.len(), 1);
            assert_eq!(m.mean().extract::<0>(), x);
            assert_eq!(m.variance(0).extract::<0>(), 0.0);
            assert!(m.variance(1).extract::<0>().is_nan(), "ddof >= count is NaN");
            if x == 0.0 || (1e-100..1e100).contains(&x.abs()) {
                assert_eq!(m.rms().extract::<0>(), x.abs());
            }
        }
        // Window larger than the stream: statistics cover the samples seen.
        let mut m = MovingStats::<S>::new(1000);
        m.push(S::splat(1.0));
        m.push(S::splat(3.0));
        assert_eq!((m.len(), m.mean().extract::<0>(), m.variance(0).extract::<0>(), m.variance(1).extract::<0>()), (2, 2.0, 1.0, 2.0));
        assert!(m.variance(2).extract::<0>().is_nan());
    }

    #[test]
    #[should_panic(expected = "window must be nonzero")]
    fn moving_stats_zero_window_panics() {
        let _ = MovingStats::<S>::new(0);
    }

    fn lane_run<P: Policy>(poison: f64) {
        // Lane 2 gets `poison` once at t = 10. The other lanes must stay exact, and lane 2
        // itself must recover once the sample has left the window and been resynced.
        let w = 8;
        let steps = 120;
        let mut r = Lcg(3);
        let data: Vec<[i64; 4]> = (0..steps).map(|_| [0, 1, 2, 3].map(|_| (r.next() * 33.0) as i64)).collect();
        let mut m = MovingStats::<V4>::new(w);
        for t in 0..steps {
            let mut row = data[t].map(|k| 1000.0 + k as f64 / 64.0);
            if t == 10 {
                row[2] = poison;
            }
            m.push_p::<P>(V4::from_slice(&row));
            for l in 0..4 {
                let lo = (t + 1).saturating_sub(w);
                let ks: Vec<i64> = (lo..=t).map(|u| data[u][l]).collect();
                let (mean, var) = exact_stats(1000, &ks);
                let (gm, gv) = (m.mean().extractv(l), m.variance(0).extractv(l));
                let until = if std::any::type_name::<P>().contains("Worst") { usize::MAX } else { 10 + 3 * w };
                let touched = l == 2 && t >= 10 && t < until;
                if touched {
                    continue;
                }
                assert!((gm - mean).abs() < 1e-9 && (gv - var).abs() < 1e-9, "{} lane {l} t {t} {poison}: {gm} {gv} vs {mean} {var}", std::any::type_name::<P>());
            }
        }
    }

    #[test]
    fn moving_stats_lanes_are_independent_and_nan_inf_recover() {
        for poison in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            lane_run::<DefaultDspPolicy>(poison);
            lane_run::<BestDsp>(poison);
            lane_run::<WorstDsp>(poison);
        }
    }

    #[test]
    fn moving_stats_f32_with_offset() {
        // f32 data 1000 + k/64 (exact in f32): mean within W eps scale, never NaN or
        // negative variance.
        let w = 33;
        let mut r = Lcg(8);
        let mut ks: Vec<i64> = Vec::new();
        let mut m = MovingStats::<S32>::new(w);
        for _ in 0..1000 {
            let k = (r.next() * 33.0) as i64;
            ks.push(k);
            m.push(S32::splat(1000.0 + k as f32 / 64.0));
            let win = &ks[ks.len() - ks.len().min(w)..];
            let (mean, var) = exact_stats(1000, win);
            let (gm, gv) = (m.mean().extract::<0>() as f64, m.variance(0).extract::<0>() as f64);
            assert!((gm - mean).abs() < 6.0 * w as f64 * f32::EPSILON as f64 * 1000.0, "{gm} {mean}");
            assert!(gv >= 0.0 && (gv - var).abs() < 0.5, "{gv} {var}");
        }
    }

    // ---- MovingMedian ----

    fn same(a: f64, b: f64) -> bool {
        (a.is_nan() && b.is_nan()) || a == b
    }

    fn naive_median(win: &[f64]) -> f64 {
        if win.iter().any(|v| v.is_nan()) {
            return f64::NAN;
        }
        let mut s = win.to_vec();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let n = s.len();
        if n % 2 == 1 { s[n / 2] } else { (s[n / 2 - 1] + s[n / 2]) / 2.0 }
    }

    #[test]
    fn moving_median_matches_sorting_with_ties_infs_signed_zero_and_nan() {
        let pool = [-f64::INFINITY, -2.0, -1.0, -0.0, 0.0, 1.0, 2.0, f64::INFINITY, f64::NAN, 1.0, 2.0, -1.0];
        let mut r = Lcg(12);
        for w in [1usize, 2, 3, 4, 5, 8, 9, 16, 33] {
            let mut med = MovingMedian::<f64>::new(w);
            let mut hist: Vec<f64> = Vec::new();
            for t in 0..3000 {
                let x = pool[(r.next() * pool.len() as f64) as usize];
                hist.push(x);
                let got = med.push(x);
                let want = naive_median(&hist[hist.len() - hist.len().min(w)..]);
                assert!(same(got, want), "w {w} t {t}: {got} vs {want}");
                assert!(same(med.median(), want));
                let sorted = med.sorted();
                assert!(sorted.windows(2).all(|p| p[0] <= p[1]) && sorted.iter().all(|v| !v.is_nan()));
                let nans = hist[hist.len() - hist.len().min(w)..].iter().filter(|v| v.is_nan()).count();
                assert_eq!(sorted.len(), hist.len().min(w) - nans, "w {w} t {t}");
            }
        }
    }

    #[test]
    fn moving_median_f32_and_window_one() {
        let mut m = MovingMedian::<f32>::new(1);
        for &x in &[1.0f32, -3.0, 0.0, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(m.push(x), x);
        }
        assert!(m.push(f32::NAN).is_nan());
        assert_eq!(m.push(2.0), 2.0);
        let mut r = Lcg(1);
        let mut m = MovingMedian::<f32>::new(7);
        let mut h: Vec<f64> = Vec::new();
        for _ in 0..500 {
            let x = (r.next() * 100.0).floor() as f32 / 4.0;
            h.push(x as f64);
            let want = naive_median(&h[h.len() - h.len().min(7)..]);
            assert_eq!(m.push(x) as f64, want);
        }
        // Empty: NaN.
        assert!(MovingMedian::<f64>::new(4).median().is_nan());
    }

    #[test]
    #[should_panic(expected = "window must be nonzero")]
    fn moving_median_zero_window_panics() {
        let _ = MovingMedian::<f64>::new(0);
    }

    // Regression: an even-count median is (a + b) / 2, which overflows for finite values near the
    // top of the range: the median of two finite values must lie between them.
    #[test]
    fn moving_median_even_count_does_not_overflow() {
        let mut m = MovingMedian::<f64>::new(2);
        m.push(1.7e308);
        let y = m.push(1.7e308);
        assert_eq!(y, 1.7e308, "median of (1.7e308, 1.7e308)");
        let mut m = MovingMedian::<f32>::new(2);
        m.push(3.0e38);
        let y = m.push(3.2e38);
        assert!(y.is_finite() && (3.0e38..=3.2e38).contains(&y), "f32 median {y}");
    }

    // ---- hampel ----

    #[test]
    fn hampel_edges() {
        let (y, rep) = hampel::<f64>(&[], 3, 3.0);
        assert!(y.is_empty() && rep.is_empty());
        // half = 0: window of one sample, MAD 0, deviation 0: nothing replaced.
        let x = [1.0, 50.0, -3.0];
        let (y, rep) = hampel(&x, 0, 3.0);
        assert_eq!(y, x);
        assert!(rep.is_empty());
        // half far larger than the signal: windows truncate to the whole signal, no panic.
        let (y, rep) = hampel(&[1.0, 1.0, 1.0, 1.0, 1000.0], 100, 3.0);
        assert_eq!(y, [1.0; 5]);
        assert_eq!(rep, [4]);
        // Constant signal with one spike: MAD 0 so any deviation is an outlier, and the
        // replacement is the median (the constant).
        let mut c = vec![2.0; 21];
        c[9] = 2.5;
        let (y, rep) = hampel(&c, 3, 3.0);
        assert_eq!(rep, [9]);
        assert_eq!(y[9], 2.0);
        // Ramp with a spike: only the spike is replaced (derivation in the comment below).
        // x_t = t, spike 100 at s: window s-3..s+3 sorted has median s+1. The neighbours'
        // deviation 1 is below 3 * 1.4826 * 2.
        let mut x: Vec<f64> = (0..30).map(|t| t as f64).collect();
        x[15] = 100.0;
        let (y, rep) = hampel(&x, 3, 3.0);
        assert_eq!(rep, [15]);
        assert_eq!(y[15], 16.0);
        // NaN passes through and does not disturb its neighbours' windows into replacements.
        let mut x: Vec<f64> = (0..30).map(|t| t as f64).collect();
        x[12] = f64::NAN;
        let (y, rep) = hampel(&x, 3, 3.0);
        assert!(rep.is_empty(), "{rep:?}");
        assert!(y[12].is_nan());
        for t in (0..30).filter(|&t| t != 12) {
            assert_eq!(y[t], t as f64);
        }
        // f32 agrees.
        let x32: Vec<f32> = (0..30).map(|t| if t == 15 { 100.0 } else { t as f32 }).collect();
        let (y, rep) = hampel(&x32, 3, 3.0);
        assert_eq!((rep, y[15]), (vec![15], 16.0));
    }

    // ---- savgol ----

    #[test]
    fn savgol_coeffs_sum_to_one_and_reproduce_moments() {
        // Sum of a smoothing kernel is 1 (it reproduces constants), at any window, order
        // and evaluation point.
        let mut worst = 0.0f64;
        for (m, order) in [(1usize, 0usize), (1, 2), (3, 2), (5, 4), (10, 6), (50, 8), (100, 12)] {
            for t in [-(m as isize), 0, m as isize / 2, m as isize] {
                let h = savgol_coeffs::<f64>(m, order, 0, t, 1.0);
                let s: f64 = h.iter().sum();
                worst = worst.max((s - 1.0).abs());
                assert!((s - 1.0).abs() < 1e-11, "m {m} order {order} t {t}: {s}");
            }
        }
        println!("savgol sum worst {worst:.2e}");
        // Moments: sum_i h_i i^q = d^s/dt^s t^q (/ delta^s) for q <= order, any derivative.
        let (m, order, delta) = (5usize, 4usize, 0.5f64);
        for deriv in 0..=4usize {
            for t in -(m as isize)..=m as isize {
                let h = savgol_coeffs::<f64>(m, order, deriv, t, delta);
                for q in 0..=order {
                    let got: f64 = h.iter().enumerate().map(|(j, c)| c * (j as f64 - m as f64).powi(q as i32)).sum();
                    let want = if q < deriv {
                        0.0
                    } else {
                        let ff: f64 = (0..deriv).map(|i| (q - i) as f64).product();
                        ff * (t as f64).powi((q - deriv) as i32) / delta.powi(deriv as i32)
                    };
                    let scale: f64 = h.iter().enumerate().map(|(j, c)| (c * (j as f64 - m as f64).powi(q as i32)).abs()).sum::<f64>().max(1.0);
                    assert!((got - want).abs() < 1e-11 * scale, "deriv {deriv} t {t} q {q}: {got} vs {want}");
                }
            }
        }
    }

    #[test]
    fn savgol_full_order_interpolates_and_extra_derivatives_vanish() {
        // order = 2m: the polynomial passes through every sample, so the weights at t are
        // the unit vector at t (deriv 0).
        for m in 0..=8usize {
            for t in -(m as isize)..=m as isize {
                let h = savgol_coeffs::<f64>(m, 2 * m, 0, t, 1.0);
                for (j, c) in h.iter().enumerate() {
                    let want = if j as isize == m as isize + t { 1.0 } else { 0.0 };
                    assert!((c - want).abs() < 1e-9, "m {m} t {t} j {j}: {c}");
                }
            }
        }
        // deriv above the order: the derivative of a polynomial of that degree is zero.
        let h = savgol_coeffs::<f64>(4, 3, 4, 1, 1.0);
        assert!(h.iter().all(|&c| c == 0.0), "{h:?}");
        let h = savgol_coeffs::<f64>(4, 2, 7, -2, 0.1);
        assert!(h.iter().all(|&c| c == 0.0));
        // Window of one sample.
        assert_eq!(savgol_coeffs::<f64>(0, 0, 0, 0, 1.0), vec![1.0]);
        assert_eq!(savgol_coeffs::<f64>(0, 0, 1, 0, 1.0), vec![0.0]);
        // Symmetry at the centre: smoothing even, first derivative odd.
        let h0 = savgol_coeffs::<f64>(7, 3, 0, 0, 1.0);
        let h1 = savgol_coeffs::<f64>(7, 3, 1, 0, 1.0);
        for j in 0..15 {
            assert!((h0[j] - h0[14 - j]).abs() < 1e-14);
            assert!((h1[j] + h1[14 - j]).abs() < 1e-14);
        }
        // Order 0 is the moving average.
        for c in savgol_coeffs::<f64>(5, 0, 0, 3, 1.0) {
            assert!((c - 1.0 / 11.0).abs() < 1e-15);
        }
    }

    #[test]
    fn savgol_coeffs_f32_and_huge_windows() {
        for (m, order) in [(40usize, 8usize), (1000, 4), (3000, 2)] {
            let h = savgol_coeffs::<f32>(m, order, 0, 0, 1.0);
            assert_eq!(h.len(), 2 * m + 1);
            let s: f64 = h.iter().map(|&c| c as f64).sum();
            // 2m+1 terms each rounded to f32: error below len * eps * max|h| * a few.
            assert!((s - 1.0).abs() < 2e-3, "m {m}: {s}");
            assert!(h.iter().all(|c| c.is_finite()));
            let d = savgol_coeffs::<f32>(m, order.max(2), 2, 0, 0.25);
            assert!(d.iter().all(|c| c.is_finite()));
        }
    }

    #[test]
    #[should_panic(expected = "polynomial order must be below the window length")]
    fn savgol_order_too_high_panics() {
        let _ = savgol_coeffs::<f64>(2, 5, 0, 0, 1.0);
    }

    #[test]
    #[should_panic(expected = "evaluation point must lie in the window")]
    fn savgol_point_outside_panics() {
        let _ = savgol_coeffs::<f64>(2, 2, 0, 3, 1.0);
    }

    fn filt(x: &[f64], m: usize, order: usize, deriv: usize, delta: f64, edge: SavgolEdge<f64>) -> Vec<f64> {
        let xs: Vec<S> = x.iter().map(|&v| S::splat(v)).collect();
        let mut out = vec![S::ZERO; x.len()];
        savgol_filter(&xs, &mut out, m, order, deriv, delta, edge);
        out.iter().map(|v| v.extract::<0>()).collect()
    }

    /// Edge extension by definition, built independently of the crate.
    fn extend(x: &[f64], i: isize, edge: SavgolEdge<f64>) -> f64 {
        let n = x.len() as isize;
        if (0..n).contains(&i) {
            return x[i as usize];
        }
        match edge {
            SavgolEdge::Constant(c) => c,
            SavgolEdge::Nearest => x[i.clamp(0, n - 1) as usize],
            SavgolEdge::Wrap => x[i.rem_euclid(n) as usize],
            SavgolEdge::Mirror => {
                let mut j = i;
                // Reflect about the end samples until inside.
                while !(0..n).contains(&j) {
                    if n == 1 {
                        return x[0];
                    }
                    j = if j < 0 { -j } else { 2 * (n - 1) - j };
                }
                x[j as usize]
            }
            SavgolEdge::Interp => unreachable!(),
        }
    }

    #[test]
    fn savgol_filter_edges_match_explicit_padding_even_when_shorter_than_window() {
        let m = 3usize;
        let (order, deriv) = (2usize, 1usize);
        let centre = savgol_coeffs::<f64>(m, order, deriv, 0, 1.0);
        for n in [1usize, 2, 3, 5, 6, 7, 8, 30] {
            let mut r = Lcg(n as u64);
            let x: Vec<f64> = (0..n).map(|_| r.next() * 2.0 - 1.0).collect();
            for edge in [SavgolEdge::Mirror, SavgolEdge::Nearest, SavgolEdge::Wrap, SavgolEdge::Constant(0.75)] {
                let got = filt(&x, m, order, deriv, 1.0, edge);
                for c in 0..n {
                    let want: f64 = (0..2 * m + 1).map(|j| centre[j] * extend(&x, c as isize + j as isize - m as isize, edge)).sum();
                    assert!((got[c] - want).abs() < 1e-13, "n {n} {edge:?} c {c}: {} vs {want}", got[c]);
                }
            }
        }
    }

    #[test]
    fn savgol_filter_reproduces_polynomials_everywhere_with_interp() {
        // Quadratic through all samples, edges included, first derivative scaled by delta.
        let delta = 0.25f64;
        for n in [7usize, 8, 9, 50] {
            let x: Vec<f64> = (0..n).map(|i| 3.0 - 2.0 * i as f64 * delta + 0.5 * (i as f64 * delta).powi(2)).collect();
            let d1: Vec<f64> = (0..n).map(|i| -2.0 + i as f64 * delta).collect();
            let sm = filt(&x, 3, 2, 0, delta, SavgolEdge::Interp);
            let df = filt(&x, 3, 2, 1, delta, SavgolEdge::Interp);
            let d3 = filt(&x, 3, 2, 3, delta, SavgolEdge::Interp);
            for i in 0..n {
                assert!((sm[i] - x[i]).abs() < 1e-11, "n {n} i {i}");
                assert!((df[i] - d1[i]).abs() < 1e-10, "n {n} i {i}: {} vs {}", df[i], d1[i]);
                assert!(d3[i].abs() < 1e-8);
            }
            // Interior of the other edge modes is exact too.
            for edge in [SavgolEdge::Mirror, SavgolEdge::Nearest, SavgolEdge::Wrap, SavgolEdge::Constant(9.0)] {
                let y = filt(&x, 3, 2, 0, delta, edge);
                for i in 3..n - 3 {
                    assert!((y[i] - x[i]).abs() < 1e-11);
                }
            }
        }
        // n == window: the whole signal is one window.
        let x: Vec<f64> = (0..7).map(|i| (i * i) as f64).collect();
        let y = filt(&x, 3, 2, 0, 1.0, SavgolEdge::Interp);
        for i in 0..7 {
            assert!((y[i] - x[i]).abs() < 1e-12);
        }
    }

    #[test]
    fn savgol_filter_policies_lanes_and_nan_reach() {
        let n = 60;
        let mut r = Lcg(2);
        let lanes: Vec<Vec<f64>> = (0..4).map(|_| (0..n).map(|_| r.next()).collect()).collect();
        let xs: Vec<V4> = (0..n).map(|t| V4::from_slice(&[lanes[0][t], lanes[1][t], lanes[2][t], lanes[3][t]])).collect();
        let mut out = vec![V4::ZERO; n];
        let mut out_best = vec![V4::ZERO; n];
        savgol_filter(&xs, &mut out, 5, 3, 0, 1.0, SavgolEdge::Interp);
        savgol_filter_p::<V4, BestDsp>(&xs, &mut out_best, 5, 3, 0, 1.0, SavgolEdge::Interp);
        for l in 0..4 {
            let want = filt(&lanes[l], 5, 3, 0, 1.0, SavgolEdge::Interp);
            for t in 0..n {
                assert!((out[t].extractv(l) - want[t]).abs() < 1e-13);
                assert!((out_best[t].extractv(l) - want[t]).abs() < 1e-12);
            }
        }
        // NaN in lane 1 at sample 30: other lanes untouched, lane 1 is NaN exactly within m.
        let mut xn = xs.clone();
        xn[30] = V4::from_slice(&[lanes[0][30], f64::NAN, lanes[2][30], lanes[3][30]]);
        for best in [false, true] {
            if best {
                savgol_filter_p::<V4, BestDsp>(&xn, &mut out, 5, 3, 0, 1.0, SavgolEdge::Mirror);
            } else {
                savgol_filter(&xn, &mut out, 5, 3, 0, 1.0, SavgolEdge::Mirror);
            }
            for t in 0..n {
                for l in [0usize, 2, 3] {
                    assert!(out[t].extractv(l).is_finite(), "best {best}: lane {l} t {t}");
                }
                assert_eq!(out[t].extractv(1).is_nan(), (25..=35).contains(&t), "best {best} t {t}");
            }
        }
    }

    #[test]
    #[should_panic(expected = "interp edges need a whole window")]
    fn savgol_interp_needs_whole_window() {
        let _ = filt(&[0.0; 6], 3, 2, 0, 1.0, SavgolEdge::Interp);
    }

    #[test]
    #[should_panic(expected = "same nonzero length")]
    fn savgol_empty_panics() {
        let _ = filt(&[], 1, 0, 0, 1.0, SavgolEdge::Nearest);
    }

    #[test]
    #[should_panic(expected = "same nonzero length")]
    fn savgol_length_mismatch_panics() {
        let x = [S::splat(1.0); 9];
        let mut o = [S::ZERO; 8];
        savgol_filter(&x, &mut o, 1, 0, 0, 1.0, SavgolEdge::Nearest);
    }
}

// ---------------------------------------------------------------------------------------
// quantize
// ---------------------------------------------------------------------------------------
mod quantize {
    use super::*;
    use thermite_dsp::node::Node;
    use thermite_dsp::quantize::{NoiseShaper, Tpdf, quantize, sigma_delta_ntf};
    use thermite_dsp::random::Rng;

    type Q<const K: usize> = NoiseShaper<S, K, Rng<S>>;

    #[test]
    fn quantize_ties_to_even_and_specials() {
        let q = |x: f64, s: f64| quantize(S::splat(x), S::splat(s)).extract::<0>();
        for (x, want) in [(0.5, 0.0), (1.5, 2.0), (2.5, 2.0), (3.5, 4.0), (-0.5, 0.0), (-1.5, -2.0), (-2.5, -2.0), (0.49999999999999994, 0.0)] {
            assert_eq!(q(x, 1.0), want, "x {x}");
        }
        // Step 0.25 (dyadic: exact ties): 0.125 -> 0, 0.375 -> 0.5, 0.625 -> 0.5.
        assert_eq!(q(0.125, 0.25), 0.0);
        assert_eq!(q(0.375, 0.25), 0.5);
        assert_eq!(q(0.625, 0.5 * 0.5), 0.75 * 0.0 + 0.5);
        assert!(q(f64::NAN, 1.0).is_nan());
        assert_eq!(q(f64::INFINITY, 1.0), f64::INFINITY);
        assert_eq!(q(f64::NEG_INFINITY, 0.1), f64::NEG_INFINITY);
        assert_eq!(q(-0.0, 1.0), 0.0);
        assert_eq!(q(1.0, 1e308), 0.0);
        // Idempotent for steps that are not dyadic: y = fl(k s), fl(y / s) is within 2 eps
        // k of k, and rounds back to k while k eps < 1/2.
        let mut r = Lcg(4);
        for s in [0.1f64, 1.0 / 3.0, 0.7, 1e-3] {
            for _ in 0..2000 {
                let x = (r.next() - 0.5) * 2e6;
                let y = q(x, s);
                assert_eq!(q(y, s), y, "step {s}");
                assert!((y - x).abs() <= s * 0.5 + 4.0 * f64::EPSILON * x.abs(), "error above half a step");
            }
        }
        // f32 and lanes.
        assert_eq!(quantize(Vector::<f32>::splat(2.5), Vector::<f32>::splat(1.0)).extract::<0>(), 2.0);
        let v = quantize(V4::from_slice(&[0.5, 1.5, f64::NAN, -2.5]), V4::splat(1.0));
        assert_eq!((v.extractv(0), v.extractv(1), v.extractv(3)), (0.0, 2.0, -2.0));
        assert!(v.extractv(2).is_nan());
    }

    // Regression: quantize overflows for x / step beyond the float range: a value that is already
    // a multiple of the step (any large float is) comes back as infinity.
    #[test]
    fn quantize_large_ratio_returns_x() {
        let y = quantize(S::splat(1e300), S::splat(1e-10)).extract::<0>();
        assert_eq!(y, 1e300);
        let y = quantize(Vector::<f32>::splat(1e30), Vector::<f32>::splat(1e-10)).extract::<0>();
        assert_eq!(y, 1e30);
    }

    fn binom(n: u64, k: u64) -> u64 {
        (0..k).fold(1u128, |b, i| b * (n - i) as u128 / (i + 1) as u128) as u64
    }

    fn ntf_check<const K: usize>() {
        let c = sigma_delta_ntf::<S, K>();
        let c32 = sigma_delta_ntf::<S32, K>();
        for k in 0..K {
            let want = binom(K as u64, k as u64 + 1) as f64 * if k % 2 == 0 { -1.0 } else { 1.0 };
            assert_eq!(c[k].extract::<0>(), want, "K {K} k {k}");
            assert_eq!(c32[k].extract::<0>() as f64, want, "f32 K {K} k {k}");
        }
        // (1 - z^-1)^K evaluated at z = 1 is 0: 1 + sum c = 0.
        let s: f64 = 1.0 + (0..K).map(|k| c[k].extract::<0>()).sum::<f64>();
        assert_eq!(s, if K == 0 { 1.0 } else { 0.0 });
    }

    #[test]
    fn sigma_delta_ntf_is_the_binomial_expansion() {
        ntf_check::<0>();
        ntf_check::<1>();
        ntf_check::<2>();
        ntf_check::<3>();
        ntf_check::<4>();
        ntf_check::<5>();
        ntf_check::<8>();
        ntf_check::<12>();
        ntf_check::<16>();
        assert_eq!(sigma_delta_ntf::<S, 2>().map(|v| v.extract::<0>()), [-2.0, 1.0]);
    }

    fn shaper_identity<const K: usize>(step: f64, max_in: f64) {
        // y_n = x_n + sum c_k e_{n-k} + e_n with |e_n| <= step / 2: rebuild e_n from the
        // outputs and check the bound and that the outputs lie on the grid.
        let c = sigma_delta_ntf::<S, K>();
        let mut q = Q::<K>::new(S::splat(step), c, None);
        let mut r = Lcg(K as u64 + 100);
        let mut e = [0.0f64; 16];
        for n in 0..5000 {
            let x = ((r.next() * 8192.0).floor() - 4096.0) / 4096.0 * max_in;
            let y = q.tick(S::splat(x)).extract::<0>();
            let v: f64 = x + (0..K).map(|k| c[k].extract::<0>() * e[k]).sum::<f64>();
            let en = y - v;
            assert!(en.abs() <= step / 2.0 * (1.0 + 1e-9) + 1e-12, "K {K} n {n}: e {en}");
            let g = y / step;
            assert!((g - g.round()).abs() < 1e-9, "off grid: {y}");
            for k in (1..K).rev() {
                e[k] = e[k - 1];
            }
            if K > 0 {
                e[0] = en;
            }
        }
    }

    #[test]
    fn noise_shaper_error_feedback_identity() {
        for step in [1.0 / 64.0, 0.125, 4.0] {
            shaper_identity::<0>(step, 2.0 * step.max(1.0));
            shaper_identity::<1>(step, 2.0 * step.max(1.0));
            shaper_identity::<2>(step, 2.0 * step.max(1.0));
            shaper_identity::<4>(step, 2.0 * step.max(1.0));
        }
    }

    #[test]
    fn noise_shaper_k0_without_dither_is_quantize() {
        let step = 0.1;
        let mut q = Q::<0>::new(S::splat(step), [], None);
        let mut r = Lcg(6);
        for _ in 0..3000 {
            let x = (r.next() - 0.5) * 20.0;
            let want = quantize(S::splat(x), S::splat(step)).extract::<0>();
            let got = q.tick(S::splat(x)).extract::<0>();
            // Default tier multiplies by the cached reciprocal: a value within one rounding
            // of a tie may land one level over.
            assert!(got == want || (got - want).abs() <= step * (1.0 + 1e-9), "{got} vs {want}");
        }
    }

    #[test]
    fn noise_shaper_limit_and_one_bit_doc() {
        let mut q = Q::<1>::new(S::splat(0.5), [S::splat(-1.0)], None).with_limit(S::splat(1.0));
        let mut r = Lcg(7);
        for _ in 0..2000 {
            let y = q.tick(S::splat((r.next() - 0.5) * 100.0)).extract::<0>();
            assert!(y.abs() <= 1.0, "{y}");
        }
        // Overload feeds back: after a huge input the error state is large, so a following
        // small input is still driven to the rail by the NTF (error includes overload).
        let mut q = Q::<1>::new(S::splat(1.0), [S::splat(-1.0)], None).with_limit(S::splat(1.0));
        assert_eq!(q.tick(S::splat(100.0)).extract::<0>(), 1.0);
        // v = 0.1 - (1 - 100) = 99.1: saturates again.
        assert_eq!(q.tick(S::splat(0.1)).extract::<0>(), 1.0);
    }

    // Regression: the with_limit docs called step = 2 max a one-bit quantizer, but round(v /
    // 2 max) is 0 for |v| < max, so the output has three levels {-max, 0, +max}. Step = max
    // is the documented 3-level mid-tread quantizer.
    #[test]
    fn noise_shaper_one_bit_as_documented() {
        // step = max = 1: round(x) clamped to [-1, 1], ties to even (0.5 -> 0).
        let mut q = Q::<0>::new(S::splat(1.0), [], None).with_limit(S::splat(1.0));
        for (x, want) in [(0.3, 0.0), (-0.3, 0.0), (0.9, 1.0), (-0.9, -1.0), (0.5, 0.0), (7.0, 1.0), (-7.0, -1.0)] {
            let y = q.tick(S::splat(x)).extract::<0>();
            assert_eq!(y, want, "three-level output for {x}");
        }
        // step = 2 max: |x| < max rounds to 0, never +-max.
        let mut q = Q::<0>::new(S::splat(2.0), [], None).with_limit(S::splat(1.0));
        for x in [0.3, -0.3, 0.9, -0.01] {
            assert_eq!(q.tick(S::splat(x)).extract::<0>(), 0.0, "step 2 max, input {x}");
        }
    }

    #[test]
    fn noise_shaper_lanes_independent_nan_and_reset() {
        let step = 1.0 / 16.0;
        let c = sigma_delta_ntf::<V4, 2>();
        let mut a = NoiseShaper::<V4, 2, Rng<V4>>::new(V4::splat(step), c, None);
        let mut ones: Vec<Q<2>> = (0..4).map(|_| Q::<2>::new(S::splat(step), sigma_delta_ntf::<S, 2>(), None)).collect();
        let mut r = Lcg(21);
        for n in 0..400 {
            let row: [f64; 4] = [0, 1, 2, 3].map(|_| r.next() * 2.0 - 1.0);
            let mut feed = row;
            if n == 50 {
                feed[1] = f64::NAN;
            }
            if n == 70 {
                feed[2] = f64::INFINITY;
            }
            let y = a.tick(V4::from_slice(&feed));
            for l in 0..4 {
                let w = ones[l].tick(S::splat(feed[l])).extract::<0>();
                let g = y.extractv(l);
                assert!(same_bits_or_nan(g, w), "n {n} lane {l}: {g} vs {w}");
                if (l == 0 || l == 3) && !g.is_finite() {
                    panic!("lane {l} poisoned at {n}");
                }
            }
        }
        // reset() clears the feedback state: a NaN lane works again afterwards, and the
        // output equals a fresh shaper's.
        a.reset();
        let mut fresh = NoiseShaper::<V4, 2, Rng<V4>>::new(V4::splat(step), c, None);
        for n in 0..50 {
            let row = V4::from_slice(&[0.01 * n as f64, -0.3, 0.2, 0.7]);
            let (g, w) = (a.tick(row), fresh.tick(row));
            for l in 0..4 {
                assert_eq!(g.extractv(l), w.extractv(l), "after reset, n {n}");
            }
        }
    }

    fn same_bits_or_nan(a: f64, b: f64) -> bool {
        (a.is_nan() && b.is_nan()) || a == b
    }

    #[test]
    fn dither_is_bounded_by_the_step_and_seeded_per_lane() {
        let step = 0.25;
        let mut t = Tpdf::<S, Rng<S>>::seeded(S::splat(step), 5);
        let mut lo = 0.0f64;
        let mut hi = 0.0f64;
        for _ in 0..100_000 {
            let d = t.sample().extract::<0>();
            lo = lo.min(d);
            hi = hi.max(d);
        }
        assert!(lo >= -step && hi <= step, "{lo} {hi}");
        assert!(lo < -0.9 * step && hi > 0.9 * step, "triangular support should be nearly reached");
        // Lane i of a wide dither equals a 1-lane dither seeded seed + i.
        let mut wide = Tpdf::<V4, Rng<V4>>::seeded(V4::splat(step), 100);
        let mut one: Vec<Tpdf<S>> = (0..4).map(|l| Tpdf::<S, Rng<S>>::seeded(S::splat(step), 100 + l)).collect();
        for _ in 0..200 {
            let w = wide.sample();
            for l in 0..4 {
                assert_eq!(w.extractv(l), one[l].sample().extract::<0>());
            }
        }
        // Zero step: no dither.
        let mut z = Tpdf::<S, Rng<S>>::seeded(S::splat(0.0), 1);
        assert_eq!(z.sample().extract::<0>(), 0.0);
    }

    #[test]
    fn noise_shaper_f32_identity() {
        type Q32 = NoiseShaper<S32, 2, Rng<S32>>;
        let step = 1.0f32 / 64.0;
        let c = sigma_delta_ntf::<S32, 2>();
        let mut q = Q32::new(S32::splat(step), c, None);
        let mut r = Lcg(33);
        let mut e = [0.0f64; 2];
        for n in 0..5000 {
            let x = ((r.next() * 2048.0).floor() - 1024.0) as f32 / 1024.0;
            let y = q.tick(S32::splat(x)).extract::<0>();
            let v = x as f64 - 2.0 * e[0] + e[1];
            let en = y as f64 - v;
            assert!(en.abs() <= step as f64 / 2.0 + 1e-9, "n {n}: {en}");
            e = [en, e[0]];
        }
    }
}

mod overflow {
    use super::*;
    use thermite_dsp::smoothing::MovingStats;

    // Regression: MovingStats::rms squares the mean, so |x| > 1.3e154 gives infinity and |x| < 1e-154 gives 0 for a window
    // whose true RMS is finite.
    #[test]
    fn moving_stats_rms_of_large_values() {
        let mut m = MovingStats::<S>::new(1);
        m.push(S::splat(1e200));
        assert_eq!(m.rms().extract::<0>(), 1e200);
        let mut m = MovingStats::<S>::new(1);
        m.push(S::splat(5e-300));
        assert_eq!(m.rms().extract::<0>(), 5e-300, "underflow");
    }
}
