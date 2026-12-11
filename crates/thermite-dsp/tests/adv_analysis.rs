//! Adversarial tests: spectral analysis (Goertzel, sliding DFT, Welch family, STFT).
#![cfg(feature = "realfft")]
#![allow(clippy::excessive_precision, clippy::needless_range_loop, dropping_copy_types)]

use thermite::prelude::*;
use thermite_dsp::analysis::{
    Average, Detrend, Goertzel, Scaling, Segments, SlidingDft, check_cola, check_nola, coherence, csd, istft,
    periodogram, spectrogram, stft, welch,
};
use thermite_dsp::conv::RealFft;
use thermite_dsp::window::{Window, fill};

type S = Vector<f64>;
type V4 = thermite::backend::scalar::f64x4;
type F8 = thermite::backend::scalar::f32x8;
const PI: f64 = std::f64::consts::PI;

fn hann(n: usize) -> Vec<f64> {
    let mut w = vec![0.0; n];
    fill::<S>(Window::Hann, &mut w, true);
    w
}

/// Deterministic test signal with no special structure.
fn sig(n: usize, a: usize) -> Vec<f64> {
    (0..n).map(|i| ((i * a + 3) % 17) as f64 / 17.0 - 0.5 + 0.3 * (0.37 * i as f64).sin()).collect()
}

/// Direct DFT at a dyadic frequency (phase f n reduced exactly by `rem_euclid`).
fn direct(x: &[f64], f: f64) -> (f64, f64) {
    let (mut re, mut im) = (0.0, 0.0);
    for (n, &v) in x.iter().enumerate() {
        let ph = (f * n as f64).rem_euclid(1.0);
        re += v * (2.0 * PI * ph).cos();
        im -= v * (2.0 * PI * ph).sin();
    }
    (re, im)
}

// ---------------------------------------------------------------- Goertzel

#[test]
fn goertzel_dc_and_nyquist_are_exact_sums() {
    // f = 0: X = sum x. f = 1/2: X = sum (-1)^n x. Small integers: every step is exact.
    let x: Vec<f64> = (0..101).map(|i| ((i * 7) % 11) as f64 - 5.0).collect();
    let mut g = Goertzel::<V4>::new(V4::from_slice(&[0.0, 0.5, -0.5, 1.0]));
    g.process(&x);
    let (re, im) = g.dft();
    let dc: f64 = x.iter().sum();
    let alt: f64 = x.iter().enumerate().map(|(i, v)| if i % 2 == 0 { *v } else { -*v }).sum();
    assert_eq!(re.extractv(0), dc);
    assert_eq!(re.extractv(1), alt);
    assert_eq!(re.extractv(2), alt);
    assert_eq!(re.extractv(3), dc);
    for l in 0..4 {
        assert!(im.extractv(l).abs() < 1e-9, "lane {l} imag {}", im.extractv(l));
    }
    let p = g.power();
    assert!((p.extractv(0) - dc * dc).abs() < 1e-6);
    assert!((p.extractv(1) - alt * alt).abs() < 1e-6);
}

#[test]
fn goertzel_quarter_rate_is_exact_alternating_sum() {
    // f = 1/4: X = sum x_n (-i)^n = (x0 - x2 + x4 ...) - i (x1 - x3 + ...).
    let x: Vec<f64> = (0..37).map(|i| ((i * 5) % 13) as f64 - 6.0).collect();
    let mut g = Goertzel::<S>::new(S::splat(0.25));
    g.process(&x);
    let (re, im) = g.dft();
    let (mut r, mut i) = (0.0, 0.0);
    for (n, &v) in x.iter().enumerate() {
        match n % 4 {
            0 => r += v,
            1 => i -= v,
            2 => r -= v,
            _ => i += v,
        }
    }
    assert!((re.extractv(0) - r).abs() < 1e-9 && (im.extractv(0) - i).abs() < 1e-9);
}

#[test]
fn goertzel_frequency_is_periodic_and_conjugate_symmetric() {
    // X(f + 1) = X(f) and X(-f) = conj X(f). Frequencies far outside [0, 1/2] go through
    // sincos_pi's reduction. Dyadic f so the references are exact.
    let x = sig(200, 3);
    let f = 0.1875;
    let run = |f: f64| {
        let mut g = Goertzel::<S>::new(S::splat(f));
        g.process(&x);
        let (r, i) = g.dft();
        (r.extractv(0), i.extractv(0))
    };
    let (r0, i0) = run(f);
    let (dr, di) = direct(&x, f);
    // Goertzel error ~ n eps sum|x| / sin(2 pi f), generous 1e-11.
    assert!((r0 - dr).abs() < 1e-11 && (i0 - di).abs() < 1e-11);
    for shift in [1.0, -3.0, 1024.0, -4096.0] {
        let (r, i) = run(f + shift);
        assert!((r - r0).abs() < 1e-8 && (i - i0).abs() < 1e-8, "shift {shift}: {r} {i} vs {r0} {i0}");
    }
    let (r, i) = run(-f);
    assert!((r - r0).abs() < 1e-11 && (i + i0).abs() < 1e-11);
}

#[test]
fn goertzel_block_split_empty_blocks_and_reset() {
    let x = sig(300, 5);
    let freqs = [0.0625, 0.1875, 0.3125, 0.4375];
    let mut whole = Goertzel::<V4>::new(V4::from_slice(&freqs));
    whole.process(&x);
    let mut split = Goertzel::<V4>::new(V4::from_slice(&freqs));
    assert!(split.is_empty());
    split.process(&[]);
    split.process(&x[..1]);
    split.process(&[]);
    split.process(&x[1..299]);
    split.process(&x[299..]);
    split.process(&[]);
    assert_eq!(split.len(), 300);
    let (a, b) = (whole.dft(), split.dft());
    // The recurrence is the same operation sequence: identical bits.
    for l in 0..4 {
        assert_eq!(a.0.extractv(l), b.0.extractv(l));
        assert_eq!(a.1.extractv(l), b.1.extractv(l));
    }
    // Reset and rerun gives the same again.
    split.reset();
    assert!(split.is_empty());
    let z = split.dft();
    assert_eq!(z.0.extractv(0), 0.0);
    assert_eq!(split.power().extractv(2), 0.0);
    split.process(&x);
    assert_eq!(split.dft().0.extractv(3), a.0.extractv(3));
}

#[test]
fn goertzel_empty_and_single_sample() {
    let g = Goertzel::<V4>::new(V4::from_slice(&[0.1, 0.2, 0.3, 0.4]));
    let (r, i) = g.dft();
    for l in 0..4 {
        assert_eq!((r.extractv(l), i.extractv(l)), (0.0, 0.0));
    }
    let mut g = Goertzel::<V4>::new(V4::from_slice(&[0.1, 0.2, 0.3, 0.4]));
    g.process(&[2.5]);
    let (r, i) = g.dft();
    for l in 0..4 {
        // X(f) of one sample is the sample at every frequency.
        assert!((r.extractv(l) - 2.5).abs() < 1e-15 && i.extractv(l).abs() < 1e-15);
    }
    assert!((g.power().extractv(1) - 6.25).abs() < 1e-14);
}

#[test]
fn goertzel_lanes_are_independent_of_a_nan_frequency() {
    let x = sig(128, 3);
    let freqs = [0.125, f64::NAN, 0.25, f64::INFINITY];
    let mut g = Goertzel::<V4>::new(V4::from_slice(&freqs));
    g.process(&x);
    let (r, i) = g.dft();
    let p = g.power();
    assert!(r.extractv(1).is_nan() && r.extractv(3).is_nan());
    for (l, f) in [(0usize, 0.125), (2, 0.25)] {
        let (wr, wi) = direct(&x, f);
        assert!((r.extractv(l) - wr).abs() < 1e-11 && (i.extractv(l) - wi).abs() < 1e-11, "lane {l}");
        assert!(p.extractv(l).is_finite());
    }
}

#[test]
fn goertzel_nan_sample_poisons_then_reset_recovers() {
    let mut g = Goertzel::<V4>::new(V4::from_slice(&[0.1, 0.2, 0.3, 0.4]));
    g.process(&[1.0, f64::NAN, 2.0]);
    for l in 0..4 {
        assert!(g.dft().0.extractv(l).is_nan());
    }
    g.reset();
    g.process(&[1.0, 2.0]);
    assert!(g.dft().0.extractv(0).is_finite());
}

#[test]
fn goertzel_f32_and_large_blocks() {
    // f32 lanes; n large enough that n as f32 is inexact (> 2^24 is too slow, so use 2^20).
    let n = 1 << 20;
    let x: Vec<f32> = (0..n).map(|i| if i % 4 == 0 { 1.0 } else { 0.0 }).collect();
    // Pulse train period 4: X(1/4) = n/4 exactly (every pulse has phase 0).
    let mut g = Goertzel::<F8>::new(F8::splat(0.25));
    g.process(&x);
    let (r, _i) = g.dft();
    let want = (n / 4) as f32;
    // Phase factor e^{-i w (N-1)} with N-1 = 2^20 - 1 odd: 2 f (N-1) = (N-1)/2, rotated by
    // -(N-1)/4 turns. The sum of pulses is real positive times that rotation. Check the
    // magnitude (the recurrence is the stable direction here), f32 rounding 1e-3 relative.
    let m = g.dft();
    let mag = m.0.extractv(0).hypot(m.1.extractv(0));
    assert!((mag - want).abs() < 1e-3 * want, "{mag} vs {want}");
    for l in 0..8 {
        assert_eq!(r.extractv(l), r.extractv(0));
    }
}

// ----------------------------------------------------------------- SlidingDft

#[test]
#[should_panic]
fn sliding_dft_zero_length_panics() {
    let _ = SlidingDft::<V4>::new(0, &[0, 0, 0, 0]);
}

#[test]
#[should_panic]
fn sliding_dft_wrong_bin_count_panics() {
    let _ = SlidingDft::<V4>::new(8, &[0, 1]);
}

#[test]
fn sliding_dft_length_one_is_identity() {
    // N = 1: the window is the last sample, and the only bin is the sample itself.
    let mut s = SlidingDft::<V4>::new(1, &[0, 5, 99, 1]);
    for &v in &[3.0, -2.0, 7.5, 0.0] {
        let (r, i) = s.tick(v);
        for l in 0..4 {
            assert!((r.extractv(l) - v).abs() < 1e-15 && i.extractv(l).abs() < 1e-15, "v {v} lane {l}");
        }
    }
    s.resync();
}

#[test]
fn sliding_dft_bins_wrap_modulo_n() {
    // bin k and k + N are the same bin.
    let n = 12;
    let x = sig(50, 5);
    let mut a = SlidingDft::<V4>::new(n, &[0, 5, 11, 7]);
    let mut b = SlidingDft::<V4>::new(n, &[n, 5 + 3 * n, 11 + n, 7]);
    for &v in &x {
        let (ra, ia) = a.tick(v);
        let (rb, ib) = b.tick(v);
        for l in 0..4 {
            assert_eq!(ra.extractv(l), rb.extractv(l));
            assert_eq!(ia.extractv(l), ib.extractv(l));
        }
    }
}

#[test]
fn sliding_dft_every_bin_and_odd_prime_length() {
    // N = 13 (prime), all bins by 4-lane groups, compared to the direct DFT of the window.
    let n = 13usize;
    let x = sig(60, 7);
    let mut banks: Vec<SlidingDft<V4>> = (0..n.div_ceil(4))
        .map(|g| {
            let bins: Vec<usize> = (0..4).map(|l| (4 * g + l).min(n - 1)).collect();
            SlidingDft::<V4>::new(n, &bins)
        })
        .collect();
    let mut worst = 0.0f64;
    for t in 0..x.len() {
        let w: Vec<f64> = (0..n).map(|m| if t + 1 + m >= n { x[t + 1 + m - n] } else { 0.0 }).collect();
        for (g, bank) in banks.iter_mut().enumerate() {
            let (r, i) = bank.tick(x[t]);
            for l in 0..4 {
                let k = (4 * g + l).min(n - 1);
                let (wr, wi) = direct(&w, k as f64 / n as f64);
                // direct() uses a non-dyadic f: phase error ~ n * eps, which the tolerance covers.
                worst = worst.max((r.extractv(l) - wr).hypot(i.extractv(l) - wi));
            }
        }
    }
    assert!(worst < 1e-12, "{worst}");
}

#[test]
fn sliding_dft_nan_sample_cleared_by_resync_once_it_leaves() {
    // A NaN fed in poisons the accumulator. Once the NaN has left the N-sample window,
    // resync recomputes from the window and must be finite again.
    let n = 8;
    let mut s = SlidingDft::<V4>::new(n, &[0, 1, 2, 3]);
    let x = sig(40, 3);
    for &v in &x[..10] {
        s.tick(v);
    }
    s.tick(f64::NAN);
    for &v in &x[10..11 + n] {
        s.tick(v);
    }
    s.resync();
    let (r, i) = s.tick(0.5);
    for l in 0..4 {
        assert!(r.extractv(l).is_finite() && i.extractv(l).is_finite(), "lane {l}");
    }
}

#[test]
fn sliding_dft_long_run_with_large_dynamic_range_resyncs() {
    // Huge burst then small signal: after the burst leaves the window and resync runs,
    // the bins match the direct DFT of the small samples.
    let n = 32;
    let mut s = SlidingDft::<V4>::new(n, &[1, 2, 3, 4]);
    for _ in 0..n {
        s.tick(1e12);
    }
    let small: Vec<f64> = (0..n).map(|i| 0.01 * ((i * 5) % 7) as f64).collect();
    let mut last = (V4::ZERO, V4::ZERO);
    for &v in &small {
        last = s.tick(v);
    }
    s.resync();
    let after = s.tick(small[0]);
    let _ = (last, after);
    // Window now: small[1..], small[0]. After resync the error is that of a fresh sum.
    let mut w: Vec<f64> = small[1..].to_vec();
    w.push(small[0]);
    for l in 0..4 {
        let (wr, wi) = direct(&w, (l + 1) as f64 / n as f64);
        assert!((after.0.extractv(l) - wr).abs() < 1e-12 && (after.1.extractv(l) - wi).abs() < 1e-12, "lane {l}");
    }
}

#[test]
fn sliding_dft_f32_lanes() {
    let n = 16;
    let mut s = SlidingDft::<F8>::new(n, &[0, 1, 2, 3, 4, 5, 6, 15]);
    let x: Vec<f32> = (0..64).map(|i| ((i * 5) % 9) as f32 - 4.0).collect();
    let mut last = (F8::ZERO, F8::ZERO);
    for &v in &x {
        last = s.tick(v);
    }
    let w: Vec<f64> = x[48..].iter().map(|&v| v as f64).collect();
    for (l, k) in [0usize, 1, 2, 3, 4, 5, 6, 15].into_iter().enumerate() {
        let (wr, wi) = direct(&w, k as f64 / n as f64);
        assert!((last.0.extractv(l) as f64 - wr).abs() < 1e-3 && (last.1.extractv(l) as f64 - wi).abs() < 1e-3, "bin {k}");
    }
}

// -------------------------------------------------------------- Welch family

#[test]
fn segments_count_boundaries() {
    let w = vec![1.0f64; 8];
    for hop in [1usize, 3, 8, 20] {
        let seg = Segments { window: &w, hop, detrend: Detrend::None, scaling: Scaling::Density, average: Average::Mean, sample_rate: 1.0 };
        assert_eq!(seg.count(0), 0);
        assert_eq!(seg.count(7), 0);
        assert_eq!(seg.count(8), 1);
        assert_eq!(seg.count(8 + hop - 1), 1);
        assert_eq!(seg.count(8 + hop), 2);
    }
    // welch() constructor: hop = len - len / 2, and a one-sample window still hops by 1.
    assert_eq!(Segments::welch(&w, 1.0).hop, 4);
    assert_eq!(Segments::welch(&w[..7], 1.0).hop, 4);
    assert_eq!(Segments::welch(&w[..1], 1.0).hop, 1);
}

fn plain<'a>(w: &'a [f64], hop: usize) -> Segments<'a, f64> {
    Segments { window: w, hop, detrend: Detrend::None, scaling: Scaling::Density, average: Average::Mean, sample_rate: 1.0 }
}

#[test]
fn welch_shorter_than_window_returns_zero_segments_and_clears_output() {
    let w = hann(64);
    let mut fft = RealFft::<f64>::new(64);
    let mut re = vec![9.0; 33];
    let mut im = vec![9.0; 33];
    let x = sig(63, 3);
    assert_eq!(csd(&x, &x, &mut fft, &Segments::welch(&w, 1.0), &mut re, &mut im), 0);
    assert!(re.iter().chain(&im).all(|&v| v == 0.0));
    let mut psd = vec![9.0; 33];
    assert_eq!(welch(&[], &mut fft, &Segments::welch(&w, 1.0), &mut psd), 0);
    assert!(psd.iter().all(|&v| v == 0.0));
    let (c, s) = spectrogram(&x, &mut fft, &Segments::welch(&w, 1.0));
    assert_eq!((c, s.len()), (0, 0));
}

#[test]
fn welch_parseval_with_boxcar_odd_hop_and_zero_padding() {
    // Boxcar, no detrend, hop = len, density, fs: sum_k P_k fs/nfft (full two-sided
    // weighting by the one-sided doubling) = mean over segments of mean(x^2).
    let (len, nfft, fs) = (24usize, 32usize, 8.0);
    let x = sig(24 * 5, 5);
    let w = vec![1.0; len];
    let seg = Segments { window: &w, hop: len, detrend: Detrend::None, scaling: Scaling::Density, average: Average::Mean, sample_rate: fs };
    let mut fft = RealFft::<f64>::new(nfft);
    let mut psd = vec![0.0; nfft / 2 + 1];
    assert_eq!(welch(&x, &mut fft, &seg, &mut psd), 5);
    let total: f64 = psd.iter().sum::<f64>() * fs / nfft as f64;
    let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    // Parseval is exact, error ~ few eps.
    assert!((total - ms).abs() < 1e-13 * ms, "{total} {ms}");
}

#[test]
fn welch_psd_is_nonnegative_and_real_for_every_detrend_and_scaling() {
    let x = sig(500, 7);
    let w = hann(48);
    let mut fft = RealFft::<f64>::new(64);
    for detrend in [Detrend::None, Detrend::Constant, Detrend::Linear] {
        for scaling in [Scaling::Density, Scaling::Spectrum] {
            for average in [Average::Mean, Average::Median] {
                let seg = Segments { window: &w, hop: 17, detrend, scaling, average, sample_rate: 3.0 };
                let (mut re, mut im) = (vec![0.0; 33], vec![0.0; 33]);
                let n = csd(&x, &x, &mut fft, &seg, &mut re, &mut im);
                assert_eq!(n, seg.count(500));
                assert!(re.iter().all(|&v| v >= 0.0 && v.is_finite()), "{detrend:?} {scaling:?} {average:?}");
                assert!(im.iter().all(|&v| v == 0.0));
            }
        }
    }
}

#[test]
fn csd_same_slice_equals_copy() {
    // The x == y fast path (pointer equality) must agree with the general path.
    let x = sig(400, 3);
    let y = x.clone();
    let w = hann(32);
    let mut fft = RealFft::<f64>::new(32);
    for average in [Average::Mean, Average::Median] {
        let seg = Segments { window: &w, hop: 8, detrend: Detrend::Linear, scaling: Scaling::Density, average, sample_rate: 1.0 };
        let (mut r1, mut i1) = (vec![0.0; 17], vec![0.0; 17]);
        let (mut r2, mut i2) = (vec![0.0; 17], vec![0.0; 17]);
        csd(&x, &x, &mut fft, &seg, &mut r1, &mut i1);
        csd(&x, &y, &mut fft, &seg, &mut r2, &mut i2);
        let peak = r1.iter().fold(0.0f64, |m, v| m.max(*v));
        for k in 0..17 {
            assert!((r1[k] - r2[k]).abs() <= 1e-14 * peak, "{average:?} bin {k}");
            assert!(i2[k].abs() <= 1e-14 * peak, "{average:?} imag bin {k}: {}", i2[k]);
        }
    }
}

#[test]
fn csd_is_hermitian_in_swap_and_linear_in_scale() {
    // P_yx = conj P_xy, and scaling y by c scales P_xy by c.
    let x = sig(300, 3);
    let y = sig(300, 11);
    let w = hann(32);
    let mut fft = RealFft::<f64>::new(32);
    let seg = Segments::welch(&w, 2.0);
    let (mut a, mut b) = ((vec![0.0; 17], vec![0.0; 17]), (vec![0.0; 17], vec![0.0; 17]));
    csd(&x, &y, &mut fft, &seg, &mut a.0, &mut a.1);
    csd(&y, &x, &mut fft, &seg, &mut b.0, &mut b.1);
    let peak = a.0.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    for k in 0..17 {
        assert!((a.0[k] - b.0[k]).abs() < 1e-14 * peak && (a.1[k] + b.1[k]).abs() < 1e-14 * peak, "bin {k}");
    }
    let y3: Vec<f64> = y.iter().map(|v| 3.0 * v).collect();
    let mut c = (vec![0.0; 17], vec![0.0; 17]);
    csd(&x, &y3, &mut fft, &seg, &mut c.0, &mut c.1);
    for k in 0..17 {
        assert!((c.0[k] - 3.0 * a.0[k]).abs() < 1e-13 * peak && (c.1[k] - 3.0 * a.1[k]).abs() < 1e-13 * peak);
    }
}

#[test]
fn median_of_identical_segments_is_mean_over_bias() {
    // Three identical segments (period divides hop): median = the segment's value, bias
    // for n = 3 chi^2_2 variables is 1 + 1/3 - 1/2 = 5/6, so median result = mean * 6/5.
    // Two segments: bias = 1 (no terms). One segment: plain.
    let period = 16;
    let x: Vec<f64> = (0..period * 3).map(|i| ((i % period) as f64 * 0.7).sin() + 0.1 * ((i % period) % 3) as f64).collect();
    let w = vec![1.0; period];
    let mut fft = RealFft::<f64>::new(16);
    let mut run = |average, len: usize| {
        let seg = Segments { window: &w, hop: period, detrend: Detrend::None, scaling: Scaling::Spectrum, average, sample_rate: 1.0 };
        let mut p = vec![0.0; 9];
        let n = welch(&x[..len], &mut fft, &seg, &mut p);
        (n, p)
    };
    let (n3, mean3) = run(Average::Mean, 3 * period);
    let (_, med3) = run(Average::Median, 3 * period);
    assert_eq!(n3, 3);
    for k in 0..9 {
        assert!((med3[k] - mean3[k] * 1.2).abs() <= 1e-14 * mean3[k].abs().max(1e-30) + 1e-18, "bin {k}");
    }
    let (_, mean2) = run(Average::Mean, 2 * period);
    let (_, med2) = run(Average::Median, 2 * period);
    let (_, mean1) = run(Average::Mean, period);
    let (_, med1) = run(Average::Median, period);
    for k in 0..9 {
        assert!((med2[k] - mean2[k]).abs() <= 1e-14 * mean2[k].abs() + 1e-18);
        assert_eq!(med1[k], mean1[k]);
    }
}

#[test]
// Regression: spectrum.rs:159 median() sorts with partial_cmp().unwrap_or(Equal): NaN input panics (non-total order)
fn median_average_survives_nan_input_without_panicking() {
    // NaN makes the sort's comparison inconsistent, and the standard sort may panic on a
    // non-total order. Many segments so the sort goes through its full algorithm.
    let mut x = sig(64 * 60, 5);
    for i in (0..x.len()).step_by(97) {
        x[i] = f64::NAN;
    }
    let w = vec![1.0; 64];
    let mut fft = RealFft::<f64>::new(64);
    let seg = Segments { window: &w, hop: 32, detrend: Detrend::None, scaling: Scaling::Density, average: Average::Median, sample_rate: 1.0 };
    let mut psd = vec![0.0; 33];
    let _ = welch(&x, &mut fft, &seg, &mut psd);
    // And a mix where only some segments are NaN: the result must not be all NaN-free
    // claims. It just must return.
    let mut y = sig(64 * 60, 5);
    y[100] = f64::NAN;
    let _ = welch(&y, &mut fft, &seg, &mut psd);
}

#[test]
fn welch_degenerate_inputs() {
    let w = hann(32);
    let mut fft = RealFft::<f64>::new(32);
    let seg = Segments::welch(&w, 1.0);
    let mut psd = vec![1.0; 17];
    // All zeros: PSD exactly zero (not NaN).
    welch(&vec![0.0; 200], &mut fft, &seg, &mut psd);
    assert!(psd.iter().all(|&v| v == 0.0));
    // Constant under constant detrend: zero up to rounding of the mean.
    welch(&vec![5.0; 200], &mut fft, &seg, &mut psd);
    assert!(psd.iter().all(|&v| v < 1e-28), "{:?}", psd.iter().fold(0.0f64, |m, v| m.max(*v)));
    // Exactly linear under linear detrend.
    let lin: Vec<f64> = (0..200).map(|i| 3.0 + 0.25 * i as f64).collect();
    let seg_l = Segments { detrend: Detrend::Linear, ..seg };
    welch(&lin, &mut fft, &seg_l, &mut psd);
    // |x| ~ 50, fit residual ~ 50 eps, power ~ (50 eps)^2 * sum w^2 scaled: < 1e-20.
    assert!(psd.iter().all(|&v| v < 1e-20), "{:?}", psd.iter().fold(0.0f64, |m, v| m.max(*v)));
    // Impulse: flat spectrum within the window shape.
    let mut imp = vec![0.0; 32];
    imp[0] = 1.0;
    let boxcar = vec![1.0; 32];
    let seg_b = plain(&boxcar, 32);
    welch(&imp, &mut fft, &seg_b, &mut psd);
    // |X|^2 = 1, one-sided doubling except DC and Nyquist, density = 1 / (fs sum w^2) = 1/32.
    for k in 0..17 {
        let want = if k == 0 || k == 16 { 1.0 / 32.0 } else { 2.0 / 32.0 };
        assert!((psd[k] - want).abs() < 1e-15, "bin {k}: {}", psd[k]);
    }
    // Infinity yields NaN/inf, never a panic.
    let mut bad = sig(64, 3);
    bad[10] = f64::INFINITY;
    welch(&bad, &mut fft, &seg_b, &mut psd);
}

#[test]
fn welch_large_offset_constant_detrend_keeps_small_signal() {
    // 1e8 offset + unit tone at bin 4 of 32, constant detrend with boxcar hop = len:
    // the mean is exactly offset + tone mean = offset (tone sums to 0 over whole cycles,
    // to ~eps * 1e8 = 1e-8 here), so bin 4 must read the tone: |X|^2/(sum w^2) * 2 = 16 * 2/32... derive:
    // tone cos: |X[4]| = N/2 = 16, density = 2 * 256 / (fs * 32) with fs = 1 -> 16.
    let n = 32;
    let x: Vec<f64> = (0..n * 4).map(|i| 1e8 + (2.0 * PI * 4.0 * (i % n) as f64 / n as f64).cos()).collect();
    let w = vec![1.0; n];
    let seg = Segments { window: &w, hop: n, detrend: Detrend::Constant, scaling: Scaling::Density, average: Average::Mean, sample_rate: 1.0 };
    let mut fft = RealFft::<f64>::new(n);
    let mut psd = vec![0.0; n / 2 + 1];
    welch(&x, &mut fft, &seg, &mut psd);
    // Mean error ~ 1e8 * eps ~ 1e-8 absolute. It adds 1e-8 DC offset to the tone
    // amplitude 1: 1e-6 relative power.
    assert!((psd[4] - 16.0).abs() < 1e-5 * 16.0, "{}", psd[4]);
}

#[test]
fn welch_subnormal_and_huge_scale() {
    let w = hann(32);
    let mut fft = RealFft::<f64>::new(32);
    let seg = Segments::welch(&w, 1.0);
    let mut psd = vec![0.0; 17];
    let tiny: Vec<f64> = sig(200, 3).iter().map(|v| v * 1e-310).collect();
    welch(&tiny, &mut fft, &seg, &mut psd);
    assert!(psd.iter().all(|v| v.is_finite() && *v >= 0.0));
    // 1e150 amplitude: power 1e300 stays finite.
    let big: Vec<f64> = sig(200, 3).iter().map(|v| v * 1e150).collect();
    welch(&big, &mut fft, &seg, &mut psd);
    assert!(psd.iter().all(|v| v.is_finite()), "overflowed early: {:?}", psd.iter().find(|v| !v.is_finite()));
}

#[test]
fn welch_f32_matches_f64() {
    let x = sig(600, 7);
    let xf: Vec<f32> = x.iter().map(|&v| v as f32).collect();
    let w = hann(64);
    let wf: Vec<f32> = w.iter().map(|&v| v as f32).collect();
    let mut p64 = vec![0.0; 33];
    let mut p32 = vec![0.0f32; 33];
    welch(&x, &mut RealFft::<f64>::new(64), &Segments::welch(&w, 1.0), &mut p64);
    welch(&xf, &mut RealFft::<f32>::new(64), &Segments::welch(&wf, 1.0), &mut p32);
    let peak = p64.iter().fold(0.0f64, |m, v| m.max(*v));
    for k in 0..33 {
        // f32 FFT of 64 points + input rounding: ~ 1e-5 of the peak.
        assert!((p32[k] as f64 - p64[k]).abs() < 1e-4 * peak, "bin {k}");
    }
}

#[test]
fn coherence_identities() {
    let x = sig(800, 3);
    let y = sig(800, 11);
    let w = hann(64);
    let mut fft = RealFft::<f64>::new(64);
    let seg = Segments::welch(&w, 1.0);
    let mut c = vec![0.0; 33];
    let n = coherence(&x, &x, &mut fft, &seg, &mut c);
    assert_eq!(n, seg.count(800));
    assert!(c.iter().all(|v| (v - 1.0).abs() < 1e-12), "self coherence");
    let x7: Vec<f64> = x.iter().map(|v| -7.0 * v).collect();
    coherence(&x, &x7, &mut fft, &seg, &mut c);
    assert!(c.iter().all(|v| (v - 1.0).abs() < 1e-12), "scaled coherence");
    coherence(&x, &y, &mut fft, &seg, &mut c);
    // Cauchy-Schwarz over segments: 0 <= C <= 1 (+ rounding).
    assert!(c.iter().all(|v| *v >= 0.0 && *v <= 1.0 + 1e-12), "{c:?}");
    // One segment: exactly 1 (where powers are nonzero).
    let one = Segments { hop: 64, ..seg };
    coherence(&x[..64], &y[..64], &mut fft, &one, &mut c);
    assert!(c.iter().all(|v| (v - 1.0).abs() < 1e-10), "single segment {c:?}");
    // No power: NaN (documented).
    coherence(&vec![0.0; 128], &y[..128], &mut fft, &seg, &mut c);
    assert!(c.iter().all(|v| v.is_nan()));
}

#[test]
fn spectrogram_rows_average_to_welch_and_nan_stays_local() {
    let x = sig(512, 5);
    let w = hann(32);
    let mut fft = RealFft::<f64>::new(64);
    let seg = Segments { window: &w, hop: 11, detrend: Detrend::Constant, scaling: Scaling::Density, average: Average::Mean, sample_rate: 2.0 };
    let (count, sp) = spectrogram(&x, &mut fft, &seg);
    let mut psd = vec![0.0; 33];
    assert_eq!(welch(&x, &mut fft, &seg, &mut psd), count);
    assert_eq!(sp.len(), count * 33);
    for k in 0..33 {
        let mean = (0..count).map(|i| sp[i * 33 + k]).sum::<f64>() / count as f64;
        assert!((mean - psd[k]).abs() < 1e-13 * psd[k].abs().max(1e-3), "bin {k}");
    }
    // NaN in the first segment of disjoint segments does not reach the others.
    let mut y = sig(32 * 6, 5);
    y[3] = f64::NAN;
    let disjoint = Segments { hop: 32, ..seg };
    let (c, s2) = spectrogram(&y, &mut fft, &disjoint);
    assert_eq!(c, 6);
    assert!(s2[..33].iter().all(|v| v.is_nan()));
    assert!(s2[33..].iter().all(|v| v.is_finite()));
}

#[test]
fn welch_panics_as_documented() {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    let x = sig(200, 3);
    let w = hann(32);
    let mut fft = RealFft::<f64>::new(32);
    let seg = Segments::welch(&w, 1.0);
    let mut p = vec![0.0; 17];
    let mut q = vec![0.0; 17];
    let run = |mut f: &mut dyn FnMut()| catch_unwind(AssertUnwindSafe(&mut f)).is_err();
    assert!(run(&mut || {
        csd(&x, &x[..100], &mut fft, &seg, &mut p, &mut q);
    }), "length mismatch");
    assert!(run(&mut || {
        let s = Segments { hop: 0, ..seg };
        welch(&x, &mut fft, &s, &mut p);
    }), "hop zero");
    let long = hann(64);
    assert!(run(&mut || {
        welch(&x, &mut fft, &Segments::welch(&long, 1.0), &mut p);
    }), "window longer than fft");
    assert!(run(&mut || {
        let mut short = vec![0.0; 16];
        welch(&x, &mut fft, &seg, &mut short);
    }), "wrong output size");
    assert!(run(&mut || {
        let s = Segments { window: &[], ..seg };
        welch(&x, &mut fft, &s, &mut p);
    }), "empty window");
    assert!(run(&mut || {
        periodogram(&x, &mut fft, &w, Detrend::None, Scaling::Density, 1.0, &mut p);
    }), "periodogram window length");
    assert!(run(&mut || {
        stft(&x, &mut fft, &w, 0);
    }), "stft hop zero");
    assert!(run(&mut || {
        stft(&x, &mut fft, &[], 4);
    }), "stft empty window");
    assert!(run(&mut || {
        istft(&[], &[], &mut fft, &w, 8, 100);
    }), "istft frames mismatch");
    assert!(run(&mut || {
        check_cola(&w, 0, 1e-9);
    }), "cola hop zero");
    assert!(run(&mut || {
        check_nola(&w, 0, 1e-9);
    }), "nola hop zero");
    assert!(run(&mut || {
        spectrogram(&x, &mut fft, &Segments::welch(&long, 1.0));
    }), "spectrogram window longer");
}

// ------------------------------------------------------------------ STFT

#[test]
fn stft_istft_roundtrip_many_shapes() {
    // (n, window length, nfft, hop): includes tiny n, n < window, hop = 1, hop = len,
    // zero padding, window not dividing hop.
    let cases = [
        (0usize, 8usize, 8usize, 4usize),
        (1, 8, 8, 4),
        (2, 8, 16, 4),
        (7, 8, 8, 4),
        (8, 8, 8, 8),
        (100, 16, 16, 1),
        (100, 16, 32, 8),
        (101, 15, 16, 5),
        (333, 64, 64, 16),
        (333, 64, 128, 21),
        (50, 1, 2, 1),
        (50, 2, 2, 1),
    ];
    for (n, len, nfft, hop) in cases {
        let x = sig(n, 5);
        // Window satisfying NOLA for any hop <= len: hann + 0.5 floor (nonzero everywhere).
        let w: Vec<f64> = (0..len).map(|i| 0.5 + 0.5 * (2.0 * PI * (i as f64 + 0.5) / len as f64).sin().abs()).collect();
        assert!(hop > len || check_nola(&w, hop.min(len), 1e-6), "case {:?}", (n, len, nfft, hop));
        let mut fft = RealFft::<f64>::new(nfft);
        let (frames, re, im) = stft(&x, &mut fft, &w, hop);
        assert_eq!(frames, (n + len - 1).div_ceil(hop));
        assert_eq!(re.len(), frames * (nfft / 2 + 1));
        let y = istft(&re, &im, &mut fft, &w, hop, n);
        assert_eq!(y.len(), n);
        for i in 0..n {
            assert!((y[i] - x[i]).abs() < 1e-13, "case {:?} sample {i}: {} vs {}", (n, len, nfft, hop), y[i], x[i]);
        }
    }
}

#[test]
fn stft_hop_larger_than_window_leaves_gaps_zero_not_nan() {
    // hop > len: samples no window covers have norm 0. istft leaves 0 (documented only
    // for NOLA windows) and must not emit NaN.
    let n = 40;
    let x = sig(n, 3);
    let w = vec![1.0; 4];
    let mut fft = RealFft::<f64>::new(8);
    let (_, re, im) = stft(&x, &mut fft, &w, 10);
    let y = istft(&re, &im, &mut fft, &w, 10, n);
    assert!(y.iter().all(|v| v.is_finite()));
    // Covered samples (start = 10 i - 3 .. 10 i) are exact. Positions 10 i + 1 .. 10 i + 6
    // mod 10 are uncovered.
    let mut covered = 0;
    for i in 0..n {
        let c = (0..=n / 10 + 1).any(|f| {
            let s = (f * 10) as isize - 3;
            (i as isize) >= s && (i as isize) < s + 4
        });
        if c {
            covered += 1;
            assert!((y[i] - x[i]).abs() < 1e-13, "covered sample {i}");
        } else {
            assert_eq!(y[i], 0.0, "uncovered sample {i}");
        }
    }
    assert!(covered > 0 && covered < n);
}

#[test]
fn stft_is_time_invariant_by_whole_hops_and_linear() {
    let n = 90;
    let (len, hop, nfft) = (16usize, 4usize, 32usize);
    let x = sig(n, 5);
    let y = sig(n, 11);
    let w = hann(len);
    let mut fft = RealFft::<f64>::new(nfft);
    let bins = nfft / 2 + 1;
    let (f0, r0, i0) = stft(&x, &mut fft, &w, hop);
    let mut xs = vec![0.0; hop];
    xs.extend_from_slice(&x);
    let (f1, r1, i1) = stft(&xs, &mut fft, &w, hop);
    assert_eq!(f1, f0 + 1);
    // Frame i + 1 of the shifted signal is frame i of the original: same arithmetic, same bits.
    assert_eq!(&r1[bins..], &r0[..]);
    assert_eq!(&i1[bins..], &i0[..]);
    // The extra first frame sees only zeros of the shifted signal's start + nothing of x? It ends at sample 0 (zero).
    assert!(r1[..bins].iter().all(|v| *v == 0.0));
    // Linearity: stft(2x - 3y) = 2 stft(x) - 3 stft(y).
    let z: Vec<f64> = x.iter().zip(&y).map(|(a, b)| 2.0 * a - 3.0 * b).collect();
    let (_, rz, iz) = stft(&z, &mut fft, &w, hop);
    let (_, ry, iy) = stft(&y, &mut fft, &w, hop);
    for k in 0..rz.len() {
        assert!((rz[k] - (2.0 * r0[k] - 3.0 * ry[k])).abs() < 1e-12 && (iz[k] - (2.0 * i0[k] - 3.0 * iy[k])).abs() < 1e-12);
    }
}

#[test]
fn stft_nan_confined_to_frames_covering_it() {
    let n = 64;
    let (len, hop, nfft) = (8usize, 8usize, 8usize);
    let mut x = sig(n, 5);
    x[20] = f64::NAN;
    let w = vec![1.0; len];
    let mut fft = RealFft::<f64>::new(nfft);
    let (frames, re, _) = stft(&x, &mut fft, &w, hop);
    let bins = 5;
    for f in 0..frames {
        let start = (f * hop) as isize - (len as isize - 1);
        let covers = start <= 20 && 20 < start + len as isize;
        let nan = re[f * bins..][..bins].iter().any(|v| v.is_nan());
        assert_eq!(nan, covers, "frame {f}");
    }
}

#[test]
fn stft_istft_f32() {
    let n = 200;
    let x: Vec<f32> = sig(n, 5).iter().map(|&v| v as f32).collect();
    let w: Vec<f32> = (0..32).map(|i| 0.5 + 0.5 * (2.0 * PI * (i as f64 + 0.5) / 32.0).sin().abs() as f32 as f64).map(|v| v as f32).collect();
    let mut fft = RealFft::<f32>::new(32);
    let (_, re, im) = stft(&x, &mut fft, &w, 8);
    let y = istft(&re, &im, &mut fft, &w, 8, n);
    for i in 0..n {
        assert!((y[i] - x[i]).abs() < 2e-5, "sample {i}");
    }
}

#[test]
fn cola_and_nola_closed_forms() {
    let hannp = hann(64);
    // Periodic Hann is COLA at hop = N/2, N/4 ... (sum = N/(2 hop)), but not at hop = N/3.
    assert!(check_cola(&hannp, 32, 1e-12));
    assert!(check_cola(&hannp, 16, 1e-12));
    assert!(!check_cola(&hannp, 21, 1e-3));
    // Boxcar is COLA at hop = len (sum = 1) and fails once hop > len (gaps of zero).
    let b = vec![1.0f64; 10];
    assert!(check_cola(&b, 10, 1e-12) && check_cola(&b, 5, 1e-12) && check_cola(&b, 1, 1e-12));
    assert!(!check_cola(&b, 11, 1e-12));
    // NOLA: boxcar covers at hop <= len, not beyond.
    assert!(check_nola(&b, 10, 1e-12) && !check_nola(&b, 11, 1e-12));
    // All-zero and empty windows are neither.
    assert!(!check_cola(&[0.0f64; 8], 4, 1e-9) && !check_nola(&[0.0f64; 8], 4, 1e-9));
    // hop = 1 with any nonzero window: the fold is one sum, trivially constant.
    assert!(check_cola(&hannp, 1, 1e-12));
    // Symmetric Hann (zero ends) at hop = len: NOLA fails at the zero position.
    let sym: Vec<f64> = (0..16).map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / 15.0).cos()).collect();
    assert!(!check_nola(&sym, 15, 1e-9));
}

// ------------------------------------------------------------------ CZT

use std::panic::{AssertUnwindSafe, catch_unwind};
use thermite_dsp::analysis::{
    Contour, CorrelationMode, CorrelationScaling, Correlator, Czt, Gcc, GccWeighting, LombNormalization, LombScargle,
    PeakInterpolation, Polar, Turns, correlation_fft_len, czt_fft_len, gaussian_peak, parabolic_peak,
};

/// True when `f` panics.
fn panics(f: impl FnOnce()) -> bool {
    catch_unwind(AssertUnwindSafe(f)).is_err()
}

fn cplx(n: usize, a: usize) -> (Vec<f64>, Vec<f64>) {
    (sig(n, a), sig(n, a + 4).iter().map(|v| -0.7 * v + 0.1).collect())
}

/// Exact DFT sum X_k = sum x_j e^{-2 pi i jk/m}: phase (jk mod m)/m reduced in integers.
fn dft_exact(xr: &[f64], xi: &[f64], m: usize, k: usize) -> (f64, f64) {
    let (mut re, mut im) = (0.0, 0.0);
    for j in 0..xr.len() {
        let ph = ((j * k) % m) as f64 / m as f64;
        let (s, c) = (2.0 * PI * ph).sin_cos();
        re += xr[j] * c + xi[j] * s;
        im += xi[j] * c - xr[j] * s;
    }
    (re, im)
}

#[test]
fn czt_dft_every_small_shape() {
    for (n, m) in [(1usize, 1usize), (1, 5), (5, 1), (2, 2), (3, 2), (13, 13), (17, 9), (9, 17), (64, 64), (100, 37)] {
        let (xr, xi) = cplx(n, 5);
        let mut czt = Czt::dft(n, m, RealFft::<f64>::new(czt_fft_len(n, m)));
        assert_eq!((czt.input_len(), czt.output_len()), (n, m));
        let (mut or, mut oi) = (vec![0.0; m], vec![0.0; m]);
        czt.transform(&xr, &xi, &mut or, &mut oi);
        let scale: f64 = xr.iter().chain(&xi).map(|v| v.abs()).sum();
        let mut worst = 0.0f64;
        for k in 0..m {
            let (wr, wi) = dft_exact(&xr, &xi, m, k);
            worst = worst.max((or[k] - wr).hypot(oi[k] - wi));
        }
        // FFT convolution error ~ eps log2(L) * ||V|| ||y||. 1e-13 of sum |x| covers
        // L <= 256.
        assert!(worst < 1e-13 * scale.max(1.0), "(n,m)=({n},{m}) worst {worst:e}");
    }
}

#[test]
fn czt_dft_lengths_4096_and_prime_vs_independent() {
    // 4096-point CZT-DFT equals the plain real FFT of the same (real) input.
    let n = 4096;
    let x = sig(n, 7);
    let mut czt = Czt::dft(n, n, RealFft::<f64>::new(czt_fft_len(n, n)));
    let (mut or, mut oi) = (vec![0.0; n], vec![0.0; n]);
    czt.transform_real(&x, &mut or, &mut oi);
    let mut fft = RealFft::<f64>::new(n);
    let (mut fr, mut fi) = (vec![0.0; n / 2 + 1], vec![0.0; n / 2 + 1]);
    thermite_dsp::conv::FftBackend::forward(&mut fft, &x, &mut fr, &mut fi);
    let mut worst = 0.0f64;
    for k in 0..=n / 2 {
        worst = worst.max((or[k] - fr[k]).hypot(oi[k] - fi[k]));
    }
    // Both ~ eps log2 n sum|x|: sum|x| ~ 1.6e3, so ~ 4e-12.
    assert!(worst < 5e-11, "{worst:e}");
    for k in 1..n {
        assert!((or[k] - or[n - k]).abs() < 5e-11 && (oi[k] + oi[n - k]).abs() < 5e-11);
    }
    // A prime length (not a power of two) at spot bins against the exact sum.
    let p = 4099;
    let x = sig(p, 3);
    let mut czt = Czt::dft(p, p, RealFft::<f64>::new(czt_fft_len(p, p)));
    let (mut or, mut oi) = (vec![0.0; p], vec![0.0; p]);
    czt.transform_real(&x, &mut or, &mut oi);
    let zi = vec![0.0; p];
    for k in [0usize, 1, 2, 1000, 2049, 4098] {
        let (wr, wi) = dft_exact(&x, &zi, p, k);
        assert!((or[k] - wr).hypot(oi[k] - wi) < 5e-11, "bin {k}");
    }
}

#[test]
fn czt_real_path_state_and_nan_isolation() {
    let (n, m) = (24, 31);
    let (xr, xi) = cplx(n, 3);
    let zero = vec![0.0; n];
    let mut czt = Czt::dft(n, m, RealFft::<f64>::new(czt_fft_len(n, m)));
    let (mut a, mut b) = ((vec![0.0; m], vec![0.0; m]), (vec![0.0; m], vec![0.0; m]));
    czt.transform_real(&xr, &mut a.0, &mut a.1);
    czt.transform(&xr, &zero, &mut b.0, &mut b.1);
    for k in 0..m {
        assert!((a.0[k] - b.0[k]).abs() < 1e-14 && (a.1[k] - b.1[k]).abs() < 1e-14);
    }
    let mut c = (vec![0.0; m], vec![0.0; m]);
    czt.transform(&xr, &xi, &mut b.0, &mut b.1);
    let mut bad = xr.clone();
    bad[5] = f64::NAN;
    czt.transform(&bad, &xi, &mut c.0, &mut c.1);
    assert!(c.0.iter().all(|v| v.is_nan()));
    // No state leaks between calls: the same input again gives the same bits.
    czt.transform(&xr, &xi, &mut c.0, &mut c.1);
    assert_eq!(b.0, c.0);
    assert_eq!(b.1, c.1);
    // Linearity: czt(2x + 3y) = 2 czt(x) + 3 czt(y).
    let (yr, yi) = cplx(n, 11);
    let zr: Vec<f64> = xr.iter().zip(&yr).map(|(a, b)| 2.0 * a + 3.0 * b).collect();
    let zi: Vec<f64> = xi.iter().zip(&yi).map(|(a, b)| 2.0 * a + 3.0 * b).collect();
    let (mut dr, mut di) = (vec![0.0; m], vec![0.0; m]);
    czt.transform(&yr, &yi, &mut dr, &mut di);
    let (mut er, mut ei) = (vec![0.0; m], vec![0.0; m]);
    czt.transform(&zr, &zi, &mut er, &mut ei);
    for k in 0..m {
        assert!((er[k] - (2.0 * b.0[k] + 3.0 * dr[k])).abs() < 1e-12 && (ei[k] - (2.0 * b.1[k] + 3.0 * di[k])).abs() < 1e-12);
    }
}

#[test]
fn czt_impulse_gives_powers_of_the_contour_points() {
    // x = delta_j: X_k = z_k^{-j}. Mild spiral so the chirp stays well conditioned.
    let (n, m) = (32, 48);
    let contour = Contour::new(Polar::new(0.95, Turns::new(0.1)), Polar::new(1.0002, Turns::ratio(-1, 57)));
    for j in [0usize, 1, 17, 31] {
        let mut x = vec![0.0; n];
        x[j] = 1.0;
        let mut czt = Czt::new(n, m, contour, RealFft::<f64>::new(czt_fft_len(n, m)));
        let (mut or, mut oi) = (vec![0.0; m], vec![0.0; m]);
        czt.transform_real(&x, &mut or, &mut oi);
        for k in 0..m {
            let (zr, zi) = contour.point(k);
            let (r, th) = (zr.hypot(zi), zi.atan2(zr));
            let mag = r.powi(-(j as i32));
            let (wr, wi) = (mag * (-(j as f64) * th).cos(), mag * (-(j as f64) * th).sin());
            // |z^-j| <= 1.05^31 ~ 4.5, FFT error ~ 1e-14 of the chirp scale.
            assert!((or[k] - wr).hypot(oi[k] - wi) < 1e-11, "j {j} k {k}: {} {} vs {wr} {wi}", or[k], oi[k]);
        }
    }
}

#[test]
fn contour_point_reduces_huge_indices_exactly() {
    // dft(8): z_k = e^{2 pi i k / 8}, so k = 2^40 + r has the point of r mod 8.
    let c = Contour::<f64>::dft(8);
    for k in [1usize << 40, (1 << 40) + 3, (1 << 50) + 5, 1_000_000_000_007] {
        let (re, im) = c.point(k);
        let ph = (k % 8) as f64 / 8.0;
        let (s, co) = (2.0 * PI * ph).sin_cos();
        assert!((re - co).abs() < 1e-15 && (im - s).abs() < 1e-15, "k {k}: {re} {im}");
    }
    let c = Contour::new(Polar::new(2.0, Turns::ratio(0, 1)), Polar::new(2.0, Turns::ratio(0, 1)));
    let (re, im) = c.point(10);
    assert!((re - 2.0f64.powi(-9)).abs() < 1e-18 && im.abs() < 1e-18);
}

#[test]
fn zoom_special_bands_match_direct() {
    let n = 100;
    let x = sig(n, 5);
    // (f1, f2, fs, m, endpoint): single point, endpoint, descending, negative,
    // degenerate band f1 == f2, band beyond fs (aliasing), full circle.
    let cases: [(f64, f64, f64, usize, bool); 8] = [
        (0.125, 0.375, 1.0, 1, false),
        (0.125, 0.375, 1.0, 1, true),
        (0.125, 0.375, 1.0, 33, true),
        (0.375, 0.125, 1.0, 32, false),
        (-0.25, 0.25, 1.0, 64, false),
        (0.1875, 0.1875, 1.0, 16, false),
        (3.125, 3.5, 1.0, 32, false),
        (0.0, 2.0, 2.0, 50, false),
    ];
    for (f1, f2, fs, m, endpoint) in cases {
        let mut czt = Czt::new(n, m, Contour::zoom(m, f1, f2, fs, endpoint), RealFft::<f64>::new(czt_fft_len(n, m)));
        let (mut or, mut oi) = (vec![0.0; m], vec![0.0; m]);
        czt.transform_real(&x, &mut or, &mut oi);
        let denom = if endpoint { (m - 1).max(1) } else { m } as f64;
        let mut worst = 0.0f64;
        for k in 0..m {
            // f_k = f1 + k (f2 - f1) / denom: dyadic in every case here (m = 50 uses fs = 2, f2 - f1 = 2: 0.04 k not dyadic).
            let f = if m == 1 { f1 } else { f1 + k as f64 * (f2 - f1) / denom };
            let (wr, wi) = direct(&x, f / fs);
            worst = worst.max((or[k] - wr).hypot(oi[k] - wi));
        }
        // m = 50 reference f has one rounding (phase error ~ n eps), all others exact.
        assert!(worst < 5e-12, "case {:?}: {worst:e}", (f1, f2, fs, m, endpoint));
    }
}

#[test]
fn czt_f32_dft_1000() {
    let n = 1000;
    let x64 = sig(n, 7);
    let x: Vec<f32> = x64.iter().map(|&v| v as f32).collect();
    let mut czt = Czt::dft(n, n, RealFft::<f32>::new(czt_fft_len(n, n)));
    let (mut or, mut oi) = (vec![0.0f32; n], vec![0.0f32; n]);
    czt.transform_real(&x, &mut or, &mut oi);
    let xr: Vec<f64> = x.iter().map(|&v| v as f64).collect();
    let zi = vec![0.0; n];
    let scale: f64 = xr.iter().map(|v| v.abs()).sum();
    let mut worst = 0.0f64;
    for k in (0..n).step_by(37).chain([999]) {
        let (wr, wi) = dft_exact(&xr, &zi, n, k);
        worst = worst.max((or[k] as f64 - wr).hypot(oi[k] as f64 - wi));
    }
    // f32: eps 6e-8 * log2(2048) * sum|x|, with margin.
    assert!(worst < 5e-6 * scale, "{worst:e} vs {}", 5e-6 * scale);
}

#[test]
fn czt_documented_panics() {
    let fft = || RealFft::<f64>::new(64);
    let c = Contour::<f64>::dft(8);
    assert!(panics(|| drop(Czt::new(0, 4, c, fft()))), "n zero");
    assert!(panics(|| drop(Czt::new(4, 0, c, fft()))), "m zero");
    assert!(panics(|| drop(Czt::new(40, 40, c, fft()))), "fft short");
    assert!(panics(|| drop(Contour::<f64>::dft(0))), "dft(0)");
    assert!(panics(|| drop(Contour::<f64>::zoom(0, 0.0, 1.0, 1.0, false))), "zoom m 0");
    for fs in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(panics(|| drop(Contour::<f64>::zoom(4, 0.0, 1.0, fs, false))), "zoom fs {fs}");
    }
    for r in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(panics(|| drop(Polar::<f64>::new(r, Turns::new(0.1)))), "radius {r}");
    }
    assert!(panics(|| drop(Turns::<f64>::ratio(1, 0))), "den 0");
    assert!(panics(|| drop(Turns::<f64>::ratio(1, (1u64 << 62) + 1))), "den too big");
    assert!(!panics(|| drop(Turns::<f64>::ratio(-1, 1u64 << 62))), "den 2^62 is allowed");
    assert!(panics(|| drop(Polar::<f64>::unit(Turns::new(0.1)).pow_half(1i128 << 64))), "pow_half 2^64");
    assert!(panics(|| drop(Polar::<f64>::unit(Turns::new(0.1)).pow_half(-(1i128 << 64)))), "pow_half -2^64");
    assert!(!panics(|| drop(Polar::<f64>::unit(Turns::new(0.1)).pow_half((1i128 << 64) - 1))), "pow_half 2^64-1");
    let mut czt = Czt::new(8, 8, c, fft());
    let (mut a, mut b) = (vec![0.0; 8], vec![0.0; 8]);
    assert!(panics(|| czt.transform_real(&[0.0; 7], &mut a, &mut b)), "short input");
    assert!(panics(|| czt.transform_real(&[0.0; 8], &mut a[..7], &mut b)), "short output");
    assert!(panics(|| czt.transform(&[0.0; 8], &[0.0; 7], &mut a, &mut b)), "short imag input");
    assert!(panics(|| czt.transform(&[0.0; 8], &[0.0; 8], &mut a, &mut b[..3])), "short imag output");
}

// ------------------------------------------------------------ correlation

fn direct_corr(x: &[f64], y: &[f64], lag: isize) -> f64 {
    let mut s = 0.0;
    for j in 0..y.len() as isize {
        let i = j + lag;
        if i >= 0 && (i as usize) < x.len() {
            s += x[i as usize] * y[j as usize];
        }
    }
    s
}

#[test]
fn correlate_exhaustive_small_shapes_modes_scalings_and_fft_lengths() {
    let modes = [CorrelationMode::Full, CorrelationMode::Same, CorrelationMode::Valid];
    let scalings = [CorrelationScaling::None, CorrelationScaling::Biased, CorrelationScaling::Unbiased, CorrelationScaling::Coeff];
    for m in 1..=6usize {
        for n in 1..=6usize {
            let x = sig(m, 3);
            let y = sig(n, 5);
            let (ex, ey) = (x.iter().map(|v| v * v).sum::<f64>(), y.iter().map(|v| v * v).sum::<f64>());
            for mode in modes {
                let min_len = correlation_fft_len(m, n, mode);
                for len in [min_len, min_len + 2, 32] {
                    let mut cor = Correlator::new(RealFft::<f64>::new(len));
                    assert_eq!(cor.fft_len(), len);
                    for scaling in scalings {
                        let k = mode.len(m, n);
                        let mut out = vec![0.0; k];
                        cor.correlate(&x, &y, mode, scaling, &mut out);
                        let lo = mode.first_lag(m, n);
                        for (i, &o) in out.iter().enumerate() {
                            let lag = lo + i as isize;
                            let raw = direct_corr(&x, &y, lag);
                            let want = match scaling {
                                CorrelationScaling::None => raw,
                                CorrelationScaling::Biased => raw / m.max(n) as f64,
                                CorrelationScaling::Unbiased => {
                                    let hi = (n as isize).min(m as isize - lag);
                                    raw / (hi - (-lag).max(0)) as f64
                                }
                                CorrelationScaling::Coeff => raw / (ex * ey).sqrt(),
                            };
                            // Values O(10), FFT error ~ 1e-15 each.
                            assert!((o - want).abs() < 1e-13, "m {m} n {n} {mode:?} {scaling:?} L {len} lag {lag}: {o} vs {want}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn correlate_zero_inputs_and_coeff() {
    let mut cor = Correlator::new(RealFft::<f64>::new(32));
    let mut out = vec![9.0; 7];
    let z = [0.0; 4];
    let y = [1.0, 2.0, 3.0, 4.0];
    for scaling in [CorrelationScaling::None, CorrelationScaling::Biased, CorrelationScaling::Unbiased, CorrelationScaling::Coeff] {
        cor.correlate(&z, &y, CorrelationMode::Full, scaling, &mut out);
        assert!(out.iter().all(|v| *v == 0.0), "{scaling:?} {out:?}");
    }
    let x = sig(12, 5);
    let mut r = vec![0.0; 12];
    cor.autocorrelate(&x, CorrelationScaling::Coeff, &mut r);
    assert_eq!(r[0], 1.0);
    assert!(r.iter().all(|v| v.abs() <= 1.0 + 1e-14));
    let mut r = vec![5.0; 3];
    cor.autocorrelate(&[0.0; 3], CorrelationScaling::Coeff, &mut r);
    assert_eq!(r, vec![0.0; 3]);
    cor.autocorrelate(&[0.0; 3], CorrelationScaling::Unbiased, &mut r);
    assert_eq!(r, vec![0.0; 3]);
}

#[test]
fn autocorrelate_edges_one_sample_all_lags_and_unbiased_tail() {
    let mut cor = Correlator::new(RealFft::<f64>::new(32));
    let mut r1 = [0.0];
    cor.autocorrelate(&[3.0], CorrelationScaling::None, &mut r1);
    assert!((r1[0] - 9.0).abs() < 1e-14);
    // lags == n. Unbiased divides the last lag (single product x0 x_{n-1}) by 1.
    let x: Vec<f64> = (0..9).map(|i| (i as f64) - 3.5).collect();
    let mut r = vec![0.0; 9];
    cor.autocorrelate(&x, CorrelationScaling::Unbiased, &mut r);
    assert!((r[8] - x[0] * x[8]).abs() < 1e-13, "{} vs {}", r[8], x[0] * x[8]);
    for l in 0..9 {
        let want = direct_corr(&x, &x, l as isize) / (9 - l) as f64;
        assert!((r[l] - want).abs() < 1e-13, "lag {l}");
    }
    // The biased autocorrelation is positive semi-definite: Toeplitz quadratic forms >= 0.
    cor.autocorrelate(&x, CorrelationScaling::Biased, &mut r);
    for probe in 0..5 {
        let v: Vec<f64> = (0..9).map(|i| ((i * (probe + 2) + 1) % 7) as f64 - 3.0).collect();
        let mut q = 0.0;
        for i in 0..9 {
            for j in 0..9 {
                q += v[i] * v[j] * r[i.abs_diff(j)];
            }
        }
        assert!(q >= -1e-12, "probe {probe}: {q}");
    }
}

#[test]
fn correlate_f32_and_nan_do_not_leak_between_calls() {
    let x: Vec<f32> = (0..30).map(|i| ((i * 7) % 5) as f32).collect();
    let y: Vec<f32> = (0..9).map(|i| ((i * 3) % 4) as f32).collect();
    let len = correlation_fft_len(30, 9, CorrelationMode::Full);
    let mut cor = Correlator::new(RealFft::<f32>::new(len));
    let mut out = vec![0.0f32; 38];
    cor.correlate(&x, &y, CorrelationMode::Full, CorrelationScaling::None, &mut out);
    let xd: Vec<f64> = x.iter().map(|&v| v as f64).collect();
    let yd: Vec<f64> = y.iter().map(|&v| v as f64).collect();
    for (i, &o) in out.iter().enumerate() {
        let want = direct_corr(&xd, &yd, i as isize - 8);
        assert!((o as f64 - want).abs() < 1e-3, "lag {}", i as isize - 8);
    }
    let mut xn = xd.clone();
    xn[4] = f64::NAN;
    let mut cor = Correlator::new(RealFft::<f64>::new(len));
    let mut o = vec![0.0; 38];
    cor.correlate(&xn, &yd, CorrelationMode::Full, CorrelationScaling::Coeff, &mut o);
    cor.correlate(&xd, &yd, CorrelationMode::Full, CorrelationScaling::None, &mut o);
    assert!(o.iter().all(|v| v.is_finite()), "NaN leaked between calls");
}

#[test]
fn correlate_documented_panics() {
    let mk = |len| Correlator::new(RealFft::<f64>::new(len));
    let (x, y) = ([1.0, 2.0, 3.0], [1.0, 2.0]);
    assert!(panics(|| mk(8).correlate(&[], &y, CorrelationMode::Full, CorrelationScaling::None, &mut [])), "empty x");
    assert!(panics(|| mk(8).correlate(&x, &[], CorrelationMode::Full, CorrelationScaling::None, &mut [])), "empty y");
    assert!(panics(|| mk(8).correlate(&x, &y, CorrelationMode::Full, CorrelationScaling::None, &mut [0.0; 3])), "bad out");
    assert!(panics(|| mk(2).correlate(&x, &y, CorrelationMode::Full, CorrelationScaling::None, &mut [0.0; 4])), "short fft");
    assert!(panics(|| mk(8).autocorrelate(&[], CorrelationScaling::None, &mut [0.0])), "auto empty x");
    assert!(panics(|| mk(8).autocorrelate(&x, CorrelationScaling::None, &mut [])), "auto empty out");
    assert!(panics(|| mk(16).autocorrelate(&x, CorrelationScaling::None, &mut [0.0; 4])), "auto lags > n");
    assert!(panics(|| mk(4).autocorrelate(&x, CorrelationScaling::None, &mut [0.0; 3])), "auto short fft");
    assert!(panics(|| drop(correlation_fft_len(0, 3, CorrelationMode::Full))), "fft_len m 0");
    assert!(panics(|| drop(correlation_fft_len(3, 0, CorrelationMode::Same))), "fft_len n 0");
}

// ------------------------------------------------------------------ GCC

fn fresh_gcc(frame: usize, fwd: usize, inv: usize) -> Gcc<f64, RealFft<f64>> {
    Gcc::new(frame, RealFft::<f64>::new(fwd), RealFft::<f64>::new(inv))
}

/// x2[i] = x1[i - d] circularly (x2 lags x1 by d samples).
fn circ_delay(x: &[f64], d: isize) -> Vec<f64> {
    let n = x.len() as isize;
    (0..n).map(|i| x[(i - d).rem_euclid(n) as usize]).collect()
}

#[test]
fn gcc_integer_delays_including_negative_zero_and_edge_lags() {
    let n = 128;
    let x1 = sig(n, 5);
    for d in [-9isize, -1, 0, 1, 2, 9] {
        let x2 = circ_delay(&x1, d);
        for (w, tag) in [(GccWeighting::Cc, "cc"), (GccWeighting::Phat, "phat"), (GccWeighting::Scot, "scot")] {
            let mut g = fresh_gcc(n, n, n);
            g.add_frame(&x1, &x2);
            // max_lag = L/2 - 1 is the largest allowed, max_lag = |d| the smallest that
            // holds it.
            for max_lag in [d.unsigned_abs(), 63] {
                let pk = g.delay(w, max_lag, PeakInterpolation::None);
                assert_eq!(pk.delay, d as f64, "{tag} d {d} max_lag {max_lag}");
            }
        }
    }
    // max_lag 0 forces delay 0 even when the peak is elsewhere.
    let x2 = circ_delay(&x1, 5);
    let mut g = fresh_gcc(n, n, n);
    g.add_frame(&x1, &x2);
    assert_eq!(g.delay(GccWeighting::Phat, 0, PeakInterpolation::None).delay, 0.0);
}

#[test]
fn gcc_upsampled_samples_coincide_with_unupsampled_ones() {
    // Zero-padding the spectrum by p interpolates: value p l of the long transform equals
    // value l of the plain one (the Nyquist bin is split between its two images).
    let n = 64;
    let x1 = sig(n, 5);
    let x2: Vec<f64> = circ_delay(&x1, 3).iter().zip(sig(n, 9)).map(|(a, b)| a + 0.3 * b).collect();
    for p in [2usize, 3, 4] {
        let mut a = fresh_gcc(n, n, n);
        let mut b = fresh_gcc(n, n, p * n);
        a.add_frame(&x1, &x2);
        b.add_frame(&x1, &x2);
        assert_eq!(b.upsampling(), p);
        for w in [GccWeighting::Cc, GccWeighting::Phat, GccWeighting::Scot] {
            let ca = a.correlation(w).to_vec();
            let cb = b.correlation(w).to_vec();
            assert_eq!(cb.len(), p * n);
            let scale = ca.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            for l in 0..n {
                assert!((cb[p * l] - ca[l]).abs() < 1e-12 * scale, "p {p} l {l}: {} vs {}", cb[p * l], ca[l]);
            }
        }
    }
}

#[test]
fn gcc_reset_equals_fresh_and_frame_accounting() {
    let n = 32;
    let (a1, a2) = (sig(n, 3), sig(n, 7));
    let (b1, b2) = (sig(n, 5), sig(n, 11));
    let mut g = fresh_gcc(n, 64, 64);
    g.add_frame(&a1, &a2);
    g.add_frame(&b1, &b2);
    assert_eq!(g.frames(), 2);
    g.reset();
    assert_eq!(g.frames(), 0);
    g.add_frame(&b1, &b2);
    let mut f = fresh_gcc(n, 64, 64);
    f.add_frame(&b1, &b2);
    let w = GccWeighting::Phat;
    assert_eq!(g.correlation(w).to_vec(), f.correlation(w).to_vec());
    let x = sig(100, 3);
    assert_eq!(fresh_gcc(n, 64, 64).add_signals(&x, &x, 32), (100 - n) / 32 + 1);
    assert_eq!(fresh_gcc(n, 64, 64).add_signals(&x, &x, 50), 2);
    assert_eq!(fresh_gcc(n, 64, 64).add_signals(&x, &x, 1000), 1);
    assert_eq!(fresh_gcc(n, 64, 64).add_signals(&x[..n - 1], &x[..n - 1], 1), 0);
    assert_eq!(fresh_gcc(n, 64, 64).add_signals(&x[..n], &x[..n], 1), 1);
    assert_eq!(fresh_gcc(n, 64, 64).add_signals(&[], &[], 1), 0);
}

#[test]
fn gcc_degenerate_signals_give_finite_correlations() {
    let n = 64;
    let z = vec![0.0; n];
    let x = sig(n, 5);
    let mut imp = vec![0.0; n];
    imp[3] = 1.0;
    let weights = [
        GccWeighting::Cc,
        GccWeighting::Roth,
        GccWeighting::Scot,
        GccWeighting::Phat,
        GccWeighting::PhatBeta(0.0),
        GccWeighting::PhatBeta(0.5),
        GccWeighting::PhatBeta(2.0),
        GccWeighting::HannanThomson { max_coherence: 0.999 },
        GccWeighting::HannanThomson { max_coherence: 1.0 },
        GccWeighting::HannanThomson { max_coherence: 0.0 },
        GccWeighting::Eckart { max_coherence: 0.999 },
        GccWeighting::Eckart { max_coherence: 1.0 },
        GccWeighting::Eckart { max_coherence: 0.0 },
    ];
    for (a, b, tag) in [(&z, &z, "both zero"), (&z, &x, "x1 zero"), (&x, &z, "x2 zero"), (&imp, &imp, "impulses"), (&x, &x, "identical")] {
        for w in weights {
            let mut g = fresh_gcc(n, 128, 256);
            g.add_frame(a, b);
            let c = g.correlation(w);
            assert!(c.iter().all(|v| v.is_finite()), "{tag} {w:?}");
            let pk = g.delay(w, 10, PeakInterpolation::BandLimited);
            assert!(pk.delay.is_finite() && pk.value.is_finite(), "{tag} {w:?}: {pk:?}");
        }
    }
    let mut g = fresh_gcc(n, 128, 128);
    g.add_frame(&z, &z);
    assert!(g.correlation(GccWeighting::Phat).iter().all(|v| *v == 0.0));
    // Coherence of identical frames is 1 where there is power, 0 at zero power (documented).
    let mut c = vec![0.0; 65];
    let mut g = fresh_gcc(n, 128, 128);
    g.add_frame(&x, &x);
    g.coherence(&mut c);
    assert!(c.iter().all(|v| (v - 1.0).abs() < 1e-12), "{c:?}");
    let mut g = fresh_gcc(n, 128, 128);
    g.add_frame(&z, &z);
    g.coherence(&mut c);
    assert!(c.iter().all(|v| *v == 0.0));
    // NaN input must not panic.
    let mut xn = x.clone();
    xn[7] = f64::NAN;
    let mut g = fresh_gcc(n, 128, 128);
    g.add_frame(&xn, &x);
    let _ = g.delay(GccWeighting::Phat, 10, PeakInterpolation::BandLimited);
}

#[test]
fn gcc_documented_panics() {
    assert!(panics(|| drop(fresh_gcc(0, 8, 8))), "frame 0");
    assert!(panics(|| drop(fresh_gcc(9, 8, 8))), "fwd shorter than frame");
    assert!(panics(|| drop(fresh_gcc(4, 8, 12))), "inv not multiple");
    assert!(panics(|| drop(fresh_gcc(4, 8, 4))), "inv shorter");
    let mut g = fresh_gcc(8, 16, 16);
    assert!(panics(|| g.add_frame(&[0.0; 7], &[0.0; 8])), "short frame");
    assert!(panics(|| drop(g.add_signals(&[0.0; 10], &[0.0; 9], 1))), "signals differ");
    assert!(panics(|| drop(g.add_signals(&[0.0; 10], &[0.0; 10], 0))), "hop 0");
    assert!(panics(|| drop(g.correlation(GccWeighting::Cc).len())), "no frames: correlation");
    assert!(panics(|| drop(g.delay(GccWeighting::Cc, 1, PeakInterpolation::None))), "no frames: delay");
    g.add_frame(&[1.0; 8], &[1.0; 8]);
    assert!(panics(|| drop(g.delay(GccWeighting::Cc, 8, PeakInterpolation::None))), "max_lag = L/2");
    assert!(!panics(|| drop(g.delay(GccWeighting::Cc, 7, PeakInterpolation::None))), "max_lag = L/2 - 1");
    assert!(panics(|| g.coherence(&mut [0.0; 3])), "coherence out size");
}

#[test]
fn peak_interpolators_edge_values() {
    // Exact parabola with vertex at d: y = c - (t - d)^2 recovers d for |d| <= 1/2.
    for d in [-0.5, -0.25, 0.0, 0.3, 0.5] {
        let y = |t: f64| 10.0 - (t - d) * (t - d);
        assert!((parabolic_peak(y(-1.0), y(0.0), y(1.0)) - d).abs() < 1e-15);
        // Gaussian centred at d: ln y is a parabola.
        let g = |t: f64| (-(t - d) * (t - d) / 1.7).exp();
        assert!((gaussian_peak(g(-1.0), g(0.0), g(1.0)) - d).abs() < 1e-14, "d {d}");
    }
    // Flat, rising, convex: zero offset (documented).
    assert_eq!(parabolic_peak(1.0, 1.0, 1.0), 0.0);
    assert_eq!(parabolic_peak(0.0, 1.0, 2.0), 0.0);
    assert_eq!(parabolic_peak(2.0, 1.0, 2.0), 0.0);
    // Non-positive value: Gaussian falls back to parabolic, never NaN.
    assert_eq!(gaussian_peak(-1.0, 2.0, 0.5), parabolic_peak(-1.0, 2.0, 0.5));
    assert_eq!(gaussian_peak(0.0, 0.0, 0.0), 0.0);
    assert!(f64::abs(gaussian_peak(1e-300, 1.0, 1e-300)) < 1e-12);
}

// ------------------------------------------------------------------- Lomb

fn uneven_times(n: usize) -> Vec<f64> {
    // Strictly increasing, irregular, dyadic.
    let mut t = 0.0;
    (0..n)
        .map(|i| {
            t += 0.25 + 0.125 * ((i * 7) % 5) as f64;
            t
        })
        .collect()
}

#[test]
fn lomb_nyquist_with_integer_times_is_finite_and_cos_only() {
    // Integer t, omega = pi: sin(pi t) = 0, so the sine column vanishes. The fit reduces to
    // the cosine alone: p = 2 YC^2 / CC with w = 1/N, CC = 1, Power scale N/4. (scipy 1.18.1
    // returns 0.03125 for this input, and the closed form below gives the same.)
    let t: Vec<f64> = (0..16).map(|i| i as f64).collect();
    let y: Vec<f64> = (0..16).map(|i| ((i * 7) % 11) as f64 - 5.0).collect();
    let ls = LombScargle::new(&t, &y, None, false);
    let mut out = [0.0];
    ls.power::<S>(&[PI], LombNormalization::Power, &mut out);
    let yc: f64 = (0..16).map(|i| y[i] * if i % 2 == 0 { 1.0 } else { -1.0 }).sum::<f64>() / 16.0;
    let want = 2.0 * yc * yc * 16.0 / 4.0;
    assert!(out[0].is_finite(), "NaN/inf at omega = pi: {}", out[0]);
    assert!((out[0] - want).abs() < 1e-9, "{} vs {want}", out[0]);
    let ls = LombScargle::new(&t, &y, None, true);
    ls.power::<S>(&[PI], LombNormalization::Power, &mut out);
    assert!(out[0].is_finite() && (out[0] - 0.03125).abs() < 1e-9, "{}", out[0]);
}

#[test]
fn lomb_symmetries_shift_scale_permutation_and_zero_weights() {
    let t = uneven_times(40);
    let y: Vec<f64> = t.iter().enumerate().map(|(i, &t)| (1.3 * t).sin() + 0.2 * ((i * 5) % 7) as f64).collect();
    let freqs = [0.37, 0.9, 1.3, 2.2, 3.1];
    let base = |t: &[f64], y: &[f64], w: Option<&[f64]>, fm: bool, f: &[f64], norm| {
        let ls = LombScargle::new(t, y, w, fm);
        let mut o = vec![0.0; f.len()];
        ls.power::<V4>(f, norm, &mut o);
        o
    };
    for fm in [false, true] {
        for norm in [LombNormalization::Power, LombNormalization::Normalize] {
            let p0 = base(&t, &y, None, fm, &freqs, norm);
            assert!(p0.iter().all(|v| v.is_finite() && *v >= 0.0));
            let neg: Vec<f64> = freqs.iter().map(|f| -f).collect();
            let pn = base(&t, &y, None, fm, &neg, norm);
            // Time shift by a dyadic constant (phase rounding ~ omega * 1024 * eps).
            let ts: Vec<f64> = t.iter().map(|v| v + 1024.0).collect();
            let ps = base(&ts, &y, None, fm, &freqs, norm);
            let tr: Vec<f64> = t.iter().rev().cloned().collect();
            let yr: Vec<f64> = y.iter().rev().cloned().collect();
            let pr = base(&tr, &yr, None, fm, &freqs, norm);
            let w5 = vec![5.0; t.len()];
            let pw = base(&t, &y, Some(&w5), fm, &freqs, norm);
            for i in 0..freqs.len() {
                let s = p0[i].abs().max(1e-12);
                assert!((pn[i] - p0[i]).abs() < 1e-11 * s, "neg freq fm={fm} {norm:?} {i}");
                assert!((ps[i] - p0[i]).abs() < 1e-9 * s, "shift fm={fm} {norm:?} {i}: {} vs {}", ps[i], p0[i]);
                assert!((pr[i] - p0[i]).abs() < 1e-11 * s, "reverse fm={fm} {norm:?} {i}");
                assert!((pw[i] - p0[i]).abs() < 1e-11 * s, "weight scale fm={fm} {norm:?} {i}");
            }
            // A zero-weight sample is as if absent.
            let mut wz = vec![1.0; t.len()];
            wz[7] = 0.0;
            wz[20] = 0.0;
            let pz = base(&t, &y, Some(&wz), fm, &freqs, norm);
            let keep: Vec<usize> = (0..t.len()).filter(|&i| i != 7 && i != 20).collect();
            let (tk, yk): (Vec<f64>, Vec<f64>) = keep.iter().map(|&i| (t[i], y[i])).unzip();
            let pk = base(&tk, &yk, None, fm, &freqs, norm);
            // Power scales by N/4 with N the sample count (zero-weight samples included): 40 vs 38.
            let adj = if norm == LombNormalization::Power { 40.0 / 38.0 } else { 1.0 };
            for i in 0..freqs.len() {
                let want = pk[i] * adj;
                assert!((pz[i] - want).abs() < 1e-11 * want.abs().max(1e-12), "zero weights fm={fm} {norm:?} {i}: {} vs {want}", pz[i]);
            }
        }
    }
}

#[test]
fn lomb_normalized_power_invariant_to_y_scale_and_offset_with_floating_mean() {
    let t = uneven_times(50);
    let y: Vec<f64> = t.iter().map(|&t| (0.8 * t).cos() + 0.5 * (2.1 * t).sin()).collect();
    let y2: Vec<f64> = y.iter().map(|v| 8.0 * v + 3.0).collect();
    let freqs = [0.4, 0.8, 1.7, 2.1, 5.0];
    let (mut a, mut b) = ([0.0; 5], [0.0; 5]);
    LombScargle::new(&t, &y, None, true).power::<V4>(&freqs, LombNormalization::Normalize, &mut a);
    LombScargle::new(&t, &y2, None, true).power::<V4>(&freqs, LombNormalization::Normalize, &mut b);
    for i in 0..5 {
        assert!((a[i] - b[i]).abs() < 1e-11, "freq {}: {} vs {}", freqs[i], a[i], b[i]);
        assert!((0.0..=1.0 + 1e-12).contains(&a[i]), "normalized power outside [0,1]: {}", a[i]);
    }
}

#[test]
fn lomb_ragged_frequency_counts_and_lane_independence() {
    let t = uneven_times(30);
    let y: Vec<f64> = t.iter().map(|&t| (1.1 * t).sin()).collect();
    let ls = LombScargle::new(&t, &y, None, true);
    let all: Vec<f64> = (1..=11).map(|i| 0.3 * i as f64).collect();
    let mut single = [0.0; 11];
    for (i, f) in all.iter().enumerate() {
        ls.power::<S>(&[*f], LombNormalization::Power, &mut single[i..i + 1]);
    }
    for len in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 11] {
        let mut out = vec![0.0; len];
        ls.power::<V4>(&all[..len], LombNormalization::Power, &mut out);
        for i in 0..len {
            assert!((out[i] - single[i]).abs() < 1e-12 * single[i].abs().max(1e-9), "len {len} i {i}");
        }
    }
    // A NaN frequency in one lane does not poison the others.
    let mut f = all[..8].to_vec();
    f[2] = f64::NAN;
    let mut out = vec![0.0; 8];
    ls.power::<V4>(&f, LombNormalization::Power, &mut out);
    assert!(out[2].is_nan());
    for i in [0usize, 1, 3, 4, 5, 6, 7] {
        assert!((out[i] - single[i]).abs() < 1e-12 * single[i].abs().max(1e-9), "lane {i} poisoned: {}", out[i]);
    }
    let (mut re, mut im) = (vec![0.0; 8], vec![0.0; 8]);
    ls.amplitude::<V4>(&f, &mut re, &mut im);
    assert!(re[2].is_nan() && re.iter().enumerate().all(|(i, v)| i == 2 || v.is_finite()));
}

#[test]
fn lomb_power_grid_matches_power_for_ragged_sizes_negative_and_zero_step() {
    let t = uneven_times(25);
    let y: Vec<f64> = t.iter().map(|&t| (0.9 * t).sin() + 0.1 * t).collect();
    let ls = LombScargle::new(&t, &y, None, true);
    for (w0, dw, count) in [(0.25, 0.125, 1usize), (0.25, 0.125, 5), (0.25, 0.0625, 103), (-3.25, 0.5, 14), (6.0, -0.25, 17), (0.7, 0.0, 6)] {
        let freqs: Vec<f64> = (0..count).map(|k| w0 + k as f64 * dw).collect();
        // Exact zero frequency is documented as meaningless.
        if freqs.contains(&0.0) {
            continue;
        }
        let mut direct_p = vec![0.0; count];
        let mut grid_p = vec![0.0; count];
        ls.power::<V4>(&freqs, LombNormalization::Power, &mut direct_p);
        ls.power_grid::<V4>(w0, dw, LombNormalization::Power, &mut grid_p);
        for k in 0..count {
            assert!((grid_p[k] - direct_p[k]).abs() < 1e-9 * direct_p[k].abs().max(1e-6), "grid ({w0},{dw},{count}) k {k}: {} vs {}", grid_p[k], direct_p[k]);
        }
    }
    ls.power_grid::<V4>(1.0, 0.5, LombNormalization::Power, &mut []);
}

#[test]
fn lomb_degenerate_data_matches_scipy_conventions() {
    // One sample, floating mean: scipy 1.18.1 returns 0 (Power).
    let ls = LombScargle::new(&[1.0], &[2.0], None, true);
    let mut o = [9.0];
    ls.power::<S>(&[0.7], LombNormalization::Power, &mut o);
    assert!(o[0] == 0.0, "{}", o[0]);
    assert_eq!(ls.len(), 1);
    assert!(!ls.is_empty());
    // Zero data: scipy gives nan for Normalize (0/0) and 0 for Power.
    let t = uneven_times(10);
    let ls = LombScargle::new(&t, &[0.0; 10], None, false);
    ls.power::<S>(&[0.7], LombNormalization::Normalize, &mut o);
    assert!(o[0].is_nan(), "{}", o[0]);
    ls.power::<S>(&[0.7], LombNormalization::Power, &mut o);
    assert!(o[0] == 0.0, "{}", o[0]);
    // Identical times (rank-deficient): must not panic.
    let ls = LombScargle::new(&[2.0; 6], &[1.0, 2.0, 3.0, 1.0, 2.0, 3.0], None, true);
    ls.power::<S>(&[0.7], LombNormalization::Power, &mut o);
    // Huge frequency: result stays in [0, 1].
    let ls = LombScargle::new(&t, &t.iter().map(|v| v.sin()).collect::<Vec<_>>(), None, true);
    ls.power::<S>(&[1e12], LombNormalization::Normalize, &mut o);
    assert!(o[0].is_finite() && o[0] >= -1e-9 && o[0] <= 1.0 + 1e-9, "{}", o[0]);
}

#[test]
fn lomb_documented_panics() {
    let t = [0.0, 1.0, 2.0];
    let y = [1.0, 2.0, 3.0];
    assert!(panics(|| drop(LombScargle::<f64>::new(&[], &[], None, false))), "empty");
    assert!(panics(|| drop(LombScargle::new(&t, &y[..2], None, false))), "length mismatch");
    assert!(panics(|| drop(LombScargle::new(&t, &y, Some(&[1.0, 1.0]), false))), "weights length");
    assert!(panics(|| drop(LombScargle::new(&t, &y, Some(&[1.0, -1.0, 1.0]), false))), "negative weight");
    assert!(panics(|| drop(LombScargle::new(&t, &y, Some(&[0.0, 0.0, 0.0]), false))), "zero weights");
    let ls = LombScargle::new(&t, &y, None, true);
    assert!(panics(|| ls.power::<S>(&[1.0, 2.0], LombNormalization::Power, &mut [0.0])), "power out size");
    assert!(panics(|| ls.amplitude::<S>(&[1.0], &mut [0.0, 0.0], &mut [0.0])), "amplitude out size");
    let mut fft = RealFft::<f64>::new(64);
    assert!(panics(|| ls.power_fast::<S, _>(1.0, 0.1, LombNormalization::Power, &mut fft, 1e-6, &mut [])), "fast empty out");
    assert!(panics(|| ls.power_fast::<S, _>(1.0, 0.0, LombNormalization::Power, &mut fft, 1e-6, &mut [0.0; 4])), "fast dw 0");
    assert!(panics(|| ls.power_fast::<S, _>(1.0, -1.0, LombNormalization::Power, &mut fft, 1e-6, &mut [0.0; 4])), "fast dw < 0");
    assert!(panics(|| ls.power_fast::<S, _>(1.0, 0.1, LombNormalization::Power, &mut fft, 0.0, &mut [0.0; 4])), "fast tol 0");
    assert!(panics(|| ls.power_fast::<S, _>(1.0, 0.1, LombNormalization::Power, &mut fft, 1.0, &mut [0.0; 4])), "fast tol 1");
    assert!(panics(|| ls.power_fast::<S, _>(1.0, 0.1, LombNormalization::Power, &mut fft, f64::NAN, &mut [0.0; 4])), "fast tol NaN");
    assert!(panics(|| ls.power_fast::<S, _>(1.0, 0.1, LombNormalization::Power, &mut fft, 1e-6, &mut [0.0; 40])), "fast fft short");
}

#[test]
fn lomb_fast_edge_grids_match_direct() {
    let t = uneven_times(60);
    let y: Vec<f64> = t.iter().map(|&t| (0.9 * t).sin() + 0.4 * (2.3 * t).cos()).collect();
    let ls = LombScargle::new(&t, &y, None, true);
    // (count, fft len): count 1 (minimum fft), odd count, minimal 2*count fft, slack.
    for (count, nfft) in [(1usize, 32usize), (7, 32), (31, 64), (32, 64), (50, 128)] {
        let (w0, dw) = (0.3, 0.07);
        let mut fast = vec![0.0; count];
        let mut direct_p = vec![0.0; count];
        let mut fft = RealFft::<f64>::new(nfft);
        ls.power_fast::<S, _>(w0, dw, LombNormalization::Normalize, &mut fft, 1e-10, &mut fast);
        let f: Vec<f64> = (0..count).map(|k| w0 + k as f64 * dw).collect();
        ls.power::<S>(&f, LombNormalization::Normalize, &mut direct_p);
        for k in 0..count {
            assert!((fast[k] - direct_p[k]).abs() < 1e-8, "count {count} k {k}: {} vs {}", fast[k], direct_p[k]);
        }
    }
}
