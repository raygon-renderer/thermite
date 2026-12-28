//! Adversarial tests: adaptive filters, comms blocks, scans and convolvers.

#![allow(clippy::needless_range_loop)]

use thermite::prelude::*;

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

fn fir(x: &[f64], h: &[f64]) -> Vec<f64> {
    (0..x.len())
        .map(|n| (0..h.len().min(n + 1)).map(|k| h[k] * x[n - k]).sum())
        .collect()
}

// ---------------------------------------------------------------------------------------
// Adaptive filters
// ---------------------------------------------------------------------------------------

mod adaptive {
    use super::*;
    use thermite_dsp::adaptive::{Constraint, Fdaf, Lms, LmsKind, Lsl, McFdaf, McNormalization, Normalization, Rls};
    use thermite_dsp::conv::RealFft;
    use thermite_dsp::node::BlockSliceNode;

    const KINDS: [LmsKind; 5] = [LmsKind::Lms, LmsKind::Nlms, LmsKind::SignError, LmsKind::SignData, LmsKind::SignSign];

    // ---- documented panics ----

    #[test]
    #[should_panic(expected = "at least one tap")]
    fn lms_zero_taps_panics() {
        let _ = Lms::<S>::new(0, LmsKind::Lms, 0.1);
    }

    #[test]
    #[should_panic(expected = "too many taps")]
    fn lms_set_taps_too_long_panics() {
        let f = Lms::<S>::new(2, LmsKind::Lms, 0.1);
        let mut buf = vec![0.0; f.buffer_len()];
        f.set_taps(&mut buf, 0, &[1.0, 2.0, 3.0]);
    }

    #[test]
    #[should_panic(expected = "lane out of range")]
    fn lms_set_taps_bad_lane_panics() {
        let f = Lms::<V4>::new(2, LmsKind::Lms, 0.1);
        let mut buf = vec![0.0; f.buffer_len()];
        f.set_taps(&mut buf, 4, &[1.0]);
    }

    #[test]
    #[should_panic(expected = "wrong tap count")]
    fn lms_taps_wrong_len_panics() {
        let f = Lms::<S>::new(2, LmsKind::Lms, 0.1);
        let buf = vec![0.0; f.buffer_len()];
        f.taps(&buf, 0, &mut [0.0; 3]);
    }

    #[test]
    #[should_panic(expected = "whole number of rows")]
    fn lms_run_ragged_panics() {
        let mut f = Lms::<V4>::new(2, LmsKind::Lms, 0.1);
        let mut buf = vec![0.0; f.buffer_len()];
        f.run(&mut buf, &[0.0; 6], &[0.0; 6], &mut [0.0; 6]);
    }

    #[test]
    #[should_panic(expected = "whole number of rows")]
    fn lms_run_mismatched_panics() {
        let mut f = Lms::<S>::new(2, LmsKind::Lms, 0.1);
        let mut buf = vec![0.0; f.buffer_len()];
        f.run(&mut buf, &[0.0; 4], &[0.0; 3], &mut [0.0; 4]);
    }

    #[test]
    #[should_panic(expected = "at least one tap")]
    fn rls_zero_taps_panics() {
        let _ = Rls::<S>::new(0, 0.99, 1.0);
    }

    #[test]
    #[should_panic(expected = "lambda")]
    fn rls_lambda_zero_panics() {
        let _ = Rls::<S>::new(2, 0.0, 1.0);
    }

    #[test]
    #[should_panic(expected = "lambda")]
    fn rls_lambda_above_one_panics() {
        let _ = Rls::<S>::new(2, 1.0000001, 1.0);
    }

    #[test]
    #[should_panic(expected = "lambda")]
    fn rls_lambda_nan_panics() {
        let _ = Rls::<S>::new(2, f64::NAN, 1.0);
    }

    #[test]
    #[should_panic(expected = "delta")]
    fn rls_delta_zero_panics() {
        let _ = Rls::<S>::new(2, 0.99, 0.0);
    }

    #[test]
    #[should_panic(expected = "delta")]
    fn rls_delta_nan_panics() {
        let _ = Rls::<S>::new(2, 0.99, f64::NAN);
    }

    #[test]
    #[should_panic(expected = "whole number of rows")]
    fn rls_run_ragged_panics() {
        let mut f = Rls::<V4>::new(2, 0.99, 1.0);
        let mut buf = vec![0.0; f.buffer_len()];
        f.run(&mut buf, &[0.0; 5], &[0.0; 5], &mut [0.0; 5]);
    }

    #[test]
    #[should_panic(expected = "too many taps")]
    fn rls_set_taps_too_long_panics() {
        let f = Rls::<S>::new(2, 0.99, 1.0);
        let mut buf = vec![0.0; f.buffer_len()];
        f.set_taps(&mut buf, 0, &[0.0; 3]);
    }

    #[test]
    #[should_panic(expected = "at least one stage")]
    fn lsl_zero_len_panics() {
        let _ = Lsl::<S>::new(0, 0.99, 1.0);
    }

    #[test]
    #[should_panic(expected = "lambda")]
    fn lsl_lambda_bad_panics() {
        let _ = Lsl::<S>::new(2, 1.5, 1.0);
    }

    #[test]
    #[should_panic(expected = "delta")]
    fn lsl_delta_bad_panics() {
        let _ = Lsl::<S>::new(2, 0.9, -1.0);
    }

    #[test]
    #[should_panic]
    fn lsl_adapt_orders_wrong_len_panics() {
        let mut f = Lsl::<V4>::new(3, 0.99, 1.0);
        let mut buf = vec![0.0; f.buffer_len()];
        let mut errs = vec![0.0; 3 * 4 - 1];
        f.adapt_orders(&mut buf, V4::ZERO, V4::ZERO, &mut errs);
    }

    #[test]
    #[should_panic(expected = "whole number of rows")]
    fn lsl_run_ragged_panics() {
        let mut f = Lsl::<V4>::new(3, 0.99, 1.0);
        let mut buf = vec![0.0; f.buffer_len()];
        f.run(&mut buf, &[0.0; 7], &[0.0; 7], &mut [0.0; 7]);
    }

    #[test]
    #[should_panic(expected = "nonzero")]
    fn fdaf_zero_block_panics() {
        let _ = Fdaf::<S, RealFft<f64>>::new(RealFft::new(2), 0, 4, Constraint::Full, Normalization::None, 0.1);
    }

    #[test]
    #[should_panic(expected = "nonzero")]
    fn fdaf_zero_len_panics() {
        let _ = Fdaf::<S, RealFft<f64>>::with_real_fft(4, 0, Constraint::Full, Normalization::None, 0.1);
    }

    #[test]
    #[should_panic(expected = "twice the block")]
    fn fdaf_wrong_fft_panics() {
        let _ = Fdaf::<S, RealFft<f64>>::new(RealFft::new(12), 4, 4, Constraint::Full, Normalization::None, 0.1);
    }

    #[test]
    #[should_panic(expected = "beta")]
    fn fdaf_beta_one_panics() {
        let mut f = Fdaf::<S, RealFft<f64>>::with_real_fft(4, 4, Constraint::Full, Normalization::PerBin, 0.1);
        f.set_power_smoothing(1.0);
    }

    #[test]
    #[should_panic(expected = "beta")]
    fn fdaf_beta_negative_panics() {
        let mut f = Fdaf::<S, RealFft<f64>>::with_real_fft(4, 4, Constraint::Full, Normalization::PerBin, 0.1);
        f.set_power_smoothing(-0.1);
    }

    #[test]
    #[should_panic]
    fn fdaf_foreground_weights_without_foreground_panics() {
        let mut f = Fdaf::<S, RealFft<f64>>::with_real_fft(4, 8, Constraint::Full, Normalization::None, 0.1);
        let mut buf = vec![0.0; f.buffer_len()];
        f.foreground_weights(&mut buf, &mut [0.0; 8]);
    }

    #[test]
    #[should_panic]
    fn fdaf_weights_wrong_len_panics() {
        let mut f = Fdaf::<S, RealFft<f64>>::with_real_fft(4, 8, Constraint::Full, Normalization::None, 0.1);
        let mut buf = vec![0.0; f.buffer_len()];
        f.weights(&mut buf, &mut [0.0; 7]);
    }

    #[test]
    #[should_panic]
    fn fdaf_set_weights_too_long_panics() {
        let mut f = Fdaf::<S, RealFft<f64>>::with_real_fft(4, 8, Constraint::Full, Normalization::None, 0.1);
        let mut buf = vec![0.0; f.buffer_len()];
        f.set_weights(&mut buf, &[0.0; 9]);
    }

    #[test]
    #[should_panic(expected = "nonzero")]
    fn mcfdaf_zero_channels_panics() {
        let _ = McFdaf::<S, RealFft<f64>>::with_real_fft(0, 4, 4, Constraint::Full, McNormalization::None, 0.1);
    }

    #[test]
    #[should_panic(expected = "twice the block")]
    fn mcfdaf_wrong_fft_panics() {
        let _ = McFdaf::<S, RealFft<f64>>::new(RealFft::new(6), 2, 4, 4, Constraint::Full, McNormalization::None, 0.1);
    }

    #[test]
    #[should_panic]
    fn mcfdaf_channel_out_of_range_panics() {
        let mut f = McFdaf::<S, RealFft<f64>>::with_real_fft(2, 4, 8, Constraint::Full, McNormalization::None, 0.1);
        let mut buf = vec![0.0; f.buffer_len()];
        f.weights(&mut buf, 2, &mut [0.0; 8]);
    }

    #[test]
    #[should_panic]
    fn mcfdaf_foreground_weights_without_foreground_panics() {
        let mut f = McFdaf::<S, RealFft<f64>>::with_real_fft(2, 4, 8, Constraint::Full, McNormalization::None, 0.1);
        let mut buf = vec![0.0; f.buffer_len()];
        f.foreground_weights(&mut buf, 0, &mut [0.0; 8]);
    }

    // ---- LMS ----

    /// mu = 0 never moves the taps, for every kind (the update adds `0 * g * s`).
    #[test]
    fn lms_mu_zero_keeps_taps_exactly() {
        let mut rng = Rng::new(1);
        let taps = rng.normals(6);
        let x = rng.normals(50);
        let d = rng.normals(50);
        for kind in KINDS {
            let mut f = Lms::<S>::new(6, kind, 0.0);
            let mut buf = vec![0.0; f.buffer_len()];
            f.set_taps(&mut buf, 0, &taps);
            for t in 0..50 {
                f.adapt(&mut buf, S::splat(x[t]), S::splat(d[t]));
            }
            let mut out = vec![0.0; 6];
            f.taps(&buf, 0, &mut out);
            assert_eq!(out, taps, "{kind:?}");
        }
    }

    /// Streaming must not depend on how `run` is chunked, and `reset` + restoring taps
    /// replays bit for bit. All kinds, 4 lanes.
    #[test]
    fn lms_chunking_and_reset_are_bit_exact() {
        let (m, n) = (7, 64);
        let mut rng = Rng::new(2);
        let x = rng.normals(n * 4);
        let d = rng.normals(n * 4);
        let t0 = rng.normals(m);
        for kind in KINDS {
            let mk = || {
                let mut f = Lms::<V4>::new(m, kind, 0.05);
                f.set_leakage(V4::splat(0.01));
                let mut buf = vec![0.0; f.buffer_len()];
                for lane in 0..4 {
                    f.set_taps(&mut buf, lane, &t0);
                }
                (f, buf)
            };
            let (mut f, mut buf) = mk();
            let mut e_all = vec![0.0; n * 4];
            f.run(&mut buf, &x, &d, &mut e_all);
            let (mut g, mut gbuf) = mk();
            let mut e_chunk = vec![0.0; n * 4];
            let mut at = 0;
            for rows in [1usize, 0, 3, 17, 1, 0, 42] {
                let (a, b) = (at * 4, (at + rows) * 4);
                g.run(&mut gbuf, &x[a..b], &d[a..b], &mut e_chunk[a..b]);
                at += rows;
            }
            assert_eq!(at, n);
            assert_eq!(e_all, e_chunk, "{kind:?} chunking");
            assert_eq!(buf, gbuf, "{kind:?} chunking state");
            // reset keeps the taps and clears history. Reload the original taps and the
            // run replays.
            f.reset(&mut buf);
            for lane in 0..4 {
                f.set_taps(&mut buf, lane, &t0);
            }
            let mut e_again = vec![0.0; n * 4];
            f.run(&mut buf, &x, &d, &mut e_again);
            assert_eq!(e_all, e_again, "{kind:?} reset replay");
        }
    }

    /// A NaN stream on lane 1 must not touch the other lanes, for every rule.
    #[test]
    fn lms_lanes_are_independent_under_nan() {
        let (m, n) = (5, 40);
        let mut rng = Rng::new(3);
        let x = rng.normals(n);
        let d = rng.normals(n);
        for kind in KINDS {
            let mut one = Lms::<S>::new(m, kind, 0.1);
            let mut ob = vec![0.0; one.buffer_len()];
            let mut eo = vec![0.0; n];
            one.run(&mut ob, &x, &d, &mut eo);
            let mut four = Lms::<V4>::new(m, kind, 0.1);
            let mut fb = vec![0.0; four.buffer_len()];
            let (mut xr, mut dr) = (vec![0.0; 4 * n], vec![0.0; 4 * n]);
            for t in 0..n {
                for l in 0..4 {
                    xr[4 * t + l] = x[t];
                    dr[4 * t + l] = d[t];
                }
                xr[4 * t + 1] = if t % 3 == 0 { f64::NAN } else { f64::INFINITY };
                dr[4 * t + 1] = f64::NAN;
            }
            let mut e4 = vec![0.0; 4 * n];
            four.run(&mut fb, &xr, &dr, &mut e4);
            for t in 0..n {
                for l in [0usize, 2, 3] {
                    assert_eq!(e4[4 * t + l], eo[t], "{kind:?} t {t} lane {l}");
                }
            }
        }
    }

    /// NLMS with mu in [0, 2] never grows the misalignment (noiseless, delta -> 0):
    /// `||w~+||^2 = ||w~||^2 - (2 mu - mu^2) e^2 / p`. mu = 2 is the edge: the
    /// norm is conserved, not growing.
    #[test]
    fn nlms_misalignment_never_grows_up_to_mu_two() {
        let m = 8;
        let mut rng = Rng::new(4);
        let wo = rng.normals(m);
        let x = rng.normals(2000);
        let d = fir(&x, &wo);
        for mu in [0.5, 1.0, 1.9999, 2.0] {
            let mut f = Lms::<S>::new(m, LmsKind::Nlms, mu);
            let mut buf = vec![0.0; f.buffer_len()];
            let mut prev = f64::INFINITY;
            let mut w = vec![0.0; m];
            for t in 0..2000 {
                f.adapt(&mut buf, S::splat(x[t]), S::splat(d[t]));
                f.taps(&buf, 0, &mut w);
                let mis: f64 = w.iter().zip(&wo).map(|(a, b)| (a - b) * (a - b)).sum();
                // Rounding in the update: a few eps of ||w~|| per sample (and the
                // regularization delta = M eps is a relative 1e-16 shrink of the step).
                assert!(mis <= prev * (1.0 + 1e-12) + 1e-24, "mu {mu} t {t}: {mis} > {prev}");
                prev = mis;
            }
        }
    }

    /// NLMS slightly past the edge (mu = 2.5) diverges only when excited with noise
    /// (e grows): sanity that the edge test above is not vacuous.
    #[test]
    fn nlms_past_the_edge_does_grow() {
        let m = 8;
        let mut rng = Rng::new(5);
        let wo = rng.normals(m);
        let x = rng.normals(400);
        // Noisy target so that e is never zero.
        let d: Vec<f64> = fir(&x, &wo).iter().map(|v| v + 0.01 * rng.normal()).collect();
        let mut f = Lms::<S>::new(m, LmsKind::Nlms, 2.5);
        let mut buf = vec![0.0; f.buffer_len()];
        let mut last = 0.0;
        for t in 0..400 {
            let (_, e) = f.adapt(&mut buf, S::splat(x[t]), S::splat(d[t]));
            last = e.extractv(0).abs();
        }
        assert!(last > 100.0, "mu 2.5 should have blown up, |e| = {last}");
    }

    /// Leaky update with `mu gamma = 1` zeroes the old taps: `w+ = mu e s(x)`, closed form,
    /// every kind, M = 1.
    #[test]
    fn leakage_mu_gamma_one_forgets_taps_completely() {
        let (mu, w0, x, d) = (0.5f64, 3.0f64, 0.7f64, 2.0f64);
        for kind in KINDS {
            let mut f = Lms::<S>::new(1, kind, mu);
            f.set_leakage(S::splat(1.0 / mu));
            f.set_regularization(S::splat(0.0));
            let mut buf = vec![0.0; f.buffer_len()];
            f.set_taps(&mut buf, 0, &[w0]);
            let (y, e) = f.adapt(&mut buf, S::splat(x), S::splat(d));
            assert_eq!(y.extractv(0), w0 * x);
            let e_want = d - w0 * x;
            assert_eq!(e.extractv(0), e_want);
            // g and s per rule
            let sg = |v: f64| if v > 0.0 { 1.0 } else if v < 0.0 { -1.0 } else { 0.0 };
            let (g, s) = match kind {
                LmsKind::Lms => (e_want, x),
                LmsKind::Nlms => (e_want / (x * x), x),
                LmsKind::SignError => (sg(e_want), x),
                LmsKind::SignData => (e_want, sg(x)),
                LmsKind::SignSign => (sg(e_want), sg(x)),
            };
            let want = mu * g * s;
            let mut w = [0.0];
            f.taps(&buf, 0, &mut w);
            // 1 - mu gamma is exactly 0 for mu = 0.5, gamma = 2, and the rest are 1-2 roundings.
            assert!((w[0] - want).abs() <= 4.0 * f64::EPSILON * want.abs(), "{kind:?}: {} vs {want}", w[0]);
        }
    }

    /// Documented: silent / absurd-scale input never makes NaN or infinity in NLMS, even
    /// with delta = 0: zero, subnormal, and overflowing-power regressors.
    #[test]
    fn nlms_extreme_scales_stay_finite() {
        for &(xv, dv) in &[(0.0f64, 1.0f64), (1e-310, 1.0), (1e160, 1.0), (1e200, 1e200), (f64::MIN_POSITIVE, 1e300)] {
            let mut f = Lms::<S>::new(4, LmsKind::Nlms, 1.0);
            f.set_regularization(S::splat(0.0));
            let mut buf = vec![0.0; f.buffer_len()];
            for t in 0..20 {
                let (y, e) = f.adapt(&mut buf, S::splat(xv), S::splat(dv));
                assert!(y.extractv(0).is_finite() && e.extractv(0).is_finite(), "x {xv:e} d {dv:e} t {t}");
            }
            assert!(buf.iter().all(|v| v.is_finite()), "x {xv:e} d {dv:e}: state not finite");
        }
        // f32: power overflows at 1e19, subnormals at 1e-40.
        for &(xv, dv) in &[(1e-40f32, 1.0f32), (1e20, 1.0), (1e30, 1e30), (0.0, 1.0)] {
            let mut f = Lms::<S32>::new(4, LmsKind::Nlms, 1.0);
            f.set_regularization(S32::splat(0.0));
            let mut buf = vec![0.0; f.buffer_len()];
            for t in 0..20 {
                let (y, e) = f.adapt(&mut buf, S32::splat(xv), S32::splat(dv));
                assert!(y.extractv(0).is_finite() && e.extractv(0).is_finite(), "f32 x {xv:e} d {dv:e} t {t}");
            }
        }
    }

    /// Sign rules only ever add `+-mu` per tap per step: after n steps from zero taps,
    /// |w_k| <= n mu (SignSign), and exactly representable.
    #[test]
    fn sign_sign_taps_move_in_quanta_of_mu() {
        let mu = 0.25;
        let mut rng = Rng::new(6);
        let x = rng.normals(100);
        let d = rng.normals(100);
        let mut f = Lms::<S>::new(3, LmsKind::SignSign, mu);
        let mut buf = vec![0.0; f.buffer_len()];
        for t in 0..100 {
            f.adapt(&mut buf, S::splat(x[t]), S::splat(d[t]));
        }
        let mut w = vec![0.0; 3];
        f.taps(&buf, 0, &mut w);
        for v in w {
            let q = v / mu;
            assert_eq!(q, q.round(), "tap {v} is not a multiple of mu");
            assert!(q.abs() <= 100.0);
        }
    }

    // ---- RLS ----

    /// M = 1 closed form: `P^{-1}(n) = lambda^{n+1} delta + sum_k lambda^{n-k} x_k^2`,
    /// `w(n) = (sum_k lambda^{n-k} x_k d_k) / P^{-1}(n)`, since the regularizer starts at delta
    /// and decays with lambda (the prior `delta I` is weighted like a sample at time -1).
    /// Includes lambda = 1 and tiny lambda. 4 lanes with different lambdas are not
    /// possible (lambda is shared), so each lambda gets its own run.
    #[test]
    fn rls_one_tap_closed_form() {
        let mut rng = Rng::new(7);
        let n = 300;
        let x = rng.normals(n);
        let d: Vec<f64> = x.iter().map(|v| 0.8 * v + 0.3 * rng.normal()).collect();
        for lambda in [1.0, 0.999, 0.9, 0.5, 1e-2] {
            let delta = 0.37;
            let mut f = Rls::<V4>::new(1, lambda, delta);
            let mut buf = vec![0.0; f.buffer_len()];
            let (mut pinv, mut b) = (delta, 0.0f64);
            let mut worst = 0.0f64;
            for t in 0..n {
                let (y, e) = f.adapt(&mut buf, V4::splat(x[t]), V4::splat(d[t]));
                let w_prev = if t == 0 { 0.0 } else { b / pinv };
                // The a priori output uses the taps before this sample.
                assert!((y.extractv(2) - w_prev * x[t]).abs() <= 1e-9 * (1.0 + (w_prev * x[t]).abs()), "y lambda {lambda} t {t}");
                assert!((e.extractv(3) - (d[t] - w_prev * x[t])).abs() <= 1e-9 * (1.0 + e.extractv(3).abs()));
                pinv = lambda * pinv + x[t] * x[t];
                b = lambda * b + x[t] * d[t];
                let mut w = [0.0];
                f.taps(&buf, 1, &mut w);
                worst = worst.max((w[0] - b / pinv).abs());
            }
            println!("rls 1 tap lambda {lambda}: worst {worst:.2e}");
            // Condition is tiny (scalar), so the recursion contracts. 1e-9 absolute.
            assert!(worst < 1e-9, "lambda {lambda}: {worst}");
        }
    }

    /// Chunked `run` equals sample-by-sample for Rls and Lsl (any split, empty
    /// chunks), and a NaN lane does not poison its neighbours (the clamp/max/min
    /// in the factor update are per lane).
    #[test]
    fn rls_lsl_chunking_and_lane_isolation() {
        let (m, n) = (4, 120);
        let mut rng = Rng::new(8);
        let x = rng.normals(n * 4);
        let d = rng.normals(n * 4);
        let mut xn = x.clone();
        let mut dn = d.clone();
        for t in 0..n {
            xn[4 * t + 2] = f64::NAN;
            dn[4 * t + 2] = f64::INFINITY;
        }
        let rls_run = |x: &[f64], d: &[f64], splits: &[usize]| {
            let mut f = Rls::<V4>::new(m, 0.98, 0.1);
            let mut buf = vec![0.0; f.buffer_len()];
            let mut e = vec![0.0; x.len()];
            let mut at = 0;
            for &r in splits {
                f.run(&mut buf, &x[at * 4..(at + r) * 4], &d[at * 4..(at + r) * 4], &mut e[at * 4..(at + r) * 4]);
                at += r;
            }
            e
        };
        let lsl_run = |x: &[f64], d: &[f64], splits: &[usize]| {
            let mut f = Lsl::<V4>::new(m, 0.98, 0.1);
            let mut buf = vec![0.0; f.buffer_len()];
            let mut e = vec![0.0; x.len()];
            let mut at = 0;
            for &r in splits {
                f.run(&mut buf, &x[at * 4..(at + r) * 4], &d[at * 4..(at + r) * 4], &mut e[at * 4..(at + r) * 4]);
                at += r;
            }
            e
        };
        let whole = [n];
        let split = [0usize, 1, 0, 50, 68, 1, 0];
        assert_eq!(split.iter().sum::<usize>(), n);
        for (name, run) in [("rls", &rls_run as &dyn Fn(&[f64], &[f64], &[usize]) -> Vec<f64>), ("lsl", &lsl_run)] {
            let a = run(&x, &d, &whole);
            let b = run(&x, &d, &split);
            assert_eq!(a, b, "{name} chunking");
            let c = run(&xn, &dn, &split);
            for t in 0..n {
                for l in [0usize, 1, 3] {
                    assert_eq!(a[4 * t + l], c[4 * t + l], "{name} lane {l} t {t} poisoned by lane 2");
                }
            }
        }
    }

    /// Rls with collinear (constant) regressor and lambda = 1 equals the regularized
    /// normal equations `(delta I + sum u u^T) w = sum u d` solved directly.
    #[test]
    fn rls_constant_input_matches_regularized_normal_equations() {
        let (m, n, delta) = (3usize, 60usize, 0.05f64);
        let x = vec![1.5; n];
        let d: Vec<f64> = (0..n).map(|t| 2.0 * x[t] + 0.1 * (t as f64).sin()).collect();
        let mut f = Rls::<S>::new(m, 1.0, delta);
        let mut buf = vec![0.0; f.buffer_len()];
        for t in 0..n {
            f.adapt(&mut buf, S::splat(x[t]), S::splat(d[t]));
        }
        let mut w = vec![0.0; m];
        f.taps(&buf, 0, &mut w);
        // normal equations
        let mut a = vec![vec![0.0; m + 1]; m];
        for i in 0..m {
            a[i][i] = delta;
        }
        for t in 0..n {
            let u: Vec<f64> = (0..m).map(|k| if t >= k { x[t - k] } else { 0.0 }).collect();
            for i in 0..m {
                for j in 0..m {
                    a[i][j] += u[i] * u[j];
                }
                a[i][m] += u[i] * d[t];
            }
        }
        for c in 0..m {
            let p = (c..m).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs())).unwrap();
            a.swap(c, p);
            for r in c + 1..m {
                let f = a[r][c] / a[c][c];
                for k in c..=m {
                    a[r][k] -= f * a[c][k];
                }
            }
        }
        let mut sol = vec![0.0; m];
        for c in (0..m).rev() {
            let s: f64 = (c + 1..m).map(|k| a[c][k] * sol[k]).sum();
            sol[c] = (a[c][m] - s) / a[c][c];
        }
        let worst = w.iter().zip(&sol).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        println!("rls constant input: worst tap error {worst:.2e}");
        // cond(delta I + sum uu^T) ~ (n m 2.25) / delta = 4e3 / 0.05 ~ 1e5 * 1e-16 * ||w||.
        assert!(worst < 1e-9, "{worst}");
    }

    /// Reset of Rls: restarts the problem. Replaying the same data from the same taps
    /// gives the same bits.
    #[test]
    fn rls_lsl_reset_replays_bit_for_bit() {
        let n = 80;
        let mut rng = Rng::new(9);
        let x = rng.normals(n);
        let d = rng.normals(n);
        let mut f = Rls::<S>::new(3, 0.95, 0.2);
        let mut buf = vec![0.0; f.buffer_len()];
        let mut e1 = vec![0.0; n];
        f.run(&mut buf, &x, &d, &mut e1);
        f.reset(&mut buf);
        f.set_taps(&mut buf, 0, &[]);
        let mut e2 = vec![0.0; n];
        f.run(&mut buf, &x, &d, &mut e2);
        assert_eq!(e1, e2, "rls");

        let mut g = Lsl::<S>::new(3, 0.95, 0.2);
        let mut gbuf = vec![0.0; g.buffer_len()];
        let mut e1 = vec![0.0; n];
        g.run(&mut gbuf, &x, &d, &mut e1);
        g.reset(&mut gbuf);
        let mut e2 = vec![0.0; n];
        g.run(&mut gbuf, &x, &d, &mut e2);
        assert_eq!(e1, e2, "lsl");
    }

    /// Long lambda = 1 runs (growing window) stay finite, silence included, in both
    /// precisions, for Rls and Lsl, and `run_p` under the default policy agrees with `run`.
    #[test]
    fn rls_lsl_lambda_one_long_runs_stay_finite() {
        let mut rng = Rng::new(10);
        let n = 30_000;
        let x = rng.normals(n);
        let d: Vec<f64> = x.iter().map(|v| 0.5 * v + 0.1 * rng.normal()).collect();
        // Silence first then signal, then more silence.
        let mut xs = vec![0.0; 5000];
        xs.extend_from_slice(&x);
        xs.extend(vec![0.0; 5000]);
        let mut ds = vec![1.0; 5000];
        ds.extend_from_slice(&d);
        ds.extend(vec![-1.0; 5000]);
        let mut r = Rls::<S>::new(4, 1.0, 1e-3);
        let mut rb = vec![0.0; r.buffer_len()];
        let mut l = Lsl::<S>::new(4, 1.0, 1e-3);
        let mut lb = vec![0.0; l.buffer_len()];
        let (mut er, mut el) = (vec![0.0; xs.len()], vec![0.0; xs.len()]);
        r.run(&mut rb, &xs, &ds, &mut er);
        l.run(&mut lb, &xs, &ds, &mut el);
        assert!(er.iter().all(|v| v.is_finite()) && rb.iter().all(|v| v.is_finite()), "rls f64");
        assert!(el.iter().all(|v| v.is_finite()) && lb.iter().all(|v| v.is_finite()), "lsl f64");
        let mut w = [0.0; 4];
        r.taps(&rb, 0, &mut w);
        // Weights after trailing silence are held (no data): still ~ [0.5, 0, 0, 0] from the
        // main block (5000 silent samples with d = -1 push nothing: x = 0 rows are zero).
        assert!((w[0] - 0.5).abs() < 5e-3, "rls f64 w0 {}", w[0]);

        let xs32: Vec<f32> = xs.iter().map(|&v| v as f32).collect();
        let ds32: Vec<f32> = ds.iter().map(|&v| v as f32).collect();
        let mut r = Rls::<S32>::new(4, 1.0, 1e-3);
        let mut rb = vec![0.0f32; r.buffer_len()];
        let mut l = Lsl::<S32>::new(4, 1.0, 1e-3);
        let mut lb = vec![0.0f32; l.buffer_len()];
        let (mut er, mut el) = (vec![0.0f32; xs.len()], vec![0.0f32; xs.len()]);
        r.run(&mut rb, &xs32, &ds32, &mut er);
        l.run(&mut lb, &xs32, &ds32, &mut el);
        assert!(er.iter().all(|v| v.is_finite()) && rb.iter().all(|v| v.is_finite()), "rls f32");
        assert!(el.iter().all(|v| v.is_finite()), "lsl f32");
    }

    /// Lsl `run_p` with the default policy equals `run`.
    #[test]
    fn lsl_run_p_default_equals_run() {
        use thermite_dsp::policy::DefaultDspPolicy as P;
        let n = 100;
        let mut rng = Rng::new(11);
        let x = rng.normals(n * 4);
        let d = rng.normals(n * 4);
        let mut a = Lsl::<V4>::new(5, 0.97, 0.1);
        let mut ab = vec![0.0; a.buffer_len()];
        let mut ea = vec![0.0; n * 4];
        a.run(&mut ab, &x, &d, &mut ea);
        let mut b = Lsl::<V4>::new(5, 0.97, 0.1);
        let mut bb = vec![0.0; b.buffer_len()];
        let mut eb = vec![0.0; n * 4];
        b.run_p::<P>(&mut bb, &x, &d, &mut eb);
        assert_eq!(ea, eb);
    }

    // ---- unchecked forms: bit-identical to the checked ones ----

    fn bits<V: FloatVector<Element = f64>>(v: V) -> Vec<u64> {
        let mut o = vec![0.0; V::LANES];
        v.copy_to_slice(&mut o);
        o.iter().map(|x| x.to_bits()).collect()
    }

    fn rows<V: FloatVector<Element = f64>>(x: &[f64], t: usize) -> V {
        V::from_slice(&x[t * V::LANES..][..V::LANES])
    }

    fn lms_unchecked_matches<V: FloatVector<Element = f64>>() {
        let (m, n) = (5, 40);
        let mut rng = Rng::new(31);
        let x = rng.normals(n * V::LANES);
        let d = rng.normals(n * V::LANES);
        for kind in KINDS {
            let (mut a, mut b) = (Lms::<V>::new(m, kind, 0.1), Lms::<V>::new(m, kind, 0.1));
            let (mut ab, mut bb) = (vec![0.0; a.buffer_len()], vec![0.0; b.buffer_len()]);
            for t in 0..n {
                let (xv, dv) = (rows::<V>(&x, t), rows::<V>(&d, t));
                if t % 4 == 3 {
                    let ya = a.filter(&mut ab, xv);
                    // SAFETY: `bb` holds `buffer_len()` elements.
                    let yb = unsafe { b.filter_unchecked(&mut bb, xv) };
                    assert_eq!(bits(ya), bits(yb), "{kind:?} filter t {t}");
                } else {
                    let (ya, ea) = a.adapt(&mut ab, xv, dv);
                    // SAFETY: as above.
                    let (yb, eb) = unsafe { b.adapt_unchecked(&mut bb, xv, dv) };
                    assert_eq!((bits(ya), bits(ea)), (bits(yb), bits(eb)), "{kind:?} adapt t {t}");
                }
            }
            assert_eq!(ab, bb, "{kind:?} buffers");
        }
    }

    #[test]
    fn lms_unchecked_matches_checked() {
        lms_unchecked_matches::<V4>();
        lms_unchecked_matches::<S>();
    }

    fn rls_unchecked_matches<V: FloatVector<Element = f64>>() {
        let (m, n) = (4, 40);
        let mut rng = Rng::new(32);
        let x = rng.normals(n * V::LANES);
        let d = rng.normals(n * V::LANES);
        let (mut a, mut b) = (Rls::<V>::new(m, 0.97, 0.1), Rls::<V>::new(m, 0.97, 0.1));
        let (mut ab, mut bb) = (vec![0.0; a.buffer_len()], vec![0.0; b.buffer_len()]);
        for t in 0..n {
            // A mid-run reset re-initializes `S` on the next sample.
            if t == n / 2 {
                a.reset(&mut ab);
                b.reset(&mut bb);
            }
            let (xv, dv) = (rows::<V>(&x, t), rows::<V>(&d, t));
            let (ya, ea) = a.adapt(&mut ab, xv, dv);
            // SAFETY: `bb` holds `buffer_len()` elements.
            let (yb, eb) = unsafe { b.adapt_unchecked(&mut bb, xv, dv) };
            assert_eq!((bits(ya), bits(ea)), (bits(yb), bits(eb)), "t {t}");
        }
        assert_eq!(ab, bb);
    }

    #[test]
    fn rls_unchecked_matches_checked() {
        rls_unchecked_matches::<V4>();
        rls_unchecked_matches::<S>();
    }

    fn lsl_unchecked_matches<V: FloatVector<Element = f64>>() {
        use thermite_dsp::policy::DefaultDspPolicy as P;
        let (m, n) = (5, 40);
        let mut rng = Rng::new(33);
        let x = rng.normals(n * V::LANES);
        let d = rng.normals(n * V::LANES);
        let mut f: [Lsl<V>; 4] = [Lsl::<V>::new(m, 0.97, 0.1); 4];
        let mut bufs: [Vec<f64>; 4] = core::array::from_fn(|_| vec![0.0; f[0].buffer_len()]);
        for t in 0..n {
            let (xv, dv) = (rows::<V>(&x, t), rows::<V>(&d, t));
            let [a, b, c, e] = &mut f;
            let [ab, bb, cb, eb] = &mut bufs;
            let ra = a.adapt(ab, xv, dv);
            let rc = c.adapt_p::<P>(cb, xv, dv);
            // SAFETY: every buffer holds `buffer_len()` elements.
            let (rb, re) = unsafe { (b.adapt_unchecked(bb, xv, dv), e.adapt_unchecked_p::<P>(eb, xv, dv)) };
            for (name, r) in [("adapt_unchecked", rb), ("adapt_p", rc), ("adapt_unchecked_p", re)] {
                assert_eq!((bits(ra.0), bits(ra.1)), (bits(r.0), bits(r.1)), "{name} t {t}");
            }
        }
        for g in &bufs[1..] {
            assert_eq!(&bufs[0], g);
        }
    }

    #[test]
    fn lsl_unchecked_matches_checked() {
        lsl_unchecked_matches::<V4>();
        lsl_unchecked_matches::<S>();
    }

    // ---- FDAF ----

    const CONSTRAINTS: [Constraint; 3] = [Constraint::Full, Constraint::Alternating, Constraint::None];

    fn fd_blocks<V: FloatVector<Element = f64>, N: BlockSliceNode<V>>(f: &mut N, buf: &mut [f64], x: &[f64], d: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let b = f.block();
        let (mut e, mut y) = (vec![0.0; x.len()], vec![0.0; x.len()]);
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

    /// Silence in x: the gradient is exactly zero for every constraint and normalization,
    /// so weights stay exactly zero, y = 0, e = d, and nothing is NaN. Block sizes 1, 2,
    /// 3 (odd, FFT length 6), partitions 1 and 3, len < block.
    #[test]
    fn fdaf_zero_input_keeps_weights_zero() {
        let mut rng = Rng::new(12);
        for &(b, len) in &[(1usize, 1usize), (1, 4), (2, 5), (3, 3), (4, 3), (4, 12), (5, 11)] {
            for c in CONSTRAINTS {
                for n in [Normalization::None, Normalization::PerBin] {
                    for mu in [0.0, 0.5, 2.0] {
                        let mut f = Fdaf::<V4, RealFft<f64>>::with_real_fft(b, len, c, n, mu);
                        let mut buf = vec![0.0; f.buffer_len()];
                        let nb = 12;
                        let x = vec![0.0; nb * b];
                        let d = rng.normals(nb * b);
                        let (e, y) = fd_blocks::<V4, _>(&mut f, &mut buf, &x, &d);
                        assert!(y.iter().all(|&v| v == 0.0), "b {b} len {len} {c:?} {n:?}: y");
                        assert_eq!(e, d, "b {b} len {len} {c:?} {n:?}");
                        let mut w = vec![1.0; f.len()];
                        f.weights(&mut buf, &mut w);
                        assert!(w.iter().all(|&v| v == 0.0), "b {b} len {len} {c:?} {n:?}: weights {w:?}");
                    }
                }
            }
        }
    }

    /// mu = 0: output is the fixed filter's convolution regardless of d, weights unchanged.
    #[test]
    fn fdaf_mu_zero_is_a_fixed_filter() {
        let (b, len, nb) = (4, 10, 20);
        let mut rng = Rng::new(13);
        let h = rng.normals(len);
        let x = rng.normals(nb * b);
        let d = rng.normals(nb * b);
        for c in CONSTRAINTS {
            for n in [Normalization::None, Normalization::PerBin] {
                let mut f = Fdaf::<V4, RealFft<f64>>::with_real_fft(b, len, c, n, 0.0);
                let mut buf = vec![0.0; f.buffer_len()];
                f.set_weights(&mut buf, &h);
                let (e, y) = fd_blocks::<V4, _>(&mut f, &mut buf, &x, &d);
                let want = fir(&x, &h);
                let worst = (0..x.len()).map(|t| (y[t] - want[t]).abs()).fold(0.0, f64::max);
                // sum of 12 taps of N(0,1)^2 products, FFT rounding ~ 1e-15 * 20
                assert!(worst < 1e-12, "{c:?} {n:?}: {worst}");
                assert!((0..x.len()).all(|t| (e[t] - (d[t] - y[t])).abs() < 1e-12));
                let mut w = vec![0.0; f.len()];
                f.weights(&mut buf, &mut w);
                let ww = (0..len).map(|k| (w[k] - h[k]).abs()).fold(0.0, f64::max);
                assert!(ww < 1e-13, "{c:?} {n:?} weights {ww}");
                assert!(w[len..].iter().all(|v| v.abs() < 1e-13));
            }
        }
    }

    /// Block = 1 (FFT length 2) must work and agree with the time-domain filter for a
    /// fixed weight set, f32 and f64.
    #[test]
    fn fdaf_block_one_and_f32() {
        let mut rng = Rng::new(14);
        let h = rng.normals(5);
        let x = rng.normals(40);
        let d = rng.normals(40);
        let mut f = Fdaf::<S, RealFft<f64>>::with_real_fft(1, 5, Constraint::Full, Normalization::None, 0.0);
        let mut buf = vec![0.0; f.buffer_len()];
        f.set_weights(&mut buf, &h);
        let (_, y) = fd_blocks::<S, _>(&mut f, &mut buf, &x, &d);
        let want = fir(&x, &h);
        let worst = (0..40).map(|t| (y[t] - want[t]).abs()).fold(0.0, f64::max);
        assert!(worst < 1e-13, "block 1 f64 {worst}");

        let mut f = Fdaf::<F8, RealFft<f32>>::with_real_fft(4, 9, Constraint::Alternating, Normalization::PerBin, 0.5);
        let mut buf = vec![0.0f32; f.buffer_len()];
        let (mut inp, mut out) = (vec![0.0f32; 8], vec![0.0f32; 8]);
        for k in 0..30 {
            for t in 0..4 {
                inp[2 * t] = 0.0;
                inp[2 * t + 1] = rng.normal() as f32;
            }
            f.process(&mut buf, &inp, &mut out);
            assert!(out.iter().all(|v| v.is_finite()), "block {k}");
        }
    }

    /// Foreground filter on silence and on a mu = 0 filter never changes the outputs:
    /// foreground weights equal the background's (both zero).
    #[test]
    fn fdaf_foreground_zero_input_is_finite() {
        let (b, len) = (4, 8);
        let mut rng = Rng::new(15);
        for c in CONSTRAINTS {
            let mut f = Fdaf::<V4, RealFft<f64>>::with_real_fft(b, len, c, Normalization::PerBin, 1.0).with_foreground();
            let mut buf = vec![0.0; f.buffer_len()];
            let x = vec![0.0; 40 * b];
            let d = rng.normals(40 * b);
            let (e, y) = fd_blocks::<V4, _>(&mut f, &mut buf, &x, &d);
            assert!(e.iter().chain(&y).all(|v| v.is_finite()), "{c:?}");
            assert_eq!(e, d);
            let mut w = vec![1.0; len];
            f.foreground_weights(&mut buf, &mut w);
            assert!(w.iter().all(|&v| v == 0.0), "{c:?}");
        }
    }

    // ---- McFdaf ----

    /// Zero input and exactly collinear channels (identical, scaled copies, one channel
    /// zero) for every constraint x normalization stay finite in f64, and zero input
    /// leaves the weights exactly zero.
    #[test]
    fn mcfdaf_zero_and_collinear_inputs_stay_finite() {
        let (b, len, nb, ch) = (8, 16, 80, 3);
        let mut rng = Rng::new(16);
        let base = rng.normals(nb * b);
        let d = rng.normals(nb * b);
        let chans: Vec<Vec<f64>> = vec![base.clone(), base.iter().map(|v| 2.0 * v).collect(), vec![0.0; nb * b]];
        for c in CONSTRAINTS {
            for (mn, mu) in [(McNormalization::None, 0.01), (McNormalization::Diagonal, 0.5), (McNormalization::Full, 0.5), (McNormalization::Full, 2.0)] {
                for fg in [false, true] {
                    let mut f = McFdaf::<V4, RealFft<f64>>::with_real_fft(ch, b, len, c, mn, mu);
                    if fg {
                        f = f.with_foreground();
                    }
                    let mut buf = vec![0.0; f.buffer_len()];
                    let (mut e, mut y) = (vec![0.0; nb * b], vec![0.0; nb * b]);
                    mc_run(&mut f, &mut buf, &chans, &d, &mut e, &mut y);
                    assert!(e.iter().chain(&y).all(|v| v.is_finite()), "collinear {c:?} {mn:?} mu {mu} fg {fg}");
                    assert!(buf.iter().all(|v| v.is_finite()), "collinear state {c:?} {mn:?} mu {mu} fg {fg}");

                    let mut z = McFdaf::<V4, RealFft<f64>>::with_real_fft(ch, b, len, c, mn, mu);
                    if fg {
                        z = z.with_foreground();
                    }
                    let mut zb = vec![0.0; z.buffer_len()];
                    let zeros = vec![vec![0.0; nb * b]; ch];
                    mc_run(&mut z, &mut zb, &zeros, &d, &mut e, &mut y);
                    assert_eq!(e, d, "zero {c:?} {mn:?} mu {mu} fg {fg}");
                    let mut w = vec![0.0; len];
                    for k in 0..ch {
                        z.weights(&mut zb, k, &mut w);
                        assert!(w.iter().all(|&v| v == 0.0), "zero {c:?} {mn:?} ch {k}");
                    }
                }
            }
        }
    }

    fn mc_run(f: &mut McFdaf<V4, RealFft<f64>>, buf: &mut [f64], xs: &[Vec<f64>], d: &[f64], e: &mut [f64], y: &mut [f64]) {
        let b = f.block();
        let ch = xs.len();
        let (mut inp, mut out) = (vec![0.0; (ch + 1) * b], vec![0.0; 2 * b]);
        for k in 0..d.len() / b {
            for t in 0..b {
                for c in 0..ch {
                    inp[(ch + 1) * t + c] = xs[c][k * b + t];
                }
                inp[(ch + 1) * t + ch] = d[k * b + t];
            }
            f.process(buf, &inp, &mut out);
            for t in 0..b {
                e[k * b + t] = out[2 * t];
                y[k * b + t] = out[2 * t + 1];
            }
        }
    }
}

// ---------------------------------------------------------------------------------------
// Comms
// ---------------------------------------------------------------------------------------

mod comms {
    use super::*;
    use thermite_dsp::comms::{
        Agc, CarrierLoop, CostasBpsk, DecisionAngleBpsk, DecisionAngleQpsk, DecisionBpsk, DecisionQpsk, Fll, Nco, PhaseDetector, Pll,
        loop_gains, mth_power_frequency, mth_power_phase, ratio_word,
    };
    use thermite_dsp::node::Node;

    const PI: f64 = std::f64::consts::PI;

    // ---- Nco ----

    #[test]
    #[should_panic(expected = "zero denominator")]
    fn ratio_word_zero_den_panics() {
        let _ = ratio_word::<S>(1, 0);
    }

    /// `ratio_word` is round-half-up of `num 2^64 / den` modulo `2^64` (f64 lanes). Reference: with
    /// `num = q den + r` (Euclidean), `q 2^64` vanishes mod `2^64`, so the word is round-half-up of
    /// `r 2^64 / den`, by restoring long division of `r` (< den <= 2^64) over 64 bits. Extreme
    /// numerators push `num << 64` to the top of i128, where `2 n + d` overflows.
    // Regression: `2 * n + d` overflows i128 for |num| near 2^63 at f64 width (nco.rs:83)
    #[test]
    fn ratio_word_extreme_operands() {
        let want = |num: i64, den: u64| -> u64 {
            let d = den as u128;
            let mut rem = (num as i128).rem_euclid(den as i128) as u128;
            let mut q: u64 = 0;
            for _ in 0..64 {
                rem <<= 1;
                q <<= 1;
                if rem >= d {
                    rem -= d;
                    q |= 1;
                }
            }
            if 2 * rem >= d { q.wrapping_add(1) } else { q }
        };
        for &(num, den) in &[
            (i64::MAX, 3u64),
            (i64::MIN, 3),
            (i64::MAX, u64::MAX),
            (i64::MIN, u64::MAX),
            (-1, u64::MAX),
            (1, 7),
            (-5, 12),
            (i64::MAX, 1),
            (i64::MIN, 1),
            (123456789, 1 << 40),
        ] {
            let got = ratio_word::<S>(num, den);
            assert_eq!(got, want(num, den), "num {num} den {den}");
        }
    }

    /// Exact words of simple ratios, both widths.
    #[test]
    fn ratio_word_simple_values() {
        assert_eq!(ratio_word::<S>(1, 2), 1u64 << 63);
        assert_eq!(ratio_word::<S>(-1, 4), 3u64 << 62);
        assert_eq!(ratio_word::<S>(5, 4), 1u64 << 62);
        assert_eq!(ratio_word::<S>(7, 7), 0);
        assert_eq!(ratio_word::<S32>(1, 2), 1u32 << 31);
        assert_eq!(ratio_word::<S32>(-1, 4), 3u32 << 30);
        // 2^32 / 3 = 1431655765.33 -> 1431655765, 2 * 2^32 / 3 = 2863311530.67 -> 2863311531.
        assert_eq!(ratio_word::<S32>(1, 3), 1431655765);
        assert_eq!(ratio_word::<S32>(2, 3), 2863311531);
        assert_eq!(ratio_word::<S32>(1, 1 << 40), 0);
    }

    /// Phase words at the top of the range stay below one cycle (a conversion that rounded to nearest
    /// would give 1.0), the frequency word 2^(W-1) reads as -1/2, and wrap / `adjust_phase` are exact.
    #[test]
    fn nco_word_extremes() {
        macro_rules! check {
            ($v:ty, $w:ty, $bits:expr) => {{
                type B = <$v as FloatVectorWithBits>::Bits;
                let top: $w = <$w>::MAX;
                let n = Nco::<$v>::from_words(B::splat(0), B::splat(top));
                let ph = n.phase().extractv(0);
                assert!((0.99..1.0).contains(&ph), "phase {ph}");
                let (c, s) = n.cos_sin();
                let (c, s) = (c.extractv(0) as f64, s.extractv(0) as f64);
                assert!((c * c + s * s - 1.0).abs() < 1e-6);
                let half = (1 as $w) << ($bits - 1);
                let n = Nco::<$v>::from_words(B::splat(half), B::splat(0));
                assert_eq!(n.frequency().extractv(0) as f64, -0.5);
                let mut m = Nco::<$v>::new(<$v>::splat(0.5), <$v>::splat(0.5));
                assert_eq!(m.increment().extractv(0), half);
                assert_eq!(m.phase_word().extractv(0), half);
                m.step();
                assert_eq!(m.phase_word().extractv(0), 0, "wraps");
                m.adjust_phase(<$v>::splat(-0.25));
                assert_eq!(m.phase_word().extractv(0), (3 as $w) << ($bits - 2));
                // Any frequency is reduced to one cycle: 7.25 == 0.25 == -3.75.
                let a = Nco::<$v>::new(<$v>::splat(7.25), <$v>::ZERO);
                let b = Nco::<$v>::new(<$v>::splat(-3.75), <$v>::ZERO);
                assert_eq!(a.increment().extractv(0), (1 as $w) << ($bits - 2));
                assert_eq!(b.increment().extractv(0), (1 as $w) << ($bits - 2));
            }};
        }
        check!(S, u64, 64);
        check!(S32, u32, 32);
    }

    /// Frequencies below half a word quantum round to zero. A NaN lane does not move the
    /// others' words.
    #[test]
    fn nco_tiny_and_nan_lanes() {
        let n = Nco::<S>::new(S::splat(2f64.powi(-66)), S::ZERO);
        assert_eq!(n.increment().extractv(0), 0);
        let n = Nco::<S32>::new(S32::splat(2f32.powi(-34)), S32::ZERO);
        assert_eq!(n.increment().extractv(0), 0);
        let freq = V4::from_slice(&[0.125, f64::NAN, -0.25, 0.375]);
        let n = Nco::<V4>::new(freq, V4::ZERO);
        let w = n.increment();
        assert_eq!(w.extractv(0), 1u64 << 61);
        assert_eq!(w.extractv(2), 3u64 << 62);
        assert_eq!(w.extractv(3), 3u64 << 61);
    }

    /// Nco as a Node is a source (input ignored), cos(2 pi k / 4). Node::reset returns to
    /// phase 0.
    #[test]
    fn nco_node_is_a_source() {
        let mut n = Nco::<S>::new(S::splat(0.25), S::ZERO);
        for k in 0..8 {
            let v = n.tick(S::splat(123.0)).extractv(0);
            let want = [1.0, 0.0, -1.0, 0.0][k % 4];
            assert!((v - want).abs() < 1e-15, "k {k}: {v}");
        }
        Node::reset(&mut n);
        assert!((n.tick(S::ZERO).extractv(0) - 1.0).abs() < 1e-15);
    }

    // ---- AGC ----

    /// mu = 1, avg = 1: the log gain error is removed in one step, so the second output has exactly the
    /// target modulus, from any starting gain and amplitude.
    // Regression: avg = 1 computes power as (p - power) + power, losing p when p << previous power (gain jumps to max)
    #[test]
    fn agc_mu_one_converges_in_one_step() {
        for &g0 in &[1e-30, 1.0, 1e30] {
            for &a in &[1e-5, 1.0, 1e5] {
                let target = 0.7;
                let mut agc = Agc::<S>::new(S::splat(target), S::splat(1.0), S::splat(1.0), S::splat(g0), S::splat(1e300));
                agc.tick_iq(S::splat(a), S::splat(0.0));
                let (yr, yi) = agc.tick_iq(S::splat(a), S::splat(0.0));
                let m = (yr.extractv(0).powi(2) + yi.extractv(0).powi(2)).sqrt();
                // ln g1 = ln(R/A) to a few ulps of |ln g0| ~ 70, then exp: relative ~ 70 * 2e-16 * few.
                assert!((m / target - 1.0).abs() < 1e-13, "g0 {g0} a {a}: {m}");
            }
        }
    }

    /// Silence raises the gain to `max_gain` and holds there without overflow. The signal
    /// then brings it back. Both precisions.
    #[test]
    fn agc_silence_clamps_at_max_gain_and_recovers() {
        let mut agc = Agc::<S>::new(S::splat(1.0), S::splat(0.5), S::splat(0.1), S::splat(1.0), S::splat(1000.0));
        for _ in 0..2000 {
            let (r, i) = agc.tick_iq(S::ZERO, S::ZERO);
            assert!(r.extractv(0) == 0.0 && i.extractv(0) == 0.0);
        }
        let g = agc.gain().extractv(0);
        assert!((g / 1000.0 - 1.0).abs() < 1e-12, "gain {g}");
        let mut last = 0.0;
        for _ in 0..400 {
            let (r, i) = agc.tick_iq(S::splat(1.0), S::ZERO);
            last = (r.extractv(0).powi(2) + i.extractv(0).powi(2)).sqrt();
            assert!(last.is_finite());
        }
        assert!((last - 1.0).abs() < 1e-3, "recovered level {last}");
        let mut agc = Agc::<S32>::new(S32::splat(1.0), S32::splat(0.5), S32::splat(0.1), S32::splat(1.0), S32::splat(1000.0));
        for _ in 0..2000 {
            agc.tick_iq(S32::ZERO, S32::ZERO);
        }
        let g = agc.gain().extractv(0);
        assert!((g / 1000.0 - 1.0).abs() < 1e-4, "f32 gain {g}");
    }

    /// One absurdly large sample (the power overflows) must not poison the loop: afterwards the AGC
    /// settles again on a normal signal. f64 at 1e200, f32 at 1e30.
    // Regression: power overflow to +inf makes `avg * (p - power) + power` = inf - inf = NaN and the gain stays NaN
    #[test]
    fn agc_survives_a_power_overflow() {
        let mut agc = Agc::<S>::new(S::splat(1.0), S::splat(0.5), S::splat(0.5), S::splat(1.0), S::splat(1e6));
        agc.tick_iq(S::splat(1e200), S::ZERO);
        let mut last = f64::NAN;
        for _ in 0..500 {
            let (r, _) = agc.tick_iq(S::splat(1.0), S::ZERO);
            last = r.extractv(0);
        }
        assert!(last.is_finite() && (last.abs() - 1.0).abs() < 0.2, "f64 after overflow: {last}");
        let mut agc = Agc::<S32>::new(S32::splat(1.0), S32::splat(0.5), S32::splat(0.5), S32::splat(1.0), S32::splat(1e6));
        agc.tick_iq(S32::splat(1e30), S32::ZERO);
        let mut last = f32::NAN;
        for _ in 0..500 {
            let (r, _) = agc.tick_iq(S32::splat(1.0), S32::ZERO);
            last = r.extractv(0);
        }
        assert!(last.is_finite() && (last.abs() - 1.0).abs() < 0.2, "f32 after overflow: {last}");
    }

    /// A NaN on one lane leaves the others bit-identical to a 1-lane run. Reset restores the
    /// initial gain.
    #[test]
    fn agc_lane_isolation_and_reset() {
        let mut rng = Rng::new(21);
        let x = rng.normals(200);
        let mut one = Agc::<S>::new(S::splat(0.5), S::splat(0.1), S::splat(0.2), S::splat(2.0), S::splat(50.0));
        let want: Vec<f64> = x.iter().map(|&v| one.tick_iq(S::splat(v), S::splat(-v)).0.extractv(0)).collect();
        let mut four = Agc::<V4>::new(V4::splat(0.5), V4::splat(0.1), V4::splat(0.2), V4::splat(2.0), V4::splat(50.0));
        for (t, &v) in x.iter().enumerate() {
            let inp = V4::from_slice(&[v, f64::NAN, v, f64::INFINITY]);
            let (re, _) = four.tick_iq(inp, V4::from_slice(&[-v, 0.0, -v, 1.0]));
            assert_eq!(re.extractv(0), want[t], "lane 0 t {t}");
            assert_eq!(re.extractv(2), want[t], "lane 2 t {t}");
        }
        one.reset();
        assert!((one.gain().extractv(0) - 2.0).abs() < 1e-14);
    }

    // ---- Pll / Fll / carrier ----

    /// loop_gains corners: zero bandwidth gives zero gains, and the closed form holds at an arbitrary point.
    #[test]
    fn loop_gains_closed_form_and_zero() {
        let g = loop_gains(0.0f64, 0.7, 1.0, 1.0);
        assert_eq!((g.proportional, g.integral), (0.0, 0.0));
        let (bn, z, kd, k0) = (0.01f64, 0.7071, 2.0, 0.5);
        let g = loop_gains(bn, z, kd, k0);
        let theta = bn / (z + 1.0 / (4.0 * z));
        let d = 1.0 + 2.0 * z * theta + theta * theta;
        assert!((g.proportional - 4.0 * z * theta / (d * kd * k0)).abs() < 1e-16);
        assert!((g.integral - 4.0 * theta * theta / (d * kd * k0)).abs() < 1e-18);
    }

    /// A Pll fed a constant phase error, including exactly half a cycle (the unstable equilibrium of the
    /// arctangent detector) and a phase of 1e6 cycles, never produces NaN, and locks with the derotated
    /// sample on the real axis.
    #[test]
    fn pll_half_cycle_and_wrapped_offsets_lock() {
        for &phi in &[0.5, -0.5, 0.25, 0.4999999, 0.75, 1.0e6 + 0.3] {
            let mut pll = Pll::<S>::with_bandwidth(S::ZERO, S::ZERO, 0.05, 0.7071);
            let (c, s) = ((2.0 * PI * phi).cos(), (2.0 * PI * phi).sin());
            let mut last = (0.0, 0.0, 1.0);
            for _ in 0..400 {
                let (yr, yi, e) = pll.tick(S::splat(c), S::splat(s));
                assert!(e.extractv(0).is_finite());
                last = (yr.extractv(0), yi.extractv(0), e.extractv(0));
            }
            assert!(last.2.abs() < 1e-6 && (last.0 - 1.0).abs() < 1e-5 && last.1.abs() < 1e-5, "phase {phi}: {last:?}");
        }
    }

    /// Pll lanes are independent under NaN/inf, and `reset` replays bit for bit.
    #[test]
    fn pll_lane_isolation_and_reset() {
        let n = 300;
        let f = 0.013;
        let sig = |t: usize| ((2.0 * PI * f * t as f64 + 0.3).cos(), (2.0 * PI * f * t as f64 + 0.3).sin());
        let mut one = Pll::<S>::with_bandwidth(S::ZERO, S::ZERO, 0.05, 0.7071);
        let mut four = Pll::<V4>::with_bandwidth(V4::ZERO, V4::ZERO, 0.05, 0.7071);
        let mut first = Vec::new();
        for t in 0..n {
            let (c, s) = sig(t);
            let (a, b, e) = one.tick(S::splat(c), S::splat(s));
            first.push((a.extractv(0), b.extractv(0), e.extractv(0)));
            let re = V4::from_slice(&[c, f64::NAN, c, c]);
            let im = V4::from_slice(&[s, 0.0, s, f64::INFINITY]);
            let (a4, b4, e4) = four.tick(re, im);
            for l in [0usize, 2] {
                assert_eq!((a4.extractv(l), b4.extractv(l), e4.extractv(l)), first[t], "lane {l} t {t}");
            }
        }
        one.reset();
        for t in 0..n {
            let (c, s) = sig(t);
            let (a, b, e) = one.tick(S::splat(c), S::splat(s));
            assert_eq!((a.extractv(0), b.extractv(0), e.extractv(0)), first[t], "replay {t}");
        }
    }

    /// Fll, first sample in each quadrant: no previous sample, so the error is exactly zero (the sign of
    /// zero in the correlator must not turn it into a half cycle).
    // Regression: first-sample correlator is (-0, +0) in the third quadrant and atan2(+0, -0) = pi
    #[test]
    fn fll_first_sample_error_is_zero_in_every_quadrant() {
        fn quad<const M: usize>() {
            for &(re, im) in &[(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0), (-1.0, 0.0), (0.0, -1.0), (-3.0, -0.5)] {
                let mut fll = Fll::<S, M>::new(S::ZERO, S::splat(0.1));
                let (_, _, e) = fll.tick(S::splat(re), S::splat(im));
                assert_eq!(e.extractv(0), 0.0, "M {M} sample ({re}, {im})");
                assert_eq!(fll.frequency().extractv(0), 0.0, "M {M} sample ({re}, {im}) moved the frequency");
            }
        }
        quad::<1>();
        quad::<2>();
        quad::<4>();
    }

    /// Fll noiseless pull-in just inside the range edge 1/(2M), M = 1, 2, 4: with gain 1 the estimate equals
    /// the offset after a few samples.
    #[test]
    fn fll_pull_in_near_range_edge() {
        fn run<const M: usize>(offset: f64, steps: usize) -> f64 {
            let mut fll = Fll::<S, M>::new(S::ZERO, S::splat(1.0));
            let mut rng = Rng::new(22);
            // Start on the second sample so the quadrant-sign issue of the very first sample is not in play.
            for t in 0..steps {
                let bits = (rng.uniform() * 8.0) as u64;
                let sym = if M == 1 {
                    0.0
                } else if M == 2 {
                    (bits & 1) as f64 / 2.0
                } else {
                    (bits & 3) as f64 / 4.0 + 1.0 / 8.0
                };
                let ph = offset * t as f64 + sym;
                fll.tick(S::splat((2.0 * PI * ph).cos()), S::splat((2.0 * PI * ph).sin()));
            }
            fll.frequency().extractv(0)
        }
        for &(f, m) in &[(0.4f64, 1usize), (0.2, 2), (0.1, 4)] {
            let off = f * 0.99;
            let got = match m {
                1 => run::<1>(off, 12),
                2 => run::<2>(off, 12),
                _ => run::<4>(off, 12),
            };
            // The estimate derotates by itself, so it converges to the offset (within rounding).
            assert!((got - off).abs() < 1e-9, "M {m}: {got} vs {off}");
        }
    }

    #[test]
    #[should_panic(expected = "lengths differ")]
    fn mth_power_phase_length_mismatch_panics() {
        let _ = mth_power_phase::<S, 2>(&[S::ZERO; 3], &[S::ZERO; 2]);
    }

    #[test]
    #[should_panic(expected = "lengths differ")]
    fn mth_power_frequency_length_mismatch_panics() {
        let _ = mth_power_frequency::<S, 2>(&[S::ZERO; 1], &[S::ZERO; 2]);
    }

    /// Silence (or an empty block) carries no phase information: the estimate is 0 for every M, not a stray
    /// half-turn from a negative zero (M = 4 negates the sums).
    // Regression: M = 4 negates the zero sums, atan2(-0, -0) = -pi, so silence reads as -1/8 cycle
    #[test]
    fn mth_power_silence_estimates_zero() {
        let z = [S::ZERO; 8];
        let e: [S; 0] = [];
        for (name, v) in [
            ("m1 silent", mth_power_phase::<S, 1>(&z, &z).extractv(0)),
            ("m2 silent", mth_power_phase::<S, 2>(&z, &z).extractv(0)),
            ("m4 silent", mth_power_phase::<S, 4>(&z, &z).extractv(0)),
            ("m4 empty", mth_power_phase::<S, 4>(&e, &e).extractv(0)),
            ("m8 silent", mth_power_phase::<S, 8>(&z, &z).extractv(0)),
            ("f m4 silent", mth_power_frequency::<S, 4>(&z, &z).extractv(0)),
            ("f m2 empty", mth_power_frequency::<S, 2>(&e, &e).extractv(0)),
        ] {
            assert_eq!(v, 0.0, "{name}");
        }
    }

    /// Noiseless M-PSK: the phase estimate is the rotation (inside +-1/(2M)). The frequency
    /// estimate is exact up to just below the unambiguous edge 1/(2M). M = 1, 2, 3, 4, 8.
    #[test]
    fn mth_power_noiseless_values_and_edges() {
        fn syms<const M: usize>(n: usize, rot: f64, f: f64) -> (Vec<S>, Vec<S>) {
            let mut rng = Rng::new(23);
            let (mut re, mut im) = (vec![], vec![]);
            for t in 0..n {
                let k = (rng.uniform() * M as f64) as usize % M;
                // M = 4 uses the QPSK +-1 +-j constellation (pi/4 offset), the others e^{j 2 pi k / M}.
                let base = if M == 4 { (k as f64 + 0.5) / 4.0 } else { k as f64 / M as f64 };
                let ph = base + rot + f * t as f64;
                re.push(S::splat((2.0 * PI * ph).cos()));
                im.push(S::splat((2.0 * PI * ph).sin()));
            }
            (re, im)
        }
        macro_rules! go {
            ($m:literal) => {{
                let lim = 0.5 / $m as f64;
                for &rot in &[0.0, 0.3 * lim, -0.9 * lim, 0.999 * lim] {
                    let (re, im) = syms::<$m>(50, rot, 0.0);
                    let est = mth_power_phase::<S, $m>(&re, &im).extractv(0);
                    assert!((est - rot).abs() < 1e-12, "M {} rot {rot}: {est}", $m);
                }
                for &f in &[0.0, 0.5 * lim, -0.9 * lim, 0.99 * lim, -0.999 * lim] {
                    let (re, im) = syms::<$m>(50, 0.1 * lim, f);
                    let est = mth_power_frequency::<S, $m>(&re, &im).extractv(0);
                    assert!((est - f).abs() < 1e-11, "M {} f {f}: {est}", $m);
                }
            }};
        }
        go!(1);
        go!(2);
        go!(3);
        go!(4);
        go!(8);
    }

    /// Carrier loops lock on noiseless BPSK/QPSK with a phase and a frequency offset, every detector.
    #[test]
    fn carrier_loops_lock_with_every_detector() {
        fn run<D: PhaseDetector<S>>(det: D, qpsk: bool, name: &str) {
            let mut cl = CarrierLoop::<S, D>::with_bandwidth(det, S::ZERO, S::ZERO, 0.03, 1.0);
            let mut rng = Rng::new(24);
            let (phi0, f) = (0.04, 0.002);
            let mut last = 1.0;
            for t in 0..4000 {
                let k = (rng.uniform() * 4.0) as usize % 4;
                let (sr, si) = if qpsk { ((2 * (k & 1)) as f64 - 1.0, (2 * (k >> 1)) as f64 - 1.0) } else { ((2 * (k & 1)) as f64 - 1.0, 0.0) };
                let ph = 2.0 * PI * (phi0 + f * t as f64);
                let (c, s) = (ph.cos(), ph.sin());
                let (_, _, e) = cl.tick(S::splat(sr * c - si * s), S::splat(sr * s + si * c));
                assert!(e.extractv(0).is_finite(), "{name}");
                last = e.extractv(0);
            }
            assert!(last.abs() < 1e-6, "{name}: final error {last}");
            assert!((cl.frequency().extractv(0) - f).abs() < 1e-6, "{name}: frequency {}", cl.frequency().extractv(0));
        }
        run(CostasBpsk, false, "costas");
        run(DecisionBpsk, false, "dd bpsk");
        run(DecisionAngleBpsk, false, "angle bpsk");
        run(DecisionQpsk, true, "dd qpsk");
        run(DecisionAngleQpsk, true, "angle qpsk");
    }

    /// All detectors at the singular input (0, 0), signed zeros, axes and huge/subnormal samples: finite.
    // Regression: atan2 of subnormal pairs underflows in DecisionAngle*. carrier.rs scales
    // by the larger magnitude
    #[test]
    fn phase_detectors_finite_at_zero_and_axes() {
        fn f<D: PhaseDetector<S>>(d: D) {
            for &(r, i) in &[(0.0, 0.0), (-0.0, -0.0), (1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0), (1e100, 1e100), (1e-320, -1e-320)] {
                assert!(d.error(S::splat(r), S::splat(i)).extractv(0).is_finite(), "({r}, {i})");
            }
        }
        f(CostasBpsk);
        f(DecisionBpsk);
        f(DecisionQpsk);
        f(DecisionAngleBpsk);
        f(DecisionAngleQpsk);
    }
}
