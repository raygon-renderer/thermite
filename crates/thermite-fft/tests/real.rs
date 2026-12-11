//! Real transforms (r2c / c2r), lane-batched through the dispatched entry point.

use rand::prelude::*;
use rand::rngs::StdRng;

use thermite_complex::Complex;

use thermite_fft::internals::scalar_ref::naive_dft;
use thermite_fft::{Direction, LaneMajor, Normalization, Planner};

/// Absolute per-bin error bound for an f32 real transform of length `n`.
///
/// Derivation (Higham, _Accuracy and Stability of Numerical Algorithms_, Thm 24.2): an
/// FFT of length `m` with twiddle error `eta <= eps` satisfies
/// `||Y^ - Y||_2 <= log2(m) * mu * ||Y||_2` with `mu = eta + gamma_4 (sqrt(2) + eta) < 4 eps`.
/// The real transform runs the complex FFT at `m = n/2`, where
/// `||Z||_2 = sqrt(n/2) ||x||_2`, then a split pass of one twiddle rounding, one complex
/// multiply, two adds and one scale per output: under `8 eps` relative to `||Z||_2`.
/// Inputs are f32 values, so the f64 oracle's input is exact and its own error is far
/// below this. A single bin is bounded by the 2-norm of the error vector, giving
/// `(4 log2(n/2) + 8) eps sqrt(n) ||x||_2`.
fn real_tol(n: usize, x_norm: f64) -> f64 {
    let log2_half = (n / 2).trailing_zeros() as f64;

    (4.0 * log2_half + 8.0) * f32::EPSILON as f64 * (n as f64).sqrt() * x_norm
}

/// `lanes` distinct real signals of length `n`, f32-exact, as `[lane][sample]`.
fn real_signals(n: usize, lanes: usize, rng: &mut StdRng) -> Vec<Vec<f32>> {
    (0..lanes)
        .map(|_| (0..n).map(|_| rng.random_range(-1.0f32..1.0)).collect())
        .collect()
}

/// `[lane][sample]` into the lane-major signal buffer.
fn pack_real(signals: &[Vec<f32>], buf: &mut LaneMajor<f32>) {
    for (lane, x) in signals.iter().enumerate() {
        buf.pack_real(lane, x);
    }
}

fn norm2(x: &[f32]) -> f64 {
    x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt()
}

/// The straight-line real bodies cover 4..=24; 26 and up take the complex plan + split pass.
const REAL_LENS: [usize; 15] = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 64, 256];

/// `REAL_LENS` through their planned path, plus some body lengths through the complex plan.
fn real_cases() -> impl Iterator<Item = (usize, bool)> {
    REAL_LENS.iter().map(|&n| (n, true)).chain([4, 10, 16, 24].map(|n| (n, false)))
}

/// r2c against a direct f64 DFT of the same real input, every lane distinct, all
/// `N/2 + 1` bins, with DC and Nyquist imaginary parts exactly 0.
#[test]
fn real_forward_matches_the_oracle() {
    let mut rng = StdRng::seed_from_u64(0xF17_2001);
    let lanes = Planner::<f32>::new().lanes();

    for (n, small) in real_cases() {
        let plan = Planner::<f32>::new().plan_real_forward(n).__with_small_body(small);
        let bins = plan.bins();
        let signals = real_signals(n, lanes, &mut rng);

        let mut src = plan.make_signal_buffer();
        let mut dst = plan.make_spectrum_buffer();
        let mut scratch = plan.make_scratch();

        pack_real(&signals, &mut src);
        plan.execute_batched(&src, &mut dst, &mut scratch);

        let mut out = vec![Complex::new(0.0f32, 0.0); bins];

        for (lane, x) in signals.iter().enumerate() {
            let re: Vec<f64> = x.iter().map(|&v| v as f64).collect();
            let (want_re, want_im) = naive_dft(&re, &vec![0.0; n], Direction::Forward);
            let tol = real_tol(n, norm2(x));
            dst.unpack(lane, &mut out);

            for k in 0..bins {
                let (got_re, got_im) = (out[k].re as f64, out[k].im as f64);
                let err = (got_re - want_re[k]).hypot(got_im - want_im[k]);

                assert!(
                    err <= tol,
                    "r2c N={n} lane {lane} bin {k}: got ({got_re}, {got_im}), want ({}, {}), err {err:e} > {tol:e}",
                    want_re[k],
                    want_im[k]
                );
            }

            assert_eq!(out[0].im, 0.0, "r2c N={n} lane {lane}: DC imag");
            assert_eq!(out[bins - 1].im, 0.0, "r2c N={n} lane {lane}: Nyquist imag");
        }
    }
}

/// c2r(r2c(x)) is `N x` unnormalized and `x` with a `Unitary` inverse.
///
/// Bound: the forward error (`real_tol`, a 2-norm bound on the spectrum error) is
/// carried through the inverse, which scales an error vector's 2-norm by at most
/// `sqrt(N)`, and the inverse adds its own error of the same form. Per sample at the
/// unnormalized scale that is `2 sqrt(N) real_tol`, and `/ N` with `Unitary`.
#[test]
fn real_roundtrip() {
    let mut rng = StdRng::seed_from_u64(0xF17_2002);
    let lanes = Planner::<f32>::new().lanes();

    for (n, small) in real_cases() {
        for unitary in [false, true] {
            let fwd = Planner::<f32>::new().plan_real_forward(n).__with_small_body(small);
            let mut inv = Planner::<f32>::new().plan_real_inverse(n).__with_small_body(small);

            if unitary {
                inv = inv.with_normalization(Normalization::Unitary);
            }

            let signals = real_signals(n, lanes, &mut rng);

            let mut sig = fwd.make_signal_buffer();
            let mut spec = fwd.make_spectrum_buffer();
            let mut back = inv.make_signal_buffer();
            let mut scratch = fwd.make_scratch();

            pack_real(&signals, &mut sig);
            fwd.execute_batched(&sig, &mut spec, &mut scratch);
            inv.execute_batched(&spec, &mut back, &mut scratch);

            let scale = if unitary { 1.0 } else { n as f64 };
            let mut out = vec![0.0f32; n];

            for (lane, x) in signals.iter().enumerate() {
                let tol = 2.0 * (n as f64).sqrt() * real_tol(n, norm2(x)) * scale / (n as f64);
                back.unpack_real(lane, &mut out);

                for (i, &v) in x.iter().enumerate() {
                    let got = out[i] as f64;
                    let want = v as f64 * scale;

                    assert!(
                        (got - want).abs() <= tol,
                        "roundtrip N={n} unitary={unitary} lane {lane} sample {i}: got {got}, want {want}, tol {tol:e}"
                    );
                }
            }
        }
    }
}

/// c2r takes the DC and Nyquist imaginary parts as zero: garbage there changes
/// nothing, bit for bit.
#[test]
fn real_inverse_ignores_edge_imaginary_parts() {
    let mut rng = StdRng::seed_from_u64(0xF17_2003);
    let lanes = Planner::<f32>::new().lanes();

    for (n, small) in real_cases() {
        let inv = Planner::<f32>::new().plan_real_inverse(n).__with_small_body(small);
        let bins = inv.bins();

        let mut clean = inv.make_spectrum_buffer();
        let mut dirty = inv.make_spectrum_buffer();

        for lane in 0..lanes {
            let mut s: Vec<Complex<f32>> =
                (0..bins).map(|_| Complex::new(rng.random_range(-1.0f32..1.0), rng.random_range(-1.0f32..1.0))).collect();
            (s[0].im, s[bins - 1].im) = (0.0, 0.0);
            clean.pack_signal(lane, &s);
            (s[0].im, s[bins - 1].im) = (123.0, -77.0);
            dirty.pack_signal(lane, &s);
        }

        let mut a = inv.make_signal_buffer();
        let mut b = inv.make_signal_buffer();
        let mut scratch = inv.make_scratch();

        inv.execute_batched(&clean, &mut a, &mut scratch);
        inv.execute_batched(&dirty, &mut b, &mut scratch);

        assert!(a == b, "N={n}: edge imaginary parts leaked");
    }
}
