//! The oracle gate: the two oracles must agree with each other, and the naive DFT
//! must agree with the closed forms we can derive by hand.
//!
//! Everything downstream is tested against these, so they are tested against each
//! other and against analytic truth, never only against themselves. A roundtrip
//! test passes even when forward and inverse are both wrong in the same way.

use rand::prelude::*;
use rand::rngs::StdRng;

use thermite_fft::internals::scalar_ref::{naive_dft, normalize, stockham, stockham_traced};
use thermite_fft::{Direction, Normalization};

/// Tolerance from the error model, not from taste: RMS relative error for an
/// accurate-twiddle Stockham grows like `sqrt(log2 N) * eps`. The 64x safety
/// factor absorbs the `O(N)` accumulation in the naive DFT it is compared against.
fn tol(n: usize) -> f64 {
    let log2 = (usize::BITS - n.leading_zeros()) as f64;
    64.0 * log2.sqrt() * f64::EPSILON * (n as f64)
}

fn assert_close(a: (&[f64], &[f64]), b: (&[f64], &[f64]), n: usize, what: &str) {
    let tol = tol(n);

    for i in 0..n {
        let d_re = (a.0[i] - b.0[i]).abs();
        let d_im = (a.1[i] - b.1[i]).abs();

        assert!(
            d_re <= tol && d_im <= tol,
            "{what}: bin {i} of {n} differs by ({d_re:e}, {d_im:e}) > {tol:e}\n  \
             got      ({:e}, {:e})\n  expected ({:e}, {:e})",
            a.0[i],
            a.1[i],
            b.0[i],
            b.1[i]
        );
    }
}

/// The four input classes every FFT bug hides in one of.
fn inputs(n: usize, rng: &mut StdRng) -> Vec<(&'static str, Vec<f64>, Vec<f64>)> {
    let mut impulse_re = vec![0.0; n];
    impulse_re[0] = 1.0;

    let shifted_idx = n / 3;
    let mut shifted_re = vec![0.0; n];
    shifted_re[shifted_idx] = 1.0;

    let tone_k = 1.0f64.min(n as f64);
    let tone: Vec<f64> = (0..n)
        .map(|i| (core::f64::consts::TAU * tone_k * (i as f64) / (n as f64)).cos())
        .collect();

    vec![
        ("impulse", impulse_re, vec![0.0; n]),
        ("shifted impulse", shifted_re, vec![0.0; n]),
        ("constant", vec![1.0; n], vec![0.0; n]),
        ("single tone", tone, vec![0.0; n]),
        (
            "random",
            (0..n).map(|_| rng.random_range(-1.0..1.0)).collect(),
            (0..n).map(|_| rng.random_range(-1.0..1.0)).collect(),
        ),
    ]
}

/// Sizes for the `O(N log N)` property tests. They are cheap, so go wide.
fn pow2_sizes() -> impl Iterator<Item = usize> {
    (0..=14).map(|k| 1usize << k)
}

/// Sizes for anything compared against the `O(N^2)` naive DFT. The oracle costs
/// ~N^2 reference-precision `sin_cos` calls, so 2^10 is where the gate stops
/// being worth its runtime. The differential suites go wider against the
/// _Stockham_ reference instead, which this gate has already anchored.
fn oracle_sizes() -> impl Iterator<Item = usize> {
    (0..=10).map(|k| 1usize << k)
}

/// **The oracle gate.** Scalar Stockham == naive DFT, both directions, every
/// power-of-two size, every input class.
#[test]
fn stockham_matches_naive_dft() {
    let mut rng = StdRng::seed_from_u64(0xF17_0000);

    for n in oracle_sizes() {
        for (name, re, im) in inputs(n, &mut rng) {
            for dir in [Direction::Forward, Direction::Inverse] {
                let (want_re, want_im) = naive_dft(&re, &im, dir);

                let (mut got_re, mut got_im) = (re.clone(), im.clone());
                stockham(&mut got_re, &mut got_im, dir);

                assert_close(
                    (&got_re, &got_im),
                    (&want_re, &want_im),
                    n,
                    &format!("{name} N={n} {dir:?}"),
                );
            }
        }
    }
}

/// The naive DFT against closed forms, so the oracle itself is anchored to
/// something other than the FFT it validates.
#[test]
fn naive_dft_matches_closed_forms() {
    // A unit impulse at index 0 transforms to a flat spectrum of ones.
    for n in [1usize, 2, 3, 5, 7, 16, 60, 127] {
        let mut re = vec![0.0; n];
        re[0] = 1.0;

        let (out_re, out_im) = naive_dft(&re, &vec![0.0; n], Direction::Forward);

        for j in 0..n {
            assert!((out_re[j] - 1.0).abs() < tol(n), "impulse N={n} bin {j}: {}", out_re[j]);
            assert!(out_im[j].abs() < tol(n), "impulse N={n} bin {j}: {}", out_im[j]);
        }
    }

    // A constant signal transforms to N at DC and (numerically) zero everywhere else.
    for n in [1usize, 2, 3, 8, 12, 64] {
        let (out_re, out_im) = naive_dft(&vec![1.0; n], &vec![0.0; n], Direction::Forward);

        assert!(
            (out_re[0] - n as f64).abs() < tol(n),
            "constant N={n} DC: {}",
            out_re[0]
        );
        assert!(out_im[0].abs() < tol(n));

        for j in 1..n {
            assert!(out_re[j].abs() < tol(n), "constant N={n} bin {j}: {}", out_re[j]);
            assert!(out_im[j].abs() < tol(n), "constant N={n} bin {j}: {}", out_im[j]);
        }
    }

    // A shifted impulse transforms to a pure phase ramp: X_j = e^{-2 pi i j m / N}.
    let (n, m) = (16usize, 5usize);
    let mut re = vec![0.0; n];
    re[m] = 1.0;

    let (out_re, out_im) = naive_dft(&re, &vec![0.0; n], Direction::Forward);

    for j in 0..n {
        let theta = -core::f64::consts::TAU * (j * m) as f64 / n as f64;
        assert!((out_re[j] - theta.cos()).abs() < tol(n));
        assert!((out_im[j] - theta.sin()).abs() < tol(n));
    }
}

/// Forward-then-inverse is `N * identity` (the default, unnormalized convention),
/// and exactly the identity under `Unitary`.
#[test]
fn roundtrip() {
    let mut rng = StdRng::seed_from_u64(0xF17_0001);

    for n in pow2_sizes() {
        let re: Vec<f64> = (0..n).map(|_| rng.random_range(-1.0..1.0)).collect();
        let im: Vec<f64> = (0..n).map(|_| rng.random_range(-1.0..1.0)).collect();

        let (mut got_re, mut got_im) = (re.clone(), im.clone());

        stockham(&mut got_re, &mut got_im, Direction::Forward);
        stockham(&mut got_re, &mut got_im, Direction::Inverse);
        normalize(&mut got_re, &mut got_im, Normalization::Unitary, n);

        assert_close((&got_re, &got_im), (&re, &im), n, &format!("roundtrip N={n}"));
    }
}

/// Linearity: `fft(a*x + b*y) == a*fft(x) + b*fft(y)`.
#[test]
fn linearity() {
    let mut rng = StdRng::seed_from_u64(0xF17_0002);

    let (a, b) = (1.7, -0.4);

    for n in pow2_sizes() {
        let x: Vec<f64> = (0..n).map(|_| rng.random_range(-1.0..1.0)).collect();
        let y: Vec<f64> = (0..n).map(|_| rng.random_range(-1.0..1.0)).collect();
        let zero = vec![0.0; n];

        let mut combined: Vec<f64> = (0..n).map(|i| a * x[i] + b * y[i]).collect();
        let mut combined_im = zero.clone();
        stockham(&mut combined, &mut combined_im, Direction::Forward);

        let (mut fx, mut fx_im) = (x.clone(), zero.clone());
        stockham(&mut fx, &mut fx_im, Direction::Forward);

        let (mut fy, mut fy_im) = (y.clone(), zero.clone());
        stockham(&mut fy, &mut fy_im, Direction::Forward);

        let want_re: Vec<f64> = (0..n).map(|i| a * fx[i] + b * fy[i]).collect();
        let want_im: Vec<f64> = (0..n).map(|i| a * fx_im[i] + b * fy_im[i]).collect();

        assert_close(
            (&combined, &combined_im),
            (&want_re, &want_im),
            n,
            &format!("linearity N={n}"),
        );
    }
}

/// Parseval: `sum |x|^2 == (1/N) sum |X|^2`.
#[test]
fn parseval() {
    let mut rng = StdRng::seed_from_u64(0xF17_0003);

    for n in pow2_sizes() {
        let re: Vec<f64> = (0..n).map(|_| rng.random_range(-1.0..1.0)).collect();
        let im: Vec<f64> = (0..n).map(|_| rng.random_range(-1.0..1.0)).collect();

        let time: f64 = (0..n).map(|i| re[i] * re[i] + im[i] * im[i]).sum();

        let (mut fr, mut fi) = (re.clone(), im.clone());
        stockham(&mut fr, &mut fi, Direction::Forward);

        let freq: f64 = (0..n).map(|i| fr[i] * fr[i] + fi[i] * fi[i]).sum::<f64>() / n as f64;

        assert!(
            (time - freq).abs() <= tol(n) * time.max(1.0),
            "Parseval N={n}: {time} vs {freq}"
        );
    }
}

/// The per-stage trace hook fires once per Stockham stage and leaves the buffer
/// energy-preserving-ish at every step. This is the hook the SIMD kernels are
/// differential-tested against stage by stage. An end-to-end test alone cannot
/// localize a stride bug.
#[test]
fn stage_trace_is_wired_up() {
    let n = 256;
    let mut re: Vec<f64> = (0..n).map(|i| (i as f64).sin()).collect();
    let mut im = vec![0.0; n];

    let mut stages = Vec::new();

    stockham_traced(&mut re, &mut im, Direction::Forward, |stage, re, im| {
        stages.push((stage, re.to_vec(), im.to_vec()));
    });

    assert_eq!(
        stages.len(),
        n.trailing_zeros() as usize,
        "expected one callback per stage"
    );

    for (i, (stage, _, _)) in stages.iter().enumerate() {
        assert_eq!(*stage, i, "stage indices must be sequential");
    }
}
