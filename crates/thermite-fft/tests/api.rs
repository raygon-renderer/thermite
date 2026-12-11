//! The public convenience entry points against the oracles: batched AoS signals
//! (`Plan::execute_batched_aos{,_to}`), the single-signal real FFT (`RealSinglePlan`), and
//! `SinglePlan`'s normalization / out-of-place forms. Only dispatched f32/f64 entry points,
//! so this binary stays small.

use rand::prelude::*;
use rand::rngs::StdRng;

use thermite_complex::Complex;

use thermite_fft::internals::scalar_ref::naive_dft;
use thermite_fft::{AlignedComplex, Direction, FftReal, InputPolicy, LaneMajor, Normalization, Planner};

/// Per-component tolerance for a complex transform of `[-1, 1]` inputs: the
/// `sqrt(log2 N) * eps` RMS model, times `N` for the naive DFT's own accumulation and the
/// worst bin (same model as `tests/common/mod.rs`).
fn tol<E: FftReal>(n: usize) -> f64 {
    let log2 = (usize::BITS - n.leading_zeros()) as f64;

    128.0 * log2.sqrt() * <E as FftReal>::EPSILON * (n as f64)
}

/// The naive f64 DFT of one transform.
fn oracle(signal: &[Complex<f64>], dir: Direction) -> Vec<Complex<f64>> {
    let re: Vec<f64> = signal.iter().map(|z| z.re).collect();
    let im: Vec<f64> = signal.iter().map(|z| z.im).collect();
    let (out_re, out_im) = naive_dft(&re, &im, dir);

    out_re.iter().zip(&out_im).map(|(&re, &im)| Complex::new(re, im)).collect()
}

fn assert_close(got: &[Complex<f64>], want: &[Complex<f64>], tol: f64, what: &str) {
    assert_eq!(got.len(), want.len());

    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let d_re = (g.re - w.re).abs();
        let d_im = (g.im - w.im).abs();

        assert!(
            d_re <= tol && d_im <= tol,
            "{what}: bin {i} of {} differs by ({d_re:e}, {d_im:e}) > {tol:e}\n  got      ({:e}, {:e})\n  expected ({:e}, {:e})",
            got.len(),
            g.re,
            g.im,
            w.re,
            w.im
        );
    }
}


/// The direct f64 DFT of a real signal: all `N/2 + 1` bins.
fn real_oracle(x: &[f64]) -> Vec<Complex<f64>> {
    let (re, im) = naive_dft(x, &vec![0.0; x.len()], Direction::Forward);
    (0..=x.len() / 2).map(|k| Complex::new(re[k], im[k])).collect()
}

/// The direct f64 inverse of a half spectrum, through its Hermitian extension (DC and
/// Nyquist imaginary parts dropped, as c2r defines them).
fn real_inverse_oracle(spec: &[Complex<f64>], n: usize) -> Vec<f64> {
    let mut full = vec![Complex::new(0.0, 0.0); n];
    full[..=n / 2].copy_from_slice(&spec[..=n / 2]);
    full[0].im = 0.0;
    full[n / 2].im = 0.0;
    for k in 1..n / 2 {
        full[n - k] = Complex::new(spec[k].re, -spec[k].im);
    }
    oracle(&full, Direction::Inverse).iter().map(|z| z.re).collect()
}

/// Per-value bound for a real transform of a signal with 2-norm `norm`, under the same
/// model as `real_tol` (the `N/2` FFT's `~log2(N/2)` roundings plus the split pass), at
/// element precision `eps`.
fn real_tol_eps(n: usize, norm: f64, eps: f64) -> f64 {
    let log2_half = (usize::BITS - (n / 2).max(1).leading_zeros()) as f64;

    (4.0 * log2_half + 8.0) * eps * (n as f64).sqrt() * norm
}

/// Lengths for the AoS batch: below one tile (lane-by-lane path), short chains
/// (transposing passes), fused chains, and non-pow2 lengths.
const AOS_LENS: [usize; 25] = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096, 6, 12, 40, 3, 5, 9, 13, 15, 48, 360, 17, 22, 31, 44];

macro_rules! aos_batch_check {
    ($name:ident, $E:ty) => {
        #[inline(never)]
        fn $name(rng: &mut StdRng) {
            let lanes = Planner::<$E>::new().lanes();

            for n in AOS_LENS {
                for dir in [Direction::Forward, Direction::Inverse] {
                    let plan = Planner::<$E>::new().plan(n, dir);
                    let mut scratch = plan.make_batched_aos_scratch();

                    for count in [1, lanes.saturating_sub(1).max(1), lanes, lanes + 1, 2 * lanes + 3] {
                        let input: Vec<Complex<$E>> = (0..count * n)
                            .map(|_| Complex::new(rng.random_range(-1.0..1.0) as $E, rng.random_range(-1.0..1.0) as $E))
                            .collect();
                        // The oracle sees exactly the rounded input.
                        let exact: Vec<Vec<Complex<f64>>> = input
                            .chunks(n)
                            .map(|s| s.iter().map(|z| Complex::new(z.re as f64, z.im as f64)).collect())
                            .collect();

                        let mut in_place = input.clone();
                        plan.execute_batched_aos(&mut in_place, &mut scratch);

                        let mut out = vec![Complex::new(0.0 as $E, 0.0); input.len()];
                        let before = input.clone();
                        plan.execute_batched_aos_to(&input, &mut out, &mut scratch);
                        assert!(input == before, "out-of-place AoS batch modified its input");

                        for (t, x) in exact.iter().enumerate() {
                            let want = oracle(x, dir);
                            for (label, buf) in [("in place", &in_place), ("out of place", &out)] {
                                let got: Vec<Complex<f64>> = buf[t * n..(t + 1) * n]
                                    .iter()
                                    .map(|z| Complex::new(z.re as f64, z.im as f64))
                                    .collect();
                                assert_close(
                                    &got,
                                    &want,
                                    tol::<$E>(n),
                                    &format!(
                                        "AoS batch {} {label} N={n} {dir:?} count={count} signal {t}",
                                        stringify!($E)
                                    ),
                                );
                            }
                        }
                    }
                }
            }

            // Normalization folds into the last stage: Unitary forward then inverse is the identity.
            for n in [8usize, 64, 1024] {
                let fwd = Planner::<$E>::new()
                    .plan(n, Direction::Forward)
                    .with_normalization(Normalization::Unitary);
                let inv = Planner::<$E>::new().plan(n, Direction::Inverse);
                let mut scratch = fwd.make_batched_aos_scratch();
                let count = lanes + 2;
                let x: Vec<Complex<$E>> = (0..count * n)
                    .map(|_| Complex::new(rng.random_range(-1.0..1.0) as $E, rng.random_range(-1.0..1.0) as $E))
                    .collect();
                let mut y = x.clone();
                fwd.execute_batched_aos(&mut y, &mut scratch);
                inv.execute_batched_aos(&mut y, &mut scratch);
                let got: Vec<Complex<f64>> = y.iter().map(|z| Complex::new(z.re as f64, z.im as f64)).collect();
                let want: Vec<Complex<f64>> = x.iter().map(|z| Complex::new(z.re as f64, z.im as f64)).collect();
                assert_close(
                    &got,
                    &want,
                    2.0 * tol::<$E>(n),
                    &format!("AoS batch {} Unitary roundtrip N={n}", stringify!($E)),
                );
            }
        }
    };
}

aos_batch_check!(check_aos_batch_f32, f32);
aos_batch_check!(check_aos_batch_f64, f64);

/// Many back-to-back AoS signals through `execute_batched_aos` (in place) and
/// `execute_batched_aos_to` (out of place), every count from one signal to a ragged
/// multi-group batch, against the naive DFT.
#[test]
fn batched_aos_matches_the_oracle() {
    let mut rng = StdRng::seed_from_u64(0xF17_A051);
    check_aos_batch_f32(&mut rng);
    check_aos_batch_f64(&mut rng);
}

#[test]
fn batched_aos_rejects_bad_buffers() {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    let n = 64;
    let plan = Planner::<f32>::new().plan(n, Direction::Forward);
    let s = plan.batched_aos_scratch_len();

    // (data, scratch)
    let cases: [(usize, usize); 3] = [(0, s), (n + 1, s), (3 * n, s - 1)];

    for (i, &(d, s)) in cases.iter().enumerate() {
        let mut data = vec![Complex::new(0.0f32, 0.0); d];
        let mut scratch = AlignedComplex::<f32>::zeroed(s);

        let r = catch_unwind(AssertUnwindSafe(|| plan.execute_batched_aos(&mut data, &mut scratch)));
        assert!(r.is_err(), "case {i} was accepted");
    }

    // Out of place with mismatched lengths.
    let input = vec![Complex::new(0.0f32, 0.0); 2 * n];
    let mut output = vec![Complex::new(0.0f32, 0.0); n];
    let mut scratch = plan.make_batched_aos_scratch();
    let r = catch_unwind(AssertUnwindSafe(|| plan.execute_batched_aos_to(&input, &mut output, &mut scratch)));
    assert!(r.is_err(), "mismatched out-of-place lengths were accepted");

    // The lane-major entry rejects a buffer shaped for another length or lane count, and short
    // scratch.
    let lanes = Planner::<f32>::new().lanes();
    let mut scratch = plan.make_scratch();
    for (bins, l) in [(n / 2, lanes), (n, lanes + 1)] {
        let mut data = LaneMajor::<f32>::zeroed(bins, l, 1);
        let r = catch_unwind(AssertUnwindSafe(|| plan.execute_batched(&mut data, &mut scratch)));
        assert!(r.is_err(), "lane-major buffer of {bins} bins at {l} lanes was accepted");
    }
    let mut data = plan.make_buffer(1);
    let mut short = AlignedComplex::<f32>::zeroed(plan.scratch_len() - 1);
    let r = catch_unwind(AssertUnwindSafe(|| plan.execute_batched(&mut data, &mut short)));
    assert!(r.is_err(), "short lane-major scratch was accepted");
}

const REAL_SINGLE_LENS: [usize; 23] = [
    2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 32, 64, 128, 256, 512, 1024, 2048, 4096, 16384, 40,
];

macro_rules! real_single_check {
    ($name:ident, $E:ty) => {
        #[inline(never)]
        fn $name(rng: &mut StdRng) {
            let eps = <$E as FftReal>::EPSILON;

            // Every length through its planned path, and the small-body lengths also through the
            // complex plan + split/merge pass.
            for (n, small) in REAL_SINGLE_LENS.iter().map(|&n| (n, true)).chain([4, 6, 14, 24].map(|n| (n, false))) {
                let fwd = Planner::<$E>::new().plan_real_single(n, Direction::Forward).__with_small_body(small);
                let inv = Planner::<$E>::new().plan_real_single(n, Direction::Inverse).__with_small_body(small);
                let mut scratch = AlignedComplex::<$E>::zeroed(fwd.scratch_len().max(inv.scratch_len()));

                // r2c
                let x: Vec<$E> = (0..n).map(|_| rng.random_range(-1.0..1.0) as $E).collect();
                let x64: Vec<f64> = x.iter().map(|&v| v as f64).collect();
                let norm = x64.iter().map(|v| v * v).sum::<f64>().sqrt();
                let before = x.clone();
                let mut spec = vec![Complex::new(0.0 as $E, 0.0); n / 2 + 1];
                fwd.execute_r2c(&x, &mut spec, &mut scratch);
                assert!(x == before, "r2c modified its input");

                let want = real_oracle(&x64);
                let tol = real_tol_eps(n, norm, eps);
                for (k, (g, w)) in spec.iter().zip(&want).enumerate() {
                    let err = (g.re as f64 - w.re).hypot(g.im as f64 - w.im);
                    assert!(
                        err <= tol,
                        "{} r2c N={n} bin {k}: got ({}, {}), want ({}, {}), err {err:e} > {tol:e}",
                        stringify!($E),
                        g.re,
                        g.im,
                        w.re,
                        w.im
                    );
                }
                assert_eq!(spec[0].im, 0.0, "r2c N={n}: DC imag");
                assert_eq!(spec[n / 2].im, 0.0, "r2c N={n}: Nyquist imag");

                // c2r of an independent random half spectrum, junk edge imaginaries included.
                let s: Vec<Complex<$E>> = (0..=n / 2)
                    .map(|_| Complex::new(rng.random_range(-1.0..1.0) as $E, rng.random_range(-1.0..1.0) as $E))
                    .collect();
                let s64: Vec<Complex<f64>> = s.iter().map(|z| Complex::new(z.re as f64, z.im as f64)).collect();
                // 2-norm of the Hermitian extension (at most twice the half spectrum's energy).
                let snorm = (s64.iter().map(|z| z.re * z.re + z.im * z.im).sum::<f64>() * 2.0).sqrt();
                let sbefore = s.clone();
                let mut y = vec![0.0 as $E; n];
                inv.execute_c2r(&s, &mut y, &mut scratch);
                assert!(s == sbefore, "c2r modified its input");

                let want = real_inverse_oracle(&s64, n);
                // The inverse maps a spectrum error of 2-norm e to a signal error of 2-norm sqrt(N) e.
                let tol = 2.0 * real_tol_eps(n, snorm, eps) * (n as f64).sqrt();
                for (i, (g, w)) in y.iter().zip(&want).enumerate() {
                    let err = (*g as f64 - w).abs();
                    assert!(
                        err <= tol,
                        "{} c2r N={n} sample {i}: got {g}, want {w}, err {err:e} > {tol:e}",
                        stringify!($E)
                    );
                }

                // Symmetric on both sides: c2r(r2c(x)) == x.
                let fs = Planner::<$E>::new()
                    .plan_real_single(n, Direction::Forward)
                    .__with_small_body(small)
                    .with_normalization(Normalization::Symmetric);
                let is = Planner::<$E>::new()
                    .plan_real_single(n, Direction::Inverse)
                    .__with_small_body(small)
                    .with_normalization(Normalization::Symmetric);
                fs.execute_r2c(&x, &mut spec, &mut scratch);
                is.execute_c2r(&spec, &mut y, &mut scratch);
                let tol = 4.0 * real_tol_eps(n, norm, eps);
                for (i, (g, w)) in y.iter().zip(&x64).enumerate() {
                    let err = (*g as f64 - w).abs();
                    assert!(
                        err <= tol,
                        "{} real Symmetric roundtrip N={n} sample {i}: err {err:e} > {tol:e}",
                        stringify!($E)
                    );
                }
            }
        }
    };
}

real_single_check!(check_real_single_f32, f32);
real_single_check!(check_real_single_f64, f64);

/// One-signal r2c / c2r against direct f64 DFTs, every length from the smallest, both
/// precisions, plus a normalized roundtrip.
#[test]
fn real_single_matches_the_oracle() {
    let mut rng = StdRng::seed_from_u64(0xF17_5EA1);
    check_real_single_f32(&mut rng);
    check_real_single_f64(&mut rng);
}

/// Single real plans of even `N` in 4..=24 run the straight-line real body on any multi-lane
/// backend. Lane-batched ones do up to 16, plus r2c 18 and 20 (where it measured faster), and
/// 2 and 26 never do.
#[test]
fn small_real_lengths_run_the_real_body() {
    for n in (2..=26).step_by(2) {
        let single = (4..=24).contains(&n);
        for dir in [Direction::Forward, Direction::Inverse] {
            let batched = (4..=16).contains(&n) || n == 20 || (n == 18 && dir == Direction::Forward);
            let s32 = single && Planner::<f32>::new().lanes() >= 2;
            let s64 = single && Planner::<f64>::new().lanes() >= 2;
            assert_eq!(Planner::<f32>::new().plan_real_single(n, dir).__uses_small_body(), s32, "f32 single N={n}");
            assert_eq!(Planner::<f64>::new().plan_real_single(n, dir).__uses_small_body(), s64, "f64 single N={n}");
            assert_eq!(Planner::<f32>::new().plan_real(n, dir).__uses_small_body(), batched, "f32 batched N={n} {dir:?}");
            assert_eq!(Planner::<f64>::new().plan_real(n, dir).__uses_small_body(), batched, "f64 batched N={n} {dir:?}");
        }
    }
}

#[test]
fn real_single_rejects_bad_buffers() {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    let n = 64;
    let fwd = Planner::<f32>::new().plan_real_single(n, Direction::Forward);
    let inv = Planner::<f32>::new().plan_real_single(n, Direction::Inverse);
    let sl = fwd.scratch_len();

    let r2c = |x: usize, o: usize, s: usize| {
        let x = vec![0.0f32; x];
        let mut o = vec![Complex::new(0.0f32, 0.0); o];
        let mut sc = AlignedComplex::<f32>::zeroed(s);
        catch_unwind(AssertUnwindSafe(|| fwd.execute_r2c(&x, &mut o, &mut sc))).is_err()
    };
    assert!(!r2c(n, n / 2 + 1, sl), "valid r2c rejected");
    assert!(r2c(n - 2, n / 2 + 1, sl), "short r2c input accepted");
    assert!(r2c(n, n / 2, sl), "short r2c output accepted");
    assert!(r2c(n, n / 2 + 1, sl - 1), "short r2c scratch accepted");

    let c2r = |x: usize, o: usize| {
        let x = vec![Complex::new(0.0f32, 0.0); x];
        let mut o = vec![0.0f32; o];
        let mut sc = AlignedComplex::<f32>::zeroed(sl);
        catch_unwind(AssertUnwindSafe(|| inv.execute_c2r(&x, &mut o, &mut sc))).is_err()
    };
    assert!(!c2r(n / 2 + 1, n), "valid c2r rejected");
    assert!(c2r(n / 2, n), "short c2r input accepted");
    assert!(c2r(n / 2 + 1, n + 2), "long c2r output accepted");

    // Direction mismatch.
    let x = vec![0.0f32; n];
    let mut o = vec![Complex::new(0.0f32, 0.0); n / 2 + 1];
    let mut sc = AlignedComplex::<f32>::zeroed(sl);
    assert!(catch_unwind(AssertUnwindSafe(|| inv.execute_r2c(&x, &mut o, &mut sc))).is_err());
}

macro_rules! single_api_check {
    ($name:ident, $E:ty) => {
        #[inline(never)]
        fn $name(rng: &mut StdRng) {
            // Every single kind out of place: small bodies (2..23, the multi-complex primes 11, 13,
            // 23), codelets (8..512), small two-pass (48), lane 0 (53), Rader (257), Bluestein
            // (1030), planar, and the forced two-pass (`true`).
            let cases = [
                (2usize, false),
                (5, false),
                (11, false),
                (13, false),
                (23, false),
                (32, false),
                (128, false),
                (512, false),
                (8, false),
                (16, false),
                (48, false),
                (53, false),
                (64, false),
                (256, false),
                (257, false),
                (1024, false),
                (1030, false),
                (4096, false),
                (4096, true),
                (1000, false),
                (1536, true),
            ];
            for (n, two_pass) in cases {
                let x: Vec<Complex<$E>> = (0..n)
                    .map(|_| Complex::new(rng.random_range(-1.0..1.0) as $E, rng.random_range(-1.0..1.0) as $E))
                    .collect();
                let x64: Vec<Complex<f64>> = x.iter().map(|z| Complex::new(z.re as f64, z.im as f64)).collect();

                for norm in [Normalization::Unitary, Normalization::Symmetric] {
                    let mut fwd = Planner::<$E>::new().plan_single(n, Direction::Forward).with_normalization(norm);
                    if two_pass {
                        fwd = fwd.__with_two_pass();
                        assert!(fwd.__uses_two_pass(), "N={n} did not take the two-pass path");
                    }
                    let mut scratch = fwd.make_scratch();

                    // Out of place: input untouched, output = the scaled DFT.
                    let before = x.clone();
                    let mut out = vec![Complex::new(0.0 as $E, 0.0); n];
                    fwd.execute_to(&x, &mut out, &mut scratch);
                    assert!(x == before, "execute_to modified its input");

                    let f = match norm {
                        Normalization::Unitary => 1.0 / n as f64,
                        _ => 1.0 / (n as f64).sqrt(),
                    };
                    let want: Vec<Complex<f64>> = oracle(&x64, Direction::Forward)
                        .iter()
                        .map(|z| Complex::new(z.re * f, z.im * f))
                        .collect();
                    let got: Vec<Complex<f64>> = out.iter().map(|z| Complex::new(z.re as f64, z.im as f64)).collect();
                    assert_close(
                        &got,
                        &want,
                        tol::<$E>(n) * f,
                        &format!("{} single {norm:?} N={n} two-pass {two_pass}", stringify!($E)),
                    );

                    // In place agrees with out of place bit for bit.
                    let mut inplace = x.clone();
                    fwd.execute(&mut inplace, &mut scratch);
                    assert!(inplace == out, "{} N={n}: execute and execute_to differ", stringify!($E));

                    // A Preserve plan's destroying entry preserves.
                    let mut src = x.clone();
                    let mut dout = vec![Complex::new(0.0 as $E, 0.0); n];
                    fwd.execute_to_destroying(&mut src, &mut dout, &mut scratch);
                    assert!(src == x && dout == out, "{} N={n}: Preserve execute_to_destroying", stringify!($E));

                    // A Destroy plan, with exactly its own scratch: bit-identical. A forced
                    // two-pass whose split is whole tiles keeps its intermediate in the input.
                    let mut dfwd = Planner::<$E>::new()
                        .with_input(InputPolicy::Destroy)
                        .plan_single(n, Direction::Forward)
                        .with_normalization(norm);
                    if two_pass {
                        dfwd = dfwd.__with_two_pass();
                        assert!(
                            dfwd.destroying_scratch_len() < dfwd.scratch_len(),
                            "{} N={n}: destroying two-pass scratch did not shrink",
                            stringify!($E)
                        );
                    }
                    assert_eq!(dfwd.scratch_len(), fwd.scratch_len());
                    let mut dscratch = dfwd.make_destroying_scratch();
                    let mut src = x.clone();
                    let mut dout = vec![Complex::new(0.0 as $E, 0.0); n];
                    dfwd.execute_to_destroying(&mut src, &mut dout, &mut dscratch);
                    assert!(dout == out, "{} N={n} two-pass {two_pass}: Destroy differs", stringify!($E));
                }
            }

            // Wrong lengths on the out-of-place entry.
            use std::panic::{AssertUnwindSafe, catch_unwind};
            let plan = Planner::<$E>::new().plan_single(64, Direction::Forward);
            let x = vec![Complex::new(0.0 as $E, 0.0); 64];
            let mut out = vec![Complex::new(0.0 as $E, 0.0); 63];
            let mut scratch = plan.make_scratch();
            assert!(catch_unwind(AssertUnwindSafe(|| plan.execute_to(&x, &mut out, &mut scratch))).is_err());
        }
    };
}

single_api_check!(check_single_api_f32, f32);
single_api_check!(check_single_api_f64, f64);

/// `SinglePlan::with_normalization` and the out-of-place `execute_to`.
#[test]
fn single_normalized_out_of_place_matches_the_oracle() {
    let mut rng = StdRng::seed_from_u64(0xF17_0071);
    check_single_api_f32(&mut rng);
    check_single_api_f64(&mut rng);
}

macro_rules! single_batch_check {
    ($name:ident, $E:ty) => {
        #[inline(never)]
        fn $name(rng: &mut StdRng) {
            let lanes = Planner::<$E>::new().lanes();

            for n in AOS_LENS {
                for dir in [Direction::Forward, Direction::Inverse] {
                    for norm in [Normalization::None, Normalization::Unitary] {
                        let plan = Planner::<$E>::new().plan_single(n, dir).with_normalization(norm);
                        let mut scratch = plan.make_batched_aos_scratch();
                        let f = match norm {
                            Normalization::Unitary => 1.0 / n as f64,
                            _ => 1.0,
                        };

                        let count = lanes + 3;
                        let input: Vec<Complex<$E>> = (0..count * n)
                            .map(|_| Complex::new(rng.random_range(-1.0..1.0) as $E, rng.random_range(-1.0..1.0) as $E))
                            .collect();
                        let mut data = input.clone();
                        plan.execute_batched_aos(&mut data, &mut scratch);

                        // Out of place: input untouched, output bit-identical to in place (which
                        // the oracle checks below).
                        let before = input.clone();
                        let mut out = vec![Complex::new(0.0 as $E, 0.0); count * n];
                        plan.execute_batched_aos_to(&input, &mut out, &mut scratch);
                        assert!(input == before, "execute_batched_aos_to modified its input");
                        assert!(out == data, "{} N={n}: batched AoS in and out of place differ", stringify!($E));

                        for t in 0..count {
                            let x: Vec<Complex<f64>> = input[t * n..(t + 1) * n]
                                .iter()
                                .map(|z| Complex::new(z.re as f64, z.im as f64))
                                .collect();
                            let want: Vec<Complex<f64>> =
                                oracle(&x, dir).iter().map(|z| Complex::new(z.re * f, z.im * f)).collect();
                            let got: Vec<Complex<f64>> = data[t * n..(t + 1) * n]
                                .iter()
                                .map(|z| Complex::new(z.re as f64, z.im as f64))
                                .collect();
                            assert_close(
                                &got,
                                &want,
                                tol::<$E>(n) * f,
                                &format!("{} SinglePlan batch N={n} {dir:?} {norm:?} signal {t}", stringify!($E)),
                            );
                        }
                    }
                }
            }
        }
    };
}

single_batch_check!(check_single_batch_f32, f32);
single_batch_check!(check_single_batch_f64, f64);

/// `SinglePlan::execute_batched_aos` (single path per signal, or the lane-major route for
/// scalar-path sizes) against the naive DFT, with and without normalization.
#[test]
fn single_batched_aos_matches_the_oracle() {
    let mut rng = StdRng::seed_from_u64(0xF17_5B47);
    check_single_batch_f32(&mut rng);
    check_single_batch_f64(&mut rng);
}

macro_rules! real_many_check {
    ($name:ident, $E:ty) => {
        #[inline(never)]
        fn $name(rng: &mut StdRng) {
            let eps = <$E as FftReal>::EPSILON;

            for n in REAL_SINGLE_LENS {
                let fwd = Planner::<$E>::new().plan_real_single(n, Direction::Forward);
                let inv = Planner::<$E>::new().plan_real_single(n, Direction::Inverse);
                let mut scratch = AlignedComplex::<$E>::zeroed(fwd.scratch_len().max(inv.scratch_len()));
                let h = n / 2;

                // `big` spans two row blocks plus a ragged one (`tuning::REAL_MANY_BLOCK_BYTES`).
                let block = thermite_fft::internals::tuning::REAL_MANY_BLOCK_BYTES / (h * size_of::<Complex<$E>>());
                let big = if (64..=512).contains(&n) { 2 * block.max(1) + 3 } else { 0 };
                for k in [1usize, 3, big] {
                    if k == 0 {
                        continue;
                    }
                    // At `big`, the signals at the block edges and the last one (the oracle is O(n^2)).
                    let checked: Vec<usize> = if k == big && k > 3 {
                        vec![0, block - 1, block, 2 * block - 1, 2 * block, k - 1]
                    } else {
                        (0..k).collect()
                    };
                    // r2c of k signals.
                    let x: Vec<$E> = (0..k * n).map(|_| rng.random_range(-1.0..1.0) as $E).collect();
                    let mut spec = vec![Complex::new(0.0 as $E, 0.0); k * (h + 1)];
                    fwd.execute_r2c_many(&x, &mut spec, &mut scratch);

                    for &t in &checked {
                        let x64: Vec<f64> = x[t * n..(t + 1) * n].iter().map(|&v| v as f64).collect();
                        let norm = x64.iter().map(|v| v * v).sum::<f64>().sqrt();
                        let tol = real_tol_eps(n, norm, eps);
                        for (b, w) in real_oracle(&x64).iter().enumerate() {
                            let g = spec[t * (h + 1) + b];
                            let err = (g.re as f64 - w.re).hypot(g.im as f64 - w.im);
                            assert!(err <= tol, "{} r2c_many N={n} k={k} signal {t} bin {b}: err {err:e} > {tol:e}", stringify!($E));
                        }
                    }

                    // c2r of k spectra.
                    let s: Vec<Complex<$E>> = (0..k * (h + 1))
                        .map(|_| Complex::new(rng.random_range(-1.0..1.0) as $E, rng.random_range(-1.0..1.0) as $E))
                        .collect();
                    let mut y = vec![0.0 as $E; k * n];
                    inv.execute_c2r_many(&s, &mut y, &mut scratch);

                    for &t in &checked {
                        let s64: Vec<Complex<f64>> =
                            s[t * (h + 1)..(t + 1) * (h + 1)].iter().map(|z| Complex::new(z.re as f64, z.im as f64)).collect();
                        let snorm = (s64.iter().map(|z| z.re * z.re + z.im * z.im).sum::<f64>() * 2.0).sqrt();
                        let tol = 2.0 * real_tol_eps(n, snorm, eps) * (n as f64).sqrt();
                        for (i, w) in real_inverse_oracle(&s64, n).iter().enumerate() {
                            let err = (y[t * n + i] as f64 - w).abs();
                            assert!(err <= tol, "{} c2r_many N={n} k={k} signal {t} sample {i}: err {err:e} > {tol:e}", stringify!($E));
                        }
                    }
                }

                // Mismatched batch lengths are rejected.
                use std::panic::{AssertUnwindSafe, catch_unwind};
                let x = vec![0.0 as $E; 2 * n];
                let mut spec = vec![Complex::new(0.0 as $E, 0.0); h + 1];
                assert!(catch_unwind(AssertUnwindSafe(|| fwd.execute_r2c_many(&x, &mut spec, &mut scratch))).is_err());
            }
        }
    };
}

real_many_check!(check_real_many_f32, f32);
real_many_check!(check_real_many_f64, f64);

/// `execute_r2c_many` / `execute_c2r_many` against direct f64 DFTs per signal.
#[test]
fn real_many_matches_the_oracle() {
    let mut rng = StdRng::seed_from_u64(0xF17_3A27);
    check_real_many_f32(&mut rng);
    check_real_many_f64(&mut rng);
}

macro_rules! cache_check {
    ($name:ident, $E:ty) => {
        #[inline(never)]
        fn $name(rng: &mut StdRng) {
            use std::sync::Arc;

            let mut planner = Planner::<$E>::new();

            for n in [16usize, 64, 97, 256, 1000] {
                let x: Vec<Complex<$E>> = (0..n)
                    .map(|_| Complex::new(rng.random_range(-1.0..1.0) as $E, rng.random_range(-1.0..1.0) as $E))
                    .collect();
                let x64: Vec<Complex<f64>> = x.iter().map(|z| Complex::new(z.re as f64, z.im as f64)).collect();

                for (dir, norm) in [
                    (Direction::Forward, Normalization::None),
                    (Direction::Inverse, Normalization::None),
                    (Direction::Inverse, Normalization::Unitary),
                ] {
                    let cached = planner.cached_single(n, dir, norm).clone();
                    assert!(Arc::ptr_eq(&cached, &planner.cached_single(n, dir, norm)), "same key, new plan");
                    assert_eq!((cached.len(), cached.direction(), cached.normalization()), (n, dir, norm));

                    let fresh = Planner::<$E>::new().plan_single(n, dir).with_normalization(norm);
                    let mut scratch = cached.make_scratch();

                    let mut a = x.clone();
                    cached.execute(&mut a, &mut scratch);
                    let mut b = x.clone();
                    fresh.execute(&mut b, &mut scratch);
                    assert!(a == b, "{} N={n} {dir:?} {norm:?}: cached plan differs from uncached", stringify!($E));

                    let f = if norm == Normalization::Unitary { 1.0 / n as f64 } else { 1.0 };
                    let want: Vec<Complex<f64>> =
                        oracle(&x64, dir).iter().map(|z| Complex::new(z.re * f, z.im * f)).collect();
                    let got: Vec<Complex<f64>> = a.iter().map(|z| Complex::new(z.re as f64, z.im as f64)).collect();
                    assert_close(&got, &want, tol::<$E>(n) * f, &format!("{} cached N={n} {dir:?} {norm:?}", stringify!($E)));
                }

                // Distinct keys never share a plan.
                let f = planner.cached_single(n, Direction::Forward, Normalization::None).clone();
                let i = planner.cached_single(n, Direction::Inverse, Normalization::None).clone();
                let u = planner.cached_single(n, Direction::Inverse, Normalization::Unitary).clone();
                let s = planner.cached_single(n, Direction::Inverse, Normalization::Symmetric).clone();
                assert!(!Arc::ptr_eq(&f, &i) && !Arc::ptr_eq(&i, &u) && !Arc::ptr_eq(&u, &s));
                assert_eq!(s.normalization(), Normalization::Symmetric);
            }

            // Every kind memoizes, and kinds and shapes do not collide.
            let p = planner.cached_plan(64, Direction::Forward, Normalization::None).clone();
            assert!(Arc::ptr_eq(&p, &planner.cached_plan(64, Direction::Forward, Normalization::None)));
            assert!(!Arc::ptr_eq(&p, &planner.cached_plan(128, Direction::Forward, Normalization::None)));
            let r = planner.cached_real(64, Direction::Forward, Normalization::None).clone();
            assert!(Arc::ptr_eq(&r, &planner.cached_real(64, Direction::Forward, Normalization::None)));
            let rs = planner.cached_real_single(64, Direction::Inverse, Normalization::Unitary).clone();
            assert!(Arc::ptr_eq(&rs, &planner.cached_real_single(64, Direction::Inverse, Normalization::Unitary)));
            assert_eq!(rs.direction(), Direction::Inverse);
            assert!(!Arc::ptr_eq(&rs, &planner.cached_real_single(64, Direction::Forward, Normalization::Unitary)));
            let nd = planner.cached_nd(&[8, 16], Direction::Forward, Normalization::None).clone();
            assert!(Arc::ptr_eq(&nd, &planner.cached_nd(&[8, 16], Direction::Forward, Normalization::None)));
            assert!(!Arc::ptr_eq(&nd, &planner.cached_nd(&[16, 8], Direction::Forward, Normalization::None)));
            let rnd = planner.cached_real_nd(&[8, 16], Direction::Forward, Normalization::None).clone();
            assert!(Arc::ptr_eq(&rnd, &planner.cached_real_nd(&[8, 16], Direction::Forward, Normalization::None)));

            // Eviction: 5 lengths x 4 single keys, plus 2 + 1 + 2 + 2 + 1 above.
            assert_eq!(planner.cached_count(), 5 * 4 + 8);
            let big = planner.cached_single(1000, Direction::Forward, Normalization::None).clone();
            planner.retain_cached(|shape| shape.iter().product::<usize>() < 256);
            // Lengths 256 and 1000 go, while 16, 64, 97 and every shape above stay.
            assert_eq!(planner.cached_count(), 3 * 4 + 8);
            assert!(!Arc::ptr_eq(&big, &planner.cached_single(1000, Direction::Forward, Normalization::None)));
            let small = planner.cached_single(16, Direction::Forward, Normalization::None).clone();
            assert!(Arc::ptr_eq(&small, &planner.cached_single(16, Direction::Forward, Normalization::None)));

            planner.clear_cache();
            assert_eq!(planner.cached_count(), 0);
            assert!(!Arc::ptr_eq(&small, &planner.cached_single(16, Direction::Forward, Normalization::None)));

            // The FFT policy is the planner's type, so each cache holds one policy's plans: a
            // compact planner serves two-level plans, the default one flat plans.
            {
                let flat = planner.cached_plan(1024, Direction::Forward, Normalization::None).clone();
                let mut cp = Planner::<$E>::with_policy::<thermite_fft::CompactFft>();
                let compact = cp.cached_plan(1024, Direction::Forward, Normalization::None).clone();
                assert!(matches!(&compact.root, thermite_fft::Node::Stockham { two_level: Some(_), .. }));
                assert!(matches!(&flat.root, thermite_fft::Node::Stockham { two_level: None, .. }));
                assert!(Arc::ptr_eq(&compact, &cp.cached_plan(1024, Direction::Forward, Normalization::None)));
                assert!(Arc::ptr_eq(&flat, &planner.cached_plan(1024, Direction::Forward, Normalization::None)));
            }

            // An evicted plan the caller still holds keeps working.
            let x: Vec<Complex<$E>> = (0..1000).map(|k| Complex::new((k % 7) as $E, 0.0)).collect();
            let x64: Vec<Complex<f64>> = x.iter().map(|z| Complex::new(z.re as f64, z.im as f64)).collect();
            let mut a = x.clone();
            let mut scratch = big.make_scratch();
            big.execute(&mut a, &mut scratch);
            let got: Vec<Complex<f64>> = a.iter().map(|z| Complex::new(z.re as f64, z.im as f64)).collect();
            assert_close(&got, &oracle(&x64, Direction::Forward), tol::<$E>(1000) * 7.0, "evicted plan");
        }
    };
}

cache_check!(check_cache_f32, f32);
cache_check!(check_cache_f64, f64);

/// `Planner::cached_*`: oracle-correct, identical to uncached plans, one `Arc` per key,
/// distinct keys never collide, and `retain_cached` / `clear_cache` evict.
#[test]
fn planner_cache_memoizes_and_evicts() {
    let mut rng = StdRng::seed_from_u64(0xF17_CAC4);
    check_cache_f32(&mut rng);
    check_cache_f64(&mut rng);
}
