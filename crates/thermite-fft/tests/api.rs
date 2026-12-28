//! The public convenience entry points against the oracles: batched AoS signals
//! (`Plan::execute_batched_aos{,_to}`), the single-signal real FFT (`RealSinglePlan`), and
//! `SinglePlan`'s normalization / out-of-place forms. Only dispatched f32/f64 entry points,
//! so this binary stays small.

use rand::prelude::*;
use rand::rngs::StdRng;

use thermite_complex::Complex;

use thermite_fft::internals::plan::{Node, root_of};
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
                assert!(matches!(root_of(&compact), Node::Stockham { two_level: Some(_), .. }));
                assert!(matches!(root_of(&flat), Node::Stockham { two_level: None, .. }));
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

/// The lane-major `try_execute_batched*` forms: each refusal names what was wrong, with
/// numbers taken from the plan, and a valid call matches `execute_batched` bit for bit.
#[test]
fn try_execute_batched_reports_bad_buffers() {
    use thermite_fft::ExecuteError;

    let n = 64usize;
    let plan = Planner::<f32>::new().plan(n, Direction::Forward);
    let lanes = Planner::<f32>::new().lanes();
    let mut scratch = plan.make_scratch();

    // Laid out for another length, then for another lane count.
    for (bins, l) in [(n / 2, lanes), (n, lanes + 1)] {
        let mut data = LaneMajor::<f32>::zeroed(bins, l, 1);
        assert_eq!(
            plan.try_execute_batched(&mut data, &mut scratch),
            Err(ExecuteError::Layout { bins: n, lanes, found_bins: bins, found_lanes: l })
        );
    }

    // Scratch one value short.
    let mut data = plan.make_buffer(1);
    let mut short = AlignedComplex::<f32>::zeroed(plan.scratch_len() - 1);
    assert_eq!(
        plan.try_execute_batched(&mut data, &mut short),
        Err(ExecuteError::Scratch { needed: plan.scratch_len(), found: plan.scratch_len() - 1 })
    );

    // Output of another size.
    let input = plan.make_buffer(2);
    let mut output = plan.make_buffer(1);
    assert_eq!(
        plan.try_execute_batched_to(&input, &mut output, &mut scratch),
        Err(ExecuteError::Output { expected: input.len(), found: output.len() })
    );

    // Output of the same size, laid out for another length.
    let input = plan.make_buffer(1);
    let mut output = LaneMajor::<f32>::zeroed(n / 2, lanes, 2);
    assert_eq!(
        plan.try_execute_batched_to(&input, &mut output, &mut scratch),
        Err(ExecuteError::Layout { bins: n, lanes, found_bins: n / 2, found_lanes: lanes })
    );

    // Valid: the same signals through both forms.
    let fill = |buf: &mut LaneMajor<f32>| {
        for t in 0..lanes {
            let signal: Vec<Complex<f32>> = (0..n)
                .map(|i| Complex { re: ((i * 3 + t * 7) % 11) as f32 - 5.0, im: ((i + 2 * t) % 5) as f32 })
                .collect();
            buf.pack_signal(t, &signal);
        }
    };
    let (mut want, mut got) = (plan.make_buffer(1), plan.make_buffer(1));
    fill(&mut want);
    fill(&mut got);
    plan.execute_batched(&mut want, &mut scratch);
    assert_eq!(plan.try_execute_batched(&mut got, &mut scratch), Ok(()));

    let (mut a, mut b) = (vec![Complex { re: 0.0f32, im: 0.0 }; n], vec![Complex { re: 0.0f32, im: 0.0 }; n]);
    for t in 0..lanes {
        want.unpack(t, &mut a);
        got.unpack(t, &mut b);
        for k in 0..n {
            assert_eq!((a[k].re, a[k].im), (b[k].re, b[k].im), "lane {t}, bin {k}");
        }
    }

    // Out of place, both forms, against the in-place result.
    let mut src = plan.make_buffer(1);
    fill(&mut src);
    let mut out = plan.make_buffer(1);
    assert_eq!(plan.try_execute_batched_to(&src, &mut out, &mut scratch), Ok(()));
    let mut out_d = plan.make_buffer(1);
    let mut scratch_d = AlignedComplex::<f32>::zeroed(plan.scratch_len().max(plan.destroying_scratch_len()));
    assert_eq!(plan.try_execute_batched_to_destroying(&mut src, &mut out_d, &mut scratch_d), Ok(()));
    for t in 0..lanes {
        want.unpack(t, &mut a);
        out.unpack(t, &mut b);
        for k in 0..n {
            assert_eq!((a[k].re, a[k].im), (b[k].re, b[k].im), "to: lane {t}, bin {k}");
        }
        out_d.unpack(t, &mut b);
        for k in 0..n {
            assert_eq!((a[k].re, a[k].im), (b[k].re, b[k].im), "destroying: lane {t}, bin {k}");
        }
    }
}

/// A single transform past the streaming threshold whose split `2000 x 1250` has rows that are
/// not whole vectors, on an aligned buffer. A unit impulse at `n = 1` gives `e^{-2 pi i k / N}`.
#[test]
fn large_single_with_ragged_rows() {
    let n = 2_500_000usize;
    let plan = Planner::<f32>::new().plan_single(n, Direction::Forward);
    let mut scratch = plan.make_scratch();
    let mut data = AlignedComplex::<f32>::zeroed(n);
    data[1] = Complex { re: 1.0, im: 0.0 };
    plan.execute(&mut data, &mut scratch);
    for k in (0..n).step_by(1009) {
        let (s, c) = (-std::f64::consts::TAU * k as f64 / n as f64).sin_cos();
        let z = data[k];
        assert!((z.re as f64 - c).abs() < 1e-5 && (z.im as f64 - s).abs() < 1e-5, "bin {k}: {z:?}, want ({c}, {s})");
    }
}

/// The real plan's lane-major `try_execute_batched`: swapped buffers and a short scratch
/// are named, and a valid call matches `execute_batched` bit for bit.
#[test]
fn try_execute_real_batched_reports_bad_buffers() {
    use thermite_fft::ExecuteError;

    let n = 64usize;
    let (sig, spec) = (n / 2, n / 2 + 1);
    let plan = Planner::<f32>::new().plan_real(n, Direction::Forward);
    let lanes = Planner::<f32>::new().lanes();
    let mut scratch = plan.make_scratch();

    // Signal and spectrum buffers swapped: the source is tested first.
    let wrong_src = plan.make_spectrum_buffer();
    let mut wrong_dst = plan.make_signal_buffer();
    assert_eq!(
        plan.try_execute_batched(&wrong_src, &mut wrong_dst, &mut scratch),
        Err(ExecuteError::Layout { bins: sig, lanes, found_bins: spec, found_lanes: lanes })
    );

    let mut src = plan.make_signal_buffer();
    assert_eq!(
        plan.try_execute_batched(&src, &mut wrong_dst, &mut scratch),
        Err(ExecuteError::Layout { bins: spec, lanes, found_bins: sig, found_lanes: lanes })
    );

    let mut dst = plan.make_spectrum_buffer();
    if plan.scratch_len() > 0 {
        let mut short = AlignedComplex::<f32>::zeroed(plan.scratch_len() - 1);
        assert_eq!(
            plan.try_execute_batched(&src, &mut dst, &mut short),
            Err(ExecuteError::Scratch { needed: plan.scratch_len(), found: plan.scratch_len() - 1 })
        );
    }

    for t in 0..lanes {
        let x: Vec<f32> = (0..n).map(|i| ((i * 5 + t * 3) % 13) as f32 - 6.0).collect();
        src.pack_real(t, &x);
    }
    let mut want = plan.make_spectrum_buffer();
    plan.execute_batched(&src, &mut want, &mut scratch);
    assert_eq!(plan.try_execute_batched(&src, &mut dst, &mut scratch), Ok(()));

    let zero = Complex { re: 0.0f32, im: 0.0 };
    let (mut a, mut b) = (vec![zero; spec], vec![zero; spec]);
    for t in 0..lanes {
        want.unpack(t, &mut a);
        dst.unpack(t, &mut b);
        for k in 0..spec {
            assert_eq!((a[k].re, a[k].im), (b[k].re, b[k].im), "lane {t}, bin {k}");
        }
    }
}

/// `try_execute_r2c` / `try_execute_c2r` refuse what the panicking forms panic on, name
/// what was wrong, and otherwise run the same transform as they and the unchecked forms do.
#[test]
fn try_execute_real_reports_bad_buffers() {
    use thermite_fft::ExecuteError;

    for (n, small) in [(8usize, true), (64, true), (64, false), (1024, false)] {
        let h = n / 2;
        let fwd = Planner::<f32>::new().plan_real_single(n, Direction::Forward).__with_small_body(small);
        let inv = Planner::<f32>::new().plan_real_single(n, Direction::Inverse).__with_small_body(small);
        let mut scratch = fwd.make_scratch();

        let x: Vec<f32> = (0..n).map(|i| ((i * 7 + 3) % 11) as f32 - 5.0).collect();
        let zero = Complex { re: 0.0f32, im: 0.0 };
        let mut spec = vec![zero; h + 1];

        // Wrong direction.
        assert_eq!(inv.try_execute_r2c(&x, &mut spec, &mut scratch), Err(ExecuteError::Direction), "n = {n}");
        let mut back = vec![0.0f32; n];
        assert_eq!(fwd.try_execute_c2r(&spec, &mut back, &mut scratch), Err(ExecuteError::Direction), "n = {n}");

        // Wrong lengths, and nothing written.
        assert_eq!(
            fwd.try_execute_r2c(&x[..n - 1], &mut spec, &mut scratch),
            Err(ExecuteError::Input { expected: n, found: n - 1 })
        );
        assert_eq!(
            fwd.try_execute_r2c(&x, &mut spec[..h], &mut scratch),
            Err(ExecuteError::Output { expected: h + 1, found: h })
        );
        assert_eq!(
            inv.try_execute_c2r(&spec[..h], &mut back, &mut scratch),
            Err(ExecuteError::Input { expected: h + 1, found: h })
        );
        assert_eq!(
            inv.try_execute_c2r(&spec, &mut back[..n - 1], &mut scratch),
            Err(ExecuteError::Output { expected: n, found: n - 1 })
        );
        assert!(spec.iter().all(|c| c.re == 0.0 && c.im == 0.0) && back.iter().all(|&v| v == 0.0), "n = {n}");

        // A scratch that is too short, on the path that uses one.
        if !small && fwd.scratch_len() > 0 {
            let mut none = AlignedComplex::<f32>::zeroed(0);
            assert_eq!(
                fwd.try_execute_r2c(&x, &mut spec, &mut none),
                Err(ExecuteError::Scratch { needed: fwd.scratch_len(), found: 0 })
            );
        }

        // Valid calls: the three forms agree bit for bit.
        let mut want = vec![zero; h + 1];
        fwd.execute_r2c(&x, &mut want, &mut scratch);
        assert_eq!(fwd.try_execute_r2c(&x, &mut spec, &mut scratch), Ok(()));
        let mut raw = vec![zero; h + 1];
        // SAFETY: a forward plan with `n` samples in, `h + 1` bins out and its own scratch.
        unsafe { fwd.execute_r2c_unchecked(&x, &mut raw, &mut scratch) };
        for k in 0..=h {
            assert_eq!((spec[k].re, spec[k].im), (want[k].re, want[k].im), "r2c n = {n}, bin {k}");
            assert_eq!((raw[k].re, raw[k].im), (want[k].re, want[k].im), "r2c unchecked n = {n}, bin {k}");
        }

        let mut scratch = inv.make_scratch();
        let mut want_back = vec![0.0f32; n];
        inv.execute_c2r(&want, &mut want_back, &mut scratch);
        assert_eq!(inv.try_execute_c2r(&want, &mut back, &mut scratch), Ok(()));
        let mut raw_back = vec![0.0f32; n];
        // SAFETY: an inverse plan with `h + 1` bins in, `n` samples out and its own scratch.
        unsafe { inv.execute_c2r_unchecked(&want, &mut raw_back, &mut scratch) };
        assert_eq!(back, want_back, "c2r n = {n}");
        assert_eq!(raw_back, want_back, "c2r unchecked n = {n}");
    }
}

/// The `try_` forms on `Plan` and `SinglePlan` name each wrong buffer, and a valid call
/// matches the panicking form bit for bit.
#[test]
fn try_execute_plan_reports_bad_buffers() {
    use thermite_fft::ExecuteError;

    let zero = Complex { re: 0.0f32, im: 0.0 };
    for n in [16usize, 1000] {
        let make = |len: usize| -> Vec<Complex<f32>> {
            (0..len).map(|i| Complex { re: ((i * 7 + 3) % 11) as f32 - 5.0, im: ((i * 5 + 1) % 13) as f32 - 6.0 }).collect()
        };
        let bits = |v: &[Complex<f32>]| -> Vec<(u32, u32)> { v.iter().map(|c| (c.re.to_bits(), c.im.to_bits())).collect() };

        // Plan: AoS batches.
        let plan = Planner::<f32>::new().plan(n, Direction::Forward);
        let need = plan.batched_aos_scratch_len();
        let mut scratch = plan.make_batched_aos_scratch();
        let mut none = AlignedComplex::<f32>::zeroed(0);
        let data = make(2 * n);

        let mut d = data.clone();
        assert_eq!(plan.try_execute_batched_aos(&mut d, &mut none), Err(ExecuteError::Scratch { needed: need, found: 0 }));
        let mut d = make(n + 1);
        assert_eq!(plan.try_execute_batched_aos(&mut d, &mut scratch), Err(ExecuteError::Count { unit: n, found: n + 1 }));
        assert_eq!(plan.try_execute_batched_aos(&mut [], &mut scratch), Err(ExecuteError::Count { unit: n, found: 0 }));

        let mut out = vec![zero; n];
        assert_eq!(
            plan.try_execute_batched_aos_to(&data, &mut out, &mut scratch),
            Err(ExecuteError::Output { expected: 2 * n, found: n })
        );
        let mut out = vec![zero; 2 * n];
        assert_eq!(
            plan.try_execute_batched_aos_to(&data, &mut out, &mut none),
            Err(ExecuteError::Scratch { needed: need, found: 0 })
        );
        let mut out1 = vec![zero; n + 1];
        assert_eq!(
            plan.try_execute_batched_aos_to(&data[..n + 1], &mut out1, &mut scratch),
            Err(ExecuteError::Count { unit: n, found: n + 1 })
        );

        let mut want = data.clone();
        plan.execute_batched_aos(&mut want, &mut scratch);
        let mut got = data.clone();
        assert_eq!(plan.try_execute_batched_aos(&mut got, &mut scratch), Ok(()));
        assert_eq!(bits(&got), bits(&want), "plan in place n = {n}");
        assert_eq!(plan.try_execute_batched_aos_to(&data, &mut out, &mut scratch), Ok(()));
        assert_eq!(bits(&out), bits(&want), "plan to n = {n}");

        // SinglePlan.
        let single = Planner::<f32>::new().plan_single(n, Direction::Forward);
        let mut scratch = single.make_scratch();
        let x = make(n);

        let mut a = make(n - 1);
        assert_eq!(single.try_execute(&mut a, &mut scratch), Err(ExecuteError::Input { expected: n, found: n - 1 }));
        let mut a = x.clone();
        if single.scratch_len() > 0 {
            assert_eq!(
                single.try_execute(&mut a, &mut none),
                Err(ExecuteError::Scratch { needed: single.scratch_len(), found: 0 })
            );
        }
        let mut out = vec![zero; n];
        assert_eq!(
            single.try_execute_to(&x[..n - 1], &mut out, &mut scratch),
            Err(ExecuteError::Input { expected: n, found: n - 1 })
        );
        assert_eq!(
            single.try_execute_to(&x, &mut out[..n - 1], &mut scratch),
            Err(ExecuteError::Output { expected: n, found: n - 1 })
        );
        if single.scratch_len() > 0 {
            assert_eq!(
                single.try_execute_to(&x, &mut out, &mut none),
                Err(ExecuteError::Scratch { needed: single.scratch_len(), found: 0 })
            );
        }
        let mut xi = x.clone();
        assert_eq!(
            single.try_execute_to_destroying(&mut xi[..n - 1], &mut out, &mut scratch),
            Err(ExecuteError::Input { expected: n, found: n - 1 })
        );
        assert_eq!(
            single.try_execute_to_destroying(&mut xi, &mut out[..n - 1], &mut scratch),
            Err(ExecuteError::Output { expected: n, found: n - 1 })
        );

        let mut want = x.clone();
        single.execute(&mut want, &mut scratch);
        let mut got = x.clone();
        assert_eq!(single.try_execute(&mut got, &mut scratch), Ok(()));
        assert_eq!(bits(&got), bits(&want), "single in place n = {n}");
        let mut got = vec![zero; n];
        assert_eq!(single.try_execute_to(&x, &mut got, &mut scratch), Ok(()));
        assert_eq!(bits(&got), bits(&want), "single to n = {n}");
        let mut got = vec![zero; n];
        let mut xi = x.clone();
        assert_eq!(single.try_execute_to_destroying(&mut xi, &mut got, &mut scratch), Ok(()));
        assert_eq!(bits(&got), bits(&want), "single destroying n = {n}");

        // Batched AoS on the single plan.
        let need = single.batched_aos_scratch_len();
        let mut bscratch = single.make_batched_aos_scratch();
        let data = make(3 * n);
        let mut d = data.clone();
        assert_eq!(single.try_execute_batched_aos(&mut d, &mut none), Err(ExecuteError::Scratch { needed: need, found: 0 }));
        let mut d = make(n + 1);
        assert_eq!(single.try_execute_batched_aos(&mut d, &mut bscratch), Err(ExecuteError::Count { unit: n, found: n + 1 }));
        let mut out = vec![zero; n];
        assert_eq!(
            single.try_execute_batched_aos_to(&data, &mut out, &mut bscratch),
            Err(ExecuteError::Output { expected: 3 * n, found: n })
        );
        let mut want = data.clone();
        single.execute_batched_aos(&mut want, &mut bscratch);
        let mut got = data.clone();
        assert_eq!(single.try_execute_batched_aos(&mut got, &mut bscratch), Ok(()));
        assert_eq!(bits(&got), bits(&want), "single batched n = {n}");
        let mut got = vec![zero; 3 * n];
        assert_eq!(single.try_execute_batched_aos_to(&data, &mut got, &mut bscratch), Ok(()));
        assert_eq!(bits(&got), bits(&want), "single batched to n = {n}");
    }
}

/// The real `_many` and generic `try_` forms name each wrong buffer, and a valid call
/// matches the panicking form bit for bit.
#[test]
fn try_execute_real_many_and_generic_report_bad_buffers() {
    use thermite::prelude::*;
    use thermite_fft::{ExecuteError, try_execute_real_generic};

    for (n, small) in [(64usize, true), (64, false), (1024, false)] {
        let h = n / 2;
        let fwd = Planner::<f32>::new().plan_real_single(n, Direction::Forward).__with_small_body(small);
        let inv = Planner::<f32>::new().plan_real_single(n, Direction::Inverse).__with_small_body(small);
        let mut scratch = fwd.make_scratch();
        let zero = Complex { re: 0.0f32, im: 0.0 };
        let x: Vec<f32> = (0..2 * n).map(|i| ((i * 7 + 3) % 11) as f32 - 5.0).collect();
        let mut spec = vec![zero; 2 * (h + 1)];

        assert_eq!(inv.try_execute_r2c_many(&x, &mut spec, &mut scratch), Err(ExecuteError::Direction));
        let mut back = vec![0.0f32; 2 * n];
        assert_eq!(fwd.try_execute_c2r_many(&spec, &mut back, &mut scratch), Err(ExecuteError::Direction));

        assert_eq!(
            fwd.try_execute_r2c_many(&x[..n + 1], &mut spec, &mut scratch),
            Err(ExecuteError::Count { unit: n, found: n + 1 })
        );
        assert_eq!(fwd.try_execute_r2c_many(&[], &mut spec, &mut scratch), Err(ExecuteError::Count { unit: n, found: 0 }));
        assert_eq!(
            fwd.try_execute_r2c_many(&x, &mut spec[..h + 1], &mut scratch),
            Err(ExecuteError::Count { unit: h + 1, found: h + 1 })
        );
        assert_eq!(
            inv.try_execute_c2r_many(&spec, &mut back[..n + 1], &mut scratch),
            Err(ExecuteError::Count { unit: n, found: n + 1 })
        );
        assert_eq!(
            inv.try_execute_c2r_many(&spec[..h + 1], &mut back, &mut scratch),
            Err(ExecuteError::Count { unit: h + 1, found: h + 1 })
        );
        if !small && fwd.scratch_len() > 0 {
            let mut none = AlignedComplex::<f32>::zeroed(0);
            assert_eq!(
                fwd.try_execute_r2c_many(&x, &mut spec, &mut none),
                Err(ExecuteError::Scratch { needed: fwd.scratch_len(), found: 0 })
            );
            assert_eq!(
                inv.try_execute_c2r_many(&spec, &mut back, &mut none),
                Err(ExecuteError::Scratch { needed: inv.scratch_len(), found: 0 })
            );
        }

        let mut want = vec![zero; 2 * (h + 1)];
        fwd.execute_r2c_many(&x, &mut want, &mut scratch);
        assert_eq!(fwd.try_execute_r2c_many(&x, &mut spec, &mut scratch), Ok(()));
        let b = |v: &[Complex<f32>]| -> Vec<(u32, u32)> { v.iter().map(|c| (c.re.to_bits(), c.im.to_bits())).collect() };
        assert_eq!(b(&spec), b(&want), "r2c_many n = {n}");

        let mut scratch = inv.make_scratch();
        let mut want_back = vec![0.0f32; 2 * n];
        inv.execute_c2r_many(&want, &mut want_back, &mut scratch);
        assert_eq!(inv.try_execute_c2r_many(&want, &mut back, &mut scratch), Ok(()));
        assert_eq!(back, want_back, "c2r_many n = {n}");
    }

    // The free generic form, on a four-lane scalar block type.
    type V = thermite::backend::scalar::f64x4;
    let n = 64;
    let h = n / 2;
    let fwd = Planner::<f64>::new().plan_real_forward(n);
    let inv = Planner::<f64>::new().plan_real_inverse(n);
    let z = Complex { re: V::ZERO, im: V::ZERO };
    let signal: Vec<Complex<V>> = (0..h).map(|i| Complex { re: V::splat((i % 7) as f64), im: V::splat((i % 5) as f64) }).collect();
    let mut spectrum = vec![z; h + 1];
    let need = fwd.scratch_blocks().max(h);
    let mut scratch = vec![z; need];

    assert_eq!(
        try_execute_real_generic::<Complex<V>>(&fwd, &signal[..h - 1], &mut spectrum, &mut scratch),
        Err(ExecuteError::Input { expected: h, found: h - 1 })
    );
    assert_eq!(
        try_execute_real_generic::<Complex<V>>(&fwd, &signal, &mut spectrum[..h], &mut scratch),
        Err(ExecuteError::Output { expected: h + 1, found: h })
    );
    assert_eq!(
        try_execute_real_generic::<Complex<V>>(&fwd, &signal, &mut spectrum, &mut scratch[..need - 1]),
        Err(ExecuteError::Scratch { needed: need, found: need - 1 })
    );
    // The inverse plan wants the spectrum as its source.
    assert_eq!(
        try_execute_real_generic::<Complex<V>>(&inv, &signal, &mut spectrum, &mut scratch),
        Err(ExecuteError::Input { expected: h + 1, found: h })
    );

    let mut want = vec![z; h + 1];
    thermite_fft::execute_real_generic::<Complex<V>>(&fwd, &signal, &mut want, &mut scratch);
    assert_eq!(try_execute_real_generic::<Complex<V>>(&fwd, &signal, &mut spectrum, &mut scratch), Ok(()));
    for k in 0..=h {
        assert_eq!(spectrum[k].re.extract::<0>().to_bits(), want[k].re.extract::<0>().to_bits(), "bin {k} re");
        assert_eq!(spectrum[k].im.extract::<0>().to_bits(), want[k].im.extract::<0>().to_bits(), "bin {k} im");
    }
}

/// The complex generic `try_` forms name each wrong buffer, and a valid call matches the
/// panicking form bit for bit.
#[test]
fn try_execute_generic_reports_bad_buffers() {
    use thermite::prelude::*;
    use thermite_fft::{DefaultFft, ExecuteError, execute_generic, execute_generic_p, try_execute_generic, try_execute_generic_p};

    type V = thermite::backend::scalar::f64x4;
    let z = Complex { re: V::ZERO, im: V::ZERO };

    // A Stockham length, a Bluestein or Rader length, and a small straight-line length.
    for n in [1024usize, 1009, 64, 16] {
        let plan = Planner::<f64>::new().plan_forward(n);
        let small = plan.__uses_small_body();
        let stockham = matches!(root_of(&plan), Node::Stockham { .. });
        let need = if small {
            0
        } else if stockham {
            n
        } else {
            plan.scratch_blocks()
        };

        let signal: Vec<Complex<V>> = (0..n)
            .map(|i| Complex { re: V::splat((i % 7) as f64), im: V::splat((i % 5) as f64) })
            .collect();
        let mut scratch = vec![z; plan.scratch_blocks().max(need)];

        let mut short = signal[..n - 1].to_vec();
        assert_eq!(
            try_execute_generic::<Complex<V>>(&plan, &mut short, &mut scratch),
            Err(ExecuteError::Input { expected: n, found: n - 1 })
        );
        assert_eq!(
            try_execute_generic_p::<Complex<V>, DefaultFft>(&plan, &mut short, &mut scratch),
            Err(ExecuteError::Input { expected: n, found: n - 1 })
        );
        let mut long = signal.clone();
        long.push(z);
        assert_eq!(
            try_execute_generic::<Complex<V>>(&plan, &mut long, &mut scratch),
            Err(ExecuteError::Input { expected: n, found: n + 1 })
        );
        if need > 0 {
            let mut d = signal.clone();
            assert_eq!(
                try_execute_generic::<Complex<V>>(&plan, &mut d, &mut scratch[..need - 1]),
                Err(ExecuteError::Scratch { needed: need, found: need - 1 })
            );
            assert_eq!(
                try_execute_generic_p::<Complex<V>, DefaultFft>(&plan, &mut d, &mut scratch[..0]),
                Err(ExecuteError::Scratch { needed: need, found: 0 })
            );
        }

        let mut want = signal.clone();
        execute_generic::<Complex<V>>(&plan, &mut want, &mut scratch);
        let bits = |v: &[Complex<V>]| -> Vec<(u64, u64)> { v.iter().map(|c| (c.re.extract::<0>().to_bits(), c.im.extract::<0>().to_bits())).collect() };

        let mut got = signal.clone();
        assert_eq!(try_execute_generic::<Complex<V>>(&plan, &mut got, &mut scratch), Ok(()));
        assert_eq!(bits(&got), bits(&want), "generic n = {n}");

        let mut want_p = signal.clone();
        execute_generic_p::<Complex<V>, DefaultFft>(&plan, &mut want_p, &mut scratch);
        let mut got = signal.clone();
        assert_eq!(try_execute_generic_p::<Complex<V>, DefaultFft>(&plan, &mut got, &mut scratch), Ok(()));
        assert_eq!(bits(&got), bits(&want_p), "generic_p n = {n}");
    }
}

/// The AoS free `try_` forms name each wrong plan or buffer, and a valid call matches the
/// panicking form bit for bit.
#[test]
fn try_execute_single_free_reports_bad_buffers() {
    use thermite::prelude::*;
    use thermite_fft::internals::algorithm::single;
    use thermite_fft::{DefaultFft, ExecuteError};

    type V = thermite::backend::scalar::f64x4;
    type C = Complex<V>;
    const L: usize = 4;

    let z = Complex { re: V::ZERO, im: V::ZERO };
    let signal = |n: usize| -> Vec<Complex<f64>> {
        (0..n)
            .map(|i| Complex { re: ((i * 7 + 3) % 11) as f64 - 5.0, im: ((i * 5 + 1) % 13) as f64 - 6.0 })
            .collect()
    };
    let bits = |v: &[Complex<f64>]| -> Vec<(u64, u64)> { v.iter().map(|c| (c.re.to_bits(), c.im.to_bits())).collect() };
    let dir = Direction::Forward;

    // A planar length and a Rader length.
    for n in [1024usize, 1009] {
        let parts = single::plan::<f64>(n, L, dir);
        let blocks = parts.scratch_len / L;
        let mut work = vec![z; blocks];
        let mut scratch = vec![z; blocks];
        let mut aos = signal(n);

        assert_eq!(
            single::try_execute::<C>(&parts, &mut aos[..n - 1], &mut work, &mut scratch, dir),
            Err(ExecuteError::Input { expected: n, found: n - 1 })
        );
        assert_eq!(
            single::try_execute_p::<C, DefaultFft>(&parts, &mut aos[..n - 1], &mut work, &mut scratch, dir),
            Err(ExecuteError::Input { expected: n, found: n - 1 })
        );

        // A plan built for eight lanes, run at four.
        let wide = single::plan::<f64>(n, 2 * L, dir);
        assert_eq!(
            single::try_execute::<C>(&wide, &mut aos, &mut work, &mut scratch, dir),
            Err(ExecuteError::Lanes { plan: 2 * L, found: L })
        );

        assert_eq!(
            single::try_execute::<C>(&parts, &mut aos, &mut work[..blocks - 1], &mut scratch, dir),
            Err(ExecuteError::Buffer { name: "work", needed: blocks, found: blocks - 1 })
        );
        assert_eq!(
            single::try_execute_p::<C, DefaultFft>(&parts, &mut aos, &mut work, &mut scratch[..blocks - 1], dir),
            Err(ExecuteError::Scratch { needed: blocks, found: blocks - 1 })
        );
        assert_eq!(bits(&aos), bits(&signal(n)), "nothing written, n = {n}");

        let mut want = signal(n);
        single::execute::<C>(&parts, &mut want, &mut work, &mut scratch, dir);
        let mut got = signal(n);
        assert_eq!(single::try_execute::<C>(&parts, &mut got, &mut work, &mut scratch, dir), Ok(()));
        assert_eq!(bits(&got), bits(&want), "single n = {n}");

        let mut want_p = signal(n);
        single::execute_p::<C, DefaultFft>(&parts, &mut want_p, &mut work, &mut scratch, dir);
        let mut got = signal(n);
        assert_eq!(single::try_execute_p::<C, DefaultFft>(&parts, &mut got, &mut work, &mut scratch, dir), Ok(()));
        assert_eq!(bits(&got), bits(&want_p), "single_p n = {n}");
    }

    // N = 8 at four lanes is below LANES^2: only an interleaved codelet covers it, so the
    // executor has no planar tables to read.
    let parts = single::plan::<f64>(8, L, dir);
    assert!(parts.codelet.is_some() && !single::planar_supported(8, L));
    let blocks = parts.scratch_len / L;
    let (mut work, mut scratch) = (vec![z; blocks], vec![z; blocks]);
    let mut aos = signal(8);
    assert_eq!(single::try_execute::<C>(&parts, &mut aos, &mut work, &mut scratch, dir), Err(ExecuteError::Unsupported));
    assert_eq!(
        single::try_execute_p::<C, DefaultFft>(&parts, &mut aos, &mut work, &mut scratch, dir),
        Err(ExecuteError::Unsupported)
    );
}

/// The N-D generic `try_` forms name each wrong buffer, and a valid call matches the
/// panicking form bit for bit.
#[test]
fn try_execute_nd_generic_reports_bad_buffers() {
    use thermite_fft::{DefaultFft, ExecuteError, execute_nd_generic, execute_nd_generic_p, try_execute_nd_generic, try_execute_nd_generic_p};

    type V = thermite::backend::scalar::f64x4;
    type C = Complex<V>;
    const L: usize = 4;

    // Every axis here is a Stockham length, which needs `len` blocks of `scratch`.
    for len in [4, 6] {
        assert!(matches!(root_of(&Planner::<f64>::new().plan_forward(len)), Node::Stockham { .. }));
    }

    let dims = [4usize, 6];
    let total = 24;
    let plan = Planner::<f64>::new().plan_nd_generic(&dims, Direction::Forward, L);
    let mut s = plan.make_scratch();
    let (work, scratch, temp) = (s.work.as_blocks_mut::<C>(), s.scratch.as_blocks_mut::<C>(), &mut s.temp[..]);

    let signal: Vec<Complex<f64>> = (0..total)
        .map(|i| Complex { re: ((i * 7 + 3) % 11) as f64 - 5.0, im: ((i * 5 + 1) % 13) as f64 - 6.0 })
        .collect();
    let bits = |v: &[Complex<f64>]| -> Vec<(u64, u64)> { v.iter().map(|c| (c.re.to_bits(), c.im.to_bits())).collect() };

    // The longest axis (6) sets `work`, `scratch` and the `[len][LANES]` staging buffer.
    let mut d = signal.clone();
    assert_eq!(
        try_execute_nd_generic::<C>(&plan, &mut d[..total - 1], true, work, scratch, temp),
        Err(ExecuteError::Input { expected: total, found: total - 1 })
    );
    assert_eq!(
        try_execute_nd_generic_p::<C, DefaultFft>(&plan, &mut d[..total - 1], true, work, scratch, temp),
        Err(ExecuteError::Input { expected: total, found: total - 1 })
    );
    assert_eq!(
        try_execute_nd_generic::<C>(&plan, &mut d, true, &mut work[..5], scratch, temp),
        Err(ExecuteError::Buffer { name: "work", needed: 6, found: 5 })
    );
    assert_eq!(
        try_execute_nd_generic_p::<C, DefaultFft>(&plan, &mut d, true, work, &mut scratch[..5], temp),
        Err(ExecuteError::Buffer { name: "scratch", needed: 6, found: 5 })
    );
    assert_eq!(
        try_execute_nd_generic::<C>(&plan, &mut d, true, work, scratch, &mut temp[..6 * L - 1]),
        Err(ExecuteError::Buffer { name: "temp", needed: 6 * L, found: 6 * L - 1 })
    );
    assert_eq!(bits(&d), bits(&signal), "nothing written");

    // Without the rows only the length-4 axis runs, at stride 6.
    assert_eq!(
        try_execute_nd_generic::<C>(&plan, &mut d, false, &mut work[..3], scratch, temp),
        Err(ExecuteError::Buffer { name: "work", needed: 4, found: 3 })
    );
    let mut want = signal.clone();
    execute_nd_generic::<C>(&plan, &mut want, false, &mut work[..4], &mut scratch[..4], &mut temp[..4 * L]);
    let mut got = signal.clone();
    assert_eq!(try_execute_nd_generic::<C>(&plan, &mut got, false, &mut work[..4], &mut scratch[..4], &mut temp[..4 * L]), Ok(()));
    assert_eq!(bits(&got), bits(&want), "nd generic without rows");

    let mut want = signal.clone();
    execute_nd_generic::<C>(&plan, &mut want, true, work, scratch, temp);
    let mut got = signal.clone();
    assert_eq!(try_execute_nd_generic::<C>(&plan, &mut got, true, work, scratch, temp), Ok(()));
    assert_eq!(bits(&got), bits(&want), "nd generic");

    let mut want = signal.clone();
    execute_nd_generic_p::<C, DefaultFft>(&plan, &mut want, true, work, scratch, temp);
    let mut got = signal.clone();
    assert_eq!(try_execute_nd_generic_p::<C, DefaultFft>(&plan, &mut got, true, work, scratch, temp), Ok(()));
    assert_eq!(bits(&got), bits(&want), "nd generic_p");
}

/// `PlanNd::try_execute` names each wrong buffer on both last-axis strategies, and a valid
/// call matches `execute` bit for bit.
#[test]
fn try_execute_nd_reports_bad_buffers() {
    use thermite_fft::ExecuteError;

    let planner = Planner::<f64>::new();
    let lanes = planner.lanes();
    assert!(matches!(root_of(&planner.plan_forward(4)), Node::Stockham { .. }));

    // Axis 0 is 4 long at stride 3 (odd, so it stages columns), axis 1 is the 3-long rows.
    let dims = [4usize, 3];
    let total = 12;
    let signal: Vec<Complex<f64>> = (0..total)
        .map(|i| Complex { re: ((i * 7 + 3) % 11) as f64 - 5.0, im: ((i * 5 + 1) % 13) as f64 - 6.0 })
        .collect();
    let bits = |v: &[Complex<f64>]| -> Vec<(u64, u64)> { v.iter().map(|c| (c.re.to_bits(), c.im.to_bits())).collect() };

    for batched in [false, true] {
        let plan = planner.plan_nd(&dims, Direction::Forward).with_batched_rows(batched);

        let mut d = signal.clone();
        assert_eq!(
            plan.try_execute(&mut d[..total - 1], &mut plan.make_scratch()),
            Err(ExecuteError::Input { expected: total, found: total - 1 })
        );

        if batched {
            // The row pass: one group of 3-long signals, and the row plan's scratch.
            let mut s = plan.make_scratch();
            s.work = AlignedComplex::zeroed(0);
            assert_eq!(plan.try_execute(&mut d, &mut s), Err(ExecuteError::Buffer { name: "work", needed: 3 * lanes, found: 0 }));

            let mut s = plan.make_scratch();
            s.scratch = AlignedComplex::zeroed(0);
            let needed = planner.plan_forward(3).scratch_len();
            assert_eq!(plan.try_execute(&mut d, &mut s), Err(ExecuteError::Buffer { name: "scratch", needed, found: 0 }));
        } else {
            let mut s = plan.make_scratch();
            s.rows = AlignedComplex::zeroed(0);
            let needed = planner.plan_single(3, Direction::Forward).batched_aos_scratch_len();
            assert_eq!(plan.try_execute(&mut d, &mut s), Err(ExecuteError::Scratch { needed, found: 0 }));

            let mut s = plan.make_scratch();
            s.scratch = AlignedComplex::zeroed(3 * lanes);
            assert_eq!(
                plan.try_execute(&mut d, &mut s),
                Err(ExecuteError::Buffer { name: "scratch", needed: 4 * lanes, found: 3 * lanes })
            );
        }

        if lanes > 1 {
            let mut s = plan.make_scratch();
            s.work = AlignedComplex::zeroed(3 * lanes);
            assert_eq!(
                plan.try_execute(&mut d, &mut s),
                Err(ExecuteError::Buffer { name: "work", needed: 4 * lanes, found: 3 * lanes })
            );

            let mut s = plan.make_scratch();
            s.temp = AlignedComplex::zeroed(4 * lanes - 1);
            assert_eq!(
                plan.try_execute(&mut d, &mut s),
                Err(ExecuteError::Buffer { name: "temp", needed: 4 * lanes, found: 4 * lanes - 1 })
            );

            // Long enough, but not whole lane blocks.
            let mut s = plan.make_scratch();
            let found = s.work.len() + 1;
            s.work = AlignedComplex::zeroed(found);
            assert_eq!(plan.try_execute(&mut d, &mut s), Err(ExecuteError::Count { unit: lanes, found }));
        }
        assert_eq!(bits(&d), bits(&signal), "nothing written, batched = {batched}");

        let mut want = signal.clone();
        plan.execute(&mut want, &mut plan.make_scratch());
        let mut got = signal.clone();
        assert_eq!(plan.try_execute(&mut got, &mut plan.make_scratch()), Ok(()));
        assert_eq!(bits(&got), bits(&want), "nd execute, batched = {batched}");
    }
}

/// `RealPlanNd::try_execute_r2c` / `try_execute_c2r` name each wrong plan or buffer, leave
/// the buffers alone when they refuse, and otherwise match the panicking forms bit for bit.
#[test]
fn try_execute_real_nd_reports_bad_buffers() {
    use thermite_fft::ExecuteError;

    let planner = Planner::<f64>::new();
    let lanes = planner.lanes();

    // Real rows of 1024 (513 bins), four of them: the half spectrum is 4 x 513 values.
    let dims = [4usize, 1024];
    let (total, spec) = (4 * 1024, 4 * 513);
    let fwd = planner.plan_real_nd(&dims, Direction::Forward);
    let inv = planner.plan_real_nd(&dims, Direction::Inverse);
    assert_eq!((fwd.len(), fwd.spectrum_len()), (total, spec));

    let x: Vec<f64> = (0..total).map(|i| ((i * 7 + 3) % 11) as f64 - 5.0).collect();
    let zero = Complex { re: 0.0f64, im: 0.0 };
    let cbits = |v: &[Complex<f64>]| -> Vec<(u64, u64)> { v.iter().map(|c| (c.re.to_bits(), c.im.to_bits())).collect() };
    let rbits = |v: &[f64]| -> Vec<u64> { v.iter().map(|r| r.to_bits()).collect() };

    let mut spectrum = vec![zero; spec];
    let mut back = vec![0.0f64; total];

    assert_eq!(inv.try_execute_r2c(&x, &mut spectrum, &mut inv.make_scratch()), Err(ExecuteError::Direction));
    assert_eq!(fwd.try_execute_c2r(&mut spectrum, &mut back, &mut fwd.make_scratch()), Err(ExecuteError::Direction));

    assert_eq!(
        fwd.try_execute_r2c(&x[..total - 1], &mut spectrum, &mut fwd.make_scratch()),
        Err(ExecuteError::Input { expected: total, found: total - 1 })
    );
    assert_eq!(
        fwd.try_execute_r2c(&x, &mut spectrum[..spec - 1], &mut fwd.make_scratch()),
        Err(ExecuteError::Output { expected: spec, found: spec - 1 })
    );
    assert_eq!(
        inv.try_execute_c2r(&mut spectrum[..spec - 1], &mut back, &mut inv.make_scratch()),
        Err(ExecuteError::Input { expected: spec, found: spec - 1 })
    );
    assert_eq!(
        inv.try_execute_c2r(&mut spectrum, &mut back[..total - 1], &mut inv.make_scratch()),
        Err(ExecuteError::Output { expected: total, found: total - 1 })
    );

    // The complex axes: the length-4 axis at stride 513 (odd, so it stages columns).
    if lanes > 1 {
        let mut s = fwd.make_scratch();
        s.nd.work = AlignedComplex::zeroed(3 * lanes);
        assert_eq!(
            fwd.try_execute_r2c(&x, &mut spectrum, &mut s),
            Err(ExecuteError::Buffer { name: "work", needed: 4 * lanes, found: 3 * lanes })
        );

        let mut s = inv.make_scratch();
        s.nd.temp = AlignedComplex::zeroed(4 * lanes - 1);
        assert_eq!(
            inv.try_execute_c2r(&mut spectrum, &mut back, &mut s),
            Err(ExecuteError::Buffer { name: "temp", needed: 4 * lanes, found: 4 * lanes - 1 })
        );
    }

    // The row transforms' scratch.
    let needed = planner.plan_real_single(1024, Direction::Forward).scratch_len();
    assert!(needed > 0);
    let mut s = fwd.make_scratch();
    s.rows = AlignedComplex::zeroed(0);
    assert_eq!(fwd.try_execute_r2c(&x, &mut spectrum, &mut s), Err(ExecuteError::Scratch { needed, found: 0 }));

    let needed = planner.plan_real_single(1024, Direction::Inverse).scratch_len();
    assert!(needed > 0);
    let mut s = inv.make_scratch();
    s.rows = AlignedComplex::zeroed(0);
    let mut keep = vec![Complex { re: 1.0f64, im: -2.0 }; spec];
    assert_eq!(inv.try_execute_c2r(&mut keep, &mut back, &mut s), Err(ExecuteError::Scratch { needed, found: 0 }));

    assert!(spectrum.iter().all(|c| c.re == 0.0 && c.im == 0.0) && back.iter().all(|&v| v == 0.0), "outputs untouched");
    assert!(keep.iter().all(|c| c.re == 1.0 && c.im == -2.0), "input untouched when it refuses");

    // Valid calls.
    let mut want = vec![zero; spec];
    fwd.execute_r2c(&x, &mut want, &mut fwd.make_scratch());
    assert_eq!(fwd.try_execute_r2c(&x, &mut spectrum, &mut fwd.make_scratch()), Ok(()));
    assert_eq!(cbits(&spectrum), cbits(&want), "r2c");

    let mut in_a = want.clone();
    let mut out_a = vec![0.0f64; total];
    inv.execute_c2r(&mut in_a, &mut out_a, &mut inv.make_scratch());
    let mut in_b = want.clone();
    assert_eq!(inv.try_execute_c2r(&mut in_b, &mut back, &mut inv.make_scratch()), Ok(()));
    assert_eq!(rbits(&back), rbits(&out_a), "c2r");
}
