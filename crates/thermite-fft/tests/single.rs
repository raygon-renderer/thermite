//! The single-transform (one AoS signal) path: planning, the dispatched `SinglePlan`, and the
//! kernel at explicit vector types, against the naive DFT and RustFFT.

mod common;

use common::*;

use rand::prelude::*;
use rand::rngs::StdRng;

use thermite::backend::x86_v2::X86V2;
use thermite::backend::x86_v3::X86V3;
use thermite::prelude::*;
use thermite::simd::Simd;

use thermite_complex::Complex;
use thermite_complex::prelude::ComplexVector;

use thermite_fft::{AlignedComplex, Direction, FftReal, Planner, RealElement};

/// **The single-transform gate.** One FFT of one AoS signal (no marshalling) must match
/// the oracle, and (independently) RustFFT, forward and inverse.
///
/// This is where the prologue's index algebra (DFT-across-registers, then transpose, then
/// the batched interior) either works or produces plausible garbage, so it is checked at
/// every supported size against a source of truth it did not compute.
#[test]
fn single_transform_matches_the_oracle() {
    use rustfft::FftPlanner;
    use rustfft::num_complex::Complex32;

    let mut rng = StdRng::seed_from_u64(0xF17_1006);

    let lanes = Planner::<f32>::new().lanes();

    // The interleaved codelet reaches N=8/16/32 at 8 lanes. The planar prologue otherwise needs
    // N >= LANES^2. Start at whichever floor applies, and sweep well past it.
    // Every power of two to 2^18, then 2^20 (the first large two-pass length: two-level cross
    // twiddles, strip-wide gathers) and 2^22 (non-temporal stores, also run through the
    // forced six-step interior).
    let mut n = if lanes == 8 { 8 } else { lanes * lanes };
    while n <= 1 << 22 {
        for dir in [Direction::Forward, Direction::Inverse] {
            let plan = Planner::<f32>::new().plan_single(n, dir);
            let mut plans = vec![(plan, "default")];
            if lanes == 8 && n >= 1 << 20 {
                assert!(plans[0].0.__uses_two_pass(), "N={n} should take the two-pass at 8 lanes");
            }
            if lanes == 8 && n == 1 << 18 {
                assert!(!plans[0].0.__uses_two_pass(), "N=2^18 should stay planar at 8 lanes");
            }
            if lanes == 8 && n == 1 << 22 {
                let six = Planner::<f32>::new().plan_single(n, dir).__with_interior(true);
                assert!(six.__uses_six_step());
                plans.push((six, "six-step"));
            }

            let signal: Vec<Complex<f32>> = (0..n)
                .map(|_| Complex::new(rng.random_range(-1.0f32..1.0), rng.random_range(-1.0f32..1.0)))
                .collect();

            // --- rustfft, the same transform ---
            let mut planner = FftPlanner::<f32>::new();
            let fft = match dir {
                Direction::Forward => planner.plan_fft_forward(n),
                Direction::Inverse => planner.plan_fft_inverse(n),
            };

            let mut rf: Vec<Complex32> = signal.iter().map(|z| Complex32::new(z.re, z.im)).collect();
            fft.process(&mut rf);
            let want: Vec<Complex<f64>> = rf.iter().map(|z| Complex::new(z.re as f64, z.im as f64)).collect();

            // --- thermite-fft, single, AoS in place ---
            for (plan, label) in &plans {
                let mut aos = AlignedComplex::<f32>::zeroed(n);
                for (slot, z) in aos.iter_mut().zip(&signal) {
                    *slot = *z;
                }

                let mut scratch = plan.make_scratch();

                plan.execute(&mut aos, &mut scratch);

                let got: Vec<Complex<f64>> = aos.iter().map(|z| Complex::new(z.re as f64, z.im as f64)).collect();
                assert_close(&got, &want, tol::<f32>(n), &format!("single vs rustfft: N={n} {dir:?} {label}"));
            }
        }

        n = match n {
            0x4_0000 => 1 << 20,
            0x10_0000 => 1 << 22,
            _ => n * 2,
        };
    }
}

/// Single-transform roundtrip through the public in-place API, normalized to the identity.
#[test]
fn single_transform_roundtrip() {
    let mut rng = StdRng::seed_from_u64(0xF17_1007);

    let lanes = Planner::<f64>::new().lanes();

    let mut n = lanes * lanes;
    while n <= 1 << 14 {
        let forward = Planner::<f64>::new().plan_single(n, Direction::Forward);
        let inverse = Planner::<f64>::new().plan_single(n, Direction::Inverse);

        let signal: Vec<Complex<f64>> = (0..n)
            .map(|_| Complex::new(rng.random_range(-1.0..1.0), rng.random_range(-1.0..1.0)))
            .collect();

        let mut aos = AlignedComplex::<f64>::zeroed(n);
        for (slot, z) in aos.iter_mut().zip(&signal) {
            *slot = *z;
        }

        let mut scratch = forward.make_scratch();

        forward.execute(&mut aos, &mut scratch);
        inverse.execute(&mut aos, &mut scratch);

        // Unnormalized roundtrip scales by N, so undo it here.
        let inv_n = 1.0 / n as f64;
        let got: Vec<Complex<f64>> = aos.iter().map(|z| Complex::new(z.re * inv_n, z.im * inv_n)).collect();

        assert_close(&got, &signal, tol::<f64>(n), &format!("single roundtrip N={n}"));

        n *= 2;
    }
}

/// One width of [`single_path_at_16_lanes_matches_the_oracle`]: the planar single path at an
/// explicit block type `C`, every pow-2 `N` from `LANES^2` to `max`, against the oracle.
/// Its own `#[inline(never)]` fn so each type is a separate LLVM function.
#[inline(never)]
fn check_single_at<C>(label: &str, max: usize, rng: &mut StdRng)
where
    C: ComplexVector<Element = Complex<RealElement<C>>>,
    RealElement<C>: FftReal,
{
    use thermite_fft::internals::algorithm::single;

    let lanes = <C as GenericVector>::LANES;
    let e = <RealElement<C> as FftReal>::from_f64;

    let mut n = lanes * lanes;
    while n <= max {
        for dir in [Direction::Forward, Direction::Inverse] {
            let parts = single::plan::<RealElement<C>>(n, lanes, dir);

            // Element-exact inputs, so the oracle sees exactly what the kernel sees.
            let signal: Vec<Complex<RealElement<C>>> = (0..n)
                .map(|_| Complex::new(e(rng.random_range(-1.0..1.0)), e(rng.random_range(-1.0..1.0))))
                .collect();
            let wide: Vec<Complex<f64>> = signal
                .iter()
                .map(|z| Complex::new(z.re.to_f64(), z.im.to_f64()))
                .collect();

            let mut aos = signal.clone();
            let mut work = vec![<C as GenericVector>::EMPTY; n / lanes];
            let mut scratch = vec![<C as GenericVector>::EMPTY; n / lanes];

            exec_single::<C>(&parts, &mut aos, &mut work, &mut scratch, dir);

            let got: Vec<Complex<f64>> = aos.iter().map(|z| Complex::new(z.re.to_f64(), z.im.to_f64())).collect();
            assert_close(
                &got,
                &oracle(&wide, dir),
                tol::<RealElement<C>>(n),
                &format!("{label} single N={n} {dir:?}"),
            );

            // Out of place (the fused square at `N = LANES^2`, else the planar path):
            // bit-identical to in place.
            let mut out = vec![Complex::new(e(7.0), e(-3.0)); n];
            exec_single_to::<C>(&parts, &signal, &mut out, &mut work, &mut scratch, dir);
            assert!(out == aos, "{label} single N={n} {dir:?}: out of place differs from in place");
        }

        n *= 2;
    }
}

/// The planar single path at 16 lanes (`dft16` prologue, `fused_square16`) and at 8 f64
/// lanes, run directly at the emulated X86V3 `f32x16`/`f64x8` widths so it is covered without
/// an AVX-512 machine. Not dispatched: the dispatched tests reach these widths only under SDE.
#[test]
fn single_path_at_16_lanes_matches_the_oracle() {
    let mut rng = StdRng::seed_from_u64(0xF17_1016);

    check_single_at::<Complex<Vector<<X86V3 as Simd>::f32x16>>>("v3 f32x16 (emulated)", 4096, &mut rng);
    check_single_at::<Complex<Vector<<X86V3 as Simd>::f64x8>>>("v3 f64x8 (emulated)", 1024, &mut rng);
}

/// The dispatched f64 single path (the `C = 2` codelets on AVX2, then the planar path) against
/// RustFFT's f64 transform, from the smallest supported size to 2^14, then 2^19 and 2^21 (the
/// large two-pass without and with non-temporal stores), both directions.
#[test]
fn single_transform_f64_matches_rustfft() {
    use rustfft::FftPlanner;
    use rustfft::num_complex::Complex64;

    let mut rng = StdRng::seed_from_u64(0xF17_1064);
    let mut planner = FftPlanner::<f64>::new();

    let mut n = 2;
    while n <= 1 << 21 {
        for dir in [Direction::Forward, Direction::Inverse] {
            let plan = Planner::<f64>::new().plan_single(n, dir);
            if Planner::<f64>::new().lanes() == 4 && n >= 1 << 19 {
                assert!(plan.__uses_two_pass(), "N={n} should take the two-pass at 4 lanes");
            }

            let signal = random_signal(n, &mut rng);

            let mut aos = AlignedComplex::<f64>::zeroed(n);
            for (slot, z) in aos.iter_mut().zip(&signal) {
                *slot = *z;
            }
            let mut scratch = plan.make_scratch();

            plan.execute(&mut aos, &mut scratch);

            let fft = match dir {
                Direction::Forward => planner.plan_fft_forward(n),
                Direction::Inverse => planner.plan_fft_inverse(n),
            };
            let mut rf: Vec<Complex64> = signal.iter().map(|z| Complex64::new(z.re, z.im)).collect();
            fft.process(&mut rf);

            let got: Vec<Complex<f64>> = aos.iter().copied().collect();
            let want: Vec<Complex<f64>> = rf.iter().map(|z| Complex::new(z.re, z.im)).collect();

            assert_close(
                &got,
                &want,
                tol::<f64>(n),
                &format!("f64 single vs rustfft: N={n} {dir:?}"),
            );
        }

        n = match n {
            0x4000 => 1 << 19,
            0x8_0000 => 1 << 21,
            _ => n * 2,
        };
    }
}

/// `SinglePlan::execute` rejects every wrong-length buffer, on the codelet path (N=16) and the
/// planar path, whichever buffer is wrong.
#[test]
fn single_execute_rejects_wrong_lengths() {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    for n in [16, 1024] {
        let plan = Planner::<f32>::new().plan_single(n, Direction::Forward);
        let sl = plan.scratch_len();

        // (signal, scratch): long and short signals, short scratch.
        for (bad, (a, s)) in [(n + 1, sl), (n - 1, sl), (n, sl - 1)].into_iter().enumerate() {
            let mut aos = AlignedComplex::<f32>::zeroed(a);
            let mut scratch = AlignedComplex::<f32>::zeroed(s);

            let result = catch_unwind(AssertUnwindSafe(|| plan.execute(&mut aos, &mut scratch)));
            assert!(result.is_err(), "N={n}: case {bad} of wrong length was accepted");
        }
    }
}

/// The single path at an explicit block type `C`, every [`non_pow2_sizes`] length up to `max`
/// (lengths only an interleaved codelet covers are skipped, since they never reach
/// `single::execute`). One `#[inline(never)]` fn per type.
#[inline(never)]
fn check_single_any_at<C>(label: &str, max: usize, rng: &mut StdRng)
where
    C: ComplexVector<Element = Complex<RealElement<C>>>,
    RealElement<C>: FftReal,
{
    use thermite_fft::internals::algorithm::single;

    let lanes = <C as GenericVector>::LANES;
    let e = <RealElement<C> as FftReal>::from_f64;

    for n in non_pow2_sizes().into_iter().filter(|&n| n <= max) {
        for dir in [Direction::Forward, Direction::Inverse] {
            let parts = single::plan::<RealElement<C>>(n, lanes, dir);

            if parts.codelet.is_some() && !single::planar_supported(n, lanes) {
                continue;
            }

            let signal: Vec<Complex<RealElement<C>>> = (0..n)
                .map(|_| Complex::new(e(rng.random_range(-1.0..1.0)), e(rng.random_range(-1.0..1.0))))
                .collect();
            let wide: Vec<Complex<f64>> = signal
                .iter()
                .map(|z| Complex::new(z.re.to_f64(), z.im.to_f64()))
                .collect();

            let mut aos = signal.clone();
            let mut work = vec![<C as GenericVector>::EMPTY; parts.scratch_len / lanes];
            let mut scratch = vec![<C as GenericVector>::EMPTY; parts.scratch_len / lanes];

            exec_single::<C>(&parts, &mut aos, &mut work, &mut scratch, dir);

            let kind = match parts.kind {
                single::SingleKind::Planar => "planar",
                single::SingleKind::Lane0(_) => "lane0",
                single::SingleKind::Bluestein(_) => "bluestein",
                single::SingleKind::Rader(_) => "rader",
                single::SingleKind::TwoPass(_) => "twopass",
                single::SingleKind::SmallTwoPass(_) => unreachable!("single::plan never plans the small paths"),
            };

            let got: Vec<Complex<f64>> = aos.iter().map(|z| Complex::new(z.re.to_f64(), z.im.to_f64())).collect();
            assert_close(
                &got,
                &reference(&wide, dir),
                tol::<RealElement<C>>(n),
                &format!("{label} single N={n} {dir:?} ({kind})"),
            );
        }
    }
}

/// The single path (planar with ragged prologue groups, lane 0, Bluestein) at every width.
#[test]
fn single_non_pow2_matches_the_oracle() {
    let mut rng = StdRng::seed_from_u64(0xF17_3001);

    check_single_any_at::<Complex<Vector<<X86V3 as Simd>::f32x8>>>("v3 f32x8", usize::MAX, &mut rng);
    check_single_any_at::<Complex<Vector<<X86V3 as Simd>::f64x4>>>("v3 f64x4", usize::MAX, &mut rng);
    check_single_any_at::<Complex<Vector<<X86V2 as Simd>::f32x4>>>("v2 f32x4", 4095, &mut rng);
    check_single_any_at::<Complex<Vector<f64>>>("scalar f64", 1009, &mut rng);
}

/// The public entry points at non-power-of-two lengths: `plan_single` and `execute_batched`,
/// f32 and f64, with buffers sized from the plans' own `scratch_len`.
#[test]
fn dispatched_non_pow2_matches_the_oracle() {
    let mut rng = StdRng::seed_from_u64(0xF17_3003);

    for n in non_pow2_sizes() {
        for dir in [Direction::Forward, Direction::Inverse] {
            let signal = random_signal(n, &mut rng);
            let s32: Vec<Complex<f32>> = signal.iter().map(|z| Complex::new(z.re as f32, z.im as f32)).collect();
            let wide32: Vec<Complex<f64>> = s32.iter().map(|z| Complex::new(z.re as f64, z.im as f64)).collect();
            let want32 = reference(&wide32, dir);

            // Single, f32.
            {
                let plan = Planner::<f32>::new().plan_single(n, dir);
                let mut aos = s32.clone();
                let mut scratch = plan.make_scratch();
                plan.execute(&mut aos, &mut scratch);

                let got: Vec<Complex<f64>> = aos.iter().map(|z| Complex::new(z.re as f64, z.im as f64)).collect();
                assert_close(&got, &want32, tol::<f32>(n), &format!("single f32 N={n} {dir:?}"));
            }

            // Single, f64.
            {
                let plan = Planner::<f64>::new().plan_single(n, dir);
                let mut aos = signal.clone();
                let mut scratch = plan.make_scratch();
                plan.execute(&mut aos, &mut scratch);

                assert_close(
                    &aos,
                    &reference(&signal, dir),
                    tol::<f64>(n),
                    &format!("single f64 N={n} {dir:?}"),
                );
            }

            // Batched, f32: one group, the same signal in every lane.
            {
                let plan = Planner::<f32>::new().plan(n, dir);
                let mut data = plan.make_buffer(1);
                let lanes = data.lanes();
                let views: Vec<&[Complex<f32>]> = (0..lanes).map(|_| s32.as_slice()).collect();

                let mut scratch = plan.make_scratch();
                data.pack(&views);
                plan.execute_batched(&mut data, &mut scratch);

                let mut out = vec![Complex::new(0.0f32, 0.0); n];
                data.unpack(lanes - 1, &mut out);
                let got: Vec<Complex<f64>> = out.iter().map(|z| Complex::new(z.re as f64, z.im as f64)).collect();
                assert_close(&got, &want32, tol::<f32>(n), &format!("batched f32 N={n} {dir:?}"));
            }
        }
    }
}

/// The half-width single path: f32 lengths the 8-lane planar prologue cannot split but the
/// 4-lane one can are planned at 4 lanes, and `plan_single` reaches that plan on an 8-lane
/// machine. (Correctness at those lengths is `dispatched_non_pow2_matches_the_oracle`.)
#[test]
fn half_width_single_is_planned_for_narrow_lengths() {
    use thermite_fft::internals::algorithm::single;

    // 4 | N but not 8 | N, and no two-radix split for the small two-pass path.
    for n in [92usize, 116, 420, 500] {
        let parts = single::plan_with_narrow::<f32>(n, 8, 4, Direction::Forward);
        assert_eq!(parts.lanes, 4, "N={n} should plan at 4 lanes");
        assert!(
            matches!(parts.kind, single::SingleKind::Planar),
            "N={n} should be planar"
        );

        if Planner::<f32>::new().lanes() == 8 {
            let plan = Planner::<f32>::new().plan_single(n, Direction::Forward);
            assert_eq!(plan.block_lanes(), 4, "plan_single N={n}");
        }
    }
}

/// The straight-line kinds at 256 bits: primes to 31 and their small multiples run one body
/// (one complex per register), and lengths with an 11 or 13 factor split two-pass on them.
#[test]
fn straight_line_kinds_are_planned_for_mid_primes() {
    use thermite_fft::internals::algorithm::single;
    use thermite_fft::internals::small;

    for n in [17usize, 19, 21, 22, 23, 27, 29, 31, 33, 46] {
        let parts = single::plan_with_narrow::<f32>(n, 8, 4, Direction::Forward);
        assert!(
            parts.codelet.as_ref().is_some_and(|cp| cp.small && cp.n == n),
            "f32 N={n} should run a straight-line body"
        );
        let parts = single::plan_with_narrow::<f64>(n, 4, 2, Direction::Forward);
        assert!(
            parts.codelet.as_ref().is_some_and(|cp| cp.small && cp.n == n),
            "f64 N={n} should run a straight-line body"
        );
    }

    // Primes get the multi-complex body: eight complexes per f32x16 from 17 up (four below), four
    // per f32x8 or f64x8, two per f64x4 or f32x4, none on f64x2.
    for n in [11usize, 13, 17, 23, 31] {
        let c16 = if n < 17 { 4 } else { 8 };
        for (lanes, c, f32) in [(16usize, c16, true), (8, 4, true), (8, 4, false), (4, 2, true), (4, 2, false), (2, 1, false)] {
            let (small, table) = if f32 {
                let cp = single::plan_with_narrow::<f32>(n, lanes, lanes, Direction::Forward).codelet;
                cp.map(|cp| (cp.small, cp.tw_pair.len()))
            } else {
                let cp = single::plan_with_narrow::<f64>(n, lanes, lanes, Direction::Forward).codelet;
                cp.map(|cp| (cp.small, cp.tw_pair.len()))
            }
            .unwrap_or_else(|| panic!("N={n} at {lanes} lanes should run a straight-line body"));
            assert!(small && small::pair_complexes(n, lanes) == c, "N={n} lanes {lanes}");
            assert_eq!(table == 0, c == 1, "N={n} lanes {lanes} multi-complex table");
        }
    }
    assert_eq!(small::pair_complexes(27, 8), 1);

    for (n, radix) in [(44usize, 11), (52, 13), (88, 11), (143, 13)] {
        let parts = single::plan_with_narrow::<f32>(n, 8, 4, Direction::Forward);
        match &parts.kind {
            single::SingleKind::SmallTwoPass(tp) => {
                assert!(tp.n1 == radix || tp.n2 == radix, "N={n} split {}x{}", tp.n1, tp.n2);
            }
            k => panic!("f32 N={n} should be the small two-pass, got {k:?}"),
        }
    }
}

/// The multi-complex bodies through `plan_single` on the host's own dispatch (eight complexes per
/// register on AVX-512 f32), against the naive DFT.
#[test]
fn dispatched_prime_bodies_match_the_oracle() {
    let mut rng = StdRng::seed_from_u64(0xF17_3007);

    for n in [11usize, 13, 17, 19, 23, 29, 31] {
        assert!(thermite_fft::internals::small::pair_covers(n));
        for dir in [Direction::Forward, Direction::Inverse] {
            let signal = random_signal(n, &mut rng);
            let s32: Vec<Complex<f32>> = signal.iter().map(|z| Complex::new(z.re as f32, z.im as f32)).collect();
            let wide32: Vec<Complex<f64>> = s32.iter().map(|z| Complex::new(z.re as f64, z.im as f64)).collect();

            let plan = Planner::<f32>::new().plan_single(n, dir);
            let mut aos = s32.clone();
            let mut scratch = plan.make_scratch();
            plan.execute(&mut aos, &mut scratch);
            let got: Vec<Complex<f64>> = aos.iter().map(|z| Complex::new(z.re as f64, z.im as f64)).collect();
            assert_close(&got, &oracle(&wide32, dir), tol::<f32>(n), &format!("single f32 N={n} {dir:?}"));

            let plan = Planner::<f64>::new().plan_single(n, dir);
            let mut aos = signal.clone();
            let mut scratch = plan.make_scratch();
            plan.execute(&mut aos, &mut scratch);
            assert_close(&aos, &oracle(&signal, dir), tol::<f64>(n), &format!("single f64 N={n} {dir:?}"));
        }
    }
}
