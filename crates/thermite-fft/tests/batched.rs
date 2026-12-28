//! The batched (lane-major) public entry points, through the real dispatch boundary, with
//! pack/unpack marshalling, against the naive DFT and RustFFT, plus the non-power-of-two
//! batched executor at explicit types. The power-of-two driver at every backend and width is
//! in `tests/backends.rs`.

mod common;

use common::*;

use rand::prelude::*;
use rand::rngs::StdRng;

use thermite::backend::x86_v3::X86V3;
use thermite::prelude::*;
use thermite::simd::Simd;

use thermite_complex::Complex;
use thermite_complex::prelude::ComplexVector;

use thermite_fft::internals::plan::{Node, root_of};
use thermite_fft::internals::tuning::{lane_major_bytes, lane_major_in_place_bytes};
use thermite_fft::{Direction, FftReal, InputPolicy, Normalization, Planner, RealElement};

/// The radix-8 schedule is radix-8-dominant, with a single small fixup, and always
/// multiplies out to N. (A schedule that silently degraded to all-radix-2 would pass every
/// correctness test in this suite while giving up the entire point of the codelets.)
#[test]
fn schedule_is_radix8_dominant() {
    use thermite_fft::Radix;
    use thermite_fft::internals::algorithm::stockham::schedule_radix8;

    for k in 0..=18 {
        let n = 1usize << k;
        let schedule = schedule_radix8(n);

        let eights = schedule.iter().filter(|r| **r == Radix::Radix8).count();
        let fixups = schedule.iter().filter(|r| **r != Radix::Radix8).count();

        assert_eq!(eights, k / 3, "N=2^{k}: expected {} radix-8 stages", k / 3);
        assert!(fixups <= 1, "N=2^{k}: at most one fixup stage, got {fixups}");

        // The fixup, if any, matches the leftover bits.
        match k % 3 {
            0 => assert_eq!(fixups, 0, "N=2^{k}: no fixup expected"),
            1 => assert!(schedule.contains(&Radix::Radix2), "N=2^{k}: expected a radix-2 fixup"),
            2 => assert!(schedule.contains(&Radix::Radix4), "N=2^{k}: expected a radix-4 fixup"),
            _ => unreachable!(),
        }

        let product: usize = schedule.iter().map(|r| r.get()).product();
        assert_eq!(product, n, "N=2^{k}: schedule does not multiply out to the length");
    }
}

/// The public entry point, through the real dispatch boundary, over several groups of
/// `lanes()` transforms in one call (one group of scratch).
#[test]
fn dispatched_batch_matches_the_oracle() {
    let mut rng = StdRng::seed_from_u64(0xF17_1002);

    let lanes = Planner::<f32>::new().lanes();
    let groups = 3;

    // Powers of two through the default plan, then the two-pass form forced on at smooth sizes
    // (odd, mixed and ragged strip counts) out of place, and in place where the split allows,
    // unitary-normalized.
    let cases = (0..=10)
        .map(|k| (1usize << k, None))
        .chain([4, 6, 15, 64, 96, 360, 1000, 1024].map(|n| (n, Some(false))))
        .chain([256, 1024, 1536, 4096].map(|n| (n, Some(true))));

    for (n, mode) in cases {
        let forced = mode.is_some();
        for dir in [Direction::Forward, Direction::Inverse] {
            let plan = Planner::<f32>::new().plan(n, dir);
            let plan = if let Some(in_place) = mode {
                let p = plan
                    .__with_batched_two_pass(true)
                    .__with_batched_in_place(in_place)
                    .with_normalization(Normalization::Unitary);
                assert!(p.__uses_batched_two_pass(lanes), "N={n}: forced two-pass not planned");
                assert_eq!(p.__uses_batched_in_place(lanes), in_place, "N={n}: in-place form not as forced");
                p
            } else {
                assert!(!plan.__uses_batched_two_pass(lanes), "N={n}: small plan took the two-pass");
                plan
            };
            let unit = if forced { 1.0 / n as f64 } else { 1.0 };

            let signals: Vec<_> = (0..groups * lanes).map(|_| random_signal(n, &mut rng)).collect();

            let narrowed: Vec<Vec<Complex<f32>>> = signals
                .iter()
                .map(|s| s.iter().map(|z| Complex::new(z.re as f32, z.im as f32)).collect())
                .collect();

            let views: Vec<&[Complex<f32>]> = narrowed.iter().map(Vec::as_slice).collect();

            let mut data = plan.make_buffer(groups);
            let mut scratch = plan.make_scratch();

            data.pack(&views);
            let input = data.clone();
            plan.execute_batched(&mut data, &mut scratch);

            // Out of place: preserving (input untouched), then a Destroy plan's destroying call
            // with only its own (smaller) scratch. Both bit-identical to in place.
            let mut out = plan.make_buffer(groups);
            plan.execute_batched_to(&input, &mut out, &mut scratch);
            assert!(out == data, "N={n} {dir:?} {mode:?}: execute_batched_to differs from in place");

            let dplan = Planner::<f32>::new().with_input(InputPolicy::Destroy).plan(n, dir);
            let dplan = match mode {
                Some(in_place) => dplan
                    .__with_batched_two_pass(true)
                    .__with_batched_in_place(in_place)
                    .with_normalization(Normalization::Unitary),
                None => dplan,
            };
            let want_scratch = match root_of(&dplan) {
                Node::Stockham { two_pass: Some(tp), .. } => tp.extra_blocks() * lanes,
                Node::Stockham { two_pass: None, .. } => 0,
                _ => plan.scratch_len(),
            };
            assert_eq!(dplan.destroying_scratch_len(), want_scratch, "N={n}: Destroy scratch");
            let mut src = input.clone();
            let mut out = plan.make_buffer(groups);
            let mut dscratch = dplan.make_destroying_scratch();
            dplan.execute_batched_to_destroying(&mut src, &mut out, &mut dscratch);
            assert!(out == data, "N={n} {dir:?} {mode:?}: destroying call differs from in place");

            let mut out = vec![Complex::new(0.0f32, 0.0); n];

            for (t, signal) in signals.iter().enumerate() {
                data.unpack(t, &mut out);

                let got: Vec<Complex<f64>> = out.iter().map(|z| Complex::new(z.re as f64, z.im as f64)).collect();
                let want: Vec<Complex<f64>> = oracle(signal, dir)
                    .iter()
                    .map(|z| Complex::new(z.re * unit, z.im * unit))
                    .collect();

                assert_close(
                    &got,
                    &want,
                    tol::<f32>(n) * unit,
                    &format!("dispatched transform {t} N={n} {dir:?} forced two-pass {mode:?}"),
                );
            }
        }
    }
}

/// **Cross-library differential: we compute the same FFT RustFFT does.**
///
/// The benchmark claims a ratio against RustFFT, which only means something if both
/// sides compute the same thing. So: same input, same direction, same (unnormalized)
/// convention, same natural output order. The two must agree bin for bin.
///
/// This also pins our sign convention to the ecosystem's. A roundtrip test cannot: it
/// passes when forward and inverse are BOTH wrong in the same way.
#[test]
fn agrees_with_rustfft() {
    use rustfft::FftPlanner;
    use rustfft::num_complex::Complex32;

    let mut rng = StdRng::seed_from_u64(0xF17_1005);

    let lanes = Planner::<f32>::new().lanes();

    // The smallest power of two whose group reaches the two-pass threshold, and the one below.
    let big = lane_major_bytes().div_ceil(lanes * 8).next_power_of_two();

    for n in (0..=10).map(|k| 1usize << k).chain([big / 2, big]) {
        {
            let plan = Planner::<f32>::new().plan_forward(n);
            assert_eq!(
                plan.__uses_batched_two_pass(lanes),
                n >= big,
                "N={n}: wrong batched path at {lanes} lanes"
            );
            // The first two-pass size fits the in-place threshold (one group, no intermediate).
            assert_eq!(
                plan.__uses_batched_in_place(lanes),
                n >= big && n * lanes * 8 < lane_major_in_place_bytes(),
                "N={n}: wrong in-place choice at {lanes} lanes"
            );
        }

        for dir in [Direction::Forward, Direction::Inverse] {
            let signals: Vec<Vec<Complex<f32>>> = (0..lanes)
                .map(|_| {
                    (0..n)
                        .map(|_| Complex::new(rng.random_range(-1.0f32..1.0), rng.random_range(-1.0f32..1.0)))
                        .collect()
                })
                .collect();

            // --- thermite-fft, batched ---
            let plan = Planner::<f32>::new().plan(n, dir);

            let views: Vec<&[Complex<f32>]> = signals.iter().map(Vec::as_slice).collect();

            let mut data = plan.make_buffer(1);
            let mut scratch = plan.make_scratch();

            data.pack(&views);
            plan.execute_batched(&mut data, &mut scratch);

            // --- rustfft, the same 8 transforms ---
            let mut planner = FftPlanner::<f32>::new();

            let fft = match dir {
                Direction::Forward => planner.plan_fft_forward(n),
                Direction::Inverse => planner.plan_fft_inverse(n),
            };

            let mut out = vec![Complex::new(0.0f32, 0.0); n];

            for (lane, signal) in signals.iter().enumerate() {
                let mut buf: Vec<Complex32> = signal.iter().map(|z| Complex32::new(z.re, z.im)).collect();
                fft.process(&mut buf);

                data.unpack(lane, &mut out);

                let got: Vec<Complex<f64>> = out.iter().map(|z| Complex::new(z.re as f64, z.im as f64)).collect();
                let want: Vec<Complex<f64>> = buf.iter().map(|z| Complex::new(z.re as f64, z.im as f64)).collect();

                // Both are f32 FFTs of the same input with different roundings, so they
                // agree to f32 accuracy, not bitwise.
                assert_close(
                    &got,
                    &want,
                    tol::<f32>(n),
                    &format!("vs rustfft: lane {lane} N={n} {dir:?}"),
                );
            }
        }
    }

    // f64 at the first two-pass size, against RustFFT f64.
    let lanes = Planner::<f64>::new().lanes();
    let n = lane_major_bytes().div_ceil(lanes * 16).next_power_of_two();

    for dir in [Direction::Forward, Direction::Inverse] {
        let plan = Planner::<f64>::new().plan(n, dir);
        assert!(plan.__uses_batched_two_pass(lanes), "f64 N={n}: two-pass not planned at {lanes} lanes");
        assert_eq!(
            plan.__uses_batched_in_place(lanes),
            n * lanes * 16 < lane_major_in_place_bytes(),
            "f64 N={n}: wrong in-place choice"
        );

        let signals: Vec<Vec<Complex<f64>>> = (0..lanes).map(|_| random_signal(n, &mut rng)).collect();
        let views: Vec<&[Complex<f64>]> = signals.iter().map(Vec::as_slice).collect();

        let mut data = plan.make_buffer(1);
        let mut scratch = plan.make_scratch();
        data.pack(&views);
        plan.execute_batched(&mut data, &mut scratch);

        let fft = match dir {
            Direction::Forward => FftPlanner::<f64>::new().plan_fft_forward(n),
            Direction::Inverse => FftPlanner::<f64>::new().plan_fft_inverse(n),
        };

        let mut out = vec![Complex::new(0.0f64, 0.0); n];
        for (lane, signal) in signals.iter().enumerate() {
            let mut buf: Vec<rustfft::num_complex::Complex<f64>> =
                signal.iter().map(|z| rustfft::num_complex::Complex::new(z.re, z.im)).collect();
            fft.process(&mut buf);

            data.unpack(lane, &mut out);
            let want: Vec<Complex<f64>> = buf.iter().map(|z| Complex::new(z.re, z.im)).collect();

            assert_close(&out, &want, tol::<f64>(n), &format!("f64 vs rustfft: lane {lane} N={n} {dir:?}"));
        }
    }
}

/// The batched executor at an explicit block type, one transform per lane, for every
/// [`non_pow2_sizes`] length up to `max`.
#[inline(never)]
fn check_batched_any_at<C>(label: &str, max: usize, rng: &mut StdRng)
where
    C: ComplexVector,
    RealElement<C>: FftReal,
{
    let lanes = C::LANES;
    let e = |x: f64| RealElement::<C>::from_f64(x).to_f64();

    for n in non_pow2_sizes().into_iter().filter(|&n| n <= max) {
        for dir in [Direction::Forward, Direction::Inverse] {
            // Inputs rounded to the element type first, so the oracle sees what the kernel sees.
            let signals: Vec<Vec<Complex<f64>>> = (0..lanes)
                .map(|_| {
                    random_signal(n, rng)
                        .into_iter()
                        .map(|z| Complex::new(e(z.re), e(z.im)))
                        .collect()
                })
                .collect();

            let got = run_generic_any::<C>(&signals, dir);

            for (lane, signal) in signals.iter().enumerate() {
                assert_close(
                    &got[lane],
                    &reference(signal, dir),
                    tol::<RealElement<C>>(n),
                    &format!("{label} batched lane {lane} N={n} {dir:?}"),
                );
            }
        }
    }
}

/// Mixed radix and Bluestein through the generic batched executor.
#[test]
fn batched_non_pow2_matches_the_oracle() {
    let mut rng = StdRng::seed_from_u64(0xF17_3002);

    check_batched_any_at::<Complex<Vector<<X86V3 as Simd>::f32x8>>>("v3 f32x8", usize::MAX, &mut rng);
    check_batched_any_at::<Complex<Vector<<X86V3 as Simd>::f64x4>>>("v3 f64x4", usize::MAX, &mut rng);
    check_batched_any_at::<Complex<Vector<f32>>>("scalar f32", 1009, &mut rng);
}

/// Forward then inverse, normalized, is the identity, through the public API.
#[test]
fn dispatched_roundtrip() {
    let mut rng = StdRng::seed_from_u64(0xF17_1003);

    let lanes = Planner::<f64>::new().lanes();

    for k in 0..=10 {
        let n = 1usize << k;

        let forward = Planner::<f64>::new().plan_forward(n);
        let inverse = Planner::<f64>::new()
            .plan_inverse(n)
            .with_normalization(Normalization::Unitary);

        let signals: Vec<_> = (0..lanes).map(|_| random_signal(n, &mut rng)).collect();
        let views: Vec<&[Complex<f64>]> = signals.iter().map(Vec::as_slice).collect();

        let mut data = forward.make_buffer(1);
        let mut scratch = forward.make_scratch();

        data.pack(&views);
        forward.execute_batched(&mut data, &mut scratch);
        inverse.execute_batched(&mut data, &mut scratch);

        let mut out = vec![Complex::new(0.0f64, 0.0); n];

        for (lane, signal) in signals.iter().enumerate() {
            data.unpack(lane, &mut out);

            assert_close(&out, signal, tol::<f64>(n), &format!("roundtrip lane {lane} N={n}"));
        }
    }
}

/// Batched plans of length 2..20, 21, 33 and 39 run the straight-line planar body. Other
/// lengths, compact plans and a plan with the body removed run the stages. Both forms match
/// the naive DFT, scaled or not.
#[test]
fn batched_small_lengths_run_the_planar_body() {
    let mut rng = StdRng::seed_from_u64(0xF17_3008);
    let lanes = Planner::<f32>::new().lanes();

    for n in 1usize..=40 {
        let plan = Planner::<f32>::new().plan(n, Direction::Forward);
        assert_eq!(plan.__uses_small_body(), (2..=20).contains(&n) || [21, 33, 39].contains(&n), "N={n}");
    }
    assert!(
        !Planner::<f32>::with_policy::<thermite_fft::CompactFft>()
            .plan(12, Direction::Forward)
            .__uses_small_body()
    );

    for n in (2usize..=20).chain([21, 33, 39]) {
        for dir in [Direction::Forward, Direction::Inverse] {
            let signals: Vec<Vec<Complex<f64>>> = (0..2 * lanes).map(|_| random_signal(n, &mut rng)).collect();
            for (body, norm) in [(true, Normalization::None), (false, Normalization::None), (true, Normalization::Unitary)] {
                let plan = Planner::<f32>::new().plan(n, dir).__with_small_body(body).with_normalization(norm);
                assert_eq!(plan.__uses_small_body(), body);
                let scale = if matches!(norm, Normalization::Unitary) { 1.0 / n as f64 } else { 1.0 };

                let mut data: Vec<Complex<f32>> =
                    signals.iter().flatten().map(|z| Complex::new(z.re as f32, z.im as f32)).collect();
                let mut scratch = plan.make_batched_aos_scratch();
                plan.execute_batched_aos(&mut data, &mut scratch);

                for (s, signal) in signals.iter().enumerate() {
                    let wide: Vec<Complex<f64>> = signal
                        .iter()
                        .map(|z| Complex::new(z.re as f32 as f64, z.im as f32 as f64))
                        .collect();
                    let want: Vec<Complex<f64>> =
                        oracle(&wide, dir).iter().map(|z| Complex::new(z.re * scale, z.im * scale)).collect();
                    let got: Vec<Complex<f64>> =
                        data[s * n..(s + 1) * n].iter().map(|z| Complex::new(z.re as f64, z.im as f64)).collect();
                    assert_close(&got, &want, tol::<f32>(n), &format!("batched N={n} {dir:?} body {body} {norm:?}"));
                }
            }
        }
    }
}
