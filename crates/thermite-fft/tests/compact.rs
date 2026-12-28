//! Two-level (compact) twiddle tables ([`thermite_fft::CompactFft`]), and the other built-in
//! FFT policies ([`thermite_fft::SizeFft`], denormal flushing).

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

use thermite_fft::internals::twiddles;
use thermite_fft::{AlignedComplex, CompactFft, Direction, FftReal, Planner, RealElement};

/// The compact planner.
fn compact<E: FftReal>() -> Planner<E, CompactFft> {
    Planner::<E>::with_policy()
}

/// The two-level policies the experiment compares, plus the public compact mode.
const TWO_LEVEL_POLICIES: [twiddles::TwoLevelPolicy; 3] = [
    twiddles::TwoLevelPolicy::All,
    twiddles::TwoLevelPolicy::AboveBytes(256),
    twiddles::TwoLevelPolicy::StrideAtLeast(4),
];

/// Pow2 lengths through both schedule families, odd and prime stages mixed in.
fn two_level_sizes() -> Vec<usize> {
    let mut sizes: Vec<usize> = (1..=12).map(|k| 1usize << k).collect();
    sizes.extend([48, 96, 480, 1144, 1536, 1680, 3 << 10, 1 << 18]);
    sizes
}

/// Two-level plans at an explicit block type, one `#[inline(never)]` fn per type.
#[inline(never)]
fn check_two_level_at<C>(label: &str, max: usize, rng: &mut StdRng)
where
    C: ComplexVector,
    RealElement<C>: FftReal,
{
    let lanes = C::LANES;
    let e = |x: f64| RealElement::<C>::from_f64(x);

    for n in two_level_sizes().into_iter().filter(|&n| n <= max) {
        for policy in TWO_LEVEL_POLICIES {
            for dir in [Direction::Forward, Direction::Inverse] {
                let plan = compact::<RealElement<C>>().plan_two_level(n, dir, policy);
                let signals: Vec<_> = (0..lanes).map(|_| random_signal(n, rng)).collect();

                let mut data = AlignedComplex::<RealElement<C>>::zeroed(n * lanes);
                let mut scratch = AlignedComplex::<RealElement<C>>::zeroed(plan.scratch_blocks() * lanes);
                {
                    let scalars = data.as_scalars_mut();
                    for (lane, signal) in signals.iter().enumerate() {
                        for (bin, z) in signal.iter().enumerate() {
                            scalars[bin * 2 * lanes + lane] = e(z.re);
                            scalars[bin * 2 * lanes + lanes + lane] = e(z.im);
                        }
                    }
                }

                exec_generic_compact::<C>(&plan, data.as_blocks_mut::<C>(), scratch.as_blocks_mut::<C>());

                let scalars = data.as_scalars();
                for (lane, signal) in signals.iter().enumerate() {
                    let got: Vec<Complex<f64>> = (0..n)
                        .map(|bin| {
                            Complex::new(
                                scalars[bin * 2 * lanes + lane].to_f64(),
                                scalars[bin * 2 * lanes + lanes + lane].to_f64(),
                            )
                        })
                        .collect();

                    assert_close(
                        &got,
                        &reference(signal, dir),
                        tol::<RealElement<C>>(n),
                        &format!("two-level {label} {policy:?} lane {lane} N={n} {dir:?}"),
                    );
                }
            }
        }
    }
}

/// Two-level plans at several backends and widths, against the naive DFT / RustFFT f64.
#[test]
fn two_level_backends_match_the_oracle() {
    let mut rng = StdRng::seed_from_u64(0xF17_4001);

    check_two_level_at::<Complex<Vector<f64>>>("scalar f64x1", 1 << 12, &mut rng);
    check_two_level_at::<Complex<Vector<<X86V2 as Simd>::f32x4>>>("v2 f32x4", 1 << 12, &mut rng);
    check_two_level_at::<Complex<Vector<<X86V3 as Simd>::f32x8>>>("v3 f32x8", 1 << 18, &mut rng);
    check_two_level_at::<Complex<Vector<<X86V3 as Simd>::f64x4>>>("v3 f64x4", 1 << 18, &mut rng);
    check_two_level_at::<Complex<Vector<<X86V3 as Simd>::f32x16>>>("v3 f32x16 (emulated)", 1 << 10, &mut rng);
}

/// Two-level plans at a multi-lane `Dual`: the value and the derivative each match the oracle.
#[cfg(feature = "dual")]
#[test]
fn compact_dual_matches_the_oracle() {
    use thermite_dual::Dual;

    type V = Vector<<X86V3 as Simd>::f64x4>;
    type C = Complex<Dual<V, 1>>;

    let mut rng = StdRng::seed_from_u64(0xF17_4008);
    let dual = |v: f64, d: f64| Dual::new(V::splat(v), [V::splat(d)]);

    for n in [8usize, 16, 96, 256] {
        let plan = compact::<Dual<f64, 1>>().plan(n, Direction::Forward);
        let (value, deriv) = (random_signal(n, &mut rng), random_signal(n, &mut rng));
        let mut data: Vec<C> = value.iter().zip(&deriv).map(|(v, d)| Complex::new(dual(v.re, d.re), dual(v.im, d.im))).collect();
        let mut scratch = data.clone();
        exec_generic_compact::<C>(&plan, &mut data, &mut scratch);

        let got_v: Vec<_> = data.iter().map(|z| Complex::new(z.re.value().extract::<3>(), z.im.value().extract::<3>())).collect();
        let got_d: Vec<_> = data.iter().map(|z| Complex::new(z.re.gradient()[0].extract::<3>(), z.im.gradient()[0].extract::<3>())).collect();
        assert_close(&got_v, &reference(&value, Direction::Forward), tol::<f64>(n), &format!("compact dual value N={n}"));
        assert_close(&got_d, &reference(&deriv, Direction::Forward), tol::<f64>(n), &format!("compact dual gradient N={n}"));
    }
}

/// The compact mode through the public planner option and the real dispatch boundary, f32
/// and f64, both directions, several groups per call.
#[test]
fn compact_twiddles_dispatched_match_the_oracle() {
    let mut rng = StdRng::seed_from_u64(0xF17_4002);

    macro_rules! check {
        ($E:ty) => {{
            let lanes = Planner::<$E>::new().lanes();
            let groups = 2;

            for n in two_level_sizes() {
                for dir in [Direction::Forward, Direction::Inverse] {
                    let plan = compact::<$E>().plan(n, dir);

                    let signals: Vec<_> = (0..groups * lanes).map(|_| random_signal(n, &mut rng)).collect();
                    let narrowed: Vec<Vec<Complex<$E>>> = signals
                        .iter()
                        .map(|s| s.iter().map(|z| Complex::new(z.re as $E, z.im as $E)).collect())
                        .collect();
                    let views: Vec<&[Complex<$E>]> = narrowed.iter().map(Vec::as_slice).collect();

                    let mut data = plan.make_buffer(groups);
                    let mut scratch = plan.make_scratch();

                    data.pack(&views);
                    plan.execute_batched(&mut data, &mut scratch);

                    let mut out = vec![Complex::new(0.0 as $E, 0.0); n];
                    for (t, narrow) in narrowed.iter().enumerate() {
                        data.unpack(t, &mut out);

                        let got: Vec<Complex<f64>> = out
                            .iter()
                            .map(|z| Complex::new(z.re as f64, z.im as f64))
                            .collect();
                        let wide: Vec<Complex<f64>> = narrow
                            .iter()
                            .map(|z| Complex::new(z.re as f64, z.im as f64))
                            .collect();

                        assert_close(
                            &got,
                            &reference(&wide, dir),
                            tol::<$E>(n),
                            &format!("compact {} transform {t} N={n} {dir:?}", stringify!($E)),
                        );
                    }
                }
            }
        }};
    }

    check!(f32);
    check!(f64);
}

/// The compact single path at an explicit block type: `single::plan_compact`, planar lengths
/// from `LANES^3` to `max` plus ragged ones, both directions, against the naive DFT / RustFFT.
#[inline(never)]
fn check_compact_single_at<C>(label: &str, max: usize, rng: &mut StdRng)
where
    C: ComplexVector<Element = Complex<RealElement<C>>>,
    RealElement<C>: FftReal,
{
    use thermite_fft::internals::algorithm::single;

    let lanes = <C as GenericVector>::LANES;
    let e = <RealElement<C> as FftReal>::from_f64;

    let mut sizes: Vec<usize> = (0..)
        .map(|k| (lanes * lanes * 2) << k)
        .take_while(|&n| n <= max)
        .collect();
    sizes.extend(
        [lanes * 120, lanes * 189, lanes * 1000]
            .into_iter()
            .filter(|&n| n <= max),
    );

    for n in sizes {
        for dir in [Direction::Forward, Direction::Inverse] {
            let parts = single::plan_compact::<RealElement<C>>(n, lanes, dir);
            assert!(
                parts.compact.is_some() && parts.prologue_tw_re.is_empty(),
                "{label} N={n}: not compact"
            );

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

            exec_single_compact::<C>(&parts, &mut aos, &mut work, &mut scratch, dir);

            let got: Vec<Complex<f64>> = aos.iter().map(|z| Complex::new(z.re.to_f64(), z.im.to_f64())).collect();
            assert_close(
                &got,
                &reference(&wide, dir),
                tol::<RealElement<C>>(n),
                &format!("compact {label} single N={n} {dir:?}"),
            );
        }
    }
}

/// The compact single path at 2, 4, 8 and 16 lanes.
#[test]
fn compact_single_matches_the_oracle() {
    let mut rng = StdRng::seed_from_u64(0xF17_4003);

    check_compact_single_at::<Complex<Vector<<X86V3 as Simd>::f32x8>>>("v3 f32x8", 1 << 16, &mut rng);
    check_compact_single_at::<Complex<Vector<<X86V3 as Simd>::f64x4>>>("v3 f64x4", 1 << 14, &mut rng);
    check_compact_single_at::<Complex<Vector<<X86V2 as Simd>::f64x2>>>("v2 f64x2", 1 << 12, &mut rng);
    check_compact_single_at::<Complex<Vector<<X86V3 as Simd>::f32x16>>>("v3 f32x16 (emulated)", 1 << 14, &mut rng);
}

/// The compact mode through `Planner::plan_single` and the real dispatch boundary.
#[test]
fn compact_single_dispatched_matches_the_oracle() {
    let mut rng = StdRng::seed_from_u64(0xF17_4004);

    let mut sizes: Vec<usize> = (6..=17).map(|k| 1usize << k).collect();
    // 2187 and 6561 are smooth but odd: the two-pass split, with its two-level cross table.
    sizes.extend([960, 1536, 6000, 12288, 10007, 2187, 6561]);

    for n in sizes {
        for dir in [Direction::Forward, Direction::Inverse] {
            let signal = random_signal(n, &mut rng);
            let s32: Vec<Complex<f32>> = signal.iter().map(|z| Complex::new(z.re as f32, z.im as f32)).collect();
            let wide32: Vec<Complex<f64>> = s32.iter().map(|z| Complex::new(z.re as f64, z.im as f64)).collect();

            let p32 = compact::<f32>().plan_single(n, dir);
            let mut aos = s32.clone();
            let mut scratch = p32.make_scratch();
            p32.execute(&mut aos, &mut scratch);
            let got: Vec<Complex<f64>> = aos.iter().map(|z| Complex::new(z.re as f64, z.im as f64)).collect();
            assert_close(
                &got,
                &reference(&wide32, dir),
                tol::<f32>(n),
                &format!("compact single f32 N={n} {dir:?}"),
            );

            let p64 = compact::<f64>().plan_single(n, dir);
            let mut aos = signal.clone();
            let mut scratch = p64.make_scratch();
            p64.execute(&mut aos, &mut scratch);
            assert_close(
                &aos,
                &reference(&signal, dir),
                tol::<f64>(n),
                &format!("compact single f64 N={n} {dir:?}"),
            );
        }
    }

    // Compact plans keep the flat interior at large lengths (the six-step's tables are ~2N
    // flat, the two-pass's N / LANES).
    assert!(!compact::<f32>()
        .plan_single(1 << 22, Direction::Forward)
        .__uses_two_pass(), "a compact plan took the two-pass");
    // Batched too: the lane-major two-pass's cross table is N entries.
    assert!(!compact::<f32>()
        .plan_forward(1 << 22)
        .__uses_batched_two_pass(16), "a compact batched plan took the two-pass");
    let big = compact::<f32>().plan_single(1 << 22, Direction::Forward);
    assert!(!big.__uses_six_step(), "a compact plan took the six-step");
}

/// `(relative RMS, max abs / RMS(want))`, both in units of `sqrt(log2 N) * eps`.
fn rel_err<E: FftReal>(got: &[Complex<f64>], want: &[Complex<f64>]) -> (f64, f64) {
    let n = got.len() as f64;
    let unit = n.log2().sqrt() * <E as FftReal>::EPSILON;
    let (mut e2, mut w2, mut emax) = (0.0f64, 0.0f64, 0.0f64);
    for (g, w) in got.iter().zip(want) {
        let d = (g.re - w.re).hypot(g.im - w.im);
        e2 += d * d;
        w2 += w.re * w.re + w.im * w.im;
        emax = emax.max(d);
    }
    ((e2 / w2).sqrt() / unit, emax / (w2 / n).sqrt() / unit)
}

/// Flat vs compact accuracy report (worst lane), against RustFFT f64. Measurement only:
/// `cargo nextest run ... --test compact -E 'test(compact_accuracy_report)' --run-ignored all --no-capture`.
#[test]
#[ignore = "measurement, prints a table"]
fn compact_accuracy_report() {
    let mut rng = StdRng::seed_from_u64(0xF17_4005);

    macro_rules! batched {
        ($E:ty, $n:expr) => {{
            let n = $n;
            let lanes = Planner::<$E>::new().lanes();
            let signals: Vec<Vec<Complex<$E>>> = (0..lanes)
                .map(|_| random_signal(n, &mut rng).iter().map(|z| Complex::new(z.re as $E, z.im as $E)).collect())
                .collect();
            let refs: Vec<Vec<Complex<f64>>> = signals
                .iter()
                .map(|s| reference(&s.iter().map(|z| Complex::new(z.re as f64, z.im as f64)).collect::<Vec<_>>(), Direction::Forward))
                .collect();
            let views: Vec<&[Complex<$E>]> = signals.iter().map(Vec::as_slice).collect();
            let mut row = format!("batched {} 2^{}", stringify!($E), n.trailing_zeros());
            macro_rules! storage {
                ($storage:literal, $planner:expr) => {{
                let storage = $storage;
                let plan = $planner.plan(n, Direction::Forward);
                let mut data = plan.make_buffer(1);
                let mut scratch = plan.make_scratch();
                data.pack(&views);
                plan.execute_batched(&mut data, &mut scratch);
                let (mut rms, mut mx) = (0.0f64, 0.0f64);
                let mut out = vec![Complex::new(0.0 as $E, 0.0); n];
                for t in 0..lanes {
                    data.unpack(t, &mut out);
                    let got: Vec<Complex<f64>> = out.iter().map(|z| Complex::new(z.re as f64, z.im as f64)).collect();
                    let (r, m) = rel_err::<$E>(&got, &refs[t]);
                    rms = rms.max(r);
                    mx = mx.max(m);
                }
                row += &format!(" | {storage} rms {rms:.3} max {mx:.1}");
                }};
            }
            storage!("Flat", Planner::<$E>::new());
            storage!("Compact", compact::<$E>());
            println!("{row}");
        }};
    }

    macro_rules! single {
        ($E:ty, $n:expr) => {{
            let n = $n;
            let signal: Vec<Complex<$E>> =
                random_signal(n, &mut rng).iter().map(|z| Complex::new(z.re as $E, z.im as $E)).collect();
            let want = reference(&signal.iter().map(|z| Complex::new(z.re as f64, z.im as f64)).collect::<Vec<_>>(), Direction::Forward);
            let mut row = format!("single {} 2^{}", stringify!($E), n.trailing_zeros());
            macro_rules! storage {
                ($storage:literal, $planner:expr) => {{
                let storage = $storage;
                let plan = $planner.plan_single(n, Direction::Forward);
                let mut aos = signal.clone();
                let mut scratch = plan.make_scratch();
                plan.execute(&mut aos, &mut scratch);
                let got: Vec<Complex<f64>> = aos.iter().map(|z| Complex::new(z.re as f64, z.im as f64)).collect();
                let (rms, mx) = rel_err::<$E>(&got, &want);
                row += &format!(" | {storage} rms {rms:.3} max {mx:.1}");
                }};
            }
            storage!("Flat", Planner::<$E>::new());
            storage!("Compact", compact::<$E>());
            println!("{row}");
        }};
    }

    for k in [12, 16, 20] {
        batched!(f32, 1usize << k);
    }
    for k in 12..=20 {
        single!(f32, 1usize << k);
    }
    for k in [12, 16, 20] {
        batched!(f64, 1usize << k);
    }
}

/// Lengths for the policy sweeps: every pow2 to 2^12, odd and mixed composites, primes on the
/// generic-prime, Rader and Bluestein paths.
fn policy_sizes() -> Vec<usize> {
    let mut sizes: Vec<usize> = (0..=12).map(|k| 1usize << k).collect();
    sizes.extend([3, 5, 6, 7, 9, 10, 11, 12, 13, 15, 17, 20, 21, 23, 31, 33, 37, 97, 101, 360, 480, 1000, 1009, 1536, 6000]);
    sizes
}

/// The plans of policy `$P` (`$name` in messages) through every public entry: lane-major
/// batched, single (in place and out of place), AoS batched, and real single r2c, against the
/// naive DFT / RustFFT f64.
macro_rules! policy_sweep {
    ($E:ty, $P:ty, $name:literal, $rng:expr) => {{
        let planner = Planner::<$E>::with_policy::<$P>();
        let lanes = planner.lanes();
        let narrow = |s: &[Complex<f64>]| -> Vec<Complex<$E>> { s.iter().map(|z| Complex::new(z.re as $E, z.im as $E)).collect() };
        let wide = |s: &[Complex<$E>]| -> Vec<Complex<f64>> { s.iter().map(|z| Complex::new(z.re as f64, z.im as f64)).collect() };

        for n in policy_sizes() {
            for dir in [Direction::Forward, Direction::Inverse] {
                let what = |path: &str| format!("{} {} {path} N={n} {dir:?}", $name, stringify!($E));

                // Lane-major batched.
                let plan = planner.plan(n, dir);
                let signals: Vec<Vec<Complex<$E>>> = (0..lanes).map(|_| narrow(&random_signal(n, $rng))).collect();
                let views: Vec<&[Complex<$E>]> = signals.iter().map(Vec::as_slice).collect();
                let mut data = plan.make_buffer(1);
                let mut scratch = plan.make_scratch();
                data.pack(&views);
                plan.execute_batched(&mut data, &mut scratch);
                let mut out = vec![Complex::new(0.0 as $E, 0.0); n];
                for (t, s) in signals.iter().enumerate() {
                    data.unpack(t, &mut out);
                    assert_close(&wide(&out), &reference(&wide(s), dir), tol::<$E>(n), &what("batched"));
                }

                // Single, in place and out of place, and the AoS batch of all lanes' signals.
                let single = planner.plan_single(n, dir);
                let mut scr = single.make_scratch();
                let mut aos = signals[0].clone();
                single.execute(&mut aos, &mut scr);
                let want = reference(&wide(&signals[0]), dir);
                assert_close(&wide(&aos), &want, tol::<$E>(n), &what("single"));
                let mut to = vec![Complex::new(0.0 as $E, 0.0); n];
                single.execute_to(&signals[0], &mut to, &mut scr);
                assert_close(&wide(&to), &want, tol::<$E>(n), &what("single to"));

                let mut many: Vec<Complex<$E>> = signals.iter().flatten().copied().collect();
                let mut asc = single.make_batched_aos_scratch();
                single.execute_batched_aos(&mut many, &mut asc);
                for (t, s) in signals.iter().enumerate() {
                    assert_close(&wide(&many[t * n..(t + 1) * n]), &reference(&wide(s), dir), tol::<$E>(n), &what("aos"));
                }
            }

            // Real single r2c on even lengths, against the complex transform of the real signal.
            if n >= 2 && n.is_multiple_of(2) {
                let rp = planner.plan_real_single(n, Direction::Forward);
                let x: Vec<$E> = random_signal(n, $rng).iter().map(|z| z.re as $E).collect();
                let mut spec = vec![Complex::new(0.0 as $E, 0.0); n / 2 + 1];
                let mut scr = rp.make_scratch();
                rp.execute_r2c(&x, &mut spec, &mut scr);
                let xc: Vec<Complex<f64>> = x.iter().map(|&v| Complex::new(v as f64, 0.0)).collect();
                let want = reference(&xc, Direction::Forward);
                assert_close(
                    &wide(&spec),
                    &want[..n / 2 + 1],
                    tol::<$E>(n),
                    &format!("{} {} real r2c N={n}", $name, stringify!($E)),
                );
            }
        }
    }};
}

/// `SizeFft` plans (no generated bodies or codelets) match the oracle on every path.
#[test]
fn size_policy_plans_match_the_oracle() {
    let mut rng = StdRng::seed_from_u64(0xF17_4006);

    assert!(
        !Planner::<f32>::with_policy::<thermite_fft::SizeFft>().plan(12, Direction::Forward).__uses_small_body(),
        "a SizeFft plan attached a straight-line body"
    );

    policy_sweep!(f32, thermite_fft::SizeFft, "SizeFft", &mut rng);
    policy_sweep!(f64, thermite_fft::SizeFft, "SizeFft", &mut rng);
}

/// `CompactFft` plans match the oracle on every path (the two-level-specific sweeps are above).
#[test]
fn compact_policy_plans_match_the_oracle() {
    let mut rng = StdRng::seed_from_u64(0xF17_4007);

    policy_sweep!(f32, CompactFft, "CompactFft", &mut rng);
    policy_sweep!(f64, CompactFft, "CompactFft", &mut rng);
}

/// A policy that flushes denormals for every execute.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
struct FlushFft;

impl thermite_fft::FftPolicy for FlushFft {
    const PARAMS: thermite_fft::FftPolicyParameters = thermite_fft::FftPolicyParameters {
        disable_denormals: true,
        ..thermite_fft::FftPolicyParameters::DEFAULT
    };
}

/// The MXCSR control bits (x86), to check every execute restores them. The low six bits are
/// the sticky exception flags any float op may set.
#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[allow(deprecated)]
fn mxcsr() -> u32 {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::_mm_getcsr;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::_mm_getcsr;

    // SAFETY: SSE is baseline on x86_64 (and these tests' x86 targets).
    unsafe {
        _mm_getcsr() & !0x3F
    }
}

/// A `disable_denormals` policy: on normal inputs the same results as the default policy, on
/// subnormal inputs every output flushed to zero (x86, where the denormal flags exist), and
/// every entry restores the previous denormal state.
#[test]
#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
fn disable_denormals_flushes_and_restores() {
    let mut rng = StdRng::seed_from_u64(0xF17_4008);
    let flush = Planner::<f32>::with_policy::<FlushFft>();
    let plain = Planner::<f32>::new();
    let lanes = plain.lanes();
    let before = mxcsr();

    // 16: an in-register codelet, 97: lane-0 / Bluestein single, 4096: the planar path.
    for n in [16usize, 97, 360, 4096] {
        let normal: Vec<Complex<f32>> = random_signal(n, &mut rng).iter().map(|z| Complex::new(z.re as f32, z.im as f32)).collect();
        let tiny: Vec<Complex<f32>> = (0..n).map(|k| Complex::new(1e-40 * (1 + k % 3) as f32, -1e-40)).collect();
        assert!(tiny[0].re != 0.0 && tiny[0].re.abs() < f32::MIN_POSITIVE);

        for (label, input) in [("normal", &normal), ("subnormal", &tiny)] {
            // Single.
            let pf = flush.plan_single(n, Direction::Forward);
            let pp = plain.plan_single(n, Direction::Forward);
            let mut scr = AlignedComplex::<f32>::zeroed(pf.scratch_len().max(pp.scratch_len()));
            let (mut a, mut b) = (input.clone(), input.clone());
            pf.execute(&mut a, &mut scr);
            assert_eq!(mxcsr(), before, "single N={n} {label}: MXCSR not restored");
            pp.execute(&mut b, &mut scr);

            // Lane-major batched.
            let bf = flush.plan(n, Direction::Forward);
            let views: Vec<&[Complex<f32>]> = (0..lanes).map(|_| input.as_slice()).collect();
            let mut data = bf.make_buffer(1);
            let mut bscr = bf.make_scratch();
            data.pack(&views);
            bf.execute_batched(&mut data, &mut bscr);
            assert_eq!(mxcsr(), before, "batched N={n} {label}: MXCSR not restored");
            let mut c = vec![Complex::new(0.0f32, 0.0); n];
            data.unpack(lanes - 1, &mut c);

            if label == "normal" {
                assert!(a == b, "single N={n}: flushing changed a normal-input result");
                let want = reference(&input.iter().map(|z| Complex::new(z.re as f64, z.im as f64)).collect::<Vec<_>>(), Direction::Forward);
                let got: Vec<Complex<f64>> = c.iter().map(|z| Complex::new(z.re as f64, z.im as f64)).collect();
                assert_close(&got, &want, tol::<f32>(n), &format!("flush batched N={n}"));
            } else {
                assert!(a.iter().chain(&c).all(|z| z.re == 0.0 && z.im == 0.0), "N={n}: subnormal input not flushed");
                assert!(b.iter().any(|z| z.re != 0.0 || z.im != 0.0), "N={n}: the default policy flushed too");
            }
        }
    }
}
